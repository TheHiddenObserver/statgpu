"""General-purpose backend utility functions.

These helpers are used across statgpu submodules to avoid duplicating
array-library detection, module resolution, and scalar conversion logic.
"""

from __future__ import annotations

__all__ = ["xp_zeros", "xp_eye", "xp_full", "xp_astype", "xp_asarray", "xp_empty", "torch_compile_supported"]

from collections.abc import Mapping
from contextlib import nullcontext
import hashlib
from typing import Any, Optional

import numpy as np

# Exception types raised by linalg operations on singular/ill-conditioned matrices.
# numpy raises LinAlgError; torch raises RuntimeError for linalg failures.
# NOTE: torch RuntimeError is overly broad (also catches OOM, autograd errors).
# Callers should re-raise if the error message doesn't match linalg patterns.
# NOTE: We do NOT import torch at module level to avoid TORCH_LIBRARY
# registration conflicts on Torch 2.8+. Torch is imported lazily via _safe_import_torch().
_LINALG_ERRORS: tuple = (np.linalg.LinAlgError,)


def _safe_import_torch():
    """Import torch safely, catching TORCH_LIBRARY registration conflicts.

    Torch 2.8+ may raise RuntimeError when imported in environments where
    torch has already been loaded (Jupyter kernels, other processes).
    Returns the torch module, or None if import fails.
    """
    try:
        import torch
        return torch
    except (ImportError, RuntimeError):
        return None


# Module-level check: is torch available?
_TORCH_AVAILABLE = None  # None = not checked yet
_TORCH_MODULE = None


def _ensure_torch():
    """Ensure torch is imported and available. Returns torch module or None."""
    global _TORCH_AVAILABLE, _TORCH_MODULE, _LINALG_ERRORS
    if _TORCH_AVAILABLE is None:
        _TORCH_MODULE = _safe_import_torch()
        _TORCH_AVAILABLE = _TORCH_MODULE is not None
        if _TORCH_AVAILABLE:
            _LINALG_ERRORS = (np.linalg.LinAlgError, RuntimeError)
    return _TORCH_MODULE


def _require_torch():
    """Import torch or raise ImportError with clear message."""
    torch = _ensure_torch()
    if torch is None:
        raise ImportError(
            "Torch is not available. This may be due to a TORCH_LIBRARY "
            "registration conflict (Torch 2.8+) or missing installation."
        )
    return torch


def _get_xp(backend_name: str):
    """Return the array module (numpy / cupy / torch) for *backend_name*.

    Parameters
    ----------
    backend_name : str
        One of ``'numpy'``, ``'cupy'``, or ``'torch'``.

    Returns
    -------
    module
        The array module (``numpy``, ``cupy``, or ``torch``).

    Raises
    ------
    ValueError
        If *backend_name* is not recognised.
    ImportError
        If the requested library is not installed.
    """
    if backend_name == "numpy":
        return np
    if backend_name == "cupy":
        try:
            import cupy as cp

            return cp
        except ImportError as exc:
            raise ImportError(
                "backend='cupy' requires CuPy, but CuPy is not installed"
            ) from exc
    if backend_name == "torch":
        try:
            torch = _require_torch()

            return torch
        except ImportError as exc:
            raise ImportError(
                "backend='torch' requires PyTorch, but PyTorch is not installed"
            ) from exc
    raise ValueError(f"Unsupported backend: {backend_name}")


def _cupy_asarray_on_device(value, target_device: int, dtype=None):
    """Return a CuPy array on one concrete CUDA device.

    CuPy may preserve an existing native array when ``asarray`` can avoid a
    copy.  When the source lives on another GPU, explicitly copy it while the
    target device is current so downstream arithmetic cannot mix devices.
    """
    import cupy as cp

    target_device = int(target_device)
    with cp.cuda.Device(target_device):
        if (
            isinstance(value, cp.ndarray)
            and int(value.device.id) != target_device
        ):
            value = cp.copy(value)
        return cp.asarray(value, dtype=dtype)


def _is_cupy_like(value: Any) -> bool:
    """Return True if *value* exposes a non-pandas, non-mapping ``.get`` attribute.

    Preserves statgpu's established duck-typing contract (``hasattr(x, "get")``)
    so broken ``.get`` attributes fail loudly with ``TypeError`` rather than
    silently falling back, while excluding pandas NDFrames and ``Mapping``
    objects whose ``.get(key)`` is a lookup method rather than a CuPy transfer.
    """
    return (
        hasattr(value, "get")
        and not _is_pandas_object(value)
        and not isinstance(value, Mapping)
    )


_REJECTED_SCALAR_TYPES = (
    bool,
    np.bool_,
    str,
    bytes,
    bytearray,
    memoryview,
    complex,
    np.complexfloating,
)


def _coerce_real_scalar(
    value: Any,
    error_message: str,
    *,
    scalar_error_message: Optional[str] = None,
) -> float:
    """Coerce a real scalar (or 0-d numeric array/tensor) to Python ``float``.

    Rejects booleans, strings, bytes-like objects, complex numbers, non-0d
    arrays, and non-numeric 0-d arrays/tensors with ``ValueError``.
    """
    if isinstance(value, _REJECTED_SCALAR_TYPES):
        raise ValueError(error_message)
    if isinstance(value, np.ma.MaskedArray) and np.ma.is_masked(value):
        raise ValueError(error_message)
    ndim = getattr(value, "ndim", None)
    if ndim is not None:
        if ndim != 0:
            raise ValueError(scalar_error_message or error_message)
        dtype = getattr(value, "dtype", None)
        kind = getattr(dtype, "kind", None)
        if kind is not None:
            if kind not in ("i", "u", "f"):
                raise ValueError(error_message)
        elif dtype is not None:
            dtype_str = str(dtype).lower()
            if "bool" in dtype_str or "complex" in dtype_str:
                raise ValueError(error_message)
        try:
            value = value.item()
        except Exception as exc:
            raise ValueError(error_message) from exc
        if isinstance(value, _REJECTED_SCALAR_TYPES):
            raise ValueError(error_message)
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(error_message) from exc


def _to_numpy(x):
    """Convert *x* to a ``numpy.ndarray``.

    Handles CuPy arrays (``.get()``) and PyTorch tensors (``.cpu().numpy()``).
    """
    if _is_cupy_like(x):
        return x.get()
    if hasattr(x, "cpu") and hasattr(x, "numpy"):
        return x.detach().cpu().numpy() if hasattr(x, 'detach') else x.cpu().numpy()
    return np.asarray(x)


def _to_float_scalar(x: Any) -> float:
    """Extract a Python ``float`` from a backend array scalar."""
    if hasattr(x, "item"):
        return float(x.item())
    return float(x)


def _is_pandas_object(value: Any) -> bool:
    """Return True if *value* (or any class in its MRO) belongs to pandas."""
    for cls in type(value).__mro__:
        mod = getattr(cls, "__module__", None)
        if isinstance(mod, str) and (mod == "pandas" or mod.startswith("pandas.")):
            return True
    return False


def _is_complex_array(value: Any) -> bool:
    """Return whether an array-like value has a complex dtype without casting."""
    is_complex = getattr(value, "is_complex", None)
    if callable(is_complex):
        return bool(is_complex())
    dtype = getattr(value, "dtype", None)
    if getattr(dtype, "kind", None) == "c":
        return True
    dtypes = getattr(value, "dtypes", None)
    if dtypes is not None:
        try:
            for col_dtype in dtypes:
                if getattr(col_dtype, "kind", None) == "c":
                    return True
        except TypeError:
            if getattr(dtypes, "kind", None) == "c":
                return True
    if _cupy_dev(value) is not None or _torch_dev(value) is not None:
        return False
    if _is_pandas_object(value) and hasattr(value, "to_numpy"):
        try:
            arr = value.to_numpy()
        except Exception:
            arr = None
        if arr is not None:
            if arr.dtype.kind == "c":
                return True
            if arr.dtype.kind == "O":
                return any(
                    isinstance(v, (complex, np.complexfloating)) for v in arr.flat
                )
            return False
    if np.iscomplexobj(value):
        return True
    if isinstance(value, np.ndarray) and value.dtype.kind == "O":
        return any(
            isinstance(v, (complex, np.complexfloating)) for v in value.flat
        )
    return False


def _require_real_array(value: Any, name: str) -> None:
    """Reject complex public inputs before any real-dtype normalization."""
    if value is not None and _is_complex_array(value):
        raise ValueError(f"{name} must be real-valued")


def _normalize_integer_codes(
    value: Any,
    *,
    xp: Any,
    ref_arr: Any,
    expected_size: Optional[int] = None,
    name: str = "labels",
):
    """Validate and convert backend-native integer codes without truncation.

    Floating inputs must be finite and exactly integral. Unsigned values are
    checked before the signed-int64 cast, including host ``uint64`` inputs for
    Torch versions that cannot construct such tensors directly.
    """
    if _is_complex_array(value):
        raise ValueError(f"{name} must contain numeric integer-valued codes")

    is_torch = getattr(xp, "__name__", "") == "torch"
    candidate = value
    if is_torch and not xp.is_tensor(candidate):
        try:
            host = np.asarray(candidate)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{name} must contain numeric integer-valued codes within int64 range"
            ) from exc
        if host.dtype.kind == "u":
            if np.any(host > np.iinfo(np.int64).max):
                raise ValueError(
                    f"{name} must contain integer-valued codes within int64 range"
                )
            candidate = host.astype(np.int64, copy=False)

    try:
        raw = xp_asarray(candidate, xp=xp, ref_arr=ref_arr)
    except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
        raise ValueError(
            f"{name} must contain numeric integer-valued codes within int64 range"
        ) from exc

    if getattr(raw, "ndim", None) != 1 or (
        expected_size is not None and int(raw.shape[0]) != int(expected_size)
    ):
        raise ValueError(f"{name} must have shape (n_samples,)")

    if is_torch:
        if raw.is_complex():
            raise ValueError(f"{name} must contain numeric integer-valued codes")
        if raw.is_floating_point():
            invalid = (
                ~xp.isfinite(raw)
                | (raw != xp.round(raw))
                | (raw < -float(1 << 63))
                | (raw >= float(1 << 63))
            )
            if bool(xp.any(invalid).item()):
                raise ValueError(
                    f"{name} must contain finite integer-valued codes within int64 range"
                )
        elif str(raw.dtype).rsplit(".", 1)[-1].startswith("uint") and bool(
            xp.any(raw > (1 << 63) - 1).item()
        ):
            raise ValueError(
                f"{name} must contain integer-valued codes within int64 range"
            )
        return raw.to(dtype=xp.int64)

    kind = getattr(raw.dtype, "kind", None)
    if kind is None or kind not in "biuf":
        raise ValueError(f"{name} must contain numeric integer-valued codes")
    if kind == "f":
        invalid = (
            ~xp.isfinite(raw)
            | (raw != xp.rint(raw))
            | (raw < -float(1 << 63))
            | (raw >= float(1 << 63))
        )
        if bool(xp.any(invalid).item()):
            raise ValueError(
                f"{name} must contain finite integer-valued codes within int64 range"
            )
    elif kind == "u" and bool(xp.any(raw > (1 << 63) - 1).item()):
        raise ValueError(
            f"{name} must contain integer-valued codes within int64 range"
        )
    return raw.astype(xp.int64, copy=False)


def scatter_add_1d(target, indices, values):
    """Scatter-add 1D values to target array at given indices.

    Works across NumPy, CuPy, and PyTorch.
    Returns a new array with values added at specified indices.
    """
    if hasattr(target, 'scatter_add_'):  # torch
        result = target.clone()
        result.scatter_add_(0, indices.long(), values)
        return result
    elif hasattr(target, 'get'):  # cupy
        from cupyx import scatter_add as cp_scatter_add
        result = target.copy()
        cp_scatter_add(result, indices, values)
        return result
    else:  # numpy
        result = target.copy()
        np.add.at(result, np.asarray(indices), np.asarray(values))
        return result


def scatter_add_2d(target, indices, values):
    """Scatter-add 2D values to target rows at given indices.

    For each (index, value) pair, adds value to target[index].
    Works across NumPy, CuPy, and PyTorch.

    Parameters
    ----------
    target : array, shape (n, d)
        Target array to scatter into.
    indices : int array, shape (m,)
        Row indices to add to.
    values : array, shape (m, d)
        Values to add.

    Returns
    -------
    result : array, shape (n, d)
        New array with values scattered into rows.
    """
    n = target.shape[0]
    ndim = values.shape[1] if len(values.shape) > 1 else 1

    if hasattr(target, 'scatter_add_'):  # torch
        import torch
        result = torch.zeros_like(target)
        idx = indices.long().unsqueeze(1).expand_as(values)
        result.scatter_add_(0, idx, values)
        return result
    elif hasattr(target, 'get'):  # cupy
        import cupy as cp
        from cupyx import scatter_add as cp_scatter_add
        result = cp.zeros_like(target)
        if ndim > 1:
            for d in range(ndim):
                cp_scatter_add(result[:, d], indices.astype(cp.int32), values[:, d])
        else:
            cp_scatter_add(result.ravel(), indices.astype(cp.int32), values.ravel())
        return result
    else:  # numpy - use bincount (fast C implementation)
        result = np.zeros_like(target)
        idx_np = np.asarray(indices, dtype=np.intp)
        if ndim > 1:
            for d in range(ndim):
                result[:, d] = np.bincount(idx_np, weights=np.asarray(values[:, d]), minlength=n)
        else:
            result = np.bincount(idx_np, weights=np.asarray(values), minlength=n).reshape(-1, 1)
        return result


def _get_torch_device_str() -> str:
    """Return ``'cuda'`` if PyTorch CUDA is available, else ``'cpu'``."""
    try:
        torch = _require_torch()

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
    except Exception as e:
        import warnings
        warnings.warn(f"torch.cuda.is_available() failed, falling back to CPU: {e}")
        return "cpu"


def _torch_on_target_device(tensor, device: Optional[str]) -> bool:
    """Return True when a torch tensor is already on the requested device."""
    if device is None:
        return True
    device = str(device)
    tensor_device = str(getattr(tensor, "device", ""))
    # "cuda" means any CUDA device; "cuda:0", "cuda:1" etc. require exact match
    if device == "cuda":
        return getattr(tensor, "device", None).type == "cuda"
    return tensor_device == device


def _move_torch_tensor(tensor, device: Optional[str] = None, dtype=None, pin_memory: bool = False):
    """Move/cast a torch tensor, using pinned non-blocking H2D when useful."""
    torch = _require_torch()

    if dtype is not None and not isinstance(dtype, torch.dtype):
        try:
            dtype = getattr(torch, np.dtype(dtype).name)
        except Exception:
            pass

    target = device or _get_torch_device_str()
    needs_move = not _torch_on_target_device(tensor, target)
    needs_dtype = dtype is not None and tensor.dtype != dtype
    if not needs_move and not needs_dtype:
        return tensor

    if pin_memory and str(target).startswith("cuda") and tensor.device.type == "cpu":
        try:
            pinned = tensor.pin_memory() if not tensor.is_pinned() else tensor
            kwargs = {"device": target, "non_blocking": True}
            if dtype is not None:
                kwargs["dtype"] = dtype
            return pinned.to(**kwargs)
        except Exception:
            pass

    kwargs = {}
    if device is not None:
        kwargs["device"] = target
    if dtype is not None:
        kwargs["dtype"] = dtype
    return tensor.to(**kwargs) if kwargs else tensor


def _numpy_to_torch_tensor(x, device: Optional[str] = None, dtype=None, pin_memory: bool = False):
    """Convert NumPy-like input to torch, preserving contiguous fast paths."""
    torch = _require_torch()

    arr = np.asarray(x)
    if not arr.flags["C_CONTIGUOUS"]:
        arr = np.ascontiguousarray(arr)
    tensor = torch.from_numpy(arr)
    return _move_torch_tensor(tensor, device=device, dtype=dtype, pin_memory=pin_memory)


def _cupy_to_torch_dlpack(x, device: Optional[str] = None):
    """Convert a CuPy array to torch through DLPack, returning None if unsupported."""
    try:
        import cupy as cp
        torch = _require_torch()

        if not isinstance(x, cp.ndarray):
            return None
        try:
            tensor = torch.utils.dlpack.from_dlpack(x)
        except TypeError:
            tensor = torch.utils.dlpack.from_dlpack(x.toDlpack())
        return _move_torch_tensor(tensor, device=device)
    except Exception:
        return None


def _torch_to_cupy_dlpack(x):
    """Convert a CUDA torch tensor to CuPy through DLPack, returning None if unsupported."""
    try:
        import cupy as cp
        torch = _require_torch()

        if not isinstance(x, torch.Tensor) or not x.is_cuda:
            return None
        tensor = x.detach()
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        try:
            return cp.from_dlpack(tensor)
        except Exception:
            return cp.fromDlpack(torch.utils.dlpack.to_dlpack(tensor))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Device-aware array creation helpers
# ---------------------------------------------------------------------------

# CuPy ``ufunc.at`` / ``cupyx.scatter_max`` begin corrupting float64
# magnitudes somewhere between 1e7 and 1e100 on CuPy 13.6.  Magnitudes at or
# below this bound keep the native GPU scatter; anything larger must use the
# sequential host fallback.
_CUPY_UFUNC_AT_SAFE_MAX = 1.0e6


def _torch_dev(arr):
    """Extract device from a torch tensor, or ``None`` for non-torch arrays."""
    try:
        torch = _require_torch()
        if isinstance(arr, torch.Tensor):
            return arr.device
    except (ImportError, AttributeError):
        pass
    return None


def _cupy_dev(arr):
    """Extract a CuPy device by duck type without importing CuPy eagerly."""
    if arr is None or not hasattr(arr, "device"):
        return None
    for cls in type(arr).__mro__:
        mod = getattr(cls, "__module__", None)
        if isinstance(mod, str) and (mod == "cupy" or mod.startswith("cupy.")):
            return arr.device
    return None


def _cupy_dev_ctx(cupy_dev):
    """Return a context manager for *cupy_dev*, falling back to ``nullcontext()``."""
    if cupy_dev is not None:
        cls = type(cupy_dev)
        if (
            getattr(cls, "__enter__", None) is not None
            and getattr(cls, "__exit__", None) is not None
            and callable(getattr(cupy_dev, "__enter__", None))
            and callable(getattr(cupy_dev, "__exit__", None))
        ):
            return cupy_dev
    return nullcontext()


def _array_content_token(
    x: Any,
    *,
    max_elements: int = 10_000_000,
    chunk_elements: int = 262_144,
) -> Optional[tuple[Any, ...]]:
    """Build a full-content, device-aware cache token for an array-like input.

    Returns ``("none",)`` for ``None``, a canonical tuple containing backend,
    device (when applicable), shape, dtype, and a 32-byte BLAKE2b digest for
    supported arrays within *max_elements*, or ``None`` to bypass caching for
    masked, object-dtype, non-strided, oversized, or non-byte-hashable inputs.
    """
    if x is None:
        return ("none",)

    if isinstance(x, np.ma.MaskedArray):
        return None

    max_elems = int(max_elements)
    chunk_elems = max(1, int(chunk_elements))

    # CuPy arrays: detect without importing CuPy eagerly.
    cupy_dev = _cupy_dev(x)
    if cupy_dev is not None:
        import cupy as cp

        if isinstance(x, cp.ndarray):
            if x.dtype.fields is not None or x.dtype.kind not in "biufcmMSU":
                return None
            size = int(x.size)
            if size > max_elems:
                return None
            shape = tuple(int(v) for v in x.shape)
            dtype_str = x.dtype.str
            dev_id = f"cuda:{int(cupy_dev.id)}"
            hasher = hashlib.blake2b(digest_size=32)
            with _cupy_dev_ctx(cupy_dev):
                if size == 0:
                    pass
                elif x.ndim == 0:
                    hasher.update(np.ascontiguousarray(cp.asnumpy(x)).tobytes())
                else:
                    n_rows = int(x.shape[0])
                    row_elems = max(1, size // max(1, n_rows))
                    rows_per_chunk = max(1, chunk_elems // row_elems)
                    for start in range(0, n_rows, rows_per_chunk):
                        chunk_np = np.ascontiguousarray(
                            cp.asnumpy(x[start : start + rows_per_chunk])
                        )
                        hasher.update(chunk_np.tobytes())
            return ("cupy", dev_id, shape, dtype_str, hasher.hexdigest())

    # PyTorch tensors: detect via MRO without importing Torch eagerly.
    if any(
        isinstance(getattr(cls, "__module__", None), str)
        and (cls.__module__ == "torch" or cls.__module__.startswith("torch."))
        for cls in type(x).__mro__
    ):
        torch = _ensure_torch()
        if torch is not None and isinstance(x, torch.Tensor):
            if (
                getattr(x, "layout", torch.strided) != torch.strided
                or getattr(x, "is_nested", False)
                or getattr(getattr(x, "device", None), "type", "") == "meta"
            ):
                return None
            try:
                size = int(x.numel())
                shape = tuple(int(v) for v in x.shape)
            except (TypeError, RuntimeError, NotImplementedError):
                return None
            if size > max_elems:
                return None
            dtype_str = str(x.dtype)
            dev_str = str(x.device)
            hasher = hashlib.blake2b(digest_size=32)

            def _update_torch_chunk(chunk) -> bool:
                try:
                    part = chunk.detach()
                    if hasattr(part, "resolve_neg"):
                        part = part.resolve_neg()
                    if hasattr(part, "resolve_conj"):
                        part = part.resolve_conj()
                    cpu_part = part.contiguous().cpu()
                except (TypeError, RuntimeError, NotImplementedError):
                    return False
                try:
                    raw = cpu_part.numpy().tobytes()
                except (TypeError, RuntimeError):
                    try:
                        raw = cpu_part.reshape(-1).view(torch.uint8).numpy().tobytes()
                    except (TypeError, RuntimeError):
                        return False
                hasher.update(raw)
                return True

            if size == 0:
                pass
            elif x.ndim == 0:
                if not _update_torch_chunk(x):
                    return None
            else:
                n_rows = int(x.shape[0])
                row_elems = max(1, size // max(1, n_rows))
                rows_per_chunk = max(1, chunk_elems // row_elems)
                for start in range(0, n_rows, rows_per_chunk):
                    if not _update_torch_chunk(x[start : start + rows_per_chunk]):
                        return None
            return ("torch", dev_str, shape, dtype_str, hasher.hexdigest())

    # NumPy / array-like fallback (preserves original dtype without casting).
    try:
        arr = np.asarray(x)
    except Exception:
        return None
    if isinstance(arr, np.ma.MaskedArray):
        return None
    if arr.dtype.hasobject or arr.dtype.fields is not None or arr.dtype.kind not in "biufcmMSU":
        return None
    size = int(arr.size)
    if size > max_elems:
        return None

    shape = tuple(int(v) for v in arr.shape)
    dtype_str = arr.dtype.str
    hasher = hashlib.blake2b(digest_size=32)
    if size == 0:
        pass
    elif arr.ndim == 0:
        hasher.update(np.ascontiguousarray(arr).tobytes())
    else:
        n_rows = int(arr.shape[0])
        row_elems = max(1, size // max(1, n_rows))
        rows_per_chunk = max(1, chunk_elems // row_elems)
        for start in range(0, n_rows, rows_per_chunk):
            chunk_np = np.ascontiguousarray(arr[start : start + rows_per_chunk])
            hasher.update(chunk_np.tobytes())
    return ("numpy", shape, dtype_str, hasher.hexdigest())


def xp_zeros(shape, dtype, xp, ref_arr=None):
    """Device-aware ``xp.zeros``.  *ref_arr* provides the target device."""
    dev = _torch_dev(ref_arr) if ref_arr is not None else None
    if dev is not None:
        return xp.zeros(shape, dtype=dtype, device=dev)
    cupy_dev = _cupy_dev(ref_arr)
    if cupy_dev is not None:
        with _cupy_dev_ctx(cupy_dev):
            return xp.zeros(shape, dtype=dtype)
    return xp.zeros(shape, dtype=dtype)


def xp_eye(n, dtype, xp, ref_arr=None):
    """Device-aware ``xp.eye``.  *ref_arr* provides the target device."""
    dev = _torch_dev(ref_arr) if ref_arr is not None else None
    if dev is not None:
        return xp.eye(n, dtype=dtype, device=dev)
    cupy_dev = _cupy_dev(ref_arr)
    if cupy_dev is not None:
        with _cupy_dev_ctx(cupy_dev):
            return xp.eye(n, dtype=dtype)
    return xp.eye(n, dtype=dtype)


def xp_full(shape, fill_value, dtype, xp, ref_arr=None):
    """Device-aware ``xp.full`` with int→tuple normalisation."""
    if isinstance(shape, int):
        shape = (shape,)
    dev = _torch_dev(ref_arr) if ref_arr is not None else None
    if dev is not None:
        return xp.full(shape, fill_value, dtype=dtype, device=dev)
    cupy_dev = _cupy_dev(ref_arr)
    if cupy_dev is not None:
        with _cupy_dev_ctx(cupy_dev):
            return xp.full(shape, fill_value, dtype=dtype)
    return xp.full(shape, fill_value, dtype=dtype)


def _np_dtype_to_torch(dtype):
    """Convert a numpy dtype to the equivalent torch dtype."""
    torch = _require_torch()
    _MAP = {
        'float32': torch.float32,
        'float64': torch.float64,
        'float16': torch.float16,
        'int32': torch.int32,
        'int64': torch.int64,
        'int16': torch.int16,
        'int8': torch.int8,
        'uint8': torch.uint8,
        'bool': torch.bool,
    }
    key = str(np.dtype(dtype)).split('.')[-1]
    result = _MAP.get(key)
    if result is None:
        import warnings
        warnings.warn(f"Unknown numpy dtype '{dtype}' for torch conversion, falling back to float64", stacklevel=2)
        return torch.float64
    return result


def _torch_dtype_to_np(dtype):
    """Convert a torch dtype to the equivalent numpy dtype."""
    torch = _require_torch()
    _MAP = {
        torch.float32: np.dtype('float32'),
        torch.float64: np.dtype('float64'),
        torch.float16: np.dtype('float16'),
        torch.int32: np.dtype('int32'),
        torch.int64: np.dtype('int64'),
        torch.int16: np.dtype('int16'),
        torch.int8: np.dtype('int8'),
        torch.uint8: np.dtype('uint8'),
        torch.bool: np.dtype('bool'),
    }
    return _MAP.get(dtype, np.dtype('float64'))


def xp_astype(arr, dtype, xp=None):
    """Backend-safe type cast (``.to()`` for torch, ``.astype()`` otherwise).

    Note: ``xp`` parameter is unused — backend is detected from ``arr`` directly.
    Kept for backward compatibility with existing callers.
    """
    if _torch_dev(arr) is not None:
        torch = _require_torch()
        if not isinstance(dtype, torch.dtype):
            dtype = _np_dtype_to_torch(dtype)
        return arr.to(dtype)
    return arr.astype(dtype)


def xp_asarray(data, dtype=None, xp=None, ref_arr=None):
    """Device-aware ``xp.asarray``.  *ref_arr* provides the target device."""
    dev = _torch_dev(ref_arr) if ref_arr is not None else None
    # Convert numpy dtype to torch dtype for torch backend compatibility
    if dev is not None and dtype is not None:
        torch = _require_torch()
        if not isinstance(dtype, torch.dtype):
            dtype = _np_dtype_to_torch(dtype)
    if dev is not None and getattr(xp, '__name__', '') == 'torch':
        kwargs = {'device': dev}
        if dtype is not None:
            kwargs['dtype'] = dtype
        return xp.asarray(data, **kwargs)
    cupy_dev = _cupy_dev(ref_arr)
    if cupy_dev is not None:
        with _cupy_dev_ctx(cupy_dev):
            return (
                xp.asarray(data, dtype=dtype)
                if dtype is not None
                else xp.asarray(data)
            )
    if dtype is not None:
        return xp.asarray(data, dtype=dtype)
    return xp.asarray(data)


def xp_empty(shape, dtype, xp, ref_arr=None):
    """Device-aware ``xp.empty``.  *ref_arr* provides the target device."""
    dev = _torch_dev(ref_arr) if ref_arr is not None else None
    if dev is not None:
        return xp.empty(shape, dtype=dtype, device=dev)
    cupy_dev = _cupy_dev(ref_arr)
    if cupy_dev is not None:
        with _cupy_dev_ctx(cupy_dev):
            return xp.empty(shape, dtype=dtype)
    return xp.empty(shape, dtype=dtype)


def xp_arange(start, stop=None, dtype=None, xp=None, ref_arr=None):
    """Device-aware ``xp.arange``.  *ref_arr* provides the target device.

    Supports both single-argument ``xp_arange(n, ...)`` and range-form
    ``xp_arange(start, stop, ...)`` calls.  Keyword callers may use
    ``xp_arange(n, xp=xp, ref_arr=ref)`` as before.
    """
    args = (start,) if stop is None else (start, stop)
    dev = _torch_dev(ref_arr) if ref_arr is not None else None
    if dev is not None:
        kwargs = {'device': dev}
        if dtype is not None:
            kwargs['dtype'] = dtype
        return xp.arange(*args, **kwargs)
    cupy_dev = _cupy_dev(ref_arr)
    if cupy_dev is not None:
        with _cupy_dev_ctx(cupy_dev):
            if dtype is not None:
                return xp.arange(*args, dtype=dtype)
            return xp.arange(*args)
    if dtype is not None:
        return xp.arange(*args, dtype=dtype)
    return xp.arange(*args)


def xp_ones(shape, dtype, xp, ref_arr=None):
    """Device-aware ``xp.ones``.  *ref_arr* provides the target device."""
    dev = _torch_dev(ref_arr) if ref_arr is not None else None
    if dev is not None:
        return xp.ones(shape, dtype=dtype, device=dev)
    cupy_dev = _cupy_dev(ref_arr)
    if cupy_dev is not None:
        with _cupy_dev_ctx(cupy_dev):
            return xp.ones(shape, dtype=dtype)
    return xp.ones(shape, dtype=dtype)


def xp_maximum(arr, value, xp=None):
    """Element-wise maximum that works for both numpy/cupy and torch.

    Torch's ``maximum()`` requires both args to be tensors; numpy/cupy accept
    scalars.  This helper wraps *value* as needed.
    """
    if _torch_dev(arr) is not None:
        torch = _require_torch()
        if not isinstance(value, torch.Tensor):
            value = torch.tensor(value, dtype=arr.dtype, device=arr.device)
        return torch.maximum(arr, value)
    return xp.maximum(arr, value) if xp is not None else np.maximum(arr, value)


def xp_copy(arr):
    """Backend-safe copy (``.clone()`` for torch, ``.copy()`` otherwise)."""
    if _torch_dev(arr) is not None:
        return arr.clone()
    return arr.copy()


def xp_cholesky_solve(A, b, xp):
    """Solve ``A @ x = b`` via Cholesky decomposition.

    Works across numpy, cupy, and torch backends.  Handles the torch-specific
    argument difference for ``solve_triangular`` (``upper=False`` vs ``lower=True``).
    For cupy, uses general solve (no solve_triangular in cupy).
    For numpy, uses scipy.linalg.solve_triangular.
    """
    if hasattr(A, 'get'):  # CuPy: no solve_triangular, use general solve directly
        import cupyx

        with cupyx.errstate(linalg="raise"):
            return xp.linalg.solve(A, b)
    L = xp.linalg.cholesky(A)
    if _torch_dev(L) is not None:
        vector_rhs = getattr(b, "ndim", 0) == 1
        rhs = b[:, None] if vector_rhs else b
        tmp = xp.linalg.solve_triangular(L, rhs, upper=False)
        solution = xp.linalg.solve_triangular(L.T, tmp, upper=True)
        return solution[:, 0] if vector_rhs else solution
    # numpy: use scipy for solve_triangular
    from scipy.linalg import solve_triangular
    tmp = solve_triangular(L, b, lower=True)
    return solve_triangular(L.T, tmp, lower=False)


def torch_compile_supported():
    """Check if torch.compile is safe to use (CUDA Capability >= 7.0)."""
    try:
        torch = _require_torch()
        if torch.cuda.is_available():
            cap = torch.cuda.get_device_capability()
            return cap[0] >= 7
    except ImportError:
        return False  # torch not installed
    except Exception:
        pass
    return False  # Can't verify — assume not supported
