"""Shared utilities for kernel-based nonparametric estimators."""

from __future__ import annotations

import math
from typing import Any, Union

import numpy as np

from statgpu.backends._utils import (
    _cupy_asarray_on_device,
    _cupy_dev,
    _is_pandas_object,
    _require_real_array,
)

from statgpu.backends import (
    _get_torch_device_str,
    _get_xp,
    _resolve_backend,
    _to_float_scalar,
    _to_numpy,
    _torch_dev,
    xp_arange,
    xp_asarray,
    xp_astype,
    xp_empty,
    xp_eye,
    xp_full,
    xp_maximum,
    xp_ones,
    xp_zeros,
)

# Re-export for backward compatibility
__all__ = [
    "_auto_backend_from_device",
    "_as_points_2d",
    "_as_samples_2d",
    "_bandwidth_factor",
    "_bandwidth_factor_1d_nrd",
    "_effective_sample_size",
    "_get_xp",
    "_kernel_values_from_quad",
    "_normalize_kernel_name",
    "_normalize_regression_name",
    "_normalize_weights",
    "_resolve_backend",
    "_stable_inv_and_det",
    "_to_float_scalar",
    "_to_numpy",
    "_weighted_covariance",
]


def _torch_device_from_data(data) -> str:
    """Extract device string from a torch tensor, or return 'cpu' for others."""
    try:
        import torch
        if isinstance(data, torch.Tensor):
            return str(data.device)
    except (ImportError, AttributeError):
        pass
    return "cpu"


def _auto_backend_from_device(device: str, prefer_torch: bool = False) -> str:
    raw = device.value if hasattr(device, "value") else device
    d = str(raw).strip().lower()
    if d in ("numpy", "cpu"):
        return "numpy"
    if d == "torch":
        try:
            import torch
            if torch.cuda.is_available():
                return "torch"
        except Exception:
            pass
        raise RuntimeError(
            "device='torch' requires torch.cuda.is_available() to be True; "
            "no CPU fallback is performed. Use device='auto' for automatic selection."
        )
    if d in ("cuda", "gpu"):
        if prefer_torch:
            try:
                import torch
                if torch.cuda.is_available():
                    return "torch"
            except Exception:
                pass
            raise RuntimeError(
                f"device='{device}' requires a working torch CUDA backend; "
                "no CPU fallback is performed. Use device='auto' for automatic selection."
            )
        try:
            import cupy as cp
            if int(cp.cuda.runtime.getDeviceCount()) > 0:
                return "cupy"
        except Exception:
            pass
        raise RuntimeError(
            f"device='{device}' requires a working cupy CUDA backend; "
            "no CPU or Torch fallback is performed. Use device='auto' for automatic selection."
        )
    if d != "auto":
        raise ValueError(f"Unsupported device: {device!r}")
    # Default ('auto'): prefer CuPy, then Torch CUDA, then NumPy
    try:
        import cupy as cp
        if int(cp.cuda.runtime.getDeviceCount()) > 0:
            return "cupy"
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            return "torch"
    except Exception:
        pass
    return "numpy"


def _normalize_kernel_name(kernel: str) -> str:
    name = str(kernel).strip().lower()
    aliases = {
        "gaussian": "gaussian",
        "normal": "gaussian",
        "rectangular": "rectangular",
        "uniform": "rectangular",
        "box": "rectangular",
        "triangular": "triangular",
        "epanechnikov": "epanechnikov",
        "epa": "epanechnikov",
        "biweight": "biweight",
        "quartic": "biweight",
        "triweight": "triweight",
        "cosine": "cosine",
        "optcosine": "optcosine",
    }
    normalized = aliases.get(name)
    if normalized is None:
        raise ValueError(
            "kernel must be one of: 'gaussian', 'rectangular', 'triangular', "
            "'epanechnikov', 'biweight', 'triweight', 'cosine', 'optcosine'"
        )
    return normalized


def _normalize_regression_name(regression: str) -> str:
    name = str(regression).strip().lower()
    aliases = {
        "nw": "nw",
        "nadaraya_watson": "nw",
        "nadaraya-watson": "nw",
        "local_linear": "local_linear",
        "local-linear": "local_linear",
        "ll": "local_linear",
    }
    normalized = aliases.get(name)
    if normalized is None:
        raise ValueError(
            "regression must be one of: 'nw', 'nadaraya_watson', 'local_linear', 'll'"
        )
    return normalized


def _kernel_values_from_quad(quad, kernel_name: str, xp):
    if kernel_name == "gaussian":
        return xp.exp(-0.5 * quad)

    support_mask = quad <= 1.0
    if kernel_name == "rectangular":
        return xp_astype(support_mask, xp.float64, xp)

    if kernel_name == "triangular":
        return xp_maximum(1.0 - xp.sqrt(xp_maximum(quad, 0.0, xp)), 0.0, xp)

    one_minus_quad = xp_maximum(1.0 - quad, 0.0, xp)
    if kernel_name == "epanechnikov":
        return one_minus_quad
    if kernel_name == "biweight":
        return one_minus_quad * one_minus_quad
    if kernel_name == "triweight":
        return one_minus_quad * one_minus_quad * one_minus_quad
    if kernel_name == "cosine":
        r = xp.sqrt(xp_maximum(quad, 0.0, xp))
        return xp.where(support_mask, 0.5 * (1.0 + xp.cos(math.pi * r)), 0.0)
    if kernel_name == "optcosine":
        r = xp.sqrt(xp_maximum(quad, 0.0, xp))
        return xp.where(support_mask, xp.cos(0.5 * math.pi * r), 0.0)

    raise ValueError(f"Unsupported kernel: {kernel_name}")


def _as_backend_float64(values, xp, *, ref_arr=None, name="array"):
    """Convert public inputs without exporting backend-native numeric arrays."""
    _require_real_array(values, name)
    xp_name = getattr(xp, "__name__", "")
    if xp_name == "numpy":
        if _cupy_dev(values) is not None:
            values = values.get()
        elif _torch_dev(values) is not None:
            values = values.detach().resolve_conj().resolve_neg().cpu().double().numpy()
        elif _is_pandas_object(values) and hasattr(values, "to_numpy"):
            values = values.to_numpy(dtype=np.float64)
        return np.asarray(values, dtype=np.float64)
    if xp_name == "torch":
        if _cupy_dev(values) is not None:
            from statgpu.backends._utils import _cupy_to_torch_dlpack
            target = _torch_dev(ref_arr)
            with values.device:
                import cupy as cp
                contig = cp.ascontiguousarray(values, dtype=cp.float64)
                tensor = _cupy_to_torch_dlpack(
                    contig, device=str(target) if target is not None else None
                )
            if tensor is not None:
                return tensor.to(dtype=xp.float64)
            if target is not None and target.type == "cpu":
                values = values.get()
            else:
                raise RuntimeError(
                    "Failed to convert CuPy array to Torch CUDA via DLPack without host copy"
                )
        elif _torch_dev(values) is not None:
            values = values.detach().resolve_conj().resolve_neg()
        elif _is_pandas_object(values) and hasattr(values, "to_numpy"):
            values = values.to_numpy(dtype=np.float64)
        if isinstance(values, np.ndarray) and any(stride < 0 for stride in values.strides):
            # Torch does not support wrapping a reversed NumPy view. Copy only
            # caller-provided host storage, never native accelerator arrays.
            values = values.copy()
    if xp_name == "cupy":
        source_device = _torch_dev(values)
        if source_device is not None:
            if source_device.type == "cpu":
                # CuPy cannot consume Torch CPU storage/dtypes directly. Export
                # only host tensors, resolving logical views and NumPy-unsupported
                # dtypes (e.g. bfloat16) without moving accelerator data to CPU.
                values = values.detach().resolve_conj().resolve_neg().double().numpy()
            elif source_device.type == "cuda":
                from statgpu.backends._utils import _torch_to_cupy_dlpack
                values = values.detach().resolve_conj().resolve_neg().double()
                arr = _torch_to_cupy_dlpack(values)
                if arr is not None:
                    values = arr
                else:
                    # GPU-only conversion via __cuda_array_interface__ on the
                    # tensor's own CUDA device; never roundtrip through host CPU.
                    dev_id = 0 if source_device.index is None else int(source_device.index)
                    values = _cupy_asarray_on_device(values, dev_id, dtype=xp.float64)
            # Other non-CPU Torch devices (e.g. meta) pass directly to xp.asarray
            # without calling .cpu(), .numpy(), or __array__.
        elif (
            _cupy_dev(values) is None
            and _is_pandas_object(values)
            and hasattr(values, "to_numpy")
        ):
            values = values.to_numpy(dtype=np.float64)
        target = getattr(getattr(ref_arr, "device", None), "id", None)
        if target is None and _cupy_dev(values) is not None:
            target = int(values.device.id)
        if target is not None:
            return _cupy_asarray_on_device(values, target, dtype=xp.float64)
        # A Torch input can also be the training reference. Do not pass that
        # reference to xp_asarray, which would rewrite dtype to torch.float64.
        return xp.asarray(values, dtype=xp.float64)
    return xp_asarray(values, dtype=xp.float64, xp=xp, ref_arr=ref_arr)


def _as_samples_2d(samples, xp, ref_arr=None):
    arr = _as_backend_float64(samples, xp, ref_arr=ref_arr, name="samples")
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    elif arr.ndim != 2:
        raise ValueError("samples must be 1D or 2D")

    n_samples = int(arr.shape[0])
    if n_samples < 2:
        raise ValueError("samples must contain at least 2 observations")
    if int(arr.shape[1]) < 1:
        raise ValueError("samples must contain at least one feature")
    if not bool(_to_float_scalar(xp.all(xp.isfinite(arr)))):
        raise ValueError("samples must contain only finite values")
    return arr


def _as_points_2d(points, n_features: int, xp, ref_arr=None):
    arr = _as_backend_float64(points, xp, ref_arr=ref_arr, name="points")
    if arr.ndim == 1:
        if n_features == 1:
            arr = arr.reshape(-1, 1)
        elif int(arr.shape[0]) == n_features:
            arr = arr.reshape(1, n_features)
        else:
            raise ValueError("points shape is incompatible with sample dimensionality")
    elif arr.ndim != 2:
        raise ValueError("points must be 1D or 2D")

    if int(arr.shape[1]) != int(n_features):
        raise ValueError("points feature dimension does not match samples")
    if not bool(_to_float_scalar(xp.all(xp.isfinite(arr)))):
        raise ValueError("points must contain only finite values")
    return arr


def _normalize_weights(weights, n_samples: int, xp, device: str = "cpu", ref_arr=None):
    if weights is None:
        fill_val = 1.0 / float(n_samples)
        return xp_full(n_samples, fill_val, xp.float64, xp, ref_arr=ref_arr)

    w = _as_backend_float64(weights, xp, ref_arr=ref_arr, name="weights").reshape(-1)
    if int(w.shape[0]) != int(n_samples):
        raise ValueError("weights must have the same length as samples")
    if not bool(_to_float_scalar(xp.all(xp.isfinite(w)))):
        raise ValueError("weights must contain only finite values")
    if _to_float_scalar(xp.min(w)) < 0.0:
        raise ValueError("weights must be non-negative")

    w_sum = xp.sum(w)
    w_sum_f = _to_float_scalar(w_sum)
    if not math.isfinite(w_sum_f) or w_sum_f <= 0.0:
        raise ValueError("weights must sum to a positive value")

    return w / w_sum


def _effective_sample_size(weights, xp) -> float:
    w2 = xp.sum(weights * weights)
    denom = _to_float_scalar(w2)
    if denom <= 0.0:
        raise ValueError("invalid weights: effective sample size denominator is non-positive")
    return 1.0 / denom


def _bandwidth_factor_1d_nrd(
    method: str,
    *,
    n_eff: float,
    samples_2d,
    data_cov,
    xp,
) -> float:
    method_n = str(method).strip().lower()
    if method_n not in ("nrd0", "nrd"):
        raise ValueError("method must be one of: 'nrd0', 'nrd'")

    x = np.asarray(_to_numpy(samples_2d[:, 0]), dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size < 2:
        raise ValueError("need at least 2 finite samples for 'nrd0'/'nrd' bandwidth")

    sd = float(np.std(x, ddof=1))
    q75, q25 = np.quantile(x, [0.75, 0.25])
    robust = float((q75 - q25) / 1.34)

    scale = min(sd, robust) if np.isfinite(robust) and robust > 0.0 else sd
    if (not np.isfinite(scale)) or scale <= 0.0:
        scale = float(np.std(x, ddof=0))
    if (not np.isfinite(scale)) or scale <= 0.0:
        raise ValueError("unable to compute positive scale for 'nrd0'/'nrd' bandwidth")

    coeff = 0.9 if method_n == "nrd0" else 1.06
    bw_abs = float(coeff * scale * (float(n_eff) ** (-1.0 / 5.0)))
    if (not np.isfinite(bw_abs)) or bw_abs <= 0.0:
        raise ValueError("automatic bandwidth rule produced a non-positive value")

    data_sd = math.sqrt(max(_to_float_scalar(data_cov[0, 0]), 0.0))
    if data_sd <= 0.0 or (not np.isfinite(data_sd)):
        data_sd = max(float(np.finfo(np.float64).tiny), sd)

    factor = float(bw_abs / data_sd)
    if (not np.isfinite(factor)) or factor <= 0.0:
        raise ValueError("bandwidth factor must be a finite positive scalar")
    return factor


def _bandwidth_factor(
    bandwidth: Union[str, float, int],
    *,
    n_eff: float,
    n_features: int,
) -> float:
    if isinstance(bandwidth, str):
        method = bandwidth.strip().lower()
        if method == "scott":
            factor = n_eff ** (-1.0 / (n_features + 4.0))
        elif method == "silverman":
            factor = (n_eff * (n_features + 2.0) / 4.0) ** (-1.0 / (n_features + 4.0))
        else:
            raise ValueError(
                "bandwidth must be one of: 'scott', 'silverman', 'nrd0', 'nrd', "
                "'ucv', 'bcv', 'sj', 'sj-ste', 'sj-dpi', 'cv', 'cv_ls', 'cv-nw', 'cv-ll', "
                "or a positive scalar"
            )
    else:
        factor = float(bandwidth)

    if not np.isfinite(factor) or factor <= 0.0:
        raise ValueError("bandwidth factor must be a finite positive scalar")
    return float(factor)


def _weighted_covariance(samples_2d, weights_1d, xp):
    n_features = int(samples_2d.shape[1])

    mean = xp.sum(samples_2d * weights_1d[:, None], axis=0)
    centered = samples_2d - mean

    denom = 1.0 - xp.sum(weights_1d * weights_1d)
    denom_f = _to_float_scalar(denom)
    if denom_f <= 1e-15:
        raise ValueError("effective degrees of freedom is too small for covariance estimation")

    cov = (centered.T * weights_1d[None, :]) @ centered / denom
    cov = 0.5 * (cov + cov.T)

    trace = _to_float_scalar(xp.trace(cov))
    base = trace / float(max(1, n_features)) if np.isfinite(trace) else 1.0
    jitter = max(base * 1e-12, 1e-12)
    cov = cov + jitter * xp_eye(n_features, xp.float64, xp, ref_arr=cov)
    return cov


def _stable_inv_and_det(cov, xp):
    n_features = int(cov.shape[0])
    cov_work = xp_astype(cov, xp.float64, xp)

    trace = _to_float_scalar(xp.trace(cov_work))
    base = trace / float(max(1, n_features)) if np.isfinite(trace) else 1.0
    jitter = max(base * 1e-12, 1e-12)

    last_err = None
    for _ in range(8):
        try:
            inv_cov = xp.linalg.inv(cov_work)
            det_cov = _to_float_scalar(xp.linalg.det(cov_work))
            if np.isfinite(det_cov) and det_cov > 0.0:
                return inv_cov, det_cov, cov_work
        except Exception as exc:
            last_err = exc

        cov_work = cov_work + jitter * xp_eye(n_features, xp.float64, xp, ref_arr=cov_work)
        jitter *= 10.0

    if last_err is not None:
        raise ValueError("covariance inversion failed") from last_err
    raise ValueError("covariance matrix is not positive definite")
