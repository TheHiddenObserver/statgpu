"""Unified resampling engine for bootstrap and permutation testing."""

from __future__ import annotations

from collections import UserString
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Number
from types import WrapperDescriptorType
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from statgpu.backends import get_backend, _resolve_backend, _to_float_scalar, _to_numpy, _torch_dev, xp_empty
import operator
from functools import reduce
from inspect import getattr_static


_ABSENT_CLUSTER_ATTRIBUTE = object()


def _has_custom_cluster_conversion(value):
    """Detect protocol-owned inputs without evaluating their attributes."""
    return (
        getattr_static(type(value), "__getattr__", _ABSENT_CLUSTER_ATTRIBUTE)
        is not _ABSENT_CLUSTER_ATTRIBUTE
        or not isinstance(
            getattr_static(type(value), "__getattribute__", None),
            WrapperDescriptorType,
        )
        or any(
            getattr_static(value, protocol, _ABSENT_CLUSTER_ATTRIBUTE)
            is not _ABSENT_CLUSTER_ATTRIBUTE
            for protocol in (
                "__array__", "__array_interface__", "__array_struct__",
                "__cuda_array_interface__", "__dlpack__", "__dlpack_device__",
                "__array_namespace__",
            )
        )
    )


def _is_plain_host_cluster_sequence(value):
    """Identify sequences without probing custom array/attribute protocols."""
    if isinstance(value, (np.ndarray, np.generic, Number, Mapping, str, bytes, UserString)):
        return False
    return (
        # ABC registration alone does not give an iterable NumPy's sequence
        # protocol. Require the actual length/index methods before snapshotting.
        getattr_static(type(value), "__len__", None) is not None
        and getattr_static(type(value), "__getitem__", None) is not None
        and not _has_custom_cluster_conversion(value)
    )


def _snapshot_host_cluster_sequence(value, active=None, *, scalar_leaves, path=()):
    """Read ordinary sequences once, retaining scalar and nested-array types."""
    if not _is_plain_host_cluster_sequence(value):
        if not isinstance(
            value, (np.ndarray, np.generic, Number, str, bytes, UserString)
        ) and _has_custom_cluster_conversion(value):
            # NumPy owns conversion of leaves inside a host sequence. Retain
            # that one dtype-inferred result so missing numeric labels are
            # checked before string siblings can promote them to literal IDs.
            # Do not use backend .get()/.cpu() hooks or coerce to object dtype.
            converted = np.asarray(value)
            if converted.ndim == 0:
                # A 0-D protocol result supplies dtype discovery, but NumPy
                # packs the original scalar using the final promoted dtype
                # (for example __float__ or __str__). Retain that distinction
                # without calling the custom array protocol a second time.
                scalar_leaves.append((path, value))
                return np.zeros((), dtype=converted.dtype)
            return converted
        return value
    # Homogeneous buffers retain their exact dtype/shape and do not require
    # Python iteration (multidimensional memoryviews cannot be iterated).
    try:
        buffer = memoryview(value)
    except TypeError:
        pass
    else:
        return np.asarray(buffer)

    # NumPy requires a usable sequence length. Iteration alone must not make a
    # previously unsupported object newly acceptable.
    len(value)
    active = set() if active is None else active
    identity = id(value)
    if identity in active:
        raise ValueError("clusters must be a non-cyclic sequence of row labels")
    active.add(identity)
    try:
        return [
            _snapshot_host_cluster_sequence(
                item, active, scalar_leaves=scalar_leaves, path=path + (index,)
            )
            for index, item in enumerate(value)
        ]
    finally:
        active.remove(identity)


def _has_masked_cluster_value(value):
    if not isinstance(value, np.ma.MaskedArray):
        return False
    mask = np.ma.getmask(value)
    # Structured labels have one mask field per record field, possibly with
    # nested records or subarrays. Reduce those booleans rather than asking
    # NumPy to cast the structured mask itself to a scalar boolean. Ordinary
    # boolean masks retain their direct array reduction without a Python walk.
    if mask.dtype.names is not None:
        mask = np.ma.flatten_mask(mask)
    return bool(np.any(mask))


def _validate_cluster_snapshot_missing(value):
    """Check retained ordinary values without coercing custom array leaves."""
    if _has_masked_cluster_value(value):
        raise ValueError("missing cluster label")
    if isinstance(value, list):
        for item in value:
            _validate_cluster_snapshot_missing(item)
        return
    if isinstance(value, np.ndarray):
        for item in np.asarray(value).flat:
            _validate_cluster_snapshot_missing(item)
        return
    if value is None:
        raise ValueError("missing cluster label")
    if not isinstance(value, (np.generic, Number, str, bytes, UserString)):
        if _has_custom_cluster_conversion(value):
            # The normal dtype-inferred conversion owns these values, even
            # inside an ordinary sequence. Do not request an object conversion
            # just for validation or evaluate a custom array comparison here.
            return
    if bool(value != value):
        raise ValueError("missing cluster label")


def _validate_cluster_labels_before_cast(clusters, *, label_name: str = "clusters"):
    """Reject missing host labels and return their reusable conversion input.

    Ordinary host sequences are snapshotted once so validation and backend
    conversion cannot consume different states of the original sequence.
    Native arrays and custom conversion protocols retain their existing path.
    Already-stringified labels remain literal IDs.
    """
    missing_msg = f"{label_name} must contain one nonmissing label per row"
    # Backend conversion owns top-level .get() and .detach().cpu().numpy()
    # inputs, including present-but-invalid attributes. Do not execute them or
    # replace their result/error with sequence iteration. These hooks do not
    # apply to nested sequences, which NumPy converts through its own protocols.
    if any(
        getattr_static(clusters, protocol, _ABSENT_CLUSTER_ATTRIBUTE)
        is not _ABSENT_CLUSTER_ATTRIBUTE
        for protocol in ("get", "cpu")
    ):
        return clusters
    snapshot = None
    scalar_leaves = []
    if isinstance(clusters, np.ndarray):
        if _has_masked_cluster_value(clusters):
            raise ValueError(missing_msg)
        if clusters.dtype.kind != "O":
            return clusters
        labels = clusters
    elif _is_plain_host_cluster_sequence(clusters):
        try:
            snapshot = _snapshot_host_cluster_sequence(clusters, scalar_leaves=scalar_leaves)
        except ValueError as exc:
            if label_name != "clusters" and "non-cyclic sequence" in str(exc):
                raise ValueError(
                    f"{label_name} must be a non-cyclic sequence of row labels"
                ) from exc
            raise
    else:
        return clusters
    try:
        if snapshot is not None:
            _validate_cluster_snapshot_missing(snapshot)
        elif any(
            label is None or _has_masked_cluster_value(label) or bool(label != label)
            for label in labels.flat
        ):
            raise ValueError("missing cluster label")
    except (TypeError, ValueError) as exc:
        # pandas.NA has ambiguous truth, while NaN/NaT are not self-equal.
        raise ValueError(missing_msg) from exc
    # Infer from the retained raw values, rather than labels.tolist(): object
    # coercion can widen nested float32 scalars and change mixed string IDs.
    if snapshot is None:
        return clusters
    converted = np.asarray(snapshot)
    for path, original in scalar_leaves:
        converted[path] = original
    if scalar_leaves:
        try:
            _validate_cluster_snapshot_missing(converted)
        except (TypeError, ValueError) as exc:
            raise ValueError(missing_msg) from exc
    return converted


def _count_elts(arr):
    """Return total number of elements (works across numpy, cupy, torch)."""
    return reduce(operator.mul, arr.shape, 1)


def _coerce_sample_value(x, backend):
    """Convert statistic output to a scalar array value for samples without forcing host sync."""
    try:
        x_arr = backend.asarray(x)
    except Exception:
        return float(x)

    if x_arr.ndim != 0:
        raise ValueError("statistic must return a scalar value")
    return backend.astype(x_arr, backend.float64)


def _coerce_vectorized_values(values, expected_size: int, backend):
    """Normalize vectorized statistic output to a 1D float64 array or return None."""
    try:
        arr = backend.asarray(values)
    except Exception:
        return None

    if arr.ndim == 0:
        return None

    if arr.ndim != 1:
        if _count_elts(arr) != int(expected_size):
            return None
        arr = arr.reshape(-1)

    if int(arr.shape[0]) != int(expected_size):
        return None

    return backend.astype(arr, backend.float64)


def _try_vectorized_statistic(statistic, expected_size: int, backend, *args):
    """Try vectorized statistic call and return normalized output when compatible."""
    try:
        out = statistic(*args)
    except Exception:
        return None
    return _coerce_vectorized_values(out, expected_size, backend)


def _validate_fastpath_hint(statistic_hint: Optional[str]) -> Optional[str]:
    if statistic_hint is None:
        return None
    hint = str(statistic_hint).strip().lower()
    if hint in ("", "none"):
        return None
    allowed = {"mean", "pearson_corr"}
    if hint not in allowed:
        raise ValueError("statistic_hint must be one of: None, 'mean', 'pearson_corr'")
    return hint


def _mean_batch_stat(samples_batch, backend, *, batched: bool = True):
    """Compute overall float64 mean per resample across all non-batch axes."""
    if batched:
        flat = samples_batch.reshape(int(samples_batch.shape[0]), -1)
    else:
        flat = samples_batch.reshape(-1)
    return backend.xp.mean(flat, axis=-1, dtype=backend.float64)


def _select_single_feature_vector(X, backend):
    X_arr = backend.asarray(X)
    if X_arr.ndim == 1:
        return backend.astype(X_arr, backend.float64)
    if X_arr.ndim == 2 and int(X_arr.shape[1]) == 1:
        return backend.astype(X_arr[:, 0], backend.float64)
    raise ValueError("statistic_hint='pearson_corr' requires X with shape (n,) or (n, 1)")


def _pearson_corr_with_y_batch(x_vec, y_batch, backend):
    x = backend.asarray(x_vec, dtype=backend.float64).reshape(-1)
    y = backend.asarray(y_batch, dtype=backend.float64)

    x_centered = x - backend.xp.mean(x)
    x_norm_sq = backend.xp.sum(x_centered * x_centered)

    if y.ndim == 1:
        y_centered = y - backend.xp.mean(y)
        denom = backend.xp.sqrt(x_norm_sq * backend.xp.sum(y_centered * y_centered))
        denom_safe = backend.xp.where(denom > 0.0, denom, backend.xp.inf)
        numer = backend.xp.sum(y_centered * x_centered)
        return numer / denom_safe

    if y.ndim != 2:
        raise ValueError("y must be 1D or 2D batch matrix for pearson_corr fastpath")

    y_centered = y - backend.xp.mean(y, axis=1, keepdims=True)
    y_norm_sq = backend.xp.sum(y_centered * y_centered, axis=1)
    denom = backend.xp.sqrt(x_norm_sq * y_norm_sq)
    denom_safe = backend.xp.where(denom > 0.0, denom, backend.xp.inf)
    numer = backend.xp.sum(y_centered * x_centered.reshape(1, -1), axis=1)
    return numer / denom_safe


def _rng_default(backend_name: str, random_state: Optional[int], device: str = "cuda"):
    if backend_name == "numpy":
        return np.random.default_rng(random_state)
    if backend_name == "torch":
        import torch
        g = torch.Generator(device=device)
        if random_state is None:
            g.seed()
        else:
            g.manual_seed(int(random_state))
        return g
    import cupy as cp

    if random_state is None:
        return cp.random.RandomState()
    return cp.random.RandomState(int(random_state))


def _rng_integers(rng, low: int, high: int, size, backend_name: str, device: str = "cuda"):
    if backend_name == "numpy":
        return rng.integers(low, high, size=size, dtype=np.int64)
    if backend_name == "torch":
        import torch
        return torch.randint(low, high, size, generator=rng, dtype=torch.int64, device=device)
    if hasattr(rng, "integers"):
        try:
            return rng.integers(low, high, size=size, dtype=np.int64)
        except TypeError:
            return rng.integers(low, high, size=size)
    return rng.randint(low, high, size=size, dtype="int64")


def _rng_permutation(rng, n: int, backend_name: str, device: str = "cuda"):
    if backend_name == "numpy":
        return rng.permutation(n)
    if backend_name == "torch":
        import torch
        return torch.randperm(n, generator=rng, dtype=torch.int64, device=device)
    return rng.permutation(n)


def _rng_random(rng, size, backend_name: str, dtype=None, device: str = "cuda"):
    if backend_name == "numpy":
        if dtype is None:
            return rng.random(size=size)
        return rng.random(size=size, dtype=dtype)

    if backend_name == "torch":
        import torch
        if dtype is None:
            dtype = torch.float64
        elif not isinstance(dtype, torch.dtype):
            dtype = torch.from_numpy(np.empty(0, dtype=dtype)).dtype
        return torch.rand(size, generator=rng, dtype=dtype, device=device)

    if hasattr(rng, "random"):
        if dtype is None:
            return rng.random(size=size)
        try:
            return rng.random(size=size, dtype=dtype)
        except TypeError:
            out = rng.random(size=size)
            if hasattr(out, "astype"):
                return out.astype(dtype, copy=False)
            return out

    out = rng.random_sample(size)
    if dtype is not None and hasattr(out, "astype"):
        return out.astype(dtype, copy=False)
    return out


def _cupy_index_dtype_name(n: int) -> str:
    return "int32" if int(n) <= np.iinfo(np.int32).max else "int64"


def _recommend_cupy_batch_size(
    n: int,
    n_resamples: int,
    *,
    bytes_per_row: int,
    target_bytes: int,
    min_batch: int,
    max_batch: int,
) -> int:
    if n <= 0:
        return 1

    by_memory = max(1, target_bytes // max(1, bytes_per_row * n))
    batch = min(max_batch, max(min_batch, by_memory))
    return max(1, min(batch, int(n_resamples)))


def _iter_iid_bootstrap_index_batches(rng, n: int, n_resamples: int, backend_name: str, device: str = "cuda"):
    if backend_name == "numpy":
        batch_size = _recommend_cupy_batch_size(
            n, n_resamples, bytes_per_row=8,
            target_bytes=32 * 1024 * 1024, min_batch=8, max_batch=1024,
        )
        for start in range(0, n_resamples, batch_size):
            cur = min(batch_size, n_resamples - start)
            idx_batch = _rng_integers(rng, 0, n, size=(cur, n), backend_name=backend_name, device=device)
            yield idx_batch
        return

    if backend_name == "torch":
        batch_size = _recommend_cupy_batch_size(
            n, n_resamples, bytes_per_row=8,
            target_bytes=64 * 1024 * 1024, min_batch=32, max_batch=2048,
        )
        for start in range(0, n_resamples, batch_size):
            cur = min(batch_size, n_resamples - start)
            idx_batch = _rng_integers(rng, 0, n, size=(cur, n), backend_name=backend_name, device=device)
            yield idx_batch
        return

    # CuPy path: int64 index matrix; keep around ~64MB to balance throughput and memory.
    batch_size = _recommend_cupy_batch_size(
        n, n_resamples, bytes_per_row=8,
        target_bytes=64 * 1024 * 1024, min_batch=32, max_batch=2048,
    )
    index_dtype = _cupy_index_dtype_name(n)

    for start in range(0, n_resamples, batch_size):
        cur = min(batch_size, n_resamples - start)
        if hasattr(rng, "integers"):
            try:
                idx_batch = rng.integers(0, n, size=(cur, n), dtype=index_dtype)
            except TypeError:
                idx_batch = rng.integers(0, n, size=(cur, n))
        else:
            idx_batch = rng.randint(0, n, size=(cur, n), dtype=index_dtype)
        yield idx_batch


def _iter_iid_permutation_batches(rng, n: int, n_resamples: int, backend_name: str, device: str = "cuda"):
    if backend_name == "numpy":
        batch_size = _recommend_cupy_batch_size(
            n, n_resamples, bytes_per_row=12,
            target_bytes=24 * 1024 * 1024, min_batch=4, max_batch=256,
        )
        for start in range(0, n_resamples, batch_size):
            cur = min(batch_size, n_resamples - start)
            keys = _rng_random(rng, (cur, n), backend_name, dtype=np.float32, device=device)
            perm_batch = np.argsort(keys, axis=1)
            yield perm_batch
        return

    if backend_name == "torch":
        import torch
        batch_size = _recommend_cupy_batch_size(
            n, n_resamples, bytes_per_row=12,
            target_bytes=48 * 1024 * 1024, min_batch=16, max_batch=2048,
        )
        for start in range(0, n_resamples, batch_size):
            cur = min(batch_size, n_resamples - start)
            keys = _rng_random(rng, (cur, n), backend_name, dtype=torch.float32, device=device)
            perm_batch = torch.argsort(keys, dim=1)
            yield perm_batch
        return

    # CuPy path: approx memory per row: float32 random keys + int64 permutation indices.
    batch_size = _recommend_cupy_batch_size(
        n, n_resamples, bytes_per_row=12,
        target_bytes=48 * 1024 * 1024, min_batch=16, max_batch=2048,
    )

    import cupy as cp

    for start in range(0, n_resamples, batch_size):
        cur = min(batch_size, n_resamples - start)
        keys = _rng_random(rng, (cur, n), backend_name, dtype=cp.float32)
        perm_batch = cp.argsort(keys, axis=1)
        yield perm_batch


def _iter_stratified_bootstrap_index_batches(
    rng,
    state,
    n_resamples: int,
    backend_name: str,
    device: str = "cuda",
    *,
    shuffle_rows: bool = True,
):
    backend = get_backend(backend_name)
    strata_rows = state["strata_rows"]
    strata_rows_matrix = state.get("strata_rows_matrix")
    strata_uniform_size = state.get("strata_uniform_size")
    n = int(state["n_samples"])

    if backend_name == "numpy":
        target = 24 * 1024 * 1024
        min_batch = 4
        max_batch = 512
        key_dtype = np.float32
    elif backend_name == "torch":
        import torch
        target = 64 * 1024 * 1024
        min_batch = 16
        max_batch = 1024
        key_dtype = torch.float32
    else:
        target = 64 * 1024 * 1024
        min_batch = 16
        max_batch = 1024
        import cupy as cp

        key_dtype = cp.float32

    bytes_per_row = 8 * n + (4 * n if shuffle_rows else 0)
    batch_size = _recommend_cupy_batch_size(
        n, n_resamples, bytes_per_row=bytes_per_row,
        target_bytes=target, min_batch=min_batch, max_batch=max_batch,
    )

    for start in range(0, n_resamples, batch_size):
        cur = min(batch_size, n_resamples - start)
        if strata_rows_matrix is not None and strata_uniform_size is not None:
            n_strata = int(strata_rows_matrix.shape[0])
            m = int(strata_uniform_size)
            sampled_local = _rng_integers(
                rng, 0, m, size=(cur, n_strata, m), backend_name=backend_name, device=device,
            )
            strata_ids = backend.arange(n_strata, dtype=backend.int64).reshape(1, n_strata, 1)
            idx_batch = strata_rows_matrix[strata_ids, sampled_local].reshape(cur, -1)
        else:
            idx_batch = xp_empty((cur, n), backend.int64, backend.xp, strata_rows[0])
            offset = 0
            for pos in strata_rows:
                m = int(_count_elts(pos))
                sampled_local = _rng_integers(rng, 0, m, size=(cur, m), backend_name=backend_name, device=device)
                idx_batch[:, offset : offset + m] = pos[sampled_local]
                offset += m

        if shuffle_rows:
            keys = _rng_random(rng, (cur, n), backend_name, dtype=key_dtype, device=device)
            perm = backend.xp.argsort(keys, axis=1)
            idx_batch = backend.take_along_axis(idx_batch, perm, axis=1)

        yield idx_batch


def _iter_block_bootstrap_index_batches(
    rng,
    state,
    n_resamples: int,
    backend_name: str,
    device: str = "cuda",
):
    backend = get_backend(backend_name)
    n = int(state["n_samples"])
    b = int(state["block_size"])
    n_blocks = int(state["n_blocks"])
    max_start = int(state["max_start"])

    if backend_name == "numpy":
        target = 24 * 1024 * 1024
        min_batch = 4
        max_batch = 512
    elif backend_name == "torch":
        target = 64 * 1024 * 1024
        min_batch = 16
        max_batch = 1024
    else:
        target = 64 * 1024 * 1024
        min_batch = 16
        max_batch = 1024

    bytes_per_row = 8 * max(1, n)
    batch_size = _recommend_cupy_batch_size(
        max(1, n_blocks), n_resamples, bytes_per_row=bytes_per_row,
        target_bytes=target, min_batch=min_batch, max_batch=max_batch,
    )

    offsets = backend.arange(b, dtype=backend.int64).reshape(1, 1, b)
    for start in range(0, n_resamples, batch_size):
        cur = min(batch_size, n_resamples - start)
        starts = _rng_integers(rng, 0, max_start, size=(cur, n_blocks), backend_name=backend_name, device=device)
        idx_batch = (starts[:, :, None] + offsets).reshape(cur, -1)
        yield backend.astype(idx_batch[:, :n], backend.int64)


def _iter_cluster_bootstrap_index_batches(
    rng,
    state,
    n_resamples: int,
    backend_name: str,
    device: str = "cuda",
):
    """Batch cluster bootstrap index generation for uniform cluster sizes."""
    backend = get_backend(backend_name)
    n_clusters = int(state["n_clusters"])
    rows_matrix = state.get("cluster_rows_matrix")
    uniform_size = state.get("cluster_uniform_size")

    if rows_matrix is None or uniform_size is None:
        raise ValueError("Batched cluster bootstrap requires uniform cluster sizes")

    m = int(uniform_size)
    draws = n_clusters
    total_len = draws * m

    if backend_name == "numpy":
        target = 24 * 1024 * 1024
        min_batch = 4
        max_batch = 512
    elif backend_name == "torch":
        target = 64 * 1024 * 1024
        min_batch = 16
        max_batch = 1024
    else:
        target = 64 * 1024 * 1024
        min_batch = 16
        max_batch = 1024

    batch_size = _recommend_cupy_batch_size(
        max(1, total_len), n_resamples, bytes_per_row=8,
        target_bytes=target, min_batch=min_batch, max_batch=max_batch,
    )

    for start in range(0, n_resamples, batch_size):
        cur = min(batch_size, n_resamples - start)
        cluster_ids = _rng_integers(rng, 0, n_clusters, size=(cur, draws), backend_name=backend_name, device=device)
        idx_batch = rows_matrix[cluster_ids].reshape(cur, -1)
        yield backend.astype(idx_batch, backend.int64)


def _iter_non_iid_bootstrap_index_batches(
    rng,
    state,
    n_resamples: int,
    backend_name: str,
    device: str = "cuda",
    *,
    shuffle_rows: bool = True,
):
    strategy_n = state["strategy"]
    if strategy_n == "stratified":
        yield from _iter_stratified_bootstrap_index_batches(
            rng,
            state,
            n_resamples,
            backend_name,
            device=device,
            shuffle_rows=shuffle_rows,
        )
        return
    if strategy_n == "block":
        yield from _iter_block_bootstrap_index_batches(rng, state, n_resamples, backend_name, device=device)
        return
    if strategy_n == "cluster":
        yield from _iter_cluster_bootstrap_index_batches(rng, state, n_resamples, backend_name, device=device)
        return
    raise ValueError("Batched non-IID bootstrap supports only 'stratified', 'cluster', and 'block'")


def _iter_labelwise_permuted_y_batches(
    rng,
    y,
    state,
    n_resamples: int,
    backend_name: str,
    device: str = "cuda",
):
    backend = get_backend(backend_name)
    y_arr = backend.asarray(y)
    n = int(state["n_samples"])
    label_rows = state["label_rows"]
    dense_label_rows = state.get("dense_label_rows")
    dense_valid_mask = state.get("dense_valid_mask")
    dense_valid_flat = state.get("dense_valid_flat")
    dense_pos_valid = state.get("dense_pos_valid")
    label_sizes = state.get("label_sizes")

    use_dense = (
        dense_label_rows is not None
        and dense_valid_mask is not None
        and dense_valid_flat is not None
        and dense_pos_valid is not None
        and label_sizes is not None
    )

    if backend_name == "numpy":
        target = 24 * 1024 * 1024
        min_batch = 4
        max_batch = 512
        key_dtype = np.float32
    elif backend_name == "torch":
        import torch
        target = 64 * 1024 * 1024
        min_batch = 16
        max_batch = 1024
        key_dtype = torch.float32
    else:
        target = 64 * 1024 * 1024
        min_batch = 16
        max_batch = 1024
        import cupy as cp

        key_dtype = cp.float32

    if use_dense:
        n_labels = int(dense_label_rows.shape[0])
        max_label_size = int(dense_label_rows.shape[1])
        dense_elems = n_labels * max_label_size
        bytes_per_row = max(8, y_arr.dtype.itemsize) * n + 12 * dense_elems
        size_for_batch = max(1, dense_elems)
    else:
        bytes_per_row = max(8, y_arr.dtype.itemsize) * n + 4 * n
        size_for_batch = n

    batch_size = _recommend_cupy_batch_size(
        size_for_batch,
        n_resamples,
        bytes_per_row=bytes_per_row,
        target_bytes=target,
        min_batch=min_batch,
        max_batch=max_batch,
    )

    for start in range(0, n_resamples, batch_size):
        cur = min(batch_size, n_resamples - start)
        y_batch = xp_empty((cur, n), y_arr.dtype, backend.xp, y_arr)

        if use_dense:
            keys = _rng_random(
                rng,
                (cur, int(dense_label_rows.shape[0]), int(dense_label_rows.shape[1])),
                backend_name,
                dtype=key_dtype,
                device=device,
            )
            keys = backend.xp.where(dense_valid_mask.reshape(1, *dense_valid_mask.shape), keys, backend.xp.inf)
            perm_dense = backend.xp.argsort(keys, axis=2)
            shuffled_dense = backend.take_along_axis(
                dense_label_rows.reshape(1, *dense_label_rows.shape),
                perm_dense,
                axis=2,
            )

            # Flatten valid entries once and write all groups in one vectorized assignment.
            shuffled_valid = shuffled_dense.reshape(cur, -1)[:, dense_valid_flat]
            y_batch[:, dense_pos_valid] = y_arr[shuffled_valid]

            yield y_batch
            continue

        for pos in label_rows:
            m = int(_count_elts(pos))
            if m == 1:
                y_batch[:, pos] = y_arr[pos]
                continue
            keys = _rng_random(rng, (cur, m), backend_name, dtype=key_dtype, device=device)
            perm = backend.xp.argsort(keys, axis=1)
            y_batch[:, pos] = y_arr[pos][perm]

        yield y_batch


@dataclass
class BootstrapResult:
    """Result object for bootstrap-based statistics."""

    statistic_name: str
    strategy: str
    observed: float
    samples: Any
    confidence_interval: Tuple[float, float]
    confidence_level: float
    n_resamples: int
    random_state: Optional[int]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        samples_np = _to_numpy(self.samples)
        return {
            "statistic_name": self.statistic_name,
            "strategy": self.strategy,
            "observed": float(self.observed),
            "samples": samples_np.tolist(),
            "confidence_interval": [
                float(self.confidence_interval[0]),
                float(self.confidence_interval[1]),
            ],
            "confidence_level": float(self.confidence_level),
            "n_resamples": int(self.n_resamples),
            "random_state": self.random_state,
            "metadata": self.metadata,
        }

    def to_dataframe(self):
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError("pandas is required for to_dataframe()") from exc

        samples_np = _to_numpy(self.samples)
        return pd.DataFrame(
            {
                "sample_index": np.arange(samples_np.size, dtype=int),
                "statistic": samples_np,
            }
        )


@dataclass
class PermutationTestResult:
    """Result object for permutation tests."""

    statistic_name: str
    strategy: str
    alternative: str
    observed: float
    samples: Any
    pvalue: float
    n_resamples: int
    random_state: Optional[int]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        samples_np = _to_numpy(self.samples)
        return {
            "statistic_name": self.statistic_name,
            "strategy": self.strategy,
            "alternative": self.alternative,
            "observed": float(self.observed),
            "samples": samples_np.tolist(),
            "pvalue": float(self.pvalue),
            "n_resamples": int(self.n_resamples),
            "random_state": self.random_state,
            "metadata": self.metadata,
        }

    def to_dataframe(self):
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError("pandas is required for to_dataframe()") from exc

        samples_np = _to_numpy(self.samples)
        return pd.DataFrame(
            {
                "sample_index": np.arange(samples_np.size, dtype=int),
                "statistic": samples_np,
            }
        )


def _validate_confidence_level(confidence_level: float) -> float:
    level = float(confidence_level)
    if not np.isfinite(level) or level <= 0.0 or level >= 1.0:
        raise ValueError("confidence_level must be finite and in (0, 1)")
    return level


def _validate_positive_integer(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a positive integer")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a positive integer") from exc
    if not np.isfinite(numeric) or not numeric.is_integer() or numeric <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(numeric)


def _validate_n_resamples(n_resamples: int) -> int:
    return _validate_positive_integer(n_resamples, "n_resamples")


def _ensure_same_first_dim(arrays: Sequence[Any]) -> int:
    if len(arrays) == 0:
        raise ValueError("At least one array is required")
    for arr in arrays:
        if getattr(arr, "ndim", 0) == 0:
            raise ValueError("Resampling arrays must have at least one dimension")
    n = int(arrays[0].shape[0])
    if n <= 0:
        raise ValueError("Resampling arrays must contain at least one observation")
    for arr in arrays[1:]:
        if int(arr.shape[0]) != n:
            raise ValueError("All arrays must have the same length in axis 0")
    return n


def _bootstrap_indices_iid(rng, n: int, backend_name: str, device: str = "cuda"):
    return _rng_integers(rng, 0, n, size=n, backend_name=backend_name, device=device)


def _group_validated_labels(
    labels,
    n: int,
    backend,
    backend_name: str,
    *,
    label_name: str,
    length_error: str,
):
    """Validate grouping labels for missingness and full row coverage."""
    labels = _validate_cluster_labels_before_cast(labels, label_name=label_name)
    labels_raw = backend.asarray(labels)
    if labels_raw.ndim == 1:
        if int(labels_raw.shape[0]) != n:
            raise ValueError(length_error)
        labels_arr = labels_raw
    elif labels_raw.ndim == 2 and int(labels_raw.shape[1]) == 1:
        if int(labels_raw.shape[0]) != n:
            raise ValueError(length_error)
        labels_arr = labels_raw.reshape(-1)
    else:
        raise ValueError(length_error)
    if backend_name == "numpy" and labels_arr.dtype.kind == "O":
        # Also cover generic host array-likes that only reveal their
        # object labels through __array__; native GPU arrays never enter.
        _validate_cluster_labels_before_cast(labels_arr, label_name=label_name)
        # Sorting can still fail for nonmissing, incomparable objects.
        try:
            unique_labels = backend.xp.unique(labels_arr)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{label_name} must contain one nonmissing label per row; "
                "labels must be mutually comparable"
            ) from exc
    else:
        unique_labels = backend.xp.unique(labels_arr)
    rows = tuple(
        backend.astype(backend.xp.where(labels_arr == label)[0], backend.int64)
        for label in unique_labels
    )
    if len(rows) == 0:
        raise ValueError(f"{label_name} must contain at least one group")
    sizes = np.asarray([int(_count_elts(r)) for r in rows], dtype=np.int64)
    if np.any(sizes == 0) or int(sizes.sum()) != n:
        raise ValueError(f"{label_name} must contain one nonmissing label per row")
    return rows, sizes


def _prepare_bootstrap_state(
    n: int,
    strategy: str,
    strata,
    clusters,
    block_size: Optional[int],
    backend_name: str,
):
    backend = get_backend(backend_name)
    strategy_n = str(strategy).strip().lower()

    if strategy_n == "iid":
        return {"strategy": strategy_n, "n_samples": int(n)}

    if strategy_n == "stratified":
        if strata is None:
            raise ValueError("strata is required when strategy='stratified'")
        rows, sizes = _group_validated_labels(
            strata,
            n,
            backend,
            backend_name,
            label_name="strata",
            length_error="strata must have the same length as arrays",
        )
        uniform_size = int(sizes[0]) if sizes.size > 0 and np.all(sizes == sizes[0]) else None
        rows_matrix = None
        if uniform_size is not None:
            rows_matrix = backend.astype(backend.xp.stack(rows, axis=0), backend.int64)
        return {
            "strategy": strategy_n,
            "n_samples": int(n),
            "strata_rows": rows,
            "strata_sizes": tuple(int(s) for s in sizes.tolist()),
            "strata_uniform_size": uniform_size,
            "strata_rows_matrix": rows_matrix,
        }

    if strategy_n == "cluster":
        if clusters is None:
            raise ValueError("clusters is required when strategy='cluster'")
        rows, sizes = _group_validated_labels(
            clusters,
            n,
            backend,
            backend_name,
            label_name="clusters",
            length_error="clusters must have the same length as arrays",
        )
        uniform_size = int(sizes[0]) if np.all(sizes == sizes[0]) else None
        rows_matrix = None
        if uniform_size is not None:
            # Uniform clusters can be assembled in dense batched form without padding/masking.
            rows_matrix = backend.astype(backend.xp.stack(rows, axis=0), backend.int64)
        state = {
            "strategy": strategy_n,
            "n_samples": int(n),
            "cluster_rows": rows,
            "cluster_sizes": sizes,
            "n_clusters": len(rows),
            "cluster_uniform_size": uniform_size,
            "cluster_rows_matrix": rows_matrix,
        }
        if uniform_size is None:
            state.update(
                cluster_sizes_array=backend.asarray(sizes, dtype=backend.int64),
                cluster_starts=backend.asarray(
                    np.cumsum(sizes) - sizes, dtype=backend.int64
                ),
                cluster_rows_flat=backend.concatenate(rows),
            )
        return state

    if strategy_n == "block":
        if block_size is None:
            raise ValueError("block_size is required for block bootstrap")
        b = _validate_positive_integer(block_size, "block_size")
        b_eff = min(b, n)
        n_blocks = int(np.ceil(n / b_eff))
        max_start = max(1, n - b_eff + 1)
        return {
            "strategy": strategy_n,
            "n_samples": int(n),
            "block_size": b_eff,
            "n_blocks": n_blocks,
            "max_start": max_start,
        }

    raise ValueError("strategy must be one of: 'iid', 'stratified', 'cluster', 'block'")


def _bootstrap_indices_stratified(
    rng,
    state,
    backend_name: str,
    device: str = "cuda",
):
    backend = get_backend(backend_name)
    chunks = []
    n = 0
    for pos in state["strata_rows"]:
        pos_n = int(_count_elts(pos))
        sampled_local = _rng_integers(rng, 0, pos_n, size=pos_n, backend_name=backend_name, device=device)
        chunks.append(pos[sampled_local])
        n += pos_n

    idx = backend.concatenate(chunks) if chunks else xp_empty((0,), backend.int64, backend.xp, state["strata_rows"][0])
    if int(_count_elts(idx)) != int(n):
        raise RuntimeError("Stratified bootstrap produced invalid sample size")

    perm = _rng_permutation(rng, int(_count_elts(idx)), backend_name, device=device)
    return backend.astype(idx[perm], backend.int64)


def _bootstrap_indices_cluster(
    rng,
    n: int,
    state,
    backend_name: str,
    device: str = "cuda",
):
    """Draw the original number of whole clusters, allowing varying row counts."""
    backend = get_backend(backend_name)
    n_clusters = int(state["n_clusters"])
    ids = _rng_integers(
        rng, 0, n_clusters, size=(n_clusters,),
        backend_name=backend_name, device=device,
    )
    rows_matrix = state.get("cluster_rows_matrix")
    if rows_matrix is not None:
        return rows_matrix[ids].reshape(-1)

    # Expand ragged groups using backend-native offsets. Only the total row
    # count is synchronized to allocate the variable-length index array; data
    # and sampled cluster IDs stay on the backend, without padded observations.
    sizes = state["cluster_sizes_array"][ids]
    sample_ends = backend.xp.cumsum(sizes, 0)
    sample_starts = sample_ends - sizes
    positions = backend.arange(int(sample_ends[-1].item()), dtype=backend.int64)
    if backend_name == "torch":
        owners = backend.xp.searchsorted(sample_ends, positions, right=True)
    else:
        owners = backend.xp.searchsorted(sample_ends, positions, side="right")
    offsets = state["cluster_starts"][ids] - sample_starts
    return state["cluster_rows_flat"][positions + offsets[owners]]


def _bootstrap_indices_block(
    rng,
    n: int,
    state,
    backend_name: str,
    device: str = "cuda",
):
    backend = get_backend(backend_name)
    b = int(state["block_size"])
    n_blocks = int(state["n_blocks"])
    max_start = int(state["max_start"])

    starts = _rng_integers(rng, 0, max_start, size=n_blocks, backend_name=backend_name, device=device)
    offsets = backend.arange(b, dtype=backend.int64)
    idx = (starts.reshape(-1, 1) + offsets.reshape(1, -1)).reshape(-1)
    return backend.astype(idx[:n], backend.int64)

def _build_bootstrap_indices(
    rng,
    n: int,
    state,
    backend_name: str,
    device: str = "cuda",
):
    strategy_n = state["strategy"]
    if strategy_n == "iid":
        return _bootstrap_indices_iid(rng, n, backend_name, device=device)
    if strategy_n == "stratified":
        return _bootstrap_indices_stratified(rng, state, backend_name, device=device)
    if strategy_n == "cluster":
        return _bootstrap_indices_cluster(rng, n, state, backend_name, device=device)
    if strategy_n == "block":
        return _bootstrap_indices_block(rng, n, state, backend_name, device=device)
    raise ValueError("strategy must be one of: 'iid', 'stratified', 'cluster', 'block'")


def bootstrap_statistic(
    statistic: Callable[..., float],
    *arrays,
    n_resamples: int = 200,
    strategy: str = "iid",
    strata=None,
    clusters=None,
    block_size: Optional[int] = None,
    confidence_level: float = 0.95,
    random_state: Optional[int] = None,
    statistic_name: str = "statistic",
    backend: str = "auto",
    force_vectorized: bool = False,
    statistic_hint: Optional[str] = None,
) -> BootstrapResult:
    """
    Generic bootstrap engine over one or multiple aligned arrays.

    Parameters
    ----------
    statistic : callable
        A function receiving resampled arrays and returning a scalar.
        NumPy, CuPy and Torch batched paths may first call it with a
        leading resample dimension. One finite value per batch row enables
        vectorized execution; otherwise scalar calls are used. Avoid side
        effects and make the reduced axes explicit.
    *arrays : array-like
        One or more arrays with aligned first dimension.
    n_resamples : int, default=200
        Number of bootstrap resamples.
    strategy : {'iid', 'stratified', 'cluster', 'block'}, default='iid'
        Aligned arrays share row indices. IID samples rows with replacement;
        stratified samples within strata; block samples contiguous blocks.
        Cluster bootstrap draws the original number of clusters with replacement
        and retains every row of each selected cluster. With unequal sizes the
        number of rows varies between resamples; clusters are never truncated.
    strata : array-like, optional
        One nonmissing label per row for stratified bootstrap. Missing labels
        (including ``NaN``, ``None``, or masked values) raise ValueError before
        resampling; literal strings such as ``"nan"`` remain valid string IDs.
    clusters : array-like, optional
        One nonmissing label per row for cluster bootstrap. All arrays use the
        same selected clusters, including repeated copies of a selected cluster.
        Missing labels raise ValueError; literal strings such as "nan" are IDs,
        not missing values. Validate before converting missing values to strings.
    block_size : int, optional
        Positive moving-block length b, capped at n. Draw ceil(n/b) starts
        independently from 0 through n-b with replacement, concatenate blocks
        without circular wrapping, and keep the first n rows. If b equals n,
        every resample is the original data: a deterministic statistic then
        has a zero-width interval, not evidence of zero sampling uncertainty.
    confidence_level : float, default=0.95
        Confidence level for percentile CI.
    random_state : int, optional
        Seed for reproducibility.
    statistic_name : str, default='statistic'
        Name to attach to the result object.
    backend : {'auto', 'numpy', 'cupy', 'torch'}, default='auto'
        Backend selection. 'auto' infers from input arrays. Explicit Torch
        uses the configured Torch backend; the callback must accept its arrays.
    force_vectorized : bool, default=False
        Require every batched resample call on IID, stratified, block, and
        equal-size cluster paths (including a final one-row batch) to return
        a vector of length ``batch_size``; any incompatible batch raises
        ValueError instead of falling back to scalar calls. Callbacks should
        handle every batch size, including a final single row. Unequal-size
        cluster paths use scalar calls with variable row counts and reject
        True unless ``statistic_hint='mean'`` supplies the calculation.
    statistic_hint : {'mean', 'pearson_corr'} or None, default=None
        For bootstrap, ``'mean'`` replaces resample callbacks with the built-in
        overall mean across all non-batch axes (preserving rows as the
        resampling unit) for a single input array of shape ``(n,)``, ``(n, 1)``,
        or ``(n, p)``. Multiple arrays raise ValueError. The observed callback
        must compute the same overall mean; equivalence is not checked.
        ``'pearson_corr'`` does not accelerate bootstrap.

    Returns
    -------
    BootstrapResult
        Structured bootstrap result with samples and confidence interval.
        For cluster bootstrap, metadata also records resampling_unit='cluster',
        n_clusters, clusters_per_resample, and variable_sample_size.
    """
    if not callable(statistic):
        raise TypeError("statistic must be callable")
    n_boot = _validate_n_resamples(n_resamples)
    level = _validate_confidence_level(confidence_level)

    strategy_pre = str(strategy).strip().lower()
    if strategy_pre == "stratified":
        strata = _validate_cluster_labels_before_cast(strata, label_name="strata")
    elif strategy_pre == "cluster":
        clusters = _validate_cluster_labels_before_cast(clusters, label_name="clusters")

    backend_name = _resolve_backend(backend, *arrays, strata, clusters)
    backend = get_backend(backend_name)

    arrays_xp = [backend.asarray(a) for a in arrays]
    n = _ensure_same_first_dim(arrays_xp)
    if strata is not None:
        strata_raw = backend.asarray(strata)
        if strata_raw.ndim == 0 or int(strata_raw.shape[0]) != n:
            raise ValueError("strata must have the same length as arrays")
    if clusters is not None:
        clusters_raw = backend.asarray(clusters)
        if clusters_raw.ndim == 0 or int(clusters_raw.shape[0]) != n:
            raise ValueError("clusters must have the same length as arrays")

    observed_value = _coerce_sample_value(statistic(*arrays_xp), backend)
    observed = _to_float_scalar(observed_value)
    if not np.isfinite(observed):
        raise ValueError("statistic must return a finite scalar for the observed sample")
    fastpath_hint = _validate_fastpath_hint(statistic_hint)
    if fastpath_hint == "mean" and len(arrays_xp) != 1:
        raise ValueError("statistic_hint='mean' requires a single input array")
    bootstrap_state = _prepare_bootstrap_state(
        n,
        strategy,
        strata,
        clusters,
        block_size,
        backend_name,
    )

    ragged_clusters = (
        bootstrap_state["strategy"] == "cluster"
        and bootstrap_state["cluster_rows_matrix"] is None
    )
    if ragged_clusters and force_vectorized and fastpath_hint != "mean":
        raise ValueError(
            "force_vectorized=True requires equal-size clusters; use "
            "force_vectorized=False for scalar calls with variable row counts "
            "or statistic_hint='mean' for an overall mean"
        )

    if backend_name == "torch":
        rng_device = str(arrays_xp[0].device)
    else:
        rng_device = "cuda"

    rng = _rng_default(backend_name, random_state, device=rng_device)
    samples = xp_empty(n_boot, backend.float64, backend.xp, arrays_xp[0])
    strategy_n = bootstrap_state["strategy"]

    if strategy_n == "iid":
        vectorized_mode = None
        write_pos = 0
        for idx_batch in _iter_iid_bootstrap_index_batches(rng, n, n_boot, backend_name, device=rng_device):
            cur = int(idx_batch.shape[0])

            if fastpath_hint == "mean":
                sampled_batch = arrays_xp[0][idx_batch]
                samples[write_pos : write_pos + cur] = _mean_batch_stat(sampled_batch, backend)
                write_pos += cur
                continue

            if len(arrays_xp) == 1:
                sampled_batch = arrays_xp[0][idx_batch]
                if vectorized_mode is not False:
                    vec_values = _try_vectorized_statistic(statistic, cur, backend, sampled_batch)
                    if vec_values is not None:
                        samples[write_pos : write_pos + cur] = vec_values
                        vectorized_mode = True
                        write_pos += cur
                        continue
                    if force_vectorized:
                        raise ValueError(
                            "force_vectorized=True but statistic did not return "
                            "a vector of length batch_size"
                        )
                    if vectorized_mode is None:
                        vectorized_mode = False
                for j in range(cur):
                    samples[write_pos + j] = _coerce_sample_value(statistic(sampled_batch[j]), backend)
            else:
                sampled_args_batch = [arr[idx_batch] for arr in arrays_xp]
                if vectorized_mode is not False:
                    vec_values = _try_vectorized_statistic(
                        statistic,
                        cur,
                        backend,
                        *sampled_args_batch,
                    )
                    if vec_values is not None:
                        samples[write_pos : write_pos + cur] = vec_values
                        vectorized_mode = True
                        write_pos += cur
                        continue
                    if force_vectorized:
                        raise ValueError(
                            "force_vectorized=True but statistic did not return "
                            "a vector of length batch_size"
                        )
                    if vectorized_mode is None:
                        vectorized_mode = False
                for j in range(cur):
                    sampled_args = [arr[j] for arr in sampled_args_batch]
                    samples[write_pos + j] = _coerce_sample_value(statistic(*sampled_args), backend)
            write_pos += cur
    elif strategy_n in ("stratified", "block") or (
        strategy_n == "cluster" and bootstrap_state.get("cluster_rows_matrix") is not None
    ):
        vectorized_mode = None
        write_pos = 0
        shuffle_rows = not (fastpath_hint == "mean")

        for idx_batch in _iter_non_iid_bootstrap_index_batches(
            rng,
            bootstrap_state,
            n_boot,
            backend_name,
            device=rng_device,
            shuffle_rows=shuffle_rows,
        ):
            cur = int(idx_batch.shape[0])

            if fastpath_hint == "mean":
                sampled_batch = arrays_xp[0][idx_batch]
                samples[write_pos : write_pos + cur] = _mean_batch_stat(sampled_batch, backend)
                write_pos += cur
                continue

            if len(arrays_xp) == 1:
                sampled_batch = arrays_xp[0][idx_batch]
                if vectorized_mode is not False:
                    vec_values = _try_vectorized_statistic(statistic, cur, backend, sampled_batch)
                    if vec_values is not None:
                        samples[write_pos : write_pos + cur] = vec_values
                        vectorized_mode = True
                        write_pos += cur
                        continue
                    if force_vectorized:
                        raise ValueError(
                            "force_vectorized=True but statistic did not return "
                            "a vector of length batch_size"
                        )
                    if vectorized_mode is None:
                        vectorized_mode = False
                for j in range(cur):
                    samples[write_pos + j] = _coerce_sample_value(statistic(sampled_batch[j]), backend)
            else:
                sampled_args_batch = [arr[idx_batch] for arr in arrays_xp]
                if vectorized_mode is not False:
                    vec_values = _try_vectorized_statistic(
                        statistic,
                        cur,
                        backend,
                        *sampled_args_batch,
                    )
                    if vec_values is not None:
                        samples[write_pos : write_pos + cur] = vec_values
                        vectorized_mode = True
                        write_pos += cur
                        continue
                    if force_vectorized:
                        raise ValueError(
                            "force_vectorized=True but statistic did not return "
                            "a vector of length batch_size"
                        )
                    if vectorized_mode is None:
                        vectorized_mode = False
                for j in range(cur):
                    sampled_args = [arr[j] for arr in sampled_args_batch]
                    samples[write_pos + j] = _coerce_sample_value(statistic(*sampled_args), backend)
            write_pos += cur
    else:
        for i in range(n_boot):
            idx = _build_bootstrap_indices(
                rng,
                n,
                bootstrap_state,
                backend_name,
                device=rng_device,
            )
            sampled_args = [arr[idx] for arr in arrays_xp]
            if fastpath_hint == "mean":
                samples[i] = _mean_batch_stat(sampled_args[0], backend, batched=False)
            else:
                samples[i] = _coerce_sample_value(statistic(*sampled_args), backend)

    if _to_float_scalar(backend.xp.any(~backend.xp.isfinite(samples))):
        raise ValueError("statistic returned a non-finite value for a bootstrap resample")

    alpha = 1.0 - level
    ci = (
        _to_float_scalar(backend.xp.quantile(samples, alpha / 2.0)),
        _to_float_scalar(backend.xp.quantile(samples, 1.0 - alpha / 2.0)),
    )

    metadata = {"n_samples": n, "backend": backend_name}
    if strategy_n == "cluster":
        metadata.update(
            resampling_unit="cluster",
            n_clusters=bootstrap_state["n_clusters"],
            clusters_per_resample=bootstrap_state["n_clusters"],
            variable_sample_size=ragged_clusters,
        )

    return BootstrapResult(
        statistic_name=str(statistic_name),
        strategy=bootstrap_state["strategy"],
        observed=observed,
        samples=samples,
        confidence_interval=ci,
        confidence_level=level,
        n_resamples=n_boot,
        random_state=random_state,
        metadata=metadata,
    )


def _permute_y(
    rng,
    y,
    state,
    backend_name: str,
    device: str = "cuda",
):
    backend = get_backend(backend_name)
    strategy_n = state["strategy"]
    y_arr = backend.asarray(y)

    if strategy_n == "iid":
        perm = _rng_permutation(rng, int(y_arr.shape[0]), backend_name, device=device)
        return y_arr[perm]

    if strategy_n in ("stratified", "grouped"):
        y_perm = y_arr.copy()
        for pos in state["label_rows"]:
            shuffled_pos = pos[_rng_permutation(rng, int(_count_elts(pos)), backend_name, device=device)]
            y_perm[pos] = y_arr[shuffled_pos]
        return y_perm

    raise ValueError("strategy must be one of: 'iid', 'stratified', 'grouped'")


def _prepare_permutation_state(
    n: int,
    strategy: str,
    strata,
    groups,
    backend_name: str,
):
    backend = get_backend(backend_name)
    strategy_n = str(strategy).strip().lower()

    if strategy_n == "iid":
        return {"strategy": strategy_n, "n_samples": int(n)}

    if strategy_n in ("stratified", "grouped"):
        key = "strata" if strategy_n == "stratified" else "groups"
        labels = strata if strategy_n == "stratified" else groups
        if labels is None:
            raise ValueError(f"{key} is required when strategy='{strategy_n}'")

        label_rows, sizes = _group_validated_labels(
            labels,
            n,
            backend,
            backend_name,
            label_name=key,
            length_error="labels must have same length as y",
        )

        dense_label_rows = None
        dense_valid_mask = None
        dense_valid_flat = None
        dense_pos_valid = None
        label_sizes = tuple(int(s) for s in sizes.tolist())

        # Build a dense label matrix for CuPy when groups are not too ragged.
        if backend_name == "cupy" and len(label_sizes) > 0:
            max_label_size = max(label_sizes)
            if max_label_size > 1:
                fill_ratio = float(n) / float(len(label_sizes) * max_label_size)
                if fill_ratio >= 0.60:
                    dense_label_rows = backend.full((len(label_rows), max_label_size), -1, dtype=backend.int64)
                    dense_valid_mask = backend.xp.zeros((len(label_rows), max_label_size), dtype=bool)
                    for i, pos in enumerate(label_rows):
                        m = label_sizes[i]
                        dense_label_rows[i, :m] = pos
                        dense_valid_mask[i, :m] = True
                    dense_valid_flat = dense_valid_mask.reshape(-1)
                    dense_pos_valid = dense_label_rows.reshape(-1)[dense_valid_flat]

        return {
            "strategy": strategy_n,
            "n_samples": int(n),
            "label_rows": label_rows,
            "label_sizes": label_sizes,
            "dense_label_rows": dense_label_rows,
            "dense_valid_mask": dense_valid_mask,
            "dense_valid_flat": dense_valid_flat,
            "dense_pos_valid": dense_pos_valid,
        }

    raise ValueError("strategy must be one of: 'iid', 'stratified', 'grouped'")


def permutation_test(
    statistic: Callable[[Any, Any], float],
    X,
    y,
    n_resamples: int = 1000,
    strategy: str = "iid",
    strata=None,
    groups=None,
    alternative: str = "two-sided",
    random_state: Optional[int] = None,
    statistic_name: str = "statistic",
    backend: str = "auto",
    force_vectorized: bool = False,
    statistic_hint: Optional[str] = None,
) -> PermutationTestResult:
    """
    Generic permutation test for a supervised statistic ``statistic(X, y)``.

    Parameters
    ----------
    statistic : callable
        Function receiving ``(X, y)`` and returning a scalar.
        NumPy, CuPy and Torch may probe it with fixed X and a batch of
        permuted responses shaped (batch_size, n). Return one finite value
        per batch row, or use a scalar-only callback without side effects.
    X : array-like
        Feature matrix.
    y : array-like
        Response vector.
    n_resamples : int, default=1000
        Number of permutation resamples.
    strategy : {'iid', 'stratified', 'grouped'}, default='iid'
        Permutation strategy. 'grouped' permutes within groups.
    strata : array-like, optional
        One nonmissing label per row for strategy='stratified'. Missing labels
        (including ``NaN``, ``None``, or masked values) raise ValueError before
        resampling; literal strings such as ``"nan"`` remain valid string IDs.
    groups : array-like, optional
        One nonmissing label per row for strategy='grouped'. Missing labels
        (including ``NaN``, ``None``, or masked values) raise ValueError before
        resampling; literal strings such as ``"nan"`` remain valid string IDs.
    alternative : {'two-sided', 'greater', 'less'}, default='two-sided'
        Alternative hypothesis. Two-sided compares absolute values relative
        to zero; the statistic must encode null-centered extremeness. The
        engine does not automatically center it or form an equal-tail test.
    random_state : int, optional
        Random seed.
    statistic_name : str, default='statistic'
        Name to attach to the result object.
    backend : {'auto', 'numpy', 'cupy', 'torch'}, default='auto'
        Backend selection. 'auto' infers from input arrays. Explicit Torch
        uses the configured Torch backend; the callback must accept its arrays.
    force_vectorized : bool, default=False
        Require every batched permutation call on IID, stratified, and grouped
        paths (including a final one-row batch) to return a vector of length
        ``batch_size``; any incompatible batch raises ValueError instead of
        falling back to scalar calls. Callbacks should handle every batch
        size, including a final single row.
    statistic_hint : {'mean', 'pearson_corr'} or None, default=None
        For permutation, ``'pearson_corr'`` replaces resample callbacks with
        built-in correlations on all strategies and requires X shaped (n,)
        or (n, 1). The observed callback must compute that same correlation;
        equivalence is not checked. ``'mean'`` does not accelerate permutation.

    Returns
    -------
    PermutationTestResult
        Structured permutation test result with empirical p-value.
    """
    if not callable(statistic):
        raise TypeError("statistic must be callable")
    n_perm = _validate_n_resamples(n_resamples)
    alt = str(alternative).strip().lower()
    if alt not in ("two-sided", "greater", "less"):
        raise ValueError("alternative must be one of: 'two-sided', 'greater', 'less'")

    strategy_pre = str(strategy).strip().lower()
    if strategy_pre == "stratified":
        strata = _validate_cluster_labels_before_cast(strata, label_name="strata")
    elif strategy_pre == "grouped":
        groups = _validate_cluster_labels_before_cast(groups, label_name="groups")

    backend_name = _resolve_backend(backend, X, y, strata, groups)
    backend = get_backend(backend_name)

    X_arr = backend.asarray(X)
    y_raw = backend.asarray(y)
    if getattr(X_arr, "ndim", 0) == 0 or getattr(y_raw, "ndim", 0) == 0:
        raise ValueError("X and y must have at least one dimension")
    y_arr = y_raw.reshape(-1)
    if int(X_arr.shape[0]) != int(y_arr.shape[0]):
        raise ValueError("X and y must have the same number of rows")
    if int(y_arr.shape[0]) <= 0:
        raise ValueError("X and y must contain at least one observation")

    observed_value = _coerce_sample_value(statistic(X_arr, y_arr), backend)
    observed = _to_float_scalar(observed_value)
    if not np.isfinite(observed):
        raise ValueError("statistic must return a finite scalar for the observed sample")
    fastpath_hint = _validate_fastpath_hint(statistic_hint)
    permutation_state = _prepare_permutation_state(
        int(y_arr.shape[0]),
        strategy,
        strata,
        groups,
        backend_name,
    )

    if backend_name == "torch":
        rng_device = str(y_arr.device)
    else:
        rng_device = "cuda"

    rng = _rng_default(backend_name, random_state, device=rng_device)
    samples = xp_empty(n_perm, backend.float64, backend.xp, y_arr)
    strategy_n = permutation_state["strategy"]

    x_vec_fast = None
    if fastpath_hint == "pearson_corr":
        x_vec_fast = _select_single_feature_vector(X_arr, backend)

    if strategy_n == "iid":

        vectorized_mode = None
        write_pos = 0
        for perm_batch in _iter_iid_permutation_batches(
            rng,
            int(y_arr.shape[0]),
            n_perm,
            backend_name,
            device=rng_device,
        ):
            cur = int(perm_batch.shape[0])
            y_perm_batch = y_arr[perm_batch]

            if fastpath_hint == "pearson_corr":
                corr_batch = _pearson_corr_with_y_batch(x_vec_fast, y_perm_batch, backend)
                samples[write_pos : write_pos + cur] = _coerce_vectorized_values(corr_batch, cur, backend)
                write_pos += cur
                continue

            if vectorized_mode is not False:
                vec_values = _try_vectorized_statistic(
                    statistic,
                    cur,
                    backend,
                    X_arr,
                    y_perm_batch,
                )
                if vec_values is not None:
                    samples[write_pos : write_pos + cur] = vec_values
                    vectorized_mode = True
                    write_pos += cur
                    continue
                if force_vectorized:
                    raise ValueError(
                        "force_vectorized=True but statistic did not return "
                        "a vector of length batch_size"
                    )
                if vectorized_mode is None:
                    vectorized_mode = False
            for j in range(cur):
                samples[write_pos + j] = _coerce_sample_value(statistic(X_arr, y_perm_batch[j]), backend)
            write_pos += cur
    else:
        vectorized_mode = None
        write_pos = 0
        for y_perm_batch in _iter_labelwise_permuted_y_batches(
            rng,
            y_arr,
            permutation_state,
            n_perm,
            backend_name,
            device=rng_device,
        ):
            cur = int(y_perm_batch.shape[0])

            if fastpath_hint == "pearson_corr":
                corr_batch = _pearson_corr_with_y_batch(x_vec_fast, y_perm_batch, backend)
                samples[write_pos : write_pos + cur] = _coerce_vectorized_values(corr_batch, cur, backend)
                write_pos += cur
                continue

            if vectorized_mode is not False:
                vec_values = _try_vectorized_statistic(
                    statistic,
                    cur,
                    backend,
                    X_arr,
                    y_perm_batch,
                )
                if vec_values is not None:
                    samples[write_pos : write_pos + cur] = vec_values
                    vectorized_mode = True
                    write_pos += cur
                    continue
                if force_vectorized:
                    raise ValueError(
                        "force_vectorized=True but statistic did not return "
                        "a vector of length batch_size"
                    )
                if vectorized_mode is None:
                    vectorized_mode = False

            for j in range(cur):
                samples[write_pos + j] = _coerce_sample_value(statistic(X_arr, y_perm_batch[j]), backend)
            write_pos += cur

    if _to_float_scalar(backend.xp.any(~backend.xp.isfinite(samples))):
        raise ValueError("statistic returned a non-finite value for a permutation resample")

    if alt == "two-sided":
        numerator = _to_float_scalar(backend.xp.sum(backend.xp.abs(samples) >= abs(observed)))
    elif alt == "greater":
        numerator = _to_float_scalar(backend.xp.sum(samples >= observed))
    else:
        numerator = _to_float_scalar(backend.xp.sum(samples <= observed))

    pvalue = float((numerator + 1.0) / (n_perm + 1.0))

    return PermutationTestResult(
        statistic_name=str(statistic_name),
        strategy=permutation_state["strategy"],
        alternative=alt,
        observed=observed,
        samples=samples,
        pvalue=pvalue,
        n_resamples=n_perm,
        random_state=random_state,
        metadata={"n_samples": int(y_arr.shape[0]), "backend": backend_name},
    )
