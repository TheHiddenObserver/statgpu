"""Comprehensive regressions for P1 Batch 1 correctness fixes.

Covers:
- #186: Preserve NaN observations in all 10 native distribution PDF/PMF methods
- #200: Multidimensional bootstrap ``statistic_hint='mean'`` parity
- #201: Torch small-shape incomplete-beta continued fraction & bracketed quantiles
- #209: Enforce ``force_vectorized=True`` on every resampling batch
- #214: Reject missing grouping labels in bootstrap/permutation (and estimator wrappers)
- #223: Backend-safe shape checks across Torch smoothing/spline/GAM inputs
- #231: Strict explicit device enforcement across KernelRegression, SplineTransformer, and global set_device
"""

from __future__ import annotations

import os
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import stats

from statgpu import LinearRegression, inference
from statgpu._config import Device, _device_manager, set_device
from statgpu.inference import bootstrap_statistic, get_distribution, permutation_test
from statgpu.inference._distributions_backend import TorchSpecialFunctions
from statgpu.nonparametric import (
    KernelDensityEstimator,
    KernelRegression,
)
from statgpu.nonparametric.kernel_smoothing import _kernel_common
from statgpu.nonparametric.splines import SplineTransformer
from statgpu.semiparametric import GAM

REQUIRE_PHYSICAL_GPU = os.environ.get("STATGPU_REQUIRE_PHYSICAL_GPU") == "1"


def _require_cupy_gpu():
    try:
        import cupy as cp
        if int(cp.cuda.runtime.getDeviceCount()) > 0:
            return cp
    except Exception:
        pass
    if REQUIRE_PHYSICAL_GPU:
        pytest.fail("STATGPU_REQUIRE_PHYSICAL_GPU=1 requires CuPy CUDA")
    pytest.skip("CuPy CUDA unavailable")


def _require_torch_gpu():
    try:
        import torch
        if torch.cuda.is_available():
            return torch
    except Exception:
        pass
    if REQUIRE_PHYSICAL_GPU:
        pytest.fail("STATGPU_REQUIRE_PHYSICAL_GPU=1 requires Torch CUDA")
    pytest.skip("Torch CUDA unavailable")


def _to_host(arr):
    if hasattr(arr, "get"):
        return arr.get()
    if hasattr(arr, "detach"):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


# =============================================================================
# Issue #186: Preserve NaN observations in native PDF / PMF methods
# =============================================================================

_ISSUE186_CASES = [
    ("uniform", "pdf", {}, [-0.5, 0.25, np.nan, 1.5], {"loc": 1.0, "scale": 2.0}),
    ("expon", "pdf", {}, [-1.0, 0.5, np.nan, np.inf], {"loc": 0.5, "scale": 2.0}),
    ("chi2", "pdf", {"df": 5}, [-1.0, 2.0, np.nan, 0.0], {}),
    ("gamma", "pdf", {"a": 2.0}, [-0.5, 1.5, np.nan, 0.0], {"loc": 1.0, "scale": 0.5}),
    ("beta", "pdf", {"a": 2.0, "b": 3.0}, [-0.1, 0.4, np.nan, 1.2], {"loc": 0.5, "scale": 2.0}),
    ("f", "pdf", {"dfn": 5, "dfd": 10}, [-0.5, 1.2, np.nan, 0.0], {}),
    ("weibull_min", "pdf", {"c": 1.5}, [-0.2, 0.8, np.nan, 0.0], {"loc": 1.0, "scale": 2.0}),
    ("lognorm", "pdf", {"s": 0.7}, [-0.2, 1.5, np.nan, 0.0], {"loc": 0.5, "scale": 1.5}),
    ("poisson", "pmf", {"mu": 3.0}, [-1.0, 0.0, 2.0, 2.5, np.nan], {"loc": 2}),
    ("binom", "pmf", {"n": 20, "p": 0.2}, [-1.0, 0.0, 4.0, 4.5, 25.0, np.nan], {"loc": 3}),
]


@pytest.mark.parametrize("name,method,params,mixed,extra_kw", _ISSUE186_CASES, ids=[c[0] for c in _ISSUE186_CASES])
def test_issue186_nan_observation_preserved_numpy_proxy_and_fixed(name, method, params, mixed, extra_kw):
    ref_fn = getattr(getattr(stats, name), method)
    proxy_fn = getattr(getattr(inference, name), method)
    fixed = get_distribution(name, backend="numpy", use_lut=False)
    fixed_fn = getattr(fixed, method)

    # Scalar NaN
    scalar_fixed = fixed_fn(np.nan, **params)
    scalar_proxy = proxy_fn(np.nan, backend="numpy", **params)
    assert np.isnan(scalar_fixed) and np.isnan(scalar_proxy)

    # Mixed array with interior, out-of-support, and NaN
    arr = np.asarray(mixed, dtype=np.float64)
    expected = ref_fn(arr, **params)
    actual_fixed = fixed_fn(arr, **params)
    actual_proxy = proxy_fn(arr, backend="numpy", **params)
    assert actual_fixed.shape == arr.shape and actual_fixed.dtype == np.float64
    assert_allclose(actual_fixed, expected, rtol=1e-11, atol=1e-12, equal_nan=True)
    assert_allclose(actual_proxy, expected, rtol=1e-11, atol=1e-12, equal_nan=True)

    # With loc/scale when supported
    if extra_kw:
        shifted = arr + float(extra_kw.get("loc", 0.0))
        expected_loc = ref_fn(shifted, **params, **extra_kw)
        actual_loc = fixed_fn(shifted, **params, **extra_kw)
        assert_allclose(actual_loc, expected_loc, rtol=1e-11, atol=1e-12, equal_nan=True)


def test_issue186_discrete_boundary_edge_cases_preserved():
    assert_allclose(inference.poisson.pmf(0.0, mu=0.0, backend="numpy"), 1.0)
    assert np.isnan(inference.poisson.pmf(np.nan, mu=0.0, backend="numpy"))
    assert_allclose(inference.binom.pmf(0.0, n=5, p=0.0, backend="numpy"), 1.0)
    assert np.isnan(inference.binom.pmf(np.nan, n=5, p=0.0, backend="numpy"))
    assert np.isnan(inference.uniform.pdf(0.5, scale=np.nan, backend="numpy"))
    assert np.isnan(inference.chi2.pdf(1.0, df=np.nan, backend="numpy"))


@pytest.mark.parametrize("name,method,params,mixed,extra_kw", _ISSUE186_CASES, ids=[c[0] for c in _ISSUE186_CASES])
def test_issue186_nan_observation_preserved_torch_cpu(name, method, params, mixed, extra_kw):
    torch = pytest.importorskip("torch")
    ref_fn = getattr(getattr(stats, name), method)
    fixed = get_distribution(name, backend="torch", device="cpu", use_lut=False)
    arr = torch.tensor(mixed, dtype=torch.float64, device="cpu")
    actual = getattr(fixed, method)(arr, **params)
    expected = ref_fn(np.asarray(mixed, dtype=np.float64), **params)
    assert isinstance(actual, torch.Tensor) and actual.device.type == "cpu" and actual.dtype == torch.float64
    assert actual.shape == arr.shape
    assert_allclose(actual.numpy(), expected, rtol=1e-11, atol=1e-12, equal_nan=True)
    # Scalar NaN via proxy
    proxy_res = getattr(getattr(inference, name), method)(
        torch.tensor(float("nan"), dtype=torch.float64, device="cpu"), **params,
    )
    assert isinstance(proxy_res, torch.Tensor) and bool(torch.isnan(proxy_res))


@pytest.mark.gpu
@pytest.mark.parametrize("name,method,params,mixed,extra_kw", _ISSUE186_CASES, ids=[c[0] for c in _ISSUE186_CASES])
def test_issue186_nan_observation_preserved_cupy_gpu(name, method, params, mixed, extra_kw):
    cp = _require_cupy_gpu()
    ref_fn = getattr(getattr(stats, name), method)
    fixed = get_distribution(name, backend="cupy", use_lut=False)
    arr = cp.asarray(mixed, dtype=cp.float64)
    actual = getattr(fixed, method)(arr, **params)
    expected = ref_fn(np.asarray(mixed, dtype=np.float64), **params)
    assert isinstance(actual, cp.ndarray) and actual.dtype == cp.float64 and actual.shape == arr.shape
    assert_allclose(cp.asnumpy(actual), expected, rtol=1e-11, atol=1e-12, equal_nan=True)


@pytest.mark.gpu
@pytest.mark.parametrize("name,method,params,mixed,extra_kw", _ISSUE186_CASES, ids=[c[0] for c in _ISSUE186_CASES])
def test_issue186_nan_observation_preserved_torch_gpu(name, method, params, mixed, extra_kw):
    torch = _require_torch_gpu()
    ref_fn = getattr(getattr(stats, name), method)
    fixed = get_distribution(name, backend="torch", device="cuda", use_lut=False)
    arr = torch.tensor(mixed, dtype=torch.float64, device="cuda")
    actual = getattr(fixed, method)(arr, **params)
    expected = ref_fn(np.asarray(mixed, dtype=np.float64), **params)
    assert isinstance(actual, torch.Tensor) and actual.is_cuda and actual.dtype == torch.float64
    assert_allclose(actual.detach().cpu().numpy(), expected, rtol=1e-11, atol=1e-12, equal_nan=True)


# =============================================================================
# Issue #201: Torch small-shape incomplete-beta fallback & quantiles
# =============================================================================

_ISSUE201_CASES = [
    ("beta", {"a": 0.5, "b": 0.5}, np.array([0.05, 0.25, 0.5, 0.75, 0.95]), np.array([0.05, 0.1, 0.5, 0.9, 0.95])),
    ("beta", {"a": 0.2, "b": 3.5}, np.array([0.01, 0.05, 0.2, 0.6]), np.array([0.05, 0.25, 0.5, 0.9])),
    ("beta", {"a": 3.5, "b": 0.2}, np.array([0.4, 0.8, 0.95, 0.99]), np.array([0.1, 0.5, 0.75, 0.95])),
    ("t", {"df": 1.0}, np.array([-2.0, -0.5, 0.25, 0.5, 0.75, 3.0]), np.array([0.05, 0.1, 0.5, 0.9, 0.95])),
    ("t", {"df": 0.5}, np.array([-1.0, 0.25, 1.5]), np.array([0.1, 0.5, 0.9])),
    ("f", {"dfn": 1.0, "dfd": 10.0}, np.array([0.05, 0.25, 0.5, 0.75, 3.0]), np.array([0.05, 0.1, 0.5, 0.9, 0.95])),
    ("f", {"dfn": 0.5, "dfd": 8.0}, np.array([0.1, 0.5, 2.0]), np.array([0.1, 0.5, 0.9])),
]


@pytest.mark.parametrize("use_lut", [True, False])
@pytest.mark.parametrize("name,params,x,q", _ISSUE201_CASES, ids=[f"{c[0]}_{i}" for i, c in enumerate(_ISSUE201_CASES)])
def test_issue201_torch_cpu_small_shape_cdf_sf_ppf_isf_and_roundtrip(name, params, x, q, use_lut):
    torch = pytest.importorskip("torch")
    ref = getattr(stats, name)
    fixed = get_distribution(name, backend="torch", device="cpu", use_lut=use_lut)

    # Scalar & array inputs, CDF / SF / PPF / ISF
    cdf_val = fixed.cdf(x, **params).detach().cpu().numpy()
    sf_val = fixed.sf(x, **params).detach().cpu().numpy()
    ppf_val = fixed.ppf(q, **params).detach().cpu().numpy()
    isf_val = fixed.isf(q, **params).detach().cpu().numpy()

    tol_cdf = 1e-10 if not use_lut else 1e-5
    assert_allclose(cdf_val, ref.cdf(x, **params), atol=tol_cdf, rtol=tol_cdf)
    assert_allclose(sf_val, ref.sf(x, **params), atol=tol_cdf, rtol=tol_cdf)
    assert_allclose(ppf_val, ref.ppf(q, **params), atol=1e-9, rtol=1e-9)
    assert_allclose(isf_val, ref.isf(q, **params), atol=1e-9, rtol=1e-9)

    # Monotonicity and round-trip
    assert np.all(np.diff(cdf_val) >= 0.0)
    assert np.all(np.diff(ppf_val) >= 0.0)
    rt = fixed.cdf(ppf_val, **params).detach().cpu().numpy()
    assert_allclose(rt, q, atol=tol_cdf, rtol=tol_cdf)

    # Scalar check + proxy check
    scalar_q = fixed.ppf(0.9, **params)
    assert scalar_q.ndim == 0
    assert_allclose(float(scalar_q), ref.ppf(0.9, **params), atol=1e-9, rtol=1e-9)
    proxy_q = getattr(inference, name).ppf(
        torch.tensor(q, dtype=torch.float64), backend="torch", device="cpu", use_lut=use_lut, **params,
    )
    assert_allclose(proxy_q.numpy(), ref.ppf(q, **params), atol=1e-9, rtol=1e-9)


def test_issue201_direct_fallback_lentz_and_newton_edges():
    """Directly exercise _betainc_integral and _betaincinv_newton regardless of native torch.special."""
    torch = pytest.importorskip("torch")
    sf = TorchSpecialFunctions(device="cpu", use_lut=False)

    # Empty tensor, boundaries, and NaN
    empty = torch.empty((0,), dtype=torch.float64)
    assert sf._betainc_integral(0.5, 0.5, empty).shape == (0,)
    assert sf._betaincinv_newton(0.5, 0.5, empty).shape == (0,)

    edges = torch.tensor([-0.1, 0.0, 0.5, 1.0, 1.5, float("nan")], dtype=torch.float64)
    out_c = sf._betainc_integral(0.5, 0.5, edges).numpy()
    assert_allclose(out_c[:5], [0.0, 0.0, 0.5, 1.0, 1.0], atol=1e-13)
    assert np.isnan(out_c[5])

    out_q = sf._betaincinv_newton(0.5, 0.5, edges).numpy()
    assert_allclose(out_q[:5], [0.0, 0.0, 0.5, 1.0, 1.0], atol=1e-13)
    assert np.isnan(out_q[5])

    # Large shape parameters (beta_ab would underflow in non-log space)
    x_big = torch.tensor([0.45, 0.5, 0.55], dtype=torch.float64)
    assert_allclose(
        sf._betainc_integral(500.0, 500.0, x_big).numpy(),
        stats.beta.cdf(x_big.numpy(), 500.0, 500.0),
        atol=1e-11, rtol=1e-11,
    )
    q_big = torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64)
    assert_allclose(
        sf._betaincinv_newton(500.0, 500.0, q_big).numpy(),
        stats.beta.ppf(q_big.numpy(), 500.0, 500.0),
        atol=1e-11, rtol=1e-11,
    )


@pytest.mark.gpu
@pytest.mark.parametrize("use_lut", [True, False])
@pytest.mark.parametrize("name,params,x,q", _ISSUE201_CASES[:6])
def test_issue201_torch_cuda_small_shape_matches_reference(name, params, x, q, use_lut):
    torch = _require_torch_gpu()
    ref = getattr(stats, name)
    fixed = get_distribution(name, backend="torch", device="cuda", use_lut=use_lut)
    xt = torch.tensor(x, dtype=torch.float64, device="cuda")
    qt = torch.tensor(q, dtype=torch.float64, device="cuda")

    cdf_val = fixed.cdf(xt, **params)
    ppf_val = fixed.ppf(qt, **params)
    assert cdf_val.is_cuda and ppf_val.is_cuda
    assert cdf_val.dtype == torch.float64 and ppf_val.dtype == torch.float64
    tol_cdf = 1e-10 if not use_lut else 1e-5
    assert_allclose(cdf_val.detach().cpu().numpy(), ref.cdf(x, **params), atol=tol_cdf, rtol=tol_cdf)
    assert_allclose(ppf_val.detach().cpu().numpy(), ref.ppf(q, **params), atol=1e-9, rtol=1e-9)


# =============================================================================
# Issue #200: Multidimensional bootstrap statistic_hint='mean'
# =============================================================================

@pytest.mark.parametrize("shape", [(12,), (12, 1), (12, 3)])
@pytest.mark.parametrize("strategy,extra", [
    ("iid", {}),
    ("stratified", {"strata": np.array([0] * 6 + [1] * 6)}),
    ("block", {"block_size": 3}),
    ("cluster", {"clusters": np.repeat(np.arange(4), 3)}),
    ("cluster", {"clusters": np.array([0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2])}),
])
def test_issue200_mean_hint_matches_unhinted_across_shapes_and_strategies_numpy(shape, strategy, extra):
    rows = np.arange(float(np.prod(shape))).reshape(shape)
    common = dict(n_resamples=31, random_state=13, strategy=strategy, backend="numpy", **extra)
    ordinary = bootstrap_statistic(np.mean, rows, **common)
    hinted = bootstrap_statistic(np.mean, rows, statistic_hint="mean", **common)
    assert hinted.samples.shape == (31,)
    assert_allclose(hinted.observed, ordinary.observed, atol=1e-14)
    assert_allclose(hinted.samples, ordinary.samples, rtol=1e-12, atol=1e-12)


def test_issue200_mean_hint_rejects_multiple_arrays():
    x = np.arange(6.0).reshape(6, 1)
    with pytest.raises(ValueError, match="single input array"):
        bootstrap_statistic(
            lambda a, b: float(np.mean(a) + np.mean(b)),
            x, x, n_resamples=5, backend="numpy", statistic_hint="mean",
        )


@pytest.mark.parametrize("shape", [(12,), (12, 1), (12, 3)])
def test_issue200_mean_hint_torch_preserves_backend_device_and_matches_unhinted(shape):
    torch = pytest.importorskip("torch")
    rows = torch.arange(float(np.prod(shape)), dtype=torch.float64, device="cpu").reshape(shape)
    common = dict(n_resamples=25, random_state=5, backend="torch")
    ordinary = bootstrap_statistic(lambda x: x.mean(), rows, **common)
    hinted = bootstrap_statistic(lambda x: x.mean(), rows, statistic_hint="mean", **common)
    assert isinstance(hinted.samples, torch.Tensor)
    assert hinted.samples.device == ordinary.samples.device
    if not torch.cuda.is_available():
        assert hinted.samples.device.type == "cpu"
    assert_allclose(
        hinted.samples.detach().cpu().numpy(),
        ordinary.samples.detach().cpu().numpy(),
        rtol=1e-12, atol=1e-12,
    )


@pytest.mark.gpu
@pytest.mark.parametrize("shape", [(12,), (12, 1), (12, 3)])
def test_issue200_mean_hint_cupy_and_torch_gpu(shape):
    cp = _require_cupy_gpu()
    rows_cp = cp.arange(float(np.prod(shape)), dtype=cp.float64).reshape(shape)
    common_cp = dict(n_resamples=25, random_state=5, backend="cupy")
    ord_cp = bootstrap_statistic(lambda x: cp.mean(x), rows_cp, **common_cp)
    hint_cp = bootstrap_statistic(lambda x: cp.mean(x), rows_cp, statistic_hint="mean", **common_cp)
    assert isinstance(hint_cp.samples, cp.ndarray)
    assert_allclose(cp.asnumpy(hint_cp.samples), cp.asnumpy(ord_cp.samples), rtol=1e-12, atol=1e-12)

    torch = _require_torch_gpu()
    rows_t = torch.arange(float(np.prod(shape)), dtype=torch.float64, device="cuda").reshape(shape)
    common_t = dict(n_resamples=25, random_state=5, backend="torch")
    ord_t = bootstrap_statistic(lambda x: x.mean(), rows_t, **common_t)
    hint_t = bootstrap_statistic(lambda x: x.mean(), rows_t, statistic_hint="mean", **common_t)
    assert isinstance(hint_t.samples, torch.Tensor) and hint_t.samples.is_cuda
    assert_allclose(hint_t.samples.detach().cpu().numpy(), ord_t.samples.detach().cpu().numpy(), rtol=1e-12, atol=1e-12)


# =============================================================================
# Issue #209: Enforce force_vectorized=True on every resampling batch
# =============================================================================

@pytest.mark.parametrize("failure_mode", ["shape_mismatch", "exception"])
@pytest.mark.parametrize("strategy,extra,multi", [
    ("iid", {}, False),
    ("iid", {}, True),
    ("stratified", {"strata": np.array([0] * 5 + [1] * 5)}, False),
    ("stratified", {"strata": np.array([0] * 5 + [1] * 5)}, True),
    ("block", {"block_size": 2}, False),
    ("cluster", {"clusters": np.repeat(np.arange(5), 2)}, False),
])
def test_issue209_bootstrap_force_vectorized_enforced_on_later_batch(failure_mode, strategy, extra, multi):
    data = np.arange(10.0)
    calls = []

    def bad_on_last_batch(*arrays):
        arr = arrays[0]
        calls.append(arr.shape)
        if arr.ndim == 2 and arr.shape[0] > 1:
            return arr.mean(axis=1)
        if arr.ndim == 2 and arr.shape[0] == 1:
            if failure_mode == "exception":
                raise RuntimeError("late batch failure")
            return float(arr.mean())  # 0-D scalar, invalid for batch_size=1
        return float(arr.mean())

    args = (data, data) if multi else (data,)
    with pytest.raises(ValueError, match="force_vectorized=True"):
        bootstrap_statistic(
            bad_on_last_batch,
            *args,
            n_resamples=1025,
            strategy=strategy,
            force_vectorized=True,
            random_state=1,
            backend="numpy",
            **extra,
        )
    # Observed call + 1+ multi-row batches + failing final 1-row batch, NO scalar fallback!
    assert calls[0] == (10,)
    assert len(calls) >= 3
    assert all(len(shape) == 2 and shape[0] > 1 for shape in calls[1:-1])
    assert calls[-1] == (1, 10)


@pytest.mark.parametrize("failure_mode", ["shape_mismatch", "exception"])
@pytest.mark.parametrize("strategy,extra", [
    ("iid", {}),
    ("stratified", {"strata": np.array([0] * 5 + [1] * 5)}),
    ("grouped", {"groups": np.array([0] * 5 + [1] * 5)}),
])
def test_issue209_permutation_force_vectorized_enforced_on_later_batch(failure_mode, strategy, extra):
    x = np.arange(10.0)
    y = np.arange(10.0) * 2.0
    calls = []

    def bad_on_last_batch(X_arr, y_arr):
        calls.append(y_arr.shape)
        if y_arr.ndim == 2 and y_arr.shape[0] > 1:
            return y_arr.mean(axis=1)
        if y_arr.ndim == 2 and y_arr.shape[0] == 1:
            if failure_mode == "exception":
                raise RuntimeError("late permutation batch failure")
            return float(y_arr.mean())
        return float(y_arr.mean())

    with pytest.raises(ValueError, match="force_vectorized=True"):
        permutation_test(
            bad_on_last_batch,
            x,
            y,
            n_resamples=1025,
            strategy=strategy,
            force_vectorized=True,
            random_state=1,
            backend="numpy",
            **extra,
        )
    assert calls[0] == (10,)
    assert len(calls) >= 3
    assert all(len(shape) == 2 and shape[0] > 1 for shape in calls[1:-1])
    assert calls[-1] == (1, 10)


def test_issue209_default_force_vectorized_false_still_falls_back_on_later_batch():
    data = np.arange(10.0)

    def scalar_on_one_row(arr):
        if arr.ndim == 2 and arr.shape[0] > 1:
            return arr.mean(axis=1)
        return float(arr.mean())

    res = bootstrap_statistic(
        scalar_on_one_row, data, n_resamples=1025, random_state=1,
        force_vectorized=False, backend="numpy",
    )
    assert res.samples.shape == (1025,) and np.isfinite(res.samples).all()


@pytest.mark.gpu
def test_issue209_force_vectorized_enforced_on_cupy_and_torch_gpu():
    cp = _require_cupy_gpu()
    x_cp = cp.arange(10.0)
    calls_cp = []

    def bad_cp(arr):
        calls_cp.append(arr.shape)
        if arr.ndim == 2 and arr.shape[0] > 1:
            return cp.mean(arr, axis=1)
        return float(cp.mean(arr))

    with pytest.raises(ValueError, match="force_vectorized=True"):
        bootstrap_statistic(
            bad_cp, x_cp, n_resamples=2049, force_vectorized=True, random_state=1, backend="cupy",
        )
    assert calls_cp == [(10,), (2048, 10), (1, 10)]

    torch = _require_torch_gpu()
    x_t = torch.arange(10.0, dtype=torch.float64, device="cuda")
    calls_t = []

    def bad_t(arr):
        calls_t.append(tuple(arr.shape))
        if arr.ndim == 2 and arr.shape[0] > 1:
            return arr.mean(dim=1)
        return float(arr.mean().item())

    with pytest.raises(ValueError, match="force_vectorized=True"):
        bootstrap_statistic(
            bad_t, x_t, n_resamples=2049, force_vectorized=True, random_state=1, backend="torch",
        )
    assert calls_t == [(10,), (2048, 10), (1, 10)]

    # Permutation GPU late-batch enforcement
    calls_perm = []

    def bad_perm_t(X_arr, y_arr):
        calls_perm.append(tuple(y_arr.shape))
        if y_arr.ndim == 2 and y_arr.shape[0] > 1:
            return y_arr.mean(dim=1)
        return float(y_arr.mean().item())

    with pytest.raises(ValueError, match="force_vectorized=True"):
        permutation_test(
            bad_perm_t, x_t, x_t, n_resamples=2049, force_vectorized=True, random_state=1, backend="torch",
        )
    assert calls_perm == [(10,), (2048, 10), (1, 10)]


# =============================================================================
# Issue #214: Reject missing grouping labels before generic resampling
# =============================================================================

_MISSING_LABEL_CASES = [
    np.array([0.0, 0.0, np.nan, np.nan]),
    np.array([np.nan, np.nan, np.nan, np.nan]),
    [0, 0, None, 1],
    ["a", "a", np.nan, "b"],
    np.ma.array([0, 0, 1, 1], mask=[False, False, True, False]),
]


@pytest.mark.parametrize("bad_labels", _MISSING_LABEL_CASES)
def test_issue214_reject_missing_labels_free_functions_and_estimator_wrappers(bad_labels):
    x = np.arange(1.0, 5.0)
    model = LinearRegression(device="cpu", compute_inference=False)

    with pytest.raises(ValueError, match="nonmissing"):
        bootstrap_statistic(
            np.mean, x, strategy="stratified", strata=bad_labels, n_resamples=7, random_state=1, backend="numpy",
        )
    with pytest.raises(ValueError, match="nonmissing"):
        bootstrap_statistic(
            np.mean, x, strategy="cluster", clusters=bad_labels, n_resamples=7, random_state=1, backend="numpy",
        )
    with pytest.raises(ValueError, match="nonmissing|finite"):
        model.bootstrap_statistic(
            np.mean, x, strategy="stratified", strata=bad_labels, n_resamples=7, random_state=1, backend="numpy",
        )
    for strategy, kw_name in (("stratified", "strata"), ("grouped", "groups")):
        with pytest.raises(ValueError, match="nonmissing"):
            permutation_test(
                lambda X_, y_: y_.mean(axis=-1), x, x, strategy=strategy,
                n_resamples=7, random_state=1, backend="numpy", **{kw_name: bad_labels},
            )
        with pytest.raises(ValueError, match="nonmissing|finite"):
            model.permutation_test(
                lambda X_, y_: y_.mean(axis=-1), x, x, strategy=strategy,
                n_resamples=7, random_state=1, backend="numpy", **{kw_name: bad_labels},
            )


def test_issue214_valid_labels_preserve_permutation_multiset_and_group_membership():
    x = np.arange(1.0, 7.0)
    y = np.array([10.0, 20.0, 30.0, 100.0, 200.0, 300.0])
    labels = np.array([0, 0, 0, 1, 1, 1])

    for strategy, kw_name in (("stratified", "strata"), ("grouped", "groups")):
        seen = []

        def check_perm(X_, y_):
            if y_.ndim == 2:
                for row in y_:
                    seen.append(row.copy())
                return y_.mean(axis=-1)
            return float(y_.mean())

        res = permutation_test(
            check_perm, x, y, strategy=strategy, n_resamples=15, random_state=3,
            backend="numpy", **{kw_name: labels},
        )
        assert_allclose(res.samples, np.full(15, y.mean()), atol=1e-12)
        assert_allclose(res.pvalue, 1.0)
        assert len(seen) == 15
        for row in seen:
            assert_allclose(np.sort(row[:3]), [10.0, 20.0, 30.0])
            assert_allclose(np.sort(row[3:]), [100.0, 200.0, 300.0])


def test_issue214_reject_missing_labels_torch_cpu():
    torch = pytest.importorskip("torch")
    x = torch.arange(1.0, 5.0, dtype=torch.float64)
    labels = torch.tensor([0.0, 0.0, float("nan"), float("nan")], dtype=torch.float64)
    with pytest.raises(ValueError, match="nonmissing"):
        bootstrap_statistic(lambda a: a.mean(), x, strategy="stratified", strata=labels, n_resamples=5, backend="torch")
    with pytest.raises(ValueError, match="nonmissing"):
        permutation_test(lambda X_, y_: y_.mean(), x, x, strategy="grouped", groups=labels, n_resamples=5, backend="torch")


@pytest.mark.gpu
def test_issue214_reject_missing_labels_cupy_and_torch_gpu():
    cp = _require_cupy_gpu()
    x_cp = cp.arange(1.0, 5.0)
    bad_cp = cp.asarray([0.0, 0.0, cp.nan, cp.nan])
    with pytest.raises(ValueError, match="nonmissing"):
        bootstrap_statistic(lambda a: cp.mean(a), x_cp, strategy="stratified", strata=bad_cp, n_resamples=5, backend="cupy")
    with pytest.raises(ValueError, match="nonmissing"):
        permutation_test(lambda X_, y_: cp.mean(y_), x_cp, x_cp, strategy="grouped", groups=bad_cp, n_resamples=5, backend="cupy")

    torch = _require_torch_gpu()
    x_t = torch.arange(1.0, 5.0, dtype=torch.float64, device="cuda")
    bad_t = torch.tensor([0.0, 0.0, float("nan"), float("nan")], dtype=torch.float64, device="cuda")
    with pytest.raises(ValueError, match="nonmissing"):
        bootstrap_statistic(lambda a: a.mean(), x_t, strategy="stratified", strata=bad_t, n_resamples=5, backend="torch")
    with pytest.raises(ValueError, match="nonmissing"):
        permutation_test(lambda X_, y_: y_.mean(), x_t, x_t, strategy="grouped", groups=bad_t, n_resamples=5, backend="torch")


# =============================================================================
# Issue #223 & #231: Torch shape checks + strict explicit device enforcement
# =============================================================================

def test_issue223_gam_predict_accepts_1d_multivariate_torch_vector(monkeypatch):
    torch = pytest.importorskip("torch")
    from statgpu.backends import TorchBackend

    rng = np.random.default_rng(19)
    X_np = rng.uniform(-1.0, 1.0, size=(40, 2))
    y_np = np.sin(X_np[:, 0]) + 0.5 * X_np[:, 1] ** 2

    gam_np = GAM(n_splines=6, lam=1.0, device="cpu").fit(X_np, y_np)
    expected = gam_np.predict(X_np[0])

    # Run GAM on Torch CPU without requiring CUDA
    backend = TorchBackend(device="cpu")
    gam_t = GAM(n_splines=6, lam=1.0, device="cpu")
    monkeypatch.setattr(gam_t, "_get_xp", lambda: backend.xp)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    gam_t.fit(torch.tensor(X_np, dtype=torch.float64), torch.tensor(y_np, dtype=torch.float64))
    pred_vec = gam_t.predict(torch.tensor(X_np[0], dtype=torch.float64))
    pred_mat = gam_t.predict(torch.tensor(X_np[:1], dtype=torch.float64))
    assert pred_vec.shape == (1,)
    assert_allclose(pred_vec, pred_mat, rtol=1e-12, atol=1e-12)
    assert_allclose(pred_vec, expected, rtol=1e-10, atol=1e-10)


def test_issue231_auto_backend_from_device_strict_no_silent_fallback(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="device='torch'"):
        _kernel_common._auto_backend_from_device("torch")
    try:
        import cupy as cp
        monkeypatch.setattr(cp.cuda.runtime, "getDeviceCount", lambda: 0)
    except ImportError:
        pass
    with pytest.raises(RuntimeError, match="cupy CUDA"):
        _kernel_common._auto_backend_from_device("cuda")


def test_issue231_global_set_device_cuda_is_strict_for_auto_estimators(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(_device_manager, "_cupy_available", False)
    monkeypatch.setattr(_device_manager, "_torch_available", False)
    monkeypatch.setattr(_device_manager, "_cuda_available", False)
    monkeypatch.setattr(_device_manager, "_current_device", Device.AUTO)
    try:
        import cupy as cp
        monkeypatch.setattr(cp.cuda.runtime, "getDeviceCount", lambda: 0)
    except ImportError:
        pass

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        set_device("cuda")
    try:
        X_np = np.linspace(-1.0, 1.0, 12)[:, None]
        y_np = np.sin(X_np[:, 0])
        X_t = torch.tensor(X_np, dtype=torch.float64, device="cpu")
        with pytest.raises(RuntimeError, match="CuPy CUDA|cupy CUDA"):
            SplineTransformer(n_knots=5, device="auto").fit(X_t)
        with pytest.raises(RuntimeError, match="CuPy CUDA|cupy CUDA"):
            KernelRegression(bandwidth=0.5, device="auto").fit(X_np, y_np)
        with pytest.raises(RuntimeError, match="CuPy CUDA|cupy CUDA"):
            KernelDensityEstimator(bandwidth=0.5, device="auto").fit(X_np)
    finally:
        set_device("auto")


def test_issue231_spline_transform_stays_on_fitted_backend_and_device(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(_device_manager, "_current_device", Device.AUTO)
    X_np = np.linspace(-1.0, 1.0, 20).reshape(10, 2)
    X_t = torch.tensor(X_np, dtype=torch.float64, device="cpu")

    # Fitted with device="cpu" -> NumPy; transforming a Torch tensor stays NumPy!
    sp_cpu = SplineTransformer(n_knots=4, device="cpu").fit(X_t)
    assert all(isinstance(k, np.ndarray) for k in sp_cpu.knots_)
    out_from_torch = sp_cpu.transform(X_t[:2])
    assert isinstance(out_from_torch, np.ndarray)
    assert all(isinstance(k, np.ndarray) for k in sp_cpu.knots_)

    # Fitted with device="auto" on Torch CPU -> stays Torch CPU even when transforming NumPy!
    sp_torch = SplineTransformer(n_knots=4, device="auto").fit(X_t)
    assert all(isinstance(k, torch.Tensor) and k.device.type == "cpu" for k in sp_torch.knots_)
    out_from_np = sp_torch.transform(X_np[:2])
    assert isinstance(out_from_np, torch.Tensor) and out_from_np.device.type == "cpu"
    assert_allclose(out_from_np.numpy(), out_from_torch, atol=1e-12)


@pytest.mark.gpu
def test_issue223_and_231_physical_gpu_strict_routing_and_torch_widths():
    cp = _require_cupy_gpu()
    torch = _require_torch_gpu()
    X_np = np.array([[-1.0, 0.0], [0.0, 2.0], [1.0, -1.0], [2.0, 1.0], [0.5, 0.5], [-0.5, 1.5]])
    y_np = np.sin(X_np[:, 0]) + 0.3 * X_np[:, 1]
    X_tcpu = torch.tensor(X_np, dtype=torch.float64, device="cpu")

    # KernelRegression strict explicit Torch CUDA & CuPy CUDA from CPU inputs
    kr_ref = KernelRegression(
        kernel_metric="diagonal", bandwidth_per_feature=[0.5, 0.8], backend="numpy", device="cpu",
    ).fit(X_np, y_np)
    kr_tgpu = KernelRegression(
        kernel_metric="diagonal", bandwidth_per_feature=[0.5, 0.8], device="torch",
    ).fit(X_tcpu, y_np)
    assert isinstance(kr_tgpu.samples_, torch.Tensor) and kr_tgpu.samples_.is_cuda
    pred_tgpu = kr_tgpu.predict(X_tcpu[0])  # #223 1D vector query on Torch CUDA
    assert isinstance(pred_tgpu, torch.Tensor) and pred_tgpu.is_cuda
    assert_allclose(pred_tgpu.detach().cpu().numpy(), kr_ref.predict(X_np[0]), rtol=1e-10, atol=1e-10)

    kr_cgpu = KernelRegression(
        kernel_metric="diagonal", bandwidth_per_feature=0.6, device="cuda",
    ).fit(X_tcpu, y_np)
    assert isinstance(kr_cgpu.samples_, cp.ndarray)
    pred_cgpu = kr_cgpu.predict(X_tcpu[0])
    assert isinstance(pred_cgpu, cp.ndarray)

    # Contradictory backend/device still rejected on GPU machine
    with pytest.raises(ValueError, match="requires backend="):
        KernelRegression(device="torch", backend="numpy").fit(X_np, y_np)
    with pytest.raises(ValueError, match="requires backend="):
        KernelRegression(device="cuda", backend="torch").fit(X_np, y_np)

    # SplineTransformer strict explicit Torch CUDA & CuPy CUDA from Torch CPU input
    sp_ref = SplineTransformer(n_knots=4, device="cpu").fit(X_np)
    sp_tgpu = SplineTransformer(n_knots=4, device="torch").fit(X_tcpu)
    assert all(isinstance(k, torch.Tensor) and k.is_cuda for k in sp_tgpu.knots_)
    out_tgpu = sp_tgpu.transform(X_tcpu[0])  # #223 1D vector query on Torch CUDA
    assert isinstance(out_tgpu, torch.Tensor) and out_tgpu.is_cuda
    assert_allclose(out_tgpu.detach().cpu().numpy(), sp_ref.transform(X_np[0]), rtol=1e-12, atol=1e-12)

    sp_cgpu = SplineTransformer(n_knots=4, device="cuda").fit(X_tcpu)
    assert all(isinstance(k, cp.ndarray) for k in sp_cgpu.knots_)
    out_cgpu = sp_cgpu.transform(X_tcpu[0])
    assert isinstance(out_cgpu, cp.ndarray)
    assert_allclose(cp.asnumpy(out_cgpu), sp_ref.transform(X_np[0]), rtol=1e-12, atol=1e-12)

    # GAM on Torch CUDA accepts 1D multivariate Torch query vector
    rng = np.random.default_rng(29)
    Xg = rng.uniform(-1.0, 1.0, size=(50, 2))
    yg = np.sin(Xg[:, 0]) + 0.4 * Xg[:, 1]
    gam_cpu = GAM(n_splines=6, lam=1.0, device="cpu").fit(Xg, yg)
    gam_tgpu = GAM(n_splines=6, lam=1.0, device="torch").fit(Xg, yg)
    assert isinstance(gam_tgpu.coef_, torch.Tensor) and gam_tgpu.coef_.is_cuda
    pred_gam = gam_tgpu.predict(torch.tensor(Xg[0], dtype=torch.float64, device="cuda"))
    assert_allclose(pred_gam, gam_cpu.predict(Xg[0]), rtol=1e-9, atol=1e-9)
