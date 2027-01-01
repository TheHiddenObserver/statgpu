"""Comprehensive regressions for P1 Batch 2 correctness fixes.

Covers:
- #180: Reject unsupported HC/HAC cov_type and hac_maxlags on debiased inference,
  record cov_type='nonrobust', and align PenalizedLinearRegression.summary()
- #181: Explicit GAM.fit(X, y=None, sample_weight=None) rejecting sample_weight
  and unknown kwargs early without mutating state
- #217: Weighted summed-loss RKHS KernelRidge & KernelRidgeCV across backends
- #219: Constructor gamma forwarding for chi2 / chi-squared kernels in
  KernelRidge & KernelRidgeCV
- #233: Direct sparse Gaussian stopping='kkt' & converged_ across CPU/GPU
- #234: Strict validation and forwarding of admm_rho in Lasso, LassoCV, and admm_solver
- #184: Upfront NaN/domain/bool validation of KDE confidence_level
- #210: Upfront NaN/domain/bool validation of multiple-testing alpha
- #235: Upfront NaN/domain/bool validation of knockoff FDR target q
"""

from __future__ import annotations

import inspect
import os
import re
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose

from statgpu import (
    ElasticNet,
    Lasso,
    LassoCV,
    LinearRegression,
    PenalizedGLM_CV,
    PenalizedGeneralizedLinearModel,
    PenalizedLinearRegression,
    PenalizedLogisticRegression,
)
from statgpu.backends import _to_numpy
from statgpu.feature_selection import (
    FixedXKnockoffSelector,
    KnockoffSelector,
    fixed_x_knockoff_filter,
    knockoff_filter,
    model_x_knockoff_filter,
)
from statgpu.feature_selection import _knockoff, _knockoff_utils
from statgpu.inference import adjust_pvalues, multipletests
from statgpu.nonparametric.kernel_methods import (
    KernelRidge,
    KernelRidgeCV,
    pairwise_kernels,
)
from statgpu.nonparametric.kernel_smoothing import (
    kde_bootstrap_confidence_interval,
    kde_confidence_interval,
)
from statgpu.nonparametric.kernel_smoothing import _kde as kde_mod
from statgpu.penalties import ElasticNetPenalty, L1Penalty
from statgpu.semiparametric import GAM
from statgpu.semiparametric import _gam as gam_mod
from statgpu.solvers import admm_solver

REQUIRE_PHYSICAL_GPU = os.environ.get("STATGPU_REQUIRE_PHYSICAL_GPU") == "1"

class _ZeroDimItemWrapper:
    ndim = 0
    dtype = None

    def __init__(self, payload):
        self._payload = payload

    def item(self):
        return self._payload


_INVALID_UNIT_INTERVAL = [
    pytest.param(np.nan, id="nan"),
    pytest.param(float("nan"), id="py-nan"),
    pytest.param(np.float64(np.nan), id="np-float64-nan"),
    pytest.param(np.inf, id="pos-inf"),
    pytest.param(-np.inf, id="neg-inf"),
    pytest.param(0.0, id="zero"),
    pytest.param(1.0, id="one"),
    pytest.param(-0.1, id="negative"),
    pytest.param(1.1, id="above-one"),
    pytest.param(True, id="bool-true"),
    pytest.param(False, id="bool-false"),
    pytest.param(np.bool_(True), id="np-bool-true"),
    pytest.param(np.array(np.nan), id="np-0d-nan"),
    pytest.param(np.float32(np.nan), id="np-float32-nan"),
    pytest.param(np.array(True), id="np-0d-bool"),
    pytest.param(np.array([0.5]), id="np-1d-single"),
    pytest.param("0.5", id="str-num"),
    pytest.param(np.array("0.5"), id="np-0d-str"),
    pytest.param(bytearray(b"0.5"), id="bytearray-num"),
    pytest.param(_ZeroDimItemWrapper(bytearray(b"0.5")), id="0d-bytearray-item"),
    pytest.param(_ZeroDimItemWrapper(memoryview(b"0.5")), id="0d-memoryview-item"),
    pytest.param(10**400, id="huge-int-overflow"),
    pytest.param(np.ma.masked, id="np-ma-masked"),
    pytest.param(np.ma.masked_array(0.5, mask=True), id="np-ma-0d-masked"),
    pytest.param(0.5 + 0j, id="complex"),
    pytest.param(None, id="none"),
]


def _assert_gpu_array(arr, backend: str) -> None:
    if backend in ("cuda", "cupy"):
        assert hasattr(arr, "get"), f"Expected CuPy GPU array, got {type(arr)}"
    else:
        assert getattr(arr, "is_cuda", False), f"Expected Torch CUDA tensor, got {type(arr)}"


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


def _heteroskedastic_regression_data(n: int = 120, p: int = 5, seed: int = 180):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    noise_scale = 0.2 + 1.5 * np.abs(X[:, 0])
    y = 1.0 + 2.0 * X[:, 0] - 1.2 * X[:, 1] + rng.normal(scale=noise_scale)
    return X, y


def _kkt_residual(X, y, coef, intercept, alpha, l1_ratio, sample_weight=None):
    w = np.ones(len(y), dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    residual = float(intercept) + X @ np.asarray(coef, dtype=np.float64) - y
    grad = X.T @ (w * residual) / np.sum(w) + float(alpha) * (1.0 - float(l1_ratio)) * np.asarray(coef, dtype=np.float64)
    lam1 = float(alpha) * float(l1_ratio)
    violation = np.maximum(np.abs(grad) - lam1, 0.0)
    active = np.asarray(coef, dtype=np.float64) != 0.0
    violation[active] = np.abs(grad[active] + lam1 * np.sign(coef[active]))
    return float(np.max(violation)) if violation.size else 0.0


def _weighted_krr_analytic(X, y, alpha, sample_weight=None, metric="rbf", **kernel_kwargs):
    K = np.asarray(pairwise_kernels(X, metric=metric, xp=np, **kernel_kwargs), dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    y_2d = y_arr[:, None] if y_arr.ndim == 1 else y_arr
    n = len(X)
    if sample_weight is None:
        dual = np.linalg.solve(K + float(alpha) * np.eye(n), y_2d)
        return K, dual
    w = np.asarray(sample_weight, dtype=np.float64)
    pos = w > 0.0
    sw = np.sqrt(w[pos])
    K_pp = K[np.ix_(pos, pos)]
    A = (sw[:, None] * K_pp) * sw[None, :] + float(alpha) * np.eye(int(np.sum(pos)))
    c_tilde = np.linalg.solve(A, sw[:, None] * y_2d[pos])
    dual = np.zeros((n, y_2d.shape[1]), dtype=np.float64)
    dual[pos] = sw[:, None] * c_tilde
    return K, dual


def _centered_knockoff_pair(n: int = 80, p: int = 4, seed: int = 235):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(np.column_stack([np.ones(n), rng.normal(size=(n, 2 * p))]))
    X = Q[:, 1 : p + 1]
    Xk = Q[:, p + 1 : 2 * p + 1]
    y = 4.0 * X[:, 0] - 2.0 * X[:, 1] + rng.normal(scale=0.5, size=n)
    return X, y, Xk


# =============================================================================
# Issue #180: Debiased inference rejects HC/HAC cov_type and hac_maxlags
# =============================================================================


@pytest.mark.parametrize("cov_type", ["hc0", "hc1", "hc2", "hc3", "hac"])
@pytest.mark.parametrize("inference_method", ["debiased", "auto"])
@pytest.mark.parametrize("factory", [
    lambda cov, method: ElasticNet(
        alpha=0.1, l1_ratio=0.5, device="cpu", solver="fista",
        compute_inference=True, inference_method=method, cov_type=cov,
    ),
    lambda cov, method: PenalizedLinearRegression(
        penalty="l1", alpha=0.1, device="cpu", solver="fista",
        compute_inference=True, inference_method=method, cov_type=cov,
    ),
    lambda cov, method: PenalizedGeneralizedLinearModel(
        loss="squared_error", penalty="elasticnet", alpha=0.1, l1_ratio=0.5,
        device="cpu", solver="fista", compute_inference=True,
        inference_method=method, cov_type=cov,
    ),
], ids=["ElasticNet", "PenalizedLinearRegression", "PenalizedGLM"])
def test_issue180_debiased_rejects_robust_cov_types(cov_type, inference_method, factory):
    X, y = _heteroskedastic_regression_data()
    model = factory(cov_type, inference_method)
    with pytest.raises(NotImplementedError, match="nonrobust"):
        model.fit(X, y)
    assert not getattr(model, "_fitted", False)
    assert getattr(model, "_inference_result", None) is None


@pytest.mark.parametrize("hac_maxlags", [0, 2])
@pytest.mark.parametrize("inference_method", ["debiased", "auto"])
def test_issue180_debiased_rejects_hac_maxlags_even_with_nonrobust(hac_maxlags, inference_method):
    X, y = _heteroskedastic_regression_data()
    model = ElasticNet(
        alpha=0.1, l1_ratio=0.5, device="cpu", solver="fista",
        compute_inference=True, inference_method=inference_method,
        cov_type="nonrobust", hac_maxlags=hac_maxlags,
    )
    with pytest.raises(NotImplementedError, match="hac_maxlags"):
        model.fit(X, y)
    assert not getattr(model, "_fitted", False)


def test_issue180_debiased_invalid_cov_type_raises_value_error():
    X, y = _heteroskedastic_regression_data()
    with pytest.raises(ValueError, match="cov_type"):
        ElasticNet(
            alpha=0.1, l1_ratio=0.5, device="cpu", solver="fista",
            compute_inference=True, inference_method="debiased", cov_type="bogus",
        ).fit(X, y)


def test_issue180_debiased_nonrobust_records_cov_type_and_summary(capsys):
    X, y = _heteroskedastic_regression_data()
    for method in ("debiased", "auto"):
        model = PenalizedLinearRegression(
            penalty="l1", alpha=0.1, device="cpu", solver="coordinate_descent",
            max_iter=3000, tol=1e-8, compute_inference=True,
            inference_method=method, cov_type="nonrobust",
        ).fit(X, y)
        res = model._inference_result
        assert res is not None
        assert res.method == "debiased"
        assert res.cov_type == "nonrobust"
        assert res.metadata.get("covariance_convention") == "nonrobust"
        model.summary()
        out = capsys.readouterr().out
        assert re.search(r"Covariance Type:\s+nonrobust", out)

    # Weighted debiased cov_type="nonrobust" + summary() on post_selection_ols, l2, bootstrap
    w = np.linspace(0.5, 2.0, len(X))
    m_w = PenalizedLinearRegression(
        penalty="l1", alpha=0.1, device="cpu", solver="fista",
        compute_inference=True, inference_method="debiased", cov_type="nonrobust",
    ).fit(X, y, sample_weight=w)
    assert m_w._inference_result.cov_type == "nonrobust"
    assert m_w._inference_result.metadata.get("covariance_convention") == "nonrobust"

    for penalty, method, cov, expected_cov in [
        ("l1", "post_selection_ols", "hc3", "hc3"),
        ("l2", "auto", "hc1", "hc1"),
        ("l1", "bootstrap", "nonrobust", "nonrobust"),
    ]:
        kw = {"cov_type": cov}
        m = PenalizedLinearRegression(
            penalty=penalty, alpha=0.1, device="cpu",
            solver="exact" if penalty == "l2" else "fista",
            compute_inference=True, inference_method=method, **kw,
        )
        if method == "bootstrap":
            m.n_bootstrap = 8
            m.bootstrap_random_state = 1
        m.fit(X, y)
        m.summary()
        out = capsys.readouterr().out
        assert re.search(rf"Covariance Type:\s+{expected_cov}", out)


def test_issue180_penalized_glm_cv_prevalidates_debiased_cov_before_folds(monkeypatch):
    X, y = _heteroskedastic_regression_data()
    from statgpu.linear_model.penalized import _penalized_cv

    called = {"folds": 0}
    orig_split = _penalized_cv.kfold_indices

    def spy_split(*args, **kwargs):
        called["folds"] += 1
        return orig_split(*args, **kwargs)

    monkeypatch.setattr(_penalized_cv, "kfold_indices", spy_split)

    # Test both string penalties and Penalty objects (L1Penalty / ElasticNetPenalty)
    for pen in ("l1", L1Penalty(0.1), ElasticNetPenalty(0.1, 0.5)):
        for kw in ({"cov_type": "hc3"}, {"cov_type": "nonrobust", "hac_maxlags": 2}):
            cv = PenalizedGLM_CV(
                loss="squared_error", penalty=pen, alpha_grid=[0.05, 0.2], cv=2,
                device="cpu", compute_inference=True, inference_method="auto", **kw,
            )
            with pytest.raises(NotImplementedError):
                cv.fit(X, y)
            assert not getattr(cv, "_fitted", False)
    assert called["folds"] == 0, "CV folds should not run when debiased cov_type/hac_maxlags is rejected"

    # Invalid hac_maxlags (-1 / "bogus") raises ValueError consistently on PenalizedGLM_CV
    for bad_lags in (-1, "bogus"):
        cv_bad = PenalizedGLM_CV(
            loss="squared_error", penalty="l1", alpha_grid=[0.05, 0.2], cv=2,
            device="cpu", compute_inference=True, inference_method="debiased",
            cov_type="nonrobust", hac_maxlags=bad_lags,
        )
        with pytest.raises(ValueError):
            cv_bad.fit(X, y)

    # Failed pre-CV refit rolls back ALL prior fitted & inference state cleanly
    monkeypatch.undo()
    cv_ok = PenalizedGLM_CV(
        loss="squared_error", penalty="l1", alpha_grid=[0.05, 0.2], cv=2,
        device="cpu", compute_inference=True, inference_method="debiased",
        cov_type="nonrobust",
    ).fit(X, y)
    assert cv_ok._fitted and cv_ok.coef_ is not None and cv_ok._inference_result is not None
    cv_ok.cov_type = "hc3"
    with pytest.raises(NotImplementedError):
        cv_ok.fit(X, y)
    assert not cv_ok._fitted
    assert cv_ok.coef_ is None
    assert cv_ok.estimator_ is None
    assert cv_ok._inference_result is None
    assert cv_ok._bse is None


def test_issue180_refit_transition_clears_stale_state_and_preserves_other_routes():
    X, y = _heteroskedastic_regression_data()
    model = ElasticNet(
        alpha=0.1, l1_ratio=0.5, device="cpu", solver="fista",
        compute_inference=True, inference_method="debiased", cov_type="nonrobust",
    ).fit(X, y)
    assert model._fitted and model._inference_result is not None

    # Rejected refit must clear stale fitted/inference state
    model.set_params(cov_type="hc3")
    with pytest.raises(NotImplementedError):
        model.fit(X, y)
    assert not model._fitted
    assert model._inference_result is None

    # post_selection_ols with HC3 and HAC must keep working
    for kw in ({"cov_type": "hc3"}, {"cov_type": "hac", "hac_maxlags": 2}):
        m_ps = ElasticNet(
            alpha=0.05, l1_ratio=0.5, device="cpu", solver="fista",
            compute_inference=True, inference_method="post_selection_ols", **kw,
        ).fit(X, y)
        assert m_ps._inference_result is not None
        assert np.isfinite(m_ps._bse).all()

    # compute_inference=False remains allowed even with hc3 / hac_maxlags
    m_off = ElasticNet(
        alpha=0.1, l1_ratio=0.5, device="cpu", solver="fista",
        compute_inference=False, inference_method="debiased",
        cov_type="hc3", hac_maxlags=2,
    ).fit(X, y)
    assert m_off._fitted and m_off._inference_result is None


def test_issue180_formula_route_rejects_robust_debiased():
    pd = pytest.importorskip("pandas")
    pytest.importorskip("patsy")
    X, y = _heteroskedastic_regression_data(n=80, p=3)
    df = pd.DataFrame({"y": y, "x0": X[:, 0], "x1": X[:, 1], "x2": X[:, 2]})
    model = PenalizedLinearRegression(
        penalty="l1", alpha=0.1, device="cpu", solver="fista",
        compute_inference=True, inference_method="debiased", cov_type="hc3",
    )
    with pytest.raises(NotImplementedError, match="nonrobust"):
        model.fit(formula="y ~ x0 + x1 + x2", data=df)


@pytest.mark.gpu
@pytest.mark.parametrize("device", ["cuda", "torch"])
def test_issue180_debiased_covariance_contract_gpu(device):
    if device == "cuda":
        _require_cupy_gpu()
    else:
        _require_torch_gpu()
    X, y = _heteroskedastic_regression_data(n=100, p=4)

    ok = ElasticNet(
        alpha=0.1, l1_ratio=0.5, device=device, solver="fista",
        max_iter=2000, tol=1e-7, compute_inference=True,
        inference_method="debiased", cov_type="nonrobust",
    ).fit(X, y)
    assert ok._inference_result.cov_type == "nonrobust"
    assert ok._inference_result.metadata.get("covariance_convention") == "nonrobust"
    assert np.isfinite(ok._bse).all()

    bad = ElasticNet(
        alpha=0.1, l1_ratio=0.5, device=device, solver="fista",
        compute_inference=True, inference_method="debiased", cov_type="hc3",
    )
    with pytest.raises(NotImplementedError, match="nonrobust"):
        bad.fit(X, y)

    bad_hac = ElasticNet(
        alpha=0.1, l1_ratio=0.5, device=device, solver="fista",
        compute_inference=True, inference_method="auto",
        cov_type="nonrobust", hac_maxlags=2,
    )
    with pytest.raises(NotImplementedError, match="hac_maxlags"):
        bad_hac.fit(X, y)


# =============================================================================
# Issue #181: GAM.fit explicit signature and strict rejection
# =============================================================================


def test_issue181_gam_fit_signature_is_explicit():
    sig = inspect.signature(GAM.fit)
    assert list(sig.parameters) == ["self", "X", "y", "sample_weight"]
    assert all(p.kind != inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    assert sig.parameters["sample_weight"].default is None


def test_issue181_gam_fit_rejects_sample_weight_and_unknown_kwargs_early(monkeypatch):
    rng = np.random.default_rng(181)
    X = rng.uniform(0.0, 1.0, size=(60, 2))
    y = np.sin(2 * np.pi * X[:, 0]) + 0.5 * X[:, 1]

    # Fit a baseline GAM first to verify state preservation on failed refit
    fitted = GAM(n_splines=6, lam=1.0, device="cpu").fit(X, y)
    coef_before = fitted.coef_.copy()
    edf_before = float(fitted.edf_)
    pred_before = fitted.predict(X).copy()

    # sample_weight=None matches omitted sample_weight exactly
    fitted_none = GAM(n_splines=6, lam=1.0, device="cpu").fit(X, y, sample_weight=None)
    assert_allclose(fitted_none.coef_, coef_before, rtol=1e-12, atol=1e-12)

    # Monkeypatch basis construction to prove early rejection
    monkeypatch.setattr(
        GAM,
        "_build_basis",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("_build_basis must not run")),
    )
    monkeypatch.setattr(
        gam_mod,
        "penalized_ls",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("penalized_ls must not run")),
    )

    fresh = GAM(n_splines=6, lam=1.0, device="cpu")
    for w in (np.ones(len(X)), np.linspace(0.5, 2.0, len(X)), np.array([0.0] + [1.0] * (len(X) - 1))):
        with pytest.raises(NotImplementedError, match="sample_weight"):
            fresh.fit(X, y, sample_weight=w)
        assert not getattr(fresh, "_fitted", False)
        assert fresh.coef_ is None

        with pytest.raises(NotImplementedError, match="sample_weight"):
            fitted.fit(X, y, sample_weight=w)
        assert fitted._fitted
        assert_allclose(fitted.coef_, coef_before, rtol=0, atol=0)
        assert fitted.edf_ == edf_before

    with pytest.raises(TypeError, match="bogus_arg"):
        fresh.fit(X, y, bogus_arg=123)
    assert not getattr(fresh, "_fitted", False)

    with pytest.raises(TypeError, match="bogus_arg"):
        fitted.fit(X, y, bogus_arg=123)
    assert fitted._fitted
    assert_allclose(fitted.coef_, coef_before, rtol=0, atol=0)

    with pytest.raises(ValueError, match="y is required"):
        fresh.fit(X, None)

    # Non-finite sample_weight is rejected earlier with ValueError by BaseEstimator finite guard
    w_nan = np.ones(len(X))
    w_nan[0] = np.nan
    with pytest.raises(ValueError):
        fresh.fit(X, y, sample_weight=w_nan)

    # Restore _build_basis before predict and verify sklearn clone compatibility
    monkeypatch.undo()
    assert_allclose(fitted.predict(X), pred_before, rtol=1e-12, atol=1e-12)
    clone = pytest.importorskip("sklearn.base").clone
    cloned = clone(fitted)
    assert cloned.get_params() == fitted.get_params()


@pytest.mark.gpu
@pytest.mark.parametrize("device", ["cuda", "torch"])
def test_issue181_gam_fit_gpu(device):
    if device == "cuda":
        _require_cupy_gpu()
    else:
        _require_torch_gpu()
    rng = np.random.default_rng(181)
    X = rng.uniform(0.0, 1.0, size=(50, 2))
    y = np.sin(2 * np.pi * X[:, 0]) + X[:, 1]
    model = GAM(n_splines=6, lam=1.0, device=device)
    with pytest.raises(NotImplementedError, match="sample_weight"):
        model.fit(X, y, sample_weight=np.ones(len(X)))
    with pytest.raises(TypeError, match="extra_kw"):
        model.fit(X, y, extra_kw=1)
    model.fit(X, y, sample_weight=None)
    assert model._fitted
    _assert_gpu_array(model.coef_, device)
    assert np.isfinite(_to_numpy(model.coef_)).all()


# =============================================================================
# Issue #217: Weighted KernelRidge and KernelRidgeCV
# =============================================================================


@pytest.mark.parametrize("target_mode", ["1d", "col", "multi"])
@pytest.mark.parametrize("kernel,kparams", [
    ("rbf", {"gamma": 0.5}),
    ("linear", {}),
    ("chi2", {"gamma": 1.5}),
])
def test_issue217_kernel_ridge_weighted_matches_analytic_and_sklearn(target_mode, kernel, kparams):
    sk_krr = pytest.importorskip("sklearn.kernel_ridge").KernelRidge
    rng = np.random.default_rng(217)
    X = rng.uniform(0.2, 2.5, size=(24, 3))
    y_1d = np.sin(X[:, 0]) + 0.4 * X[:, 1] - 0.2 * X[:, 2]
    if target_mode == "1d":
        y = y_1d
    elif target_mode == "col":
        y = y_1d[:, None]
    else:
        y = np.column_stack([y_1d, 0.5 * y_1d - X[:, 2], X[:, 0] ** 2])

    w = rng.uniform(0.2, 3.0, size=len(X))
    w[[2, 11]] = 0.0  # include exact zero weights
    alpha = 0.35

    model = KernelRidge(alpha=alpha, kernel=kernel, device="cpu", **kparams).fit(X, y, sample_weight=w)
    K, expected_dual = _weighted_krr_analytic(X, y, alpha, sample_weight=w, metric=kernel, **kparams)
    expected_pred = K @ expected_dual
    if target_mode in ("1d", "col"):
        expected_pred = expected_pred.ravel()

    assert_allclose(model.dual_coef_, expected_dual, rtol=1e-10, atol=1e-11)
    assert_allclose(model.dual_coef_[[2, 11]], 0.0, atol=0.0)
    assert_allclose(model.predict(X), expected_pred, rtol=1e-10, atol=1e-11)

    if kernel in ("rbf", "linear"):
        ref = sk_krr(alpha=alpha, kernel=kernel, **kparams).fit(X, y, sample_weight=w)
        ref_pred = ref.predict(X).ravel() if target_mode in ("1d", "col") else ref.predict(X)
        assert_allclose(model.predict(X), ref_pred, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("alpha", [0.0, 0.7])
def test_issue217_kernel_ridge_zero_weight_exact_exclusion_and_scaling(alpha):
    X = np.array([[-1.0, 0.2], [0.0, 0.5], [1.0, -0.3], [2.0, 0.8], [3.0, -0.5]])
    y = np.array([0.0, 1.0, 99.0, 3.0, -1.0])
    w = np.array([1.2, 0.8, 0.0, 2.5, 0.5])
    pos = w > 0.0

    weighted = KernelRidge(alpha=alpha, kernel="rbf", gamma=0.5, device="cpu").fit(X, y, sample_weight=w)
    dropped = KernelRidge(alpha=alpha, kernel="rbf", gamma=0.5, device="cpu").fit(X[pos], y[pos], sample_weight=w[pos])
    assert_allclose(weighted.predict(X), dropped.predict(X), rtol=1e-11, atol=1e-11)
    assert_allclose(weighted.dual_coef_[~pos], 0.0, atol=0.0)

    # Constant weight scaling equivalence: w = s <=> alpha / s
    if alpha > 0.0:
        scale = 4.0
        w_const = np.full(len(X), scale)
        scaled = KernelRidge(alpha=alpha, kernel="rbf", gamma=0.5, device="cpu").fit(X, y, sample_weight=w_const)
        equiv = KernelRidge(alpha=alpha / scale, kernel="rbf", gamma=0.5, device="cpu").fit(X, y)
        assert_allclose(scaled.predict(X), equiv.predict(X), rtol=1e-11, atol=1e-11)
        assert_allclose(scaled.dual_coef_, equiv.dual_coef_, rtol=1e-11, atol=1e-11)


def test_issue217_kernel_ridge_invalid_weights_rejected_before_mutation():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([1.0, 2.0, 3.0, 4.0])
    model = KernelRidge(alpha=0.5, device="cpu").fit(X, y)
    dual_before = model.dual_coef_.copy()
    pred_before = model.predict(X).copy()

    invalid_weights = [
        np.array([True, True, True, True]),
        np.array([True, True, True, True], dtype=object),
        np.array(["1.0", "2.0", "3.0", "4.0"]),
        ["1.0", "2.0", "3.0", "4.0"],
        [{"a": 1}] * 4,
        np.array([1.0 + 0j, 1.0, 1.0, 1.0]),
        np.array(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"], dtype="datetime64[D]"),
        np.array([1, 2, 3, 4], dtype="timedelta64[D]"),
        [True, 1.0, 1.0, 1.0],
        (False, 1.0, 1.0, 1.0),
        [np.array(True), 1.0, 1.0, 1.0],
        [np.array("1.0"), 1.0, 1.0, 1.0],
        np.ma.masked_array([1.0, 2.0, 3.0, 4.0], mask=[False, True, False, False]),
        [np.ma.masked, 1.0, 1.0, 1.0],
        np.ones((4, 1)),
        np.ones(3),
        np.array([1.0, np.nan, 1.0, 1.0]),
        np.array([1.0, np.inf, 1.0, 1.0]),
        np.array([1.0, -0.1, 1.0, 1.0]),
        np.zeros(4),
        np.array([1e308, 1e308, 1.0, 1.0]),
        [10**400, 1.0, 1.0, 1.0],
    ]
    for bad_w in invalid_weights:
        with warnings.catch_warnings(record=True) as caught_w:
            warnings.simplefilter("always")
            with pytest.raises(ValueError):
                model.fit(X, y, sample_weight=bad_w)
        assert not [w for w in caught_w if issubclass(w.category, RuntimeWarning)]
        assert_allclose(model.dual_coef_, dual_before, rtol=0, atol=0)
        assert_allclose(model.predict(X), pred_before, rtol=0, atol=0)

    # Custom float32 callable kernel keeps float64 dual_coef_ and predict/score cleanly
    def float32_rbf(A, B):
        diff = A[:, None, :] - B[None, :, :]
        return np.exp(-0.5 * np.sum(diff ** 2, axis=2)).astype(np.float32)

    m_f32 = KernelRidge(alpha=0.5, kernel=float32_rbf, device="cpu").fit(
        X, y, sample_weight=np.array([1.0, 2.0, 0.0, 1.5])
    )
    assert m_f32.dual_coef_.dtype == np.float64 and np.isfinite(m_f32.dual_coef_).all()
    pred_f32 = m_f32.predict(X)
    assert pred_f32.dtype == np.float64 and np.isfinite(pred_f32).all()
    assert np.isfinite(m_f32.score(X, y))

    # Singular weighted alpha=0.0 triggers jitter escalation cleanly on CPU
    X_dup = np.array([[0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [2.0, 3.0]])
    y_dup = np.array([1.0, 1.0, 2.0, 3.0])
    m_sing = KernelRidge(alpha=0.0, kernel="linear", device="cpu").fit(
        X_dup, y_dup, sample_weight=np.array([1.0, 2.0, 1.5, 0.0])
    )
    assert np.isfinite(m_sing.dual_coef_).all() and m_sing.dual_coef_[3, 0] == 0.0


def test_issue217_float32_callable_kernel_predict_torch_cpu(monkeypatch):
    torch = pytest.importorskip("torch")
    from statgpu.backends import get_backend

    X = torch.tensor([[0.0, 1.0], [1.0, 0.0], [2.0, 1.0], [3.0, 2.0]], dtype=torch.float64)
    y = torch.tensor([1.0, 2.0, 1.5, 3.0], dtype=torch.float64)
    w = torch.tensor([1.0, 2.0, 0.0, 1.5], dtype=torch.float64)

    def float32_torch_rbf(A, B, xp=None):
        diff = A[:, None, :] - B[None, :, :]
        return torch.exp(-0.5 * torch.sum(diff ** 2, dim=2)).to(torch.float32)

    m = KernelRidge(alpha=0.5, kernel=float32_torch_rbf, device="cpu")
    monkeypatch.setattr(m, "_get_backend", lambda: get_backend("torch", device="cpu"))
    m.fit(X, y, sample_weight=w)
    assert m.dual_coef_.dtype == torch.float64 and torch.isfinite(m.dual_coef_).all()
    pred = m.predict(X)
    assert pred.dtype == torch.float64 and torch.isfinite(pred).all()
    assert np.isfinite(m.score(X, y))


def test_issue217_krr_aligns_device_before_float64_cast(monkeypatch):
    from statgpu.nonparametric.kernel_methods import _krr

    events = []

    def spy_align(arr, ref_arr, xp, backend_name, dtype=None):
        events.append(("align", dtype))
        return _krr.xp_astype(arr, dtype, xp) if dtype is not None else arr

    orig_astype = _krr.xp_astype

    def spy_astype(arr, dtype, xp):
        events.append(("astype",))
        return orig_astype(arr, dtype, xp)

    monkeypatch.setattr(_krr, "_align_to_reference_device", spy_align)
    monkeypatch.setattr(_krr, "xp_astype", spy_astype)

    w = _krr._validate_sample_weight(
        [1.0, 2.0, 3.0], 3, np, np.asarray, ref_arr=np.zeros((3, 1)), backend_name="numpy"
    )
    assert w.dtype == np.float64
    assert events[0][0] == "align" and events[1][0] == "astype"


def test_issue217_kernel_ridge_pandas_series_sample_weight():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(2178)
    X = rng.normal(size=(12, 2))
    y = np.sin(X[:, 0]) + 0.5 * X[:, 1]
    w_np = np.linspace(0.5, 2.0, len(X))

    ref_kr = KernelRidge(alpha=0.5, gamma=0.5, device="cpu").fit(X, y, sample_weight=w_np)
    ref_cv = KernelRidgeCV(alphas=[0.1, 1.0], gamma=0.5, cv=3, random_state=2, device="cpu").fit(
        X, y, sample_weight=w_np
    )

    for s in (
        pd.Series(w_np),
        pd.Series(w_np, dtype="Float64"),
        pd.Series(np.arange(1, len(X) + 1), dtype="int64"),
        pd.Series(np.arange(1, len(X) + 1), dtype="Int64"),
    ):
        w_arr = s.to_numpy(dtype=np.float64)
        kr = KernelRidge(alpha=0.5, gamma=0.5, device="cpu").fit(X, y, sample_weight=s)
        cv = KernelRidgeCV(alphas=[0.1, 1.0], gamma=0.5, cv=3, random_state=2, device="cpu").fit(
            X, y, sample_weight=s
        )
        if np.allclose(w_arr, w_np):
            assert_allclose(kr.dual_coef_, ref_kr.dual_coef_, rtol=1e-11, atol=1e-12)
            assert_allclose(cv.dual_coef_, ref_cv.dual_coef_, rtol=1e-11, atol=1e-12)
        else:
            assert np.isfinite(kr.dual_coef_).all() and np.isfinite(cv.dual_coef_).all()

    bad_series = [
        pd.Series([True] * len(X), dtype="boolean"),
        pd.Series(["1.0"] * len(X), dtype="string"),
        pd.Series([1.0, 2.0] * (len(X) // 2), dtype="category"),
        pd.Series(pd.date_range("2020-01-01", periods=len(X))),
        pd.Series([1.0, pd.NA] + [1.0] * (len(X) - 2), dtype="Float64"),
        pd.Series([10**400] + [1] * (len(X) - 1), dtype=object),
    ]
    for bad_s in bad_series:
        with pytest.raises(ValueError):
            KernelRidge(alpha=0.5, gamma=0.5, device="cpu").fit(X, y, sample_weight=bad_s)
        with pytest.raises(ValueError):
            KernelRidgeCV(alphas=[0.1, 1.0], gamma=0.5, cv=3, random_state=2, device="cpu").fit(
                X, y, sample_weight=bad_s
            )

    # Boolean and masked alpha / alphas must raise ValueError cleanly
    for bad_alpha in (True, False, np.bool_(True), "1.0", np.array(True), np.ma.masked, np.ma.masked_array(0.5, mask=True)):
        with pytest.raises(ValueError, match="alpha"):
            KernelRidge(alpha=bad_alpha, device="cpu").fit(X, y)
    for bad_alphas in (
        [True, 1.0],
        np.array([True, False]),
        True,
        ["0.1", "1.0"],
        np.ma.masked_array([0.1, 1.0], mask=[False, True]),
        [10**400, 1.0],
    ):
        with pytest.raises(ValueError, match="alphas"):
            KernelRidgeCV(alphas=bad_alphas, cv=2, device="cpu").fit(X, y)

    # pandas and Mapping objects are excluded from CuPy-style .get() dispatch,
    # while broken .get attributes still raise TypeError per repo contract.
    from types import SimpleNamespace
    from statgpu.backends._utils import _is_cupy_like

    assert _is_cupy_like(pd.Series(w_np)) is False
    assert _is_cupy_like(pd.DataFrame(X)) is False
    assert _is_cupy_like({"a": 1}) is False
    with pytest.raises(TypeError):
        _to_numpy(SimpleNamespace(get=42))

    # pandas DataFrame / Series inputs must never mis-dispatch to NDFrame.get()
    est = KernelRidge(alpha=0.5, gamma=0.5, device="cpu").fit(
        pd.DataFrame(X), pd.Series(y), sample_weight=pd.Series(w_np)
    )
    assert_allclose(est.dual_coef_, ref_kr.dual_coef_, rtol=1e-11, atol=1e-12)
    assert_allclose(est._to_numpy(pd.Series(w_np)), w_np, rtol=0, atol=0)
    out_m = est.adjust_pvalues(pd.Series([0.01, 0.2]), backend="numpy")
    rej_f, adj_f = adjust_pvalues(pd.Series([0.01, 0.2]), backend="auto")
    assert_allclose(out_m["pvalues_adjusted"], adj_f, rtol=0, atol=0)
    assert np.array_equal(out_m["reject"], rej_f)


def test_issue217_pandas_to_torch_cpu():
    torch = pytest.importorskip("torch")
    pd = pytest.importorskip("pandas")
    from statgpu.backends import TorchBackend
    from statgpu.backends._gpu_inference_torch import to_numpy_from_torch, to_torch_from_numpy

    est = KernelRidge(device="cpu")
    df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    s = pd.Series([0.5, 1.5])
    t_df = est._to_torch(df, device="cpu")
    t_s = est._to_torch(s, device="cpu")
    assert isinstance(t_df, torch.Tensor) and tuple(t_df.shape) == (2, 2)
    assert isinstance(t_s, torch.Tensor) and tuple(t_s.shape) == (2,)

    tb = TorchBackend(device="cpu")
    assert isinstance(tb.asarray(s), torch.Tensor) and tuple(tb.asarray(s).shape) == (2,)
    assert_allclose(tb.to_numpy(s), np.array([0.5, 1.5]), rtol=0, atol=0)
    assert isinstance(to_torch_from_numpy(s, device="cpu"), torch.Tensor)
    assert_allclose(to_numpy_from_torch(s), np.array([0.5, 1.5]), rtol=0, atol=0)

    rej_t, adj_t = adjust_pvalues(pd.Series([0.01, 0.2]), backend="torch")
    assert isinstance(adj_t, torch.Tensor) and tuple(adj_t.shape) == (2,)
    assert isinstance(rej_t, torch.Tensor) and tuple(rej_t.shape) == (2,)


@pytest.mark.parametrize("multi_output", [False, True])
def test_issue217_kernel_ridge_cv_weighted_matches_analytic_reference(multi_output):
    rng = np.random.default_rng(2170)
    n = 18
    X = rng.normal(size=(n, 2))
    y1 = np.sin(X[:, 0]) + 0.3 * X[:, 1]
    y = np.column_stack([y1, -0.5 * X[:, 0] + X[:, 1] ** 2]) if multi_output else y1
    w = rng.uniform(0.3, 2.5, size=n)
    w[0] = 0.0  # single zero weight while every fold retains positive total weight
    alphas = np.array([0.05, 0.5, 5.0])
    cv_folds = 3
    seed = 7

    model = KernelRidgeCV(
        alphas=alphas, kernel="rbf", gamma=0.6, cv=cv_folds,
        random_state=seed, device="cpu",
    ).fit(X, y, sample_weight=w)

    # Independent analytic weighted CV reference
    K = np.asarray(pairwise_kernels(X, metric="rbf", gamma=0.6, xp=np), dtype=np.float64)
    y_2d = y[:, None] if y.ndim == 1 else y
    indices = np.random.RandomState(seed).permutation(n)
    folds = np.array_split(indices, cv_folds)
    r = y_2d.shape[1]
    mse_ref = np.empty((len(alphas), cv_folds, r))
    r2_ref = np.empty_like(mse_ref)
    for fi, val_idx in enumerate(folds):
        tr_idx = np.setdiff1d(indices, val_idx)
        w_tr, w_va = w[tr_idx], w[val_idx]
        pos = w_tr > 0.0
        sw = np.sqrt(w_tr[pos])
        K_pp = K[np.ix_(tr_idx[pos], tr_idx[pos])]
        K_vp = K[np.ix_(val_idx, tr_idx[pos])]
        y_va = y_2d[val_idx]
        y_va_mean = np.sum(w_va[:, None] * y_va, axis=0) / np.sum(w_va)
        var_va = np.sum(w_va[:, None] * (y_va - y_va_mean) ** 2, axis=0) / np.sum(w_va)
        for ai, a in enumerate(alphas):
            A = (sw[:, None] * K_pp) * sw[None, :] + float(a) * np.eye(len(sw))
            c_p = sw[:, None] * np.linalg.solve(A, sw[:, None] * y_2d[tr_idx[pos]])
            pred = K_vp @ c_p
            mse = np.sum(w_va[:, None] * (pred - y_va) ** 2, axis=0) / np.sum(w_va)
            mse_ref[ai, fi] = mse
            r2_ref[ai, fi] = 1.0 - mse / np.where(var_va > 0, var_va, 1.0)

    mean_mse_ref = mse_ref.mean(axis=1)
    best_idx = int(np.argmin(mean_mse_ref.mean(axis=1)))
    assert model.alpha_ == pytest.approx(alphas[best_idx])
    assert_allclose(model.cv_results_["mse_table"], mse_ref, rtol=1e-10, atol=1e-11)
    assert_allclose(model.cv_results_["r2_table"], r2_ref, rtol=1e-10, atol=1e-11)
    assert_allclose(model.best_score_, float(r2_ref[best_idx].mean()), rtol=1e-10)
    _, expected_dual = _weighted_krr_analytic(X, y, model.alpha_, sample_weight=w, metric="rbf", gamma=0.6)
    assert_allclose(model.dual_coef_, expected_dual, rtol=1e-10, atol=1e-11)


def test_issue217_kernel_ridge_cv_auto_grid_scaling_and_zero_fold_rejection():
    rng = np.random.default_rng(2171)
    X = rng.normal(size=(16, 2))
    y = np.sin(X[:, 0]) + 0.2 * X[:, 1]

    # Constant weight scaling equivalence in CV
    scale = 3.0
    alphas = np.array([0.03, 0.3, 3.0])
    m_scaled = KernelRidgeCV(alphas=alphas, gamma=0.5, cv=4, random_state=5, device="cpu").fit(
        X, y, sample_weight=np.full(len(X), scale)
    )
    m_equiv = KernelRidgeCV(alphas=alphas / scale, gamma=0.5, cv=4, random_state=5, device="cpu").fit(X, y)
    assert m_scaled.alpha_ == pytest.approx(m_equiv.alpha_ * scale)
    assert_allclose(m_scaled.cv_results_["mse_table"], m_equiv.cv_results_["mse_table"], rtol=1e-10, atol=1e-11)
    assert_allclose(m_scaled.predict(X), m_equiv.predict(X), rtol=1e-10, atol=1e-11)

    # Automatic alpha grid with weighted input works and produces finite results
    w = rng.uniform(0.5, 2.0, size=len(X))
    w[0] = 0.0
    m_auto = KernelRidgeCV(alphas=None, gamma=0.5, cv=4, random_state=5, device="cpu").fit(X, y, sample_weight=w)
    assert np.isfinite(m_auto.alpha_) and m_auto.alpha_ > 0.0
    assert np.isfinite(m_auto.predict(X)).all()

    # Zero-weight validation fold must raise ValueError without corrupting prior fit
    indices = np.random.RandomState(5).permutation(len(X))
    first_fold = np.array_split(indices, 4)[0]
    w_zero_fold = np.ones(len(X))
    w_zero_fold[first_fold] = 0.0
    dual_before = m_auto.dual_coef_.copy()
    with pytest.raises(ValueError, match="fold"):
        m_auto.fit(X, y, sample_weight=w_zero_fold)
    assert_allclose(m_auto.dual_coef_, dual_before, rtol=0, atol=0)

    # Zero-weight validation row with huge finite response (1e200) must NOT cause 0*inf=NaN
    y_huge = y.copy()
    y_huge[0] = 1e200
    w_huge = np.ones(len(X))
    w_huge[0] = 0.0
    m_huge = KernelRidgeCV(alphas=[0.1, 1.0], gamma=0.5, cv=4, random_state=5, device="cpu").fit(
        X, y_huge, sample_weight=w_huge
    )
    assert np.isfinite(m_huge.cv_results_["mean_mse"]).all()
    assert np.isfinite(m_huge.best_score_)
    assert np.isfinite(m_huge.dual_coef_).all()
    assert m_huge.dual_coef_[0, 0] == 0.0

    # Constant positive-weight validation target (var_va == 0) produces finite R^2
    y_const = np.full(len(X), 3.0)
    m_const = KernelRidgeCV(alphas=[0.1, 1.0], gamma=0.5, cv=4, random_state=5, device="cpu").fit(
        X, y_const, sample_weight=w
    )
    assert np.isfinite(m_const.cv_results_["r2_table"]).all()
    assert np.isfinite(m_const.best_score_)


def test_issue217_kernel_ridge_cv_refit_failure_preserves_prior_state(monkeypatch):
    rng = np.random.default_rng(2175)
    X = rng.normal(size=(12, 2))
    y = rng.normal(size=12)
    cv = KernelRidgeCV(alphas=[0.1, 1.0], cv=3, random_state=0, device="cpu").fit(X, y)
    alpha_before = cv.alpha_
    dual_before = cv.dual_coef_.copy()
    pred_before = cv.predict(X).copy()

    monkeypatch.setattr(
        KernelRidge,
        "fit",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("injected final refit failure")),
    )
    with pytest.raises(RuntimeError, match="injected final refit failure"):
        cv.fit(X, y + 1.0)
    assert cv._fitted
    assert cv.alpha_ == alpha_before
    assert_allclose(cv.dual_coef_, dual_before, rtol=0, atol=0)
    assert_allclose(cv.predict(X), pred_before, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("device", ["cuda", "torch"])
def test_issue217_weighted_kernel_ridge_and_cv_gpu_parity(device):
    if device == "cuda":
        cp = _require_cupy_gpu()
        to_dev = lambda a: cp.asarray(a)
    else:
        torch = _require_torch_gpu()
        to_dev = lambda a: torch.tensor(a, dtype=torch.float64, device="cuda")
    rng = np.random.default_rng(2172)
    X = rng.normal(size=(20, 3))
    y = np.column_stack([np.sin(X[:, 0]), X[:, 1] - 0.5 * X[:, 2]])
    w = rng.uniform(0.4, 2.5, size=len(X))
    w[3] = 0.0

    cpu_kr = KernelRidge(alpha=0.4, kernel="rbf", gamma=0.5, device="cpu").fit(X, y, sample_weight=w)
    for sw_in in (w, to_dev(w)):
        gpu_kr = KernelRidge(alpha=0.4, kernel="rbf", gamma=0.5, device=device).fit(X, y, sample_weight=sw_in)
        _assert_gpu_array(gpu_kr.dual_coef_, device)
        pred_gpu = gpu_kr.predict(X)
        _assert_gpu_array(pred_gpu, device)
        assert_allclose(_to_numpy(gpu_kr.dual_coef_), cpu_kr.dual_coef_, rtol=1e-9, atol=1e-10)
        assert_allclose(_to_numpy(pred_gpu), cpu_kr.predict(X), rtol=1e-9, atol=1e-10)

    # Singular weighted alpha=0.0 jitter escalation works on CuPy & Torch CUDA too
    X_dup = np.array([[0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [2.0, 3.0]])
    y_dup = np.array([1.0, 1.0, 2.0, 3.0])
    gpu_sing = KernelRidge(alpha=0.0, kernel="linear", device=device).fit(
        X_dup, y_dup, sample_weight=np.array([1.0, 2.0, 1.5, 0.0])
    )
    _assert_gpu_array(gpu_sing.dual_coef_, device)
    assert np.isfinite(_to_numpy(gpu_sing.dual_coef_)).all()

    cpu_cv = KernelRidgeCV(alphas=[0.05, 0.5, 5.0], gamma=0.5, cv=3, random_state=4, device="cpu").fit(
        X, y, sample_weight=w
    )
    gpu_cv = KernelRidgeCV(alphas=[0.05, 0.5, 5.0], gamma=0.5, cv=3, random_state=4, device=device).fit(
        X, y, sample_weight=to_dev(w)
    )
    assert gpu_cv.alpha_ == pytest.approx(cpu_cv.alpha_)
    assert_allclose(gpu_cv.cv_results_["mse_table"], cpu_cv.cv_results_["mse_table"], rtol=1e-8, atol=1e-9)
    _assert_gpu_array(gpu_cv.dual_coef_, device)
    assert_allclose(_to_numpy(gpu_cv.dual_coef_), cpu_cv.dual_coef_, rtol=1e-8, atol=1e-9)

    # Single-output 1D y, automatic alphas=None, huge zero-weight validation row, and constant y on GPU
    y_1d = y[:, 0]
    cpu_cv1 = KernelRidgeCV(alphas=None, gamma=0.5, cv=3, random_state=4, device="cpu").fit(
        X, y_1d, sample_weight=w
    )
    gpu_cv1 = KernelRidgeCV(alphas=None, gamma=0.5, cv=3, random_state=4, device=device).fit(
        X, y_1d, sample_weight=to_dev(w)
    )
    assert gpu_cv1.alpha_ == pytest.approx(cpu_cv1.alpha_, rel=1e-6)
    _assert_gpu_array(gpu_cv1.dual_coef_, device)
    assert_allclose(_to_numpy(gpu_cv1.dual_coef_), cpu_cv1.dual_coef_, rtol=1e-7, atol=1e-8)

    y_huge = y_1d.copy()
    y_huge[3] = 1e200
    gpu_huge = KernelRidgeCV(alphas=[0.1, 1.0], gamma=0.5, cv=3, random_state=4, device=device).fit(
        X, y_huge, sample_weight=to_dev(w)
    )
    assert np.isfinite(gpu_huge.cv_results_["mean_mse"]).all()
    assert np.isfinite(gpu_huge.best_score_)
    assert _to_numpy(gpu_huge.dual_coef_)[3, 0] == 0.0

    y_const = np.full(len(X), 2.5)
    gpu_const = KernelRidgeCV(alphas=[0.1, 1.0], gamma=0.5, cv=3, random_state=4, device=device).fit(
        X, y_const, sample_weight=to_dev(w)
    )
    assert np.isfinite(gpu_const.cv_results_["r2_table"]).all()
    assert np.isfinite(gpu_const.best_score_)

    # Custom float32 callable kernel works through both fit and predict/score on GPU
    def float32_gpu_rbf(A, B, xp=None):
        diff = A[:, None, :] - B[None, :, :]
        out = xp.exp(-0.5 * xp.sum(diff ** 2, axis=2))
        return out.to(xp.float32) if device == "torch" else out.astype(xp.float32)

    gpu_f32 = KernelRidge(alpha=0.5, kernel=float32_gpu_rbf, device=device).fit(
        X, y_1d, sample_weight=to_dev(w)
    )
    pred_f32 = gpu_f32.predict(X)
    _assert_gpu_array(pred_f32, device)
    assert np.isfinite(_to_numpy(pred_f32)).all()
    assert np.isfinite(gpu_f32.score(X, y_1d))


# =============================================================================
# Issue #219: Constructor gamma for chi2 / chi-squared in KernelRidge & CV
# =============================================================================


@pytest.mark.parametrize("cls", [KernelRidge, KernelRidgeCV])
@pytest.mark.parametrize("metric", ["chi2", "chi-squared"])
def test_issue219_chi2_gamma_forwarding_and_precedence(cls, metric):
    X = np.array([[0.2, 0.5], [0.4, 1.5], [1.0, 2.0], [2.0, 0.8], [3.0, 3.0], [1.2, 0.4]])
    y = np.array([0.0, 1.0, 0.5, 2.0, 1.0, 1.5])
    base = {"kernel": metric, "device": "cpu"}
    if cls is KernelRidgeCV:
        base.update(alphas=[0.1, 1.0, 10.0], cv=2, random_state=0)
    else:
        base.update(alpha=0.8)

    # 1. Explicit constructor gamma matches kernel_params={'gamma': ...}
    by_ctor = cls(gamma=3.5, **base).fit(X, y)
    by_dict = cls(gamma=None, kernel_params={"gamma": 3.5}, **base).fit(X, y)
    assert_allclose(by_ctor.dual_coef_, by_dict.dual_coef_, rtol=1e-11, atol=1e-12)
    assert_allclose(by_ctor.predict(X), by_dict.predict(X), rtol=1e-11, atol=1e-12)

    # 2. Constructor gamma takes precedence over kernel_params['gamma'] without mutating user dict
    user_kp = {"gamma": 0.1}
    override = cls(gamma=3.5, kernel_params=user_kp, **base).fit(X, y)
    assert user_kp == {"gamma": 0.1}
    assert_allclose(override.dual_coef_, by_dict.dual_coef_, rtol=1e-11, atol=1e-12)

    # 3. gamma=0.0 overrides kernel_params['gamma'], and mixed-case/whitespace names work
    K_zero = pairwise_kernels(X, X, metric=metric, xp=np, gamma=0.0)
    assert_allclose(K_zero, np.ones((len(X), len(X)), dtype=np.float64), rtol=0, atol=1e-12)
    zero_ctor = cls(gamma=0.0, kernel_params={"gamma": 2.0}, **base).fit(X, y)
    zero_dict = cls(gamma=None, kernel_params={"gamma": 0.0}, **base).fit(X, y)
    assert_allclose(zero_ctor.dual_coef_, zero_dict.dual_coef_, rtol=1e-11, atol=1e-12)

    cased_base = dict(base, kernel=f" {metric.upper()} ")
    cased = cls(gamma=3.5, **cased_base).fit(X, y)
    assert_allclose(cased.dual_coef_, by_dict.dual_coef_, rtol=1e-11, atol=1e-12)

    # 4. gamma=None with no kernel_params defaults to gamma=1.0
    default_m = cls(gamma=None, **base).fit(X, y)
    explicit_1 = cls(gamma=1.0, **base).fit(X, y)
    assert_allclose(default_m.dual_coef_, explicit_1.dual_coef_, rtol=1e-11, atol=1e-12)


def test_issue219_chi2_gamma_zero_edge_cases():
    from types import SimpleNamespace
    from statgpu.nonparametric.kernel_methods import chi2_kernel

    # Non-NumPy xp facade exercising the non-NumPy branch deterministically on CPU
    sim_xp = SimpleNamespace(
        float32=np.float32,
        float64=np.float64,
        all=np.all,
        isfinite=np.isfinite,
        min=np.min,
        ones=np.ones,
        sum=np.sum,
        exp=np.exp,
        maximum=np.maximum,
    )

    for xp_mod in (np, sim_xp):
        # Boolean gamma must be rejected
        for bad_g in (True, False, np.bool_(False)):
            with pytest.raises(ValueError, match="gamma"):
                chi2_kernel(np.array([[1.0, 2.0]]), gamma=bad_g, xp=xp_mod)

        # NaN, +inf, complex, string, and empty inputs must raise ValueError at both gamma=0.0 and gamma=1.0
        for bad_X in (
            np.array([[np.nan, 1.0], [2.0, 3.0]]),
            np.array([[np.inf, 1.0], [2.0, 3.0]]),
            np.array([[1.0 + 0j, 2.0], [3.0, 4.0]]),
            np.array([["1.0", "2.0"], ["3.0", "4.0"]]),
            np.empty((0, 2), dtype=np.float64),
            np.empty((2, 0), dtype=np.float64),
        ):
            for g in (0.0, 1.0):
                with pytest.raises(ValueError):
                    chi2_kernel(bad_X, gamma=g, xp=xp_mod)

        # Large finite non-negative inputs must NOT overflow to NaN or warn
        X_big = np.array([[1e200, 0.0], [0.0, 1e200]])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            K_big = chi2_kernel(X_big, gamma=0.0, xp=xp_mod)
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
        assert_allclose(K_big, np.ones((2, 2), dtype=np.float64), rtol=0, atol=0)

        # float32 input preserves float32 dtype matching gamma > 0
        X_f32 = np.array([[1e20, 0.0], [0.0, 1e20]], dtype=np.float32)
        with warnings.catch_warnings(record=True) as caught_f32:
            warnings.simplefilter("always")
            K_f32 = chi2_kernel(X_f32, gamma=0.0, xp=xp_mod)
        assert not [w for w in caught_f32 if issubclass(w.category, RuntimeWarning)]
        assert K_f32.dtype == np.float32
        assert_allclose(K_f32, np.ones((2, 2), dtype=np.float32), rtol=0, atol=0)

    X_big = np.array([[1e200, 0.0], [0.0, 1e200]])
    y_big = np.array([1.0, 2.0])
    kr_big = KernelRidge(alpha=1.0, kernel="chi2", gamma=0.0, device="cpu").fit(X_big, y_big)
    assert np.isfinite(kr_big.dual_coef_).all()

    # Masked inputs and masked gamma must be rejected; unmasked MaskedArray is accepted
    X_ok = np.array([[0.2, 0.5], [1.0, 2.0]])
    X_masked = np.ma.masked_array(X_ok, mask=[[True, False], [False, False]])
    for g in (0.0, 1.0):
        with pytest.raises(ValueError):
            chi2_kernel(X_masked, gamma=g, xp=np)
        with pytest.raises(ValueError):
            chi2_kernel(X_ok, X_masked, gamma=g, xp=np)
    for bad_g in (np.ma.masked, np.ma.masked_array(0.5, mask=True)):
        with pytest.raises(ValueError, match="gamma"):
            chi2_kernel(X_ok, gamma=bad_g, xp=np)
    X_unmasked = np.ma.masked_array(X_ok, mask=False)
    assert_allclose(chi2_kernel(X_unmasked, gamma=1.0, xp=np), chi2_kernel(X_ok, gamma=1.0, xp=np))

    # Clean pandas nullable numeric DataFrames (Float64/Float32/Int64) succeed; NA/bool/string/category fail
    pd = pytest.importorskip("pandas")
    df_f64 = pd.DataFrame({"a": pd.Series([0.2, 1.0], dtype="Float64"), "b": pd.Series([0.5, 2.0], dtype="Float64")})
    df_i64 = pd.DataFrame({"a": pd.Series([1, 2], dtype="Int64"), "b": pd.Series([3, 4], dtype="Int64")})
    df_f32 = pd.DataFrame({"a": pd.Series([0.2, 1.0], dtype="Float32"), "b": pd.Series([0.5, 2.0], dtype="Float32")})
    assert_allclose(chi2_kernel(df_f64, gamma=1.0, xp=np), chi2_kernel(X_ok, gamma=1.0, xp=np))
    assert_allclose(chi2_kernel(df_i64, gamma=1.0, xp=np), chi2_kernel(np.array([[1.0, 3.0], [2.0, 4.0]]), gamma=1.0, xp=np))
    assert chi2_kernel(df_f32, gamma=0.0, xp=np).dtype == np.float32
    for bad_df in (
        pd.DataFrame({"a": pd.Series([0.2, pd.NA], dtype="Float64"), "b": [0.5, 2.0]}),
        pd.DataFrame({"a": pd.Series([True, False], dtype="boolean"), "b": [0.5, 2.0]}),
        pd.DataFrame({"a": pd.Series(["1.0", "2.0"], dtype="string"), "b": [0.5, 2.0]}),
        pd.DataFrame({"a": pd.Series([1.0, 2.0], dtype="category"), "b": [0.5, 2.0]}),
    ):
        with pytest.raises(ValueError):
            chi2_kernel(bad_df, gamma=1.0, xp=np)


def test_issue219_chi2_gamma_zero_torch_cpu():
    torch = pytest.importorskip("torch")
    from statgpu.nonparametric.kernel_methods import chi2_kernel

    X_big = torch.tensor([[1e200, 0.0], [0.0, 1e200]], dtype=torch.float64)
    K_big = chi2_kernel(X_big, gamma=0.0, xp=torch)
    assert isinstance(K_big, torch.Tensor) and K_big.dtype == torch.float64
    assert torch.all(K_big == 1.0)

    X_f32 = torch.tensor([[1e20, 0.0], [0.0, 1e20]], dtype=torch.float32)
    K_f32 = chi2_kernel(X_f32, gamma=0.0, xp=torch)
    assert K_f32.dtype == torch.float32 and torch.all(K_f32 == 1.0)

    for bad_t in (
        torch.tensor([[float("nan"), 1.0], [2.0, 3.0]], dtype=torch.float64),
        torch.tensor([[float("inf"), 1.0], [2.0, 3.0]], dtype=torch.float64),
        torch.tensor([[1.0 + 0j, 2.0], [3.0, 4.0]]),
        torch.empty((0, 2), dtype=torch.float64),
    ):
        with pytest.raises(ValueError):
            chi2_kernel(bad_t, gamma=0.0, xp=torch)


@pytest.mark.gpu
@pytest.mark.parametrize("device", ["cuda", "torch"])
@pytest.mark.parametrize("metric", ["chi2", "chi-squared"])
def test_issue219_chi2_gamma_gpu_parity(device, metric):
    if device == "cuda":
        _require_cupy_gpu()
    else:
        _require_torch_gpu()
    X = np.array([[0.2, 0.5], [0.4, 1.5], [1.0, 2.0], [2.0, 0.8], [3.0, 3.0], [1.2, 0.4]])
    y = np.array([0.0, 1.0, 0.5, 2.0, 1.0, 1.5])

    cpu_kr = KernelRidge(alpha=0.8, kernel=metric, gamma=3.5, device="cpu").fit(X, y)
    gpu_kr = KernelRidge(alpha=0.8, kernel=metric, gamma=3.5, device=device).fit(X, y)
    _assert_gpu_array(gpu_kr.dual_coef_, device)
    assert_allclose(_to_numpy(gpu_kr.dual_coef_), cpu_kr.dual_coef_, rtol=1e-9, atol=1e-10)

    cpu_cv = KernelRidgeCV(alphas=[0.1, 1.0, 10.0], kernel=metric, gamma=3.5, cv=2, random_state=0, device="cpu").fit(X, y)
    gpu_cv = KernelRidgeCV(alphas=[0.1, 1.0, 10.0], kernel=metric, gamma=3.5, cv=2, random_state=0, device=device).fit(X, y)
    assert gpu_cv.alpha_ == pytest.approx(cpu_cv.alpha_)
    assert_allclose(gpu_cv.cv_results_["mse_table"], cpu_cv.cv_results_["mse_table"], rtol=1e-8, atol=1e-9)

    # gamma=0.0 on GPU handles huge finite values cleanly without overflow to NaN
    X_big = np.array([[1e200, 0.0], [0.0, 1e200]])
    y_big = np.array([1.0, 2.0])
    gpu_zero = KernelRidge(alpha=1.0, kernel=metric, gamma=0.0, device=device).fit(X_big, y_big)
    _assert_gpu_array(gpu_zero.dual_coef_, device)
    assert np.isfinite(_to_numpy(gpu_zero.dual_coef_)).all()

    from statgpu.nonparametric.kernel_methods import chi2_kernel
    xp_gpu = _require_cupy_gpu() if device == "cuda" else _require_torch_gpu()
    to_gpu = (lambda a: xp_gpu.asarray(a)) if device == "cuda" else (lambda a: xp_gpu.tensor(a, device="cuda"))
    for bad_X in (
        np.array([[np.nan, 1.0], [2.0, 3.0]]),
        np.array([[np.inf, 1.0], [2.0, 3.0]]),
        np.array([[1.0 + 0j, 2.0], [3.0, 4.0]]),
    ):
        with pytest.raises(ValueError):
            chi2_kernel(to_gpu(bad_X), gamma=0.0, xp=xp_gpu)


# =============================================================================
# Issue #233: Direct sparse Gaussian stopping='kkt' and converged_
# =============================================================================


@pytest.mark.parametrize("solver", ["fista", "fista_bb", "coordinate_descent"])
@pytest.mark.parametrize("cls,ratio", [(Lasso, 1.0), (ElasticNet, 0.5), (ElasticNet, 0.0)])
def test_issue233_direct_kkt_stopping_converges_and_certifies_residual(solver, cls, ratio):
    rng = np.random.default_rng(233)
    X = rng.normal(size=(150, 5))
    y = 0.5 + X @ np.array([1.5, -0.8, 0.0, 0.4, 0.0]) + rng.normal(scale=0.3, size=150)
    kw = {"l1_ratio": ratio} if cls is ElasticNet else {}
    tol = 1e-6
    model = cls(
        alpha=0.1, solver=solver, stopping="kkt", device="cpu",
        max_iter=5000, tol=tol, compute_inference=False, **kw,
    ).fit(X, y)
    assert model.converged_ is True
    assert _kkt_residual(X, y, model.coef_, model.intercept_, 0.1, ratio) <= tol + 1e-10


def test_issue233_ill_scaled_fista_exhausts_budget_and_warns_while_cd_converges():
    X = np.diag([1000.0, 1.0])
    y = np.array([1000.0, 1.0])

    # CD converges cleanly under stopping='kkt'
    m_cd = Lasso(
        alpha=0.1, fit_intercept=False, solver="coordinate_descent",
        stopping="kkt", device="cpu", max_iter=500, tol=1e-8,
        compute_inference=False,
    ).fit(X, y)
    assert m_cd.converged_ is True
    assert _kkt_residual(X, y, m_cd.coef_, 0.0, 0.1, 1.0) <= 1e-8 + 1e-12

    # FISTA does NOT falsely stop at iter 2 under stopping='kkt'; exhausts 50 iters and warns
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m_fista = Lasso(
            alpha=0.1, fit_intercept=False, solver="fista",
            stopping="kkt", device="cpu", max_iter=50, tol=1e-4,
            compute_inference=False,
        ).fit(X, y)
    assert m_fista.n_iter_ == 50
    assert m_fista.converged_ is False
    conv_warnings = [w for w in caught if w.category.__name__ == "ConvergenceWarning"]
    assert conv_warnings
    # Warning stacklevel must point to caller code, not internal statgpu frames
    assert os.path.basename(conv_warnings[0].filename) == os.path.basename(__file__)

    # Direct public attribute mutation (m.stopping = "kkt") must be honored
    m_mut = Lasso(
        alpha=0.1, fit_intercept=False, solver="fista", stopping="coef_delta",
        device="cpu", max_iter=50, tol=1e-4, compute_inference=False,
    )
    m_mut.stopping = "kkt"
    with warnings.catch_warnings(record=True) as caught_mut:
        warnings.simplefilter("always")
        m_mut.fit(X, y)
    assert m_mut.n_iter_ == 50 and m_mut.converged_ is False
    assert any(w.category.__name__ == "ConvergenceWarning" for w in caught_mut)


def test_issue233_weighted_penalty_object_max_iter_zero_and_lassocv_kkt():
    rng = np.random.default_rng(2331)
    X = rng.normal(size=(100, 4))
    y = 1.0 + X @ np.array([1.2, -0.7, 0.0, 0.3]) + rng.normal(scale=0.3, size=100)
    w = rng.uniform(0.5, 2.5, size=100)

    # Weighted ElasticNet KKT
    m_w = ElasticNet(
        alpha=0.1, l1_ratio=0.6, solver="fista", stopping="kkt",
        device="cpu", max_iter=4000, tol=1e-6, compute_inference=False,
    ).fit(X, y, sample_weight=w)
    assert m_w.converged_ is True
    assert _kkt_residual(X, y, m_w.coef_, m_w.intercept_, 0.1, 0.6, w) <= 1e-6 + 1e-10

    # Penalty objects via PenalizedLinearRegression
    for pen, ratio in ((L1Penalty(alpha=0.1), 1.0), (ElasticNetPenalty(alpha=0.1, l1_ratio=0.5), 0.5)):
        m_pen = PenalizedLinearRegression(
            penalty=pen, solver="fista", stopping="kkt", device="cpu",
            max_iter=4000, tol=1e-6, compute_inference=False,
        ).fit(X, y)
        assert m_pen.converged_ is True
        assert _kkt_residual(X, y, m_pen.coef_, m_pen.intercept_, 0.1, ratio) <= 1e-6 + 1e-10

    # max_iter=0 with large alpha where coef=0 is KKT-optimal -> converged_=True
    m_zero_ok = Lasso(
        alpha=100.0, solver="fista", stopping="kkt", device="cpu",
        max_iter=0, tol=1e-4, compute_inference=False,
    ).fit(X, y)
    assert m_zero_ok.converged_ is True and m_zero_ok.n_iter_ == 0

    # max_iter=0 with small alpha where coef=0 is NOT KKT-optimal -> converged_=False + warning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m_zero_bad = Lasso(
            alpha=0.01, solver="fista", stopping="kkt", device="cpu",
            max_iter=0, tol=1e-4, compute_inference=False,
        ).fit(X, y)
    assert m_zero_bad.converged_ is False and m_zero_bad.n_iter_ == 0
    assert any(w.category.__name__ == "ConvergenceWarning" for w in caught)

    # LassoCV propagates converged_ from final refit
    lcv = LassoCV(
        alphas=[0.05, 0.2], cv=2, solver="fista", stopping="kkt",
        device="cpu", max_iter=4000, tol=1e-6, random_state=3,
        compute_inference=False,
    ).fit(X, y)
    assert lcv.converged_ is True
    assert lcv.estimator_.converged_ is True
    assert _kkt_residual(X, y, lcv.coef_, lcv.intercept_, lcv.alpha_, 1.0) <= 1e-6 + 1e-10


def test_issue233_unsupported_stopping_combinations_raise_value_error():
    rng = np.random.default_rng(2332)
    X = rng.normal(size=(40, 3))
    y = X[:, 0] + rng.normal(scale=0.2, size=40)
    y_bin = (y > 0).astype(float)

    for bad_model, target in [
        (Lasso(alpha=0.1, solver="admm", stopping="kkt", device="cpu", compute_inference=False), y),
        (LassoCV(alphas=[0.1, 0.2], cv=2, solver="admm", stopping="kkt", device="cpu", compute_inference=False), y),
        (PenalizedLinearRegression(penalty="l2", alpha=0.1, solver="fista", stopping="kkt", device="cpu", compute_inference=False), y),
        (PenalizedLinearRegression(penalty="l2", alpha=0.1, solver="exact", stopping="bogus", device="cpu", compute_inference=False), y),
        (PenalizedLogisticRegression(penalty="l1", alpha=0.1, solver="fista", stopping="kkt", device="cpu", compute_inference=False), y_bin),
        (PenalizedLogisticRegression(penalty="l1", alpha=0.1, solver="fista", stopping="bogus", device="cpu", compute_inference=False), y_bin),
        (Lasso(alpha=0.1, solver="fista", stopping="invalid_rule", device="cpu", compute_inference=False), y),
    ]:
        with pytest.raises(ValueError, match="stopping"):
            bad_model.fit(X, target)

    # Invalid lipschitz_L (<= 0, NaN, inf, bool) and negative max_iter must raise ValueError
    for bad_L in (0.0, -1.0, np.nan, np.inf, True, np.array(True), "1.0"):
        m_bad_L = Lasso(
            alpha=0.1, solver="fista", stopping="kkt", lipschitz_L=bad_L,
            device="cpu", compute_inference=False,
        )
        with pytest.raises(ValueError, match="lipschitz_L"):
            m_bad_L.fit(X, y)

    with pytest.raises(ValueError, match="max_iter"):
        Lasso(alpha=0.1, solver="fista", stopping="kkt", max_iter=-1, device="cpu", compute_inference=False).fit(X, y)

    # Error messages for unrecognized stopping do not falsely advertise unsupported 'kkt'
    with pytest.raises(ValueError, match=r"\('coef_delta',\)"):
        Lasso(alpha=0.1, solver="admm", stopping="bogus", device="cpu", compute_inference=False).fit(X, y)

    from statgpu.linear_model import PenalizedCoxPHModel
    y_surv = np.column_stack([np.linspace(1.0, 10.0, len(X)), np.ones(len(X), dtype=np.float64)])
    with pytest.raises(ValueError, match=r"\('coef_delta', 'objective'\)"):
        PenalizedCoxPHModel(alpha=0.1, stopping="bogus", device="cpu").fit(X, y_surv)

    # converged_ is cleared when refitting onto a non-FISTA/CD path (e.g., exact L2 or ADMM)
    m_refit = PenalizedLinearRegression(
        penalty="l1", alpha=0.1, solver="fista", stopping="kkt",
        device="cpu", compute_inference=False,
    ).fit(X, y)
    assert m_refit.converged_ is True
    m_refit.set_params(penalty="l2", solver="exact", stopping="coef_delta")
    m_refit.fit(X, y)
    assert not hasattr(m_refit, "converged_")


def test_issue233_lassocv_rejects_invalid_max_iter_and_lipschitz_before_cv(monkeypatch):
    from statgpu.linear_model.wrappers import _lasso as lasso_wrap

    X = np.eye(6)
    y = np.ones(6)
    cv_calls = []

    def spy_cv(*args, **kwargs):
        cv_calls.append(1)
        raise AssertionError("_select_lasso_alpha_cv must not run for invalid max_iter/lipschitz_L")

    monkeypatch.setattr(lasso_wrap, "_select_lasso_alpha_cv", spy_cv)

    for bad_mi in (True, False, -1, 1.5):
        with pytest.raises(ValueError, match="max_iter"):
            LassoCV(alphas=[0.1, 0.2], cv=2, max_iter=bad_mi, device="cpu", compute_inference=False).fit(X, y)
    for bad_L in (0.0, -1.0, np.nan, np.inf, True):
        with pytest.raises(ValueError, match="lipschitz_L"):
            LassoCV(alphas=[0.1, 0.2], cv=2, lipschitz_L=bad_L, device="cpu", compute_inference=False).fit(X, y)
    for bad_solver in ("bogus", "exact", "newton"):
        with pytest.raises(ValueError, match="solver"):
            LassoCV(alphas=[0.1, 0.2], cv=2, solver=bad_solver, stopping="coef_delta", device="cpu", compute_inference=False).fit(X, y)

    # Explicit GPU LassoCV with CPU-only solver='coordinate_descent' fails before CV sweep
    from statgpu._config import Device
    lcv_gpu_cd = LassoCV(
        alphas=[0.1, 0.2], cv=2, solver="coordinate_descent", cv_solver="fista",
        device="cuda", compute_inference=False,
    )
    monkeypatch.setattr(lcv_gpu_cd, "_get_compute_device", lambda: Device.CUDA)
    with pytest.raises(ValueError, match="coordinate_descent"):
        lcv_gpu_cd.fit(X, y)
    assert cv_calls == []

    # Non-Gaussian penalized docstrings reflect stopping='coef_delta' only
    from statgpu import PenalizedPoissonRegression
    for cls in (PenalizedLogisticRegression, PenalizedPoissonRegression):
        doc = cls.__doc__ or ""
        assert "ignore the kkt choice" not in doc
        assert "'coef_delta'" in doc

    # Direct Lasso must also reject unrecognized solver strings instead of falling into CD
    with pytest.raises(ValueError, match="solver"):
        Lasso(alpha=0.1, solver="bogus", stopping="coef_delta", device="cpu", compute_inference=False).fit(X, y)
    m_mut = Lasso(alpha=0.1, solver="fista", stopping="coef_delta", device="cpu", compute_inference=False)
    m_mut.solver = "bogus"
    with pytest.raises(ValueError, match="solver"):
        m_mut.fit(X, y)

    # Direct-attribute mutation of admm_rho on non-ADMM Lasso is rejected upfront
    m_rho_mut = Lasso(alpha=0.1, solver="fista", admm_rho=1.0, device="cpu", compute_inference=False)
    m_rho_mut.admm_rho = -5.0
    with pytest.raises(ValueError, match="admm_rho"):
        m_rho_mut.fit(X, y)


def test_issue233_elasticnet_cv_constant_and_zero_folds_succeed():
    from statgpu import ElasticNetCV

    rng = np.random.default_rng(2338)
    y = rng.normal(size=20)
    m_const = ElasticNetCV(
        l1_ratio=[0.5], alphas=[0.1, 1.0], cv=2, fit_intercept=True, device="cpu"
    ).fit(np.ones((20, 3)), y)
    assert_allclose(m_const.coef_, np.zeros(3), rtol=0, atol=1e-12)

    m_zero = ElasticNetCV(
        l1_ratio=[0.5], alphas=[0.1, 1.0], cv=2, fit_intercept=False, device="cpu"
    ).fit(np.zeros((20, 3)), y)
    assert_allclose(m_zero.coef_, np.zeros(3), rtol=0, atol=1e-12)


@pytest.mark.gpu
@pytest.mark.parametrize("device", ["cuda", "torch"])
def test_issue233_gpu_fista_kkt_stopping(device):
    if device == "cuda":
        _require_cupy_gpu()
    else:
        _require_torch_gpu()
    rng = np.random.default_rng(2333)
    X = rng.normal(size=(120, 4))
    y = 0.5 + X @ np.array([1.5, -0.8, 0.0, 0.4]) + rng.normal(scale=0.3, size=120)
    w = rng.uniform(0.5, 2.0, size=120)

    tol = 1e-6
    for cls, kw in ((Lasso, {}), (ElasticNet, {"l1_ratio": 0.5})):
        model = cls(
            alpha=0.1, solver="fista", stopping="kkt", device=device,
            max_iter=4000, tol=tol, compute_inference=False, **kw,
        ).fit(X, y)
        assert model.converged_ is True
        ratio = kw.get("l1_ratio", 1.0)
        assert _kkt_residual(X, y, model.coef_, model.intercept_, 0.1, ratio) <= tol + 1e-9

    # Weighted GPU FISTA with stopping='kkt'
    m_w = ElasticNet(
        alpha=0.1, l1_ratio=0.5, solver="fista", stopping="kkt",
        device=device, max_iter=4000, tol=tol, compute_inference=False,
    ).fit(X, y, sample_weight=w)
    assert m_w.converged_ is True
    assert _kkt_residual(X, y, m_w.coef_, m_w.intercept_, 0.1, 0.5, w) <= tol + 1e-9

    # GPU coef_delta checks the final iteration even when max_iter % 5 != 0
    m_small = Lasso(
        alpha=100.0, solver="fista", stopping="coef_delta",
        device=device, max_iter=2, tol=1e-4, compute_inference=False,
    ).fit(X, y)
    assert m_small.converged_ is True

    # Ill-scaled diagonal fixture exhausts finite budget and warns on GPU too
    X_ill = np.diag([1000.0, 1.0])
    y_ill = np.array([1000.0, 1.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m_ill = Lasso(
            alpha=0.1, fit_intercept=False, solver="fista", stopping="kkt",
            device=device, max_iter=50, tol=1e-4, compute_inference=False,
        ).fit(X_ill, y_ill)
    assert m_ill.n_iter_ == 50
    assert m_ill.converged_ is False
    assert any(w.category.__name__ == "ConvergenceWarning" for w in caught)


# =============================================================================
# Issue #234: admm_rho validation and forwarding
# =============================================================================


@pytest.mark.parametrize(
    "bad_rho",
    [
        0, 0.0, -1.0, np.nan, np.inf, -np.inf,
        True, False, np.bool_(True), np.array(True), np.array([True]),
        "1.0", np.array("1.0"), np.array([1.0]), bytearray(b"1.0"),
        _ZeroDimItemWrapper(bytearray(b"1.0")),
        _ZeroDimItemWrapper(memoryview(b"1.0")),
        10**400,
        np.ma.masked,
        np.ma.masked_array(1.0, mask=True),
        1.0 + 0j,
    ],
)
def test_issue234_invalid_admm_rho_rejected_everywhere(bad_rho):
    with pytest.raises(ValueError, match="admm_rho"):
        Lasso(admm_rho=bad_rho, device="cpu", compute_inference=False)
    with pytest.raises(ValueError, match="admm_rho"):
        LassoCV(admm_rho=bad_rho, device="cpu", compute_inference=False)

    X = np.eye(4)
    y = np.ones(4)
    from statgpu.losses import get_loss

    with pytest.raises(ValueError, match="rho"):
        admm_solver(get_loss("squared_error"), L1Penalty(0.1), X, y, rho=bad_rho)

    # set_params rejects invalid admm_rho immediately; direct attribute mutation rejects at fit()
    m_set = Lasso(solver="admm", admm_rho=1.0, device="cpu", compute_inference=False)
    with pytest.raises(ValueError, match="admm_rho"):
        m_set.set_params(admm_rho=bad_rho)

    m_mut = Lasso(solver="admm", admm_rho=1.0, device="cpu", compute_inference=False)
    m_mut.admm_rho = bad_rho
    with pytest.raises(ValueError, match="admm_rho"):
        m_mut.fit(X, y)

    lcv_set = LassoCV(alphas=[0.1, 0.2], cv=2, solver="admm", admm_rho=1.0, device="cpu", compute_inference=False)
    with pytest.raises(ValueError, match="admm_rho"):
        lcv_set.set_params(admm_rho=bad_rho)

    lcv_mut = LassoCV(alphas=[0.1, 0.2], cv=2, solver="admm", admm_rho=1.0, device="cpu", compute_inference=False)
    lcv_mut.admm_rho = bad_rho
    with pytest.raises(ValueError, match="admm_rho"):
        lcv_mut.fit(X, y)


@pytest.mark.parametrize("rho", [0.1, 2.5, 10.0])
def test_issue234_admm_rho_forwarded_and_reaches_optimum(monkeypatch, rho):
    from statgpu import solvers
    clone = pytest.importorskip("sklearn.base").clone

    rng = np.random.default_rng(234)
    X = rng.normal(size=(120, 4))
    y = 0.5 + X @ np.array([1.5, -0.8, 0.0, 0.4]) + rng.normal(scale=0.3, size=120)

    seen_rhos = []
    orig_admm = solvers.admm_solver

    def spy_admm(*args, **kwargs):
        seen_rhos.append(kwargs.get("rho"))
        return orig_admm(*args, **kwargs)

    monkeypatch.setattr(solvers, "admm_solver", spy_admm)

    m = Lasso(alpha=0.1, solver="admm", admm_rho=rho, device="cpu", max_iter=3000, tol=1e-9, compute_inference=False)
    m_cloned = clone(m)
    assert m_cloned.get_params()["admm_rho"] == rho
    m_cloned.fit(X, y)
    assert seen_rhos[-1] == rho
    assert _kkt_residual(X, y, m_cloned.coef_, m_cloned.intercept_, 0.1, 1.0) < 1e-6

    lcv = LassoCV(
        alphas=[0.05, 0.2], cv=2, solver="admm", admm_rho=1.0,
        device="cpu", max_iter=3000, tol=1e-9, random_state=4,
        compute_inference=False,
    )
    lcv.admm_rho = rho
    lcv.fit(X, y)
    assert seen_rhos[-1] == rho
    assert _kkt_residual(X, y, lcv.coef_, lcv.intercept_, lcv.alpha_, 1.0) < 1e-6


def test_issue234_bootstrap_child_refits_preserve_admm_rho(monkeypatch):
    from statgpu import solvers

    rng = np.random.default_rng(2345)
    X = rng.normal(size=(40, 3))
    y = 0.5 + X @ np.array([1.2, -0.6, 0.0]) + rng.normal(scale=0.3, size=40)

    seen_rhos = []
    orig_admm = solvers.admm_solver

    def spy_admm(*args, **kwargs):
        seen_rhos.append(kwargs.get("rho"))
        return orig_admm(*args, **kwargs)

    monkeypatch.setattr(solvers, "admm_solver", spy_admm)
    Lasso(
        alpha=0.1,
        solver="admm",
        admm_rho=5.0,
        compute_inference=True,
        inference_method="bootstrap",
        n_bootstrap=3,
        bootstrap_random_state=1,
        device="cpu",
    ).fit(X, y)
    assert seen_rhos == [5.0, 5.0, 5.0, 5.0]


def test_issue233_l2_fista_does_not_publish_converged():
    from statgpu import Ridge

    rng = np.random.default_rng(2339)
    X = rng.normal(size=(30, 3))
    y = rng.normal(size=30)
    r_fista = Ridge(alpha=0.5, solver="fista", device="cpu", compute_inference=False).fit(X, y)
    assert not hasattr(r_fista, "converged_")
    p_l2 = PenalizedLinearRegression(
        penalty="l2", alpha=0.5, solver="fista", device="cpu", compute_inference=False
    ).fit(X, y)
    assert not hasattr(p_l2, "converged_")


def test_issue180_debiased_runtime_guard_validates_hac_maxlags_first():
    from types import SimpleNamespace
    from statgpu.linear_model._nodewise_alpha_contract import (
        _validate_debiased_covariance_runtime,
    )

    with pytest.raises(ValueError, match="hac_maxlags"):
        _validate_debiased_covariance_runtime(
            SimpleNamespace(cov_type="nonrobust", hac_maxlags=-1)
        )
    with pytest.raises(NotImplementedError, match="hac_maxlags"):
        _validate_debiased_covariance_runtime(
            SimpleNamespace(cov_type="nonrobust", hac_maxlags=2)
        )


@pytest.mark.gpu
@pytest.mark.parametrize("device", ["cuda", "torch"])
def test_issue234_admm_rho_gpu(monkeypatch, device):
    if device == "cuda":
        _require_cupy_gpu()
    else:
        _require_torch_gpu()
    from statgpu import solvers

    rng = np.random.default_rng(2340)
    X = rng.normal(size=(100, 4))
    y = 0.5 + X @ np.array([1.5, -0.8, 0.0, 0.4]) + rng.normal(scale=0.3, size=100)

    seen_rhos = []
    orig_admm = solvers.admm_solver

    def spy_admm(*args, **kwargs):
        seen_rhos.append(kwargs.get("rho"))
        return orig_admm(*args, **kwargs)

    monkeypatch.setattr(solvers, "admm_solver", spy_admm)
    m = Lasso(alpha=0.1, solver="admm", admm_rho=3.5, device=device, max_iter=3000, tol=1e-8, compute_inference=False).fit(X, y)
    assert seen_rhos[-1] == 3.5
    assert _kkt_residual(X, y, m.coef_, m.intercept_, 0.1, 1.0) < 1e-5


# =============================================================================
# Issue #184: KDE confidence_level NaN / domain / bool guard
# =============================================================================


@pytest.mark.parametrize("level", _INVALID_UNIT_INTERVAL)
@pytest.mark.parametrize("route", ["ci_normal", "ci_bootstrap", "bootstrap_direct"])
def test_issue184_kde_confidence_level_rejected_before_fit(monkeypatch, level, route):
    x = np.linspace(-2.0, 2.0, 30)
    grid = np.linspace(-1.0, 1.0, 10)
    monkeypatch.setattr(
        kde_mod,
        "fit_kde",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("fit_kde must not run for invalid confidence_level")),
    )
    with pytest.raises(ValueError, match=r"confidence_level must be finite and in \(0, 1\)"):
        if route == "ci_normal":
            kde_confidence_interval(x, grid, confidence_level=level, method="normal", backend="numpy")
        elif route == "ci_bootstrap":
            kde_confidence_interval(x, grid, confidence_level=level, method="bootstrap", n_resamples=10, backend="numpy")
        else:
            kde_bootstrap_confidence_interval(x, grid, confidence_level=level, n_resamples=10, backend="numpy")


@pytest.mark.parametrize("level", [0.95, np.float64(0.9), np.float32(0.95), 1e-6, 1.0 - 1e-6])
def test_issue184_kde_valid_confidence_levels_numpy(level):
    rng = np.random.default_rng(184)
    x = rng.normal(size=60)
    grid = np.linspace(-2.0, 2.0, 15)
    res = kde_confidence_interval(x, grid, confidence_level=level, method="normal", backend="numpy")
    assert np.isfinite(res.lower).all() and np.isfinite(res.upper).all()
    assert np.all(res.upper >= res.lower)

    res_b = kde_bootstrap_confidence_interval(
        x, grid, confidence_level=level, n_resamples=20, random_state=7, backend="numpy"
    )
    assert np.isfinite(res_b.lower).all() and np.isfinite(res_b.upper).all()
    assert np.all(res_b.upper >= res_b.lower)


@pytest.mark.parametrize("level", [0.95, np.float32(0.95)])
def test_issue184_kde_valid_confidence_levels_torch_cpu(level):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(184)
    xt = torch.tensor(rng.normal(size=60), dtype=torch.float64)
    gt = torch.tensor(np.linspace(-2.0, 2.0, 15), dtype=torch.float64)
    with pytest.raises(ValueError, match="confidence_level"):
        kde_confidence_interval(xt, gt, confidence_level=torch.tensor(True), backend="torch")
    res_t = kde_confidence_interval(xt, gt, confidence_level=level, method="normal", backend="torch")
    assert np.isfinite(res_t.lower).all() and np.isfinite(res_t.upper).all()
    assert np.all(res_t.upper >= res_t.lower)


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["cupy", "torch"])
def test_issue184_kde_confidence_level_gpu(backend):
    if backend == "cupy":
        _require_cupy_gpu()
    else:
        _require_torch_gpu()
    rng = np.random.default_rng(1840)
    x = rng.normal(size=50)
    grid = np.linspace(-2.0, 2.0, 10)
    with pytest.raises(ValueError, match="confidence_level"):
        kde_confidence_interval(x, grid, confidence_level=np.nan, backend=backend)
    with pytest.raises(ValueError, match="confidence_level"):
        kde_bootstrap_confidence_interval(x, grid, confidence_level=np.nan, n_resamples=10, backend=backend)
    res = kde_confidence_interval(x, grid, confidence_level=0.95, backend=backend)
    assert np.isfinite(res.lower).all() and np.isfinite(res.upper).all() and np.all(res.upper >= res.lower)


# =============================================================================
# Issue #210: Multiple-testing alpha NaN / domain / bool guard
# =============================================================================


@pytest.mark.parametrize("alpha", _INVALID_UNIT_INTERVAL)
@pytest.mark.parametrize("method", ["bh", "by", "holm", "bonferroni", "hochberg"])
def test_issue210_multiple_testing_alpha_rejected_all_methods(alpha, method):
    pvals = np.array([0.01, 0.04, 0.2, 0.8])
    with pytest.raises(ValueError, match=r"alpha must be finite and in \(0, 1\)"):
        adjust_pvalues(pvals, method=method, alpha=alpha, backend="numpy")
    with pytest.raises(ValueError, match=r"alpha must be finite and in \(0, 1\)"):
        multipletests(pvals, alpha=alpha, method=method, backend="numpy")


@pytest.mark.parametrize("alpha", _INVALID_UNIT_INTERVAL)
def test_issue210_estimator_adjust_pvalues_validates_alpha_before_casting(monkeypatch, alpha):
    X = np.random.default_rng(210).normal(size=(30, 3))
    y = 1.0 + 2.0 * X[:, 0] + np.random.default_rng(211).normal(scale=0.3, size=30)
    est = LinearRegression(device="cpu").fit(X, y)

    monkeypatch.setattr(
        LinearRegression,
        "_cast_inference_array",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("_cast_inference_array must not run for invalid alpha")),
    )
    with pytest.raises(ValueError, match=r"alpha must be finite and in \(0, 1\)"):
        est.adjust_pvalues(alpha=alpha)
    with pytest.raises(ValueError, match=r"alpha must be finite and in \(0, 1\)"):
        est.adjust_pvalues(pvalues=np.array([0.01, 0.2]), alpha=alpha)


def test_issue210_multiple_testing_axis_and_scalar_numpy():
    pvals_2d = np.array([[0.001, 0.04, 0.5], [0.2, 0.02, 0.9]])
    with pytest.raises(ValueError, match="alpha"):
        adjust_pvalues(pvals_2d, method="bh", alpha=np.nan, axis=1, backend="numpy")
    with pytest.raises(ValueError, match="alpha"):
        adjust_pvalues(0.02, method="holm", alpha=np.nan, backend="numpy")

    reject, adj = adjust_pvalues(pvals_2d, method="bh", alpha=0.05, axis=1, backend="numpy")
    assert adj.shape == pvals_2d.shape and reject.shape == pvals_2d.shape


def test_issue210_multiple_testing_torch_cpu():
    torch = pytest.importorskip("torch")
    t_p = torch.tensor([0.01, 0.04, 0.5], dtype=torch.float64)
    for bad_a in (np.nan, torch.tensor(float("nan")), torch.tensor(True)):
        with pytest.raises(ValueError, match="alpha"):
            adjust_pvalues(t_p, method="bh", alpha=bad_a, backend="torch")
    rej_t, adj_t = adjust_pvalues(t_p, method="bh", alpha=0.05, backend="torch")
    assert tuple(adj_t.shape) == (3,) and tuple(rej_t.shape) == (3,)


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["cupy", "torch"])
def test_issue210_multiple_testing_gpu(backend):
    pvals = np.array([0.005, 0.03, 0.2, 0.7])
    if backend == "cupy":
        cp = _require_cupy_gpu()
        arr = cp.asarray(pvals)
    else:
        torch = _require_torch_gpu()
        arr = torch.tensor(pvals, dtype=torch.float64, device="cuda")

    with pytest.raises(ValueError, match="alpha"):
        adjust_pvalues(arr, method="bh", alpha=np.nan, backend=backend)
    with pytest.raises(ValueError, match="alpha"):
        multipletests(arr, alpha=np.nan, method="holm", backend=backend)
    rej, adj = adjust_pvalues(arr, method="bh", alpha=0.05, backend=backend)
    assert tuple(adj.shape) == (4,) and tuple(rej.shape) == (4,)


# =============================================================================
# Issue #235: Knockoff q NaN / domain / bool guard
# =============================================================================

_KNOCKOFF_ROUTES = [
    pytest.param(fixed_x_knockoff_filter, {}, id="fixed-fn"),
    pytest.param(model_x_knockoff_filter, {}, id="model-fn"),
    pytest.param(knockoff_filter, {"knockoff_type": "fixed_x"}, id="unified-fixed"),
    pytest.param(knockoff_filter, {"knockoff_type": "model_x"}, id="unified-model"),
    pytest.param(FixedXKnockoffSelector, {}, id="fixed-sel"),
    pytest.param(KnockoffSelector, {"knockoff_type": "fixed_x"}, id="sel-fixed"),
    pytest.param(KnockoffSelector, {"knockoff_type": "model_x"}, id="sel-model"),
]


@pytest.mark.parametrize("entrypoint,branch", _KNOCKOFF_ROUTES)
@pytest.mark.parametrize("fdr_control", ["knockoff_plus", "knockoff"])
@pytest.mark.parametrize("q", _INVALID_UNIT_INTERVAL)
def test_issue235_knockoff_invalid_q_rejected_before_work(monkeypatch, entrypoint, branch, fdr_control, q):
    X, y, Xk = _centered_knockoff_pair()
    for name in ("_build_fixed_x_knockoffs", "_build_model_x_knockoffs", "_compute_w_statistics"):
        monkeypatch.setattr(
            _knockoff,
            name,
            lambda *a, **k: (_ for _ in ()).throw(AssertionError(f"{name} must not run for invalid q")),
        )
    with pytest.raises(ValueError, match=r"q must be finite and strictly between 0 and 1"):
        if inspect.isclass(entrypoint):
            entrypoint(q=q, fdr_control=fdr_control, backend="numpy", **branch).fit(X, y, Xk=Xk)
        else:
            entrypoint(X, y, Xk=Xk, q=q, fdr_control=fdr_control, backend="numpy", **branch)


@pytest.mark.parametrize("q", _INVALID_UNIT_INTERVAL)
def test_issue235_knockoff_threshold_helper_rejects_invalid_q(q):
    W = np.array([3.0, -1.0, 2.0, 0.5])
    with pytest.raises(ValueError, match=r"q must be finite and strictly between 0 and 1"):
        _knockoff_utils._knockoff_threshold_and_path(W, q=q, offset=1)


def test_issue235_knockoff_selectors_validate_q_before_input_finiteness():
    X, y, Xk = _centered_knockoff_pair()
    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    for sel in (
        KnockoffSelector(knockoff_type="fixed_x", q=np.nan, backend="numpy"),
        FixedXKnockoffSelector(q=np.nan, backend="numpy"),
    ):
        with pytest.raises(ValueError, match=r"q must be finite and strictly between 0 and 1"):
            sel.fit(X_nan, y, Xk=Xk)


def test_issue235_knockoff_torch_cpu_invalid_q_rejected():
    torch = pytest.importorskip("torch")
    X, y, Xk = _centered_knockoff_pair()
    Xt, yt, Xkt = [torch.as_tensor(a, device="cpu") for a in (X, y, Xk)]
    with pytest.raises(ValueError, match="q must be finite"):
        fixed_x_knockoff_filter(Xt, yt, Xk=Xkt, q=np.nan, backend="torch")
    with pytest.raises(ValueError, match="q must be finite"):
        model_x_knockoff_filter(Xt, yt, Xk=Xkt, q=np.nan, backend="torch")


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["cupy", "torch"])
def test_issue235_knockoff_q_guard_gpu(backend):
    X, y, Xk = _centered_knockoff_pair()
    if backend == "cupy":
        cp = _require_cupy_gpu()
        Xg, yg, Xkg = cp.asarray(X), cp.asarray(y), cp.asarray(Xk)
    else:
        torch = _require_torch_gpu()
        Xg = torch.tensor(X, dtype=torch.float64, device="cuda")
        yg = torch.tensor(y, dtype=torch.float64, device="cuda")
        Xkg = torch.tensor(Xk, dtype=torch.float64, device="cuda")

    with pytest.raises(ValueError, match="q must be finite"):
        fixed_x_knockoff_filter(Xg, yg, Xk=Xkg, q=np.nan, backend=backend)
    res = fixed_x_knockoff_filter(Xg, yg, Xk=Xkg, q=0.2, backend=backend)
    assert res.q == 0.2 and res.backend == backend and np.isfinite(res.W).all()
