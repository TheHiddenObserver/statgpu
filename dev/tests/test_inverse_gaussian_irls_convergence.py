"""Inverse-Gaussian mean clipping, dispersion, CV, float32, and IRLS contracts."""

import numpy as np
import pytest

from statgpu.glm_core import InverseGaussianLoss, get_glm_loss
from statgpu.glm_core._fused import _fused_glm_value_and_gradient
from statgpu.glm_core._solver_utils import (
    _fused_glm_value_and_gradient as _utils_fused_glm_value_and_gradient,
)
from statgpu.inference._dispersion import glm_pearson_dispersion
from statgpu.inference._sandwich import _default_dispersion
from statgpu.linear_model import (
    GeneralizedLinearModel,
    InverseGaussianRegression,
    PenalizedGLM_CV,
    PenalizedInverseGaussianRegression,
)
from statgpu.linear_model.penalized._penalized_cv import (
    _res_invgauss,
    _val_invgauss,
)


def _synthetic_ig_data(n=600, p=4, intercept=-2.8, seed=123):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    beta = np.linspace(-0.2, 0.25, p)
    eta = intercept + X @ beta
    mu = np.exp(eta)
    y = mu * rng.gamma(6.0, 1.0 / 6.0, size=n)
    return X, y


def _fit_statsmodels_ig(X, y, sample_weight=None):
    sm = pytest.importorskip("statsmodels.api")
    return sm.GLM(
        y,
        sm.add_constant(X),
        family=sm.families.InverseGaussian(link=sm.families.links.Log()),
        freq_weights=sample_weight,
    ).fit(maxiter=1000, tol=1e-10)


def _ig_score_norm(X, y, intercept, coef, sample_weight=None):
    X_design = np.column_stack([np.ones(X.shape[0]), X])
    params = np.concatenate([[intercept], coef])
    mu = np.exp(X_design @ params)
    per_sample = (mu - y) / (mu * mu)
    if sample_weight is not None:
        grad = X_design.T @ (sample_weight * per_sample) / np.sum(sample_weight)
    else:
        grad = X_design.T @ per_sample / X.shape[0]
    return float(np.linalg.norm(grad))


def test_irls_converges_and_satisfies_score_for_small_and_large_means():
    """Core convergence check must run even when statsmodels is absent."""
    # Below old 5e-2 lower floor (min(mu) < 0.02) and above old 1e3 upper cap (> 2000).
    for intercept, seed in [(-2.8, 123), (-9.5, 124), (7.6, 125)]:
        X, y = _synthetic_ig_data(n=500, p=4, intercept=intercept, seed=seed)
        model = InverseGaussianRegression(
            C=0.0,
            max_iter=1000,
            tol=1e-9,
            compute_inference=False,
            device="cpu",
        ).fit(X, y)

        assert model.n_iter_ < 100
        score_norm = _ig_score_norm(X, y, model.intercept_, model.coef_)
        assert score_norm < 1e-8, (intercept, score_norm)


def test_irls_converges_for_means_below_old_floor_matches_statsmodels():
    X, y = _synthetic_ig_data(n=1200, p=5, intercept=-2.8, seed=123)
    reference = _fit_statsmodels_ig(X, y)

    model = GeneralizedLinearModel(
        family="inverse_gaussian",
        C=0.0,
        max_iter=1000,
        tol=1e-9,
        compute_inference=False,
        device="cpu",
    ).fit(X, y)

    assert model.n_iter_ < 1000
    np.testing.assert_allclose(model.coef_, reference.params[1:], rtol=0.0, atol=1e-8)
    np.testing.assert_allclose(model.intercept_, reference.params[0], rtol=0.0, atol=1e-8)


@pytest.mark.parametrize("intercept,seed", [(-2.8, 124), (-9.2, 126), (7.6, 127)])
def test_nonrobust_and_hc_inference_unfloored_across_small_and_large_means(
    intercept, seed
):
    """Nonrobust dispersion must not clamp V(mu)=mu^3 at 1e-10 for mu < 4.64e-4."""
    X, y = _synthetic_ig_data(n=600, p=4, intercept=intercept, seed=seed)
    reference = _fit_statsmodels_ig(X, y)

    for cov_type in ("nonrobust", "hc0", "hc1"):
        model = GeneralizedLinearModel(
            family="inverse_gaussian",
            C=0.0,
            max_iter=1000,
            tol=1e-9,
            compute_inference=True,
            cov_type=cov_type,
            device="cpu",
        ).fit(X, y)

        assert model.n_iter_ < 100
        if cov_type == "nonrobust":
            np.testing.assert_allclose(model._bse, reference.bse, rtol=1e-6, atol=1e-10)
            np.testing.assert_allclose(
                model._pvalues, reference.pvalues, rtol=1e-6, atol=1e-8
            )
        else:
            assert np.all(np.isfinite(model._bse)) and np.all(model._bse > 0)
            assert np.all(np.isfinite(model._pvalues))


@pytest.mark.parametrize("scale", [1e-6, 1e-4, 1.0, 5e3])
def test_closed_form_intercept_dispersion_and_oracle_are_scale_invariant(scale):
    """Closed-form intercept-only SE must be exact and scale-invariant without statsmodels."""
    base = np.tile([0.8, 1.0, 1.2], 6)
    weights = np.tile([1.0, 2.0, 1.0], 6)
    y = base * scale

    expected_disp = float(
        np.sum(weights * ((base - 1.0) ** 2)) / (scale * (len(base) - 1))
    )
    expected_se = float(
        np.sqrt(np.sum(weights * ((base - 1.0) ** 2)) / ((len(base) - 1) * np.sum(weights)))
    )

    loss = get_glm_loss("inverse_gaussian")
    X_design = np.ones((len(base), 1), dtype=np.float64)
    params = np.array([np.log(scale)], dtype=np.float64)

    disp_default = _default_dispersion(
        loss, X_design, y, params, len(base), 1, sample_weight=weights
    )
    np.testing.assert_allclose(disp_default, expected_disp, rtol=1e-12, atol=0.0)

    disp_unweighted_expected = float(
        np.sum((base - 1.0) ** 2) / (scale * (len(base) - 1))
    )
    disp_helper = glm_pearson_dispersion(loss, X_design, y, params, len(base) - 1)
    np.testing.assert_allclose(disp_helper, disp_unweighted_expected, rtol=1e-12, atol=0.0)

    from statgpu.linear_model.penalized._inference_mixin import (
        _oracle_pearson_dispersion,
    )

    disp_oracle = _oracle_pearson_dispersion(loss, X_design, y, params, weights)
    np.testing.assert_allclose(disp_oracle, expected_disp, rtol=1e-12, atol=0.0)

    # Direct GLM nonrobust SE must remain scale-invariant even at mu = 1e-6 (mu^3 = 1e-18).
    glm = InverseGaussianRegression(
        C=0.0,
        fit_intercept=False,
        max_iter=500,
        tol=1e-8,
        compute_inference=True,
        cov_type="nonrobust",
        device="cpu",
    ).fit(X_design, y, sample_weight=weights)
    np.testing.assert_allclose(glm.coef_[0], np.log(scale), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(glm._bse[0], expected_se, rtol=1e-7, atol=0.0)


def test_oracle_scad_small_mean_matches_exact_unfloored_se():
    """End-to-end SCAD oracle refit at mu = 1e-6 must not clamp V(mu)=mu^3 at 1e-10."""
    base = np.tile([0.8, 1.0, 1.2], 6)
    weights = np.tile([1.0, 2.0, 1.0], 6)
    X = np.zeros((len(base), 1), dtype=np.float64)
    scale = 1e-6
    y = base * scale
    expected_se = float(
        np.sqrt(np.sum(weights * ((base - 1.0) ** 2)) / ((len(base) - 1) * np.sum(weights)))
    )
    oracle = PenalizedInverseGaussianRegression(
        penalty="scad",
        alpha=0.1,
        max_iter=5000,
        tol=1e-8,
        compute_inference=True,
        inference_method="oracle",
        cov_type="nonrobust",
        device="cpu",
    ).fit(X, y, sample_weight=weights)
    np.testing.assert_allclose(oracle._params[0], np.log(scale), rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(oracle._bse[0], expected_se, rtol=1e-7, atol=0.0)


def test_loss_fused_and_cv_primitives_agree_across_full_domain():
    """InverseGaussianLoss, fused kernels, and CV helpers must share exact bounds."""
    loss = InverseGaussianLoss()
    rng = np.random.default_rng(7)
    X = rng.normal(size=(12, 3))
    coef = np.array([0.4, -0.3, 0.2], dtype=np.float64)
    # Include eta across small (< 1e-5), mid, and large (> 1e3) means.
    eta = np.array([-25.0, -23.0, -14.0, -9.0, -3.0, 0.0, 5.0, 8.0, 14.0, 20.0, -10.0, 7.5])
    y = np.clip(np.exp(eta), 1e-8, 1e5) * 1.1

    np.testing.assert_allclose(
        _val_invgauss(eta, y), loss.per_sample_value(eta, y), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        _res_invgauss(eta, y), loss.per_sample_gradient(eta, y), rtol=1e-12, atol=1e-12
    )

    # Verify monotonicity of CV loss around true small mean mu = 1e-6 (formerly broken).
    y_tiny = np.full(4, 1e-6)
    val_true = float(np.mean(_val_invgauss(np.full(4, np.log(1e-6)), y_tiny)))
    val_wrong = float(np.mean(_val_invgauss(np.full(4, np.log(1e-8)), y_tiny)))
    assert val_true < val_wrong

    # Verify CV helpers match InverseGaussianLoss in float32 on extreme eta tails too.
    eta_f32_ext = np.array([-25.0, -15.0, -5.0, 0.0, 8.0, 20.0], dtype=np.float32)
    y_f32_ext = np.array([1e-4, 1e-4, 1e-2, 1.0, 500.0, 1e5], dtype=np.float32)
    val_cv_f32 = _val_invgauss(eta_f32_ext, y_f32_ext)
    res_cv_f32 = _res_invgauss(eta_f32_ext, y_f32_ext)
    assert np.all(np.isfinite(val_cv_f32)) and np.all(np.isfinite(res_cv_f32))
    assert np.all(np.isfinite(res_cv_f32 * res_cv_f32))
    np.testing.assert_allclose(
        val_cv_f32, loss.per_sample_value(eta_f32_ext, y_f32_ext), rtol=1e-5, atol=0.0
    )
    np.testing.assert_allclose(
        res_cv_f32, loss.per_sample_gradient(eta_f32_ext, y_f32_ext), rtol=1e-5, atol=0.0
    )

    # Verify fused kernels match unfused InverseGaussianLoss in both float64 and float32,
    # including extreme float32 tails hitting _MU_LO_F32 and _MU_HI.
    for dtype in (np.float64, np.float32):
        Xd = X.astype(dtype)
        yd = np.exp(Xd @ coef.astype(dtype)) * dtype(1.05)
        cd = coef.astype(dtype)
        val_ref = loss.value(Xd, yd, cd)
        grad_ref = loss.gradient(Xd, yd, cd)
        val_f, grad_f = _fused_glm_value_and_gradient(loss, Xd, yd, cd)
        val_u, grad_u = _utils_fused_glm_value_and_gradient(loss, Xd, yd, cd)
        rtol = 1e-5 if dtype is np.float32 else 1e-12
        np.testing.assert_allclose(val_f, val_ref, rtol=rtol, atol=0.0)
        np.testing.assert_allclose(grad_f, grad_ref, rtol=rtol, atol=0.0)
        np.testing.assert_allclose(val_u, val_ref, rtol=rtol, atol=0.0)
        np.testing.assert_allclose(grad_u, grad_ref, rtol=rtol, atol=0.0)

    X_ext_f32 = np.column_stack(
        [np.ones(len(eta_f32_ext), dtype=np.float32), eta_f32_ext]
    )
    coef_ext_f32 = np.array([0.0, 1.0], dtype=np.float32)
    val_ext_ref = loss.value(X_ext_f32, y_f32_ext, coef_ext_f32)
    grad_ext_ref = loss.gradient(X_ext_f32, y_f32_ext, coef_ext_f32)
    val_ext_f, grad_ext_f = _fused_glm_value_and_gradient(
        loss, X_ext_f32, y_f32_ext, coef_ext_f32
    )
    assert np.isfinite(val_ext_f) and np.all(np.isfinite(grad_ext_f))
    np.testing.assert_allclose(val_ext_f, val_ext_ref, rtol=1e-5, atol=0.0)
    np.testing.assert_allclose(grad_ext_f, grad_ext_ref, rtol=1e-5, atol=0.0)


@pytest.mark.parametrize("magnitude", [1e22, 3e38])
def test_numpy_clip_grad_on_device_float32_no_overflow(magnitude):
    """NumPy float32 gradient clipping must preserve direction, exact norm, and dtype."""
    from statgpu.backends._array_ops import _clip_grad_on_device
    from statgpu.solvers._constants import (
        _GRAD_CLIP_ABS_FLOOR,
        _GRAD_CLIP_COEF_FACTOR,
        _GRAD_CLIP_MAX,
    )

    grad = np.array([magnitude, -2.0 * magnitude if magnitude < 1.5e38 else -magnitude, magnitude], dtype=np.float32)
    coef_old = np.ones(3, dtype=np.float32)
    expected_gmax = max(
        float(np.sum(np.abs(coef_old))) * _GRAD_CLIP_COEF_FACTOR + _GRAD_CLIP_ABS_FLOOR,
        _GRAD_CLIP_MAX,
    )
    clipped = _clip_grad_on_device(grad, coef_old, "numpy")
    assert clipped.dtype == np.float32
    assert np.all(np.isfinite(clipped))
    norm = float(np.linalg.norm(clipped.astype(np.float64)))
    np.testing.assert_allclose(norm, expected_gmax, rtol=1e-5, atol=0.0)
    expected_dir = (grad.astype(np.float64) / np.linalg.norm(grad.astype(np.float64)))
    actual_dir = clipped.astype(np.float64) / norm
    np.testing.assert_allclose(actual_dir, expected_dir, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("solver", ["irls", "newton", "lbfgs", "fista"])
def test_float32_inverse_gaussian_remains_finite_on_extreme_small_eta(solver):
    """Native float32 solvers and loss evaluations must not overflow to inf/NaN."""
    loss = InverseGaussianLoss()
    eta_f32 = np.array([-30.0, -25.0, -15.0, -5.0, 0.0, 8.0], dtype=np.float32)
    y_f32 = np.array([1e-4, 1e-4, 1e-4, 1e-2, 1.0, 500.0], dtype=np.float32)
    mu_f32 = loss._mu_from_eta(eta_f32)
    assert np.all(mu_f32 >= np.float32(loss._MU_LO_F32))
    grad_f32 = loss.per_sample_gradient(eta_f32, y_f32)
    assert np.all(np.isfinite(grad_f32))
    assert np.all(np.isfinite(grad_f32 * grad_f32))

    X, y = _synthetic_ig_data(n=200, p=3, intercept=-3.0, seed=77)
    ref = GeneralizedLinearModel(
        family="inverse_gaussian",
        solver="irls",
        C=0.0,
        max_iter=300,
        tol=1e-9,
        compute_inference=False,
        device="cpu",
    ).fit(X, y)
    model = GeneralizedLinearModel(
        family="inverse_gaussian",
        solver=solver,
        C=0.0,
        max_iter=300,
        tol=1e-4,
        compute_inference=False,
        device="cpu",
    ).fit(X.astype(np.float32), y.astype(np.float32))
    assert np.all(np.isfinite(model.coef_))
    assert np.isfinite(model.intercept_)
    np.testing.assert_allclose(model.coef_, ref.coef_, rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(model.intercept_, ref.intercept_, rtol=1e-2, atol=1e-2)


def test_penalized_cv_small_mean_inverse_gaussian_completes_finitely():
    import warnings
    from statgpu.solvers._convergence import ConvergenceWarning

    X, y = _synthetic_ig_data(n=120, p=3, intercept=-12.0, seed=88)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        cv = PenalizedGLM_CV(
            loss="inverse_gaussian",
            penalty="l2",
            alpha_grid=[1e-2, 1e-1, 1.0],
            cv=3,
            max_iter=300,
            tol=1e-6,
            device="cpu",
            random_state=42,
        ).fit(X, y)
    assert np.isfinite(cv.alpha_)
    assert np.all(np.isfinite(cv.coef_))
    assert np.isfinite(cv.intercept_)
    # Reject stalled intercept ~ ln(0.05) = -2.996 or zero-slope failures.
    assert abs(cv.intercept_ - (-12.0)) < 0.5
    assert float(np.linalg.norm(cv.coef_)) > 0.1
    direct = PenalizedInverseGaussianRegression(
        penalty="l2",
        alpha=float(cv.alpha_),
        max_iter=300,
        tol=1e-6,
        device="cpu",
    ).fit(X, y)
    np.testing.assert_allclose(cv.coef_, direct.coef_, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(cv.intercept_, direct.intercept_, rtol=1e-5, atol=1e-6)


def test_torch_cpu_small_mean_irls_and_unfloored_dispersion():
    """Verify Torch CPU native kernels without violating device='torch' CUDA-only contract."""
    torch = pytest.importorskip("torch")
    from statgpu.backends._array_ops import _clip_grad_on_device
    from statgpu.glm_core._family import InverseGaussian
    from statgpu.glm_core._irls import IRLSSolver
    from statgpu.inference._sandwich import m_estimation_inference

    X, y = _synthetic_ig_data(n=300, p=3, intercept=-9.2, seed=91)
    model_cpu = InverseGaussianRegression(
        C=0.0, max_iter=500, tol=1e-9, compute_inference=True, cov_type="nonrobust", device="cpu"
    ).fit(X, y)

    X_design = np.column_stack([np.ones(len(X), dtype=np.float64), X])
    X_t = torch.tensor(X_design, dtype=torch.float64, device="cpu")
    y_t = torch.tensor(y, dtype=torch.float64, device="cpu")
    params_t, n_iter = IRLSSolver(
        InverseGaussian(), max_iter=500, tol=1e-9
    ).fit(X_t, y_t, backend="torch")
    assert params_t.device.type == "cpu"
    assert n_iter < 100
    params_np = params_t.detach().cpu().numpy()
    np.testing.assert_allclose(params_np[1:], model_cpu.coef_, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(params_np[0], model_cpu.intercept_, rtol=1e-7, atol=1e-8)

    loss = InverseGaussianLoss()
    val_t, grad_t = _fused_glm_value_and_gradient(loss, X_t, y_t, params_t)
    assert val_t.device.type == "cpu" and grad_t.device.type == "cpu"
    np.testing.assert_allclose(
        float(val_t.item()), float(loss.value(X_design, y, params_np)), rtol=1e-10, atol=0.0
    )
    np.testing.assert_allclose(
        grad_t.detach().cpu().numpy(),
        loss.gradient(X_design, y, params_np),
        rtol=1e-9,
        atol=1e-10,
    )

    inf_t = m_estimation_inference(loss, X_t, y_t, params_t, cov_type="nonrobust")
    np.testing.assert_allclose(
        np.asarray(inf_t["bse"]), model_cpu._bse, rtol=1e-6, atol=1e-9
    )
    np.testing.assert_allclose(
        np.asarray(inf_t["pvalues"]), model_cpu._pvalues, rtol=1e-6, atol=1e-8
    )

    # Verify float32 Torch CPU CV helpers and _clip_grad_on_device (including near FLT_MAX).
    eta_f32 = torch.tensor([-25.0, -15.0, 20.0], dtype=torch.float32, device="cpu")
    y_f32 = torch.tensor([1e-4, 1e-4, 1e5], dtype=torch.float32, device="cpu")
    res_t = _res_invgauss(eta_f32, y_f32)
    val_cv_t = _val_invgauss(eta_f32, y_f32)
    assert res_t.device.type == "cpu" and val_cv_t.device.type == "cpu"
    assert torch.all(torch.isfinite(res_t)) and torch.all(torch.isfinite(val_cv_t))

    for mag in (1e22, 3e38):
        g_t = torch.tensor([mag, -mag, mag], dtype=torch.float32, device="cpu")
        c_t = torch.ones(3, dtype=torch.float32, device="cpu")
        clipped_t = _clip_grad_on_device(g_t, c_t, "torch")
        assert clipped_t.device.type == "cpu" and clipped_t.dtype == torch.float32
        assert torch.all(torch.isfinite(clipped_t))
        assert float(torch.linalg.norm(clipped_t.to(torch.float64)).item()) > 0.0


@pytest.mark.parametrize("device", ["cuda", "torch"])
def test_gpu_small_mean_and_large_mean_parity(device):
    if device == "cuda":
        cp = pytest.importorskip("cupy")
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("No CUDA device available")
    else:
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("Torch CUDA not available")

    for intercept, seed in [(-9.2, 201), (7.6, 202)]:
        X, y = _synthetic_ig_data(n=300, p=3, intercept=intercept, seed=seed)
        cpu = InverseGaussianRegression(
            C=0.0, max_iter=500, tol=1e-9, compute_inference=True, cov_type="nonrobust", device="cpu"
        ).fit(X, y)
        gpu = InverseGaussianRegression(
            C=0.0, max_iter=500, tol=1e-9, compute_inference=True, cov_type="nonrobust", device=device
        ).fit(X, y)
        assert gpu.n_iter_ < 100
        np.testing.assert_allclose(gpu.coef_, cpu.coef_, rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(gpu.intercept_, cpu.intercept_, rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(gpu._bse, cpu._bse, rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(gpu._pvalues, cpu._pvalues, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("device", ["cuda", "torch"])
def test_gpu_float32_and_clip_grad_no_overflow(device):
    """Native float32 GPU fits, extreme gradients, and _clip_grad_on_device stay finite."""
    from statgpu.backends._array_ops import _clip_grad_on_device

    if device == "cuda":
        cp = pytest.importorskip("cupy")
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("No CUDA device available")
        backend = "cupy"
        eta_ext = cp.array([-30.0, -25.0, -15.0], dtype=cp.float32)
        y_ext = cp.array([1e-4, 1e-4, 1e-4], dtype=cp.float32)
        coef_old = cp.ones(3, dtype=cp.float32)
    else:
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("Torch CUDA not available")
        backend = "torch"
        eta_ext = torch.tensor([-30.0, -25.0, -15.0], dtype=torch.float32, device="cuda")
        y_ext = torch.tensor([1e-4, 1e-4, 1e-4], dtype=torch.float32, device="cuda")
        coef_old = torch.ones(3, dtype=torch.float32, device="cuda")

    loss = InverseGaussianLoss()
    g = loss.per_sample_gradient(eta_ext, y_ext)
    g_np = cp.asnumpy(g) if backend == "cupy" else g.cpu().numpy()
    assert np.all(np.isfinite(g_np)) and np.all(np.isfinite(g_np * g_np))

    from statgpu.solvers._constants import (
        _GRAD_CLIP_ABS_FLOOR,
        _GRAD_CLIP_COEF_FACTOR,
        _GRAD_CLIP_MAX,
    )

    expected_gmax = max(
        3.0 * _GRAD_CLIP_COEF_FACTOR + _GRAD_CLIP_ABS_FLOOR, _GRAD_CLIP_MAX
    )
    for mag in (1e22, 3e38):
        if backend == "cupy":
            huge_grad = cp.array([mag, -mag, mag], dtype=cp.float32)
        else:
            huge_grad = torch.tensor([mag, -mag, mag], dtype=torch.float32, device="cuda")
        clipped = _clip_grad_on_device(huge_grad, coef_old, backend)
        assert str(clipped.dtype).endswith("float32")
        clipped_np = cp.asnumpy(clipped) if backend == "cupy" else clipped.cpu().numpy()
        assert np.all(np.isfinite(clipped_np))
        np.testing.assert_allclose(
            float(np.linalg.norm(clipped_np.astype(np.float64))),
            expected_gmax,
            rtol=1e-5,
            atol=0.0,
        )

    X, y = _synthetic_ig_data(n=200, p=3, intercept=-3.0, seed=203)
    X_f32, y_f32 = X.astype(np.float32), y.astype(np.float32)
    for solver in ("irls", "newton", "lbfgs", "fista"):
        m = GeneralizedLinearModel(
            family="inverse_gaussian",
            solver=solver,
            C=0.0,
            max_iter=300,
            tol=1e-5,
            compute_inference=False,
            device=device,
        ).fit(X_f32, y_f32)
        assert np.all(np.isfinite(m.coef_)) and np.isfinite(m.intercept_), (device, solver)
