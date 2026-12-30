"""Pure-FISTA smooth-objective convergence and GLM inference contracts.

Explicit ``solver="fista"`` must execute FISTA (never silently substituting
IRLS) and converge to a stationary point whose covariance, standard errors,
z-statistics, confidence intervals, and p-values match unpenalized IRLS and
independent ``statsmodels`` references across families, links, weights, and
NumPy/CuPy/Torch backends.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from statgpu.backends import _to_numpy
from statgpu.glm_core import GammaLoss, SquaredErrorLoss
from statgpu.glm_core._irls import IRLSSolver
from statgpu.linear_model import (
    GammaRegression,
    GeneralizedLinearModel,
    InverseGaussianRegression,
    NegativeBinomialRegression,
    PoissonRegression,
    TweedieRegression,
)
from statgpu.linear_model.penalized import (
    PenalizedGeneralizedLinearModel,
    SelectivePenalty,
)
from statgpu.penalties import L1Penalty, L2Penalty
from statgpu.solvers import fista_solver
from statgpu.solvers._convergence import ConvergenceWarning


def _forbid_irls(monkeypatch):
    def _blocked(*args, **kwargs):
        raise AssertionError(
            "Explicit solver='fista' must execute FISTA rather than substituting IRLS."
        )

    monkeypatch.setattr(GeneralizedLinearModel, "_fit_irls", _blocked)
    monkeypatch.setattr(IRLSSolver, "fit", _blocked)


def _glm_dataset(family: str, seed: int = 20261031, n: int = 240, p: int = 3):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float64)
    beta = np.linspace(-0.25, 0.35, p, dtype=np.float64)
    eta = 0.2 + X @ beta
    if family == "gaussian":
        y = eta + rng.normal(scale=0.5, size=n)
    elif family == "binomial":
        prob = 1.0 / (1.0 + np.exp(-eta))
        y = rng.binomial(1, prob).astype(np.float64)
    elif family in ("poisson", "negative_binomial"):
        y = rng.poisson(np.exp(eta)).astype(np.float64)
    else:
        y = rng.gamma(shape=4.0, scale=np.exp(eta) / 4.0).astype(np.float64)
    return X, np.asarray(y, dtype=np.float64)


def _statsmodels_family(family: str, link: str = "log"):
    sm = pytest.importorskip("statsmodels.api")
    if family == "gaussian":
        return sm.families.Gaussian()
    if family == "binomial":
        return sm.families.Binomial()
    if family == "poisson":
        return sm.families.Poisson()
    if family == "gamma":
        if link == "inverse_power":
            return sm.families.Gamma(link=sm.families.links.InversePower())
        return sm.families.Gamma(link=sm.families.links.Log())
    if family == "inverse_gaussian":
        return sm.families.InverseGaussian(link=sm.families.links.Log())
    if family == "negative_binomial":
        return sm.families.NegativeBinomial(alpha=1.0)
    if family == "tweedie":
        return sm.families.Tweedie(var_power=1.5, link=sm.families.links.Log())
    raise ValueError(f"Unsupported family: {family}")


def _assert_pure_fista_provenance(model, expected_backend: str = "numpy"):
    assert model._selected_solver == "fista"
    assert model._selected_backend_name == expected_backend
    assert model._fit_metadata["solver_used"] == "fista"
    assert model._inference_result is not None
    assert model._inference_result.metadata["solver_used"] == "fista"
    summary_text = model.summary()
    assert "Solver: fista" in summary_text
    assert "fista+irls" not in summary_text


@pytest.mark.parametrize(
    "family",
    [
        "gaussian",
        "binomial",
        "poisson",
        "gamma",
        "inverse_gaussian",
        "negative_binomial",
        "tweedie",
    ],
)
def test_explicit_fista_executes_pure_fista_and_matches_irls_and_statsmodels(
    monkeypatch, family
):
    sm = pytest.importorskip("statsmodels.api")
    X, y = _glm_dataset(family, seed=20261031, n=260, p=3)
    common = dict(
        family=family,
        C=0.0,
        compute_inference=True,
        cov_type="nonrobust",
        max_iter=1000,
        tol=1e-9,
        device="cpu",
    )
    reference_irls = GeneralizedLinearModel(solver="irls", **common).fit(X, y)
    sm_res = sm.GLM(
        y, sm.add_constant(X), family=_statsmodels_family(family)
    ).fit(maxiter=1000, tol=1e-10)

    _forbid_irls(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        fista = GeneralizedLinearModel(solver="fista", **common).fit(X, y)

    _assert_pure_fista_provenance(fista, expected_backend="numpy")

    params_fista = np.r_[fista.intercept_, fista.coef_]
    params_irls = np.r_[reference_irls.intercept_, reference_irls.coef_]
    np.testing.assert_allclose(params_fista, params_irls, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        params_fista, np.asarray(sm_res.params), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(fista._bse, reference_irls._bse, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        fista._bse, np.asarray(sm_res.bse), rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        fista._pvalues, reference_irls._pvalues, rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        fista._pvalues, np.asarray(sm_res.pvalues), rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        fista._conf_int, np.asarray(sm_res.conf_int()), rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize(
    "wrapper_cls,kwargs,family,link",
    [
        (PoissonRegression, {}, "poisson", "log"),
        (GammaRegression, {"link": "log"}, "gamma", "log"),
        (GammaRegression, {"link": "inverse_power"}, "gamma", "inverse_power"),
        (InverseGaussianRegression, {}, "inverse_gaussian", "log"),
        (NegativeBinomialRegression, {"alpha": 1.0}, "negative_binomial", "log"),
        (TweedieRegression, {"power": 1.5}, "tweedie", "log"),
    ],
)
def test_typed_glm_wrappers_explicit_fista_inference_without_irls(
    monkeypatch, wrapper_cls, kwargs, family, link
):
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(20261040)
    n, p = 240, 3
    X = rng.normal(size=(n, p)).astype(np.float64)
    if link == "inverse_power":
        eta = 1.6 + X @ np.array([0.2, -0.15, 0.12], dtype=np.float64)
        mu = 1.0 / eta
        y = rng.gamma(shape=6.0, scale=mu / 6.0).astype(np.float64)
    else:
        X, y = _glm_dataset(family, seed=20261040, n=n, p=p)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sm_res = sm.GLM(
            y, sm.add_constant(X), family=_statsmodels_family(family, link=link)
        ).fit(maxiter=1000, tol=1e-10)

    _forbid_irls(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model = wrapper_cls(
            solver="fista",
            compute_inference=True,
            cov_type="nonrobust",
            max_iter=1500,
            tol=1e-9,
            device="cpu",
            **kwargs,
        ).fit(X, y)

    _assert_pure_fista_provenance(model, expected_backend="numpy")
    params = np.r_[model.intercept_, model.coef_]
    np.testing.assert_allclose(params, np.asarray(sm_res.params), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(model._bse, np.asarray(sm_res.bse), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        model._pvalues, np.asarray(sm_res.pvalues), rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize("cov_type", ["nonrobust", "hc0", "hc1"])
@pytest.mark.parametrize("fit_intercept", [True, False])
def test_fista_inference_cov_types_and_no_intercept(
    monkeypatch, cov_type, fit_intercept
):
    sm = pytest.importorskip("statsmodels.api")
    X, y = _glm_dataset("gamma", seed=20261041, n=240, p=3)
    X_sm = sm.add_constant(X) if fit_intercept else X
    common = dict(
        family="gamma",
        C=0.0,
        fit_intercept=fit_intercept,
        compute_inference=True,
        cov_type=cov_type,
        max_iter=1000,
        tol=1e-9,
        device="cpu",
    )
    ref_irls = GeneralizedLinearModel(solver="irls", **common).fit(X, y)
    sm_cov = "nonrobust" if cov_type == "nonrobust" else "HC0"
    sm_res = sm.GLM(
        y, X_sm, family=_statsmodels_family("gamma")
    ).fit(maxiter=1000, tol=1e-10, cov_type=sm_cov)

    _forbid_irls(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model = GeneralizedLinearModel(solver="fista", **common).fit(X, y)

    _assert_pure_fista_provenance(model, expected_backend="numpy")
    params = (
        np.r_[model.intercept_, model.coef_] if fit_intercept else model.coef_
    )
    params_irls = (
        np.r_[ref_irls.intercept_, ref_irls.coef_]
        if fit_intercept
        else ref_irls.coef_
    )
    np.testing.assert_allclose(params, params_irls, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(params, np.asarray(sm_res.params), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(model._bse, ref_irls._bse, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(model._pvalues, ref_irls._pvalues, rtol=1e-5, atol=1e-6)
    if cov_type in ("nonrobust", "hc0"):
        np.testing.assert_allclose(
            model._bse, np.asarray(sm_res.bse), rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            model._pvalues, np.asarray(sm_res.pvalues), rtol=1e-5, atol=1e-6
        )
    else:
        n, k = X_sm.shape
        expected_hc1_bse = np.asarray(sm_res.bse) * np.sqrt(n / (n - k))
        np.testing.assert_allclose(model._bse, expected_hc1_bse, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("family", ["gamma", "poisson", "inverse_gaussian"])
def test_weighted_fista_inference_matches_unpenalized_irls_without_substitution(
    monkeypatch, family
):
    X, y = _glm_dataset(family, seed=20261034, n=300, p=3)
    weights = np.linspace(0.5, 1.9, X.shape[0], dtype=np.float64)
    common = dict(
        family=family,
        compute_inference=True,
        cov_type="nonrobust",
        max_iter=1500,
        tol=1e-9,
        device="cpu",
    )
    reference = GeneralizedLinearModel(solver="irls", C=0.0, **common).fit(
        X, y, sample_weight=weights
    )

    _forbid_irls(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        fista = GeneralizedLinearModel(solver="fista", C=1.0, **common).fit(
            X, y, sample_weight=weights
        )

    _assert_pure_fista_provenance(fista, expected_backend="numpy")
    assert fista._sample_weight_inf is not None
    np.testing.assert_allclose(fista.coef_, reference.coef_, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        fista.intercept_, reference.intercept_, rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(fista._bse, reference._bse, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        fista._pvalues, reference._pvalues, rtol=1e-5, atol=1e-6
    )


def test_fista_fit_only_and_inference_share_identical_parameters_and_ignore_c(
    monkeypatch,
):
    X, y = _glm_dataset("gamma", seed=20261032, n=240, p=3)
    unpenalized_irls = GeneralizedLinearModel(
        family="gamma",
        solver="irls",
        C=0.0,
        compute_inference=True,
        device="cpu",
        max_iter=1000,
        tol=1e-9,
    ).fit(X, y)

    _forbid_irls(monkeypatch)
    common = dict(
        family="gamma",
        solver="fista",
        C=1.0,
        max_iter=1000,
        tol=1e-9,
        device="cpu",
    )
    fit_only = GeneralizedLinearModel(compute_inference=False, **common).fit(X, y)
    inference = GeneralizedLinearModel(compute_inference=True, **common).fit(X, y)

    # Fit-only and inference paths run the exact same FISTA trajectory.
    np.testing.assert_array_equal(inference.coef_, fit_only.coef_)
    assert inference.intercept_ == fit_only.intercept_
    assert inference.n_iter_ == fit_only.n_iter_

    # Fit-only keeps inference attributes explicitly unset.
    assert fit_only._inference_result is None
    assert fit_only._bse is None
    assert fit_only._pvalues is None
    assert fit_only._conf_int is None

    # Explicit FISTA ignores C and converges to the unpenalized optimum.
    np.testing.assert_allclose(
        inference.coef_, unpenalized_irls.coef_, rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        inference._pvalues, unpenalized_irls._pvalues, rtol=1e-5, atol=1e-6
    )
    _assert_pure_fista_provenance(inference, expected_backend="numpy")


@pytest.mark.parametrize("alpha", [0.0, 0.15])
def test_direct_fista_smooth_objective_achieves_stationarity_at_high_lipschitz(
    alpha,
):
    # High response scale increases Lipschitz L so coef_diff < tol would fire
    # prematurely without checking proximal-gradient stationarity L * ||diff||_2.
    rng = np.random.default_rng(20261045)
    n, p = 200, 3
    X = rng.normal(size=(n, p)).astype(np.float64)
    X_aug = np.column_stack([X, np.ones(n, dtype=np.float64)])
    eta = 2.5 + X @ np.array([0.2, -0.15, 0.1], dtype=np.float64)
    y = rng.gamma(shape=5.0, scale=np.exp(eta) / 5.0).astype(np.float64)
    loss = GammaLoss()

    base_pen = L2Penalty(alpha=alpha)
    if alpha > 0.0:
        penalty = SelectivePenalty()
        penalty.configure(base_pen, p=p, backend="numpy")
    else:
        penalty = base_pen

    init = np.zeros(p + 1, dtype=np.float64)
    init[-1] = np.log(float(np.mean(y)))

    tol = 1e-9
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        coef, n_iter = fista_solver(
            loss,
            penalty,
            X_aug,
            y,
            max_iter=2000,
            tol=tol,
            init_coef=init,
        )

    assert 1 <= n_iter < 2000
    total_grad = loss.gradient(X_aug, y, coef)
    if alpha > 0.0:
        total_grad = total_grad + penalty.smooth_gradient(coef)
    assert float(np.linalg.norm(total_grad)) < 5e-8


def test_nonsmooth_l1_fista_preserves_kkt_convergence():
    rng = np.random.default_rng(20261046)
    n, p = 120, 4
    X = rng.normal(size=(n, p)).astype(np.float64)
    y = (X @ np.array([0.8, -0.5, 0.0, 0.0]) + rng.normal(scale=0.1, size=n)).astype(
        np.float64
    )
    loss = SquaredErrorLoss()
    alpha = 0.08
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        coef, n_iter = fista_solver(
            loss, L1Penalty(alpha=alpha), X, y, max_iter=2000, tol=1e-9
        )
    assert 1 <= n_iter < 2000
    grad = loss.gradient(X, y, coef)
    active = np.abs(coef) > 1e-8
    assert active.any()
    assert np.max(np.abs(grad[active] + alpha * np.sign(coef[active]))) < 1e-5
    if (~active).any():
        assert np.max(np.abs(grad[~active])) <= alpha + 1e-5


def test_gpu_quick_conv_check_returns_converged_iterate_not_stale_best(
    monkeypatch,
):
    """Cover GPU elif _do_conv_check convergence and smooth plateau replacement."""
    import statgpu.solvers._fista as fmod

    class _QuantizedPlateauGammaLoss(GammaLoss):
        """Round reported objective to 14 decimals (< _SLACK_TOLERANCE) so late iterates tie _obj_best_fista."""

        def value(self, X, y, coef, sample_weight=None):
            return np.round(super().value(X, y, coef, sample_weight=sample_weight), 14)

        def fused_value_and_gradient(self, X, y, coef, sample_weight=None):
            val, grad = super().fused_value_and_gradient(
                X, y, coef, sample_weight=sample_weight
            )
            return np.round(val, 14), grad

    class _RecordingL2Penalty(L2Penalty):
        def __init__(self):
            super().__init__(alpha=0.0)
            self.proposals = []

        def proximal(self, w, step, backend="numpy"):
            out = super().proximal(w, step, backend=backend)
            self.proposals.append(np.asarray(out).copy())
            return out

    X, y = _glm_dataset("gamma", seed=20261040, n=180, p=3)
    X_aug = np.column_stack([X, np.ones(len(X), dtype=np.float64)])
    loss = _QuantizedPlateauGammaLoss()
    penalty = _RecordingL2Penalty()
    init = np.zeros(X_aug.shape[1], dtype=np.float64)
    init[-1] = np.log(float(np.mean(y)))

    # Exercise the GPU control-flow branch cleanly on NumPy arrays so CPU-only
    # CI directly exercises the elif _do_conv_check smooth-stopping block.
    monkeypatch.setattr(fmod, "_resolve_backend", lambda *args: "cupy")
    monkeypatch.setattr(fmod, "_get_xp", lambda backend: np)
    monkeypatch.setattr(
        fmod,
        "_as_backend_vector",
        lambda values, backend, ref: np.asarray(values, dtype=ref.dtype),
    )
    monkeypatch.setattr(
        fmod,
        "_zeros",
        lambda n, backend, ref_tensor=None: np.zeros(n, dtype=ref_tensor.dtype),
    )
    monkeypatch.setattr(
        fmod,
        "_sync_scalars",
        lambda *values, backend: tuple(float(v) for v in values),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        coef, n_iter = fmod.fista_solver(
            loss,
            penalty,
            X_aug,
            y,
            max_iter=1500,
            tol=1e-9,
            init_coef=init,
        )

    assert 1 <= n_iter < 1500
    last_iter = n_iter - 1
    # Verify convergence actually exited via elif _do_conv_check (not _do_full_check).
    assert last_iter >= 20
    assert last_iter % 3 != 0
    assert last_iter % 5 == 0
    # Verify the returned iterate is the accepted converged iterate rather than
    # the stale _coef_best_fista captured at the preceding _do_full_check.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        prior_best_coef, _ = fmod.fista_solver(
            loss,
            L2Penalty(alpha=0.0),
            X_aug,
            y,
            max_iter=last_iter,
            tol=1e-9,
            init_coef=init,
        )
    np.testing.assert_array_equal(coef, penalty.proposals[-1])
    assert not np.array_equal(coef, prior_best_coef)
    assert float(np.linalg.norm(GammaLoss().gradient(X_aug, y, coef))) < 5e-8


@pytest.mark.parametrize(
    "family",
    ["gamma", "inverse_gaussian", "tweedie", "negative_binomial"],
)
@pytest.mark.parametrize("backend_kind", ["numpy", "torch_cpu", "cupy_cuda", "torch_cuda"])
def test_benchmark_scale_fista_inference_matches_statsmodels_across_backends(
    request, monkeypatch, family, backend_kind
):
    """Exact n=1000, p=10, seed=17 orthogonal fixture from PR #267 across backends."""
    sm = pytest.importorskip("statsmodels.api")

    if backend_kind == "cupy_cuda":
        request.getfixturevalue("cupy_available")
        device = "cuda"
        expected_backend = "cupy"
    elif backend_kind == "torch_cuda":
        request.getfixturevalue("torch_cuda_available")
        device = "torch"
        expected_backend = "torch"
    elif backend_kind == "torch_cpu":
        pytest.importorskip("torch")
        device = None
        expected_backend = "torch"
    else:
        device = "cpu"
        expected_backend = "numpy"

    rng = np.random.default_rng(17)
    n, p = 1000, 10
    raw = rng.normal(size=(n, p))
    raw -= raw.mean(axis=0)
    X = (np.linalg.qr(raw)[0] * np.sqrt(n)).astype(np.float64)
    eta = 0.2 + X @ np.linspace(-0.2, 0.25, p)
    mu = np.exp(eta)
    if family == "negative_binomial":
        y = rng.poisson(mu).astype(np.float64)
    else:
        y = (mu * rng.gamma(4.0, 0.25, size=n)).astype(np.float64)

    sm_res = sm.GLM(
        y, sm.add_constant(X), family=_statsmodels_family(family)
    ).fit(maxiter=1000, tol=1e-10)

    if backend_kind == "torch_cpu":
        import torch

        X_aug = torch.as_tensor(
            np.column_stack([X, np.ones(n, dtype=np.float64)]),
            dtype=torch.float64,
        )
        y_t = torch.as_tensor(y, dtype=torch.float64)
        loss = GeneralizedLinearModel(family=family)._resolve_loss_for_inference()
        init = np.zeros(p + 1, dtype=np.float64)
        init[-1] = np.log(max(float(np.mean(y)), 1e-3))
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            coef_t, n_iter = fista_solver(
                loss,
                L2Penalty(alpha=0.0),
                X_aug,
                y_t,
                max_iter=1000,
                tol=1e-9,
                init_coef=torch.as_tensor(init, dtype=torch.float64),
            )
        assert coef_t.device.type == "cpu"
        assert 1 <= n_iter < 1000
        coef_np = _to_numpy(coef_t)
        params = np.r_[coef_np[-1], coef_np[:-1]]
        np.testing.assert_allclose(
            params, np.asarray(sm_res.params), rtol=1e-5, atol=1e-6
        )
        return

    _forbid_irls(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model = GeneralizedLinearModel(
            family=family,
            solver="fista",
            C=1e12,
            compute_inference=True,
            cov_type="nonrobust",
            max_iter=1000,
            tol=1e-9,
            device=device,
        ).fit(X, y)

    _assert_pure_fista_provenance(model, expected_backend=expected_backend)
    assert 1 <= model.n_iter_ < 1000
    params = np.r_[model.intercept_, model.coef_]
    np.testing.assert_allclose(
        params, np.asarray(sm_res.params), rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        model._bse, np.asarray(sm_res.bse), rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        model._pvalues, np.asarray(sm_res.pvalues), rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        model._conf_int, np.asarray(sm_res.conf_int()), rtol=1e-5, atol=1e-6
    )


def test_penalized_glm_l2_fista_converges_cleanly_on_smooth_objective():
    X, y = _glm_dataset("gamma", seed=20261048, n=200, p=3)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        fista_model = PenalizedGeneralizedLinearModel(
            loss="gamma",
            penalty="l2",
            alpha=0.08,
            solver="fista",
            device="cpu",
            max_iter=1500,
            tol=1e-9,
        ).fit(X, y)
        lbfgs_model = PenalizedGeneralizedLinearModel(
            loss="gamma",
            penalty="l2",
            alpha=0.08,
            solver="lbfgs",
            device="cpu",
            max_iter=1500,
            tol=1e-9,
        ).fit(X, y)

    assert fista_model._selected_solver == "fista"
    np.testing.assert_allclose(
        fista_model.coef_, lbfgs_model.coef_, rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        fista_model.intercept_, lbfgs_model.intercept_, rtol=1e-5, atol=1e-6
    )
