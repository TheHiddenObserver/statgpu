"""PenalizedLinearRegression — thin wrapper over PenalizedGeneralizedLinearModel."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Union

import numpy as np
from scipy import stats

from statgpu._config import Device
from statgpu.linear_model.penalized._base import PenalizedGeneralizedLinearModel

if TYPE_CHECKING:
    from statgpu.penalties._base import Penalty


class PenalizedLinearRegression(PenalizedGeneralizedLinearModel):
    """PenalizedLinearRegression with fixed squared_error loss.

    Parameters
    ----------
    penalty : str or Penalty, default='l1'
        none, l1, l2, elasticnet, scad, mcp, adaptive_l1, supported group penalties, or a Penalty object.
    alpha : float, default=1.0
        Penalty strength on the average-loss scale. A supplied Penalty object owns its own configuration.
    l1_ratio : float, default=0.5
        L1 fraction for elasticnet.
    penalty_kwargs : dict or None, default=None
        Additional penalty constructor settings, e.g. groups or shape controls.
    fit_intercept : bool, default=True
        Unpenalized intercept; formula syntax takes precedence.
    max_iter : int, default=1000
        Per-solve iteration budget.
    tol : float, default=0.0001
        Numerical tolerance.
    device : str or Device, default='auto'
        cpu, cuda, torch, auto; see the backend guide.
    n_jobs : int or None, default=None
        Shared CPU-worker setting where used.
    cpu_solver : str, deprecated
        Historical compatibility parameter, default='fista'. It no longer selects the direct-fit algorithm;
        use solver instead. Explicit non-None user-supplied values emit FutureWarning,
        including the historical default; omitted defaults and internal clone
        replay do not. See the solver migration guide.
    solver : str, default='auto'
        Choices include 'auto', 'fista', 'fista_bb', 'admm', 'irls', 'newton',
        'lbfgs', and 'exact'. Support depends on the loss and penalty;
        unsupported explicit combinations raise an error.
    lipschitz_L : float or None, default=None
        Optional Lipschitz bound for compatible proximal paths.
    gpu_memory_cleanup : bool, default=False
        Best-effort GPU memory-pool cleanup.
    compute_inference : bool, default=False
        Run supported post-fit inference only when True.
    inference_method : str, default='auto'
        Resolve a supported method from loss/penalty; consult the inference matrix.
    cov_type : str, default='nonrobust'
        Method-specific covariance; debiased sparse-Gaussian inference supports
        nonrobust only, and non-Gaussian smooth inference supports nonrobust/hc0/hc1.
    hac_maxlags : int or None, default=None
        HAC lag control only on paths supporting HAC; rejected when non-None
        for debiased inference.
    stopping : str, default='coef_delta'
        Convergence criterion; direct sparse Gaussian FISTA and coordinate
        descent honor 'coef_delta' and 'kkt' (raising ValueError for
        incompatible solvers such as ADMM with stopping='kkt').
    lla : bool, default=True
        Enable local linear approximation for supported nonconvex penalties.
    max_lla_iters : int, default=50
        Maximum outer LLA iterations.
    lla_tol : float, default=1e-06
        Outer LLA convergence tolerance.
    loss_kwargs : dict or None, default=None
        Use None or an empty dictionary for this fixed loss. It exposes no
        extra loss-constructor options; other GLM families' link/dispersion/
        power arguments do not apply.
    nodewise_alpha : float or None, default=None
        Keyword-only tuning for supported debiased precision estimation; not the fit penalty.

    Methods
    -------
    fit(X=None, y=None, sample_weight=None, formula=None, data=None)
        Return self; numeric X has shape (n, p), scalar-response y has shape (n,).
    predict(X, return_cpu=True)
        Return (m,) predictions; default NumPy, native fitted backend when False.
        Squared-error predictions are linear response means.
    score(X, y, sample_weight=None)
        Response-scale R-squared, not deviance pseudo-R-squared.
        Pass one-dimensional y and validate finite,
        nonnegative weights with positive sum; shared score checks are incomplete.
    get_params(deep=True), set_params(**params)
        Shared estimator configuration methods.
    adjust_pvalues, combine_pvalues, bootstrap_statistic, permutation_test
        Shared statistical helpers, not automatic GLM resampling/refitting.

    summary()
        Print the coefficient/inference table and return None after successful
        enabled inference. Prediction alone does not make this report available.

    Notes
    -----
    This typed class fixes loss="squared_error"; loss is not a constructor argument.
    Alpha multiplies the slope penalty on the average-loss scale, with an
    unpenalized intercept. Formula input and analytic weights follow the shared
    fit interface. Read supported inference through _inference_result (params,
    bse, statistic, pvalues, conf_int, method, distribution and metadata).
    Prediction coef_ is a NumPy (p,) array and intercept_ is scalar. Inference
    vectors are (k,) and intervals (k, 2), with an intercept first when present;
    reporting parameters may differ from penalized prediction coefficients.
    get_params/set_params expose only this typed constructor's accepted controls.

    Default penalty is L1; keyword-only nodewise_alpha controls supported debiased
    inference. The inherited rsquared, rsquared_adj, fvalue, f_pvalue, llf, aic and
    bic diagnostics may be unavailable without inference. Weighted debiased R²
    currently re-centers a working response; use score on original observations
    with validated weights. Information criteria/F diagnostics do not generally
    use penalty-effective degrees of freedom or correct tuning/selection.
    There is no predict_proba. See the linear-model API reference for diagnostics.

    """

    def __init__(
        self,
        penalty: Union[str, "Penalty"] = "l1",
        alpha: float = 1.0,
        l1_ratio: float = 0.5,
        penalty_kwargs: Optional[dict] = None,
        fit_intercept: bool = True,
        max_iter: int = 1000,
        tol: float = 1e-4,
        device: Union[str, Device] = Device.AUTO,
        n_jobs: Optional[int] = None,
        cpu_solver: str = "fista",
        solver: str = "auto",
        lipschitz_L: Optional[float] = None,
        gpu_memory_cleanup: bool = False,
        compute_inference: bool = False,
        inference_method: str = "debiased",
        cov_type: str = "nonrobust",
        hac_maxlags: Optional[int] = None,
        stopping: str = "coef_delta",
        lla: bool = True,
        max_lla_iters: int = 50,
        lla_tol: float = 1e-6,
        loss_kwargs: Optional[dict] = None,
    ):
        super().__init__(
            loss="squared_error",
            penalty=penalty,
            alpha=alpha,
            l1_ratio=l1_ratio,
            penalty_kwargs=penalty_kwargs,
            fit_intercept=fit_intercept,
            max_iter=max_iter,
            tol=tol,
            device=device,
            n_jobs=n_jobs,
            gpu_memory_cleanup=gpu_memory_cleanup,
            compute_inference=compute_inference,
            cov_type=cov_type,
            hac_maxlags=hac_maxlags,
            solver=solver,
            cpu_solver=cpu_solver,
            lipschitz_L=lipschitz_L,
            stopping=stopping,
            lla=lla,
            max_lla_iters=max_lla_iters,
            lla_tol=lla_tol,
            loss_kwargs=loss_kwargs,
            inference_method=inference_method,
        )

    @staticmethod
    def _weighted_sparse_gpu_working_data(
        X,
        y,
        sample_weight,
        *,
        fit_intercept,
        xp,
        n_eff,
    ):
        """Map analytic-weight Gaussian data to an equivalent unweighted problem.

        The CPU sparse Gaussian path minimizes the weighted squared loss divided
        by ``sum(sample_weight)`` after weighted centering.  The shared GPU FISTA
        kernel is unweighted and divides by ``n_samples``.  Scaling the
        weighted-centered rows by ``sqrt(n_samples / sum(weight))`` makes those
        two objectives identical while preserving the existing fused GPU solver.
        """
        n_samples = int(X.shape[0])
        if fit_intercept:
            X_mean = xp.sum(X * sample_weight[:, None], axis=0) / n_eff
            y_mean = xp.sum(y * sample_weight) / n_eff
            X_centered = X - X_mean
            y_centered = y - y_mean
        else:
            X_mean = None
            y_mean = None
            X_centered = X
            y_centered = y

        row_scale = xp.sqrt(
            sample_weight * (float(n_samples) / float(n_eff))
        )
        return (
            X_centered * row_scale[:, None],
            y_centered * row_scale,
            X_mean,
            y_mean,
        )

    def _fit_diagnostic_state(self):
        """Return response/residual state and optional L2 analytic weights."""
        if self._y is None or self._resid is None:
            return None
        y = np.asarray(self._y, dtype=float)

        # Raw residual/weight snapshots are installed by the Gaussian-L2
        # transaction. Do not reuse them after the same estimator is reconfigured
        # and successfully fitted with another penalty.
        penalty_name = str(getattr(self._penalty, "name", self.penalty)).lower()
        use_l2_diagnostics = penalty_name == "l2"
        raw_resid = (
            getattr(self, "_raw_resid", None) if use_l2_diagnostics else None
        )
        resid = np.asarray(
            self._resid if raw_resid is None else raw_resid,
            dtype=float,
        )
        weights = (
            getattr(self, "_sample_weight_fit", None)
            if use_l2_diagnostics
            else None
        )
        if weights is not None:
            weights = np.asarray(weights, dtype=float).reshape(-1)
            if weights.shape[0] != y.shape[0]:
                raise RuntimeError(
                    "Stored sample weights no longer match the fitted response state."
                )
        return y, resid, weights

    @property
    def rsquared(self):
        state = self._fit_diagnostic_state()
        if state is None:
            return None
        y, resid, weights = state
        if weights is None:
            y_mean = np.mean(y)
            ss_tot = np.sum((y - y_mean) ** 2)
            ss_res = np.sum(resid ** 2)
        else:
            y_mean = np.average(y, weights=weights)
            ss_tot = np.sum(weights * (y - y_mean) ** 2)
            ss_res = np.sum(weights * resid ** 2)
        return 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    @property
    def rsquared_adj(self):
        if self._nobs is None or self._resid is None:
            return None
        if self._df_resid is None or self._df_resid <= 0:
            return np.nan
        r2 = self.rsquared
        if r2 is None:
            return None
        return 1 - (1 - r2) * (self._nobs - 1) / self._df_resid

    @property
    def fvalue(self):
        state = self._fit_diagnostic_state()
        if state is None:
            return None
        k = len(self.coef_) if self.coef_ is not None else 0
        if k <= 0 or self._df_resid is None or self._df_resid <= 0:
            return np.nan
        y, resid, weights = state
        if weights is None:
            ss_tot = float(np.sum((y - np.mean(y)) ** 2))
            ss_res = float(np.sum(resid ** 2))
        else:
            y_mean = np.average(y, weights=weights)
            ss_tot = float(np.sum(weights * (y - y_mean) ** 2))
            ss_res = float(np.sum(weights * resid ** 2))
        if not np.isfinite(ss_tot) or not np.isfinite(ss_res) or ss_tot <= 0:
            return np.nan
        ss_reg = max(0.0, ss_tot - ss_res)
        tol = np.finfo(float).eps * max(1.0, ss_tot)
        if ss_res <= tol:
            return np.inf if ss_reg > tol else np.nan
        return (ss_reg / k) / (ss_res / self._df_resid)

    @property
    def f_pvalue(self):
        fv = self.fvalue
        if fv is None:
            return None
        if np.isnan(fv):
            return np.nan
        if np.isposinf(fv):
            return 0.0
        k = len(self.coef_) if self.coef_ is not None else 0
        return float(stats.f.sf(fv, k, self._df_resid))

    @property
    def llf(self):
        if self._nobs is None or self._resid is None:
            return None
        n = int(self._nobs)
        if n <= 0:
            return np.nan
        sigma2_mle = float(np.sum(np.asarray(self._resid, dtype=float) ** 2) / n)
        if not np.isfinite(sigma2_mle) or sigma2_mle < 0:
            return np.nan
        if sigma2_mle == 0:
            return np.inf
        return -n / 2 * (np.log(2 * np.pi * sigma2_mle) + 1.0)

    @property
    def aic(self):
        if self._nobs is None or self._scale is None:
            return None
        if np.any(np.isnan(np.asarray(self._scale, dtype=float))):
            return None
        _llf = self.llf
        if _llf is None:
            return None
        return -2 * _llf + 2 * len(self._params)

    @property
    def bic(self):
        if self._nobs is None or self._scale is None:
            return None
        if np.any(np.isnan(np.asarray(self._scale, dtype=float))):
            return None
        _llf = self.llf
        if _llf is None:
            return None
        n = self._nobs
        k = len(self._params)
        return -2 * _llf + k * np.log(n)

    def summary(self):
        if self.coef_ is None:
            raise RuntimeError("Model has not been fitted yet.")
        if not self._compute_inference_enabled:
            raise RuntimeError(
                "compute_inference=False: summary/inference statistics are not available. "
                "Re-fit with compute_inference=True to use summary()."
            )
        if self._bse is None:
            raise RuntimeError("Inference statistics are not available.")

        if self._feature_names is not None:
            feature_names = list(self._feature_names)
            if self._effective_intercept:
                feature_names.insert(0, "(Intercept)")
        elif self._effective_intercept:
            feature_names = ["(Intercept)"] + [f"x{i+1}" for i in range(len(self.coef_))]
        else:
            feature_names = [f"x{i+1}" for i in range(len(self.coef_))]

        penalty_name = str(getattr(self._penalty, "name", self.penalty)).lower()
        resolved_result = getattr(self, "_inference_result", None)
        inference_method = str(
            getattr(resolved_result, "method", None)
            or getattr(self, "_inference_method", getattr(self, "inference_method", "debiased"))
        ).lower()
        is_debiased = penalty_name in ("l1", "elasticnet", "en") and "debiased" in inference_method
        is_post_selection_ols = (
            penalty_name in ("l1", "elasticnet", "en")
            and inference_method == "post_selection_ols"
        )

        if is_debiased:
            title = "Debiased Lasso Results"
            stat_label = "z"
            pval_label = "P>|z|"
        elif is_post_selection_ols:
            title = "Post-selection OLS Diagnostic"
            stat_label = str(
                getattr(getattr(self, "_inference_result", None), "statistic_name", "t")
            )
            pval_label = f"P>|{stat_label}|"
        elif penalty_name == "l2":
            title = "Ridge Regression Results"
            stat_label = "t"
            pval_label = "P>|t|"
        else:
            title = "Penalized Linear Regression Results"
            stat_label = "t"
            pval_label = "P>|t|"

        print("=" * 80)
        print(f"{title:^80}")
        print("=" * 80)
        def _fmt(val, spec):
            if val is None:
                return f"{'N/A':>15}"
            return format(val, spec)

        print(f"Alpha:                      {float(self.alpha):>15.4f}")
        resolved_cov = getattr(resolved_result, "cov_type", None) or getattr(
            self, "_cov_type", getattr(self, "cov_type", "nonrobust")
        )
        print(f"Covariance Type:            {str(resolved_cov):>15}")
        print(f"No. Observations:           {self._nobs:>15}")
        if is_post_selection_ols:
            refit_df = getattr(self, "_post_selection_df_resid", None)
            if refit_df is None:
                result_metadata = dict(
                    getattr(getattr(self, "_inference_result", None), "metadata", {})
                    or {}
                )
                refit_df = result_metadata.get("refit_df_resid")
            if refit_df is not None:
                refit_df = int(refit_df)
            print(
                f"Penalized-fit Residual DoF:  {_fmt(self._df_resid, '>15')}"
            )
            print(
                f"Post-selection Refit DoF:    {_fmt(refit_df, '>15')}"
            )
            print("Penalized-fit diagnostics:")
        else:
            print(f"Degrees of Freedom:         {self._df_resid:>15}")
        print(f"R-squared:                  {_fmt(self.rsquared, '>15.4f')}")
        print(f"Adj. R-squared:             {_fmt(self.rsquared_adj, '>15.4f')}")
        print(f"F-statistic:                {_fmt(self.fvalue, '>15.4f')}")
        print(f"Prob (F-statistic):         {_fmt(self.f_pvalue, '>15.4e')}")
        print(f"Log-Likelihood:             {_fmt(self.llf, '>15.4f')}")
        print(f"AIC:                        {_fmt(self.aic, '>15.4f')}")
        print(f"BIC:                        {_fmt(self.bic, '>15.4f')}")
        print("-" * 80)
        print(f"{'':<15} {'coef':>12} {'std err':>12} {stat_label:>10} {pval_label:>10} {'[0.025':>12} {'0.975]':>12}")
        print("-" * 80)

        zvals = self._zvalues if getattr(self, '_tvalues', None) is None else self._tvalues
        for i, name in enumerate(feature_names):
            print(f"{name:<15} {self._params[i]:>12.4f} {self._bse[i]:>12.4f} "
                  f"{zvals[i]:>10.3f} {self._pvalues[i]:>10.4f} "
                  f"{self._conf_int[i, 0]:>12.4f} {self._conf_int[i, 1]:>12.4f}")

        if getattr(self, '_simultaneous_enabled', False) and self._conf_int_simultaneous is not None:
            alpha_sim = float(getattr(self, 'simultaneous_alpha',
                                      getattr(self, '_simultaneous_alpha', 0.05)))
            B = int(getattr(self, 'simultaneous_n_bootstrap',
                            getattr(self, '_simultaneous_n_bootstrap', 1000)))
            crit = getattr(self, '_simultaneous_critical_value', None)
            print("-" * 80)
            print("Simultaneous inference (max-|Z| bootstrap)")
            print(f"  alpha:          {alpha_sim:.6f}")
            print(f"  n_bootstrap:    {B}")
            if crit is not None:
                print(f"  critical value (max|Z|): {crit:.4f}")
            print("-" * 80)
            for i, name in enumerate(feature_names):
                lo = self._conf_int_simultaneous[i, 0]
                hi = self._conf_int_simultaneous[i, 1]
                print(f"{name:<15} {'':>12} {'':>12} {'':>10} {'':>10} {lo:>12.4f} {hi:>12.4f}")

        print("=" * 80)