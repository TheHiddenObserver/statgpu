# Penalized GLM Inference

> Language: English  
> Last updated: 2026-12-29<br>
> This page: statistical targets and supported coefficient-inference behavior  
> Switch: [Chinese](../../cn/guides/penalized-glm-inference.md)

## What this interface means

`PenalizedGeneralizedLinearModel` and typed penalized GLM wrappers expose coefficient inference through `compute_inference`, `inference_method`, and `cov_type`.

Check the supported loss and penalty combinations below before choosing an inference method.

## Support overview

| Loss / penalty | Supported inference | `auto` behavior |
|---|---|---|
| squared error + L2/no penalty | Gaussian classical/robust covariance | classical or Gaussian robust covariance according to `cov_type` |
| squared error + L1/ElasticNet | de-biased inference; `post_selection_ols` when explicitly selected | `debiased` |
| smooth non-Gaussian GLM + L2/no penalty | fixed-penalty M-estimation | `m_estimation` |
| squared error + L1/ElasticNet/SCAD/MCP | residual bootstrap when explicitly requested; not available for L2 | not selected automatically |
| squared error + SCAD/MCP | unpenalized active-set oracle refit on CPU when explicitly requested | not selected automatically |
| non-Gaussian SCAD/MCP | unpenalized active-set oracle refit on CPU, preserving the fitted family settings | not selected automatically |
| non-Gaussian L1/ElasticNet | coefficient inference not implemented | unsupported request raises |
| group penalties | estimation only | inference request raises |
| `PenalizedCoxPHModel` / Cox branch of `PenalizedGLM_CV` | estimation only | inference request raises |

For combinations that support automatic method selection, start with:

```python
inference_method="auto"
```

For sparse Gaussian methods such as `debiased` and `post_selection_ols`, see [Inference Modes](inference-modes.md) for interpretation and method choice.

## Fixed-penalty M-estimation

Hold the penalty strength `alpha` fixed and ask how much the penalized coefficient estimate would vary across repeated samples under the same modeling conditions. With `alpha>0`, the penalty also changes the target being estimated: these intervals cannot simply be read as intervals for the unpenalized population parameter. HC0/HC1 change the covariance estimate; they do not remove shrinkage bias or include the uncertainty from choosing `alpha`.

For a supported smooth non-Gaussian L2/no-penalty fit, statgpu treats the fitted coefficient as the solution of an estimating equation at the chosen penalty strength.

For positive L2 penalty the target is reported as:

```text
inference_target_ = "penalized_estimating_equation"
penalty_conditioning_ = "fixed_penalty"
```

For an unpenalized fit (`alpha=0` or the corresponding no-penalty configuration), the target is the ordinary unpenalized population coefficient.

With score contribution $\psi_i$, average observed loss Hessian $H$, L2 curvature $P''$, and average score outer product $J$, the HC0 covariance is

$$
\widehat{\mathrm{Var}}(\hat\beta)
=
(H+P'')^{-1}J(H+P'')^{-1}/n.
$$

The unreleased source uses the observed loss Hessian for inverse-Gaussian and negative-binomial HC0/HC1 bread, rather than their expected Fisher scoring curvature. Optimizer Hessians and `nonrobust` covariance remain unchanged. Analytic weights enter the bread linearly and the score-outer-product meat quadratically; the intercept has no penalty curvature. This also applies to supported selected-final-refit CV inference, conditional on the selected tuning. Published 0.3.0 uses Fisher bread on these ordinary/smooth M-estimation routes and can return different robust standard errors; its separate oracle route already uses observed bread. The derivative interpretation applies inside the unclipped mean range; clipping is not made differentiable by this repair.

For HC1, multiply this covariance by $n/(n-k)$ when $n>k$, where $n$ is the observation count and $k$ counts fitted parameters, including the intercept when present. This is a finite-sample multiplier, not a correction for penalty selection. The current implementation omits that multiplier when $n\le k$; do not interpret such a result as a valid HC1 degrees-of-freedom correction. With analytic weights, this multiplier still uses the row count rather than the sum of weights.

`cov_type="nonrobust"` uses model-based penalized-information covariance.

The supported covariance choices for this non-Gaussian fixed-penalty path are:

- `nonrobust`;
- `hc0`;
- `hc1`.

HC2, HC3, and HAC are not available for this path and raise when requested.

## Analytic weights

Where the selected smooth GLM solver supports analytic `sample_weight`, the fit uses the same normalized weighted objective throughout optimization:

$$
L_w(\beta)
=
\frac{\sum_i w_i\,\ell_i(\beta)}{\sum_i w_i}.
$$

The corresponding M-estimation calculation uses the same relative-weight interpretation. For covariance calculations the weights can be represented on an equivalent mean-one scale,

$$
\widetilde w_i
=
\frac{n w_i}{\sum_j w_j},
\qquad
\sum_i \widetilde w_i=n.
$$

Therefore multiplying every positive analytic weight by the same constant leaves the statistical objective and inferential target unchanged, up to numerical solver tolerance.

These are **analytic/relative-importance weights**, not frequency weights. Multiplying all weights by a common factor does not claim that the sample size has increased through replication.

Losses that do not define the requested weighted fit reject genuine non-uniform weights rather than silently dropping them.

## Solver selection and weights

An explicit supported solver request remains authoritative. For smooth non-Gaussian L2/no-penalty rows, Newton and L-BFGS use the weighted objective above where analytic weights are supported.

With `solver="auto"`, statgpu follows the model's normal solver dispatch. The public request remains `auto`; inference describes the model that actually completed the supported fit rather than selecting an unrelated solver solely for inference.

Solver compatibility itself is documented in the [Solver × Penalty Matrix](solver-penalty-matrix.md).

## Backend and device behavior

Supported non-Gaussian M-estimation follows the backend/device used by the successful fit for its numerical covariance/statistic/p-value/CI work.

An explicit `device="cuda"` or `device="torch"` request is not silently replaced by NumPy inference. Small reporting arrays may be converted to NumPy after numerical inference is complete; that reporting boundary does not change where the numerical procedure ran.

Some inference methods have narrower backend support than the parent estimator. SCAD/MCP oracle inference requires a CPU parent fit and explicitly uses `device="cpu"` for the active-set refit, even on a GPU-equipped system. Its inference calculations use NumPy float64. An executed GPU fit is rejected rather than silently moved to CPU; select `device="cpu"` when requesting oracle inference.

## Residual bootstrap scope

`inference_method="bootstrap"` is a Gaussian penalized-model residual bootstrap, not a universal GLM bootstrap.

For each draw, statgpu:

1. computes fitted values and residuals from the fitted Gaussian model;
2. resamples residuals with replacement;
3. forms a bootstrap response;
4. refits the same penalized model with the same tuning configuration; and
5. summarizes the bootstrap coefficient distribution.

Set `bootstrap_random_state` for reproducible resamples. `n_bootstrap` controls the number of refits and must be at least 2.

The supported residual-bootstrap path requires:

- `sample_weight=None`;
- `cov_type="nonrobust"`.

Weighted residual bootstrap, robust/HC or HAC/block bootstrap, non-Gaussian bootstrap, and Cox bootstrap are not supplied by this interface.

The resulting intervals describe a fixed-design, fixed-tuning residual-bootstrap procedure. They are not general selective-inference intervals and do not automatically account for tuning or variable-selection uncertainty.

The reported intervals are the 2.5th and 97.5th percentiles of the refitted
coefficients, and `bse` is their sample standard deviation (`ddof=1`). The
reported `pvalues` are twice the smaller fraction of bootstrap coefficients
at or below zero and at or above zero, capped at one. They can be exactly
zero and use no plus-one correction. The displayed `z` is the original fitted
coefficient divided by its bootstrap SE; the p-values are not normal-tail
probabilities computed from that statistic. These sign proportions are not
a null-imposed resampling test and have no general finite-sample calibration
for a biased penalized estimator. More draws reduce simulation error but do
not remove shrinkage bias or establish valid hypothesis tests.

## SCAD/MCP oracle inference

`inference_method="oracle"` is explicit because it conditions on the active set selected by the penalized fit. `auto` does not silently choose that interpretation.

The procedure refits the selected active set without regularization. The
reported active coefficients and intercept come from that refit; prediction
continues to use the original penalized coefficients. Inactive coefficients
retain their penalized point estimates and have unavailable (`NaN`)
uncertainty. If no slope is selected and the model includes an intercept,
oracle inference refits an intercept-only model and reports its uncertainty
only when a finite unpenalized solution exists.
With neither selected slopes nor an intercept, there is no coefficient to
refit. Inverse-link Gamma rejects that empty model because its zero linear
predictor cannot define a finite mean.

For `cov_type="nonrobust"`, Gaussian, Gamma, inverse-Gaussian, and Tweedie
oracle refits must estimate an unknown dispersion. The number of observations
with positive sample weight must therefore exceed the number of selected
slopes plus the effective intercept, if present. Without weights, every
observation counts; weight magnitudes or zero-weight padding do not add
observations. Otherwise the request raises `ValueError` rather than reporting
zero standard errors or point-width intervals. Use `compute_inference=False`
when only the penalized point fit is needed. This requirement does not apply
to fixed-dispersion Poisson/negative-binomial `nonrobust` covariance or to HC0;
the separately documented HC1 behavior is unchanged. Having enough observations
alone does not guarantee an identifiable or converged refit. This is an
admission check, not a change to the dispersion denominator: after admission,
the existing Pearson convention divides the weighted sum of squared Pearson
residuals by `n - k`, where `n` counts rows in the refit data, including
zero-weight rows, and `k` counts refitted coefficients.
Zero-weight padding can therefore still affect this denominator. Gamma, inverse-Gaussian, and Tweedie Pearson dispersion uses the actual family
variance, without an absolute variance floor, so representable small response
scales do not artificially shrink the reported uncertainty (in the unreleased
source; published `0.3.0` still applies the `1e-10` variance floor to
inverse-Gaussian Pearson dispersion). Required
nonrepresentable numerical quantities still raise rather than producing an
interval.

These normal-reference intervals condition on the selected support. They do
not adjust for choosing variables or tuning parameters on the same data.

<a id="current-non-gaussian-oracle-limitation"></a>

### Unpenalized refits and family settings

The interface accepts `squared_error`, `logistic`, `poisson`, `gamma`,
`inverse_gaussian`, `negative_binomial`, and `tweedie` with SCAD/MCP.
Non-Gaussian refits use exactly `C=0`, preserve the fitted family, Gamma link,
negative-binomial dispersion `alpha`, and Tweedie `power`, and retain the
parent's `max_iter`, intercept convention, and supported analytic weights.
The initial attempt uses the parent's `tol`; the bounded negative-binomial
precision retry below can use a stricter child tolerance. The refit explicitly
selects `solver="irls"` for logistic and Poisson
regression and `solver="newton"` for the other non-Gaussian families, with
`device="cpu"`.
Oracle HC0/HC1 covariance rescales weights before forming squared score
products, avoiding underflow or overflow from their common magnitude while
retaining material score contributions from positive-weight observations.
For a fixed selected support and refit, this preserves common-scale covariance
invariance up to numerical tolerance when the required weighted products and
score calculations remain representable with sufficient precision. Subnormal
values have intrinsically reduced relative precision. Refit weights and nonrobust conventions
are unchanged; fixed-dispersion nonrobust standard errors need not be
scale-invariant.

If finite robust scores, curvature, or a finite covariance for the refitted
parameters cannot be computed, oracle inference raises `RuntimeError`. It also
raises when neither a stable common weight scale nor bounded raw evaluation
can be certified at the working precision, even if a finite exact covariance
may exist. If conservative scaling bounds conflict, unchanged weights can
still be accepted when actual aggregate products are finite, required nonzero
squared-score averages remain in the normal floating-point range, and any
omitted tiny terms are bounded below ordinary aggregate roundoff. This does not
guarantee preservation of every individual nonzero product or resolve
arbitrary covariance conditioning. Review
the response and design scales, or use `compute_inference=False` for point estimation.
An entirely zero active HC0/HC1 covariance also raises `RuntimeError` when
nonzero score factors on effective positive-weight rows establish that the
score matrix is nonzero. This catches a wholly vanished covariance, not every
partially underflowed entry. Genuine zero scores, individual zero variances,
and inactive `NaN` uncertainty remain allowed; zero-weight or zero-design
rows do not trigger this robust-covariance check.

For `nonrobust` oracle inference, a zero estimated dispersion raises
`RuntimeError` if any positive-weight row has an evaluated response different
from its fitted mean, including rows with zero design. Fits whose evaluated
residuals are zero on every positive-weight row may retain zero estimated dispersion. When
dispersion is positive, every active model-based variance must be positive;
zero off-diagonal covariance entries remain valid. Logistic, Poisson, and
negative-binomial refits retain fixed dispersion equal to one. These checks
do not guarantee accurate covariance at every scale or conditioning level.

A refit that reports non-convergence raises `RuntimeError` rather than
publishing an oracle coefficient table. Non-Gaussian oracle refits also check
that the reported coefficients, fitted means, scores and covariance describe
the same unpenalized model on every positive-weight observation. The current
numerical losses clip some predictors, means or curvature factors. Refits
that activate those transformations cannot supply oracle uncertainty and
raise `RuntimeError` before a coefficient table is returned.

The current admissible ranges are closed intervals; exact endpoints remain
eligible, subject to the other convergence and covariance checks:

| Family/link | Required range on positive-weight rows |
| --- | --- |
| Tweedie, log | Linear predictor in `[-50, 50]` |
| Gamma, log | Linear predictor in `[-30, 30]` |
| Gamma, inverse power | Linear predictor in `[1e-4, 1e3]` |
| Inverse Gaussian, log | Mean in `[1e-10, 1e6]` (unreleased source; published `0.3.0` uses `[0.05, 1e3]`) |
| Poisson, log | Mean in `[1e-10, 1e6]` |
| Negative binomial, log | Linear predictor in `[-30, 30]`; `nonrobust` additionally requires mean at least `1e-10`; HC0/HC1 do not use that extra curvature floor |
| Logistic, logit | Bernoulli variance `mu * (1 - mu)` at least `1e-10`, so the covariance curvature floor is inactive |

Mean bounds are checked at their log-link predictor endpoints. These are
numerical availability restrictions, not statements that an out-of-range
statistical model lacks a finite solution. Zero-weight observations do not
trigger these restrictions. Decreasing `tol` does not remove clipping or
guarantee recovery of a clipped refit. If only point estimation is needed,
set `compute_inference=False`; oracle uncertainty outside these ranges is
unavailable in the current implementation. Gaussian oracle refits do not
use these non-Gaussian range checks.

Within these ranges, Tweedie and negative-binomial oracle refits additionally
require a relative first-order score check on each selected coordinate,
including the intercept. The signed weighted score is compared with the
positive contributions to that family's actual score, using `tol` plus
float64 summation roundoff. This prevents response units or the
negative-binomial dispersion parameter from disguising an incorrect
absolute-gradient stopping point. Other families retain their existing
child-solver stopping criterion; the range checks do not add a new relative
convergence guarantee for those families. Positive and negative score contributions may genuinely
cancel; zero-weight observations do not enter the check. A failed check raises
`RuntimeError`. For an unclipped refit stopped by absolute-gradient tolerance,
decreasing `tol` can help it reach a stationary solution; review response/design
scaling if it still fails. It is a local stationarity check, not a bound on
coefficient or covariance error.

For negative-binomial refits only, a failed relative-score check can trigger
one additional unpenalized CPU refit. Its absolute-gradient tolerance is
derived from the positive weighted score contributions, while the original
requested `tol` remains the final relative acceptance criterion. Each attempt
uses the requested `max_iter`, so at most two child refits are attempted.
Clipping and curvature-range failures do not trigger this retry. If the derived
tolerance cannot be represented, the retry fails to converge, or the recomputed
score still fails the original check, oracle inference raises `RuntimeError`.
The shared solver is unchanged; this bounded retry does not guarantee recovery.

An error during oracle computation also clears fitted, prediction, and
inference-report state, including an earlier successful fit. Fit the model
successfully again before predicting or reading inference results.

A finite unpenalized solution is also required. On positive-weight rows,
all-zero Poisson, negative-binomial, or Tweedie responses, or a single
logistic class, have no finite optimum when a free intercept can keep
improving the objective. These boundary fits raise `ValueError` before
publishing uncertainty, even if a solver stops at a finite approximation.
Zero-weight observations do not remove this boundary. A zero Gaussian
response has a finite least-squares solution and is not rejected by this rule.

Without an intercept, the selected design matters: mixed-sign predictors can
have a finite optimum even at these response boundaries. The check rejects
a verified direction that keeps improving the objective. If that boundary
check cannot resolve a numerically ill-conditioned selected design, it raises
`RuntimeError` instead of declaring that no finite solution exists or returning
uncertainty. This check is limited to all-zero or single-class responses; it
is not a general separation detector. Ordinary refit convergence checks still
apply. With no selected coefficient and no intercept, there is no coefficient
to refit, so the existing undefined-uncertainty behavior is preserved.

For a positive standard error, the oracle z statistic is the refitted estimate divided by that standard error; its two-sided p-value uses the normal tail probability. Rescaling an estimate and its standard error by the same positive factor therefore leaves the test unchanged, provided both remain representable. A zero standard error gives a degenerate interval; do not interpret its reported statistic or p-value as a regular normal-reference test.

The inference result has `method="oracle"`, a normal/z reference distribution,
and the requested supported `cov_type`. Its metadata includes
`refit_penalty="none"`, `refit_solver`, `refit_family_parameters`, CPU numerical
provenance, and `selection_adjusted=False`. Refit-specific fields are present
when a coefficient was refitted. Non-Gaussian refits also record `refit_attempts`
and `refit_tol`, the actual child-fit count and child-solver tolerance.
Family-specific constructor parameters on
typed negative-binomial and Tweedie estimators are retained; if the same
parameter is also supplied through `loss_kwargs`, that explicit entry takes
precedence.

The following example compares automatic oracle coefficients with a separate
unpenalized logistic fit on the same selected columns. The standalone wrapper's
`C=0` selects its unregularized fit:

<!-- inference-example: explicit-logistic-diagnostic -->
```python
import numpy as np
from statgpu.linear_model import PenalizedLogisticRegression, LogisticRegression

rng = np.random.default_rng(48)
X = rng.normal(size=(200, 2))
probability = 1 / (1 + np.exp(-(0.6 + X @ np.array([2.0, -1.0]))))
y = rng.binomial(1, probability)
selection = PenalizedLogisticRegression(
    penalty="scad", alpha=0.01, solver="fista", device="cpu",
    compute_inference=True, inference_method="oracle", max_iter=10000, tol=1e-10,
).fit(X, y)
active = np.flatnonzero(np.abs(selection.coef_) > 1e-10)
if active.size == 0:
    raise ValueError("No feature was selected; specify a model with only an intercept")
refit = LogisticRegression(
    C=0, solver="irls", device="cpu", compute_inference=True,
    max_iter=10000, tol=1e-10,
).fit(X[:, active], y)
np.testing.assert_allclose(
    selection._inference_result.params[np.r_[0, active + 1]],
    np.r_[refit.intercept_, refit.coef_], rtol=1e-6, atol=1e-7,
)
print(active.tolist())
print(np.round(np.r_[refit.intercept_, refit.coef_], 6))
```

This selects `[0, 1]` and prints `[0.626286, 2.295259, -1.037398]`.
Prediction from `selection` remains the original penalized model; `refit` is
a separate diagnostic model. Its ordinary intervals still ignore data-driven
selection. For confirmatory inference, use independent data for selection and
testing, or a method that explicitly accounts for selection under applicable
assumptions. Do not treat this manual refit as a selective-inference repair.

## Cross-validation

`PenalizedGLM_CV` separates tuning from coefficient inference:

```text
fold/path/grid fits
    -> select alpha
    -> refit selected model on all observations
    -> run inference once on the final refit
```

A successful inference-enabled CV fit reports selection conditioning such as:

```text
penalty_conditioning_ = "cv_selected_penalty"
penalty_selection_adjusted_ = False
```

The reported standard errors, p-values, and confidence intervals are therefore conditional on the CV-selected penalty. They do not automatically adjust for tuning-selection uncertainty.

For residual bootstrap, resampling starts only after CV has selected the tuning parameter; the candidate-selection process itself is not bootstrapped.

`PenalizedGLM_CV.summary()` currently delegates to a generic final estimator
that has no `summary()` method and can raise `AttributeError` even after
successful coefficient inference. Read `model.estimator_._inference_result`
and its `to_dict()` output instead; see the [complete CV reporting example](../models/regression/generalized-linear-model.md#reading-cv-inference-results).

The Cox branch remains estimation-only.

See [Cross-Validation](cross-validation.md) for the general selection/refit contract.

## Reading inference results

A successful inference-enabled fit distinguishes the method requested by the caller from the method resolved for the fitted model. Relevant fitted attributes include:

- `inference_requested_method_`;
- `inference_resolved_method_`;
- `inference_method_`;
- `inference_target_`;
- `penalty_conditioning_`;
- `penalty_selection_adjusted_`.

Where populated, these fields help identify what parameter the reported uncertainty refers to, especially after penalization or CV selection. The current `post_selection_ols` path leaves these public provenance fields as `None`. Its executed method and selected-set refit details are instead available through `model._inference_result.method` and `model._inference_result.metadata`; `params` holds the refit estimates. Do not interpret the missing public fields as disabled inference. See the [post-selection example](inference-modes.md#post_selection_ols).

## Example

This complete CPU example generates a finite design, nonnegative integer
counts, and finite positive analytic weights.

<!-- inference-example: weighted-poisson-m-estimation -->
```python
import numpy as np
from statgpu.linear_model import PenalizedPoissonRegression

rng = np.random.default_rng(72)
X = rng.normal(size=(100, 2))
y = rng.poisson(np.exp(0.2 + X @ np.array([0.3, -0.2])))
w = np.linspace(0.5, 1.5, len(y))
model = PenalizedPoissonRegression(
    penalty="l2",
    alpha=0.03,
    compute_inference=True,
    inference_method="auto",
    cov_type="hc0",
    solver="lbfgs",
    device="cpu",
)
model.fit(X, y, sample_weight=w)

print(model.inference_requested_method_)  # auto
print(model.inference_resolved_method_)   # m_estimation
print(model.inference_target_)            # penalized_estimating_equation
inference = model._inference_result.to_dict()
print(inference["params"])
print(inference["conf_int"])
```

`params` contains the coefficient estimates used for this inference, and each row of `conf_int` gives the corresponding lower and upper interval limits. In this example there are three parameters: the intercept followed by the two columns of `X`; `to_dict()` returns these as lists, with three two-value rows in `conf_int` (shape `(3, 2)` after conversion to an array). The resolved method is `m_estimation`. The target label `penalized_estimating_equation` means these intervals describe the fixed-penalty target above, here at `alpha=0.03`. HC0 does not undo the fitted shrinkage or provide selection-adjusted intervals.

The generic penalized GLM and typed non-Gaussian wrappers do not currently
provide `summary()`. Use the result's `params`, `bse`, `pvalues`, and `conf_int`,
or `to_dict()` as above. `to_dataframe()` additionally requires pandas.

For sparse non-Gaussian L1/ElasticNet fits, coefficient inference is not currently provided; use `compute_inference=False` rather than assuming that a Gaussian debiasing/bootstrap procedure applies to a different family.

## Related documentation

- [Inference Modes](inference-modes.md) — method selection and interpretation
- [Cross-Validation](cross-validation.md) — tuning and final refit
- [Solver × Penalty Matrix](solver-penalty-matrix.md) — solver compatibility
- [Device and GPU Memory](device-and-memory.md) — device semantics

## References

- White, H. (1980). A heteroskedasticity-consistent covariance matrix estimator and a direct test for heteroskedasticity. *Econometrica*.
- MacKinnon, J. G., & White, H. (1985). Some heteroskedasticity-consistent covariance matrix estimators with improved finite sample properties. *Journal of Econometrics*.
