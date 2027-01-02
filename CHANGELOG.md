# Changelog

All notable changes to statgpu are documented here, organized by release and date.

## Unreleased — knockoff threshold ties, content-keyed caches, intercept-orthogonal fixed-X, and Torch model-X seed contracts

- Evaluated knockoff thresholds in `_knockoff_threshold_and_path` at complete distinct positive `|W|` tie-group boundaries (`offset` in `{0, 1}`), excluding `W == 0` from candidate thresholds and negative counts, rejecting non-finite `W`, and reporting exact `count(W >= t)` in `q_trajectory["n_selected"]` so selection and `estimated_fdr` are permutation-invariant and match complete-threshold ratios across all knockoff entrypoints (#185).
- Replaced pointer-based and 100-row-sampled array cache tokens with a shared full-content, device-aware chunked BLAKE2b token (`_array_content_token` in `statgpu/backends/_utils.py`) across both `_LASSO_DIFF_CACHE` (now protected by `_LASSO_DIFF_CACHE_LOCK` and keyed by effective `cv_impl`) and `_LASSO_CV_ALPHA_CACHE`, preserving input device placement on returned `W` and invalidating stale entries on in-place mutations, non-contiguous views, unsampled-row edits, or recycled memory (#211).
- Made generated fixed-X knockoff construction in `_build_fixed_x_knockoffs` orthogonal to both `X_std` and the constant intercept direction via reduced QR on `[ones_col, X_std, A]` (requiring `n_samples >= 2 * n_features + 1` and `n_features >= 1`) with CuPy device-context preservation, ensuring zero-mean generated `Xk`, projected Gram preservation under `P = I - 1 1^T / n`, and shift invariance across NumPy, CuPy, and Torch (#232).
- Confirmed and hardened native Torch model-X `random_state` isolation on `X_std.device` (already repaired via local seeded `torch.Generator` in `_build_model_x_knockoffs`, with added CuPy device-context hygiene) and added end-to-end CPU + physical CUDA regression coverage across `model_x_knockoff_filter`, `knockoff_filter`, and `KnockoffSelector` (#242).
- Flipped the `#232` strict xfail in `dev/tests/test_pr168_linear_independent_cycle4.py`, updated bilingual knockoff docs/docstrings and doc-contract tests in lockstep, and registered `dev/tests/test_p1_batch3a_knockoff.py` in `.github/workflows/test.yml`.

## Unreleased — silent-ignore fixes and NaN/domain validation guards

- Rejected unsupported HC/HAC `cov_type` and non-`None` `hac_maxlags` on sparse Gaussian `debiased` inference with `NotImplementedError` across `ElasticNet`, `PenalizedLinearRegression`, `PenalizedGeneralizedLinearModel`, and `PenalizedGLM_CV` (including pre-CV validation and runtime defense-in-depth), recorded `cov_type="nonrobust"` in `DebiasedInferenceResult`, and aligned `PenalizedLinearRegression.summary()` covariance reporting (#180).
- Replaced `GAM.fit(X, y=None, **fit_params)` with explicit `GAM.fit(X, y=None, sample_weight=None)`, raising `NotImplementedError` for non-`None` `sample_weight` and `TypeError` for unknown keyword arguments before basis construction or state mutation (#181).
- Implemented exact summed-loss weighted RKHS fitting (`sum_i w_i (y_i - f(x_i))^2 + alpha ||f||_H^2`) in both `KernelRidge.fit(X, y, sample_weight=None)` and `KernelRidgeCV.fit(X, y, sample_weight=None)` across NumPy, CuPy, and Torch with strict upfront weight validation, exact zero-weight exclusion, and constant-scale equivalence (#217).
- Forwarded constructor `gamma` to chi-squared (`"chi2"` / `"chi-squared"`) kernels in both `KernelRidge` and `KernelRidgeCV` while preserving explicit constructor `gamma` precedence over `kernel_params["gamma"]` (#219).
- Honored `stopping="kkt"` across direct sparse Gaussian CPU FISTA, CPU coordinate descent, and GPU FISTA loops in `Lasso`, `ElasticNet`, `PenalizedLinearRegression`, `PenalizedGeneralizedLinearModel`, and `LassoCV` with exact KKT residual checks, `converged_` reporting (propagated on `LassoCV`), and `ConvergenceWarning` on budget exhaustion, while rejecting unsupported `stopping` values/combinations and invalid `lipschitz_L` / negative `max_iter` with `ValueError` (#233).
- Validated `admm_rho` as a finite strictly positive float (rejecting booleans, non-finite, and non-positive values) in `admm_solver`, `Lasso`, `LassoCV`, and unified ADMM dispatch, forwarding `admm_rho` as initial `rho` for direct and `LassoCV` final refits (#234).
- Rejected `NaN`, infinite, boolean, and out-of-range parameters upfront with `ValueError` for KDE `confidence_level` (`kde_confidence_interval`, `kde_bootstrap_confidence_interval`) (#184), multiple-testing `alpha` (`adjust_pvalues`, `multipletests`, `BaseEstimator.adjust_pvalues`) (#210), and knockoff FDR target `q` across all 5 knockoff entrypoints and both `fdr_control` rules (#235).
- Refreshed `statgpu/semiparametric/_gam.py` source dependency digest in `dev/benchmarks/full_coverage_manifest.json`, flipped 5 resolved strict xfails to passing, updated bilingual EN/CN docs and docstrings, and added comprehensive CPU + GPU regression coverage in `dev/tests/test_p1_batch2_correctness.py`.

## Unreleased — strict device routing, Torch shape checks, and inference correctness

- Enforced strict explicit accelerator requests (`device="cuda"` -> CuPy CUDA, `device="torch"` -> Torch CUDA, rejecting conflicting `backend`/`device` pairs and unavailable accelerators instead of silently running on CPU) across `KernelRegression`, `SplineTransformer`, `_auto_backend_from_device`, and global `set_device("cuda")` via `BaseEstimator._get_backend`, while preserving native input placement under `device="auto"` and fitted-device affinity in `SplineTransformer.transform` (#231).
- Replaced remaining NumPy-only `.size` checks with backend-safe `shape[0]` checks in `_as_bandwidth_per_feature`, `SplineTransformer._prepare_X`, and `GAM.predict` so scalar/vector `bandwidth_per_feature` and 1D multivariate query vectors work on Torch (#223).
- Preserved `NaN` observations as `NaN` across all 10 affected native distribution PDF/PMF methods (`uniform`, `expon`, `chi2`, `gamma`, `beta`, `f`, `weibull_min`, `lognorm`, `poisson`, `binom`) across NumPy, CuPy, and Torch (#186).
- Replaced Torch's singular-endpoint Chebyshev incomplete-beta quadrature with a float64 symmetry + modified Lentz continued fraction (`use_lut=False` forward `betainc` and all inverse residuals) and per-element bracketed Newton-bisection refinement in `TorchSpecialFunctions.betaincinv` (while `use_lut=True` retains the forward SciPy LUT), repairing `a < 1` / `b < 1` forward `use_lut=False` CDF/SF and both-mode PPF/ISF (including `beta(0.5, 0.5)`, `t(df=1)`, `f(dfn=1, dfd=10)`) (#201).
- Extended bootstrap `statistic_hint="mean"` to reduce all non-batch axes for single `(n,)`, `(n, 1)`, and `(n, p)` inputs across IID, stratified, block, equal-size cluster, and unequal-size cluster paths (#200).
- Enforced `force_vectorized=True` on every resampling batch (including final one-row batches) across all batched `bootstrap_statistic` and `permutation_test` loops (#209).
- Extended missing-label pre-validation and complete row-coverage checks to `strata` and `groups` (in addition to `clusters`) across `bootstrap_statistic`, `permutation_test`, and `BaseEstimator` wrappers, preventing omitted rows and uninitialized batch entries (#214).
- Refreshed `statgpu/inference/_distributions_backend.py` and `statgpu/semiparametric/_gam.py` source dependency digests in `dev/benchmarks/full_coverage_manifest.json`, pinned Python 3.9 in `.github/workflows/panel-stage-c-torch-cpu.yml` to `ubuntu-24.04`, updated bilingual docs and docstrings, and added comprehensive CPU + physical-GPU regression tests in `dev/tests/test_p1_batch1_correctness.py`.

## Unreleased — internal simplification

- Consolidated PGLM finite-validation cleanup in the reset contract without changing fit wrapper order or failure rollback.
- Moved Gaussian inference device defaults, Quantile IRLS validation, low-degree Student-t routing, and Adaptive Group Lasso curvature handling into their owning definitions without changing numerical kernels or public call signatures.
- Defined LinearRegression and Ridge refit-boundary composition alongside their classes, preserving finite-validation, device-provenance, cleanup, and failure-state ordering instead of installing these layers through package imports.
- Moved Penalized Cox grid validation/introspection and CoxPHCV parameter, clone, and pickle lifecycle methods into their owning definitions; retained historical imports and CV dispatch wrappers, and made split-lifecycle reloads idempotent.
- Made LassoCV input preparation class-owned, replaced selector installation order with explicit device/weight delegation while preserving canonical selector metadata/pickling, and made `_lassocv_device_affinity_contract` reloads idempotent without recapturing the AUTO fit-device resolver.
- Preserved compatibility imports, callable serialization paths, and applicable unchecked-method links; added a developer entrypoint index without removing public APIs or moving benchmark tools.
- Refreshed the current statistical runner's distribution-source dependency pin without changing historical benchmark evidence or acceptance claims.
- Pinned Python 3.9 GitHub Actions checks in `.github/workflows/nodewise-alpha-inference.yml` to `ubuntu-24.04`.

## Unreleased — GLM formula labels and resolved solver reporting

- Preserved formula design-term names in ordinary GLM coefficient inference (with any intercept first), recorded fit metadata independently of `compute_inference` so `summary()` reports the resolved fitted solver (including `auto` -> `irls` for ordinary GLMs and `newton` for ordered GLMs) with or without inference, and cleared stale inference attributes when refitting with inference disabled.
- Added focused regressions in `dev/tests/test_glm_summary_formula.py` and registered them in the Python 3.9–3.12 regression matrix in `.github/workflows/test.yml`.

## Unreleased — smooth-objective FISTA convergence and inference accuracy

- Removed premature objective-stability early stopping on smooth objectives in `fista_solver` (`statgpu/solvers/_fista.py`) and required proximal-gradient stationarity (`L * ||coef - y_k||_2 < tol`) alongside iterate stability across NumPy, CuPy, and Torch backends, while preserving the stability fallback for non-smooth penalties and non-smooth losses (such as quantile).
- Kept explicit `solver="fista"` GLM fits executing FISTA without substituting IRLS while reaching inference-grade parameter, standard error, covariance, and p-value accuracy across ordinary GLM families, typed wrappers, weighted fits, and CPU/GPU backends.
- Updated the `statgpu/solvers/_fista.py` dependency digest in `dev/benchmarks/full_coverage_manifest.json`, documented the smooth-objective stopping criteria in `docs/{en,cn}/guides/solver-algorithms.md`, and added cross-family and multi-backend regression coverage in `dev/tests/test_fista_smooth_inference_contract.py`.

## Unreleased — Inverse-Gaussian mean bounds, dispersion, and CV alignment (PR #266)

- Aligned `InverseGaussianLoss` mean clipping bounds (`[1e-10, 1e6]` in `float64`, with `1e-6` lower floor in `float32` to prevent gradient-norm squaring overflow) with IRLS weights, fused GLM kernels, and penalized CV inverse-Gaussian primitives (`_res_invgauss`/`_val_invgauss`).
- Removed the artificial `1e-10` variance floor on $V(\mu) = \mu^3$ for inverse-Gaussian Pearson dispersion in `_default_dispersion`, `glm_pearson_dispersion`, and SCAD/MCP `_oracle_pearson_dispersion`, preventing silent standard-error underestimation for valid small means ($\mu < 4.64\times 10^{-4}$).
- Hardened `_clip_grad_on_device` norm computation against `float32` squaring overflow across NumPy, CuPy, and Torch, pinned Python 3.9 jobs in `.github/workflows/gaussian-inference.yml` to `ubuntu-24.04`, and updated bilingual oracle inference guides (`docs/{en,cn}/guides/penalized-glm-inference.md`) and contract tests.

## Unreleased — bilingual website portal and Dashboard v1.2 integration

- Added the bilingual VitePress documentation portal (`docs/.vitepress/`, `docs/index.md`, `docs/{en,cn}/index.md`), GitHub-compatible heading anchors, compressed local search, assembled-site verification scripts, and reproducible `/statgpu/` + `/` build gates.
- Integrated `StaticJsonBenchmarkProvider` (supporting Schema `1.1.0` and `1.2.0`), hardware-group environment selection (`physical_env_id`), and benchmark-session/source provenance in Timing charts/tables and Convergence, Cross-validation, and Validation panels while preserving local diagnostic preview, Host CPU thread limits, and expandable overview provenance.
- Removed committed generated dashboard bundles under `docs/assets/benchmarks/` and `frontend/public/data/` in favor of deterministic CI assembly and tracked-artifact guards; organization Pages deployment to `https://statgpu.github.io/` remains owned by `statgpu/statgpu.github.io`.

## Unreleased — bilingual model guides, GPU starter guide, and acknowledgements

- Added bilingual Lasso de-biased & simultaneous inference companion guides (`docs/{en,cn}/models/regression/lasso-inference.md`) with executable formula-reconstruction tests, updated for the released `0.3.0` `nodewise_alpha` interface.
- Added bilingual Survival family overview pages (`docs/{en,cn}/models/survival/README.md`) and updated cross-links from `docs/{en,cn}/{README,models/README,models/regression/README,models/coxph}.md`.
- Added bilingual GPU starter guides (`docs/{en,cn}/guides/when-to-use-gpu.md`), four self-contained accessible SVG illustrations (`docs/public/images/gpu-{work,journey}-{en,cn}.svg`), and bilingual acknowledgements pages (`docs/{en,cn}/acknowledgements.md`) with doc-contract tests.
- Fixed unescaped LaTeX underscores in `covariance-min-cov-det.md` (`\text{support\_fraction}`) and `anova-posthoc.md` (`\texttt{mean\_diff}`), and enabled `/images/` link verification in `dev/validation/check_docs_contracts.py`.

## Unreleased — diagnostic benchmark display & provenance (PR #260)

- Completed explicit `sklearn` scoped-CV timing adapter with strict ingress, dimension, lineage, and optional runtime-version validation.
- Added host CPU thread limit filtering (including `cpu_threads_observed_torch`) and expandable raw source provenance in the benchmark dashboard overview table.
- Hardened native and external timing alias validation to withhold conflicting, duplicate, mismatched, or unqualified alias sources without aborting valid neighboring records.
- Pinned Python 3.9 GitHub Actions checks in `benchmark-frontend.yml`, `test.yml`, and `release-package.yml` to `ubuntu-24.04`.

## Unreleased — local benchmark-data integration (2026-10-25)

- Bound diagnostic rows to their exact registered source and rejected ambiguous duplicate source paths/IDs (PR #259).
- Escaped all dynamic timing-tooltip text, rebuilt tracked dashboard assets, and clarified local-bundle versus published-commit provenance (PR #259).
- Controlled every installed Torch runtime before campaign imports, including NumPy/CuPy jobs, and verified actual thread bounds.
- Added scope-preserving diagnostic dashboard schema 1.2, CV identity/alias repair, and repository-hosted batch/export tools.
- Kept separate source runs and raw evidence immutable; diagnostic previews do not establish canonical performance eligibility.

## Unreleased — 2026-10-23

### Benchmark qualification improvements (PR #258)

- Separate clean synchronized CV public-fit samples from profiled selector/refit diagnostics; preserve objective, folds, grids and numerical thresholds.
- Reject active native Torch profiling and explicit nonconverged CV/final-refit results before retaining clean samples, including Cox RuntimeWarnings.
- Keep Gaussian ingress observation outside measured fits and add explicit workflow preflight and host/mixed timing labels.
- Expand learning algorithm-stage evidence and separate helper tracing from timing; unresolved or hybrid computation is not labelled wholly native.
- Add a seven-suite qualification/campaign interface with exact selected inventories, independent thread profiles, bounded scales and immutable raw evidence. Unknown GPU exclusivity remains diagnostic-only, never a speedup or dashboard claim.
- This harness change does not modify production algorithms or Logistic defaults. New-source physical GPU validation remains pending.

### PR #257 — Full-scan correctness and evidence repairs

- Export native fitted arrays explicitly only at the benchmark oracle/report boundary, including Fama–MacBeth coefficients; native fitting and numerical tolerances are unchanged. The P100 follow-up failure remains historical pending a new-source rerun.

- Isolate injected Torch CPU test controls from ambient CUDA availability; public GAM CPU routing, numerical tolerances, and physical GPU tests are unchanged. The first P100 failure remains historical and requires a new-source rerun.
- Restore smooth-quadratic FISTA stopping on GPU without increasing iteration budgets or relaxing convergence tolerances.
- Keep squared-error L2 PenalizedGLM_CV final refits on the requested numerical backend.
- Evaluate Torch F survival probabilities for numerator degrees of freedom 2 with a stable native exact expression; retain other degrees-of-freedom behavior.
- Move Nyström landmark decomposition and GAM knot selection to their selected backends, and propagate KernelPCA decomposition failures without a hidden CPU retry. Public host reporting boundaries remain explicit.
- Strengthen algorithm-specific benchmark operation evidence and failure diagnostics; local CPU tests do not replace the pending P100 rerun. Existing full-scan evidence and diagnostic-only performance qualification remain unchanged.


### PR #256 — Remove Chinese model links from English README

### PR #255 — README method navigation and device-guide links

## Unreleased — working-tree repairs (2026-10-20)

These changes are not part of the published 0.3.0 artifacts. The historical
0.3.0 preparation entries below retain their original wording; no version bump
or new physical GPU acceptance is recorded here.

- Corrected native F sampling argument translation and applied requested output dtype across native samplers, retaining CPU RNG plus backend conversion.
- Corrected inverse-Gaussian/negative-binomial HC0/HC1 observed-Hessian bread while preserving solver Fisher curvature and nonrobust covariance.
- Replaced cyclic spline outside-range derivative stencils with analytic periodic endpoint constraints; repaired bases require downstream refitting.
- Corrected NumPy 2 CPU UMAP NNDescent and negative-sampling backend dispatch without requiring Torch.

## 0.3.0 — Upcoming

Consolidated the merged work since 0.2.5, including entries previously planned
for 0.2.6. No separate 0.2.6 release is recorded. See the
[release notes](.github/releases/v0.3.0.md) and detailed
[English](docs/en/changelog.md) / [Chinese](docs/cn/changelog.md) changelogs for
migration guidance, limitations and source-specific validation.

### Official website

- Launched the [official website](https://statgpu.github.io/), providing an online entry point to the English and Chinese documentation.

### 2026-10-19

#### PR #249 — Numerical, resampling and scoring safeguards
- Fixed RidgeCV exact custom training subsets, reversed indices, weighted fold scoring, singular native Gram recovery, supported subnormal penalties and empty-feature final refits; retained raw-moment conditioning/range limits and rejected inconsistent or unrepresentable moments/results.
- Corrected CPU SCAD/MCP oracle refits, family settings, Pearson dispersion, tiny-SE statistics and HC0/HC1 covariance; rejected unresolved convergence, boundary targets, clipping and invalid uncertainty, and cleared fitted state after oracle failure.
- Fixed whole-cluster bootstrap to draw complete clusters with replacement and variable sample sizes; rejected missing labels before string conversion while preserving literal IDs and conversion behavior.
- Fixed LinearRegression single-column response scoring and rejected incompatible prediction/response shapes, including formula-shortened predictions; retained constant-target score semantics.
- Increased the Torch CPU CI budget to 45 minutes without dropping tests. Historical testing on `0969d9da` recorded 4,229 CPU, 233 Torch CPU, 824 CUDA passes and six native probes on one P100; final 0.3.0 release validation remains separate.

### 2026-10-15

#### PR #172 — Logistic classifier solver selection
- Added `solver="auto"|"irls"|"lbfgs"` to LogisticRegression and LogisticRegressionCV, preserving default IRLS and the weighted summed-loss inverse-C L2 objective.
- Propagated the selected solver through CV and final refits, retained backend-native fitting, and exposed fitted `solver_` and requested/resolved summary output.

#### PR #171 — Multiple-testing Torch device preservation
- Preserved Torch p-value input CPU/indexed-CUDA devices through float64 conversion, temporary arrays, weights and outputs; clarified separate module-function and estimator device rules.

#### PR #168 — Learner guides, API references and input handling
- Reorganized bilingual tutorials and complete API references, added executable examples, clarified statistical targets and documented remaining model-specific limitations.
- Fixed Torch model-X local seed/device allocation, ANOVA nonfinite-input rejection, covariance explicit-device handling, pandas inputs and supported Torch low-precision/lazy-view conversion.

### 2026-09-29

#### PR #170 — Chinese learner documentation
- Improved Chinese model and unsupervised-learning explanations while preserving public API identifiers and statistical restrictions.

#### PR #166 — Quantile solver and inference correctness
- Rejected incompatible solver/input requests; corrected standalone residual-bootstrap centering and native refits, kernel-bandwidth validation, failure cleanup and nonuniform-weight inference rejection.
- Improved accelerator sparse Quantile CV and scalar SCAD/MCP fitting against independent linear-program references; preserved the ordinary direct-fit numerical boundary.

### 2026-09-16

#### PR #165 — Float32 L-BFGS numerical guidance
- Added diagnostic tests and guidance on objective/stationarity comparisons and float64 references; did not replace the production L-BFGS algorithm.

#### PR #164, #162 — Quantile solver and penalty contracts
- Made executed solver identity truthful across direct fit/CV/refit; preserved non-median quantiles and unpenalized intercepts, and rejected unsupported low-level IRLS penalties instead of optimizing partial objectives.

### 2026-09-15

#### PR #151 — Weighted explicit Newton/L-BFGS GLM fits
- Supported normalized analytic weights throughout supported explicit Newton/L-BFGS fits and M-estimation, including domain-aware inverse-Gamma fitting/CV and fitted family settings.
- Preserved explicit solver/device requests and restored the previous successful state after failed ordinary explicit Newton/L-BFGS refits.

### 2026-09-12

#### PR #147 — Backend-native Gaussian residual bootstrap
- Extended supported unweighted sparse Gaussian residual bootstrap to fit-recorded NumPy/CuPy/Torch backends with deterministic index schedules and penalty-preserving child fits; retained fixed-tuning and final-refit-only CV interpretation.

### 2026-09-11

#### PR #142 — Penalized GLM inference targets and support
- Added explicit requested/resolved/reported inference identity and supported smooth non-Gaussian L2/no-penalty M-estimation with nonrobust/HC0/HC1 covariance.
- Rejected unsupported non-Gaussian L1/ElasticNet coefficient inference; added final-refit-only CV inference without claiming selection adjustment.

#### PR #141 — Contributor workflow procedures
- Updated project review and validation procedures without changing the public numerical API.

### 2026-09-10

#### PR #139 — Node-wise Lasso inference tuning
- Added keyword-only `nodewise_alpha` and replaced response-scale-dependent automatic tuning with a standardized design-side rule; existing debiased intervals and p-values can change.
- Standardized precision construction and KKT checks across NumPy/CuPy/Torch while preserving prediction coefficients and final-refit-only inference tuning.

### 2026-09-09

#### PR #138 — Post-selection OLS inference API
- Added hardware-neutral `inference_method="post_selection_ols"`, retained warning aliases, preserved explicit device authority and separated active-set refit diagnostics from penalized predictions.
- Unified sparse-Gaussian analytic weights, weighted LassoCV and debiased inference, including intercept-inclusive simultaneous inference and stale-state cleanup.

### 2026-09-06

#### PR #136, #135 — Contributor procedures and solver migration
- Updated contributor tooling and made backend-neutral `solver` authoritative for direct penalized fits while deprecating `cpu_solver`.
- Added `LassoCV.cv_solver` for CV selection and `cv_solver_` for the executed algorithm; retained `solver` for final refits and documented behavior-preserving migration.

### 2026-08-31

#### PR #129 — Gaussian backend-native inference
- Moved Gaussian covariance, standard errors, statistics, p-values and confidence intervals to the executed NumPy/CuPy/Torch backend while retaining final NumPy reporting.
- Preserved weighted, rank-deficient, multi-target and RidgeCV inference, strengthened small-df distribution tails and rejected missing backend provenance.

## 0.2.5 — 2026-08-26

### PR #126, #128 — Panel Tier-1 Stage C covariance
- Released the Panel Tier-1 Stage C covariance and inference surface: HC0/HC2/HC3 and legacy HC1 where statistically defined, one-/two-way clustering with opt-in `group_debias`, Driscoll-Kraay with Bartlett/Parzen/QS kernels, RandomEffects robust/HC inference on quasi-demeaned GLS scores, and legacy row-order HAC with ordered-categorical chronology.
- Added transactional panel fits, row-preserving formula prediction, classical Hausman/pooling-F/Breusch-Pagan LM diagnostics, and overflow-safe diagnostics at extreme float64 scales.
- Fixed silent numerical corruption: CuPy `maximum.at`/`scatter_max` return `inf` for float64 magnitudes around 1e7..1e308 (group min/max scatter now uses the sequential host scatter); Torch CUDA SVD requires the exact `gesvd` driver (the default `gesvdj` leaks ~1e-16 into structurally-zero `U` entries).
- Strengthened the coefficient-resolution certificate to a deterministic error bound independent of LAPACK-version-specific SVD rounding; unresolved near-collinear designs fail closed instead of returning unreliable coefficients.
- Kept ordinary designs on vectorized GPU paths while reserving exact per-row accumulation for genuinely recoverable cancellation residuals; two-way clustered covariance at 10k rows dropped from ~1000 s to ~1.3 s on Tesla P100.
- Recorded exact-source Tesla P100 acceptance for all 12 physical runners on the validated numerical source `697de113`; artifacts under `results/pr126_release_697de113/`.

## 2026-08-09

### PR #126 — Panel Tier-1 Stage C covariance
- Fixed `FamaMacBeth` period eligibility so exactly identified full-rank cross sections (`n_t == k`, including the period intercept) are retained; rank-deficient square periods still fail closed.
- **Fama-MacBeth explicit-device backend authority**: explicit `cpu`/`cuda`/`torch` requests now override heterogeneous input container types; only `device="auto"` uses input-native backend dispatch, preventing silent execution on a backend different from the public request.
- **Fama-MacBeth / shared panel numerical stability**: NumPy/CuPy/Torch now share the conservative Gram-certificate dispatch; non-finite Gram batches are masked before eigenspectrum evaluation, and non-finite Gram/RHS/solutions fall through to the maintained SVD rank policy. Shared SVD least-squares applies inverse singular values to $U^T$ before the raw-response reduction, uses a uniform safe working scale for collectively subnormal full-rank designs, and preserves the existing relative rank cutoff. Fama-MacBeth coefficient averages, fixed-effect group means, and parameter-R² scalar/group means now share a magnitude-tiered float64 reduction path for dynamic-range/cancellation risk while ordinary panel columns retain the existing fast scatter reduction. Sum and mean reductions apply range scaling only inside the active magnitude tier; safe mean tiers are summed before division, preserving collectively representable subnormal contributions beside huge cancelling values. Two-way demeaning refreshes its packed stability classification after the first projection so projection-created dynamic range enters the stable path before alternating dimensions; the maintained Torch CPU and physical CuPy/Torch validators include a fixture whose risk classification is safe before the entity projection and risky immediately afterwards. Coefficient-series covariance continues to use per-coordinate scales with symmetric large-scale-first restoration. Positive inference variances are no longer replaced by an absolute floor, while exact-zero variance maps zero coefficients to statistic 0 and nonzero coefficients to signed infinity instead of using a fake tiny denominator.
- **Panel covariance extreme-scale arithmetic**: residual-based covariance now keeps tiny-design/projection restore factors outside observation-level cancellation. Working projection coordinates are scaled only when projection×residual would overflow; residual vectors are never globally magnitude-normalized. Cluster and Driscoll-Kraay grouping occurs before selective Gram scaling, preserving representable small groups/periods beside huge cancelling observations, while already-safe subnormal-design HC/cluster paths retain their previous precision. Two-way clustering combines grouped components before restoration and detects nested dimensions by partition equivalence rather than arbitrary code numbering. When a multi-tier nonnested case also fails the cross-group row-reduction safety certificate, grouped row outer products remain separate terms, float group-debias corrections are decomposed into exact power-of-two factors, and two compensated error streams preserve magnitude-tier/CGM/debias cancellation; Gram-safe multi-tier cases retain the vectorized component-matrix path. Covariance symmetrization and inclusion-exclusion remain range-aware, while HAC/Driscoll-Kraay protect both pre-Gram products and the complete lag-sequence accumulator from avoidable overflow. Two-way multi-tier covariance also fails closed if a nonzero grouped component survives the common score scaling but a mathematically nonzero self/cross product would underflow on that common Gram scale; this prevents a representable low-order covariance remainder from being silently published as zero when the required estimator-level cancellation exceeds the supported float64 common-scale range. Public clustered, two-way clustered, HAC, and Driscoll-Kraay helpers reject non-finite `X`/residual inputs before signed/group reductions, preventing NaN/Inf scores from being silently reinterpreted as zero contributions. The physical Stage-C validator exercises this fail-closed contract together with pre-Gram cancellation, tiny-design grouping, mixed-dynamic-range cluster/DK, nested-code permutation, and the earlier extreme-scale cases on CuPy and Torch CUDA. Delayed covariance, projection, and design scales use mantissa/exponent scale restoration so compensating large/small factors cannot create a transient overflow or underflow before the final representable float64 covariance is rounded.
- **Panel fixed-effect prediction extreme-scale correctness**: one-way entity/time effect maps recover stable group means from uncentered level residuals and are stored directly on the level-residual scale, avoiding both observation-level centering that can erase a recoverable tail and a centered compact effect whose subtraction from a finite grand mean can itself overflow. Two-way additive-effect recovery uses the same level-scale map representation, certifies fast-path convergence with the stable reducer when alternating projections create new dynamic range, and defers its common-shift normalization until convergence; the final observation-weighted shift uses the stable reducer directly rather than multiplying huge effects by group counts. `_grand_mean` remains available for the established diagnostic contract but is no longer required to reconstruct a stored fitted effect in `PanelOLS.predict()`. This keeps known-label level predictions consistent with the hardened within transformation across NumPy, CuPy, and Torch. Two-way additive-effect recovery conditionally uses a range-minimizing common-shift gauge near the float64 boundary so sparse incidence graphs cannot drive an otherwise representable entity/time decomposition out of range; ordinary-scale recovery preserves the historical weighted-zero gauge.
- **Panel diagnostics extreme-scale correctness**: classical model F, pooling F, Breusch-Pagan LM, adjusted/legacy fit-statistic reductions, and estimator-side RSS/TSS reporting now share overflow-safe centering plus subnormal-safe backend normalization. Scale-invariant statistics are computed before restoring squared units, so representable finite results are not converted to false exact fits or `Inf/Inf`/underflow artifacts; the physical Stage-C runner now exercises these branches on both CuPy and Torch CUDA. Constant-only restricted diagnostics and parameter/adjusted R-squared now use range-safe response centering only when the physical value-minus-mean difference would exceed float64 range, keeping scale-invariant statistics finite without perturbing ordinary-scale subtraction.
- Corrected PanelOLS public residual degrees of freedom to count the full identified fixed-effect nuisance rank consistently across nonrobust scale, HC1 correction, Student-t inference, diagnostics, and explicit-dummy references; rank-deficient HC2/HC3 fits now preserve fitted values and fail closed only at coefficient inference when unit leverage makes the coordinate covariance undefined.
- Added HC0/HC2/HC3, robust RandomEffects inference, cluster group debiasing, and Driscoll-Kraay covariance across NumPy, CuPy, and Torch; RandomEffects now also fails closed when the Swamy-Arora between auxiliary regression has no positive residual degrees of freedom.
- Preserved the existing HC1 (`robust`), Pooled row-HAC, default clustered covariance, coefficient-estimation, and panel fit-statistic contracts while fixing ordered-categorical chronology for Pooled legacy HAC.
- Hardened fixed-effect convergence and level prediction, Panel formula/refit/intercept/prediction semantics (including row-preserving prediction, fail-closed pipe metadata conflicts, and RandomEffects token rejection), rank-deficient inference and Hausman applicability, FirstDifference time validation, covariance numerical stability (including fail-closed single-cluster inference), and Fama-MacBeth chronology/formula/rank/inference behavior; all panel fits now fail closed transactionally on refit errors.
- Standardized Fama-MacBeth inference aliases/results without changing backend-native public arrays, moved clearly well-conditioned NumPy/CuPy/Torch period solves to a shared conservative Gram-certified exact-size batch with the original SVD rank policy as fail-closed fallback, removed duplicate direct-fit finite scanning, and retained backend-native distribution inference plus a single reporting snapshot.
- Historical exact-source Tesla P100 acceptance on numerical source `8c60db00f5ea986aed96b1f1dce3f5c3b4f0bcd4` recorded that Stage-C passed 35 cases and 12 public primitives per GPU backend, HAC chronology/Student-t checks passed, and Fama-MacBeth resident-array scaling beat NumPy on all maintained workloads (CuPy/Torch ratios micro 0.549/0.343, medium 0.204/0.168, large 0.114/0.109) with one Gram-certified batch, one control synchronization, and zero SVD fallbacks in every measured GPU scale.
- The subsequent review-fix loops changed valid Fama-MacBeth and shared panel least-squares paths, so the `8c60db00...` P100 artifacts are historical-only for the current branch; fresh exact-head CuPy/Torch CUDA acceptance is required before merge readiness can be promoted.
- Added maintained Python/R external-definition checks and preserved the historical physical artifacts under `results/pr126_p100_fama_fix/`; legacy Gaussian linear-model inference backend migration is tracked separately in #127.
- **Two-way clustered covariance performance**: the exact per-row dyadic two-sum fallback (which ordinary balanced panels above ~6.5k rows always triggered, ~1000s per CuPy fit at 10k rows) is now gated by a residual-acceptance check that keeps ordinary designs on the vectorized Gram path and reserves the exact path for genuinely recoverable cancellation residuals; 10k-row CuPy fits drop from ~1018s to ~1.3s and the Stage-C performance benchmark completes instead of timing out.
- **Numerical hardening**: CuPy `maximum.at`/`scatter_max` return `inf` for float64 magnitudes around 1e7..1e308, so group min/max scatter now uses the sequential host scatter; Torch CUDA SVD requires the exact `gesvd` driver and fails closed with RuntimeError when it is unavailable (the default `gesvdj` leaks ~1e-16 into structurally-zero `U` entries that huge responses amplify); failed panel fits retain the executed backend provenance; Student-t(1) p-values use the well-conditioned `2 atan(1/x)/pi` form so extreme statistics keep their representable tail; formula side-array alignment fails closed on over-long inputs.
- **CuPy device affinity**: backend availability probes no longer switch the current CUDA device, and panel allocations (scatter targets, dummies, row weights) bind to the reference device; a physical device-affinity gate covers both CuPy and Torch CUDA.

## 2026-08-08

### PR #122 — Panel Tier-1 diagnostics Stage B

- Added structured Panel `fit_statistics_` with parameter-based within/between/overall R², adjusted R², and classical model F statistics while preserving Stage-A inference and legacy df/R² attributes.
- Added classical pooling F, one-way entity Breusch-Pagan LM (including Baltagi-Li unbalanced panels), and one-way classical FE-vs-RE Hausman with explicit applicability diagnostics.
- Added NumPy/CuPy/Torch coverage, formula-row alignment, maintained Torch 2.0 CPU tests, executable linearmodels 7.0 definition alignment, and an exact-head physical GPU acceptance runner that rechecks coefficient inference as well as Stage-B diagnostics.

### PR #121 — CuPy inverse-quantile LUT correctness

- Fixed CuPy `betaincinv` and `gammaincinv` LUT cache tuple ordering so inverse quantiles no longer collapse to boundary values and downstream confidence intervals retain their correct width.
- Added maintained regression coverage for public CuPy Student-t, Beta, F, Gamma, and chi-square PPF/ISF paths, LUT/native-fallback boundaries, legacy inverse-quantile aliases, and Panel inference consumers.
- Validated the unchanged two-line numerical fix on Tesla P100 with Python 3.9.16 and CuPy 13.6.0: the original `t_{0.975,45}` failure now agrees with SciPy within `4.04e-09`, all expanded inverse-distribution checks pass, and the formerly zero-width Panel intervals match the reference.

## 2026-08-07

### PR #119 — Panel Tier-1 shared framework Stage A

- Added an internal `BasePanelModel`, shared panel index/balance metadata, and structured diagnostic/fit-stat result substrate for the later Tier-1 diagnostics stages without adding new public diagnostics.
- Centralized the existing residual-based panel OLS covariance dispatch while preserving each estimator's current nonrobust, HC1, clustered, and HAC normalization/df conventions; Fama-MacBeth keeps its distinct beta-series covariance.
- Migrated `PanelOLS`, `RandomEffects`, `PooledOLS`, `BetweenOLS`, `FirstDifferenceOLS`, and `FamaMacBeth` to the shared lifecycle where statistically valid, while preserving formula behavior, prediction/summary contracts, fixed-effect recovery, Swamy-Arora GLS, and backend-specific output semantics.
- Added pre-refactor golden regression coverage plus maintained Torch 2.0 CPU coverage for shared panel metadata/covariance/inference paths. Stage B diagnostics and Stage C covariance expansion remain pending under Issue #93.

### PR #116 — Torch LogisticRegressionCV strict-CUDA repair

- Fixed the mixed-precision Torch strict-CUDA `LogisticRegressionCV` failure by allocating batched IRLS parameters and ridge diagonals in the active CV working dtype and keeping candidate path outputs backend-native through validation scoring.
- Added regression coverage for float32/float64 CV, weighted and unweighted fitting, intercept/no-intercept paths, and the full CV selector, plus a Python 3.9 + Torch 2.0 CPU CI gate so optional-Torch coverage cannot silently skip.
- Validated the unchanged numerical implementation head `e6e4846b06604ed53e65fc9afd9054bd5777098f` on Tesla P100 with PyTorch 2.0.0+cu117/CUDA 11.7 and CuPy 13.6.0: all 18 statgpu canonical CV backend runs succeeded without CPU fallback, including `LogisticRegressionCV` on NumPy, CuPy, and Torch.

## 0.2.4 — 2026-08-06

### Logistic regression and GLM correctness

- Corrected arbitrary-link Binomial IRLS Fisher weights, working responses, line-search objectives, backend-native warm starts, and quadratic-penalty validation.
- Hardened direct `LogisticRegression` response/control validation, transactional refits, convergence reporting, integer prediction dtype, single-column response handling, and finite decision thresholds.
- Unified fitted logistic likelihood diagnostics across NumPy, CuPy, and Torch with the registered numerically stable `LogisticLoss` objective; likelihood, AIC, BIC, pseudo-R², and convergence remain independent of covariance inference.
- Kept confusion-matrix and hard classification metrics available for one-class targets while preserving explicit class-support requirements for ROC-AUC and average precision.
- Kept CuPy/Torch analytic weights device-native and corrected weighted IRLS curvature, likelihood, dispersion, and sandwich-inference semantics.
- Standardized GLM analytic-weight behavior across ridge scaling, line search, pseudo-loglikelihood, information criteria, dispersion, and covariance; global weight rescaling leaves estimates and diagnostics unchanged.
- Added backend-native response-domain, finite-value, real-valued, shape, and length validation for scalar GLMs, including penalized and cross-validated entry points.
- Aligned formula sample weights only after Patsy missing-row filtering and corrected weighted Gaussian FISTA centering.

### Cross-validation, inference, and estimator contracts

- Made `RidgeCV`, `ElasticNetCV`, and `LogisticRegressionCV` fits failure-safe: stale state is cleared before fitting and selected parameters are published only after the final full-data refit succeeds.
- Preserved explicit Torch/CuPy requests and pinned `device="auto"` final refits to the backend selected during cross-validation.
- Updated Logistic and Elastic Net default regularization grids to incorporate analytic weights and satisfy integer-weight row-replication equivalence.
- Preserved declared validation losses and analytic weights in penalized CV; programming, shape, CUDA OOM, and device errors are no longer converted into candidate `NaN` values or unrelated MSE fallback.
- Completed the standalone `ElasticNet` and final-refit `ElasticNetCV` inference contract across NumPy, CuPy, and Torch.
- Corrected public ElasticNet/Ridge scaling documentation: under the shared average-loss convention, `ElasticNet(alpha, l1_ratio=0)` matches `Ridge(alpha)`.
- Made public estimator finite-input guards, cloning, sklearn tags, nested `set_params`, and fitted-state invalidation transactional, including legacy scikit-learn clone identity checks.

### Solver and backend safety

- Corrected the executable loss/penalty/solver matrix so Newton, L-BFGS, and L-BFGS-B reject unsupported non-smooth penalties rather than optimizing only the smooth component.
- Removed the incorrect Euclidean-prox Newton shortcut. Smooth L2/no-penalty objectives retain Newton updates; non-smooth proximal-Newton requests delegate visibly to backend-native FISTA until a Hessian-metric proximal solver exists.
- Narrowed Armijo, linear-solve, alpha-grid, and inference fallbacks to recognized numeric or rank failures; CUDA OOM, device, index, contract, and unrelated runtime failures propagate.
- Normalized warm starts for FISTA, Newton-family, L-BFGS-family, L-BFGS-B, and ADMM solvers to the preprocessed design backend, device, and dtype.
- Completed ADMM's legitimate Cholesky fallback and hardened L-BFGS-B feasible directions, backend-native bounds, and NaN-bound validation.
- Added centralized, observable Torch compilation policy: eager remains the default for unset, `auto`, and `disable`; `default` and `reduce-overhead` are explicit opt-ins, and only the known CUDA Graph output-lifecycle failure becomes a permanent eager fallback.
- Removed the package-initialization cycle between `statgpu.glm_core` and the Cox loss export by lazily exposing `CoxPartialLikelihoodLoss`; fresh-interpreter imports no longer depend on importing `LogisticRegression` first.

### Documentation, testing, and release preparation
- Reconciled the English and Chinese LogisticRegression, ElasticNet, cross-validation, solver-algorithm, and solver/penalty documentation with the maintained implementation.
- Removed unsupported universal GPU speedup, backend-threshold, and coefficient-tolerance claims; performance guidance now requires workload-specific benchmarking.
- Documented ownership boundaries between maintained pytest coverage and manual physical-GPU diagnostics.
- Bumped package metadata to `0.2.4` and added the authoritative GitHub Release document at `.github/releases/v0.2.4.md`.

### Validation

- The final PR #87 implementation head passed the complete CPU suite with 2239 passed and 719 skipped, static and documentation contracts, Python 3.9–3.12 regression jobs, scikit-learn 1.2.2/1.3.2/latest compatibility, and release-package validation.
- Physical NVIDIA validation passed on the unchanged numerical implementation: RTX 4090 with PyTorch 2.8.0+cu128 passed the selected compile/CUDA Graph matrix 9/9 and runtime assertions; Tesla P100 with CuPy 13.6.0 passed the corresponding runtime assertions.
- The focused release PR changes version metadata and release-facing documentation only; all exact release-head hosted gates must pass before creating tag `v0.2.4`.

## 0.2.3 — 2026-08-04

### Added
- Completed CoxPH Phase 1 with Breslow, Efron, and Exact ties; delayed-entry and `(start, stop]` counting-process data; shared-coefficient stratification; subject identifiers; and `Surv(start, stop, event)` formula input.
- Added shared NumPy, CuPy, and Torch-CUDA risk-set primitives for Cox objectives, gradients, information matrices, and baseline estimation, including backend-native dynamic programming for Exact ties.
- Extended `CoxPHCV` held-out partial likelihood to all supported tie methods, delayed entry, start-stop rows, strata, and subject-grouped folds.

### Changed
- Hardened Cox inference, numerical stability, formula NA alignment, singular-information handling, CV cache identity, fold eligibility, selected-penalty refitting, and failed-fit state resets.
- Hardened L1, L2, Elastic Net, SCAD, and MCP penalized Cox estimation; removed the unidentified intercept; corrected Cox-specific warm starts; and made Torch Efron value, gradient, and Hessian paths native.
- Standardized public Group Lasso and Adaptive Group Lasso behavior through the generic loss-gradient and exact group-proximal path across supported backends.
- Made requested CoxPHCV two-stage and successive-halving controls execute one explicit exhaustive full-precision candidate pass, avoiding repeated complete-grid fitting while preserving deterministic selection semantics.
- Made one-shot `CoxPHCV.cv_splits` iterators reusable across repeated fit, scikit-learn clone, parameter reconstruction, and pickle.

### Validation
- Hosted workflow #960 passed on the final reviewed head `f05a44ad363b46612e956e137e2f00d040765acb`: documentation, static, full CPU, and Python 3.9–3.12 regression jobs all passed; the complete CPU suite reported 1881 passed and 662 skipped.
- The final exact-head physical-GPU promotion artifact is published at https://gist.github.com/TheHiddenObserver/afdcad86a243e68a918d852b92e984a4. It records schema 3, 134/134 passing checks, zero child and nested return codes, empty gate-failure arrays, clean source state before and after execution, and SHA-256 `bd4058450def691dd29e9d78853534016c6da70c33192a97dc312d95cbe5d76d`.
- Added release-package validation that checks version consistency, builds the pure-Python wheel and sdist, runs `twine check`, validates artifact contents, clean-installs the sdist on Ubuntu, and clean-installs the same wheel on Ubuntu, Windows, and macOS.

### Packaging and release publication
- Bumped the package version to `0.2.3` in `pyproject.toml` and `statgpu/__init__.py`.
- The official wheel remains a universal `py3-none-any` artifact built with `STATGPU_NO_EXT=1`; optional Cython sources remain available in the sdist.
- Added the authoritative GitHub Release document at `.github/releases/v0.2.3.md`, a release-note completeness gate, and tag automation that publishes that file as the GitHub Release body after the PyPI job succeeds.

## Earlier history

Entries through 2026-07-27 are retained in
[`CHANGELOG-history-through-2026-07-27.md`](CHANGELOG-history-through-2026-07-27.md).
