# Benchmark dashboard and results

> Language: English<br>
> Last updated: 2026-12-26<br>
> Switch: [Chinese](../../cn/guides/benchmarks.md)

## Explore the results

- [Open the interactive dashboard](statgpu_benchmark_dashboard.md#open-dashboard)
- [Understand filters, charts, metrics, and provenance](statgpu_benchmark_dashboard.md)
- [Compare workloads and reproduce measurements](../benchmarks.md)
- [Plan and audit seven-suite qualification campaigns](benchmark-qualification.md)

Start by selecting an environment and model family, then narrow the method, solver, scale, and backend. Use **Metric scope** to distinguish Fit, CV, Inference, Prediction, Selection, and Operation. Only metric groups present in the selected records appear in the detail panels; a missing panel is not a zero result or a claim that the library lacks that capability.

The dashboard includes cross-validation records. The **Cross-validation** panel shows the available CV evaluation, final-refit and total timings, selected parameters, scores, convergence information, and reasons for unsuccessful or unavailable runs. Read the status and scoring direction before comparing values.

## Coverage and data sources

On the documentation website, the following links open the generated JSON
files: `source_inventory.json`, `parse_report.json`, and `benchmark_data.json`.
On GitHub, they open instructions for generating and inspecting the same
files from a source checkout.

When building the website from source, generate the JSON bundle before running
the site build; the site build does not generate benchmark data automatically.
See the [production build instructions](../../../frontend/README.md#production-build-and-staleness)
for prerequisites, data generation, and preview commands.

The dashboard uses benchmark sources dated **2026-06-01 or later**. For current coverage and counts, use the deployed [source inventory](statgpu_benchmark_dashboard.md#source-inventory), [parse report](statgpu_benchmark_dashboard.md#parse-report), and [normalized results](statgpu_benchmark_dashboard.md#normalized-results). Source counts, run counts, and model-registry entries are different quantities; filtered views can be smaller than the whole bundle.

Available records span GLM and penalized GLM, linear models, robust and quantile regression, survival, unsupervised learning, ordered models, nonparametric methods, panel models, covariance estimation, and ANOVA. Coverage varies by method, metric, scale, and backend. The Feature Selection category has no eligible structured source in this bundle. April 2026 ElasticNet, LassoCV, comprehensive-validation, Cox package-comparison, and knockoff results are outside the dashboard's date policy. A rounded distribution-report summary without raw timing and precision records is also excluded.

## Read comparisons carefully

- Match the environment, workload, objective, solver, dtype, and timing scope. Fit-plus-inference and complete CV timings are not fit-only timings.
- A speedup above one is faster than its stated reference; below one is slower. Runner-reported and computed ratios have different provenance.
- Correctness-only records do not provide timing or speedup. Missing values are not zero.
- A historical measurement describes its recorded source and environment; it does not automatically describe the current release or your hardware.

For example, the [post-selection OLS inference benchmark](../../../dev/benchmarks/benchmark_lasso_inference_gpu_vs_cpu.py) measures the complete fit-plus-inference operation on NumPy CPU and CuPy CUDA, including coefficient and inference comparisons. It is not an inference-only speedup measurement; `device` selects the hardware, while `inference_method="post_selection_ols"` selects the statistical procedure.

Contributor workflows are in the [dashboard maintenance guide](../../../frontend/docs/benchmark-dashboard-maintenance.md).

## Inspecting local diagnostic benchmark data

The dashboard's **Local benchmark update preview** opens an exported
`preview_data.json` locally in your browser without uploading the file or
replacing the recorded canonical dataset. It retains every planned job's status
(including blocked or not-run jobs) and displays the recorded timing scope,
statistic, raw values, and source pointers. A classification row with `p=0`
indicates that a feature dimension does not apply rather than a one-feature
workload.

The browser displays the validation status recorded in the file without
re-verifying the artifact digest or rerunning numerical validators. Operator
statements about exclusive GPU use are displayed separately from machine
verification. Diagnostic timings never generate speedups or update the
fastest-GPU-speedup summary. Missing timings are not zero, and unknown-scope
timings are not relabelled as fit-only measurements. Existing Schema v1.1 data
remains readable; Schema v1.2 represents non-fit timings through explicit
`operation_timing` records.
