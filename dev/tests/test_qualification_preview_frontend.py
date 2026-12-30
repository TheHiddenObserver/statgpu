"""Synthetic diagnostic exporter/parser contracts. No numerical/GPU workload."""
import copy
import hashlib
import json
import os
from pathlib import Path

import pytest

from dev.benchmarks.export_qualification_preview import build_bundle, build_external_manifest, main
from dev.benchmarks.frontend_data.parsers.qualification_preview import parse_qualification_preview
from dev.benchmarks.frontend_data.registry import PARSER_FUNCTIONS


def preview():
    return {"schema_version": "statgpu-benchmark-update-preview-v1", "performance_eligible": False,
            "canonical_dashboard_ready": False, "comparisons": [],
            "exclusivity": {"machine_verified": False, "operator_attestation": None},
            "records": [{"record_id": "raw-sample-record", "campaign_id": "campaign", "job_id": "job",
                "suite_or_lane": "model-families", "raw_path": "raw.json", "raw_sha256": "b" * 64,
                "raw_pointer": "/results/0/timing/raw_seconds", "row_pointer": "/results/0",
                "summary_seconds": .25, "statistic": "median_of_recorded_samples", "sample_count": 3,
                "timing_scope": "predict-only-public-api", "configuration": {"seed": 17},
                "context": {"case": "ols", "backend": "numpy", "problem": {"n": 20, "p": 2, "seed": 17}},
                "environment": {"environment_id": "synthetic"}, "source_commit": "a" * 40,
                "source_fingerprint": "b" * 64, "validation_status": "validated_diagnostic",
                "correctness_status": "complete", "evidence_errors": [], "raw_performance_eligible": None,
                "performance_eligible": False, "canonical_dashboard_ready": False,
                "cpu_thread_profile": {"requested_cap": 4, "observed_pool_threads": [1, 1], "cap_verified": True}}]}


def save(path, document):
    data = copy.deepcopy(document)
    data.pop("export_sha256", None)
    data["export_sha256"] = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    path.write_text(json.dumps(data))
    return path


def test_adapter_registered_without_canonical_source_registration():
    assert PARSER_FUNCTIONS["qualification_preview"] is parse_qualification_preview


def test_explicit_operation_scope_no_fabricated_fit_or_speedup(tmp_path):
    result = build_bundle(save(tmp_path / "preview.json", preview()))
    data = result["benchmark_data"]
    assert data["schema_version"] == "1.2.0"
    row = data["runs"][0]
    assert set(row["metrics"]) == {"operation_timing"}
    assert row["metrics"]["operation_timing"]["scope"] == "predict-only-public-api"
    assert row["metrics"]["operation_timing"]["duration_ms"] == 250
    assert row["evidence"]["performance_eligible"] is False
    assert result["source_inventory"]["registered_sources"] == 0
    assert result["source_inventory"]["not_canonical_ready_sources"] == 1


@pytest.mark.parametrize("change,reason", [
    (lambda r: r.update(timing_scope=None), "TIMING_SCOPE_NOT_RECORDED"),
    (lambda r: r.update(validation_status="withheld"), "CORRECTNESS_OR_EVIDENCE_NOT_QUALIFIED"),
    (lambda r: r.update(summary_seconds=0), "NO_POSITIVE_REPRESENTABLE_TIMING"),
    (lambda r: r["context"]["problem"].pop("p"), "MISSING_OR_UNSUPPORTED_FEATURE_DIMENSION"),
    (lambda r: r["context"].update(backend="unknown"), "UNRESOLVED_MEASURED_BACKEND"),
])
def test_unsupported_records_have_explicit_reason(tmp_path, change, reason):
    doc = preview(); change(doc["records"][0])
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    assert bundle["benchmark_data"]["runs"] == []
    assert bundle["parse_report"]["issues"][0]["code"] == reason


def test_classification_zero_features_is_explicitly_not_applicable(tmp_path):
    doc = preview(); row = doc["records"][0]
    row["suite_or_lane"] = "classification-metrics"; row["context"]["problem"].pop("p")
    result = build_bundle(save(tmp_path / "preview.json", doc))["benchmark_data"]["runs"][0]
    assert result["scale"]["n_features"] == 0
    assert result["scale"]["feature_dimension_kind"] == "not_applicable"


def test_raw_summary_not_double_counted_as_independent_measurement(tmp_path):
    doc = preview(); row = copy.deepcopy(doc["records"][0]); row.pop("sample_count")
    row.update(record_id="summary-record", raw_pointer="/results/0/timing/median_seconds", statistic="recorded_scalar:median_seconds")
    doc["records"].append(row)
    result = build_bundle(save(tmp_path / "preview.json", doc))
    assert len(result["benchmark_data"]["runs"]) == 1
    assert result["parse_report"]["issues"][0]["code"] == "SUMMARY_ALIAS_OF_RETAINED_RAW_SAMPLES"


def test_distinct_cold_scalar_is_not_removed_as_summary_alias(tmp_path):
    doc = preview(); row = copy.deepcopy(doc["records"][0]); row.pop("sample_count")
    row.update(record_id="cold-record", raw_pointer="/results/0/timing/cold_ms", statistic="recorded_scalar:cold_ms", summary_seconds=.6)
    doc["records"].append(row)
    result = build_bundle(save(tmp_path / "preview.json", doc))
    assert len(result["benchmark_data"]["runs"]) == 2


def test_operator_attestation_never_changes_canonical_qualification(tmp_path):
    doc = preview(); doc["records"][0]["operator_attestation"] = {"kind": "operator_attested", "machine_verified": False}
    row = build_bundle(save(tmp_path / "preview.json", doc))["benchmark_data"]["runs"][0]
    assert row["evidence"]["qualification"] == "diagnostic_only"
    assert row["evidence"]["machine_verified_exclusivity"] is False
    assert row["evidence"]["operator_attestation"]["kind"] == "operator_attested"


def test_unbound_operator_statement_not_applied_to_historical_rows(tmp_path):
    doc = preview(); doc["exclusivity"]["operator_attestation"] = {"kind": "operator_attested", "machine_verified": False}
    row = build_bundle(save(tmp_path / "preview.json", doc))["benchmark_data"]["runs"][0]
    assert "operator_attestation" not in row["evidence"]


@pytest.mark.parametrize("context,reason", [
    ({"framework": "sklearn"}, "EXTERNAL_FRAMEWORK_REQUIRES_EXPLICIT_ADAPTER"),
    ({"backend": {"requested": "cupy", "executed": "numpy"}}, "CONTRADICTORY_MEASURED_BACKEND"),
])
def test_no_reference_or_backend_relabeling(tmp_path, context, reason):
    doc = preview(); doc["records"][0]["context"].update(context)
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    assert bundle["benchmark_data"]["runs"] == []
    assert bundle["parse_report"]["issues"][0]["code"] == reason


def test_external_manifest_runs_existing_strict_generator(tmp_path):
    from dev.benchmarks.generate_benchmark_data import generate, validate_output, validate_against_schema
    from dev.benchmarks.frontend_data.cli import validate_semantic
    path = save(tmp_path / "preview.json", preview())
    bundle = build_bundle(path)
    manifest = build_external_manifest(path, bundle, "2026-10-25")
    result, report, inventory = generate(tmp_path, deterministic=True, manifest=manifest, strict_sources=True)
    assert result["schema_version"] == "1.2.0"
    assert len(result["runs"]) == 1
    assert validate_output(result) + validate_against_schema(result) + validate_semantic(result, manifest, True) == []
    assert result["runs"][0]["evidence"]["performance_eligible"] is False
    assert inventory["inventory_version"] == "2.0"
    assert inventory["eligible_sources"] == 0
    assert inventory["not_canonical_ready_sources"] == 1
    assert result["meta"]["generation_id"] == report["generation_id"] == inventory["generation_id"]


def _same_basename_manifests(tmp_path, *, cv=False):
    manifests = []
    for index in range(2):
        folder = tmp_path / ("campaign-%d" % index)
        folder.mkdir()
        doc = cv_preview(phase=bool(index)) if cv else preview()
        for row in doc["records"]:
            row.update(campaign_id="campaign-%d" % index, job_id="job-%d" % index)
            if not cv:
                row["summary_seconds"] = (index + 1) / 4
        path = save(folder / "preview_data.json", doc)
        manifests.append(build_external_manifest(path, build_bundle(path), "2026-10-%d" % (24 + index)))
    return manifests


def _merge_manifests(manifests):
    merged = copy.deepcopy(manifests[0])
    for manifest in manifests[1:]:
        merged["sources"].extend(copy.deepcopy(manifest["sources"]))
        merged["comparisons"].update(manifest["comparisons"])
        merged["environments"].update(manifest["environments"])
    merged["catalog_total"] = len(merged["sources"])
    return merged


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("path_form", ["absolute", "repo_relative", "normalized_relative"])
@pytest.mark.parametrize("cv", [False, True])
def test_same_basename_sources_retain_exact_batch_provenance(tmp_path, reverse, path_form, cv):
    from dev.benchmarks.generate_benchmark_data import generate, validate_output, validate_against_schema
    from dev.benchmarks.frontend_data.cli import validate_semantic

    manifests = _same_basename_manifests(tmp_path, cv=cv)
    expected = {}
    # Separate external manifests remain independently reusable, including CV
    # shards with their own alias groups and per-record environment identities.
    for manifest in manifests + manifests[:1]:
        result, _, _ = generate(tmp_path, deterministic=True, manifest=manifest, strict_sources=True)
        row = result["runs"][0]
        expected[row["benchmark_session_id"]] = row
    if reverse:
        manifests.reverse()
    merged = _merge_manifests(manifests)
    repo_root = Path(__file__).resolve().parents[2]
    for source in merged["sources"]:
        if path_form != "absolute":
            relative = Path(os.path.relpath(source["path"], repo_root))
            if path_form == "normalized_relative":
                relative = relative.parent / ".." / relative.parent.name / relative.name
            source["path"] = str(relative)
    original = copy.deepcopy(merged)
    result, report, inventory = generate(tmp_path, deterministic=True, manifest=merged, strict_sources=True)

    assert merged == original
    assert validate_output(result) + validate_against_schema(result) + validate_semantic(result, merged, True) == []
    assert len(result["runs"]) == 2
    assert report["files_parsed"] == 2
    assert inventory["parsed_registered_sources"] == 2
    for row in result["runs"]:
        # Full row equality protects source ID/path/hash/date/comparison plus
        # durations, sessions, environments, raw pointers and display names.
        assert row == expected[row["benchmark_session_id"]]
        assert row["source"]["file"] == "preview_data.json"
        assert row["metrics"]["operation_timing"]["source_file"] == "preview_data.json"
        if not cv:
            index = int(row["benchmark_session_id"].rsplit("-", 1)[1])
            assert row["metrics"]["operation_timing"]["duration_ms"] == (index + 1) * 250
    again = generate(tmp_path, deterministic=True, manifest=merged, strict_sources=True)
    assert (result, report, inventory) == again


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("duplicate", ["identical", "source_id", "path", "normalized_path", "symlink_path"])
def test_repeated_manifest_source_is_rejected_not_overwritten(tmp_path, strict, duplicate):
    from dev.benchmarks.generate_benchmark_data import generate

    merged = _merge_manifests(_same_basename_manifests(tmp_path))
    first, second = merged["sources"]
    if duplicate == "identical":
        merged["sources"][1] = copy.deepcopy(first)
    elif duplicate == "source_id":
        second["source_id"] = first["source_id"]
    else:
        path = Path(first["path"])
        if duplicate == "normalized_path":
            path = path.parent / ".." / path.parent.name / path.name
            path = Path(os.path.relpath(path, Path(__file__).resolve().parents[2]))
        elif duplicate == "symlink_path":
            alias = tmp_path / "alias.json"
            alias.symlink_to(path)
            path = alias
        second["path"] = str(path)
    reason = "source_id" if duplicate in ("identical", "source_id") else "source path"
    with pytest.raises(ValueError, match="Duplicate manifest " + reason):
        generate(tmp_path, deterministic=True, manifest=merged, strict_sources=strict)


@pytest.mark.parametrize("binding", ["ambiguous", "missing", "missing_full_path"])
def test_direct_canonical_injection_rejects_unbound_sources(tmp_path, binding):
    from dev.benchmarks.frontend_data.cli import _inject_canonical_fields

    manifests = _same_basename_manifests(tmp_path)
    merged = _merge_manifests(manifests)
    row = build_bundle(manifests[0]["sources"][0]["path"])["benchmark_data"]["runs"][0]
    row["source"].pop("original_path")
    if binding == "missing":
        row["source"]["file"] = "unregistered.json"
    elif binding == "missing_full_path":
        row["source"]["original_path"] = str(tmp_path / "unregistered" / "preview_data.json")
    reason = "Ambiguous" if binding == "ambiguous" else "Missing"
    original = copy.deepcopy(row)
    with pytest.raises(ValueError, match=reason + " manifest source binding"):
        _inject_canonical_fields([row], merged, tmp_path)
    assert row == original


@pytest.mark.parametrize("binding", ["basename", "original_basename", "absolute", "normalized_relative"])
def test_direct_canonical_injection_preserves_unique_legacy_binding(tmp_path, binding):
    from dev.benchmarks.frontend_data.cli import _inject_canonical_fields

    manifests = _same_basename_manifests(tmp_path)
    manifest = manifests[0]
    source = manifest["sources"][0]
    row = build_bundle(source["path"])["benchmark_data"]["runs"][0]
    if binding in ("basename", "original_basename"):
        row["source"].pop("original_path")
        if binding == "original_basename":
            source["original_path"] = "results/original-preview.json"
            row["source"]["file"] = "original-preview.json"
    else:
        manifest = _merge_manifests(manifests)
        if binding == "normalized_relative":
            path = Path(source["path"])
            path = path.parent / ".." / path.parent.name / path.name
            row["source"]["original_path"] = os.path.relpath(path, Path(__file__).resolve().parents[2])
    _inject_canonical_fields([row], manifest, tmp_path)
    assert row["source"]["source_id"] == source["source_id"]
    assert row["source"]["original_path"] == source["original_path"]
    assert row["source"]["sha256"] == source["sha256"]
    assert row["source"]["date"] == source["source_date"]
    assert row["comparison_id"] == source["comparison_id"]


def test_environment_and_thread_profiles_remain_separate(tmp_path):
    doc = preview(); row = copy.deepcopy(doc["records"][0]); row.update(record_id="other", job_id="other-job")
    row["cpu_thread_profile"]["requested_cap"] = 8; doc["records"].append(row)
    rows = build_bundle(save(tmp_path / "preview.json", doc))["benchmark_data"]["runs"]
    assert rows[0]["env_id"] != rows[1]["env_id"]


def test_tamper_or_eligibility_promotion_rejected(tmp_path):
    path = save(tmp_path / "preview.json", preview())
    doc = json.loads(path.read_text()); doc["records"][0]["summary_seconds"] = 1
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="digest mismatch"): build_bundle(path)
    doc = preview(); doc["performance_eligible"] = True
    with pytest.raises(ValueError, match="cannot assert"): build_bundle(save(path, doc))


def test_cli_refuses_existing_output(tmp_path):
    path = save(tmp_path / "preview.json", preview())
    out = tmp_path / "bundle"
    assert main(["--preview", str(path), "--out-dir", str(out)]) == 0
    assert (out / "benchmark_data.json").exists()
    with pytest.raises(SystemExit): main(["--preview", str(path), "--out-dir", str(out)])


def cv_preview(*, phase=False):
    doc = preview()
    template = doc["records"][0]
    template.update(source_schema="statgpu-scoped-cv-candidate-v2", unit="seconds")
    template["context"].update(case={"case_id": "cv-ridge", "model_id": "RidgeCV"},
                               model_id="RidgeCV", instrumented=phase, repeats=3)
    samples = [.1, .3, .2]
    root = "/results/0/case/runs/0" if phase else "/results/0/clean_public_fit"
    if phase:
        template["context"].update(framework="statgpu", timing_kind="cv_diagnostic_stage", timing_phase="cv_evaluation")
        template["timing_scope"] = "profiling overhead included; observed CV and final refit"
        template.pop("sample_count")
        template.update(raw_pointer=root + "/timing/cv_evaluation_ms", unit="milliseconds", raw_value=200,
                        summary_seconds=.2, statistic="recorded_scalar:cv_evaluation_ms")
    else:
        template["context"].update(timing_kind="clean_public_fit", timing_phase="total_fit")
        template.update(raw_pointer=root + "/raw_seconds", raw_value=samples, summary_seconds=.2)
    doc["records"] = [template]
    if not phase:
        summary = copy.deepcopy(template); summary.pop("sample_count")
        summary.update(record_id="median", raw_pointer=root + "/timing/median_seconds", raw_value=.2)
        doc["records"].append(summary)
    for index, value in enumerate(samples):
        row = copy.deepcopy(template); row.pop("sample_count", None)
        row.update(record_id="repeat-%d" % index, unit="milliseconds", raw_value=value * 1000,
                   summary_seconds=value, raw_pointer=root + "/repeat_samples/%d/" % index + ("cv_evaluation_ms" if phase else "total_fit_ms"))
        doc["records"].append(row)
    return doc


@pytest.mark.parametrize("case", [
    {"case_id": "cv-ridge", "model_id": "RidgeCV"},
    {"model_id": "RidgeCV"},
    {"model_name": "RidgeCV"},
])
def test_structured_case_does_not_mask_nested_or_outer_identity(tmp_path, case):
    doc = preview(); doc["records"][0]["context"].update(case=case)
    row = build_bundle(save(tmp_path / "preview.json", doc))["benchmark_data"]["runs"][0]
    assert row["model_id"].endswith(":" + case.get("case_id", "RidgeCV"))


@pytest.mark.parametrize("extra", [{"case_id": "different"}, {"model_id": "different"},
                                  {"identity_conflicts": ["model_id"]}])
def test_conflicting_nested_identity_fails_closed(tmp_path, extra):
    doc = cv_preview(); doc["records"] = doc["records"][:1]
    doc["records"][0]["context"].update(extra)
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    assert not bundle["benchmark_data"]["runs"]
    assert bundle["parse_report"]["issues"][0]["code"] == "CONFLICTING_CASE_IDENTITY"


@pytest.mark.parametrize("phase", [False, True])
def test_cv_cross_parent_aliases_keep_one_observation_aggregate(tmp_path, phase):
    doc = cv_preview(phase=phase)
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    assert len(bundle["benchmark_data"]["runs"]) == 1
    row = bundle["benchmark_data"]["runs"][0]
    assert row["metrics"]["operation_timing"]["duration_ms"] == 200
    assert set(row["metrics"]) == {"operation_timing"}
    assert row["parameters"]["original_context"]["instrumented"] is phase
    assert len(bundle["parse_report"]["issues"]) == len(doc["records"]) - 1
    assert {issue["code"] for issue in bundle["parse_report"]["issues"]} == {"ALIAS_OF_RETAINED_OBSERVATIONS"}
    assert len(json.loads((tmp_path / "preview.json").read_text())["records"]) == len(doc["records"])


@pytest.mark.parametrize("phase", [False, True])
@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_inconsistent_cv_alias_values_never_select_a_preferred_truth(tmp_path, phase, index):
    doc = cv_preview(phase=phase); doc["records"][index]["summary_seconds"] = 9
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    assert not bundle["benchmark_data"]["runs"]
    issues = {issue["message"].split(":", 1)[0]: issue["code"]
              for issue in bundle["parse_report"]["issues"]}
    for row in doc["records"]:
        expected = "INCONSISTENT_TIMING_ALIASES"
        if index == 0:
            expected = "NATIVE_TIMING_MISMATCH" if row is doc["records"][0] else "UNQUALIFIED_TIMING_ALIAS_SOURCE"
        assert issues[row["record_id"]] == expected


def test_inconsistent_generic_summary_is_not_silently_discarded(tmp_path):
    doc = preview(); summary = copy.deepcopy(doc["records"][0]); summary.pop("sample_count")
    summary.update(record_id="summary", raw_pointer="/results/0/timing/median_seconds", summary_seconds=.9)
    doc["records"].append(summary)
    result = build_bundle(save(tmp_path / "preview.json", doc))
    assert not result["benchmark_data"]["runs"]
    assert {issue["code"] for issue in result["parse_report"]["issues"]} == {"INCONSISTENT_TIMING_ALIASES"}


def test_distinct_cv_phases_and_clean_timing_are_not_merged(tmp_path):
    doc = cv_preview(); other = cv_preview(phase=True)
    for row in other["records"]: row["record_id"] += "-phase"
    doc["records"].extend(other["records"])
    for phase in ("final_refit", "total_fit"):
        for row in copy.deepcopy(other["records"]):
            row["record_id"] += "-" + phase
            row["raw_pointer"] = row["raw_pointer"].replace("cv_evaluation_ms", phase + "_ms")
            row["context"]["timing_phase"] = phase
            doc["records"].append(row)
    rows = build_bundle(save(tmp_path / "preview.json", doc))["benchmark_data"]["runs"]
    assert len(rows) == 4
    assert len({(row["parameters"]["original_context"]["timing_kind"], row["parameters"]["original_context"]["timing_phase"]) for row in rows}) == 4
    assert all(row["evidence"]["performance_eligible"] is False for row in rows)


@pytest.mark.parametrize("change", [{"scope": "other-boundary"}, {"instrumented": True},
                                   {"framework": "sklearn"}, {"backend": "torch"}])
def test_alias_group_cannot_cross_scope_framework_or_instrumentation(tmp_path, change):
    doc = preview(); summary = copy.deepcopy(doc["records"][0]); summary.pop("sample_count")
    summary.update(record_id="summary", raw_pointer="/results/0/timing/median_seconds", summary_seconds=8)
    summary["context"].update(change)
    if "scope" in change: summary["timing_scope"] = change["scope"]
    doc["records"].append(summary)
    result = build_bundle(save(tmp_path / "preview.json", doc))
    if change.get("framework") == "sklearn":
        assert len(result["benchmark_data"]["runs"]) == 1
        assert result["parse_report"]["issues"][0]["code"] == "EXTERNAL_FRAMEWORK_REQUIRES_EXPLICIT_ADAPTER"
    else:
        assert len(result["benchmark_data"]["runs"]) == 2
        assert result["parse_report"]["issues"] == []


def test_external_cv_framework_retains_explicit_reason_and_never_inherits_torch(tmp_path):
    doc = cv_preview(phase=True)
    for row in doc["records"]:
        row["context"].update(framework="sklearn", backend=None, requested_backend="torch")
    result = build_bundle(save(tmp_path / "preview.json", doc))
    assert not result["benchmark_data"]["runs"]
    assert {issue["code"] for issue in result["parse_report"]["issues"]} == {"EXTERNAL_FRAMEWORK_REQUIRES_EXPLICIT_ADAPTER"}


@pytest.mark.parametrize("phase", [False, True])
@pytest.mark.parametrize("duration", [0, -1, None])
def test_invalid_cv_canonical_duration_does_not_promote_its_aliases(tmp_path, phase, duration):
    doc = cv_preview(phase=phase); doc["records"][0]["summary_seconds"] = duration
    result = build_bundle(save(tmp_path / "preview.json", doc))
    assert not result["benchmark_data"]["runs"]
    assert "UNVERIFIABLE_TIMING_ALIASES" in {issue["code"] for issue in result["parse_report"]["issues"]}


def test_cv_repeat_only_group_is_not_an_invented_aggregate(tmp_path):
    doc = cv_preview(phase=True); doc["records"].pop(0)
    result = build_bundle(save(tmp_path / "preview.json", doc))
    assert not result["benchmark_data"]["runs"]
    assert {issue["code"] for issue in result["parse_report"]["issues"]} == {"UNVERIFIABLE_TIMING_ALIASES"}


def test_unqualified_cv_canonical_does_not_suppress_then_promote_aliases(tmp_path):
    doc = cv_preview(); doc["records"][0]["validation_status"] = "withheld"
    result = build_bundle(save(tmp_path / "preview.json", doc))
    assert not result["benchmark_data"]["runs"]
    assert "UNQUALIFIED_TIMING_ALIAS_SOURCE" in {issue["code"] for issue in result["parse_report"]["issues"]}


def test_cv_phase_label_is_explicit_without_rewriting_recorded_protocol(tmp_path):
    doc = cv_preview(phase=True)
    row = build_bundle(save(tmp_path / "preview.json", doc))["benchmark_data"]["runs"][0]
    assert row["metrics"]["operation_timing"]["scope"] == doc["records"][0]["timing_scope"] + "; recorded phase: cv_evaluation"
    assert row["parameters"]["original_context"]["timing_phase"] == "cv_evaluation"


@pytest.mark.parametrize("phase", [False, True])
def test_legacy_cv_preview_requires_reexport_instead_of_duplicate_aliases(tmp_path, phase):
    doc = cv_preview(phase=phase)
    for row in doc["records"]:
        row.pop("source_schema"); row["suite_or_lane"] = "six-family-cv"
    result = build_bundle(save(tmp_path / "preview.json", doc))
    assert not result["benchmark_data"]["runs"]
    assert {issue["code"] for issue in result["parse_report"]["issues"]} == {"CV_ALIAS_BINDING_REQUIRES_REEXPORT"}


def test_legacy_unrelated_timing_remains_compatible(tmp_path):
    result = build_bundle(save(tmp_path / "preview.json", preview()))
    assert len(result["benchmark_data"]["runs"]) == 1


@pytest.mark.parametrize("change", [
    lambda row: row["context"]["case"].update(case_id="different-case"),
    lambda row: row["context"]["problem"].update(n=40),
    lambda row: row["context"]["problem"].update(p=4),
])
def test_cv_alias_binding_includes_resolved_case_and_dimensions(tmp_path, change):
    doc = cv_preview(); change(doc["records"][1])
    result = build_bundle(save(tmp_path / "preview.json", doc))
    rows = result["benchmark_data"]["runs"]
    assert len(rows) == 2
    assert rows[0]["case_id"] != rows[1]["case_id"]
    assert not any(issue["message"].startswith("median:") for issue in result["parse_report"]["issues"])


def sklearn_cv_preview():
    doc = cv_preview(phase=True)
    samples = [{"cv_evaluation_ms": value} for value in (100., 300., 200.)]
    external = {"framework": "sklearn", "backend": None, "device": "cpu", "status": "success",
                "timing": {"cv_evaluation_ms": 200.}, "repeat_samples": samples}
    for row in doc["records"]:
        row["suite_or_lane"] = "six-family-cv"
        row["timing_key"] = "cv_evaluation_ms"
        row["row_pointer"] = "/results/0/case"
        row["context"]["scope"] = row["timing_scope"]
        row["context"].update(framework="sklearn", backend=None, status="success", n_samples=20, n_features=2)
        row["context"]["case"].update(runs=[copy.deepcopy(external)], dataset={"n_samples": 20, "n_features": 2})
    record = doc["records"][0]
    doc["jobs"] = [{key: copy.deepcopy(record[key]) for key in
                    ("job_id", "campaign_id", "source_commit", "source_fingerprint", "raw_path", "raw_sha256",
                     "suite_or_lane", "configuration", "cpu_thread_profile", "environment", "validation_status",
                     "correctness_status", "evidence_errors", "performance_eligible", "canonical_dashboard_ready")}]
    doc["campaigns"] = [{key: record[key] for key in ("campaign_id", "source_commit", "source_fingerprint")}]
    return doc


def test_explicit_sklearn_adapter_preserves_external_identity_and_real_aggregate(tmp_path):
    from dev.benchmarks.generate_benchmark_data import generate
    from dev.benchmarks.frontend_data.cli import validate_semantic
    doc = sklearn_cv_preview(); path = save(tmp_path / "preview.json", doc)
    bundle = build_bundle(path)
    assert len(bundle["benchmark_data"]["runs"]) == 1
    row = bundle["benchmark_data"]["runs"][0]
    assert row["framework"] == "sklearn" and row["backend"] is None
    assert row["parameters"]["external_adapter"] == "sklearn-scoped-cv-v2"
    assert row["parameters"]["original_context"] == doc["records"][0]["context"]
    assert row["metrics"]["operation_timing"]["duration_ms"] == 200
    assert row["evidence"]["raw_pointer"] == doc["records"][0]["raw_pointer"]
    assert row["evidence"]["performance_eligible"] is False
    assert {i["code"] for i in bundle["parse_report"]["issues"]} == {"ALIAS_OF_RETAINED_OBSERVATIONS"}
    manifest = build_external_manifest(path, bundle, "2026-10-25")
    assert manifest["frameworks"]["sklearn"]["backend_policy"] == "forbidden"
    data, report, _ = generate(tmp_path, deterministic=True, manifest=manifest, strict_sources=True)
    assert len(data["runs"]) == 1 and data["runs"][0]["framework"] == "sklearn"
    assert validate_semantic(data, manifest, True) == []


@pytest.mark.parametrize("change,reason", [
    (lambda r: r.update(source_schema="unknown"), "CV_ALIAS_BINDING_REQUIRES_REEXPORT"),
    (lambda r: r["context"].update(requested_backend="torch"), "EXTERNAL_ADAPTER_PROVENANCE_MISMATCH"),
    (lambda r: r["context"].update(backend="numpy"), "EXTERNAL_ADAPTER_PROVENANCE_MISMATCH"),
    (lambda r: r["context"]["case"]["runs"][0].update(framework="statgpu"), "EXTERNAL_ADAPTER_PROVENANCE_MISMATCH"),
    (lambda r: r["context"]["case"]["runs"][0].update(device="cuda"), "EXTERNAL_ADAPTER_PROVENANCE_MISMATCH"),
    (lambda r: r["context"]["case"]["runs"][0].update(status="failed"), "EXTERNAL_ADAPTER_PROVENANCE_MISMATCH"),
    (lambda r: r["context"].update(problem={"shape": {"n": 999, "p": 999}}), "EXTERNAL_ADAPTER_PROVENANCE_MISMATCH"),
    (lambda r: r["context"].update(n=999), "EXTERNAL_ADAPTER_PROVENANCE_MISMATCH"),
    (lambda r: r["context"].update(mode="clean"), "EXTERNAL_ADAPTER_PROVENANCE_MISMATCH"),
    (lambda r: r["context"].update(scope_source_pointer="/results/999/protocol/timing_scope"), "EXTERNAL_ADAPTER_PROVENANCE_MISMATCH"),
    (lambda r: r.update(raw_pointer=r["raw_pointer"].replace("/results/0/", "/results/999/")), "EXTERNAL_ADAPTER_PROVENANCE_MISMATCH"),
    (lambda r: r["context"].update(scope="different scope"), "EXTERNAL_ADAPTER_PROVENANCE_MISMATCH"),
    (lambda r: r["context"].update(instrumented=False), "EXTERNAL_ADAPTER_PROVENANCE_MISMATCH"),
    (lambda r: r.update(row_pointer="/results/7/case"), "EXTERNAL_ADAPTER_PROVENANCE_MISMATCH"),
    (lambda r: r.update(source_commit=None), "EXTERNAL_ADAPTER_PROVENANCE_MISMATCH"),
    (lambda r: r.update(raw_sha256="unknown"), "EXTERNAL_ADAPTER_PROVENANCE_MISMATCH"),
    (lambda r: r["context"]["case"]["dataset"].update(n_samples=40), "EXTERNAL_ADAPTER_PROVENANCE_MISMATCH"),
    (lambda r: r["context"].update(timing_phase="final_refit"), "EXTERNAL_ADAPTER_PROVENANCE_MISMATCH"),
    (lambda r: r["context"]["case"]["runs"][0]["timing"].update(cv_evaluation_ms=900), "EXTERNAL_ADAPTER_TIMING_MISMATCH"),
    (lambda r: r["context"]["case"]["runs"][0]["repeat_samples"][1].update(cv_evaluation_ms=-1), "EXTERNAL_ADAPTER_TIMING_MISMATCH"),
    (lambda r: r["context"].update(repeats=2), "EXTERNAL_ADAPTER_TIMING_MISMATCH"),
])
def test_sklearn_adapter_requires_bound_versioned_cpu_evidence(tmp_path, change, reason):
    doc = sklearn_cv_preview()
    for record in doc["records"]: change(record)
    result = build_bundle(save(tmp_path / "preview.json", doc))
    assert result["benchmark_data"]["runs"] == []
    assert {issue["code"] for issue in result["parse_report"]["issues"]} == {reason}


def test_sklearn_pointer_cannot_bind_to_another_framework_run(tmp_path):
    doc = sklearn_cv_preview()
    for row in doc["records"]:
        row["context"]["case"]["runs"].append(dict(row["context"]["case"]["runs"][0], framework="statgpu"))
        row["raw_pointer"] = row["raw_pointer"].replace("/runs/0/", "/runs/1/")
    result = build_bundle(save(tmp_path / "preview.json", doc))
    assert not result["benchmark_data"]["runs"]
    assert {issue["code"] for issue in result["parse_report"]["issues"]} == {"EXTERNAL_ADAPTER_PROVENANCE_MISMATCH"}


@pytest.mark.parametrize("change", [
    lambda d: d.update(jobs=[]),
    lambda d: d["jobs"].append(copy.deepcopy(d["jobs"][0])),
    lambda d: d["campaigns"].append(copy.deepcopy(d["campaigns"][0])),
    lambda d: d["campaigns"][0].update(source_commit="c" * 40),
    lambda d: d["jobs"][0].update(raw_sha256="c" * 64),
    lambda d: d["jobs"][0].update(raw_path="another/raw.json"),
    lambda d: d["jobs"][0].update(campaign_id="other"),
    lambda d: d["jobs"][0].update(cpu_thread_profile={"requested_cap": 8}),
])
def test_external_adapter_rejects_missing_duplicate_or_cross_batch_lineage(tmp_path, change):
    doc = sklearn_cv_preview(); change(doc)
    result = build_bundle(save(tmp_path / "preview.json", doc))
    assert not result["benchmark_data"]["runs"]
    assert {issue["code"] for issue in result["parse_report"]["issues"]} == {"EXTERNAL_ADAPTER_LINEAGE_MISMATCH"}


@pytest.mark.parametrize("dimension", ["n_samples", "n_features"])
@pytest.mark.parametrize("location", ["both", "dataset", "context"])
@pytest.mark.parametrize("invalid", [
    pytest.param("__missing__", id="missing"),
    pytest.param(None, id="null"),
    pytest.param(True, id="bool"),
    pytest.param("numeric_string", id="string"),
    pytest.param("numeric_float", id="float"),
    pytest.param(0, id="zero"),
    pytest.param(-1, id="negative"),
])
def test_sklearn_invalid_dimensions_withhold_only_malformed_record(tmp_path, dimension, location, invalid):
    doc = sklearn_cv_preview()
    malformed = copy.deepcopy(doc["records"][0])
    malformed["record_id"] = "malformed-dimensions"
    context = malformed["context"]
    targets = [context["case"]["dataset"], context] if location == "both" else [
        context["case"]["dataset"] if location == "dataset" else context]
    original = context[dimension]
    for target in targets:
        if invalid == "__missing__":
            target.pop(dimension)
        else:
            target[dimension] = (str(original) if invalid == "numeric_string" else
                                 float(original) if invalid == "numeric_float" else invalid)
    doc["records"].append(malformed)
    result = build_bundle(save(tmp_path / "preview.json", doc))
    assert len(result["benchmark_data"]["runs"]) == 1
    row = result["benchmark_data"]["runs"][0]
    assert row["framework"] == "sklearn" and row["backend"] is None
    assert row["metrics"]["operation_timing"]["duration_ms"] == 200
    assert row["evidence"]["performance_eligible"] is False
    issues = result["parse_report"]["issues"]
    malformed_issues = [issue for issue in issues if issue["message"].startswith("malformed-dimensions:")]
    assert len(malformed_issues) == 1
    assert malformed_issues[0]["code"] == "EXTERNAL_ADAPTER_PROVENANCE_MISMATCH"
    assert sum(issue["code"] == "ALIAS_OF_RETAINED_OBSERVATIONS" for issue in issues) == 3


@pytest.mark.parametrize("metadata,expected_version,invalid", [
    pytest.param({}, None, False, id="missing-packages"),
    pytest.param({"runtime_packages": None}, None, False, id="null-packages"),
    pytest.param({"runtime_packages": []}, None, True, id="list-packages"),
    pytest.param({"runtime_packages": "unknown"}, None, True, id="string-packages"),
    pytest.param({"runtime_packages": {}}, None, False, id="missing-version"),
    pytest.param({"runtime_packages": {"scikit-learn": None}}, None, False, id="null-version"),
    pytest.param({"runtime_packages": {"scikit-learn": []}}, None, True, id="list-version"),
    pytest.param({"runtime_packages": {"scikit-learn": {}}}, None, True, id="object-version"),
    pytest.param({"runtime_packages": {"scikit-learn": 123}}, None, True, id="numeric-version"),
    pytest.param({"runtime_packages": {"scikit-learn": " "}}, None, True, id="blank-version"),
    pytest.param({"runtime_packages": {"scikit-learn": "1.7.2"}}, "1.7.2", False, id="valid-version"),
    pytest.param(None, None, False, id="null-environment"),
    pytest.param([], None, True, id="list-environment"),
    pytest.param("unknown", None, True, id="string-environment"),
])
def test_sklearn_optional_version_metadata_preserves_healthy_neighbors(
        tmp_path, metadata, expected_version, invalid):
    from dev.benchmarks.generate_benchmark_data import generate
    from dev.benchmarks.frontend_data.cli import validate_semantic
    doc = sklearn_cv_preview()
    for record in doc["records"]:
        record["environment"] = copy.deepcopy(metadata)
    doc["jobs"][0]["environment"] = copy.deepcopy(metadata)
    healthy = preview()["records"][0]
    healthy.update(record_id="healthy-statgpu", job_id="healthy-job")
    doc["records"].append(healthy)
    original = copy.deepcopy(doc)
    path = save(tmp_path / "preview.json", doc)
    bundle = build_bundle(path)
    rows = bundle["benchmark_data"]["runs"]
    statgpu = [row for row in rows if row["framework"] == "statgpu"]
    assert len(statgpu) == 1
    assert statgpu[0]["metrics"]["operation_timing"]["duration_ms"] == 250
    external = [row for row in rows if row["framework"] == "sklearn"]
    if invalid:
        assert external == []
        assert len(bundle["parse_report"]["issues"]) == 4
        assert {issue["code"] for issue in bundle["parse_report"]["issues"]} == {
            "EXTERNAL_ADAPTER_VERSION_METADATA_INVALID"}
    else:
        assert len(external) == 1
        assert external[0]["parameters"]["external_adapter_provenance"]["framework_version"] == expected_version
        assert external[0]["metrics"]["operation_timing"]["duration_ms"] == 200
        assert external[0]["parameters"]["original_context"] == doc["records"][0]["context"]
        assert {issue["code"] for issue in bundle["parse_report"]["issues"]} == {
            "ALIAS_OF_RETAINED_OBSERVATIONS"}
    for row in rows:
        assert row["evidence"]["qualification"] == "diagnostic_only"
        assert row["evidence"]["performance_eligible"] is False
        assert row["evidence"]["canonical_dashboard_ready"] is False
        assert row["evidence"]["source_commit"] == "a" * 40
    manifest = build_external_manifest(path, bundle, "2026-10-25")
    data, report, _ = generate(tmp_path, deterministic=True, manifest=manifest, strict_sources=True)
    assert len(data["runs"]) == len(rows)
    assert validate_semantic(data, manifest, True) == []
    assert doc == original


def _external_ingress_neighbors():
    """One independent malformed candidate alongside healthy external/native rows."""
    doc = sklearn_cv_preview()
    malformed = copy.deepcopy(doc["records"][0])
    malformed.update(record_id="malformed-ingress", job_id="other-job", campaign_id="other-campaign")
    job = copy.deepcopy(doc["jobs"][0])
    job.update(job_id="other-job", campaign_id="other-campaign")
    campaign = copy.deepcopy(doc["campaigns"][0])
    campaign["campaign_id"] = "other-campaign"
    healthy = preview()["records"][0]
    healthy.update(record_id="healthy-statgpu", job_id="native-job")
    doc["records"].extend([malformed, healthy])
    doc["jobs"].append(job)
    doc["campaigns"].append(campaign)
    return doc, malformed, job, campaign


def _set_ingress_field(target, field, value):
    if value == "__missing__":
        target.pop(field, None)
    else:
        target[field] = copy.deepcopy(value)


def _check_ingress_neighbors(tmp_path, doc, *, valid=False, strict=False):
    original = copy.deepcopy(doc)
    path = save(tmp_path / "preview.json", doc)
    bundle = build_bundle(path)
    rows = bundle["benchmark_data"]["runs"]
    assert len(rows) == (3 if valid else 2)
    assert sorted(row["framework"] for row in rows) == (["sklearn", "sklearn", "statgpu"] if valid else ["sklearn", "statgpu"])
    assert sorted(row["metrics"]["operation_timing"]["duration_ms"] for row in rows) == ([200, 200, 250] if valid else [200, 250])
    for row in rows:
        assert row["evidence"]["performance_eligible"] is False
        assert row["evidence"]["canonical_dashboard_ready"] is False
        assert row["evidence"]["source_commit"] == "a" * 40
    issues = bundle["parse_report"]["issues"]
    rejected = [item for item in issues if item["message"].startswith("malformed-ingress:")]
    assert len(rejected) == (0 if valid else 1)
    assert sum(item["code"] == "ALIAS_OF_RETAINED_OBSERVATIONS" for item in issues) == 3
    if strict:
        from dev.benchmarks.generate_benchmark_data import generate
        from dev.benchmarks.frontend_data.cli import validate_semantic
        manifest = build_external_manifest(path, bundle, "2026-10-25")
        data, report, _ = generate(tmp_path, deterministic=True, manifest=manifest, strict_sources=True)
        assert len(data["runs"]) == len(rows)
        assert validate_semantic(data, manifest, True) == []
    assert doc == original
    return rejected


_REQUIRED_INGRESS_INVALID = [
    (field, value)
    for field in ("job_id", "campaign_id", "suite_or_lane", "raw_path", "configuration", "cpu_thread_profile")
    for value in (["__missing__", None, True, 17, 1.5, [], {}, "", " "]
                  if field not in ("configuration", "cpu_thread_profile")
                  else ["__missing__", None, True, 17, 1.5, [], "unknown"])
]


@pytest.mark.parametrize("field,value", _REQUIRED_INGRESS_INVALID)
@pytest.mark.parametrize("location", ["record", "job", "both"])
def test_external_required_ingress_shapes_isolate_only_bad_record(tmp_path, field, value, location):
    doc, record, job, campaign = _external_ingress_neighbors()
    for target in ([record, job] if location == "both" else [record if location == "record" else job]):
        _set_ingress_field(target, field, value)
    # Matching campaign metadata must not turn malformed required IDs into valid identity.
    if field == "campaign_id" and location == "both":
        _set_ingress_field(campaign, field, value)
    rejected = _check_ingress_neighbors(tmp_path, doc)
    expected = ("EXTERNAL_ADAPTER_LINEAGE_MISMATCH" if field == "job_id" and location == "job"
                else "EXTERNAL_ADAPTER_REQUIRED_METADATA_INVALID")
    assert rejected[0]["code"] == expected


_CPU_INGRESS_INVALID = (
    [("requested_cap", value) for value in (True, False, 0, -1, 1.5, "1", [], {})]
    + [(field, value) for field in ("observed_pool_threads", "observed_torch_threads")
       for value in (True, False, 0, -1, 1.5, "1", {}, [None], [True], [0], [-1], [1.5], ["1"], [{}], [[]])]
    + [(field, value) for field in ("cap_verified", "all_observed_equal_requested")
       for value in (None, 0, 1, "true", [], {})]
    + [("claim", value) for value in (None, True, 17, [], {})]
)


@pytest.mark.parametrize("field,value", _CPU_INGRESS_INVALID)
@pytest.mark.parametrize("location", ["record", "job", "both"])
def test_external_nested_cpu_ingress_shapes_isolate_only_bad_record(tmp_path, field, value, location):
    doc, record, job, _ = _external_ingress_neighbors()
    for target in ([record, job] if location == "both" else [record if location == "record" else job]):
        _set_ingress_field(target["cpu_thread_profile"], field, value)
    rejected = _check_ingress_neighbors(tmp_path, doc)
    assert rejected[0]["code"] == "EXTERNAL_ADAPTER_REQUIRED_METADATA_INVALID"


@pytest.mark.parametrize("profile", [
    {}, {"requested_cap": None}, {"requested_cap": 1}, {"requested_cap": 8},
    {"observed_pool_threads": None}, {"observed_pool_threads": []}, {"observed_pool_threads": 1},
    {"observed_pool_threads": 8}, {"observed_pool_threads": [1, 4]},
    {"observed_torch_threads": None}, {"observed_torch_threads": []}, {"observed_torch_threads": 1},
    {"observed_torch_threads": [1, 4]}, {"cap_verified": False}, {"cap_verified": True},
    {"all_observed_equal_requested": False}, {"all_observed_equal_requested": True}, {"claim": ""},
    {"requested_cap": 4, "observed_pool_threads": [1, 4], "observed_torch_threads": [2],
     "cap_verified": True, "all_observed_equal_requested": False, "claim": "Recorded pool bounds"},
])
def test_external_supported_cpu_profile_forms_remain_representable(tmp_path, profile):
    doc, record, job, _ = _external_ingress_neighbors()
    record["cpu_thread_profile"] = copy.deepcopy(profile)
    job["cpu_thread_profile"] = copy.deepcopy(profile)
    _check_ingress_neighbors(tmp_path, doc, valid=True, strict=True)


@pytest.mark.parametrize("field,value", [
    *[("statistic", value) for value in (None, True, 17, 1.5, [], {}, "", " ")],
    *[("sample_count", value) for value in (None, True, 0, -1, 1.5, [], {}, "3")],
    *[("raw_performance_eligible", value) for value in (0, 1, 1.5, [], {}, "false")],
])
def test_external_adjacent_output_metadata_isolated_before_bundle_validation(tmp_path, field, value):
    doc, record, _, _ = _external_ingress_neighbors()
    record[field] = copy.deepcopy(value)
    rejected = _check_ingress_neighbors(tmp_path, doc, strict=True)
    assert rejected[0]["code"] == "EXTERNAL_ADAPTER_REQUIRED_METADATA_INVALID"


@pytest.mark.parametrize("field,value", [
    ("statistic", "__missing__"), ("statistic", "recorded_median"),
    ("sample_count", "__missing__"), ("sample_count", 3),
    ("raw_performance_eligible", "__missing__"), ("raw_performance_eligible", None),
    ("raw_performance_eligible", False), ("raw_performance_eligible", True),
])
def test_external_optional_output_metadata_supported_forms(tmp_path, field, value):
    doc, record, _, _ = _external_ingress_neighbors()
    _set_ingress_field(record, field, value)
    _check_ingress_neighbors(tmp_path, doc, valid=True, strict=True)


@pytest.mark.parametrize("field", ["performance_eligible", "canonical_dashboard_ready"])
def test_malformed_external_metadata_cannot_bypass_promotion_guard(tmp_path, field):
    doc, record, _, _ = _external_ingress_neighbors()
    record["cpu_thread_profile"] = None
    record[field] = True
    with pytest.raises(ValueError, match="attempted performance promotion"):
        build_bundle(save(tmp_path / "preview.json", doc))


@pytest.mark.parametrize("value", [None, True, 17, [], {}])
def test_external_invalid_alias_metadata_does_not_crash_healthy_neighbors(tmp_path, value):
    doc, record, _, _ = _external_ingress_neighbors()
    record["timing_key"] = copy.deepcopy(value)
    record["raw_pointer"] = "/results/0/unknown/raw_seconds"
    _check_ingress_neighbors(tmp_path, doc)


@pytest.mark.parametrize("field,value", [("cpu_thread_profile", None), ("statistic", []), ("sample_count", False)])
def test_malformed_external_alias_does_not_poison_retained_healthy_observation(tmp_path, field, value):
    doc = sklearn_cv_preview()
    malformed = copy.deepcopy(doc["records"][0])
    malformed["record_id"] = "malformed-alias"
    malformed[field] = copy.deepcopy(value)
    doc["records"].append(malformed)
    original = copy.deepcopy(doc)
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    rows = bundle["benchmark_data"]["runs"]
    assert len(rows) == 1
    assert rows[0]["framework"] == "sklearn"
    assert rows[0]["metrics"]["operation_timing"]["duration_ms"] == 200
    issues = bundle["parse_report"]["issues"]
    assert sum(item["code"] == "ALIAS_OF_RETAINED_OBSERVATIONS" for item in issues) == 3
    assert [item["code"] for item in issues if item["message"].startswith("malformed-alias:")] == [
        "EXTERNAL_ADAPTER_REQUIRED_METADATA_INVALID"]
    assert doc == original


@pytest.mark.parametrize("field,value,reason", [
    ("cpu_thread_profile", None, "EXTERNAL_ADAPTER_REQUIRED_METADATA_INVALID"),
    ("raw_sha256", "c" * 64, "EXTERNAL_ADAPTER_LINEAGE_MISMATCH"),
    ("raw_value", 10**400, "EXTERNAL_ADAPTER_TIMING_MISMATCH"),
])
def test_rejected_sklearn_repeat_preserves_validated_summary(tmp_path, field, value, reason):
    doc = sklearn_cv_preview()
    repeat = doc["records"][2]
    repeat[field] = value
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    row, = bundle["benchmark_data"]["runs"]
    assert row["metrics"]["operation_timing"]["duration_ms"] == 200
    issues = {issue["message"].split(":", 1)[0]: issue["code"]
              for issue in bundle["parse_report"]["issues"]}
    assert issues == {"repeat-0": "ALIAS_OF_RETAINED_OBSERVATIONS",
                      "repeat-1": reason, "repeat-2": "ALIAS_OF_RETAINED_OBSERVATIONS"}


def test_unbound_sklearn_summary_cannot_hide_matching_summary(tmp_path):
    doc = sklearn_cv_preview()
    duplicate = copy.deepcopy(doc["records"][0])
    duplicate.update(record_id="unbound-summary", raw_sha256="c" * 64)
    doc["records"].insert(0, duplicate)
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    row, = bundle["benchmark_data"]["runs"]
    assert row["metrics"]["operation_timing"]["duration_ms"] == 200
    assert [issue["code"] for issue in bundle["parse_report"]["issues"]
            if issue["message"].startswith("unbound-summary:")] == ["EXTERNAL_ADAPTER_LINEAGE_MISMATCH"]


def test_conflicting_sklearn_repeat_alias_cannot_hide_matching_summary(tmp_path):
    doc = sklearn_cv_preview()
    duplicate = copy.deepcopy(doc["records"][2])
    duplicate.update(record_id="conflicting-repeat", raw_value=400, summary_seconds=0.4)
    duplicate["context"]["case"]["runs"][0]["repeat_samples"][1]["cv_evaluation_ms"] = 400
    doc["records"].append(duplicate)
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    row, = bundle["benchmark_data"]["runs"]
    assert row["metrics"]["operation_timing"]["duration_ms"] == 200
    issues = {issue["message"].split(":", 1)[0]: issue["code"]
              for issue in bundle["parse_report"]["issues"]}
    assert issues.pop("conflicting-repeat") == "INCONSISTENT_TIMING_ALIASES"
    assert len(issues) == 3 and set(issues.values()) == {"ALIAS_OF_RETAINED_OBSERVATIONS"}


def test_sklearn_display_metadata_uses_validated_repeats(tmp_path):
    doc = sklearn_cv_preview()
    for record in doc["records"]:
        record["context"]["case"]["runs"][0]["repeat_samples"][1]["cv_evaluation_ms"] = 400
    doc["records"][2].update(raw_value=400, summary_seconds=0.4)
    doc["records"][0].update(statistic="mean", sample_count=999)
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    row, = bundle["benchmark_data"]["runs"]
    timing = row["metrics"]["operation_timing"]
    assert timing["duration_ms"] == 200
    assert timing["statistic"] == "median_of_recorded_samples"
    assert timing["sample_count"] == 3
    assert timing["quality"] == "measured"


def test_unrepresentable_sklearn_sample_does_not_abort_export(tmp_path):
    doc = sklearn_cv_preview()
    repeat = doc["records"][1]
    repeat["context"]["case"]["runs"][0]["repeat_samples"][0]["cv_evaluation_ms"] = 10**400
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    row, = bundle["benchmark_data"]["runs"]
    assert row["metrics"]["operation_timing"]["duration_ms"] == 200
    assert [issue["code"] for issue in bundle["parse_report"]["issues"]
            if issue["message"].startswith("repeat-0:")] == ["EXTERNAL_ADAPTER_TIMING_MISMATCH"]


def test_export_preserves_torch_and_library_pool_observations(tmp_path):
    doc = preview()
    record = doc["records"][0]
    record["context"]["backend"] = "torch"
    record["cpu_thread_profile"] = {"requested_cap": 1, "observed_pool_threads": [1, 1],
                                    "observed_torch_threads": [4, 4], "cap_verified": False}
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    row, = bundle["benchmark_data"]["runs"]
    assert row["evidence"]["cpu_threads_observed"] == [1, 1]
    assert row["evidence"]["cpu_threads_observed_torch"] == [4, 4]


@pytest.mark.parametrize("conflicting", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_sklearn_source_pointer_cannot_repeat_across_context_aliases(tmp_path, conflicting, reverse):
    from dev.benchmarks.generate_benchmark_data import generate

    doc, independent, job, _ = _external_ingress_neighbors()
    independent["raw_sha256"] = job["raw_sha256"] = "d" * 64
    summary = doc["records"][0]
    duplicate = copy.deepcopy(summary)
    duplicate["record_id"] = "duplicate-pointer"
    duplicate["context"]["case_id"] = duplicate["context"]["case"]["case_id"]
    if conflicting:
        duplicate.update(raw_value=300, summary_seconds=0.3)
        run = duplicate["context"]["case"]["runs"][0]
        run["repeat_samples"][2]["cv_evaluation_ms"] = 500
        run["timing"]["cv_evaluation_ms"] = 300
    doc["records"].append(duplicate)
    if reverse:
        doc["records"].reverse()

    path = save(tmp_path / "preview.json", doc)
    bundle = build_bundle(path)
    rows = bundle["benchmark_data"]["runs"]
    assert sorted((row["framework"], row["metrics"]["operation_timing"]["duration_ms"])
                  for row in rows) == [("sklearn", 200), ("statgpu", 250)]
    issues = {issue["message"].split(":", 1)[0]: issue["code"]
              for issue in bundle["parse_report"]["issues"]}
    expected = "CONFLICTING_RAW_TIMING" if conflicting else "DUPLICATE_RAW_TIMING"
    assert issues[summary["record_id"]] == issues[duplicate["record_id"]] == expected
    manifest = build_external_manifest(path, bundle, "2026-10-25")
    data, _, _ = generate(tmp_path, deterministic=True, manifest=manifest, strict_sources=True)
    assert len(data["runs"]) == 2


def test_sklearn_same_artifact_requires_matching_repeats_across_jobs(tmp_path):
    doc, independent, _, _ = _external_ingress_neighbors()
    independent["context"]["case"]["runs"][0]["repeat_samples"][1]["cv_evaluation_ms"] = 400
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    assert [row["framework"] for row in bundle["benchmark_data"]["runs"]] == ["statgpu"]
    assert sum(issue["code"] == "CONFLICTING_RAW_TIMING"
               for issue in bundle["parse_report"]["issues"]) == 2


@pytest.mark.parametrize("run_index", ["00", "٠"])
def test_noncanonical_sklearn_array_index_cannot_duplicate_summary(tmp_path, run_index):
    doc = sklearn_cv_preview()
    duplicate = copy.deepcopy(doc["records"][0])
    duplicate["record_id"] = "noncanonical-pointer"
    duplicate["raw_pointer"] = duplicate["raw_pointer"].replace("/runs/0/", f"/runs/{run_index}/")
    doc["records"].append(duplicate)
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    row, = bundle["benchmark_data"]["runs"]
    assert row["metrics"]["operation_timing"]["duration_ms"] == 200
    assert [issue["code"] for issue in bundle["parse_report"]["issues"]
            if issue["message"].startswith("noncanonical-pointer:")] == [
                "EXTERNAL_ADAPTER_PROVENANCE_MISMATCH"]


@pytest.mark.parametrize("phase", [False, True])
def test_invalid_native_cv_repeat_index_preserves_sklearn_neighbor(tmp_path, phase):
    doc = sklearn_cv_preview()
    bad = cv_preview(phase=phase)["records"][-1]
    parent, _, field = bad["raw_pointer"].rsplit("/", 2)
    bad.update(record_id="bad-native", raw_pointer=f"{parent}/{'9' * 4500}/{field}")
    doc["records"].append(bad)
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    row, = bundle["benchmark_data"]["runs"]
    assert row["framework"] == "sklearn"
    assert [issue["code"] for issue in bundle["parse_report"]["issues"]
            if issue["message"].startswith("bad-native:")] == ["INVALID_CV_TIMING_POINTER"]


def test_invalid_native_thread_profile_preserves_other_records(tmp_path):
    doc = sklearn_cv_preview()
    good = preview()["records"][0]
    good["record_id"] = "good-native"
    bad = dict(good, record_id="bad-native", cpu_thread_profile=None)
    doc["records"].extend([bad, good])
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    assert sorted(row["framework"] for row in bundle["benchmark_data"]["runs"]) == ["sklearn", "statgpu"]
    assert [issue["code"] for issue in bundle["parse_report"]["issues"]
            if issue["message"].startswith("bad-native:")] == ["INVALID_CPU_THREAD_PROFILE"]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("kind", ["scoped", "scalar", "sample-vector", "clean-cv", "clean-cv-duplicate"])
def test_conflicting_native_timings_are_withheld_in_both_export_paths(tmp_path, reverse, kind):
    from dev.benchmarks.generate_benchmark_data import generate

    doc = sklearn_cv_preview()
    if kind == "scoped" or kind.startswith("clean-cv"):
        native = cv_preview(phase=kind == "scoped")["records"]
    else:
        native = preview()["records"]
    for row in native:
        row["record_id"] = "native-" + row["record_id"]
        row["raw_sha256"] = "d" * 64
        row["job_id"] = "native-job"
    original = native[0]
    if kind == "scalar":
        original.pop("sample_count")
        original.update(raw_pointer="/results/0/timing/final_refit_ms", raw_value=250, unit="milliseconds")
    if kind == "sample-vector":
        original.update(raw_value=[0.1, 0.25, 0.3], unit="seconds")
    duplicate = copy.deepcopy(original)
    duplicate["record_id"] = "conflicting-native"
    duplicate["context"]["dtype"] = "float64"
    if kind == "sample-vector":
        duplicate["raw_value"][0] = 0.2
    elif kind == "clean-cv":
        duplicate.update(raw_value=[0.3, 0.4, 0.5], summary_seconds=0.4)
    elif kind != "clean-cv-duplicate":
        duplicate.update(raw_value=300, summary_seconds=0.3)
    doc["records"].extend([*native, duplicate])
    if reverse:
        doc["records"].reverse()

    path = save(tmp_path / "preview.json", doc)
    bundle = build_bundle(path)
    assert [row["framework"] for row in bundle["benchmark_data"]["runs"]] == ["sklearn"]
    issues = {issue["message"].split(":", 1)[0]: issue["code"]
              for issue in bundle["parse_report"]["issues"]}
    expected = "DUPLICATE_RAW_TIMING" if kind == "clean-cv-duplicate" else "CONFLICTING_RAW_TIMING"
    assert issues[original["record_id"]] == issues[duplicate["record_id"]] == expected
    if kind.startswith("clean-cv"):
        assert issues["native-median"] == "UNQUALIFIED_TIMING_ALIAS_SOURCE"
        assert all(issues[f"native-repeat-{index}"] == "UNQUALIFIED_TIMING_ALIAS_SOURCE" for index in range(3))
    manifest = build_external_manifest(path, bundle, "2026-10-25")
    data, _, _ = generate(tmp_path, deterministic=True, manifest=manifest, strict_sources=True)
    assert [row["framework"] for row in data["runs"]] == ["sklearn"]


@pytest.mark.parametrize("good_values,change", [
    ({"raw_value": 200, "unit": "milliseconds"}, {"summary_seconds": 0.35}),
    ({"raw_value": 0.2, "unit": "seconds"}, {"summary_seconds": 0.35}),
    ({"raw_value": 200, "unit": "milliseconds"}, {"unit": "microseconds"}),
    ({"raw_value": 200, "unit": "milliseconds"}, {"raw_value": None}),
    ({"raw_value": [0.1, 0.2, 0.3], "unit": "seconds", "sample_count": 3}, {"summary_seconds": 0.35}),
    ({"raw_value": [100, 200, 300], "unit": "milliseconds", "sample_count": 3}, {"sample_count": 2}),
])
@pytest.mark.parametrize("scoped", [False, True])
def test_native_raw_timing_mismatch_cannot_hide_consistent_record(tmp_path, scoped, good_values, change):
    from dev.benchmarks.generate_benchmark_data import generate

    doc = cv_preview(phase=True) if scoped else preview()
    good = doc["records"][0]
    good.pop("sample_count", None)
    good.update(summary_seconds=0.2, **good_values)
    bad = dict(good, record_id="inconsistent-native", **change)
    doc["records"] = [bad, good]
    path = save(tmp_path / "preview.json", doc)
    bundle = build_bundle(path)
    row, = bundle["benchmark_data"]["runs"]
    assert row["metrics"]["operation_timing"]["duration_ms"] == 200
    issue, = bundle["parse_report"]["issues"]
    assert issue["code"] == "NATIVE_TIMING_MISMATCH"
    assert issue["message"].startswith("inconsistent-native:")
    manifest = build_external_manifest(path, bundle, "2026-10-25")
    data, _, _ = generate(tmp_path, deterministic=True, manifest=manifest, strict_sources=True)
    row, = data["runs"]
    assert row["metrics"]["operation_timing"]["duration_ms"] == 200


@pytest.mark.parametrize("field,value", [
    ("job_id", None),
    ("campaign_id", []),
    ("suite_or_lane", None),
    ("raw_path", None),
    ("configuration", None),
    ("raw_pointer", None),
    ("row_pointer", None),
    ("timing_key", []),
    ("statistic", False),
    ("sample_count", False),
    ("source_commit", 42),
    ("source_fingerprint", {}),
    ("raw_sha256", []),
    ("raw_performance_eligible", "false"),
])
def test_invalid_native_timing_metadata_isolated_before_aliases(tmp_path, field, value):
    from dev.benchmarks.generate_benchmark_data import generate

    doc = sklearn_cv_preview()
    good = preview()["records"][0]
    good["record_id"] = "good-native"
    bad = dict(good, record_id="bad-native")
    bad[field] = value
    doc["records"].extend([bad, good])
    path = save(tmp_path / "preview.json", doc)
    bundle = build_bundle(path)
    assert sorted(row["framework"] for row in bundle["benchmark_data"]["runs"]) == ["sklearn", "statgpu"]
    issues = {issue["message"].split(":", 1)[0]: issue["code"]
              for issue in bundle["parse_report"]["issues"]}
    assert issues["bad-native"] == "INVALID_NATIVE_TIMING_METADATA"
    assert "good-native" not in issues
    manifest = build_external_manifest(path, bundle, "2026-10-25")
    data, _, _ = generate(tmp_path, deterministic=True, manifest=manifest, strict_sources=True)
    assert sorted(row["framework"] for row in data["runs"]) == ["sklearn", "statgpu"]


def test_legacy_native_timing_without_raw_hash_keeps_job_qualified_provenance(tmp_path):
    doc = preview()
    original = doc["records"][0]
    original.pop("raw_sha256")
    original.pop("cpu_thread_profile")
    original["row_pointer"] = ""
    original["source_commit"] = None
    duplicate = dict(original, record_id="same-job", raw_sha256="d" * 64)
    other_job = dict(original, record_id="other-job", job_id="different-job")
    doc["records"].extend([duplicate, other_job])
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    row, = bundle["benchmark_data"]["runs"]
    assert row["comparison_id"] == "diagnostic:different-job"
    assert row["metrics"]["operation_timing"]["duration_ms"] == 250
    assert {issue["code"] for issue in bundle["parse_report"]["issues"]} == {"DUPLICATE_RAW_TIMING"}


@pytest.mark.parametrize("case,raw_code", [
    ("mismatch-same-summary", "NATIVE_TIMING_MISMATCH"),
    ("mismatch-true-median", "NATIVE_TIMING_MISMATCH"),
    ("bogus-unit-mean", "NATIVE_TIMING_MISMATCH"),
    ("conflicting", "CONFLICTING_RAW_TIMING"),
    ("duplicate", "DUPLICATE_RAW_TIMING"),
    ("unqualified", "CORRECTNESS_OR_EVIDENCE_NOT_QUALIFIED"),
    ("nonpositive-zero", "NO_POSITIVE_REPRESENTABLE_TIMING"),
    ("nonpositive-negative", "NO_POSITIVE_REPRESENTABLE_TIMING"),
    ("nonpositive-none", "NO_POSITIVE_REPRESENTABLE_TIMING"),
    ("missing-sample-count", "NATIVE_TIMING_MISMATCH"),
    ("empty-raw-array", "NO_POSITIVE_REPRESENTABLE_TIMING"),
    ("invalid-cpu-profile", "INVALID_CPU_THREAD_PROFILE"),
    ("invalid-sample-count", "INVALID_NATIVE_TIMING_METADATA"),
    ("ms-overflow", "NO_POSITIVE_REPRESENTABLE_TIMING"),
])
def test_unqualified_generic_raw_withholds_dependent_summaries_without_claiming_retention(tmp_path, case, raw_code):
    from dev.benchmarks.generate_benchmark_data import generate

    doc = preview()
    raw = doc["records"][0]
    raw.update(
        record_id="gen-raw",
        raw_pointer="/results/0/raw_seconds",
        timing_key="raw_seconds",
        sample_count=3,
        unit="seconds",
        raw_value=[0.1, 0.2, 0.3],
        summary_seconds=0.2,
    )
    summary = copy.deepcopy(raw)
    summary.pop("sample_count")
    summary.update(
        record_id="gen-summary",
        raw_pointer="/results/0/median_seconds",
        timing_key="median_seconds",
        raw_value=0.2,
        summary_seconds=0.2,
    )
    records = [raw, summary]
    if case == "mismatch-same-summary":
        raw["summary_seconds"] = 0.5
        summary.update(raw_value=0.5, summary_seconds=0.5)
    elif case == "mismatch-true-median":
        raw["summary_seconds"] = 0.5
    elif case == "bogus-unit-mean":
        raw["unit"] = "microseconds"
        summary.update(raw_pointer="/results/0/mean_seconds", timing_key="mean_seconds")
    elif case == "conflicting":
        conflict = copy.deepcopy(raw)
        conflict.update(record_id="gen-raw-conflict", job_id="job-2", raw_value=[0.4, 0.5, 0.6], summary_seconds=0.5)
        records.append(conflict)
    elif case == "duplicate":
        dup = copy.deepcopy(raw)
        dup["record_id"] = "gen-raw-dup"
        records.append(dup)
    elif case == "unqualified":
        raw.update(validation_status="failed", evidence_errors=["nonconverged"])
    elif case == "nonpositive-zero":
        raw["summary_seconds"] = 0
    elif case == "nonpositive-negative":
        raw["summary_seconds"] = -1
    elif case == "nonpositive-none":
        raw["summary_seconds"] = None
    elif case == "missing-sample-count":
        raw.pop("sample_count")
    elif case == "empty-raw-array":
        raw.update(raw_value=[], sample_count=0)
        raw.pop("summary_seconds")
    elif case == "invalid-cpu-profile":
        raw["cpu_thread_profile"] = None
        summary.update(raw_value=0.9, summary_seconds=0.9)
    elif case == "invalid-sample-count":
        raw["sample_count"] = False
    elif case == "ms-overflow":
        raw.update(raw_value=[1e308], sample_count=1, summary_seconds=1e308)
    doc["records"] = records
    path = save(tmp_path / "preview.json", doc)
    bundle = build_bundle(path)
    assert bundle["benchmark_data"]["runs"] == []
    issues = {issue["message"].split(":", 1)[0]: issue["code"] for issue in bundle["parse_report"]["issues"]}
    assert issues["gen-raw"] == raw_code
    assert issues["gen-summary"] == "UNQUALIFIED_TIMING_ALIAS_SOURCE"
    manifest = build_external_manifest(path, bundle, "2026-10-25")
    data, _, _ = generate(tmp_path, deterministic=True, manifest=manifest, strict_sources=True)
    assert data["runs"] == []


@pytest.mark.parametrize("case,summary_code", [
    ("raw-mismatch", "NATIVE_TIMING_MISMATCH"),
    ("cross-job-conflict", "CONFLICTING_RAW_TIMING"),
    ("unqualified", "CORRECTNESS_OR_EVIDENCE_NOT_QUALIFIED"),
])
def test_corrupted_generic_summary_withholds_raw_and_preserves_summary_code(tmp_path, case, summary_code):
    doc = preview()
    raw = doc["records"][0]
    raw.update(
        record_id="gen-raw",
        raw_pointer="/results/0/raw_seconds",
        timing_key="raw_seconds",
        sample_count=3,
        unit="seconds",
        raw_value=[0.1, 0.2, 0.3],
        summary_seconds=0.2,
    )
    summary = copy.deepcopy(raw)
    summary.pop("sample_count")
    summary.update(
        record_id="gen-summary",
        raw_pointer="/results/0/median_seconds",
        timing_key="median_seconds",
        raw_value=0.2,
        summary_seconds=0.2,
    )
    records = [raw, summary]
    if case == "raw-mismatch":
        summary["raw_value"] = 0.9
    elif case == "cross-job-conflict":
        conflict = copy.deepcopy(summary)
        conflict.update(record_id="gen-summary-job2", job_id="job-2", raw_value=0.9, summary_seconds=0.9)
        records.append(conflict)
    elif case == "unqualified":
        summary.update(validation_status="failed", evidence_errors=["nonconverged"])
    doc["records"] = records
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    assert bundle["benchmark_data"]["runs"] == []
    issues = {issue["message"].split(":", 1)[0]: issue["code"] for issue in bundle["parse_report"]["issues"]}
    assert issues["gen-raw"] == "INCONSISTENT_TIMING_ALIASES"
    assert issues["gen-summary"] == summary_code


@pytest.mark.parametrize("raw_order", [("raw", "samples"), ("samples", "raw")])
def test_conflicting_generic_raw_keys_are_order_independent(tmp_path, raw_order):
    doc = preview()
    raw_a = doc["records"][0]
    raw_a.update(
        record_id="gen-raw-a",
        raw_pointer="/results/0/raw_seconds",
        timing_key="raw_seconds",
        sample_count=3,
        unit="seconds",
        raw_value=[0.1, 0.2, 0.3],
        summary_seconds=0.2,
    )
    raw_b = copy.deepcopy(raw_a)
    raw_b.update(
        record_id="gen-raw-b",
        raw_pointer="/results/0/samples_seconds",
        timing_key="samples_seconds",
        raw_value=[0.4, 0.5, 0.6],
        summary_seconds=0.5,
    )
    med = copy.deepcopy(raw_a)
    med.pop("sample_count")
    med.update(
        record_id="gen-med",
        raw_pointer="/results/0/median_seconds",
        timing_key="median_seconds",
        raw_value=0.2,
        summary_seconds=0.2,
    )
    by_name = {"raw": raw_a, "samples": raw_b}
    doc["records"] = [by_name[raw_order[0]], by_name[raw_order[1]], med]
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    assert bundle["benchmark_data"]["runs"] == []
    issues = {issue["message"].split(":", 1)[0]: issue["code"] for issue in bundle["parse_report"]["issues"]}
    assert issues == {
        "gen-raw-a": "INCONSISTENT_TIMING_ALIASES",
        "gen-raw-b": "INCONSISTENT_TIMING_ALIASES",
        "gen-med": "INCONSISTENT_TIMING_ALIASES",
    }


@pytest.mark.parametrize("case,raw_code,sibling_code", [
    ("empty-raw-array", "NO_POSITIVE_REPRESENTABLE_TIMING", "UNQUALIFIED_TIMING_ALIAS_SOURCE"),
    ("invalid-cpu-profile", "INVALID_CPU_THREAD_PROFILE", "UNQUALIFIED_TIMING_ALIAS_SOURCE"),
    ("ms-overflow", "NO_POSITIVE_REPRESENTABLE_TIMING", "UNVERIFIABLE_TIMING_ALIASES"),
    ("blank-scope", "TIMING_SCOPE_NOT_RECORDED", "UNQUALIFIED_TIMING_ALIAS_SOURCE"),
])
def test_unqualified_or_overflow_cv_canonical_withholds_aliases_without_false_retention(
    tmp_path, case, raw_code, sibling_code
):
    doc = cv_preview(phase=False)
    raw = doc["records"][0]
    if case == "empty-raw-array":
        raw.update(raw_value=[], sample_count=0)
        raw.pop("summary_seconds")
    elif case == "invalid-cpu-profile":
        raw["cpu_thread_profile"] = None
    elif case == "ms-overflow":
        raw.update(raw_value=[1e308], sample_count=1, summary_seconds=1e308)
    elif case == "blank-scope":
        raw["timing_scope"] = "   "
        for row in doc["records"][1:]:
            row["timing_scope"] = "   "
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    assert bundle["benchmark_data"]["runs"] == []
    issues = {issue["message"].split(":", 1)[0]: issue["code"] for issue in bundle["parse_report"]["issues"]}
    assert issues["raw-sample-record"] == raw_code
    expected_sibling = raw_code if case == "blank-scope" else sibling_code
    assert issues["median"] == expected_sibling
    assert "ALIAS_OF_RETAINED_OBSERVATIONS" not in issues.values()


def test_conflicting_cv_sibling_median_is_not_overwritten_as_retained_alias(tmp_path):
    doc = cv_preview(phase=False)
    conflict = copy.deepcopy(doc["records"][1])
    conflict.update(record_id="job2-median-conflict", job_id="job-2", raw_value=0.9, summary_seconds=0.9)
    doc["records"].append(conflict)
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    assert bundle["benchmark_data"]["runs"] == []
    issues = {issue["message"].split(":", 1)[0]: issue["code"] for issue in bundle["parse_report"]["issues"]}
    assert issues["median"] == "CONFLICTING_RAW_TIMING"
    assert issues["job2-median-conflict"] == "CONFLICTING_RAW_TIMING"
    assert issues["raw-sample-record"] == "INCONSISTENT_TIMING_ALIASES"
    assert "ALIAS_OF_RETAINED_OBSERVATIONS" not in issues.values()


def test_conflicting_native_cv_repeat_pointers_withhold_both_groups(tmp_path):
    doc = cv_preview(phase=False)
    doc["records"] = [row for row in doc["records"] if not row["raw_pointer"].endswith("/median_seconds")]
    for row in doc["records"]:
        row["context"]["dtype"] = "float64"
    other = cv_preview(phase=False)
    other_rows = [row for row in other["records"] if not row["raw_pointer"].endswith("/raw_seconds")]
    for row in other_rows:
        row["record_id"] = "f32-" + row["record_id"]
        row["context"]["dtype"] = "float32"
        if row["raw_pointer"].endswith("/median_seconds"):
            row.update(raw_value=0.5, summary_seconds=0.5)
        elif row["raw_pointer"].endswith("/repeat_samples/0/total_fit_ms"):
            row.update(raw_value=400.0, summary_seconds=0.4)
        elif row["raw_pointer"].endswith("/repeat_samples/1/total_fit_ms"):
            row.update(raw_value=600.0, summary_seconds=0.6)
        elif row["raw_pointer"].endswith("/repeat_samples/2/total_fit_ms"):
            row.update(raw_value=500.0, summary_seconds=0.5)
    doc["records"].extend(other_rows)
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    assert bundle["benchmark_data"]["runs"] == []
    issues = {issue["message"].split(":", 1)[0]: issue["code"] for issue in bundle["parse_report"]["issues"]}
    for idx in range(3):
        assert issues[f"repeat-{idx}"] == "CONFLICTING_RAW_TIMING"
        assert issues[f"f32-repeat-{idx}"] == "CONFLICTING_RAW_TIMING"
    assert issues["raw-sample-record"] == "INCONSISTENT_TIMING_ALIASES"
    assert issues["f32-median"] == "INCONSISTENT_TIMING_ALIASES"


def test_cross_framework_same_artifact_pointer_is_conflicting(tmp_path):
    doc = sklearn_cv_preview()
    sk_row = doc["records"][0]
    nat_row = copy.deepcopy(cv_preview(phase=True)["records"][0])
    nat_row.update(
        record_id="nat-same-ptr",
        job_id="job-nat",
        raw_sha256=sk_row["raw_sha256"],
        raw_pointer=sk_row["raw_pointer"],
        summary_seconds=sk_row["summary_seconds"],
        raw_value=sk_row["raw_value"],
        unit="milliseconds",
    )
    doc["records"].append(nat_row)
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    assert bundle["benchmark_data"]["runs"] == []
    issues = {issue["message"].split(":", 1)[0]: issue["code"] for issue in bundle["parse_report"]["issues"]}
    assert issues[sk_row["record_id"]] == "CONFLICTING_RAW_TIMING"
    assert issues["nat-same-ptr"] == "CONFLICTING_RAW_TIMING"


def test_cross_framework_collision_at_sklearn_embedded_repeat_pointer_is_conflicting(tmp_path):
    doc = sklearn_cv_preview()
    sk_row = doc["records"][0]
    nat_row = copy.deepcopy(preview()["records"][0])
    nat_row.pop("sample_count")
    nat_row.update(
        record_id="nat-repeat-collision",
        job_id="job-nat",
        raw_sha256=sk_row["raw_sha256"],
        raw_pointer="/results/0/case/runs/0/repeat_samples/0/cv_evaluation_ms",
        timing_key="cv_evaluation_ms",
        unit="milliseconds",
        raw_value=999.0,
        summary_seconds=0.999,
    )
    doc["records"].append(nat_row)
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    assert bundle["benchmark_data"]["runs"] == []
    issues = {issue["message"].split(":", 1)[0]: issue["code"] for issue in bundle["parse_report"]["issues"]}
    assert issues[sk_row["record_id"]] == "CONFLICTING_RAW_TIMING"
    assert issues["nat-repeat-collision"] == "CONFLICTING_RAW_TIMING"


@pytest.mark.parametrize("target,field", [
    ("cv-raw", "configuration"),
    ("cv-raw", "suite_or_lane"),
    ("cv-raw", "row_pointer"),
    ("cv-repeat", "configuration"),
    ("generic-raw", "configuration"),
    ("generic-raw", "suite_or_lane"),
    ("generic-summary", "configuration"),
])
def test_invalid_nonrouting_metadata_still_participates_in_alias_withholding(tmp_path, target, field):
    if target.startswith("cv-"):
        doc = cv_preview(phase=False)
        idx = 0 if target == "cv-raw" else 2
        doc["records"][idx][field] = None
        if target == "cv-raw":
            doc["records"][idx].update(raw_value=[9.0, 9.0, 9.0], summary_seconds=9.0)
        else:
            doc["records"][idx].update(raw_value=9000.0, summary_seconds=9.0)
    else:
        doc = preview()
        raw = doc["records"][0]
        raw.update(
            record_id="gen-raw",
            raw_pointer="/results/0/raw_seconds",
            timing_key="raw_seconds",
            sample_count=3,
            unit="seconds",
            raw_value=[0.1, 0.2, 0.3],
            summary_seconds=0.2,
        )
        med = copy.deepcopy(raw)
        med.pop("sample_count")
        med.update(
            record_id="gen-med",
            raw_pointer="/results/0/median_seconds",
            timing_key="median_seconds",
            raw_value=0.2,
            summary_seconds=0.2,
        )
        if target == "generic-raw":
            raw[field] = None
            raw.update(raw_value=[9.0, 9.0, 9.0], summary_seconds=9.0)
        else:
            med[field] = None
            med.update(raw_value=0.9, summary_seconds=0.9)
        doc["records"] = [raw, med]
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    assert bundle["benchmark_data"]["runs"] == []
    codes = {issue["code"] for issue in bundle["parse_report"]["issues"]}
    assert "INVALID_NATIVE_TIMING_METADATA" in codes
    assert "ALIAS_OF_RETAINED_OBSERVATIONS" not in codes
    assert "SUMMARY_ALIAS_OF_RETAINED_RAW_SAMPLES" not in codes


@pytest.mark.parametrize("case,expect_runs,summary_code", [
    ("consistent-sample-count", 1, "SUMMARY_ALIAS_OF_RETAINED_RAW_SAMPLES"),
    ("consistent-seconds-scalar-sample-count", 1, "SUMMARY_ALIAS_OF_RETAINED_RAW_SAMPLES"),
    ("conflicting-value-with-sample-count", 0, "INCONSISTENT_TIMING_ALIASES"),
    ("mismatched-sample-count", 0, "INCONSISTENT_TIMING_ALIASES"),
    ("empty-list-raw-value", 0, "NATIVE_TIMING_MISMATCH"),
    ("zero-sample-count", 0, "INVALID_NATIVE_TIMING_METADATA"),
    ("bool-sample-count", 0, "INVALID_NATIVE_TIMING_METADATA"),
])
def test_generic_summary_with_sample_count_or_list_raw_value_is_not_bypassed(
    tmp_path, case, expect_runs, summary_code
):
    doc = preview()
    raw = doc["records"][0]
    raw.update(
        record_id="gen-raw",
        raw_pointer="/results/0/raw_seconds",
        timing_key="raw_seconds",
        sample_count=3,
        unit="seconds",
        raw_value=[0.1, 0.2, 0.3],
        summary_seconds=0.2,
    )
    med = copy.deepcopy(raw)
    med.update(
        record_id="gen-med",
        raw_pointer="/results/0/median_seconds",
        timing_key="median_seconds",
        raw_value=0.2,
        summary_seconds=0.2,
    )
    if case == "consistent-seconds-scalar-sample-count":
        med.update(raw_pointer="/results/0/seconds", timing_key="seconds")
    elif case == "conflicting-value-with-sample-count":
        med.update(raw_value=0.9, summary_seconds=0.9)
    elif case == "mismatched-sample-count":
        med["sample_count"] = 5
    elif case == "empty-list-raw-value":
        med.pop("sample_count")
        med.update(raw_value=[], summary_seconds=0.9)
    elif case == "zero-sample-count":
        med.update(sample_count=0, raw_value=0.9, summary_seconds=0.9)
    elif case == "bool-sample-count":
        med.update(sample_count=False, raw_value=0.9, summary_seconds=0.9)
    doc["records"] = [raw, med]
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    assert len(bundle["benchmark_data"]["runs"]) == expect_runs
    issues = {issue["message"].split(":", 1)[0]: issue["code"] for issue in bundle["parse_report"]["issues"]}
    assert issues["gen-med"] == summary_code
    if expect_runs == 0:
        assert issues["gen-raw"] == "INCONSISTENT_TIMING_ALIASES"


@pytest.mark.parametrize("case,expected_summary_code", [
    ("unqualified-and-valid", "UNQUALIFIED_TIMING_ALIAS_SOURCE"),
    ("unqualified-and-inconsistent", "INCONSISTENT_TIMING_ALIASES"),
    ("unverifiable-and-valid", "UNVERIFIABLE_TIMING_ALIASES"),
])
def test_multi_raw_generic_alias_dispositions_are_order_independent(tmp_path, case, expected_summary_code):
    results = []
    for reverse in (False, True):
        doc = preview()
        raw_a = doc["records"][0]
        raw_a.update(
            record_id="raw-a",
            raw_pointer="/results/0/raw_seconds",
            timing_key="raw_seconds",
            sample_count=3,
            unit="seconds",
            raw_value=[0.1, 0.2, 0.3],
            summary_seconds=0.2,
        )
        raw_b = copy.deepcopy(raw_a)
        raw_b.update(
            record_id="raw-b",
            raw_pointer="/results/0/samples_seconds",
            timing_key="samples_seconds",
        )
        summary = copy.deepcopy(raw_a)
        summary.pop("sample_count")
        summary.update(
            record_id="shared-summary",
            raw_pointer="/results/0/median_seconds",
            timing_key="median_seconds",
            raw_value=0.2,
            summary_seconds=0.2,
        )
        if case == "unqualified-and-valid":
            raw_a.update(validation_status="failed", summary_seconds=0.5, raw_value=[0.4, 0.5, 0.6])
        elif case == "unqualified-and-inconsistent":
            raw_a.update(validation_status="failed")
            summary.update(raw_value=0.8, summary_seconds=0.8)
        elif case == "unverifiable-and-valid":
            raw_a.pop("raw_value")
            summary.update(raw_pointer="/results/0/mean_seconds", timing_key="mean_seconds")
        pair = [raw_b, raw_a] if reverse else [raw_a, raw_b]
        doc["records"] = [*pair, summary]
        bundle = build_bundle(save(tmp_path / f"preview-{reverse}.json", doc))
        issues = {issue["message"].split(":", 1)[0]: issue["code"] for issue in bundle["parse_report"]["issues"]}
        results.append(issues)
    assert results[0] == results[1]
    assert results[0]["shared-summary"] == expected_summary_code


def test_multi_campaign_shared_job_id_has_unique_strict_manifest_run_identity(tmp_path):
    from dev.benchmarks.generate_benchmark_data import generate, validate_output, validate_against_schema
    from dev.benchmarks.frontend_data.cli import validate_semantic

    doc = preview()
    rec1 = doc["records"][0]
    rec1.update(record_id="rec-1", campaign_id="campaign-1", job_id="shared-job")
    rec2 = copy.deepcopy(rec1)
    rec2.update(record_id="rec-2", campaign_id="campaign-2", job_id="shared-job")
    doc["records"] = [rec1, rec2]
    path = save(tmp_path / "preview.json", doc)
    bundle = build_bundle(path)
    assert len(bundle["benchmark_data"]["runs"]) == 2
    manifest = build_external_manifest(path, bundle, "2026-10-25")
    data, _, _ = generate(tmp_path, deterministic=True, manifest=manifest, strict_sources=True)
    assert len(data["runs"]) == 2
    assert len({row["run_id"] for row in data["runs"]}) == 2
    assert validate_output(data) == []
    assert validate_against_schema(data) == []
    assert validate_semantic(data) == []


@pytest.mark.parametrize("raw_key,summary_key,unit", [
    ("raw_seconds", "median_seconds", "seconds"),
    ("samples_seconds", "median_seconds", "seconds"),
    ("times_ms", "time_ms", "milliseconds"),
    ("fit_ms_all", "fit_ms", "milliseconds"),
    ("seconds", "median_seconds", "seconds"),
    ("fit_seconds", "median_seconds", "seconds"),
])
@pytest.mark.parametrize("bad_raw_value", [None, 0, -1.0, "error"])
def test_malformed_raw_without_sample_count_withholds_dependent_summary(
    tmp_path, raw_key, summary_key, unit, bad_raw_value
):
    doc = preview()
    raw = doc["records"][0]
    raw.pop("sample_count")
    raw.pop("summary_seconds")
    raw.update(
        record_id="gen-raw",
        raw_pointer=f"/results/0/{raw_key}",
        timing_key=raw_key,
        unit=unit,
        raw_value=bad_raw_value,
    )
    summary = copy.deepcopy(raw)
    summary.update(
        record_id="gen-summary",
        raw_pointer=f"/results/0/{summary_key}",
        timing_key=summary_key,
        raw_value=200.0 if unit == "milliseconds" else 0.2,
        summary_seconds=0.2,
    )
    doc["records"] = [raw, summary]
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    assert bundle["benchmark_data"]["runs"] == []
    issues = {issue["message"].split(":", 1)[0]: issue["code"] for issue in bundle["parse_report"]["issues"]}
    assert issues["gen-raw"] == "NO_POSITIVE_REPRESENTABLE_TIMING"
    assert issues["gen-summary"] == "UNQUALIFIED_TIMING_ALIAS_SOURCE"


def test_disagreeing_scalar_raw_seconds_without_sample_count_withholds_summary(tmp_path):
    doc = preview()
    raw = doc["records"][0]
    raw.pop("sample_count")
    raw.update(
        record_id="gen-raw",
        raw_pointer="/results/0/raw_seconds",
        timing_key="raw_seconds",
        unit="seconds",
        raw_value=0.9,
        summary_seconds=0.9,
    )
    summary = copy.deepcopy(raw)
    summary.update(
        record_id="gen-summary",
        raw_pointer="/results/0/median_seconds",
        timing_key="median_seconds",
        raw_value=0.2,
        summary_seconds=0.2,
    )
    doc["records"] = [raw, summary]
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    assert bundle["benchmark_data"]["runs"] == []
    issues = {issue["message"].split(":", 1)[0]: issue["code"] for issue in bundle["parse_report"]["issues"]}
    assert issues == {
        "gen-raw": "INCONSISTENT_TIMING_ALIASES",
        "gen-summary": "INCONSISTENT_TIMING_ALIASES",
    }


def test_scalar_seconds_with_sample_count_does_not_override_verified_mean_alias(tmp_path):
    doc = preview()
    raw = doc["records"][0]
    raw.update(
        record_id="gen-raw",
        raw_pointer="/results/0/raw_seconds",
        timing_key="raw_seconds",
        sample_count=3,
        unit="seconds",
        raw_value=[0.1, 0.2, 0.9],
        summary_seconds=0.2,
    )
    sec = copy.deepcopy(raw)
    sec.update(
        record_id="gen-sec",
        raw_pointer="/results/0/seconds",
        timing_key="seconds",
        raw_value=0.2,
        summary_seconds=0.2,
    )
    mean = copy.deepcopy(raw)
    mean.pop("sample_count")
    mean.update(
        record_id="gen-mean",
        raw_pointer="/results/0/mean_seconds",
        timing_key="mean_seconds",
        raw_value=0.4,
        summary_seconds=0.4,
    )
    doc["records"] = [raw, sec, mean]
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    row, = bundle["benchmark_data"]["runs"]
    assert row["evidence"]["raw_pointer"] == "/results/0/raw_seconds"
    issues = {issue["message"].split(":", 1)[0]: issue["code"] for issue in bundle["parse_report"]["issues"]}
    assert issues == {
        "gen-sec": "SUMMARY_ALIAS_OF_RETAINED_RAW_SAMPLES",
        "gen-mean": "SUMMARY_ALIAS_OF_RETAINED_RAW_SAMPLES",
    }


@pytest.mark.parametrize("target_index,bad_count", [(1, 99), (2, 99)])
def test_cv_sibling_contradictory_sample_count_withholds_group(tmp_path, target_index, bad_count):
    doc = cv_preview(phase=False)
    doc["records"][target_index]["sample_count"] = bad_count
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    assert bundle["benchmark_data"]["runs"] == []
    issues = {issue["message"].split(":", 1)[0]: issue["code"] for issue in bundle["parse_report"]["issues"]}
    assert set(issues.values()) == {"INCONSISTENT_TIMING_ALIASES"}


@pytest.mark.parametrize("raw_key", ["fit_seconds", "seconds"])
@pytest.mark.parametrize("case,expect_runs,summary_code", [
    ("disagreeing-scalar", 0, "INCONSISTENT_TIMING_ALIASES"),
    ("matching-scalar", 1, "SUMMARY_ALIAS_OF_RETAINED_RAW_SAMPLES"),
    ("matching-scalar-with-sample-count", 1, "SUMMARY_ALIAS_OF_RETAINED_RAW_SAMPLES"),
    ("corrupted-summary", 0, "NATIVE_TIMING_MISMATCH"),
])
def test_positive_scalar_fit_seconds_and_standalone_seconds_validate_aliases(
    tmp_path, raw_key, case, expect_runs, summary_code
):
    doc = preview()
    raw = doc["records"][0]
    raw.pop("sample_count")
    raw.update(
        record_id="gen-raw",
        raw_pointer=f"/results/0/{raw_key}",
        timing_key=raw_key,
        unit="seconds",
        raw_value=0.9,
        summary_seconds=0.9,
    )
    med = copy.deepcopy(raw)
    med.update(
        record_id="gen-med",
        raw_pointer="/results/0/median_seconds",
        timing_key="median_seconds",
        raw_value=0.9,
        summary_seconds=0.9,
    )
    if case == "disagreeing-scalar":
        med.update(raw_value=0.2, summary_seconds=0.2)
    elif case == "matching-scalar-with-sample-count":
        raw["sample_count"] = 3
        med["sample_count"] = 3
    elif case == "corrupted-summary":
        med["raw_value"] = 0.2
    doc["records"] = [raw, med]
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    assert len(bundle["benchmark_data"]["runs"]) == expect_runs
    issues = {issue["message"].split(":", 1)[0]: issue["code"] for issue in bundle["parse_report"]["issues"]}
    assert issues["gen-med"] == summary_code
    if expect_runs == 0:
        assert issues["gen-raw"] == "INCONSISTENT_TIMING_ALIASES"


@pytest.mark.parametrize("case,expect_runs,sec_code", [
    ("legacy-matching", 1, "SUMMARY_ALIAS_OF_RETAINED_RAW_SAMPLES"),
    ("legacy-conflicting", 0, "INCONSISTENT_TIMING_ALIASES"),
    ("list-conflicting", 0, "INCONSISTENT_TIMING_ALIASES"),
    ("list-mismatch", 0, "NATIVE_TIMING_MISMATCH"),
    ("list-unqualified", 0, "CORRECTNESS_OR_EVIDENCE_NOT_QUALIFIED"),
])
def test_raw_seconds_always_governs_sibling_seconds_including_legacy_and_list(
    tmp_path, case, expect_runs, sec_code
):
    doc = preview()
    raw = doc["records"][0]
    raw.update(
        record_id="gen-raw",
        raw_pointer="/results/0/raw_seconds",
        timing_key="raw_seconds",
        sample_count=3,
        unit="seconds",
        raw_value=[0.1, 0.2, 0.9],
        summary_seconds=0.2,
    )
    sec = copy.deepcopy(raw)
    sec.update(
        record_id="gen-sec",
        raw_pointer="/results/0/seconds",
        timing_key="seconds",
    )
    records = [raw, sec]
    if case == "legacy-matching":
        sec.pop("raw_value")
        mean = copy.deepcopy(raw)
        mean.pop("sample_count")
        mean.update(
            record_id="gen-mean",
            raw_pointer="/results/0/mean_seconds",
            timing_key="mean_seconds",
            raw_value=0.4,
            summary_seconds=0.4,
        )
        records.append(mean)
    elif case == "legacy-conflicting":
        sec.pop("raw_value")
        sec["summary_seconds"] = 0.9
    elif case == "list-conflicting":
        sec.update(raw_value=[0.4, 0.5, 0.6], summary_seconds=0.5)
    elif case == "list-mismatch":
        sec["summary_seconds"] = 0.9
    elif case == "list-unqualified":
        sec.update(validation_status="failed", evidence_errors=["nonconverged"])
    doc["records"] = records
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    assert len(bundle["benchmark_data"]["runs"]) == expect_runs
    issues = {issue["message"].split(":", 1)[0]: issue["code"] for issue in bundle["parse_report"]["issues"]}
    assert issues["gen-sec"] == sec_code
    if case == "legacy-matching":
        assert issues["gen-mean"] == "SUMMARY_ALIAS_OF_RETAINED_RAW_SAMPLES"
    else:
        assert issues["gen-raw"] == "INCONSISTENT_TIMING_ALIASES"


def test_sklearn_repeat_with_contradicting_embedded_vector_is_inconsistent_alias(tmp_path):
    doc = sklearn_cv_preview()
    # Keep median (200.0) and repeat-0's own value (100.0) matching, but corrupt
    # a different entry of repeat-0's embedded repeat_samples vector.
    doc["records"][1]["context"]["case"]["runs"][0]["repeat_samples"][1]["cv_evaluation_ms"] = 999.0
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    row, = bundle["benchmark_data"]["runs"]
    assert row["framework"] == "sklearn"
    assert row["metrics"]["operation_timing"]["duration_ms"] == 200.0
    issues = {issue["message"].split(":", 1)[0]: issue["code"] for issue in bundle["parse_report"]["issues"]}
    assert issues["repeat-0"] == "INCONSISTENT_TIMING_ALIASES"
    assert issues["repeat-1"] == "ALIAS_OF_RETAINED_OBSERVATIONS"
    assert issues["repeat-2"] == "ALIAS_OF_RETAINED_OBSERVATIONS"


@pytest.mark.parametrize("summary_order", [("mean", "median"), ("median", "mean")])
def test_inconsistent_generic_summary_withholds_sibling_summary_regardless_of_order(tmp_path, summary_order):
    doc = preview()
    raw = doc["records"][0]
    raw.update(
        record_id="gen-raw",
        raw_pointer="/results/0/raw_seconds",
        timing_key="raw_seconds",
        sample_count=3,
        unit="seconds",
        raw_value=[0.1, 0.2, 0.9],
        summary_seconds=0.2,
    )
    mean_row = copy.deepcopy(raw)
    mean_row.pop("sample_count")
    mean_row.update(
        record_id="gen-mean",
        raw_pointer="/results/0/mean_seconds",
        timing_key="mean_seconds",
        raw_value=0.4,
        summary_seconds=0.4,
    )
    bad_median = copy.deepcopy(raw)
    bad_median.pop("sample_count")
    bad_median.update(
        record_id="gen-bad-median",
        raw_pointer="/results/0/median_seconds",
        timing_key="median_seconds",
        raw_value=0.8,
        summary_seconds=0.8,
    )
    by_name = {"mean": mean_row, "median": bad_median}
    doc["records"] = [raw, by_name[summary_order[0]], by_name[summary_order[1]]]
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    assert bundle["benchmark_data"]["runs"] == []
    issues = {issue["message"].split(":", 1)[0]: issue["code"] for issue in bundle["parse_report"]["issues"]}
    assert issues["gen-raw"] == "INCONSISTENT_TIMING_ALIASES"
    assert issues["gen-bad-median"] == "INCONSISTENT_TIMING_ALIASES"
    assert issues["gen-mean"] == "UNQUALIFIED_TIMING_ALIAS_SOURCE"


@pytest.mark.parametrize("keep_sample_row", [False, True])
@pytest.mark.parametrize("corrupt_kind", ["failed-status", "bogus-unit", "both"])
def test_cv_alias_rejects_unqualified_or_invalid_unit_repeat(tmp_path, keep_sample_row, corrupt_kind):
    doc = cv_preview(phase=False)
    records = doc["records"] if keep_sample_row else [r for r in doc["records"] if not r["raw_pointer"].endswith("/raw_seconds")]
    for row in records:
        if row["raw_pointer"].endswith("/repeat_samples/0/total_fit_ms"):
            if corrupt_kind in ("failed-status", "both"):
                row.update(validation_status="failed", correctness_status="failed", evidence_errors=["nonconverged"])
            if corrupt_kind in ("bogus-unit", "both"):
                row.update(unit="bogus_unit", raw_value=row["summary_seconds"])
    doc["records"] = records
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    assert bundle["benchmark_data"]["runs"] == []
    issues = {issue["message"].split(":", 1)[0]: issue["code"] for issue in bundle["parse_report"]["issues"]}
    canonical_id = "raw-sample-record" if keep_sample_row else "median"
    assert issues[canonical_id] == "INCONSISTENT_TIMING_ALIASES"
    expected_repeat0 = "CORRECTNESS_OR_EVIDENCE_NOT_QUALIFIED" if corrupt_kind in ("failed-status", "both") else "INCONSISTENT_TIMING_ALIASES"
    assert issues["repeat-0"] == expected_repeat0


def test_identity_fallback_trims_whitespace_model_names(tmp_path):
    doc = preview()
    blank = copy.deepcopy(doc["records"][0])
    blank["record_id"] = "blank-model"
    blank["context"] = {"backend": "numpy", "n_samples": 10, "n_features": 2, "problem": {"parameters": {"model": "   "}}}
    fallback = copy.deepcopy(blank)
    fallback["record_id"] = "fallback-api"
    fallback["raw_pointer"] = "/results/1/timing/raw_seconds"
    fallback["context"]["benchmark"] = {"public_api": "Ridge"}
    doc["records"] = [blank, fallback]
    bundle = build_bundle(save(tmp_path / "preview.json", doc))
    row, = bundle["benchmark_data"]["runs"]
    assert row["model_id"] == "model-families:Ridge"
    issue, = bundle["parse_report"]["issues"]
    assert issue["code"] == "UNRESOLVED_CASE_IDENTITY"
    assert issue["message"].startswith("blank-model:")
