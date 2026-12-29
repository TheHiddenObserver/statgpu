"""Explicit diagnostic adapter for new campaign evidence, not promotion authority.

All original measurements remain in the bridge preview. This adapter normalizes
only records whose identity and timing scope the dashboard can represent without
inventing a fit boundary, feature dimension, backend, or performance entitlement.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path

SCHEMA = "statgpu-benchmark-update-preview-v1"
CATEGORY = {"category_id": "diagnostic_evidence", "name_en": "Diagnostic evidence", "name_zh": "诊断证据"}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _identifier(prefix, value):
    return prefix + "-" + hashlib.sha256(_canonical(value).encode()).hexdigest()[:16]


def _read(filepath):
    if filepath.is_symlink() or not filepath.is_file() or filepath.stat().st_size > 64 * 1024**2:
        raise ValueError("Preview must be a regular JSON file no larger than 64 MiB")
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out: raise ValueError("Duplicate preview JSON key: " + key)
            out[key] = value
        return out
    def invalid(token): raise ValueError("Nonfinite preview value: " + token)
    document = json.loads(filepath.read_text(encoding="utf-8"), object_pairs_hook=pairs, parse_constant=invalid)
    if not isinstance(document, dict) or document.get("schema_version") != SCHEMA:
        raise ValueError("Unsupported qualification preview schema")
    stored = document.get("export_sha256")
    payload = {k: v for k, v in document.items() if k != "export_sha256"}
    if stored != hashlib.sha256(_canonical(payload).encode()).hexdigest():
        raise ValueError("Qualification preview export digest mismatch")
    if document.get("performance_eligible") is not False or document.get("canonical_dashboard_ready") is not False:
        raise ValueError("Diagnostic preview cannot assert canonical/performance eligibility")
    if document.get("comparisons") != []:
        raise ValueError("Diagnostic preview cannot contain published speedup comparisons")
    if not isinstance(document.get("records"), list): raise ValueError("Missing preview records")
    return document


SKLEARN_ADAPTER = "sklearn-scoped-cv-v2"
SCOPED_CV_TIMING = re.compile(
    r"(?P<parent>/results/(?P<result>[^/]*)/case/runs/(?P<run>[^/]*))/"
    r"(?:timing|repeat_samples/(?P<repeat>[^/]*))/"
    r"(?P<key>cv_evaluation_ms|final_refit_ms|total_fit_ms)"
)
CLEAN_CV_TIMING = re.compile(
    r"(?P<parent>/results/(?P<result>[^/]*)/clean_public_fit)/"
    r"(?P<field>raw_seconds|timing/median_seconds|repeat_samples/(?P<repeat>[^/]*)/total_fit_ms)"
)
MAX_INDEX_DIGITS = len(str(sys.maxsize))


def _pointer_index(value):
    """Parse a canonical JSON Pointer array index within the platform range."""
    if len(value) > MAX_INDEX_DIGITS or not re.fullmatch(r"0|[1-9][0-9]*", value):
        return None
    index = int(value)
    return index if index <= sys.maxsize else None


def _sklearn_identity(record, context):
    """Bind an external timing to its versioned CPU run, never to host backend."""
    if record.get("source_schema") != "statgpu-scoped-cv-candidate-v2":
        return "EXTERNAL_FRAMEWORK_REQUIRES_EXPLICIT_ADAPTER"
    path = record.get("raw_pointer")
    match = SCOPED_CV_TIMING.fullmatch(path) if isinstance(path, str) else None
    if not match:
        return "EXTERNAL_FRAMEWORK_REQUIRES_EXPLICIT_ADAPTER"
    case = context.get("case")
    if not isinstance(case, dict) or not isinstance(case.get("runs"), list):
        return "EXTERNAL_FRAMEWORK_REQUIRES_EXPLICIT_ADAPTER"
    case_root = match["parent"].rsplit("/runs/", 1)[0]
    if (record.get("row_pointer") != case_root or context.get("scope") != record.get("timing_scope")
            or not isinstance(context.get("scope"), str) or not context["scope"].strip()
            or context.get("device", "cpu") != "cpu" or context.get("instrumented", True) is not True
            or context.get("mode") is not None
            or ("scope_source_pointer" in context and context["scope_source_pointer"] !=
                case_root.removesuffix("/case") + "/protocol/timing_scope")):
        return "EXTERNAL_ADAPTER_PROVENANCE_MISMATCH"
    index = _pointer_index(match["run"])
    if _pointer_index(match["result"]) is None or index is None or index >= len(case["runs"]):
        return "EXTERNAL_ADAPTER_PROVENANCE_MISMATCH"
    run = case["runs"][index]
    if (not isinstance(run, dict) or run.get("framework") != "sklearn"
            or run.get("backend") is not None or run.get("device") != "cpu"
            or context.get("backend") is not None or context.get("requested_backend") is not None
            or run.get("status") != "success" or context.get("status") != "success"):
        return "EXTERNAL_ADAPTER_PROVENANCE_MISMATCH"
    key = match["key"]
    if (record.get("unit") != "milliseconds" or record.get("timing_key") != key
            or context.get("timing_kind") != "cv_diagnostic_stage"
            or context.get("timing_phase") != key.removesuffix("_ms")
            or any(not isinstance(record.get(name), str) or not re.fullmatch(pattern, record[name])
                   for name, pattern in (("source_commit", r"[0-9a-f]{40}"),
                                         ("raw_sha256", r"[0-9a-f]{64}"),
                                         ("source_fingerprint", r"[0-9a-f]{64}")))):
        return "EXTERNAL_ADAPTER_PROVENANCE_MISMATCH"
    dataset = case.get("dataset", {})
    if not isinstance(dataset, dict):
        return "EXTERNAL_ADAPTER_PROVENANCE_MISMATCH"
    # Missing values must not compare equal and reach the indexed alias checks.
    # This scoped-CV adapter requires positive exact dimensions, not coercions.
    for dimension in ("n_samples", "n_features"):
        expected, observed = dataset.get(dimension), context.get(dimension)
        if (type(expected) is not int or expected < 1
                or type(observed) is not int or observed != expected):
            return "EXTERNAL_ADAPTER_PROVENANCE_MISMATCH"
    # Reject conflicting aliases even when another field has higher precedence.
    dimension_sources = [context, context.get("problem"), context.get("shape")]
    if isinstance(context.get("problem"), dict): dimension_sources.append(context["problem"].get("shape"))
    for dimensions in dimension_sources:
        if dimensions is None: continue
        if not isinstance(dimensions, dict): return "EXTERNAL_ADAPTER_PROVENANCE_MISMATCH"
        for keys, expected in ((("n", "n_samples"), dataset["n_samples"]),
                               (("p", "n_features", "dimension"), dataset["n_features"])):
            if any(key in dimensions and (type(dimensions[key]) is not int or dimensions[key] != expected) for key in keys):
                return "EXTERNAL_ADAPTER_PROVENANCE_MISMATCH"
    samples, timing = run.get("repeat_samples"), run.get("timing")
    if (not isinstance(samples, list) or not samples or not isinstance(timing, dict)
            or type(context.get("repeats")) is not int or len(samples) != context["repeats"]
            or not all(isinstance(item, dict) and _positive(item.get(key)) for item in samples)):
        return "EXTERNAL_ADAPTER_TIMING_MISMATCH"
    # Compute the median in seconds to keep even-sample midpoint arithmetic finite.
    median_seconds = statistics.median(item[key] / 1000 for item in samples)
    if not _positive(timing.get(key)) or not _same_timing(timing[key] / 1000, median_seconds):
        return "EXTERNAL_ADAPTER_TIMING_MISMATCH"
    value = timing[key]
    if match["repeat"] is not None:
        sample_index = _pointer_index(match["repeat"])
        if sample_index is None or sample_index >= len(samples):
            return "EXTERNAL_ADAPTER_TIMING_MISMATCH"
        value = samples[sample_index][key]
    if (not _same_timing(record.get("raw_value"), value)
            or not _same_timing(record.get("summary_seconds"), value / 1000)):
        return "EXTERNAL_ADAPTER_TIMING_MISMATCH"
    return None


def _identity(record):
    context = record.get("context", {})
    if not isinstance(context, dict): return None, "MALFORMED_CONTEXT"
    external = context.get("framework") == "sklearn"
    if external:
        reason = _sklearn_identity(record, context)
        if reason: return None, reason
    elif context.get("framework") not in (None, "statgpu"):
        return None, "EXTERNAL_FRAMEWORK_REQUIRES_EXPLICIT_ADAPTER"
    problem = context.get("problem", {})
    if not isinstance(problem, dict): problem = {}
    shape = problem.get("shape", context.get("shape", problem))
    if not isinstance(shape, dict): shape = {}
    n = shape.get("n", shape.get("n_samples", context.get("n_samples", context.get("n"))))
    p = shape.get("p", shape.get("n_features", shape.get("dimension", context.get("n_features", context.get("p")))))
    if external and (n != context.get("n_samples") or p != context.get("n_features")):
        return None, "EXTERNAL_ADAPTER_PROVENANCE_MISMATCH"
    classification = record.get("suite_or_lane") == "classification-metrics"
    if classification and p is None: p = 0
    if type(n) is not int or n < 1: return None, "MISSING_EXACT_SAMPLE_DIMENSION"
    if type(p) is not int or p < 0 or (p == 0 and not classification):
        return None, "MISSING_OR_UNSUPPORTED_FEATURE_DIMENSION"
    backend = context.get("backend", context.get("requested_backend"))
    if isinstance(backend, dict):
        if backend.get("requested") is not None and backend.get("executed") is not None and backend["requested"] != backend["executed"]:
            return None, "CONTRADICTORY_MEASURED_BACKEND"
        backend = backend.get("requested", backend.get("executed"))
    if not external and backend not in ("numpy", "cupy", "torch"): return None, "UNRESOLVED_MEASURED_BACKEND"
    nested = context.get("case")
    nested = nested if isinstance(nested, dict) else {}
    if context.get("identity_conflicts"):
        return None, "CONFLICTING_CASE_IDENTITY"
    for key in ("case_id", "model_id"):
        if key in context and key in nested and context[key] != nested[key]:
            return None, "CONFLICTING_CASE_IDENTITY"
    # case_id and model_id describe different things, and need not be equal.
    # Prefer the exact case ID; a structured case must not mask a model ID.
    candidates = (context.get("case_id"), nested.get("case_id"), context.get("case"),
                  context.get("model_id"), nested.get("model_id"), nested.get("model_name"),
                  context.get("model"), context.get("operation"))
    case = next((item for item in candidates if isinstance(item, str) and item.strip()), None)
    if case is None:
        parameters = problem.get("parameters", {})
        candidate = parameters.get("model") if isinstance(parameters, dict) else None
        if isinstance(candidate, str) and candidate.strip():
            case = candidate
    if case is None and isinstance(context.get("benchmark"), dict):
        candidate = context["benchmark"].get("public_api")
        if isinstance(candidate, str) and candidate.strip():
            case = candidate
    if case is None: return None, "UNRESOLVED_CASE_IDENTITY"
    return {"n": n, "p": p, "backend": backend, "case": case, "classification": classification,
            **({"framework": "sklearn"} if external else {})}, None


def _cv_observation(record):
    """Only this versioned CV layout proves the cross-parent alias relation."""
    if record.get("source_schema") != "statgpu-scoped-cv-candidate-v2":
        return None, None
    path = record.get("raw_pointer", "")
    if not isinstance(path, str):
        return None, None
    clean = CLEAN_CV_TIMING.fullmatch(path)
    match = clean or SCOPED_CV_TIMING.fullmatch(path)
    if not match:
        return None, None
    repeat = match["repeat"]
    index = _pointer_index(repeat) if repeat is not None else None
    if (_pointer_index(match["result"]) is None
            or (not clean and _pointer_index(match["run"]) is None)
            or (repeat is not None and index is None)):
        return None, "INVALID_CV_TIMING_POINTER"
    if repeat is not None:
        role = "repeat"
    else:
        role = "samples" if clean and clean["field"] == "raw_seconds" else "summary"
    return (match["parent"], "total_fit" if clean else match["key"], role, index), None


def _alias_context(record, identity):
    context = record.get("context", {})
    if not isinstance(context, dict):
        return None
    # Never de-duplicate different frameworks, modes, or timing boundaries just
    # because numeric values happen to agree or their fields share a parent.
    return [record.get("campaign_id"), record.get("job_id"), record.get("raw_path"),
            identity, record.get("timing_scope"), {key: context.get(key) for key in
                ("framework", "backend", "requested_backend", "instrumented", "mode",
                 "timing_kind", "timing_phase", "case_id", "model_id", "dtype")}]


def _positive(value):
    if type(value) not in (int, float) or value <= 0:
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _same_timing(left, right):
    return _positive(left) and _positive(right) and math.isclose(left, right, rel_tol=1e-12, abs_tol=0.0)


def _duration_ms(record, *, external):
    return record["raw_value"] if external else record["summary_seconds"] * 1000.0


def _native_timing_matches(record):
    """Check the producer's scalar or sample median when raw evidence is present."""
    if "raw_value" not in record:
        return True  # Legacy summaries can lack the raw field.
    unit = record.get("unit")
    if unit not in ("seconds", "milliseconds"):
        return False
    factor = 1000 if unit == "milliseconds" else 1
    raw = record["raw_value"]
    if isinstance(raw, list):
        count = record.get("sample_count")
        if not raw or type(count) is not int or count != len(raw) or not all(_positive(value) for value in raw):
            return False
        duration = statistics.median(value / factor for value in raw)
    elif _positive(raw):
        duration = raw / factor
    else:
        return False
    return _same_timing(record["summary_seconds"], duration)


def _timing_key(record):
    key = record.get("timing_key")
    if isinstance(key, str) and key.strip():
        return key
    return str(record.get("raw_pointer", "")).rsplit("/", 1)[-1]


def _artifact_key(record):
    sha = record.get("raw_sha256")
    return sha if isinstance(sha, str) else None, record["raw_pointer"]


def _valid_alias_routing(record, observation):
    pointer = record.get("raw_pointer")
    return (all(isinstance(record.get(key), str) and record[key].strip()
                for key in ("job_id", "campaign_id", "raw_path"))
            and isinstance(pointer, str) and pointer.startswith("/")
            and (observation is not None or isinstance(record.get("row_pointer"), str)))


def _external_repeat_values(record, observation):
    parent, key, _, _ = observation
    run_index = int(parent.rsplit("/", 1)[1])
    samples = record["context"]["case"]["runs"][run_index]["repeat_samples"]
    return [sample[key] for sample in samples]


def _alias_dispositions(records, observations, invalid_metadata=None):
    """Validate aliases before suppressing display duplicates; keep all raw rows."""
    invalid_metadata = invalid_metadata or {}
    reasons, groups = dict(invalid_metadata), {}
    timings_by_artifact = {}
    timings_by_job = {}
    generic_aliases = {"raw_seconds": {"median_seconds", "mean_seconds", "seconds"},
                       "samples_seconds": {"median_seconds", "mean_seconds", "seconds"},
                       "seconds": {"median_seconds", "mean_seconds"},
                       "fit_seconds": {"median_seconds", "mean_seconds"},
                       "times_ms": {"time_ms", "time_ms_mean"},
                       "fit_ms_all": {"fit_ms", "fit_ms_mean"}}
    for record in records:
        rid = record["record_id"]
        cv = observations[rid]
        identity, identity_reason = _identity(record)
        if rid not in reasons and identity is not None and not _display_reason(record):
            external = identity.get("framework") == "sklearn"
            if not external and not _native_timing_matches(record):
                reasons[rid] = "NATIVE_TIMING_MISMATCH"
            elif ((not external or not cv or cv[2] != "repeat")
                  and _positive(duration := _duration_ms(record, external=external))):
                artifact_hash = record.get("raw_sha256")
                if isinstance(artifact_hash, str) and re.fullmatch(r"[0-9a-f]{64}", artifact_hash):
                    origin = artifact_hash, record["raw_pointer"]
                    timings_by_artifact.setdefault(origin, []).append((record, duration))
                job_pointer = record["campaign_id"], record["job_id"], record["raw_pointer"]
                timings_by_job.setdefault(job_pointer, []).append(record)
        parent = str(record.get("raw_pointer", "")).rsplit("/", 1)[0]
        key = _canonical([_alias_context(record, (identity, identity_reason)),
                          list(cv[:2]) if cv else [record.get("row_pointer"), parent]])
        groups.setdefault(key, []).append((record, cv))

    def mark(group, reason):
        for row in group:
            reasons[row["record_id"]] = reason

    for timings in timings_by_artifact.values():
        if len(timings) < 2:
            continue
        raw_values = [row["raw_value"] for row, _ in timings if row.get("raw_value") is not None]
        external_samples = [
            _external_repeat_values(row, observations[row["record_id"]])
            for row, _ in timings if row["context"].get("framework") == "sklearn"
        ]
        frameworks = {
            "sklearn" if row["context"].get("framework") == "sklearn" else "statgpu"
            for row, _ in timings
        }
        if (len(frameworks) > 1
                or any(duration != timings[0][1] for _, duration in timings[1:])
                or any(value != raw_values[0] for value in raw_values[1:])
                or any(samples != external_samples[0] for samples in external_samples[1:])):
            mark([row for row, _ in timings], "CONFLICTING_RAW_TIMING")

    # Verified sklearn summaries own all timing and repeat pointers under their
    # run object within the same immutable artifact hash.
    for (artifact_hash, _), timings in timings_by_artifact.items():
        for row, _ in timings:
            if row["context"].get("framework") != "sklearn":
                continue
            parent = observations[row["record_id"]][0] + "/"
            colliding = [
                other
                for (other_hash, other_ptr), other_timings in timings_by_artifact.items()
                if other_hash == artifact_hash and other_ptr.startswith(parent)
                for other, _ in other_timings
                if other["context"].get("framework") != "sklearn"
            ]
            if colliding:
                mark([row, *colliding], "CONFLICTING_RAW_TIMING")

    # Separate jobs can retain matching observations from the same artifact.
    # Each job owns at most one display observation at a given raw pointer.
    for timings in timings_by_job.values():
        if len(timings) > 1:
            for row in timings:
                reasons.setdefault(row["record_id"], "DUPLICATE_RAW_TIMING")

    for entries in groups.values():
        # A malformed copy cannot disqualify a verified observation at the
        # same pointer. An unreplaced source still blocks dependent aliases.
        verified_raw_sources = {
            _artifact_key(row) for row, _ in entries
            if row["record_id"] not in reasons and "raw_value" in row and not _display_reason(row)
        }
        verified_pointers = {
            row["raw_pointer"] for row, _ in entries
            if row["record_id"] not in reasons and not _display_reason(row)
        }
        entries = [
            (row, cv) for row, cv in entries
            if not (
                (reasons.get(row["record_id"]) == "NATIVE_TIMING_MISMATCH"
                 and _artifact_key(row) in verified_raw_sources)
                or (row["record_id"] in invalid_metadata
                    and row["raw_pointer"] in verified_pointers)
            )
        ]
        rows = [row for row, _ in entries]
        if entries[0][1]:
            sample_rows = [row for row, cv in entries if cv[2] == "samples"]
            summaries = [row for row, cv in entries if cv[2] == "summary"]
            repeats = [(row, cv[3]) for row, cv in entries if cv[2] == "repeat"]
            context = rows[0].get("context")
            external = isinstance(context, dict) and context.get("framework") == "sklearn"
            duplicate_repeats = len({index for _, index in repeats}) != len(repeats)
            if len(sample_rows) > 1 or len(summaries) > 1 or (duplicate_repeats and not external):
                for row in rows:
                    reasons.setdefault(row["record_id"], "INCONSISTENT_TIMING_ALIASES")
                continue
            canonical_row = sample_rows[0] if sample_rows else summaries[0] if summaries else None
            if canonical_row is None:
                for row in rows:
                    reasons.setdefault(row["record_id"], "UNVERIFIABLE_TIMING_ALIASES")
                continue
            if canonical_row["record_id"] in reasons:
                for row in rows:
                    reasons.setdefault(row["record_id"], "UNQUALIFIED_TIMING_ALIAS_SOURCE")
                continue
            if (not _positive(canonical_row.get("summary_seconds"))
                    or not _positive(canonical_row["summary_seconds"] * 1000.0)):
                for row in rows:
                    reasons.setdefault(row["record_id"], "UNVERIFIABLE_TIMING_ALIASES")
                continue
            identity, identity_reason = _identity(canonical_row)
            if _display_reason(canonical_row) is not None or identity_reason:
                for row in rows:
                    reasons.setdefault(row["record_id"], "UNQUALIFIED_TIMING_ALIAS_SOURCE")
                continue
            if external:
                # The summary already verified its embedded sample vector.
                # Missing or rejected display aliases cannot invalidate it.
                samples = _external_repeat_values(canonical_row, observations[canonical_row["record_id"]])
                for row, index in repeats:
                    row_samples = _external_repeat_values(row, observations[row["record_id"]])
                    if (row["context"]["repeats"] != len(samples) or index >= len(samples)
                            or len(row_samples) != len(samples)
                            or any(not _same_timing(left, right) for left, right in zip(row_samples, samples))
                            or not _same_timing(row["raw_value"], samples[index])):
                        mark([row], "INCONSISTENT_TIMING_ALIASES")
                    else:
                        mark([row], "ALIAS_OF_RETAINED_OBSERVATIONS")
                continue
            if sample_rows:
                samples = canonical_row.get("raw_value")
                unit = canonical_row.get("unit")
                if (not isinstance(samples, list) or not samples
                        or unit not in ("seconds", "milliseconds")
                        or not all(_positive(value) for value in samples)):
                    for row in rows:
                        reasons.setdefault(row["record_id"], "UNVERIFIABLE_TIMING_ALIASES")
                    continue
                factor = 1000 if unit == "milliseconds" else 1
                samples = [value / factor for value in samples]
                valid = canonical_row.get("sample_count") == len(samples)
                valid = valid and _same_timing(canonical_row["summary_seconds"], statistics.median(samples))
                valid = valid and all(index < len(samples) and _same_timing(row.get("summary_seconds"), samples[index]) for row, index in repeats)
            elif repeats:
                repeats.sort(key=lambda pair: pair[1])
                samples = [row.get("summary_seconds") for row, _ in repeats]
                expected = canonical_row.get("context", {}).get("repeats")
                valid = all(_positive(value) for value in samples)
                valid = valid and [index for _, index in repeats] == list(range(len(repeats)))
                valid = valid and (expected is None or type(expected) is int and expected == len(repeats))
                valid = valid and _same_timing(canonical_row["summary_seconds"], statistics.median(samples))
            else:
                # A standalone scalar summary is still a reported observation;
                # repeat-only groups without a canonical aggregate were blocked above.
                continue
            valid = valid and all(
                _same_timing(row.get("summary_seconds"), statistics.median(samples))
                and ("sample_count" not in row
                     or (type(row["sample_count"]) is int and row["sample_count"] == len(samples)))
                for row in summaries
            )
            valid = valid and all(
                "sample_count" not in row or (type(row["sample_count"]) is int and row["sample_count"] == 1)
                for row, _ in repeats
            )
            valid = valid and all(
                row["record_id"] not in reasons
                and not _display_reason(row)
                and row.get("unit") in ("seconds", "milliseconds")
                and _positive(row.get("raw_value"))
                and _same_timing(
                    row.get("summary_seconds"),
                    row["raw_value"] / (1000 if row["unit"] == "milliseconds" else 1),
                )
                for row in rows if row is not canonical_row or not sample_rows
            )
            if not valid:
                for row in rows:
                    if reasons.get(row["record_id"]) in (None, "NATIVE_TIMING_MISMATCH"):
                        reasons[row["record_id"]] = "INCONSISTENT_TIMING_ALIASES"
            else:
                for row in rows:
                    if row is not canonical_row:
                        reasons.setdefault(row["record_id"], "ALIAS_OF_RETAINED_OBSERVATIONS")
            continue

        present_keys = {_timing_key(row) for row in rows}
        pre_generic_reasons = set(reasons)
        generic_evaluations = []
        inconsistent_summary_ids = set()
        for raw in rows:
            timing_key = _timing_key(raw)
            if timing_key not in generic_aliases:
                continue
            if any(timing_key in generic_aliases[key] for key in present_keys if key in generic_aliases):
                continue
            allowed_aliases = generic_aliases[timing_key]
            matched_summaries = [
                (summary, _timing_key(summary))
                for summary in rows
                if summary is not raw and _timing_key(summary) in allowed_aliases
            ]
            if not matched_summaries:
                continue
            _, raw_identity_reason = _identity(raw)
            if (raw["record_id"] in pre_generic_reasons
                    or _display_reason(raw) is not None
                    or raw_identity_reason is not None):
                generic_evaluations.append((raw, "unqualified", matched_summaries, [], [], []))
                continue
            consistent, inconsistent, unverifiable = [], [], []
            for summary, key in matched_summaries:
                if (summary["record_id"] in pre_generic_reasons
                        or _display_reason(summary) is not None
                        or isinstance(summary.get("raw_value"), list)
                        or ("sample_count" in summary
                            and (type(summary["sample_count"]) is not int
                                 or summary["sample_count"] != raw.get("sample_count")))):
                    inconsistent.append(summary)
                    continue
                expected = raw["summary_seconds"]
                if "mean" in key:
                    values = raw.get("raw_value")
                    unit = raw.get("unit")
                    if (not isinstance(values, list) or not values
                            or unit not in ("seconds", "milliseconds")
                            or not all(_positive(value) for value in values)):
                        unverifiable.append(summary)
                        continue
                    factor = 1000 if unit == "milliseconds" else 1
                    expected = statistics.mean(value / factor for value in values)
                if _same_timing(summary.get("summary_seconds"), expected):
                    consistent.append(summary)
                else:
                    inconsistent.append(summary)
            if inconsistent:
                inconsistent_summary_ids.update(summary["record_id"] for summary in inconsistent)
            generic_evaluations.append((raw, "checked", matched_summaries, consistent, inconsistent, unverifiable))

        # Apply generic alias dispositions in fixed precedence passes so output
        # is independent of record ordering when multiple raw keys share summaries.
        failing_checked = [
            entry for entry in generic_evaluations
            if entry[1] == "checked"
            and (entry[4] or any(summary["record_id"] in inconsistent_summary_ids
                                 for summary in (*entry[3], *entry[5])))
        ]
        passing_checked = [
            entry for entry in generic_evaluations
            if entry[1] == "checked" and entry not in failing_checked
        ]
        for raw, _, _, consistent, inconsistent, unverifiable in failing_checked:
            reasons.setdefault(raw["record_id"], "INCONSISTENT_TIMING_ALIASES")
            for summary in inconsistent:
                reasons.setdefault(summary["record_id"], "INCONSISTENT_TIMING_ALIASES")
            for summary in (*consistent, *unverifiable):
                if summary["record_id"] in inconsistent_summary_ids:
                    reasons.setdefault(summary["record_id"], "INCONSISTENT_TIMING_ALIASES")
        for _, status, matched_summaries, _, _, _ in generic_evaluations:
            if status == "unqualified":
                for summary, _ in matched_summaries:
                    reasons.setdefault(summary["record_id"], "UNQUALIFIED_TIMING_ALIAS_SOURCE")
        for _, _, _, consistent, _, unverifiable in failing_checked:
            for summary in (*consistent, *unverifiable):
                reasons.setdefault(summary["record_id"], "UNQUALIFIED_TIMING_ALIAS_SOURCE")
        for _, _, _, _, _, unverifiable in passing_checked:
            for summary in unverifiable:
                reasons.setdefault(summary["record_id"], "UNVERIFIABLE_TIMING_ALIASES")
        for _, _, _, consistent, _, _ in passing_checked:
            for summary in consistent:
                reasons.setdefault(summary["record_id"], "SUMMARY_ALIAS_OF_RETAINED_RAW_SAMPLES")
    return reasons


def _valid_job_metadata(item):
    return (all(isinstance(item.get(key), str) and item[key].strip()
                for key in ("job_id", "campaign_id", "suite_or_lane", "raw_path"))
            and isinstance(item.get("configuration"), dict))


def _valid_record_metadata(record):
    """Check fields used by alias matching and normalized output."""
    pointer = record.get("raw_pointer")
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        return False
    if not isinstance(record.get("row_pointer"), str):
        return False
    for key in ("source_commit", "source_fingerprint", "raw_sha256"):
        value = record.get(key)
        if value is not None and not isinstance(value, str):
            return False
    for key in ("timing_key", "statistic"):
        if key in record and (not isinstance(record[key], str) or not record[key].strip()):
            return False
    if "sample_count" in record and (type(record["sample_count"]) is not int or record["sample_count"] < 1):
        return False
    raw_eligible = record.get("raw_performance_eligible")
    return raw_eligible is None or type(raw_eligible) is bool


def _external_required_metadata_reason(item, *, record=False):
    """Check external ingress shapes before aliases or display serialization.

    Equality with a job is not type validation. Unknown optional thread fields
    remain unknown; this gate does not infer thread counts or qualification.
    """
    if not _valid_job_metadata(item):
        return "EXTERNAL_ADAPTER_REQUIRED_METADATA_INVALID"
    cpu = item.get("cpu_thread_profile")
    if not isinstance(cpu, dict):
        return "EXTERNAL_ADAPTER_REQUIRED_METADATA_INVALID"
    requested = cpu.get("requested_cap")
    if requested is not None and (type(requested) is not int or requested < 1):
        return "EXTERNAL_ADAPTER_REQUIRED_METADATA_INVALID"
    for key in ("observed_pool_threads", "observed_torch_threads"):
        values = cpu.get(key)
        if values is not None and not (
                type(values) is int and values > 0
                or isinstance(values, list) and all(type(value) is int and value > 0 for value in values)):
            return "EXTERNAL_ADAPTER_REQUIRED_METADATA_INVALID"
    for key in ("cap_verified", "all_observed_equal_requested"):
        if key in cpu and type(cpu[key]) is not bool:
            return "EXTERNAL_ADAPTER_REQUIRED_METADATA_INVALID"
    if "claim" in cpu and not isinstance(cpu["claim"], str):
        return "EXTERNAL_ADAPTER_REQUIRED_METADATA_INVALID"
    if record and (not _valid_record_metadata(item) or not item["row_pointer"].strip()
                   or "timing_key" not in item):
        return "EXTERNAL_ADAPTER_REQUIRED_METADATA_INVALID"
    return None


def _external_lineage_reason(document, record):
    """External adapters require one consistent job and campaign provenance."""
    jobs = document.get("jobs", [])
    campaigns = document.get("campaigns", [])
    if not isinstance(jobs, list) or not isinstance(campaigns, list):
        return "EXTERNAL_ADAPTER_LINEAGE_MISMATCH"
    jobs = [item for item in jobs if isinstance(item, dict) and item.get("job_id") == record.get("job_id")]
    campaigns = [item for item in campaigns if isinstance(item, dict) and item.get("campaign_id") == record.get("campaign_id")]
    if len(jobs) != 1 or len(campaigns) != 1:
        return "EXTERNAL_ADAPTER_LINEAGE_MISMATCH"
    job, campaign = jobs[0], campaigns[0]
    reason = _external_required_metadata_reason(job)
    if reason:
        return reason
    fields = ("campaign_id", "source_commit", "source_fingerprint", "raw_path", "raw_sha256",
              "suite_or_lane", "configuration", "cpu_thread_profile", "environment",
              "validation_status", "correctness_status")
    if (any(key not in job or job[key] != record.get(key) for key in fields)
            or any(campaign.get(key) != record.get(key) for key in ("source_commit", "source_fingerprint"))
            or campaign.get("integrity_errors") or job.get("evidence_errors")
            or job.get("performance_eligible") is not False or job.get("canonical_dashboard_ready") is not False):
        return "EXTERNAL_ADAPTER_LINEAGE_MISMATCH"
    return None


def _external_framework_version(record):
    """Optional version metadata is unknown when absent, never inferred locally.

    Null optional containers/versions also mean unrecorded. Other non-object
    containers or non-string/blank versions are malformed, not provenance.
    """
    environment = record.get("environment")
    if environment is None:
        return None, None
    if not isinstance(environment, dict):
        return None, "EXTERNAL_ADAPTER_VERSION_METADATA_INVALID"
    packages = environment.get("runtime_packages")
    if packages is None:
        return None, None
    if not isinstance(packages, dict):
        return None, "EXTERNAL_ADAPTER_VERSION_METADATA_INVALID"
    version = packages.get("scikit-learn")
    if version is not None and (not isinstance(version, str) or not version.strip()):
        return None, "EXTERNAL_ADAPTER_VERSION_METADATA_INVALID"
    return version, None


def _display_reason(record):
    if (record.get("validation_status") != "validated_diagnostic"
            or record.get("correctness_status") not in ("complete", "pass", "passed", "success")
            or record.get("evidence_errors")):
        return "CORRECTNESS_OR_EVIDENCE_NOT_QUALIFIED"
    path = record.get("raw_pointer", "")
    if (record.get("suite_or_lane") == "six-family-cv"
            and record.get("source_schema") != "statgpu-scoped-cv-candidate-v2"
            and isinstance(path, str)
            and re.fullmatch(r"/results/\d+/(?:clean_public_fit/(?:raw_seconds|timing/median_seconds|repeat_samples/\d+/total_fit_ms)|case/runs/\d+/(?:timing|repeat_samples/\d+)/(?:cv_evaluation_ms|final_refit_ms|total_fit_ms))", path)):
        return "CV_ALIAS_BINDING_REQUIRES_REEXPORT"
    scope = record.get("timing_scope")
    if not isinstance(scope, str) or not scope.strip():
        return "TIMING_SCOPE_NOT_RECORDED"
    duration = record.get("summary_seconds")
    if not _positive(duration) or not _positive(duration * 1000.0):
        return "NO_POSITIVE_REPRESENTABLE_TIMING"
    return None


def normalize_preview(document, filepath, env_id):
    runs, models, withheld = [], {}, []
    records = document["records"]
    seen = set()
    external_checks = {}
    alias_candidates = []
    observations = {}
    invalid_metadata = {}
    for record in records:
        if not isinstance(record, dict): raise ValueError("Nonobject diagnostic record")
        rid = record.get("record_id")
        if not isinstance(rid, str) or not rid or rid in seen: raise ValueError("Missing/duplicate diagnostic record ID")
        seen.add(rid)
        if record.get("performance_eligible") is not False or record.get("canonical_dashboard_ready") is not False:
            raise ValueError("Diagnostic record attempted performance promotion")
        context = record.get("context")
        observation, pointer_reason = _cv_observation(record)
        if isinstance(context, dict) and context.get("framework") == "sklearn":
            identity, identity_reason = _identity(record)
            ingress_reason = _external_required_metadata_reason(record, record=True)
            if ingress_reason:
                reason = identity_reason or ingress_reason
            else:
                reason = _display_reason(record) or identity_reason or _external_lineage_reason(document, record)
            version, version_reason = _external_framework_version(record) if not reason else (None, None)
            reason = reason or version_reason
            external_checks[rid] = identity, version, reason
            if reason:
                continue
        elif not isinstance(record.get("cpu_thread_profile", {}), dict):
            invalid_metadata[rid] = "INVALID_CPU_THREAD_PROFILE"
            if pointer_reason or not _valid_alias_routing(record, observation):
                continue
        elif not _valid_job_metadata(record) or not _valid_record_metadata(record):
            invalid_metadata[rid] = "INVALID_NATIVE_TIMING_METADATA"
            if pointer_reason or not _valid_alias_routing(record, observation):
                continue
        if pointer_reason:
            invalid_metadata.setdefault(rid, pointer_reason)
            continue
        observations[rid] = observation
        alias_candidates.append(record)
    alias_reasons = _alias_dispositions(alias_candidates, observations, invalid_metadata)
    source_hash = hashlib.sha256(filepath.read_bytes()).hexdigest()
    for record in records:
        rid = record["record_id"]
        external = rid in external_checks
        if external:
            identity, framework_version, reason = external_checks[rid]
        else:
            identity, identity_reason = _identity(record)
            reason = _display_reason(record) or identity_reason
        reason = reason or invalid_metadata.get(rid) or alias_reasons.get(rid)
        if not reason:
            duration_ms = _duration_ms(record, external=external)
            if not _positive(duration_ms):
                reason = "NO_POSITIVE_REPRESENTABLE_TIMING"
        if reason:
            withheld.append({"record_id": rid, "reason": reason, "raw_pointer": record.get("raw_pointer")})
            continue
        context = record["context"]
        scope = record["timing_scope"]
        observation = observations[rid]
        if observation and "/case/runs/" in record["raw_pointer"]:
            scope += "; recorded phase: " + observation[1].removesuffix("_ms")
        model_id = record["suite_or_lane"] + ":" + identity["case"]
        models[model_id] = {"model_id": model_id, "primary_category_id": CATEGORY["category_id"], "category_ids": [CATEGORY["category_id"]]}
        scale = {"scale_key": f"n{identity['n']}_p{identity['p']}", "n_samples": identity["n"], "n_features": identity["p"],
                 "label": f"{identity['n']} observations" if identity["p"] == 0 else f"{identity['n']}×{identity['p']}"}
        if identity["p"] == 0: scale["feature_dimension_kind"] = "not_applicable"
        cpu = record.get("cpu_thread_profile", {})
        evidence = {"qualification": "diagnostic_only", "correctness_status": record["correctness_status"],
                    "validation_status": record["validation_status"], "performance_eligible": False,
                    "canonical_dashboard_ready": False, "machine_verified_exclusivity": False,
                    "raw_pointer": record["raw_pointer"], "source_commit": record.get("source_commit"),
                    "source_fingerprint": record.get("source_fingerprint"),
                    "cpu_threads_requested": cpu.get("requested_cap"), "cpu_threads_observed": cpu.get("observed_pool_threads"),
                    "raw_performance_eligible": record.get("raw_performance_eligible"), "evidence_errors": []}
        if "observed_torch_threads" in cpu:
            evidence["cpu_threads_observed_torch"] = cpu["observed_torch_threads"]
        attestation = record.get("operator_attestation")
        if attestation is not None: evidence["operator_attestation"] = attestation
        timing = {"duration_ms": duration_ms, "scope": scope, "unit": "ms", "source_file": filepath.name}
        if external:
            timing.update(statistic="median_of_recorded_samples", sample_count=context["repeats"], quality="measured")
        else:
            timing.update(statistic=record.get("statistic", "not_recorded"),
                          quality="measured" if "sample_count" in record else "reported")
            if "sample_count" in record:
                timing["sample_count"] = record["sample_count"]
        local_env = env_id + "-" + hashlib.sha256(_canonical([record.get("environment"), record.get("source_commit"), cpu]).encode()).hexdigest()[:12]
        run = {"run_id": _identifier("diagnostic", rid), "env_id": local_env, "category_ids": [CATEGORY["category_id"]],
               "model_id": model_id, "framework": identity.get("framework", "statgpu"), "backend": identity["backend"], "scale": scale,
               "benchmark_session_id": record["campaign_id"], "comparison_id": "diagnostic:" + record["job_id"],
               "case_id": _identifier("case", [record["campaign_id"], record["job_id"], identity, record["row_pointer"], context.get("problem")]),
               "method_config_id": _identifier("method", [record["configuration"], cpu, scope, record["raw_pointer"]]),
               "parameters": {"diagnostic_only": True, "scope": scope, "original_context": context,
                              "raw_path": record["raw_path"], "raw_sha256": record.get("raw_sha256")},
               "source": {"source_id": "transitional:qualification-preview:" + source_hash[:16], "file": filepath.name,
                          "original_path": str(filepath), "sha256": source_hash, "date": "unknown",
                          "parser": "qualification_preview", "parser_version": "1.0"},
               "metrics": {"operation_timing": timing}, "evidence": evidence}
        if external:
            run["parameters"]["external_adapter"] = SKLEARN_ADAPTER
            run["parameters"]["external_adapter_provenance"] = {
                "source_schema": record["source_schema"], "device": "cpu",
                "summary_semantics": "recorded median validated against embedded repeat samples",
                "repeat_sample_count": context["repeats"],
                "framework_version": framework_version,
            }
        runs.append(run)
    return runs, sorted(models.values(), key=lambda row: row["model_id"]), withheld


def parse_qualification_preview(filepath: Path, env_id: str):
    document = _read(filepath)
    runs, models, withheld = normalize_preview(document, filepath, env_id)
    warnings = [f"{row['record_id']}: unavailable normalized display ({row['reason']}); retained in diagnostic preview" for row in withheld]
    return runs, models, warnings
