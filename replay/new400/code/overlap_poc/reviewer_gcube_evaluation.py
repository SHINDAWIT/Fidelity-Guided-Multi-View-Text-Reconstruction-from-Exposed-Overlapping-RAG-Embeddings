"""CPU-only evaluation of the sealed strict-GTR common-geometry matrix.

Candidate generation and reference-based evaluation are intentionally separated:
every assembly function in this module consumes only candidate IDs, fidelity
scores, and the public geometry.  References enter only after predictions exist.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .reconstruction import Candidate
from .reviewer_experiments import fixed_coordinate_policy_assembly
from .reviewer_gcube_strict_cohort import (
    CONTENT_LENGTH,
    MAIN_N,
    SENSITIVITY_N,
    SOURCE_LENGTH,
    load_completed_cohort,
)
from .reviewer_hardcase_diagnostics import boundary_diagnostics
from .stage5d_assembly import _document_score, fixed_coordinate_fidelity_assembly

GENERATION_SCHEMA = "gcube-strict-gtr-generation-record-v1"
EVALUATION_SCHEMA = "gcube-strict-gtr-evaluation-v1"
CORE_CORRECTION_SCOPES = {"50": "all"}
CORE_PRIMARY_CORRECTIONS = (50,)
EXPECTED_CORE_RECORDS = 2 * MAIN_N * 17
# Non-core compatibility constants for the superseded budget draft.
CORRECTIONS = (1, 20)
SENSITIVITY_CORRECTION = 50
EXPECTED_MAIN_RECORDS = 2 * MAIN_N * len(CORRECTIONS) * 17
EXPECTED_SENSITIVITY_RECORDS = 2 * SENSITIVITY_N * 17
STEP50_SCOPES = {"sensitivity60": SENSITIVITY_N, "main200": MAIN_N}
CONFIRMATORY_DRAWS = 100_000
BOOTSTRAP_SEED = 20261103
PRIMARY_FAMILY_SIZE = 12
SENSITIVITY_FAMILY_SIZE = 6
HARDCASE_MIN_BOUNDARIES = 20
HARDCASE_MIN_COMPONENTS = 15
HARDCASE_MIN_VALID_DRAWS = 95_000
HARDCASE_MAX_CI_WIDTH = 0.4
METHODS_BY_GEOMETRY = {
    "G15": ("fc_l", "fc_r", "fc_center", "fc_f"),
    "G20": ("fc_l", "fc_r", "fc_center", "fc_f"),
    "NO": ("no_concat",),
}
STRIDES = {"G15": 15, "G20": 20}


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"expected JSON object at {path}:{line_number}")
            rows.append(value)
    return rows


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_core_analysis_protocol(plan: Mapping[str, Any]) -> dict[str, Any]:
    expected = {
        "schema": "gcube-strict-gtr-analysis-protocol-v1", "status": "FROZEN",
        "correction_scopes": CORE_CORRECTION_SCOPES,
        "primary_corrections": list(CORE_PRIMARY_CORRECTIONS),
        "bootstrap_draws": CONFIRMATORY_DRAWS, "family_size": PRIMARY_FAMILY_SIZE,
    }
    if (plan.get("correction_scopes") != CORE_CORRECTION_SCOPES or
            plan.get("primary_corrections") != list(CORE_PRIMARY_CORRECTIONS) or
            plan.get("analysis_protocol") != expected):
        raise ValueError("generation plan is not the frozen C50-core analysis protocol")
    return expected


def _record_key(row: Mapping[str, Any]) -> tuple[str, str, str, int]:
    return (str(row["dataset"]), str(row["parent_id"]),
            str(row["window_key"]), int(row["correction_steps"]))


def _validate_correction_scopes(correction_scopes: Mapping[str, str]) -> dict[int, str]:
    scopes: dict[int, str] = {}
    for raw_correction, scope in correction_scopes.items():
        correction = int(raw_correction)
        if correction not in {1, 20, 50} or scope not in {"all", "sensitivity60"}:
            raise ValueError("unsupported correction scope")
        if scope == "sensitivity60" and correction != 50:
            raise ValueError("sensitivity60 is only defined for correction50")
        scopes[correction] = scope
    if not scopes:
        raise ValueError("at least one correction scope is required")
    return scopes


def draft_correction_scopes(step50_scope: str = "sensitivity60") -> dict[str, str]:
    """Explicitly opt into the superseded c1/c20 plus optional-c50 draft."""

    if step50_scope not in STEP50_SCOPES:
        raise ValueError(f"unsupported step50_scope: {step50_scope}")
    return {"1": "all", "20": "all",
            "50": "all" if step50_scope == "main200" else "sensitivity60"}


def expected_candidate_keys(documents: Sequence[Mapping[str, Any]], *,
                            correction_scopes: Mapping[str, str] = CORE_CORRECTION_SCOPES
                            ) -> set[tuple[str, str, str, int]]:
    """Return the exact record registry frozen by the analysis protocol."""

    scopes = _validate_correction_scopes(correction_scopes)
    keys: set[tuple[str, str, str, int]] = set()
    for document in documents:
        for correction, scope in scopes.items():
            if scope == "sensitivity60" and not document.get("sensitivity"):
                continue
            for window in document["windows"]:
                keys.add((str(document["dataset"]), str(document["parent_id"]),
                          str(window["window_key"]), correction))
    return keys


def index_candidate_records(records: Sequence[Mapping[str, Any]], documents: Sequence[Mapping[str, Any]], *,
                            correction_scopes: Mapping[str, str] = CORE_CORRECTION_SCOPES):
    """Validate record shape and return an index without silently dropping errors."""

    expected = expected_candidate_keys(documents, correction_scopes=correction_scopes)
    indexed: dict[tuple[str, str, str, int], Mapping[str, Any]] = {}
    errors: list[str] = []
    for row_number, row in enumerate(records, 1):
        try:
            key = _record_key(row)
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"invalid_key:{row_number}:{exc}")
            continue
        if key in indexed:
            errors.append(f"duplicate:{'/'.join(map(str, key))}")
            continue
        indexed[key] = row
        if row.get("schema") != GENERATION_SCHEMA:
            errors.append(f"schema:{'/'.join(map(str, key))}")
        if key not in expected:
            errors.append(f"unexpected:{'/'.join(map(str, key))}")
        if row.get("status") not in {"ok", "failed"}:
            errors.append(f"status:{'/'.join(map(str, key))}")
        scientific = row.get("scientific_digest")
        unsigned = {name: value for name, value in row.items() if name != "scientific_digest"}
        if not isinstance(scientific, str) or scientific != _digest(unsigned):
            errors.append(f"scientific_digest:{'/'.join(map(str, key))}")
    missing = sorted(expected - set(indexed))
    errors.extend(f"missing:{'/'.join(map(str, key))}" for key in missing)
    return indexed, errors


def _candidate(row: Mapping[str, Any], *, expected_length: int) -> Candidate:
    if row.get("status") != "ok":
        raise ValueError("candidate_failed")
    ids = row.get("content_ids")
    raw_ids = row.get("raw_content_ids")
    score = row.get("local_score")
    if (not isinstance(ids, list) or any(isinstance(value, bool) or not isinstance(value, int)
                                        for value in ids)):
        raise ValueError("invalid_content_ids")
    if len(ids) > expected_length:
        raise ValueError("effective_candidate_exceeds_window")
    if (not isinstance(raw_ids, list) or any(isinstance(value, bool) or not isinstance(value, int)
                                            for value in raw_ids)):
        raise ValueError("invalid_raw_content_ids")
    if ids != raw_ids[:expected_length]:
        raise ValueError("effective_candidate_not_canonical_crop")
    if not isinstance(score, (int, float)) or isinstance(score, bool) or not math.isfinite(float(score)):
        raise ValueError("invalid_local_score")
    return Candidate(str(row.get("generated_text", "")), float(score),
                     int(row["correction_steps"]), 0,
                     str(row["scientific_digest"]), tuple(ids))


def _unavailable_score(reason: str) -> dict[str, Any]:
    return {
        "status": "NA", "failure_reason": reason, "prediction_length": None,
        "source_token_count": SOURCE_LENGTH, "exact_matched_token_count": 0,
        "token_recovery": 0.0, "edit_distance": None,
        "normalized_edit_similarity": None, "document_exact": False,
        "substitution_count": None, "prediction_insertion_count": None,
        "reference_deletion_count": SOURCE_LENGTH, "exact_reference_positions": [],
    }


def assemble_document(document: Mapping[str, Any], indexed: Mapping[tuple[str, str, str, int], Mapping[str, Any]],
                      correction_steps: int) -> dict[str, Any]:
    """Assemble all policies without consulting a reference or repairing output."""

    windows = {str(window["window_key"]): window for window in document["windows"]}
    prefix = (str(document["dataset"]), str(document["parent_id"]))
    predictions: dict[str, dict[str, Any]] = {}
    for geometry, stride in STRIDES.items():
        aliases = [str(value) for value in document["geometry_aliases"][geometry]]
        candidates: list[Candidate] = []
        failure = None
        for key in aliases:
            row = indexed.get((*prefix, key, correction_steps))
            if row is None:
                failure = f"missing_candidate:{key}"
                break
            if str(row.get("component_id")) != str(document["component_id"]):
                failure = f"component_mismatch:{key}"
                break
            try:
                candidates.append(_candidate(row, expected_length=int(windows[key]["length"])))
            except ValueError as exc:
                failure = f"{exc}:{key}"
                break
        if failure:
            predictions[geometry] = {method: {"status": "NA", "failure_reason": failure}
                                     for method in METHODS_BY_GEOMETRY[geometry]}
            continue
        values = tuple(candidates)
        predictions[geometry] = {
            "fc_l": {"status": "complete", "content_ids": list(fixed_coordinate_policy_assembly(
                values, policy="left", content_tokens=CONTENT_LENGTH, stride=stride))},
            "fc_r": {"status": "complete", "content_ids": list(fixed_coordinate_policy_assembly(
                values, policy="right", content_tokens=CONTENT_LENGTH, stride=stride))},
            "fc_center": {"status": "complete", "content_ids": list(fixed_coordinate_policy_assembly(
                values, policy="center", content_tokens=CONTENT_LENGTH, stride=stride))},
            "fc_f": {"status": "complete", "content_ids": list(fixed_coordinate_fidelity_assembly(
                values, content_tokens=CONTENT_LENGTH, stride=stride))},
        }

    no_ids: list[int] = []
    no_failure = None
    for key in map(str, document["geometry_aliases"]["NO"]):
        row = indexed.get((*prefix, key, correction_steps))
        if row is None:
            no_failure = f"missing_candidate:{key}"
            break
        if str(row.get("component_id")) != str(document["component_id"]):
            no_failure = f"component_mismatch:{key}"
            break
        try:
            candidate = _candidate(row, expected_length=int(windows[key]["length"]))
        except ValueError as exc:
            no_failure = f"{exc}:{key}"
            break
        no_ids.extend(candidate.content_ids)
    predictions["NO"] = {"no_concat": ({"status": "NA", "failure_reason": no_failure}
                                             if no_failure else
                                             {"status": "complete", "content_ids": no_ids})}
    return predictions


def score_document(document: Mapping[str, Any], predictions: Mapping[str, Mapping[str, Mapping[str, Any]]],
                   correction_steps: int) -> dict[str, Any]:
    reference = tuple(int(value) for value in document["reference_ids"])
    if len(reference) != SOURCE_LENGTH:
        raise ValueError("strict GTR reference must contain exactly 151 IDs")
    metrics: dict[str, dict[str, Any]] = {}
    for geometry, methods in predictions.items():
        metrics[geometry] = {}
        for method, prediction in methods.items():
            if prediction["status"] != "complete":
                metrics[geometry][method] = _unavailable_score(str(prediction["failure_reason"]))
            else:
                metrics[geometry][method] = {
                    "status": "complete", "failure_reason": None,
                    **_document_score(prediction["content_ids"], reference),
                }
    return {
        "dataset": str(document["dataset"]), "parent_id": str(document["parent_id"]),
        "component_id": str(document["component_id"]), "correction_steps": correction_steps,
        "sensitivity": bool(document.get("sensitivity")), "metrics": metrics,
    }


def evaluate_documents(documents: Sequence[Mapping[str, Any]], records: Sequence[Mapping[str, Any]], *,
                       correction_scopes: Mapping[str, str] = CORE_CORRECTION_SCOPES):
    scopes = _validate_correction_scopes(correction_scopes)
    indexed, index_errors = index_candidate_records(
        records, documents, correction_scopes=correction_scopes)
    rows: list[dict[str, Any]] = []
    assemblies: dict[tuple[str, str, int], dict[str, Any]] = {}
    for document in documents:
        for correction, scope in scopes.items():
            if scope == "sensitivity60" and not document.get("sensitivity"):
                continue
            predictions = assemble_document(document, indexed, correction)
            key = (str(document["dataset"]), str(document["parent_id"]), correction)
            assemblies[key] = predictions
            rows.append(score_document(document, predictions, correction))
    complete_metrics = sum(
        metric["status"] == "complete" for row in rows for methods in row["metrics"].values()
        for metric in methods.values())
    total_metrics = sum(len(methods) for row in rows for methods in row["metrics"].values())
    return {
        "status": "complete" if not index_errors and complete_metrics == total_metrics else "INCOMPLETE_EXECUTION",
        "index_errors": index_errors, "rows": rows, "assemblies": assemblies,
        "coverage": {"correction_scopes": {str(key): value for key, value in scopes.items()},
                     "expected_unique_records": len(expected_candidate_keys(
                         documents, correction_scopes=correction_scopes)),
                     "observed_unique_records": len(indexed),
                     "complete_method_documents": complete_metrics,
                     "expected_method_documents": total_metrics},
    }


def aggregate_cells(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    corrections = sorted({int(row["correction_steps"]) for row in rows})
    for dataset in ("nq", "msmarco"):
        for correction in corrections:
            selected = [row for row in rows if row["dataset"] == dataset and
                        row["correction_steps"] == correction]
            for geometry, methods in METHODS_BY_GEOMETRY.items():
                method_values = {}
                for method in methods:
                    values = [row["metrics"][geometry][method] for row in selected]
                    denominator = sum(int(value["source_token_count"]) for value in values)
                    valid = [value for value in values if value["status"] == "complete"]
                    effective_edit_distance = sum(
                        int(value["edit_distance"]) if value["status"] == "complete"
                        else int(value["source_token_count"]) for value in values)
                    method_values[method] = {
                        "documents_expected": len(values), "documents_complete": len(valid),
                        "documents_failed": len(values) - len(valid),
                        "reference_tokens": denominator,
                        "exact_matched_token_count": sum(int(value["exact_matched_token_count"])
                                                         for value in values),
                        "token_recovery": (sum(int(value["exact_matched_token_count"])
                                               for value in values) / denominator
                                           if denominator else None),
                        "normalized_edit_similarity": (max(
                            0.0, 1.0 - effective_edit_distance / denominator)
                            if denominator else None),
                        "document_exact_fraction": (sum(bool(value["document_exact"]) for value in values)
                                                    / len(values) if values else None),
                        "span_exact_match_fraction": (sum(bool(value["document_exact"]) for value in values)
                                                      / len(values) if values else None),
                        "total_edit_distance_with_failures": effective_edit_distance,
                        "total_edit_distance_complete_only": (sum(int(value["edit_distance"])
                                                                  for value in valid) if valid else None),
                        "failure_reasons": dict(Counter(str(value["failure_reason"])
                                                        for value in values if value["status"] != "complete")),
                    }
                cells.append({"dataset": dataset, "geometry": geometry,
                              "correction_steps": correction,
                              "subset": "main200" if len(selected) == MAIN_N else "sensitivity60",
                              "methods": method_values})
    return cells


def summarize_cost(records: Sequence[Mapping[str, Any]], documents: int) -> dict[str, Any]:
    seconds = [float(row["seconds"]) for row in records
               if isinstance(row.get("seconds"), (int, float)) and
               not isinstance(row.get("seconds"), bool) and math.isfinite(float(row["seconds"]))]
    return {
        "documents": documents,
        "unique_generation_records": len(records),
        "logical_policy_aliases": documents * 21,
        "policy_candidate_counts_per_document": {"G15": 9, "G20": 7, "NO": 5},
        "same_candidates_reused_across_fc_policies": True,
        "successful_records": sum(row.get("status") == "ok" for row in records),
        "failed_records": sum(row.get("status") == "failed" for row in records),
        "summed_generation_seconds": sum(seconds),
        "generation_timing_records": len(seconds),
    }


def _chunked_bootstrap(matrix: np.ndarray, *, draws: int, seed: int,
                       batch_size: int = 512) -> np.ndarray:
    if matrix.ndim != 2 or matrix.shape[1] == 0 or draws < 1:
        raise ValueError("bootstrap matrix and draw count must be positive")
    samples = np.empty((matrix.shape[0], draws), dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(seed))
    offset = 0
    while offset < draws:
        width = min(batch_size, draws - offset)
        indices = rng.integers(0, matrix.shape[1], size=(width, matrix.shape[1]))
        samples[:, offset:offset + width] = matrix[:, indices].mean(axis=2)
        offset += width
    return samples


def paired_bootstrap_family(differences: Mapping[str, Sequence[float]], *, draws: int,
                            family_size: int, seed: int = BOOTSTRAP_SEED,
                            alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    labels = list(differences)
    arrays = [np.asarray(differences[label], dtype=np.float64) for label in labels]
    if not arrays or len({len(value) for value in arrays}) != 1 or not len(arrays[0]):
        raise ValueError("paired family needs equal nonempty component arrays")
    if any(not np.isfinite(value).all() for value in arrays):
        raise ValueError("paired family contains nonfinite values")
    matrix = np.stack(arrays)
    samples = _chunked_bootstrap(matrix, draws=draws, seed=seed)
    tail = alpha / (2 * family_size)
    output: dict[str, dict[str, Any]] = {}
    registry_complete = draws == CONFIRMATORY_DRAWS
    for index, label in enumerate(labels):
        pointwise = np.quantile(samples[index], (alpha / 2, 1 - alpha / 2))
        adjusted = np.quantile(samples[index], (tail, 1 - tail))
        raw = matrix[index]
        output[label] = {
            "components": matrix.shape[1], "mean_difference_pp": float(raw.mean()),
            "pointwise_ci_pp": [float(pointwise[0]), float(pointwise[1])],
            "bonferroni_ci_pp": [float(adjusted[0]), float(adjusted[1])],
            "wins": int((raw > 0).sum()), "ties": int((raw == 0).sum()),
            "losses": int((raw < 0).sum()), "bootstrap_draws": draws,
            "registry_complete": registry_complete,
        }
    return output


def primary_contrasts(rows: Sequence[Mapping[str, Any]], *, draws: int,
                      coverage_complete: bool,
                      primary_corrections: Sequence[int] = CORE_PRIMARY_CORRECTIONS
                      ) -> dict[str, Any]:
    corrections = tuple(int(value) for value in primary_corrections)
    family_size = 2 * len(STRIDES) * len(corrections) * 3
    output: list[dict[str, Any]] = []
    for dataset_index, dataset in enumerate(("nq", "msmarco")):
        selected = [row for row in rows if row["dataset"] == dataset and
                    row["correction_steps"] in corrections]
        by_key = {(row["component_id"], row["correction_steps"]): row for row in selected}
        differences: dict[str, list[float]] = {}
        for correction in corrections:
            components = sorted(row["component_id"] for row in selected
                                if row["correction_steps"] == correction)
            for geometry in STRIDES:
                for baseline in ("fc_r", "fc_center", "no_concat"):
                    label = f"c{correction}:{geometry}:fc_f_minus_{baseline}"
                    differences[label] = []
                    for component in components:
                        row = by_key[(component, correction)]
                        proposed = row["metrics"][geometry]["fc_f"]["token_recovery"]
                        base_geometry = "NO" if baseline == "no_concat" else geometry
                        base = row["metrics"][base_geometry][baseline]["token_recovery"]
                        differences[label].append((proposed - base) * 100)
        boot = paired_bootstrap_family(differences, draws=draws,
                                       family_size=family_size,
                                       seed=BOOTSTRAP_SEED + dataset_index)
        for label, result in boot.items():
            correction, geometry, contrast = label.split(":")
            result["positive_claim_supported"] = bool(
                coverage_complete and result["registry_complete"] and
                result["bonferroni_ci_pp"][0] > 0)
            output.append({"dataset": dataset, "correction_steps": int(correction[1:]),
                           "geometry": geometry, "contrast": contrast, "result": result})
    return {"status": ("complete" if coverage_complete and draws == CONFIRMATORY_DRAWS
                        else "INCOMPLETE_OR_SMOKE_ONLY"),
            "family_size": family_size, "alpha": .05, "contrasts": output}


def sensitivity_contrasts(rows: Sequence[Mapping[str, Any]], *, draws: int,
                          coverage_complete: bool) -> dict[str, Any]:
    differences: dict[str, list[float]] = {}
    for dataset in ("nq", "msmarco"):
        subset = [row for row in rows if row["dataset"] == dataset and row["sensitivity"]]
        indexed = {(row["component_id"], row["correction_steps"]): row for row in subset}
        components = sorted({row["component_id"] for row in subset if row["correction_steps"] == 50})
        for geometry, method in (("G15", "fc_f"), ("G20", "fc_f"), ("NO", "no_concat")):
            label = f"{dataset}:{geometry}"
            differences[label] = [
                (indexed[(component, 50)]["metrics"][geometry][method]["token_recovery"] -
                 indexed[(component, 20)]["metrics"][geometry][method]["token_recovery"]) * 100
                for component in components
            ]
    # Component sets differ by corpus, so preserve joint draws within each corpus.
    output = []
    for dataset_index, dataset in enumerate(("nq", "msmarco")):
        family = {label: value for label, value in differences.items() if label.startswith(dataset + ":")}
        boot = paired_bootstrap_family(family, draws=draws, family_size=SENSITIVITY_FAMILY_SIZE,
                                       seed=BOOTSTRAP_SEED + 100 + dataset_index)
        for label, result in boot.items():
            result["margin_pp"] = [-0.5, 0.5]
            result["equivalence_supported"] = bool(
                coverage_complete and result["registry_complete"] and
                result["bonferroni_ci_pp"][0] > -0.5 and
                result["bonferroni_ci_pp"][1] < 0.5)
            output.append({"dataset": dataset, "geometry": label.split(":")[1],
                           "contrast": "c50_minus_c20_matched_first60", "result": result})
    return {"status": ("complete" if coverage_complete and draws == CONFIRMATORY_DRAWS
                        else "INCOMPLETE_OR_SMOKE_ONLY"),
            "family_size": SENSITIVITY_FAMILY_SIZE, "alpha": .05, "contrasts": output}


def _conditional_cluster_bootstrap(numerators: Sequence[int], denominators: Sequence[int], *,
                                   draws: int, seed: int) -> dict[str, Any]:
    numer = np.asarray(numerators, dtype=np.int64)
    denom = np.asarray(denominators, dtype=np.int64)
    rng = np.random.Generator(np.random.PCG64(seed))
    values = np.empty(draws, dtype=np.float64)
    valid = 0
    offset = 0
    while offset < draws:
        width = min(512, draws - offset)
        indices = rng.integers(0, len(numer), size=(width, len(numer)))
        sample_den = denom[indices].sum(axis=1)
        sample_num = numer[indices].sum(axis=1)
        mask = sample_den > 0
        count = int(mask.sum())
        values[valid:valid + count] = sample_num[mask] / sample_den[mask]
        valid += count
        offset += width
    point = int(numer.sum()) / int(denom.sum()) if int(denom.sum()) else None
    ci = np.quantile(values[:valid], (.025, .975)).tolist() if valid else [None, None]
    return {"point": point, "ci95": ci, "valid_bootstrap_draws": valid,
            "bootstrap_draws": draws}


def _finalize_hardcase_metric(metric: dict[str, Any], *, boundary_support: int,
                              component_support: int) -> dict[str, Any]:
    ci = metric["ci95"]
    width = None if ci[0] is None else float(ci[1] - ci[0])
    metric["ci_width"] = width
    metric["informative_boundary_count"] = boundary_support
    metric["informative_component_count"] = component_support
    metric["status"] = (
        "OK" if boundary_support >= HARDCASE_MIN_BOUNDARIES and
        component_support >= HARDCASE_MIN_COMPONENTS and
        metric["valid_bootstrap_draws"] >= HARDCASE_MIN_VALID_DRAWS and
        width is not None and width <= HARDCASE_MAX_CI_WIDTH else "INCONCLUSIVE")
    return metric


def hardcase_diagnostics(documents: Sequence[Mapping[str, Any]], records: Sequence[Mapping[str, Any]], *,
                         draws: int,
                         correction_scopes: Mapping[str, str] = CORE_CORRECTION_SCOPES
                         ) -> list[dict[str, Any]]:
    scopes = _validate_correction_scopes(correction_scopes)
    indexed, _errors = index_candidate_records(
        records, documents, correction_scopes=correction_scopes)
    results = []
    for dataset_index, dataset in enumerate(("nq", "msmarco")):
        for correction, scope in scopes.items():
            selected = [doc for doc in documents if doc["dataset"] == dataset and
                        (scope == "all" or doc.get("sensitivity"))]
            for geometry_index, (geometry, stride) in enumerate(STRIDES.items()):
                component_rows = []
                for document in selected:
                    windows = {str(window["window_key"]): window for window in document["windows"]}
                    aliases = list(map(str, document["geometry_aliases"][geometry]))
                    candidates = []
                    try:
                        for key in aliases:
                            candidates.append(_candidate(indexed[(dataset, str(document["parent_id"]),
                                                                  key, correction)],
                                                         expected_length=int(windows[key]["length"])))
                    except (KeyError, ValueError):
                        continue
                    geometry_document = {"windows": [windows[key] for key in aliases]}
                    candidate_tuple = tuple(candidates)
                    assembled = {
                        "fc_r": fixed_coordinate_policy_assembly(
                            candidate_tuple, policy="right", content_tokens=CONTENT_LENGTH,
                            stride=stride),
                        "fc_center": fixed_coordinate_policy_assembly(
                            candidate_tuple, policy="center", content_tokens=CONTENT_LENGTH,
                            stride=stride),
                        "fc_f": fixed_coordinate_fidelity_assembly(
                            candidate_tuple, content_tokens=CONTENT_LENGTH, stride=stride),
                    }
                    assembled_exact = {
                        method: _document_score(ids, document["reference_ids"])[
                            "exact_reference_positions"]
                        for method, ids in assembled.items()
                    }
                    boundaries = boundary_diagnostics(geometry_document, candidates,
                                                      content_tokens=CONTENT_LENGTH, stride=stride,
                                                      assembled_exact_positions=assembled_exact)
                    imperfect = [row for row in boundaries if row["window_state"] == "both_imperfect"]
                    component_rows.append((str(document["component_id"]), imperfect))
                supported = [(component, values) for component, values in component_rows if values]
                boundary_count = sum(len(values) for _component, values in supported)
                component_count = len(supported)
                boundary_num = [sum(bool(value["fidelity_success"]) for value in values
                                    if value["informative"]) for _component, values in supported]
                boundary_den = [sum(bool(value["informative"]) for value in values)
                                for _component, values in supported]
                token_num = [sum(int(value["fidelity_token_successes"]) for value in values)
                             for _component, values in supported]
                token_den = [sum(int(value["exactly_one_correct_positions"]) for value in values)
                             for _component, values in supported]
                seed = BOOTSTRAP_SEED + 1000 + dataset_index * 100 + correction + geometry_index
                if supported:
                    owner = _conditional_cluster_bootstrap(boundary_num, boundary_den,
                                                           draws=draws, seed=seed)
                    token = _conditional_cluster_bootstrap(token_num, token_den,
                                                           draws=draws, seed=seed + 10_000)
                else:
                    owner = token = {"point": None, "ci95": [None, None],
                                     "valid_bootstrap_draws": 0, "bootstrap_draws": draws}
                metric_support = (
                    (owner, sum(boundary_den), sum(value > 0 for value in boundary_den)),
                    (token, sum(boundary_den), sum(value > 0 for value in boundary_den)),
                )
                for metric, informative_boundaries, informative_components in metric_support:
                    _finalize_hardcase_metric(
                        metric, boundary_support=informative_boundaries,
                        component_support=informative_components)
                method_comparisons = {}
                for comparison_index, baseline in enumerate(("fc_r", "fc_center")):
                    comparison_num = [sum(
                        int(value["actual_output_recovered_m2"]["fc_f"]) -
                        int(value["actual_output_recovered_m2"][baseline])
                        for value in values if value["informative"])
                        for _component, values in supported]
                    comparison_den = [sum(
                        int(value["m2_count"]) for value in values if value["informative"])
                        for _component, values in supported]
                    if supported:
                        comparison = _conditional_cluster_bootstrap(
                            comparison_num, comparison_den, draws=draws,
                            seed=seed + 20_000 + comparison_index)
                    else:
                        comparison = {"point": None, "ci95": [None, None],
                                      "valid_bootstrap_draws": 0, "bootstrap_draws": draws}
                    _finalize_hardcase_metric(
                        comparison, boundary_support=sum(boundary_den),
                        component_support=sum(value > 0 for value in comparison_den))
                    method_comparisons[f"fc_f_minus_{baseline}"] = comparison
                results.append({
                    "dataset": dataset, "geometry": geometry, "correction_steps": correction,
                    "documents_expected": len(selected), "documents_evaluated": len(component_rows),
                    "both_imperfect_component_count": component_count,
                    "both_imperfect_boundary_count": boundary_count,
                    "fidelity_owner_accuracy": owner, "fidelity_token_success_ratio": token,
                    "method_comparisons": method_comparisons,
                    "thresholds": {"boundaries": HARDCASE_MIN_BOUNDARIES,
                                   "components": HARDCASE_MIN_COMPONENTS,
                                   "valid_bootstrap_draws": HARDCASE_MIN_VALID_DRAWS,
                                   "max_ci_width": HARDCASE_MAX_CI_WIDTH},
                })
    return results


def load_sealed_generation(directory: Path, *, cohort_dir: Path | None = None,
                           allow_relocated_inputs: bool = False) -> list[dict[str, Any]]:
    """Load a generation directory only after its completion seal authenticates it."""

    seal_path = directory / "completion_seal.json"
    if not seal_path.is_file():
        raise ValueError("missing generation completion seal")
    seal = _json(seal_path)
    claimed_scientific = seal.pop("scientific_digest", None)
    if (seal.get("schema") != "gcube-strict-gtr-generation-completion-v1" or
            seal.get("status") not in {"COMPLETE", "COMPLETE_WITH_FAILURES"} or
            claimed_scientific != _digest(seal)):
        raise ValueError("invalid generation completion seal")
    candidates = directory / "candidates.jsonl"
    if not candidates.is_file():
        raise ValueError("sealed generation lacks candidates.jsonl")
    if _sha256(candidates) != seal.get("candidates_sha256"):
        raise ValueError("sealed generation candidate file mismatch")
    for name in ("run_identity.json", "status.json"):
        if not (directory / name).is_file():
            raise ValueError(f"sealed generation lacks {name}")
    identity_path, status_path = directory / "run_identity.json", directory / "status.json"
    identity, status = _json(identity_path), _json(status_path)
    if (identity.get("schema") != "gcube-strict-gtr-generation-run-v1" or
            identity.get("record_schema") != GENERATION_SCHEMA):
        raise ValueError("unexpected generation run identity schema")
    if (seal.get("identity_sha256") != _digest(identity) or
            seal.get("run_identity_sha256") != _sha256(identity_path) or
            seal.get("status_sha256") != _sha256(status_path)):
        raise ValueError("generation metadata binding mismatch")
    if (status.get("status") not in {"COMPLETE", "COMPLETE_WITH_FAILURES"} or
            status.get("identity_sha256") != seal.get("identity_sha256")):
        raise ValueError("generation status is not complete")
    if "deadline_utc" not in status or not (
            status["deadline_utc"] is None or isinstance(status["deadline_utc"], str)):
        raise ValueError("generation status lacks a sealed deadline_utc field")
    if isinstance(status["deadline_utc"], str):
        try:
            deadline = datetime.fromisoformat(status["deadline_utc"].replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("generation deadline_utc is not ISO-8601") from exc
        if deadline.utcoffset() is None or deadline.utcoffset().total_seconds() != 0:
            raise ValueError("generation deadline_utc must use UTC")
    if not isinstance(status.get("recovered_after_last_record_fsync"), bool):
        raise ValueError("generation status lacks recovery provenance")
    if identity.get("run_scope") not in {"main", "calibration"}:
        raise ValueError("generation run_scope must be main or calibration")
    records = _jsonl(candidates)
    if (len(records) != int(seal.get("record_count", -1)) or
            len(records) != int(seal.get("expected_records", -1)) or
            len(records) != int(status.get("completed_records", -1)) or
            len(records) != int(status.get("expected_records", -1))):
        raise ValueError("sealed generation record count mismatch")
    ok = sum(row.get("status") == "ok" for row in records)
    failed = sum(row.get("status") == "failed" for row in records)
    if (ok != int(seal.get("ok_count", -1)) or failed != int(seal.get("failed_count", -1)) or
            ok != int(status.get("ok_records", -1)) or
            failed != int(status.get("failed_records", -1))):
        raise ValueError("sealed generation status counts mismatch")
    if identity.get("input_sha256") != [row.get("input_sha256") for row in records]:
        raise ValueError("generation record ordering/input binding mismatch")
    if any(row.get("dataset") != identity.get("dataset") or
           row.get("correction_steps") != identity.get("correction_steps") for row in records):
        raise ValueError("generation record run identity mismatch")
    if any(row.get("model_identity") != identity.get("model_identity") or
           row.get("recipe_identity") != identity.get("recipe_identity") for row in records):
        raise ValueError("generation record model/recipe identity mismatch")
    if cohort_dir is not None:
        cohort_dir = cohort_dir.resolve()
        cohort_path, cohort_seal = cohort_dir / "cohort.json", cohort_dir / "completion_seal.json"
        path_matches = Path(str(identity.get("cohort_dir", ""))).resolve() == cohort_dir
        if ((not allow_relocated_inputs and not path_matches) or
                identity.get("cohort_sha256") != _sha256(cohort_path) or
                identity.get("cohort_completion_seal_sha256") != _sha256(cohort_seal)):
            raise ValueError("generation run refers to another sealed cohort")
    return records


def load_generation_runs(root: Path, *, cohort_dir: Path,
                         plan_manifest: Path | None = None,
                         allow_relocated_inputs: bool = False,
                         return_protocol: bool = False):
    """Authenticate one run or recursively collect sealed run/shard directories."""

    if (root / "candidates.jsonl").is_file():
        directories = [root]
    else:
        directories = sorted({path.parent for path in root.rglob("completion_seal.json")
                              if (path.parent / "candidates.jsonl").is_file()})
    if not directories:
        raise ValueError("no sealed generation runs found")
    records: list[dict[str, Any]] = []
    identities: list[dict[str, Any]] = []
    bundles: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    for directory in directories:
        run_records = load_sealed_generation(
            directory, cohort_dir=cohort_dir,
            allow_relocated_inputs=allow_relocated_inputs)
        identity = _json(directory / "run_identity.json")
        identities.append(identity)
        bundles.append((identity, run_records))
    plan_bindings = {(str(identity.get("plan_path")), str(identity.get("plan_sha256")))
                     for identity in identities}
    scopes = {str(identity.get("step50_scope")) for identity in identities}
    if len(plan_bindings) != 1 or len(scopes) != 1 or next(iter(scopes)) not in STEP50_SCOPES:
        raise ValueError("generation runs do not share one frozen plan and step50_scope")
    identity_plan_path, plan_sha = next(iter(plan_bindings))
    if allow_relocated_inputs:
        if plan_manifest is None:
            raise ValueError("relocated evaluation requires an explicit local plan manifest")
        plan_path = plan_manifest.resolve()
    else:
        plan_path = Path(identity_plan_path)
        if plan_manifest is not None and plan_manifest.resolve() != plan_path.resolve():
            raise ValueError("local plan override requires explicit relocation mode")
    if not plan_path.is_file() or _sha256(plan_path) != plan_sha:
        raise ValueError("generation frozen plan binding mismatch")
    plan = _json(plan_path)
    correction_scopes = plan.get("correction_scopes")
    primary_corrections = plan.get("primary_corrections")
    analysis_protocol = validate_core_analysis_protocol(plan)
    step50_scope = next(iter(scopes))
    if step50_scope != "main200":
        raise ValueError("C50-core requires correction50 on all 200 documents per corpus")
    main_identities = []
    calibration_runs = 0
    for identity, run_records in bundles:
        if (identity.get("generation_code_sha256") != plan.get("generation_code_sha256") or
                identity.get("runtime_identity", {}).get("python_major_minor") !=
                plan.get("runtime_requirements", {}).get("python_major_minor") or
                identity.get("runtime_identity", {}).get("packages") !=
                plan.get("runtime_requirements", {}).get("packages")):
            raise ValueError("generation run code/runtime identity differs from frozen plan")
        correction = int(identity["correction_steps"])
        if correction != 50:
            raise ValueError("non-core correction run mixed into C50-core evaluation")
        expected_full = 17 * MAIN_N
        if int(identity.get("expected_full_records", -1)) != expected_full:
            raise ValueError("generation expected_full_records disagrees with frozen scope")
        if identity["run_scope"] == "calibration":
            calibration_runs += 1
            expected_indices = plan.get("calibration_indices_per_dataset", {}).get(
                identity.get("dataset"))
            if (identity.get("selected_global_indices") != expected_indices or
                    len(run_records) != len(expected_indices or ()) or
                    int(identity.get("expected_records", -1)) != len(expected_indices or ())):
                raise ValueError("calibration run differs from frozen calibration registry")
            continue
        main_identities.append(identity)
        records.extend(run_records)
    if not main_identities:
        raise ValueError("no sealed main generation runs found")
    protocol = {"identity_plan_path": identity_plan_path,
                "evaluated_plan_path": str(plan_path.resolve()), "plan_sha256": plan_sha,
                "relocated_inputs": allow_relocated_inputs,
                "correction_scopes": correction_scopes,
                "primary_corrections": primary_corrections,
                "analysis_protocol": analysis_protocol,
                "step50_scope": step50_scope, "main_run_count": len(main_identities),
                "excluded_calibration_run_count": calibration_runs}
    return (records, protocol) if return_protocol else records


def _write_evaluation_payloads(staging: Path, result: Mapping[str, Any],
                               cells: Sequence[Mapping[str, Any]]) -> None:
    (staging / "evaluation.json").write_text(
        json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    with (staging / "per_document_metrics.jsonl").open("w", encoding="utf-8") as handle:
        for row in result["rows"]:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True,
                                    allow_nan=False) + "\n")
    with (staging / "aggregate_cells.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=(
            "dataset", "geometry", "correction_steps", "subset", "method",
            "documents_expected", "documents_complete", "documents_failed",
            "reference_tokens", "token_recovery", "normalized_edit_similarity",
            "span_exact_match_fraction", "failure_reasons"))
        writer.writeheader()
        for cell in cells:
            for method, values in cell["methods"].items():
                writer.writerow({
                    **{key: cell[key] for key in
                       ("dataset", "geometry", "correction_steps", "subset")},
                    "method": method,
                    **{key: (json.dumps(values[key], sort_keys=True)
                             if key == "failure_reasons" else values[key])
                       for key in ("documents_expected", "documents_complete", "documents_failed",
                                   "reference_tokens", "token_recovery",
                                   "normalized_edit_similarity", "span_exact_match_fraction",
                                   "failure_reasons")},
                })


def _publish_evaluation(output_dir: Path, result: Mapping[str, Any],
                        cells: Sequence[Mapping[str, Any]]) -> None:
    """Atomically publish verified payloads, writing the completion seal last."""

    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite evaluation output: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(
        prefix=f".{output_dir.name}.staging-", dir=output_dir.parent))
    try:
        _write_evaluation_payloads(staging, result, cells)
        payload_names = ("evaluation.json", "per_document_metrics.jsonl", "aggregate_cells.csv")
        if _json(staging / "evaluation.json") != result:
            raise ValueError("staged evaluation JSON verification failed")
        document_rows = sum(1 for line in
                            (staging / "per_document_metrics.jsonl").open(encoding="utf-8")
                            if line.strip())
        expected_csv_rows = sum(len(cell["methods"]) for cell in cells)
        with (staging / "aggregate_cells.csv").open(encoding="utf-8", newline="") as handle:
            csv_rows = sum(1 for _row in csv.DictReader(handle))
        if document_rows != len(result["rows"]) or csv_rows != expected_csv_rows:
            raise ValueError("staged evaluation row-count verification failed")
        files = {name: {"bytes": (staging / name).stat().st_size,
                        "sha256": _sha256(staging / name)} for name in payload_names}
        seal = {
            "schema": "gcube-strict-gtr-evaluation-completion-v1",
            "status": "COMPLETE", "evaluation_status": result["status"],
            "document_metric_rows": document_rows, "aggregate_csv_rows": csv_rows,
            "files": files,
        }
        seal["scientific_digest"] = _digest(seal)
        (staging / "completion_seal.json").write_text(
            json.dumps(seal, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
        if _json(staging / "completion_seal.json") != seal:
            raise ValueError("staged evaluation completion-seal verification failed")
        staging.replace(output_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def run_evaluation(cohort_dir: Path, generation_dir: Path, output_dir: Path, *,
                   bootstrap_draws: int = CONFIRMATORY_DRAWS,
                   plan_manifest: Path | None = None,
                   allow_relocated_inputs: bool = False) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite evaluation output: {output_dir}")
    cohort = load_completed_cohort(cohort_dir)
    if cohort.get("status") != "READY":
        raise ValueError("sealed cohort is not READY")
    documents = list(cohort.get("documents", []))
    if len(documents) != 2 * MAIN_N:
        raise ValueError("sealed cohort does not contain the fixed 400-document main cohort")
    if Counter(doc["dataset"] for doc in documents) != {"nq": MAIN_N, "msmarco": MAIN_N}:
        raise ValueError("sealed cohort corpus counts differ from 200 + 200")
    if Counter(doc["dataset"] for doc in documents if doc.get("sensitivity")) != {
            "nq": SENSITIVITY_N, "msmarco": SENSITIVITY_N}:
        raise ValueError("sealed cohort sensitivity counts differ from 60 + 60")
    records, generation_protocol = load_generation_runs(
        generation_dir, cohort_dir=cohort_dir, plan_manifest=plan_manifest,
        allow_relocated_inputs=allow_relocated_inputs, return_protocol=True)
    correction_scopes = generation_protocol["correction_scopes"]
    evaluated = evaluate_documents(
        documents, records, correction_scopes=correction_scopes)
    coverage_complete = evaluated["status"] == "complete"
    cells = aggregate_cells(evaluated["rows"])
    primary = primary_contrasts(evaluated["rows"], draws=bootstrap_draws,
                                coverage_complete=coverage_complete,
                                primary_corrections=generation_protocol["primary_corrections"])
    hardcases = hardcase_diagnostics(
        documents, records, draws=bootstrap_draws,
        correction_scopes=correction_scopes)
    result = {
        "schema": EVALUATION_SCHEMA,
        "status": ("complete" if coverage_complete and bootstrap_draws == CONFIRMATORY_DRAWS
                   else "INCOMPLETE_OR_SMOKE_ONLY"),
        "bootstrap_registry": {"requested_draws": bootstrap_draws,
                               "confirmatory_draws": CONFIRMATORY_DRAWS,
                               "confirmatory_registry_satisfied": bootstrap_draws == CONFIRMATORY_DRAWS},
        "generation_protocol": generation_protocol,
        "coverage": evaluated["coverage"], "index_errors": evaluated["index_errors"],
        "cost": summarize_cost(records, len(documents)),
        "aggregate_cells": cells, "primary": primary,
        "non_core_sensitivity": {"status": "NOT_PART_OF_C50_CORE"},
        "hardcases": hardcases, "rows": evaluated["rows"],
    }
    _publish_evaluation(output_dir, result, cells)
    return result
