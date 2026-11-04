"""Post-hoc cached-output controls requested by the ICISC reviewers.

This module is deliberately separate from the frozen Stage 6C evaluator.  Assembly
functions accept candidate outputs and public geometry only; references enter the
evaluation entry point after every prediction has been constructed.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
from typing import Any, Literal

import numpy as np

from .diagnostics import _aligned_pairs, align_token_ids, stitch_candidate_ids_constrained
from .reconstruction import Candidate
from .stage1_strong_saturation import _candidate_from_dict, _write_json_atomic
from .stage5d_assembly import fixed_coordinate_fidelity_assembly
from .stage6a_source_free_assembly import _document_score, assemble_source_free_pairwise


_IMPLEMENTATION_VERSION = "icisc-reviewer-cached-controls-v2"
_MAIN_METHODS = ("fc_l", "fc_r", "fc_center", "fc_f", "cp_p_l", "cp_f")


def _candidate_digest(candidate: Candidate) -> str:
    payload = json.dumps(
        candidate.to_dict(), sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def fixed_coordinate_policy_assembly(
    candidates: Sequence[Candidate],
    *,
    policy: Literal["left", "right", "center"],
    content_tokens: int = 31,
    stride: int = 15,
    multiplicity_two_only: bool = False,
) -> tuple[int, ...]:
    """Assemble nominal coordinates with a deterministic non-fidelity owner."""

    if not candidates:
        raise ValueError("at least one candidate is required")
    if policy not in ("left", "right", "center"):
        raise ValueError(f"unsupported fixed-coordinate policy: {policy}")
    if content_tokens < 1 or stride < 1 or stride >= content_tokens:
        raise ValueError("invalid fixed-coordinate geometry")
    output_length = content_tokens + stride * (len(candidates) - 1)
    output: list[int] = []
    center_offset = (content_tokens - 1) / 2
    for position in range(output_length):
        observations: list[tuple[int, int | None]] = []
        for view_index, candidate in enumerate(candidates):
            local_position = position - stride * view_index
            if 0 <= local_position < content_tokens:
                token = (
                    int(candidate.content_ids[local_position])
                    if local_position < len(candidate.content_ids)
                    else None
                )
                observations.append((view_index, token))
        if not observations:
            raise AssertionError("nominal output position has no covering view")
        if multiplicity_two_only and len(observations) != 2:
            selected = min(observations, key=lambda item: item[0])
        elif policy == "left":
            selected = min(observations, key=lambda item: item[0])
        elif policy == "right":
            selected = max(observations, key=lambda item: item[0])
        else:
            selected = min(
                observations,
                key=lambda item: (
                    abs(position - (item[0] * stride + center_offset)), item[0]
                ),
            )
        # Preserve the frozen FC behavior: selected nulls are omitted, not repaired.
        if selected[1] is not None:
            output.append(selected[1])
    return tuple(output)


def progressive_policy_assembly(
    candidates: Sequence[Candidate],
    *,
    policy: Literal["left", "right", "fidelity"],
    overlap_tokens: int = 16,
    max_boundary_shift: int = 2,
    deviation_cost: float = 0.5,
    tie_tolerance: float = 1e-12,
) -> tuple[int, ...]:
    """Run the frozen accumulated boundary estimator with an injected owner."""

    if len(candidates) < 2:
        raise ValueError("progressive assembly requires at least two candidates")
    if policy not in ("left", "right", "fidelity"):
        raise ValueError(f"unsupported progressive policy: {policy}")
    assembled = list(candidates[0].content_ids)
    for boundary_index, right in enumerate(candidates[1:]):
        left_window = candidates[boundary_index]
        accumulated = Candidate(
            text="",
            local_score=float(left_window.local_score),
            correction_steps=int(left_window.correction_steps),
            sequence_beam_width=int(left_window.sequence_beam_width),
            generation_id=f"review-progressive:{boundary_index}",
            content_ids=tuple(assembled),
        )
        boundary = stitch_candidate_ids_constrained(
            accumulated,
            right,
            overlap_tokens=overlap_tokens,
            max_boundary_shift=max_boundary_shift,
            deviation_cost=deviation_cost,
        )
        left_segment = tuple(assembled[-boundary.aligned_left_tokens :])
        right_segment = tuple(right.content_ids[: boundary.consumed_right_tokens])
        aligned = _aligned_pairs(left_segment, right_segment)
        right_wins = policy == "right" or (
            policy == "fidelity"
            and float(right.local_score)
            > float(left_window.local_score) + tie_tolerance
        )
        merged: list[int] = []
        for column_index, (left_token, right_token) in enumerate(aligned):
            multiplicity_three_endpoint = (
                column_index == 0 and boundary_index > 0
            ) or (
                column_index == len(aligned) - 1
                and boundary_index < len(candidates) - 2
            )
            chosen = (
                left_token
                if multiplicity_three_endpoint or not right_wins
                else right_token
            )
            if chosen is not None:
                merged.append(int(chosen))
        assembled = assembled[: -boundary.aligned_left_tokens]
        assembled.extend(merged)
        assembled.extend(right.content_ids[boundary.consumed_right_tokens :])
    return tuple(assembled)


def _restricted_optimal_match_bounds(
    prediction: Sequence[int], reference: Sequence[int], positions: frozenset[int]
) -> dict[str, int]:
    """Exact-match extrema in selected reference positions over optimal alignments."""

    width = len(reference)
    previous = [(index, 0, 0) for index in range(width + 1)]
    for prediction_index, prediction_token in enumerate(prediction, start=1):
        current = [(prediction_index, 0, 0)]
        for reference_index, reference_token in enumerate(reference, start=1):
            is_match = prediction_token == reference_token
            increment = int(is_match and reference_index - 1 in positions)
            candidates = (
                (
                    previous[reference_index][0] + 1,
                    previous[reference_index][1],
                    previous[reference_index][2],
                ),
                (
                    current[reference_index - 1][0] + 1,
                    current[reference_index - 1][1],
                    current[reference_index - 1][2],
                ),
                (
                    previous[reference_index - 1][0] + int(not is_match),
                    previous[reference_index - 1][1] + increment,
                    previous[reference_index - 1][2] + increment,
                ),
            )
            cost = min(item[0] for item in candidates)
            tied = tuple(item for item in candidates if item[0] == cost)
            current.append((cost, min(item[1] for item in tied), max(item[2] for item in tied)))
        previous = current
    cost, minimum, maximum = previous[-1]
    return {"edit_distance": cost, "min_matches": minimum, "max_matches": maximum}


def _view_match_positions(candidate: Candidate, reference: Sequence[int]) -> frozenset[int]:
    alignment = align_token_ids(candidate.content_ids, reference)
    return frozenset(
        reference_index
        for _prediction_index, reference_index in alignment.exact_matches
    )


def _m2_local_positions(
    boundary_index: int, boundary_count: int
) -> tuple[frozenset[int], frozenset[int]]:
    left = list(range(15, 31))
    right = list(range(0, 16))
    if boundary_index > 0:
        left.pop(0)
        right.pop(0)
    if boundary_index < boundary_count - 1:
        left.pop()
        right.pop()
    return frozenset(left), frozenset(right)


def _boundary_diagnostics(
    document: Mapping[str, Any], candidates: Sequence[Candidate]
) -> list[dict[str, Any]]:
    windows = list(document["windows"])
    result: list[dict[str, Any]] = []
    for boundary_index in range(len(candidates) - 1):
        left_reference = tuple(int(value) for value in windows[boundary_index]["content_ids"])
        right_reference = tuple(int(value) for value in windows[boundary_index + 1]["content_ids"])
        left_positions, right_positions = _m2_local_positions(boundary_index, len(candidates) - 1)
        left_matches = _view_match_positions(candidates[boundary_index], left_reference)
        right_matches = _view_match_positions(candidates[boundary_index + 1], right_reference)
        left_quality = len(left_matches & left_positions)
        right_quality = len(right_matches & right_positions)
        left_bounds = _restricted_optimal_match_bounds(
            candidates[boundary_index].content_ids, left_reference, left_positions
        )
        right_bounds = _restricted_optimal_match_bounds(
            candidates[boundary_index + 1].content_ids, right_reference, right_positions
        )
        if left_bounds["min_matches"] > right_bounds["max_matches"]:
            mapping_class = "invariant_left_better"
        elif right_bounds["min_matches"] > left_bounds["max_matches"]:
            mapping_class = "invariant_right_better"
        elif (
            left_bounds["min_matches"] == left_bounds["max_matches"]
            == right_bounds["min_matches"] == right_bounds["max_matches"]
        ):
            mapping_class = "invariant_tie"
        else:
            mapping_class = "ambiguous"
        fidelity_owner = (
            "right"
            if candidates[boundary_index + 1].local_score
            > candidates[boundary_index].local_score + 1e-12
            else "left"
        )
        better_owner = "tie" if left_quality == right_quality else (
            "left" if left_quality > right_quality else "right"
        )
        exactly_one_correct = 0
        fidelity_token_successes = 0
        both_correct = 0
        neither_correct = 0
        for left_position, right_position in zip(
            sorted(left_positions), sorted(right_positions), strict=True
        ):
            left_correct = left_position in left_matches
            right_correct = right_position in right_matches
            if left_correct and right_correct:
                both_correct += 1
            elif not left_correct and not right_correct:
                neither_correct += 1
            else:
                exactly_one_correct += 1
                fidelity_token_successes += int(
                    (fidelity_owner == "left" and left_correct)
                    or (fidelity_owner == "right" and right_correct)
                )
        group = (
            "both_exact"
            if tuple(candidates[boundary_index].content_ids) == left_reference
            and tuple(candidates[boundary_index + 1].content_ids) == right_reference
            else "one_exact"
            if (tuple(candidates[boundary_index].content_ids) == left_reference)
            != (tuple(candidates[boundary_index + 1].content_ids) == right_reference)
            else "both_imperfect"
        )
        global_positions = tuple(
            boundary_index * 15 + 15 + offset
            for offset in range(16)
            if not (offset == 0 and boundary_index > 0)
            and not (offset == 15 and boundary_index < len(candidates) - 2)
        )
        result.append(
            {
                "boundary_index": boundary_index,
                "window_state": group,
                "m2_positions": list(global_positions),
                "m2_count": len(global_positions),
                "left_quality": left_quality,
                "right_quality": right_quality,
                "better_owner": better_owner,
                "fidelity_owner": fidelity_owner,
                "fidelity_success": better_owner == "tie" or fidelity_owner == better_owner,
                "informative": better_owner != "tie",
                "shared_quality_equal": left_quality == right_quality,
                "both_correct_positions": both_correct,
                "exactly_one_correct_positions": exactly_one_correct,
                "neither_correct_positions": neither_correct,
                "fidelity_token_successes": fidelity_token_successes,
                "optimal_mapping_class": mapping_class,
                "left_optimal_bounds": left_bounds,
                "right_optimal_bounds": right_bounds,
            }
        )
    return result


def _aggregate_method(rows: Sequence[Mapping[str, Any]], method: str) -> dict[str, Any]:
    scores = [row["methods"][method]["score"] for row in rows]
    total_reference = sum(int(score["source_token_count"]) for score in scores)
    return {
        "documents": len(scores),
        "recovered_tokens": sum(int(score["exact_matched_token_count"]) for score in scores),
        "source_tokens": total_reference,
        "token_recovery": sum(
            int(score["exact_matched_token_count"]) for score in scores
        )
        / total_reference,
        "edit_distance": sum(int(score["edit_distance"]) for score in scores),
        "substitution_count": sum(int(score["substitution_count"]) for score in scores),
        "prediction_insertion_count": sum(
            int(score["prediction_insertion_count"]) for score in scores
        ),
        "reference_deletion_count": sum(
            int(score["reference_deletion_count"]) for score in scores
        ),
        "exact_spans": sum(bool(score["document_exact"]) for score in scores),
        "mean_prediction_length": mean(int(score["prediction_length"]) for score in scores),
        "mean_normalized_edit_similarity": mean(
            float(score["normalized_edit_similarity"]) for score in scores
        ),
    }


def _paired_bootstrap(
    rows: Sequence[Mapping[str, Any]], left: str, right: str, *, seed: int, iterations: int
) -> dict[str, Any]:
    differences = np.asarray(
        [
            int(row["methods"][left]["score"]["exact_matched_token_count"])
            - int(row["methods"][right]["score"]["exact_matched_token_count"])
            for row in rows
        ],
        dtype=float,
    )
    rng = np.random.default_rng(seed)
    samples = np.empty(iterations, dtype=float)
    for iteration in range(iterations):
        samples[iteration] = differences[rng.integers(0, len(rows), size=len(rows))].mean()
    samples.sort()
    quantile = lambda q: float(samples[int(np.round((iterations - 1) * q))])
    return {
        "left": left,
        "right": right,
        "mean_token_difference": float(differences.mean()),
        "mean_percentage_point_difference": float(differences.mean() / 136 * 100),
        "ci95_tokens": [quantile(0.025), quantile(0.975)],
        "ci97_5_tokens": [quantile(0.0125), quantile(0.9875)],
        "wins": int((differences > 0).sum()),
        "ties": int((differences == 0).sum()),
        "losses": int((differences < 0).sum()),
        "nonzero_documents": int((differences != 0).sum()),
        "degenerate": bool(np.var(differences) == 0),
    }


def _paired_ratio_bootstrap(
    passage_counts: Sequence[tuple[int, int]],
    *,
    seed: int,
    iterations: int,
    minimum_valid: int = 9_500,
) -> dict[str, Any]:
    """Bootstrap a ratio by jointly resampling passage numerators/denominators."""

    counts = np.asarray(passage_counts, dtype=np.int64)
    if counts.ndim != 2 or counts.shape[1] != 2 or len(counts) == 0:
        raise ValueError("passage_counts must be a non-empty sequence of (numerator, denominator)")
    if np.any(counts < 0) or np.any(counts[:, 0] > counts[:, 1]):
        raise ValueError("invalid passage numerator/denominator")
    numerator = int(counts[:, 0].sum())
    denominator = int(counts[:, 1].sum())
    informative_passages = int((counts[:, 1] > 0).sum())
    rng = np.random.default_rng(seed)
    samples: list[float] = []
    invalid = 0
    for _iteration in range(iterations):
        sampled = counts[rng.integers(0, len(counts), size=len(counts))].sum(axis=0)
        if sampled[1] == 0:
            invalid += 1
        else:
            samples.append(float(sampled[0] / sampled[1]))
    ci95: list[float] | None = None
    status = "ok"
    if informative_passages < 2:
        status = "na_fewer_than_two_informative_passages"
    elif len(samples) < minimum_valid:
        status = "na_fewer_than_minimum_valid_replicates"
    else:
        ordered = np.sort(np.asarray(samples, dtype=float))
        ci95 = [
            float(ordered[int(np.round((len(ordered) - 1) * quantile))])
            for quantile in (0.025, 0.975)
        ]
    return {
        "numerator": numerator,
        "denominator": denominator,
        "ratio": None if denominator == 0 else numerator / denominator,
        "passages": len(counts),
        "informative_passages": informative_passages,
        "iterations": iterations,
        "valid_replicates": len(samples),
        "invalid_zero_denominator_replicates": invalid,
        "minimum_valid_replicates": minimum_valid,
        "ci95": ci95,
        "status": status,
    }


def _strata_summary(
    rows: Sequence[Mapping[str, Any]], *, seed: int, iterations: int
) -> dict[str, Any]:
    boundaries = [
        (str(row["passage_id"]), boundary)
        for row in rows
        for boundary in row["boundary_diagnostics"]
    ]
    result: dict[str, Any] = {
        "boundary_pairs": len(boundaries),
        "m2_positions": sum(item[1]["m2_count"] for item in boundaries),
        "mapping_classes": dict(Counter(item[1]["optimal_mapping_class"] for item in boundaries)),
    }
    for group in ("both_exact", "one_exact", "both_imperfect"):
        subset = [
            (passage, boundary)
            for passage, boundary in boundaries
            if boundary["window_state"] == group
        ]
        informative = [boundary for _passage, boundary in subset if boundary["informative"]]
        invariant = [
            boundary for boundary in informative
            if boundary["optimal_mapping_class"]
            in ("invariant_left_better", "invariant_right_better")
        ]
        ambiguous = [
            boundary
            for _passage, boundary in subset
            if boundary["optimal_mapping_class"] == "ambiguous"
        ]
        passage_metrics: dict[str, list[tuple[int, int]]] = {
            "boundary_success": [],
            "exactly_one_token_success": [],
            "invariant_boundary_success": [],
        }
        for row in rows:
            passage_boundaries = [
                boundary
                for boundary in row["boundary_diagnostics"]
                if boundary["window_state"] == group
            ]
            passage_informative = [
                boundary for boundary in passage_boundaries if boundary["informative"]
            ]
            passage_invariant = [
                boundary
                for boundary in passage_informative
                if boundary["optimal_mapping_class"]
                in ("invariant_left_better", "invariant_right_better")
            ]
            passage_metrics["boundary_success"].append(
                (
                    sum(boundary["fidelity_success"] for boundary in passage_informative),
                    len(passage_informative),
                )
            )
            passage_metrics["exactly_one_token_success"].append(
                (
                    sum(
                        boundary["fidelity_token_successes"]
                        for boundary in passage_boundaries
                    ),
                    sum(
                        boundary["exactly_one_correct_positions"]
                        for boundary in passage_boundaries
                    ),
                )
            )
            passage_metrics["invariant_boundary_success"].append(
                (
                    sum(boundary["fidelity_success"] for boundary in passage_invariant),
                    len(passage_invariant),
                )
            )
        invariant_successes = sum(
            boundary["fidelity_success"] for boundary in invariant
        )
        mapping_range_denominator = len(invariant) + len(ambiguous)
        result[group] = {
            "pairs": len(subset),
            "passages": len({passage for passage, _boundary in subset}),
            "m2_positions": sum(boundary["m2_count"] for _passage, boundary in subset),
            "informative_boundaries": len(informative),
            "fidelity_successes": sum(boundary["fidelity_success"] for boundary in informative),
            "shared_quality_equal": sum(
                boundary["shared_quality_equal"] for _passage, boundary in subset
            ),
            "invariant_informative_boundaries": len(invariant),
            "invariant_fidelity_successes": sum(
                boundary["fidelity_success"] for boundary in invariant
            ),
            "mapping_ambiguity": {
                "invariant_informative_boundaries": len(invariant),
                "ambiguous_boundaries": len(ambiguous),
                "denominator": mapping_range_denominator,
                "successes_range": [
                    invariant_successes,
                    invariant_successes + len(ambiguous),
                ],
                "success_rate_range": None
                if mapping_range_denominator == 0
                else [
                    invariant_successes / mapping_range_denominator,
                    (invariant_successes + len(ambiguous))
                    / mapping_range_denominator,
                ],
            },
            "paired_passage_ratio_bootstrap": {
                name: _paired_ratio_bootstrap(
                    counts, seed=seed, iterations=iterations
                )
                for name, counts in passage_metrics.items()
            },
            "both_correct_positions": sum(
                boundary["both_correct_positions"]
                for _passage, boundary in subset
            ),
            "exactly_one_correct_positions": sum(
                boundary["exactly_one_correct_positions"]
                for _passage, boundary in subset
            ),
            "neither_correct_positions": sum(
                boundary["neither_correct_positions"]
                for _passage, boundary in subset
            ),
            "fidelity_token_successes": sum(
                boundary["fidelity_token_successes"]
                for _passage, boundary in subset
            ),
            "actual_output_recovered_m2": {
                method: sum(
                    int(boundary["actual_output_recovered_m2"][method])
                    for _passage, boundary in subset
                )
                for method in _MAIN_METHODS
            },
        }
    return result


def evaluate_review_cohort(
    documents: Sequence[Mapping[str, Any]],
    candidates_by_document: Mapping[str, Sequence[Candidate]],
    output_dir: Path,
    *,
    analysis_status: str,
    seed: int = 20261030,
    bootstrap_iterations: int = 10_000,
    content_tokens: int = 31,
    stride: int = 15,
) -> dict[str, Any]:
    """Evaluate cached reviewer controls and persist auditable row-level outputs."""

    if not analysis_status:
        raise ValueError("analysis_status is required")
    if bootstrap_iterations < 1:
        raise ValueError("bootstrap_iterations must be positive")
    if (content_tokens, stride) != (31, 15):
        raise ValueError("reviewer diagnostics are frozen to 31/15 geometry")
    rows: list[dict[str, Any]] = []
    for document in documents:
        passage_id = str(document["passage_id"])
        windows = list(document["windows"])
        candidates = tuple(candidates_by_document[passage_id])
        if [int(window["window_index"]) for window in windows] != list(range(8)):
            raise ValueError(f"{passage_id}: window indices must be 0..7")
        if len(candidates) != 8:
            raise ValueError(f"{passage_id}: expected 8 overlap candidates")
        reference = tuple(int(value) for value in document["prefixes"]["8"]["reference_ids"])
        if len(reference) != content_tokens + stride * 7:
            raise ValueError(f"{passage_id}: unexpected reference length")
        predictions = {
            "fc_l": fixed_coordinate_policy_assembly(
                candidates, policy="left", content_tokens=content_tokens, stride=stride
            ),
            "fc_r": fixed_coordinate_policy_assembly(
                candidates, policy="right", content_tokens=content_tokens, stride=stride
            ),
            "fc_center": fixed_coordinate_policy_assembly(
                candidates, policy="center", content_tokens=content_tokens, stride=stride
            ),
            "fc_f": fixed_coordinate_fidelity_assembly(
                candidates, content_tokens=content_tokens, stride=stride
            ),
            "cp_p_l": progressive_policy_assembly(
                candidates, policy="left", overlap_tokens=content_tokens - stride
            ),
            "cp_f": tuple(
                assemble_source_free_pairwise(
                    candidates, overlap_tokens=content_tokens - stride
                ).content_ids
            ),
            "fc_r_m2_only": fixed_coordinate_policy_assembly(
                candidates,
                policy="right",
                content_tokens=content_tokens,
                stride=stride,
                multiplicity_two_only=True,
            ),
            "fc_center_m2_only": fixed_coordinate_policy_assembly(
                candidates,
                policy="center",
                content_tokens=content_tokens,
                stride=stride,
                multiplicity_two_only=True,
            ),
            "cp_p_r": progressive_policy_assembly(
                candidates, policy="right", overlap_tokens=content_tokens - stride
            ),
        }
        if predictions["cp_f"] != progressive_policy_assembly(
            candidates, policy="fidelity", overlap_tokens=content_tokens - stride
        ):
            raise AssertionError("review progressive fidelity path differs from frozen CP-F")
        methods = {
            method: {
                "prediction_ids": list(prediction),
                "score": _document_score(prediction, reference),
            }
            for method, prediction in predictions.items()
        }
        boundary_diagnostics = _boundary_diagnostics(document, candidates)
        for boundary in boundary_diagnostics:
            positions = frozenset(int(value) for value in boundary["m2_positions"])
            boundary["actual_output_recovered_m2"] = {
                method: len(
                    positions
                    & frozenset(
                        int(value)
                        for value in methods[method]["score"]["exact_reference_positions"]
                    )
                )
                for method in _MAIN_METHODS
            }
        rows.append(
            {
                "passage_id": passage_id,
                "window_indices": list(range(8)),
                "candidate_sha256": [_candidate_digest(candidate) for candidate in candidates],
                "candidate_local_scores": [
                    float(candidate.local_score) for candidate in candidates
                ],
                "methods": methods,
                "boundary_diagnostics": boundary_diagnostics,
            }
        )

    method_names = tuple(rows[0]["methods"]) if rows else ()
    aggregates = {method: _aggregate_method(rows, method) for method in method_names}
    comparisons = {
        f"fc_f_minus_{baseline}": _paired_bootstrap(
            rows, "fc_f", baseline, seed=seed, iterations=bootstrap_iterations
        )
        for baseline in ("fc_l", "fc_r", "fc_center")
    }
    comparisons["cp_f_minus_cp_p_l"] = _paired_bootstrap(
        rows, "cp_f", "cp_p_l", seed=seed, iterations=bootstrap_iterations
    )
    comparisons["cp_f_minus_fc_f"] = _paired_bootstrap(
        rows, "cp_f", "fc_f", seed=seed, iterations=bootstrap_iterations
    )
    strata = _strata_summary(rows, seed=seed, iterations=bootstrap_iterations)
    summary = {
        "schema_version": 1,
        "implementation_version": _IMPLEMENTATION_VERSION,
        "analysis_status": analysis_status,
        "documents": len(rows),
        "main_methods": list(_MAIN_METHODS),
        "auxiliary_methods": [method for method in method_names if method not in _MAIN_METHODS],
        "bootstrap": {"seed": seed, "iterations": bootstrap_iterations},
        "aggregates": aggregates,
        "paired_comparisons": comparisons,
        "imperfect_window_strata": strata,
    }
    if len(rows) == 60:
        if strata["boundary_pairs"] != 420 or strata["m2_positions"] != 6000:
            raise AssertionError("final60 boundary/M2 count invariant failed")
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(output_dir / "reviewer_predictions.json", {"rows": rows})
    _write_json_atomic(output_dir / "reviewer_summary.json", summary)
    _write_csv(output_dir / "baseline_comparison.csv", aggregates)
    _write_csv(output_dir / "paired_contrasts.csv", comparisons)
    _write_strata_csv(output_dir / "imperfect_window_strata.csv", strata)
    _write_csv(
        output_dir / "progressive_controls.csv",
        {method: aggregates[method] for method in ("cp_p_l", "cp_f", "cp_p_r")},
    )
    return summary


def _write_csv(path: Path, values: Mapping[str, Mapping[str, Any]]) -> None:
    fieldnames = sorted(
        {
            key
            for row in values.values()
            for key, value in row.items()
            if not isinstance(value, (list, dict))
        }
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["name", *fieldnames])
        writer.writeheader()
        for name, row in values.items():
            writer.writerow(
                {
                    "name": name,
                    **{
                        key: value
                        for key, value in row.items()
                        if key in fieldnames
                    },
                }
            )


def _write_strata_csv(path: Path, strata: Mapping[str, Any]) -> None:
    groups = ("both_exact", "one_exact", "both_imperfect")
    methods = tuple(_MAIN_METHODS)
    fieldnames = [
        "window_state",
        "pairs",
        "passages",
        "m2_positions",
        "informative_boundaries",
        "fidelity_successes",
        "shared_quality_equal",
        "invariant_informative_boundaries",
        "invariant_fidelity_successes",
        "both_correct_positions",
        "exactly_one_correct_positions",
        "neither_correct_positions",
        "fidelity_token_successes",
        *(f"{method}_recovered_m2" for method in methods),
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for group in groups:
            row = dict(strata[group])
            recovered = row.pop("actual_output_recovered_m2")
            row.pop("mapping_ambiguity")
            row.pop("paired_passage_ratio_bootstrap")
            writer.writerow(
                {
                    "window_state": group,
                    **row,
                    **{f"{method}_recovered_m2": recovered[method] for method in methods},
                }
            )


def write_prediction_replay_parity(
    predictions_path: Path, replayed_outputs_path: Path, output_path: Path
) -> dict[str, Any]:
    """Compare current FC-F/CP-F IDs with the preserved Stage 6C replay."""

    current_payload = json.loads(predictions_path.read_text(encoding="utf-8"))
    current_rows = list(current_payload["rows"])
    current: dict[tuple[str, str], tuple[int, ...]] = {}
    method_aliases = {
        "fc_f": "fixed_coordinate_fidelity",
        "cp_f": "source_free_progressive",
    }
    for row in current_rows:
        span_id = str(row["passage_id"])
        for current_method, replay_method in method_aliases.items():
            key = (replay_method, span_id)
            if key in current:
                raise ValueError(f"duplicate current prediction: {key}")
            current[key] = tuple(
                int(value) for value in row["methods"][current_method]["prediction_ids"]
            )

    preserved: dict[tuple[str, str], tuple[int, ...]] = {}
    with replayed_outputs_path.open(encoding="utf-8") as handle:
        for line in handle:
            replay = json.loads(line)
            method = str(replay["method"])
            if method not in method_aliases.values():
                continue
            key = (method, str(replay["span_id"]))
            if key in preserved:
                raise ValueError(f"duplicate preserved prediction: {key}")
            preserved[key] = tuple(int(value) for value in replay["prediction_token_ids"])

    missing_preserved = sorted(set(current) - set(preserved))
    unexpected_preserved = sorted(set(preserved) - set(current))
    if missing_preserved or unexpected_preserved:
        raise ValueError(
            "replay key mismatch: "
            f"missing_preserved={missing_preserved}, "
            f"unexpected_preserved={unexpected_preserved}"
        )
    rows: list[dict[str, Any]] = []
    reverse_aliases = {value: key for key, value in method_aliases.items()}
    for replay_method, span_id in sorted(current):
        current_ids = current[(replay_method, span_id)]
        preserved_ids = preserved[(replay_method, span_id)]
        rows.append(
            {
                "span_id": span_id,
                "current_method": reverse_aliases[replay_method],
                "preserved_method": replay_method,
                "current_length": len(current_ids),
                "preserved_length": len(preserved_ids),
                "current_prediction_sha256": hashlib.sha256(
                    json.dumps(list(current_ids), separators=(",", ":")).encode("utf-8")
                ).hexdigest(),
                "preserved_prediction_sha256": hashlib.sha256(
                    json.dumps(list(preserved_ids), separators=(",", ":")).encode("utf-8")
                ).hexdigest(),
                "prediction_ids_match": current_ids == preserved_ids,
            }
        )
    matched = sum(row["prediction_ids_match"] for row in rows)
    result = {
        "schema_version": 1,
        "comparison": "current reviewer predictions vs preserved Stage 6C replay",
        "expected_records": 120,
        "records": len(rows),
        "matched_records": matched,
        "all_match": matched == len(rows) == 120,
        "methods": {
            current_method: {
                "preserved_method": replay_method,
                "records": sum(
                    row["current_method"] == current_method for row in rows
                ),
                "matched_records": sum(
                    row["current_method"] == current_method
                    and row["prediction_ids_match"]
                    for row in rows
                ),
            }
            for current_method, replay_method in method_aliases.items()
        },
        "rows": rows,
    }
    if not result["all_match"]:
        raise AssertionError(
            f"preserved replay prediction parity failed: {matched}/{len(rows)}"
        )
    _write_json_atomic(output_path, result)
    return result


def load_stage6c_cached_inputs(
    cohort_path: Path, cache_path: Path
) -> tuple[list[dict[str, Any]], dict[str, tuple[Candidate, ...]]]:
    """Load the final60 overlap candidates with explicit alias/order checks."""

    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    documents = list(cohort["documents"])
    candidates = [_candidate_from_dict(value) for value in cache["top1_candidates"]]
    aliases = cache["alias_to_canonical_index"]
    result: dict[str, tuple[Candidate, ...]] = {}
    for document in documents:
        passage_id = str(document["passage_id"])
        if [int(window["window_index"]) for window in document["windows"]] != list(range(8)):
            raise ValueError(f"{passage_id}: final60 window order changed")
        resolved = []
        for window_index in range(8):
            alias = f"{passage_id}:overlap:{window_index}"
            canonical_index = aliases.get(alias)
            if not isinstance(canonical_index, int) or not 0 <= canonical_index < len(candidates):
                raise ValueError(f"missing/invalid candidate alias: {alias}")
            resolved.append(candidates[canonical_index])
        result[passage_id] = tuple(resolved)
    return documents, result
