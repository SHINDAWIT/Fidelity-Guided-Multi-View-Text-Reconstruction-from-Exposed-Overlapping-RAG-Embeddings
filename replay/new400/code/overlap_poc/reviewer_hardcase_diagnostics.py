"""Geometry-generic R2 hard-case diagnostics on nominal token coordinates."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from .reconstruction import Candidate
from .reviewer_experiments import _restricted_optimal_match_bounds
from .diagnostics import align_token_ids
from .reviewer_additional_statistics import conditional_ratio_bootstrap


def coverage_multiplicity(content_tokens: int, stride: int, views: int) -> tuple[int, ...]:
    span = content_tokens + stride * (views - 1)
    return tuple(
        sum(start <= position < start + content_tokens for start in range(0, stride * views, stride))
        for position in range(span)
    )


def m2_boundary_positions(content_tokens: int, stride: int, views: int) -> tuple[tuple[int, ...], ...]:
    if content_tokens < 1 or not 0 < stride < content_tokens or views < 2:
        raise ValueError("invalid nominal geometry")
    multiplicity = coverage_multiplicity(content_tokens, stride, views)
    boundaries: list[tuple[int, ...]] = []
    for index in range(views - 1):
        left_start = index * stride
        right_start = (index + 1) * stride
        shared = range(right_start, left_start + content_tokens)
        boundaries.append(tuple(position for position in shared if multiplicity[position] == 2))
    return tuple(boundaries)


def _matches(candidate: Candidate, reference: Sequence[int]) -> frozenset[int]:
    alignment = align_token_ids(candidate.content_ids, reference)
    return frozenset(reference_index for _prediction_index, reference_index in alignment.exact_matches)


def boundary_diagnostics(
    document: Mapping[str, Any],
    candidates: Sequence[Candidate],
    *,
    content_tokens: int,
    stride: int,
    assembled_exact_positions: Mapping[str, Sequence[int]] | None = None,
) -> list[dict[str, Any]]:
    windows = list(document["windows"])
    if len(candidates) != len(windows) or len(candidates) < 2:
        raise ValueError("candidate/window count mismatch")
    masks = m2_boundary_positions(content_tokens, stride, len(candidates))
    result: list[dict[str, Any]] = []
    for boundary_index, global_positions in enumerate(masks):
        left_reference = tuple(int(value) for value in windows[boundary_index]["content_ids"])
        right_reference = tuple(int(value) for value in windows[boundary_index + 1]["content_ids"])
        if len(left_reference) != content_tokens or len(right_reference) != content_tokens:
            raise ValueError("hard-case references must be nominal full windows")
        left_local = frozenset(position - boundary_index * stride for position in global_positions)
        right_local = frozenset(position - (boundary_index + 1) * stride for position in global_positions)
        left_matches = _matches(candidates[boundary_index], left_reference)
        right_matches = _matches(candidates[boundary_index + 1], right_reference)
        left_quality = len(left_matches & left_local)
        right_quality = len(right_matches & right_local)
        left_bounds = _restricted_optimal_match_bounds(candidates[boundary_index].content_ids, left_reference, left_local)
        right_bounds = _restricted_optimal_match_bounds(candidates[boundary_index + 1].content_ids, right_reference, right_local)
        if left_bounds["min_matches"] > right_bounds["max_matches"]:
            mapping_class = "invariant_left_better"
        elif right_bounds["min_matches"] > left_bounds["max_matches"]:
            mapping_class = "invariant_right_better"
        elif left_bounds["min_matches"] == left_bounds["max_matches"] == right_bounds["min_matches"] == right_bounds["max_matches"]:
            mapping_class = "invariant_tie"
        else:
            mapping_class = "ambiguous"
        left_exact = tuple(candidates[boundary_index].content_ids) == left_reference
        right_exact = tuple(candidates[boundary_index + 1].content_ids) == right_reference
        state = "both_exact" if left_exact and right_exact else "one_exact" if left_exact != right_exact else "both_imperfect"
        score_difference = float(candidates[boundary_index + 1].local_score) - float(candidates[boundary_index].local_score)
        score_tie = abs(score_difference) <= 1e-12
        fidelity_owner = "left" if score_tie or score_difference < 0 else "right"
        better_owner = "tie" if left_quality == right_quality else "left" if left_quality > right_quality else "right"
        both = exactly_one = neither = token_success = 0
        for global_position in global_positions:
            left_correct = global_position - boundary_index * stride in left_matches
            right_correct = global_position - (boundary_index + 1) * stride in right_matches
            if left_correct and right_correct:
                both += 1
            elif not left_correct and not right_correct:
                neither += 1
            else:
                exactly_one += 1
                token_success += int((fidelity_owner == "left" and left_correct) or (fidelity_owner == "right" and right_correct))
        actual = {
            method: len(set(int(value) for value in positions).intersection(global_positions))
            for method, positions in (assembled_exact_positions or {}).items()
        }
        result.append({
            "boundary_index": boundary_index,
            "window_state": state,
            "m2_positions": list(global_positions),
            "m2_count": len(global_positions),
            "left_quality": left_quality,
            "right_quality": right_quality,
            "informative": better_owner != "tie",
            "better_owner": better_owner,
            "fidelity_owner": fidelity_owner,
            "score_tie": score_tie,
            "fidelity_success": better_owner != "tie" and fidelity_owner == better_owner,
            "both_correct_positions": both,
            "exactly_one_correct_positions": exactly_one,
            "neither_correct_positions": neither,
            "fidelity_token_successes": token_success,
            "left_optimal_bounds": left_bounds,
            "right_optimal_bounds": right_bounds,
            "optimal_mapping_class": mapping_class,
            "actual_output_recovered_m2": actual,
        })
    return result


def summarize_hardcases(
    component_rows: Sequence[Mapping[str, Any]], *, block_id: str, iterations: int = 100_000
) -> dict[str, Any]:
    component_ids = [str(row["component_id"]) for row in component_rows]
    if len(set(component_ids)) != len(component_ids):
        raise ValueError("one representative document per component is required")
    output: dict[str, Any] = {"components": len(component_rows)}
    all_boundaries = [boundary for row in component_rows for boundary in row["boundary_diagnostics"]]
    output["mapping_classes"] = dict(Counter(str(value["optimal_mapping_class"]) for value in all_boundaries))
    for state in ("both_exact", "one_exact", "both_imperfect"):
        boundary_numerators: list[int] = []
        boundary_denominators: list[int] = []
        token_numerators: list[int] = []
        token_denominators: list[int] = []
        subset_count = 0
        for row in component_rows:
            subset = [value for value in row["boundary_diagnostics"] if value["window_state"] == state]
            subset_count += len(subset)
            informative = [value for value in subset if value["informative"]]
            boundary_numerators.append(sum(bool(value["fidelity_success"]) for value in informative))
            boundary_denominators.append(len(informative))
            token_numerators.append(sum(int(value["fidelity_token_successes"]) for value in subset))
            token_denominators.append(sum(int(value["exactly_one_correct_positions"]) for value in subset))
        output[state] = {
            "pairs": subset_count,
            "informative_boundary_ratio": conditional_ratio_bootstrap(
                component_ids, boundary_numerators, boundary_denominators,
                block_id=block_id, boundary_support=sum(boundary_denominators), iterations=iterations,
            ),
            "exactly_one_token_ratio": conditional_ratio_bootstrap(
                component_ids, token_numerators, token_denominators,
                block_id=block_id, boundary_support=sum(boundary_denominators), iterations=iterations,
            ),
            "both_correct_positions": sum(int(value["both_correct_positions"]) for value in all_boundaries if value["window_state"] == state),
            "neither_correct_positions": sum(int(value["neither_correct_positions"]) for value in all_boundaries if value["window_state"] == state),
        }
    return output
