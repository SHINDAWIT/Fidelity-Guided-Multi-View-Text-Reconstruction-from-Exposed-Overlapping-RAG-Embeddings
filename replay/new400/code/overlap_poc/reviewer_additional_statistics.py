"""Exact resampling contract for the 2026-10-31 reviewer experiments."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

import numpy as np


DOMAIN = "icisc-additional-20261031"
BOOTSTRAP_ITERATIONS = 100_000
PRIMARY_FAMILY_SIZE = 8
ALLOWED_BLOCKS = ("X7_UNSTABLE", "X6_COMMON_GEOMETRY", "X9C_FRESH")
PRIMARY_REGISTRY = (
    "X7_UNSTABLE_CHAR_F_MINUS_R",
    "X7_UNSTABLE_CHAR_F_MINUS_CENTER",
    "X6_G15_TOKEN_F_MINUS_R",
    "X6_G15_TOKEN_F_MINUS_CENTER",
    "X6_G20_TOKEN_F_MINUS_R",
    "X6_G20_TOKEN_F_MINUS_CENTER",
    "X9C_TOKEN_F_MINUS_R",
    "X9C_TOKEN_F_MINUS_CENTER",
)


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def bootstrap_seed64(block_id: str) -> int:
    if block_id not in ALLOWED_BLOCKS:
        raise ValueError(f"unsupported bootstrap block: {block_id}")
    digest = hashlib.sha256(canonical_json([DOMAIN, "bootstrap", block_id])).digest()
    return int.from_bytes(digest[:8], "big")


def bootstrap_draws(block_id: str, components: Sequence[str], iterations: int) -> np.ndarray:
    if not components or len(set(components)) != len(components):
        raise ValueError("components must be a non-empty unique manifest-ordered sequence")
    if iterations < 1:
        raise ValueError("iterations must be positive")
    rng = np.random.Generator(np.random.PCG64(bootstrap_seed64(block_id)))
    draws = np.empty((iterations, len(components)), dtype=np.int64)
    for replicate in range(iterations):
        draws[replicate] = rng.integers(
            0, len(components), size=len(components), dtype=np.int64, endpoint=False
        )
    return draws


def draw_matrix_sha256(draws: np.ndarray) -> str:
    values = np.ascontiguousarray(draws, dtype=np.dtype("<i8"))
    return hashlib.sha256(values.tobytes(order="C")).hexdigest()


def nearest_quantile(values: Sequence[float] | np.ndarray, q: float) -> tuple[float, int]:
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    if ordered.ndim != 1 or len(ordered) == 0 or not np.isfinite(ordered).all():
        raise ValueError("quantile values must be a non-empty finite vector")
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be within [0,1]")
    index = int(np.rint(np.float64(len(ordered) - 1) * np.float64(q)))
    return float(ordered[index]), index


def _interval(samples: np.ndarray, low_q: float, high_q: float) -> dict[str, Any]:
    low, low_index = nearest_quantile(samples, low_q)
    high, high_index = nearest_quantile(samples, high_q)
    return {
        "values": [low, high],
        "quantiles": [low_q, high_q],
        "order_statistic_indices": [low_index, high_index],
    }


def paired_component_contrasts(
    component_ids: Sequence[str],
    method_values: Mapping[str, Sequence[float]],
    contrasts: Sequence[tuple[str, str]],
    *,
    block_id: str,
    iterations: int = BOOTSTRAP_ITERATIONS,
) -> dict[str, Any]:
    n = len(component_ids)
    arrays = {name: np.asarray(values, dtype=np.float64) for name, values in method_values.items()}
    if any(value.shape != (n,) or not np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("each method must have one finite value per independent component")
    draws = bootstrap_draws(block_id, component_ids, iterations)
    results: dict[str, Any] = {}
    for left, right in contrasts:
        differences = arrays[left] - arrays[right]
        samples = differences[draws].mean(axis=1)
        estimate = float(differences.mean())
        ci95 = _interval(samples, 0.025, 0.975)
        adjusted = _interval(samples, 0.003125, 0.996875)
        nonzero = int(np.count_nonzero(differences))
        half_width_pp = (ci95["values"][1] - ci95["values"][0]) * 50.0
        results[f"{left}_minus_{right}"] = {
            "estimate": estimate,
            "ci95": ci95,
            "global_99_375_ci": adjusted,
            "wins": int(np.count_nonzero(differences > 0)),
            "ties": int(np.count_nonzero(differences == 0)),
            "losses": int(np.count_nonzero(differences < 0)),
            "nonzero_components": nonzero,
            "representative_documents": n,
            "degenerate": bool(np.var(differences) == 0),
            "precision_status": "ESTIMATE_IMPRECISE" if half_width_pp > 1.5 else "OK",
            "support_status": "INSUFFICIENT_SUPPORT" if nonzero < 20 else "OK",
        }
    return {
        "block_id": block_id,
        "seed64": bootstrap_seed64(block_id),
        "iterations": iterations,
        "component_order": list(component_ids),
        "draw_index_matrix_sha256": draw_matrix_sha256(draws),
        "contrasts": results,
    }


def conditional_ratio_bootstrap(
    component_ids: Sequence[str],
    numerators: Sequence[int],
    denominators: Sequence[int],
    *,
    block_id: str,
    boundary_support: int,
    iterations: int = BOOTSTRAP_ITERATIONS,
    minimum_valid: int | None = None,
) -> dict[str, Any]:
    numerator = np.asarray(numerators, dtype=np.int64)
    denominator = np.asarray(denominators, dtype=np.int64)
    n = len(component_ids)
    if numerator.shape != (n,) or denominator.shape != (n,):
        raise ValueError("counts must have one row per component")
    if np.any(numerator < 0) or np.any(denominator < 0) or np.any(numerator > denominator):
        raise ValueError("invalid numerator/denominator counts")
    draws = bootstrap_draws(block_id, component_ids, iterations)
    sampled_numerator = numerator[draws].sum(axis=1)
    sampled_denominator = denominator[draws].sum(axis=1)
    valid_mask = sampled_denominator != 0
    samples = sampled_numerator[valid_mask] / sampled_denominator[valid_mask]
    valid = int(valid_mask.sum())
    required = 95_000 if minimum_valid is None and iterations == BOOTSTRAP_ITERATIONS else (
        iterations if minimum_valid is None else minimum_valid
    )
    contributing = int(np.count_nonzero(denominator))
    total_denominator = int(denominator.sum())
    result: dict[str, Any] = {
        "numerator": int(numerator.sum()),
        "denominator": total_denominator,
        "ratio": None if total_denominator == 0 else float(numerator.sum() / total_denominator),
        "representative_documents": n,
        "contributing_components": contributing,
        "boundary_support": int(boundary_support),
        "iterations": iterations,
        "valid_replicates": valid,
        "invalid_replicates": iterations - valid,
        "minimum_valid_replicates": required,
        "draw_index_matrix_sha256": draw_matrix_sha256(draws),
        "ci95": None,
        "status": "INCONCLUSIVE_LOW_SUPPORT_OR_PRECISION",
    }
    if valid >= required and valid > 0:
        ci = _interval(samples, 0.025, 0.975)
        result["ci95"] = ci
        if boundary_support >= 20 and contributing >= 15 and ci["values"][1] - ci["values"][0] <= 0.40:
            result["status"] = "OK"
    return result


def positive_family_claim(
    contrast: Mapping[str, Any], *, full_candidate_completeness: bool
) -> bool:
    return bool(
        full_candidate_completeness
        and not contrast["degenerate"]
        and contrast["global_99_375_ci"]["values"][0] > 0.0
        and contrast["support_status"] == "OK"
    )
