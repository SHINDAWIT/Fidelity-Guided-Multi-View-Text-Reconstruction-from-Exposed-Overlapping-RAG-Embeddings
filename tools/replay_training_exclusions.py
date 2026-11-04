#!/usr/bin/env python3
"""Replay the published 392/388 training-input exclusion statistics.

This resamples stored per-document metrics from the released 400-document
evaluation.  It does not rerun assembly, embedding generation, or inversion,
and it does not establish checkpoint-training disjointness.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

RULES = {
    "train_only": {
        "doc134400",
        "doc147243",
        "doc323273",
        "doc438799",
        "doc487871",
        "doc494316",
        "doc57134",
        "doc97223",
    },
    "train_plus_dev": {
        "doc134400",
        "doc147243",
        "doc266201",
        "doc323156",
        "doc323273",
        "doc339580",
        "doc347124",
        "doc438799",
        "doc487871",
        "doc494316",
        "doc57134",
        "doc97223",
    },
}
MASK_PROVENANCE = {
    "retained_registry_sha256": "0b93d3c10f579b09b1574a7347a4ca5dc3a7223dd8dc520234e96149fc85a6f7",
    "audit_matches_sha256": "e16ab5e5e4f64d573fbb0b09682476fcdb4db1829afec589149dd101a57b19cf",
    "audit_results_sha256": "ea1f708c98de4f03bb972aa159d89d311ab48b903337227956fdfb1a2798efb1",
    "current400_cohort_sha256": "5114e012cff41880f89865d1989b2dabcf35deb9dde4ec5baea6927e00eabee9",
    "public_train_direct_verification_sha256": "f291608b63b798f58d1b3dc5447d9539fd94fe7506c36a4d3f05734a03faec61",
}
EXPECTED_COUNTS = {
    "train_only": {"nq": 192, "msmarco": 200, "documents": 392},
    "train_plus_dev": {"nq": 188, "msmarco": 200, "documents": 388},
}
GEOMETRIES = ("G15", "G20")
BASELINES = ("fc_r", "fc_center", "no_concat")


def load_evaluation(path: Path) -> dict:
    if path.is_dir():
        candidates = (
            path / "expected/evaluation.json",
            path / "new400/evaluation_public.json",
        )
        source = next((item for item in candidates if item.is_file()), None)
        if source is None:
            raise FileNotFoundError(
                "evaluation JSON not found in extracted replay directory"
            )
        return json.loads(source.read_text(encoding="utf-8"))
    with zipfile.ZipFile(path) as archive:
        for name in ("expected/evaluation.json", "new400/evaluation_public.json"):
            if name in archive.namelist():
                return json.loads(archive.read(name))
    raise FileNotFoundError("evaluation JSON not found in replay archive")


def load_expected(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def filtered_rows(rows: list[dict], excluded: set[str]) -> list[dict]:
    selected = [row for row in rows if str(row["parent_id"]) not in excluded]
    if len(selected) + len(excluded) != 400:
        raise ValueError(
            "published exclusion IDs do not map one-to-one to the 400 rows"
        )
    return selected


def aggregate(rows: list[dict], geometry: str, method: str) -> dict:
    metrics = [row["metrics"][geometry][method] for row in rows]
    complete = [row for row in metrics if row["status"] == "complete"]
    reference_tokens = sum(int(row["source_token_count"]) for row in complete)
    matched = sum(int(row["exact_matched_token_count"]) for row in complete)
    edits = sum(int(row["edit_distance"]) for row in complete)
    return {
        "documents_expected": len(metrics),
        "documents_complete": len(complete),
        "documents_failed": len(metrics) - len(complete),
        "reference_tokens": reference_tokens,
        "exact_matched_token_count": matched,
        "token_recovery": matched / reference_tokens,
        "normalized_edit_similarity": 1 - edits / reference_tokens,
        "document_exact_fraction": sum(bool(row["document_exact"]) for row in complete)
        / len(metrics),
        "total_edit_distance_with_failures": edits,
        "substitution_count_total": sum(
            int(row["substitution_count"]) for row in complete
        ),
        "prediction_insertion_count_total": sum(
            int(row["prediction_insertion_count"]) for row in complete
        ),
        "reference_deletion_count_total": sum(
            int(row["reference_deletion_count"]) for row in complete
        ),
    }


def replay_family(
    rule_rows: dict[str, list[dict]], draws: int = 100_000, seed: int = 20261104
) -> list[dict]:
    contrasts = []
    tail = 0.05 / (2 * 24)
    for rule in RULES:
        for dataset in ("nq", "msmarco"):
            rows = sorted(
                (row for row in rule_rows[rule] if row["dataset"] == dataset),
                key=lambda row: str(row["component_id"]),
            )
            labels, values = [], []
            for geometry in GEOMETRIES:
                for baseline in BASELINES:
                    labels.append(f"{rule}:{dataset}:{geometry}:fc_f_minus_{baseline}")
                    base_geometry = "NO" if baseline == "no_concat" else geometry
                    values.append(
                        [
                            100
                            * (
                                row["metrics"][geometry]["fc_f"]["token_recovery"]
                                - row["metrics"][base_geometry][baseline][
                                    "token_recovery"
                                ]
                            )
                            for row in rows
                        ]
                    )
            matrix = np.asarray(values, dtype=np.float64)
            rng = np.random.Generator(np.random.PCG64(seed))
            samples = np.empty((6, draws), dtype=np.float64)
            offset = 0
            while offset < draws:
                width = min(512, draws - offset)
                indices = rng.integers(
                    0, matrix.shape[1], size=(width, matrix.shape[1])
                )
                samples[:, offset : offset + width] = matrix[:, indices].mean(axis=2)
                offset += width
            for index, label in enumerate(labels):
                raw = matrix[index]
                contrasts.append(
                    {
                        "label": label,
                        "components": len(raw),
                        "mean_difference_pp": float(raw.mean()),
                        "pointwise_ci_pp": np.quantile(
                            samples[index], (0.025, 0.975)
                        ).tolist(),
                        "bonferroni24_ci_pp": np.quantile(
                            samples[index], (tail, 1 - tail)
                        ).tolist(),
                        "wins": int((raw > 0).sum()),
                        "ties": int((raw == 0).sum()),
                        "losses": int((raw < 0).sum()),
                    }
                )
    return contrasts


def assert_close(actual: float, expected: float, label: str) -> None:
    if not np.isclose(actual, expected, rtol=0, atol=1e-12):
        raise AssertionError(f"{label}: {actual!r} != {expected!r}")


def verify(evaluation: dict, expected: dict) -> dict:
    rows = evaluation["rows"]
    if evaluation.get("status") != "complete" or len(rows) != 400:
        raise ValueError("released full-400 evaluation is not complete")
    rule_rows = {
        rule: filtered_rows(rows, excluded) for rule, excluded in RULES.items()
    }
    aggregate_checks = 0
    for rule, selected in rule_rows.items():
        counts = {
            dataset: sum(row["dataset"] == dataset for row in selected)
            for dataset in ("nq", "msmarco")
        }
        if counts != {key: EXPECTED_COUNTS[rule][key] for key in ("nq", "msmarco")}:
            raise AssertionError(f"{rule} denominator mismatch: {counts}")
        published_cells = {
            (cell["dataset"], cell["geometry"]): cell
            for cell in expected["rules"][rule]["cells"]
        }
        for dataset in ("nq", "msmarco"):
            dataset_rows = [row for row in selected if row["dataset"] == dataset]
            for geometry in ("G15", "G20", "NO"):
                methods = (
                    ("no_concat",)
                    if geometry == "NO"
                    else ("fc_center", "fc_f", "fc_l", "fc_r")
                )
                for method in methods:
                    actual = aggregate(dataset_rows, geometry, method)
                    wanted = published_cells[(dataset, geometry)]["methods"][method]
                    for field, value in actual.items():
                        if isinstance(value, float):
                            assert_close(
                                value,
                                wanted[field],
                                f"{rule}/{dataset}/{geometry}/{method}/{field}",
                            )
                        elif value != wanted[field]:
                            raise AssertionError(
                                f"{rule}/{dataset}/{geometry}/{method}/{field}: {value} != {wanted[field]}"
                            )
                    aggregate_checks += 1
    actual_family = replay_family(rule_rows)
    published_family = {row["label"]: row for row in expected["family24"]["contrasts"]}
    if len(actual_family) != 24 or len(published_family) != 24:
        raise AssertionError("family size is not 24")
    for row in actual_family:
        wanted = published_family[row["label"]]
        for field in ("components", "wins", "ties", "losses"):
            if row[field] != wanted[field]:
                raise AssertionError(
                    f"{row['label']}/{field}: {row[field]} != {wanted[field]}"
                )
        assert_close(
            row["mean_difference_pp"],
            wanted["mean_difference_pp"],
            row["label"] + "/mean",
        )
        for field in ("pointwise_ci_pp", "bonferroni24_ci_pp"):
            for index, value in enumerate(row[field]):
                assert_close(
                    value, wanted[field][index], f"{row['label']}/{field}/{index}"
                )
    return {
        "status": "PASS",
        "scope": "stored per-document metric filtering and resampling only",
        "training_disjointness_established": False,
        "mask_provenance": MASK_PROVENANCE,
        "documents": {rule: len(selected) for rule, selected in rule_rows.items()},
        "aggregate_method_cells_verified": aggregate_checks,
        "family24_contrasts_verified": len(actual_family),
        "bootstrap_draws": 100_000,
        "seed": 20261104,
    }


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evaluation",
        type=Path,
        default=root / "replay/releases/ICISC_2026_replay_delivery_full_local_rc.zip",
        help="released full-400 replay ZIP or extracted directory",
    )
    parser.add_argument(
        "--expected",
        type=Path,
        default=root
        / "results/icisc2026_camera_ready/training_overlap_current400_results.json",
        help="published exclusion result JSON",
    )
    args = parser.parse_args()
    result = verify(load_evaluation(args.evaluation), load_expected(args.expected))
    json.dump(result, sys.stdout, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
