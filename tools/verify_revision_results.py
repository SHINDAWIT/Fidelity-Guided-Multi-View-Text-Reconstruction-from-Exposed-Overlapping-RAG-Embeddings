#!/usr/bin/env python3
"""Verify public new-400 arithmetic, contrasts, coverage, and file fingerprints."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/icisc2026_revision_v10"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def main() -> None:
    study = json.loads((RESULTS / "study.json").read_text())
    expected = json.loads((ROOT / "replay/new400/expected/evaluation.json").read_text())
    primary = json.loads((RESULTS / "primary_contrasts.json").read_text())
    rows = list(csv.DictReader((RESULTS / "aggregate_cells.csv").open(newline="")))
    require(len(rows) == 18, "Expected eighteen aggregate cells")
    cells = {}
    for row in rows:
        require(int(row["documents_complete"]) == 200 and int(row["documents_failed"]) == 0, "Incomplete aggregate cell")
        require(int(row["reference_tokens"]) == 30200, "Reference denominator differs")
        cells[row["dataset"], row["geometry"], row["method"]] = float(row["token_recovery"])
    for cell in expected["aggregate_cells"]:
        for method, metrics in cell["methods"].items():
            key = cell["dataset"], cell["geometry"], method
            require(math.isclose(cells[key], metrics["token_recovery"], abs_tol=1e-14), "CSV and sealed aggregate differ")
            require(math.isclose(metrics["exact_matched_token_count"] / 30200, cells[key], abs_tol=1e-14), "Match counts and recovery differ")
    require(primary == expected["primary"], "Public contrasts differ from sealed results")
    require(len(primary["contrasts"]) == 12, "Expected twelve primary contrasts")
    positive = 0
    for contrast in primary["contrasts"]:
        corpus, geometry = contrast["dataset"], contrast["geometry"]
        other = contrast["contrast"].removeprefix("fc_f_minus_")
        baseline = cells[corpus, "NO" if other == "no_concat" else geometry, other]
        difference = 100 * (cells[corpus, geometry, "fc_f"] - baseline)
        result = contrast["result"]
        require(math.isclose(difference, result["mean_difference_pp"], abs_tol=1e-10), "Contrast arithmetic differs")
        require(result["wins"] + result["ties"] + result["losses"] == 200, "Document contrasts do not total 200")
        require(result["positive_claim_supported"] == (result["bonferroni_ci_pp"][0] > 0), "CI direction and claim disagree")
        positive += result["positive_claim_supported"]
    require(positive == 11, "Expected eleven positive adjusted intervals")
    require(study["coverage"] == expected["coverage"], "Coverage differs")
    require(len(expected["rows"]) == 400, "Expected four hundred document rows")
    require(len(expected["hardcases"]) == 4, "Expected four hard-case cells")
    manifest = json.loads((ROOT / "PUBLICATION_MANIFEST.json").read_text())
    for entry in manifest["files"]:
        path = ROOT / entry["path"]
        require(path.resolve().is_relative_to(ROOT), "Unsafe publication manifest path")
        data = path.read_bytes()
        require(len(data) == entry["bytes"] and hashlib.sha256(data).hexdigest() == entry["sha256"], f"Fingerprint differs: {entry['path']}")
    print("PASS: 400 documents, 18 aggregate cells, 12 contrasts, 11 positive adjusted intervals, four hard-case cells, and publication fingerprints")
    print("Scope: public numerical and file-integrity checks; no sequence replay or new inversion")


if __name__ == "__main__":
    main()
