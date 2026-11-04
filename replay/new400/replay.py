#!/usr/bin/env python3
"""Replay frozen assembly and statistics using separately acquired local sequences."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parent


def verify_code() -> None:
    manifest = json.loads((ROOT / "code_manifest.json").read_text())
    for entry in manifest["files"]:
        path = ROOT / entry["path"]
        if not path.resolve().is_relative_to(ROOT):
            raise ValueError("Unsafe code manifest path")
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["published_sha256"]:
            raise ValueError(f"Frozen code checksum mismatch: {entry['path']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--bundle", type=Path, help="Locally held full replay ZIP")
    inputs.add_argument("--data-dir", type=Path, help="Directory with cohort_minimal.json and candidates_minimal.jsonl")
    parser.add_argument("--quick", action="store_true", help="Check sequences and aggregates without bootstrap statistics")
    args = parser.parse_args()
    verify_code()
    if args.bundle:
        with zipfile.ZipFile(args.bundle) as archive:
            cohort_text = archive.read("data/cohort_minimal.json").decode("utf-8")
            candidate_text = archive.read("data/candidates_minimal.jsonl").decode("utf-8")
    else:
        cohort_text = (args.data_dir / "cohort_minimal.json").read_text(encoding="utf-8")
        candidate_text = (args.data_dir / "candidates_minimal.jsonl").read_text(encoding="utf-8")
    documents = json.loads(cohort_text)["documents"]
    records = [json.loads(line) for line in candidate_text.splitlines() if line.strip()]
    if len(documents) != 400 or len(records) != 6800:
        raise ValueError("Expected 400 documents and 6,800 candidate records")
    if Counter(document["dataset"] for document in documents) != {"nq": 200, "msmarco": 200}:
        raise ValueError("Corpus coverage differs from the frozen study")
    expected = json.loads((ROOT / "expected/evaluation.json").read_text())
    sys.path.insert(0, str(ROOT / "code"))
    from overlap_poc.reviewer_gcube_evaluation import (
        CONFIRMATORY_DRAWS,
        aggregate_cells,
        evaluate_documents,
        hardcase_diagnostics,
        primary_contrasts,
    )

    evaluated = evaluate_documents(documents, records)
    checks = {
        "complete_no_index_errors": evaluated["status"] == "complete" and not evaluated["index_errors"],
        "document_rows": evaluated["rows"] == expected["rows"],
        "coverage": evaluated["coverage"] == expected["coverage"],
        "aggregate_cells": aggregate_cells(evaluated["rows"]) == expected["aggregate_cells"],
    }
    if not args.quick:
        checks["primary_12_contrasts"] = primary_contrasts(
            evaluated["rows"], draws=CONFIRMATORY_DRAWS, coverage_complete=True
        ) == expected["primary"]
        checks["table5_hardcases"] = hardcase_diagnostics(
            documents, records, draws=CONFIRMATORY_DRAWS
        ) == expected["hardcases"]
    if not all(checks.values()):
        raise ValueError("Replay parity failure: " + json.dumps(checks, sort_keys=True))
    print(json.dumps({
        "status": "PASS",
        "documents": len(documents),
        "candidate_records": len(records),
        "method_document_outputs": evaluated["coverage"]["complete_method_documents"],
        "bootstrap_draws": 0 if args.quick else CONFIRMATORY_DRAWS,
        "checks": checks,
        "gpu_required": False,
        "inversion_rerun": False,
        "sequence_payload_distributed_by_repository": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
