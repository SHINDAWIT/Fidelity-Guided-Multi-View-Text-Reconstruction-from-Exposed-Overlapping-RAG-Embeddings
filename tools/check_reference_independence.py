#!/usr/bin/env python3
"""Post-hoc conformance check that assembly is independent of reference content."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any
from zipfile import ZipFile

ARCHIVE = Path("replay/releases/ICISC_2026_replay_delivery_full_local_rc.zip")
ZIP_MEMBERS = (
    "data/cohort_minimal.json",
    "data/candidates_minimal.jsonl",
    "code/c50_code_bundle.tar.gz",
)


def _safe_relative(name: str) -> PurePosixPath:
    path = PurePosixPath(name.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or (path.parts and ":" in path.parts[0]):
        raise ValueError(f"unsafe archive member: {name}")
    return path


def _extract_inputs(archive: Path, destination: Path) -> tuple[Path, Path, Path]:
    with ZipFile(archive) as source:
        members = {item.filename: item for item in source.infolist()}
        for name in ZIP_MEMBERS:
            item = members.get(name)
            if item is None:
                raise FileNotFoundError(f"archive member missing: {name}")
            _safe_relative(name)
            if ((item.external_attr >> 16) & 0o170000) == 0o120000:
                raise ValueError(f"symlink archive member: {name}")
            target = destination / Path(*PurePosixPath(name).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read(item))

    code_archive = destination / "code/c50_code_bundle.tar.gz"
    with tarfile.open(code_archive, "r:gz") as source:
        selected = []
        for item in source.getmembers():
            path = _safe_relative(item.name)
            if item.issym() or item.islnk():
                raise ValueError(f"link in code archive: {item.name}")
            if path.parts[:3] == ("project", "src", "overlap_poc"):
                selected.append(item)
        if not selected:
            raise FileNotFoundError("frozen overlap_poc source missing")
        source.extractall(destination, members=selected)

    return (
        destination / "data/cohort_minimal.json",
        destination / "data/candidates_minimal.jsonl",
        destination / "project/src",
    )


def _run(cohort_path: Path, candidates_path: Path, source_root: Path) -> dict[str, Any]:
    sys.path.insert(0, str(source_root))
    from overlap_poc.reviewer_experiments import progressive_policy_assembly
    from overlap_poc.reviewer_gcube_evaluation import (
        _candidate,
        assemble_document,
        index_candidate_records,
    )

    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    records = [
        json.loads(line)
        for line in candidates_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    documents = cohort["documents"]
    indexed, errors = index_candidate_records(
        records, documents, correction_scopes={"50": "all"}
    )
    if errors:
        raise AssertionError(errors[:5])

    fc_no_outputs = 0
    cp_outputs = 0
    exceptions: list[dict[str, Any]] = []
    for document_index, document in enumerate(documents):
        try:
            baseline = assemble_document(document, indexed, 50)
            mutant = copy.deepcopy(document)
            mutant["reference_ids"] = [
                900_000_000 + document_index * 1_000 + index
                for index in range(len(document["reference_ids"]))
            ]
            mutant["reference_ids_sha256"] = f"nonsense-reference-{document_index}"
            for window_index, window in enumerate(mutant["windows"]):
                window["content_ids"] = [
                    -900_000_000 - document_index * 1_000 - window_index * 100 - index
                    for index in range(len(window["content_ids"]))
                ]
                window["content_ids_sha256"] = (
                    f"nonsense-window-{document_index}-{window_index}"
                )
            altered = assemble_document(mutant, indexed, 50)
            encode = lambda value: json.dumps(
                value, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
            if encode(baseline) != encode(altered):
                raise AssertionError("FC/NO assembly changed")
            fc_no_outputs += sum(len(methods) for methods in baseline.values())

            cp_baseline = None
            for candidate_document in (document, mutant):
                windows = {
                    str(window["window_key"]): window
                    for window in candidate_document["windows"]
                }
                prefix = (
                    str(candidate_document["dataset"]),
                    str(candidate_document["parent_id"]),
                )
                candidates = tuple(
                    _candidate(
                        indexed[(*prefix, str(key), 50)],
                        expected_length=int(windows[str(key)]["length"]),
                    )
                    for key in candidate_document["geometry_aliases"]["G15"]
                )
                current = {
                    policy: progressive_policy_assembly(candidates, policy=policy)
                    for policy in ("left", "right", "fidelity")
                }
                if cp_baseline is None:
                    cp_baseline = current
                elif current != cp_baseline:
                    raise AssertionError("CP assembly changed")
            cp_outputs += 3
        except (AssertionError, IndexError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            exceptions.append(
                {
                    "document_index": document_index,
                    "component_id": document.get("component_id"),
                    "error": repr(exc),
                }
            )
            break

    return {
        "schema": "icisc-posthoc-reference-independence-conformance-v1",
        "classification": (
            "posthoc_conformance_verification_not_new_experiment_or_prespecified_family"
        ),
        "status": "PASS" if len(documents) == 400 and not exceptions else "FAIL",
        "documents": len(documents),
        "candidate_records": len(records),
        "correction_steps": 50,
        "held_fixed": [
            "candidate content_ids",
            "candidate local_score/fidelity",
            "candidate order",
            "geometry aliases",
            "window lengths",
            "window keys",
        ],
        "mutated_fields": {
            "document": ["reference_ids", "reference_ids_sha256"],
            "window": ["content_ids", "content_ids_sha256"],
        },
        "mutation": (
            "deterministic nonsense integer sequences preserving list lengths; "
            "nonsense digest labels"
        ),
        "fc_no_outputs_byte_identical": fc_no_outputs,
        "fc_no_policies": [
            "G15/fc_l",
            "G15/fc_r",
            "G15/fc_center",
            "G15/fc_f",
            "G20/fc_l",
            "G20/fc_r",
            "G20/fc_center",
            "G20/fc_f",
            "NO/no_concat",
        ],
        "cp_outputs_identical": cp_outputs,
        "cp_policies": ["G15/left", "G15/right", "G15/fidelity"],
        "score_or_evaluation_called": False,
        "gpu_or_model_called": False,
        "exceptions": exceptions,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=Path.cwd())
    parser.add_argument(
        "--work",
        type=Path,
        help="Optional parent for retained extracted inputs; defaults to a temporary directory.",
    )
    args = parser.parse_args()
    repository = args.repository.resolve()
    archive = repository / ARCHIVE
    if not archive.is_file():
        raise FileNotFoundError(archive)

    if args.work is None:
        with tempfile.TemporaryDirectory(prefix="icisc-reference-independence-") as temporary:
            cohort, candidates, source = _extract_inputs(archive, Path(temporary))
            result = _run(cohort, candidates, source)
    else:
        args.work.mkdir(parents=True, exist_ok=True)
        retained = Path(tempfile.mkdtemp(prefix="reference-independence-", dir=args.work))
        cohort, candidates, source = _extract_inputs(archive, retained)
        result = _run(cohort, candidates, source)
        result["retained_work"] = str(retained)

    print(json.dumps(result, sort_keys=True, indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
