"""CPU-only preparation of the proposed strict GTR common-geometry cohort.

This module deliberately does not discover or download source data.  Callers
must provide the pinned ``[0, 200000)`` records (and any prior-only graph
records) explicitly.  It performs no model inference.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import tempfile
from typing import Any, Iterable, Mapping, Sequence

from .reviewer_cohort import normalize_text, word_fivegrams
from .reviewer_cross_encoder_cohort import (
    Record,
    choose_representative,
    component_identity,
    component_rank,
    duplicate_groups,
    member_rank,
    text_sha256,
)
from .reviewer_cross_encoder_common import canonical_bytes, digest, file_sha

SCHEMA = "gcube-strict-gtr-cohort-v1"
SEED = 20261103
FRAME_START = 0
FRAME_END = 200_000
ALLOWED_FRAME_ENDS = (200_000, 500_000)
SOURCE_LENGTH = 151
CONTENT_LENGTH = 31
MODEL_POSITIONS = 32
MAX_START = 255
MAIN_N = 200
SENSITIVITY_N = 60
MAX_CANDIDATE_PAIRS = 1_000_000
LAYOUTS: dict[str, tuple[tuple[int, int], ...]] = {
    "G15": tuple((start, 31) for start in range(0, 121, 15)),
    "G20": tuple((start, 31) for start in range(0, 121, 20)),
    "NO": ((0, 31), (31, 31), (62, 31), (93, 31), (124, 27)),
}
UNIQUE_WINDOWS = tuple(sorted({item for layout in LAYOUTS.values() for item in layout}))


@dataclass(frozen=True)
class SearchResult:
    document: dict[str, Any] | None
    status: str
    token_count: int
    candidate_starts: int
    starts_examined: int
    failure_counts: Mapping[str, int]


@dataclass(frozen=True)
class InvalidRawRecord:
    """One physical resolver row that cannot enter the duplicate graph."""

    dataset: str
    row_index: int
    parent_id: str | None
    resolver_sha256: str
    reason: str
    raw_text: Any
    title: Any


class RawRecordValidationError(ValueError):
    """Expected content-level invalidity in an otherwise valid resolver row."""


def validate_geometry_contract() -> None:
    if {name: len(items) for name, items in LAYOUTS.items()} != {
        "G15": 9, "G20": 7, "NO": 5,
    }:
        raise AssertionError("geometry alias counts changed")
    if len(UNIQUE_WINDOWS) != 17 or sum(map(len, LAYOUTS.values())) != 21:
        raise AssertionError("geometry must have 21 aliases and 17 unique inputs")
    if LAYOUTS["NO"][-1] != (124, 27):
        raise AssertionError("NO tail must be 27 content tokens")
    for layout in LAYOUTS.values():
        if any(start < 0 or length > CONTENT_LENGTH or start + length > SOURCE_LENGTH
               for start, length in layout):
            raise AssertionError("geometry exceeds the common source151 slice")


def _encode(tokenizer: Any, text: str) -> list[int]:
    encoded = tokenizer(text, add_special_tokens=False, truncation=False)
    values = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded
    return [int(value) for value in values]


def _raw_span(text: str, offsets: Sequence[tuple[int, int]], start: int,
              length: int) -> tuple[int, int, str] | None:
    """Return the exact raw span for a token slice, rejecting bad offsets."""

    selected = offsets[start:start + length]
    if len(selected) != length:
        return None
    char_start, char_end = selected[0][0], selected[-1][1]
    if not (0 <= char_start < char_end <= len(text)):
        return None
    previous_start = -1
    previous_end = -1
    for left, right in selected:
        if not (0 <= left < right <= len(text)):
            return None
        if left < previous_start or right < previous_end:
            return None
        previous_start, previous_end = left, right
    return char_start, char_end, text[char_start:char_end]


def _try_start(record: Record, component_id: str, tokenizer: Any,
               ids: Sequence[int], offsets: Sequence[tuple[int, int]],
               source_start: int) -> tuple[dict[str, Any] | None, str]:
    source_span = _raw_span(record.text, offsets, source_start, SOURCE_LENGTH)
    if source_span is None:
        return None, "SOURCE_OFFSET_INVALID"
    source_char_start, source_char_end, source_text = source_span
    reference_ids = list(ids[source_start:source_start + SOURCE_LENGTH])
    if _encode(tokenizer, source_text) != reference_ids:
        return None, "SOURCE151_ROUNDTRIP"

    windows: list[dict[str, Any]] = []
    by_coordinate: dict[tuple[int, int], str] = {}
    for relative_start, length in UNIQUE_WINDOWS:
        absolute_start = source_start + relative_start
        span = _raw_span(record.text, offsets, absolute_start, length)
        if span is None:
            return None, f"WINDOW_OFFSET_INVALID:{relative_start}:{length}"
        char_start, char_end, raw_text = span
        expected_ids = list(ids[absolute_start:absolute_start + length])
        independent_ids = _encode(tokenizer, raw_text)
        if independent_ids != expected_ids:
            return None, f"WINDOW_SLICE_ID_MISMATCH:{relative_start}:{length}"
        model_ids = [int(value) for value in
                     tokenizer.build_inputs_with_special_tokens(independent_ids)]
        if len(model_ids) > MODEL_POSITIONS:
            return None, f"GTR_INPUT_OVERFLOW:{relative_start}:{length}"
        if (len(model_ids) != len(independent_ids) + 1 or
                model_ids[-1] != int(tokenizer.eos_token_id)):
            return None, f"GTR_SPECIAL_TOKEN_CONTRACT:{relative_start}:{length}"
        attention_mask = [1] * len(model_ids) + [0] * (MODEL_POSITIONS - len(model_ids))
        padded_ids = model_ids + [int(tokenizer.pad_token_id)] * (
            MODEL_POSITIONS - len(model_ids))
        window_key = digest({
            "schema": SCHEMA, "record_key": record.record_key,
            "source_start": source_start, "relative_start": relative_start,
            "length": length, "text_sha256": text_sha256(raw_text),
        })
        by_coordinate[(relative_start, length)] = window_key
        windows.append({
            "window_key": window_key,
            "relative_start": relative_start,
            "absolute_token_start": absolute_start,
            "length": length,
            "raw_char_start": char_start,
            "raw_char_end": char_end,
            "text": raw_text,
            "text_sha256": text_sha256(raw_text),
            "content_ids": independent_ids,
            "content_ids_sha256": digest(independent_ids),
            "gtr_input_ids": padded_ids,
            "gtr_attention_mask": attention_mask,
        })

    aliases = {
        name: [by_coordinate[coordinate] for coordinate in coordinates]
        for name, coordinates in LAYOUTS.items()
    }
    if len({key for keys in aliases.values() for key in keys}) != 17:
        raise AssertionError("shared-coordinate alias reuse failed")
    return {
        "dataset": record.dataset,
        "parent_id": record.parent_id,
        "row_index": record.row_index,
        "component_id": component_id,
        "source_token_start": source_start,
        "source_token_end": source_start + SOURCE_LENGTH,
        "source_raw_char_start": source_char_start,
        "source_raw_char_end": source_char_end,
        "raw_reference_text": source_text,
        "raw_reference_sha256": text_sha256(source_text),
        "reference_ids": reference_ids,
        "reference_ids_sha256": digest(reference_ids),
        "windows": windows,
        "geometry_aliases": aliases,
        "split": "main",
        "sensitivity": False,
    }, "STRICT_ELIGIBLE"


def scan_representative(record: Record, component_id: str, tokenizer: Any) -> SearchResult:
    """Select the first valid native-token start in ascending ``0..255`` order."""

    encoded = tokenizer(record.text, add_special_tokens=False, truncation=False,
                        return_offsets_mapping=True)
    ids = [int(value) for value in encoded["input_ids"]]
    offsets = [(int(left), int(right)) for left, right in encoded["offset_mapping"]]
    if len(ids) != len(offsets):
        raise ValueError("token IDs and offset mapping lengths differ")
    if len(ids) < SOURCE_LENGTH:
        return SearchResult(None, "REPRESENTATIVE_TOO_SHORT", len(ids), 0, 0, {})
    candidate_starts = min(MAX_START, len(ids) - SOURCE_LENGTH) + 1
    failures: Counter[str] = Counter()
    for start in range(candidate_starts):
        document, status = _try_start(record, component_id, tokenizer, ids, offsets, start)
        if document is not None:
            return SearchResult(document, status, len(ids), candidate_starts,
                                start + 1, dict(failures))
        failures[status] += 1
    return SearchResult(None, "NO_STRICT_VALID_START", len(ids), candidate_starts,
                        candidate_starts, dict(failures))


def raw_v2_exclusion_pairs(path: Path) -> set[tuple[str, str]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    documents = value.get("documents")
    if value.get("status") != "READY" or not isinstance(documents, list):
        raise ValueError("raw-v2 cohort must be the frozen READY cohort")
    counts = Counter((row.get("dataset"), row.get("split")) for row in documents)
    expected = Counter({("nq", "main"): 200, ("msmarco", "main"): 200,
                        ("nq", "calibration"): 10,
                        ("msmarco", "calibration"): 10})
    if counts != expected:
        raise ValueError(f"raw-v2 exclusions must contain frozen main400/calibration20: {counts}")
    pairs = {(str(row["dataset"]), str(row["parent_id"])) for row in documents}
    if len(pairs) != 420:
        raise ValueError("raw-v2 exclusion parent IDs are not unique")
    return pairs


def prepare(records: Sequence[Record | InvalidRawRecord],
            excluded_pairs: set[tuple[str, str]],
            tokenizer: Any, *, main_n: int = MAIN_N,
            sensitivity_n: int = SENSITIVITY_N,
            frame_end: int = FRAME_END,
            metadata_prior_pairs: set[tuple[str, str]] | None = None,
            max_candidate_pairs: int = MAX_CANDIDATE_PAIRS,
            progress: Any | None = None
            ) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Build a strict cohort, returning no partial documents on insufficiency."""

    validate_geometry_contract()
    if sensitivity_n > main_n:
        raise ValueError("sensitivity_n cannot exceed main_n")
    frame_records = [row for row in records if row.dataset in {"nq", "msmarco"}
                     and FRAME_START <= row.row_index < frame_end]
    frame_counts = Counter(row.dataset for row in frame_records)
    if frame_counts != Counter({"nq": frame_end, "msmarco": frame_end}):
        raise ValueError(f"explicit pinned frame is incomplete: {dict(frame_counts)}")
    for corpus in ("nq", "msmarco"):
        indices = {row.row_index for row in frame_records if row.dataset == corpus}
        if indices != set(range(FRAME_START, frame_end)):
            raise ValueError(f"{corpus} frame row indexes are not exactly [0,{frame_end})")
    valid_records = [row for row in records if isinstance(row, Record)]
    invalid_records = [row for row in records if isinstance(row, InvalidRawRecord)]
    metadata_prior_pairs = metadata_prior_pairs or set()
    if not metadata_prior_pairs.issubset(excluded_pairs):
        raise ValueError("metadata_prior_pairs must be a subset of excluded_pairs")
    metadata_nodes: list[Record] = []
    metadata_node_keys: set[str] = set()
    for row in invalid_records:
        pair = (row.dataset, row.parent_id) if row.parent_id is not None else None
        if pair not in metadata_prior_pairs:
            continue
        if not isinstance(row.raw_text, str) or normalize_text(row.raw_text) != "":
            raise ValueError(
                f"invalid prior parent is not a resolved empty-text record: {pair}")
        title_text = str(row.title) if row.title is not None else None
        node = Record(
            dataset=row.dataset,
            resolver_sha256=row.resolver_sha256,
            parent_id=row.parent_id,
            row_index=row.row_index,
            text=row.raw_text,
            title=title_text,
            normalized_text="",
            normalized_title=normalize_text(title_text) if title_text else None,
            shingles=frozenset(),
        )
        metadata_nodes.append(node)
        metadata_node_keys.add(node.graph_key)
    graph_records = valid_records + metadata_nodes
    represented_pairs = {(row.dataset, row.parent_id) for row in graph_records}
    missing_exclusions = excluded_pairs - represented_pairs
    if missing_exclusions:
        sample = sorted(missing_exclusions)[:5]
        raise ValueError(
            f"joint graph is missing {len(missing_exclusions)} excluded parents; sample={sample}")

    groups, graph_summary = duplicate_groups(
        graph_records, max_candidate_pairs=max_candidate_pairs)
    graph_summary["max_candidate_pairs"] = max_candidate_pairs
    eligible: dict[str, list[tuple[str, str, dict[str, Any]]]] = {
        "nq": [], "msmarco": []}
    reasons = {"nq": Counter(), "msmarco": Counter()}
    ledger: list[dict[str, Any]] = [{
        "dataset": row.dataset,
        "row_index": row.row_index,
        "parent_id": row.parent_id,
        "resolver_sha256": row.resolver_sha256,
        "status": "INVALID_RAW_RECORD",
        "detail": row.reason,
        "graph_role": ("EXCLUDED_PRIOR_METADATA_ONLY"
                       if (row.dataset, row.parent_id) in metadata_prior_pairs
                       else None),
        "raw_text_sha256": (text_sha256(row.raw_text)
                            if isinstance(row.raw_text, str) else None),
        "normalized_title_sha256": (
            text_sha256(normalize_text(str(row.title)))
            if row.title is not None else None),
    } for row in invalid_records]
    starts_examined = Counter()
    candidate_starts = Counter()
    start_failures = {"nq": Counter(), "msmarco": Counter()}
    for group_index, group in enumerate(groups):
        component_id, members = component_identity(group)
        corpora = {row.dataset for row in group}
        connected_to_exclusion = any(
            (row.dataset, row.parent_id) in excluded_pairs for row in group)
        cross_corpus = {"nq", "msmarco"}.issubset(corpora)
        for corpus in sorted(corpora & {"nq", "msmarco"}):
            corpus_frame = [row for row in group if row.dataset == corpus and
                            FRAME_START <= row.row_index < frame_end and
                            row.graph_key not in metadata_node_keys]
            if not corpus_frame:
                continue
            representative = choose_representative(component_id, corpus_frame)
            search: SearchResult | None = None
            if connected_to_exclusion:
                status = "PRIOR_OR_RAW_V2_COMPONENT"
            elif cross_corpus:
                status = "CROSS_CORPUS_COMPONENT"
            else:
                search = scan_representative(representative, component_id, tokenizer)
                status = search.status
                starts_examined[corpus] += search.starts_examined
                candidate_starts[corpus] += search.candidate_starts
                start_failures[corpus].update(search.failure_counts)
            reasons[corpus][status] += 1
            ledger.append({
                "dataset": corpus,
                "component_id": component_id,
                "component_members": members,
                "component_rank": component_rank(component_id, corpus),
                "representative_record_key": representative.record_key,
                "representative_parent_id": representative.parent_id,
                "member_rank": member_rank(component_id, representative),
                "status": status,
                "token_count": search.token_count if search else None,
                "candidate_starts": search.candidate_starts if search else 0,
                "starts_examined": search.starts_examined if search else 0,
                "start_failure_counts": search.failure_counts if search else {},
                "selected_start": (search.document["source_token_start"]
                                   if search and search.document else None),
            })
            if search and search.document:
                eligible[corpus].append((component_rank(component_id, corpus),
                                         component_id, search.document))
        if progress and group_index and group_index % 10_000 == 0:
            progress(f"scanned {group_index}/{len(groups)} duplicate components")

    selected: list[dict[str, Any]] = []
    corpus_status: dict[str, str] = {}
    for corpus in ("nq", "msmarco"):
        eligible[corpus].sort(key=lambda item: (item[0], item[1]))
        corpus_status[corpus] = ("READY" if len(eligible[corpus]) >= main_n
                                 else "INSUFFICIENT_STRICT_ELIGIBLE_COMPONENTS")
    status = ("READY" if all(value == "READY" for value in corpus_status.values())
              else "INCOMPLETE_PREPARATION")
    if status == "READY":
        for corpus in ("nq", "msmarco"):
            for index, (_, _, document) in enumerate(eligible[corpus][:main_n]):
                document["sensitivity"] = index < sensitivity_n
                selected.append(document)

    summary = {
        "status": status,
        "corpus_status": corpus_status,
        "frame_record_counts": dict(frame_counts),
        "valid_frame_record_counts": dict(Counter(
            row.dataset for row in frame_records if isinstance(row, Record))),
        "invalid_raw_record_counts": dict(Counter(
            row.dataset for row in frame_records if isinstance(row, InvalidRawRecord))),
        "invalid_prior_metadata_nodes": {
            "count": len(metadata_nodes),
            "records": [{
                "dataset": row.dataset,
                "parent_id": row.parent_id,
                "role": "EXCLUDED_PRIOR_METADATA_ONLY",
                "resolver_sha256": row.resolver_sha256,
                "raw_text_sha256": text_sha256(row.text),
                "normalized_title_sha256": (
                    text_sha256(row.normalized_title)
                    if row.normalized_title is not None else None),
            } for row in sorted(metadata_nodes,
                                key=lambda item: (item.dataset, item.parent_id))],
        },
        "duplicate_component_count": graph_summary["components"],
        "graph": graph_summary,
        "excluded_parent_count": len(excluded_pairs),
        "reason_counts": {key: dict(value) for key, value in reasons.items()},
        "candidate_starts": dict(candidate_starts),
        "starts_examined": dict(starts_examined),
        "start_failure_counts": {key: dict(value) for key, value in start_failures.items()},
        "eligible_components": {key: len(value) for key, value in eligible.items()},
        "selected_documents": dict(Counter(row["dataset"] for row in selected)),
        "sensitivity_documents": dict(Counter(
            row["dataset"] for row in selected if row["sensitivity"])),
    }
    cohort = {
        "schema": SCHEMA,
        "status": status,
        "protocol": {
            "seed": SEED,
            "frame": [FRAME_START, frame_end],
            "source_length": SOURCE_LENGTH,
            "content_length": CONTENT_LENGTH,
            "gtr_input_positions": MODEL_POSITIONS,
            "max_native_start": MAX_START,
            "layouts": {key: list(value) for key, value in LAYOUTS.items()},
            "main_n_per_corpus": main_n,
            "sensitivity_n_per_corpus": sensitivity_n,
            "representative_selected_before_eligibility": True,
            "raw_substring_independent_tokenization": True,
            "slice_id_equality_required": True,
            "truncation_allowed": False,
        },
        "preparation_summary": summary,
        "documents": selected,
    }
    return cohort, ledger, summary


def make_record(dataset: str, resolver_sha256: str, parent_id: Any, row_index: int,
                text: Any, title: Any = None) -> Record:
    if dataset not in {"nq", "msmarco", "scifact"}:
        raise ValueError(f"unsupported dataset: {dataset}")
    if not isinstance(text, str) or not text:
        raise RawRecordValidationError("record text must be nonempty")
    if parent_id is None:
        raise ValueError("record parent/corpus ID is required")
    canonical_parent = str(parent_id)
    if dataset in {"msmarco", "scifact"} and not canonical_parent.startswith(dataset + ":"):
        canonical_parent = f"{dataset}:{canonical_parent}"
    normalized = normalize_text(text)
    if not normalized:
        raise RawRecordValidationError("normalized record text must be nonempty")
    title_text = str(title) if title is not None else None
    return Record(dataset, resolver_sha256, canonical_parent, int(row_index), text,
                  title_text, normalized,
                  normalize_text(title_text) if title_text else None,
                  word_fivegrams(normalized))


def _invalid_parent_id(dataset: str, value: Any) -> str | None:
    if value is None:
        return None
    parent_id = str(value)
    if dataset in {"msmarco", "scifact"} and not parent_id.startswith(dataset + ":"):
        parent_id = f"{dataset}:{parent_id}"
    return parent_id


def load_manifest_records(
        manifest_path: Path,
        ) -> tuple[list[Record | InvalidRawRecord], dict[str, Any]]:
    """Load explicitly pinned canonical JSONL assets from a resolver manifest."""

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assets = manifest.get("assets")
    if not isinstance(assets, list) or not assets:
        raise ValueError("resolver manifest must contain a nonempty assets list")
    records: list[Record | InvalidRawRecord] = []
    asset_audit: list[dict[str, Any]] = []
    for asset in assets:
        path = Path(asset["path"])
        if not path.is_absolute():
            path = manifest_path.parent / path
        expected_sha = str(asset["sha256"])
        actual_sha = file_sha(path)
        if actual_sha != expected_sha:
            raise ValueError(f"resolver asset SHA256 mismatch: {path}")
        dataset = str(asset["dataset"])
        if dataset not in {"nq", "msmarco", "scifact"}:
            raise ValueError(f"unsupported resolver dataset: {dataset}")
        role = str(asset.get("role", "frame"))
        if role not in {"frame", "graph_exclusion"}:
            raise ValueError(f"unsupported resolver role: {role}")
        if role == "frame" and not isinstance(asset.get("origin_provenance"), Mapping):
            raise ValueError("frame assets require explicit origin_provenance")
        count = 0
        invalid_count = 0
        with path.open(encoding="utf-8") as handle:
            for physical_index, line in enumerate(handle):
                parsed = json.loads(line)
                if not isinstance(parsed, Mapping):
                    raise ValueError(f"physical row {physical_index} must be a JSON object")
                row = parsed
                row_index = int(row.get("row_index", physical_index))
                if role == "frame" and row_index != physical_index:
                    raise ValueError(
                        f"frame row_index {row_index} does not match physical row {physical_index}")
                parent_id = row.get(
                    "corpus_id", row.get(
                        "parent_id", row.get("_id", row.get("doc_id"))))
                if parent_id is None:
                    raise ValueError(f"physical row {physical_index} has no corpus ID")
                if role == "graph_exclusion":
                    # Graph-only NQ/MS records must not accidentally count as
                    # members of the pinned physical [0,200000) source frame.
                    row_index = -1 - physical_index
                try:
                    records.append(make_record(
                        dataset, expected_sha, parent_id, row_index,
                        row.get("text"), row.get("title")))
                except RawRecordValidationError as error:
                    invalid_count += 1
                    records.append(InvalidRawRecord(
                        dataset=dataset,
                        row_index=row_index,
                        parent_id=_invalid_parent_id(dataset, parent_id),
                        resolver_sha256=expected_sha,
                        reason=str(error),
                        raw_text=row.get("text"),
                        title=row.get("title"),
                    ))
                count += 1
        expected_count = int(asset["record_count"])
        if count != expected_count:
            raise ValueError(f"resolver record count mismatch: {path}")
        asset_audit.append({
            "dataset": dataset, "role": role, "path": str(path),
            "sha256": actual_sha, "record_count": count,
            "invalid_raw_record_count": invalid_count,
            "origin_provenance": asset.get("origin_provenance"),
        })
    return records, {"manifest_path": str(manifest_path),
                     "manifest_sha256": file_sha(manifest_path), "assets": asset_audit}


def verify_source_export(resolver_manifest_path: Path,
                         export_manifest_path: Path, *,
                         frame_end: int = FRAME_END) -> dict[str, Any]:
    """Bind the resolver manifest to its verified source export and origins."""

    resolver = json.loads(resolver_manifest_path.read_text(encoding="utf-8"))
    export = json.loads(export_manifest_path.read_text(encoding="utf-8"))
    if export.get("schema_version") != "reviewer_gcube_strict_source_export.v1":
        raise ValueError("unexpected source export schema")
    resolver_binding = export.get("resolver_manifest")
    if not isinstance(resolver_binding, Mapping):
        raise ValueError("source export lacks resolver_manifest binding")
    if resolver_binding.get("sha256") != file_sha(resolver_manifest_path):
        raise ValueError("source export resolver-manifest SHA256 mismatch")
    if export.get("assets") != resolver.get("assets"):
        raise ValueError("source export and resolver asset declarations differ")
    frame_assets = {
        asset.get("dataset"): asset for asset in resolver["assets"]
        if asset.get("role") == "frame"
    }
    if set(frame_assets) != {"nq", "msmarco"}:
        raise ValueError("resolver must declare exactly NQ and MS MARCO frame assets")
    for dataset, asset in frame_assets.items():
        if int(asset.get("record_count", -1)) != frame_end:
            raise ValueError(f"{dataset} frame record_count does not match [0,{frame_end})")
        origin = asset.get("origin_provenance", {})
        if origin.get("physical_row_range") != [0, frame_end]:
            raise ValueError(f"{dataset} origin physical_row_range does not match [0,{frame_end})")

    verified_origins: list[dict[str, Any]] = []
    hash_cache: dict[Path, str] = {}
    for asset in export["assets"]:
        origin = asset.get("origin_provenance")
        if not isinstance(origin, Mapping):
            raise ValueError("source asset lacks origin provenance")
        if "revision" not in origin:
            raise ValueError("source origin lacks an explicit revision field")
        path = Path(str(origin["path"])).resolve()
        if not path.is_file():
            raise ValueError(f"source origin is missing: {path}")
        size = path.stat().st_size
        if size != int(origin["size_bytes"]):
            raise ValueError(f"source origin size mismatch: {path}")
        actual_sha = hash_cache.setdefault(path, file_sha(path))
        if actual_sha != origin["sha256"]:
            raise ValueError(f"source origin SHA256 mismatch: {path}")
        verified_origins.append({
            "dataset": asset["dataset"], "path": str(path), "bytes": size,
            "sha256": actual_sha, "revision": origin["revision"],
        })
    for binding in export.get("inputs", {}).values():
        path = Path(str(binding["path"])).resolve()
        if not path.is_file() or file_sha(path) != binding["sha256"]:
            raise ValueError(f"source export input binding mismatch: {path}")
    return {
        "export_manifest_path": str(export_manifest_path.resolve()),
        "export_manifest_sha256": file_sha(export_manifest_path),
        "resolver_manifest_sha256": file_sha(resolver_manifest_path),
        "verified_origins": verified_origins,
        "frame": [0, frame_end],
    }


def verify_frame_amendment(frame_end: int,
                           amendment_path: Path | None) -> dict[str, Any]:
    """Bind the reviewed source-frame expansion without changing cohort N/geometry."""

    if frame_end not in ALLOWED_FRAME_ENDS:
        raise ValueError(f"frame_end must be one of {ALLOWED_FRAME_ENDS}")
    if frame_end == 500_000 and amendment_path is None:
        raise ValueError("frame500k requires --plan-amendment")
    amendment = None
    if amendment_path is not None:
        if not amendment_path.is_file():
            raise ValueError(f"plan amendment is missing: {amendment_path}")
        amendment = {
            "path": str(amendment_path.resolve()),
            "bytes": amendment_path.stat().st_size,
            "sha256": file_sha(amendment_path),
        }
    return {"frame": [0, frame_end], "plan_amendment": amendment,
            "main_n_per_corpus": MAIN_N,
            "sensitivity_n_per_corpus": SENSITIVITY_N,
            "strict_geometry_unchanged": True}


def verify_offset_audit(path: Path) -> dict[str, Any]:
    """Require the independently generated fixed-start offset audit gate."""

    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema") != "icisc-gcube-fixed-start-offset-audit-v1":
        raise ValueError("unexpected offset-audit schema")
    if value.get("status") != "PASS":
        raise ValueError("offset audit is not PASS")
    scope = value.get("scope", {})
    expected_scope = {
        "cpu_only": True, "tokenizer_only": True, "model_calls": 0,
        "gpu_calls": 0, "inference_executed": False,
    }
    if any(scope.get(key) != expected for key, expected in expected_scope.items()):
        raise ValueError("offset audit scope is not CPU/tokenizer-only")
    checks = value.get("gate", {}).get("checks")
    if not isinstance(checks, Mapping) or not checks or not all(checks.values()):
        raise ValueError("offset audit checks are missing or failed")
    gate = value["gate"]
    expected = gate.get("expected", {})
    observed = gate.get("observed", {})
    if (not isinstance(expected, Mapping) or not isinstance(observed, Mapping) or
            any(expected.get(key) != result for key, result in observed.items())):
        raise ValueError("offset audit observed counts differ from expected counts")
    required_counts = {
        "strict_all17": {"nq": 0, "msmarco": 1},
        "relaxed_content_cap_all17": {"nq": 3, "msmarco": 6},
        "source151_unmappable": {"nq": 13, "msmarco": 73},
        "minilm_input_overflow_windows": 0,
        "next_token_end_classification_changes": 0,
    }
    if any(expected.get(key) != result for key, result in required_counts.items()):
        raise ValueError("offset audit does not bind the frozen expected counts")

    verified_files = 0
    provenance = value.get("provenance", {})
    collections: list[Any] = []
    collections.extend(provenance.get("source_inputs", {}).values())
    for name, files in provenance.get("tokenizers", {}).items():
        if name.endswith("_files"):
            if not isinstance(files, list):
                raise ValueError("offset audit tokenizer file bindings are malformed")
            collections.extend(files)
    collections.extend(provenance.get("code", {}).values())
    for binding in collections:
        if not isinstance(binding, Mapping):
            raise ValueError("offset audit contains malformed provenance binding")
        bound_path = Path(str(binding["path"])).resolve()
        if (not bound_path.is_file() or bound_path.stat().st_size != int(binding["bytes"]) or
                file_sha(bound_path) != binding["sha256"]):
            raise ValueError(f"offset audit provenance mismatch: {bound_path}")
        verified_files += 1
    if verified_files == 0:
        raise ValueError("offset audit has no verified provenance files")
    return {"path": str(path.resolve()), "sha256": file_sha(path),
            "status": "PASS", "verified_file_count": verified_files,
            "expected": expected}


def tokenizer_file_manifest(directory: Path) -> list[dict[str, Any]]:
    names = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
             "spiece.model", "config.json")
    files = []
    for name in names:
        path = directory / name
        if path.exists():
            files.append({"path": str(path.resolve()), "bytes": path.stat().st_size,
                          "sha256": file_sha(path)})
    if not files:
        raise ValueError("tokenizer directory has no bindable tokenizer files")
    return files


def runtime_identity(code_paths: Sequence[Path]) -> dict[str, Any]:
    packages = {}
    for name in ("overlap-vec2text-poc", "transformers", "tokenizers", "numpy"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "code": [{"path": str(path.resolve()), "bytes": path.stat().st_size,
                  "sha256": file_sha(path)} for path in code_paths],
    }


def _execution_bindings(asset_manifest: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "runtime_identity_sha256": digest(asset_manifest.get("runtime_identity")),
        "tokenizer_files_sha256": digest(
            asset_manifest.get("tokenizer", {}).get("files")),
        "offset_audit_sha256": asset_manifest.get("offset_audit", {}).get("sha256"),
        "source_export_manifest_sha256": asset_manifest.get(
            "source_export", {}).get("export_manifest_sha256"),
        "plan_amendment_sha256": asset_manifest.get(
            "frame_protocol", {}).get("plan_amendment", {}).get("sha256")
            if asset_manifest.get("frame_protocol", {}).get("plan_amendment") else None,
    }


def write_outputs(output_dir: Path, cohort: Mapping[str, Any],
                  ledger: Iterable[Mapping[str, Any]], asset_manifest: Mapping[str, Any]) -> None:
    """Stage, validate, and atomically publish a new sealed output directory."""

    if output_dir.exists():
        raise FileExistsError(f"refusing to reuse existing output directory: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(
        prefix=f".{output_dir.name}.staging-", dir=output_dir.parent))
    try:
        for name, value in (("cohort.json", cohort),
                            ("summary.json", cohort["preparation_summary"]),
                            ("asset_manifest.json", asset_manifest)):
            (staging / name).write_bytes(canonical_bytes(value) + b"\n")
        ledger_count = 0
        with (staging / "source_ledger.jsonl").open("w", encoding="utf-8") as handle:
            for row in ledger:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True,
                                        separators=(",", ":"), allow_nan=False) + "\n")
                ledger_count += 1
        for name, value in (("cohort.json", cohort),
                            ("summary.json", cohort["preparation_summary"]),
                            ("asset_manifest.json", asset_manifest)):
            path = staging / name
            if path.read_bytes() != canonical_bytes(value) + b"\n":
                raise ValueError(f"staged {name} canonical-byte validation failed")
            json.loads(path.read_text(encoding="utf-8"))
        files = {}
        for name in ("cohort.json", "summary.json", "asset_manifest.json",
                     "source_ledger.jsonl"):
            path = staging / name
            files[name] = {"bytes": path.stat().st_size, "sha256": file_sha(path)}
        seal = {
            "schema": "gcube-strict-preparation-completion-v1",
            "status": "COMPLETE",
            "cohort_status": cohort["status"],
            "document_count": len(cohort["documents"]),
            "ledger_record_count": ledger_count,
            "files": files,
            "execution_bindings": _execution_bindings(asset_manifest),
        }
        seal["completion_seal_sha256"] = digest(seal)
        (staging / "completion_seal.json").write_bytes(canonical_bytes(seal) + b"\n")
        if json.loads((staging / "completion_seal.json").read_text()) != seal:
            raise ValueError("staged completion-seal validation failed")
        staging.replace(output_dir)
    except Exception as error:
        error.add_note(f"staged artifacts preserved at {staging}")
        raise


def load_completed_cohort(output_dir: Path) -> dict[str, Any]:
    """Load only a completely published preparation directory."""

    seal_path = output_dir / "completion_seal.json"
    if not seal_path.is_file():
        raise ValueError("missing preparation completion seal")
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    claimed = seal.pop("completion_seal_sha256", None)
    if seal.get("status") != "COMPLETE" or claimed != digest(seal):
        raise ValueError("invalid preparation completion seal")
    for name, expected in seal["files"].items():
        path = output_dir / name
        if (not path.is_file() or path.stat().st_size != expected["bytes"] or
                file_sha(path) != expected["sha256"]):
            raise ValueError(f"sealed preparation file mismatch: {name}")
    ledger_count = sum(1 for _ in (output_dir / "source_ledger.jsonl").open())
    if ledger_count != seal["ledger_record_count"]:
        raise ValueError("sealed ledger count mismatch")
    cohort = json.loads((output_dir / "cohort.json").read_text(encoding="utf-8"))
    if (len(cohort["documents"]) != seal["document_count"] or
            cohort["status"] != seal["cohort_status"]):
        raise ValueError("sealed cohort count/status mismatch")
    asset_manifest = json.loads(
        (output_dir / "asset_manifest.json").read_text(encoding="utf-8"))
    if seal.get("execution_bindings") != _execution_bindings(asset_manifest):
        raise ValueError("sealed execution bindings mismatch")
    return cohort
