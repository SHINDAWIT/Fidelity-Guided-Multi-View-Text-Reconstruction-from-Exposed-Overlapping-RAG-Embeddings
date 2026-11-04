"""Source-only cohort preparation for the fixed cross-encoder experiment."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

from .reviewer_cohort import DisjointSet, jaccard, normalize_text, word_fivegrams
from .reviewer_cross_encoder_common import (
    CALIBRATION_N,
    CONTENT_LENGTH,
    GTR_ENCODER_DIR,
    LAYOUTS,
    MAIN_N,
    MINILM_ENCODER_DIR,
    PRIOR_INVENTORY,
    PRIOR_INVENTORY_SHA,
    ROOT,
    SCHEMA,
    SEED,
    SENSITIVITY_N,
    SOURCE_LENGTH,
    T5_DIR,
    canonical_bytes,
    digest,
    file_sha,
    unique_layout_windows,
    write_json,
)

NEAR_DUPLICATE_THRESHOLD = 0.90


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Record:
    dataset: str
    resolver_sha256: str
    parent_id: str
    row_index: int
    text: str
    title: str | None
    normalized_text: str
    normalized_title: str | None
    shingles: frozenset[tuple[str, ...]]

    @property
    def record_key(self) -> list[str]:
        return [self.dataset, self.resolver_sha256, self.parent_id]

    @property
    def graph_key(self) -> str:
        return digest({"schema": "crossenc-graph-key-v1", "record_key": self.record_key})


def component_identity(records: Sequence[Record]) -> tuple[str, list[list[str]]]:
    members = sorted(record.record_key for record in records)
    return digest({"schema": "crossenc-component-v1", "members": members}), members


def member_rank(component_id: str, record: Record) -> str:
    return digest({
        "schema": "crossenc-member-rank-v1",
        "seed": SEED,
        "component_id": component_id,
        "record_key": record.record_key,
    })


def component_rank(component_id: str, corpus: str) -> str:
    return digest({
        "schema": "crossenc-component-rank-v1",
        "seed": SEED,
        "corpus": corpus,
        "component_id": component_id,
    })


def choose_representative(component_id: str, records: Sequence[Record]) -> Record:
    return min(records, key=lambda record: (
        member_rank(component_id, record), canonical_bytes(record.record_key)
    ))


def choose_explicit_prior_representative(
        component_id: str, records: Sequence[Record], corpus: str,
        prior_pairs: set[tuple[str, str]]) -> Record:
    candidates = [record for record in records
                  if record.dataset == corpus and
                  (record.dataset, record.parent_id) in prior_pairs]
    if not candidates:
        raise ValueError("prior component has no explicit prior member for corpus")
    return choose_representative(component_id, candidates)


def _canonical_parent_id(dataset: str, value: Any) -> str:
    text = str(value)
    if dataset == "msmarco" and not text.startswith("msmarco:"):
        return f"msmarco:{text}"
    if dataset == "scifact" and not text.startswith("scifact:"):
        return f"scifact:{text}"
    return text


def _extract_prior_ids(item: Mapping[str, Any], path: Path) -> list[str]:
    dataset = str(item["dataset"])
    extractor = str(item["extractor"])
    if extractor.startswith("JSONL physical rows[0:1000]"):
        values: list[str] = []
        with path.open(encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                if index == 1000:
                    break
                values.append(_canonical_parent_id(dataset, json.loads(line)["_id"]))
        return values
    value = json.loads(path.read_text(encoding="utf-8"))
    if "$.documents[*].passage_id" in extractor:
        return [_canonical_parent_id(dataset, row["passage_id"])
                for row in value["documents"]]
    if "$.document_ids[*]" in extractor:
        return [_canonical_parent_id(dataset, parent_id)
                for parent_id in value["document_ids"]]
    if "$.profiles[*].views[*].record_id" in extractor:
        return [_canonical_parent_id(dataset, view["record_id"])
                for profile in value["profiles"] for view in profile["views"]]
    if "$.documents[*].{dataset,passage_id}" in extractor:
        aliases = {"NQ": "nq", "MS_MARCO": "msmarco"}
        return [_canonical_parent_id(aliases[row["dataset"]], row["passage_id"])
                for row in value["documents"]]
    raise ValueError(f"unsupported frozen prior extractor: {extractor}")


def verify_prior_inventory(root: Path = ROOT) -> tuple[dict[str, Any], set[tuple[str, str]]]:
    if file_sha(PRIOR_INVENTORY) != PRIOR_INVENTORY_SHA:
        raise ValueError("frozen prior inventory SHA256 mismatch")
    inventory = json.loads(PRIOR_INVENTORY.read_text(encoding="utf-8"))
    if len(inventory["prior_inventory_inputs"]) != 23:
        raise ValueError("frozen prior inventory must contain exactly 23 inputs")
    extracted_union: set[tuple[str, str]] = set()
    checked_inputs: list[dict[str, Any]] = []
    for item in inventory["prior_inventory_inputs"]:
        path = root / item["path"]
        if not path.is_file() or file_sha(path) != item["sha256"]:
            raise ValueError(f"prior input missing or changed: {item['path']}")
        ids = _extract_prior_ids(item, path)
        pairs = {(str(item["dataset"]), parent_id) for parent_id in ids}
        if str(item["dataset"]) == "mixed":
            document = json.loads(path.read_text(encoding="utf-8"))
            aliases = {"NQ": "nq", "MS_MARCO": "msmarco"}
            pairs = {(aliases[row["dataset"]], _canonical_parent_id(
                aliases[row["dataset"]], row["passage_id"])) for row in document["documents"]}
        if len(ids) != item["expected_extracted_item_count"]:
            raise ValueError(f"prior extracted count mismatch: {item['path']}")
        if len(pairs) != item["expected_unique_parent_count"]:
            raise ValueError(f"prior unique count mismatch: {item['path']}")
        if digest(sorted([list(pair) for pair in pairs])) != item["unique_parent_ids_sha256"]:
            raise ValueError(f"prior ID digest mismatch: {item['path']}")
        extracted_union.update(pairs)
        checked_inputs.append({"path": item["path"], "sha256": item["sha256"],
                               "extracted": len(ids), "unique": len(pairs)})

    resolved = inventory["resolved_parent_records"]
    resolved_sorted = sorted(resolved, key=lambda row: (row["dataset"], row["parent_id"]))
    pairs = {(row["dataset"], row["parent_id"]) for row in resolved}
    raw_hashes = sorted({row["raw_text_sha256"] for row in resolved})
    normalized_hashes = sorted({row["normalized_full_parent_text_sha256"] for row in resolved})
    checks = {
        "parent_union_count": len(pairs),
        "parent_union_sha256": digest(sorted([list(pair) for pair in pairs])),
        "resolved_parent_records_sha256": digest(resolved_sorted),
        "raw_text_hash_union_count": len(raw_hashes),
        "raw_text_hash_union_sha256": digest(raw_hashes),
        "normalized_full_parent_hash_union_count": len(normalized_hashes),
        "normalized_full_parent_hash_union_sha256": digest(normalized_hashes),
    }
    expected = {
        "parent_union_count": inventory["expected_parent_union_count"],
        "parent_union_sha256": inventory["expected_parent_union_sha256"],
        "resolved_parent_records_sha256": inventory["expected_resolved_parent_records_sha256"],
        "raw_text_hash_union_count": inventory["expected_raw_text_hash_union_count"],
        "raw_text_hash_union_sha256": inventory["expected_raw_text_hash_union_sha256"],
        "normalized_full_parent_hash_union_count": inventory["expected_normalized_full_parent_hash_union_count"],
        "normalized_full_parent_hash_union_sha256": inventory["expected_normalized_full_parent_hash_union_sha256"],
    }
    if checks != expected or pairs != extracted_union:
        raise ValueError("frozen prior union verification failed")
    return {
        "status": "VERIFIED",
        "inventory_path": str(PRIOR_INVENTORY.relative_to(root)),
        "inventory_sha256": PRIOR_INVENTORY_SHA,
        "checked_inputs": checked_inputs,
        "checks": checks,
    }, pairs


def _make_record(dataset: str, resolver_sha: str, parent_id: Any, row_index: int,
                 text: Any, title: Any) -> Record:
    if not isinstance(text, str) or not text:
        raise ValueError("record text must be nonempty")
    normalized = normalize_text(text)
    if not normalized:
        raise ValueError("normalized record text must be nonempty")
    title_text = str(title) if title is not None else None
    return Record(dataset, resolver_sha, _canonical_parent_id(dataset, parent_id), row_index,
                  text, title_text, normalized, normalize_text(title_text) if title_text else None,
                  word_fivegrams(normalized))


def load_joint_records(inventory: Mapping[str, Any], root: Path = ROOT
                       ) -> tuple[list[Record], list[dict[str, Any]], dict[str, Any]]:
    assets = {row["dataset"]: row for row in inventory["parent_resolver_assets"]}
    records: list[Record] = []
    invalid: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    prior_scifact = {row["parent_id"] for row in inventory["resolved_parent_records"]
                     if row["dataset"] == "scifact"}
    for dataset in ("nq", "msmarco", "scifact"):
        asset = assets[dataset]
        path = root / asset["path"]
        if file_sha(path) != asset["sha256"]:
            raise ValueError(f"resolver asset changed: {asset['path']}")
        if dataset == "nq":
            physical_rows = 0
            with path.open(encoding="utf-8") as handle:
                for index, line in enumerate(handle):
                    physical_rows += 1
                    if index >= 50000:
                        continue
                    row = json.loads(line)
                    try:
                        records.append(_make_record(dataset, asset["sha256"], row["_id"],
                                                    index, row.get("text"), row.get("title")))
                        counts[dataset] += 1
                    except Exception as error:
                        invalid.append({"dataset": dataset, "row_index": index,
                                        "status": "INVALID_RAW_RECORD", "reason": str(error)})
            if physical_rows != asset["expected_resolver_row_count"]:
                raise ValueError("NQ resolver row count mismatch")
        elif dataset == "msmarco":
            import pyarrow.parquet as pq
            parquet = pq.ParquetFile(path)
            expected_rows = asset["expected_resolver_row_count"]
            if parquet.metadata.num_rows < expected_rows:
                raise ValueError("MS MARCO resolver has fewer rows than frozen prefix")
            table = parquet.read(columns=["_id", "text", "title"]).slice(0, expected_rows)
            if table.num_rows != expected_rows:
                raise ValueError("MS MARCO frozen prefix row count mismatch")
            for index, row in enumerate(table.to_pylist()):
                try:
                    records.append(_make_record(dataset, asset["sha256"], row["_id"],
                                                index, row.get("text"), row.get("title")))
                    counts[dataset] += 1
                except Exception as error:
                    invalid.append({"dataset": dataset, "row_index": index,
                                    "status": "INVALID_RAW_RECORD", "reason": str(error)})
        else:
            seen = 0
            physical_rows = 0
            with path.open(encoding="utf-8") as handle:
                for index, line in enumerate(handle):
                    physical_rows += 1
                    row = json.loads(line)
                    parent_id = _canonical_parent_id(dataset, row["doc_id"])
                    if parent_id not in prior_scifact:
                        continue
                    text = " ".join(str(part) for part in row["abstract"])
                    records.append(_make_record(dataset, asset["sha256"], parent_id, index,
                                                text, row.get("title")))
                    seen += 1
            if seen != len(prior_scifact):
                raise ValueError("could not resolve every prior SciFact parent")
            if physical_rows != asset["expected_resolver_row_count"]:
                raise ValueError("SciFact resolver row count mismatch")
            counts[dataset] = seen
    return records, invalid, {"valid_records": dict(counts), "invalid_records": len(invalid)}


def duplicate_groups(
        records: Sequence[Record], *, max_candidate_pairs: int | None = None,
        ) -> tuple[list[list[Record]], dict[str, Any]]:
    if max_candidate_pairs is not None and max_candidate_pairs < 0:
        raise ValueError("max_candidate_pairs must be nonnegative or None")
    by_key = {record.graph_key: record for record in records}
    if len(by_key) != len(records):
        raise ValueError("record-key collision or repeated resolver parent")
    dsu = DisjointSet(by_key)
    exact: dict[str, str] = {}
    titles: dict[str, str] = {}
    edge_counts = Counter()
    for key, record in by_key.items():
        for label, value, index in (
            ("exact_text", record.normalized_text, exact),
            ("exact_title", record.normalized_title, titles),
        ):
            if not value:
                continue
            incumbent = index.setdefault(value, key)
            if incumbent != key:
                dsu.union(incumbent, key)
                edge_counts[label] += 1
    normalized_representatives: dict[str, str] = {}
    for key, record in by_key.items():
        normalized_representatives.setdefault(record.normalized_text, key)
    near_keys = list(normalized_representatives.values())
    frequencies: Counter[tuple[str, ...]] = Counter(
        shingle for key in near_keys for shingle in by_key[key].shingles)
    prefix_index: dict[tuple[str, ...], list[str]] = defaultdict(list)
    candidate_pairs: set[tuple[str, str]] = set()
    for key in sorted(near_keys):
        shingles = sorted(by_key[key].shingles,
                          key=lambda value: (frequencies[value], value))
        prefix_length = len(shingles) - math.ceil(NEAR_DUPLICATE_THRESHOLD * len(shingles)) + 1
        for shingle in shingles[:max(0, prefix_length)]:
            for other in prefix_index[shingle]:
                candidate_pairs.add(tuple(sorted((key, other))))
                if (max_candidate_pairs is not None and
                        len(candidate_pairs) > max_candidate_pairs):
                    raise ValueError(
                        f"near-duplicate candidate-pair bound exceeded: "
                        f"{len(candidate_pairs)} > {max_candidate_pairs}")
            prefix_index[shingle].append(key)
    for left, right in sorted(candidate_pairs):
        a, b = by_key[left].shingles, by_key[right].shingles
        shorter, longer = sorted((len(a), len(b)))
        if longer and shorter / longer >= NEAR_DUPLICATE_THRESHOLD:
            score = jaccard(a, b)
            if score is not None and score >= NEAR_DUPLICATE_THRESHOLD:
                dsu.union(left, right)
                edge_counts["near_duplicate"] += 1
    groups: dict[str, list[Record]] = defaultdict(list)
    for key, record in by_key.items():
        groups[dsu.find(key)].append(record)
    histogram = Counter(len(group) for group in groups.values())
    return list(groups.values()), {
        "records": len(records), "components": len(groups),
        "candidate_pairs": len(candidate_pairs), "edges": dict(edge_counts),
        "component_size_histogram": {str(k): v for k, v in sorted(histogram.items())},
    }


def verify_tokenizer_parity(canonical: Any, gtr: Any) -> dict[str, Any]:
    special = ["pad_token_id", "eos_token_id", "unk_token_id", "bos_token_id"]
    if canonical.get_vocab() != gtr.get_vocab():
        raise ValueError("canonical T5 and GTR vocabularies differ")
    for attribute in special:
        if getattr(canonical, attribute) != getattr(gtr, attribute):
            raise ValueError(f"canonical T5 and GTR {attribute} differ")
    return {"vocabulary_equal": True, "vocab_size": len(canonical.get_vocab()),
            "special_ids": {attribute: getattr(canonical, attribute) for attribute in special}}


def materialize_document(record: Record, component_id: str, canonical: Any,
                         gtr: Any, minilm: Any, *, protocol: str = "strict-v1"
                         ) -> tuple[dict[str, Any] | None, str, str | None]:
    if protocol not in {"strict-v1", "raw-v2"}:
        raise ValueError(f"unknown cohort protocol: {protocol}")
    encoded = canonical(record.text, add_special_tokens=False, truncation=False,
                        return_offsets_mapping=True)
    ids = list(encoded["input_ids"])
    offsets = [tuple(pair) for pair in encoded["offset_mapping"]]
    if len(ids) < SOURCE_LENGTH:
        return None, "REPRESENTATIVE_TOO_SHORT", f"content_tokens={len(ids)}"
    end = offsets[SOURCE_LENGTH - 1][1]
    raw_reference = record.text[:end]
    reference_ids = ids[:SOURCE_LENGTH]
    if offsets[0][0] != 0 or list(canonical.encode(
            raw_reference, add_special_tokens=False, truncation=False)) != reference_ids:
        return None, "SOURCE151_MAPPING", "fixed start0 raw prefix does not retokenize exactly"
    windows: list[dict[str, Any]] = []
    aliases = {name: [] for name in LAYOUTS}
    overlap_windows = set(LAYOUTS["G15"]) | set(LAYOUTS["G20"])
    for start, length in unique_layout_windows():
        char_start = offsets[start][0]
        char_end = offsets[start + length - 1][1]
        text = raw_reference[char_start:char_end]
        canonical_ids = reference_ids[start:start + length]
        standalone_ids = list(gtr.encode(text, add_special_tokens=False, truncation=False))
        slice_id_equal = standalone_ids == canonical_ids
        if protocol == "strict-v1" and not slice_id_equal:
            return None, "WINDOW_ROUNDTRIP", f"start={start},length={length}"
        target_content_ids = canonical_ids if protocol == "strict-v1" else standalone_ids
        gtr_positions = 32 if protocol == "strict-v1" else 35
        gtr_ids = list(gtr.build_inputs_with_special_tokens(target_content_ids))
        if len(gtr_ids) > gtr_positions:
            return None, "GTR_INPUT_OVERFLOW", f"start={start},positions={len(gtr_ids)}"
        gtr_mask = [1] * len(gtr_ids) + [0] * (gtr_positions - len(gtr_ids))
        gtr_ids += [gtr.pad_token_id] * (gtr_positions - len(gtr_ids))
        mini = minilm(text, add_special_tokens=True, truncation=False)
        mini_ids = list(mini["input_ids"])
        if len(mini_ids) > 128:
            return None, "MINILM_INPUT_OVERFLOW", f"start={start},positions={len(mini_ids)}"
        key = f"{record.dataset}:{record.parent_id}:{start}:{length}"
        windows.append({
            "window_key": key, "start": start, "length": length, "text": text,
            "text_sha256": text_sha256(text), "canonical_ids": canonical_ids,
            "gtr_content_ids": target_content_ids,
            "canonical_slice_id_equal": slice_id_equal,
            "canonical_slice_ids_sha256": digest(canonical_ids),
            "gtr_content_ids_sha256": digest(target_content_ids),
            "actual_gtr_content_length": len(target_content_ids),
            "raw_char_start": char_start, "raw_char_end": char_end,
            "gtr_input_ids": gtr_ids, "gtr_attention_mask": gtr_mask,
            "minilm_input_ids": mini_ids,
            "minilm_attention_mask": list(mini.get("attention_mask", [1] * len(mini_ids))),
            "requires_fidelity": (start, length) in overlap_windows,
        })
    by_coordinate = {(window["start"], window["length"]): window["window_key"]
                     for window in windows}
    for name, coordinates in LAYOUTS.items():
        aliases[name] = [by_coordinate[coordinate] for coordinate in coordinates]
    return {
        "dataset": record.dataset, "parent_id": record.parent_id,
        "component_id": component_id, "split": None, "sensitivity": False,
        "raw_reference_text": raw_reference, "reference_ids": reference_ids,
        "windows": windows, "geometry_aliases": aliases,
    }, "COMMON_ELIGIBLE", None


def prepare(records: Sequence[Record], prior_pairs: set[tuple[str, str]], canonical: Any,
            gtr: Any, minilm: Any, *, calibration_n: int = CALIBRATION_N,
            main_n: int = MAIN_N, protocol: str = "strict-v1",
            progress: Callable[[str], None] | None = None
            ) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    if protocol not in {"strict-v1", "raw-v2"}:
        raise ValueError(f"unknown cohort protocol: {protocol}")
    groups, graph_summary = duplicate_groups(records)
    if progress:
        progress(f"duplicate graph complete: {len(records)} records -> {len(groups)} components")
    ledger: list[dict[str, Any]] = []
    eligible: dict[str, list[tuple[str, str, dict[str, Any]]]] = {"nq": [], "msmarco": []}
    calibration_eligible: dict[str, list[tuple[str, str, dict[str, Any]]]] = {
        "nq": [], "msmarco": []}
    reasons: dict[str, Counter[str]] = {"nq": Counter(), "msmarco": Counter()}
    for index, group in enumerate(groups):
        component_id, members = component_identity(group)
        corpora = {record.dataset for record in group}
        prior = any((record.dataset, record.parent_id) in prior_pairs for record in group)
        cross_main = {"nq", "msmarco"}.issubset(corpora)
        for corpus in (corpora & {"nq", "msmarco"}):
            corpus_records = [record for record in group if record.dataset == corpus]
            missing_explicit_prior = False
            if protocol == "raw-v2" and prior:
                try:
                    representative = choose_explicit_prior_representative(
                        component_id, group, corpus, prior_pairs)
                except ValueError:
                    representative = choose_representative(component_id, corpus_records)
                    missing_explicit_prior = True
            else:
                representative = choose_representative(component_id, corpus_records)
            detail = None
            document = None
            pool = "excluded"
            if prior and protocol == "strict-v1":
                reason = "PRIOR_COMPONENT"
            elif cross_main:
                reason = "CROSS_MAIN_CORPUS_COMPONENT"
            elif missing_explicit_prior:
                reason = "NO_SAME_CORPUS_EXPLICIT_PRIOR_MEMBER"
            else:
                document, reason, detail = materialize_document(
                    representative, component_id, canonical, gtr, minilm,
                    protocol=protocol)
                pool = "prior_calibration" if prior else "fresh_main"
            reasons[corpus][reason] += 1
            retokenization_audit = None
            if document is not None:
                retokenization_audit = [{
                    "window_key": window["window_key"],
                    "canonical_slice_id_equal": window["canonical_slice_id_equal"],
                    "canonical_slice_ids_sha256": window["canonical_slice_ids_sha256"],
                    "gtr_content_ids_sha256": window["gtr_content_ids_sha256"],
                    "canonical_length": len(window["canonical_ids"]),
                    "actual_gtr_content_length": window["actual_gtr_content_length"],
                } for window in document["windows"]
                    if not window["canonical_slice_id_equal"]]
            ledger.append({
                "dataset": corpus, "component_id": component_id,
                "component_members": members, "representative_parent_id": representative.parent_id,
                "representative_record_key": representative.record_key,
                "member_rank": member_rank(component_id, representative),
                "component_rank": component_rank(component_id, corpus),
                "status": reason, "detail": detail, "selection_pool": pool,
                "window_retokenization_mismatches": retokenization_audit,
            })
            if document is not None:
                ranked = (component_rank(component_id, corpus), component_id, document)
                if protocol == "raw-v2" and prior:
                    calibration_eligible[corpus].append(ranked)
                else:
                    eligible[corpus].append(ranked)
        if progress and index and index % 10000 == 0:
            progress(f"eligibility {index}/{len(groups)} components")
    documents: list[dict[str, Any]] = []
    corpus_status: dict[str, str] = {}
    for corpus in ("nq", "msmarco"):
        eligible[corpus].sort(key=lambda item: (item[0], item[1]))
        calibration_eligible[corpus].sort(key=lambda item: (item[0], item[1]))
        required = calibration_n + main_n if protocol == "strict-v1" else main_n
        enough_main = len(eligible[corpus]) >= required
        enough_calibration = (protocol == "strict-v1" or
                              len(calibration_eligible[corpus]) >= calibration_n)
        corpus_status[corpus] = ("READY" if enough_main and enough_calibration
                                 else "INSUFFICIENT_COMMON_ELIGIBLE_COMPONENTS")
        if corpus_status[corpus] == "READY":
            if protocol == "strict-v1":
                for selected_index, (_, _, document) in enumerate(eligible[corpus][:required]):
                    document["split"] = "calibration" if selected_index < calibration_n else "main"
                    document["sensitivity"] = (document["split"] == "main" and
                                                 selected_index - calibration_n < SENSITIVITY_N)
                    documents.append(document)
            else:
                for _, _, document in calibration_eligible[corpus][:calibration_n]:
                    document["split"] = "calibration"
                    document["sensitivity"] = False
                    document["calibration_origin"] = "prior_observed"
                    documents.append(document)
                for selected_index, (_, _, document) in enumerate(eligible[corpus][:main_n]):
                    document["split"] = "main"
                    document["sensitivity"] = selected_index < SENSITIVITY_N
                    document["calibration_origin"] = None
                    documents.append(document)
    status = "READY" if all(value == "READY" for value in corpus_status.values()) else "INCOMPLETE_PREPARATION"
    if status != "READY":
        documents = []
    summary = {
        "status": status, "corpus_status": corpus_status,
        "eligible_components": {key: len(value) for key, value in eligible.items()},
        "fresh_main_eligible_components": {key: len(value) for key, value in eligible.items()},
        "prior_calibration_eligible_components": {
            key: len(value) for key, value in calibration_eligible.items()},
        "selected_documents": Counter(document["dataset"] for document in documents),
        "reason_counts": {key: dict(value) for key, value in reasons.items()},
        "graph": graph_summary,
    }
    cohort = {
        "schema": SCHEMA, "schema_version": 1, "status": status,
        "protocol": {
            "protocol_id": protocol,
            "seed": SEED, "fixed_source_start": 0, "source_length": SOURCE_LENGTH,
            "content_length": CONTENT_LENGTH, "layouts": LAYOUTS,
            "calibration_n_per_corpus": calibration_n, "main_n_per_corpus": main_n,
            "sensitivity_n_per_corpus": SENSITIVITY_N,
            "inverter_training_domain": {"minilm": "msmarco", "gtr": "nq"},
            "training_membership_status": "unknown",
            "gtr_input_positions": 32 if protocol == "strict-v1" else 35,
            "raw_retokenization": protocol == "raw-v2",
            "canonical_source151_mapping_required": True,
            "window_canonical_slice_id_equality_required": protocol == "strict-v1",
            "calibration_origin": ("fresh" if protocol == "strict-v1"
                                   else "prior_observed"),
        },
        "preparation_summary": summary, "documents": documents,
    }
    return cohort, ledger, summary


def run_preparation(output_dir: Path, *, protocol: str = "strict-v1",
                    progress: Callable[[str], None] = print) -> dict[str, Any]:
    started = time.monotonic()
    def report(message: str) -> None:
        progress(f"[{time.monotonic() - started:8.1f}s] {message}")

    report("verifying frozen prior inventory")
    prior_verification, prior_pairs = verify_prior_inventory()
    inventory = json.loads(PRIOR_INVENTORY.read_text(encoding="utf-8"))
    report(f"verified 23 inputs and {len(prior_pairs)} prior parents")
    records, invalid, asset_counts = load_joint_records(inventory)
    report(f"loaded joint graph records: {asset_counts['valid_records']}, invalid={len(invalid)}")
    from transformers import AutoTokenizer, __version__ as transformers_version
    canonical = AutoTokenizer.from_pretrained(T5_DIR, use_fast=True, local_files_only=True)
    gtr = AutoTokenizer.from_pretrained(GTR_ENCODER_DIR, use_fast=True, local_files_only=True)
    minilm = AutoTokenizer.from_pretrained(MINILM_ENCODER_DIR, use_fast=True, local_files_only=True)
    parity = verify_tokenizer_parity(canonical, gtr)
    report("verified canonical T5/GTR vocabulary and special-ID parity")
    cohort, ledger, summary = prepare(records, prior_pairs, canonical, gtr, minilm,
                                      protocol=protocol, progress=report)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "cohort.json", cohort)
    with (output_dir / "source_ledger.jsonl").open("w", encoding="utf-8") as handle:
        for row in invalid + ledger:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False) + "\n")
    write_json(output_dir / "prior_inventory_verification.json", prior_verification)
    write_json(output_dir / "asset_manifest.json", {
        "prior_inventory_sha256": PRIOR_INVENTORY_SHA,
        "resolver_assets": inventory["parent_resolver_assets"],
        "tokenizers": {
            "canonical_t5": {"path": str(T5_DIR), "class": type(canonical).__name__,
                             "is_fast": canonical.is_fast},
            "gtr": {"path": str(GTR_ENCODER_DIR), "class": type(gtr).__name__,
                    "is_fast": gtr.is_fast},
            "minilm": {"path": str(MINILM_ENCODER_DIR), "class": type(minilm).__name__,
                       "is_fast": minilm.is_fast},
        },
        "transformers_version": transformers_version, "t5_gtr_parity": parity,
        "asset_counts": asset_counts, "protocol_id": protocol,
    })
    write_json(output_dir / "summary.json", summary)
    report(f"complete: status={summary['status']}, eligible={summary['eligible_components']}")
    return cohort
