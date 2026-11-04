"""Source-only Natural Questions cohort preparation for reviewer experiments."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata
from typing import Any, Callable, Iterable, Mapping, Sequence

from .chunking import StableTokenChain, find_roundtrip_stable_chains
from .stage3_longdoc_feasibility import _chain_document_payload


DATASET_NAME = "BeIR/nq"
DATASET_CONFIG = "corpus"
DATASET_SPLIT = "corpus"
DATASET_REVISION = "b7253e6c379163d024ddb1d6948152a91a2e3b46"
TOKENIZER_NAME = "sentence-transformers/gtr-t5-base"
TOKENIZER_REVISION = "9801579ce813fb37541e6098dffd17959fffcd6e"
FRAME_START = 1000
FRAME_STOP = 5000
APPROVED_N = 200
STEP_SUBSET_N = 60
CONTENT_TOKENS = 31
OVERLAP_TOKENS = 16
STRIDE = 15
VIEWS = 8
SOURCE_TOKENS = 136
MODEL_POSITIONS = 32
NEAR_DUPLICATE_THRESHOLD = 0.90
RANK_DOMAIN = "icisc-review-20261030"


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\s+", " ", normalized).strip()


def word_fivegrams(normalized_text: str) -> frozenset[tuple[str, ...]]:
    words = normalized_text.split()
    return frozenset(
        tuple(words[index : index + 5]) for index in range(len(words) - 4)
    )


def jaccard(left: frozenset[Any], right: frozenset[Any]) -> float | None:
    if not left or not right:
        return None
    return len(left & right) / len(left | right)


def cohort_rank(record_id: str) -> str:
    payload = [RANK_DOMAIN, DATASET_REVISION, record_id]
    return sha256_bytes(canonical_json_bytes(payload))


def canonical_record_id(row: Mapping[str, Any], row_index: int) -> str:
    value = row.get("_id", row.get("id"))
    if value is None:
        return f"row:{row_index}"
    text = str(value)
    if not text:
        raise ValueError("record ID must not be empty")
    return text


def extract_text_title(row: Mapping[str, Any]) -> tuple[str, str | None]:
    text = row.get("text")
    if not isinstance(text, str):
        return "", None
    title_value = row.get("title")
    return text, str(title_value) if title_value is not None else None


@dataclass(frozen=True)
class SourceRecord:
    row_index: int
    record_id: str
    text: str
    title: str | None
    raw_record_sha256: str
    source_sha256: str
    normalized_text: str
    normalized_text_sha256: str
    normalized_title: str | None
    shingles: frozenset[tuple[str, ...]]
    rank_sha256: str


class DisjointSet:
    def __init__(self, values: Iterable[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        a, b = self.find(left), self.find(right)
        if a == b:
            return
        smaller, larger = sorted((a, b))
        self.parent[larger] = smaller


def source_records(rows: Sequence[Mapping[str, Any]]) -> tuple[list[SourceRecord], list[dict[str, Any]]]:
    records: list[SourceRecord] = []
    invalid: list[dict[str, Any]] = []
    seen_ids: dict[str, str] = {}
    for row_index, row in enumerate(rows):
        raw_hash = sha256_bytes(canonical_json_bytes(row))
        try:
            record_id = canonical_record_id(row, row_index)
            text, title = extract_text_title(row)
            if not text:
                raise ValueError("row has no nonempty text")
            source_hash = sha256_bytes(text.encode("utf-8"))
            incumbent = seen_ids.get(record_id)
            if incumbent is not None and incumbent != source_hash:
                raise ValueError("record ID occurs with conflicting text")
            if incumbent is not None:
                raise ValueError("record ID is repeated")
            seen_ids[record_id] = source_hash
            normalized = normalize_text(text)
            normalized_title = normalize_text(title) if title else None
            records.append(
                SourceRecord(
                    row_index=row_index,
                    record_id=record_id,
                    text=text,
                    title=title,
                    raw_record_sha256=raw_hash,
                    source_sha256=source_hash,
                    normalized_text=normalized,
                    normalized_text_sha256=sha256_bytes(normalized.encode("utf-8")),
                    normalized_title=normalized_title,
                    shingles=word_fivegrams(normalized),
                    rank_sha256=cohort_rank(record_id),
                )
            )
        except Exception as error:
            invalid.append(
                {
                    "row_index": row_index,
                    "record_id": str(row.get("_id", row.get("id", f"row:{row_index}"))),
                    "raw_record_sha256": raw_hash,
                    "status": "FAIL_INVALID_SOURCE_ROW",
                    "reason": f"{type(error).__name__}: {error}",
                }
            )
    return records, invalid


def duplicate_components(
    records: Sequence[SourceRecord],
) -> tuple[dict[str, str], dict[str, Any]]:
    keys = [f"{record.row_index}:{record.record_id}" for record in records]
    by_key = dict(zip(keys, records, strict=True))
    dsu = DisjointSet(keys)
    exact: dict[str, str] = {}
    titles: dict[str, str] = {}
    exact_edges = 0
    title_edges = 0
    for key, record in by_key.items():
        incumbent = exact.get(record.normalized_text)
        if incumbent is None:
            exact[record.normalized_text] = key
        else:
            dsu.union(incumbent, key)
            exact_edges += 1
        if record.normalized_title:
            title_incumbent = titles.get(record.normalized_title)
            if title_incumbent is None:
                titles[record.normalized_title] = key
            else:
                dsu.union(title_incumbent, key)
                title_edges += 1

    normalized_representatives: dict[str, str] = {}
    for key, record in by_key.items():
        normalized_representatives.setdefault(record.normalized_text, key)
    near_keys = list(normalized_representatives.values())
    frequencies: Counter[tuple[str, ...]] = Counter(
        shingle for key in near_keys for shingle in by_key[key].shingles
    )
    ordered_shingles = {
        key: sorted(
            by_key[key].shingles,
            key=lambda shingle: (frequencies[shingle], shingle),
        )
        for key in near_keys
    }
    prefix_index: dict[tuple[str, ...], list[str]] = defaultdict(list)
    candidate_pairs: set[tuple[str, str]] = set()
    for key in sorted(near_keys):
        shingles = ordered_shingles[key]
        if not shingles:
            continue
        prefix_length = (
            len(shingles)
            - math.ceil(NEAR_DUPLICATE_THRESHOLD * len(shingles))
            + 1
        )
        prefix = shingles[:prefix_length]
        for shingle in prefix:
            for other in prefix_index[shingle]:
                left, right = sorted((other, key))
                candidate_pairs.add((left, right))
            prefix_index[shingle].append(key)
    near_edges = 0
    for left, right in sorted(candidate_pairs):
        left_set = by_key[left].shingles
        right_set = by_key[right].shingles
        shorter, longer = sorted((len(left_set), len(right_set)))
        if not longer or shorter / longer < NEAR_DUPLICATE_THRESHOLD:
            continue
        score = jaccard(left_set, right_set)
        if score is not None and score >= NEAR_DUPLICATE_THRESHOLD:
            dsu.union(left, right)
            near_edges += 1

    groups: dict[str, list[str]] = defaultdict(list)
    for key in keys:
        groups[dsu.find(key)].append(key)
    components: dict[str, str] = {}
    histogram: Counter[int] = Counter()
    for members in groups.values():
        representative = min(
            members,
            key=lambda key: (by_key[key].rank_sha256, by_key[key].row_index, key),
        )
        component_id = sha256_bytes(canonical_json_bytes(sorted(members)))
        histogram[len(members)] += 1
        for member in members:
            components[member] = component_id
    return components, {
        "records": len(records),
        "components": len(groups),
        "exact_text_edges": exact_edges,
        "exact_title_edges": title_edges,
        "near_duplicate_edges_at_jaccard_0_90": near_edges,
        "component_size_histogram": {
            str(size): count for size, count in sorted(histogram.items())
        },
    }


def load_prior_ids(paths: Sequence[Path]) -> tuple[set[str], list[dict[str, Any]]]:
    prior_ids: set[str] = set()
    inventory: list[dict[str, Any]] = []
    for path in paths:
        value = json.loads(path.read_text(encoding="utf-8"))
        manifest = [str(item) for item in value.get("manifest", [])]
        prior_ids.update(manifest)
        inventory.append(
            {"path": str(path.resolve()), "sha256": sha256_file(path), "ids": len(manifest)}
        )
    return prior_ids, inventory


def _ledger_base(record: SourceRecord, component_id: str) -> dict[str, Any]:
    return {
        "row_index": record.row_index,
        "record_id": record.record_id,
        "raw_record_sha256": record.raw_record_sha256,
        "source_sha256": record.source_sha256,
        "normalized_text_sha256": record.normalized_text_sha256,
        "normalized_title": record.normalized_title,
        "duplicate_component_id": component_id,
        "rank_sha256": record.rank_sha256,
        "selected_start": None,
        "content_token_count": None,
    }


def prepare_cohort(
    rows: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    prior_ids: set[str],
    approved_n: int = APPROVED_N,
    frame_stop: int = FRAME_STOP,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    if frame_stop <= FRAME_START:
        raise ValueError("frame_stop must be greater than the fixed frame start")
    if len(rows) < frame_stop:
        raise ValueError(f"raw source must contain at least {frame_stop} rows")
    if approved_n < 1:
        raise ValueError("approved_n must be positive")
    records, invalid = source_records(rows[:frame_stop])
    components, duplicate_summary = duplicate_components(records)
    by_component: dict[str, list[SourceRecord]] = defaultdict(list)
    for record in records:
        key = f"{record.row_index}:{record.record_id}"
        by_component[components[key]].append(record)
    excluded_components = {
        component_id
        for component_id, members in by_component.items()
        if any(member.row_index < FRAME_START or member.record_id in prior_ids for member in members)
    }
    ledger: list[dict[str, Any]] = [
        row for row in invalid if FRAME_START <= int(row["row_index"]) < frame_stop
    ]
    stable_members: dict[
        str, list[tuple[SourceRecord, StableTokenChain, int]]
    ] = defaultdict(list)
    frame_records = [
        record for record in records if FRAME_START <= record.row_index < frame_stop
    ]
    for processed, record in enumerate(frame_records, start=1):
        if progress_callback is not None and (
            processed % 1000 == 0 or processed == len(frame_records)
        ):
            progress_callback(processed, len(frame_records))
        if not FRAME_START <= record.row_index < frame_stop:
            continue
        key = f"{record.row_index}:{record.record_id}"
        component_id = components[key]
        row = _ledger_base(record, component_id)
        if record.record_id in prior_ids:
            row.update(status="FAIL_PRIOR_ID", reason="record ID appears in prior cohorts")
            ledger.append(row)
            continue
        if component_id in excluded_components:
            row.update(
                status="FAIL_COMPONENT_TOUCHES_PRIOR_FRAME",
                reason="duplicate component contains a row before frame start or prior cohort ID",
            )
            ledger.append(row)
            continue
        search = find_roundtrip_stable_chains(
            record.text,
            tokenizer,
            passage_id=record.record_id,
            source_row_index=record.row_index,
            ks=(VIEWS,),
            content_tokens=CONTENT_TOKENS,
            overlap_tokens=OVERLAP_TOKENS,
            model_positions=MODEL_POSITIONS,
        )[VIEWS]
        row["content_token_count"] = search.content_token_count
        if search.chain is None:
            row.update(status="FAIL_INELIGIBLE_STABLE_CHAIN", reason=search.rejection_reason)
            ledger.append(row)
            continue
        row.update(
            status="STABLE_COMPONENT_MEMBER",
            reason=None,
            selected_start=search.chain.selected_start,
            stable_start_count=search.stable_starts,
        )
        ledger.append(row)
        stable_members[component_id].append(
            (record, search.chain, search.content_token_count)
        )
    eligible = [
        min(
            members,
            key=lambda item: (
                item[0].rank_sha256,
                item[0].row_index,
                item[0].record_id,
            ),
        )
        for members in stable_members.values()
        if members
    ]

    eligible.sort(key=lambda item: (item[0].rank_sha256, item[0].row_index, item[0].record_id))
    status = "READY_FOR_MODEL_OUTPUT" if len(eligible) >= approved_n else "STOP_INSUFFICIENT_ELIGIBLE_POOL"
    selected = eligible[:approved_n] if status == "READY_FOR_MODEL_OUTPUT" else []
    documents = [
        _chain_document_payload(
            chain,
            ks=(VIEWS,),
            content_token_count=content_count,
            content_tokens=CONTENT_TOKENS,
            stride=STRIDE,
        )
        for _, chain, content_count in selected
    ]
    representative_ids = {record.record_id for record, _, _ in eligible}
    selected_ids = {record.record_id for record, _, _ in selected}
    for row in ledger:
        if row.get("status") == "STABLE_COMPONENT_MEMBER":
            row["selected"] = row["record_id"] in selected_ids
            if row["selected"]:
                row["status"] = "SELECTED"
            elif row["record_id"] in representative_ids:
                row["status"] = "ELIGIBLE_COMPONENT_REPRESENTATIVE_RESERVE"
            else:
                row["status"] = "STABLE_COMPONENT_NONREPRESENTATIVE"
    ledger.sort(key=lambda row: int(row["row_index"]))
    eligible_documents = [
        {
            "record_id": record.record_id,
            "row_index": record.row_index,
            "source_sha256": record.source_sha256,
            "rank_sha256": record.rank_sha256,
            "selected_start": chain.selected_start,
            "content_token_count": content_count,
        }
        for record, chain, content_count in eligible
    ]
    return {
        "status": status,
        "approved_n": approved_n,
        "eligible_n": len(eligible),
        "selected_n": len(documents),
        "prior_id_count": len(prior_ids),
        "duplicate_summary": duplicate_summary,
        "excluded_component_count": len(excluded_components),
        "components_with_stable_member": len(stable_members),
        "ledger": ledger,
        "eligible_documents": eligible_documents,
        "documents": documents,
        "manifest": [document["passage_id"] for document in documents],
        "step_sensitivity_subset": [
            document["passage_id"] for document in documents[:STEP_SUBSET_N]
        ],
    }


def load_pinned_rows(*, limit: int = FRAME_STOP) -> list[dict[str, Any]]:
    """Load exact raw dataset rows, preserving source row indices including empty rows."""
    from datasets import load_dataset

    rows = load_dataset(
        DATASET_NAME,
        name=DATASET_CONFIG,
        split=DATASET_SPLIT,
        revision=DATASET_REVISION,
        streaming=True,
    )
    output: list[dict[str, Any]] = []
    for row_index, row in enumerate(rows):
        if row_index == limit:
            break
        output.append(dict(row))
    if len(output) != limit:
        raise RuntimeError(f"pinned dataset yielded {len(output)} rows, expected {limit}")
    return output
