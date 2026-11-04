"""Pinned constants and artifact helpers for the cross-encoder c0 experiment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "cross-encoder-overlap-v1"
SEED = 20261103
SOURCE_LENGTH = 151
CONTENT_LENGTH = 31
MAIN_N = 200
CALIBRATION_N = 10
SENSITIVITY_N = 60
PRIOR_INVENTORY = ROOT / ".omx/plans/prior-inventory-minilm-gtr-c0-overlap-20261103.json"
PRIOR_INVENTORY_SHA = "fae707324de8729ceb64d88f4b45a907f7604e3e438dd7c1e0ae89df8edae959"
HF_CACHE = (Path.home() / ".cache/huggingface/hub")
T5_DIR = HF_CACHE / "models--t5-base/snapshots/a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1"
GTR_ENCODER_DIR = HF_CACHE / "models--sentence-transformers--gtr-t5-base/snapshots/9801579ce813fb37541e6098dffd17959fffcd6e"
GTR_INVERTER_DIR = HF_CACHE / "models--jxm--gtr__nq__32/snapshots/50ec60382fe46fde9eb4fba60b1b4c6ff2c0c9e7"
MINILM_ENCODER_DIR = ROOT / ".cache/icisc_other_encoder_probe_20261103/encoder"
MINILM_INVERTER_DIR = ROOT / ".cache/icisc_other_encoder_probe_20261103/inverter"
LAYOUTS = {
    "G15": [(start, 31) for start in range(0, 121, 15)],
    "G20": [(start, 31) for start in range(0, 121, 20)],
    "NO": [(0, 31), (31, 31), (62, 31), (93, 31), (124, 27)],
}
PROFILES = {
    "gtr32": {"model": "gtr", "max_length": 32},
    "minilm32": {"model": "minilm", "max_length": 32},
    "minilm128": {"model": "minilm", "max_length": 128},
}


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_sha(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def selected_documents(cohort: dict[str, Any], split: str) -> list[dict[str, Any]]:
    if split not in {"main", "calibration", "sensitivity"}:
        raise ValueError(f"unknown split: {split}")
    return [doc for doc in cohort["documents"]
            if (doc["split"] == split if split != "sensitivity"
                else doc["split"] == "main" and doc["sensitivity"])]


def unique_layout_windows() -> list[tuple[int, int]]:
    return sorted({window for layout in LAYOUTS.values() for window in layout})


def window_input_digest(document: dict[str, Any], window: dict[str, Any],
                        model_name: str, asset_hash: str, *,
                        gtr_input_positions: int, protocol_hash: str) -> str:
    """One shared input identity for generation, resume, and independent audit."""
    prefix = "gtr" if model_name == "gtr" else "minilm"
    return digest({
        "schema": SCHEMA, "dataset": document["dataset"],
        "parent_id": document["parent_id"], "component_id": document["component_id"],
        "window_key": window["window_key"], "text_sha256": window["text_sha256"],
        "actual_input_ids": window[f"{prefix}_input_ids"],
        "actual_attention_mask": window[f"{prefix}_attention_mask"],
        "model": model_name,
        "gtr_input_positions": gtr_input_positions if model_name == "gtr" else None,
        "cohort_protocol_sha256": protocol_hash, "asset_hash": asset_hash,
    })


class CanonicalTokenizer:
    """Pure Rust-tokenizers T5 codec shared by generation-cache audit and replay."""

    def __init__(self, backend: Any) -> None:
        self._backend = backend

    @classmethod
    def from_directory(cls, directory: str | Path = T5_DIR) -> "CanonicalTokenizer":
        from tokenizers import Tokenizer

        return cls(Tokenizer.from_file(str(Path(directory) / "tokenizer.json")))

    def encode(self, text: str) -> tuple[int, ...]:
        if not isinstance(text, str):
            raise TypeError("canonical text must be a string")
        return tuple(int(value) for value in self._backend.encode(
            text, add_special_tokens=False).ids)

    def decode(self, ids: Any) -> str:
        values = list(ids)
        if any(not isinstance(value, int) or isinstance(value, bool) for value in values):
            raise TypeError("canonical IDs must be non-boolean integers")
        return self._backend.decode(values, skip_special_tokens=True)


# Stable cross-lane name used by generation and model-free evaluation.
CanonicalCodec = CanonicalTokenizer


def generation_identity_digest(input_sha256: str, profile: str,
                               raw_generated_ids: list[int]) -> str:
    """Identity of one deterministic c0/beam8 decoder output."""
    if profile not in PROFILES:
        raise ValueError(f"unknown profile: {profile}")
    if any(not isinstance(value, int) or isinstance(value, bool)
           for value in raw_generated_ids):
        raise TypeError("raw generated IDs must be non-boolean integers")
    return digest({
        "input_sha256": input_sha256,
        "profile": profile,
        "kwargs": {
            "min_length": 1,
            "max_length": int(PROFILES[profile]["max_length"]),
            "num_beams": 8,
            "do_sample": False,
        },
        "raw_generated_ids": raw_generated_ids,
    })


SCIENTIFIC_CANDIDATE_FIELDS = (
    "schema", "dataset", "parent_id", "component_id", "window_key",
    "profile", "input_sha256", "generation_id", "status",
    "correction_steps", "num_beams", "max_length", "raw_generated_ids",
    "generated_text", "content_ids", "raw_generation_length",
    "terminated_at_cap", "local_score", "score_status",
)


def candidate_scientific_digest(record: Mapping[str, Any]) -> str:
    """Seal every field that can change generation or FC-F scientific output.

    Operational telemetry, retry messages, and wall times are deliberately
    outside this digest; their mutation cannot alter candidate assembly.
    """

    missing = [name for name in SCIENTIFIC_CANDIDATE_FIELDS if name not in record]
    if missing:
        raise ValueError(f"candidate scientific record is missing fields: {missing}")
    return digest({
        "seal_schema": "crossenc-candidate-scientific-v1",
        "record": {name: record[name] for name in SCIENTIFIC_CANDIDATE_FIELDS},
    })
