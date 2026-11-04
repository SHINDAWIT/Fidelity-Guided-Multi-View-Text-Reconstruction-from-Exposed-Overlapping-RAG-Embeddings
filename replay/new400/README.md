# Full400 cached-token replay

The camera-ready release includes the full cached reference/candidate token payload in [the release archives](../releases/README.md). This directory supplies a frozen evaluator and a data-only ZIP/directory reader, with expected results, source-selection identifiers, offsets, and hashes.

## Requirements and command

Tested: Python 3.11, NumPy 1.26.4, PyYAML 6.0.3. From the repository root:

```bash
python -m pip install -r replay/new400/requirements.txt
python replay/new400/replay.py --bundle replay/releases/ICISC_2026_replay_delivery_full_local_rc.zip
```

Alternatively, use a directory containing `cohort_minimal.json` and `candidates_minimal.jsonl`:

```bash
python replay/new400/replay.py --data-dir /path/to/local_sequences
```

`--quick` checks all 400 documents, coverage, aggregate/output results, while omitting bootstrap contrasts and hard-case statistics. The full command recomputes twelve primary contrasts and the four hard-case cells with 100,000 draws and compares them against sealed expected values. Across the two corpora it assembles 3,600 FC/NO outputs from 6,800 unique cached candidates.

Input ZIPs are read as data; their executable code is not imported or extracted. The frozen evaluator and its import dependencies are in `code/`. `code_manifest.json` records original/published code hashes; one unused cache-default path was made portable. The evaluation and statistical routines were preserved.

## Scope and provenance

The replay requires no GPU, model download, embedding API, or new inversion. `local_bundle.json` records the frozen archive identity, and `source_selection.json` records the selected parent IDs, model/tokenizer/corpus revisions, source offsets, geometry, and token hashes. The actual token payload is in the release ZIP.

A fresh isolated replay is a check on the stored sequences and code. It does not establish a fresh inversion replication, historical training-set disjointness, or another encoder–inverter pipeline. Upstream Natural Questions, MS MARCO, BEIR, model, and dependency terms continue to apply; no additional third-party rights are granted here.
