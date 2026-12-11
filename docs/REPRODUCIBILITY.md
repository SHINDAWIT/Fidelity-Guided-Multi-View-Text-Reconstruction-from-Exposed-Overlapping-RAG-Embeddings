# Reproducing the camera-ready materials

[한국어 overview](../README.md) · [English overview](../README.en.md) · [Archives](../replay/releases/README.md) · [Current status](../replay/releases/release_status.json)

## 1. Verify publication integrity and numerical records

Run from the repository root with Python 3:

```bash
python3 tools/verify_summary.py
python3 tools/verify_revision_results.py
python3 tools/verify_camera_ready_release.py
```

The first command checks the original NQ60 aggregate arithmetic and source snapshot. The second checks the frozen 400-passage aggregate/contrast records and every file listed in the publication manifest. The third checks manifest coverage, current release hashes, archive safety/integrity, and relative Markdown links. These are integrity/numerical checks, not execution of assembly or inversion.

## 2. Run cached sequence replay

Tested environment: Python 3.11, NumPy 1.26.4, PyYAML 6.0.3. These dependencies are separate from the GPU inference stack.

```bash
python -m pip install -r replay/new400/requirements.txt
python replay/new400/replay.py --bundle replay/releases/ICISC_2026_replay_delivery_full_local_rc.zip
```

This command reads the published full400 archive as input data, uses the frozen evaluator, reconstructs 3,600 FC/NO method–passage outputs from 6,800 cached candidates, and checks the twelve primary contrasts and four hard-case cells with 100,000 draws. `--quick` checks coverage and aggregate/output results while omitting bootstrap and hard-case statistics.

The other released archives have separate entry points:

| Archive | Replay scope | Entry point after extraction |
| --- | --- | --- |
| `ICISC_2026_original60_cached_replay.zip` | 60 passages, nine methods, 540 method–passage rows; eleven score fields and six evaluator files | Full command in its `README.md` uses `source_snapshot/replay_cpu.py` with explicit relative input paths and 10,000 bootstrap iterations. |
| `ICISC_2026_replay_delivery_full_local_rc.zip` | Same full400 scope as the command above | `python replay_new400.py` |
| `ICISC_2026_replay_delivery_local_rc.zip` | Nine additional jobs, 2,480 method rows, 4,000 M1 controls, 80 T1 documents; also contains numerical main400 and historical validation records | `python additional_replay/replay_cpu.py additional_replay` |
| `ICISC_2026_new400_cpu_controls_local_replay.zip` | Same400 score reassignment and matched progressive controls, including a separate family of six contrasts | `python run_one_cpu.py`, then `python verify_new400_cpu_controls.py --work . --results rerun_results` |

Extract each archive into its own new directory. Each bundled README gives its exact command and expected outputs. No cached replay reruns embedding, tokenizer decoding, model correction, or GPU inversion. The original60 archive preserves scientific inputs and code; only author-workspace path fields were made portable, as documented by its internal manifest and validation record.

Frozen archive names and historical candidate-status fields are provenance. They do not mean the files remain private. The current public archive identities are in `replay/releases/release_status.json`.

## 3. Rebuild the manuscript

The [v22 proceedings source ZIP](../paper/ICISC_2026_paper_52_camera_ready_v22_source.zip) and companion [v22 supplementary appendices source ZIP](../paper/ICISC_2026_paper_52_supplementary_appendices_v22_source.zip) are separate artifacts from the replay archives. Extract either archive into a new directory and run `make all` with pdfLaTeX, BibTeX, Latin Modern, AMS, booktabs, TikZ/PGF, graphicx, tabularx, url, and hyperref installed.

- `ICISC_2026_paper_52_camera_ready_v22_source.zip` builds the self-contained **20-page Springer LNCS proceedings paper** (Sections 1–9, Figures 1–3, Tables 1–8, and references numbered by first citation). Its `splncs04-citeorder.bst` preserves the `splncs04` entry format, and the archive includes both `references.bib` and `main.bbl`. The build matches [ICISC_2026_paper_52_camera_ready_v22.pdf](../paper/ICISC_2026_paper_52_camera_ready_v22.pdf).
- `ICISC_2026_paper_52_supplementary_appendices_v22_source.zip` builds the standalone **17-page Supplementary Appendices A–D** (Tables 9–26), matching [ICISC_2026_paper_52_supplementary_appendices_v22.pdf](../paper/ICISC_2026_paper_52_supplementary_appendices_v22.pdf).
- The historical combined 38-page [v21 PDF](../paper/ICISC_2026_paper_52_camera_ready_v21.pdf) and [v21 source ZIP](../paper/ICISC_2026_paper_52_camera_ready_v21_source.zip) remain preserved unchanged for provenance.

## 4. Training-input exclusion analyses

The [current results](../results/icisc2026_camera_ready/README.md) retain the 400-passage primary analysis and separately report train-only 392-passage and train+dev 388-passage masks. Masks remove whole parents under all geometries and methods. These are post-hoc sensitivities, not a replacement primary cohort.

The released filtering/resampling command verifies 36 aggregate cells and all 24 interval cells from the stored main400 metrics:

```bash
python tools/replay_training_exclusions.py
```

This does not rescan training shards or rerun assembly. It uses the frozen masks and the same PCG64 seed and 100,000 draws. The exact-match audit covers four of seven current public NQ-DPR train shards and both dev shards. Historical checkpoint training membership, uninspected shards, preprocessing changes, near duplicates, source-article overlap, and GTR's MS MARCO membership remain unresolved. No claim of a fully training-disjoint test set follows from the audit.

## 5. Fresh generation and evidence limits

Fresh inversion is a separate experiment requiring upstream model weights, corpus access, pinned revisions, generation configuration, and GPU resources. The recorded follow-up stack includes Python 3.11.18, Torch 2.12.1+cu130, Transformers 4.34.1, Vec2Text 0.0.13, FP32, correction 50, sequence beam 8, and one target per call. Each corpus used one RTX 5090 32GB queue. Original hardware identity (one DGX Spark GB10) was author-confirmed; no controlled cross-hardware speed claim is made.

Historical runners in `src/`, `scripts/`, and `configs/` are research snapshots and may refer to retained historical inputs. Use the portable replay entry points above for the verified public scope. Neither file-integrity checks nor cached replay establish fresh inversion reproduction, independent new-data results, cross-model quality validation, performance over all tokenizer rejects, or commercial-system applicability. Dataset and model-provider terms remain applicable; this repository does not add rights to third-party materials.

## Source README clarification

The immutable v21 source ZIP's README has a duplicated phrase, “the 400-passage original 60-passage study,” in its explanatory release paragraph. Read this as “the original 60-passage study, the 400-passage follow-up, and additional controls.” It does not occur in the paper PDF or change any TeX, formula, result, or build. The original ZIP hash is preserved.

## Reference-independence conformance

```bash
python tools/check_reference_independence.py --repository .
```

This post-hoc check mutates only source/reference fields with cached candidates, fidelity, order and geometry fixed. It verifies 3,600 FC/NO and 1,200 CP predictions remain unchanged. It does not score mutated references, run a model, or create a new inferential family.
