# Fidelity-Guided Multi-View Text Reconstruction from Exposed Overlapping RAG Embeddings

[한국어](README.md) · [Camera-ready paper v22 (20-page LNCS)](paper/ICISC_2026_paper_52_camera_ready_v22.pdf) · [Supplementary Appendices A–D (Tables 9–26)](paper/ICISC_2026_paper_52_supplementary_appendices_v22.pdf) · [LaTeX source v22](paper/ICISC_2026_paper_52_camera_ready_v22_source.zip) · [Reproduction guide](docs/REPRODUCIBILITY.md)

Code, results, and cached-token replay materials for accepted ICISC 2026 paper 52. The method uses each original reconstruction's embedding cosine similarity to choose shared content across independently inverted overlapping chunks. It trains neither a new inverter nor a confidence model.

## Studies and findings

The original NQ60 study and the separately frozen 400-passage follow-up (200 BEIR/NQ and 200 BEIR/MS MARCO) are distinct cohorts and are not pooled.

- Original NQ60: FC–F improves source-token recovery over FC–L from 95.87% to 98.59%, adding 222 recovered positions and reducing edits from 415 to 137. Its ownership and mechanistic diagnostics remain exploratory.
- Follow-up: all eight same-candidate ownership contrasts against fixed-right and Center support positive differences. Eleven of the twelve primary contrasts, including NO, have positive adjusted intervals; NQ/G20 versus NO is inconclusive.
- Token recovery gains do not imply more exact passages. Progressive assembly offers a recovery–edit tradeoff rather than uniform superiority.

| Corpus / stride | FC–F | FC–R | Center | NO |
| --- | ---: | ---: | ---: | ---: |
| NQ / 15 | 98.19% | 96.26% | 95.73% | 96.71% |
| NQ / 20 | 96.98% | 96.23% | 95.99% | 96.71% |
| MS MARCO / 15 | 86.69% | 81.76% | 79.22% | 82.23% |
| MS MARCO / 20 | 84.21% | 81.91% | 80.72% | 82.23% |

Values are source-token recovery. Windows have length 31 and follow-up spans length 151. G15/G20/NO use 9/7/5 vectors; NO contrasts do not isolate overlap under equal computation or information.

## Public materials

- [Replay archives](replay/releases/README.md): original60, full400, additional-experiment replay, and same400 controls, including reference/reconstructed token IDs, fidelity scores, passage identifiers, configurations, code, and expected results.
- [Frozen primary results](results/icisc2026_revision_v10/): 12 primary contrasts, aggregates, runtime, and G30 summaries. The directory name records the earlier publication stage; the current Springer LNCS proceedings manuscript is the 20-page self-contained **v22** paired with standalone [Supplementary Appendices A–D](paper/ICISC_2026_paper_52_supplementary_appendices_v22.pdf) (the earlier 38-page combined [v21](paper/ICISC_2026_paper_52_camera_ready_v21.pdf) is retained for provenance).
- [Current controls and training-input exclusions](results/icisc2026_camera_ready/README.md): matched progressive/score-reassignment controls and separate 392/388-passage sensitivities.
- [Current release status and hashes](replay/releases/release_status.json), [experiment descriptions](docs/EXPERIMENTS.md), and [attribution and scope](NOTICE.md).

Frozen `local_rc` filenames and embedded historical `uploaded: false` fields describe prepublication validation. Current availability is recorded by the release status above.

## Check and replay

From the repository root, these standard-library commands validate public files and numerical consistency:

```bash
python3 tools/verify_summary.py
python3 tools/verify_revision_results.py
python3 tools/verify_camera_ready_release.py
```

Cached replay was tested with Python 3.11, NumPy 1.26.4, and PyYAML 6.0.3:

```bash
python -m pip install -r replay/new400/requirements.txt
python replay/new400/replay.py --bundle replay/releases/ICISC_2026_replay_delivery_full_local_rc.zip
```

Add `--quick` to omit bootstrap/hard-case statistics. Instructions for the other archives are in the [reproduction guide](docs/REPRODUCIBILITY.md) and [archive guide](replay/releases/README.md). Cached replay needs no GPU, model download, embedding API, or fresh inversion.

## Table and figure evidence

The [26-table / three-figure evidence map](docs/MANUSCRIPT_EVIDENCE_MAP.md) maps `v22` main-paper items (Tables 1–8, Figures 1–3) and standalone supplementary appendix items (Tables 9–26), distinguishing executable cached replay, numerical records, and manual protocol descriptions. [Original-study supporting records](results/original_supporting_records/README.md) provide retained numerical provenance for Tables 9, 14, and 16.

## Training-input audit and limits

Primary results retain the frozen 400 passages. Separate sensitivities exclude observed exact public-input matches at the parent-passage level, consistently across all methods/geometries: 392 passages for train-only exclusions and 388 for the train+dev union. The audit examined four of seven current public NQ-DPR train shards and both dev shards; it does not establish disjointness from the checkpoint's historical training set.

Evidence is limited to one matched English GTR–Vec2Text pipeline, short windows, and the stated known-order/geometry/encoder/inverter access. Cross-model generality, performance on all filter rejects, and an equal-resource causal overlap benefit remain unestablished. Replaying cached outputs is distinct from rerunning inversion or obtaining an independent new-data replication.

[Post-submission audit](docs/POST_SUBMISSION_AUDIT.md) · [Experiment inventory](docs/EXPERIMENT_INVENTORY.md)
