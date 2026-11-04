# Fidelity-Guided Multi-View Text Reconstruction

<!-- CAMERA_READY_RELEASE -->
## Camera-ready materials (4 November 2026)

The accepted paper's current version is **v20**. [Camera-ready PDF](paper/ICISC_2026_paper_52_camera_ready_v20.pdf) · [LaTeX source ZIP](paper/ICISC_2026_paper_52_camera_ready_v20_source.zip)

The camera-ready release includes [cached-token CPU replay archives](replay/releases/README.md), [latest controls and training-input exclusion analyses](results/icisc2026_camera_ready/README.md), and the earlier [frozen 400-passage primary results](results/icisc2026_revision_v10/). The full follow-up archive contains cached reference/reconstructed token IDs, fidelity scores, passage identifiers, configuration, executable evaluation code, and sealed expected results. Model weights and embedding arrays are not bundled.

The paragraphs below document the earlier v10 snapshot. Their statements that cached token payloads are withheld describe that earlier snapshot; the camera-ready archives above now supply the released follow-up and control payloads. The original 60-passage full-sequence bundle remains separately retained; selected original-study code and aggregate results are public. Cached replay does not rerun inversion, establish historical training disjointness, or validate another encoder--inverter pair.

## from Exposed Overlapping RAG Embeddings

[한국어](README.md) · [v10 paper](paper/ICISC_2026_revised_v10.pdf) · [Experiments](docs/EXPERIMENTS.md) · [Reproducibility](docs/REPRODUCIBILITY.md) · [Implementation](docs/IMPLEMENTATION.md)

**Paper status:** Accepted to ICISC 2026. This repository provides the revised v10 manuscript and reproducibility materials.

This work studies how to select and assemble independently inverted views of overlapping RAG chunks. It reuses Vec2Text's whole-view cosine fidelity and requires neither a new inverter nor a learned confidence model.

## Confirmatory replication

A separately frozen replication evaluates 200 Natural Questions and 200 MS MARCO source spans, each containing 151 protected reference positions. It uses matched GTR-T5-base and the public GTR/NQ Vec2Text inverter/corrector at correction 50 and beam width 8. All 6,800 unique candidates and 3,600 method-document outputs completed with no generation failures.

| Corpus / geometry | FC–F | FC–R | Center | FC–L | NO |
| --- | ---: | ---: | ---: | ---: | ---: |
| NQ / G15 | **98.19%** | 96.26% | 95.73% | 96.02% | 96.71% |
| NQ / G20 | **96.98%** | 96.23% | 95.99% | 96.20% | 96.71% |
| MS MARCO / G15 | **86.69%** | 81.76% | 79.22% | 79.01% | 82.23% |
| MS MARCO / G20 | **84.21%** | 81.91% | 80.72% | 80.41% | 82.23% |

FC–F exceeds actual fixed-right and center-splice outputs in all four corpus/geometry cells. Eleven of the twelve prospectively fixed paired contrasts have positive family-adjusted intervals. The exception is NQ/G20 versus no-overlap: +0.2748 percentage points with adjusted interval [−0.7384,+1.3411].

The overlap policies use 9, 7, and 5 vectors for G15, G20, and no-overlap. The policy comparisons therefore do not identify an equal-budget causal effect of overlap.

## Historical mechanism study

The original 60-span NQ study remains a separate historical analysis. With the same eight saved views and fixed-coordinate rules, FC–F recovers 8,045/8,160 positions (98.59%) versus 7,823/8,160 (95.87%) for FC–L, while total edits fall from 415 to 137. This ownership comparison was post hoc on the historical cohort and is not pooled with the new replication.

## Public results and replay

- [Revision-v10 results](results/icisc2026_revision_v10/) provide public aggregate, paired-contrast, runtime, and post-hoc G30 records.
- [New-400 replay](replay/new400/README.md) provides a public evaluator, frozen configuration, and expected aggregates, plus an explicit path for supplying a separately held local full-sequence bundle.
- `python3 tools/verify_summary.py` checks arithmetic and file consistency for the historical 60-span public summary.

The repository does not redistribute benchmark reference/candidate token payloads, so a fresh clone alone cannot run the full sequence replay. An isolated replay with the local full bundle passed, but it does not rerun inversion or establish checkpoint-training disjointness. Model weights and external corpora are not redistributed here.

## Boundaries

- Results remain limited to one matched GTR/Vec2Text encoder–inverter pair.
- Historical checkpoint training membership is unknown.
- Performance over all 159 historically filter-excluded documents, including 92 overflow cases, is not measured.
- We do not establish commercial-system feasibility, weaker unknown-encoder attacks, or a matched numeric implementation of another inversion paper.
- The post-hoc equal-vector-count G30 diagnostic does not equalize information content or decoder work.

See [experiment details](docs/EXPERIMENTS.md), [reproducibility boundaries](docs/REPRODUCIBILITY.md), and [materials and attribution](NOTICE.md).
