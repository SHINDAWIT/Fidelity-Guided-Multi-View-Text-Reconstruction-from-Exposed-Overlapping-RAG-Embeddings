# Camera-ready result records

[Current manuscript v22](../paper/ICISC_2026_paper_52_camera_ready_v22.pdf) · [Supplementary Appendices A–D](../paper/ICISC_2026_paper_52_supplementary_appendices_v22.pdf) · [Replay archives](../replay/releases/README.md) · [Reproduction guide](../docs/REPRODUCIBILITY.md)

## Frozen 400-passage follow-up

[icisc2026_revision_v10/](icisc2026_revision_v10/) contains the frozen 400-passage (200 BEIR/NQ and 200 BEIR/MS MARCO) results: 18 corpus/geometry/method aggregate cells, twelve primary contrasts, four both-imperfect cells, runtime summaries, and a post-hoc G30 diagnostic. The directory name is historical; these same frozen primary results are used in v21 and v22.

The study completed 6,800 unique candidates and 3,600 FC/NO method–passage outputs with no generation failures. Full sequence replay uses the public cached-token ZIP in `replay/releases/`; it does not rerun inversion.

## Additional controls and public-input exclusions

[icisc2026_camera_ready/](icisc2026_camera_ready/README.md) contains the same400 progressive/score-reassignment controls and separate known-public-input exclusion sensitivities. Train-only excludes eight NQ parents (192 NQ + 200 MS MARCO = 392); train+dev excludes twelve (188 + 200 = 388). The primary analysis retains 400. Exact public-input matches do not establish the historical checkpoint's complete training membership.

## Original NQ60

[summary.json](summary.json) and [summary.csv](summary.csv) retain the original FC–L/FC–F/CP–L/CP–F aggregate counts over 60 × 136 = 8,160 reference positions. `python3 tools/verify_summary.py` checks arithmetic, CSV consistency, the retained submitted-paper checksum, and source snapshot hashes. The separately released original60 archive supports cached replay of nine stored policies/controls; it does not rerun inversion.

The original60 and follow-up400 cohorts are distinct and are never pooled to increase independent sample size. Different diagnostic mappings and statistics must be interpreted using their stated definitions.

## Original-study appendix records

[original_supporting_records/](original_supporting_records/README.md) publishes the retained pre-freeze perfect-input result (Table 14), traceback extrema (Table 9), and mapping outer bounds (Table 16). These are numerical/provenance records; generic replay success is not a claim that all table-specific generators were executed.
