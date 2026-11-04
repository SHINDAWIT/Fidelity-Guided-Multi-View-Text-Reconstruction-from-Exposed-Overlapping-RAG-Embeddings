# Camera-ready analysis records

These records supplement the separately frozen NQ200/MS MARCO200 primary experiment in `../icisc2026_revision_v10/`.

- `new400_cpu_controls*`: matched progressive and score-reassignment controls for the same 400 passages, including the separate six-contrast family.
- `training_overlap_current400*`: known-public-input sensitivity analyses using 392 (train-only exclusions) and 388 (train+dev union exclusions) passages, with a separate 24-contrast family. The original primary cohort remains 400.
- `training_overlap_historical*`: original-study exclusion sensitivities and registry.
- `training_data_direct_match_verification.json`: bounded public-input matching audit. Four of seven current train shards and both dev shards were inspected; historical checkpoint training disjointness is not established.

Nonportable report-only host paths are replaced with `retained-local-artifact:<filename>`. Numerical cells, source IDs, and confidence intervals are unchanged. The original retained reports remain local provenance. Cached candidates and portable replay programs are in `../../replay/releases/`.

## Numerical exclusion replay and transformations

Run `python tools/replay_training_exclusions.py` from the repository root in the pinned NumPy environment. It filters the stored full400 per-document metrics using the fixed 8/12-parent masks, verifies 36 aggregate cells, and recomputes all 24 interval cells. It does not perform a new training-data membership scan, assembly, embedding, or inversion. `provenance_transformations.json` records retained/public file hashes and path/line-ending/JSON-format transformations.
