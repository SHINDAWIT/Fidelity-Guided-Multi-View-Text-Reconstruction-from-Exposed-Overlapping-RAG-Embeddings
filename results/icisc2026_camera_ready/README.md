# Camera-ready analysis records

These records supplement the separately frozen NQ200/MS MARCO200 primary experiment in `../icisc2026_revision_v10/`.

- `new400_cpu_controls*`: matched progressive and score-reassignment controls for the same 400 passages, including the separate six-contrast family.
- `training_overlap_current400*`: known-public-input sensitivity analyses using 392 (train-only exclusions) and 388 (train+dev union exclusions) passages, with a separate 24-contrast family. The original primary cohort remains 400.
- `training_overlap_historical*`: original-study exclusion sensitivities and registry.
- `training_data_direct_match_verification.json`: bounded public-input matching audit. Four of seven current train shards and both dev shards were inspected; historical checkpoint training disjointness is not established.

Nonportable report-only host paths are replaced with `retained-local-artifact:<filename>`. Numerical cells, source IDs, and confidence intervals are unchanged. The original retained reports remain local provenance. Cached candidates and portable replay programs are in `../../replay/releases/`.
