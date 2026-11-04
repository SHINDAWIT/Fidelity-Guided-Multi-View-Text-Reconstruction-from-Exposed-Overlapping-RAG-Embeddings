# Post-submission audit — ICISC 2026 paper 52

The cached-replay, numerical-consistency, and publication-integrity checks passed. No high-severity scientific contradiction was found. This is not a claim that a single command regenerates every table and figure or that fresh GPU inversion was repeated.

The artifact baseline is commit `e361250b997e8cab2398241a7b821cc6b0b4c3ca`, camera-ready v21. The PDF/source ZIP and four frozen replay archives were left byte-identical during this audit. Repository documentation, new verification tools, and retained numerical/provenance records were added afterward.

## Verified scope

| Check | Result |
| --- | --- |
| Original60 | 60 passages, 540 rows across nine methods, eleven score fields and six evaluator outputs match. |
| Main400 | 6,800 candidates, 3,600 FC/NO outputs, twelve contrasts and four hard-case cells; 100,000 bootstrap draws. |
| Additional suite | Nine x6/x7/x9 jobs, 2,480 method rows, 4,000 M1 rows, 80 T1 documents. |
| Same400 controls | Full fresh analysis reconstructed/rescored 16,000 M1 and 800 CP outputs and recomputed 100,000-draw six-contrast statistics. Eight scientific output files matched; volatile elapsed/UTC metadata differs. The subsequent verifier alone authenticates rather than recomputes, a separate scope. |
| Training-input sensitivities | Fixed primary400 retained; separate 392/388 masks; 36 aggregate cells and all 24 interval cells recomputed from published stored metrics. |
| Reference-independence | Mutating source/reference fields with candidates, fidelity, order and geometry fixed leaves 3,600 FC/NO and 1,200 CP outputs unchanged. Post-hoc conformance check, not a new study/family. |
| Public source ZIP | Anonymous download, SHA-256/internal manifest and clean build pass; text/layout identical to v21, main20/total38, all fonts embedded. |
| Table/figure inventory | All 26 tables/two figures mapped: R8 executable specified replay, P12 partial/cache support, N4 numerical records, M4 manual protocol/schematics. |

## Repairs

- Replaced contradictory v10/current payload-availability prose with current release instructions.
- Added [release status](../replay/releases/release_status.json) explaining frozen candidate/upload metadata.
- Published [original supporting records](../results/original_supporting_records/README.md) for Tables 9, 14 and 16. The perfect-input Table14 record is the correct pre-freeze cohort, distinct from final60.
- Added stored-metric [training-exclusion replay](../tools/replay_training_exclusions.py), [reference-independence check](../tools/check_reference_independence.py), and [publication checker](../tools/verify_camera_ready_release.py).
- Added twelve-file transformation provenance, an [evidence map](MANUSCRIPT_EVIDENCE_MAP.md), and [experiment inventory](EXPERIMENT_INVENTORY.md).
- Documented an auxiliary source-ZIP README duplicated phrase without altering the immutable PDF/source ZIP.

## Evidence and limits

Machine-readable records: [integrated audit](audit/2026-11-04/final_audit.json), [cached replay](audit/2026-11-04/cached_replay_audit.json), [training/provenance](audit/2026-11-04/training_provenance_audit.json), [source rebuild](audit/2026-11-04/public_source_build.json).

Training membership is a bounded exact-public-input audit (four of seven current NQ-DPR train shards, both dev shards); historical checkpoint-training disjointness is unknown. All primary/exclusion cohorts and inferential families remain separate. Token recovery is distinct from exact passage recovery, and unfavorable CP/low-correction results remain reported. No completed H100 quality result or validated second encoder–inverter baseline is inferred from planning or timing probes. Original GB10 identity is author-confirmed.

Some appendix records and figures do not have a released turnkey generator; see the evidence map. Fresh inversion, historical training disjointness, complete filter-reject coverage, equal-compute overlap causality, and cross-model generality remain outside the proven scope. The actual EasyChair-uploaded file identity and a separately issued final page cap cannot be certified from these retained artifacts.

Table 4 is conservatively classified partial: six displayed FC/matched-CP policies are replayed, while the separate historical CP–L row is corroborated by retained aggregate records. Equal CP–L/CP–P–L aggregate counts alone do not establish a legacy sequence-policy replay.
