# Original-study supporting records

These are retained numerical/provenance records for camera-ready appendix tables, now published alongside the cached replay packages. They close a public record-availability gap; they do not add new experiments or claim turnkey recomputation of every table.

| Record | Manuscript item | Scope |
| --- | --- | --- |
| `perfect_input_pre_freeze.json` | Table 14 | Pre-freeze 60-span mechanism cohort: direct source IDs and overlap union/stitch have 100% recovery, zero edits, 60/60 exact; raw-text NO has 99.7549% recovery, 99.2402% normalized similarity, 62 edits, 17/60 exact. This cohort is distinct from final60; do not substitute the later final-cohort control. |
| `traceback_sequence_summary.json` | Table 9 | Minimum-cost traceback extrema for the retained overlap outputs. |
| `traceback_representations.json` | Table 9 | NO representation/output extrema supplement. |
| `mapping_bounds_summary.json` | Table 16 | Completed post-hoc conservative outer-bound analysis; not attainable joint extrema or sampling intervals. |

`provenance.json` records the retained hashes and public transformations. Only path-bearing strings and JSON formatting changed; scientific values were preserved. These records support numerical verification. The public original60 replay does not automatically execute every traceback-extrema or mapping-bound table generator.
