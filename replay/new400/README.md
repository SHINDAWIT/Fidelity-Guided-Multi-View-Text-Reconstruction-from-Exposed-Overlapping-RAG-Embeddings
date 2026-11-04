# New-400 sequence replay

The public checkout provides frozen CPU assembly/evaluation code, configurations,
expected numerical results, and source-selection identifiers and hashes. It does
not distribute source text, reference token IDs, reconstructed candidate IDs, model
weights, or the full local replay archive.

The local full archive passed sequence-level replay for 400 documents, 6,800
candidates, 3,600 method-document outputs, all twelve primary contrasts, and the
four Table 5 hard-case cells with 100,000 bootstrap draws. That local validation
is distinct from public data availability and from independent external replication.

## Requirements

The tested CPU environment is Python 3.11, NumPy 1.26.4, and PyYAML 6.0.3:

```bash
python -m pip install -r replay/new400/requirements.txt
```

No GPU, embedding API, model download, or new inversion is needed for replay.
The included evaluator and its import dependencies are frozen in `code/`.
`code_manifest.json` records their original and published SHA-256 hashes. One
unused default cache path was made portable using `Path.home()`; the evaluation
and statistical routines are unchanged.

## Run with locally acquired sequences

Acquire the datasets and any derived sequence payload under their applicable
terms. `source_selection.json` records the 400 parent IDs, pinned corpus and
tokenizer revisions, source offsets, window geometry, and token-sequence hashes.
It contains no source or reconstructed token sequences. `local_bundle.json`
identifies the validated local archive by SHA-256; it is not a download location.

With a legitimately held copy of that archive:

```bash
python replay/new400/replay.py --bundle /path/to/ICISC_2026_replay_delivery_full_local_rc.zip
```

Alternatively, supply a local directory containing `cohort_minimal.json` and
`candidates_minimal.jsonl`:

```bash
python replay/new400/replay.py --data-dir /path/to/local_sequences
```

`--quick` checks every document, coverage, and aggregate cell while omitting the
bootstrap contrasts and hard-case statistics. The default command recomputes
both statistical families and compares all results exactly with the frozen output.
Input ZIPs are read as data; their executable code is never imported or extracted.

The public checkout alone supports aggregate checks via
`python tools/verify_revision_results.py`. Full sequence replay additionally
requires the separately held sequences. Reconstructing candidates from scratch is
a separate model-inference experiment; this command does not perform it.

## Dataset provenance

- [Natural Questions](https://ai.google.com/research/NaturalQuestions/download)
  provides its dataset under CC BY-SA 3.0; its attribution and licensing terms apply.
- [MS MARCO](https://microsoft.github.io/msmarco/) provides research-use terms and
  identifies limitations in rights to underlying documents.
- [BEIR](https://github.com/beir-cellar/beir#disclaimer) supplies formatted datasets
  and directs users to establish permissions for the underlying data.

Public redistribution permission for the mixed reference/reconstruction payload
has not been established, so that payload is excluded from this update. This
repository does not grant additional rights to upstream datasets or dependencies.
