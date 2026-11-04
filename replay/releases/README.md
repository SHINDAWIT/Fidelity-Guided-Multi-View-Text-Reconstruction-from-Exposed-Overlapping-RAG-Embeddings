# Replay release archives

These archives preserve the filenames of the locally validated release candidates so that their hashes remain traceable to the validation record. The `local_rc` and `local_replay` filename labels describe that frozen provenance; they are not statements about the repository's current publication status.

## Archives

- `ICISC_2026_original60_cached_replay.zip` provides the original 60-passage cached candidates, references, configurations, source snapshot and expected assembled outputs. Its portable replay verifies 540 method-passage outputs without rerunning embedding or inversion. See its included README for the command.

- `ICISC_2026_replay_delivery_full_local_rc.zip` is the full sequence-level replay for the 400-document study (200 NQ and 200 MS MARCO documents). It contains 400 reference-token sequences, 6,800 reconstructed candidate-token sequences, the frozen configuration, expected evaluation, and CPU evaluation code. It recomputes 3,600 method-document outputs, twelve primary contrasts with 100,000 bootstrap draws, and the four both-imperfect dataset/geometry cells. It does not rerun embedding or inversion.
- `ICISC_2026_replay_delivery_local_rc.zip` contains the additional-experiment CPU replay, a fresh validation summary for the historical 60-passage replay, and a numerical/provenance snapshot of the 400-document study. It does not contain the historical 60-passage frozen bundle or the 400-document sequence payload.
- `ICISC_2026_new400_cpu_controls_local_replay.zip` contains the post-hoc controls on the same 400-document cohort: within-document score reassignment for G15/G20 and matched progressive ownership for G15, plus expected outputs and verification code. These are controls on the existing cohort, not independent samples, and they do not rerun embedding or inversion.

`historical_local_validation.json` is the historical validation record copied with these archives. Its `uploaded: false`, `published: false`, and local-candidate status fields describe the state when that validation was performed, before these artifacts were staged for publication.

## Extract and run

Use a separate directory for each archive:

```bash
mkdir replay-full && cd replay-full
unzip ../ICISC_2026_replay_delivery_full_local_rc.zip
python replay_new400.py
```

```bash
mkdir replay-delivery && cd replay-delivery
unzip ../ICISC_2026_replay_delivery_local_rc.zip
python additional_replay/replay_cpu.py additional_replay
```

```bash
mkdir replay-controls && cd replay-controls
unzip ../ICISC_2026_new400_cpu_controls_local_replay.zip
python run_one_cpu.py
python verify_new400_cpu_controls.py --work . --results rerun_results
```

The full and delivery replays require the project's pinned Python/NumPy environment. The controls bundle requires Linux, Python 3.10 or newer, and NumPy. See each extracted `README.md` and retained license notices for detailed scope, resource limits, and provenance.
