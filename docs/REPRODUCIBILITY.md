# Current camera-ready replay

Use [the released cached-token bundles](../replay/releases/README.md) for follow-up and additional-control CPU replay, and [current analysis records](../results/icisc2026_camera_ready/README.md) for training-input exclusion sensitivities. These extend the historical v10-only instructions below. Statements below about withheld follow-up token payloads apply only to that earlier snapshot.

# 실행 환경과 재현 범위

[처음으로](../README.md) · [실험](EXPERIMENTS.md) · [새 400구간 replay](../replay/new400/README.md)

## 새 400구간 검산과 local full replay

```bash
python3 tools/verify_revision_results.py
```

위 명령은 Python 표준 라이브러리로 공개 집계·대조·파일 해시를 검산합니다.

`replay/new400/`에는 공개 evaluator, frozen configuration, source selection의 식별자·offset·hash, sanitized expected result를 둡니다. benchmark reference/candidate token payload는 저장소에 포함하지 않습니다. 따라서 공개 checkout만으로는 아래 full sequence 범위를 새로 계산할 수 없습니다.

- 400 documents, 6,800 candidates, 3,600 method-document outputs의 coverage
- 같은 후보를 이용한 FC–L/R/Center/F 및 NO assembly
- 사전 지정 12개 paired contrast
- four both-imperfect hard-case cells
- 고정한 100,000-draw 분석 결과와의 parity

별도로 보유한 local full sequence bundle을 명시 입력으로 제공한 격리 replay에서 위 범위의 exact parity를 확인했습니다. 공개 파일만으로는 aggregate·manifest·설정의 검산 범위가 제공됩니다. 어느 경로도 model inversion을 다시 수행하지 않으며 checkpoint 학습자료 비중복, 다른 encoder에서의 일반화, 외부 자료의 재배포 권리를 증명하지 않습니다.

## 역사적 60구간 집계 검산

```bash
python3 tools/verify_summary.py
```

Python 표준 라이브러리로 역사적 `results/summary.json`과 CSV의 일치, M+S+D=N, E=S+I+D, 대표 차이, 기존 PDF checksum, 공개 snapshot의 source manifest를 검사합니다. 이 명령은 새 400구간 replay 또는 GPU inference가 아닙니다.

## RTX 5090 실행 환경

| 항목 | 보존된 조건 |
| --- | --- |
| GPU | corpus queue별 NVIDIA RTX 5090 32GB 한 대 |
| Python | 3.11.18 |
| PyTorch | 2.12.1+cu130 |
| Transformers | 4.34.1 |
| Vec2Text | 0.0.13 |
| recipe | FP32, correction 50, sequence-beam 8, target batch 1 |

NQ와 MS MARCO queue는 병렬로 실행했습니다. 두 queue의 wall time을 더하지 않으며 per-record telemetry를 billing measurement로 취급하지 않습니다.

## 공개 코드 snapshot

`src/`, `scripts/`, `configs/`, `tests/`는 연구 구현을 검토할 수 있도록 선별한 snapshot입니다. 일부 기존 runner는 공개하지 않은 역사적 frozen artifact를 참조하므로 그대로 실행하면 입력 확인 단계에서 중단될 수 있습니다. 새 replay의 실행 범위와 기존 연구 pipeline 전체의 실행 범위를 구분해야 합니다.

## 데이터와 모델 경계

- 외부 corpus와 model weights는 저장소에 묶어 재배포하지 않습니다.
- 공개 결과에는 개인 경로, credential, 운영 로그를 포함하지 않습니다.
- passage identifiers와 필요한 입력의 공개 범위는 replay manifest를 기준으로 합니다.
- source text를 사용하는 단계는 입력 검증과 사후 평가입니다. 실제 ownership selection은 reconstruction, fidelity, order, geometry를 사용합니다.

## 재현할 수 없는 주장

이 공개 자료만으로 다음을 주장할 수 없습니다.

- historical checkpoint training data와 평가 표본의 비중복
- 다른 encoder–inverter pair에 대한 cross-model generality
- tokenizer filter 탈락 전체 모집단에서의 성능
- unknown encoder/geometry 또는 상용 시스템 공격 성공률
- GB10 대비 RTX 5090의 통제된 속도 향상
