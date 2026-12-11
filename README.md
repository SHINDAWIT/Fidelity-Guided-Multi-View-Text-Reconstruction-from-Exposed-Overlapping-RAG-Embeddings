# Fidelity-Guided Multi-View Text Reconstruction from Exposed Overlapping RAG Embeddings

[English](README.en.md) · [최종 논문 v22 (LNCS 20쪽)](paper/ICISC_2026_paper_52_camera_ready_v22.pdf) · [보충 부록 A–D (표 9–26)](paper/ICISC_2026_paper_52_supplementary_appendices_v22.pdf) · [LaTeX 소스 v22](paper/ICISC_2026_paper_52_camera_ready_v22_source.zip) · [재현 안내](docs/REPRODUCIBILITY.md)

ICISC 2026 채택 논문 52의 코드·실험 결과·캐시 기반 재현 자료입니다. 독립적으로 역변환한 겹치는 텍스트 창을 결합할 때, 각 원래 창의 임베딩 cosine similarity를 공유 내용의 선택 신호로 사용합니다. 새로운 inverter나 신뢰도 모델을 학습하지 않습니다.

## 연구와 주요 결과

원래 NQ60 연구와 별도 분석 계획을 고정한 후속 400개 연구(BEIR/NQ 200개 + BEIR/MS MARCO 200개)는 서로 다른 표본입니다. 두 연구의 표본 수를 합쳐 통계적 근거로 사용하지 않습니다.

- 원래 NQ60: FC–F의 source-token recovery는 FC–L의 95.87%에서 98.59%로 증가했습니다. 같은 후보에서 222개 위치를 더 복구했고, 전체 edit 수는 415에서 137로 감소했습니다. 기전·ownership 분석은 사후 탐색 분석입니다.
- 후속 400개: 같은 후보를 사용하는 FC–R 및 Center 대비 8개 비교 모두에서 양의 차이를 지지했습니다. NO까지 포함한 주 12개 비교 중 11개가 양의 구간이며, NQ/G20 대 NO 비교는 불확실합니다.
- 토큰 복구율 증가가 완전한 passage 복구 수의 증가를 보장하지 않습니다. CP는 복구율과 삽입·edit 사이의 상충 관계를 보입니다.

| Corpus / stride | FC–F | FC–R | Center | NO |
| --- | ---: | ---: | ---: | ---: |
| NQ / 15 | 98.19% | 96.26% | 95.73% | 96.71% |
| NQ / 20 | 96.98% | 96.23% | 95.99% | 96.71% |
| MS MARCO / 15 | 86.69% | 81.76% | 79.22% | 82.23% |
| MS MARCO / 20 | 84.21% | 81.91% | 80.72% | 82.23% |

수치는 source-token recovery입니다. 창 길이는 31, source span은 151이며 G15/G20/NO의 벡터 수는 9/7/5입니다. NO 비교는 동일 계산량에서 overlap만 바꾼 인과 비교가 아닙니다.

## 공개 자료

- [원래 60개·후속 400개·추가 대조군 재현 패키지](replay/releases/README.md): reference/reconstructed token IDs, fidelity 점수, passage ID, 설정, 코드, 기대 출력.
- [주 400개 결과](results/icisc2026_revision_v10/): 주 12대조, 집계, runtime, G30 진단. 폴더명의 v10은 결과가 처음 정리된 버전이며 현재 Springer LNCS 제출본은 20쪽 자족적 본문인 **v22**와 분리된 [보충 부록 문서](paper/ICISC_2026_paper_52_supplementary_appendices_v22.pdf)입니다(이전 통합본 [v21](paper/ICISC_2026_paper_52_camera_ready_v21.pdf) 보존).
- [최신 대조군·학습 입력 제외 분석](results/icisc2026_camera_ready/README.md): 동일 표본의 progressive/점수 재배정 분석과 별도 392개·388개 민감도 분석.
- [공개 파일 상태·해시](replay/releases/release_status.json), [실험 설명](docs/EXPERIMENTS.md), [자료 출처와 범위](NOTICE.md).

`local_rc` 파일명과 패키지 안의 과거 `uploaded: false` 필드는 공개 전 검증 당시의 기록입니다. 현재 공개 여부는 위 release status를 기준으로 합니다.

## 검증과 재현

저장소 루트에서 Python 표준 라이브러리로 공개 파일과 집계를 검산합니다.

```bash
python3 tools/verify_summary.py
python3 tools/verify_revision_results.py
python3 tools/verify_camera_ready_release.py
```

캐시 기반 전체 재현은 Python 3.11, NumPy 1.26.4, PyYAML 6.0.3 환경에서 실행했습니다.

```bash
python -m pip install -r replay/new400/requirements.txt
python replay/new400/replay.py --bundle replay/releases/ICISC_2026_replay_delivery_full_local_rc.zip
```

빠른 검사에는 `--quick`을 덧붙입니다. 나머지 세 패키지의 독립 실행 명령은 [재현 안내](docs/REPRODUCIBILITY.md)와 [패키지별 안내](replay/releases/README.md)에 있습니다. 캐시 재현에는 GPU, 모델 다운로드, 새로운 embedding/inversion이 필요하지 않습니다.

## 표·그림별 근거

[26개 표·3개 그림의 공개 근거 지도](docs/MANUSCRIPT_EVIDENCE_MAP.md)에서 `v22` 본문(표 1–8, 그림 1–3)과 보충 부록 A–D(표 9–26)별로 캐시 재현, 수치 기록, 수작업 설정 설명의 범위를 구분했습니다. [원래 연구의 부록 보강 기록](results/original_supporting_records/README.md)에는 표 9·14·16의 보관 결과를 공개합니다.

## 학습 데이터와 해석 범위

주 결과는 고정된 400개 전체 표본입니다. 별도의 공개 입력 일치 감사에서 확인된 NQ 부모 문서를 모든 방법·geometry에서 동일하게 제외하여 train-only 392개, train+dev 388개 민감도 결과를 제공합니다. 감사 범위는 현재 공개 NQ-DPR train 7개 shard 중 4개와 dev 2개입니다. 과거 checkpoint 학습 데이터 전체와의 비중복을 증명하지 않습니다.

하나의 English GTR–Vec2Text pipeline, 짧은 창, 알려진 순서·geometry·encoder/inverter와 호환되는 노출 embedding 조건을 평가했습니다. 다른 모델에 대한 일반화, 필터 탈락 전체, 동일 자원에서 overlap 자체의 효과는 확립하지 않았습니다. 캐시 재현 성공은 새 inversion이나 독립 데이터의 새 실험 성공과 구분합니다.

[Post-submission audit](docs/POST_SUBMISSION_AUDIT.md) · [Experiment inventory](docs/EXPERIMENT_INVENTORY.md)
