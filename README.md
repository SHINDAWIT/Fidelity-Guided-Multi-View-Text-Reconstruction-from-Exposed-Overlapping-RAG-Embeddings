# Fidelity-Guided Multi-View Text Reconstruction

<!-- CAMERA_READY_RELEASE -->
## Camera-ready materials (4 November 2026)

The accepted paper's current version is **v20**. [Camera-ready PDF](paper/ICISC_2026_paper_52_camera_ready_v20.pdf) · [LaTeX source ZIP](paper/ICISC_2026_paper_52_camera_ready_v20_source.zip)

The camera-ready release includes [cached-token CPU replay archives](replay/releases/README.md), [latest controls and training-input exclusion analyses](results/icisc2026_camera_ready/README.md), and the earlier [frozen 400-passage primary results](results/icisc2026_revision_v10/). The full follow-up archive contains cached reference/reconstructed token IDs, fidelity scores, passage identifiers, configuration, executable evaluation code, and sealed expected results. Model weights and embedding arrays are not bundled.

The paragraphs below document the earlier v10 snapshot. Their statements that cached token payloads are withheld describe that earlier snapshot; the camera-ready archives above now supply the released follow-up and control payloads. The original 60-passage full-sequence bundle remains separately retained; selected original-study code and aggregate results are public. Cached replay does not rerun inversion, establish historical training disjointness, or validate another encoder--inverter pair.

## from Exposed Overlapping RAG Embeddings

노출된 중첩 RAG 임베딩에서 얻은 여러 복원 결과를 fidelity로 선택·결합하고, 실제 조립 출력에서 효과와 한계를 검증한 연구입니다.

[v10 논문 PDF](paper/ICISC_2026_revised_v10.pdf) · [실험과 결과](docs/EXPERIMENTS.md) · [재현 안내](docs/REPRODUCIBILITY.md) · [구현 안내](docs/IMPLEMENTATION.md) · [English](README.en.md)

**논문 상태:** ICISC 2026 채택. v10 개정 원고와 재현 자료를 제공합니다.

## 핵심 결과

별도로 고정한 NQ 200개와 MS MARCO 200개의 151-token 구간에서 G15, G20, no-overlap 정책을 비교했습니다. GTR-T5-base와 공개 GTR/NQ Vec2Text inverter/corrector를 사용하고, correction 50·beam 8 조건에서 후보 6,800개와 method-document 출력 3,600개를 완성했습니다. 생성 실패는 없었습니다.

| corpus / geometry | FC–F | FC–R | Center | FC–L | NO |
| --- | ---: | ---: | ---: | ---: | ---: |
| NQ / G15 | **98.19%** | 96.26% | 95.73% | 96.02% | 96.71% |
| NQ / G20 | **96.98%** | 96.23% | 95.99% | 96.20% | 96.71% |
| MS MARCO / G15 | **86.69%** | 81.76% | 79.22% | 79.01% | 82.23% |
| MS MARCO / G20 | **84.21%** | 81.91% | 80.72% | 80.41% | 82.23% |

FC–F는 같은 저장 후보·좌표·crop·동률 규칙을 사용하는 FC–R과 Center보다 네 corpus/geometry 셀 모두에서 높았습니다. 사전에 고정한 12개 paired contrast 중 11개의 다중비교 보정 신뢰구간이 양수였습니다. NQ/G20의 FC–F−NO는 +0.2748%p, 보정 구간 [−0.7384,+1.3411]로 양의 우위가 확정되지 않았습니다.

이 결과는 테스트한 GTR/Vec2Text 조합에서 fidelity 기반 ownership selection을 지지합니다. G15/G20/NO는 각각 9/7/5개 vector를 사용하므로 overlap 자체의 동일 예산 인과효과를 뜻하지 않습니다.

## 역사적 60구간 분석

기존 NQ 60구간 분석은 기전과 progressive assembly의 상충관계를 보여주는 별도 결과로 유지합니다.

| 고정 좌표 방식 | 정확히 맞춘 정답 위치 | 토큰 복원율 | 총 편집량 |
| --- | ---: | ---: | ---: |
| FC–L | 7,823 / 8,160 | 95.87% | 415 |
| FC–F | 8,045 / 8,160 | **98.59%** | **137** |

동일 표본의 사후 분석에서 FC–F는 FC–L보다 정답 위치를 222개 더 복원했습니다. CP–F는 FC–F보다 16개 위치를 더 복원했지만 삽입과 총 편집량이 늘고 완전일치 구간이 줄었습니다. 새 400구간 확인 실험과 이 역사적 결과는 합산하지 않습니다.

## 재현과 공개 자료

- [새 400구간 결과](results/icisc2026_revision_v10/)에는 공개 가능한 집계·paired contrast·runtime·사후 G30 진단을 정리합니다.
- `python3 tools/verify_revision_results.py`는 새 400구간 집계·12개 대조·파일 해시를 검산합니다.
- [새 400구간 replay](replay/new400/README.md)는 공개 evaluator·설정·기대 집계와, 별도로 보유한 local full sequence bundle을 명시적으로 제공했을 때 assembly와 고정 분석을 확인하는 절차를 설명합니다.
- `python3 tools/verify_summary.py`는 역사적 60구간 공개 집계의 산술과 파일 일관성을 확인합니다.
- 모델 가중치와 외부 corpus 자체는 저장소에 재배포하지 않습니다.

공개 저장소만으로는 benchmark reference/candidate token payload를 제공하지 않으므로 full sequence replay가 실행되지 않습니다. 로컬 full bundle을 사용한 격리 replay는 통과했지만, 이 절차는 inversion을 다시 실행하거나 checkpoint 학습자료 비중복을 증명하지 않습니다.

## 구현에서 다룬 문제

| 문제 | 처리 | 코드 |
| --- | --- | --- |
| 원문 token slice와 문자열 재토큰화의 불일치 | 토큰 ID, EOS/PAD, 입력 위치 검증 | [chunking.py](src/overlap_poc/chunking.py#L226), [reconstruction.py](src/overlap_poc/reconstruction.py#L229) |
| 중첩 출력의 중복·경계 어긋남 | 고정 좌표 및 제한된 progressive 결합, null·tie·triple coverage 처리 | [stage5d_assembly.py](src/overlap_poc/stage5d_assembly.py#L163), [stage6a_source_free_assembly.py](src/overlap_poc/stage6a_source_free_assembly.py#L235) |
| 복원율이 삽입 오류를 직접 벌점화하지 않음 | 복원율과 S/I/D, edit, exact-span을 분리 보고 | [diagnostics.py](src/overlap_poc/diagnostics.py) |
| 다른 실행의 cache 혼용 위험 | 실행 identity와 completed-key 검증 | [stage6c_strong.py](src/overlap_poc/stage6c_strong.py#L149) |

결합 단계는 복원 결과·fidelity·알려진 순서와 geometry만 사용합니다. 정답 원문은 입력 검증과 사후 평가·진단에서만 사용합니다.

## 저장소 구성

```text
paper/ICISC_2026_revised_v10.pdf  현재 공개 원고
docs/                              실험·구현·재현 범위
results/icisc2026_revision_v10/   새 400구간 공개 결과
replay/new400/                    새 400구간 sequence replay
src/, scripts/, configs/          연구 구현 snapshot
tests/                            합성 입력 중심 테스트
results/summary.json              역사적 60구간 집계
tools/verify_summary.py           역사적 집계 검산
```

## 현재 한계

- 확인 실험은 하나의 matched GTR/Vec2Text encoder–inverter pair에 한정됩니다.
- checkpoint의 실제 학습자료와 평가 자료의 비중복은 확립되지 않았습니다.
- 역사적 tokenizer filter 탈락 159개 전체, 특히 overflow 92개의 성능은 평가하지 않았습니다.
- 약한 공격자 조건, 상용 RAG 환경, 동등 관측 조건의 다른 inversion 연구 baseline은 미검증입니다.
- 동일 vector 수 G30 사후 진단도 정보량과 decoder work까지 같게 만든 실험은 아닙니다.

[자세한 결과와 해석](docs/EXPERIMENTS.md) · [재현 수준](docs/REPRODUCIBILITY.md) · [자료 범위](NOTICE.md)
