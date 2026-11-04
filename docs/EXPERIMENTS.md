# 실험 조건과 결과 해석

[처음으로](../README.md) · [v10 논문](../paper/ICISC_2026_revised_v10.pdf) · [새 결과](../results/icisc2026_revision_v10/) · [replay](../replay/new400/README.md)

## 새 400구간 확인 실험

| 항목 | 조건 |
| --- | --- |
| 자료 | pinned BEIR Natural Questions 200개, MS MARCO 200개 |
| 평가 단위 | 문서별 source151 한 구간, corpus별 30,200 reference positions |
| 정책 | G15: 9 vectors, G20: 7 vectors, NO: 5 vectors |
| 모델 | GTR-T5-base + 공개 GTR/NQ Vec2Text inverter/corrector |
| 추론 | FP32, correction 50, sequence-beam 8, target batch 1 |
| 생성 | 6,800 unique candidates, 실패 0 |
| 조립 | 3,600 method-document outputs |
| 주 분석 | 문서/component paired bootstrap 100,000회, 12개 Bonferroni family |

표본·source start·모델 recipe·12개 비교는 새 inversion 결과를 보기 전에 고정했습니다. 표본 선정은 source-only 조건을 사용했고 reconstruction 품질로 문서나 시작점을 고르지 않았습니다. 이 동결은 checkpoint 학습자료와의 비중복을 인증하지 않습니다.

### 토큰 복원율

| corpus / geometry | FC–F | FC–R | Center | FC–L | NO |
| --- | ---: | ---: | ---: | ---: | ---: |
| NQ / G15 | **98.19%** | 96.26% | 95.73% | 96.02% | 96.71% |
| NQ / G20 | **96.98%** | 96.23% | 95.99% | 96.20% | 96.71% |
| MS MARCO / G15 | **86.69%** | 81.76% | 79.22% | 79.01% | 82.23% |
| MS MARCO / G20 | **84.21%** | 81.91% | 80.72% | 80.41% | 82.23% |

FC–F, FC–R, Center, FC–L은 같은 저장 후보를 재사용합니다. 좌표·crop·null·동률 처리를 고정하고 overlap 위치의 owner만 바꿉니다.

### 사전 지정 12개 비교

FC–F−FC–R과 FC–F−Center의 8개 비교는 모두 양의 보정 신뢰구간을 가집니다. FC–F−NO 네 비교 중 세 개가 양수이고 NQ/G20은 미확정입니다.

| corpus / geometry | 비교 | 차이(%p) | 보정 CI(%p) |
| --- | --- | ---: | --- |
| NQ / G15 | FC–F−FC–R | +1.9238 | [1.3311, 2.5861] |
| NQ / G20 | FC–F−FC–R | +0.7483 | [0.4437, 1.0927] |
| MS MARCO / G15 | FC–F−FC–R | +4.9272 | [3.9437, 5.9338] |
| MS MARCO / G20 | FC–F−FC–R | +2.2914 | [1.5795, 3.0331] |
| NQ / G20 | FC–F−NO | +0.2748 | [−0.7384, 1.3411] |

전체 12개 값은 공개 결과 파일과 v10 Table 4에 있습니다. 신뢰구간이 0을 포함하는 결과도 계획대로 유지했습니다.

### 불완전한 두 window의 disagreement

both-imperfect stratum의 owner accuracy는 58.06–78.83%, exactly-one-correct token selection은 67.24–75.79%였습니다. NQ/G20 owner accuracy는 58.06%, pointwise 95% CI [40.00,74.07]로 0.5 초과를 확립하지 못했습니다. 이 진단은 primary family와 별도이며 fidelity가 항상 올바른 owner를 고른다는 주장을 뒷받침하지 않습니다.

## RTX 5090 runtime

두 corpus queue는 각각 RTX 5090 32GB 한 대에서 실행됐습니다.

| queue | records / failures | wall time | mean sec/record |
| --- | ---: | ---: | ---: |
| NQ | 3,400 / 0 | 12.7994 h | 13.5474 |
| MS MARCO | 3,400 / 0 | 12.2849 h | 13.0015 |

두 queue는 병렬로 실행됐고 earliest start부터 마지막 생성 완료까지 12시간 49분 10초였습니다. per-record telemetry 합계와 wall time은 billing GPU-hours가 아닙니다. 기존 GB10 기록과 cohort·window mixture·hardware count가 달라 통제된 speedup으로 해석하지 않습니다.

## 동일 vector 수 G30 사후 진단

G30과 NO를 각각 5 vectors·5 inversion calls로 비교했을 때 NQ는 −0.0464%p, MS MARCO는 −0.6159%p였고 두 보정 구간 모두 0을 포함했습니다. G30은 155 token instances, NO는 151을 관측하며 tail과 decoder work도 달라 equal-information/equal-compute 실험은 아닙니다. 이 두 비교는 사후 family이며 primary 12개에 합치지 않습니다.

## 역사적 60구간 분석

| 방법 | matches / 8,160 | 복원율 | S | I | D | edits | exact / 60 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FC–L | 7,823 | 95.87% | 243 | 78 | 94 | 415 | 26 |
| FC–F | 8,045 | 98.59% | 79 | 22 | 36 | 137 | 38 |
| CP–L | 7,861 | 96.34% | 228 | 84 | 71 | 383 | 26 |
| CP–F | 8,061 | 98.79% | 70 | 41 | 29 | 140 | 35 |

FC–L−FC–F ownership 비교는 같은 최종 60구간에 대한 사후 분석입니다. CP–F는 FC–F보다 recovery가 조금 높지만 insertion, total edit, exact span에서 일관된 우위를 보이지 않습니다. 이 역사적 분석은 새 400구간 primary family와 분리합니다.

## 해석 한계

- 다른 encoder–inverter pair에서의 재현은 완료되지 않았습니다.
- historical inverter checkpoint의 실제 training membership은 알 수 없습니다.
- tokenizer filter 탈락 159개 전체와 overflow 92개의 reconstruction 성능은 평가하지 않았습니다.
- G15/G20/NO 비교는 vector 수와 관측량이 달라 overlap의 순수한 동일 예산 효과가 아닙니다.
- 약한 공격자 조건, unknown encoder/geometry, 상용 RAG 시스템은 실증하지 않았습니다.
- 공개 checkout은 [캐시 토큰 패키지](../replay/releases/README.md)와 evaluator·설정·기대 결과를 제공합니다. 재현 명령은 저장된 후보의 조립·평가를 재실행하며 inversion은 새로 실행하지 않습니다.

## 전체 실험의 역할과 완료 상태

[실험 목록과 완료·중단 구분](EXPERIMENT_INVENTORY.md), [표·그림별 공개 근거](MANUSCRIPT_EVIDENCE_MAP.md), [공개 재현 안내](REPRODUCIBILITY.md)를 함께 제공합니다. 추가 x6/x7/x9의 아홉 job은 공개 additional replay에 들어 있습니다. 이전 고정 표본의 correction10/20/50 진단을 새로운 x9c 확인 집단의 correction10 결과와 혼동하지 않습니다.
