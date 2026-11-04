# 공개 결과

## 새 400구간 확인 실험

[icisc2026_revision_v10/](icisc2026_revision_v10/)에는 NQ200/MS MARCO200 source151 실험의 공개 가능한 결과를 정리합니다.

- aggregate cells: G15/G20/NO의 token recovery, edit, exact-span 결과
- paired contrasts: 사전 지정 12개 비교와 보정 confidence intervals
- runtime: RTX 5090 queue별 record, failure, wall time, telemetry
- G30 diagnostic: 동일 vector/call 수의 별도 post-hoc two-contrast family
- feedback status: 공개 가능한 범위에서 정리한 반영·잔여 검증 상태

새 결과는 후보 6,800개와 method-document 출력 3,600개를 포함하며 generation failure는 0건입니다. FC–F의 주 복원율은 NQ G15/G20 98.19%/96.98%, MS MARCO G15/G20 86.69%/84.21%입니다.

세부 sequence payload는 저장소에 재배포하지 않습니다. [replay 안내](../replay/new400/README.md)는 공개 evaluator·설정·기대 집계와 별도 local full bundle 입력 절차를 구분합니다. 로컬 full bundle replay는 assembly와 등록 분석의 parity를 확인하며 inversion을 다시 실행하지 않습니다.

## 역사적 60구간 결과

[summary.json](summary.json)과 [summary.csv](summary.csv)는 기존 NQ60의 FC–L/FC–F/CP–L/CP–F 정수 집계입니다. 분모는 60×136=8,160 reference positions입니다.

```bash
python3 tools/verify_summary.py
```

위 명령은 역사적 집계의 산술·CSV·파일 일관성을 검사합니다. 새 400구간 결과나 원시 출력의 재채점 명령은 아닙니다.

두 연구는 서로 다른 cohort와 분석 family이므로 합산하지 않습니다. 조건과 한계는 [실험 안내](../docs/EXPERIMENTS.md)에 있습니다.
