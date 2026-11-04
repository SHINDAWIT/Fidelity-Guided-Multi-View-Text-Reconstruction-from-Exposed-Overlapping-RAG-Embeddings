# 중첩 임베딩 복원 결과의 fidelity 기반 선택과 검증

**논문:** *Fidelity-Guided Multi-View Text Reconstruction from Exposed Overlapping RAG Embeddings*

**상태:** ICISC 2026 채택

## 해결한 문제

서로 겹치는 RAG chunk의 임베딩을 각각 역복원하면 동일한 원문 영역에 여러 불완전한 출력이 생깁니다. 이 연구는 각 복원 전체의 embedding fidelity를 이용해 중첩 영역의 owner를 선택하고, 실제 조립 출력에서 고정 오른쪽·중앙 접합·고정 왼쪽과 비교했습니다.

## 담당 범위

- token slice, 독립 재토큰화, EOS/PAD, 입력 길이의 계약 검증
- null·crop·tie·triple coverage를 포함한 고정 좌표 assembly
- progressive correspondence와 fixed-owner control의 분리
- source-token recovery, S/I/D, normalized edit, exact-span 평가
- 사전 동결한 표본·분석과 post-hoc 진단의 구분
- run identity, completion seal, replay를 통한 결과 검증

## 새 확인 실험

NQ 200개와 MS MARCO 200개의 별도 source151 구간에서 G15/G20/no-overlap을 평가했습니다. correction 50·beam 8 조건에서 6,800개의 후보와 3,600개의 조립 출력을 완성했고 실패는 없었습니다.

FC–F의 복원율은 NQ G15/G20에서 98.19%/96.98%, MS MARCO에서 86.69%/84.21%였습니다. 같은 후보를 사용하는 FC–R보다 +0.7483~+4.9272%p, Center보다 +0.9901~+7.4768%p 높았으며 이 8개 비교의 보정 구간은 모두 양수였습니다. 전체 12개 사전 지정 비교 중 11개가 양수였고 NQ/G20의 no-overlap 대비 차이는 미확정이었습니다.

두 RTX 5090 queue는 각각 3,400건을 처리했습니다. 병렬 실행의 earliest start부터 마지막 생성 완료까지 12시간 49분 10초였습니다.

## 역사적 분석과 상충관계

기존 NQ60 분석에서 FC–F는 FC–L보다 222개의 reference position을 더 복원해 95.87%에서 98.59%로 증가했고 total edit는 415에서 137로 줄었습니다. 이 비교는 동일 역사적 표본의 사후 분석입니다.

CP–F는 FC–F보다 recovery가 16개 높았지만 insertion과 total edit가 늘고 exact span은 감소했습니다. 결과를 하나의 점수로 축약하지 않고 복원율과 sequence error를 함께 보고했습니다.

## 현재 경계

다른 encoder–inverter, checkpoint training disjointness, filter 탈락 159개 전체 성능, weak-access commercial attack, matched prior-work numeric baseline은 여전히 검증 범위 밖입니다. 공개본은 evaluator·설정·기대 집계를 제공하며 benchmark sequence payload는 재배포하지 않습니다. 별도 local full bundle을 사용한 replay는 통과했지만 inversion 자체를 다시 실행하지 않습니다.
