# Camera-ready release scope

The current manuscript and source are v20 in `paper/`. `replay/releases/` now publishes cached-token follow-up/control bundles; local_rc filenames are retained artifact identities, not a claim that these published files remain private. Dataset/model and dependency rights remain with their respective providers. This release does not add a new license to third-party materials. Historical local validation reports predate public upload.

# 자료 범위와 출처

이 저장소에는 중첩 RAG 임베딩 복원 연구의 v10 원고, 구현 snapshot, 공개 가능한 결과와 sequence replay를 정리했습니다.

- 논문은 ICISC 2026에 채택되었습니다. `paper/ICISC_2026_revised_v10.pdf`는 현재 공개 원고입니다.
- `src`, `scripts`, `configs`, 선별된 `tests`와 의존성 선언은 연구 구현 snapshot입니다. 기존 복사본의 출처와 해시는 `SOURCE_MANIFEST.json`에 기록했습니다.
- `results/icisc2026_revision_v10/`은 새 400구간 실험의 공개 가능한 집계와 분석 결과를 담습니다. 기존 `results/summary.*`는 역사적 60구간 결과입니다.
- `replay/new400/`은 공개 evaluator·설정·기대 집계와 별도 local full bundle 입력 절차를 제공합니다. 기존 v10에는 benchmark token payload가 없었으나, camera-ready 공개본은 replay/releases/에 후속 400개 및 추가 대조군의 reference/candidate token IDs를 포함합니다. 모델 inversion은 재실행하지 않습니다.
- Vec2Text, GTR, PyTorch, Hugging Face 라이브러리와 외부 datasets/model weights의 권리는 각 제공자에게 있습니다. 외부 model weights와 corpus 자체는 이 저장소에 묶어 배포하지 않습니다.
- 원 리뷰 원문, credential, 개인 host path, 계정·과금 정보, 내부 운영 기록은 공개 대상에 포함하지 않습니다.
- 저장소 공개가 checkpoint 학습자료 비중복, 다른 encoder에서의 일반화, 외부 자료의 재배포 권리를 새로 확립하지 않습니다.
- 코드에 별도의 오픈소스 라이선스를 부여하지 않았습니다. 외부 자료와 코드의 사용에는 각 제공처의 조건이 적용됩니다.
