# HANDOFF.md — DS_SM86 현재 상태 스냅샷 (2026-12-23)

## 1. 현재 상태
- 커뮤니티 공개 정비 완료: README(돌쇠엔진 병기, 보고서 링크 2종, 측정방식 3행 표), `.gitignore` 보강, `docs/DESIGN_SPEC.md` 이력 문서 배너.
- 병합 완료 구 브랜치(로컬·원격) 전부 삭제, `main`만 유지.
- 벤치 보고서: `docs/BENCHMARK_REPORT_2026-12-23.md`(수치 원본) / `.html`(시각 장표, PNG 저장). README 수치는 .md와 일치 확인.
- 서버/GPU 미접촉 (`:8096` 기동 없음, GPU1 무접촉, 전력캡 290 W 유지). Linux는 `git pull --ff-only`만.

## 2. 확정된 결정
- 화면 표기 엔진명은 **돌쇠엔진** (환경변수·URL 제외).
- `DESIGN_SPEC.md`는 삭제하지 않고 "이력 문서(NVFP4/.basalt 초기 설계안)" 배너만 추가 (포함되지 않은 선행 보고서 링크 안내).
- 보고서 수치는 변경 금지.

## 3. 실패한 시도
- 없음.

## 4. 다음 할 일
- 루트 untracked `16이면`은 커밋 대상 아님. 사용자 확인 후 삭제.
- `kernels/sm86/README.md`에 레거시(NVFP4/basalt) 언급이 있으나 kernels/ 수정 금지 제약으로 미변경.
- 서버 재기동·GPU 작업은 사용자 지시가 있을 때만.
