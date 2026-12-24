# HANDOFF (2026-12-24 · FA2 스파스 스크리닝 근본 수정)

## 현재 상태
- 브랜치 `feat/fa2-sparse-screen-fix`(main 미병합, 패치 `v2.1.1` 준비). 상세·전후표: `docs/FA2_SPARSE_SCREEN_FIX_2026-12-24.md`.
- `fa2_sparse_screen_blocks_kernel` 재작성: 헤드별 Top-16 단일 패스 + 점수순 절반/라운드로빈 절반/인접 ±1, `DS_FA2_RAD_ALPHA`(0.25), 유효 행 가드, 마지막 그룹 꼬리 정렬 샘플링. SMEM 30.7 KB, spill 0 B.
- 로컬 오프라인 테스트 전량 통과·경고 0(신규 `fa2_rad_alpha_parse_defaults_and_clamps` 포함), 서버 cubin spill 0 B·릴리스 빌드 경고 0, 단문 `DS_SPEC_DECODE=0/1` 8/8 동일.
- 실측: suite1 5/5, 장문 3바늘(sp3, 36문항) Sparse64 13 → 25 (Dense 27), 프리필 속도 변화 ±1%.

## 확정된 결정
- 선택 방식은 혼합(점수순 절반 + 헤드 라운드로빈 절반 + 인접 보강)으로 고정, `rad_alpha` 기본 0.25.
- 블록 예산은 `k_cap`(64) 그대로라 프리필 속도가 유지된다.

## 실패한 시도 (재시도 금지)
- 라운드로빈 단독: 55k-75 단일 바늘 실패(k=128로 늘려도 동일). 점수순 단독: sp3 22/36으로 혼합(25/36)보다 낮음.
- `rad_alpha` 1.0(16/36)·0.5(부분 19/33)는 0.25보다 나쁨. 원인 규명 결과 바늘 블록은 대개 헤드 Top-8 경계 근처의 점수라 스케일이 큰 헤드를 반영해야 함.

## 다음 할 일
- 팀장 검수 후 `v2.1.1` 릴리스(main 병합, `/projects/DS_SM86` pull·rebuild).
- 잔여 부분 누락(`s3`, `s4-100k-sp3`)은 Dense도 만점이 아니므로 별도 분석 필요 시 `scripts/fa2_needle_bench.py prepare <dir> --seed N --spread3`로 재현.
