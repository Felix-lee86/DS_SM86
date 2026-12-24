# HANDOFF (2026-12-24 · v2.1.1 패치 릴리스)

## 현재 상태
- `release/v2.1.1`: `main`(v2.1.0) + `origin/feat/fa2-sparse-screen-fix`(346a985) 병합.
- FA2 스파스 스크리닝 4대 결함 수정 반영: `DS_FA2_RAD_ALPHA=0.25` 분리 누산, 워프별 Top-16 단일 패스 혼합 합집합, 패딩 행 `-inf` 가드, 마지막 그룹 꼬리 정렬 샘플링.
- 실측: 고난도 3바늘 `sp3` 36문항 `13/36 → 25/36`(Dense 27/36), `s2-100k-sp3` `0/3 → 3/3`, suite1 5/5 유지, SMEM `30,728 B`, `spill 0 B`.
- 상세: `docs/FA2_SPARSE_SCREEN_FIX_2026-12-24.md`.

## 확정된 결정
- 버전 규칙: 메이저 `X.0.0` / 마이너 `X.Y.0` / 패치 `X.Y.Z`(버그픽스·문제해결).
- `DS_FA2_SPARSE_TOPK=64` 스크리닝 선택은 혼합(점수순 절반 + 헤드 라운드로빈 절반 + 인접 ±1), `rad_alpha` 기본 0.25.
- 블록 예산 `k_cap`(=64) 유지로 프리필 속도 변화 ±1% 이내.

## 실패한 시도 (재시도 금지)
- 라운드로빈 단독: 55k-75 실패(k=128도 동일). 점수순 단독: sp3 22/36. `rad_alpha` 1.0=16/36, 0.5=19/33로 악화.

## 다음 할 일
- `v2.1.1` 버전관리(`Cargo.toml`/`Cargo.lock` 2.1.1, `CHANGELOG.md`, `README.md`) 및 로컬 테스트, `main` 병합·태그·Release, 서버 `/projects/DS_SM86` pull·rebuild.
- 잔여 부분 누락(`s3`, `s4-100k-sp3`)은 별도 분석 필요 시 `scripts/fa2_needle_bench.py prepare <dir> --seed N --spread3`로 재현.
