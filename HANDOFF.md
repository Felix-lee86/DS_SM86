# HANDOFF (2026-12-24 · v2.1.1 패치 릴리스 완료)

## 현재 상태
- `v2.1.1` 패치 릴리스 발행: `feat/fa2-sparse-screen-fix`(346a985)를 `main`(v2.1.0)에 병합, SemVer 패치 버전 적용(`Cargo.toml`/`Cargo.lock` 워크스페이스 4크레이트 `2.1.1`).
- `CHANGELOG.md` `[2.1.1] - 2026-12-24 (패치 업데이트 — 버그픽스·문제해결)` 추가, `[2.1.0]` 알려진 이슈는 `v2.1.1`에서 해결됨으로 갱신.
- `README.md` 현재 버전 `v2.1.1`, `v2.1.1 패치 요약`(스파스 프리필 바늘 누락 `13/36 → 25/36` 및 상세 문서 링크), `DS_FA2_RAD_ALPHA` 환경변수 반영.
- 로컬 `cargo test --workspace --offline --quiet`: **360 PASS, 1 ignored, 경고 0**.
- Git: annotated 태그 `v2.1.1` 푸시, GitHub Release `v2.1.1` 게시, `main` HEAD 반영.
- 서버 `/projects/DS_SM86`: `main` 동기화 후 cubin 9개/132함수 `spill 0 B`, `ds-server` 오프라인 릴리스 빌드 경고 0 (GPU 미사용, 기동 없음).

## 확정된 결정
- 버전 규칙: 메이저 `X.0.0`/마이너 `X.Y.0`/패치 `X.Y.Z`(버그픽스·문제해결). `v2.1.0`은 기능·성능 트랙, `v2.1.1`은 FA2 스파스 프리필 버그픽스.
- 스크리닝 선택: 혼합(점수순 절반 + 헤드 라운드로빈 절반 + 1위 인접 `±1`), `DS_FA2_RAD_ALPHA` 기본 `0.25`(0.0~2.0), `k_cap`=64 유지.

## 실패한 시도 (재시도 금지)
- 라운드로빈 단독(55k-75 실패, k=128도 동일), 점수순 단독(sp3 22/36), `rad_alpha` 1.0(16/36)·0.5(19/33)는 악화.
- 원본 레포 `16이면`(untracked)·기존 보존 브랜치는 미접촉; `ds-server` 기동/GPU 테스트는 하지 않음.

## 다음 할 일
- 잔여 부분 누락(`s3`, `s4-100k-sp3`)은 Dense도 만점이 아니므로 별도 분석 필요 시 `scripts/fa2_needle_bench.py prepare <dir> --seed N --spread3`로 재현.
- 상세 실측·결함 표: `docs/FA2_SPARSE_SCREEN_FIX_2026-12-24.md`.
