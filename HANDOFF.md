# HANDOFF (2026-12-24 · v2.1.0 마이너 릴리스 발행)

## 현재 상태
- `main`에 `v2.1.0` 릴리스 반영: `Cargo.toml` 워크스페이스 `2.1.0`(crates 전체 `version.workspace = true`), `Cargo.lock` 정렬.
- `CHANGELOG.md` 신설(Keep a Changelog + SemVer 메이저/마이너/패치 규칙, `[2.1.0] - 2026-12-24` 및 `[2.0.0] - 2026-12-23`).
- `README.md` 상단 `(9개 cubin / 132함수 전원 spill 0 B)`, 현재 버전·CHANGELOG 링크·버전관리 기준, `v2.1.0 주요 업데이트` 및 55K/100K/57K/1K 실측 요약표 반영.
- 로컬 `cargo test --workspace --offline --quiet`: **358 PASS, 1 ignored, 경고 0**. 코드·커널 로직 무변경.
- Git: annotated 태그 `v2.1.0`, `origin/main`·`origin/v2.1.0` 푸시 및 GitHub Release `v2.1.0` 생성.

## 확정된 결정
- 버전 규칙: 메이저 `X.0.0`(아키텍처·양자화 포맷·API 세대 전환) / 마이너 `X.Y.0`(하위 호환 신규 기능·성능 트랙) / 패치 `X.Y.Z`(버그픽스·문제해결).
- `DS_FA2_SPARSE_TOPK=0`과 `DS_NEAR_SPARSE=1` 독립 사용. 서버 `/projects/DS_SM86`는 워커40 베이스라인 측정 중이므로 미접촉(`v2.1.1` 리빌드 시 함께 `git pull`).

## 실패한 시도 및 한계
- `DS_FA2_SPARSE_TOPK=64` 장문 스파스 프리필의 중간 바늘 누락은 미해결(패치 `v2.1.1`에서 수정 예정).

## 다음 할 일
- `v2.1.1`: `DS_FA2_SPARSE_TOPK=64` 장문 스파스 프리필 중간 바늘 누락 수정 후 패치 릴리스.
- 서버 `/projects/DS_SM86` 동기화·리빌드는 워커40 측정 종료 후 진행.
- 분석 참고: `crates/ds-cuda/src/muse_gpu_exec.rs`, `crates/ds-models/src/engine.rs`.
