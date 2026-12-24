# HANDOFF (2026-12-24 · v2.1.2 패치 릴리스)

## 현재 상태
- `v2.1.2` 패치 준비: `DS_DEFAULT_MAX_TOKENS` 기본 `4096 → 8192`, 내장 UI `Max Tokens` 기본 `2048 → 8192`.
- `ui/index.html`: 설정 드로어 토글(`#settings-toggle`, 초기 닫힘)·초기화(`#reset-settings`)·추천 칩(`#chips`)·스크롤 점프(`#jump`) 리스너/CSS 복구, `XHigh` 버튼 추가, `finish_reason: "length"` 경고 배지·추론 중단 안내 표시, `node --check` PASS.
- `Cargo.toml`/`Cargo.lock` 워크스페이스 4크레이트 `2.1.2`, `CHANGELOG.md` `[2.1.2]` 섹션·`README.md` 버전/환경변수/패치 요약 갱신.
- 단위 테스트 `ui_defaults_and_interaction_listeners_v212` 추가.

## 확정된 결정
- `high` 추론 시 코딩 질문이 `max_tokens=2048`에서 `finish_reason=length, content 0자`로 끝나던 문제를 기본값 `8192` 상향으로 해소(동일 질문 `8192`에서 `stop`, `3,252 tok`, 본문 `4,351자`).
- `DESIGN_v2.0.MD`는 본 레포에 없어 `docs/DESIGN_SPEC.md`를 설계 문서로 사용.
- CUDA 커널 무변경이므로 서버는 `ds-server` 오프라인 릴리스 빌드만 수행, 라이브 `:8096` 컨테이너·GPU 무접촉.

## 실패한 시도 (재시도 금지)
- 원본 레포 `16이면`(untracked)·기존 보존 브랜치는 미접촉.
- `ds-models` `try_push_microbench_10k_under_10us_each`는 타이밍 민감 테스트로 1회 실패 후 단독 재실행 PASS(변경 범위 외).

## 다음 할 일
- 로컬 전량 테스트 PASS 후 `fix/ui-max-tokens-8192` → `main` ff-only 병합, annotated 태그 `v2.1.2` 푸시, GitHub Release 게시.
- 서버 `/projects/DS_SM86` `git pull --ff-only` + `cargo build --offline --release -p ds-server` (경고 0 확인).
- worktree `DS_SM86_wt_v212`·임시 브랜치 정리 후 팀장(`063caff0-2e12-439b-a760-5a40f10f5ef8`) 보고.
