# HANDOFF (2026-12-24 · v2.1.4 패치 릴리스)

## 현재 상태
- `v2.1.4` 패치: 이슈 `#3` (`tokenizer.json` 경로 사전 토큰화 정규식 누락) 버그픽스 완료.
- `crates/ds-core/src/tokenizer.rs`: `extract_split_regex(pre_tokenizer)`로 `Sequence` 첫 `Split` 또는 단일 `Split`의 `pattern.Regex`를 추출. `\s+(?!\S)|\s+`는 기존 `muse_pretokenize` 꼬리 공백 분리로 처리하고 `muse_pattern`에 설정. 정규식 없는 JSON·일반 Split은 기존 폴백 유지. `ignore_merges` 완전 일치 토큰 우선도 함께 복원.
- 단위 테스트 2종 추가(Sequence/단일 Split 사전 토큰화, 정규식 없는 폴백).
- `Cargo.toml`/`Cargo.lock` 4크레이트 `2.1.4`, `CHANGELOG.md` `[2.1.4]`, `README.md` 버전·패치 요약 갱신.
- 로컬 `cargo test --workspace --offline --quiet`: **365 passed, 1 ignored, 경고 0**.
- 서버 `/projects/DS_SM86`: `main` ff 갱신 후 CPU 전용(`CUDA_VISIBLE_DEVICES=""`) `ds-server` 릴리스 빌드·경고 0.

## 확정된 결정
- SemVer 패치 규칙 `v2.1.3 → v2.1.4`. 외부 크레이트 추가 없음(`--offline` 유지).
- `pre_tokenizer` `Split` 정규식은 마지막 공백 전방 탐색 `\s+(?!\S)|\s+` 포함 시에만 `muse_pattern`으로 활성화(하위 호환).
- 작업 순서: `origin/main`(`ef32e20`) 기준 `fix/tokenizer-json-pretokenizer` → `main` fast-forward.
- GPU0/GPU1/`:8096`·docker·CUDA 커널 무접촉. 원본 `16이면`·기존 보존 브랜치 무접촉.

## 실측 — Before(`v2.1.3` `ef32e20`) vs After(`v2.1.4`) vs HF `tokenizers` 0.22.2
서버 CPU 전용, `Muse-Glimmer-1.5-30B-FITQ-t4/tokenizer.json`, `add_special_tokens=False`.

| 케이스 | 공식 HF | Before | After | After ID 일치 |
|---|---:|---:|---:|---|
| 들여쓴 파이썬 코드 | 200 | 230 | 200 | 100% (200/200) |
| 연속 줄바꿈 | 120 | 160 | 120 | 100% (120/120) |
| 기호 많은 코드 | 180 | 210 | 180 | 100% (180/180) |
| `snake_case` 이름 | 71 | 121 | 71 | 100% (71/71) |
| 한/영/탭 혼합 다중 턴 채팅 | 630 | 690 | 630 | 100% (630/630) |
| 대형 소스 `tokenizer.rs` 전체 | 17,349 | 21,423 | 17,349 | 100% (17,349/17,349) |

## 실패한 시도 (재시도 금지)
- Windows에서 생성한 테스트 케이스의 `\r\n`이 Rust 원문과 HF Python 텍스트 모드에서 다르게 읽혀 초기 비교 오차 발생 → 원격 케이스를 LF로 정규화 후 재측정(코드 문제 아님).

## 다음 할 일
- `v2.1.4` annotated 태그·GitHub Release 게시, 이슈 `#3` 답글 게시(제보자 확인 전 close 금지).
- 로컬 임시 worktree `C:\Users\ktit6\projects\DS_SM86_wt_v214`·브랜치 `fix/tokenizer-json-pretokenizer` 삭제.
