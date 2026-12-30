# HANDOFF — DS_SM86 v3.3.0 릴리즈 스냅샷 (2026-12-30)

## 현재 상태
- `main` = v3.3.0 (PR #4·#5·#7·#8·#9 원저자 커밋 `d2cd484` 위에 릴리즈 커밋). 로컬 브랜치는 `main` 단독.
- 서버 `/projects/scratch/ds_hy41_build/pr_rebase`에서 `cargo test --workspace --offline` 고유 763 PASS 검증, `.cu` 변경 0줄.
- 문서: README / AGENTS.md / CHANGELOG / docs/RELEASE_QA_v3.3.0.md / 성적표 PNG(3200x2320) 반영.

## 확정된 결정
- v3.3.0 핵심: Muse 12GB 원클릭(2.45bpw) · 2장 PP · PR #4/#5/#7/#8/#9 통합.
- PR #6은 v3.2.0 능동 Far Pinned RAM KV(`SlotPtrs`)·`prefix_shared.rs`와 중복되어 보류·close.
- HF 4개 레포(Muse 2.45/3.8, Qwen4 1.75/3.75) PNG 교체, 드래프터 링크는 `felix86lee/...DFlash2-FITQ-t2`(원출처 `pora1245`).

## 실패한 시도
- Muse FITQ2 3.8bpw 변환본이 int8row embed 미지원으로 기동 차단(별도 트랙, 재시도 금지 전 원인 확인).

## 다음 할 일
- Muse int8row embed 지원 여부 검토 (`crates/ds-models`), 릴리즈 이후 이슈 모니터링.
- 금지: 루트 `16이면` 파일·`scripts/**/__pycache__` 커밋.
