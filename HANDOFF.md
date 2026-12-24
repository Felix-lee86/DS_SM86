# HANDOFF — 2026-12-25 (`feat/qwen4-phase2` Phase 2C-2A: Qwen4 6대 축·SpeedBench 실기 + Muse 회귀 0)

## 1. 현재 상태
- **브랜치:** `feat/qwen4-phase2` (`origin/main` v2.1.5 병합 커밋 `f414219` + 2C-2A 리포트).
- **Muse 회귀 0 (After 6/6 PASS):** 브랜치가 v2.1.3 분기라 누락됐던 v2.1.4/v2.1.5(`5250de7`·`63432c0`·`956077f`·`df4ce5e`)를 `origin/main` 병합으로 복구.
  - Muse: health/integrity/tokenizer/tools/quality/niah **전부 PASS**, SpeedBench **PASS** (8분야 개별: prose 550.50/code 566.85/json 525.44/random 536.61/literature 506.61/pattern 554.32/math 462.27/reasoning 512.27 tok/s), Hard decode 122.15/prefill 38,331.77 tok/s/TTFT 6,440 ms, 고정12 12/12, AR==Spec 3/3 100% 일치, 피크 VRAM 22,875 MiB.
- **Qwen4 (After):** health/integrity/tokenizer/tools/niah **PASS**, SpeedBench **PASS** (8분야 개별: prose 107.91/code 155.65/json 136.83/random 88.62/literature 114.23/pattern 153.08/math 100.52/reasoning 165.36 tok/s), Hard decode 79.14/prefill 5,264.17 tok/s/TTFT 26,690 ms, 고정12 12/12, AR==Spec 3/3 100% 일치, 피크 VRAM 22,951 MiB.
  - 잔여 `quality FAIL`은 엔진 결함이 아닌 모델 문체·스위트 엄격 기준: ko5 `訓民正音` 한자 4자, ko10 512토큰 상한, ko10 마크다운 표 구분선 `--------` 8-gram 반복 오탐.
- **빌드/테스트:** 로컬 `cargo test --workspace --offline --quiet` PASS(경고 0), 서버 cubin 14/함수 357/spill 0, 서버 release 빌드 경고 0.
- **금지 파일 diff:** 기존 `.cu` 9개·`cublas_bf16.rs`·`Cargo.toml`·`Cargo.lock` `origin/main` 대비 0줄.
- 상세: `reports/2026-12-25-qwen4-eval-muse-regression-2c2a.md`.

## 2. 확정된 결정
- Muse 회귀 복구는 `origin/main` v2.1.5 병합으로 처리(개별 cherry-pick 대신).
- `tokenizer.rs`: Muse `muse_pattern`과 Qwen4 `qwen4_pattern` 공존, Qwen4 검출 시 `muse_pattern=None`.
- `/health draft_svd`: Muse는 SVD LM-Head 적재, Qwen4는 DFlash2 드래프터 활성(`spec_decode`) 기준.
- `engine.rs` Qwen4 GPU 완료 경로는 Muse EOM 재시도 루프보다 먼저 분기.

## 3. 실패한 시도 (재시도 금지)
- 없음(이번 라운드 신규 실패 없음). 이전 라운드 실패는 2B-5B HANDOFF 참고.

## 4. 다음 할 일
1. 평가 스위트(`feat/dolsoe-eval-suite`) 품질 반복 판정에서 마크다운 표 구분선 오탐 제거 검토.
2. Qwen4 품질 항목(한자 병기 4자·장문 512토큰 종료)은 모델 특성으로 기록 — 릴리스 판단 시 참고.
3. v2.2.0 릴리스 준비(버전 범프/CHANGELOG/전체 회귀).
