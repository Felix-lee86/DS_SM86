# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷 (2026-12-27)

## 1. 현재 상태
- **완료:** `v3.0.0` FITQ 2.0 16종 통합 엔진 완성 및 공식 3티어 실측 전량 PASS (RTX 3090 290W, 17 cubin / 500+함수 `spill 0 B`, release 경고 `0`, `cargo test --workspace` 509 PASS / 0 FAIL).
  - `Muse-Glimmer-1.5-30B-FITQ2-3.8bpw` Modal H100 표준 풀품질 변환·HF 공개(`felix86lee/Muse-Glimmer-1.5-30B-FITQ2-3.8bpw`, KL `0.0117`, Top-1 `96.83%`, ΔPPL `+0.517%`)·서버 반입 완료.
  - `Muse 3.8bpw` 24GB: 공식 **7/7 ALL PASS**(Quality 한자0/반복0/JSON 5/5, NIAH 32K/64K 3/3, Tools 4/4, SpeedBench 12/12, 최대 `506.7 t/s`), AR **`45.88 t/s`**(`21.79 ms`), Spec **`28.23~28.60 ms`**, `AR==Spec` 4/4, 32K PF `3,048 t/s`, 32K Prefix `76.1 ms`, `fq6` Zero-VRAM 비전 `512² 0.998s / FHD 2.869s (+0 B)`.
  - `Muse 3.8bpw` 16GB 확장(`DS_VRAM_BUDGET_MIB=15360 DS_EMBED_ON_HOST=1 DS_FITQ_PREFILL_ROWS=1024`): VRAM `14.85 GiB`, `128K`, SVD+비전 ON PASS.
  - `Qwen4 3.75bpw` 동일 최종 바이너리 회귀 0 PASS: AR `142.3 t/s`, Spec `462.9 t/s`, 16K PF `7,180 t/s`, `AR==Spec` 4/4, 비전 `0.334s (+0 B)`.
  - `v3.0.0` 공식 문서(`README.md`, `CHANGELOG.md`, `docs/USER_CASES.md`, `docs/RELEASE_QA_v3.0.0.md`, 세로형 PNG `docs/BENCHMARK_v3.0.0_2026-12-27.png`) 및 `POSTMORTEM.md` C10~C12 완료.
- **진행 중:** `[H-1]` HF `Muse 3.8bpw` `lmhead_svd512.bin` 업로드 및 카드 갱신 → 완료 직후 `main` 병합·`v3.0.0` 태그·`/projects/DS_SM86` 정식 배포.

## 2. 확정된 결정
- `Muse 3.8bpw` `m16_fused` (`M=1..16` 공용, 전치 MMA 셔플 0, Gate/Up `S=1`, `CTAS=246`) + `plain8_lmhead_m16` (`1.58 ms`) + `lmhead_svd512` (`rot_in=128`) 확정.
- `Qwen4 3.75/1.75bpw` 재변환 불필요(Modal 잔여 크레딧 `~$21`은 `Hy4.1-flash` 등 신규 모델용 보존; 차기 Modal 기본값 `H100:2 / RAM 64G / Disk 350G / CPU 8 / eval_after=False`).
- 워커 정책: Pi는 `deepseek-v4.1-flash`만(`opencode-go`/`opencode-go-2` 균등 배분), Gemini Neon 워커 금지, 장시간 실행은 독립(`detached`) 워커 위임.
- 공개 문서·PNG·Q&A는 돌쇠엔진 단독 실측만, PNG 세로형, SpeedBench 8분야 개별 수치 전부 명시.

## 3. 실패한 시도 (재시도 금지)
- `fitq2_pf_dense_packed` (ALU 32배 중복), `fitq2_pf_dense_m128` (스필 32B·무이득), `m16` `mma(A=W,B=Act)` 셔플 4회 + `CTAS=656` 과분할, `fitq2_sm86.cuh` 공용 `S=6` 분기(`q4_grouped` 스필). 상세: `docs/POSTMORTEM.md` C1~C12.
- 로컬 `DS_SM86` untracked 파일 `16이면` 절대 추가/삭제/수정 금지.

## 4. 다음 할 일
1. `[H-1]` 완료 확인·아카이브 → 임시 워크트리 2개(`DS_SM86-fitq2-pf8k`, `DS_SM86-muse-perf`) 정리.
2. `feat/fitq2-engine` → `main` 병합, `v3.0.0` 태그·GitHub 릴리스, 정식 `/projects/DS_SM86` pull·빌드·헬스 체크 및 `/projects/scratch/ds_opt_build` 정리.
3. (`v3.0.0` 이후) `Hy4.1-flash` 조사 및 돌쇠엔진 구동 설계(Hot-Expert LRU + CPU AVX2/AVX-512 하이브리드 MoE + Gated MLA + Engram NVMe mmap + 내장 DFly).
