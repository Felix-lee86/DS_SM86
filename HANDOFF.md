# HANDOFF — DS_SM86 (Qwen4 v2.2.0 최종 실측 완료 · 릴리스 결정 대기)
갱신: 2026-12-25 23:02 KST

## 1. 현재 상태
- **완료:** Qwen4 근본 디코드·프리필 최적화 + O(1) 장문 QSA FP16 TC(`a7d2ab5`) + **프리필 HC `up+mix` 단일 커널 융합(`pf_hc_up_mix_i8`, `gate_rot` 21.5 GB/청크 제거) + `norm_rht H_2⊗H_16` (`6ce938b`)** + Muse `/health` 정합성 수정 전 게이트 완료.
- **최종 1차 실측 (`6ce938b`, RTX 3090 `290 W`, `512K INT8 + M=4096 + DFlash2 + 116 MiB Prefix`):**
  - **프리필 최종:** 풀 32K `8,091 → 8,364.3 tok/s (+3.4%)`, `hc` 단독 `26.4 → 22.7 µs/tok (-13.9%)`, **Hard 128K `7,611 → 7,821.6 tok/s` (`TTFT 17.41 s`, `-488 ms`, TF `~7,520` +4.0% 완승, Seppia `~8,100`과 단 3.4%차!)**, NIAH `128K 8,208` / `256K 7,989` (Dec `327~336`, TF +6.1% 완승) / `500K(490K tok) 6,435` (Dec `232.1`), 전부 **3/3 PASS**.
  - **디코드 최종:** `verify_m8 9.270 ms (-19.2%)`, 2K(`13.25ms`, `305.3`)→135K(`13.61ms`, `317.7`) O(1) 장문 디코드(`+0.36ms`), 고정 `T=0` 산문 `140.4`/코드 `313.8`/JSON `420.7` (코드·JSON TF/Seppia 압승).
  - **품질·격리:** `qwen4_*` 전 함수 `0 B spill` (`qwen4_prefill_sm86` 90함수 포함), `qwen4_qsa_check` `cos≥0.999994`, Qwen4/Muse `AR==Spec` 3/3 PASS, Muse 15K NIAH 3/3 + `/health spec_decode` OFF/ON PASS, 로컬 464 PASS, 금지 파일 diff 0줄, 피크 VRAM `22,921 MiB`.
- **정리 완료:** 서버 임시 worktree·산출물 삭제, `ds-server` 0개, GPU0 `370 MiB`(`wgp.py`만)·`290 W`, GPU1 무접촉, `/projects/DS_SM86` (`main` `df4ce5e`) 무수정.
- **대기:** 대표님 **`v2.2.0` 정식 릴리스 Go** 최종 결정 대기.

## 2. 확정된 결정
- 프리필 HC: `pf_hc_up_mix_i8` (`PF_HC_UP_FUSE=1` 기본 ON, Plain8 `[8192,256]` 직결, SMEM 24.1 KiB) + `pf_rot_in2048_i8_2k` + `pf_hc_norm_rht_i8_512` `H_2⊗H_16`.
- 디코드 QSA: `qwen4_qsa_score_tc_f16` (1회 `blkk` 공유 `8×↓`) + 2패스 `qwen4_qsa_select_f16`.
- 철벽 격리: `main` (`df4ce5e`), untracked `16이면`, 기존 Muse `.cu` 9개, `cublas_bf16.rs`, `Cargo.toml/lock` diff 0줄 유지.

## 3. 실패한 시도 (재시도 금지)
- Pruned Unembed 2/3-bit Cauchy-Schwarz / Step 3B Dense Packed TC / `Q4_TC_LO_MOE=0` / `HC_UP64`·`dn_w1` / `lm_head_kg hi-only`(12 B spill) / `SHORT_PREFILL_MAX=16` / `M=6144/7168` / `DS_PREUNPACK_DENSE`.

## 4. 다음 할 일
- 대표님 `v2.2.0` 릴리스 승인 시:
  1. `feat/qwen4-phase2` + `feat/dolsoe-eval-suite` → `main` 병합, `Cargo.toml` `2.2.0` 범프, GitHub `v2.2.0` 태그·릴리스 푸시.
  2. 서버 `/projects/DS_SM86` pull + cubin·release 빌드 + `lineups.json` Qwen4 돌쇠엔진 등록.
- 경로: `C:\Users\ktit6\projects\DS_SM86-qwen4-2b`, PNG `docs/BENCHMARK_QWEN4_v2.2.0_2026-12-25.png`.
