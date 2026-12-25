# HANDOFF — DS_SM86 (Qwen4 v2.2.0 릴리스 직전 전 게이트 완료)
갱신: 2026-12-25 22:31 KST

## 1. 현재 상태
- **완료:** Qwen4 근본 디코드·프리필 최적화 + **장문 디코드 QSA FP16 TC (`qwen4_qsa_score_tc_f16` `blkk` 1회 공유 `8×↓` + 2패스 `qwen4_qsa_select_f16`) + Muse `/health` `spec_decode` 정합성 수정** 전 게이트 완료 (`feat/qwen4-phase2` `a7d2ab5` + 문서/PNG 커밋).
- **최종 1차 실측 (`a7d2ab5`, RTX 3090 `290 W`, `512K INT8 + M=4096 + DFlash2 + 116 MiB Prefix`):**
  - `verify_m8`: `11.29 → 9.270 ms` (`-19.2%`), `qwen4_qsa_score_tc_f16` `0 B spill (79 regs, 8.7 KiB smem)`, 전체 `qwen4_*` **311함수 전원 `0 B spill`**, 로컬 464 PASS, 금지 파일 diff 0줄.
  - **O(1) 장문 디코드 입증 (`qwen4_qsa_check` CPU 참조 `cos ≥ 0.999994` PASS):** 2K(`1,664` tok) `13.25 ms/rnd (305.3 tok/s)` vs 135K(`133,454` tok) `13.61 ms/rnd (317.7 tok/s)` — 컨텍스트 80배 증가에도 오버헤드 단 `+0.36 ms`.
  - **NIAH 3바늘 전부 3/3 PASS:** `32K 8,064 (Dec 257.2)` / `128K 8,133 (Dec 204.7, TF 추월)` / `256K 7,918 (Dec 335.6, +64.2% · TF 1.61× · Seppia 역전!)` / `500K(490,002 tok) 6,435 (Dec 232.1 tok/s)`, 피크 VRAM `22,921 MiB`.
  - **SpeedBench Standard 2K Prefill `8,539~8,771`**(TF 전 8분야 완승), Hard 128K `7,619` (TF 추월), 고정 `T=0` 256tok 산문 `140.4`/코드 `313.8`/JSON `420.7` (코드·JSON TF/Seppia 압승).
  - **정합성·회귀 0:** Qwen4 `AR==Spec` 3/3 PASS, Muse `/health` `spec_decode` OFF(`false`)/ON(`true`) PASS, Muse 15K NIAH 3/3 (`5.06s`) + `AR==Spec` 3/3 전체 일치 PASS.
- **정리 완료:** 서버 `/tmp/ds86-q4-qsa` 등 임시물 전량 삭제, GPU0 우리 프로세스 0개(`wgp.py`만 370 MiB)·290W, GPU1 무접촉, `/projects/DS_SM86` (`main` `df4ce5e`) 무수정.
- **대기:** 대표님 최종 승인 즉시 **`v2.2.0` 정식 릴리스** 집행.

## 2. 확정된 결정
- 디코드 QSA: `qwen4_qsa_score_tc_f16` (SMEM `32×136` halves, `blkk` 1회 공유) + 2패스 `qwen4_qsa_select_f16` (16B 정렬 `uint4` 로드).
- Muse `spec_decode_active()`: `spec_decode_enabled() && state.dflash.is_some()` 엄격 일치.
- 철벽 격리: `main` (`df4ce5e`), untracked `16이면`, 기존 Muse `.cu` 9개, `cublas_bf16.rs`, `Cargo.toml/lock` diff 0줄 유지.

## 3. 실패한 시도 (재시도 금지)
- Pruned Unembed 2/3-bit Cauchy-Schwarz / Step 3B Dense Packed TC / `Q4_TC_LO_MOE=0` / `HC_UP64`·`dn_w1` / `lm_head_kg hi-only`(12 B spill) / `SHORT_PREFILL_MAX=16` / `M=6144/7168` / `DS_PREUNPACK_DENSE`.

## 4. 다음 할 일
- 대표님 `v2.2.0` 릴리스 승인 시:
  1. `feat/qwen4-phase2` + `feat/dolsoe-eval-suite` → `main` 병합, `Cargo.toml` `2.2.0` 범프, GitHub `v2.2.0` 태그·릴리스 푸시.
  2. 서버 `/projects/DS_SM86` pull + cubin·release 빌드 + `lineups.json` Qwen4 돌쇠엔진 등록.
- 경로: `C:\Users\ktit6\projects\DS_SM86-qwen4-2b`, PNG `docs/BENCHMARK_QWEN4_v2.2.0_2026-12-25.png`.
