# HANDOFF — DS_SM86 (Qwen4 v2.2.0 릴리스 최종 게이트 완료)
갱신: 2026-12-25 21:46 KST

## 1. 현재 상태
- **완료:** Qwen4 근본 디코드·프리필 최적화(Step 2-R + Step 3A HC 3대 융합 + Step 3D 병렬 Top-K/FP32 `sample_cond` + Step 4 `ADAPT_DOWN 0.35`·4-정렬 Prefix 풀청크·불필요 D2H 제거) 및 전체 최종 게이트 완료 (`feat/qwen4-phase2` `95f1cc0` + 문서/PNG 갱신 커밋).
- **최종 1차 실측 (`95f1cc0`/`4dfffeb`, RTX 3090 `290 W`, `512K INT8 + M=4096 + DFlash2 + 116 MiB Prefix`):**
  - `verify_m8`: `11.29 → 9.270 ms` (`-19.2%`), `qwen4_*` 222함수 전원 `0 B stack / 0 B spill`, 로컬 464 PASS, 금지 파일 diff 0줄.
  - SpeedBench Standard 2K Prefill **`8,539~8,771 tok/s`** (동일 모델 TensorFold 전 8분야 완승), Hard 128K **`7,618.8 tok/s` / Decode `183.6 tok/s`** (`2.32×`, TF 추월).
  - SpeedBench 8분야 Think ON Decode: `prose 221.3 / code 252.2(시드2 366.8) / json 242.0(267.4) / random 162.9 / literature 169.5(206.2) / pattern 260.7 / math 363.1(397.0) / reasoning 411.9` (prose·pattern·reasoning 등 TF 추월).
  - 고정 `T=0` 256tok: 산문 `140.4` / 코드 `313.8` / JSON `420.7 tok/s` (코드·JSON TF/Seppia 압도). NIAH 32K/128K/256K/500K 전부 **3/3 PASS** (`7,456 / 7,977 / 7,766 / 6,328 tok/s`).
  - `AR==Spec` 3/3 일치, 3턴 Prefix HIT(`0→944→996`), 피크 VRAM `22,855~22,963 MiB` (`≤23 GiB`).
  - **Muse-Glimmer 회귀 0 PASS**: 15K NIAH `3/3 (5.06s)`, `AR==Spec 3/3` 전체 바이트 일치, 피크 `22,901 MiB`.
- **정리 완료:** 서버 `/tmp/ds86-q4-work`·`/tmp/q4-*`·`/tmp/muse_reg_*` 삭제, GPU0 우리 프로세스 0개(`wgp.py`만 370 MiB)·290W, GPU1 무접촉, `/projects/DS_SM86` (`main` `df4ce5e`) 무수정.
- **대기:** 대표님 최종 검토 및 **`v2.2.0` 정식 릴리스 승인** 대기.

## 2. 확정된 결정
- `verify_m8`: `Q4_TC_LO_MOE=1` 유지, `gu_nw=4, dn_nw=2` 1등 확정, `QWEN4_SHORT_PREFILL_MAX=64` 유지, `ADAPT_DOWN_AVG=0.35 / ADAPT_UP_AVG=0.55`.
- Qwen4 기본 프로파일: 24GB Linux `ctx=512K`+`INT8 KV`+`Prefix 116 MiB`, Windows WDDM `256K` 자동 하향, `model.fitq` `"model_type"` 기반 자동 분기.
- 철벽 격리: `main` (`df4ce5e`), untracked `16이면`, 기존 Muse `.cu` 9개, `cublas_bf16.rs`, `Cargo.toml/lock` diff 0줄 유지.

## 3. 실패한 시도 (재시도 금지)
- Pruned Unembed 2/3-bit Cauchy-Schwarz(2048D 99.9% 생존, `+4.1~5.7 ms` 역행) / Step 3B Dense Packed TC(`+1.678 ms`·ko 불일치) / Step 3C `Q4_TC_LO_MOE=0`(code 불일치) / `HC_UP64`·`dn_w1` / `lm_head_kg hi-only`(12 B spill) / `SHORT_PREFILL_MAX=16`(Baseline `+13 ms`) / `M=6144/7168` / `DS_PREUNPACK_DENSE`.

## 4. 다음 할 일
- 대표님 `v2.2.0` 승인 시:
  1. `feat/qwen4-phase2` + `feat/dolsoe-eval-suite` → `main` 병합, `Cargo.toml` `2.2.0` 범프, GitHub `v2.2.0` 태그·릴리스 푸시.
  2. 서버 `/projects/DS_SM86` pull + cubin·release 빌드 + `lineups.json` Qwen4 돌쇠엔진 등록.
- 경로: 로컬 worktree `C:\Users\ktit6\projects\DS_SM86-qwen4-2b`, PNG `docs/BENCHMARK_QWEN4_v2.2.0_2026-12-25.png`.
