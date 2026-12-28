# HANDOFF — Hy4.1-flash SM86 & Qwen4 최적화 (2026-12-28 11:35 KST)

## 1. 현재 상태
- **완료(로컬 `feat/hy41-flash`, 0 warn / 0 spill / 0 LDL·STL / workspace 566/566 PASS, GPU0 `1 MiB` 클린):**
  - **Hy4.1 `[H4-DFLY-FIX]`(이번 커밋 — DFly2.1 공식 골든 27/27 일치 + 결함 2건 수정 + sync 축소):**
    - Tencent/AngelSpec 공식 리포 + Python FP32 참조 골든 6라운드 대조: `hf cos≥0.99997`, `low cos 1.0`, `conf 오차 <1e-6`, `top1 27/27` 일치 → 드래프터 수식·수락률 자체 정상(`cacc s0..s3 0.76/0.71/0.73/0.79`, `fix:4 tok/rnd 2.95`).
    - 결함① 수정: `dyn K`를 공식 정의대로 누적곱 `Π conf < floor` 절단으로 교체(`r=4 dyn`: `tok/rnd +11%`, `40.5→43.5 t/s`).
    - 결함② 수정: `pos≥2048` Index Share `sel(a-1) 511풀 + [pool(a-1)..p]` 연속 꼬리 복원 → **2.5K 롱 프롬프트 `fix:2 2.25→2.52 (+12%)`, `fix:4 2.86→3.15 (+10%)`, `ar_prefix 64/64`**.
    - sync `2+2k → k`회 정리(비트 동일): `r=4 fix:2` **`46.93 → 48.17 tok/s`**. `ar_prefix` 분기는 손실형 CPU Q5 티어(89% lossy) 원인으로 확정(`FAST_FMT=off`에서 `fix:2` 5/5 100% 일치).
  - **1차 진단·설계 완료(`[H4-DIAG]`, `[H4-DMA-PLAN]`, `[DSPINE-SURVEY]`):**
    - 무손실 프리필 8K `moe 54.87s(off) / 76.77s(q5)` 진짜 범인 확정: `pf_pass` 12.6× 가중치·연산 재독 + `H2D` `compute stream` 직렬화(`bus_host 3.51 GB/s`) + `q5` 프리필 CPU 강제 고정(`cpu 75.65s`).
    - Zero-Copy `MAP_PRIVATE RW` 피닝 68 GiB `rc=0` / `11.5 GB/s` 실측(단 82s + 68 GiB 고정 → 프리필은 `copy_st` 분리+grouped MoE로 82s 없이 11.45 GB/s 포화 우선).
    - `tencent/dspine`: `Qwen4-35B-A3B-DSpine2-b8`(561M) 공개 가중치 100% 호환(장문 2K+ 붕괴 해소, MAL +35%); Hy4.1은 아키텍처 불일치로 가중치 불가(무손실 rejection·융합 패턴만 차용).
- **진행 중:** `[H4-S13-PFMOE]` (`codex/gpt-6.3-astra high`, detached) — 무손실 프리필 `bus_host 3.51 → 11+ GB/s` (`pf_pass` grouped MoE + `copy_st` DMA 겹침 + 영속 복사 풀 + `q5` 해제 → 무손실 2K/8K `250~400+ t/s`).

## 2. 확정된 결정
- **커널 분기·실행 원칙:** 포맷 디코드 공용 유지, 모델별 구조는 전용 분리; 수평(독립 갈래 병렬) + 수직(0 spill 1틀 융합); 물리 한계 vs 구조 문제 1차 실측 구분; 무손실(`r=16`) 최우선.
- `/projects/DS_SM86`, GPU1(`dolsoe-gpu1`), 로컬 `16이면` 절대 무접촉.

## 3. 실패한 시도 (재시도 금지)
- Hy4.1: SVD, Q2~Q4 CPU 재양자화, `PROT_READ+READ_ONLY` 피닝(801), LFU, `HY41_PROTECT_LRU=1`, `HY41_PROMOTE_DURING_DECODE=0`, `A2/A0`, MLA 3커널 분할, `plain8_gemv_partial` 8레인 셔플, `HY41_PLAIN8_MMA=1`, MLA `launch_bounds(256,2)`, `MemAvailable` 98% 가드, 플랫 VRAM safety 320 MiB.
- Qwen4: side-stream 직렬화, `b64→b16x`, 2CTA/SM.

## 4. 다음 할 일
1. **`[H4-S13-PFMOE]` (실행 중, Codex GPT-6.3 Astra):** 무손실 프리필 grouped MoE + `copy_st` DMA 겹침 + `q5` 해제(`116~126 → 250~400+ t/s`).
2. **`[H4-S14-FUSE]` (직후 투입):** Hy4.1 전용 GPU 수평(어텐션 4갈래·MoE 3갈래 multi-stream) + 수직(4개 틀 융합, -378커널) → 무손실 AR **`21.0 → 24~27+ t/s`** (3060×2대 Basalt `22.1` 순수 AR로 추월).
3. **8K `attn_route` (`MLA sparse 367ms` + `idx_score_select 161ms`) 타격** + **`Qwen4 DSpine2` SM86 손익분기 실측**.
