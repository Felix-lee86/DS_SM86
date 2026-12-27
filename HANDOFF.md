# HANDOFF — Hy4.1-flash SM86 & Qwen4 최적화 (2026-12-28 04:20 KST)

## 1. 현재 상태
- **완료(로컬 `feat/hy41-flash`, 0 warn / 0 spill / 0 LDL·STL / workspace 565/565 PASS, GPU0 `1 MiB` 클린):**
  - **Hy4.1 실탄①~⑥**(`a6d6194`~`2ad7d44`): `B1` 프리필 **512 `392.5` / 2K `368.6` / 8K `315.7 t/s`** (`r=4` `170.2/166.4/151.4`, 무손실 `94.7/89.4/84.1`).
  - **Qwen4 `[Q4-S1]`**(`ee22f6f`): `hc_mid→hc_up_mix` 융합(-80커널, 비트 동일) AR 3.75bpw `140.8→142.5`, 1.75bpw `154.4→156.7 t/s` (`nsys`: 그래프 유휴 0.046ms, 실제 병목은 저그리드 GEMV/HC 효율 30% + 3090 290W 파워캡).
  - **Hy4.1 `[H4-S8-MG]`(이번 커밋 — `M=2..8` CUDA Graph 확장, `hy41_exec.rs` 단독):**
    - `GRAPH_MAX_M=8`, `(layer, M, defer)` 그래프 캐시, `pos_cur` 16행 4B×M D2D, `attn_graph_multi` 신설.
    - `VRAM-Only` verify `fix:2 / fix:4`: `24.08/28.81 → 22.97/27.62 ms (-4.5%)`, **AR==Spec 64/64 & 128/128 100% 비트 일치**, `golden AR diff=0/483328` PASS, 프리필 회귀 0.
    - **`4.0 bpw` 디코드 (`r=4, δ=0.02, q5, auto`, 5프롬프트):** `K=2 (M=3)` **`39.88~40.78 tok/s`** (`54.76 ms/rnd`, `verify 50.95 ms`; AR `34.30 t/s` 대비 +19%), `K=3` `39.88 t/s`, `K=4` `38.42 t/s`.
    - 실측 확정: `verify 50.95 ms` = GPU `22.97 ms` + Cold CPU/PCIe `27.98 ms`; `bf16_w1_m4`(2.87ms)는 DFly 드래프터 BF16 1.48GB(515GB/s)라 수정 불요.
- **진행 중:** `[H4-S9-PF2]` (Opus 5.5 high, detached) — Hy4.1 프리필 2차 (`Exact BF16` 84개 `98ms` → BF16 캐스트+cuBLAS TC GEMM + `MLA` 프리필 최적화 + `chunk=1024/2048` 튜닝 → `B1 500~800+ t/s`, `r=4 220~300+ t/s`).

## 2. 확정된 결정
- 모든 스텝·조사 완료 시 **자가 반문("왜?") 루프** 강제 적용(추측 기각·1차 `nsys` 실측 우선).
- 기본값은 **100% 무손실**(`HY41_MAX_COLD_RANK=16`, `HY41_CACHE_BIAS=0`, `HY41_CUDA_GRAPH=1`, `HY41_PF_WIDE=256`, `HY41_PLAIN8_MMA=0`).
- 3090 `290W` 파워캡 상향·유료 Modal `2.4 bpw`·서빙 기본값 변경(`r=4`/`K=2`)은 대표님 결정 사항.
- `/projects/DS_SM86`, GPU1, 로컬 `16이면` 무접촉.

## 3. 실패한 시도 (재시도 금지)
- Hy4.1: SVD, Q2~Q4 CPU 재양자화, `cuMemHostRegister` READ_ONLY(801), LFU 퇴거, `HY41_PROTECT_LRU=1`, `HY41_PROMOTE_DURING_DECODE=0`, `A2/A0` 디코드, MLA 3커널 분할, `plain8_gemv_partial` 8레인 셔플, **`HY41_PLAIN8_MMA=1`**(M=3/5 모두 느리고 비트 불일치).
- Qwen4: side-stream 직렬화(6.93→8.20ms), `b64→b16x`(7.10→7.60ms), 2CTA/SM(584B spill).

## 4. 다음 할 일
1. **`[H4-S9-PF2]` (실행 중, Opus 5.5):** `Exact BF16` 84개(`98ms`) BF16 캐스트+cuBLAS TC GEMM화 + MLA 프리필 최적화 + `chunk=1024/2048` 실측 (`B1 500~800+ t/s`, `r=4 220~300+ t/s`).
2. **대표님 결정 사항 정리·보고:** ① Hy4.1 서빙 프리셋(`lossless` vs `fast r=4 + K=2 + B1`) ② 3090 `290W` 파워캡 상향 테스트 여부 ③ `2.4 bpw` Modal 변환 여부(현재 4.0bpw만으로 디코드 40.8 t/s + 프리필 369~500+ t/s 도달!).
