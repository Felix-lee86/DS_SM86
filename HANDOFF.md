# HANDOFF — Hy4.1-flash SM86 & Qwen4 최적화 (2026-12-28 03:00 KST)

## 1. 현재 상태
- **완료(로컬 `feat/hy41-flash`, 0 warn / 0 spill / 0 LDL·STL / workspace 565/565 PASS):**
  - **Hy4.1 실탄①~⑥**(`a6d6194`~`2ad7d44`):
    - 프리필(`4.0bpw`): `B1` **512 `392.5` / 2K `368.6` / 8K `315.7 t/s`** (4.0bpw로 chonk 2.7bpw `308.5 t/s` 돌파), `r=4` `170.2/166.4/151.4`, 무손실 `94.7/89.4/84.1`.
    - 디코드(`4.0bpw`): `VRAM-Only` `15.84 ms` (`63.2 t/s`), 무손실 AR `17.35 t/s`, 선택 Cold `r=4` AR **`34.47 t/s`**, `DFly2.1 fix:4` **`35.57 t/s`** (JSON `50.1`, Py `40.6`).
  - **Qwen4 `[Q4-S1]`(이번 커밋):**
    - `nsys` 1차 실측으로 기존 정적 가설(노드/640 event 5.8ms 고정비) 기각! 실제 그래프 노드 유휴 갭은 **`0.046 ms (0.7%)`**뿐이고, `6.93 ms` 실체는 저그리드 GEMV/HC 커널(40~300 GB/s, 피크의 30%) + **3090 290W SW 파워캡**(런 편차 7.1~8.1 ms).
    - `hc_mid_quant → hc_up_mix_quant` 융합(-80커널, 64 reg/0 spill, AR==Spec 100% 비트 일치): 3.75bpw AR `140.8→142.5 t/s (+1.2%)`, 1.75bpw AR `154.4→156.7 t/s (+1.5%)`.
- **진행 중:** `[H4-S7-DEC]` Hy4.1 `4.0 bpw` 디코드 `45~60+ t/s` 돌파 (`VRAM-Only 15.8 ms` nsys 해부·타격 + `DFly2.1 M=2..5` CUDA Graph·MMA·최적 `K` 튜닝).

## 2. 확정된 결정
- 모든 스텝·조사 완료 시 **자가 반문("왜?") 루프** 강제 적용(추측 기각·1차 `nsys` 실측 우선).
- 기본값은 **100% 무손실**(`HY41_MAX_COLD_RANK=16`, `HY41_CACHE_BIAS=0`, `HY41_CUDA_GRAPH=1`, `HY41_PF_WIDE=256`).
- Qwen4 `290W` 파워캡 상향 여부와 유료 Modal `2.4 bpw` 변환은 대표님 결정 사항(임의 변경 금지).
- `/projects/DS_SM86`, GPU1, 로컬 `16이면` 무접촉.

## 3. 실패한 시도 (재시도 금지)
- Hy4.1: SVD 저랭크, Q2~Q4 CPU 재양자화, `cuMemHostRegister` READ_ONLY(801), LFU 퇴거, `HY41_PROTECT_LRU=1`, `HY41_PROMOTE_DURING_DECODE=0`, `A2(r=2)/A0(r=0)` 디코드.
- Qwen4: side-stream 직렬화(640 event 제거 → 겹침 2.2ms 상실로 6.93→8.20ms 악화), `b64→b16x` 타일(7.10→7.60ms 악화), 2CTA/SM(584B spill).

## 4. 다음 할 일
1. **`[H4-S7-DEC]` (현재 실행 중, Opus 5.5):** Hy4.1 `VRAM-Only 15.8 ms` 잔여 `8.4 ms` `nsys` 타격 + `DFly2.1 M=2..5` Graph/MMA/최적 `K=2..4`로 4.0bpw 디코드 **`45~60+ t/s`** 달성(chonk 2.7bpw 41.8 t/s 추월).
2. **Hy4.1 프리필 2차 (`B1 600~1,000+ t/s`):** `Exact BF16` 84개(`98ms`) BF16 캐스트+cuBLAS TC GEMM + MLA 프리필 커널 2CTA/SM·TF32화.
3. **Qwen4 커널 효율 개선(장기, ncu 기반):** `moe_b128` M=1 K-분할 + `n=512/2048` split-K + HC 재타일(대표님 `290W` 파워캡 결정 후 검토).
