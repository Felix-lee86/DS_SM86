# HANDOFF — Hy4.1-flash SM86 & Qwen4 최적화 (2026-12-28 05:05 KST)

## 1. 현재 상태
- **완료(로컬 `feat/hy41-flash`, 0 warn / 0 spill / 0 LDL·STL / workspace 565/565 PASS, GPU0 `1 MiB` 클린, 활성 워커 0):**
  - **Hy4.1 실탄①~⑨ (`$0`, 기존 `4.0 bpw` 27샤드 195.5 GiB, RTX 3090 24GB + DDR3 53 GB/s):**
    - **이번 커밋(`[H4-S9-PF2]`):** `M>16` Exact BF16(`q_a/kv_a/router`) → 기존 `dflash2` 캐스트 + `CublasBf16` TC GEMM(**`93.6→8.6 ms`, -85 ms**, 추가 VRAM 0 B, `cos=0.9999985`, `golden AR diff=0/483328`), MLA 밀집 그리드 `(tiles,H)` L2 공유(`-5.3%`).
    - **최종 4.0 bpw 프리필 (`512 / 2K / 8K`, 8K free `741~859 MiB`):**
      - `B1 (pf_bias=100, chunk=512)`: **`427.7 / 389.6 / 331.1 tok/s`** (`attn_route 3.1s→0.53s` **5.85×**, 4.0bpw로 chonk 2.7bpw `308.5` 완파)
      - `r=4 (chunk=2048)`: **`236.4 / 279.7 / 239.2 tok/s`** (초기 22 t/s 대비 **12.7×**)
      - 100% 무손실(`r=16, δ=0, chunk=2048`): **`97.9 / 126.3 / 118.0 tok/s`** (`5.7×`, `gate1=gate2=true` PASS)
    - **최종 4.0 bpw 디코드 (5프롬프트, `Q5 + 41L preload + KV INT8 + Engram LRU`):**
      - 100% 무손실 AR(`r=16, δ=0.02`): **`17.35 t/s`** (`57.6 ms`)
      - 선택 Cold AR(`r=4, δ=0.02`): **`34.47 t/s`** (`29.0 ms`, Hit `92.1%`, `δ=0` 순수 `33.91`)
      - **`DFly2.1 K=2 (M=3, CUDA Graph, r=4, δ=0.02)`**: **`39.88~40.78 tok/s`** (`54.8 ms/rnd`, JSON `49.5~50.1 t/s`, 초기 `5.3 t/s` 대비 **7.7×**)
    - **서빙·메모리:** 256K KV INT8 `1.83 GiB`, 저-RAM Tier2 `O_DIRECT`, Zero-VRAM SigLIP2 비전 + HTTP/SSE 배선 완료.
  - **Qwen4 `[Q4-S1]`(`ee22f6f`):** `hc_mid→hc_up_mix` 융합(-80커널, 비트 동일) AR 3.75bpw `140.8→142.5`, 1.75bpw `154.4→156.7 t/s` (`nsys`: 그래프 유휴 0.046ms, 실제 병목은 저그리드 GEMV/HC 효율 30% + 3090 290W 파워캡).

## 2. 확정된 결정
- 기본값은 **100% 무손실**(`HY41_MAX_COLD_RANK=16`, `HY41_CACHE_BIAS=0`, `HY41_CUDA_GRAPH=1`, `HY41_PF_WIDE=256`, `HY41_PF_CUBLAS=1`, `HY41_PLAIN8_MMA=0`).
- `/projects/DS_SM86`, GPU1(`dolsoe-gpu1`), 로컬 `16이면` 절대 무접촉.

## 3. 실패한 시도 (재시도 금지)
- Hy4.1: SVD, Q2~Q4 CPU 재양자화, `cuMemHostRegister` READ_ONLY(801), LFU, `HY41_PROTECT_LRU=1`, `HY41_PROMOTE_DURING_DECODE=0`, `A2/A0`, MLA 3커널 분할, `plain8_gemv_partial` 8레인 셔플, `HY41_PLAIN8_MMA=1`, MLA `launch_bounds(256,2)`(12B spill).
- Qwen4: side-stream 직렬화(6.93→8.20ms), `b64→b16x`(7.10→7.60ms), 2CTA/SM(584B spill).

## 4. 다음 할 일 (대표님 결정 대기)
1. **Hy4.1 서빙 프리셋·배포 결정:** 무손실 기본(`chunk=2048` 승격) vs 실사용 고속 프리셋(`r=4, δ=0.02, K=2, chunk=2048` → 디코드 40.8 / 프리필 280 t/s) + `feat/hy41-flash` CI/CD 배포·실서버 E2E 검증.
2. **3090 `290W` 파워캡:** Qwen4 풀부하 7.1→8.1ms 요동 해소를 위해 `330~350W` 테스트 여부.
3. **유료 Modal `2.4 bpw`:** `4.0 bpw` 40.8 t/s + 280~428 t/s 도달로 취소할지 진행할지 최종 결정.
4. *(선택 심화)* Hy4.1 MLA 프리필 TF32 MMA(`B1 500~800+ t/s`) / Qwen4 `ncu` 저그리드 5커널 재설계.
