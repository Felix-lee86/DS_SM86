# Muse 30B NVFP4 GEMV 대역폭 최적화 — 2026-12-21 (feat/phase5-nvfp4-gemv-bw-opt)

## 현재 상태
- `nvfp4_gemv_m1_lut_kernel`과 `lm_head_gemv_nvfp4_f32_kernel`을 워프당 1행, 블록당 4워프(128스레드) 구조로 변경했다.
  - 그리드: `grid.x = ceil(N / 4)`, 블록: `[128, 1, 1]`.
  - 공유 E4M3 LUT와 `__syncthreads()`를 제거하고, 레지스터 비트 연산으로 E4M3/E2M1을 디코드한다.
  - 가중치 32원소(16B `uint4`)와 2개 스케일 바이트(`uint16_t`), BF16 활성 32원소(64B = 4×`uint4`)를 coalesced 벡터 로드한다.
  - 누산은 FP32 FMA 후 warp `__shfl_down_sync`만으로 환원하고, 텐서 스케일은 마지막에 1회 적용한다. LM-head 소프트캡 공식은 그대로 유지했다.
- `muse_gpu_exec.rs`의 M=1 프로젝션 디스패치 트레이스와 `embed_ref.rs`의 LM-head 런치 계산기를 새 그리드/블록에 맞췄다.
- Linux 서버 `strata-opt:sm86` 컨테이너에서 두 .cu를 컴파일 확인: M1 GEMV 40 regs, LM-head 40 regs, barriers 0, shared 0, stack/spill 0 B.
- 로컬 Windows `cargo test --workspace --offline`: 257/257 PASS (88+125+27+2+15).

## 확정된 결정
- M=1 NVFP4 GEMV/LM-head는 4 warps/block(128스레드)로 통일했다. 작은 K/V 프로젝션(N=256)에서도 64블록으로 SM 분산이 유리하기 때문이다.
- M=17 verify 커널은 기존 256스레드/공유 LUT 구조를 유지했다(이번 최적화 범위 밖).
- 공유 LUT 제거 후 E4M3 스케일은 기존 `e4m3_decode_f32_branchless`(또는 파일 내 `embed_e4m3_decode_f32`)를 그대로 사용해 수치 비트를 보존했다.

## 실패한 시도
- 없음.

## 다음 할 일
- 실제 RTX 3090에서 M=1 디코드 속도(기존 9.0 tok/s, 141 GB/s)와 로짓 정합성을 측정·검증한다.
- 관련 파일: `kernels/sm86/{nvfp4_gemv,embed_lmhead}.cu`, `crates/ds-cuda/src/{muse_gpu_exec,embed_ref,gemv_ref,lib}.rs`.
