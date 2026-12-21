# Muse 30B NVFP4 GEMV 2차 최적화 — 2026-12-21 (feat/phase5-gemv-sm86-saturate)

## 현재 상태
- `nvfp4_gemv_m1_lut_kernel`과 `lm_head_gemv_nvfp4_f32_kernel`을 2차 최적화했다.
  - 블록(4워프=128스레드)이 입력 x를 4096원소(8KB BF16) 타일 단위로 1회 협력 로드해 `extern __shared__ uint4`에 캐시한다.
  - 공유 x는 16B(8 BF16) 청크 XOR 스위즐(`chunk ^ ((chunk >> 2) & 7)`)로 LDS.128 뱅크 충돌을 제거했다.
  - E2M1은 16-entry 공유메모리 float LUT(뱅크 충돌 0)로 디코드하고, 가중치는 `__ldg` `uint4` 128-bit로 K 루프 2x 언롤 스트리밍한다.
  - UE4M3 스케일은 기존 branchless 디코더를 유지하고, 누산 순서·스케일 적용·소프트캡을 그대로 보존해 수치 정합성을 유지했다.
- 런치 파라미터 정합화: M=1 GEMV와 NVFP4 LM-head에 동적 공유 메모리 8192B를 전달(`NVFP4_GEMV_M1_SHARED_BYTES`, `NVFP4_LM_HEAD_SHARED_BYTES`), `muse_gpu_exec.rs`의 프로젝션 스텝에 반영했다.
- Linux `strata-opt:sm86` 컨테이너에서 컴파일 확인: M1 GEMV 40 regs / LM-head 40 regs / barriers 1 / static smem 64B / spill 0 B.
- 로컬 `cargo test --workspace --offline`: 257/257 PASS (88+125+27+2+15).

## 확정된 결정
- 워프당 1행, 블록당 4워프(128스레드) 구조와 그리드 `ceil(N/4)`는 유지하고 공유 x 타일(4096원소)로 x 재사용률을 4배로 높였다.
- 타일 크기는 8KB로 제한해 Down 프로젝션(K=19968)에서도 공유 메모리 점유로 인한 occupancy 저하를 피했다.
- LUT는 16-entry(64B)로 두어 float 4B 엔트리가 서로 다른 뱅크(0..15)에 매핑되므로 뱅크 충돌이 없다.

## 실패한 시도
- 없음. (편집 중 `embed_lmhead.cu`의 임베딩 룩업 커널 블록이 누락되어 테스트 2건이 실패했으나 원본 블록을 복원해 해결.)

## 다음 할 일
- 실제 RTX 3090에서 M=1 디코드 tok/s(목표 40~50+)와 로짓/생성 정합성을 측정·검증한다.
- 관련 파일: `kernels/sm86/{nvfp4_gemv,embed_lmhead}.cu`, `crates/ds-cuda/src/{muse_gpu_exec,gemv_ref,embed_ref,lib}.rs`.
