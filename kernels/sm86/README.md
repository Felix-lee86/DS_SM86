# kernels/sm86 — `sm_86` PTX/CUDA 커널 팩

이 디렉터리는 RTX 3090(`sm_86`) 전용 오프라인 커널 소스(`*.cu`, `*.cuh`)를 둔다.

- 빌드: `crates/ds-cuda/build.rs`가 `*.cu`를 찾아 `nvcc -O3 -arch=sm_86 -cubin`으로 컴파일한다.
- `nvcc` 미설치 환경에서는 컴파일을 건너뛰고 경고만 출력한다.
- Phase 0 첫 검증 커널: `e4m3_lut.cu` (256-entry Shared E4M3 LUT 변환 + 호스트 검증 하네스).

## 커널 팩 (DESIGN_SPEC.md 기준)

- `e4m3_lut.cu`: OCP E4M3 256-entry Shared LUT 빌드/행 변환 커널(구현 완료)

- `smoke.cu`: `vecadd`, `bf16_mma_tile`, `argmax` (Phase 0 합성 검증)
- `quant_gemm.cu`: NVFP4 / MXFP4 / MXFP8 / W8A8 + 256-entry E4M3/E2M1 Shared LUT GEMM
- `attention.cu`: SWA 무분기 링 / Global Stage(`cp.async`) / Flash Prefill / Lego RoPE+INT8 복원
- `sparse_sdsa.cu`: SDSA Indexer + Block-Max Top-K + Sparse Attend
- `state_moe.cu`: RMSNorm / RoPE / GDP Scan / Fused ReLU²+Q8_1 / MoE Ring·Merge
