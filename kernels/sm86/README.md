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

## 모듈 분할(빌드 시간)과 빠른 반복

`nvcc`가 무거운(모놀리스 1개 15~43 s) 6개 파일은 공용 헤더(`<base>_common.cuh`) + 기능별 `.cu` 모듈로 분할했다.
커널 본문·시그니처·`__launch_bounds__`는 그대로이며 모듈당 `nvcc`는 약 5~12 s다.

| 원래 stem(그룹) | 모듈 |
|---|---|
| `fitq2_sm86` | `fitq2_{mma16,mma32,q4d,moe,misc}_sm86` |
| `fitq2_prefill_sm86` | `fitq2_prefill_{dense,misc}_sm86` |
| `fitq_sm86` | `fitq_{mma,fast,base}_sm86` |
| `qwen4_fitq_sm86` | `qwen4_fitq_{plain,gemv,moetc,moe,misc}_sm86` |
| `qwen4_prefill_sm86` | `qwen4_prefill_{moe2,moe,gdn,misc,dense}_sm86` |
| `hy41_mla_sm86` | `hy41_mla_{sparse,prefill,decode}_sm86` |

- 호스트는 `cubin_registry::SPLIT_GROUPS`로 그룹 이름(원래 stem)을 모듈 전체로 펼쳐 한 `CudaModule`로 로드하고,
  `CudaModule::function`이 커널 이름으로 소속 모듈을 자동 라우팅한다(호출부 변경 없음). 새 모듈을 추가하면
  `SPLIT_GROUPS`에 stem을 넣는다(테스트 `split_groups_match_kernel_sources`가 `.cu`와의 일치를 검증).
- 공용 헤더 `*_common.cuh`를 고치면 해당 그룹 모듈만 재빌드된다(`nvcc -M` 의존 해시).

```bash
# 1모듈 수정 → 3~12 s 안에 실행 준비(Rust 재컴파일 0초)
OUT_DIR=build/sm86-cubins AUDIT=0 bash scripts/build_sm86_cubins.sh qwen4_fitq_moe_sm86
DS_RUNTIME_CUBIN_DIR=build/sm86-cubins ./target/release/ds-server ...
```

- `DS_RUNTIME_CUBIN_DIR`(런타임): 설정되어 있고 `<dir>/<stem>.cubin`이 있으면 내장 cubin 대신 디스크 파일을 쓴다(프로세스당 1회 읽기).
  미설정이면 기존 `include_bytes!` 내장 100% 유지. 빌드타임 `DS_CUBIN_DIR`(사전 컴파일 cubin 디렉터리)과 별개다.
- `scripts/build_sm86_cubins.sh [stem|glob ...]`: 병렬(`JOBS`)·증분·`AUDIT=0/1`·`FORCE=1`. 인자 없으면 전체.
- `build.rs`의 `nvcc`도 `.cu`별 병렬이다(`DS_NVCC_JOBS`로 동시 작업 수 재정의).
