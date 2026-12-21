# DS_SM86 HANDOFF (feat/fitq-only-strip-legacy)

## 1. 현재 상태
- 브랜치 `feat/fitq-only-strip-legacy` (base `feat/fitq-only` `acc5f2f`, 롤백 태그 `v1-nvfp4-freeze`).
- NVFP4·basalt·ds86·GGUF·safetensors·mistral5-nano 레거시 일괄 절단:
  - 삭제: `crates/ds-pack`, 구 포맷 로더 5종, `mistral5_nano`, `nano_gpu_exec/ref`, `cublaslt_w8a8`, `e4m3`, `gemv_ref`, `swiglu_ref`, `muse_weights`, NVFP4 커널 4종(`nvfp4_gemv.cu`, `nvfp4_dot.cuh`, `e4m3_lut.cu`, `swiglu_nvfp4.cu`).
  - `swiglu_bf16_kernel`/`attn_gate_bf16_kernel`은 `fitq_sm86.cu`로 이전, `embed_lmhead.cu`/`dflash2.cu` NVFP4 커널 제거.
  - `engine.rs`/`ds-server`: `.fitq` 전용 로딩만 유지, Nano·구 팩 분기 삭제. `LoadedPackInfo::from_fitq`.
  - FITQ 경로·online_collect·DDTree·DFlash graph·SSE/UI/토크나이저/P0 안전장치 유지.
- 로컬 `cargo test --workspace --offline`: 전 크레이트 PASS(272 tests), 경고 0.
- Linux 서버(`192.168.123.111:3060`, 격리 worktree): `cargo test --workspace --offline` 전 크레이트 PASS·경고 0, `build_sm86_cubins.sh` cubin 8개 spill bytes 0.
- `origin/feat/fitq-only-strip-legacy` 푸시 완료(GPU1·:8096 무접촉).

## 2. 확정된 결정
- FITQ 전용 단순화(KISS): 레거시 트레이스용 enum/식별자는 남기되 실제 NVFP4/W8A8/구팩 런타임 경로·로더·cubin은 제거.
- 공용 커널(`attn_sm86`, `dflash2`, `embed_lmhead`, `flash_attn2_sm86`, `kv_stage`, `rmsnorm_rope`, `sdsa_gdp`) 유지.

## 3. 실패한 시도 (재시도 금지)
- 없음.

## 4. 다음 할 일
- 후속: 레거시 트레이스용 `MuseKernelId` 식별자 정리(선택), FITQ 실추론 회귀 벤치.
- 팀장 `896453cf-c1bb-4cd4-b711-00253b53839a` 보고 완료 후 워커 아카이브.
