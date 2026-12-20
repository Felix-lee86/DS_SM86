# HANDOFF — DS_SM86 (Muse 30B 실GPU 입구/출구 실로짓 연결 완료)

## 현재 상태
- 브랜치 `feat/phase4-muse-real-logits`에서 Muse 30B 실추론 입구/출구를 실제 GPU 경로로 연결 완료.
- `kernels/sm86/embed_lmhead.cu`에 `token_embd_lookup_nvfp4_kernel`(NVFP4 packed + UE4M3 block scale → BF16 hidden)과 `lm_head_gemv_nvfp4_f32_kernel`(BF16 hidden × NVFP4 output.weight → FP32 logits) 추가.
- `cubin_registry.rs`에 `TokenEmbdLookupNvfp4`, `LmHeadGemvNvfp4F32` 등록(총 14 커널).
- `MuseGpuSession`에 `write_step_positions`, `embed_tokens`, `final_norm_and_lm_head`(RMSNorm → LM-head → FP32 logits D2H, 선할당 버퍼) 추가.
- `engine.rs`: `CudaSm86` + `weights_loaded` 경로의 프리필 토큰별 `embed_tokens → 52층 launch_layer → final_norm_and_lm_head → sampler` 연결. 디코드도 실제 FP32 로짓 샘플링 후 다음 토큰 forward. `weights_loaded == false`/`CpuSim` 시뮬레이션 경로 유지.
- 추론 루프 내 GPU/호스트 동적 할당 0회: 토큰 ID/로짓 디바이스 버퍼와 호스트 로짓 Vec을 `load_vram_weights`에서 1회 선할당.
- `cargo test --workspace --offline` 전 크레이트 PASS (ds-core 86, ds-cuda 119, ds-models 24, ds-pack 2, ds-server 15).

## 확정된 결정
- NVFP4 가중치 레이아웃은 기존 `nvfp4_gemv`/`gemv_ref` 계약 그대로 `packed [N, K/2]` + `scales [N, K/16]` row-major, block scale 16원소, `.scale` F32 tensor_scale 누산 후 1회 적용.
- `token_embd.weight`/`output.weight` 실제 형상 `[6656, 202112]`, `output_norm.weight` BF16 `[6656]` 포인터는 `MuseVramWeights`의 `embedding_*`/`lm_head_*`/`output_norm_ptr` 사용.
- LM-head는 BF16 출력 재사용 대신 FP32 로짓 직접 출력 커널을 둬 샘플러 정밀도 손실을 방지.
- 샘플링은 패딩 행(202048..202112)을 제외한 논리 어휘 `MUSE_LOGICAL_VOCAB_SIZE=202048` 슬라이스 대상.

## 실패한 시도
- 없음.
- 참고: 로컬 Windows에는 nvcc/CUDA 드라이버가 없어 cubin 컴파일·실 GPU 실행은 mock 테스트로만 검증됨.

## 다음 할 일
- Linux RTX 3090에서 `scripts/build_sm86_cubins.sh`로 sm_86 cubin 재빌드(spill 0 확인) 후 실제 `.basalt` v2로 `/v1/chat/completions` 실토큰 생성 E2E 검증.
- 실모델 검증 시 SWA 레이어 KV 경로(`kv_append` → `swa_ring`/`kv_scratch`) 및 잔차 연결(post-attention/post-ffw norm)이 현재 커널 바인딩과 정합한지 후속 점검 필요.
