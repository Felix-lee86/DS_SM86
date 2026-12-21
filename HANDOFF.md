# HANDOFF — Muse 30B 실GPU 수치 정합성 감사·수정

## 현재 상태
- 브랜치 `feat/phase4-muse-numeric-diag`: `U+FFFD 16개` 원인 감사 및 수정 완료.
- (a) `max_tokens=32`가 16으로 잘린 원인: `ds-server`가 요청 `max_tokens`를 무시하고 `InferenceEngine` 기본 `max_new_tokens=16`을 사용. 서버가 `max_tokens`/`max_completion_tokens`를 요청별로 적용하도록 수정(미지정 시 기존 기본값 유지).
- (b) `.basalt` v2 `NVFP4_PLANES` scale은 128행×4그룹 타일인데 커널/로더가 row-major로 오독. `muse_weights.rs` VRAM 업로드 시 1회 `untile_nvfp4_scales`로 선형화하고, `embed_lmhead.cu`의 UE4M3 scale sign bit 마스크 누락 수정.
- (c) `launch_layer` 누락·불일치 수정: Q/G/K/V 분할(G는 `q_dim` 행 오프셋), sigmoid 어텐션 게이트, prefixed/post `(1+w)` centered RMSNorm, post norm + residual add, BF16 FFN pre-norm/Gate/Up/SwiGLU 경로(기존 `RmsNormToI8` BF16 오입력·`SwiGLU i8` INT32 오입력 제거), `swiglu_out` 크기를 `intermediate*2`로 수정, `rope_theta=500000`.
- (d) `DS_DEBUG_LOGITS=1` 시 첫 GPU 디코드 스텝의 `top5_token_ids`, `logits_min/max`, `nan_count`, `token_id`, `decoded`를 stderr 1줄 로깅.
- `cargo test --workspace --offline`: 전 크레이트 PASS(ds-core 86, ds-cuda 121, ds-models 25, ds-pack 2, ds-server 15).

## 확정된 결정
- NVFP4 scale 타일 처리는 로더 경계에서 1회 row-major 선형화(KISS). 기존 커널/CPU 참조의 row-major 계약을 유지하고 Q/G/K/V 행 스택은 128행 정렬 오프셋을 그대로 사용.
- Muse 레이어는 BF16 활성으로 coherent 하게 연결: centered pre-norm → Q/G/K/V GEMV → attn sigmoid gate → O → post_attention_norm(centered, `post_norm_eps=1e-8`)+residual → centered FFN norm → Gate/Up → BF16 SwiGLU → Down → post_ffw_norm(centered, `post_norm_eps=1e-8`)+residual.
- 새 커널 심볼: `rmsnorm_bf16_centered_kernel`, `residual_add_rmsnorm_centered_bf16_kernel`, `swiglu_bf16_kernel`, `attn_gate_bf16_kernel`.

## 실패한 시도
- 로컬 Windows에는 nvcc/CUDA 드라이버가 없어 cubin 재컴파일·실 GPU 검증은 미수행(mock 테스트만 통과).

## 다음 할 일
- Linux RTX 3090에서 `scripts/build_sm86_cubins.sh`로 4개 신규 커널 포함 cubin 재빌드 후 실 `.basalt` v2로 E2E 검증.
- 잔여 정합성 리스크(이번 5파일 범위 밖/후속): attention `q_scale=3.87` 스케일 적용, `output_multiplier`/`final_logit_softcapping` 적용, FP32 residual, `output_norm` centered 여부 확인, Muse 채팅 템플릿/토크나이저 정합성.
