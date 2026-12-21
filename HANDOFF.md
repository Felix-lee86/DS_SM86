# HANDOFF — DS_SM86 (Phase 5-5 W8A8 cuBLASLt 청크 프리필 구현)

## 현재 상태
- `feat/phase5-w8a8-cublaslt-prefill`에 W8A8 `cuBLASLt` INT8 프리필 경로 구현 완료.
- `M >= 32`(64행 청크)에서 `DS_PREFILL_W8A8` 기본 활성으로 각 레이어 5개 투영
  (`attn_qgkv`, `attn_output`, `ffn_gate`, `ffn_up`, `ffn_down`)을 W8A8로 실행.
- L2 상주 4 MiB N-타일 단위 NVFP4→INT8 융합 변환(`nvfp4_to_i8_lut_rowwise_kernel`)으로
  가중치 VRAM 왕복을 제거했고, `ffn_norm` INT8 양자화 출력을 gate/up이 공유한다.
- 입력 동적 양자화(`rmsnorm_to_i8_centered_kernel`, `quant_bf16_to_i8_kernel`),
  cuBLASLt TN GEMM(`gemm_tn_i8`, 디스크립터/알고리즘 플랜 캐시), rowwise FP32 스케일
  복원 및 융합 SwiGLU(`w8a8_dequant_*`, `swiglu_i8_dequant_rowwise_kernel`) 연결.
- 스크래치 아레나는 `crates/ds-models/src/engine.rs`에서 1회 선할당(추론 중 GPU 할당 0회).
- cuBLASLt 미가용/`DS_PREFILL_W8A8=0`/M<32이면 기존 NVFP4 M64 배치 프리필로 안전 폴백.
- `cargo test --workspace --offline`: 전 크레이트 PASS (ds-cuda 131, ds-models 28 등).

## 확정된 결정
- 4 MiB L2 타일을 N축으로 순회해 INT8 가중치가 L2에 머문 채 GEMM에 소비되게 함.
- cuBLASLt `(M,N,K,lda,ldb,ldc,workspace)` 키로 디스크립터/휴리스틱 결과를 캐시.
- W8A8 프리필 트레이스는 5개 융합 투영 + rowwise SwiGLU 스텝으로 모델링.

## 실패한 시도
- 없음.

## 다음 할 일
- Linux RTX 3090에서 실측 벤치마크로 1,500~3,000+ tok/s 및 KL/needle 품질 게이트 확인.
- 39개 SWA 레이어 2,048 윈도우 밖 토큰 조기 스킵 최적화는 후속 작업.
