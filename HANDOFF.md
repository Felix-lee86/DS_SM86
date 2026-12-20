# HANDOFF — Muse v2 임베딩 룩업 + LM-Head 커널

## 현재 상태
- `feat/phase3-muse-embed-lmhead` 브랜치에서 sm_86용 `kernels/sm86/embed_lmhead.cu` 신규 작성 완료.
  - `token_embd_lookup_bf16_kernel`: `token_ids[rows]` → BF16 `embed_table[vocab, hidden]` 행 복사 → `hidden_out[rows, hidden]`(BF16). 범위 밖 ID는 0 채움.
  - `lm_head_gemv_bf16_kernel`: BF16 `hidden[K]` × BF16 `output_weight[N, K]` → FP32 `logits[N]`, 행당 1블록·256스레드·uint4(8 BF16) 벡터 로드·워프 `__shfl_down_sync` 합산.
- `crates/ds-cuda/src/cubin_registry.rs`에 `KernelId::TokenEmbdLookupBf16`(10), `KernelId::LmHeadGemvBf16`(11) 및 스펙 등록(`KERNEL_COUNT = 12`).
- `crates/ds-cuda/src/embed_ref.rs` 추가(CPU 참조, 런치 계산기, 단위 테스트 6개) 후 `lib.rs` export.
- `cargo test --workspace --offline` 전 크레이트 PASS (233/233: ds-core 86, ds-cuda 111, ds-models 20, ds-pack 2, ds-server 14). 로컬 nvcc 없어 cubin 빌드는 mock 모드.

## 확정된 결정
- 임베딩 룩업은 우선 BF16 경로만 구현(NVFP4/FP16 테이블 대응은 후속 작업).
- `lm_head_gemv_bf16_kernel` 계약상 `hidden_dim`은 8의 배수(uint4 16B 정렬, 런치/참조에서 검증).
- 공유 메모리는 LM-Head 워프 합산 슬롯 8개(f32) = 32바이트.

## 실패한 시도
- 없음.

## 다음 할 일
- Linux 서버에서 `nvcc -O3 -arch=sm_86 -cubin`으로 `embed_lmhead.cu` 실컴파일 및 spill 0 확인.
- Muse 30B 실가중치로 임베딩 룩업 + LM-Head GPU E2E 검증(현재는 CPU 참조/레지스트리 계약 검증까지).
- 관련 파일: `kernels/sm86/embed_lmhead.cu`, `crates/ds-cuda/src/embed_ref.rs`, `crates/ds-cuda/src/cubin_registry.rs`
