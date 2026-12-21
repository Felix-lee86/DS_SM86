# HANDOFF — DS_SM86 (Phase 6: 검증창 배치 argmax + M=16 CUDA Graph 캡처/재생)

## 현재 상태
- `feat/phase6-verify-graph-batch-argmax` 기준 구현 완료(로컬 커밋 전).
- `argmax_f32_kernel`을 `[rows, vocab]` 행별 1블록(argmax)로 확장:
  - greedy 검증은 배치 argmax 후 `rows * 4B`(M=16이면 64B) Pinned D2H만 수행.
  - 13MB 로짓 전체 D2H 및 CPU argmax 경로 제거(진단 `DS_DEBUG_LOGITS`는 기존 경로 유지).
- `MuseGpuSession`에 Near KV M=16 검증창 전용 `verify_graph` 슬롯 추가:
  - `embed_tokens(16) → 52층 launch_layer(16, mma_m16) → output_norm →
    lm_head(mma_m16) → argmax_f32_batch(16)`을 단일 CUDA Graph로 캡처/재생.
  - DFlash layer tap D2D 복사도 그래프 노드로 포함.
  - `DS_CUDA_GRAPH=0` 또는 캡처/재생 실패 시 기존 eager 경로로 안전 폴백.
- CUDA Graph 동적 위치 보강: rows>1 검증창 attention 커밋 경계를
  `positions[0]`에서 유도하고, KV append 스크래치는 행 인덱스 고정 사용.
- `cargo test --workspace --offline` 전 크레이트 PASS
  (ds-core 90, ds-cuda 153, ds-models 41, ds-pack/server 포함 전부).
- 원격 Linux nvcc로 수정 CUDA 2파일(`embed_lmhead.cu`, `attn_sm86.cu`) cubin 컴파일 PASS.

## 확정된 결정
- 검증창 CUDA Graph 행 수는 현재 엔진 최대 초안 15개 + 루트 1 = 16행 고정(MUSE_VERIFY_GRAPH_ROWS=16).
- greedy 판정은 `SamplerConfig::is_greedy()`(temperature<=0/비유한값)를 따르며,
  `verify_greedy_argmax_ids`가 CPU `verify_greedy`와 동일한 수락/보너스 계약을 수행.
- 그래프 슬롯은 세션(`MuseGpuSession::verify_graph`) 소유, 상태 머신은 엔진이 관리.

## 실패한 시도
- 없음.

## 다음 할 일
- Linux RTX 3090 4중 격리에서 `DS_SPEC_DECODE=1 DS_DEBUG_SPEC=1` 실측하여
  `avg_verify_ms` 44.58ms → 20~24ms(Decode 130~160+ tok/s) 개선폭 및 무손실 바이트 일치 확인.
- 필요 시 검증 그래프 캡처 첫 창 지연을 줄이기 위한 기동 시 워밍업 검토.
