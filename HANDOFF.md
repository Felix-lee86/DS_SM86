# HANDOFF — DS_SM86 (Phase 5 디코드 GPU argmax + 4B Pinned D2H)

## 현재 상태
- `feat/phase5-gpu-argmax-pinned`에서 greedy Decode 808KB 로짓 D2H 병목 제거 완료.
  - `kernels/sm86/embed_lmhead.cu`에 1블록 256스레드 `argmax_f32_kernel` 추가(NaN=-inf, 동점 낮은 ID, spill 0 설계).
  - `crates/ds-cuda`: `KernelId::ArgmaxF32`/`MuseKernelId::ArgmaxF32` 등록, `argmax_f32_ref`·`argmax_f32_launch` 참조/런치 추가.
  - `MuseGpuSession`: 선할당 4B `argmax_dev` + 4B Pinned `argmax_pinned`, `final_norm_and_lm_head_argmax`·4B D2H 연결.
  - `crates/ds-models/src/engine.rs`: greedy(`is_greedy`, DS_DEBUG_LOGITS 아님)일 때 GPU argmax + 4B Pinned D2H, stochastic/`DS_DEBUG_LOGITS=1`은 기존 전체 로짓 D2H 유지. prefill 마지막 토큰·eager·CUDA Graph replay 모두 연결.
- `cargo test --workspace --offline` 전 크레이트 PASS(ds-cuda 134, ds-models 35, ds-pack 2, ds-server 15, 실패 0).

## 확정된 결정
- argmax 커널은 1블록 256스레드 + 워프/블록 축소(동점 비교는 index 오름차순)로 CPU greedy 계약과 비트 일치.
- CUDA Graph 캡처는 기존 LM-head까지 유지하고, greedy replay에서만 argmax 커널을 그래프 뒤에 추가 제출해 4B D2H.
- 투기적 검증(M17) 경로는 기존 전체 로짓 배치 D2H 유지.

## 실패한 시도
- 없음.

## 다음 할 일
- Linux RTX 3090에서 `scripts/build_sm86_cubins.sh`로 sm_86 cubin 빌드·spill 0 확인 및 Decode 실측 벤치마크.
