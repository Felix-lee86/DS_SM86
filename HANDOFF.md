# HANDOFF — DS_SM86 (Phase 5-5 DFlash M17 즉시 처방)

## 현재 상태
- Phase 5-5 W8A8 cuBLASLt 프리필 + DFlash M17 투기적 검증 머지 완료(c5f5ce0).
- `fix/phase5-m17-fast-route`에서 Opus High 1순위 즉시 처방 적용 완료:
  - M17 투영을 `nvfp4_prefill_m64_kernel`(grid N/16)로 라우팅.
  - M17 배치 LM-head를 m64(grid vocab/16) + softcap `20*tanh(raw*0.1961161345/20)` 커널로 교체.
  - 선형 체인 DFlash 검증은 ancestor_mask=0을 넘겨 fast `causal_attention` 경로 사용.
  - bigram 드래프터 off-by-one 수정: `(history.last, root)` 뒤의 다음 토큰 제안.
- `cargo test --workspace --offline` 전 크레이트 PASS(132+34+... 총 183 테스트, 실패 0).

## 확정된 결정
- LM-head 전용 소프트캡은 `nvfp4_gemv.cu`의 `nvfp4_lm_head_m64_softcap_kernel`로 분리(동일 8인자 ABI, 기존 m64 투영 ABI 불변).
- `uses_m17_verify` 트레이스 검증은 PrefillM64 존재를 허용하도록 조정.

## 실패한 시도
- 없음.

## 다음 할 일
- Linux RTX 3090에서 DFlash M17 검증 창 실측(창당 35~45ms 기대) 및 통합 벤치마크.
