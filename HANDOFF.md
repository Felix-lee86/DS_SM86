# HANDOFF — DS_SM86 (Phase 5-5 W8A8 cuBLASLt 대량 프리필 + DFlash M17 투기적 검증 머지 완료)

## 현재 상태
- Phase 5-4 (`0b20a35`): NVFP4 대역폭 포화 + 배치 프리필 (Prefill 400.5 tok/s, Decode 40.05 tok/s).
- Phase 5-5:
  - DFlash M17 무손실 투기적 검증(`DS_SPEC_DECODE=1`, 0ns KV 포인터 롤백) 머지 완료.
  - W8A8 `cuBLASLt` INT8 Tensor Core 청크 프리필(L2 상주 4MiB N-타일 + `FfnNorm` INT8 1회 공유) 머지 완료.

## 다음 할 일
- Linux RTX 3090에서 Phase 5-5(W8A8 `cuBLASLt` 프리필 + DFlash M17 투기적 검증) 통합 4중 격리 실측 벤치마크 및 Basalt 대비 비교.
