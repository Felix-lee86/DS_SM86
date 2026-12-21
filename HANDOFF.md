# HANDOFF — DS_SM86 (Phase 6: DFlash2 87 tok/s + M=16/32 mma.sync + FA2 + 2-Stream W8A8 통합 완료)

## 현재 상태
- Phase 5-8 DFlash2 프리필 링·`fc` 버그·수락률 돌파 머지 완료 (`8b3ba64` 기준 단독 실측 Decode **87.06 tok/s**, 무손실 바이트 일치, `avg_accepted=3.414`).
- Phase 6-1 M=16/32 `mma.sync` (2.36~2.55× 가속) + Phase 6-2 SRAM FlashAttention-2 + Phase 6-3 2-Stream W8A8 통합 완료.

## 다음 할 일
- 통합 `main` (DFlash2 + M=16/32 `mma.sync` 결합) Linux RTX 3090 4중 격리 최종 실측 (Decode 120~150+ tok/s 기대!).
