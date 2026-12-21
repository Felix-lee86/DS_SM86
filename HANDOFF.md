# HANDOFF — DS_SM86 (Phase 5-6: W8A8 프리필 1,912 tok/s 돌파 + M17 m64 + GPU argmax 통합)

## 현재 상태
- **W8A8 `cuBLASLt` 프리필 1,911.94 tok/s 달성** (중문 2,677tok, 직전 341.81 대비 5.59×, 초기 9.51 대비 201×, 피크 VRAM 20,364 MiB, fallback 0건).
- **Opus 처방 1순위 M17 `m64` 라우팅·softcap·`mask=0`·off-by-one 수정** 통합 완료.
- **GPU `argmax_f32` + 4B Pinned D2H** 통합 완료.

## 다음 할 일
- Linux RTX 3090에서 통합 `main` (W8A8 1,912 tok/s + GPU argmax + M17 35× 회복) 4중 격리 최종 실측 후, **실제 `dflash.*` GPU 5층 드래프터 + 창 단위 CUDA Graph**로 Decode `100~150 tok/s` 돌파.
