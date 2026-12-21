# DS_SM86 HANDOFF (2026-12-21)

## 1. 현재 상태
- **완료 (Phase 0~6 + P0 8건 + 실시간 SSE + W8A8 에코 수정 + 2순위 `temp > 0` GPU 샘플링 통합):**
  - **1순위 실시간 SSE (`9d6014d`):** `mpsc::channel(64)` 토큰 확정 즉시 flush, 클라이언트 끊김 시 조기 중단 + `ScopeDropGuard` 정리.
  - **W8A8 프리필 에코 수정·랜덤 시드 (`aa1179f`):** 게이트·SwiGLU 이상치 INT8 재양자화 손실(66.86% 0, 상대 L2 12.00%)을 O·SWA Down 잔차 보정으로 0.059%까지 축소(시나리오 A 에코 0회, 2K/4K 프리필 1,963~1,992 tok/s 유지). `ds-server` 요청별 `AtomicU64`+시각 랜덤 시드 및 `seed` 파라미터 지원.
  - **2순위 `temp > 0` GPU Top-K/Top-P + 거절 샘플링 (`c98255f`):** `lm_head_sample_topkp_f32_kernel` + `finalize` (spill 0 B, 37 regs), 공식 범위(`temp>0, 1<=top_k<=64, 0<top_p<=1.0`)에서 `verify_graph` 재캡처 없이 68B Pinned D2H로 DFlash2 무손실 활성화.
- **진행 중:** `main` 통합 테스트·푸시 후 Linux RTX 3090에서 실시간 SSE·에코 0·`temp=0.6` DFlash2 실측 검증.

## 2. 확정된 결정
- W8A8 프리필의 O·SWA Down에 2-stage 잔차 INT8 보정을 적용하고 Global Down은 속도 유지를 위해 기존 정밀도를 유지한다.
- `temp > 0` GPU 샘플링은 `1 <= top_k <= 64` 범위에서 활성화하고, 범위 밖/`DS_DEBUG_LOGITS=1`은 호스트 샘플링으로 안전 폴백한다.

## 3. 실패한 시도 (재시도 금지)
- 4MiB L2 N-타일 W8A8 분할, FA2 동적 smem 중복 전달, `seed=0` 고정 샘플링 — 모두 해결됨.

## 4. 다음 할 일
- Linux RTX 3090에서 통합 `main` 실유저 체감 실측(`temp=0.6, top_p=0.95, top_k=40`, `DS_SPEC_DECODE=1`, 실시간 SSE TTFT/구간 Decode).
- 3순위(4K+ Verify/DFlash2 병목 해소) 및 4순위(1-슬롯 Prefix Caching) 착수.
