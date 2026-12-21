# DS_SM86 HANDOFF (2026-12-21)

## 1. 현재 상태
- **완료 (Phase 0~6 + P0 실운영 안전장치 8건 통합):**
  - `ds-server` (`f14eb31`): 전역 추론 `Semaphore(1)` 직렬화, 대기열 상한(`DS_MAX_QUEUE_DEPTH=4`) 429 JSON, `DS_MAX_PROMPT_TOKENS=32768` 400, `DS_REQUEST_TIMEOUT_SECS=180` 504, `spawn_blocking` 취소 안전 permit 반환, 기동 워밍업 후 `/health` 200 개방(`DS_SKIP_WARMUP=1`).
  - `ds-models`·`ds-cuda` (`807f8a0`): Near KV 경계 가드(`pos + rows <= near_cells`), 취소 안전 `ScopeDropGuard`(`cuStreamSynchronize` + DFlash2/KV 초기화), `temp > 0` D2H 동기화 및 단일 토큰 무손실 폴백, NaN/Inf·동일토큰 64회 반복 Circuit Breaker, 최대 16토큰 순차 Stop-Sequence 및 `Utf8StreamDecoder`.
- **진행 중:** `main` 통합 테스트 및 Linux RTX 3090 4중 격리 회귀 실측 후 추가 성능 개선(`temp > 0` GPU 샘플링, 1-슬롯 Prefix Caching 등) 착수.

## 2. 확정된 결정
- 단일 선할당 `GenerationArena` 구조상 서버 진입점을 `Semaphore(1)`로 직렬화하고, 엔진 레벨 `ScopeDropGuard`로 비정상 중단 시 GPU 동기화 후 상태를 반드시 초기화한다.
- `temp > 0`에서는 GPU 투기적 거절 샘플링 구현 전까지 단일 토큰 경로로 무손실 폴백하여 분포 왜곡을 원천 차단한다.

## 3. 실패한 시도 (재시도 금지)
- 4MiB L2 N-타일 W8A8 분할(타일 과분할), FA2 동적 smem 중복 전달(코드 1), `verify_graph` DFlash 호스트 탭 상태 미복원 — 모두 해결됨.

## 4. 다음 할 일
- Linux RTX 3090에서 통합 `main` 빌드(cubin spill 0) 및 4중 격리 회귀 실측(`:18096`).
- 추가 성능 개선 1순위(`temp > 0` GPU Top-K/Top-P + 거절 샘플링) 및 4순위(1-슬롯 Prefix Caching) 착수.
