# DS_SM86 HANDOFF (2026-12-21, feat/realtime-sse-streaming)

## 1. 현재 상태
- **완료 (브랜치 `feat/realtime-sse-streaming`):**
  - **엔진 스트리밍 콜백 (`crates/ds-models`):** `run_completion_with_callback`/`run_completion_streaming`/`generate_with_callback`이 확정 텍스트 조각마다 `FnMut(&str) -> bool` 콜백을 호출. `false` 반환 시 디코드 루프 즉시 중단, `ScopeDropGuard`로 GPU 스트림 동기화·KV/DFlash2 상태 정리. 비스트림 `run_completion`은 콜백 `|_| true`로 동일 경로 재사용.
  - **실시간 SSE (`crates/ds-server`):** `/v1/chat/completions`·`/v1/messages`의 `stream:true`가 `mpsc::channel(64)` + `spawn_blocking` 워커의 `blocking_send`로 토큰 조각을 즉시 전송. 응답은 `ReceiverStream`으로 수신 즉시 flush, 종료 시 finish_reason/stop_reason 이벤트와 `data: [DONE]` 전송. 수신자 drop 시 `blocking_send` 실패 → 콜백 `false` → 즉시 중단·permit 반환.
  - **안전장치 유지:** 전역 `Semaphore(1)`, 대기열 상한 429, `DS_REQUEST_TIMEOUT_SECS`(스트리밍 워커는 콜백에서 잔여 시간 검사), 요청별 `max_tokens` 복원, 샘플러 파라미터 연결 유지.
  - **테스트 추가:** 엔진 점진 콜백/조기 중단·세션 정리, ds-server chat/messages SSE 이벤트 순서·`[DONE]` 검증.
  - **검증:** 로컬 `cargo test --workspace --offline` 전 크레이트 **333 PASS** (90+156+59+2+26), 컴파일 경고 0(nvcc mock 안내만 환경 출력).
- **진행 중:** 없음(작업 커밋·푸시 후 worktree 정리 예정).

## 2. 확정된 결정
- 콜백 반환형은 `FnMut(&str) -> bool`; `false`는 클라이언트 단절/취소/타임아웃 신호로 통일.
- 스트리밍 워커는 `spawn_blocking` 안에서 `blocking_send`(backpressure) 사용, SSE 응답은 `mpsc::Receiver<Event>`를 `ReceiverStream`으로 직접 소비해 일괄 버퍼링(`tokio_stream::iter`) 제거.
- Anthropic `/v1/messages`는 기존 프로토콜 이벤트(`message_start`→`content_block_delta`→`content_block_stop`→`message_delta`→`message_stop`)를 유지하고 종료에 `data: [DONE]`을 추가.
- 비스트림 경로는 `run_completion_guarded`의 타임아웃/상태 코드 동작을 그대로 유지.

## 3. 실패한 시도 (재시도 금지)
- (해당 없음 — 이번 작업에서 시도 실패한 접근 없음.)

## 4. 다음 할 일
- Linux RTX 3090에서 실요청 `stream:true`로 TTFT/토큰 간격 및 클라이언트 중도 단절 시 permit 반환 실측.
- `temp > 0` GPU Top-K/Top-P + 거절 샘플링(기존 1순위 성능 과제), 1-슬롯 Prefix Caching(4순위) 착수.
