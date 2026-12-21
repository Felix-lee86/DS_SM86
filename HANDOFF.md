# HANDOFF — DS_SM86 (fix/p0-server-safety-guards)

## 현재 상태
- `ds-server` P0 동시성·안정성 안전장치 4건 구현 완료 (`crates/ds-server`만 수정).
  1. 전역 추론 직렬화: `tokio::sync::Semaphore(1)`, 대기열 상한 `DS_MAX_QUEUE_DEPTH`(기본 4) 초과 시 HTTP 429 JSON.
  2. 하드 캡: `DS_MAX_PROMPT_TOKENS`(기본 32768) 초과 시 진입 전 400, `DS_REQUEST_TIMEOUT_SECS`(기본 180) Wall-clock 타임아웃 504.
  3. 중도 종료 안전 정리: 추론은 `spawn_blocking` 태스크가 permit을 소유하고 실제 추론 종료 후에만 세마포어를 반환(핸들러 취소/타임아웃에도 다음 요청 대기 보장).
  4. 워밍업 게이트: `AtomicBool` ready 초기 false, `/health` 503 → 짧은 1토큰 추론 워밍업 성공 후 200. `DS_SKIP_WARMUP=1`로 생략 가능. `/metrics ds_sm86_ready`, 텔레메트리 `ready`도 실제 상태 반영.
- 신규 단위 테스트 5건 추가(워밍업 게이트, 프롬프트 400, 직렬화, 대기열 429, 타임아웃 504/정리).
- `cargo test --workspace --offline`: 전 크레이트 308/308 PASS, 컴파일 경고 0 (ds-cuda nvcc mock 빌드 스크립트 안내 메시지만 존재).

## 확정된 결정
- `crates/ds-models`/`crates/ds-cuda`는 수정하지 않음. 프롬프트 토큰 수는 `ds-server`에서 엔진과 동일한 ChatTemplate 규칙(`MuseGlimmer`는 ` to=user<|message|>` 접미 포함)과 로드된 `Tokenizer`로 계산.
- `AppState::new`(테스트 기본)는 내장 토크나이저 사용, 실서버는 `with_tokenizer`로 `load_engine`이 반환한 실제 토크나이저 주입.
- 대기열 포화는 503 대신 즉시 429로 응답.

## 실패한 시도
- 없음. (Windows Python 기본 cp949 인코딩으로 main.rs 읽기 실패 → `encoding='utf-8'`로 해결)

## 다음 할 일
- 브랜치 `fix/p0-server-safety-guards` 푸시 완료 후 PR 생성·머지 및 실운영 `:8096` 전환 검증.
- 실서버 기동 시 `DS_SKIP_WARMUP` 미설정 상태에서 `/health`가 워밍업 후 200으로 전환되는지 확인.
