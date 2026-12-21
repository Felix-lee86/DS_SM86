# HANDOFF — DS_SM86 (fix/p0-engine-kv-spec-guards)

## 현재 상태
- `fix/p0-engine-kv-spec-guards`에서 P0 엔진 경계·취소·무손실·Circuit Breaker 안전장치 5건 구현 완료(`crates/ds-models`, `crates/ds-cuda`만 수정).
- 1) Near KV 경계 가드: `near_kv_window_in_bounds`로 `pos + rows <= near_cells`를 checked_add로 검증. `muse_verify_graph_eligible`/M=16 검증창 및 M=1 그래프 진입 차단 후 eager/Far 폴백. 경계 `pos=32,753 + 16 > 32,768` 차단 회귀 테스트 추가.
- 2) 취소 안전 RAII: `ScopeDropGuard`를 `run_completion_with_callback`/`warmup_gpu_decode`에 적용. 정상·오류(`?`)·panic/drop 시 `finish_request_cleanup()`이 `cuStreamSynchronize`(메인·컨버트 스트림) 완료 후 `precomputed_token`/DFlash2 `reset_session()`(`captured_rows`/`capture_mask`/ring/prefill 초기화)과 KV `committed_kv_len=0`을 순서대로 정리.
- 3) `temp > 0` 투기 D2H 동기화·무손실: `copy_logits_d2h_and_sync`/`copy_logits_rows_d2h_and_sync`에 D2H 직전·직후 `stream.synchronize()` 보강. `gpu_spec_verify_enabled`로 GPU M=16 검증창은 greedy 전용, `temp > 0`은 단일 토큰 비투기 경로로 안전 폴백. 몬테카를로 24,000회 rejection sampling 분포 일치 회귀 테스트 추가.
- 4) Circuit Breaker: `guards.rs`에 `first_non_finite_logit`/`reject_non_finite_logits`(NaN/Inf 즉시 경고+중단), `RepeatTokenGuard`(동일 토큰 64회 연속 기본, `DS_MAX_REPEAT_TOKEN` 양의 정수 오버라이드) 추가. 디코드 루프·GPU 샘플링/검증 로짓 검사 경로에 연결.
- 5) 다중 수락 토큰 순차 필터: `DecodeOutputFilter`가 최대 16개 토큰을 1개씩 순회하며 스톱 토큰 ID/스톱 문자열 시퀀스 즉시 중단·이후 토큰 폐기, `Utf8StreamDecoder`로 멀티바이트 경계 보존. `InferenceEngine::with_stop_sequences/set_stop_sequences` 제공.
- `cargo test --workspace --offline`: 전 크레이트 320/320 PASS(컴파일 경고 0; 로컬 nvcc 부재 build.rs mock 안내만 환경 경고).

## 확정된 결정
- `ds-core`/`ds-server`/커널은 수정하지 않고 `ds-models`(`guards.rs` 신설 포함)과 `ds-cuda` 범위에서 최소 침습으로 구현.
- 회로 차단 임계값 미설정/0/파싱 실패는 안전 기본값 64로 폴백. 64번째 연속 동일 토큰까지 방출 후 이후 생성 중단.
- Stop sequence 매칭은 디코딩된 UTF-8 텍스트 기준, 매칭 전 접두는 보류 후 미매칭 종료 시 `finish()`로 무손실 방출.

## 실패한 시도
- NaN 온도(`SamplerConfig`)는 기존 코어 계약상 greedy(`is_greedy()==true`)이므로 `temp > 0` 비활성 테스트 대상에서 제외해야 함.

## 다음 할 일
- 로컬 Git 커밋 후 `git push -u origin fix/p0-engine-kv-spec-guards`.
- `git -C C:\Users\ktit6\projects\DS_SM86 worktree remove C:\Users\ktit6\projects\DS_SM86-p0-engine`로 worktree 정리.
- 팀장(`52bffe61-12e9-47ad-8892-c445a5cb8652`)에 커밋 해시·테스트 결과·변경 요약 보고 후 자가 아카이브.
- 서버(`fix/p0-server-safety-guards`) 머지 시 `with_stop_sequences` 등 신규 API 연동 가능.
