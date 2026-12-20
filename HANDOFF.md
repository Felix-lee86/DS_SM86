# HANDOFF — feat/phase2-engine-gpu-wire

## 현재 상태
- 완료: CRLF 환경에서 실패하던 meta 계약 테스트 2건을 줄바꿈 정규화로 수정.
- 완료: `InferenceEngine`에 `ExecutionBackend::{CpuSim, CudaSm86}` 백엔드 선택/폴백 연동.
- 완료: Muse 자동 GPU 선택(드라이버+cubin 검증 성공 시), 미가용 시 안전한 CPU 폴백, 명시적 `with_backend(...)` 지원.
- 완료: `cargo test --workspace --offline` 전 크레이트 100% 통과(크레이트별 결과 모두 ok, 실패 0).

## 확정된 결정
- GPU 가용성 판정은 `load_default_registry()` + `MuseGpuExecutor::new()` + `open_session()`/`synchronize()` 성공 여부로 확인한다.
- Nano(`Mistral5Nano`)는 항상 `CpuSim`을 사용한다.
- GPU 경로는 이번 단계에서 `MuseGpuSession` 준비와 52층 디스패치 트레이스 검증/동기화까지만 연결하고, 실제 가중치·아레나 바인딩 커널 런치는 후속 단계에 둔다.
- 기본 `InferenceEngine::load`는 Muse에서 GPU 가용 시 자동 `CudaSm86`, 아니면 `CpuSim`을 확정한다.

## 실패한 시도
- 없음.

## 다음 할 일
- 후속 단계: Muse 가중치/아레나 실제 바인딩을 채워 `MuseGpuSession::launch_layer`로 실제 커널 실행 연결.
- 관련 파일: `crates/ds-models/src/engine.rs`, `crates/ds-models/src/lib.rs`, `crates/ds-models/src/models/*/tests.rs`
