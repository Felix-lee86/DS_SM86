# HANDOFF — fix/muse-gpu-ctx-thread

## 현재 상태
- 완료: `MuseGpuExecutor`가 CUDA 컨텍스트 핸들을 보관하고 `open_session()`(→ `MuseGpuSession::new`) 시작 시 `ctx_set_current`로 현재 스레드 컨텍스트를 보장.
- 완료: `MuseGpuSession::launch_layer()`/`synchronize()`도 호출 스레드에서 컨텍스트를 재바인딩해 multi-thread tokio 워커에서 `CUDA_ERROR_INVALID_CONTEXT(201)` 방지.
- 완료: 컨텍스트 핸들은 Send/Sync 유지를 위해 `usize`로 보관하고 호출 시 `CUcontext`로 캐스팅.
- 완료: `cargo test --workspace --offline` 전 크레이트 PASS(84+99+20+2+9).

## 확정된 결정
- KISS: 새 추상화 없이 executor/session이 컨텍스트를 보관하고 진입점에서 `cuCtxSetCurrent` 호출.
- `MuseGpuExecutor`는 `open_session` 전에 유지되므로 컨텍스트를 정수 주소로 저장해 `Send`/`Sync` 자동 트레이트 보존.

## 실패한 시도
- `CUcontext`(=`*mut c_void`) 필드 직접 보관 시 `InferenceEngine`/`AppState`의 `Send` 바운드 위반으로 ds-server 컴파일 실패 → `usize` 저장으로 해결.

## 다음 할 일
- 없음. `fix/muse-gpu-ctx-thread` 푸시 완료.
- 관련 파일: `crates/ds-cuda/src/muse_gpu_exec.rs`.
