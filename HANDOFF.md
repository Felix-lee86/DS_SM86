# HANDOFF — Muse v2 VRAM 가중치 + GenerationArena 실제 추론 연결

## 현재 상태
- `crates/ds-cuda`:
  - `MuseVramWeights::load_from_pack` 추가(기존 `load`와 동일 계약의 명시적 진입점).
  - `MuseGpuExecutor::context()` 접근자 추가.
  - `MuseGpuSession`/`PinnedBuf`에 스레드 소유 이동용 `Send` 구현(호출 전 컨텍스트 바인딩 전제).
- `crates/ds-models/src/engine.rs`:
  - `MuseGpuState`가 `MuseVramWeights`, 1회 공개된 `MuseGpuSession`, 선할당 `GenerationArena`,
    KV/스크래치 VRAM 버퍼와 Pinned 호스트 버퍼를 소유. drop 순서 보장으로 수명 안전 확보.
  - `InferenceEngine::load_muse_vram_weights(&WeightPack)`이 `.basalt` v2만 허용해
    텐서 매핑 → 아레나 예산 검증/선할당 → VRAM 가중치 스트리밍 업로드 → 런타임 버퍼 선할당 수행.
  - `weights_loaded()`, `vram_weights_bytes()`, `arena_regions()` 노출.
  - `weights_loaded == true`인 CudaSm86 경로에서 52층 `MuseGpuSession::launch_layer`를
    가중치 바인딩 + 아레나 파생 포인터로 실행(프리필/디코드 공통, 추론 중 동적 GPU 할당 0회).
- `crates/ds-server/src/main.rs`:
  - `load_engine`에서 Muse + CudaSm86 + `.basalt` v2이면 VRAM 업로드 수행.
    실패 시 사유를 로깅하고 `cpu_sim`으로 안전 폴백.
  - `/health`, `/metrics`, `/admin/events` 텔레메트리에 `weights_loaded`, `vram_weights_bytes` 노출.
    `vram_used_bytes/free_bytes`도 업로드 가중치 기준으로 반영.
- 단위 테스트 5개 추가(아레나 예산/선할당, 바인딩+아레나 포인터 조합, VRAM 적재 가드,
  서버 상태 노출 등). `cargo test --workspace --offline`: 232/232 PASS.

## 확정된 결정
- VRAM 가중치는 `MuseVramWeights`의 개별 `DeviceBuf`에 적재하고, `GenerationArena`는
  예산 검증·영역 오프셋·런타임 버퍼 크기 계약으로 선할당한다(가중치 이중 할당 금지).
- `MuseGpuSession`은 로드 시 1회 생성해 재사용한다(추론 루프 내 스트림/모듈/VRAM 할당 0회).
- VRAM 적재 실패는 서버 기동을 중단하지 않고 명확 로그 후 `cpu_sim` 폴백.

## 실패한 시도
- 없음.

## 다음 할 일
- Linux/RTX 3090 서버에서 실제 `Muse-Glimmer-1.5-30B-NVFP4.basalt`로
  `--model-path` 기동, VRAM 업로드 용량/`/health` 지표 및 52층 커널 실행 E2E 검증.
- 관련 파일: `crates/ds-models/src/engine.rs`, `crates/ds-server/src/main.rs`,
  `crates/ds-cuda/src/muse_weights.rs`
