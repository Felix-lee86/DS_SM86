# HANDOFF (2026-12-23 · 이슈 #1/#2 해결 — main)

## 현재 상태
- 완료(main fb99885): 로컬·서버 `cargo test --workspace` PASS, release 경고 0, :18096 실기(정상/--require-gpu 실패 exit 1/폴백 ready=false) 및 Edge 대시보드(LIVE, 콘솔 오류 0) 검증.
- #1: `ui/index.html` 없는 ID 전수 수정(모드 버튼 `mode-*`, `m-meta`, `vram-title`), VRAM 카드 실측화(총량 0이면 "미확인").
  `ds_cuda::query_gpu_telemetry()`(cuDeviceGetName+cuMemGetInfo, 전용 스레드·Primary ctx retain, 1초 캐시).
  `/health`·`telemetry()`에 gpu_name/vram_total/used/free(null 가능)·vram_weights_bytes·gpu_error. 24GiB 하드코드 제거.
- #2: `DS_CUBIN_DIR`(build.rs, `src/cubin_dir.rs` 공유), cubin `include_bytes!` 내장(`embedded_cubins.rs`), 조회 순서 내장→런타임 env→디스크.
  `InferenceEngine::gpu_init_error()`/`record_gpu_error()`, `--require-gpu`/`DS_REQUIRE_GPU`, 실모델 적재 실패 시 ready=false(503, status=degraded).
  README Windows 가이드 추가.

## 확정된 결정
- 텔레메트리는 NVML 없이 CUDA 드라이버만 사용. 실패 시 null.
- degraded = `.fitq` 경로 지정 && !weights_loaded && gpu_error 있음. 모델 경로 없는 mock은 ready 유지.

## 실패/한계
- 서버 UFW가 18096 차단 → Edge 검증은 SSH 터널 사용. GPU0은 타 팀 학습이 /tmp/gpu3090.lock으로 점유할 수 있어 flock 필수.

## 다음 할 일
1. (없음) 이슈 #1/#2 팀장 검수·코멘트 대기.
2. 이전: 능동 드래프터 Phase 3, `DS_PREFIX_CACHE=1` 교차 스트레스 조사.
