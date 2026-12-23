# HANDOFF (2026-12-23 · 비전 Stage 3 Zero-VRAM 엔진 통합)

## 현재 상태
- 브랜치 `feat/vision-zero-vram`(main 병합은 팀장 검수 후). Stage 3 구현·서버 E2E 검증 완료.
- `ds-cuda`: `VisionExecutor::new_shared`/`encode_shared`(세션 cuBLAS·스트림 재사용), `MuseGpuSession::vision_open/vision_encode`.
- `ds-core`: `ChatImage`, `ChatMessage.images`, `IMAGE_MARKER`(U+E000)→템플릿이 `<|patch|>`(200092)로 렌더(사용자 텍스트의 `<|`는 기존대로 이스케이프).
- `ds-models`: `vision_input.rs`(Pure Rust base64 + `image` 0.25 png/jpeg/webp/bmp + Lanczos3 + `muse_glimmer_grid_size`), `engine.rs`(`load_vision`, `encode_request_images`, `expand_image_tokens`, `overlay_image_embeds`).
- `ds-server`: content 배열(text/input_text/image_url/image/input_image) 파싱, 비전 미로드 시 이미지 요청 400, `/health.vision`.
- 서버 E2E(3090, GPU0, :18096): 1M 기동 GPU0 22,538 MiB(기존 22,530 대비 +8), 3종+전환 모두 정확, 인코딩 ≈ 441 ms/장.

## 확정된 결정
- 정규화 기본 `VisionNorm::HALF`(`DS_VISION_NORM=imagenet`로 A/B; 출력 정확도 동일 수준). `vision_golden_parity`는 IMAGENET 유지.
- `DS_VISION_PATH`(미지정 시 모델 디렉터리 `vision.safetensors`), `DS_VISION_MAX_TOKENS`(기본 1024, ≤4096).
- 스크래치: 활성화=`w8a8_out_i32`, 가중치 Ping-Pong=`w8a8_out2_i32`(요청 시작 시 1회, 프리필 전이라 충돌 없음). 크기 초과 이미지는 400/오류.
- 이미지 포함 요청은 VRAM/RAM/Block-KV/Lego 매칭·저장·selective prefill 전부 우회(KV 오염 차단), 요청 후 세션 리셋. 텍스트 전용은 무변경.
- 토큰 이동(CUDA graph M1)은 이미지 구간에서 우회.

## 실패한 시도 (재시도 금지)
- 사용자 content에 리터럴 `<|patch|>`를 넣는 방식: 템플릿 이스케이프(`< |`)로 토큰화 안 됨 → 마커 방식으로 해결.

## 다음 할 일
1. 잔여 +8~10 MiB(cubin 모듈·복사 스트림·이벤트) 추가 절감 필요 시 지연 로드/모듈 해제 검토(`crates/ds-cuda/src/vision.rs`).
2. 인코딩 441 ms 최적화(호스트 memcpy·분할 GEMM·어텐션), 다중 이미지/긴 이미지 한도 검증.
3. 팀장 검수 후 `main` 병합, `:8096` 배포 시 `DS_VISION_*` 확인.
