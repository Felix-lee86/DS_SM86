# HANDOFF — Muse 30B 첫 디코드 로짓 0 원인 추적·수정

## 현재 상태
- 브랜치 `fix/muse-zero-logits-trace`: 실 GPU 첫 디코드 로짓 전부 `0.0` 원인 발견·수정·검증 완료.
- 원인: `ds-cuda/src/driver.rs`의 `cuMemcpyDtoHAsync_v2` 래퍼가 HtoD용 typedef/인자 순서(`CUdeviceptr, *const c_void`)를 그대로 사용해 **dst 호스트 포인터와 src 디바이스 포인터가 뒤집혀 호출**됨. 결과적으로 D2H가 아니라 호스트의 0 버퍼를 디바이스로 H2D 복사했고, `logits_host`는 초기 0 그대로 남아 모든 로짓이 0이 됨.
- 수정: `FnCuMemcpyDtoHAsync = fn(*mut c_void, CUdeviceptr, usize, CUstream)` 별도 타입 도입 및 `memcpy_d2h_async`/`memcpy_d2h_async_at` 인자 순서 교정.
- 진단 보강: `DS_DEBUG_LOGITS=1` 첫 디코드 스텝에서 `after_embed`, `after_layer0`, `after_layer51`, `after_final_norm` 각각 `first4/min/max/nonzero` 1줄 stderr 출력. CUDA D2H 원시 주소 복사 추가, BF16 통계 순수 디코더 단위 테스트 추가.
- 실 GPU(RTX 3090, Muse `.basalt` v2) 검증: 첫 디코드 로짓 `min=-68.055878 max=72.055634 nan=0 top5=[1428,122,147001,5393,141085]`, 4단계 trace 모두 nonzero(임베딩 6103/6656, layer0/51/final_norm 6656/6656), 응답 정상 생성.
- `cargo test --workspace --offline`: 전 크레이트 PASS(ds-core 86, ds-cuda 123, ds-models 25, ds-pack 2, ds-server 15).

## 확정된 결정
- HtoD/DtoH 비동기 심볼 타입을 분리해 ABI 인자 순서를 타입으로 강제한다.
- 디버그 통계는 `DS_DEBUG_LOGITS=1`일 때만 동작하며 추론 기본 경로 할당/동작에는 영향 없음.
- 실 GPU 검증은 서버 작업트리에 패치 적용·빌드·HTTP 요청 후 원복했고, 정식 반영은 로컬 커밋/push로 진행.

## 실패한 시도
- 로컬 Windows에는 nvcc/CUDA 드라이버가 없어 실 GPU 검증은 Linux 서버에서 수행.
- 디버그 초기 버전이 깨진 `memcpy_d2h_async_at`를 사용해 readback 시 디바이스 버퍼를 0으로 덮어썼음(동일 원인); DtoH 수정 후 정상.

## 다음 할 일
- push된 `fix/muse-zero-logits-trace` PR 생성/머지 후 서버 배포.
- 후속 정합성(이번 범위 밖): `output_norm` centered 여부, `output_multiplier`/softcapping, attention `q_scale`, 샘플링 품질 튜닝.
