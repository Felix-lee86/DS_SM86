# HANDOFF — DS_SM86 (Phase 6-2: W8A8 2-Stream 더블 버퍼 프리필)

## 현재 상태
- **완료:** W8A8 프리필 5개 투영(Q/O/Gate/Up/Down)에 2-Stream 더블 버퍼 겹치기 구현.
  - `convert_stream`(논블로킹) + `CudaEvent` 2개(슬롯별 완료/해제 교대)로
    투영 `i` cuBLASLt INT8 GEMM 중 `i+1` NVFP4→INT8 변환을 `cuStreamWaitEvent`로
    겹침. 호스트 동기화(`cuStreamSynchronize`) 0회.
  - 슬롯 A(`w8a8_weight_i8`/`w8a8_weight_scale`)·슬롯 B(`w8a8_weight_i8_b`/
    `w8a8_weight_scale_b`) 교대(Q0/O1/Gate0/Up1/Down0). Gate/Up 스케일은 SwiGLU까지
    보존하도록 전용 버퍼 유지. 레이어 종료 시 두 이벤트로 크로스 레이어 펜스.
  - `DS_W8A8_2STREAM=0`이면 기존 1-버퍼 직렬 경로로 폴백.
- **완료:** `driver.rs`에 `cuStreamWaitEvent`/`cuMemGetInfo_v2` 래퍼 추가.
- **완료:** VRAM 동적 가드(`engine.rs`): 추가 더블 버퍼(~132.9MB)를 로드 시
  `cuMemGetInfo_v2`로 `used + extra <= 23,040 MiB` 및 가용 메모리 검사 후에만 할당.
  예산/할당 실패 시 추가 버퍼 `None` → 기존 직렬 경로 안전 폴백.
- **검증:** `cargo test --workspace --offline` 전 크레이트 PASS
  (ds-core 90, ds-cuda 151, ds-models 38, ds-pack 2, ds-server 15).

## 확정된 결정
- 더블 버퍼는 기존 아레나가 아닌 별도 `DeviceBuf`로 런타임 가드 통과 시에만 할당해
  예산 초과 시 실제 메모리 절약과 직렬 폴백이 가능하도록 했다.
- 슬롯 이벤트 2개로 변환 완료/슬롯 해제를 교대로 기록해 호스트 동기화 없이
  양방향 의존성을 처리한다.
- `MuseGpuSession::synchronize`는 실패 폴백 경로에서도 안전하도록 두 스트림을 모두 동기화.

## 실패한 시도
- 없음. 초기 컴파일/전 크레이트 테스트 1회 통과.

## 다음 할 일
- Linux RTX 3090 실제 Muse 30B 8K/16K 프리필에서 `DS_W8A8_2STREAM=0` 대비
  end-to-end 속도(목표 1,921 → 2,300~2,500+ tok/s)·수치 A/B 측정.
- 실측 피크 VRAM이 23,040 MiB 한도 내인지 확인하고 필요 시 슬롯 크기/가드 상수 조정.
