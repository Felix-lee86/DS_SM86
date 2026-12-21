# Muse 30B 배치 프리필(16토큰 청크) — 2026-12-21 (feat/phase5-w8a8-batch-prefill)

## 현재 상태
- `MuseGpuSession`에 배치 프리필 실행 경로를 추가했다.
  - 16토큰(`MUSE_PREFILL_BATCH_ROWS=16`)부터 `token_embd_lookup_nvfp4`를 `rows=16`으로 1회 런치.
  - 52층 각각을 `StepMeta::sequential` 인과 마스크로 실행하고, 선형 투영은 기존 `nvfp4_verify_m17_lut_kernel` 배치 GEMV(M=16)를 사용한다.
  - 각 레이어 종료 시 `kv_commit_batch_kernel`(신규, `kv_stage.cu`)로 WindowKvScratch 16행을 SWA 링/Global Near/Far Pinned에 커밋한다.
  - 마지막 행 은닉 상태로 최종 norm → LM-head 로짓을 계산해 기존 프리필 계약을 유지한다.
- cuBLASLt W8A8 라이브러리를 세션에서 로드해 가용성(`w8a8_available`)을 확인하고, 미가용·`DS_PREFILL_BATCH=0`·잔여 <16이면 기존 M=1 경로로 100% 폴백한다.
- 로컬 Windows `cargo test --workspace --offline`: 259/259 PASS (88+126+28+2+15).
- Linux 서버 `strata-opt:sm86`에서 `kv_stage.cu` 컴파일 확인(커밋 커널 35 regs, spill/stack 0).

## 확정된 결정
- KISS 원칙에 따라 배치 투영은 이미 검증된 NVFP4 M=1..17 배치 GEMV 커널을 재사용했다(수치 규칙 보존, 별도 INT8 가중치 변환 버퍼 불필요).
- 배치 KV는 attention이 스크래치를 읽는 기존 M=17 검증 계약을 유지한 뒤, 커밋 커널로 확정 저장소에 반영한다.
- W8A8 cuBLASLt 경로는 가용성 판정 기반으로만 게이트하며, 미가용 시 M=1 폴백 계약을 지킨다.

## 실패한 시도
- 없음.

## 다음 할 일
- 실제 RTX 3090에서 Muse 30B 프리필 속도(기존 19.6 tok/s)와 `"대한민국의 수도는 서울입니다."` 출력·로짓 정합성을 측정한다.
- 필요 시 배치 GEMV를 W8A8 cuBLASLt GEMM으로 확장(전용 INT8 가중치 변환·역양자화 커널 추가).
- 관련 파일: `crates/ds-cuda/src/{muse_gpu_exec,gpu_worker}.rs`, `crates/ds-models/src/engine.rs`, `kernels/sm86/kv_stage.cu`.
