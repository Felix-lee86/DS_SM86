# HANDOFF (2026-12-29 21:18 KST)

## 1. 현재 상태
- **완료:** `DS_SM86` `v3.1.0` (`main` `0738b7a`, 태그 `v3.1.0`) 릴리즈·GitHub 푸시·프로덕션(`/projects/DS_SM86`) cubin 19종(`spill 0`) + `ds-server --release`(`WARN=0`) 빌드 완료.
- **운영 중:** 서버 라인업 `qwen4-dolsoe` (`Qwen4-35B-A3B FITQ2 3.75bpw`, `v3.1.0`, `:8096`, `ctx=393216`, `kv=int8`, `spec=true`, `vision=true`, `ko_gate=1.0`, `ubuntu:24.04` + 호스트 CUDA 12.6 마운트). GPU1(`10,438 MiB`) 무접촉.
- **이관 완료:** `Hy4.1-flash-FITQ2-3.05bpw` (`125파일, 89.79 GB`) HDD(`/mnt/data/archive-models/Hy4.1-flash-FITQ2-3.05bpw`) 무결성 검증 이관 및 SSD 삭제 완료(서버 라인업 미등재, `/projects/scratch` 가용 `326G`).
- **문서·조사 완료:** 3분리 누적 개발 일지(`docs/DEVLOG_DENSE.md`, `docs/DEVLOG_MOE.md`, `docs/DEVLOG_KERNEL.md`) 생성·푸시 완료. 차기 3대 과제(4명 동시성 / Gemma 4 향단이 엔진 / Mistral 5 Nano 대형 MoE) Pi 읽기 전용 사전 조사 완료 및 워커 전원 아카이브.

## 2. 확정된 결정
- **Hy4.1 정책:** 개발 의의 달성으로 종료, HDD 아카이브, 서버 라인업 미등재.
- **Qwen4 FITQ2 `v3.1.0` 기본값:** 자동 `INT8 384K(393216)`, 백그라운드 PLE+임베딩 100% RAM 워밍(`POSIX_FADV_RANDOM` + 16 KiB + `MADV_POPULATE_READ`, `compact_stall=0`), `KO-Gate α=1.0`, `AR==Spec 3/3` 무손실.
- **개발 일지 체계:** `POSTMORTEM.md` 단일 누적 대신 `DEVLOG_DENSE.md` / `DEVLOG_MOE.md` / `DEVLOG_KERNEL.md` 3개 파일에 모델·계층별 누적 기록.
- **도커 런타임:** `lineup.sh`의 `qwen4-dolsoe`는 서버 부재 이미지(`strata-opt:sm86`) 대신 `ubuntu:24.04` + `/usr/local/cuda/lib64:ro` 마운트 사용(KISS).

## 3. 실패한 시도 (재시도 금지)
- `Hy4.1`: S28 `PF-CUBLAS`, S29 `DECODE-DP4A`, S30 메인 스트림 투기 H2D, 512-정렬 프리픽스 재개(MoE 분배 변화로 비트 불일치).
- `Qwen4`: Phase 1 H3(SwiGLU 재계산 `+317.6 µs`), H4(fence+티켓 `+137.3 µs`), 1 MB 순차 PLE 워밍(MGLRU `compact_stall` 35 GiB 회수), Phase 2A/2B H10(174 reg / 64 reg 760B spill), `split` 4블록, `NST=6`.
- 서버 테스트: `cargo test -p ds-server` 실행 시 `CUDA_VISIBLE_DEVICES=""` 미지정 시 GPU 열려 `health_ok` 실패.

## 4. 다음 할 일 (대표 승인 후 착수)
- 차기 3대 트랙 우선순위 확정 후 착수(조사 보고서 보존 경로: 아티팩트 `scratch/`):
  1. **동시 사용 최대 4명(`max_running=4`)**: `scratch/res_concurrency_4.md` (Muse/Qwen4 고정 4슬롯 파티션 + M=1..4 배치 AR).
  2. **Gemma 4 전용 향단이 엔진(포크)**: `scratch/res_hyangdan_gemma4.md` (26B-A4B MoE + 31B/12B/E4B Dense, direct-scale RMSNorm, p-RoPE, raw `Wk x` 전역 KV).
  3. **Mistral 5 Nano 대형 MoE(`NemoChonk-Nano-95B-A7B`)**: `scratch/res_mistral_nano_moe.md` (RAM 100% 상주 33.6~44.9GB, GDP 32 + NoPE DSA 8 + MTP 1층).
- 선택 보완: Qwen4 `ko_gate_rank1.bin` 베이스 모델 기준 재학습(현재 Unbound 모델 기준이라 `axis_quality` 한자 15자 잔존).
