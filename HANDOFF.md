# HANDOFF — 2026-12-25 (`feat/qwen4-phase2` Phase 2B-3A: 호스트 병렬화·HC f16 융합·실값 언팩)

## 1. 현재 상태
- **완료**: 32K M=2048(DFlash2) **4,394.5 tok/s**(기존 4,006.3, +9.7%), 256K 3,637.8 tok/s·VRAM **22,824 MiB(≤23,000)**. 호스트 입력 준비 8스레드 **9.2 µs/tok**(기존 58.6; PF_PROFILE tick 61.7→10.4, 1스레드 폴백 `PF_HOST_THREADS=1`).
- HC 직접 f16 융합 `pf_hc_norm_rht_f16`(hc 45.3→33.9 µs/tok, 목표 ≤20은 미달) + dense 실값 f16 언팩 `pf_dequant_real_t2..t6`/`p8_real`로 `pf_epilogue` 제거(기본 `PF_FUSED_DEQUANT=1`, 폴백 `0`). `PF_HC_FUSE=0` 폴백.
- `qwen4_cublas.rs::gemm_f16_nt_acc16`(`CUBLAS_COMPUTE_16F`) 추가(기존 `gemm_i8_nt` 유지). 실측 속도 -2.7%·4K cos 0.9982→0.9916 → **기본 off**(`PF_ACC16=1` opt-in).
- 정확도: **32K NIAH 3/3 PASS**, 1K/2.1K/4K(자연 ids) cos 0.9953/0.9956/0.9982 Top-1 전부 일치(기존 0.9921/0.9979/0.9893). `PF_HC_FUSE=1`은 `0`과 비트 동일.
- FITQ 전수 스캔: t4/t5/t6/t3p5/plain8/int8row는 ±127 이내, **t2/t2p5/t3는 -126..+129(+127 초과 2)** → INT8 전 재중심화 필요. `unit·s_row` 최소 3.52e-4(subnormal 행 0).
- 게이트: cubins 14개/330함수 spill 0·`qwen4_*` 198함수 stack/spill 0, 로컬 cargo test PASS, 서버 ds-server build PASS.
- 상세: `reports/2026-12-25-qwen4-chunk-prefill-2b3a.md`. 실행: `flock /tmp/gpu3090.lock env CUDA_VISIBLE_DEVICES=0 qwen4_prefill_bench MODEL DRAFTER|- {acc|speed|gen|dbg} --chunk 2048 [--ids-file F] [--spec]`.

## 2. 확정된 결정
- 호스트 테이블은 `Mutex<File>` 제거 후 `read_at`/`seek_read` 포지셔널 읽기 + `std::thread::scope`(기본 min(avail,8))으로 병렬 조회(Cargo 의존성 0).
- dense 실값 f16 언팩: `w = unit·s_row·(q − CENTRE)`, `pf_epilogue` 제거. f16 가수 반올림으로 2.1K cos 소폭(-0.002) 감소하지만 4K QSA cos 0.9893→0.9982·NIAH 3/3·Top-1 유지.
- `CUBLAS_COMPUTE_16F`는 f16 출력→f32 변환 왕복(~96 MB/호출)로 작은 HC shape에서 손해 → 기본 미적용.

## 3. 실패한 시도 / 함정
- `pf_hc_norm_rht_f16`을 처음 `self.ex.lay`(layers 모듈)에서 조회해 CUDA 500 오류 → `self.pf`(prefill 모듈)가 맞다.
- 호스트 병렬화에서 부분 청크(m<self.m)가 `self.m` 크기 버퍼 전체를 chunking해 토큰 인덱스 초과 패닉 → `emb_all[..m*row_bytes]`로 슬라이스해 수정.
- ACC16 경로는 `PF_ACC16=1`로만: HC/gdn_proj 모두 느려지고 4K cos 하락 → 기본 on 금지.
- 256K에서 `host_s`가 20.6s(중첩, 벽시계 78.7µs/tok)로 측정됨 — GPU 72s 내 완전 중첩이라 속도 영향 없음(원인 미규명, 32K는 9.2µs/tok).

## 4. 다음 할 일
1. Phase 2B-3B INT8: t4/t5/t6(±127 이내)부터 `mma.m16n8k32.s8` MoE/dense(`gemm_i8_nt`), t2/t2p5/t3는 재중심화 처리.
2. Attention PV TC + GDN WY 최적화; hc dense 80회/청크의 fp16/INT8 경로(출력 소비자 융합으로 f32 변환 제거 시까지는 ACC16 금지).
- 파일: `crates/ds-cuda/src/qwen4_chunk_prefill.rs`, `kernels/sm86/qwen4_prefill_sm86.cu`, `crates/ds-cuda/src/qwen4_cublas.rs`, 벤치 `crates/ds-cuda/src/bin/qwen4_prefill_bench.rs`, NIAH `scripts/qwen4/niah.py`.
