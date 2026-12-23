# HANDOFF.md — DS_SM86 현재 상태 스냅샷 (2026-12-23)

## 1. 현재 상태
- **저장소/브랜치:** `DS_SM86` (`https://github.com/Felix-lee86/DS_SM86`), `main` 병합·푸시 완료, Linux `/projects/DS_SM86` `main` 릴리즈 빌드 동기화 완료.
- **서버/GPU 상태:** 사용자 지시에 따라 `:8096` 상시 서빙 미기동. GPU0(RTX 3090) `1 MiB` 비움, GPU1(RTX 3060) `10,726 MiB` 무접촉, 전력 캡 `290 W` 유지.
- **최종 실측 완료 (RTX 3090 24GB 1장, `290 W`, 8 cubin 116함수 `spill 0 B`, `cargo test` 291 PASS / 경고 0):**
  - **순수 콜드 프리필:** 4K `2,902.8` / 16K `3,076.6` / 32K **`3,103.4 tok/s` (`9.90 s`)** / 512K Full-VRAM **`3,013.0 tok/s` (`167.1 s`)** / 1M Zero-Copy Pinned **`2,508.7 tok/s` (`392.2 s`)**.
  - **1M 풀 컨텍스트 디코드 (989K ctx):** 64-CTA 병렬 스크리닝 + 1-Shot VRAM 스테이징으로 **`34.9 ms/rnd` (`152.5 tok/s`, 128 tok `1.24 s`)**, 45-tok 델타 **`116.0 ms`** (ALL-3 `3/3` 정확; 단일 MID 1건만 `'LYRA-5002'` 1자 오타).
  - **트랙 ① 블록 KV 실조립 (`block_kv_store.rs`):** 순서 역전 `C+A+B` (`90K`) **`40,828.5 tok/s` (`2.205 s`)**, 콜드 출력 100% 동일; 앞머리 변경 `B+C` `33,342.9 tok/s` (2/2 PASS).
  - **트랙 ② 완전 콜드 1M 질문-우선 선별 (`selective_prefill.rs`, 기본 `DS_SELECTIVE_PREFILL=0`):** 생전 처음 보는 1M 문서 **`5.70~5.82 s` (`170K~173.4K tok/s`)**, **`4/4` 100% PASS**, VRAM `19.3 GiB`.
  - **표준 디코드·무손실 게이트:** `sparkDash 8종` `T=0.0` `318.2` / `T=0.7` `345.6 tok/s`, `AR M=1` (`46.66 tok/s`) 대비 **`direct 8/8 · cross 8/8 LOSSLESS`**, `U+FFFD = 0`.
- **문서·레포 정비:** `README.md` 전면 최신화, 커뮤니티 공유용 정식 보고서 `docs/BENCHMARK_REPORT_2026-12-23.md` 발행.

## 2. 확정된 결정
- **하드웨어 제약:** `CUDA_VISIBLE_DEVICES=0` 단독, `power.limit=290 W` 의도적 설정(변경 금지), GPU1 절대 무접촉, `:8096` 자동 상시 서빙 금지(사용자 필요 시 직접 기동).
- **프리필 코어:** 1-Pass 융합 3종(`fitq_i32_qgkv_prep_append`, `fitq_i32_swiglu_down_quant`, `fitq_i32_postnorm_rmsnorm_quant`), FA2 Hybrid `INT8 QK + FP16 PV (f32.f16)`, 2-Level Exact-Bound Sparse(`DS_FA2_SPARSE_TOPK=64`), DFlash2 `2368` 꼬리 청크 통합.
- **1M 디코드:** `<= 512K` VRAM은 100% Full-Exact `attn_mma_i8_kernel` 유지, `> 512K` Far 구간만 64-CTA Per-Head Fair Top-K(`rad_alpha=0.25`) + 1-Shot VRAM 스테이징 + `attn_mma_i8_sparse_kernel`.
- **비-행렬곱 2대 트랙:** `DS_BLOCK_KV=1`(기본 ON, Exact Prefix보다 길 때만 발동), `DS_SELECTIVE_PREFILL=0`(기본 OFF, 1M 초고속 콜드 질의 시 `=1` 옵트인).

## 3. 실패한 시도 (재시도 금지)
- FA2 `PV`의 `mma.m16n8k16.f16.f16` + 매 반타일 FP32 변환(`+131 ms` 악화), `#pragma unroll 2`로 인한 `o[16][4]` 스택 256B 스필.
- `fa2_decode_screen_16h_kernel` 16-헤드 raw score `max` 통합(노름 큰 헤드 독점으로 니들 탈락 → Per-Head Fair Top-K로 해결).
- `OnceLock::get_or_init` 내부 자기 재귀 호출(CPU 데드락), 로컬 untracked 파일 `16이면`은 절대 `git add` 금지.

## 4. 다음 할 일
- 사용자 선택 대기: ① 필요 시 `README.md` 프로필 커맨드로 `:8096` 수동 기동 ② 능동 드래프터 Phase 3 (오프라인 LoRA 학습·검증·핫스왑, `/projects/DS_SM86/online_collect_shards` 활용) ③ 1M 단일 MID 니들 1자 오타 원인 미세 튜닝(`DS_DECODE_SPARSE_TOPK` 또는 경계 블록 ±1 확장).
