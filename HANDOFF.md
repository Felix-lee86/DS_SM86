# HANDOFF (2026-12-23 · 12GB 저-VRAM Stage 2 — feat/12g-low-vram-t3, main 미병합)

## 현재 상태
- 브랜치 `feat/12g-low-vram-t3`(ad1bbb1 기준, 푸시 완료). 팀장 검수 전 main 병합 금지.
- 구현: `fitq_sm86.cu` MODE=3(t3) — mma/splitws/group/group_splitws/`decode_t3_to_i8` + t4 `fitq_packed_t4_mma_lmhead_kernel`(plain8 lmhead와 에필로그 공유 `fitq_lmhead_epilogue`). SASS 50함수 전부 spill 0 B / stack 0 B.
- Rust: `FITQ_MODE_T3=3`, lm_head plain8|t4 허용(vocab 패딩은 streams도 0 채움), `fitq_cublas_mode`/`fitq_c256_eff`/`fitq_decode_to_i8_symbol`로 7296 하드코딩 일반화(t4 무변경), `low_vram.rs`(DS_VRAM_BUDGET_MIB<=12288), `fitq_t3_ref.rs`(규범 벡터 sum=33981 PASS).
- 저-VRAM 모드: embed Host 강제, 스크래치 행 1024(`DS_FITQ_PREFILL_ROWS`)가 plan/compose/prefill_batch_rows/DFlash 5탭 오프셋에 일관 적용, 기동 직후 `mem_get_info` 하드 가드(초과 시 에러 로그+cpu_sim 폴백), 단계별 `[low-vram]` 로그.
- 검증: cargo test 전부 PASS/경고 0, CUDA `test_fitq_sm86 --no-bench` t3 GEMM·splitws·group 전부 PASS(CPU 참조 비트 일치).

## 확정된 결정
- 스크래치 `rows`를 전역 축소(m_cap만이 아님): plan.rs `workspace_bytes_for_rows`로 GRAPH_WORKSPACE 1360MiB도 행 비례 축소(24GB 모드 4096행은 기존 상수·182MiB 오프셋 비트 동일).
- t3 k128 B 적재는 워프 전용(lane→6x16B 복사 48건) — 홀수 단계 __syncwarp 규약 유지.

## 실측 / 미해결
- **11,264 MiB 캡 미달성**: t3+DFlash2-t2, KV 32K, 행 1024 → nvidia-smi **11,872 MiB**(적재전 279 + 타깃 9,652 + 드래프터 1,018[코드북 디코드 201 포함] + KV풀 282 + 스크래치 531 + 기타 ~110). 극단(행 256, KV 8K)도 11,418. 12,288 예산은 통과.
- 성능(예산 12288): 프리필 4K/16K/32K = 2,162/2,034/2,030 tok/s, 32K 3-Needle PASS, sparkDash T0 평균 267, T0.7 평균 280 tok/s(AR 54~56). **AR 대비 T=0 동일성 6/8**(KO-json·KO-prose 근접 타이 분기, t4 동일 하네스는 8/8) — 커널은 비트 정확 검증됨, 원인 미규명.
- 알림: t3+`DS_DDTREE=0`+spec은 HTTP 500(미조사).

## 실패한 시도 (재시도 금지)
- `CUDA_MODULE_LOADING=LAZY`는 이미 기본 — 컨텍스트 279MiB 절감 불가.
- 서버 ssh에서 `pkill -f ds-server...`는 자기 셸을 죽임 → `pkill -x`.

## 다음 할 일
1. 팀장 결정: 캡 12,288로 상향 vs 구조 절감(w8a8_weight_i8 133MiB N-분할 디코드, 드래프터 코드북 201MiB 제거, 행 256) — `crates/ds-models/src/engine.rs`, `crates/ds-cuda/src/{low_vram,muse_gpu_exec}.rs`.
2. t3 6/8 원인 조사(t4 lm_head vs plain8, 근접 타이) — `scripts/lowvram_bench.py spark`.
