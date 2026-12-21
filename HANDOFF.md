# DS_SM86 HANDOFF (드래프터 5ms 압축 — `perf/drafter-5ms-cut`)

## 1. 현재 상태
- 완료(커밋 `9062138`, `83dbdc5`, `origin/perf/drafter-5ms-cut` 푸시):
  - 드래프터 5층 + `draft_lm_head` NVFP4 GEMM을 `nvfp4_mma_m16_n64_bf16_kernel`(split_k+zero)로 전환.
  - conv 10개 + selector hidden BF16 투영을 cuBLAS BF16 GEMM으로 전환(미가용 시 기존 커널 폴백).
  - 드래프터 단일 CUDA Graph(`DS_DFLASH_GRAPH`) 기본 활성화(실측 `draft_ms` 5.696→5.571).
- Linux 검증: `cargo test --workspace --offline` 전 크레이트 PASS(경고 0), `build_sm86_cubins.sh` spill 0 B.
- RTX 3090 실측(T=0 한국어 산문, max_tokens 256, 안정 창):
  | 조건 | draft_ms | verify_ms | 1스텝 | 수락률 | decode_tps |
  |---|---|---:|---:|---:|---:|
  | main `d4721ae` | 8.396 | 32.391 | 40.787 | 7.47% | 44.75 |
  | 최종(그래프 기본 ON) | 5.571 | 32.878 | 38.449 | 7.33% | 46.65 |
  - nsys 드래프터 GPU 분해: nvfp4_n64 3.507(5L 2.315 + lm_head 1.100), selector_topk 0.548, bf16 0.355, attn 0.298, 기타 0.51, 호스트/D2H 0.35.
- 운영 `:8096`은 main 바이너리로 원복 완료(`ready=true`).

## 2. 확정된 결정
- `m<=16 && n%64==0 && k%256==0`만 N64 MMA, 그 외는 기존 `m16_n32`/`prefill_m64` 폴백.
- BF16 투영은 `cublasGemmStridedBatchedEx`(transa=1, A=W[n,k], B=X^T[k,m], C=out[n,m]).
- 그래프는 기본 ON, `DS_DFLASH_GRAPH=0`/`DS_CUDA_GRAPH=0`으로 폴백.

## 3. 실패한 시도 / 목표 미달 원인
- 목표 draft 2.8~3.2ms는 HBM 물리 하한과 불일치: NVFP4 가중치 2.07GB(5L 1.31GB + lm_head 0.76GB) → 936GB/s 하한 2.21ms + selector 0.55 + bf16 0.36 + attn/norm/conv ~0.7 + 호스트 0.35 = 실질 하한 ~4.2ms.
- CUDA Graph는 eager 런치가 GPU 실행 뒤에 숨어 절감 0.10ms(기대 0.81→0.1ms 불가). 과거 기본 OFF 회귀는 그래프 자체가 아닌 미프로파일링 기본 ON이 원인.

## 4. 다음 할 일
- 34~35ms 도달용 추가 최적화: selector_topk 15블록 분할 병렬(~0.4ms), N64 대역폭 550→700GB/s(~0.6ms), 호스트 트리 구성 GPU 이전(~0.2ms).
- T>0(topkp) 모드 그래프 캡처 회귀 실측.
