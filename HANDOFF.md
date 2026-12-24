# HANDOFF — 2026-12-25 (`feat/qwen4-phase2` Phase 2B-2: 청크 프리필)

## 1. 현재 상태
- **완료**: 청크 프리필 엔진(`qwen4_chunk_prefill.rs` + `kernels/sm86/qwen4_prefill_sm86.cu`/`qwen4_pf_decode.cuh` + `qwen4_cublas.rs`). 실측(M=2048, DFlash2 적재): 32K 3,988 / 128K 3,842 / 256K 3,518 tok/s(Before 636/595/546, Seppia 8,746/8,131/7,287 → **미돌파 0.46~0.48×**), 피크 VRAM 256K 22,837 MiB(≤23,000), 3바늘 NIAH 3/3(32K/128K/256K), AR==Spec(32K), qwen4_* 188함수 stack/spill 0 B, 로컬 cargo test PASS·서버 ds-server 빌드 PASS.
- 상세 리포트: `reports/2026-12-25-qwen4-chunk-prefill-2b2.md`. 실행: `flock /tmp/gpu3090.lock env CUDA_VISIBLE_DEVICES=0 qwen4_prefill_bench MODEL DRAFTER|- {acc|speed|gen|dbg|dbg2} --ids-file F --chunk 2048 [--spec]`.
- 환경변수: `PF_HL`(1=bf16 exact·라우터, 2=dense, 4=MoE hi/lo, 기본 0), `PF_CUBLAS/PF_MOE2/PF_ATTN_TC/PF_SCORE_TC/PF_REC2`(=0이면 구 커널), `PF_PROFILE=1`(단계별 시간).

## 2. 확정된 결정
- dense는 f16 언팩+cublasGemmEx(수제 GEMM 13~19 TFLOPS 폐기). MoE는 smem cp.async 3단 + 레지스터 디코드(37 TFLOPS @M=2048).
- 텐서코어 fp32 누산은 절단 편향 → mma 8~16개마다 fp32 플러시 필수. 청크 크기와 무관하게 결과 비트 동일(결정적).
- 청크 스크래치는 FP16 KV 미사용 ks/vs 영역에 얹고 y_gu/y_dn은 별칭(M=2048 256K 22,837 MiB).
- 기본 모드(HL=0) 속도 우선: 4K QSA cos 0.989(Top-1·NIAH 정상). 정확도 모드 `PF_HL=7`: 0.9978, 속도 2,297 tok/s(32K).

## 3. 실패한 시도 / 함정
- 활성 hi 단일 f16만으로는 cos 0.99 수준: 원인은 활성 정밀도가 아니라 TC 누산 편향(플러시로 해결)이며 4K는 QSA top-512 선택 불연속이 증폭(재시도 불필요).
- `pf_gdn_rec2` v 분할은 패딩 전엔 v1보다 느림(smem 4-way 충돌) → 패딩 후 1,289 µs(v1 1,771). 다음 타일 선읽기는 효과 없음.
- ncu 사용 불가(ERR_NVGPUCTRPERM). 벤치 중 빌드 금지(CPU 경합).

## 4. 다음 할 일
1. INT8 `mma.m16n8k32.s8`(MoE `pf_gemm_moe2` 변형 + dense는 `qwen4_cublas.rs::gemm_i8_nt`): 먼저 FITQ 정수 범위(t5/t6 ±127 초과 여부) 전수 점검, 활성 per-token 스케일 양자화, NIAH로 판정.
2. 에필로그·cvt·HC 융합, 호스트 입력 멀티스레드, `pf_attn_tc` PV 텐서코어화.
- 파일: `crates/ds-cuda/src/qwen4_chunk_prefill.rs`, `kernels/sm86/qwen4_prefill_sm86.cu`, 벤치 `bin/qwen4_prefill_bench.rs`, NIAH `scripts/qwen4/niah.py`.
