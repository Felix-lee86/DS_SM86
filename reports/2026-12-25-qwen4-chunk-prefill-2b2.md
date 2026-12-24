# Qwen4-35B-A3B Phase 2B-2 — 청크 프리필 엔진 결과 (RTX 3090, 2026-12-25)

브랜치 `feat/qwen4-phase2`. 신규: `kernels/sm86/qwen4_prefill_sm86.cu`(+`qwen4_pf_decode.cuh`), `crates/ds-cuda/src/qwen4_chunk_prefill.rs`, `qwen4_cublas.rs`.
기존 M≤8 검증창·Muse 파일·기존 .cu 9개·Cargo.toml/lock·`cublas_bf16.rs`는 수정하지 않았다(작은 접근자 추가만: `qwen4_qsa.rs` 10줄, `qwen4_verify.rs::head_last_row` 10줄, `lib.rs` 2줄).

## 1. 속도·TTFT·VRAM (Before / After / Seppia) — 1차 실측
| 컨텍스트 | Before 창 프리필(M=8) | **After 청크 M=2048** (DFlash2 적재, NIAH 3/3) | Seppia 기준 | After/Seppia |
|---|---|---|---|---|
| 32K | 636 tok/s · 51.5 s | **3,988 tok/s · 8.22 s** (무드래프터 4,075) | 8,746 | 0.46× |
| 128K | 595 tok/s · 220 s | **3,842 tok/s · 34.1 s** | 8,131 | 0.47× |
| 256K(262,000) | 546 tok/s · 480 s | **3,518 tok/s · 74.5 s** | 7,287 | 0.48× |
| 피크 VRAM(nvidia-smi 전체, wgp 324 MiB 포함) | 22,095 MiB(256K) | 16,943 / 19,481 / **22,837 MiB** | 23,854 | 목표 ≤23,000 충족 |

**Seppia 기준선은 돌파하지 못했다**(약 0.46~0.48×, Before 대비 6.1~6.4배). 이유와 남은 경로는 §5.
M 스케일(32K, 기본 설정): M=512 3,049 / 1024 3,613 / 2048 4,014 tok/s.

## 2. 정확도·게이트
- 32K / 128K / 256K 3바늘(15/50/85%) **전부 3/3 정확 추출**(M=1024·2048, DFlash2 `--spec` 포함). 32K에서 **AR == Spec 34/34 토큰 일치**.
- 층·단계별 대조(`dbg`): 8토큰 청크가 M≤8 창 경로와 층 0~12 모든 버퍼 cos 1.000000.
- 최종 로짓 cos (청크 vs 창(M=8 TC)); 창 vs 순차 AR 노이즈 바닥은 1K 0.99983 / 2.1K 0.99951 / 4K 0.99976:

| 설정 | 1K | 2.1K | 4K(QSA) | 32K 속도 |
|---|---|---|---|---|
| 기본(`PF_HL=0`, fp16 hi 단일) | 0.9979 | 0.9949 | 0.9894 | 4,0xx tok/s |
| `PF_HL=3`(bf16 exact·dense hi/lo) | 0.99987 | 0.99988 | 0.9892 | 3,378 |
| `PF_HL=7`(전 GEMM hi/lo) | 0.99994 | 0.99999 | 0.9978 | 2,297 |
- Top-1은 전 구간 일치. 4K QSA 구간 cos는 top-512 블록 선택의 불연속(수치 노이즈 → 선택 뒤집힘)에 의해 증폭되며 청크 크기(128~2048)와 무관하게 동일(결정적). 게이트 "4K cos ≥ 0.999"는 **기본 모드에서 미달(0.989)**, `PF_HL=7`에서도 0.9978.
- 정확도 원인 규명 1건: 텐서코어 fp32 누산(절단)이 긴 K 사슬에서 편향 → mma 8~16개마다 fp32 레지스터 플러시로 해소(300토큰 cos 0.9964→0.99999).

## 3. 단계별 프로파일 (32K, M=2048, `PF_PROFILE=1` 동기화 측정, µs/token)
attn_core 40.0 · hc(정규화+HC GEMM) 45.3 · gdn_rec 28.0 · moe_gu 31.8 · moe_dn 25.0 · gdn_proj 24.1 · qsa_idx 10.1 · gdn_out 8.3 · attn_proj+out 7.9 · moe_act/red 7.9 · shared 4.0 · ple 2.7 · route 2.5 → 합 ≈ 237 µs/tok(+ 호스트 입력 준비 69 µs/tok는 GPU와 중첩됨).
nsys 커널(32K): `pf_gemm_moe2` 24.1%(1,457 µs/호출 ≈ 37 TFLOPS) · `pf_attn_tc` 16.5% · cuBLAS cutlass dense 11.8%+ · `pf_gdn_rec2` 8.0% · `qwen4_hc_norm_rht_f32` 6.1% · `pf_epilogue` 5.0% · `pf_cvt_f16` 4.2%.

## 4. 구현 요약
1. dense 투영: FITQ/plain8/BF16 → **f16 언팩 + `cublasGemmEx`(FP16 입력·FP32 누산)** + 에필로그(frac·Σx, s_row, unit). 수제 GEMM(13~19 TFLOPS) 대비 dense 2~3배.
2. MoE: GPU 정렬(count/plan/scatter) + **그룹 GEMM v2**(smem cp.async 3단 B 타일 + 레지스터 FITQ 디코드 + mma.m16n8k16, M=1024 기준 2.7배 ↑, M=2048에서 ≈37 TFLOPS).
3. GDN: conv 구간 병렬 + 점화식 v 4분할(블록 128개, smem 패딩) + 게이트 정규화. 상태·conv 링은 M≤8 경로와 호환.
4. 어텐션: GQA 공유 텐서코어 QKᵀ(hi/lo q) + f32 PV(`pf_attn_tc`, 기존 대비 3.3배), QSA 블록 점수 쿼리 16타일 텐서코어(`pf_qsa_score_tc`, 256K에서 점수 커널 DRAM 재읽기 제거).
5. 핸드오프: 마지막 행을 검증창 head로 넘기고, DFlash2 탭은 드래프터 윈도(마지막 2056)만 8행씩 적재 → `spec_continue` 직결.
6. VRAM: FP16 KV에서 미사용인 ks/vs(336 MiB) 영역에 청크 스크래치를 얹고, 수명이 겹치지 않는 버퍼를 별칭(y_gu←gate_rot, y_dn←qkv|cvb).

## 5. 한계와 다음 단계(우선순위)
- fp16 TC(피크 71 TFLOPS) 파이프만으로는 활성 FLOP 5.4 GFLOP/token 때문에 상한이 ~8K tok/s이고 현 구현은 그 절반. Seppia 돌파에는 **INT8 `mma.m16n8k32.s8`**(MoE·dense) 또는 fp16-acc가 필요하다. 이번에는 시도하지 않았다: ①FITQ 정수 코드(q−floor(c))가 t5/t6에서 int8 범위(±127)를 넘을 수 있어 범위 전수 점검이 선행돼야 하고 ②INT8 활성 노이즈가 QSA 선택 불연속을 더 증폭할 위험이 있다(NIAH로 판정 필요).
- 비GEMM 오버헤드(에필로그 5%·cvt 4%·HC 6%·gdn_rec 8%)는 융합 여지가 있다(예: s_row를 소비 커널에 흡수, 변환을 생산 커널에 융합).
- 호스트 입력 준비(69 µs/tok, 단일 스레드)는 GPU가 2배 빨라지면 병목 → 멀티스레드화 필요.
- ncu는 이 서버에서 `ERR_NVGPUCTRPERM`으로 사용 불가(nsys만 가능).
