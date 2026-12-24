# HANDOFF — 2026-12-25 (`feat/qwen4-phase2` Phase 2B-5A: MoE RT=2 + GDN TF32 텐서코어)

## 1. 현재 상태
- **완료**: 32K **6,178 tok/s**(2B-4 5,686), 128K **5,658**(5,210), 256K **4,973**(4,565), 256K VRAM **22,826 MiB(≤23,000)**.
- **목표 미달**: 목표 GPU 138 µs/tok(32K ≥7,200)에 못 미침(현재 161.9 µs/tok). MoE gu+dn −11.7, gdn_rec −5.5 µs/tok만 달성.
- MoE `pf_gemm_moe_i8r2`: 워프당 16행 타일 2개(CTA 128행), 에필로그는 smem 병합 STG.128(`pf_moe_epi`). `PF_MOE_RT=1`은 구 커널 폴백.
- GDN: `pf_gdn_chunk`(상태 S를 f32 누산 레지스터, AB/C/D 모두 `mma.m16n8k8.tf32`), `pf_gdn_wy`의 KKᵀ·QKᵀ도 TF32 mma. 스크래치 Aqk는 `[t][s]`.
- 게이트 통과: `wychk` o/S cos ≥0.9999999, NIAH 32K/128K/256K 3/3, 32K AR==Spec 48토큰, `qwen4_verify_check` PASS, `qwen4_*` 227함수 stack/spill 0, 로컬 cargo test·서버 ds-server 빌드 PASS.
- 상세: `reports/2026-12-25-qwen4-chunk-prefill-2b5a.md`. nsys(8K, 보정 후 µs/tok): moe_i8r2 ~24.7, gdn_chunk ~6.6, gdn_wy ~6.6.

## 2. 확정된 결정
- MoE는 mma·디코드·로드가 병목이 아니다(단독 제거해도 시간 불변). 남은 시간은 SM당 8워프 점유율·청크 배리어 지연이다. 기록 병합으로 dn −3.3 회수.
- GDN 상태 원본은 f32 레지스터, smem에는 tf32 반올림 사본만 쓴다(오차 비누적). Q는 e^g, K는 e^{g_C−g_t}를 smem 적재 시 미리 곱한다.
- 최종 로짓 cos는 ±0.003 잡음(INT8 반올림 경계)이다. 같은 ids의 2B-4 바이너리도 0.999 미달이다(1K 0.99178 / 2.1K 0.99307 / 4K 0.98878).

## 3. 실패한 시도 (재시도 금지)
- **MoE 출력 f16 기록**: −2 µs/tok이나 회전 기저 outlier가 소비 커널의 128열 역회전으로 퍼져 정확도 위험. 되돌림.
- mma 제거·가중치/활성 cp.async 단독 제거·디코드 마이크로 튜닝은 시간이 안 변한다(진단 표는 리포트 §3).
- 이전 라운드: 디코드 ALU 최적화, 가중치 cp.async, attn_tc2 launch_bounds(128,3/4), 서버 ncu 불가.

## 4. 다음 할 일
1. MoE 점유율: 지속형 CTA(활성 타일 1회 적재, 행 블록 순회) 또는 NST=3(동적 smem 옵트인). dn은 K=512라 CTA 고정비가 큼. `kernels/sm86/qwen4_prefill_sm86.cu` `PF_MOE_I8`, `crates/ds-cuda/src/qwen4_chunk_prefill.rs::moe_gemm`.
2. GDN K2 직렬 사슬(fetch→stash→배리어 7단계, 서브청크당 ~14 µs): K1이 Ũ/W/Aqk/Q/K를 f16으로 써서 K2 적재·smem 절반. K1 전진 대입, conv/norm/gate 융합(~5.7 µs/tok).
3. 범위 밖: `host_upload` 10.4 µs/tok(호스트 입력 준비 0.3 s/32K) 겹치기, `pf_attn_tc2` 레지스터 감축, `hc_norm` res 재기록.
- 벤치: `flock /tmp/gpu3090.lock env CUDA_VISIBLE_DEVICES=0 qwen4_prefill_bench MODEL DRAFTER|- {acc|speed|gen|wychk} --chunk 2048 [--ids-file F] [--spec]`. `PF_PROFILE`은 설정만 돼도 켜진다. NIAH는 `scripts/qwen4/niah.py make/check`.
- 서버 빠른 반복: 로컬 수정 → scp → `nvcc -O3 -arch=sm_86 -cubin qwen4_prefill_sm86.cu`(~25 s) → cargo build(~10 s). 변형 A/B는 cubin 디렉터리를 분리해 `DS_CUBIN_DIR`로 임베드.
