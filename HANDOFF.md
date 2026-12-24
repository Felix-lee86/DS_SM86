# HANDOFF — 2026-12-25 (`feat/qwen4-phase2` Phase 2B-3B: INT8 텐서코어 + 어텐션 PV 텐서코어)

## 1. 현재 상태
- **완료**: 32K **5,407 tok/s**(같은 날 기준선 4,405, +22.7%), 128K **4,992**(4,119), 256K **4,427**(3,638), 256K VRAM **22,826 MiB(≤23,000)**. Seppia(8,746/8,131/7,287)는 **미달**(32K 62%).
- INT8 경로(`PF_I8=1` 기본): 토큰별 동적 s8(교차 배치)+sx+Σq, FITQ→s8 무손실(t2/t2p5/t3는 `q^0x80`), `mma.m16n8k32.s8`, 에필로그 융합. dense `pf_gemm_dense_i8_*`, MoE `pf_gemm_moe_i8`, HC 융합 `pf_hc_norm_rht_i8`, `pf_quant_i8`. `PF_I8_MASK`(1 MoE/2 dense/4 HC).
- 어텐션 v2 `pf_attn_tc2`(`PF_ATTN_V2=1` 기본): QKᵀ(q_lo를 A 패딩행) + PV 텐서코어(p_lo 잔차행), 청크당 배리어 1회. attn 41.2→24.9 µs/tok.
- 정확도: 32K/128K/256K 3바늘 NIAH(`--spec`) 3/3, 32K AR==Spec 48토큰, `qwen4_verify_check` PASS, cos 1K 0.9927/2.1K 0.9920/4K 0.9817(Top-1 전부 일치).
- 게이트: `qwen4_*` 210함수 stack/spill 0, 로컬 cargo test PASS, 서버 ds-server build PASS. 상세 `reports/2026-12-25-qwen4-chunk-prefill-2b3b.md`.
- 프로파일(32K µs/tok): hc 32.5 · gdn_rec 28.7 · attn_core 24.9 · moe_gu 20.5 · gdn_proj 18.2 · moe_dn 17.4 · qsa_idx 10.4 (GPU 합 182.5).

## 2. 확정된 결정
- INT8 활성은 토큰별 amax 스케일(회전된 입력이라 이상치 적음), 1K에서 f16과 동급 cos. 4K cos 하락은 QSA 선택 불연속 증폭 → Top-1/NIAH로 판정.
- INT8 코어 파이프라인 NST=2(29 KB smem, SM당 3 CTA) 채택 — NST=3(43 KB)은 −2%.
- BF16 exact(라우터·k/v·index·공유 전문가·a/b)는 f16 cuBLAS 유지.

## 3. 실패한 시도 / 함정 (재시도 금지)
- **디코드 ALU 최적화 무의미**: 가짜 디코드 변형으로도 MoE/dense 시간 불변 → 병목은 디코드가 아님.
- 가중치 타일 cp.async smem 파이프라인 자체는 이득 0(유지는 하되 기대 금지).
- `pf_attn_tc2`에 `__launch_bounds__(128,3/4)`: 스필 148/352 B, 31.2/58.5 µs로 역효과.
- 다행 합집합 어텐션: 인접 행 선택 중첩이 낮아(R2 ~740/1024, R8 ~1,650/4,096) 트래픽 2–2.5배 절감이 상한 → 비추천. 어텐션은 DRAM이 아니라 키당 연산 한계였음(2K dense와 키당 비용 동일).
- 서버 ncu 성능 카운터 권한 없음(ERR_NVGPUCTRPERM). `DS_CUBIN_DIR`는 절대경로 필수.

## 4. 다음 할 일
1. GDN chunkwise WY(`pf_gdn_rec2` 19.9 µs, 스텝당 ~1,060 clk 지연 한계) — `kernels/sm86/qwen4_prefill_sm86.cu`, `qwen4_chunk_prefill.rs::gdn`.
2. HC 원소별 패스 융합(정규화 15.5 + mix_out 8.3 µs): `xn`/`gate_rot` f32 왕복 제거.
3. INT8 코어 점유율·부분 타일(워프당 2 rowtile 또는 MoE 128토큰 타일), attn_tc2 레지스터 감축(Q→smem).
- 실행: `flock /tmp/gpu3090.lock env CUDA_VISIBLE_DEVICES=0 qwen4_prefill_bench MODEL DRAFTER|- {acc|speed|gen} --chunk 2048 [--ids-file F] [--spec]`, NIAH `scripts/qwen4/niah.py make/check`.
