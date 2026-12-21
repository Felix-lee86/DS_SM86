# DS_SM86 HANDOFF (FITQ 병목 타파 — `perf/fitq-breakthrough-25ms`)

## 1. 현재 상태
- 브랜치 `perf/fitq-breakthrough-25ms` (base `feat/fitq-only` `3c1e3e4`).
- nsys 분해(A1 = FITQ-t4 + DFlash2-FITQ-t2, M=16) 결과 주범은 **활성 FHT+INT8 양자화 커널**:
  - `fitq_fht_quant_i8_kernel`이 `rot_in=1`(드래프터 conv `kernel_projection`×10, selector `hidden_projection`) 텐서에서
    원소마다 `__syncthreads` 2회로 직렬화 → 호출당 **2.65 ms**, 창당 ~29 ms(draft 36.8 ms의 80%).
  - verify: 레이어당 rmsnorm_fht 45µs×2 + swiglu_fht 147µs + o_proj fht 18µs + row_sum 4회 → 52층 ~15 ms.
  - K/V 투영(N=256) t4 GEMM이 grid=2 블록 → 42µs×104 = 4.4 ms.
- 수정:
  - `kernels/sm86/fitq_sm86.cu`: 워프 레지스터 FHT 고속 양자화(`fitq_fast_{,rmsnorm_,swiglu_}quant_i8_kernel`,
    f32 입력 직결 `*_f32in_kernel`, rot 4096 전용 `fitq_fast_fht4096_quant_i8_kernel`). `__syncthreads` 없이 셔플,
    Σa(행 합) 융합, 버터플라이 순서 동일 → **출력 비트 동일**(T=0 96토큰 텍스트 SAME 확인).
  - `muse_gpu_exec.rs`: 래퍼가 적격(rot_in≤512·K%512==0·16B 정렬) 시 고속 커널, 아니면 기존 커널+row_sum 폴백.
    f32→bf16 변환 런치 제거, splitws 용량 검사를 tile×splits 총량 기준으로 완화.
  - `fitq_weights.rs`: 타깃 K/V(N=256) splitws=13, 드래프터 K/V splitws=6.
- 실측(RTX 3090 GPU0, max_tokens=256, `DS_DEBUG_SPEC`): **draft 36.77→5.37 ms, verify 42.34→26.9 ms, 1스텝 79.11→32.25 ms**
  (code T=0 120.7→308.2 tok/s, ko T=0 24.2→45.6, json 29.0→60.4). 6조건 U+FFFD 0. B0(35.712 ms) 대비 −3.5 ms.
- 검증: `cargo test --workspace --offline` 403 PASS(Win/Linux), 경고 0. `build_sm86_cubins.sh` spill bytes 0.
- `:8096` NVFP4 운영 원복(`/health 200 ready=true`), GPU1 무접촉.

## 2. 확정된 결정
- 활성 양자화는 고속 커널 우선 + 기존 커널 폴백 유지(형식·정렬 미충족 대비).
- q/gate splitws는 4 유지(5로 올리면 2.56→2.63 ms로 악화).

## 3. 실패한 시도 (재시도 금지)
- q/gate splitws 4→5: 웨이브 균형 기대했으나 악화.
- nsys sqlite를 `nsys stats` 완료 전에 열면 빈 파일이 생겨 이후 export가 건너뜀 → 삭제 후 `nsys export --type sqlite`.

## 4. 다음 할 일 (목표 22~28 ms 잔여 갭 ~4~10 ms)
- verify GPU 28 ms 중 t4 GEMM ~19 ms(gate/up 776 GB/s, q/gate·o ~600 GB/s), attention 2.5 ms, lm_head plain8 1.59 ms,
  런치 갭 1.5~3 ms(FITQ verify는 CUDA 그래프 미사용) → verify 창 그래프 캡처, q+gate/k+v GEMM 융합, t4 GEMM 대역폭 개선.
- draft: GPU 4.7 ms 중 lm_head plain8 1.59 ms, selector 0.47 ms; 호스트 임베딩 모드의 중간 `synchronize` 제거(~0.6 ms).
- 분석 스크립트: 서버 `/tmp/fitq_nsys.sh <tag>`, `/tmp/fitq_an.py <tag>`, 벤치 `/tmp/run_splitws_variant.sh`.
