# HANDOFF — 2026-12-24 (`feat/qwen4-phase2` Phase 2A-2: DFlash2 드래프터 로더·커널·투기적 디코드 E2E)

## 1. 현재 상태
- 완료: `kernels/sm86/qwen4_dflash2_sm86.cu`(14함수, SASS `stack 0 B · spill 0 B`, 감사 128 qwen4 함수 전원 0), `qwen4_dflash.rs`(로더·ctx/draft Graph·`spec_generate`), `qwen4_dflash_ref.rs`(독립 CPU f64 참조+단위테스트), `bin/qwen4_spec_bench`(ref-check/ref-long/gates/time-draft/verify-cost/tie-check). `main` 미병합, Muse 파일·기존 .cu 9개·Cargo 0줄.
- **참조 대조**: GPU 5층 은닉 cos 1.0000000000, 로짓 7행 cos 1.0·top1 일치, top-16 7/7, 드래프트 **7/7 일치**, Eager==Graph 비트 일치. 윈도 2048 경계(len 2100)·링 랩(len 5000) 합성 컨텍스트도 PASS.
- **게이트1/2**: AR M=1 vs Spec 5종(한국어 산문·파이썬·JSON·나비에-스토크스·다국어+KO-Gate α=1.0) 256토큰 **전원 100% 일치**, k=1..8 전부 발생(py_code 단독도), 연속 2회·타 프롬프트 개입 후 재실행 오염 0.
- **드래프터 시간**(3090 290 W, 256K): draft Graph 1.38/1.40/1.52 ms(컨텍스트 64/512/2048) + ctx 갱신 0.10 ms (범용 GEMV 시절 2.73 ms). VRAM 총 19.68 GiB(nvidia-smi 최대 20,174 MiB), 드래프터 +0.543 GiB.
- **E2E**(AR 141 tok/s 대비 Spec): 산문 67.7(0.48×, tok/rnd 1.49) · 코드 161.9(1.15×, 3.71) · JSON 136.7(0.97×) · 나비에 113.2(0.80×) · 다국어 α=1 121.4(0.86×). 2400토큰 코드(윈도 2048 초과) 168.3 vs AR 129.5(1.30×). 라운드 ≈ verify 20.4~21.5 + draft 1.46 + commit 0.17 ms.

## 2. 확정된 결정
- 어텐션 **인과**(`is_causal=true`, Basalt `causal=cfg.is_causal`): 행 t는 위치 [max(0,s+t-2047), s+t]. Python 참조(Qwen3.8)의 블록 양방향과 다르다. A/B(`Q4D_BLOCK_MODE=1`)에서 수락률 차이는 ±0.2 이내(결정 근거는 코드, 수락률 아님).
- 탭 = 층 L+1의 attn HC 입력 `blk_in`(Basalt `record_layer.cpp` 확인), 컨텍스트 K/V는 입력 LN·컨볼루션 없이 `fc→hidden_norm(일반 w)→k/v_proj`. 선택기: 전체 `lm_head` 로짓→행별 top-16→`score=logit+Σ pred[prev]·h·succ[cand]`.
- 드래프터 GEMV는 plain8 텐서코어(u8→f16 `(1024+u)-1152`, 활성 hi/lo f16, fp32 누산, K-split 워프, 가중치 선발행). lm_head 599 µs(848 GB/s).
- 프리필은 M=1 AR Graph + 탭 행0 D2D 스테이징(AR과 동일 수치). 라운드: draft → verify_graph(8) → accept_len → commit_accepted(k) → 탭 D2D → ctx+draft Graph.
- 기존 파일 최소 수정: `KMod::load` pub(crate), `Qwen4Exec::taps_ptr`, **`set_alpha`가 검증창 그래프도 무효화**(미수정 시 α=0 캡처 그래프가 α=1에 재사용되어 AR≠Spec 발생했던 결함).

## 3. 실패한 시도 (재시도 금지)
- 범용 plain8 `r4_m8` GEMV를 드래프터에 사용: 2.73 ms(lm_head 1.26 ms, 층 285 µs). 어텐션 smem 4-way 뱅크 충돌(슬라이스 stride 32 floats)로 컨텍스트 2048에서 층당 92 µs → 슬라이스 인터리브로 해결.
- 어텐션 NSPLIT 16→64: 고정비 병합(+5 µs/층)만 늘어 이득 미미(채택은 했으나 핵심 개선 아님).
- 2400토큰 AR≠Spec(1336번째): 근접 동점(로짓 격차 5.9e-4, M=1/M=8 커널 max|Δ|≈8e-5) — Spec은 검증창 탐욕 체인과 2400/2400 동일. "AR와 비트 동일"은 장문에서 보장 불가.

## 4. 다음 할 일
- 병목은 **검증창 20.5 ms**(M=1 11.6, 행당 +1.2 ms; 베이스 10.4 ms). Spec 손익분기 tok/round ≈ 2.9. 산문은 k=1이 65% → 이득 없음. `qwen4_layers_sm86.cu`/`qwen4_fitq_sm86.cu` MoE/믹서 M행 커널 개선이 핵심(파일 경로 동일).
- 드래프터 잔여: 작은 K-split GEMV 26개(309 µs)·conv_add+rms/swiglu 융합, top-k 37 µs, ctx 갱신을 commit과 병렬(≈0.1 ms).
- 재현: `flock /tmp/gpu3090.lock env CUDA_VISIBLE_DEVICES=0 qwen4_spec_bench <MODEL> <DRAFTER_DIR> gates --manifest <이름|alpha|ids> --n-gen 256 --ctx 262144`, 참조 대조 `ref-check --ids ...`, `ref-long --len 2100|5000`.
