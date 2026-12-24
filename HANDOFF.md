# HANDOFF — 2026-12-25 (`feat/qwen4-phase2` Phase 2B: QSA(>2051) + 창 프리필 + 256K 바늘)

## 1. 현재 상태
- **QSA GPU 구현 완료**(`kernels/sm86/qwen4_qsa_sm86.cu` 5커널 + `qwen4_qsa.rs`): 인덱서(5×128 투영·q RMS+RoPE64·4토큰 블록키) → 점수(Σ_h relu/√128) → radix top-512(동점 낮은 인덱스, **오름차순 결정적 출력**) → 희소 어텐션. n_kv ≤ 2051은 dense와 비트 동일. AR M=1·M≤8 검증창이 같은 `qsa_attn` 공유. `max_ctx > 2051`일 때만 활성(KV FP16 필수).
- **CPU 참조 대조(`qwen4_qsa_check`)**: 층3 `attn_out` cos dense 최저 0.99999997 / QSA(n_kv>2051) 최저 0.9999999885. 창 경로 vs AR(층3) 0.9999999998.
- **창 프리필(`qwen4_prefill.rs`)**: 검증창 M=8 그래프 재사용, 중간 창은 lm_head 생략 그래프(`verify_graph_nohead`)+sync 없는 GDN 커밋(`commit_window_all`). 드래프터 컨텍스트는 마지막 2056 위치만 창마다 적재. `spec_continue()`를 `spec_generate`에서 분리.
- **실측(창 프리필 M=8+QSA, DFlash2 포함 VRAM)**: 4K 673 tok/s(AR 122) · 32K 636 tok/s TTFT 51.5 s(AR 115.6, 283.6 s) · 128K 595 tok/s 220 s · 256K(262,000토큰) 546 tok/s 480 s, VRAM 21.57 GiB(nvidia-smi 22,095 MiB; Seppia 23,854 MiB). NIAH 3바늘(15/50/85%) 32K·128K·256K 전부 3/3, 32K에서 AR==Spec 토큰 일치. **Seppia(8,746/8,131/7,287 tok/s)는 ~13~15배 미달.**
- **SASS**: qwen4_* 151함수 stack 0 B · spill 0 B. Cargo.toml/Cargo.lock·기존 .cu 9개 0줄.

## 2. 확정된 결정
- 창 프리필은 창 M=8 고정(전 커널이 M≤8: 링 16슬롯, PLE hist 32, GDN 캐시 8행, 마스크 8비트). 청크 M=128~512는 **미구현**.
- 창 프리필 == 순차 M=1(같은 TC 커널 계열) **로짓 비트 100% 일치**. 스칼라 AR(M=1 그래프)과는 커널 계열 차이로 cos 1K 0.999998 / 2.1K 0.9995 / 4K 0.9998(Top-1 일치, 16토큰 디코드 동일). 원인 = QSA top-k의 불연속(수치 노이즈 → 블록 선택 뒤집힘), 버그 아님(층3 직접 대조·창≡TC순차 비트일치).
- QSA 선택 결과를 인덱스 오름차순으로 출력해 어텐션 합산 순서를 고정(원자 순서 비결정성 제거: 런 간 로짓 해시 동일).

## 3. 실패한 시도 / 함정
- 랜덤 토큰 합성 프롬프트는 로짓이 평탄해 AR↔창 cos가 0.999 수준으로 흔들림 → 정확도 판정은 자연어형(NIAH) 프롬프트로.
- 벤치 중 CPU 빌드(nvcc)를 동시에 돌리면 호스트 입력 준비가 밀려 tok/s가 절반(303)으로 떨어짐 — 측정 중 빌드 금지.
- 정원자 순서 select(첫 구현)는 런마다 로짓이 달라짐 → 오름차순 compaction으로 교체.

## 4. 다음 할 일 (Seppia 7~8K tok/s 돌파에 필요한 것)
- 창당 11.5~13 ms(MoE gu+dn 3.2 ms, attn_qsa 1.35 ms, 공유 전문가 1.06 ms, HC norm 0.9 ms, GDN 0.7 ms). 병목은 M=8 가중치 재읽기 → M=64~512 grouped GEMM(전문가 정렬·TC)·GDN 청크·FA2 HD256·QSA 점수 TC화 필요(전 커널 재작성급). 이번 구조로는 M=16~32 일반화해도 ~1.2~1.9K tok/s 천장.
- 파일: `crates/ds-cuda/src/qwen4_prefill.rs`, `qwen4_qsa.rs`, `kernels/sm86/qwen4_qsa_sm86.cu`, 벤치 `bin/qwen4_prefill_bench.rs`·`qwen4_qsa_check.rs`, NIAH `scripts/qwen4/niah.py`.
- 재현: `flock /tmp/gpu3090.lock env CUDA_VISIBLE_DEVICES=0 qwen4_prefill_bench MODEL DRAFTER|- {acc|speed|gen} --ids-file F`.
