# DS_SM86 작업 인계 (2026-12-22)

## 현재 상태
- **`main` Lock-in 완료:** 뿌리 버그 3건 수정(`Hybrid Core-16K + Special-2112 Exact + Tail-SVD512 768-cand`, OpenAI 표준 `temperature>0, top_k=0` GPU 투기 디코딩 정상화, `DDTree + T>0` 불필요 드래프터 샘플링·`hraw` 오염 제거) 병합·푸시 완료.
- **공식 STD7 실측 (RTX 3090 GPU0, FITQ-t4 + DFlash2-FITQ-t2, M=16, DS_DDTREE=1, 256tok):**
  - `T=0.0`: **`325.19 tok/s (25.582 ms/round, E[τ]=8.27)`** vs `SVD=0` `310.36 tok/s (27.258 ms, E[τ]=8.41)` — **전 7종 완승**(`ko_struct 604.8 / 24.89 ms`, `en_code 516.1`, `en_struct 458.0`, `ko_code 361.4`), `LOSSLESS 7/7` (vs AR `M=1` 및 vs `SVD=0`), `U+FFFD 0`.
  - `T=0.7 top_k=20`: **`324.20 tok/s (25.737 ms, E[τ]=8.33)`** vs `SVD=0` `305.10 tok/s (27.621 ms, E[τ]=8.39)` — **전 7종 완승**, `U+FFFD 0`.
  - `T=0.7 top_k=0` (OpenAI 표준): 기존 `41.8 tok/s` 추락 → **`322.91 tok/s (25.869 ms, E[τ]=8.33)`** (7.7× 회복), `U+FFFD 0`.
  - 순수 AR (`M=1`, `DS_SPEC_DECODE=0`): **`21.149 ms / 47.25 tok/s`**.
  - 안전성 게이트: cubin 8개/100함수 `spill 0 B`, `memcheck 0 errors`, `racecheck 0 hazards`, 로컬·Linux `cargo test --workspace --offline` 273 PASS(경고 0).
- **`:8096` 정식 운영 서버:** `/projects/DS_SM86` `origin/main` 릴리스 빌드 + `CUDA_VISIBLE_DEVICES=0 DS_SPEC_DECODE=1 DS_DDTREE=1 DS_ONLINE_COLLECT=1 DS_ONLINE_COLLECT_DIR=/projects/DS_SM86/online_collect_shards` 기동(`/health 200 ready=true`). GPU1 RTX 3060 무접촉 유지.

## 확정된 결정
- **Hybrid 3분할 Draft LM-Head (`lmhead_svd512.bin`, `93.2 MiB`, `DS86SVD2`):**
  - `Core` (`0..16,383`, 16,384행) + `Special` (`199,936..202,047`, 2,112행, `<|eom|>/<|eot|>/<|start|>/<|message|>`)는 원본 `plain8` `lm_head` 정확 GEMM, 나머지 `Tail` (`183,552`행)은 `rank=512` SVD 스크리닝 + 행당 768후보 원본 `__dp4a` 정확 재평가 (`DS_DRAFT_SVD_HEAD=0`으로 즉시 비활성 가능).
- **샘플링 계약:** `temperature > 0`에서 `top_k == 0`(OpenAI 표준 미지정)은 GPU 커널에서 `SAMPLE_TOPK_MAX_K(64)`로 확장해 `top_p`/`min_p` 필터링. `DDTree` 모드에서는 불필요한 `draft_sample_topkp` 비활성.
- **운영 기본값:** `DFlash2-FITQ-t2`, `DS_ADAPTIVE_SPEC=0`, `DS_DDTREE=1`, `DS_ONLINE_COLLECT=1`.

## 실패한 시도 (재시도 금지)
- 특수 토큰(`199,936..202,047`)을 Tail SVD에 포함한 `Core-16K + Tail-SVD384`: 사고→답변 전환 시 0수락 발생 (`en_struct E[τ]` 12.19→10.67). `Special-2112 Exact + SVD512`로 해결 완료.
- `Paired Gate·Up + SiLU` 156 CTA, `BN=64` 4워프 `t4`, `4 KiB SMEM LUT`, `PostNorm` 416스레드, `CombineGate` 512스레드, `DownQuant` FFMA/split, `t4` A-SMEM 제거, `STAGES 3`.

## 다음 할 일
1. `DS_ONLINE_COLLECT=1` 축적 샤드(`/projects/DS_SM86/online_collect_shards`) 기반 Phase 3 능동 드래프터 LoRA 사이드카(학습·검증·핫스왑) 설계 및 구현.
2. 프리필(P3) 4K/16K/32K 실측 및 고속화(`≥ 2,000 tok/s` 목표).
3. 개발 완료 확인 후 HDD(`/mnt/data/archive-models/`) 외 불필요 구형 `basalt`/`ds86` 모델 정리(원본 가중치 제외, 사용자 최종 확인 후).
