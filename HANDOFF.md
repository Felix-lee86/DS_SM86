# DS_SM86 작업 인계 (2026-12-22)

## 현재 상태
- **`main` Lock-in 완료:** `Hybrid Core-16K + Tail-SVD384 Draft LM-Head` + 5대 비-GEMM 낭비 제거(`dflash_attn` 4워프 GQA 타일링, `selector_compat` 2D 코얼레싱, `selector_path_from_compat` 2µs, `kv_commit_tree_path_all_layers` 52→1회 런치, `fitq_plain8_mma_lmhead` 에필로그 softcap+argmax 융합) 병합·푸시 완료.
- **실측 (RTX 3090 GPU0, FITQ-t4 + DFlash2-FITQ-t2, M=16, DS_DDTREE=1, T=0.0, 256tok):**
  - 7종 평균 1라운드 **`24.983 ms`** (25.0 ms 벽 돌파, 직전 `27.476 ms` 대비 `-2.493 ms`, 참조 `AmpereXceed-Dense` `30.93 ms` 대비 `-5.95 ms`), 평균 **`300.22 tok/s`** (`SVD=0` `275.21` 대비 `+9.1%`), EN 구조화 **`615.99 tok/s (24.44 ms)`**, KO 구조화 **`589.60 tok/s`**.
  - 순수 AR (`M=1`): **`21.32 ms / 46.90 tok/s`**.
  - 전 게이트 통과: `LOSSLESS T=0 7/7` (vs AR 및 vs SVD=0), `U+FFFD 0`, cubin 8개/99함수 `spill 0 B`, `memcheck 0`, `racecheck 0 errors`, 로컬·Linux `cargo test --workspace --offline` 273 PASS(경고 0).
- **`:8096` 정식 운영 서버:** `/projects/DS_SM86` `origin/main` pull·릴리스 빌드 후 `CUDA_VISIBLE_DEVICES=0 DS_SPEC_DECODE=1 DS_ONLINE_COLLECT=1 DS_ONLINE_COLLECT_DIR=/projects/DS_SM86/online_collect_shards` 기동(`/health 200 ready=true`). GPU1 RTX 3060 무접촉 유지.

## 확정된 결정
- **Draft LM-Head:** 앞쪽 `ID 0..16,383` (BPE 최빈도 ASCII/숫자/기호)은 원본 `plain8` `lm_head` 정확 GEMM(`0.14 ms`), 나머지 `185,664` Tail은 `rank=384` `lmhead_svd384.bin` (`70.8 MiB`, `DS86SVD2`) 1차 스크리닝 + 512후보 원본 `__dp4a` 정확 재계산. 타깃 `verify`는 100% 원본 `lm_head` 유지. (`DS_DRAFT_SVD_HEAD=0`으로 즉시 비활성 가능).
- **비-GEMM 융합:** `dflash_attn` 128스레드 SMEM 16키 타일, `selector_compat` 2D + `path_from_compat` 재사용, 52층 KV 커밋 단일 런치, 타깃 `lm_head` 에필로그 softcap+T=0 block_argmax 직결.
- **기본 드래프터:** `DFlash2-FITQ-t2` (VRAM -43%, 종합 TPS 우위), `DS_ADAPTIVE_SPEC=0`, `DS_DDTREE=1`.

## 실패한 시도 (재시도 금지)
- `Paired Gate·Up + SiLU` 156 CTA: `Gate+Up`이 이미 `816~855 GB/s` (HBM 97~100%) 포화라 `-0.126 ms`에 그쳐 폐기.
- `BN=64` 4워프 `t4` GEMM: `O`/`Down`/`Q` 합산 `-0.29 ms` 수준 + `rot_out=128` 비호환으로 폐기.
- `4 KiB SMEM LUT`, `PostNorm` 416스레드 1-pass, `CombineGate` 512스레드, `DownQuant` FFMA/split, `t4` A-SMEM 제거, `STAGES 3`.
- 전체 Vocab 균등/가중 SVD 단독: `ID 0..16,383` 고주파 직교 잔차 누락 → Hybrid Core-16K로 해결 완료.

## 다음 할 일
1. **뿌리 원인 진단 (깨끗한 `main` 기준선 위에서 수행):**
   - 표준 7종(`/tmp/ds86-gf/prompts.py`, `T=0.0` & `T=0.7 top_k=20 top_p=0.95`)으로 `main` (`24.98 ms`) vs `6307b7c` (`27.05 ms`) vs 참조(`AmpereXceed-Dense` `30.93 ms`) 1:1 비교표 확보.
   - `KO 산문`/`JSON` 등에서 수락 길이 `E[τ]`가 참조 대비 낮은 근본 원인(프롬프트/템플릿/드래프터 `t2` vs `t4`/트리 구성/샘플링)을 뿌리부터 분리 진단.
   - `T=0.7`에서 `top_k=0`(미지정)일 때 GPU TopKP 폴백으로 `E[τ]=1.00 (41.8 tok/s)` 떨어지는 경로 점검 (`crates/ds-models/src/engine.rs`, `spec_decode.rs`).
2. (후속) `DS_ONLINE_COLLECT=1` 축적 샤드 기반 Phase 3 능동 드래프터 LoRA 사이드카 및 프리필(P3) 고도화.
