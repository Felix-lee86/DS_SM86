# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷

- **갱신:** 2026-12-26 (로컬 LLM 개발팀 워커 — FITQ-t3 SVD LM-Head)

## 1. 현재 상태
- **기준:** `main` `023e8b6` / `v2.2.0` (Qwen4 풀스택·Muse 회귀 완료).
- **브랜치 `feat/fitq-t3-svd-head` (로컬**: `Muse-Glimmer-1.5-30B-FITQ-t3`의 `t4` LM-Head에서 Hybrid Core-Exact + Special-Exact + Tail-SVD Shortlist(`lmhead_svd512.bin`) 활성화 완료.
  - `fitq_weights.rs`: SVD 적재 조건을 `lm_head_mode_ok()`(`plain8|t4`)로 확장. 파일 미존재/`DS_DRAFT_SVD_HEAD=0`이면 기존과 동일하게 `None`(+0 MiB).
  - `dflash2.cu`: `dflash_shortlist_lmhead_t4_kernel` 추가(t4 타일 `[N/16,K/16,32u32]`, `fitq_dec_t4_chunk` 4회, `__dp4a`, `(256*acc - 7296*sum_a)*sc*sr` 에필로그 일치). stack 0 B·spill 0 B.
  - `muse_gpu_exec.rs`: Special-Exact `t4` 오프셋 `spec_start*k/2`, `t4` Stage 2A 신규 커널 디스패치, `plain8` 경로 무수정.
- **빌드/정적 감사:** 서버 임시 디렉터리에서 15 cubin / 456 함수 `spill bytes 0`; `dflash2.cubin` 21함수 spill 0(신규 커널 stack 0 B), `cargo test --workspace` 472 passed(3 ignored, `CUDA_VISIBLE_DEVICES=""`), `cargo build --release` 경고 0.
- **1차 실기 실측 (`FITQ-t3` + `DFlash2-FITQ-t2` + `DS_EMBED_ON_HOST=1` + 128K + `DS_SPEC_DECODE=1` + `DS_DRAFT_SVD_PATH=t4/lmhead_svd512.bin`):**
  - `/health draft_svd=true`, 피크 VRAM `13,935 MiB`, `AR==Spec` 3/3(토큰 ID 96개 100% 일치), 평균 수락 `2.855`/수락률 `19.04%`.
  - `2K`: `2,441.4 tok/s` 프리필(1,978 tok) / `432.3 tok/s` 디코드.
  - `16K`: `2,881.9 tok/s` 프리필(15,186 tok) / `306.5 tok/s` 디코드.
  - `ko-biz low`: `984.9 ms`(128토큰, 자체 정의 프롬프트; 전일 벤치 스크립트 미확인).
  - 회귀: `FITQ-t3` + `DS_DRAFT_SVD_HEAD=0` → `draft_svd=false` PASS, `FITQ-t4` + `DS_SPEC_DECODE=1` → `draft_svd=true` PASS. 검증 후 GPU0 `370 MiB`·`290W` 클린.

## 2. 확정된 결정
- `t4` LM-Head도 기존 `lmhead_svd512.bin` 그대로 사용(`sign_in` SHA 동일). 기존 `plain8` Stage 2A 커널/경로는 무수정 유지.
- `t4` Stage 2A 스케일은 `fitq_sm86.cu` t4 에필로그와 동일한 `(256*acc - 7296*sum_a)*((amax/127)*unit/256)*srow` 연산 순서로 고정.
- 서버 정식 `/projects/DS_SM86` 및 GPU1/타 Docker 무접촉, 로컬 untracked `16이면` 무접촉.

## 3. 실패한 시도 (재시도 금지)
- 이전 세션: Pruned Unembed 2/3-bit / Step 3B Dense Packed TC / `Q4_TC_LO_MOE=0` / `HC_UP64`·`dn_w1` / `lm_head_kg hi-only` / `SHORT_PREFILL_MAX=16` / `M=6144/7168` / `DS_PREUNPACK_DENSE`.
- `FITQ-t3` 폴더 `lmhead_svd512.bin` 심볼릭 링크만으로는 `plain8` 전용 조건에 스킵됨(패치로 해결).
- `cargo test`를 GPU 가시 상태로 실행하면 기존 `health_ok`가 `cublas=false`를 기대해 실패 → `CUDA_VISIBLE_DEVICES=""`로 실행해야 함.

## 4. 다음 할 일
- 팀장 검토 후 `feat/fitq-t3-svd-head` 커밋 리뷰/병합, 서버 정식 배포 및 `README.md` 24GB 병렬 상주 프리셋 추가.
- 참고 파일: `crates/ds-cuda/src/fitq_weights.rs`, `crates/ds-cuda/src/muse_gpu_exec.rs`, `kernels/sm86/dflash2.cu`.
