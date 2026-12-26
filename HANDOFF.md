# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷

- **갱신:** 2026-12-26 23:20 KST (로컬 LLM 개발팀 워커 — Muse FITQ2 디코드 GEMV 병합 로드 재작성)

## 1. 현재 상태
- 브랜치 `feat/fitq2-engine` 로컬 커밋(push 안 함). 버전 3.0.0.
- **완료(타격 ① 일부):** `fitq2_gemv_splitk_partial_kernel` 재작성 — 한 스레드=한 행이 128-K 블록의 kb 타일 8개를 모두 읽음(워프=연속 32행=같은 kb 인접 타일 2개 → 병합), 루프 내 런타임 `load_row` switch 제거(`FQ2_DISPATCH` + `load_row_t<C>`), block 1024→128, 목표 CTA 164→656(`DS_FITQ2_SPLITK_CTAS` A/B).
  - 64 reg · STACK 0 · spill 0 · STL/LDL 0. 블록 내 정수 내적이라 같은 S면 이전 커널과 비트 동일.
- 실측(K6 + DFlash2-t2, 3090 290 W, T=0, 256 tok): **AR 25.6 → 29.7 tok/s**(round 38.9 → 33.65 ms), base↔after 출력 4/4 동일, **AR==Spec 4/4**(ko/py/json/en).
  Spec(after) ko 39.9 / py 59.9 / json 81.7 / en 38.9 tok/s, **round_ms 80.5 ms(변화 없음)**, `draft_svd=false`.
- 미완: 타격 ①의 M=16 검증 MMA 개선·공용화, 타격 ②(BF16 SVD shortlist), 타격 ③(프리필 A8 공유·unpack 제거), 콜드 프리필/NIAH/비전 재측정, nsys GB/s.

## 2. 확정된 결정
- split-K는 행당 1스레드·kb 8개 직독이 정답(정수 합은 순서 무관 → 수치 불변). 종단 17.6 GB/33.65 ms ≈ 523 GB/s(어텐션 등 포함).
- Spec round 80 ms의 지배항은 BF16 `lm_head`(3 ms)가 아니라 **검증창 M=16 `fitq2_mma_s8_b128_kernel`** (AR 스텝이 5 ms 줄어도 round 불변 → POSTMORTEM C8).

## 3. 실패한 시도 / 주의
- `lmhead_svd512.bin`(K6 폴더·`/projects/models/fitq/` 모두)은 t4 폴더 파일 사본 — t4 `lm_head`의 `sign_in`/회전 공간 Vt라 FITQ2 exact BF16 head에 그대로 연결 불가(Stage0 투영이 틀림). t4 본체는 HDD 이관 중.
- `DS_CUBIN_DIR` 없이 `cargo build`하면 build.rs가 nvcc 전체 재컴파일 → 스크립트 cubin 후 반드시 `DS_CUBIN_DIR` 지정.

## 4. 다음 할 일
- `nsys`로 Spec 1 round 커널 분해 → `q4_mma_body`(kernels/sm86/fitq2_sm86.cu) M=16 경로를 병합 로드(같은 kb 인접 타일)로 재작성, AR M=1도 같은 커널로 통일(A1).
- SVD: t4 `lm_head` `sign_in`을 SVD 파일에 저장하거나 BF16 공간 Vt 재생성(`scripts/build_lmhead_svd.py`) → `fitq_weights.rs` `load_v2`에서 적재, `dflash2.cu`에 BF16 Stage2 커널.
- 프리필: `muse_gpu_exec.rs` 동일 `sign_in` A8 공유 + `fitq2_pf_dense_kernel` 패킹 직독.
- `DS_FITQ2_SPLITK_CTAS` 328/1312 A/B(미측정).
