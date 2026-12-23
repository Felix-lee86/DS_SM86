# HANDOFF — DS_SM86 현재 상태 스냅샷 (2026-12-23)

## 1. 현재 상태
- 브랜치 `fix/1m-mid-needle-recall` HEAD `0a8145b` (로컬·원격·Linux `/projects/DS_SM86` 동기화).
- 임시 진단 `/tmp/ds_sparse_override` 코드 완전 제거. `decode_sparse_topk()` 기본 160 (`clamp(0,192)`), `decode_rad_alpha()` 0.25 유지.
- Sparse keep 스트라이드 `FA2_SPARSE_MAX_KEEP = 256` 통일 (`flash_attn2_sm86.cu`, `kv_stage.cu`, `attn_sm86.cu`, `muse_gpu_exec.rs` grid 256).
- `fa2_decode_screen_merge_kernel`: Top-K 기본 블록 순서를 보존하고, 여유 `mid_limit`(최대 219 Mid 슬롯) 범위에서 각 헤드 상위 랭크 적중 블록의 좌우 `±1` 인접 블록을 자동 포함(최대 59 이웃, Sink 4 + Mid 219 + Local 32 = 255 유지).
- 검증 완료:
  - `cargo test --workspace --offline --quiet` 로컬·서버 291 PASS / 경고 0.
  - SASS 감사: cubin 8개, 함수 116개, **spill 0 B**.
  - 원본 `/tmp/bench_1m_breakthrough.py` 그대로: **3-Needle 4/4 PASS** (`ALL-3`, `EARLY`, `MID`, `LATE` 모두 True), 1M 밴드 1970~3090 tok/s, `1M-DEC-128` **135.1 tok/s / 37.9 ms/rnd**.
  - `/tmp/bench_step4_gate.py`: 4K 2891 / 16K 3077 / 32K 3095 tok/s, SparkDash T=0 317.5 tok/s / T=0.7 346.6 tok/s, **AR LOSSLESS 8/8**, 전체 게이트 PASS.
- 종료 정리: `ds-server` 프로세스 0개, `:8096/:18096` 미기동, GPU0 1 MiB, GPU1 10,726 MiB 유지.

## 2. 확정된 결정
- 256 스트라이드로 컴팩트화하고 ±1 인접 확장은 Top-K 기본 블록을 먼저 전부 보존한 뒤 여유 용량에서 수행해 Top-K 순서/커버리지를 유지.
- 1M 재현성 확보를 위해 여유 슬롯(최대 59)까지 인접 확장을 허용(기본 160슬롯 손실 0, Local 32 보호).
- GPU0 단독(`CUDA_VISIBLE_DEVICES=0`), 임시 포트 `:18096`만 사용, GPU1/전력캡/:8096 무접촉.

## 3. 실패한 시도 (재시도 금지)
- `r == 0` 루프 내 즉시 ±1 삽입(기본 Top-K 순서 변경): 원본 벤치 `MID` 실패 재현.
- 32개(각 헤드 Top-1) 인접 블록만 Top-K 뒤에 추가: `MID`는 통과했으나 `LATE`가 preamble로 `max_tokens=24` 소진 실패. → 여유 용량 전체 인접 확장으로 해결.
- `/tmp/ds_sparse_override` 런타임 진단 오버라이드: 운영 코드에서 제거 완료, 재도입 금지.

## 4. 다음 할 일
- 팀장 보고 완료: `e48533bd-b9da-4ddb-965b-0e0670c92f35` (커밋 `0a8145b`, SASS 0 B, 4/4 PASS, `8/8 LOSSLESS`).
- 사용자/팀장 승인 시 `fix/1m-mid-needle-recall`을 `main`에 병합·배포.
- 루트 untracked `16이면`은 커밋·add 금지(미변경 유지).
