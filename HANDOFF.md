# HANDOFF (2026-12-24 · v2.1.3 패치 릴리스 완료)

## 현재 상태
- `v2.1.3` 커밋·annotated 태그·GitHub Release 게시 및 서버 `/projects/DS_SM86` 배포 완료.
- `crates/ds-cuda/src/cublas_bf16.rs`: `cublas_library_candidates()`가 `DS_CUBLAS_PATH` 최우선 → `CUDA_HOME`/`CUDA_PATH` → 표준 CUDA `.so.12` 경로 → CUDA 13 `.so.13`/무버전 절대 경로 순으로 탐색. 성공 경로 `loaded_path()`·`[cublas] 활성: <경로>` 1회 로그, 전 후보 실패 시 마지막 오류 + `DS_CUBLAS_PATH` 가이드 경고.
- `MuseGpuSession::cublas_available()` → `InferenceEngine::cublas_available()` → `/health` JSON `"cublas": true/false` 노출.
- `Cargo.toml`/`Cargo.lock` 4크레이트 `2.1.3`, `CHANGELOG.md` `[2.1.3]`, `README.md` 버전·`DS_CUBLAS_PATH`·빌드/기동 후 필수 체크리스트 갱신(`AGENTS.md` 없음 → 미생성).
- 로컬 `cargo test --workspace --offline --quiet`: **363 passed, 1 ignored, 경고 0**. 서버 릴리스 빌드 경고 0.

## 확정된 결정
- 실컨테이너(`strata-opt:sm86`)는 CUDA 13이라 `/usr/local/cuda/lib64/libcublas.so.13`만 존재 → 요구 `.so.12` 후보 순서 유지 후 CUDA 13 폴백 추가, 절대 경로 로그 확인.
- `DESIGN_v2.0.MD` 없음 → `docs/DESIGN_SPEC.md` 기준. CUDA 커널 무변경, 원본 `16이면`·기존 보존 브랜치 미접촉.

## 실측 (`:8096`, T=0, reasoning_effort=none, max_tokens=1, stream)
| 케이스 | Before v2.1.2 | After v2.1.3 | 개선 |
|---|---|---|---|
| cold_15k (16,201 tok) | TTFT 21.789s, prefill 746.4 tok/s | TTFT 5.241s, prefill **3,114.4 tok/s** | **4.17×** |
| block_hit_15k (14,384 tok, cached 11,264) | TTFT 4.160s, prefill 758.0 tok/s | TTFT 1.405s, prefill **2,283.6 tok/s** | TTFT **2.96×** |
- block_hit의 prefill_tps 2,284는 11,264토큰 블록 KV 조립 고정 오버헤드(~0.38s) 포함 수치이며, 콜드 15K 실측은 기준 `>=2,500 tok/s` 충족. 전체 TTFT 기준 4.17×/2.96× 개선.
- 라이브 검증: `/health` `"version":"2.1.3","ready":true,"cublas":true`, 로그 `[cublas] 활성: /usr/local/cuda/lib64/libcublas.so.13`, `/proc/1/maps`에 `libcublas.so.13.0.0.19` 매핑 확인.

## 실패한 시도 (재시도 금지)
- 원본 `16이면`(untracked) 절대 `git add`·수정·삭제 금지, 기존 보존 브랜치 유지.

## 다음 할 일
- 별도 작업 없음. `v2.1.3` 안정 상태 — 배포 후 `/health` `"cublas": true` 및 프리필 스모크(`>=2,500 tok/s`) 확인 유지.
