# HANDOFF (2026-12-24 · v2.1.3 패치 — cuBLAS 자동 탐색 버그픽스)

## 현재 상태
- `crates/ds-cuda/src/cublas_bf16.rs`: `cublas_library_candidates()`로 `DS_CUBLAS_PATH` 최우선 + `CUDA_HOME`/`CUDA_PATH` + 표준 CUDA 경로(`/usr/local/cuda/lib64`, `targets/x86_64-linux/lib`, `/usr/lib/x86_64-linux-gnu`, CUDA 12/13 `.so.12`/`.so.13` 폴백) 순차 로드. 성공 경로 `loaded_path()`·`[cublas] 활성: <경로>` 1회 로그, 전 후보 실패 시 마지막 오류 + `DS_CUBLAS_PATH` 가이드 경고.
- `MuseGpuSession::cublas_available()` → `InferenceEngine::cublas_available()` → `/health` JSON `"cublas": true/false` 노출.
- `Cargo.toml`/`Cargo.lock` 4크레이트 `2.1.3`, `CHANGELOG.md` `[2.1.3]`, `README.md` 버전·`DS_CUBLAS_PATH`·빌드/기동 후 체크리스트 추가(`AGENTS.md` 없음 → 미생성).
- 로컬 테스트: `cargo test --workspace --offline --quiet` PASS (363 passed, 1 ignored — 최종 수치 재확인). 단위 테스트 3종 추가(cublas 후보 순서·CUDA env·DS_CUBLAS_PATH 우선순위, `/health` cublas).

## 확정된 결정
- 실컨테이너(`strata-opt:sm86`)는 CUDA 13이라 `libcublas.so.12`가 없고 `/usr/local/cuda/lib64/libcublas.so.13`만 존재 → 요구 후보 순서 유지 후 `.so.13`/무버전 폴백을 뒤에 추가해 라이브 로드 보장.
- Windows는 `DS_CUBLAS_PATH` + `CUDA_HOME`/`CUDA_PATH` `bin\cublas64_12.dll` 탐색 유지.
- `DESIGN_v2.0.MD` 없음 → `docs/DESIGN_SPEC.md` 기준. CUDA 커널 무변경, GPU1 무접촉.

## 실패한 시도 (재시도 금지)
- 원본 `16이면`(untracked)·기존 보존 브랜치 절대 미접촉.

## Before 실측 (v2.1.2, `:8096`, T=0, reasoning_effort none, max_tokens 1)
- cold_15k: prompt 16,201 tok, cached 0, TTFT 21.789s, prefill 746.4 tok/s.
- block_hit_15k: prompt 14,384 tok, cached 11,264, TTFT 4.160s, prefill 758.0 tok/s.

## 다음 할 일
- fix 브랜치 커밋 → 로컬 `main` ff-only 병합 → annotated `v2.1.3` 태그 푸시 + GitHub Release 게시.
- 서버 `git pull --ff-only` + 오프라인 릴리스 빌드(경고 0) → `docker restart dolsoe-muse-glimmer` → 워밍업 후 `/health`·로그·`/proc/1/maps`·After 실측 확인.
- worktree `DS_SM86_wt_v213`·`fix/cublas-fallback-path` 정리 후 팀장(`063caff0-2e12-439b-a760-5a40f10f5ef8`)에게 Before/After·Release URL 보고.
