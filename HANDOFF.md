# HANDOFF — DS_SM86 (Qwen4 Phase 2 / v2.2.0 릴리스 직전)
갱신: 2026-12-25 15:05 KST

## 1. 현재 상태
- **완료:** Qwen4 Q1~Q3 + 여유 VRAM `①+③`(512K INT8 KV + 116 MiB O(1) GPU Prefix 캐시) + **모델 분기·글리머 과거 이슈 전수 감사 및 잠복 결함 7종 수정·실기 검증 완료** (`feat/qwen4-phase2` HEAD=`b247bce`, `main`=`df4ce5e` v2.1.5 무수정).
- **최종 감사 수정(`b247bce`):** FITQ 헤더 `"model_type"` 기반 자동 분기(폴더명 무관), Muse 디렉토리 경로(`model.fitq`/`drafter.fitq`) 자동 해석, Qwen4 가용 VRAM(`cuMemGetInfo_v2`) 기반 자동 `ctx`/`chunk_m`/`prefix_cache` 하향(Windows WDDM OOM 방지), Qwen4 Prefix 캐시 `cached_tokens` 정확 보고, `/health` Muse `kv_dtype="fp16"`/`spec_decode=true`/`prefix_cache=true` 정합성, Qwen4 `ordered_json` 키 순서 보존, `qwen4_cublas` 명시 로그, `gpu_profile`/`far_prefill_warning` Muse 격리.
- **검증:** 로컬 464/464 테스트 PASS(경고 0, 금지 파일 diff 0줄), RTX 3090 실기(오도 심볼릭 링크 `/tmp/audit-muse-alias` Qwen4 자동 분기 + 3턴 Prefix `cached_tokens` 0→1880→1932 + `T=0/0.7/1.0` 도구호출 3/3 PASS + Muse 디렉토리 경로 자동 분기 `/health`·추론 PASS), GPU0 우리 프로세스 0개·290W·GPU1 무접촉.
- **대기:** 대표님 승인 즉시 `v2.2.0` 마이너 릴리스(`feat/qwen4-phase2` + `feat/dolsoe-eval-suite` `main` 병합, 버전 범프, 서버 `/projects/DS_SM86` 빌드, `lineups.json` 등록).

## 2. 확정된 결정
- **모델 분기 정본:** 경로명 문자열이 아닌 `model.fitq` 컨테이너 헤더 64 KiB 내 `"model_type"`(`qwen4*`/`muse*`)으로 1차 판별, Muse·Qwen4 모두 파일/디렉토리 경로 양쪽 지원.
- **Qwen4 기본 프로파일:** Linux 헤드리스 24GB(`free >= 22,500 MiB`) `ctx=512K`+`INT8 KV`+`Prefix 116 MiB` (`22.49 GiB`), Windows WDDM(`20,000~22,499 MiB`) `ctx=256K` 자동 하향.
- **철벽 격리 유지:** `Cargo.toml/lock`, `cublas_bf16.rs`, 기존 Muse `.cu` 9개 diff 0줄. 로컬 `C:\Users\ktit6\projects\DS_SM86` untracked `16이면` 절대 무접촉.

## 3. 실패한 시도 (재시도 금지)
- 타깃 검증창 `hi-only`(`Q4_TC_LO=0`) → 40층 MoE 라우팅 경계 1전문가 뒤집힘(드래프터만 `hi-only` 유지).
- 여유 VRAM ②-A(`M=6144/7168`) 저가성비, ②-B(`DS_PREUNPACK_DENSE`) DRAM +55%로 디코드 역행 → 폐기·제거 완료.
- `CUBLAS_COMPUTE_16F` / `__match_any_sync` / 128×128 MoE 타일 / `touch build.rs` 누락.

## 4. 다음 할 일
- 대표님 `v2.2.0` 릴리스 승인 수신 시:
  1. `feat/qwen4-phase2` + `feat/dolsoe-eval-suite` → `main` 병합, `Cargo.toml` `2.2.0` 범프, `CHANGELOG.md`·`README.md` 갱신, `v2.2.0` 태그·릴리스 푸시.
  2. 서버 `/projects/DS_SM86` pull + cubin·release 빌드 + `lineups.json` Qwen4 돌쇠엔진 등록.
- 작업 경로: 로컬 worktree `C:\Users\ktit6\projects\DS_SM86-qwen4-2b`, 보고 리포트 `reports/2026-12-25-qwen4-quantum-q2-q3.md`.
