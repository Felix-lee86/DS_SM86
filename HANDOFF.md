# HANDOFF — DS_SM86 (돌쇠엔진)

## 1. 현재 상태
- **완료:** Qwen4-35B-A3B 퀀텀 점프 `Q1`·`Q2`·`Q3` + 여유 VRAM 확정안(**① 512K 기본 컨텍스트 + ③ 116 MiB O(1) GPU Prefix 스냅샷 캐시 기본 ON, 다회차 슬라이딩**) + **Muse-Glimmer 회귀 0 최종 게이트(6/6 PASS + AR==Spec 3/3)** 전부 완료 (`feat/qwen4-phase2` `d68930c` + 리포트 커밋).
- **진행 중 / 대기:** 대표님 `v2.2.0` 릴리스 승인 대기 (`feat/qwen4-phase2` + `feat/dolsoe-eval-suite` `main` 병합, `:8096` 배포, `lineups.json` 등록).

## 2. 확정된 결정
- **Qwen4 기본 설정 (`gpu_runtime.rs`):** `QWEN4_DEFAULT_CTX = 524_288` (`INT8 KV`, `M=2048`), `DS_PREFIX_CACHE=1` 기본 ON (`116 MiB` D2D 스냅샷 + 다회차 슬라이딩 전진), `DS_KV_DTYPE=fp16` 폴백 시 안전상 `262_144` 캡. 피크 VRAM `22,493 MiB` (`≤ 23,000 MiB`), 6초 기동.
- **Q3 무손실 검증창 (`72aa81a`):** `Q4_TC_LO=1` / `Q4_TC_LO_MOE=1` 유지(`cos 0.9999999999`, 롤백 16/16), `mmap` 0-alloc + `side` 스트림 `hc_inject` + GDN 256-CTA + 비동기 `commit` + 드래프터 `hi-only` (`1.361 ms`) + SSE 드래프트 프리페치 → `verify_m8` `9.977 ms`.
- **철벽 격리:** `main`(`df4ce5e`), `/projects/DS_SM86`, 기존 Muse `.cu` 9개, `cublas_bf16.rs`, `Cargo.toml/lock` diff 0줄. 14 cubin 384함수 spill 0 B, 로컬 테스트 460/460 PASS(경고 0).

## 3. 실패한 시도 (재시도 금지)
- **검증창 타깃 `hi-only` (`Q4_TC_LO=0` / `Q4_TC_LO_MOE=0`):** 40층 MoE 라우팅 경계에서 전문가 1개 뒤집혀 `AR == Spec` 무손실 저해 → 타깃 `hi+lo` 복원(드래프터만 `hi-only` 유지).
- **여유 VRAM 방안 ②-A (`M=6144/7168`) / ②-B (`DS_PREUNPACK_DENSE` 사전 `s8` 상주):** ②-A는 `+1.5 GiB`에 `+0.9~2.2%` 저가성비, ②-B는 DRAM 트래픽 +55%로 디코드 `-0.3~-5.6%` 역행 → 코드 완전 제거.
- **`hc_mix_out_m8_f32` (256스레드):** 기존 1024스레드(`5.26 µs`)보다 `5.89 µs` 역행 → 기존 복원.
- **이전 폐기 유지:** `__match_any_sync`, 128×128 MoE 타일, `CUBLAS_COMPUTE_16F`, MoE f16 출력.

## 4. 다음 할 일
- 대표님 승인 시 `v2.2.0` 릴리스 실행:
  1. `feat/qwen4-phase2` (+ `feat/dolsoe-eval-suite`) → `main` 병합, 버전 `2.2.0`·`CHANGELOG.md`·`README.md` 갱신·태그 `v2.2.0` 푸시.
  2. 서버 `/projects/DS_SM86` pull → `scripts/build_sm86_cubins.sh` + release 빌드 → `:8096` 배포·`/health` 확인 및 `lineups.json` 등록.
- 상세 실측 리포트: `reports/2026-12-25-qwen4-quantum-q2-q3.md`
