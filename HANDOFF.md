# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷

- **갱신:** 2026-12-26 (로컬 LLM 개발팀 워커 — `feat/fitq2-engine` 단일 통합 게이트 + FITQ1 `AR==Spec` 근본 수정)

## 1. 현재 상태
- 브랜치 `feat/fitq2-engine` (트랙 A~H + G-6 + M-2 + Muse 통합). 단일 통합 게이트 전부 PASS.
- 정적: cubin 17개 spill 0 B, `fitq2_sm86`(22)·`fitq2_prefill_sm86`(9)·`flash_attn2_sm86`(9, `fa2_decode*` 포함) 전 함수 STACK/SPILL/STL/LDL 0. `cargo test --workspace` 0 fail(499 PASS·5 ignored), release 빌드 경고 0.
- **FITQ1 3.20bpw `AR!=Spec`은 회귀가 아니었다**: `093bbe6` 기준선도 동일하게 2/4 불일치(py·en), 기준선↔HEAD 출력 4/4 동일.
  - 근본 원인: FITQ1 AR은 전용 M=1 GEMV 경로(`enqueue`), Spec은 검증창 M=8 TC hi+lo 경로 → FP 누적 순서 차이로 근소차 토큰 argmax 분기.
  - 수정: `step_graph`가 FITQ1도 FITQ2처럼 검증창 M=1 경로(`step_verify_ar_graph`) 사용. 결과 버퍼 선택은 `ar_v8: Cell<bool>`(마지막 AR 스텝 경로)로 일원화(`step_eager`/`step_stop`은 `b` 유지). `DS_QWEN4_AR_VERIFY=0`으로 구 경로 A/B 가능.
  - 결과: FITQ1 `AR==Spec` 4/4(순수·적응형·prefix cache 1), AR 139 → 143 tok/s(오히려 빠름).
- 4티어 실측(RTX 3090 290W, T=0, 128tok, thinking off, HTTP `decode_tps`):
  - FITQ2 3.75bpw(ctx 262144, 토크나이저 자동): 프리필 2K 7296 / 16K 7100 / 32K 6933 t/s, AR ~139, Spec 순수 ko133/py369/json476, 적응형 ko138/py377/json491, `AR==Spec` 4/4·4/4, 비전 +4 MiB, 피크 21.7 GB.
  - FITQ2 1.75bpw(budget 11776, ctx 131072): 프리필 16K 7144 / 32K 6967, 적응형 ko159/py377/json502, `AR==Spec` 4/4·4/4, 비전 +4 MiB, 피크 11203 MiB.
  - Muse t4+DFlash2 t2: 32K 직후 2K 3137 t/s, 16K 3089 / 32K 3104, round_ms 21.1~21.6, RAM KV 2/2, NIAH32K 3/3, 비전 PASS.
  - FITQ1 3.20bpw: 프리필 16K 7927, AR 143, Spec ko146/py417/json525, 4/4, 비전 PASS.

## 2. 확정된 결정
- AR은 모델 버전 무관하게 검증창 커널 M=1로 실행(무손실 Spec 계약 = AR과 비트 동일). 전용 M=1 경로는 디버그(`step_eager`)·옵트아웃 전용.

## 3. 실패한 시도 / 주의
- 서버 tar 전송은 `git -c core.autocrlf=false archive` 필수(CRLF면 빌드 스크립트 `$'\r'` 실패).
- 프리필 벤치 직후 첫 1~2회 FITQ2 서버 측정에서 AR 72·Spec 42 t/s 이상치 관측 → 단독 재측정 시 정상(139/133). 환경 편차, 코드 무관. 실측은 단독 재확인 필수.
- `pkill -f <스크립트명>`을 ssh 명령 안에서 쓰면 자기 셸까지 죽는다.
- 빌드는 `DS_CUBIN_DIR=build/sm86-cubins` 지정(없으면 build.rs가 17개 nvcc 직렬 재컴파일).

## 4. 다음 할 일
- FITQ2 디코드 커널 타일 prefetch(`b64`/`q4_small`), lm_head 대역폭 하한 접근(`kernels/sm86/fitq2_sm86.cu`).
- Muse `spec_rounds=0`(DFlash2-t2 적재되나 HTTP 통계상 투기 라운드 0) 원인 확인 필요 시 `crates/ds-cuda/src/muse_gpu_exec.rs`.
