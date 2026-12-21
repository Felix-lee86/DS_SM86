# DS_SM86 HANDOFF (FITQ splitws 배선 + A/B 벤치마크 — `feat/fitq-splitws-ab-bench`)

## 1. 현재 상태
- 브랜치 `feat/fitq-splitws-ab-bench` (base `feat/fitq-only` `8625776`, origin 푸시 완료).
- `splitws` 고속 커널 배선 완료:
  - 타깃 t4: `q_proj`/`attn_gate` N=4096 splits=4, `o_proj`/`down_proj` N=6656 splits=3 (`gate/up` 유지)
  - 드래프터 t2/t4: `fc`/`ffn_down` splits=6, `attn_q` splits=5 (`gate/up` 유지)
  - 세션에 워크스페이스(타일×분할×2048×4B)·카운터(1회 0 초기화, 마지막 블록 자동 복원) 선할당/전달
  - `DS_VERIFY_TREE_SIZE`(2..=32 clamp, 기본 32) 지원, 수집기 종료 시 `dropped_total` 로그 추가
- 검증: `cargo test --workspace --offline` **403 PASS, 0 FAIL, 경고 0**.
- A/B 실측(Linux RTX 3090 GPU0 단독, `max_tokens=256`, 3워크로드×T=0/T=0.7):
  - A1 t4+t2+M=16: code 120.65/107.70, json 29.02/28.66, ko 24.17/22.87 tok/s
  - A2 t4+t4+M=16: code 119.38/110.24, json 29.17/28.82, ko 22.52/25.13 tok/s
  - A3 t4+t2+M=32: code 115.14/118.43, json 34.33/31.68, ko 26.24/24.83 tok/s
  - **승자: DFlash2-FITQ-t2 (t2 확정)** — JSON T=0/T=0.7 수락률 차 0.36/0.21%p(≤1%p) & draft_ms 0.92/0.89ms 절감(≥0.5ms), code T=0 TPS 우위. 전 워크로드 U+FFFD 0.
  - splitws 효과(임시 OFF 대비 T=0): verify_ms ~3.9ms↓, 1스텝 ~4.1ms↓ (+5~6% TPS)
- `DS_ONLINE_COLLECT` 게이트: C0 vs C1 최대 |스텝 차| **0.0368ms < 0.05ms**, `dropped_total=0`, 샤드 24개/레코드 340건 JSONL 오류 0, 레코드 수==로그 window 340.
- 리포트: `/tmp/ds86-fitq-ab/AB_REPORT.md` (서버), 원시 결과 `/tmp/ds86-fitq-ab/results.jsonl`.
- 운영 `:8096` 원복 완료: NVFP4 ds86 서버 `/health HTTP 200 ready=true`, GPU1 RTX 3060 무접촉.

## 2. 확정된 결정
- splitws는 `FitqProjBinding.splitws`로 프로젝션별 라우팅(1이면 기존 커널). K/N이 128 배수이고 세션 용량 내일 때만 splitws, 아니면 자동 폴백.
- 드래프터는 t2 채택(코딩·JSON 규칙 충족, draft_ms 일관 절감). M=32 DDTree는 JSON/KO에는 유리하나 코딩 TPS 하락으로 최종 미채택.
- T=0.7 벤치마크는 `top_k=20, top_p=0.95, seed=424242`를 보내 GPU Top-K/P 검증 경로를 사용해야 한다(미지정 시 Host 샘플링 폴백).

## 3. 실패한 시도 (재시도 금지)
- T=0.7 요청에 `top_k` 미지정 → `top_k=0`이라 `GpuSampleMode::Host`로 폴백, `DS_DEBUG_SPEC` 창 0개. `top_k` 지정으로 해결.
- `git reset`/빌드 후 `pkill -f` 패턴이 자기 SSH bash 명령줄과 매칭되어 셸이 종료될 수 있음 → 별도 명령으로 분리.

## 4. 다음 할 일
- FITQ E2E `draft_ms`(~36.7ms)가 NVFP4 B0(~5.6ms) 대비 큰 병목 → 드래프터 FITQ GEMM/런치 오버헤드 프로파일링(nsys) 및 그래프 캡처 확인.
- FITQ 타깃 `verify_ms`(~42ms) vs B0(~30ms) 갭 원인 규명 및 레거시 NVFP4 절단 이후 최종 FITQ 전환은 팀장 진행.
- 참조: `crates/ds-cuda/src/fitq_weights.rs`, `muse_gpu_exec.rs`, `crates/ds-models/src/engine.rs`, `scripts/bench_fitq_splitws_ab.py`.
