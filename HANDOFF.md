# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷

- **갱신:** 2026-12-26 (로컬 LLM 개발팀 워커 트랙 H-2 — FITQ2 디코드 코드별 템플릿 특수화)

## 1. 현재 상태
- 브랜치 `feat/fitq2-engine`. 트랙 H-2 완료: `load_row`의 런타임 15종 switch를 `template<int CODE> load_row_t`로 대체하고 `b64`/`q4_small`/`moe_b128`/`mma_s8_b128`(lm_head 경로)에 커널 진입 1회 `FQ2_DISPATCH(code, 본문<C>)` 적용.
- 실측(RTX 3090 290W, T=0, 128tok, HTTP E2E): 3.75bpw AR `~117 → ~141.5 tok/s`, Spec 순수/적응형 ko 125 / py 498~504 / json 305~311. 1.75bpw AR `~154 tok/s`(ctx 131072, budget 11776), 적응형 Spec ko 147/py 544/json 380.
- 검증: fitq2_sm86.cubin 전 함수 `STACK 0·SPILL 0`(전체 cubin 16개 spill 0), `cargo test --workspace` 499 PASS, `AR==Spec` 4/4(3.75·1.75, 순수·적응형), 비전 512×512 정상, FITQ 1.0 3.20bpw 부팅·정상 응답.

## 2. 확정된 결정
- 코드별 본문은 템플릿 함수로 두고 `__shared__`는 커널 쪽에서 선언해 포인터로 전달(16 인스턴스 정적 shared 합산 방지).
- 언롤/점유 설정(매크로 기본값): `b64` `(512,1)`+unroll4, `moe_b128` `(512,1)`+unroll4, `q4_small`/`mma_s8_b128` unroll2(`(256,4)` 유지). 모두 spill 0.

## 3. 실패한 시도 (재시도 금지)
- 4종 전부 unroll4 + `(…,2)`/`(256,4)` 한도: `moe_b128` spill 592B, `b64` 192B, `mma_s8` 316B → 레지스터 한도 때문에 minBlocks=1(b64·moe)로만 unroll4 가능.
- `b64` unroll2 + `(512,2)`: STACK 8B(spill 0)라 STACK 0 게이트 위반 → 미채택.
- nsys는 `--cuda-graph-trace=node` 없이는 커널 데이터가 비어 있음.

## 4. 다음 할 일
- nsys(노드 추적) 기준 `b64` N=8192 avg 30.7µs(min 22µs), `moe_b128` 28~58µs(전문가 수 의존), lm_head 443µs(대역폭 ~305µs 하한) → 아직 물리 한도의 2~3배. 타일 prefetch(다음 b의 raw 워드 선로드)와 `q4_small`(N=4096~, 16µs) 개선 여지.
- FITQ 1.0 3.20bpw는 AR!=Spec(순수) 불일치 관측(1.0 경로는 이번 변경 무관, 기준선 미확인) — 필요 시 `f729a1c`에서 비교.
- 파일: `kernels/sm86/fitq2_sm86.{cu,cuh}`.
