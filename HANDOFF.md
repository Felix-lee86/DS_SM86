# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷

- **갱신:** 2026-12-26 (로컬 LLM 개발팀 워커 트랙 H — FITQ2 디코드 고속화)

## 1. 현재 상태
- 브랜치 `feat/fitq2-engine`. 트랙 H: 3.75bpw AR `~100 → ~117 tok/s`(+17%, 목표 130~145 미달), `AR==Spec` 4/4(3.75·1.75, 순수/적응형 Spec 모두) 일치.
- 변경: HC 5커널 융합(`hc_norm_quant`/`hc_mid_quant`/`hc_up_mix_quant`/`hc_down` 256스레드), 공유전문가 SwiGLU+양자화 융합, PLE key/value `dense_pair`(양자화 1회), blk_in A8 캐시, MoE `moe_b128`(M=1~8 공용, 역-FHT 인라인, K 2분할 512스레드), 대형 N `b64`(K 4분할 512스레드, 고정 순서 합산).
- 검증: cubin 16개/478함수 `STACK 0·SPILL 0`, `cargo test --workspace` 498 PASS, ds-server 경고 0, 비전 512×512 정상(VRAM +4 MiB 노이즈), FITQ 1.0 3.20bpw 스모크 PASS.

## 2. 확정된 결정
- M=1·M=8이 같은 커널·같은 누적 순서를 쓰는 한 K 분할 합산도 `AR==Spec` 유지(고정 순서 `((s0+s1)+s2)+s3`).
- 이전 워커 초안의 **M=1 인플레이스 GDN(`ar_inplace`)은 제거**: AR==Spec 4/4 전부 분기시키고 속도 이득도 없음(토글 A/B로 원인 확정).

## 3. 실패한 시도 (재시도 금지)
- `moe_b128`에 `#pragma unroll 2`(j 루프): 64레지스터 한도에서 spill 92 B → 폐기(unroll 1 유지). `b64`는 unroll 2 가능(spill 0).
- `ar_inplace`(M=1 GDN 인플레이스 융합): AR와 Spec 토큰 분기. 재도입 시 GDN 상태 갱신 비트 일치부터 증명할 것.

## 4. 다음 할 일 (디코드 135+ 까지 남은 병목, nsys 토큰당)
- `b64` N=8192(41회/토큰, 35µs vs 이상 10µs), `moe_b128` gate_up(32µs vs 이상 10µs), `q4_small` 151회/토큰(~1.8 ms): 타일 디코드(`load_row` 런타임 코드 switch)로 j 루프 직렬화 → **코드별 템플릿 특수화**로 j 풀 언롤·prefetch 필요.
- 1.75bpw AR은 ~70~80(첫 요청) 정도로 3.75bpw보다 느림 → 저비트 타일 디코드 ALU 병목 추정, 코드별 특수화로 함께 해결 가능.
- 파일: `kernels/sm86/fitq2_sm86.cu`, `crates/ds-cuda/src/qwen4_fitq2.rs`, `qwen4_verify.rs`.
