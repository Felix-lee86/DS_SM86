# HANDOFF — 2026-12-25 (Qwen4 Quantum Jump Q1 완료)

## 1. 현재 상태
- 브랜치 `feat/qwen4-phase2` 최종 코드 `266ee87`(+본 문서 커밋), 리모트 푸시 완료.
- 신규 구현: GPU Top-K 2커널(`qwen4_topk_local_f32`/`qwen4_topk_final_f32`, draft+target 각 ~0.3 ms) + GPU 페널티 3커널 + T>0 Leviathan 거부 샘플링(희소 `p/q`, 정확 AR 폴백) + 적응형 Spec 기본값(`WINDOW=24/DOWN=0.65/UP=0.8/PROBE=16`) + T>0 AR/프리필 GPU Top-K 샘플링.
- 상세 리포트: `reports/2026-12-25-qwen4-quantum-q1-spec-tpos.md`.
- 최종 게이트 PASS: cargo test(몬테카를로 100k L1<0.005 포함), SASS cubin14/함수362/spill0(B), ds-server release 경고0, 금지 파일 diff0.
- SpeedBench(3090 290W, `:18096`): ON 전분야 Before 대비 1.3~2.75× 상승(prose 208.35/code 308.04/json 271.89/random 150.86/lit 162.71/pattern228.30/math276.93/reasoning326.12), OFF json385.46·prose206.70, Hard 79.14→155.65, 고정 12문항 12/12.
- AR==Spec T=0 3/3 100% 일치 PASS. tools 4/4 결함0·niah 32K/128K/256K 3/3 PASS·integrity PASS(quality 기존 FAIL 동일). 피크 VRAM 22,953 MiB.

## 2. 확정된 결정
- SpeedBench 요청은 temperature 미지정→서버 기본 탐욕(T=0)이므로 ON/Hard 개선은 적응형 Spec·검증창 경로에서 나온다. T>0 거부 샘플링은 정확 AR 폴백 포함 무손실 설계를 유지.
- Top-K는 단일블록 shared-atomic radix(14.3 ms) 대신 16블록 로컬 Top-K→전역 결합 2커널로 확정(문턱/오버플로 없이 항상 정확).
- 적응형 Spec은 짧은 윈도(6)의 초기 수락률 변동 과민 전환을 피하려 24라운드 윈도·down0.65·up0.8·probe16으로 확정. 환경변수 override 가능.
- 선별적 폴백: `top_k>128` 또는 `top_k=0 && top_p>=0.999 && min_p=0`은 정확 AR 호스트 경로 유지.

## 3. 실패한 시도 (재시도 금지)
- 단일블록 3패스 shared-atomic radix Top-K: 248K×15행에 100만 atomic으로 14.3 ms(병목). 폐기.
- 문턱 필터 pool(K≤256 수집): 분포가 뾰족하면 pool<K(예: 4개)라 매 라운드 radix 폴백, 전역 hist atomic·tie 스캔으로 여전히 느림. 폐기→블록별 로컬 Top-K 2커널로 대체.
- T>0 드래프트 q에 타깃과 동일한 엄격 `filtered_probs_sparse` 적용: temp0.7에서 top-256 질량이 0.94로 top_p 0.95에 미달해 빈번한 폴백. 제안 분포는 후보 위 절단·재정규화(`proposal_probs_sparse`)로 해결(무손실 유효).

## 4. 다음 할 일
1. 팀장 보고: `reports/2026-12-25-qwen4-quantum-q1-spec-tpos.md` 전달(미달 항목: Hard 155.65<220, ON random/lit/prose 150~208, T=0 3종은 프롬프트 상이).
2. 팀장 직접 Q2/Q3: 탐욕 검증창/드래프터 라운드 비용(13~15 ms)·서버 스트리밍 비용·T>0 기본 서빙 조건 검증 이어받기.
3. 서버 정리 완료: `:18096` 종료, `/tmp/ds86-qwen4-q1`·`/tmp/ds86-eval-suite` 제거, GPU0 wgp.py만·290W·GPU1 무접촉.
