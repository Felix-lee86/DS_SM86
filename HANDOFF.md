# Muse Glimmer 1.5 30B NVFP4 정합성 — 2026-12-21

## 현재 상태
- fix/phase4-muse-basalt-parity 구현 커밋 389d17c. 기준 main b2a7f41. 운영 배포 없음.
- 운영 bin/basalt와 SHA-256이 같은 /projects/scratch/llm-adamant-lab/basalt-sm86-muse-p0-fix (f327e2fa1), 운영 변환기·렌더러 및 실제 팩 메타와 대조.
- RTX 3090 단독 임시 :28196, 15,670,900,224 B 업로드, greedy 32토큰. 요청 “대한민국의 수도는 어디인가요? 한 문장으로 답해주세요.” → “대한민국의 수도는 서울입니다.” (8토큰), 연속 프랑스 질문 → “프랑스의 수도는 파리입니다.”
- 첫 토큰 58224(대한), min -16.896099, max 17.087767, NaN 0. near 32768과 강제 far(near 64, ctx 512) 동일 응답·첫 로짓 요약. 종료 후 3090 가용 22655 MiB 복귀. :8096 및 3060 음성 서비스 무접촉.
- Windows cargo test --workspace --offline 254/254 PASS(88+124+25+2+15). Linux nvcc sm_86 cubin 8개, 함수 26개, ptxas spill 0 B. QK 준비 커널 SASS STL/LDL 각 11개.
- 원본 Jinja + 독립 BPE 참조와 167개 ID 및 텍스트 API 헤더 포함 170개 ID 전부 일치, 디코드 왕복 일치.

## 확정된 결정
- 실제 NVFP4 하위 니블 우선, 128×4 스케일 타일 역변환, 행 스택 Q/G/K/V, E2M1×UE4M3×tensor_scale은 기존 muse_weights.rs와 일치.
- 임베딩과 Q/K 무가중 RMSNorm, Q × 3.87/√128, SWA 64쌍 절반 분할 θ=500000, Global NoPE. FP32 잔차·투영과 BF16 GEMV 입력. 층 내부 1+w, 최종 w. 20×tanh(raw×0.1961161345/20).
- 층별 SWA/Global 및 far 주소 분리. 현재 셀 포함, 검증 창 분리. 64채널별 FP16 스케일 INT8 KV. GQA 16:1, sigmoid 게이트와 SiLU(gate)×up 유지.
- Glimmer 팩은 특수 토큰·GPT4O 패턴·완전 일치 우선 BPE와 텍스트 Jinja 규칙 사용. 일반 텍스트 API는 assistant 뒤에 수신자 헤더 “ to=user<|message|>” 3토큰을 프리필한다. 본문은 모델이 생성한다.

## 실패한 시도
- Jinja 기본 강도 512로 assistant까지만 넣으면 32·256토큰 내 사용자 본문이 없었다. 내부 채널을 본문에 섞지 않는다.
- Windows에는 nvcc가 없어 로컬 테스트만으로 실제 커널을 검증할 수 없다. 서버 격리 빌드로 검증했다.

## 다음 할 일
- 팀장 검토 후 병합·CI/CD 판단. 실험 코드 경로 crates/ds-{core/src/tokenizer,cuda/src/muse_gpu_exec,models/src/engine}.rs, kernels/sm86/*.cu.
- 직렬 A16 경로 검증 범위다. Basalt의 별도 대량 프리필 및 각 층 비트 단위 동일성, 실제 장문 링 회전과 M17 투기 실행은 미검증.
