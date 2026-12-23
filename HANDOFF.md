# HANDOFF (2026-12-23 · 유저 피드백 3종 패키지 — 브랜치 `feat/user-feedback-pack`, main 미병합)

## 현재 상태
- 커밋 3개 푸시 완료, 로컬 `cargo test --workspace --offline` 전량 PASS / 경고 0. 서버 실측 완료·원상복구 완료.
- 작업1 멀티행 어텐션: `attn_mma_i8_multirow_kernel`(kernels/sm86/attn_sm86.cu) + `DS_ATTN_MULTIROW=1` 옵트인(기본 OFF).
  SASS stack 0 B / spill 0 B(186 reg, smem 9.7 KB)이나 **LOSSLESS 4/8 실패 + 속도 이득 없음** → 기본 비활성.
- 작업2 기본 추론 강도: `DS_DEFAULT_REASONING_EFFORT`(기본 high, xhigh 신규 지원), `/health.default_reasoning_effort`. 실측 통과.
- 작업3 비전: 24GB 실제 상한은 863토큰(활성화 312 MiB). `act_layout`에 프로젝터 버퍼 반영(대형 이미지 오류 수정), 기동 시 클램프+로그.

## 확정된 결정
- 멀티행 커널은 워프당 1행 순차 누산이라 AR(M=1, 4워프 병합)과 반올림 순서가 달라 비트 불일치 → 기본 OFF.
- `reasoning_effort` 우선순위: 요청 명시값 > enable_thinking > 서버 기본값. Anthropic 호환 엔드포인트는 기존 none 유지.
- 비전 2048~4096토큰은 추가 VRAM 0 B로 불가(2048=647 MiB, 4096=1.2 GiB 필요). 기본값 1024 유지(클램프로 863 적용).

## 실패한 시도 (재시도 금지)
- 멀티행: 1K~55K A/B 모두 0.91~1.08×(55K 0.91×). 원인 가설: 1 CTA/SM(186 reg×256)·행당 타일 순차(기존은 4워프 병렬)로 병렬성 손실.
  KV 중복 읽기는 L2에 흡수되어 55K 라운드 증가가 1K 대비 약 6 ms(32.0 vs 26.3 ms)뿐 — 병목이 아님.
- 서버 빌드: 호스트에 cargo/nvcc가 PATH에 없음 → 툴체인 `/projects/.rustup/.../bin`, `CARGO_HOME=/projects/.cargo`,
  `DS_CUBIN_DIR=<wt>/build/sm86-cubins`(build_sm86_cubins.sh 산출물) 지정 필수(아니면 mock 빌드 → GPU 초기화 실패).

## 다음 할 일
1. 55K 폭락의 실제 원인 규명(수락률/라운드당 토큰 vs 어텐션 시간 분리 계측). 어텐션 개선이 필요하면 4워프 병합 구조 유지한 KV 공유 설계 필요.
2. 비전 해상도: 활성화 버퍼 재배치(weights 슬롯을 workspace로 이동 + MLP 청크 축소)로 ~1400~2048토큰 가능성 검토. 청솔→청술은 해상도 무관(512토큰 정답, 863토큰 오답).
3. PR 생성/병합 여부는 팀장 판단.
