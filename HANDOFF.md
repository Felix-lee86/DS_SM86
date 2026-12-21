# DS_SM86 인계 (2026-12-21)

## 현재 상태
- `fix/w8a8-prefill-echo-and-random-seed`에서 Muse W8A8 프리필 에코와 요청별 시드를 수정했다. 기준은 9d6014d다.
- RTX 3090에서 Muse, DS_PREFILL_W8A8=1, FlashAttention-2 활성, 캐시 미사용으로 검증했다.
- 시나리오 A(188토큰, 그리디 128) 원문 반복 3회와 부분 반복 → 0회, 20자 반복률 0.7209 → 0, 한국어 해설 281자.
- 단일 스트림과 투기적 디코드에서도 각각 반복률 0을 확인했다. 온도 0.6, top_p 0.95, top_k 40, 시드 0·1·2·42 모두 에코가 없었다.
- 프리필 4회 평균(DS_SPEC_DECODE=0, 생성 16토큰, cached_toks=0)으로 2,266토큰 2,000.9 → 1,962.9 tok/s(98.1%), 4,488토큰 2,075.5 → 1,992.0 tok/s(96.0%).
- 온도 0.6 실요청 64토큰 2회씩 비교해 시드 생략 시 서로 다른 응답, seed=42 고정 시 동일 응답을 확인했다.
- Windows와 Linux에서 `cargo test --workspace --offline` 각각 335개 전부 통과. Linux 경고 0개, Windows는 nvcc 미설치 모의 빌드 안내 1건.
- `scripts/cuda_tests/w8a8_down_microtest.cu` 실기 검증 통과. 서버 /projects/DS_SM86은 기존 main 472e4eb로 깨끗하며 배포하지 않았다.
- 임시 빌드와 계측 파일 삭제, 18096 종료, gpu3090.lock 해제, GPU0 1,466 MiB 사용률 0%. GPU1 및 운영 8096 무접촉.

## 확정된 결정
- 원인은 게이트·SwiGLU 이상치가 키운 행별 INT8 간격이다. 첫 층 W8A8 SwiGLU 64행을 재양자화하면 66.86%가 0이 됐다.
- 반올림 잔차를 254배 확대하여 두 번째 INT8 행으로 투영한다. 같은 표본의 평균 상대 L2 오차가 12.00%에서 0.059%로 줄었다.
- `crates/ds-cuda/src/muse_gpu_exec.rs`에서 O 전체와 SWA Down에 한 GEMM으로 적용하고 Up 버퍼를 재사용한다. Global Down은 기존 정밀도 유지.
- `kernels/sm86/rmsnorm_rope.cu`와 `swiglu_nvfp4.cu`에서 잔차 생성·복원 및 가중치 8개 단위 변환을 처리한다.
- `crates/ds-server/src/main.rs`는 명시한 u64 시드를 우선하며 생략·null이면 온도 양수에서만 시각으로 초기화한 AtomicU64를 증가시킨다.

## 실패한 시도
- 2스트림 해제나 64행 제한으로는 에코가 그대로였다. O 또는 Down 단독 보정은 시드 2·42에서 반복이 남았다.
- 전 층 O와 Down 동시 보정은 2K 약 1,888 tok/s로 95% 하한 미달이었다. 출력 전치 생략도 처리량 개선이 없었다.

## 다음 할 일
- 팀장이 브랜치를 검토해 통합 여부를 판단한다. 운영 배포와 장문 전체 교사 강제 KL·정확도 평가는 수행하지 않았다.
