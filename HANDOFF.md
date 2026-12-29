# DS_SM86 인계 — Qwen4 FITQ2 Phase 1 · 2026-12-29
## 1. 현재 상태
- 로컬 feat/qwen4-fitq2-opt · 기반 ed59fc6. 로컬 커밋만 허용, push·배포 금지.
- 프로덕션·GPU1·Hy4.1/Muse 커널·wgp.py·16이면 무변경. GPU0 종료 1 MiB, 잔여 프로세스 0.
- INT8 자동 ctx 3.75bpw 393216(384K), 1.75bpw 예산 11776 MiB 262144(256K). 384K 전체 길이 추론은 미실행.
- H2 M=1/8 A8·스케일·합, H5 M=1 상태·출력 M0 바이트 일치. 두 모델 AR==Spec 3/3(출력 ID+EOS).
- qwen4_layers_sm86.cubin 45함수 stack/spill/LDL/STL 0. 릴리스·워크스페이스 경고 0. 독립 586 통과, 27 ignored.
- 결과 /projects/scratch/ds_hy41_build/q4_p1_final/ (이하 F). M0는 ../q4_m0/, 첫 후보는 ../q4_p1/.
- 최종 F/fixed/ 3.75 Spec 워밍 57.185초, mincore·원본 RSS 10,140,928/10,140,928페이지. 16K 후 여유 1542 MiB.
- 3.75 AR 128 상한 EOS 81개, M0 10.521→8.386 ms/tok, GPU 6.967→6.858 ms, 호스트 준비 중앙값 1.725→0.035 ms.
- 3.75 Spec 256개 M0 5.728→3.614 ms/tok, GPU 10.504→10.496 ms, 호스트 중앙값 8.194→0.073 ms.
- 16K 첫 프리필 M0 콜드 3983→6619 tok/s(+66.2%), M0 동일 프롬프트 재요청 6935 대비 -4.56%. PF/AR/Spec read_bytes=0.
- AR·1.75는 마지막 워밍 파일 읽기 변경 직전 측정. 1.75 워밍 OFF. 3.75 AR도 100% 상주, 마지막 변경 후 Spec과 재대조 통과.
## 2. 확정된 결정
- PLE 10개+임베딩 포함 1개 총 41,537,241,088 B. DS_QWEN4_PLE_WARM=0 또는 MemAvailable < 대상+4GiB면 생략.
- 워밍용 fd만 POSIX_FADV_RANDOM, 순방향 16KiB 읽기 후 원본 mmap(MADV_RANDOM)에 MADV_POPULATE_READ. mlock 없음.
- 테이블 위치 캐시와 고정 풀(실기 QD12), PF_HOST_THREADS 기본 물리 코어 수. GDN H2·H5만 유지.
- DS_QWEN4_SPEC_LOG=1과 DS_QWEN4_LOG_TOKEN_IDS=1 동시 설정 시 검증용 생성 ID가 로그에 남는다. 기본 비활성.
## 3. 실패한 시도
- H3 중복 계산, H4 fence·티켓으로 Spec 각각 +317.6/+137.3µs. 커널·호스트·테스트 원복. 재도입 금지.
- 임시 mmap은 원본 PTE가 비고, 큰 읽기 중 회수 발생. F/warm_spec 68.002%, F/confirm 74.617%. drop_pagecache 0.
- 본체 캐시 콜드 시 약 402만 majflt, 적재 75초. 워밍은 본체 적재 뒤 시작한다. 가용 RAM만으로 페이지 상주를 보장하지 않는다.
## 4. 다음 할 일
- 팀장 914b7928-23e5-46ed-b0d1-25cdbd0bfa31 보고 후 현 세션에서 Phase 2 지시 대기. 아카이브·추가 실행 금지.
- F/fixed/, F/verify_fixed.log, F/check.log, F/summary.log, F/unit.log, F/files.sha256 참조. 추가 검증 허용량 2회 소진.
- 1.75 독립 M0 AR·Spec 보충 생략. 팀 진행 브리핑은 팀장이 서버 ~/.paseo/info/LLM돌쇠.md 갱신.
