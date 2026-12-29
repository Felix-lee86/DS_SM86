# DS_SM86 인계 — feat/hy41-flash · 2026-12-29 · S34

## 1. 현재 상태
- S34 구현 8b893e1, 기반 S33 1f479d5 및 인계 8bc8114. 로컬 수정 후 scratch src_tree로 scp, Rust 4개 LF SHA-256 일치. 배포 없음.
- 서버 /projects/scratch/ds_hy41_build/s34_engram_async/ 에 bin, src.sha, run.sh, LC·LCB 로그/CSV/env, compare.txt, G4·QA·P0 및 ws·ws_rest 로그 보관.
- 정식 벤치 동일 바이너리·S33 cubin·코퍼스·cap 132096·상주 6201, After(LC)→Before(LCB) 각 1회. 아래 수치는 Before→After.
- 128K 프리필 24청크 합 678.618→214.163초(193.15→612.02 t/s, 3.17배). 첫 전진 8K 43.902→11.261초(186.6→727.5 t/s).
- 지점별 직전 2K t/s는 2K 236.4→414.4, 8K 161.9→490.1, 10K 163.7→482.9, 16K 160.5→483.0, 32K 177.5→487.4, 64K 170.3→443.3, 96K 176.1→219.5, 128K 165.8→401.8.
- 누적 대기 506.770→42.592초, attn 102.588→102.918초, MoE 66.615→66.442초. 후속 10청크 L1 대기 ≤0.007ms. 96K 대기 5.069초 포함.
- O_DIRECT 전 구간 true, MAJFLT 0, 4KiB 환산 10,381,744→8,635,016(−16.8%), 최대 RSS 60.55→59.99GiB. 128K free 387MiB 동일.
- Engram BF16·INT4 단위 0/227,328 차이, keep·고유 수 동일, 취소 회수 확인. workspace 합산 574 통과/경고 0(아래 TMPDIR 참고).
- 4bpw golden AR 0/483328, 3.05bpw QA 5/5·NIAH 2/2(S33과 7개 답 동일), 8K 웜 1194.8 t/s(S33 기록 1125.6), MAJFLT 0. GPU0 종료 1MiB, 진행 중인 시험 없음.

## 2. 확정된 결정
- crates/ds-cuda/src/hy41_engram_prefill.rs — Linux x86-64 native AIO QD 상한 128, 4KiB 페이지 병합(동일 파일·경계 행 포함), 청크·슬롯 단위 중복 제거와 LRU 일괄 잠금. 3.05bpw INT4 48+2B, BF16 192B.
- hy41_engram.rs 해시와 RMSNorm 공용. hy41_exec.rs 한 생산자와 용량 1 채널을 프리필 scope 안에서 회수. L31 전송 후 다음 L1을 선조회. HY41_ENGRAM_ASYNC=0 또는 AIO 초기화 불가 시 동기 경로.
- MMAP 기본 off, 추가 상주 캐시 0B. 정렬 버퍼 512KiB 등 일시 사용. 실제 64/96GB 장비 실측은 없음. hy41_longctx_bench.rs LONGCTX_IO의 read_bytes÷4096 사용(AIO는 syscr 미집계).
- 0비트 차이는 Engram 단위. 롱컨텍스트 AR 생성문 3/8 동일, S33에서도 실행 간 변동. CPU/버스 분배 차이 관측, 인과 미확정.

## 3. 실패한 시도
- workspace TMPDIR에 ds_hy41_build가 들어가면 기존 형식 판별 테스트 1건이 Hy41로 오인. unset TMPDIR 후 해당 1건과 미실행분만 통과. 모델 판별 코드 무수정.
- S25~S31 기각안은 8bc8114의 HANDOFF.md §3 참조. 이전 세션 단독 대비로 속도 이득을 산정하지 않는다.

## 4. 다음 할 일
- 팀장 검수 대기. 별도 지시 전 추가 시험·S35 kv_b·배포 금지. GPU0 단독 flock /tmp/gpu3090.lock, 종료 1MiB 확인 원칙 유지.
