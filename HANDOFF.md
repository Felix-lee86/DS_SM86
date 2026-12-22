# DS_SM86 디코드 작업 인계

## 현재 상태
- 브랜치 `perf/fitq-final-25ms`: Task 2 `fitq_postnorm_rmsnorm_quant_kernel` 재작성·검증·커밋 완료.
- 커널: 416스레드(13워프) × 연속 16열, `float4` 벡터 로드/저장, `values[6656]` 공유 메모리 제거 및 레지스터 1-pass, 워프 FHT512, 13워프 축소. `muse_gpu_exec.rs` launch `[416,1,1]`, 테스트 하네스도 416.
- 검증: cubin 전체 91함수 spill 0 B, `test_fitq_sm86 --fused-only` PASS, racecheck 0 hazards, memcheck 0 errors, `cargo test --workspace --offline` 273 PASS·경고 0.
- 단독 마이크로벤치 103회: M=1 737→729 µs, M=16 758→750 µs (장기 10300회 실효 7.07→6.92 / 7.30→7.07 µs/call).
- 실서버 클린 2회 평균(T=0, 256토큰): t2 27.009→27.088 ms, AR 21.182→21.189 ms (노이즈 범위 동등). t2==AR 7/7 무손실 및 2회 반복 7/7 일치, U+FFFD 0.
- 기존 `233937d` 출력 대비 3/7 프롬프트(`ko_code`, `en_prose`, `ko_prose`) 내용 변화. 원인은 ss1 합산 순서(416×16 vs 256×26)에 따른 inv1 ulp·BF16 경계 반올림 차이로 t2·AR 양쪽 동일하게 변화하며 무손실 일치 자체는 7/7 유지.
- 서버 `:8096` 내려둔 상태 유지, GPU1 3060 무접촉, GPU0 정리 완료.

## 확정된 결정
- Task 2는 `fitq_postnorm_rmsnorm_quant_kernel` 1개 커널과 해당 launch/테스트 블록크기만 변경, 다른 커널 무수정.
- 구현은 레지스터 `v[16]` 1-pass, `red1/red2/red_m/red_s[13]` 축소, `__syncthreads` 4회, FHT512는 로컬 16 + `__shfl_xor_sync` 5단계.
- 기존 출력 비트 일치가 필요하면 ss1 구 합산 순서(256스레드×26 스트라이드) 복원이 필요하나 416×16 설계와 상충하므로 팀장 판단 대기.

## 실패한 시도
- 구 `values[6656]` 공유 메모리 및 256×26 스트라이드/512블록 절반 유휴 구조는 제거됨(재도입 금지).
- 서버 `/tmp/ds86-task2/` 베이스·후보 바이너리는 동일 cubin 경로를 읽으므로 측정 시 `base_cubins`/`runtime_cand`를 교체해 실행할 것.

## 다음 할 일
- 팀장 검토: 기존 출력 3/7 변화 수용 여부 또는 ss1 비트 동일 보정 여부 결정. 측정 산출물 `/tmp/ds86-task2/out1.jsonl`, `out2.jsonl`, `log-*`, `race_cand.log`, `memcheck_cand.log` 참조.
- 앞선 T4 GEMM 융합 상세는 `docs/FITQ_T4_GEMM_FUSE.md` 및 `6307b7c` 참조.
