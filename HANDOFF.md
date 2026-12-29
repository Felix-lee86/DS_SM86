# DS_SM86 인계 — Qwen4 FITQ2 Phase 2B · 2026-12-29
## 1. 현재 상태
- 로컬 feat/qwen4-fitq2-opt(P2A 3c7ce0f 위 커밋). 로컬 커밋만, push·배포 금지. 프로덕션·GPU1·Hy4.1/Muse 커널·wgp.py·16이면 무변경.
- 결과 /projects/scratch/ds_hy41_build/q4_p2b/(이하 P). P2A 최종 cubin 기준은 P/base_p2a(README 참조).
- MoE(M≤8): fitq2_q4d_moe8(gate_up rot128, 8워프 128행), fitq2_q4d_moe2(down rot0, 2워프). moe_b128과 같은
  (전문가, 슬롯) 대응·A 행·K 2분할 누산((s0)+s1)이라 비트 동일. plain8 전문가가 있으면 기존 moe_b128.
- HC: fitq2_hc_up_mix4(열 16 × 스트림 4 CTA, W·xn 선행 로드, 마지막 CTA가 같은 순서로 4스트림 평균)가 기존 up_mix를
  대체(제거). Fitq2Exec hc_ws(256 KiB)·hc_cnt(16), 카운터는 inc 랩 + Qwen4Exec::reset에서 0.
- 3.75 AR GPU 6254.4→6001.7 µs(7.855→7.517 ms/tok), Verify GPU 9816.7→9013.8 µs(3.327→3.125 ms/tok).
- 1.75(12GB c512) AR GPU 5556.7→5364.5 µs, Verify 8661.6→7601.5 µs(3.342→3.197 ms/tok), 16K 3680 tok/s.
- 패스당 MoE AR 1499.8→1329.3, Verify 3783.5→3111.3 µs. HC(사이드 inject 포함) AR 1880.4→1751.0, Verify 2738.0→2589.4 µs.
- AR==Spec 3/3(3.75·1.75), α=0 출력 M0·회귀 기준 일치(P/metrics.json).
- 게이트: 변경 cubin은 fitq2_sm86뿐(96함수 0 stack/spill/LDL·STL, 기존 93함수 SASS 동일), 나머지 18개 P2A와 바이트 동일.
  릴리스·테스트 경고 0, 테스트 588 통과/27 무시. 측정 후 GPU0 1 MiB, 잔여 프로세스 0.
## 2. 확정된 결정
- 측정 조건은 P2A와 같게 DS_KO_GATE_ALPHA=0(파일 배치 후 기본 α=1.0). 4단계(3.75 warm Spec/AR, 1.75 Spec/AR) 각 1회.
- MoE는 코드 런타임 분기 1커널(전문가 코드가 CTA마다 다름). FITQ2 전문가에는 plain8 없음(SMEM은 fq6 기준 37 KiB).
## 3. 실패한 시도(재시도 금지)
- MoE M=1: CTA 안 K 2그룹(16워프, 동적 SMEM) 17.7 vs 17.2 µs, uids 코드순 정렬·down 8워프 ±2%,
  gate_up 역회전 이연 2워프 16.4 vs 16.9 µs — 모두 무효. ncu: issue 35%, 점유 16%, no_instruction(경로당 ~10 KiB SASS).
- HC: hc_down 2/4행(A 재사용) 0.93~0.98× 역행. down+up 티켓 융합(생산자 우선·교착 없음·비트 동일) 0.92~1.01× 무효.
  ncu: hc_down long_scoreboard 34.6, up_mix barrier 7.2·mio 7.1 → 단계별 직렬 지연 사슬이 지배.
- H10: c512 런치당 1094 µs ≈ c2048 1096 µs(토큰과 무관, 전문가 디코드 바운드). 강제 SM당 2블록(64레지스터)은
  스필 760 B로 0.59~0.75× 역행. ≥1.5× 게이트 미달 → 미통합(레포 미반영).
- 주의: q4_p2a/cubins의 fitq2_prefill 사본은 H10 원복 전 판이다(P2A 최종 바이너리는 P1과 동일).
## 4. 다음 할 일
- 팀장 914b7928-23e5-46ed-b0d1-25cdbd0bfa31 보고 후 검수·종료 지시 대기. 아카이브 금지.
- MoE M=1: 워프당 16블록 체인 단축(정수 내적 K분할 + P1 순서 누산) 설계를 하네스로 먼저 실측.
- HC: 3커널 직렬 사슬 자체를 줄이는 재배치(예: norm/mix를 이웃 커널 에필로그로 흡수) 검토.
- H10: 스필 없는 레지스터 ≤64 소형 토큰 타일 설계. 하네스 scripts/cuda_tests/bench_qwen4_p2b.cpp(moe/hc/h10 모드).
- 측정 P/p2b.py, 검증 P/check_p2b.py, 분해 P/moehc_break.py, SASS 대조 P/sass_diff.sh.
