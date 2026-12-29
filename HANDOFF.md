# HANDOFF.md — DS_SM86 (`feat/hy41-flash`, HEAD `1f479d5` = H4-S33-DSA-IDX-MULTI)

## 1. 현재 상태 (2026-12-29 10:55 KST)
- **S33 채택 `1f479d5`**: DSA 인덱서 다중 CTA + 프리필 8K 제한 해제 + 인덱서 RoPE 표 풀 단위 + 롱컨텍스트 정식 벤치. 진행 중 실험 없음, GPU0 1 MiB.
- 같은 세션 A/B(정식 벤치 마일스톤, `HY41_DSA_IDX_MULTI=0` vs 기본) 128K: AR 8.36→20.95 t/s(119.7→47.7 ms/tok), fix:2 12.71→31.70 t/s(157→75 ms/rnd), 2K 청크 attn 10.36→2.29 s. 기울기 AR +0.458→−0.005 ms/tok/K, attn +0.077→+0.0096 s/K. Before attn은 S31과 전 마일스톤 ±0.08 s 일치.
- 커널(단위, 128K 풀 33024): M=1 6.27→0.091 ms(68×), M=3 6.19→0.187, 프리필 128행 49.4→6.49 ms. `sel` diff 0(V 512..32768 × M 1/3/16/64, 동점·패딩 포함).
- 회귀(각 1회): cubin 0 spill/stack·LDL/STL 0, workspace 573/0 경고 0, 4bpw golden 0/483328(cos S30과 10자리 동일), QA 5/5·NIAH 2/2(7/7 텍스트 S30과 동일), 8K 웜 프리필 1125.7 t/s = 같은 세션 a7399c3 1130.6(−0.4%, S26 1157은 세션 차).
- 증적: 서버 `/projects/scratch/ds_hy41_build/s33_idx_multi/`(bin·cubins·U/LC/LCB/G4/QA/P0/P0B log·LC.csv·LCB.csv·compare.txt·orig/). src_tree = 커밋 blob SHA 4/4 일치.

## 2. 확정된 결정
- 인덱서: `Kernels::idx_multi` = `hy41_idx_pf_score_kernel`(grid ⌈n/16⌉×M) → `hy41_idx_pf_select_kernel` 일반화(grid ⌈n/2048⌉×M, 1단=점수, 2단+=u64 키, 청크별 내림차순 이어쓰기라 같은 점수는 원소 순서=풀 번호 → 단일 CTA와 비트 동일). 디코드·검증·프리필 공통. `HY41_DSA_IDX_MULTI=0` → 디코드 행당 1 CTA·프리필 >8K 16행 그룹(기존). 인덱서는 그래프 밖 즉시 실행이라 CUDA Graph 무관.
- 스크래치: 디코드 `scores` 뒤 트리 영역(128K +1.06 MiB), 프리필 `wd.out` 남은 자리 sub행(128K 128행, 추가 VRAM 0). RoPE 표 풀 행(128K 32.25→8.06 MiB).
- RoPE 절감으로 cap 8256 상주 +1 슬롯(6617→6618) → P0 hit/bus/cpu 결정론 수가 S26과 다름(배치 차이, 수치·라우팅 동일은 golden·QA로 확인). 결정론 수 비교는 상주 수가 같을 때만.
- 벤치: `hy41_exec::longctx_bench::hy41_longctx_bench`(실행법·env는 모듈 주석, 러너 `s33_idx_multi/run1.sh`). 기본 마일스톤(ADV 8192 → 상주 6201, S31 6352 대비 −151), `HY41_LONGCTX_FULL=1` = S31 B 동일 조건. 코퍼스 `scripts/hy41/longctx_corpus.py`.
- **비교는 같은 세션 A/B만**: Engram 페이지캐시·프로세스 콜드스타트로 other·AR이 크게 흔들림(2K AR Before 62.0 vs After 48.4 ms, other 13.2 vs 4.4 s). fix:2 ms/rnd는 같은 바이너리도 런 간 최대 20 ms 차(S31 vs Before 8K 88.2 vs 67.7).
- 경계: 프로덕션 `/projects/DS_SM86`·GPU1·`wgp.py`·로컬 `16이면`·Engram I/O·kv_b 포맷·tiers·Qwen4/Muse 무접촉.

## 3. 실패한 시도 (재시도 금지)
- S25: `PF_MOE_TILE=64` 기본화, 64 MiB 단일 WillNeed, `PROMO_BUS=1`, MLA M>1 MT, project 4단 cp.async, `-mtune`, plain8 M≤4/8, 그래프 내 일반 이벤트, `MADV_HUGEPAGE`, `B1=100`, m4/m5 INT8, CPU 16T, LFU.
- S28 프리필 cuBLAS INT8(1157→1112), S29 M=1 SIMT dp4a(fix:2 −3%), S30 교차층 A식 선행 H2D(예측 직렬 +0.95 ms/tok > MoE 절감, 증적 `s30_decode_spec/v2/`).
- S31 기준선 단독 비교로 이득 산정 금지(위 페이지캐시 교란) — 반드시 같은 세션 대조군.

## 4. 다음 할 일
- 팀장 지시 대기. 후보: ① 과제 2 Engram I/O(신규 텍스트 2K 청크 other 4~13 s로 프리필 최대 병목) ② 과제 3 kv_b 포맷.
- 인덱서 남은 성장(128K attn +1.15 s/2K 청크) = 점수 커널 셔플 바운드(128행 6.49 ms vs 셔플 하한 ~2.4 ms): (풀,헤드)당 스레드 전치 + 같은 XOR 트리 순서 합산으로 비트 동일 ~2× 여지(미검증, `kernels/sm86/hy41_indexer_sm86.cu`).
- S30 후속(예측 사이드 스트림)·트랙 3 CI/CD 배포·4bpw 정리 확인은 이전과 동일.
