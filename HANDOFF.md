# DS_SM86 HANDOFF (perf/fitq-verify-27ms)

## 1. 현재 상태
- 브랜치 `perf/fitq-verify-27ms`(base `main` `a1d3bea`, main 미병합). `:8096`은 main 바이너리로 원복(`DS_ONLINE_COLLECT=1`).
- 반영(전부 T=0 출력 비트 동일, 7종×T2종×3회×t4/t2 84/84 일치, U+FFFD 0):
  ① 트리 어텐션 확정 문맥 8키 타일 ② argmax float4(272→33 µs) ③ swiglu 행 분할 2패스 양자화(24.5→12.8 µs/층)
  ④ selector top-k (행×16청크)+병합(430→~30 µs) ⑤ PostAttnNorm+FfnNorm 융합, AttnGate+O FHT4096 융합.
  토글: `DS_FITQ_SPLIT_QUANT=0`, `DS_DFLASH_TOPK_SPLIT=0`, `DS_FITQ_FUSE=0`.
- 실측(7종×3회 동일 배치 평균, 256토큰): t2 T=0 31.09→30.45 ms(draft 5.17→4.94, verify 25.92→25.51),
  t4 T=0 31.56→31.03 ms, M=1 22.84→22.32 ms. 게이트: spill 0 B, memcheck 0 errors, cargo test 273 PASS·경고 0, 수집기 ON−OFF ≤0.
- **목표(t4 28.5 / t2 27.5 / M=1 20.5 ms) 미달.**

## 2. 확정된 결정
- nsys 노드 트레이스는 cuGraphLaunch 호스트 시간을 1.8 ms로 부풀린다 → 유휴 버킷은 `--cuda-graph-trace=graph`로 측정(실제 ~0.25 ms).
- t4 GEMM은 ncu DRAM 84.8%(772 GB/s) → 상한 근접. verify 가중치 스트림(t4 12.56 GB + lm_head 1.35 GB)만 ~16~18 ms.
- SWA 트리 어텐션은 ncu issue 0.67/스케줄러(명령어 한계). 비트 동일을 유지하려면 (행,헤드,키-워프) 분할·누산 순서 고정 필요.
- 기본 드래프터 추천: t2(7종 평균 best TPS t2 278.0 vs t4 270.3, VRAM −43%). t4≈t2 수락률은 모델 README(6.875 동일)와 일치.
- base T=0 출력은 드래프터 수치(트리 모양)에 의존한다(사전 존재 특성) → 드래프터 커널도 비트 동일 유지 필요.

## 3. 실패한 시도 (재시도 금지)
- 트리 어텐션 2단계(스레드별 점수+smem): 레지스터 170개, 62→188 µs 악화, JSON 요청 500.
- 트리 어텐션 q-헤드 4개 블록 그룹(L1 공유): 62→67 µs(L2 대역폭 병목 아님).
- 어텐션 int8→float PRMT+FADD 변환: 62→70 µs(명령어 수 증가).
- t4 k128 GEMM STAGES 2→3: gate/up 동일, QGKV 45→55 µs(점유율 저하).
- dflash_attn 4워프 키 분할: 드래프트 −0.3 ms이나 트리 변화로 json/ko T=0 출력이 base와 달라짐 → 철회.

## 4. 다음 할 일
- 남은 상위 병목(verify): t4 GEMM 17.8 ms, SWA+Global 어텐션 3.3 ms, lm_head 1.59 ms. M=1: t4 GEMM 16.9, 양자화 2.0(1행=1블록), 호스트 유휴 1.0.
- 후보: PostFfwNorm+다음 층 AttnNorm 교차 층 융합, M=1 rmsnorm 양자화 행 분할, 트리 어텐션 다행(行) 공유 워프(비트 동일 설계).
- 측정 자산: 서버 `/tmp/ds86-24ms-ab/{run,srv,nsys2,ncu,all,chain}.sh`, `bucket.py`, `bucket_m1.py`, `idle.py`, `etau.py`, `prefill.py`.
- 관련: `kernels/sm86/{attn_sm86,fitq_sm86,dflash2,embed_lmhead}.cu`, `crates/ds-cuda/src/muse_gpu_exec.rs`.
