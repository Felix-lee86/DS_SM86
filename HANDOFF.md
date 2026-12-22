# DS_SM86 HANDOFF (perf/fitq-decode-core)

## 1. 현재 상태
- 브랜치 `perf/fitq-decode-core`(base `perf/fitq-verify-27ms` `8e3eeb4`, main 미병합). `:8096`은 main(`a1d3bea`) 바이너리로 원복.
- P0 원인: `AdaptiveSpecGate`가 저수락 구간에서 M=1(~22.6 ms/토큰) 8토큰 쿨다운으로 전환했고, 이 라운드는 `DS_DEBUG_SPEC`에 안 찍혀 "라운드 +7~10 ms"처럼 보였음(json 256토큰 중 51토큰, +1.15 s).
  → 게이트 기본 OFF(`DS_ADAPTIVE_SPEC=1`로 켬), `ds_sm86`에 `engine_round_ms`/`http_round_ms`/`decode_rounds`/`spec_rounds` 추가.
- 무손실 결함 2건 수정: ① M=1(16워프)과 검증(4워프)의 어텐션 키 분할 차이 ② `DS_SPEC_DECODE=0`에서 DFlash2 링 검사로 프리픽스 재사용이 거절되어 프리필 구성이 달라짐.
  → 같은 요청 순서에서 T=0 7종 × t2/t4 출력이 M=1과 7/7 비트 일치(rep0), t2==t4.
- P1: 텐서코어 공용 어텐션 `attn_mma_i8_kernel`(M=1·선형·트리 공용, 절대 위치 16키 타일, 청크 ≤16 고정 병합). 트리 어텐션 3.13→1.10 ms(ko_struct), json 3.85→1.37 ms.
  융합: Q/K 프렙+KV append(3→1), split-KV 병합+AttnGate+FHT4096(2→1), 드래프터 dyn_conv2+bf16 변환. 그래프 커널 verify 788→684, draft 175→165, M=1 787→683.
- 실측(7종×3회, 256토큰, T=0): t2 라운드 30.44→28.88 ms(verify 25.50→23.92, draft 4.93→4.96), 평균 tps 275.0→292.0, json 76.6→97.5.
  t4 31.12→29.59 ms. M=1 22.32→22.02 ms. 워크로드 평탄도(max−min) 0.95 ms.
- **목표(t2 26.8 / t4 27.8 / M=1 20.0 ms, t4 GEMM 16.2 ms) 미달.** 잔여: verify t4 GEMM 17.5 ms, lm_head 1.59, 드래프트 lm_head 1.59, 드래프트 t2 GEMM 1.38.

## 2. 확정된 결정
- 어텐션 정규 누산: Q FP16 + INT8 K/V 정확 FP16 변환, mma f32 누산, 타일=절대 위치 16키, tpc=2^k(≥4, 청크≤16), 워프 t≡w(mod 4) → 워프 0..3 → 청크 0..15 고정 순서. 토글 `DS_ATTN_MMA=0`.
- 동일성 비교는 반드시 같은 요청 순서(rep0끼리). 프리픽스 캐시 복원량이 달라지면 프리필 수치가 달라짐(사전 특성).
- E[τ] 비교는 게이트 OFF base 기준(게이트 ON은 저수락 구간을 M=1로 빼서 E[τ]가 부풀려짐). 동일 조건 Δ +0.005~+0.075.
- t4 GEMM ncu(클럭 고정): gate/up/down 744~751 GB/s(DRAM 82%), qgkv 593~605, o_proj 540~567, REG 40, 이론 점유율 50%/실측 28~37%, stall 1순위 mio_throttle. M=1↔M=16 층당 +0.9%.

## 3. 실패한 시도 (재시도 금지)
- 트리 검증만 512스레드로 맞추기(v1): prose는 일치했지만 json은 프리픽스 캐시 차이로 불일치(원인은 어텐션이 아니었음).
- 비-GEMM 융합 3종의 속도 이득은 0.05~0.1 ms(행당 1블록 지연이 지배). 층 경계 PostFfnNorm+AttnNorm 융합은 DFlash 탭(층 출력 잔차)과 충돌해 보류.
- 드래프터 q/k/v·gate/up 입력 양자화 공유: 투영별 FHT 부호(sign_in)가 달라 공유 불가(제거).

## 4. 다음 할 일
- t4 GEMM: 패킹 해제를 레지스터 직행으로 바꿔 mio_throttle 줄이기, qgkv/o 소형 GEMM 웨이브 정렬.
- M=1: 디코드 루프 파이프라이닝(호스트 갭 ~1 ms), 양자화 커널 행 분할. 드래프트 lm_head(1.59 ms) 축소 검토.
- 측정 자산: 서버 `/tmp/ds86-core/{srv,nsys3,nsys_all,ncu2,final,memcheck2}.sh`, `bucket.py`, `cmp.py`, `finsum.py`, `ncuparse.py`.
- 관련: `kernels/sm86/{attn_sm86,kv_stage,fitq_sm86,dflash2}.cu`, `crates/ds-cuda/src/muse_gpu_exec.rs`, `crates/ds-models/src/engine.rs`.
