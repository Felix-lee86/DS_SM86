# DS_SM86 HANDOFF (perf/fitq-25ms-graph-fuse)

## 1. 현재 상태
- 브랜치 `perf/fitq-25ms-graph-fuse` (base `main` `8b6fc49`), `origin` 푸시 완료. `:8096`은 main 바이너리로 원복(`DS_ONLINE_COLLECT=1`, /health 200 ready).
- 반영: ① q+gate+k+v 그룹 GEMM 1회 launch(`fitq_packed_t4_group[_splitws]_kernel`, split 3=68타일×3=204블록 1웨이브)
  ② 드래프터 plain8 split-K(`fitq_plain8_mma_splitws_kernel`; conv kernel_projection split 6, selector hidden split 13).
- nsys(코드 T=0, 96토큰): QGKV 70.9→45.8 µs/레이어, 드래프터 conv 48→20.5 µs, selector hidden 47→10 µs. 출력 v3와 전체 동일.
- 실측(RTX 3090 GPU0, A1, M=16, DDTree ON, 256토큰, base=main 동일세션):
  | wl T | draft ms | verify ms | 1스텝 ms | decode tps | 수락률 |
  | ko 0 | 5.37→5.19 | 27.50→26.64 | 32.87→31.82 | 53.3→55.1 | 7.33 동일 |
  | json 0 | 5.38→5.19 | 27.76→26.95 | 33.15→32.14 | 74.4→77.0 | 13.73 동일 |
  | code 0 | 5.33→5.10 | 27.73→26.84 | 33.06→31.95 | 279.4→289.3 | 57.14 동일 |
  T=0.7도 동일 경향(−1.1 ms). U+FFFD 0, completion 토큰·수락 수 동일.
- 검증: 서버 `cargo test --workspace --offline` 273 PASS·경고 0, `build_sm86_cubins.sh` spill bytes 0.
- **목표 25~27 ms 미달(31.8~32.1 ms).**

## 2. 확정된 결정
- verify는 이미 단일 CUDA Graph로 재생 중(nsys: 윈도당 1261커널 중 1170 graph 노드, cuGraphLaunch 윈도당 2회). `cuda_graph_captures` 카운터는 디코드 그래프만 세므로 0이 정상.
- int32 누산은 split 수와 무관하게 정확 → 그룹/split 변경은 T=0 비트 동일.
- 토글: `DS_FITQ_GROUP=0`(그룹 끔), `DS_FITQ_GROUP_SPLITS=1..6`(기본 3).

## 3. 실패한 시도 (재시도 금지)
- gate+up 그룹 launch: 312블록이 1웨이브(~246 슬롯) 초과 → tail-wave로 170→215 µs 악화.
- gate/up split 3: 87→95 µs 악화. o/down split 4: 24.6→25.6, 86.6→87.1 µs(개선 없음).
- QGKV split 4(272블록): 56.9 µs(split 3의 45.8보다 느림).

## 4. 다음 할 일 (25~27 ms까지 남은 레버, nsys 근거)
- 하한: lm_head plain8 1.345 GB는 이미 ~847 GB/s(1.59 ms)로 HBM 한계, draft·verify 각 1회 → draft 2.5 ms대는 lm_head 공유/축소 없이는 불가.
- verify: gate/up/down(66.5 MB×3, ~765 GB/s, 레이어당 ~260 µs) 파이프라인 STAGES/블록당 처리량 개선(1블록/SM 처리량이 낮아 tail에 취약), SWA 어텐션 1.9 ms, FHT/rmsnorm 양자화 ~2.3 ms 융합.
- draft: `dflash_selector_topk_kernel` 0.47 ms(15블록) 다중블록화, 호스트 오버헤드 ~0.6 ms.
- 관련: `kernels/sm86/fitq_sm86.cu`, `crates/ds-cuda/src/muse_gpu_exec.rs`(`fitq_group_*`, `fitq_gemm`), `crates/ds-cuda/src/fitq_weights.rs`.
- 서버 측정 자산: `/tmp/ds86-25ms`(worktree), `/tmp/ds86-25ms-ab/{run,final,nsys}.sh`, `/tmp/fitqprof-g{2,3,4}.sqlite`.
