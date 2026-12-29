# DS_SM86 인계 — feat/qwen4-fitq2-opt · 2026-12-29 · v3.1.0 최종 배포 준비 완료 (Hy4.1 + Qwen4)

## 1. 현재 상태
- **로컬 레포 `C:\Users\ktit6\projects\DS_SM86` (`feat/qwen4-fitq2-opt`):** Hy4.1 + Qwen4 Phase 1~2B 구현·공식 벤치·이미지 2장·릴리즈 문서 완료 (**`git push`·머지·프로덕션 `/projects/DS_SM86` 배포는 대표 최종 승인 대기 중**, GPU0 `1 MiB` 클린).
- **Hy4.1-flash-FITQ2-3.05bpw (`84 GiB`, 24GB+128GB RAM+NVMe, `128K INT8`):**
  - SpeedBench `12/12 PASS`, Thinking ON `32.3~44.3` / OFF `22.5~65.2 tok/s`, Hard 120K `869.7 PF / 34.21 Dec`, 개선 LongCTX 96tok 자유 서술 PASS(콜드 `627/865/983`, 누적 PF `644~901`, 캐시 `49.6~79.0%`, 유지율 `68.6%`), NIAH 32K/64K `3/3`, Tokenizer `5/5`, Tools `4/4`.
- **Qwen4-35B-A3B-FITQ2 (`55247fa`, `v3.0.1` → `v3.1.0` 동일 `seed=17` 공식 비교):**
  - `3.75bpw` (24GB, 자동 `256K→384K`, PLE 100% 상주, `22.11 GiB`): SpeedBench 8분야 **`+13.7%~+56.1%`** (`191.3~423.7 tok/s`), AR **`122.0→165.8 (+35.8%)`**, 16K 콜드 PF **`4,526→6,952 (+53.6%)`**, GPU AR `6.97→6.00ms` / Verify `10.50→9.01ms`, `Fixed 12/12`, `AR==Spec 3/3`.
  - `1.75bpw` (12GB `11776`, `256K`, `11.39 GiB`): SpeedBench 8분야 **`+25.2%~+85.0%`** (`228.0~484.0 tok/s`), AR **`132.0→186.3 (+41.2%)`**, 16K PF `3,654→3,762`, Verify GPU `8.66→7.60ms`, `Fixed 12/12`, `AR==Spec 3/3`.
  - `KO-Gate`: `ko_gate_rank1.bin` 배치·융합(오버헤드 `~0`), 단 `axis_quality`에서 베이스 모델 차이로 한자 15자(0.26%)·`ko10` 반복 1건 관측(JSON 5/5·가나 0·UTF-8 0) → 투명 보고 완료.
- **기존 회귀 & 품질 게이트:** `Muse 3.8bpw` (`1M INT8` 라벨 정정) `AR==Spec 3/3`·`12/12 PASS`, 18개 미수정 cubin 바이트 동일, `fitq2_sm86` 96함수 `0 spill/stack`, `workspace 588/588 PASS`, `eval 15/15 PASS`.
- **공식 벤치 이미지 2장:** `docs/BENCHMARK_HY41_v3.1.0_2026-12-29.png` + `docs/BENCHMARK_QWEN4_v3.1.0_2026-12-29.png`.

## 2. 확정된 결정
- Hy4.1 기본값 고속(`HY41_CACHE_BIAS=0.02`), Qwen4 PLE 38G 백그라운드 RAM 워밍 허용 + `INT8 384K` 자동 확장 + 트레이드오프 0 원칙.
- 차기 사전 조사(Pi 읽기 전용): 동시성 4명(`res_concurrency_4.md`), Gemma4 향단이(`res_hyangdan_gemma4.md`) 완료·아카이브, Pi #3(`d5ccbc10`, 미스트랄 나노 MoE) 진행 중.

## 3. 실패한 시도 (재시도 금지)
- S28~S30, Phase 1 H3/H4·대형 1MB 워밍(`compact_stall`), Phase 2A/2B H10(174reg/64reg 스필)·hc 티켓융합·A재사용.

## 4. 다음 할 일
- 대표 최종 승인 후: `feat/qwen4-fitq2-opt` → `main` 머지·push → 태그 `v3.1.0` → `/projects/DS_SM86` CI/CD pull·빌드·재기동 및 `/health` 스모크.
- Pi #3(미스트랄 나노) 보고 도착 시 차기 3대 트랙 종합 브리핑.
