# 돌쇠엔진 v3.1.0 릴리스 Q&A

**Q1. 이번 v3.1.0에서 가장 크게 달라진 점은 무엇인가요?**
A1. 235B 초대형 MoE 모델 **`Hy4.1-flash-FITQ2-3.05bpw`**(`84 GiB`)를 소비자용 **단일 24GB GPU(RTX 3090) + 호스트 RAM + NVMe 3-Way 하이브리드**로 `128K` 컨텍스트까지 실시간 구동할 수 있게 정식 지원합니다.
별도 `HY41_*` 튜닝 없이 `ds-server --model-path ...`만으로 하드웨어 자동 프로파일링(`hy41_hw_profile`)과 멀티턴 프리픽스 KV 재사용이 자동 적용됩니다.

**Q2. 실제 성능과 정확도는 어느 정도인가요?**
A2. RTX 3090 24GB + Xeon E5 DDR3 + NVMe 환경에서 SpeedBench 고정 12문항 **`12/12 PASS`**, Thinking ON `32.3~44.3 tok/s` · OFF `22.5~65.2 tok/s` (`r=4 dyn 84.6 tok/s`), **Hard 120K (`120,021` tok) 프리필 `869.7 tok/s` · 디코드 `34.21 tok/s`**, LongCTX `2K→96K` **디코드 유지율 `93.9%`**, NIAH 32K/64K **`3/3` Exact Match**, Tokenizer **`5/5` 0오차**, 툴콜링 **`4/4` 결함 0건**을 실측했습니다.

**Q3. 기존 Muse · Qwen4 모델에는 영향이 없나요?**
A3. 동일 `v3.1.0` `ds-server`와 19종 `.cubin`(전원 `spill 0 B · stack 0 B`)으로 `Muse 3.8bpw` (`1M`), `Qwen4 3.75bpw` (`256K`), `Qwen4 1.75bpw` (12GB `256K`) 3종을 실기 검증해 **전 모델 `AR==Spec 3/3` 일치 및 SpeedBench `12/12 PASS` (회귀 0)**를 확인했습니다.

**Q4. 공식 벤치마크 스위트도 달라졌나요?**
A4. 네, `scripts/eval/` 공식 SpeedBench 축에 비반복 다도메인 **LongCTX 콜드 프리필(`2,8,16`K) + 누적 프리필/캐시 적중률/디코드 곡선(`2K→128K`)**이 정식 통합되었습니다.

**Q5. 앞으로 예정된 업데이트는 무엇인가요?**
A5. 다음 트랙으로 `Qwen4-35B-A3B-FITQ2` (`3.75/1.75bpw`)에 한국어 한자 혼입 방지(`KO-Gate`) 통합, 상주 샤드 선택 프리폴트(콜드 부팅 단축), 커널 경계 융합 및 12GB `chunk=512` MoE 타일 최적화를 진행할 예정입니다.

- 상세 벤치마크·기동 가이드: [README.md](https://github.com/Felix-lee86/DS_SM86/blob/main/README.md) · [CHANGELOG.md](https://github.com/Felix-lee86/DS_SM86/blob/main/CHANGELOG.md) · [docs/USER_CASES.md](https://github.com/Felix-lee86/DS_SM86/blob/main/docs/USER_CASES.md)
