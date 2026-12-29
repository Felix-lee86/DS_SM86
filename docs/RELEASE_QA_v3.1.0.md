# 돌쇠엔진 v3.1.0 릴리스 Q&A

**Q1. 이번 v3.1.0의 핵심 변화 두 가지는 무엇인가요?**
A1. ① 235B 초대형 MoE 모델 **`Hy4.1-flash-FITQ2-3.05bpw`**(`84 GiB`)를 소비자용 **단일 24GB GPU(RTX 3090) + 호스트 RAM + NVMe 3-Way 하이브리드**로 `128K`까지 자동 프로파일링(`hy41_hw_profile`)·멀티턴 프리픽스 재사용과 함께 정식 지원합니다.
② 기존 **`Qwen4-35B-A3B-FITQ2` (`3.75/1.75bpw`)**에 PLE 100% RAM 워밍(`read_bytes=0`), 자동 **`384K`** 확장(24GB), SM86 협력형 `cp.async` Dense·MoE·HC 커널 재설계, `KO-Gate` 헤드 융합을 **트레이드오프 0(100% 비트 동일)**으로 적용해 대폭 가속했습니다.

**Q2. Qwen4 FITQ2는 v3.0.1 대비 실제로 얼마나 빨라졌나요?**
A2. 동일 `seed=17` SpeedBench에서 **`3.75bpw`(24GB, 자동 `384K`)**는 8분야 **`+13.7% ~ +56.1%`**(`191.3~423.7 tok/s`), AR **`+35.8%`**(`122.0→165.8 tok/s`), 16K 콜드 프리필 **`+53.6%`**(`4,526→6,952 tok/s`) 향상되었습니다.
**`1.75bpw`(12GB, 자동 `256K`)**는 8분야 **`+25.2% ~ +85.0%`**(`228.0~484.0 tok/s`), AR **`+41.2%`**(`132.0→186.3 tok/s`) 향상되었고, 두 모델 모두 고정 12문항 `12/12 PASS` 및 **`AR==Spec 3/3` 일치**를 통과했습니다.

**Q3. Hy4.1-flash 235B MoE 실측 성능과 정확도는 어떤가요?**
A3. RTX 3090 24GB + Xeon E5 DDR3 + NVMe 환경에서 SpeedBench 고정 12문항 **`12/12 PASS`**, Thinking ON `32.3~44.3` / OFF `22.5~65.2 tok/s` (`r=4 dyn 84.6 tok/s`), **Hard 120K (`120,021` tok) 프리필 `869.7 tok/s` · 디코드 `34.21 tok/s`**, 자유 서술 96토큰 LongCTX 누적 프리필 `644~901 tok/s` · 캐시 적중 `49.6~79.0%`, NIAH 32K/64K **`3/3`**, Tokenizer **`5/5` 0오차**, 툴콜링 **`4/4` 결함 0건**을 실측했습니다.

**Q4. 기존 Muse 3.8bpw 모델에는 회귀가 없나요?**
A4. 동일 `v3.1.0` `ds-server`와 19종 `.cubin`(미수정 18종 바이트 100% 동일, 전원 `spill 0 B · stack 0 B`, `workspace 588/588 PASS`)에서 `Muse 3.8bpw` (`1M INT8`, `21.57 GiB`) `AR==Spec 3/3` 및 SpeedBench `12/12 PASS` (`322.0~516.1 tok/s`, 회귀 0)를 확인했습니다. 또한 `/health`의 Muse `kv_dtype` 라벨을 실제 구조에 맞게 `int8`로 정정했습니다.

**Q5. 공식 벤치마크와 차기 트랙은 어떻게 되나요?**
A5. `scripts/eval/` 공식 SpeedBench에 비반복 다도메인 **LongCTX 콜드 + 누적 곡선(자유 서술 96토큰)**이 정식 통합되었습니다. 차기 트랙으로는 4인 동시 사용(`max_running=4`), Gemma 4 전용 포크 엔진, 차세대 대형 MoE를 검토 중입니다.

- 상세 벤치마크·기동 가이드: [README.md](https://github.com/Felix-lee86/DS_SM86/blob/main/README.md) · [CHANGELOG.md](https://github.com/Felix-lee86/DS_SM86/blob/main/CHANGELOG.md) · [docs/USER_CASES.md](https://github.com/Felix-lee86/DS_SM86/blob/main/docs/USER_CASES.md)
