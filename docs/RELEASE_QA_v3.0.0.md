# 돌쇠엔진 v3.0.0 릴리스 Q&A

**Q1. 이번 v3.0.0에서 가장 크게 달라진 점은 무엇인가요?**
A1. 차세대 양자화 포맷인 **FITQ 2.0**을 정식 지원하며, 기존 FITQ 1.0 모델과도 100% 하위 호환되는 단일 통합 엔진으로 전환되었습니다.
단일 소비자용 NVIDIA GPU(12GB·16GB·24GB)에서 모델 체급과 초장문 컨텍스트(Muse 기본 1M, Qwen4 256K~384K)를 그대로 활용할 수 있습니다.

**Q2. 새롭게 추가된 모델과 기능은 무엇인가요?**
A2. `Muse-Glimmer-1.5-30B-FITQ2-3.8bpw`(24GB·16GB 기본 1M)와 `Qwen4-35B-A3B-FITQ2-3.75bpw / 1.75bpw` 공식 지원이 추가되었습니다.
FITQ 2.0 `fq6` Zero-VRAM 멀티모달 비전(상주 VRAM +0 B)과 FITQ 2.0 본체 + FITQ 1.0 DFlash2 드래프터 크로스 페어링도 새로 지원합니다.

**Q3. 이전 버전 대비 어떤 부분이 개선되었나요?**
A3. `Muse 3.8bpw`의 프리필(128K 콜드 3,097 tok/s, 32K Prefix 캐시 TTFT 76.1 ms)과 AR/Spec 디코드(최대 506.7 tok/s, 공식 7대 축 ALL PASS)가 크게 개선되었습니다.
`Qwen4`도 대용량 PLE 지연 해소, 384K 수동 확장(22.36 GiB), 기존 FITQ 1.0 무손실 정합(4/4) 보강이 함께 반영되었습니다.

**Q4. 앞으로 예정된 업데이트는 무엇인가요?**
A4. 차기 마이너 업데이트로 `Qwen4 1.75bpw` 12GB 환경의 기본 컨텍스트를 256K로 상향하는 KV 메모리 최적화를 진행할 예정입니다.
이후 차세대 MoE 아키텍처(`Hy4.1-flash`) 조사 및 돌쇠엔진 구동 설계를 순차적으로 착수합니다.

- 상세 벤치마크·기동 가이드: [README.md](https://github.com/Felix-lee86/DS_SM86/blob/main/README.md) · [docs/USER_CASES.md](https://github.com/Felix-lee86/DS_SM86/blob/main/docs/USER_CASES.md) · [벤치마크 요약 PNG](https://github.com/Felix-lee86/DS_SM86/blob/main/docs/BENCHMARK_v3.0.0_2026-12-27.png)
