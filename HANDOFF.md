# HANDOFF (2026-12-23 · 12GB 저-VRAM 병합 + 12G 기본 256K — main)

## 현재 상태
- `feat/12g-low-vram-t3` → `main` 병합 완료(`1a6afc5`), 로컬·원격 브랜치 삭제. 타 브랜치(phase8-4 등)·`16이면`은 손대지 않음.
- GPU 자동 프로파일(`gpu_profile.rs`): 12G 예산 = 총 VRAM − **512 MiB**(실측 RTX 3060 11,909 → 11,397 ≥ 실점유 11,053), 16G = −1024, 24G+ 무변경. 단위 테스트에 실측 케이스 추가, `cargo test --workspace --offline` PASS/경고 0.
- `scripts/download_models.py --tier t4(기본)|t3`: t3 = FITQ-t3(12.81 GB) + DFlash2-t2 + 비전. `--dry-run`·`--selftest` 확인.
- 문서 3종(HTML/MD/README)에 RTX 3090 24GB & RTX 3060 12GB 실측 병기. HTML `핵심 4` 섹션(SVG 비교 차트 + 3060 카드 + 원본표). Edge headless: 텍스트 겹침·잘림 0건, PNG 저장 동작 확인.
- RTX 3060 12GB 실측: VRAM 11,053 → 비전 후 11,055 MiB, 프리필 32K 808.2, 디코드 T0 193.5/T0.7 190.3/AR 26.44, 8/8 LOSSLESS, 비전 3/3 PASS.

## 확정된 결정
- 12G 등급 `DS_MAX_CONTEXT` 미지정 시 262144(256K) 자동 주입(RAM OOM 방지), 사용자 값 최우선, 16G/24G+ 무변경. README에 GPU×RAM 기동 가이드 표.
- 12G만 마진 512(16G는 1024 유지): 12G 실점유가 1024 마진 예산(10,885)을 초과해 환경변수 없이 기동 불가했기 때문.
- 3090 VRAM(22,530)은 1M 기동 기준, 3060은 128K 기동 기준임을 차트 주석에 명시.

## 실패/한계
- 3060 메모리 구성요소별 실측 분해는 없음(총량·예산·여유만 표기).

## 다음 할 일
1. 능동 드래프터 Phase 3.
2. `DS_PREFIX_CACHE=1` 교차 스트레스 산문 미세 차이 조사.
3. 3060 프리필 청크 하락 완화(`crates/ds-cuda/src/low_vram.rs`).
