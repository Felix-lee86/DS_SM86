# HANDOFF — 2026-12-25 (Phase 2C-2B 동일 3090 290W 3엔진 비교 완료)

## 1. 현재 상태
- **브랜치:** `feat/qwen4-phase2` (기준 `e4a5d7d`). 코드 변경 없음, 본 라운드 산출물은 `reports/2026-12-25-qwen4-3engine-3090-290w-bench.md` + `HANDOFF.md` 커밋뿐.
- **실측 범위:** 팀장 지시대로 **돌쇠엔진은 재실측하지 않고** 2C-1(`reports/2026-12-25-qwen4-server-2c1.md`)·2C-2A(`reports/2026-12-25-qwen4-eval-muse-regression-2c2a.md`) 인용. 신규 실측은 **TensorFold(`tensorfold-fitq:2866350-sm86`, int8 KV + bf16 대조)** 와 **Seppia v0.7.0(Heretic-v3 KO-Gate GGUF, kv=fp8 + bf16 대조)** 2엔진.
- **조건:** RTX 3090 GPU0 290W, `:18096`, TensorFold는 돌쇠엔진과 **동일 NVMe** `/projects/models/fitq/Qwen4-35B-A3B-Unbound-v1.2-FITQ-3.20bpw` + DFlash2 8.00bpw 직접 마운트(복사 없음), ctx 266240, VISION=0. Seppia는 lineup 경로의 GGUF, ctx 262144, `--no-vision`, `--embed-host`.
- **핵심 결과(상세·전 분야 표는 리포트):**
  - SpeedBench Thinking ON Decode: Seppia가 8분야 전부 TF 상회(Seppia 286~655 vs TF 187~386, 돌쇠 89~165 tok/s). Hard Decode: 돌쇠 79.14 / TF 252.69 / Seppia 254.38. 고정 12문항 3엔진 모두 12/12.
  - 동일 T=0 256tok: 산문 TF 142.66 · 코드 돌쇠 376.2 · JSON Seppia 281.32 tok/s.
  - NIAH 3바늘 32K/128K/256K: TF·Seppia 전부 PASS. 장문 프리필(16.3K→137.8K): Seppia 9,024→8,387, TF int8 8,415→7,529 tok/s. Hard TTFT: TF 17.8 s / Seppia 18.4 s vs 돌쇠 26.7 s.
  - 피크 VRAM(wgp 포함): TF int8 23,319 MiB, Seppia fp8 23,631 MiB (돌쇠 22,951 MiB, 2C-2A). 전력캡 290W 유지.
- **정리:** 컨테이너/`:18096`/프로세스 0, GPU0 336 MiB·290W, GPU1 10,344 MiB/170W 무접촉. `/projects/tmp-seppia-dflash2`·`/tmp/ds86-3engine`·`/tmp/ds86-eval-suite`·`/tmp/dolsoe_speedbench_*` 삭제. `qwen4-tf-fitq`·`seppia-fitq-poc`·`lineup.sh` 원본 무수정.

## 2. 확정된 결정
- SpeedBench `prefill_estimate_tps`는 TTFR 기반이라 SSE 조기 헤더 엔진(TF/Seppia)에서 수백만 tok/s로 왜곡 → TF/Seppia 프리필은 `usage.prompt_tokens/TTFT`로 산출, NIAH는 고유 nonce로 콜드 측정.
- TF Thinking OFF는 요청 주입 시 prompt_tokens 2049로 SpeedBench 엄격검증(2048) 탈락 → 서버 `--no-thinking` 기동 후 직접 SpeedBench로 실측(7/8 유효, pattern은 단발 14tok로 측정불가). Seppia OFF는 요청 주입으로 7/8 유효(pattern 동일 사유).
- TF 장문 프리필은 NVMe Unbound v1.2 직접 마운트로 충분(HDD 복사 불필요). Seppia 모델은 운영 lineup대로 HDD `/mnt/data` GGUF 사용(비교 시 체크포인트·저장소 차이 한계 명시).

## 3. 실패한 시도 (재시도 금지)
- Seppia 기동에 지시 경로 `/projects/scratch/llm-adamant-lab/seppia-test/DFlash2`는 서버에 **존재하지 않음**. FITQ 드래프터 파일은 Seppia 로더가 safetensors만 요구해 실패.
- 해결: HF `RadixArk/Qwen4-35B-A3B-Dflash2/model.safetensors`(790 MB)를 `/projects/tmp-seppia-dflash2`에 임시 다운로드 후 사용·삭제. 재실행 시 이 경로를 다시 찾지 말 것(필요 시 동일 HF에서 재다운로드).
- 첫 Seppia 기동 시 `:18096` bind 충돌 1회(이전 엔진 종료 직후) → 포트 FREE 확인 후 재기동 성공.
- TensorFold에서 `MODEL_FILE=model.fitq` 미지정 시 start.sh 체크포인트 파일명 검사에 걸림(원본 무수정, docker 직접 실행으로 우회).

## 4. 다음 할 일
1. 팀장 보고: `reports/2026-12-25-qwen4-3engine-3090-290w-bench.md` 전달, `feat/qwen4-phase2` 커밋·푸시 완료 확인.
2. 필요 시 후속: (a) Seppia `kv=int8`/vision 포함 운영 lineup 조건 재측정, (b) Seppia GGUF NVMe 이전 후 공정 재비교, (c) TensorFold `TF_QWEN4_PREFILL_STEP=2048` 등 튜닝값과의 비교(이번엔 start.sh 기본값/무튜닝).
3. 릴리스/코드 작업 재개 전 2C-2A HANDOFF의 v2.2.0 준비 항목 참고(이번 라운드 코드 변경 0).
