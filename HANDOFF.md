# HANDOFF (2026-12-23 `feat/prefill-w4a4-exp` W4A4 1단계 실측)

## 현재 상태
- 브랜치 `feat/prefill-w4a4-exp` (`main` `4fb82d6` 기준, 로컬·원격 푸시). `main` 미병합.
- 코드 커밋 `b1b37f2`: `DS_PREFILL_W4A4_SIM`(0/1/2) + FFN 전용 fake-quant 커널 2종 + `cargo test --workspace --offline` 291 PASS.
- 실험 ① RTX 3090 `290 W` 실측:
  - Gate/Up (4096×19968×6656): cuBLAS INT8 `4.14 ms / 262.9 TOPS`, PTX s4 `4.21 ms / 258.5 TOPS` (0.98×).
  - Down (4096×6656×19968): cuBLAS INT8 `4.11 ms / 264.7 TOPS`, PTX s4 `4.33 ms / 251.6 TOPS` (0.95×).
  - PTX s4: 128×128×128 타일, 8워프/256스레드, cp.async 2-stage, `128 regs / spill 0 B / smem 40,960 B / occ 2 blocks·16 warps/SM`, 정확성 `256³` bit-exact PASS.
- 실험 ② 30B FFN W4A4 시뮬(`:18096`, GPU0 단독):
  - 4K·32K 3-Needle `NOVA-7701 / VEGA-8802 / RIGEL-9903`: SIM0/1/2 전부 3/3 순서 일치. SIM1/2는 사고문 접두가 본문에 섞이고 최종 코드가 개행 없이 붙는 포맷 열화.
  - JSON: 3모드 모두 스키마 유효(destination/days/budget_usd/notes, 3일). SIM1/2는 사고문 접두(194/276자)가 앞에 붙음.
  - 코드: SIM0 미완(코드블록 없음), SIM1은 깨끗한 Python 코드 블록이나 768토큰 상한에서 절단, SIM2는 4K 문서를 앞에 반복 출력 후 코드 진입(열화).
  - 산문: 3모드 모두 한글 깨짐/반복/치환문자 0. SIM0·SIM1 5문단 완결, SIM2 4문단으로 끝나 구조 지시 1문단 누락.
  - 정리: `ds-server` 0개, `:8096/:18096` 미기동, GPU0 `1 MiB`, GPU1 `10,726 MiB` 무변경, `/tmp/bench_s4_vs_s8*` 삭제.

## 확정된 결정
- `DEFAULT_TENSOR_OP` + row-major A/B 는 TN 매핑(`m=N,n=M,k=K, opA=T, opB=N`)에서만 INT8 TC 가속(262~269 TOPS) 확인. NN은 72 TOPS 비-TC 경로.
- 128×128 타일 s4 커널은 `K_TILE=128` + `ldmatrix.x4` + 80B 스트라이드에서 250~258 TOPS(이론 568 TOPS의 ~45%). `K_TILE=64`·ldmatrix 이전은 ~140 TOPS.
- W4A4 시뮬은 대형 프리필(`rows>=48 && !graph`) FFN Gate/Up/Down에만 적용, 활성 `sum_a`는 `fitq_i8_row_sum_kernel`로 재계산.

## 실패한 시도
- `K_TILE=64` / 128×64 warp 타일: 128~151 TOPS로 저하(메모리 지연 은폐 부족).
- `--ptxas-options=-v`만으로는 성능 차이 없음, 공유메모리 48B stride/ldmatrix도 K=64에서는 140 TOPS대.

## 다음 할 일
- 실모델 4-bit 사용 시 SIM1/2 출력 포맷 열화가 사고문 처리/토크나이저 파싱인지 추가 분리(예: `DS_DECODE_SIM` 범위 밖).
- PTX s4 260 TOPS 벽은 128×128 타일 DRAM 재읽기·290W 한계 영향 추정 → BM=256 등 대타일/L2 페르시스턴트로 350+ TOPS 여지 검증 필요.
- `main` 병합은 팀장·사용자 승인 후. untracked `16이면` 미접촉.
