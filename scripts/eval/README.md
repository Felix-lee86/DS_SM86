# 돌쇠엔진 6대 축 종합 평가 스위트 (`scripts/eval/`)

Python 3.10+ 표준 라이브러리 전용(외부 pip 0). 서버에서는 CPU/네트워크만 사용(`CUDA_VISIBLE_DEVICES=""` 권장).

## 파일
- `dolsoe_eval.py`: 통합 CLI, 축별 `PASS/WARN/FAIL`, JSON·마크다운 성적표
- `http_client.py`: `urllib.request` HTTP/SSE + TTFT/토큰 속도 계측
- `axis_health.py`: `/health`(`ready`,`cublas`,`draft_svd`,`vram_used_bytes`,`version`) + Cold TTFT/디코드 저속 폴백 경고
- `axis_integrity.py`: `T=0` 결정론, 상태 격리, `--dump-tokens`/`--compare-dump` 무손실 대조
- `axis_quality.py`: 한국어 10문항 한자·일본어·깨진 UTF-8·영단어 혼입률, 8-gram 3회 반복, `finish_reason=length`, JSON 스키마 5종
- `axis_niah.py`: 15/50/85% 3바늘 장문 NIAH, 결정적 셔플, Exact Match(1글자 오차 FAIL), 504/타임아웃 적발
- `axis_tools.py`: OPTIONS 204+CORS, 표준 SSE, `stop` 배열, `finish_reason`, `developer`/`tool` role, `T=0.7`·`T=1.0 top_p=0.95` 다중 도구 10종 결함 카운트
- `axis_tokenizer.py`: 들여쓰기 코드·연속 줄바꿈·`snake_case`·특수토큰 리터럴 `prompt_tokens` HF 1토큰 대조(`--tokenizer-json`)
- `axis_speedbench.py`: SpeedBench 래퍼 — 8분야별 개별 `tok/s`와 최저/중앙/최고, Thinking ON/OFF, Hard, 고정 12문항(평균 단독 표기 금지)
- `test_eval_suite.py`: `http.server` 모의 서버 결함 주입 테스트

## 통합 실행
```bash
python scripts/eval/dolsoe_eval.py --base-url http://127.0.0.1:8096 --model muse-glimmer-1.5 \
  --axes all --niah-lengths 32768 \
  --speedbench-bin /projects/tools/speedbench/.venv/bin/speedbench \
  --output report.json --md report.md
```
- `--axes`: `all` 또는 `health,integrity,quality,niah,tools,tokenizer,speedbench`
- `--niah-lengths`: `32768`, `32768,65536` 또는 `32k,128k`
- 종료 코드: `0` PASS, `2` WARN, `1` FAIL

## 서버 SpeedBench (CPU/네트워크 전용)
```bash
CUDA_VISIBLE_DEVICES="" bash -lc '
  mkdir -p /projects/tools && cd /projects/tools
  git clone --depth 1 https://github.com/gpdev-Pilcothink/SpeedBench.git speedbench
  cd speedbench && python3 -m venv .venv && .venv/bin/pip install .
  SPEEDBENCH_CACHE_DIR=/projects/tools/speedbench/.speedbench/sources \
    .venv/bin/speedbench prepare-data --hard'
```
확인된 CLI: `speedbench run --url URL --model MODEL --workload all --out DIR --format markdown`
→ `DIR/report.json`. Thinking OFF는 `reasoning_effort=none` 주입 로컬 프록시로 측정, Hard는 `--hard --input-tokens 130816 --max-output-tokens 256 --skip-checks`.

## 무손실 덤프 대조 (AR == Spec / BLOCK_KV 0 vs 1)
```bash
python scripts/eval/axis_integrity.py --base-url http://127.0.0.1:8096 --model muse-glimmer-1.5 --dump-tokens ar.json
# 비교 설정으로 서버 재기동
python scripts/eval/axis_integrity.py --base-url http://127.0.0.1:8096 --model muse-glimmer-1.5 --dump-tokens spec.json
python scripts/eval/axis_integrity.py --compare-dump ar.json spec.json
```

## 테스트
```bash
python -m unittest discover -s scripts/eval -v
```
