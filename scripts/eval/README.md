# 돌쇠엔진 8대 축 종합 평가 스위트 (`scripts/eval/`)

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
- `axis_concurrency.py`: `/health` `max_running` 확인 후 동시성 평가 — C=1/2/4 총·슬롯별 tok/s, 문서형 비밀키 교차 누수, 공유 Prefix cached/TTFT/VRAM Δ, `T=0.7 top_p=0.95` 동시 완주 (`max_running<=1`이면 안전 SKIP)
- `axis_speedbench.py`: SpeedBench 래퍼 — 8분야별 개별 `tok/s`와 최저/중앙/최고, Thinking ON/OFF, Hard, 고정 12문항(평균 단독 표기 금지) + LongCTX 통합/단독 CLI
- `longctx_sweep.py`: 비반복 다도메인 결정적 코퍼스, 콜드 프리필 구간 스윕(`2,8,16`K)과 누적 프리필/디코드 곡선(`2K→128K` 또는 마일스톤)
- `make_concurrency_chart.py`: 동시성 Phase 3 공식 2×2 PNG 생성 스크립트(`matplotlib`, 한글 폰트 자동 탐지)
- `test_eval_suite.py`: `http.server` 모의 서버 결함 주입 테스트

## 통합 실행
```bash
python scripts/eval/dolsoe_eval.py --base-url http://127.0.0.1:8096 --model muse-glimmer-1.5 \
  --axes all --niah-lengths 32768 \
  --speedbench-bin /projects/tools/speedbench/.venv/bin/speedbench \
  --output report.json --md report.md
```
- `--axes`: `all` 또는 `health,integrity,quality,niah,tools,tokenizer,speedbench,concurrency` (`all`은 8대 축)
- `--niah-lengths`: `32768`, `32768,65536` 또는 `32k,128k`
- `--longctx-mode {off,milestones,full}`: 기본 `milestones`(콜드 `2,8,16`K + 누적 `2,8,10,16,32,64,96,128`K), `full`은 `2K`부터 `--longctx-step-k` 단위, `off`는 비활성
- `--longctx-max-k`(기본 128), `--longctx-step-k`(기본 2), `--longctx-start-k`(기본 2), `--longctx-cold-k`(기본 `2,8,16`), `--longctx-milestones 2,8,10,16,32,64,96,128`, `--longctx-decode-tokens`(기본 32)
- `/health`의 `ctx` 기준으로 누적 상한을 `floor((ctx-512)/1024)`K로 자동 클램프
- 종료 코드: `0` PASS, `2` WARN, `1` FAIL

## LongCTX 콜드/누적 프리필·디코드
- 콜드 프리필: 요청마다 고유 prefix salt를 넣어 Prefix 캐시를 우회하고 `2K/8K/16K` 등 구간별 `prompt_tokens`, `ttft_ms`, `prefill_tps`, `decode_tps`, `cached_tokens`, `completion_tokens`, `vram_used_mib` 계측
- 누적 곡선: 동일한 결정적 다도메인 문서(한국어·영어·Python·Rust, 고유 섹션 번호/식별자)를 앞부분부터 공유해 K 단위로 확장하며 신규 토큰 프리필 속도, 캐시 적중률(`cached_tokens / prompt_tokens`), 디코드 속도, `/health` VRAM을 기록
- 결과는 `details['longctx']`와 `longctx_sweep` 검사로 저장되고 마크다운 성적표에 두 표가 자동 렌더링됨

```bash
# 통합 평가에서 LongCTX만 마일스톤/전체 곡선으로 조절
python scripts/eval/dolsoe_eval.py --base-url http://127.0.0.1:8096 --model muse-glimmer-1.5 \
  --axes speedbench --longctx-mode full --longctx-max-k 128 --longctx-step-k 2 \
  --output report.json --md report.md

# SpeedBench 단독 실행 (콜드/누적 곡선만 측정, JSON/MD 출력)
python scripts/eval/axis_speedbench.py --base-url http://127.0.0.1:8096 --model muse-glimmer-1.5 \
  --only-longctx --longctx-mode milestones \
  --longctx-cold-k 2,8,16 --longctx-milestones 2,8,10,16,32,64,96,128 \
  --output longctx.json --md longctx.md
```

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
