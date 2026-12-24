# 변경 이력 (Changelog)

이 프로젝트는 [Semantic Versioning](https://semver.org/lang/ko/)을 따르며, 이 문서는 [Keep a Changelog](https://keepachangelog.com/ko/1.1.0/) 형식을 참고합니다.

## 버전 규칙

- **메이저 (`X.0.0`)**: 아키텍처·양자화 포맷·API 호환성 세대 전환 (호환되지 않는 변경 포함)
- **마이너 (`X.Y.0`)**: 하위 호환 신규 기능·성능 트랙 추가
- **패치 (`X.Y.Z`)**: 버그픽스·문제해결

## [2.1.5] - 2026-12-24 (패치 업데이트 — 버그픽스·문제해결)

### 수정 (Fixed)
- **24GB+ 자동 `DS_KV_RESIDENT` (`512K`/`256K`) — 장문 기본 구성 모순 해소** (`crates/ds-cuda/src/gpu_profile.rs`)
  - 원인: `gpu_profile.rs`가 `12G`=`16384`, `16G`=`65536`은 자동 주입하면서 `24G+`는 아무것도 주입하지 않아 `config.rs` 기본값 `32,768`(32K)으로 떨어졌습니다. `DS_FA2_SPARSE_TOPK=0`(전부 읽기) 장문은 32K 초과 구간이 Far KV PCIe 전량 읽기로 급락해 90K가 180초 타임아웃(`504`)이 됐습니다.
  - 수정: `resolve_with_free(vram_mib, free_vram_mib, sm_count, get)`를 추가하고 `apply_from_env()`가 CUDA 디바이스 0의 `cuMemGetInfo_v2`로 가용 VRAM을 실측합니다. `24G` 등급에서 `DS_VRAM_BUDGET_MIB`와 `DS_KV_RESIDENT`를 모두 미지정하면 가용 VRAM `>= 23,000 MiB` → `524288`(512K), 미만(Windows WDDM·모니터 연결) → `262144`(256K)를 자동 주입합니다. `DS_MAX_CONTEXT` 지정 시 `near_def.min(max_ctx.max(1))`로 상한을 클램프하고 사용자 환경변수는 항상 최우선입니다.
  - 단위 테스트 4종 추가: 24G 고속(24,000 MiB) `524288`, 24G 저여유(21,500 MiB) `262144`, `DS_MAX_CONTEXT=131072` 클램프 `131072`, 사용자 `DS_KV_RESIDENT=65536` 유지. 기존 12G/16G 테스트 전원 통과.
  - **실측 (RTX 3090 290W, GPU0, `DS_KV_RESIDENT` 미지정, `DS_FA2_SPARSE_TOPK=0` + `DS_MAX_PROMPT_TOKENS=131072`, `scripts/needle_9q.py` 90K 3문항 20/50/80%)**:
    - 기동 로그: `[gpu-profile] vram=24124 MiB, sm=82, tier=24G, budget=none, host_embed=false, ddtree=true, m_cap=4096, near=524288, low_sm=false`
    - `/health`: `"version":"2.1.5"`, `"ready":true`, `"cublas":true`, `"draft_svd":true`, `vram_used_bytes=23631888384` (`~22,537 MiB`)
    - Before(`v2.1.4`, `near=32768`) → After(`v2.1.5`, `near=524288`, `DS_BLOCK_KV=0`): `0/3`(3문항 전부 180s `504` 타임아웃) → **`3/3` 정답** (wall `37.4s` / `38.0s` / `39.4s`; prefill `2,423.7` / `2,386.2` / `1,256.3 tok/s`; `engine_round_ms` `30.2` / `28.7` / `29.1 ms`).
- **A. `T>0`에서 도구 호출 에이전트가 "확인하겠습니다"만 말하고 멈춤** (`crates/ds-models/src/engine.rs`, `crates/ds-core/src/chat_template.rs`)
  - 1차 증거: 원시 토큰/원문(`DS_DEBUG_RAW_TOKENS=1`)과 호스트 전체 어휘 확률(`DS_DEBUG_STRUCT_PROBS=1`)에서, `to=commentary` 안내문이나 `to=self` 사고 **직후 `<|eot|>`(200008)** 가 뽑혀 턴이 끝남(예: 안내문 직후 `p_eot=0.82`, 사고 직후 `0.96`). 공식 템플릿은 이 두 수신자의 메시지를 항상 `<|eom|>`으로 닫고 다음 메시지를 잇는다(`end_turn=false`). `T=0`은 argmax가 `<|eom|>`을 고르는 경우가 많아 가려지고, `T>0`은 이 꼬리가 뽑힌다.
  - 샘플러 자체는 정상: 같은 시나리오에서 호스트 전체 어휘 기준 샘플러와 GPU Top-K/Top-P 샘플러의 조기 중단이 12회 중 5회/5회로 구분되지 않음(`top_k=0` → 상위 64 절단 차이도 영향 없음). AR/선형 체인/DDTree 모두 동일하게 발생.
  - 수정: 형식 가드. `to=self`/`to=commentary` 직후 `<|eot|>`는 확정하지 않고 `<|eom|>`으로 바꿔 **같은 요청 안에서 이어 생성**(Prefix 캐시 LCP로 KV 재사용, 요청당 최대 8회, `DS_EOM_GUARD=0`으로 끔). 도구 호출·`to=user` 최종 답변의 `<|eot|>`는 그대로 종료.
  - 별도 발견·수정: 도구 스키마 JSON 키가 `serde_json` 기본 동작으로 **알파벳순**으로 렌더링되어 공식 템플릿(`tojson`, 요청 순서 유지)과 프롬프트가 달랐음(`"type"`이 `required` 뒤로 밀림). 새 크레이트 없이 키 순서 보존 파서(`ordered_json`)로 도구 스키마·이전 턴 도구 호출 인자를 요청 원문 순서대로 렌더링해 공식 jinja 렌더와 4개 케이스 바이트 일치.
- **B. `DS_FA2_SPARSE_TOPK=0` 장문(70K~90K) 질의 실패** — 코드 결함이 아닌 구성/성능 한계로 규명, **기동 경고 추가**
  - 정확도는 Near(`DS_KV_RESIDENT`≥프롬프트)에서 9/9(Dense/Sparse 160 모두). 기본값 `DS_KV_RESIDENT=32768`이면 32K 초과 프리필이 Far KV를 PCIe로 전량 읽어 처리량이 급락(20K `3,004` → 64K `891 tok/s`)하고 90K는 기본 `DS_REQUEST_TIMEOUT_SECS=180`을 넘겨 `504`가 된다(70K/80K 6개 성공 + 90K 3개 실패 = "9개 중 6개").
  - 별도 관찰: `DS_BLOCK_KV=1`(기본) 연속 질의에서 70K 1문항이 토큰 1개 누락(`DPCF-66131`→`DPC-66131`). 같은 문항이 `DS_BLOCK_KV=0`에서는 정답. 블록 KV 조립은 문맥이 달라진 블록을 재사용하는 근사 설계라 기본값 변경은 보류(팀장 결정 필요).
  - 수정: `DS_FA2_SPARSE_TOPK=0`이고 `DS_MAX_PROMPT_TOKENS > DS_KV_RESIDENT`이면 `[far-prefill] 경고:`로 원인과 대처(`DS_KV_RESIDENT` 상향·타임아웃 상향·`DS_FA2_SPARSE_TOPK=64`)를 출력. `v2.1.5`의 24GB+ 자동 `524288`/`262144` 주입으로 24GB 카드는 별도 설정 없이 90K+ 구간을 Near로 처리합니다.
- **C. `lmhead_svd512.bin` 누락이 조용히 폴백** (`crates/ds-cuda/src/fitq_weights.rs`, `crates/ds-server/src/main.rs`)
  - `DS_SPEC_DECODE=1`인데 SVD 헤드 파일이 없으면 기동 로그에 `[fitq-svd] 경고:`(속도 영향 `~125 → ~70 tok/s`·내려받기 안내)를 출력, 읽기 실패/형식 불일치도 경고. `/health`에 `"draft_svd": true|false` 추가, README 체크리스트 4번 추가.

### 문서 (Docs)
- **README 최적 기동 가이드 개편**: 기존 「시스템 사양별 권장 기동 가이드」를 **「운영 OS · 상태 × GPU VRAM (`24GB` / `16GB` / `12GB`) 최적 기동 가이드」**로 정비해 Linux 헤드리스/Docker, Linux 데스크톱·모니터 연결, Windows 11 WDDM별 `DS_MAX_CONTEXT`·`DS_KV_RESIDENT`·`DS_VRAM_BUDGET_MIB`·`DS_RAM_KV_CACHE_MIB` 복사-붙여넣기 값을 제시했습니다. 자동 감지 기본값 요약표(`24G`: 가용 VRAM `>= 23000 MiB` → `524288`, 미만 → `262144`)과 정확도 우선 옵션(`DS_FA2_SPARSE_TOPK=0`+`DS_KV_RESIDENT`, `DS_BLOCK_KV=0`, `DS_EOM_GUARD`) 안내를 추가했습니다.

### 추가 (Added)
- 진단 환경변수 `DS_DEBUG_RAW_TOKENS=1`(요청별 확정 토큰 ID·원문), `DS_DEBUG_STRUCT_PROBS=1`(호스트 샘플링 경로의 `<|eom|>/<|eot|>/<|start|>` 확률).
- 측정 스크립트 `scripts/agentic_sampling_bench.py`(도구 호출 12시나리오 샘플링 대조), `scripts/needle_9q.py`(70K/80K/90K × 20/50/80% 바늘 9문항).

## [2.1.4] - 2026-12-24 (패치 업데이트 — 버그픽스·문제해결)

### 수정 (Fixed)
- **이슈 [#3](https://github.com/Felix-lee86/DS_SM86/issues/3): `tokenizer.json` 경로 사전 토큰화 정규식 누락 수정** (`crates/ds-core/src/tokenizer.rs`)
  - 원인: `Tokenizer::from_json_str`이 `pre_tokenizer`의 `Split` 정규식을 읽지 않고 `muse_pattern: None`으로 하드코딩해, GPT-2 방식 `pretokenize`가 사용되고 `muse_pattern` 전용 '완전 일치 토큰 우선(`ignore_merges`)' 처리도 빠졌습니다.
  - 수정: `extract_split_regex(pre_tokenizer)` 헬퍼로 `Sequence`의 `pretokenizers` 배열에서 첫 `Split`의 `pattern.Regex`(또는 단일 `Split`)를 추출하고, 마지막 공백 전방 탐색 `\s+(?!\S)|\s+`는 분리형 팩 경로와 동일하게 `muse_pretokenize`가 처리하도록 컴파일해 `muse_pattern`에 설정합니다. 정규식이 없는 일반 `tokenizer.json`은 기존 폴백을 유지합니다.
  - 부수 효과: `muse_pattern`이 켜지면서 `vocab` 완전 일치 토큰 우선(`ignore_merges`)도 함께 복원됩니다.
- **단위 테스트 추가**: `Sequence([Split(Regex), ByteLevel])` 로드·들여쓰기/연속 줄바꿈/기호/`snake_case` 사전 토큰화, 단일 `Split`, 정규식 없는 폴백 검증.

### 실측 — Before(`v2.1.3` `ef32e20`) vs After(`v2.1.4`) vs 공식 HF `tokenizers` 0.22.2
서버 CPU 전용(`CUDA_VISIBLE_DEVICES=""`), `Muse-Glimmer-1.5-30B-FITQ-t4/tokenizer.json`, `add_special_tokens=False`.

| 케이스 | 공식 HF | Before v2.1.3 | After v2.1.4 | After ID 100% 일치 |
|---|---:|---:|---:|---|
| 들여쓴 파이썬 코드 | 200 | 230 | **200** | **100% (200/200)** |
| 연속 줄바꿈 | 120 | 160 | **120** | **100% (120/120)** |
| 기호가 많은 코드 | 180 | 210 | **180** | **100% (180/180)** |
| `snake_case` 이름 | 71 | 121 | **71** | **100% (71/71)** |
| 한국어+영어+탭 혼합 다중 턴 채팅 | 630 | 690 | **630** | **100% (630/630)** |
| 실제 대형 소스 `tokenizer.rs` 전체 | 17,349 | 21,423 | **17,349** | **100% (17,349/17,349)** |

## [2.1.3] - 2026-12-24 (패치 업데이트 — 버그픽스·문제해결)

### 수정 (Fixed)
- **Docker 환경 `libcublas.so.12` 미로드 프리필 4.2배 저하 근본 해결**: `crates/ds-cuda/src/cublas_bf16.rs`가 상대 이름 `"libcublas.so.12"`만 `dlopen`하던 문제를 수정해 표준 CUDA 경로(`/usr/local/cuda/lib64`, `/usr/local/cuda/targets/x86_64-linux/lib`, `/usr/lib/x86_64-linux-gnu`, CUDA 12/13 경로)를 순서대로 자동 탐색합니다. `DS_CUBLAS_PATH` 최우선, `CUDA_HOME`/`CUDA_PATH` 환경변수 기반 경로(Windows `%CUDA_PATH%\bin\cublas64_12.dll`)도 함께 탐색합니다.
- **cuBLAS 로드 가시성·진단 강화**: 로드 성공 시 최초 1회 `[cublas] 활성: <경로>`를 출력하고, 모든 후보 실패 시 `[cublas] 경고: libcublas.so.12 로드 실패 → 프리필 저속 폴백`(마지막 오류 + `DS_CUBLAS_PATH` 설정 가이드)을 출력합니다. `/health` JSON에 `"cublas": true/false` 필드를 추가했습니다.
- **성능 회복**: `LD_LIBRARY_PATH` 미설정 Docker에서 cuBLAS INT8 프리필이 조용히 꺼져 `736 tok/s`로 저하되던 문제가 해소되어 `3,000+ tok/s` 고속 프리필을 회복합니다.

## [2.1.2] - 2026-12-24 (패치 업데이트 — 버그픽스·문제해결)

### 수정 (Fixed)
- **`DS_DEFAULT_MAX_TOKENS` 기본값 `4096 → 8192` 상향**: 내장 UI `Max Tokens` 기본값도 `2048 → 8192`로 상향해 `high` 추론 중 `finish_reason: "length"` 절단을 해소했습니다. 동일 LRU 코딩 질문에서 `2048`일 때 `finish_reason=length, content 0자`로 추론만 하다 끝나던 문제가 `8192`에서 `finish_reason=stop, 3,252 tok, 추론 7,098자 + 본문 4,351자`로 정상 완결됩니다.
- **내장 UI(`ui/index.html`) 인터랙션 복구·안내 추가**: `⚙ 설정` 드로어 토글(`#settings-toggle`), 기본값 초기화(`#reset-settings`), 추천 칩(`#chips`), 스크롤 점프(`#jump`) 리스너와 관련 CSS를 복구하고, 추론 강도에 `XHigh` 버튼을 추가했습니다. 스트리밍 완료 시 `finish_reason: "length"`이면 경고 배지(`길이 제한 도달 (max_tokens)`)를 표시하고, 본문 없이 추론만 있는 경우 `Max Tokens` 상향·추론 강도 완화 안내를 표시합니다.

## [2.1.1] - 2026-12-24 (패치 업데이트 — 버그픽스·문제해결)

### 수정 (Fixed)
- **`DS_FA2_SPARSE_TOPK=64` 장문 스파스 프리필 바늘 누락 4대 결함 수정** (`fa2_sparse_screen_blocks_kernel` 재작성):
  1. `DS_FA2_RAD_ALPHA`(기본 `0.25`, `0.0~2.0`)로 `q·mean`과 `|q|·radius`를 분리 누산(`(cm + rad_alpha·cr)·(qsc·ks)`).
  2. `sScores`/`sHist` 제거 + 워프(헤드)별 Top-16 단일 패스 혼합 합집합(전역 점수순 절반 + 헤드별 라운드로빈 절반 + 1위 인접 `±1`, 총 `k_cap` 유지).
  3. 범위 밖 패딩 행 `-inf` 가드(0 패딩이 음수 점수를 덮어쓰던 문제 수정).
  4. 마지막 64행 그룹은 마지막 질문 토큰에 정렬해 샘플링(4칸 간격 샘플링의 꼬리 토큰 누락 수정).

### 성능·정확도 실측 (RTX 3090 290W, `DFlash2-FITQ-t2`, `T=0`)
- **고난도 3바늘 분산 36문항(`sp3`, 15%/50%/85%, 55K·100K)**: Sparse64 **`13/36 (36.1%) → 25/36 (69.4%)`** (Dense 기준선 `27/36`의 92.6%).
- **`s2-100k-sp3`**: **`0/3 → 3/3`** (`3,101 tok/s`, `34.7s` vs Dense `46.9s`).
- **스위트 1**: **5/5 유지** (Dense 대비 `+15~36%` 고속 프리필 유지, `Before-Sparse64` 대비 ±1%).
- **단문 `DS_SPEC_DECODE=0/1`**: 8/8 일치.
- **자원**: SMEM `45,592 → 30,728 B` (`-15 KiB`), `spill 0 B` (cubin 9개 / 132함수).
- 상세: [`docs/FA2_SPARSE_SCREEN_FIX_2026-12-24.md`](docs/FA2_SPARSE_SCREEN_FIX_2026-12-24.md).

## [2.1.0] - 2026-12-24 (마이너 업데이트 — 기능 추가·성능 개선·버그 수정)

### 추가 (Added)
- **OpenAI API 7종 호환성 완성**: 기본 `max_new_tokens=4096`(`DS_DEFAULT_MAX_TOKENS`), `-1`/`0` 수용, CORS + `OPTIONS 204`, 표준 SSE(`event:` 제거 + `stream_options.include_usage`), `stop` 문자열·배열(본문 채널 전용), `developer`/`tool` role, `finish_reason`(`stop`/`length`/`tool_calls`), `DS_DEFAULT_REASONING_EFFORT=high` + `xhigh` + `/health` 노출.
- **공식 Muse-Glimmer 도구 호출**: `tools` / `tool_calls` / `tool_choice` / `response_format` / `<atem:function_calls>` 파싱 및 스트리밍 `delta.tool_calls` 방출(2턴 E2E 비스트리밍·스트리밍 실기 검증 완료).
- **Near-VRAM `O(1)` Direct Exact-Bound Sparse 디코드**: `DS_NEAR_SPARSE=1`, `DS_DECODE_SPARSE_TOPK=160`, `DS_FA2_SPARSE_TOPK=0`과 독립 동작, `kv_gather` 복사 제거, `verify_sparse_graph` / `tree_verify_sparse_graph` / `decode_sparse_graph` CUDA Graph 슬롯, 1K~12K 단문은 기존 Dense 그래프 유지로 0 회귀·비트 동일.

### 성능 실측 (Benchmarks, RTX 3090 290W, `DFlash2-FITQ-t2`)
- **55K**: `32.80 → 29.33~29.70 ms/rnd` (`-3.1~3.5 ms`)
- **100K**: `37.78 → 29.68 ms/rnd` (`-8.10 ms`, `P1 69.1 → 89.8 tok/s` `+30.0%`, `P3 40.4 → 50.7 tok/s` `+25.5%`)
- **57,176토큰 3종 바늘(45% 위치, Dense 프리필 기준)**: Dense `31.966 ms` vs Near-Sparse `29.713 ms` (3/3 정확 일치 + `tree_verify_sparse_graph` 캡처·재생)
- **1K 단문 6종(P1/P2/P3 + Spark 3종)**: 6/6 비트 동일, `round_ms` 회귀 0
- **기본 드래프터 `DFlash2-FITQ-t2` 유지 확정**: `t4` 대비 전 구간 `draft -0.70~0.85 ms`, Spark 3종 전승, VRAM `-610 MiB`, `lmhead_svd512.bin` 자동탐색 PASS

### 수정 (Fixed)
- 24GB 모드 비전 대형 이미지(`~690토큰` 초과) 스크래치 오류 수정(`mlp_c`에 프로젝터 FP32 출력 포함 + 기동 시 활성화 스크래치 수용 상한 자동 클램프; `1920×1080` PNG 858토큰 HTTP 200 실기 PASS).

### 알려진 이슈 (Known Issues)
- `DS_FA2_SPARSE_TOPK=64` 장문 스파스 프리필의 중간 바늘 누락 문제는 패치 `v2.1.1`에서 해결됨.

## [2.0.0] - 2026-12-23 (메이저 업데이트)

### 추가 (Added)
- **FITQ-t4/t3 아키텍처**: 4-bit Hadamard 회전 가중치(`.fitq`) 전용 `sm_86` 커널 엔진(9개 cubin / 132함수 전원 `spill 0 B`).
- **Zero-VRAM 비전**: 3.84 GB 50층 ViT를 Host RAM에 상주시키고 추론 시에만 기존 프리필 스크래치를 재활용(상주 VRAM `+0~8 MiB`), OpenAI `image_url` 지원.
- **12GB 저-VRAM 지원**: RTX 3060 12GB에서 `FITQ-t3` 기동, `193.5 tok/s` 달성, GPU VRAM 자동 감지·예산 프로파일 적용.
- **1M 컨텍스트**: `512K` Near VRAM + `512K` Zero-Copy Pinned RAM으로 RTX 3090 24GB 단 1장에서 1M(1,048,576) 컨텍스트 구동.
- Release `v2.0.0`에 `lmhead_svd512.bin` 자산 호스팅 및 원클릭 모델 다운로더 제공.

### 검증
- `AR M=1` 대비 **`8/8 LOSSLESS`**, `U+FFFD = 0`, 비전 `3/3 PASS`.
