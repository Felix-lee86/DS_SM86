# 변경 이력 (Changelog)

이 프로젝트는 [Semantic Versioning](https://semver.org/lang/ko/)을 따르며, 이 문서는 [Keep a Changelog](https://keepachangelog.com/ko/1.1.0/) 형식을 참고합니다.

## 버전 규칙

- **메이저 (`X.0.0`)**: 아키텍처·양자화 포맷·API 호환성 세대 전환 (호환되지 않는 변경 포함)
- **마이너 (`X.Y.0`)**: 하위 호환 신규 기능·성능 트랙 추가
- **패치 (`X.Y.Z`)**: 버그픽스·문제해결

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
