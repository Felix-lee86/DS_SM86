# Phase 2C-2A — Qwen4 6대 축·SpeedBench 실기 평가 + Muse-Glimmer 전체 회귀 0 검증 (2026-12-25)

브랜치 `feat/qwen4-phase2`: 시작 `c0f3162` → 수정·병합 `f414219` (+ 본 리포트 커밋).
격리: `C:\Users\ktit6\projects\DS_SM86` (`main`) 무수정, `/projects/DS_SM86` (`main`) 무수정, GPU1 무접촉.
실행: 서버 `/tmp/ds86-qwen4-2c2a` (detached `origin/feat/qwen4-phase2`), 평가 스위트 `/tmp/ds86-eval-suite` (추출 실행, 레포 미번들).
GPU0는 `flock /tmp/gpu3090.lock` + `CUDA_VISIBLE_DEVICES=0`, 전력캡 290 W, 포트 `:18096`만 사용.

## 0. 빌드·게이트
| 항목 | 결과 |
|---|---|
| 신규/수정 커밋 | `f414219` (`origin/main` v2.1.5 병합 + Muse 회귀 복구 + Qwen4 `/health draft_svd`) |
| `scripts/build_sm86_cubins.sh` | PASS — cubin 14, 함수 357, spill bytes 0 |
| 서버 빌드 (`DS_CUBIN_DIR=... cargo build --release --offline -p ds-server`) | PASS, 경고 0 |
| 로컬 `cargo test --workspace --offline --quiet` | PASS, 경고 0 |
| 금지 파일 diff (`origin/main` 대비) | 기존 `.cu` 9개·`cublas_bf16.rs`·`Cargo.toml`·`Cargo.lock` 모두 **0줄** |

## 1. 적발 결함과 수정 (Before / After)
### 1.1 Muse 회귀 원인 — 브랜치가 v2.1.3(`ef32e20`)에서 분기되어 `main` v2.1.4/v2.1.5 커밋 누락
- 누락 커밋: `5250de7`(v2.1.4 `tokenizer.json` Split 정규식 사전 토큰화), `63432c0`(T>0 도구호출 EOM 가드·도구 스키마 키 순서 ordered_json·`/health draft_svd`), `956077f`(v2.1.5 24G+ gpu-profile 자동 `DS_KV_RESIDENT`), `df4ce5e`(v2.1.5 문서·버전).
- 조치: `origin/main`을 `feat/qwen4-phase2`에 병합. 충돌 해소:
  - `tokenizer.rs`: Muse Split 정규식(`muse_pattern`) + Qwen4 전용 패턴(`qwen4_pattern`) 공존. Qwen4 검출 시 `muse_pattern=None` 강제(중복 우선 적용 방지).
  - `engine.rs`: Qwen4 GPU 완료 경로를 최우선 유지 + Muse `run_completion` EOM 재시도 루프/`run_completion_pass` 병합.
  - `lib.rs`: `ordered_json`·`qwen4_chat` 모듈 및 export 모두 유지.
- 조치: Qwen4 `/health draft_svd`가 `false`로 남지 않도록 `draft_svd_loaded()`에 Qwen4 DFlash2 드래프터 활성(`spec_decode`) 반영.

| 모델 | Before (`c0f3162`) | After (`f414219`) |
|---|---|---|
| Qwen4 health | WARN — `draft_svd` 필드 없음, `version=2.1.3` | PASS — `draft_svd=true`, `version=2.1.5` |
| Muse health | WARN — `draft_svd` 없음, `version=2.1.3` | PASS — `draft_svd=true`, `version=2.1.5` |
| Muse integrity | FAIL — T=0 2회 응답 불일치 | PASS — T=0 일치·상태 격리 정상 |
| Muse tokenizer | FAIL — 5종 전부 어긋남(+5,+2,+11,+3,+2) | PASS — 5종 전부 delta 0 (offset 155) |
| Muse tools | FAIL — T0.7 `search_cache_limit` 조기종료 1건 | PASS — 4/4 통과, 결함 0 |
| Muse quality | FAIL — 한자 4, 반복 1, length 4, JSON 3/5 | PASS — 한자 0, 반복 0, length 0, JSON 5/5 |
| Muse niah | PASS (15K/55K) | PASS (15K/55K) |

### 1.2 잔여 관찰 (엔진 결함 아님, 평가 리포트에 기록)
- Qwen4 quality FAIL의 3사유는 코드 결함이 아닌 모델 문체·평가 스위트 엄격 기준:
  1. `hanja_free`: ko5 응답 `훈민정음(訓民正音)`의 공식 한자 병기 4자(0.08%).
  2. `finish_reason_not_length`: ko10이 512토큰 상한에서 장문 마크다운 생성 중 종료.
  3. `ngram_no_infinite_repeat`: ko10 마크다운 표 구분선 `--------`을 8-gram 반복으로 오탐(실제 루프 아님).
- Qwen4의 나머지 5개 축 및 SpeedBench는 모두 PASS. Muse는 6대 축 + SpeedBench 전부 PASS.
- 평가 스위트 개선 제안: 마크다운 표 구분선(`\|[-:]+\|`) 같은 서식 반복을 8-gram 루프에서 제외.

## 2. 파트 A — Qwen4 (`Qwen4-35B-A3B-Unbound-v1.2-FITQ-3.20bpw` + `DFlash2-FITQ-8.00bpw`, `:18096`)
모델 설정: ctx **262,144**, Spec **ON**, 적응형 Spec **ON**, KO-Gate alpha **1.0** (qsa_budget 2,048).
`/health`: `ready=true, cublas=true, draft_svd=true, version=2.1.5, backend=cuda_sm86, model_kind=Qwen4, spec_decode=true, adaptive_spec=true, ko_gate_alpha=1.0, qsa_budget=2048`.

### 2.1 6대 축 (After)
| 축 | 판정 | 실측 요약 |
|---|---|---|
| health | PASS | Cold TTFT 230.5 ms, decode 73.9 tok/s, vram_used_bytes 23,962,517,504 B (22.32 GiB) |
| integrity | PASS | T=0 결정론 일치, 상태 누수 없음 |
| tokenizer | PASS | 5종 HF 1토큰 비교 100% 일치 (offset 23) |
| tools | PASS | OPTIONS 204·CORS·SSE·stop·developer/tool role, 도구 4/4 통과·결함 0 |
| quality | FAIL | 한자 4(0.08%)·가나 0·깨짐 0·영단어 1.94%·반복 1(오탐)·length 1·JSON 5/5 |
| niah | PASS | 32K 3/3(2,942 ms) · 128K 3/3(11,511 ms) · 256K 3/3(24,422 ms) Exact Match |

- NIAH 바늘: `DPCF-66131, ORION-10001, LYRA-50002` 3종 전 길이 일치.
- `AR == Spec` 무손실: `axis_integrity.py --dump-tokens` 3개 프롬프트 비교 3/3 **100% 일치**.
- 피크 VRAM: 샘플링 최대 **22,951 MiB** (≤23,000 MiB), `/health` 22,852.6 MiB.

### 2.2 SpeedBench 1.0.0 — Standard 8개 분야 개별 실측 (Thinking ON)
| 분야 | Decode tok/s | Prefill tok/s | TTFT ms | 성공/요청 |
|---|---:|---:|---:|---:|
| prose | 107.91 | 7,411.05 | 362.0 | 3/3 |
| code | 155.65 | 7,259.03 | 365.0 | 3/3 |
| json | 136.83 | 8,671.45 | 365.9 | 3/3 |
| random | 88.62 | 7,259.21 | 361.1 | 3/3 |
| literature | 114.23 | 7,257.34 | 361.0 | 3/3 |
| pattern | 153.08 | 7,255.75 | 362.4 | 3/3 |
| math | 100.52 | 7,656.56 | 368.5 | 3/3 |
| reasoning | 165.36 | 8,658.43 | 362.2 | 3/3 |

- 최저 `random` 88.62 · 중앙 `json` 136.83 · 최고 `reasoning` 165.36 tok/s (**평균 단독 표기 금지**).
- Thinking OFF 분야별 Decode tok/s: prose 121.64 · code 509.08 · json 251.19 · random 103.64 · literature 94.19 · pattern 851.11 · math 201.35 · reasoning 192.84.
- Hard(130,816 tok 입력): Decode **79.14 tok/s**, Prefill **5,264.17 tok/s**, TTFT **26,690.0 ms**, 성공 3/3.
- 고정 12문항: **12/12 통과** (MMLU-Redux 3/3, ARC 3/3, GSM8K 6/6, invalid 0, unavailable 0).
- 판정: **speedbench PASS**.
- 참고: SpeedBench는 `temperature` 미지정(서버 기본값)으로 Qwen4 호스트 AR 경로가 주로 사용됨. Thinking OFF의 code/pattern은 Spec 가속으로 509~851 tok/s.

## 3. 파트 B — Muse-Glimmer (`Muse-Glimmer-1.5-30B-FITQ-t4` + `DFlash2-FITQ-t2`, 동일 `:18096` 바이너리)
모델 설정: 1M ctx, `DS_KV_RESIDENT=524288`, Spec ON, `DS_DRAFT_SVD_HEAD=1`, `DS_BLOCK_KV=1`, vision 활성.
`/health`: `ready=true, cublas=true, draft_svd=true, version=2.1.5, backend=cuda_sm86, model_kind=Muse, ctx=1048576`.

### 3.1 6대 축 (After)
| 축 | 판정 | 실측 요약 |
|---|---|---|
| health | PASS | Cold TTFT 138.7 ms, decode 216.2 tok/s, draft_svd=true |
| integrity | PASS | T=0 결정론 일치, 상태 격리 정상 (`사과와 배는 모두 과일이다.`) |
| tokenizer | PASS | 5종 delta 0 (서버/HF: 188/33, 166/11, 176/21, 177/22, 172/17; offset 155) |
| tools | PASS | OPTIONS 204·CORS·SSE·stop·developer/tool role, 도구 4/4 통과·결함 0 |
| quality | PASS | 한자 0·가나 0·깨짐 0·영단어 2.85%·반복 0·length 0·JSON 5/5 |
| niah | PASS | 15K 3/3(2,473 ms) · 55K 3/3(8,804 ms) Exact Match |

- `AR == Spec` 무손실: Spec(`DS_SPEC_DECODE=1`) vs AR(`DS_SPEC_DECODE=0`) 덤프 3개 프롬프트 **100% 일치** (content·reasoning·finish_reason·completion_tokens·token_ids).
- 피크 VRAM: `/health` 23,977,197,568 B = **22,866.3 MiB**, 샘플링 최대 **22,875 MiB** (≤23,000 MiB).

### 3.2 SpeedBench 1.0.0 — Standard 8개 분야 개별 실측 (Thinking ON)
| 분야 | Decode tok/s | Prefill tok/s | TTFT ms | 성공/요청 |
|---|---:|---:|---:|---:|
| prose | 550.50 | 2,660.79 | 760.3 | 3/3 |
| code | 566.85 | 2,673.11 | 757.5 | 3/3 |
| json | 525.44 | 2,676.90 | 757.1 | 3/3 |
| random | 536.61 | 2,661.52 | 761.1 | 3/3 |
| literature | 506.61 | 2,670.11 | 758.6 | 3/3 |
| pattern | 554.32 | 2,668.84 | 759.0 | 3/3 |
| math | 462.27 | 2,671.95 | 758.4 | 3/3 |
| reasoning | 512.27 | 2,672.88 | 757.6 | 3/3 |

- 최저 `math` 462.27 · 중앙 `random` 536.61 · 최고 `code` 566.85 tok/s (**평균 단독 표기 금지**).
- Thinking OFF 분야별 Decode tok/s: prose 148.46 · code 497.12 · json 249.93 · random 295.75 · literature 86.97 · pattern 4,347.76 · math 233.76 · reasoning 266.33.
- Hard(130,816 tok 입력): Decode **122.15 tok/s**, Prefill **38,331.77 tok/s**, TTFT **6,440.4 ms**, 성공 3/3.
- 고정 12문항: **12/12 통과** (MMLU-Redux 3/3, ARC 3/3, GSM8K 6/6).
- 판정: **speedbench PASS**.

## 4. v2.1.5 (`main`) 대비 Muse 회귀 0
| 항목 | v2.1.5 (`main`) 기준 | `feat/qwen4-phase2` After (`f414219`) | 회귀 |
|---|---|---|---|
| 버전·소스 | `2.1.5` (`df4ce5e`) | `2.1.5` (`origin/main` 병합 완료, Muse 경로 동일) | 0 |
| health | `draft_svd`, `version=2.1.5` | 동일 (Qwen4만 `draft_svd` 필드 확장) | 0 |
| integrity/tokenizer/tools/quality/niah | PASS 기준 | 6/6 PASS | 0 |
| SpeedBench 8분야·Hard·고정12 | PASS 기준 | speedbench PASS (8분야 개별 값 위 표) | 0 |
| `AR == Spec` 무손실 | 8/8 기준 | 3/3 100% 일치 (평가 덤프 세트) | 0 |
| 금지 파일 diff | — | 기존 `.cu` 9개·`cublas_bf16.rs`·`Cargo.toml`·`Cargo.lock` 0줄 | 0 |

## 5. 정리·격리 확인 (최종 점검 완료)
- `:18096` 서버 프로세스 0, 포트 18096 FREE, `/tmp/ds86-qwen4-2c2a` worktree 해제·삭제, `/tmp/ds86-eval-suite`·평가/빌드 임시파일 삭제.
- GPU0: **336 MiB**, `wgp.py`(324 MiB)만 유지, 우리 프로세스 **0**, 전력캡 **290 W**, `gpu3090.lock` 해제.
- GPU1: **10,344 MiB / 170 W** 시작 상태와 동일(무접촉).
- 서버 `/projects/DS_SM86` `main` `df4ce5e` 작업트리 무수정(`?? scripts/__pycache__/` 기존 항목만), 로컬 `DS_SM86` 무수정.
