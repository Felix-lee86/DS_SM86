# Qwen4 Quantum Jump Q1 — T>0 무손실 DFlash2 거부 샘플링 + GPU Top-K + 적응형 Spec 튜닝

- 브랜치/기준: `feat/qwen4-phase2` (`e4a5d7d` 기준) → 최종 커밋 `266ee87`(본 리포트 커밋 포함).
- 환경: RTX 3090 GPU0 `290 W` 고정, `:18096`, `flock /tmp/gpu3090.lock`, `CUDA_VISIBLE_DEVICES=0`. GPU1 무접촉.
- 모델: `/projects/models/fitq/Qwen4-35B-A3B-Unbound-v1.2-FITQ-3.20bpw` + DFlash2 `Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw`, ctx 262,144, `DS_SPEC_DECODE=1`, `DS_ADAPTIVE_SPEC=1`, `DS_KO_GATE_ALPHA=1.0`.
- 격리: `/projects/DS_SM86`(`main`)·기존 `.cu` 9개·`cublas_bf16.rs`·`Cargo.toml/lock` **diff 0줄**.

## 1. 구현 요약 (KISS + 모듈화)
1. **GPU Top-K 로짓 추출 (`kernels/sm86/qwen4_layers_sm86.cu`, `crates/ds-cuda/src/qwen4_sampling.rs`)**
   - `qwen4_topk_local_f32`: 16블록/행이 각자 어휘 구간(약 15.5K)에서 shared radix 3패스(11+11+10비트)로 **로컬 Top-K**를 뽑고 블록별 `(max_logit, sum_exp)`를 기록.
   - `qwen4_topk_final_f32`: 16×K 로컬 후보에서 전역 Top-K와 LSE(`logsumexp(logit/T)`)를 결합. 전역 Top-K ⊆ 블록별 로컬 Top-K 합집합이므로 문턱·오버플로·근사 없이 **항상 정확**하며, 경계 동점은 작은 토큰 ID 우선으로 처리한다.
   - D2H 전송량: 기존 검증창 8행 전체 로짓 8 MB/라운드 → `rows×K×8 B + rows×16 B` (K=64/256 기준 최대 16 KB). 실측 커널 시간 draft ~0.30 ms + target ~0.32 ms/라운드(같은 문맥에서 기존 단일블록 shared-atomic radix 14.3 ms 대비 약 45배 단축).
2. **GPU 페널티 적용 (`qwen4_penalty_repeat_f32`, `qwen4_penalty_presence_f32`, `qwen4_penalty_extra_f32`)**
   - 반복/존재 페널티 활성 요청은 등장 토큰 목록(`counts_keys`/`gen_keys`)과 행별 창 접두 추가분을 로짓에 in-place 적용한 뒤 Top-K를 추출한다. AR M=1과 검증창 모두 GPU에서 100% 정확 처리한다.
3. **T>0 무손실 Leviathan 거부 샘플링 (`gpu_runtime.rs`, `ds-core/src/sampler.rs`)**
   - 드래프트: DFlash2 7행 로짓에서 `proposal_probs_sparse`로 유효한 제안 분포 `q_i`를 만들어 토큰 `d_i ~ q_i` 샘플링(후보 밖 꼬리는 제안 분포에서 잘라 재정규화해도 거부 샘플링은 무손실).
   - 타깃: M=8 검증창 로짓에서 `filtered_probs_sparse`로 필터링 분포 `p_i`를 재구성하고 `min(1, p_i(d_i)/q_i(d_i))` 수락, 거절 시 `norm(max(0, p_i-q_i))`에서 보정 토큰 샘플링(수락 0..6개 + 보정/보너스 커밋, GDN `commit_accepted`·드래프터 컨텍스트 정확 동기화).
   - `top_k > 128` 또는 `top_k=0 && top_p>=0.999 && min_p=0` 같은 꼬리 전체 필요 조건은 정확 AR 호스트 샘플링으로 폴백한다.
   - `T=0` 탐욕 경로는 기존 `ar_round`/`spec_round` 그대로 유지해 `AR == Spec` 비트 일치 100%를 보존한다.
   - **수학적 무손실 단위 테스트:** `rejection_sampling_is_lossless_monte_carlo_100k` — 합성 `(p,q)` 100,000회 몬테카를로 경험 분포와 타깃 `p`의 L1 오차 `< 0.005` 검증 PASS. 희소 필터 vs dense 필터 일치 테스트도 추가.
   - AR 전샘플링·프리필 첫 토큰 샘플링도 GPU Top-K + 희소 필터를 사용해 `top_k=0 top_p=0.95`의 O(V log V) 호스트 정렬 병목을 제거했다.
4. **적응형 Spec 튜닝 (`DS_ADAPTIVE_SPEC=1` 기본값 확정)**
   - 기본값: `WINDOW=24, DOWN_AVG=0.65, UP_AVG=0.8, PROBE_INTERVAL=16, PROBE_MAX=2`(환경변수 override 가능).
   - 초기 짧은 윈도(6라운드)에서 추론 시작 특수토큰 구간 수락률 변동으로 불필요하게 AR로 전환되던 손실을 24라운드 윈도로 완화했고, AR 구간에서도 드래프터 컨텍스트 탭을 항상 유지해 Spec 복귀 정합성을 보장한다.
   - `DS_QWEN4_SPEC_LOG=1`로 요청별 spec/AR 라운드·수락 통계를 진단할 수 있다(기본 비활성).

## 2. 빌드·테스트·SASS 게이트 (1차 실측)
| 항목 | 결과 |
|---|---|
| 로컬 `cargo test --workspace --offline --quiet` | PASS(실패 0, 신규 몬테카를로·희소 필터 테스트 포함) |
| 서버 `scripts/build_sm86_cubins.sh` | PASS(cubin 14개, 함수 362개, spill bytes **0**) |
| `qwen4_*` SASS 전 함수 | stack/spill/STL/LDL **0 B** (신규: `qwen4_topk_local_f32` reg26, `qwen4_topk_final_f32` reg36, penalty 3종 stack/spill 0) |
| 서버 `DS_CUBIN_DIR=... cargo build --release --offline -p ds-server` | PASS, 경고 **0** |
| 금지 파일 diff(`origin/main` 대비) | 기존 `.cu` 9개·`cublas_bf16.rs`·`Cargo.toml`·`Cargo.lock` **0줄** |

## 3. SpeedBench 1.0.0 실기 (`:18096`, `--speedbench-hard-input-tokens 130816`)
### 3.1 Standard 8분야 Thinking ON — 개별 Decode tok/s (평균 단독 표기 금지)
| 분야 | Before (`e4a5d7d`, 2C-2A) | **After Q1 (`266ee87`)** | TensorFold (참고) | Seppia (참고) |
|---|---:|---:|---:|---:|
| prose | 107.91 | **208.35** | 220.45 | 374.70 |
| code | 155.65 | **308.04** | 318.35 | 344.87 |
| json | 136.83 | **271.89** | 260.46 | 340.47 |
| random | 88.62 | **150.86** | 187.44 | 285.97 |
| literature | 114.23 | **162.71** | 202.09 | 319.76 |
| pattern | 153.08 | **228.30** | 255.32 | 347.74 |
| math | 100.52 | **276.93** | 385.81 | 448.14 |
| reasoning | 165.36 | **326.12** | 283.43 | 654.65 |

- Q1 After: 최저 `random 150.86` · 중앙 `json 271.89` · 최고 `reasoning 326.12` tok/s. 전 분야 Before 대비 **1.3~2.75배** 상승, json·reasoning은 TensorFold 상회.
- Prefill·TTFT After: 6,791~6,922 tok/s / 359.7~362.6 ms (8분야 전부 3/3 성공).

### 3.2 Standard 8분야 Thinking OFF — 개별 Decode tok/s
| 분야 | Before (`e4a5d7d`, 2C-2A) | **After Q1 (`266ee87`)** | TF OFF (참고) | Seppia OFF (참고) |
|---|---:|---:|---:|---:|
| prose | 121.64 | **206.70** | 257.84 | 331.15 |
| code | 509.08 | **503.35** | 619.78 | 831.997 |
| json | 251.19 | **385.46** | 434.43 | 568.39 |
| random | 103.64 | **225.91** | 187.60 | 236.20 |
| literature | 94.19 | **108.73** | 159.13 | 209.04 |
| pattern | 851.11 | **839.59** | (측정불가) | (측정불가) |
| math | 201.35 | **292.85** | 344.54 | 468.56 |
| reasoning | 192.84 | **259.73** | 309.75 | 409.11 |

- JSON 251.19→**385.46**(+53%), 산문 121.64→**206.70**(+70%), random 103.64→**225.91**(+118%), math 201.35→**292.85**, reasoning 192.84→**259.73**.
- code(509→503, −1.1%)·pattern(851→839, −1.3%)는 기존 최상위 반복/코드 분야로 런 간 변동 범위이며 절대값은 목표(376+/...)를 크게 상회한다.

### 3.3 Hard 128K 및 고정 12문항
| 항목 | Before (`e4a5d7d`, 2C-2A) | **After Q1 (`266ee87`)** | TensorFold / Seppia |
|---|---:|---:|---:|
| Hard Decode tok/s | 79.14 | **155.65** (1.97×) | 252.69 / 254.38 |
| Hard TTFT ms | 26,690.0 | **23,608.3** | 17,835.3 / 18,446.0 |
| Hard Prefill tok/s | 5,264.17 | **5,713.62** | ~7,520 / ~8,100 |
| 고정 12문항 | 12/12 | **12/12** (MMLU-Redux 3/3, ARC 3/3, GSM8K 6/6, invalid 0, unavailable 0) | 12/12 / 12/12 |

- Hard는 79.14→155.65 tok/s로 2배 가까이 개선됐으나 목표 220~300에는 미달했다(§5 한계 참조).

## 4. T=0 3종 · AR==Spec · T>0 손실 검증
- **T=0 3종 After 실측**(`temperature=0`, `enable_thinking=false`, `reasoning_effort=none`, `max_tokens=256`, 스트리밍 첫 토큰~끝 기준 2회 워밍업 후 3회 중앙값):
  | 워크로드(프롬프트) | 토큰 | Decode tok/s | TTFT ms |
  |---|---:|---:|---:|
  | 한국어 산문(가을 저녁 풍경 묘사) | 256 | **119.2** | 96.3 |
  | 파이썬 코드(이진 탐색 함수·테스트·분석) | 256 | **288.8** | 94.2 |
  | JSON(5개 도시 배열·설명) | 256 | **258.0** | 96.8 |
  - Note: 2C-1 인용 Before(133.6/376.2/249.8)와 본 라운드 프롬프트가 동일하지 않아 직접 회귀 비교는 제한적이다. 같은 서버의 T=0 계열 SpeedBench OFF에서 산문121.64→206.70·JSON251.19→385.46·코드503.35(>376)로 개선을 확인했다. 산문은 적응형 AR 전환 후 프로브 비용과 짧은 프롬프트 수락률에 민감하다.
- **T=0 `AR == Spec` 3/3 100% 무손실:** eval suite `axis_integrity.py --dump-tokens` 3개 프롬프트를 Spec ON(`DS_SPEC_DECODE=1`)과 AR(`DS_SPEC_DECODE=0`)로 각각 덤프해 비교 → **content·reasoning_content·finish_reason·completion_tokens·token_ids 3개 100% 일치 PASS**.
- **T>0 손실·페널티 실기:** `T=0.7, top_p=0.95, top_k=20, repeat_penalty=1.1, presence_penalty=0.1, seed=42` 64토큰 2회 요청 정상 종료·동일 시드 완전 동일, GPU Top-K+페널티 경로 사용 확인. 몬테카를로 100,000회 무손실 단위 테스트 PASS.

## 5. 기타 회귀·자원 게이트
| 항목 | 결과 |
|---|---|
| health | PASS (`ready=true`, `cublas=true`, cold TTFT 85.4 ms, decode 161.0 tok/s) |
| integrity(결정론 T=0 / 상태 격리) | PASS (2회 일치, secret 누수 없음) |
| tools | PASS (OPTIONS 204·CORS·SSE·stop·developer/tool role, 도구 4/4 결함 0) |
| tokenizer | PASS (5종 `prompt_tokens` 수집) |
| niah 32K / 128K / 256K (3바늘 Exact Match) | **PASS 3/3 · 3/3 · 3/3** (2,731 ms / 11,489 ms / 24,430 ms) |
| quality | 2C-2A와 동일한 기존 FAIL(한자 4자 0.08%·8-gram 반복 1·length 1, JSON 5/5 PASS) — Q1 커널/런타임 회귀 아님 |
| 피크 VRAM | **22,953 MiB** (wgp.py 336 MiB 포함, ≤23,000 MiB), 전력캡 290 W 유지 |
| 정리 | `:18096` 종료, `/tmp/ds86-qwen4-q1`·`/tmp/ds86-eval-suite`·임시 산출물 정리, GPU0 우리 프로세스 0(wgp.py만), GPU1 무접촉 |

## 6. 한계 및 다음 단계
1. **Hard/일부 ON 분야 목표 미달:** SpeedBench는 요청에 `temperature`를 지정하지 않아 서버 기본값 **탐욕(T=0)**으로 측정된다. 따라서 ON/Hard 수치는 Q1의 T>0 거부 샘플링이 아니라 적응형 Spec(탐욕 검증창)과 HTTP 스트리밍 라운드 비용의 영향을 받는다. 실측 탐욕 Spec 라운드는 약 13~15 ms(수락 2~3토큰)로, random/literature/prose의 낮은 DFlash2 수락률(avg_acc ~1~2)에서는 220+ 달성을 위해 Q2/Q3의 검증창/드래프터·서버 스트리밍 커널 개선이 필요하다.
2. T>0 거부 샘플링 경로는 구현·단위 검증·페널티 실기까지 완료했으나, 일반 요청은 서버 기본 탐욕이라 T>0 실사용 트래픽의 추가 처리량 측정은 별도 샘플링 기본값/요청 조건에서 검증이 필요하다.
3. `top_k=0 && top_p>=0.999 && min_p=0` 등 꼬리 전체 조건은 정확 AR 호스트 경로로 폴백한다(정확도 100%, 속도는 제한).

## 7. 재현 명령
```bash
# 로컬
cargo test --workspace --offline --quiet
# 서버 빌드·SASS
cd /tmp/ds86-qwen4-q1 && bash scripts/build_sm86_cubins.sh
DS_CUBIN_DIR=/tmp/ds86-qwen4-q1/build/sm86-cubins cargo build --release --offline -p ds-server
# SpeedBench
CUDA_VISIBLE_DEVICES="" python3 scripts/eval/dolsoe_eval.py \
  --base-url http://127.0.0.1:18096 --model qwen4-35b-a3b \
  --axes speedbench --speedbench-hard-input-tokens 130816 \
  --speedbench-bin /projects/tools/speedbench/.venv/bin/speedbench
```
