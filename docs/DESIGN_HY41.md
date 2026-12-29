# 돌쇠엔진 `Hy4.1-flash` (`hy_v4_flash`) 1차 원리 아키텍처 설계서 (`DESIGN_HY41.md`)

> 작성일: 2026-12-27 · 대상: `tencent/Hy4.1-flash` (FITQ 2.0, `220.2B` 총 파라미터 / `~11.3B` 텍스트 활성 / `1M` 컨텍스트 / 내장 `DFly2.1` / `SigLIP2` 비전)  
> 설계 원칙: **KISS · 최대 모듈화 · 기존 Muse/Qwen4 0% 회귀 · 1차 원리("왜?") 실측 검증 기반**

---

## 1. 타깃 하드웨어 1차 실측 & 물리 천장 (추측 0%)

실기 서버(`RTX 3090 24GB 1장 290W` + `Intel Xeon E5-2678 v3 12C/24T Haswell AVX2/FMA` + `DDR3 128GB` + `PCIe Gen 3 x16`)에서 모델 다운로드 전 1차 실측한 물리 천장:

| 항목 | 1차 실측치 | 설계 결정에 미치는 물리적 의미 |
| :--- | :---: | :--- |
| **PCIe Gen 3 x16** | `~12 GB/s` | Cold 전문가(`1.7~3.5 MB/개`) PCIe 스트리밍은 AR 병목(`~105 ms/tok`). **디코드는 PCIe 가중치 복사 금지!** |
| **DDR3 4채널 읽기** | **`53.34 GB/s`** (`6T`), `50.93 GB/s` (`12T`) | PCIe Gen 3보다 **4.4× 빠름**. Cold 전문가는 호스트 RAM에서 CPU AVX2가 직접 연산! |
| **FITQ 2.0 `tile_row<C>` AVX2** (`gate_up[3072,1536]+down[1536,1536]`, 96풀 >> L3 30MB, `float bit mismatch=0`) | **`nt=12` 물리 12코어 최적** (HT 24T 대비 전 구간 우세) | FITQ 2.0 `C<12` 출력 자체가 unsigned `uint8` → 재패킹 0B로 `_mm256_mullo_epi32` + `_mm256_maddubs_epi16(W_u8, X_i8)` + `sum_a` 직결! |
| · `fq2 (C=6, 1.71 MiB/exp)` | 순수 GEMM `28.6 μs` (`62.5 GB/s`), mid `1.0 μs` · `M=8` **`10.68 μs/tok-exp`** | 전문가 단위 코어 배정(barrier 0회) 시 **`~30 μs/exp` (`M=8` `~6~8 μs/tok-exp`)** 도달 가능! |
| · `fq3 (C=8, 2.55 MiB/exp)` | 순수 GEMM `33.7 μs` (`79.3 GB/s`), mid `0.8 μs` · `M=8` **`14.23 μs/tok-exp`** | DDR3 대역 포화. |
| · `fq4 (C=10, 3.39 MiB/exp)` | 순수 GEMM `45.4 μs` (`78.3 GB/s`), mid `0.7 μs` · `M=8` **`17.30 μs/tok-exp`** | 기공개 `4bpw`에서도 AR `26~30 t/s` · `DFly2.1` Spec `50~80+ t/s` 물리 가능권. |

---

## 2. 남들과 다르게 가는 돌쇠 4대 핵심 돌파 ("왜?")

1. **Zero-Transfer LatentMoE 하이브리드 (`3 KB` 통신, PCIe 병목 완전 우회)**
   - `Hy4.1-flash`는 `routed_expert_down_proj(3072→1536)`로 차원을 절반 압축한 뒤 512개 중 Top-16을 호출합니다.
   - `gate_up`의 **`sign_in`이 층당 512개 전문가 공용 (`Lx.in.mlp.experts.gate_up`)**임이 매니페스트에서 확인됨 → GPU에서 층당 딱 1번 `sign_in + FWHT128 + A8 block-128`을 끝내 **`1.6 KB` (`x_i8[1536] + scale/sum_a[12]`)**만 Pinned 메모리에 올리면, GPU Hot 전문가와 CPU Cold 전문가가 Zero-Copy 공유.
   - `down` 출력의 `rot_out=128`은 실물 매니페스트에서 `experts.{e}.down.out_signs`가 전문가별 독립 텐서이므로 표준 FITQ 2.0 정의(`signs4(fht128(acc), out_signs_e) * norm128`)대로 CPU·GPU 모두 전문가별 인라인 역회전(`< 0.3 μs`) 후 가중합 누적(PCIe 전송량은 동일하게 토큰당 `6 KB`, GPU 최종 에필로그는 `Hit + Miss` 단순 합산).
   - **디코드(`M≤8`):** `GPU Hot-LRU(936 GB/s)` ∥ `CPU 물리 12코어 AVX2(fq2 M=1 112.6 / M=2 107.3 μs/exp)` 동시 실행 (Phase 2-C에서 `miss < 12`일 때 코어 유휴 방지용 행-분할 병렬화 추가 예정).
   - **프리필(`M≥64`):** Cold 전문가를 1회 H2D DMA해 수백~수천 토큰에 재사용하는 GPU 타일 스트리밍으로 자동 전환.
2. **Lock-Free `Pinned Doorbell` 오버랩 (82회 CUDA 동기화 제거)**
   - GPU가 라우터 Top-16 ID/가중치 + `x_i8 (1.6 KB)`를 Pinned 링에 기록하고 4B 플래그 1개를 올리면, CPU 12스레드풀이 `~0.5 μs` 스핀웨이트로 즉시 깨어나 **전문가 단위(코어당 1~2개, barrier 0회!)**로 Cold 전문가를 계산. 그 사이 GPU는 쉬지 않고 Shared Expert + Hot 전문가 연산을 병렬 진행.
3. **24GB VRAM 극대화 배치 (`Hot-Expert` 전용 `13.5~15.5 GiB` 확보)**
   - 고정 상주: 언어 코어 `7.03B` (`5.38 GiB` @ `fq6/int8`, SWA `fq4~5` + Embed Host 시 `~3.8 GiB`) + 내장 `DFly2.1` `0.85B` (`fq6` `0.62 GiB`) + **`256K` INT8 MLA KV (`1.98 GiB`, 12 DSA만 MLA / 30 SWA는 `0.02 GiB` 고정)** + 스크래치(`~1.0~1.5 GiB`) = **`7.9~9.5 GiB`**.
   - **남는 `13.5~15.5 GiB` 전부 Hot-Expert GPU LRU 슬롯** (`2.0 bpw` 기준 전체 20,992개 중 **38~44% VRAM 영구 상주** → 실전 히트율 65~75% 시 CPU 미스 `~190개 × 30 μs = 5.7 ms`, GPU 연산 시간 뒤에 100% 은닉!).
   - 비전(`27L SigLIP2`, `0.47B`): **Zero-VRAM 온디맨드 (`+0 B`)**, Engram(`63.36B`, 4층): **전량 NVMe `MADV_RANDOM` `mmap` (`+0 B`)**.
4. **기공개 `4bpw` 선구동 실측 → 24GB 전용 FITQ 2.0 1방 변환**
   - `wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw` (표준 FITQ 2.0, 샤드 완벽 분리: `00~01` 코어 `~8 GiB` / `02~22` 전문가 `68 GiB` / `23~26` Engram `118 GiB`)로 먼저 코어·하이브리드·라우팅 히트율·층별 민감도를 실측.
   - 실측 확정 후 최종 24GB 전용본을 **`--role-widths` + `--max-expert-codes 2` (`fq2/fq3` 2종 CPU AVX2 특화) + `--table int8|fq4` + `--drafter fq6` + `--vision fq6`**로 딱 1회 변환.

---

## 3. 정확한 수학적 순전파 계약 (`hy_v4_flash.py` 검증 완료)

| 블록 | 정확한 수식 · 차원 · 상수 계약 |
| :--- | :--- |
| **전역 스펙** | 42층 (`L0` Dense + `L1..41` LatentMoE), `D=3072`, `vocab=120,832`, `hc_mult=4` (`4×3072`), `eps=1e-5`, `max_pos=1,048,576`. DSA 12층(`0,1,5,9,13,17,21,25,29,33,37,41`) + SWA-512 30층. |
| **4-Stream `iHC`** | `flat=[B,S,12288]` FP32, `inv=rsqrt(mean(flat²)+1e-5)`, `mix=(flat @ hc_fn^T)*inv` (`hc_fn[8,12288]`), `pre=sigmoid(mix[:4]*scale[0]+base[:4])+1e-6`, `post=2.0*sigmoid(mix[4:]*scale[1]+base[4:])+1e-6`. 입력 `collapsed=Σ pre_i·stream_i`, 출력 `stream_i += post_i·sub_out`. 최종 `hc_head` 동일 수식(4→1 collapse) 후 `model.norm`. |
| **Sandwich Norm** | `input_layernorm` → Attn → `o_proj` → `post_proj_norm`; `post_attention_layernorm` → MLP → (`L0` `post_fc2_norm` / `L1..41` `combine_output_norm`). |
| **Gated MLA + Sink** | `q_a(3072→1024)` → RMSNorm → `q_b(1024→H·256)`; `kv_a(3072→512+64)`, `kv_a_layernorm(512)` → `kv_b(512→H·(192+256))`. DSA `H=32, θ=1e7`, SWA `H=64, W=512, θ=1e4`. trailing `64`에 **GPTJ 연속쌍 복소 RoPE** (`mrope_section=[12,10,10]`, interleaved). softmax에 FP32 `learnable_sink_param[H]` 포함(`exp(sink-max)` 분모 추가). `attn_out *= sigmoid(linear_gate(x))` 후 `o_proj` → `post_proj_norm`. |
| **Compressed Indexer** (DSA 12층) | `q_idx(q_lora 1024→16·128)` + RoPE64; `tk(3072→128)` + `token_key_norm`; `head_w(3072→16) * 16^-0.5`. Pool `P=4`: `pooled=Σ_i val_i·softmax(gate_i+ape_i)` → `key_norm` → RoPE64. `score=Σ_h w_h·ReLU(q·pooled / √128)`. `S>2048`일 때 own pool 제외 상위 `512` 풀(=`2048` 토큰) 선택. |
| **L0 Dense & L1..41 LatentMoE** | `L0`: `3072→13824→3072` unclamped SwiGLU. `L1..41`: `routed_expert_down_proj(3072→1536)` → Router FP32 `scores=sigmoid(x@W^T)`, `choice=scores+bias`, `topk_lowest(16)`(동률 낮은 ID), `norm_topk_prob=True`, `×3.998`. 각 전문가 `gate_up[3072,1536]` → **Clamped SwiGLU(`g=min(g,10), u=clamp(u,-10,10), silu(g)*u`)** → `down[1536,1536]` → `routed_expert_up_proj(1536→3072)` + Shared(`3072→1536→3072` unclamped) → `combine_output_norm`. |
| **Engram 4층** (`L1,11,21,31`) | `lookup_table` 압축 ID (`pad=120002`/이미지 제외). `engram_ngram_multipliers(seed+10007*(lid+1))`로 `bigram/trigram × 8헤드 = 16` 소수 해시 → `[164,994,380, 96]` 16행 조회 → 헤드별 RMSNorm(`eps=1.1920929e-7`) → `ple_dim=1536`. `keys=key_projs[0..3](emb)`, `val=value_proj(emb)`, `dot=(norm_q·norm_k)/√3072`, `gate=sigmoid(copysign(√max(|dot|,1e-6), dot))`, `h_i += (gate + unified_per_hc_scales_i) * RMSNorm(val, unified_pre_gamma)`. |
| **내장 `DFly2.1`** (`model.dfly_layers.*`, 5층) | Dense MLP(`3072→9216→3072`), IHC off, 타깃 동일 Gated MLA(32H)+Sink+`post_proj_norm`. **타깃 층 `[25,29,33,37,41]`의 MLA KV와 Indexer Top-2048 100% 재사용(추가 KV `0 B`)**, `embed_tokens`/`lm_head` 공유. `MTPFusion(fuse012)`: `eh_proj[3072,6144]([enorm(anchor_emb), hnorm(prev_hidden)])`를 `gate/gate1/gate2`로 slot 0/1/2에 가산. `LogitCorrection(rank=128, 7 slots)`: `logits += (down(silu(g)*u)*slot_scale[s]) @ out_proj^T`. `ConfidenceHead[1,3200]` (`[hidden‖lc_low]`). |

---

## 4. 기존 `DS_SM86` 재사용 & 신규 모듈 경계 (KISS · 최대 모듈화 · 회귀 0%)

### 그대로 재사용 (무중복)
- `ds-core::fitq2_pack` (`MADV_RANDOM` mmap, 스칼라 참조 `decode_fq_tile`), `ds-cuda::fitq2_weights` (`Fitq2ArenaIndex`, `Fitq2ProjBinding`, `Fitq2HostTables`, `Fitq2ExpertSet::pack_soa_table`), `ds-cuda::fitq2_exec` (`Fitq2Kernels`, `Fitq2PrefillKernels`).
- `ds-cuda::qwen4_vision` (27L/1152/16H/patch16/merge2/inter4304 상수 100% 동일 → `VisionConfig{prefix:"vit.", out_dim:3072, exact_ok:true}`만 경량 일반화).
- `ds-cuda::qwen4_sampling` (`vocab` 인자화해 공용화).

### 최소 보강 2건 (기존 동작 불변)
1. **`Fitq2Pack::open_selected(dir, allowed_shards)`** (`ds-core`): Phase 1에서 `shard 00~01` (`~8 GiB`)만 받아 코어·MLA·iHC·DFly·비전 검증 가능하게 지원 (`open()` 불변).
2. **`Fitq2PrefillKernels` `WBUF` N-슬라이싱** (`ds-cuda`): `[16384,3072]` (`50.3M`)·`[8192,3072]` (`25.2M`)을 `16 MiB` `WBUF`에서 N-분할 cuBLAS INT8 프리필.

### 신규 격리 모듈 (기존 Muse·Qwen4 diff 0)
- `kernels/sm86/`:
  - `hy41_mla_sm86.cu` — 4-stream `iHC`, Sandwich RMSNorm, GPTJ M-RoPE, Gated MLA + Learnable Sink, INT8 MLA KV (DSA 12L + SWA-512 30L)
  - `hy41_indexer_sm86.cu` — 16H×128 Compressed Indexer (`pool=4`, `top-512`)
  - `hy41_moe_sm86.cu` — Router (`sigmoid+bias+topk_lowest`), GPU Hot-LRU 슬롯 SoA GEMM + Clamped SwiGLU(`limit=10`), Pinned Doorbell 기록/합산
  - `hy41_engram_sm86.cu` — Engram 게이트(`signed-sqrt` + `unified_pre_gamma` + `per_hc_scales`)
- `crates/ds-cuda/src/`:
  - `hy41_weights.rs` (코어 VRAM 아레나 + 호스트 `mmap` 전문가 인덱스 + Engram 4층/상수 로더)
  - `hy41_cpu_avx2.rs` (물리 12코어 AVX2 Zero-Copy `tile_row` + `maddubs` + 전문가 단위 병렬 + Lock-Free Pinned Doorbell)
  - `hy41_expert_cache.rs` (GPU Hot-LRU 슬롯 풀 + EMA 히트 통계 + 비동기 승격)
  - `hy41_exec.rs` · `hy41_dfly.rs`
- `crates/ds-models/src/models/hy41/`: `mod.rs`, `loader.rs`, `gpu_runtime.rs`, `tests.rs` + `models/mod.rs` `registry!`에 `Hy41` 1줄 추가.

---

## 5. 단계별 실행 게이트 & 워커 배분 계획

| 단계 | 목표 & 산출물 | 디스크 반입 | 검증 게이트 (PASS 기준) | 워커 배분 |
| :--- | :--- | :---: | :--- | :--- |
| **Phase 1** | `Fitq2Pack::open_selected` + `hy41_weights` + `L0 Dense` + `L1/L2 DSA·SWA Gated MLA + iHC` GPU/CPU 1층 정합 | **`shard 00~01`만 (`~8 GiB`)** | `hy_v4_flash.py` 참조 대비 L0/L1/L2 출력 **`cos ≥ 0.9995`**, 100% `spill 0 B`, 기존 510 tests 회귀 0 | Pi 2계정 교대 (`open_selected`+`weights` / `mla_sm86`+정합) |
| **Phase 2** | `hy41_cpu_avx2` (물리 12코어 Zero-Copy `tile_row`) + `hy41_expert_cache` (GPU Hot-LRU + Pinned Doorbell) + 42층 E2E (Engram off 스모크) | **`shard 02~22` (`68 GiB`)** | 스칼라 참조 대비 AVX2 **bit mismatch 0**, 42층 E2E 추론 정상 출력 + 라우팅 히트율·`nsys` 1라운드 프로파일링 | Pi 2계정 + 병목 돌파 시 팀장/`codex` 스팟 |
| **Phase 3** | Engram 4층 NVMe `mmap` + 내장 `DFly2.1` Spec (`AR==Spec` 4/4) + Zero-VRAM 비전 (`+0 B`) + 256K INT8 MLA KV | **`shard 23~26` (`118 GiB`)** | 한국어·코딩·추론·256K NIAH·비전·`AR==Spec` PASS + **실전 라우팅 분포(20,992 전문가 히트 곡선) 계측** | Pi 2계정 교대 |
| **Phase 4** | 실측 히트 곡선 기반 **24GB 전용 FITQ 2.0 1방 변환** (`--role-widths` + `--max-expert-codes 2` + `--table int8/fq4` + `--drafter fq6` + `--vision fq6`) & `v3.1.0` 공식 배포 | 최종본 교체 (`~80~110 GiB`) | 24GB 1장 `256K+` 공식 7대 축 PASS, 기존 `4bpw` 대비 속도 대폭 돌파 + 품질 검증 | Modal + Pi 검증 |

---

## 6. POSTMORTEM 재발 방지 체크리스트 (필수 준수)
- **C1/C2:** 모든 FITQ2 커널은 컴파일타임 `load_row_t<CODE>` 디스패치(런타임 `switch` 금지), `input_major` 병합 로드.
- **C10/C11:** 대형 프리필은 `unpack_s8_fast` + cuBLAS INT8 IMMA (FP16 cuBLAS 금지).
- **C12/A1:** AR(`M=1`)과 DFly2.1 검증(`M≤8`)이 **동일 커널·동일 고정 합산 순서** 사용 → `AR == Spec` 바이트 일치 영구 보장.
- **H1:** Engram(`118 GiB`)·Experts(`68 GiB`) `mmap`은 반드시 `MADV_RANDOM` 유지(`Fitq2Pack` 기적용).
- **H3:** PCIe Gen 3 가중치 복사 대신 `LatentMoE 3 KB` Pinned Doorbell + 물리 12코어 AVX2 병렬 오버랩.
