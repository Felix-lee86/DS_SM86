# 돌쇠엔진 v3.3.0 릴리스 Q&A — 돌쇠가 직접 들려드리는 12GB 원클릭 · 두 장 묶기 소식

**Q1. 돌쇠야, 이번 v3.3.0에서는 또 무슨 큰일을 해냈느냐?**
A1. 아이고 나으리, 이번엔 **12GB 카드 한 장에서 Muse 30B를 환경변수 하나 없이 척 띄우는 원클릭**과, **카드 두 장을 묶어 더 큰 모델을 올리는 2장 파이프라인 병렬(PP)**을 차려냈사옵니다! 거기에 커뮤니티 기여(PR #4)로 **Windows 등 비-Linux 빌드**까지 길이 트였구먼유.

**Q2. 12GB 원클릭이 정확히 뭣이냐?**
A2. [`Muse-Glimmer-1.5-30B-FITQ2-2.45bpw`](https://huggingface.co/felix86lee/Muse-Glimmer-1.5-30B-FITQ2-2.45bpw)(총 VRAM **`10.35 / 12 GiB`**, 컨텍스트 `256K`)를 받아 `--model-path`와 `--drafter-path`만 주면 끝이옵니다. 드래프터를 지정하면 **Spec(DFlash2)+SVD512가 자동 ON**이고, `DS_G12_AUTO_FIT`이 프리필 `1024행`·Near `32K`를 알아서 산정하지유. 공식 평가 **`8/8 PASS`**!
```bash
./target/release/ds-server --require-gpu --bind 0.0.0.0:8096 \
  --model-path /projects/models/fitq2/Muse-Glimmer-1.5-30B-FITQ2-2.45bpw \
  --drafter-path /projects/models/fitq/Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2
```

**Q3. 12GB로 줄였으면 똑똑함도 줄었겠지? 속도는?**
A3. 지능은 **40문항 지능·도구호출 A/B에서 24GB `3.8bpw` 39/40, 12GB `2.45bpw` 39/40, 유지율 `100.0%`, 회귀 0**(`T=0`, `max_tokens=4096`, 절단 0)이옵니다. 속도(Thinking ON, `tok/s`, RTX 3060 12GB 실측)는 분야별로 `reasoning 272.4 · prose 277.6 · random 261.5 · literature 243.6 · json 253.3 · code 282.9 · math 244.2 · pattern 207.2`로, 24GB 3090 대비 **52~73%**이옵니다(메모리 대역폭이 `360 vs 880 GB/s`라 물리적으로 납득되는 비율이지유). 장문도 `2K→128K` 디코드 유지율 **`98.2%`**, `130K` Hard `3/3` 통과!

**Q4. 두 장 묶기(2장 PP)는 어떻게 쓰느냐?**
A4. `CUDA_VISIBLE_DEVICES=0,1 DS_PP_DEVICES=0,1 DS_PP_SPLIT=auto DS_MAX_RUNNING=1` 네 줄이면 되옵니다. RTX 3090+3060 실측:
- **Muse `3.8bpw`:** 36/16층, `12.5 + 6.8 GiB`, AR **`31.1 tok/s`**.
- **Qwen4 `3.75bpw`:** 28/12층, `11.5 + 5.3 GiB`, AR **`101.1~102.0 tok/s`**, 7.8K Far KV 통과.
- 커널 수정은 **0줄**이옵니다. 단, PP는 FITQ2 한정이며 `DS_MAX_RUNNING>=2`·FITQ1은 거부하고, Spec 자동 활성화에서 제외되옵니다.

**Q5. 기존에 쓰던 사람은 뭐가 바뀌느냐? 회귀는 없느냐?**
A5. 없사옵니다! 단일 GPU·`DS_MAX_RUNNING=1` 기본 경로는 그대로이고, 24GB `3.8bpw`·Qwen4·Hy4.1 기동 명령도 변함없사옵니다. 다만 두 가지는 알아두소서:
- `DS_MAX_PROMPT_TOKENS`가 `serving_context_cap()`으로 **엔진 컨텍스트 상한과 자동 정합**됩니다(예전 고정 `32768` 폴백은 모델 미적재 때만).
- `/health`에 **`near_cap`**(Muse 실제 Near), **`pp`**(PP 상태)가 생겼사옵니다. 기동 후 `ready`·`cublas`·`spec_decode`·`draft_svd`·`ctx`·`watchdog.total == 0`을 함께 확인하소서.
- 게이트: 21 cubin 전원 `spill 0 B`, `cargo test --workspace` 고유 **763 PASS / 실패 0**, 경고 0.
- **통합 PR(`@jamessmhong-droid` 감사):** #4 비-Linux 빌드 · #9 `/health` OS Host RAM + SM 기반 Split-K · #7 Anthropic `/v1/messages`·OpenAI `/v1/responses` · #8 JSON Schema 제약 디코딩 · #5 프리필·디코드 취소/단절 전파. 모두 원저자 커밋 유지.

**Q6. 새로 받을 모델·드래프터는 어디서 받느냐?**
A6. 모두 HuggingFace에 공개했사옵니다:
- [`Muse-Glimmer-1.5-30B-FITQ2-2.45bpw`](https://huggingface.co/felix86lee/Muse-Glimmer-1.5-30B-FITQ2-2.45bpw) (12GB) · [`…3.8bpw`](https://huggingface.co/felix86lee/Muse-Glimmer-1.5-30B-FITQ2-3.8bpw) (24GB/16GB)
- Muse 드래프터 [`t2`](https://huggingface.co/felix86lee/Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2) (권장, `817 MiB`) · [`t4`](https://huggingface.co/bobmaster/Muse-Glimmer-1.5-30B-DFlash2-FITQ) (Exact BF16, `1.44 GiB`, `v3.3.0` 직접 지원)
- [`Qwen4-35B-A3B-FITQ2-3.75bpw`](https://huggingface.co/felix86lee/Qwen4-35B-A3B-FITQ2-3.75bpw) · [`…1.75bpw`](https://huggingface.co/felix86lee/Qwen4-35B-A3B-FITQ2-1.75bpw) · 드래프터 [`8.00bpw`](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw-Morrowmake)

**Q7. PR #4는 뭣이며, 솔직한 한계는?**
A7. [`jamessmhong-droid`](https://github.com/jamessmhong-droid) 님이 보내주신 `845dd21`로, Linux 전용 `hy41_exec` 헬퍼를 게이팅해 **비-Linux 빌드가 통과**하게 되었사옵니다(원저자 커밋 그대로 병합, 감사하옵니다!). 한계도 숨기지 않겠사옵니다:
- 12GB 수치는 **RTX 3060 12GB 1차 실측**이며 다른 12GB 카드는 자동 산정 공식 기반 출발점이옵니다.
- PP 실측은 `3090+3060` 조합뿐이며, PP에서는 동시성(`DS_MAX_RUNNING>=2`)을 쓸 수 없사옵니다.
- Hy4.1 실행은 Linux 전용이옵니다.

**Q8. 돌쇠야, 이제 다음엔 또 뭘 하려느냐?**
A8. 향단이(Gemma-4) 실물 3종을 RTX 3090에 올리고, 미스트랄까지 달려보겠사옵니다. 오늘도 3090 뽕을 뽑는 그날까지, 돌쇠 올림!

- AI 에이전트용 원스톱 가이드: [`AGENTS.md`](../AGENTS.md) · 공식 성적표: [`docs/BENCHMARK_MUSE_12G_PP_v3.3.0_2026-12-30.png`](BENCHMARK_MUSE_12G_PP_v3.3.0_2026-12-30.png)
- 기본 엔진·설치 안내: [`README.md`](../README.md) · 사용자 케이스: [`docs/USER_CASES.md`](USER_CASES.md) · 동시성: [`docs/CONCURRENCY_GUIDE.md`](CONCURRENCY_GUIDE.md) · 변경 이력: [`CHANGELOG.md`](../CHANGELOG.md)
