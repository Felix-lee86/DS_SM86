# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷 (2026-12-27)

## 1. 현재 상태
- **`DS_SM86 v3.0.1` 공식 릴리스·배포 완료 (`main` `b3776cd`, 태그 `v3.0.1`, 서버 `/projects/DS_SM86` 511 tests PASS, 경고 0).**
- **`Hy4.1-flash (220.2B)` (`feat/hy41-flash`) Phase 0~2-D 완료 — 64토큰 정상상태 최고 `7.69 tok/s` AR 돌파!**
  - **빌드·테스트:** 20 cubin `spill=0`, `hy41_moe_sm86.cu` (`code 5..=13` 전량 지원) `0 stack / 0 spill / SASS LDL·STL=0`, release 경고 0, `cargo test --workspace` **525+ PASS / 0 FAIL**.
  - **Phase 2-D 4대 고속화 실측 (RTX 3090 24GB + DDR3 128GB, `Hy4.1-flash-FITQ2-4bpw` `shard 00~22`):**
    - **`code 5(fq1p75)`·`code 13(fq5p5)` GPU 네이티브 지원 (`fb=0`):** GPU↔CPU 스칼라 `cos=0.999999999~1.0000000000`, `AR×4==Spec` 비트 일치 (`bit_diff=0/483,328`).
    - **3단 코덱 계층 VRAM 슬롯 풀(`fq3p5 28% / fq5 67% / fq5p5 5%`) + 전용 `copy_st` 비동기 H2D 승격:** 자동 클램프 `14.00 GiB` 예산 → **`3,770` 슬롯** (`used 22.47 / 23.56 GiB`, `free 1.09 GiB`).
    - **42층 `kv_b` 12스레드 병렬 초기화:** **`17.7 s → 3.01 s` (`5.88×` 단축)**, 전체 로드 `7.09 s`.
    - **64토큰 정상상태 실측 (`HY41_PROFILE_SYNC=0`, `fb=0`):**
      - `tok 2..16`: `256.8 ms` (`3.89 t/s`, Hit `24.0%`) → `tok 17..32`: `183.3 ms` (`5.45 t/s`, Hit `44.0%`) → `tok 33..48`: `161.6 ms` (`6.19 t/s`, Hit `54.7%`) → **`tok 49..64`: `151.8 ms` (`6.59 t/s`, Hit `61.71%`)**, **최고 스텝 `130.1 ms (7.69 tok/s)`**!
    - 1토큰 분해(`idx16`, `PROFILE_SYNC=1`): `routed 132.3 ms` · `mla 23.4 ms` · `shared 5.45 ms` · `router_du 4.79 ms` · `ihc 3.89 ms` · `lm 0.45 ms`.

## 2. 확정된 결정
- `Hy4.1-flash` 실측 발견: 42층 `kv_b` FP32가 VRAM `1.97 GiB` + 디코드 `mla 23.4 ms`를 점유 → Phase 3-A에서 `kv_b` FP16/BF16 전환(`+1.0 GiB` VRAM 회수 → `4,050+` 슬롯 & `mla` 절반 단축) 확정.
- `Hy4.1-flash` 내장 `DFly2.1` (`model.dfly_layers.*`, `0.62 GiB`, `shard 00~01` 이미 보유)은 `M=4..8` 검증창과 `AR==Spec` 0-bit 정합이 이미 확보되어 **220B 속도 `2.5~3.5×` 승수(15~25+ tok/s)**의 최단 돌파구.
- 워커 정책: Codex 15:22 KST 한도 리셋 전까지 팀장 직접 + Pi `deepseek-v4.1-flash` (`opencode-go`/`opencode-go-2` 교대) 운용, Gemini Neon 금지.

## 3. 실패한 시도 (재시도 금지)
- `POSTMORTEM.md` C1~C14, A1~A5, H1~H5 전부 준수. 로컬 `DS_SM86` untracked 파일 `16이면` 절대 무접촉(`git add -A` 금지).
- 24GB에서 `kv_b` FP32 (`1.97 GiB`) 유지 상태로 슬롯 예산 `15.8 GiB` 강제 시 `cuMemAlloc` OOM → `mem_get_info` 기반 안전 클램프 유지(`kv_b` FP16 전환 후 예산 상향).

## 4. 다음 할 일 (Phase 3: 내장 DFly2.1 Spec + `kv_b` FP16 + Engram 4L + `ds-server` 연동)
1. **Phase 3-A (`kv_b` FP16 전환 + 내장 `DFly2.1` 2층 Speculative Decoding):**
   - `kv_b` FP32→FP16 (`+1.0 GiB` VRAM 회수 → `4,050+` 슬롯, `mla` `23.4→~10 ms`) + `shared ∥ CPU-Miss` 오버랩.
   - `shard 00~01` 내장 `model.dfly_layers.{0,1}.*` 로드·추론 + `M=4..8` 검증창 투기 디코딩(`AR==Spec` 100% 일치, `15~25+ tok/s` 실측!).
2. **Phase 3-B:** Engram 4L (`shard 23~26` 반입 또는 선택적 NVMe mmap) + Zero-VRAM SigLIP2 비전 + `ds-server` HTTP/OpenAI API 연동.
3. **Phase 4:** 실측 라우팅 분포 기반 24GB 전용 `Hy4.1-flash` FITQ 2.0 1방 변환 (`Modal H100:2`, 잔여 크레딧 `~$21`, `fq2/fq3` 특화 → GPU 6,000+ 슬롯 · CPU 2× 추가 가속).
