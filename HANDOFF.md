# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷

- **갱신:** 2026-12-26 22:57 KST (로컬 LLM 개발팀 워커 — `v3.0.0` 릴리스 직전 마무리 패치 3건)

## 1. 현재 상태
- 브랜치 `feat/fitq2-engine` 로컬 커밋(push 안 함). 워크스페이스 버전 **3.0.0**(`/health` `"version":"3.0.0"` 실측).
- 정적 게이트 PASS: cubin 17개 spill 0 B(함수 489), `cargo test --workspace` 508 PASS / 0 fail / 5 ignored, release 경고 0.
- 패치 1: FITQ1/FITQ2 샤드 mmap에 `MADV_RANDOM`(`#[cfg(unix)]`, `fitq_pack.rs`·`fitq2_pack.rs`).
- 패치 2: `ds_core::paths`(`expand_tilde`, `parent_or_cwd`) + 단위 테스트. `--model fitq_manifest.json`/`model.fitq` 단독 지정 시 부모 `""`→`.`, `~/`·`~\`를 HOME/USERPROFILE로 확장(`--model`·`DS_MODEL_PATH`·TOML·drafter·tokenizer).
- 패치 3: Muse T=0 2회차 불일치 수정 → Muse t4+DFlash2 t2(`DS_SPEC_DECODE=1`, `DS_RAM_KV_CACHE_MIB=4096`) `axis_integrity.py` **PASS 2회 연속**(“사과와 배는 모두 과일이다.” 일치, 상태 격리 정상), RAM KV 완전 일치 복원 **2/2**(1734/1754 토큰 전부 캐시, 0.04 s, 콜드 출력과 동일).
- Qwen4 FITQ2 3.75bpw(`fitq_version` 2, PM981 `/projects/models`, 페이지 캐시 비운 뒤 무작위 영단어 콜드, T=0):
  Hard 2K(2031 tok) 프리필 2880 t/s·디코드 106 / 3.8K 2567~3082·94~103 / Hard 16K(15796) 4861·113 / 29.6K 4779·104.
  **MADV_RANDOM 없는 동일 조건 A/B는 시간 부족으로 미측정** — 기존 7296(2K) t/s는 웜·반복 프롬프트·이전 디스크 기준이라 직접 비교 불가.

## 2. 확정된 결정
- **패치 3 근본 원인:** 완전 일치 greedy 재요청이 VRAM 프리픽스에서 `len-1`까지 재사용 → 마지막 토큰을 M=1로 단독 재계산(콜드는 일괄 프리필 행) → 로짓 수치·DFlash 캡처 행이 콜드와 달라 출력 분기. 수정: `prefix_reuse_len`에서 greedy 완전 일치는 0 반환(전체 재계산=콜드와 같은 경로). 긴 프롬프트 완전 일치는 RAM KV가 프리필 경계 상태+첫 argmax로 복원(불변). 샘플링 모드는 기존 `len-1` 재사용 유지.
- **같은 줄기 2번째:** 레고 KV 복원은 스텁(0 반환)인데 폴백이 `forward_prefill`(청크 분할 없음, `dflash_from=0`) 한 덩어리 프리필 + `cached_toks` 부풀림 보고. → 복원 못 한 나머지를 Compute와 같은 청크·is_final·DFlash 캡처 루프로 통합, `cached_toks` 정직 보고. 미사용 `forward_prefill` 삭제. 관련 테스트 3건 계약 갱신.

## 3. 실패한 시도 / 주의
- Windows 작업트리를 tar로 서버에 옮기면 `.sh`/`.py`가 CRLF → `build_sm86_cubins.sh` 실패. 서버에서 `sed -i 's/\r$//'` 후 실행.
- `/projects/models`는 22:49부터 `/projects/scratch/models` 심링크(트랙 S 이관 완료, 해시 불일치 0).
- `pkill -f`는 `^./target/release/ds-server --bind …`처럼 앵커 사용.

## 4. 다음 할 일
- `MADV_RANDOM` A/B: 환경변수 토글(예 `DS_MMAP_RANDOM=0`) 추가 후 동일 콜드 조건 Hard 2K/16K 비교(`crates/ds-core/src/fitq2_pack.rs`).
- 비완전 일치(대화 연장) 프리픽스 재사용도 콜드와 비트 동일하게 할지 검토 — 재계산 경계의 M 차이가 근원(`crates/ds-models/src/engine.rs` `plan_prefix_reuse`).
- Muse FITQ2 AR==Spec 4/4(`crates/ds-cuda/src/muse_gpu_exec.rs`), FITQ2 프리필 `unpack_s8` 제거(`kernels/sm86/fitq2_prefill_sm86.cu`).
