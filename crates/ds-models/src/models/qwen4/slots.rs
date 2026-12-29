//! Qwen4 동시성(C4) — 설정 계약(`DS_MAX_RUNNING`, `DS_SLOT_CTX`), 슬롯당 컨텍스트 자동 산정, 슬롯별 호스트 상태.
//!
//! * `DS_MAX_RUNNING`: 기본 1, 허용 1..=4(범위 밖·비숫자는 명확한 오류). 1이면 기존 단일 경로(자동 384K/256K) 그대로.
//! * `DS_SLOT_CTX`: 선택. `max_running > 1`일 때 슬롯당 컨텍스트(QSA 필수라 > 2051). 생략 시 VRAM 예산으로 자동 산정:
//!   `가중치 + 공유 예약 + n × (116 MiB + slot_ctx × 11,520 B) ≤ 가용 VRAM`을 만족하는 최대 2의 거듭제곱(4K..256K).
//! * [`Qwen4SlotState`]: 슬롯별 위치·커밋 길이·드래프터 동기화(`ctx_pending`)·샘플러·페널티·추론·정지어·활성 플래그.

use ds_core::{ReasoningEffort, SamplerConfig};
use ds_cuda::qwen4_qsa::QSA_DENSE_MAX;
pub use ds_cuda::qwen4_slots::QWEN4_MAX_SLOTS as QWEN4_MAX_RUNNING;

use super::gpu_runtime::Qwen4Penalties;

/// 슬롯 고정 상태(GDN S 60 + 링 15 + PLE 1 + QSA 원시 키 40 MiB).
pub const SLOT_FIXED_BYTES: u64 = 116 << 20;
/// 다중 슬롯 자동 산정 후보(큰 값부터). 최소 4K(QSA 활성 조건 > 2051).
pub const SLOT_CTX_CANDIDATES: [usize; 7] = [262_144, 131_072, 65_536, 32_768, 16_384, 8_192, 4_096];

/// 토큰당 슬롯 상태 바이트: FullAttn 10층 × (K+V + 블록 스케일 2×32 B + QSA 블록 키 64 B). INT8 = 11,520 B.
pub const fn slot_token_bytes(kv_fp16: bool) -> u64 {
    10 * (1024 * if kv_fp16 { 2 } else { 1 } + 64 + 64)
}

/// `DS_MAX_RUNNING` 해석: 미지정·공백 → 1, `1..=4` 허용, 그 외 오류.
pub fn parse_max_running(raw: Option<&str>) -> Result<usize, String> {
    let Some(v) = raw.map(str::trim).filter(|v| !v.is_empty()) else {
        return Ok(1);
    };
    let n: usize = v.parse().map_err(|_| format!("DS_MAX_RUNNING='{v}'는 정수 1..={QWEN4_MAX_RUNNING}이어야 한다"))?;
    if !(1..=QWEN4_MAX_RUNNING).contains(&n) {
        return Err(format!("DS_MAX_RUNNING={n}은 허용 범위 1..={QWEN4_MAX_RUNNING} 밖이다"));
    }
    Ok(n)
}

/// `DS_SLOT_CTX` 해석: 미지정·공백 → 자동(None), 양의 정수 → Some.
pub fn parse_slot_ctx(raw: Option<&str>) -> Result<Option<usize>, String> {
    let Some(v) = raw.map(str::trim).filter(|v| !v.is_empty()) else {
        return Ok(None);
    };
    match v.parse::<usize>() {
        Ok(n) if n > 0 => Ok(Some(n)),
        _ => Err(format!("DS_SLOT_CTX='{v}'는 양의 정수여야 한다")),
    }
}

/// 다중 슬롯 총 VRAM(가중치 + 공유 예약 + 슬롯 상태) 바이트.
pub fn multi_slot_total_bytes(weights: u64, reserve_mib: u64, n_slots: usize, slot_ctx: usize, kv_fp16: bool) -> u64 {
    weights + (reserve_mib << 20) + n_slots as u64 * (SLOT_FIXED_BYTES + slot_ctx as u64 * slot_token_bytes(kv_fp16))
}

/// 다중 슬롯 자동 슬롯 컨텍스트: 예산 안에 드는 최대 후보(요청 상한 `requested` 이하). 4K도 안 되면 오류.
pub fn auto_slot_ctx(
    free_mib: u64,
    weights: u64,
    reserve_mib: u64,
    n_slots: usize,
    requested: usize,
    kv_fp16: bool,
) -> Result<usize, String> {
    let budget = free_mib << 20;
    SLOT_CTX_CANDIDATES
        .into_iter()
        .filter(|&c| c <= requested.max(SLOT_CTX_CANDIDATES[SLOT_CTX_CANDIDATES.len() - 1]))
        .find(|&c| multi_slot_total_bytes(weights, reserve_mib, n_slots, c, kv_fp16) <= budget)
        .ok_or_else(|| {
            format!(
                "VRAM 부족: 가용 {free_mib} MiB에 가중치 {} MiB + 예약 {reserve_mib} MiB + {n_slots}슬롯 × 4K도 들지 않는다 \
                 (DS_MAX_RUNNING을 낮추세요)",
                weights >> 20
            )
        })
}

/// 동시성 컨텍스트 계획.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4CtxPlan {
    pub max_running: usize,
    /// 실행기 `max_ctx`(= 슬롯당 컨텍스트, 단일 모드면 기존 ctx).
    pub slot_ctx: usize,
}

/// 동시성 계획: `max_running == 1`이면 `single()`(기존 로직 100% 그대로), `> 1`이면 `DS_SLOT_CTX` 또는 자동 산정.
pub fn plan_qwen4_ctx(
    max_running: usize,
    slot_ctx_env: Option<usize>,
    single: impl FnOnce() -> usize,
    multi_auto: impl FnOnce() -> Result<usize, String>,
) -> Result<Qwen4CtxPlan, String> {
    if max_running == 1 {
        return Ok(Qwen4CtxPlan { max_running, slot_ctx: single() });
    }
    if !(2..=QWEN4_MAX_RUNNING).contains(&max_running) {
        return Err(format!("max_running {max_running}은 1..={QWEN4_MAX_RUNNING} 범위여야 한다"));
    }
    let slot_ctx = match slot_ctx_env {
        Some(c) => c,
        None => multi_auto()?,
    };
    if slot_ctx <= QSA_DENSE_MAX {
        return Err(format!("DS_MAX_RUNNING>1의 슬롯 컨텍스트 {slot_ctx}는 QSA 활성(> {QSA_DENSE_MAX})이 필요하다"));
    }
    Ok(Qwen4CtxPlan { max_running, slot_ctx })
}

/// 슬롯별 호스트 상태(Phase 1-B 스케줄러가 소유). GPU 쪽 대응은 `Qwen4Exec::{select_slot, reset_slot}`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Qwen4SlotState {
    pub active: bool,
    /// 프롬프트 + 커밋 토큰 + 다음 root(인덱스 `committed_len`).
    pub tokens: Vec<u32>,
    /// 다음 처리 위치(프리필 중이면 커서, 디코드 중이면 `committed_len`).
    pub pos: usize,
    /// KV/GDN에 커밋된 토큰 수.
    pub committed_len: usize,
    /// 드래프터 컨텍스트에 아직 반영하지 않은 타깃 탭 행 수(단일 AR 구간).
    pub ctx_pending: usize,
    /// `ctx_pending` 첫 행의 위치.
    pub ctx_sync_pos: usize,
    /// 배치 AR 구간을 거쳐 드래프터 컨텍스트에 공백이 있다(Spec은 무손실이라 정확성 무관, 수락률만 영향).
    pub drafter_stale: bool,
    pub sampler: Option<SamplerConfig>,
    pub penalties: Qwen4Penalties,
    pub reasoning: ReasoningEffort,
    pub stops: Vec<String>,
    pub max_new_tokens: usize,
    pub generated: usize,
}

impl Qwen4SlotState {
    /// 배치 AR(B≥2) 진입: 단일 AR 구간의 미반영 탭이 남아 있으면 거부한다(호출자가 이 슬롯을 활성화한 채 먼저 flush).
    pub fn enter_batch(&mut self) -> Result<(), String> {
        if self.ctx_pending != 0 {
            return Err(format!("배치 진입 전 드래프터 컨텍스트 미반영 {}행을 먼저 flush해야 한다", self.ctx_pending));
        }
        Ok(())
    }

    /// 배치 AR 한 스텝 커밋(토큰 1개 수락).
    pub fn commit_batch_token(&mut self, next: u32) {
        self.tokens.truncate(self.committed_len + 1);
        self.tokens.push(next);
        self.committed_len += 1;
        self.pos = self.committed_len;
        self.generated += 1;
    }

    /// B=1 복귀(단독 Spec 재개 전): 배치 구간 탭은 없으므로 동기화 커서를 현재 커밋 위치로 옮기고 공백을 표시한다.
    pub fn leave_batch(&mut self) {
        self.ctx_pending = 0;
        self.ctx_sync_pos = self.committed_len;
        self.drafter_stale = true;
    }
}

/// 슬롯 테이블(`max_running`칸).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Slots {
    slots: Vec<Qwen4SlotState>,
}

impl Qwen4Slots {
    pub fn new(max_running: usize) -> Result<Self, String> {
        if !(1..=QWEN4_MAX_RUNNING).contains(&max_running) {
            return Err(format!("max_running {max_running}은 1..={QWEN4_MAX_RUNNING} 범위여야 한다"));
        }
        Ok(Self { slots: vec![Qwen4SlotState::default(); max_running] })
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub fn get(&self, id: usize) -> Option<&Qwen4SlotState> {
        self.slots.get(id)
    }

    pub fn get_mut(&mut self, id: usize) -> Option<&mut Qwen4SlotState> {
        self.slots.get_mut(id)
    }

    /// 빈 슬롯 하나를 활성화하고 번호를 돌려준다(없으면 None → 대기열).
    pub fn acquire(&mut self) -> Option<usize> {
        let id = self.slots.iter().position(|s| !s.active)?;
        self.slots[id] = Qwen4SlotState { active: true, ..Default::default() };
        Some(id)
    }

    /// 슬롯 `id`의 호스트 상태만 초기화한다(다른 슬롯 무접촉). GPU 상태는 `Qwen4Exec::reset_slot(id)`가 맡는다.
    pub fn reset_slot(&mut self, id: usize) -> Result<(), String> {
        let n = self.slots.len();
        let s = self.slots.get_mut(id).ok_or_else(|| format!("슬롯 {id} ≥ 슬롯 수 {n}"))?;
        *s = Qwen4SlotState::default();
        Ok(())
    }

    /// 활성 슬롯 번호(오름차순) — 배치 행 순서.
    pub fn active_ids(&self) -> Vec<usize> {
        self.slots.iter().enumerate().filter(|(_, s)| s.active).map(|(i, _)| i).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;
    /// 3.75bpw 가중치(fitq2_24gb_auto_ctx 테스트와 같은 실측값) / 1.75bpw.
    const W375: u64 = 16_521_128_704;
    const W175: u64 = 7_540 * MIB;

    #[test]
    fn max_running_defaults_to_one_and_accepts_1_to_4() {
        assert_eq!(parse_max_running(None), Ok(1));
        assert_eq!(parse_max_running(Some("")), Ok(1));
        assert_eq!(parse_max_running(Some("  ")), Ok(1));
        for n in 1..=4 {
            assert_eq!(parse_max_running(Some(&format!(" {n} "))), Ok(n));
        }
        for bad in ["0", "5", "-1", "abc", "2.5", "99"] {
            assert!(parse_max_running(Some(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn slot_ctx_env_is_optional_positive_integer() {
        assert_eq!(parse_slot_ctx(None), Ok(None));
        assert_eq!(parse_slot_ctx(Some(" ")), Ok(None));
        assert_eq!(parse_slot_ctx(Some("65536")), Ok(Some(65_536)));
        assert!(parse_slot_ctx(Some("0")).is_err());
        assert!(parse_slot_ctx(Some("x")).is_err());
    }

    #[test]
    fn token_and_fixed_constants_match_design() {
        assert_eq!(slot_token_bytes(false), 11_520);
        assert_eq!(slot_token_bytes(true), 21_760);
        assert_eq!(SLOT_FIXED_BYTES, 116 * MIB);
        // ds-cuda 슬롯 레이아웃(실제 할당 공식)과 같은 상수.
        let l = ds_cuda::qwen4_slots::SlotLayout::new(4, 65_536, 10, 30, false).unwrap();
        assert_eq!(l.fixed_slot_bytes() as u64 - 16, SLOT_FIXED_BYTES);
    }

    /// (가용 MiB, 가중치, 공유 예약 MiB, 기대 슬롯 ctx): 예약은 단일 경로 `fitq2_ctx`의 3단 예약과 같다.
    const CASES: [(u64, u64, u64, usize); 4] = [
        (23_847, W375, 3_200, 65_536),  // 3.75bpw 24GB
        (23_847, W175, 3_200, 262_144), // 1.75bpw 24GB
        (16_384, W175, 2_400, 131_072), // 1.75bpw 16GB
        (11_776, W175, 1_350, 32_768),  // 1.75bpw 12GB
    ];

    #[test]
    fn auto_slot_ctx_targets_per_vram_tier() {
        for (free, w, rsv, want) in CASES {
            assert_eq!(auto_slot_ctx(free, w, rsv, 4, 1_048_576, false), Ok(want), "free={free} w={}", w >> 20);
        }
        // 3.75bpw 24GB 64K×4 ≈ 21.8 GiB(공유 예약 포함) — 설계 기준 21.09 GiB(공유 1.95 GiB) 대비 예약 보수적.
        let total = multi_slot_total_bytes(W375, 3_200, 4, 65_536, false);
        assert!(total <= 23_847 * MIB && total > 21 * 1024 * MIB, "{}", total >> 20);
    }

    #[test]
    fn auto_slot_ctx_respects_vram_upper_bound() {
        for (free, w, rsv, want) in CASES {
            let budget = free * MIB;
            assert!(multi_slot_total_bytes(w, rsv, 4, want, false) <= budget);
            // 한 단계 위 후보는 예산을 넘는다(최대 선택).
            if let Some(i) = SLOT_CTX_CANDIDATES.iter().position(|&c| c == want).filter(|&i| i > 0) {
                assert!(multi_slot_total_bytes(w, rsv, 4, SLOT_CTX_CANDIDATES[i - 1], false) > budget);
            }
        }
        // 요청 상한 준수 + 가중치가 VRAM을 넘으면 명확한 오류.
        assert_eq!(auto_slot_ctx(23_847, W175, 3_200, 4, 65_536, false), Ok(65_536));
        assert!(auto_slot_ctx(16_384, W375, 2_400, 4, 1_048_576, false).is_err());
        // FP16 KV는 토큰당 바이트가 커서 한 단계 낮아진다.
        assert_eq!(auto_slot_ctx(23_847, W375, 3_200, 4, 1_048_576, true), Ok(32_768));
        // 슬롯 수가 줄면 슬롯당 ctx가 커진다.
        assert_eq!(auto_slot_ctx(23_847, W375, 3_200, 2, 1_048_576, false), Ok(131_072));
    }

    #[test]
    fn plan_single_slot_uses_legacy_path_unchanged() {
        let p = plan_qwen4_ctx(1, Some(4096), || 393_216, || panic!("단일 모드는 자동 다중 산정을 부르지 않는다")).unwrap();
        assert_eq!(p, Qwen4CtxPlan { max_running: 1, slot_ctx: 393_216 });
    }

    #[test]
    fn plan_multi_slot_uses_env_or_auto_and_requires_qsa() {
        let never = || -> usize { panic!("다중 모드는 단일 산정을 부르지 않는다") };
        assert_eq!(plan_qwen4_ctx(4, None, never, || Ok(65_536)).unwrap().slot_ctx, 65_536);
        assert_eq!(plan_qwen4_ctx(4, Some(32_768), never, || Ok(65_536)).unwrap().slot_ctx, 32_768);
        assert!(plan_qwen4_ctx(4, Some(2_048), never, || Ok(65_536)).is_err());
        assert!(plan_qwen4_ctx(5, None, never, || Ok(65_536)).is_err());
        assert!(plan_qwen4_ctx(2, None, never, || Err("VRAM 부족".into())).is_err());
    }

    #[test]
    fn reset_slot_isolates_other_slots() {
        let mut t = Qwen4Slots::new(4).unwrap();
        for _ in 0..3 {
            t.acquire().unwrap();
        }
        for id in 0..3 {
            let s = t.get_mut(id).unwrap();
            s.tokens = vec![id as u32; 5];
            s.committed_len = 10 + id;
            s.ctx_pending = id;
            s.stops = vec![format!("stop{id}")];
        }
        let before0 = t.get(0).unwrap().clone();
        let before2 = t.get(2).unwrap().clone();
        t.reset_slot(1).unwrap();
        assert_eq!(t.get(1).unwrap(), &Qwen4SlotState::default());
        assert_eq!(t.get(0).unwrap(), &before0);
        assert_eq!(t.get(2).unwrap(), &before2);
        assert_eq!(t.active_ids(), vec![0, 2]);
        assert_eq!(t.acquire(), Some(1), "리셋된 칸을 재사용");
        assert!(t.reset_slot(4).is_err());
        assert!(Qwen4Slots::new(0).is_err() && Qwen4Slots::new(5).is_err());
    }

    #[test]
    fn batch_contract_requires_flush_and_resyncs_on_leave() {
        let mut s = Qwen4SlotState { active: true, tokens: vec![1, 2, 3], committed_len: 2, pos: 2, ..Default::default() };
        s.ctx_pending = 3;
        assert!(s.enter_batch().is_err(), "미반영 탭이 있으면 배치 진입 거부");
        s.ctx_pending = 0;
        s.enter_batch().unwrap();
        s.commit_batch_token(9);
        s.commit_batch_token(8);
        assert_eq!((s.committed_len, s.pos, s.generated), (4, 4, 2));
        assert_eq!(s.tokens, vec![1, 2, 3, 9, 8]);
        s.leave_batch();
        assert_eq!((s.ctx_pending, s.ctx_sync_pos, s.drafter_stale), (0, 4, true));
    }
}
