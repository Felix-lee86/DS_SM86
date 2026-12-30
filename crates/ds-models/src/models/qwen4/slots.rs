//! Qwen4 동시성(C4) — 설정 계약(`DS_MAX_RUNNING`, `DS_SLOT_CTX`), 슬롯당 컨텍스트 자동 산정, 슬롯별 호스트 상태.
//!
//! * `DS_MAX_RUNNING`: 기본 1, 허용 1..=4(범위 밖·비숫자는 명확한 오류). 1이면 기존 단일 경로(자동 384K/256K) 그대로.
//! * `DS_SLOT_CTX`: 선택. `max_running > 1`일 때 슬롯당 컨텍스트(QSA 필수라 > 2051). 생략 시 VRAM 예산으로 자동 산정:
//!   `가중치 + 공유 예약 + n × (116 MiB + slot_ctx × 11,520 B) ≤ 가용 VRAM`을 만족하는 최대 2의 거듭제곱(4K..256K).
//! * [`Qwen4SlotState`]: 슬롯별 위치·커밋 길이·드래프터 동기화(`ctx_pending`)·샘플러·페널티·추론·정지어·활성 플래그.
//! * [`plan_qwen4_slots`] (C4-P2.5A): VRAM Near 최대화 → 가용 RAM 비례 Far Pinned RAM 확장(256K/512K/1M) → 사용자 명시 최우선.
//!   `DS_KV_FAR_RAM=0`이면 기존 VRAM 전용 결과(단독 384K/256K, 다중 64K×4 등)와 100% 같다.

use ds_core::{ReasoningEffort, SamplerConfig};
use ds_cuda::qwen4_qsa::QSA_DENSE_MAX;
pub use ds_cuda::qwen4_slots::QWEN4_MAX_SLOTS as QWEN4_MAX_RUNNING;

use super::gpu_runtime::Qwen4Penalties;

/// 슬롯 고정 상태(GDN S 60 + 링 15 + PLE 1 + QSA 원시 키 40 MiB).
pub const SLOT_FIXED_BYTES: u64 = 116 << 20;
/// 다중 슬롯 자동 산정 후보(큰 값부터). 최소 4K(QSA 활성 조건 > 2051).
pub const SLOT_CTX_CANDIDATES: [usize; 7] = [262_144, 131_072, 65_536, 32_768, 16_384, 8_192, 4_096];

/// 슬롯 컨텍스트 상한(1M).
pub const QWEN4_CTX_LIMIT: usize = 1_048_576;
/// Far로 옮길 수 있는 토큰당 바이트: FullAttn 10층 × (INT8 K+V 1,024 + 스케일 64) = 10,880 B.
pub const FAR_TOKEN_BYTES: u64 = 10_880;
/// 호스트 상주 예상치(PLE + 임베딩 ≈ 42 GiB)와 OS 안전 마진(16 GiB): Far 예산 = MemAvailable − 둘의 합.
pub const HOST_RESIDENT_BYTES: u64 = 42 << 30;
pub const OS_MARGIN_BYTES: u64 = 16 << 30;
/// Far 확장 슬롯 컨텍스트 후보(큰 값부터).
pub const FAR_CTX_CANDIDATES: [usize; 3] = [1_048_576, 524_288, 262_144];
/// VRAM Near 후보(큰 값부터, 모두 4096 배수 > QSA dense 한계).
pub const NEAR_CANDIDATES: [usize; 13] = [
    1_048_576, 524_288, 393_216, 262_144, 196_608, 131_072, 98_304, 65_536, 49_152, 32_768, 16_384, 8_192, 4_096,
];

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

/// `DS_KV_FAR_RAM` 해석: 미지정 → 활성, `0/false/off/no` → 비활성.
pub fn parse_far_ram(raw: Option<&str>) -> bool {
    !raw.map(|v| v.trim().to_ascii_lowercase())
        .is_some_and(|v| matches!(v.as_str(), "0" | "false" | "off" | "no"))
}

/// `DS_KV_RESIDENT` 해석(Near 토큰 수): 미지정·공백 → None, 양의 정수 → Some.
pub fn parse_kv_resident(raw: Option<&str>) -> Result<Option<usize>, String> {
    parse_slot_ctx(raw).map_err(|_| format!("DS_KV_RESIDENT='{}'는 양의 정수여야 한다", raw.unwrap_or("").trim()))
}

/// Near/Far KV 계획.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4KvPlan {
    pub max_running: usize,
    /// 슬롯당 컨텍스트(실행기 `max_ctx`).
    pub slot_ctx: usize,
    /// VRAM 상주 KV 토큰 수(`≤ slot_ctx`).
    pub near_cap: usize,
}

impl Qwen4KvPlan {
    pub fn far_cap(&self) -> usize {
        self.slot_ctx - self.near_cap
    }

    /// 전 슬롯 Far Pinned RAM 물리 바이트(`n × far × 10,880`).
    pub fn far_bytes(&self) -> u64 {
        self.max_running as u64 * self.far_cap() as u64 * FAR_TOKEN_BYTES
    }
}

/// [`plan_qwen4_slots`] 입력. 바이트 값은 모두 단위 테스트에서 주입 가능하다.
#[derive(Debug, Clone, Copy)]
pub struct KvPlanInput {
    pub max_running: usize,
    /// 슬롯 상태용 VRAM(= 가용 − 가중치 − 공유 예약). 단독은 `fitq2_ctx`와 같이 슬롯 고정 상태가 예약에 포함된 규약.
    pub vram_avail: u64,
    /// 호스트 `/proc/meminfo` MemAvailable(바이트, 없으면 0).
    pub mem_available: u64,
    /// 요청 컨텍스트 상한(엔진 `max_context`, 1M로 다시 상한).
    pub cap: usize,
    /// 기존 VRAM 전용 산정(단독 `fitq2_ctx`/`DS_QWEN4_CTX`, 다중 `auto_slot_ctx`). Far 0일 때의 결과.
    pub base_ctx: usize,
    /// 사용자 명시 슬롯 컨텍스트(다중 `DS_SLOT_CTX`, 단독 `DS_QWEN4_CTX`).
    pub slot_ctx: Option<usize>,
    /// 사용자 명시 Near(`DS_KV_RESIDENT`).
    pub resident: Option<usize>,
    /// Far 허용(`DS_KV_FAR_RAM≠0` && INT8 KV && FITQ2).
    pub far_enabled: bool,
}

/// 슬롯 상태 VRAM 실제 할당 바이트(ds-cuda 할당 공식). 단독은 고정 상태(116 MiB)를 예약 규약상 제외한다.
pub fn slot_vram_bytes(n: usize, near: usize, ctx: usize) -> Result<u64, String> {
    let l = ds_cuda::qwen4_slots::SlotLayout::new(n, ctx, 10, 30, false)?.with_near(near)?;
    let credit = if n == 1 { l.fixed_slot_bytes() } else { 0 };
    Ok((l.total_alloc_bytes() - credit) as u64)
}

/// 능동 Near/Far 계획(단독·다중 공통).
/// 1) VRAM Near 최대화(blkk는 `slot_ctx` 전체 VRAM) 2) RAM 예산(MemAvailable − 42 GiB − 16 GiB) 안에서 Far로 256K/512K/1M 확장
/// 3) `DS_SLOT_CTX`(단독 `DS_QWEN4_CTX`)·`DS_KV_RESIDENT` 명시 최우선(한도 초과 시 오류). Far 비허용이면 기존 VRAM 전용 결과 그대로.
/// 불변량: `pos < near_cap` 동안 Far 접근 0회(커널이 위치로 분기).
pub fn plan_qwen4_slots(i: &KvPlanInput) -> Result<Qwen4KvPlan, String> {
    let n = i.max_running;
    if !(1..=QWEN4_MAX_RUNNING).contains(&n) {
        return Err(format!("max_running {n}은 1..={QWEN4_MAX_RUNNING} 범위여야 한다"));
    }
    let plan = |near: usize, ctx: usize| Qwen4KvPlan { max_running: n, slot_ctx: ctx, near_cap: near };
    let ram = if i.far_enabled { i.mem_available.saturating_sub(HOST_RESIDENT_BYTES + OS_MARGIN_BYTES) } else { 0 };
    let far = |near: usize, ctx: usize| n as u64 * (ctx - near) as u64 * FAR_TOKEN_BYTES;
    let fits = |near: usize, ctx: usize| slot_vram_bytes(n, near, ctx).is_ok_and(|b| b <= i.vram_avail);
    // 슬롯 컨텍스트 ctx에서 VRAM에 드는 최대 Near(ctx 자체 → 후보 순).
    let near_for = |ctx: usize| {
        std::iter::once(ctx)
            .chain(NEAR_CANDIDATES.into_iter().filter(|&c| c < ctx))
            .find(|&near| fits(near, ctx))
    };
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let need_ram = |near: usize, ctx: usize| -> Result<(), String> {
        let need = far(near, ctx);
        if need == 0 || need <= ram {
            return Ok(());
        }
        Err(if i.far_enabled {
            format!(
                "Far RAM 부족: {n}슬롯 × (slot_ctx {ctx} − near {near}) = {:.2} GiB > 허용 {:.2} GiB                  (MemAvailable − PLE/임베딩 42 GiB − OS 16 GiB)",
                gib(need),
                gib(ram)
            )
        } else {
            format!("slot_ctx {ctx} > near {near}에는 Far RAM이 필요하다(DS_KV_FAR_RAM=0·FP16 KV·비FITQ2에서는 불가)")
        })
    };
    match (i.slot_ctx, i.resident) {
        (Some(ctx), Some(near)) => {
            if near > ctx {
                return Err(format!("DS_KV_RESIDENT {near} > 슬롯 컨텍스트 {ctx}"));
            }
            slot_vram_bytes(n, near, ctx)?;
            if !fits(near, ctx) {
                return Err(format!(
                    "VRAM 부족: near {near} + blkk {ctx} × {n}슬롯 = {} MiB > 가용 {} MiB",
                    slot_vram_bytes(n, near, ctx)? >> 20,
                    i.vram_avail >> 20
                ));
            }
            need_ram(near, ctx)?;
            Ok(plan(near, ctx))
        }
        (Some(ctx), None) => {
            if !i.far_enabled {
                return Ok(plan(ctx, ctx)); // 기존 동작: 명시 ctx 전량 VRAM
            }
            let near = near_for(ctx).ok_or_else(|| format!("VRAM 부족: slot_ctx {ctx}의 blkk + 최소 Near도 들지 않는다"))?;
            need_ram(near, ctx)?;
            Ok(plan(near, ctx))
        }
        (None, Some(near)) => {
            slot_vram_bytes(n, near, near)?;
            if !fits(near, near) {
                return Err(format!("VRAM 부족: DS_KV_RESIDENT {near} × {n}슬롯이 가용 {} MiB에 들지 않는다", i.vram_avail >> 20));
            }
            let ctx = FAR_CTX_CANDIDATES
                .into_iter()
                .filter(|&c| c > near && c <= i.cap.min(QWEN4_CTX_LIMIT))
                .find(|&c| fits(near, c) && need_ram(near, c).is_ok())
                .unwrap_or(near);
            Ok(plan(near, ctx))
        }
        (None, None) => {
            let base = plan(i.base_ctx, i.base_ctx);
            if !i.far_enabled {
                return Ok(base);
            }
            Ok(FAR_CTX_CANDIDATES
                .into_iter()
                .filter(|&c| c > i.base_ctx && c <= i.cap.min(QWEN4_CTX_LIMIT))
                .find_map(|ctx| near_for(ctx).filter(|&near| need_ram(near, ctx).is_ok()).map(|near| plan(near, ctx)))
                .unwrap_or(base))
        }
    }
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

    const GIB: u64 = 1 << 30;
    /// 24GB(가용 23,847 MiB) 슬롯 상태 VRAM = 가용 − 공유 예약 3,200 MiB − 가중치.
    const V375: u64 = (23_847 - 3_200) * MIB - W375;
    const V175: u64 = (23_847 - 3_200) * MIB - W175;

    fn input(n: usize, vram: u64, base: usize, mem_gib: u64) -> KvPlanInput {
        KvPlanInput {
            max_running: n,
            vram_avail: vram,
            mem_available: mem_gib * GIB,
            cap: QWEN4_CTX_LIMIT,
            base_ctx: base,
            slot_ctx: None,
            resident: None,
            far_enabled: true,
        }
    }

    /// 기존 VRAM 전용 산정(단독 fitq2_ctx 24GB: 3.75 → 384K, 1.75 → 1M / 다중 auto_slot_ctx).
    fn base(n: usize, w: u64) -> usize {
        match (n, w == W375) {
            (1, true) => 393_216,
            (1, false) => 1_048_576,
            _ => auto_slot_ctx(23_847, w, 3_200, n, QWEN4_CTX_LIMIT, false).unwrap(),
        }
    }

    #[test]
    fn far_plan_matrix_mem_x_running_x_bpw() {
        const K: usize = 1024;
        // (near, slot_ctx) — MemAvailable 32/64/72/88/110 GiB. Far 예산 = Mem − 58 GiB(0/6/14/30/52).
        let want: [[[(usize, usize); 5]; 4]; 2] = [
            [
                [(384 * K, 384 * K), (384 * K, 512 * K), (384 * K, 1024 * K), (384 * K, 1024 * K), (384 * K, 1024 * K)],
                [(128 * K, 128 * K), (192 * K, 256 * K), (128 * K, 512 * K), (128 * K, 1024 * K), (128 * K, 1024 * K)],
                [(128 * K, 128 * K), (96 * K, 256 * K), (96 * K, 512 * K), (64 * K, 1024 * K), (64 * K, 1024 * K)],
                [(64 * K, 64 * K), (64 * K, 64 * K), (64 * K, 256 * K), (64 * K, 512 * K), (32 * K, 1024 * K)],
            ],
            [
                [(1024 * K, 1024 * K); 5],
                [(512 * K, 512 * K), (512 * K, 512 * K), (512 * K, 1024 * K), (512 * K, 1024 * K), (512 * K, 1024 * K)],
                [(256 * K, 256 * K), (256 * K, 256 * K), (256 * K, 512 * K), (256 * K, 1024 * K), (256 * K, 1024 * K)],
                [(256 * K, 256 * K), (256 * K, 256 * K), (256 * K, 512 * K), (256 * K, 512 * K), (192 * K, 1024 * K)],
            ],
        ];
        for (wi, (w, vram)) in [(W375, V375), (W175, V175)].into_iter().enumerate() {
            for n in 1..=4 {
                for (gi, g) in [32u64, 64, 72, 88, 110].into_iter().enumerate() {
                    let p = plan_qwen4_slots(&input(n, vram, base(n, w), g)).unwrap();
                    assert_eq!((p.near_cap, p.slot_ctx), want[wi][n - 1][gi], "w={wi} n={n} mem={g}G");
                    // 물리 바이트 불변량: Far = n × far × 10,880 ≤ RAM 예산, 슬롯 상태 VRAM ≤ 가용.
                    assert_eq!(p.far_bytes(), n as u64 * p.far_cap() as u64 * 10_880);
                    assert!(p.far_bytes() <= (g * GIB).saturating_sub(58 * GIB));
                    assert!(slot_vram_bytes(n, p.near_cap, p.slot_ctx).unwrap() <= vram);
                    assert!(p.near_cap <= p.slot_ctx && p.slot_ctx <= QWEN4_CTX_LIMIT);
                }
            }
        }
        // 3.75bpw 단독 1M = Near 384K VRAM + Far 640K(6.64 GiB) — Near는 blkk 1M(640 MiB) 포함 VRAM 최대.
        let p = plan_qwen4_slots(&input(1, V375, 393_216, 72)).unwrap();
        assert_eq!(p.far_bytes(), 655_360 * 10_880);
        assert!(slot_vram_bytes(1, 524_288, 1_048_576).unwrap() > V375, "Near 512K는 VRAM 초과");
        // 4슬롯 1M: Near 32K, Far 4 × 992K = 41.2 GiB.
        assert_eq!(plan_qwen4_slots(&input(4, V375, 65_536, 110)).unwrap().far_bytes(), 4 * 1_015_808 * 10_880);
    }

    #[test]
    fn far_disabled_is_legacy_vram_only() {
        for (w, vram) in [(W375, V375), (W175, V175)] {
            for n in 1..=4 {
                for g in [32u64, 110] {
                    let p = plan_qwen4_slots(&KvPlanInput { far_enabled: false, ..input(n, vram, base(n, w), g) }).unwrap();
                    assert_eq!((p.near_cap, p.slot_ctx, p.far_bytes()), (base(n, w), base(n, w), 0), "n={n}");
                }
            }
        }
        // 명시 ctx도 Far 비허용이면 기존처럼 전량 VRAM(검사 없음 = 기존 동작).
        let p = plan_qwen4_slots(&KvPlanInput { far_enabled: false, slot_ctx: Some(32_768), ..input(4, V375, 65_536, 110) });
        assert_eq!(p.unwrap().near_cap, 32_768);
        assert!(parse_far_ram(None) && parse_far_ram(Some("1")) && parse_far_ram(Some(" ")));
        for off in ["0", " off ", "FALSE", "no"] {
            assert!(!parse_far_ram(Some(off)), "{off}");
        }
    }

    #[test]
    fn user_overrides_take_priority_with_clear_errors() {
        let i = input(4, V375, 65_536, 110);
        // DS_SLOT_CTX만: Near 자동 최대 + Far.
        let p = plan_qwen4_slots(&KvPlanInput { slot_ctx: Some(262_144), ..i }).unwrap();
        assert_eq!((p.near_cap, p.slot_ctx), (65_536, 262_144));
        // DS_KV_RESIDENT만: Near 고정, slot_ctx 자동 Far 확장.
        let p = plan_qwen4_slots(&KvPlanInput { resident: Some(32_768), ..i }).unwrap();
        assert_eq!((p.near_cap, p.slot_ctx), (32_768, 1_048_576));
        let p = plan_qwen4_slots(&KvPlanInput { resident: Some(32_768), mem_available: 64 * GIB, ..i }).unwrap();
        assert_eq!(p.slot_ctx, 32_768, "RAM 6 GiB로는 256K×4 Far(9.30 GiB) 불가 → Near 전용");
        // 둘 다 명시: 그대로 + 한도 검사.
        let p = plan_qwen4_slots(&KvPlanInput { slot_ctx: Some(524_288), resident: Some(16_384), ..i }).unwrap();
        assert_eq!((p.near_cap, p.slot_ctx), (16_384, 524_288));
        let e = plan_qwen4_slots(&KvPlanInput { slot_ctx: Some(1_048_576), resident: Some(65_536), ..i }).unwrap_err();
        assert!(e.contains("VRAM 부족"), "{e}");
        let e = plan_qwen4_slots(&KvPlanInput { slot_ctx: Some(1_048_576), mem_available: 72 * GIB, ..i }).unwrap_err();
        assert!(e.contains("Far RAM 부족"), "{e}");
        let e = plan_qwen4_slots(&KvPlanInput { slot_ctx: Some(262_144), resident: Some(65_536), far_enabled: false, ..i })
            .unwrap_err();
        assert!(e.contains("DS_KV_FAR_RAM=0"), "{e}");
        assert!(plan_qwen4_slots(&KvPlanInput { slot_ctx: Some(65_536), resident: Some(131_072), ..i }).is_err());
        assert!(plan_qwen4_slots(&KvPlanInput { slot_ctx: Some(262_144), resident: Some(65_537), ..i }).is_err(), "Far Near는 4 배수");
        assert!(plan_qwen4_slots(&KvPlanInput { resident: Some(262_144), ..i }).is_err(), "Near 256K×4 VRAM 초과");
        // 요청 상한(cap) 준수 + MemAvailable 파서 공유(ds-cuda).
        let p = plan_qwen4_slots(&KvPlanInput { cap: 524_288, ..input(1, V375, 393_216, 110) }).unwrap();
        assert_eq!(p.slot_ctx, 524_288);
        assert_eq!(ds_cuda::muse_slots::mem_available_bytes("MemAvailable:  115343360 kB"), 110 * GIB);
        assert_eq!(parse_kv_resident(Some("65536")), Ok(Some(65_536)));
        assert!(parse_kv_resident(Some("x")).is_err() && parse_kv_resident(Some("0")).is_err());
        assert!(plan_qwen4_slots(&input(5, V375, 65_536, 110)).is_err());
    }
}
