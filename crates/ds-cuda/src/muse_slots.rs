//! Muse 슬롯별 VRAM 구간과 Zero-Copy Far 주소를 결정한다.
//! 단일 실행은 기존 계획을 쓰며, 다중 실행은 Near를 먼저 고정하고 남은 VRAM으로 Bounds를 확장한다.

use crate::muse_gpu_exec::{
    MUSE_KV_CELL_BYTES, MUSE_MAX_CONTEXT, MUSE_NUM_GLOBAL_LAYERS, MUSE_NUM_KV_HEADS, MUSE_NUM_SWA_LAYERS,
    MUSE_SWA_WINDOW, MUSE_VRAM_BUDGET_MIB,
};
pub use crate::qwen4_slots::{
    decode_batch_meta, encode_batch_meta, BatchRow, BATCH_META_I32, BM_POS, BM_ROWS, BM_SLOT,
};

/// 동시 실행 슬롯 상한(`DS_MAX_RUNNING` 허용 범위 `1..=4`).
pub const MUSE_MAX_SLOTS: usize = 4;
/// 슬롯 간 구간 정렬(바이트, 아레나 `DEVICE_ALIGN`과 같다).
pub const MUSE_SLOT_ALIGN: u64 = 256;
/// DFlash2 드래프터 층 수(드래프터 링 = 5 × 2048 셀).
pub const MUSE_DRAFTER_LAYERS: u64 = 5;
/// DFlash2의 실제 BF16 K/V 링. 5층 × 2112셀 × 8헤드 × 128차원 × K/V × 2 B.
pub const DFLASH_RING_BYTES: u64 =
    MUSE_DRAFTER_LAYERS * crate::dflash_weights::DFLASH_RING_CELLS * crate::dflash_weights::DFLASH_KV_DIM * 4;
/// 64토큰 블록 바운드의 KV 헤드당 바이트(`FA2_BLOCK_BOUND_HEAD_BYTES`).
pub const MUSE_BOUND_HEAD_BYTES: u64 = 272;
/// 블록 바운드 1블록의 토큰 수.
pub const MUSE_BOUND_BLOCK_TOKENS: usize = 64;
const CELL: u64 = MUSE_KV_CELL_BYTES as u64;
/// Global Near KV 토큰당 바이트(13층 × 544 = 7,072 B).
pub const MUSE_GLOBAL_TOKEN_BYTES: u64 = MUSE_NUM_GLOBAL_LAYERS as u64 * CELL;
/// 슬롯당 SWA 링(39층 × 2048 × 544 = 41.4375 MiB).
pub const MUSE_SWA_RING_SLOT_BYTES: u64 = MUSE_NUM_SWA_LAYERS as u64 * MUSE_SWA_WINDOW as u64 * CELL;
/// 슬롯당 드래프터 링(5층 × 2048 × 544 = 5.3125 MiB).
pub const MUSE_DRAFTER_RING_SLOT_BYTES: u64 = MUSE_DRAFTER_LAYERS * MUSE_SWA_WINDOW as u64 * CELL;
/// 다중 슬롯 최소 슬롯 컨텍스트.
pub const MUSE_SLOT_CTX_MIN: usize = 4_096;
/// 다중 슬롯 자동 산정 후보(큰 값부터, 모두 64의 배수).
pub const MUSE_SLOT_CTX_CANDIDATES: [usize; 12] = [
    262_144, 196_608, 131_072, 98_304, 65_536, 49_152, 32_768, 24_576, 16_384, 12_288, 8_192, 4_096,
];

const fn align_up(v: u64, a: u64) -> u64 {
    v.div_ceil(a) * a
}

/// 슬롯 파티션 레이아웃(슬롯 구간 내부 오프셋은 기존 단일 KV 풀과 같은 순서).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MuseSlotLayout {
    pub n_slots: usize,
    pub near_cap: usize,
    pub slot_ctx: usize,
}

impl MuseSlotLayout {
    pub fn new(n_slots: usize, slot_ctx: usize) -> Result<Self, String> {
        if n_slots == 0 || n_slots > MUSE_MAX_SLOTS {
            return Err(format!("슬롯 수 {n_slots}는 1..={MUSE_MAX_SLOTS} 범위여야 한다"));
        }
        if slot_ctx == 0 || slot_ctx % MUSE_BOUND_BLOCK_TOKENS != 0 || slot_ctx > MUSE_MAX_CONTEXT as usize {
            return Err(format!(
                "슬롯 컨텍스트 {slot_ctx}는 1..={MUSE_MAX_CONTEXT} 범위의 64 배수여야 한다(블록 바운드 단위)"
            ));
        }
        Ok(Self {
            n_slots,
            slot_ctx,
            near_cap: slot_ctx,
        })
    }

    pub fn far_cap(&self) -> usize {
        self.slot_ctx.saturating_sub(self.near_cap)
    }

    pub fn far_stride(&self) -> u64 {
        self.far_cap() as u64 * MUSE_GLOBAL_TOKEN_BYTES
    }

    pub fn far_bytes(&self) -> u64 {
        self.far_stride() * self.n_slots as u64
    }

    /// Global 1층의 Near KV 바이트(`near_cap × 544`). 배치 바운드 커널의 `near_layer_stride`.
    pub fn near_layer_bytes(&self) -> u64 {
        self.near_cap as u64 * CELL
    }

    /// 슬롯 Near KV(Global 13층) 바이트 = `near_cap × 7,072`.
    pub fn near_kv_bytes(&self) -> u64 {
        self.near_cap as u64 * MUSE_GLOBAL_TOKEN_BYTES
    }

    /// Global 1층의 블록 바운드 바이트(`(slot_ctx/64) × 2 × 272`). 배치 바운드 커널의 `bounds_layer_stride`.
    pub fn bounds_layer_bytes(&self) -> u64 {
        (self.slot_ctx / MUSE_BOUND_BLOCK_TOKENS) as u64 * MUSE_NUM_KV_HEADS as u64 * MUSE_BOUND_HEAD_BYTES
    }

    /// 슬롯 블록 바운드(13층, 256 B 정렬 — `plan_muse`의 `global_bounds_bytes`와 같은 공식).
    pub fn bounds_bytes(&self) -> u64 {
        align_up(
            MUSE_NUM_GLOBAL_LAYERS as u64 * self.bounds_layer_bytes(),
            MUSE_SLOT_ALIGN,
        )
    }

    /// 슬롯 구간 내부 오프셋: Near(0) → SWA 링 → 드래프터 링 → 바운드.
    pub fn ring_off(&self) -> u64 {
        self.near_kv_bytes()
    }
    pub fn drafter_off(&self) -> u64 {
        self.ring_off() + MUSE_SWA_RING_SLOT_BYTES
    }
    pub fn bounds_off(&self) -> u64 {
        self.drafter_off() + MUSE_DRAFTER_RING_SLOT_BYTES
    }

    /// 슬롯 1개 구간의 실제 바이트.
    pub fn slot_bytes(&self) -> u64 {
        self.bounds_off() + self.bounds_bytes()
    }

    /// 슬롯 간 간격(256 B 정렬). 배치 커널의 `slot_stride` 인자.
    pub fn stride(&self) -> u64 {
        align_up(self.slot_bytes(), MUSE_SLOT_ALIGN)
    }

    /// KV 풀 총 바이트(`n_slots == 1`이면 [`Self::slot_bytes`] = 기존 단일 KV 풀 공식과 같다).
    pub fn alloc_bytes(&self) -> u64 {
        (self.n_slots as u64 - 1) * self.stride() + self.slot_bytes()
    }

    /// 슬롯 `s` 구간의 `[시작 오프셋, 끝)`(KV 풀 기준).
    pub fn range(&self, s: usize) -> Result<(u64, u64), String> {
        if s >= self.n_slots {
            return Err(format!("슬롯 {s} ≥ 슬롯 수 {}", self.n_slots));
        }
        let off = s as u64 * self.stride();
        Ok((off, off + self.slot_bytes()))
    }
}

/// 다중 슬롯 VRAM 상한: `DS_VRAM_BUDGET_MIB`(있으면) 또는 `min(23,040 MiB, 장치 총량 − 1 GiB)`.
pub fn muse_slot_budget_bytes(total_bytes: u64, env_budget_mib: Option<u64>) -> u64 {
    match env_budget_mib {
        Some(mib) => mib.saturating_mul(1 << 20).min(total_bytes),
        None => (MUSE_VRAM_BUDGET_MIB << 20).min(total_bytes.saturating_sub(1 << 30)),
    }
}

/// MemAvailable의 단위는 KiB. 항목이 없거나 손상되면 Far를 열지 않는다.
pub fn mem_available_bytes(info: &str) -> u64 {
    info.lines()
        .find_map(|line| {
            let mut parts = line.strip_prefix("MemAvailable:")?.split_whitespace();
            let kib = parts.next()?.parse::<u64>().ok()?;
            if parts.next()? != "kB" {
                return None;
            }
            kib.checked_mul(1024)
        })
        .unwrap_or(0)
}

/// 사용량·공유 스크래치를 제외한 VRAM과 호스트 가용량을 바이트 단위로 주입한다.
/// 단독 모드의 실제 로더는 기존 MusePlan을 그대로 유지한다.
pub fn plan_muse_slots(
    n: usize,
    available_vram: u64,
    mem_available: u64,
    requested: Option<usize>,
    far_enabled: bool,
) -> Result<MuseSlotLayout, String> {
    let max = MUSE_MAX_CONTEXT as usize;
    if n == 1 {
        return Ok(MuseSlotLayout {
            near_cap: max / 2,
            ..MuseSlotLayout::new(1, max)?
        });
    }
    let cap = requested.unwrap_or(max);
    MuseSlotLayout::new(n, cap)?;
    let ram = if far_enabled {
        mem_available.saturating_sub(16 << 30)
    } else {
        0
    };
    // 명시한 작은 컨텍스트가 통째로 들어가면 후보 사이의 값도 전량 Near.
    let near = requested
        .into_iter()
        .chain(MUSE_SLOT_CTX_CANDIDATES)
        .filter(|&c| c <= cap)
        .map(|c| MuseSlotLayout::new(n, c).unwrap())
        .find(|l| l.alloc_bytes() <= available_vram)
        .ok_or_else(|| {
            format!(
                "VRAM 부족: Muse {n}슬롯, 가용 {} MiB, 최소 {} 토큰",
                available_vram >> 20,
                cap.min(MUSE_SLOT_CTX_MIN)
            )
        })?;
    if let Some(slot_ctx) = requested {
        let l = MuseSlotLayout { slot_ctx, ..near };
        if l.alloc_bytes() > available_vram {
            return Err(format!(
                "DS_SLOT_CTX={cap} Bounds 포함 VRAM 부족: 필요 {} B, 가용 {available_vram} B",
                l.alloc_bytes()
            ));
        }
        if l.far_bytes() > ram {
            return Err(format!(
                "DS_SLOT_CTX={cap} Far RAM 부족: 필요 {} B, 허용 {ram} B (DS_KV_FAR_RAM, 16 GiB 예약)",
                l.far_bytes()
            ));
        }
        return Ok(l);
    }
    Ok([max, max / 2]
        .into_iter()
        .chain(MUSE_SLOT_CTX_CANDIDATES)
        .take_while(|&ctx| ctx > near.near_cap)
        .map(|slot_ctx| MuseSlotLayout { slot_ctx, ..near })
        .find(|l| l.far_bytes() <= ram && l.alloc_bytes() <= available_vram)
        .unwrap_or(near))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    fn gib(x: f64) -> u64 {
        (x * GIB as f64) as u64
    }

    #[test]
    fn slot_count_and_ctx_contract() {
        assert!(MuseSlotLayout::new(0, 131_072).is_err());
        assert!(MuseSlotLayout::new(5, 131_072).is_err());
        assert!(MuseSlotLayout::new(4, 0).is_err());
        assert!(MuseSlotLayout::new(4, 131_073).is_err(), "64 배수 아님");
        assert!(MuseSlotLayout::new(4, (MUSE_MAX_CONTEXT as usize) + 64).is_err());
        for n in 1..=4 {
            assert!(MuseSlotLayout::new(n, 131_072).is_ok());
        }
    }

    #[test]
    fn per_slot_constants_match_design() {
        assert_eq!(MUSE_GLOBAL_TOKEN_BYTES, 7_072);
        assert_eq!(MUSE_SWA_RING_SLOT_BYTES * 16, 663 * MIB, "41.4375 MiB");
        assert_eq!(MUSE_DRAFTER_RING_SLOT_BYTES * 16, 85 * MIB, "5.3125 MiB");
        let l = MuseSlotLayout::new(4, 131_072).unwrap();
        assert_eq!(l.near_kv_bytes(), 131_072 * 7_072);
        // bounds = (slot_ctx/64) × 13 × 544 (128K → 13.8 MiB)
        assert_eq!(l.bounds_bytes(), (131_072 / 64) * 13 * 544);
        assert_eq!(l.bounds_layer_bytes(), (131_072 / 64) * 544);
    }

    #[test]
    fn single_slot_equals_legacy_kv_pool_formula() {
        // n_slots = 1 → near + swa 링 + 드래프터 링 + far stage(0) + 바운드(256 정렬): 기존 muse_arena_config 공식.
        for ctx in [4_096usize, 12_288, 65_536, 131_072, 524_288, 1_048_576] {
            let l = MuseSlotLayout::new(1, ctx).unwrap();
            let near = ctx as u64 * 13 * 544;
            let ring = 2048 * 39 * 544;
            let drafter = 2048 * 5 * 544;
            let bounds = ((ctx as u64 / 64) * 13 * 2 * 272).div_ceil(256) * 256;
            assert_eq!(l.alloc_bytes(), near + ring + drafter + bounds);
            assert_eq!(l.range(0).unwrap(), (0, l.alloc_bytes()));
        }
    }

    #[test]
    fn four_slot_partitions_never_overlap_and_stay_in_bounds() {
        for ctx in [4_096usize, 12_288, 16_384, 24_576, 65_536, 131_072, 196_608] {
            for n in 1..=4 {
                let l = MuseSlotLayout::new(n, ctx).unwrap();
                let mut prev_end = 0u64;
                for s in 0..n {
                    let (lo, hi) = l.range(s).unwrap();
                    assert_eq!(lo % MUSE_SLOT_ALIGN, 0, "슬롯 {s} 정렬");
                    assert!(lo >= prev_end, "슬롯 {s} 겹침");
                    assert_eq!(hi - lo, l.slot_bytes());
                    assert!(hi <= l.alloc_bytes());
                    // 부분 구간 경계: Near < 링 < 드래프터 < 바운드 < 슬롯 끝(모두 256 정렬).
                    for off in [l.ring_off(), l.drafter_off(), l.bounds_off()] {
                        assert_eq!(off % MUSE_SLOT_ALIGN, 0);
                    }
                    assert!(l.ring_off() < l.drafter_off() && l.drafter_off() < l.bounds_off());
                    assert!(l.bounds_off() < l.slot_bytes());
                    prev_end = hi;
                }
                assert_eq!(prev_end, l.alloc_bytes(), "마지막 슬롯이 KV 풀 끝과 일치");
                assert!(l.range(n).is_err());
            }
        }
    }

    #[test]
    fn kernel_addresses_stay_inside_their_slot() {
        // 커널 주소 = 슬롯 시작 + 부분 오프셋 + 층·위치 오프셋 → 마지막 층·마지막 위치의 마지막 바이트도 자기 구간 안.
        let l = MuseSlotLayout::new(4, 131_072).unwrap();
        let (ctx, cell) = (l.slot_ctx as u64, CELL);
        for s in 0..4 {
            let (lo, hi) = l.range(s).unwrap();
            // Global Near: 층 12, 위치 ctx−1 셀의 끝(= 링 시작 직전).
            let near_last = lo + 12 * l.near_layer_bytes() + (ctx - 1) * cell + cell - 1;
            assert!(near_last < lo + l.ring_off());
            // SWA 링: 층 38, 링 칸 2047.
            let ring_last = lo + l.ring_off() + 38 * 2048 * cell + 2047 * cell + cell - 1;
            assert!(ring_last < lo + l.drafter_off());
            // 바운드: 층 12, 블록 ctx/64−1, 헤드 1, 272 B.
            let blocks = ctx / 64;
            let b_last = lo + l.bounds_off() + 12 * l.bounds_layer_bytes() + ((blocks - 1) * 2 + 1) * 272 + 271;
            assert!(b_last < hi);
        }
    }

    #[test]
    fn budget_128k_x4_matches_design_total() {
        // 설계 21.48 GiB: 가중치 15.79 + 공유(워크스페이스 1.33 + 검증창 0.11 + 예약 0.5) + 4 × 128K 슬롯.
        let l = MuseSlotLayout::new(4, 131_072).unwrap();
        let total = gib(15.79) + gib(1.33) + gib(0.11) + gib(0.5) + l.alloc_bytes();
        let t = total as f64 / GIB as f64;
        assert!((21.3..=21.6).contains(&t), "128K×4 총 {t:.3} GiB");
        // 192K × 4는 23 GiB 게이트 초과.
        let l192 = MuseSlotLayout::new(4, 196_608).unwrap();
        assert!(gib(15.79) + gib(1.94) + l192.alloc_bytes() > (MUSE_VRAM_BUDGET_MIB << 20));
    }

    #[test]
    fn injected_ram_matrix() {
        let vram = muse_slot_budget_bytes(24 * GIB, None) - gib(15.79) - gib(1.94);
        for n in 1..=4 {
            let near = [0, 524288, 262144, 196608, 131072][n];
            for g in [16, 32, 48, 100] {
                let l = plan_muse_slots(n, vram, g * GIB, None, true).unwrap();
                let ctx = match (n, g) {
                    (1, _) => 1048576,
                    (_, 16) => near,
                    (3 | 4, 32) => 524288,
                    _ => 1048576,
                };
                assert_eq!(
                    (l.near_cap, l.slot_ctx, l.far_bytes()),
                    (near, ctx, (ctx - near) as u64 * n as u64 * 7072),
                    "{n}슬롯 {g}GiB"
                );
            }
        }
        assert_eq!(
            mem_available_bytes("MemFree: 1 kB\nMemAvailable:  33554432 kB"),
            32 * GIB
        );
        assert_eq!(mem_available_bytes("MemAvailable: 42 MB"), 0);
    }

    #[test]
    fn vram_limits_and_overrides() {
        let v = |g| muse_slot_budget_bytes(g * GIB, None).saturating_sub(gib(13.19 + 0.98));
        let small = plan_muse_slots(4, v(16), 16 * GIB, None, true).unwrap();
        assert!((12288..=24576).contains(&small.near_cap));
        assert!(plan_muse_slots(4, v(12), 100 * GIB, None, true)
            .unwrap_err()
            .contains("VRAM 부족"));
        let vram = gib(4.77);
        let off = plan_muse_slots(4, vram, 100 * GIB, None, false).unwrap();
        assert_eq!((off.near_cap, off.far_bytes()), (131072, 0));
        assert!(plan_muse_slots(4, vram, 100 * GIB, Some(524288), false).is_err());
        assert_eq!(plan_muse_slots(4, vram, 0, Some(65536), false).unwrap().near_cap, 65536);
        let l = plan_muse_slots(4, vram, 100 * GIB, Some(524288), true).unwrap();
        let required = 16 * GIB + l.far_bytes();
        assert_eq!(plan_muse_slots(4, vram, required, Some(524288), true), Ok(l));
        assert!(plan_muse_slots(4, vram, required - 1, Some(524288), true).is_err());
        assert!(plan_muse_slots(4, off.alloc_bytes(), 100 * GIB, Some(524288), true).is_err());
        assert_eq!(plan_muse_slots(4, off.alloc_bytes(), 100 * GIB, None, true), Ok(off));
        assert!(plan_muse_slots(5, vram, 0, None, true).is_err());
    }

    #[test]
    fn real_dflash_ring_planes_do_not_overlap() {
        use crate::dflash_weights::{DflashScratchLayout, DflashShapeSpec};
        let d = DflashScratchLayout::for_shape(&DflashShapeSpec::default()).unwrap();
        let plane = d.ring_layer_bytes * MUSE_DRAFTER_LAYERS;
        assert_eq!(d.ring_k + plane, d.ring_v);
        assert_eq!(d.ring_v + plane, d.ring_k + DFLASH_RING_BYTES);
        assert_eq!(DFLASH_RING_BYTES, 41 * MIB + MIB / 4);
        assert!(d.ring_v + plane + 3 * DFLASH_RING_BYTES <= d.total_bytes + 3 * DFLASH_RING_BYTES);
    }

    #[test]
    fn far_slot_and_layer_boundaries() {
        let l = plan_muse_slots(4, gib(4.77), 48 * GIB, None, true).unwrap();
        for s in 0..4 {
            let (lo, hi) = l.range(s).unwrap();
            assert_eq!(lo + 13 * l.near_layer_bytes(), lo + l.ring_off());
            assert_eq!(lo + l.drafter_off() + MUSE_DRAFTER_RING_SLOT_BYTES, lo + l.bounds_off());
            assert_eq!(lo + l.bounds_off() + 13 * l.bounds_layer_bytes(), hi);
            let mut cursor = s as u64 * l.far_stride();
            for layer in 0..13 {
                let at = |p: usize| {
                    (p >= l.near_cap)
                        .then(|| s as u64 * l.far_stride() + (layer * l.far_cap() + p - l.near_cap) as u64 * CELL)
                };
                assert_eq!(at(l.near_cap - 1), None);
                assert_eq!(at(l.near_cap), Some(cursor));
                cursor = at(l.slot_ctx - 1).unwrap() + CELL;
            }
            assert_eq!(cursor, (s + 1) as u64 * l.far_stride());
            assert!(cursor <= l.far_bytes());
        }
    }

    #[test]
    fn batch_meta_reuses_qwen4_abi_with_slot_ctx_bound() {
        let rows = [BatchRow { slot: 3, pos: 131_071 }, BatchRow { slot: 1, pos: 0 }];
        let m = encode_batch_meta(&rows, 4, 131_072).unwrap();
        assert_eq!((m[BM_POS], m[BM_POS + 1]), (131_071, 0));
        assert_eq!((m[BM_SLOT], m[BM_SLOT + 1]), (3, 1));
        assert_eq!(m[BM_ROWS], 2);
        assert_eq!(decode_batch_meta(&m), rows.to_vec());
        assert!(
            encode_batch_meta(&[BatchRow { slot: 0, pos: 131_072 }], 4, 131_072).is_err(),
            "pos ≥ slot_ctx"
        );
        assert!(encode_batch_meta(&[BatchRow { slot: 2, pos: 1 }, BatchRow { slot: 2, pos: 5 }], 4, 1024).is_err());
    }
}
