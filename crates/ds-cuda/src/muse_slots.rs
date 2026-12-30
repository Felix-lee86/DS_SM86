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

// ===== [C4-P26-2A] 다중 슬롯 배치 Spec(B×K ≤ 16) 패킹·커밋 계획 =====

/// 배치 Spec 메타 i32[48]: `[0..16)` abs_pos[r], `[16..32)` slot[r], `[32..48)` k[r](슬롯 내 순번).
/// 앞 16워드가 위치라 RoPE 테이블 커널(`positions[row]`)이 그대로 쓴다(`attn_mma_i8_batch_spec_kernel`과 같은 ABI).
pub const BATCH_SPEC_META_I32: usize = 48;
pub const BS_POS: usize = 0;
pub const BS_SLOT: usize = 16;
pub const BS_K: usize = 32;
/// 검증창 상한(`ATTN_SPLITKV_MAX_ROWS` = m16 융합 MMA 1회 가중치 읽기 상한).
pub const BATCH_SPEC_MAX_ROWS: usize = 16;

/// 활성 슬롯 수 `B`별 슬롯당 행 수 `K`(루트 1 + 드래프트 K-1): B=2→8(M16), 3→5(M15), 4→4(M16). B=1은 기존 단독 경로.
pub const fn batch_spec_k(b: usize) -> Option<usize> {
    match b {
        2 => Some(8),
        3 => Some(5),
        4 => Some(4),
        _ => None,
    }
}

/// 배치 Spec 슬롯 1개: 확정 길이 `base_pos`(= 루트 토큰의 절대 위치).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecSlot {
    pub slot: usize,
    pub base_pos: usize,
}

/// 슬롯 `b`의 행 `[b*K, (b+1)*K)` = 위치 `base_pos + 0..K`. 슬롯 중복·범위·`B*K>16`은 오류.
pub fn encode_batch_spec_meta(
    slots: &[SpecSlot],
    k: usize,
    n_slots: usize,
    slot_ctx: usize,
) -> Result<[i32; BATCH_SPEC_META_I32], String> {
    let b = slots.len();
    if b == 0 || b > n_slots.min(MUSE_MAX_SLOTS) || k == 0 || b * k > BATCH_SPEC_MAX_ROWS {
        return Err(format!("배치 Spec 형상 오류: B={b}, K={k} (B≤{}, B×K≤16)", n_slots.min(MUSE_MAX_SLOTS)));
    }
    let mut m = [0i32; BATCH_SPEC_META_I32];
    let mut seen = [false; MUSE_MAX_SLOTS];
    for (i, s) in slots.iter().enumerate() {
        if s.slot >= n_slots || std::mem::replace(&mut seen[s.slot], true) {
            return Err(format!("배치 Spec 슬롯 {} 범위 밖 또는 중복", s.slot));
        }
        if s.base_pos + k > slot_ctx {
            return Err(format!("슬롯 {} 위치 {}+{k} > 슬롯 컨텍스트 {slot_ctx}", s.slot, s.base_pos));
        }
        for j in 0..k {
            let r = i * k + j;
            m[BS_POS + r] = (s.base_pos + j) as i32;
            m[BS_SLOT + r] = s.slot as i32;
            m[BS_K + r] = j as i32;
        }
    }
    Ok(m)
}

/// 수락 커밋 1건: 스테이징 행 `scratch_row..+rows` → 슬롯 `slot`의 `start_pos..+rows`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecCommit {
    pub slot: usize,
    pub scratch_row: usize,
    pub start_pos: usize,
    pub rows: usize,
}

/// 슬롯별 수락 `acc_b ∈ [1, K]`. 거절된 뒤쪽 `K-acc_b`행은 커밋하지 않는다(스테이징이라 롤백 복사 0 B,
/// 다음 스텝이 같은 위치부터 다시 스테이징).
pub fn batch_spec_commit_plan(slots: &[SpecSlot], k: usize, accepted: &[usize]) -> Result<Vec<SpecCommit>, String> {
    if slots.len() != accepted.len() {
        return Err("수락 길이 수 ≠ 슬롯 수".into());
    }
    slots
        .iter()
        .zip(accepted)
        .enumerate()
        .map(|(i, (s, &acc))| {
            if !(1..=k).contains(&acc) {
                return Err(format!("슬롯 {} 수락 {acc} ∉ [1, {k}]", s.slot));
            }
            Ok(SpecCommit { slot: s.slot, scratch_row: i * k, start_pos: s.base_pos, rows: acc })
        })
        .collect()
}

// ===== [C4-P27-2] Unified Decode+Prefill 1-Pass(M = D + P ≤ 64) 메타·행 계획 =====

/// Unified 메타 1구역 폭: `[0..64) pos`, `[64..128) slot`, `[128..192) k`. 앞 64워드가 위치라 RoPE 테이블이 그대로 쓴다.
pub const UNIFIED_META_STRIDE: usize = 64;
pub const UNIFIED_META_I32: usize = 3 * UNIFIED_META_STRIDE;
/// 통합 패스 행 상한(m32 융합 MMA 2회 = 가중치 1회 읽기 상한, `fitq2_fused_symbols`).
pub const UNIFIED_MAX_ROWS: usize = 64;
/// DFlash2 탭 버퍼 행 수(`DFLASH_CAPTURE_ROWS`). `M` 초과 시 디코드 행은 탭, 프리필 행은 concat 경로로 나눈다.
pub const UNIFIED_TAP_ROWS: usize = crate::dflash_weights::DFLASH_CAPTURE_ROWS;

/// `DS_UNIFIED_STEP_ROWS`: `0`=기존 분리(폴백), 그 외 목표 행 수(16·32·64로 올림 정규화, 기본 [`UNIFIED_STEP_ROWS_DEFAULT`]).
/// 16은 m16 융합 MMA만 쓰는 진단용(B=1 K8 + P8).
pub const UNIFIED_STEP_ROWS_DEFAULT: usize = 64;
pub fn unified_step_rows_from(v: Option<&str>) -> usize {
    match v.map(str::trim).and_then(|s| s.parse::<usize>().ok()) {
        Some(0) => 0,
        Some(n) if n <= 16 => 16,
        Some(n) if n <= 32 => 32,
        Some(_) => 64,
        None => UNIFIED_STEP_ROWS_DEFAULT,
    }
}

/// 통합 패스의 디코드 슬롯당 행 수 `K`: DFlash2 Spec이면 B=1→8, 2→8(D=16), 3→5(D=15), AR이면 1(D=B).
/// 프리필 슬롯이 1개 있으므로 디코드 슬롯은 최대 3개.
pub const fn unified_decode_k(b: usize, spec: bool) -> Option<usize> {
    match (b, spec) {
        (1..=3, false) => Some(1),
        (1 | 2, true) => Some(8),
        (3, true) => Some(5),
        _ => None,
    }
}

/// 프리필 행 수 `P = min(target - D, remaining)`. `P < 2`(FA2 프리필 하한)면 `None`(분리 폴백).
/// `M > 32`이면 프리필 행은 concat 탭 경로(`P > 32`)를 타야 하므로 `P <= 32`인 꼬리는 `M <= 32`로 줄인다.
pub fn unified_prefill_rows(d: usize, remaining: usize, target: usize) -> Option<usize> {
    let target = target.min(UNIFIED_MAX_ROWS);
    let mut p = target.checked_sub(d)?.min(remaining);
    if d + p > UNIFIED_TAP_ROWS && p <= UNIFIED_TAP_ROWS {
        p = p.min(UNIFIED_TAP_ROWS.saturating_sub(d));
    }
    (p >= 2).then_some(p)
}

/// 통합 패스 슬롯 블록 1개: 슬롯 `slot`의 위치 `base..base+rows`(같은 슬롯 행은 연속, 인과).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnifiedBlock {
    pub slot: usize,
    pub base: usize,
    pub rows: usize,
}

/// 블록 순서대로 행을 채운다. 행 r = 슬롯 블록 시작 + k, `committed = pos - k = base`.
pub fn encode_unified_meta(
    blocks: &[UnifiedBlock],
    n_slots: usize,
    slot_ctx: usize,
) -> Result<[i32; UNIFIED_META_I32], String> {
    let m: usize = blocks.iter().map(|b| b.rows).sum();
    if blocks.is_empty() || m > UNIFIED_MAX_ROWS || blocks.len() > n_slots.min(MUSE_MAX_SLOTS) {
        return Err(format!("Unified 형상 오류: 블록 {}, M={m} (≤{UNIFIED_MAX_ROWS})", blocks.len()));
    }
    let mut meta = [0i32; UNIFIED_META_I32];
    let mut seen = [false; MUSE_MAX_SLOTS];
    let mut r = 0;
    for b in blocks {
        if b.rows == 0 || b.slot >= n_slots || std::mem::replace(&mut seen[b.slot], true) {
            return Err(format!("Unified 슬롯 {} 범위 밖·중복 또는 빈 블록", b.slot));
        }
        if b.base + b.rows > slot_ctx {
            return Err(format!("슬롯 {} 위치 {}+{} > 슬롯 컨텍스트 {slot_ctx}", b.slot, b.base, b.rows));
        }
        for k in 0..b.rows {
            meta[r] = (b.base + k) as i32;
            meta[UNIFIED_META_STRIDE + r] = b.slot as i32;
            meta[2 * UNIFIED_META_STRIDE + r] = k as i32;
            r += 1;
        }
    }
    Ok(meta)
}

/// DFlash2 슬롯 링 `[시작, 끝)` 오프셋(슬롯마다 독립 BF16 K/V 링, `DflashGpuState::swap_slot_ring`과 같은 공식).
pub const fn dflash_slot_ring_range(slot: usize) -> (u64, u64) {
    (slot as u64 * DFLASH_RING_BYTES, (slot as u64 + 1) * DFLASH_RING_BYTES)
}

#[cfg(test)]
mod batch_spec_tests {
    use super::*;

    #[test]
    fn k_table_fills_m16_window() {
        assert_eq!(batch_spec_k(1), None, "B=1은 기존 단독 M16/DDTree 경로");
        for (b, k, m) in [(2, 8, 16), (3, 5, 15), (4, 4, 16)] {
            assert_eq!(batch_spec_k(b), Some(k));
            assert_eq!(b * k, m);
            assert!(m <= BATCH_SPEC_MAX_ROWS);
        }
        assert_eq!(batch_spec_k(5), None);
    }

    #[test]
    fn meta_packs_contiguous_causal_rows_per_slot() {
        for b in 2..=4 {
            let k = batch_spec_k(b).unwrap();
            let slots: Vec<_> = (0..b).map(|i| SpecSlot { slot: b - 1 - i, base_pos: 100 * i + 7 }).collect();
            let m = encode_batch_spec_meta(&slots, k, 4, 8192).unwrap();
            for (i, s) in slots.iter().enumerate() {
                for j in 0..k {
                    let r = i * k + j;
                    assert_eq!(m[BS_POS + r] as usize, s.base_pos + j, "위치 단조 증가");
                    assert_eq!(m[BS_SLOT + r] as usize, s.slot);
                    assert_eq!(m[BS_K + r] as usize, j);
                    // 커널: committed = pos - k = base, 스테이징 첫 행 = r - k = i*K → 같은 슬롯 행만 본다.
                    assert_eq!(m[BS_POS + r] - m[BS_K + r], s.base_pos as i32);
                    assert_eq!(r - m[BS_K + r] as usize, i * k);
                }
            }
            for r in b * k..16 {
                assert_eq!((m[BS_POS + r], m[BS_SLOT + r], m[BS_K + r]), (0, 0, 0));
            }
        }
    }

    #[test]
    fn meta_rejects_bad_shapes() {
        let s = |slot, base_pos| SpecSlot { slot, base_pos };
        assert!(encode_batch_spec_meta(&[s(0, 0), s(1, 0), s(2, 0)], 8, 4, 4096).is_err(), "24행");
        assert!(encode_batch_spec_meta(&[s(0, 0), s(0, 5)], 8, 4, 4096).is_err(), "슬롯 중복");
        assert!(encode_batch_spec_meta(&[s(0, 0), s(4, 5)], 8, 4, 4096).is_err(), "슬롯 범위");
        assert!(encode_batch_spec_meta(&[s(0, 4090), s(1, 0)], 8, 4, 4096).is_err(), "컨텍스트 초과");
        assert!(encode_batch_spec_meta(&[s(0, 4088), s(1, 0)], 8, 4, 4096).is_ok());
    }

    #[test]
    fn commit_plan_only_accepted_rows_zero_rollback() {
        let slots = [SpecSlot { slot: 2, base_pos: 50 }, SpecSlot { slot: 0, base_pos: 9 }, SpecSlot { slot: 3, base_pos: 0 }];
        let p = batch_spec_commit_plan(&slots, 5, &[5, 1, 3]).unwrap();
        assert_eq!(
            p,
            vec![
                SpecCommit { slot: 2, scratch_row: 0, start_pos: 50, rows: 5 },
                SpecCommit { slot: 0, scratch_row: 5, start_pos: 9, rows: 1 },
                SpecCommit { slot: 3, scratch_row: 10, start_pos: 0, rows: 3 },
            ]
        );
        assert!(batch_spec_commit_plan(&slots, 5, &[0, 1, 1]).is_err());
        assert!(batch_spec_commit_plan(&slots, 5, &[6, 1, 1]).is_err());
        assert!(batch_spec_commit_plan(&slots, 5, &[1, 1]).is_err());
    }

    #[test]
    fn batch_spec_kernel_abi_matches_meta_and_stages_swa() {
        let cu = include_str!("../../../kernels/sm86/attn_sm86.cu");
        assert!(cu.contains(&format!("#define MUSE_BS_POS {BS_POS}")));
        assert!(cu.contains(&format!("#define MUSE_BS_SLOT {BS_SLOT}")));
        assert!(cu.contains(&format!("#define MUSE_BS_K {BS_K}")));
        assert!(cu.contains("attn_mma_i8_batch_spec_kernel"));
        let host = include_str!("muse_batch.rs");
        // 프렙은 스테이징(pos=0, capacity=rows), 링 직접 쓰기 금지(SWA 링 셀 = 창).
        let spec = host.find("MuseStepTag::PrepQ if spec").unwrap();
        let body = &host[spec..spec + 1500];
        assert!(body.contains("b.kv_scratch") && body.contains("\"muse_qkv_prep_append_kernel\""));
        assert!(host.contains("\"attn_mma_i8_batch_spec_kernel\""));
        assert_eq!(MUSE_SWA_RING_SLOT_BYTES, MUSE_NUM_SWA_LAYERS as u64 * MUSE_SWA_WINDOW as u64 * CELL);
    }

    #[test]
    fn unified_env_k_and_prefill_rows() {
        assert_eq!(unified_step_rows_from(None), UNIFIED_STEP_ROWS_DEFAULT);
        assert_eq!(unified_step_rows_from(Some(" 0 ")), 0, "0 = 기존 분리 폴백");
        assert_eq!(unified_step_rows_from(Some("32")), 32);
        assert_eq!(unified_step_rows_from(Some("17")), 32);
        assert_eq!(unified_step_rows_from(Some("8")), 16, "진단용 m16 전용");
        assert_eq!(unified_step_rows_from(Some("64")), 64);
        assert_eq!(unified_step_rows_from(Some("4096")), 64, "커널 상한 64");
        assert_eq!(unified_step_rows_from(Some("x")), UNIFIED_STEP_ROWS_DEFAULT);
        // Spec: B=1→K8, B=2→K8(D16), B=3→K5(D15). AR: D=B. 프리필 슬롯이 있으면 디코드 ≤ 3.
        assert_eq!((unified_decode_k(1, true), unified_decode_k(2, true), unified_decode_k(3, true)), (Some(8), Some(8), Some(5)));
        assert_eq!(unified_decode_k(3, false), Some(1));
        assert_eq!((unified_decode_k(0, true), unified_decode_k(4, true), unified_decode_k(4, false)), (None, None, None));
        for b in 1..=3 {
            for spec in [false, true] {
                let d = b * unified_decode_k(b, spec).unwrap();
                assert!(d <= ATTN_ROWS_FOR_TEST, "디코드 행 D={d}는 split-KV 부분합 16행 안");
            }
        }
        // 64 목표: D=15 → P=49, D=16 → P=48, 꼬리 잔여 그대로.
        assert_eq!(unified_prefill_rows(15, 4096, 64), Some(49));
        assert_eq!(unified_prefill_rows(16, 4096, 64), Some(48));
        assert_eq!(unified_prefill_rows(8, 4096, 32), Some(24));
        assert_eq!(unified_prefill_rows(16, 4096, 32), Some(16));
        assert_eq!(unified_prefill_rows(15, 40, 64), Some(40), "P>32면 concat 탭");
        assert_eq!(unified_prefill_rows(15, 30, 64), Some(17), "M>32·P≤32 꼬리는 M=32로 축소");
        assert_eq!(unified_prefill_rows(3, 1, 64), None, "P<2는 분리 폴백");
        assert_eq!(unified_prefill_rows(16, 9999, 16), None);
        for d in 1..=16 {
            for rem in 2..200 {
                for t in [32, 64] {
                    if let Some(p) = unified_prefill_rows(d, rem, t) {
                        let m = d + p;
                        assert!(p >= 2 && p <= rem && m <= t);
                        assert!(m <= UNIFIED_TAP_ROWS || p > UNIFIED_TAP_ROWS, "탭 경로 분리 불변식 d={d} rem={rem}");
                    }
                }
            }
        }
    }
    const ATTN_ROWS_FOR_TEST: usize = BATCH_SPEC_MAX_ROWS;

    #[test]
    fn unified_meta_layout_and_rejects() {
        let blocks = [
            UnifiedBlock { slot: 2, base: 100, rows: 5 },
            UnifiedBlock { slot: 0, base: 7, rows: 5 },
            UnifiedBlock { slot: 1, base: 9, rows: 5 },
            UnifiedBlock { slot: 3, base: 640, rows: 49 },
        ];
        let m = encode_unified_meta(&blocks, 4, 8192).unwrap();
        let mut r = 0;
        for b in blocks {
            for k in 0..b.rows {
                assert_eq!(m[r] as usize, b.base + k, "앞 64워드 = 위치(RoPE)");
                assert_eq!(m[UNIFIED_META_STRIDE + r] as usize, b.slot);
                assert_eq!(m[2 * UNIFIED_META_STRIDE + r] as usize, k);
                // 커널: committed = pos - k = base, 스테이징 블록 시작 = r - k.
                assert_eq!(m[r] - m[2 * UNIFIED_META_STRIDE + r], b.base as i32);
                r += 1;
            }
        }
        assert_eq!(r, 64);
        let s = |slot, base, rows| UnifiedBlock { slot, base, rows };
        assert!(encode_unified_meta(&[s(0, 0, 60), s(1, 0, 5)], 4, 4096).is_err(), "65행");
        assert!(encode_unified_meta(&[s(0, 0, 4), s(0, 9, 4)], 4, 4096).is_err(), "슬롯 중복");
        assert!(encode_unified_meta(&[s(4, 0, 4)], 4, 4096).is_err(), "슬롯 범위");
        assert!(encode_unified_meta(&[s(1, 4090, 8)], 4, 4096).is_err(), "컨텍스트 초과");
        assert!(encode_unified_meta(&[s(1, 0, 0)], 4, 4096).is_err(), "빈 블록");
        let cu = include_str!("../../../kernels/sm86/attn_sm86.cu");
        let k = cu.find("attn_mma_i8_unified_kernel").expect("커널");
        let body = &cu[k..];
        assert!(body.contains("meta[meta_stride + row]") && body.contains("meta[2 * meta_stride + row]"));
        assert!(body.contains("pos - k") && body.contains("row - k"));
    }

    #[test]
    fn dflash_slot_rings_disjoint_and_sized() {
        // 5층 × 2112셀 × 1024(8헤드×128) × K/V × BF16 = 43,253,760 B = 41.25 MiB/슬롯.
        assert_eq!(DFLASH_RING_BYTES, 5 * 2112 * 1024 * 4);
        assert_eq!(DFLASH_RING_BYTES, 43_253_760);
        for a in 0..MUSE_MAX_SLOTS {
            let (s0, e0) = dflash_slot_ring_range(a);
            assert_eq!(e0 - s0, DFLASH_RING_BYTES);
            for b in a + 1..MUSE_MAX_SLOTS {
                let (s1, e1) = dflash_slot_ring_range(b);
                assert!(e0 <= s1 || e1 <= s0, "슬롯 {a}/{b} 링 겹침");
            }
        }
    }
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
