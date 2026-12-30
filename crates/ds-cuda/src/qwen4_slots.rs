//! Qwen4 동시성(C4) — 슬롯 고정 파티션 레이아웃과 배치 메타 직렬화(CPU 전용, GPU 무관 단위 테스트 대상).
//!
//! 시퀀스 상태 버퍼(GDN S·conv 링, PLE 히스토리, FullAttn KV+스케일, M-RoPE 델타, QSA 원시/블록 키)를 버퍼 종류별로
//! `n_slots`개의 **독립 연속 구간**으로 할당한다. 종류별 메모리 = `(n_slots − 1) × stride + bytes`이므로 `n_slots == 1`이면
//! 기존 단일 할당과 바이트 단위로 같다(비회귀). 슬롯 `s`의 구간 시작 = `base + s × stride`(`stride` = 256 B 정렬).
//! 배치 AR 커널은 행별 `(pos[row], slot[row])` 메타([`encode_batch_meta`])로 각 슬롯 구간에 독립 접근한다.
//!
//! **Far Pinned RAM KV(C4-P2.5A)**: FullAttn KV(Kq/Ks/Vq/Vs)는 위치 `pos < near_cap`만 VRAM에 두고, `near_cap..slot_ctx`는
//! 슬롯별 Pinned RAM 아레나(`[Kq na·far·512][Ks na·far·32][Vq][Vs]`, 토큰당 10,880 B)에 Zero-Copy로 둔다.
//! QSA 블록 키(blkk)는 `slot_ctx` 전체가 VRAM 상주다. `near_cap == slot_ctx`(Far 0)이면 기존 레이아웃과 바이트 동일.

use crate::qwen4_gpu_exec::{GDN_RING_SLOTS, KV_SCALE_BYTES, KV_TOK_BYTES, PLE_HIST_SLOTS, WIDE};
use crate::qwen4_qsa::{QSA_DENSE_MAX, QSA_IKC_RING};

/// 동시 실행 슬롯 상한(`DS_MAX_RUNNING` 허용 범위 `1..=4`).
pub const QWEN4_MAX_SLOTS: usize = 4;
/// 슬롯 간 구간 정렬(바이트).
pub const SLOT_ALIGN: usize = 256;
/// M-RoPE 디코드 델타(`i32` 1개)의 슬롯당 바이트(기존 단일 할당 16 B와 동일).
pub const SLOT_ROPE_BYTES: usize = 16;
/// 배치 메타 `i32` 개수: `[0..4) pos`, `[4..8) slot`, `[8..12) pbase = pos − row`, `[12] rows`, `[13..16) 0`.
pub const BATCH_META_I32: usize = 16;
pub const BM_POS: usize = 0;
pub const BM_SLOT: usize = 4;
pub const BM_PBASE: usize = 8;
pub const BM_ROWS: usize = 12;

/// 슬롯별로 분리되는 시퀀스 상태 버퍼 종류.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SlotBuf {
    GdnS,
    GdnRing,
    PleHist,
    Kq,
    Ks,
    Vq,
    Vs,
    RopeDelta,
    QsaIdxk,
    QsaBlkk,
}

impl SlotBuf {
    pub const ALL: [SlotBuf; 10] = [
        SlotBuf::GdnS,
        SlotBuf::GdnRing,
        SlotBuf::PleHist,
        SlotBuf::Kq,
        SlotBuf::Ks,
        SlotBuf::Vq,
        SlotBuf::Vs,
        SlotBuf::RopeDelta,
        SlotBuf::QsaIdxk,
        SlotBuf::QsaBlkk,
    ];
}

/// QSA 블록 키 행 간격(= `ctx/4 + 1`을 8의 배수로 올림, `QsaState`와 동일 공식).
pub fn qsa_blkk_stride(ctx: usize) -> usize {
    (ctx / 4 + 1).next_multiple_of(8)
}

/// 슬롯 파티션 레이아웃(버퍼 종류별 슬롯당 바이트·간격).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotLayout {
    pub n_slots: usize,
    /// 슬롯당 최대 컨텍스트(= 실행기 `max_ctx`).
    pub slot_ctx: usize,
    /// FullAttn 층 수(Qwen4 = 10).
    pub na: usize,
    /// GDN 층 수(Qwen4 = 30).
    pub ng: usize,
    /// 두 번째 PP 구간은 PLE 히스토리를 갖지 않는다.
    pub(crate) has_ple: bool,
    pub kv_fp16: bool,
    /// VRAM 상주 KV 토큰 수(`≤ slot_ctx`). 나머지 `slot_ctx − near_cap`은 Far Pinned RAM.
    pub near_cap: usize,
}

/// Far 아레나 4구간(층 우선, Near와 같은 위치 레이아웃).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FarPart {
    Kq,
    Ks,
    Vq,
    Vs,
}

impl SlotLayout {
    pub fn new(n_slots: usize, slot_ctx: usize, na: usize, ng: usize, kv_fp16: bool) -> Result<Self, String> {
        if n_slots == 0 || n_slots > QWEN4_MAX_SLOTS {
            return Err(format!("슬롯 수 {n_slots}는 1..={QWEN4_MAX_SLOTS} 범위여야 한다"));
        }
        if slot_ctx == 0 {
            return Err("슬롯 컨텍스트는 1 이상이어야 한다".into());
        }
        Ok(Self { n_slots, slot_ctx, na, ng, has_ple: true, kv_fp16, near_cap: slot_ctx })
    }

    /// VRAM Near 상한을 `near_cap`으로 줄인다(나머지는 Far). Far는 INT8 KV + QSA 활성(`near_cap > 2051`)에서만 허용.
    pub fn with_near(self, near_cap: usize) -> Result<Self, String> {
        if near_cap == self.slot_ctx {
            return Ok(self);
        }
        if near_cap > self.slot_ctx || near_cap <= QSA_DENSE_MAX || near_cap % 4 != 0 {
            return Err(format!(
                "near_cap {near_cap}은 {}..{} 범위의 4 배수여야 한다(QSA dense 구간은 Near 상주)",
                QSA_DENSE_MAX + 1,
                self.slot_ctx
            ));
        }
        if self.kv_fp16 {
            return Err("Far Pinned RAM KV는 INT8 KV 전용이다(DS_KV_DTYPE=int8)".into());
        }
        Ok(Self { near_cap, ..self })
    }

    /// Far(Pinned RAM) 토큰 수.
    pub fn far_cap(&self) -> usize {
        self.slot_ctx - self.near_cap
    }

    /// Far 1구간(층 전체) 바이트: K/V 코드 `na·far·512`, 스케일 `na·far·32`.
    pub fn far_part_bytes(&self, p: FarPart) -> usize {
        let per = match p {
            FarPart::Kq | FarPart::Vq => KV_TOK_BYTES,
            FarPart::Ks | FarPart::Vs => KV_SCALE_BYTES,
        };
        self.na * self.far_cap() * per
    }

    /// 슬롯 Far 아레나 안의 구간 시작 오프셋(Kq → Ks → Vq → Vs).
    pub fn far_part_off(&self, p: FarPart) -> usize {
        let kq = self.far_part_bytes(FarPart::Kq);
        let ks = self.far_part_bytes(FarPart::Ks);
        match p {
            FarPart::Kq => 0,
            FarPart::Ks => kq,
            FarPart::Vq => kq + ks,
            FarPart::Vs => 2 * kq + ks,
        }
    }

    /// 슬롯 1개의 Far 실제 바이트(= `far_cap × na × 1,088`, Qwen4 10층 = 토큰당 10,880 B).
    pub fn far_slot_bytes(&self) -> usize {
        2 * (self.far_part_bytes(FarPart::Kq) + self.far_part_bytes(FarPart::Ks))
    }

    /// 슬롯 간 Far 간격(256 B 정렬). 배치 Far 커널의 `far_stride` 인자.
    pub fn far_stride(&self) -> usize {
        self.far_slot_bytes().next_multiple_of(SLOT_ALIGN)
    }

    /// 전 슬롯 Far Pinned RAM 총 바이트(Far 0이면 0).
    pub fn far_alloc_bytes(&self) -> usize {
        if self.far_cap() == 0 {
            return 0;
        }
        (self.n_slots - 1) * self.far_stride() + self.far_slot_bytes()
    }

    /// 슬롯 `s` Far 구간의 `[시작, 끝)`(Far 아레나 기준).
    pub fn far_range(&self, s: usize) -> Result<(usize, usize), String> {
        if s >= self.n_slots {
            return Err(format!("슬롯 {s} ≥ 슬롯 수 {}", self.n_slots));
        }
        let off = s * self.far_stride();
        Ok((off, off + self.far_slot_bytes()))
    }

    /// Far 가상 기저(커널 인자): `층 ai 구간 시작 − near_cap × 토큰 바이트`. 커널은 `t ≥ near_cap`일 때
    /// 기존 Near 산식 `base + t × 토큰 바이트`를 그대로 써서 Far 주소 `구간 + (t − near_cap) × 토큰 바이트`에 닿는다.
    pub fn far_virtual(&self, far_slot_base: u64, ai: usize, p: FarPart) -> u64 {
        let per = match p {
            FarPart::Kq | FarPart::Vq => KV_TOK_BYTES,
            FarPart::Ks | FarPart::Vs => KV_SCALE_BYTES,
        } as u64;
        let layer = far_slot_base + self.far_part_off(p) as u64 + (ai * self.far_cap()) as u64 * per;
        layer.wrapping_sub(self.near_cap as u64 * per)
    }

    /// 공유 Prefix 스냅샷 세그먼트(슬롯 `s`, 길이 `len ≤ near_cap`, 4 배수): `(버퍼 종류, 종류별 할당 기준 오프셋, 바이트)`.
    /// FullAttn Near KV `[0, len)` 10층 × 4 + QSA 완성 블록 키 `len/4`행 × 10층 + 슬롯 고정 상태(GDN S·링, PLE, QSA 원시 키, RoPE 델타).
    pub fn prefix_segments(&self, s: usize, len: usize) -> Result<Vec<(SlotBuf, usize, usize)>, String> {
        if len == 0 || len > self.near_cap || len % 4 != 0 {
            return Err(format!("프리픽스 길이 {len}은 1..={} 범위의 4 배수여야 한다(Near 상주)", self.near_cap));
        }
        let kvb = if self.kv_fp16 { 2 } else { 1 };
        let mut v = Vec::with_capacity(5 * self.na + 5);
        for ai in 0..self.na {
            for (b, per) in [
                (SlotBuf::Kq, KV_TOK_BYTES * kvb),
                (SlotBuf::Ks, KV_SCALE_BYTES),
                (SlotBuf::Vq, KV_TOK_BYTES * kvb),
                (SlotBuf::Vs, KV_SCALE_BYTES),
            ] {
                v.push((b, self.range(b, s)?.0 + ai * self.near_cap * per, len * per));
            }
            if self.qsa() {
                let row = 128 * 2;
                let st = qsa_blkk_stride(self.slot_ctx);
                v.push((SlotBuf::QsaBlkk, self.range(SlotBuf::QsaBlkk, s)?.0 + ai * st * row, len / 4 * row));
            }
        }
        for b in [SlotBuf::GdnS, SlotBuf::GdnRing, SlotBuf::PleHist, SlotBuf::QsaIdxk, SlotBuf::RopeDelta] {
            if self.bytes(b) > 0 {
                v.push((b, self.range(b, s)?.0, self.bytes(b)));
            }
        }
        Ok(v)
    }

    /// QSA 인덱서 활성 여부(`slot_ctx > 2051`, 실행기와 동일 조건).
    pub fn qsa(&self) -> bool {
        self.slot_ctx > QSA_DENSE_MAX
    }

    /// 슬롯 1개 구간의 실제 바이트(기존 단일 할당 공식 그대로). QSA 비활성이면 QSA 버퍼는 0.
    pub fn bytes(&self, b: SlotBuf) -> usize {
        let kvb = if self.kv_fp16 { 2 } else { 1 };
        let (na, ng, ctx) = (self.na, self.ng, self.slot_ctx);
        match b {
            SlotBuf::GdnS => ng * 32 * 16384 * 4,
            SlotBuf::GdnRing => ng * GDN_RING_SLOTS * WIDE * 4,
            SlotBuf::PleHist => usize::from(self.has_ple) * PLE_HIST_SLOTS * WIDE * 4,
            SlotBuf::Kq | SlotBuf::Vq => na * self.near_cap * KV_TOK_BYTES * kvb,
            SlotBuf::Ks | SlotBuf::Vs => na * self.near_cap * KV_SCALE_BYTES,
            SlotBuf::RopeDelta => SLOT_ROPE_BYTES,
            SlotBuf::QsaIdxk if self.qsa() => na * QSA_IKC_RING * 128 * 4,
            SlotBuf::QsaBlkk if self.qsa() => na * qsa_blkk_stride(ctx) * 128 * 2,
            SlotBuf::QsaIdxk | SlotBuf::QsaBlkk => 0,
        }
    }

    /// 슬롯 간 간격(256 B 정렬). 배치 커널의 `*_stride` 인자.
    pub fn stride(&self, b: SlotBuf) -> usize {
        self.bytes(b).next_multiple_of(SLOT_ALIGN)
    }

    /// 종류별 총 할당 바이트(`n_slots == 1`이면 [`Self::bytes`]와 같다 → 기존 할당과 동일).
    pub fn alloc_bytes(&self, b: SlotBuf) -> usize {
        (self.n_slots - 1) * self.stride(b) + self.bytes(b)
    }

    /// 슬롯 `s` 구간의 `[시작 오프셋, 끝)`(종류별 버퍼 기준).
    pub fn range(&self, b: SlotBuf, s: usize) -> Result<(usize, usize), String> {
        if s >= self.n_slots {
            return Err(format!("슬롯 {s} ≥ 슬롯 수 {}", self.n_slots));
        }
        let off = s * self.stride(b);
        Ok((off, off + self.bytes(b)))
    }

    /// 슬롯 1개의 고정(컨텍스트 무관) 상태 바이트: GDN S·링 + PLE + QSA 원시 키 링 + RoPE 델타.
    pub fn fixed_slot_bytes(&self) -> usize {
        [SlotBuf::GdnS, SlotBuf::GdnRing, SlotBuf::PleHist, SlotBuf::QsaIdxk, SlotBuf::RopeDelta]
            .iter()
            .map(|&b| self.bytes(b))
            .sum()
    }

    /// 슬롯 1개의 전체 상태 바이트.
    pub fn slot_bytes(&self) -> usize {
        SlotBuf::ALL.iter().map(|&b| self.bytes(b)).sum()
    }

    /// 전 슬롯 총 VRAM 할당 바이트(Far Pinned RAM 제외).
    pub fn total_alloc_bytes(&self) -> usize {
        SlotBuf::ALL.iter().map(|&b| self.alloc_bytes(b)).sum()
    }
}

/// 배치 AR 한 행: 슬롯 `slot`의 위치 `pos` 단일 토큰.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchRow {
    pub slot: usize,
    pub pos: usize,
}

/// 행별 `(pos, slot)`을 커널 메타 `i32[16]`으로 직렬화한다(행 1..=4, 슬롯 중복 금지, `pos < slot_ctx`).
pub fn encode_batch_meta(rows: &[BatchRow], n_slots: usize, slot_ctx: usize) -> Result<[i32; BATCH_META_I32], String> {
    let b = rows.len();
    if b == 0 || b > QWEN4_MAX_SLOTS || b > n_slots {
        return Err(format!("배치 행 수 {b}는 1..={} 범위여야 한다", n_slots.min(QWEN4_MAX_SLOTS)));
    }
    let mut m = [0i32; BATCH_META_I32];
    let mut seen = [false; QWEN4_MAX_SLOTS];
    for (r, row) in rows.iter().enumerate() {
        if row.slot >= n_slots {
            return Err(format!("행 {r}: 슬롯 {} ≥ 슬롯 수 {n_slots}", row.slot));
        }
        if seen[row.slot] {
            return Err(format!("행 {r}: 슬롯 {} 중복(한 배치에 슬롯당 1행)", row.slot));
        }
        seen[row.slot] = true;
        if row.pos >= slot_ctx || row.pos > i32::MAX as usize {
            return Err(format!("행 {r}: 위치 {} ≥ 슬롯 컨텍스트 {slot_ctx}", row.pos));
        }
        m[BM_POS + r] = row.pos as i32;
        m[BM_SLOT + r] = row.slot as i32;
        m[BM_PBASE + r] = row.pos as i32 - r as i32;
    }
    m[BM_ROWS] = b as i32;
    Ok(m)
}

/// [`encode_batch_meta`]의 역변환(테스트·디버그용).
pub fn decode_batch_meta(m: &[i32; BATCH_META_I32]) -> Vec<BatchRow> {
    let b = m[BM_ROWS].clamp(0, QWEN4_MAX_SLOTS as i32) as usize;
    (0..b)
        .map(|r| BatchRow { slot: m[BM_SLOT + r] as usize, pos: m[BM_POS + r] as usize })
        .collect()
}

/// 배치 Spec(C4-P26-2B) 슬롯당 검증 행 수 K: 검증창 스크래치·GDN 캐시·단일 슬롯 검증 커널이 M ≤ 8이므로 `B×K ≤ 8`.
/// B=2 → K=4(M=8), B=3·4 → K=2(M=6·8). B=1은 단독 경로(M=8), B>4는 미지원.
pub const fn batch_spec_k(b: usize) -> Option<usize> {
    match b {
        2 => Some(4),
        3 | 4 => Some(2),
        _ => None,
    }
}

/// 배치 Spec 그룹 행 배치 검증: 슬롯 중복 금지, 슬롯 범위, `pos + k ≤ slot_ctx`. 반환 = 그룹별 첫 행(`b × k`).
pub fn batch_spec_rows(rows: &[BatchRow], k: usize, n_slots: usize, slot_ctx: usize) -> Result<Vec<usize>, String> {
    if batch_spec_k(rows.len()) != Some(k) {
        return Err(format!("배치 Spec B={} K={k} 미지원", rows.len()));
    }
    for (i, r) in rows.iter().enumerate() {
        if r.slot >= n_slots {
            return Err(format!("행 {i}: 슬롯 {} ≥ 슬롯 수 {n_slots}", r.slot));
        }
        if rows[..i].iter().any(|q| q.slot == r.slot) {
            return Err(format!("행 {i}: 슬롯 {} 중복", r.slot));
        }
        if r.pos + k > slot_ctx {
            return Err(format!("행 {i}: 위치 {} + K {k} > slot_ctx {slot_ctx}", r.pos));
        }
    }
    Ok((0..rows.len()).map(|b| b * k).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_spec_k_fits_verify_window() {
        assert_eq!(batch_spec_k(1), None);
        assert_eq!(batch_spec_k(2), Some(4));
        assert_eq!(batch_spec_k(3), Some(2));
        assert_eq!(batch_spec_k(4), Some(2));
        assert_eq!(batch_spec_k(5), None);
        for b in 2..=4 {
            assert!(b * batch_spec_k(b).unwrap() <= crate::qwen4_verify::MM);
        }
        let r = |slot, pos| BatchRow { slot, pos };
        assert_eq!(batch_spec_rows(&[r(2, 10), r(0, 5)], 4, 4, 100).unwrap(), vec![0, 4]);
        assert!(batch_spec_rows(&[r(1, 10), r(1, 5)], 4, 4, 100).is_err(), "슬롯 중복");
        assert!(batch_spec_rows(&[r(0, 97), r(1, 5)], 4, 4, 100).is_err(), "컨텍스트 초과");
        assert!(batch_spec_rows(&[r(0, 1), r(4, 5)], 4, 4, 100).is_err(), "슬롯 범위");
        assert!(batch_spec_rows(&[r(0, 1), r(1, 5)], 2, 4, 100).is_err(), "B=2는 K=4");
    }

    const NA: usize = 10;
    const NG: usize = 30;
    const MIB: usize = 1 << 20;

    fn lay(n: usize, ctx: usize) -> SlotLayout {
        SlotLayout::new(n, ctx, NA, NG, false).unwrap()
    }

    #[test]
    fn slot_count_must_be_1_to_4() {
        assert!(SlotLayout::new(0, 65536, NA, NG, false).is_err());
        assert!(SlotLayout::new(5, 65536, NA, NG, false).is_err());
        for n in 1..=4 {
            assert!(SlotLayout::new(n, 65536, NA, NG, false).is_ok());
        }
    }

    #[test]
    fn single_slot_alloc_equals_legacy_formulas() {
        // n_slots = 1 → 기존 Qwen4Exec/QsaState 단일 할당과 바이트 동일(비회귀).
        for ctx in [4096usize, 65536, 262144, 393216, 5001] {
            for fp16 in [false, true] {
                let l = SlotLayout::new(1, ctx, NA, NG, fp16).unwrap();
                let kvb = if fp16 { 2 } else { 1 };
                assert_eq!(l.alloc_bytes(SlotBuf::GdnS), NG * 32 * 16384 * 4);
                assert_eq!(l.alloc_bytes(SlotBuf::GdnRing), NG * GDN_RING_SLOTS * WIDE * 4);
                assert_eq!(l.alloc_bytes(SlotBuf::PleHist), PLE_HIST_SLOTS * WIDE * 4);
                assert_eq!(l.alloc_bytes(SlotBuf::Kq), NA * ctx * KV_TOK_BYTES * kvb);
                assert_eq!(l.alloc_bytes(SlotBuf::Vs), NA * ctx * KV_SCALE_BYTES);
                assert_eq!(l.alloc_bytes(SlotBuf::RopeDelta), 16);
                assert_eq!(l.alloc_bytes(SlotBuf::QsaIdxk), NA * QSA_IKC_RING * 128 * 4);
                assert_eq!(l.alloc_bytes(SlotBuf::QsaBlkk), NA * ((ctx / 4 + 1).next_multiple_of(8)) * 128 * 2);
            }
        }
    }

    #[test]
    fn per_slot_constants_match_design_budget() {
        // 슬롯 고정 116 MiB(GDN S 60 + 링 15 + PLE 1 + QSA idxk 40) + RoPE 16 B, INT8 토큰당 11,520 B.
        let l = lay(4, 65536);
        assert_eq!(l.fixed_slot_bytes(), 116 * MIB + SLOT_ROPE_BYTES);
        let per_tok = |ctx| {
            let l = lay(1, ctx);
            l.slot_bytes() - l.fixed_slot_bytes()
        };
        // blkk 행 간격 반올림(+1 블록, 8 정렬) 상수항을 제외하면 토큰당 11,520 B.
        let d = per_tok(131072) - per_tok(65536);
        assert_eq!(d, 65536 * 11_520);
    }

    #[test]
    fn four_slot_partitions_never_overlap_and_stay_in_bounds() {
        for ctx in [4096usize, 32768, 65536, 131072, 262144, 5001, 2048] {
            for fp16 in [false, true] {
                let l = SlotLayout::new(4, ctx, NA, NG, fp16).unwrap();
                for b in SlotBuf::ALL {
                    let alloc = l.alloc_bytes(b);
                    let mut prev_end = 0usize;
                    for s in 0..4 {
                        let (lo, hi) = l.range(b, s).unwrap();
                        assert_eq!(lo % SLOT_ALIGN, 0, "{b:?} 슬롯 {s} 정렬");
                        assert!(lo >= prev_end, "{b:?} 슬롯 {s} 겹침: {lo} < {prev_end}");
                        assert!(hi <= alloc, "{b:?} 슬롯 {s} 범위 초과: {hi} > {alloc}");
                        assert_eq!(hi - lo, l.bytes(b));
                        prev_end = hi;
                    }
                    assert_eq!(prev_end, alloc, "{b:?} 마지막 슬롯이 할당 끝과 일치");
                }
                assert!(l.range(SlotBuf::Kq, 4).is_err());
            }
        }
    }

    #[test]
    fn kernel_layer_offsets_stay_inside_their_slot() {
        // 커널 주소 = base + slot·stride + 층 오프셋 + 위치 오프셋 → 마지막 층·마지막 위치도 자기 슬롯 안.
        let l = lay(4, 65536);
        let (ctx, na, ng) = (l.slot_ctx, l.na, l.ng);
        for s in 0..4 {
            let (lo, hi) = l.range(SlotBuf::Kq, s).unwrap();
            let last = lo + (na - 1) * ctx * KV_TOK_BYTES + ((ctx - 1) * 2 + 1) * 256 + 255;
            assert!(last < hi);
            let (lo, hi) = l.range(SlotBuf::Ks, s).unwrap();
            let last = lo + (na - 1) * ctx * KV_SCALE_BYTES + (((ctx - 1) * 2 + 1) * 8 + 7) * 2 + 1;
            assert!(last < hi);
            let (lo, hi) = l.range(SlotBuf::GdnS, s).unwrap();
            assert!(lo + (ng - 1) * 32 * 16384 * 4 + (32 * 16384 - 1) * 4 + 3 < hi);
            let (lo, hi) = l.range(SlotBuf::GdnRing, s).unwrap();
            assert!(lo + ((ng - 1) * GDN_RING_SLOTS * WIDE + 15 * WIDE + WIDE - 1) * 4 + 3 < hi);
            let (lo, hi) = l.range(SlotBuf::PleHist, s).unwrap();
            assert!(lo + (31 * WIDE + WIDE - 1) * 4 + 3 < hi);
            let (lo, hi) = l.range(SlotBuf::QsaBlkk, s).unwrap();
            let st = qsa_blkk_stride(ctx);
            assert!(lo + ((na - 1) * st * 128 + ((ctx - 1) >> 2) * 128 + 127) * 2 + 1 < hi);
            let (lo, hi) = l.range(SlotBuf::QsaIdxk, s).unwrap();
            assert!(lo + ((na - 1) * QSA_IKC_RING * 128 + (QSA_IKC_RING - 1) * 128 + 127) * 4 + 3 < hi);
            let (lo, hi) = l.range(SlotBuf::RopeDelta, s).unwrap();
            assert!(lo + 3 < hi);
        }
    }

    #[test]
    fn qsa_buffers_absent_below_dense_limit() {
        let l = lay(4, 2048);
        assert!(!l.qsa());
        assert_eq!(l.alloc_bytes(SlotBuf::QsaIdxk), 0);
        assert_eq!(l.alloc_bytes(SlotBuf::QsaBlkk), 0);
        assert!(lay(4, 4096).qsa());
    }

    #[test]
    fn batch_meta_roundtrip_and_pbase() {
        let rows = [BatchRow { slot: 2, pos: 100 }, BatchRow { slot: 0, pos: 7 }, BatchRow { slot: 3, pos: 65535 }];
        let m = encode_batch_meta(&rows, 4, 65536).unwrap();
        assert_eq!(&m[BM_POS..BM_POS + 3], &[100, 7, 65535]);
        assert_eq!(&m[BM_SLOT..BM_SLOT + 3], &[2, 0, 3]);
        // pbase[r] + r = pos[r] (템플릿 본문의 `meta[0] + row` 규약)
        for r in 0..3 {
            assert_eq!(m[BM_PBASE + r] + r as i32, m[BM_POS + r]);
        }
        assert_eq!(m[BM_ROWS], 3);
        assert_eq!(m[BM_POS + 3], 0);
        assert_eq!(&m[13..16], &[0, 0, 0]);
        assert_eq!(decode_batch_meta(&m), rows.to_vec());
    }

    #[test]
    fn batch_meta_rejects_invalid_rows() {
        let r = |slot, pos| BatchRow { slot, pos };
        assert!(encode_batch_meta(&[], 4, 1024).is_err());
        assert!(encode_batch_meta(&[r(0, 0); 5], 4, 1024).is_err());
        assert!(encode_batch_meta(&[r(0, 0), r(0, 1)], 4, 1024).is_err(), "슬롯 중복");
        assert!(encode_batch_meta(&[r(4, 0)], 4, 1024).is_err(), "슬롯 범위");
        assert!(encode_batch_meta(&[r(1, 0)], 1, 1024).is_err(), "단일 슬롯 모드");
        assert!(encode_batch_meta(&[r(0, 1024)], 4, 1024).is_err(), "pos ≥ slot_ctx");
        assert!(encode_batch_meta(&[r(0, 0), r(1, 0)], 2, 1024).is_ok());
    }

    fn far_lay(n: usize, ctx: usize, near: usize) -> SlotLayout {
        lay(n, ctx).with_near(near).unwrap()
    }

    #[test]
    fn near_cap_contract_and_far_zero_is_legacy() {
        // near == slot_ctx → 기존 레이아웃 그대로(FP16 포함), Far 0 B.
        for fp16 in [false, true] {
            let l = SlotLayout::new(4, 65536, NA, NG, fp16).unwrap();
            assert_eq!(l.with_near(65536).unwrap(), l);
            assert_eq!((l.far_cap(), l.far_alloc_bytes()), (0, 0));
        }
        let l = lay(4, 262_144);
        assert!(l.with_near(262_148).is_err(), "near > slot_ctx");
        assert!(l.with_near(2048).is_err(), "QSA dense 구간은 Near 상주");
        assert!(l.with_near(65_537).is_err(), "4 배수");
        assert!(SlotLayout::new(4, 262_144, NA, NG, true).unwrap().with_near(65_536).is_err(), "FP16 KV Far 금지");
        // Far 토큰당 10,880 B(INT8 K/V 1,024 + 스케일 64) × 10층.
        let f = far_lay(1, 1_048_576, 262_144);
        assert_eq!(f.far_slot_bytes(), (1_048_576 - 262_144) * 10_880);
        assert_eq!(f.far_alloc_bytes(), 786_432 * 10_880, "768K Far = 7.97 GiB");
        // Near KV VRAM은 near_cap 기준, blkk는 slot_ctx 기준.
        assert_eq!(f.bytes(SlotBuf::Kq), NA * 262_144 * KV_TOK_BYTES);
        assert_eq!(f.bytes(SlotBuf::QsaBlkk), NA * qsa_blkk_stride(1_048_576) * 256);
    }

    #[test]
    fn four_slot_near_far_blkk_never_overlap() {
        for (ctx, near) in [(262_144usize, 65_536usize), (524_288, 65_536), (1_048_576, 32_768), (1_048_576, 393_216)] {
            for n in 1..=4 {
                let l = far_lay(n, ctx, near);
                // VRAM 종류별 구간(Near KV·blkk 포함) 비겹침.
                for b in SlotBuf::ALL {
                    let mut prev = 0;
                    for s in 0..n {
                        let (lo, hi) = l.range(b, s).unwrap();
                        assert!(lo >= prev && hi <= l.alloc_bytes(b) && lo % SLOT_ALIGN == 0, "{b:?} {s}");
                        prev = hi;
                    }
                }
                // Far 슬롯 구간 비겹침 + 4구간 경계가 슬롯 끝과 정확히 맞물린다.
                let mut prev = 0;
                for s in 0..n {
                    let (lo, hi) = l.far_range(s).unwrap();
                    assert!(lo >= prev && lo % SLOT_ALIGN == 0);
                    assert_eq!(hi - lo, l.far_slot_bytes());
                    assert_eq!(l.far_part_off(FarPart::Vs) + l.far_part_bytes(FarPart::Vs), l.far_slot_bytes());
                    prev = hi;
                }
                assert_eq!(prev, l.far_alloc_bytes());
                assert!(l.far_range(n).is_err());
            }
        }
    }

    #[test]
    fn far_virtual_base_maps_positions_exactly() {
        // 커널 산식: t ≥ near → 가상 기저 + (t·2 + kh)·256 (+d) = Far 구간 + (t − near)·512 …, 마지막 바이트도 자기 슬롯 안.
        let (ctx, near) = (1_048_576usize, 65_536usize);
        let l = far_lay(4, ctx, near);
        let arena = 0x7f00_0000_0000u64;
        for s in 0..4 {
            let (lo, hi) = l.far_range(s).unwrap();
            let base = arena + lo as u64;
            for ai in [0, NA - 1] {
                for (p, per) in [(FarPart::Kq, 512u64), (FarPart::Ks, 32), (FarPart::Vq, 512), (FarPart::Vs, 32)] {
                    let v = l.far_virtual(base, ai, p);
                    let first = v.wrapping_add(near as u64 * per);
                    assert_eq!(first, base + l.far_part_off(p) as u64 + (ai * l.far_cap()) as u64 * per);
                    let last = v.wrapping_add(ctx as u64 * per) - 1;
                    assert!(first >= arena + lo as u64 && last < arena + hi as u64, "{p:?} 층 {ai} 슬롯 {s}");
                    // 다음 층(또는 다음 구간) 시작과 정확히 맞닿는다.
                    let end = base + l.far_part_off(p) as u64 + ((ai + 1) * l.far_cap()) as u64 * per;
                    assert_eq!(last + 1, end);
                }
            }
            // 배치 Far 커널: 슬롯 0 가상 기저 + s × far_stride = 슬롯 s 가상 기저.
            let v0 = l.far_virtual(arena, 3, FarPart::Vq);
            assert_eq!(v0.wrapping_add((s * l.far_stride()) as u64), l.far_virtual(base, 3, FarPart::Vq));
        }
    }

    #[test]
    fn prefix_segments_stay_in_slot_and_sum() {
        let l = far_lay(4, 262_144, 65_536);
        assert!(l.prefix_segments(0, 65_540).is_err(), "Near 초과");
        assert!(l.prefix_segments(0, 6).is_err(), "4 배수");
        assert!(l.prefix_segments(4, 64).is_err());
        let len = 8192;
        for s in 0..4 {
            let segs = l.prefix_segments(s, len).unwrap();
            let total: usize = segs.iter().map(|x| x.2).sum();
            assert_eq!(total, l.fixed_slot_bytes() + len * 11_520, "116 MiB + L × (10,880 + 640)");
            for &(b, off, n) in &segs {
                let (lo, hi) = l.range(b, s).unwrap();
                assert!(off >= lo && off + n <= hi, "{b:?} 슬롯 {s}");
            }
            // 같은 종류 안에서 세그먼트끼리 겹치지 않는다.
            let mut v = segs.clone();
            v.sort_by_key(|x| (x.0 as usize, x.1));
            for w in v.windows(2) {
                if w[0].0 == w[1].0 {
                    assert!(w[0].1 + w[0].2 <= w[1].1);
                }
            }
        }
    }
}
