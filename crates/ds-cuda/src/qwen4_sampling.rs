//! Qwen4 Phase Q1 — GPU 상위-K 로짓 추출·페널티 스크래치 및 실행 헬퍼.
//!
//! 검증창/드래프터의 `[rows][248320]` 로짓에서 GPU에서 상위 K개 후보와
//! `(max_logit, logsumexp(logit/T))`를 추출해 호스트로은 `rows×K×8 B + rows×8 B`만
//! 전송한다. 페널티 활성 요청은 로짓에 in-place로 반복/존재 페널티를 적용한다.

use crate::driver::DeviceBuf;
use crate::qwen4_gpu_exec::{dev_alloc, kargs, Qwen4Exec, VOCAB};

/// 한 번에 추출하는 최대 후보 수.
pub const TOPK_MAX_K: usize = 256;
/// 한 번에 추출하는 최대 행 수(검증창 M=8).
pub const TOPK_MAX_ROWS: usize = 8;

/// 상위-K 추출/페널티용 고정 VRAM 버퍼 주소 묶음.
pub struct SamplingScratch {
    pub(crate) val: u64,
    pub(crate) idx: u64,
    pub(crate) stats: u64,
    pub(crate) pen_rep: u64,
    pub(crate) pen_gen: u64,
    pub(crate) pen_extra: u64,
    // 문턱 필터 Top-K 경로
    pub(crate) block_max: u64,
    pub(crate) pool_val: u64,
    pub(crate) pool_idx: u64,
    pub(crate) pool_cnt: u64,
    pub(crate) overflow: u64,
    pub(crate) lse_sum: u64,
    // 정확 radix 폴백 경로
    pub(crate) hist: u64,
    pub(crate) prefix: u64,
    pub(crate) mask: u64,
    pub(crate) remaining: u64,
    pub(crate) count_eq: u64,
    pub(crate) max_key: u64,
    pub(crate) out_cnt: u64,
}

impl SamplingScratch {
    pub(crate) fn new<'d>(
        drv: &'d crate::driver::CudaDriver,
        keep: &mut Vec<DeviceBuf<'d>>,
        vocab: usize,
    ) -> Result<Self, String> {
        let mut a = |bytes: usize| dev_alloc(drv, keep, bytes);
        Ok(Self {
            val: a(TOPK_MAX_ROWS * TOPK_MAX_K * 4)?,
            idx: a(TOPK_MAX_ROWS * TOPK_MAX_K * 4)?,
            stats: a(TOPK_MAX_ROWS * 4 * 4)?,
            pen_rep: a(vocab * 4)?,
            pen_gen: a(vocab * 4)?,
            // extra_rep[8][8] + extra_rep_n[8] + extra_gen[8][8] + extra_gen_n[8] = 144 i32
            pen_extra: a(144 * 4)?,
            block_max: a(TOPK_MAX_ROWS * 16 * 4)?,
            pool_val: a(TOPK_MAX_ROWS * 4096 * 4)?,
            pool_idx: a(TOPK_MAX_ROWS * 4096 * 4)?,
            pool_cnt: a(TOPK_MAX_ROWS * 4)?,
            overflow: a(TOPK_MAX_ROWS * 4)?,
            lse_sum: a(TOPK_MAX_ROWS * 8)?,
            hist: a(TOPK_MAX_ROWS * 2048 * 4)?,
            prefix: a(TOPK_MAX_ROWS * 4)?,
            mask: a(TOPK_MAX_ROWS * 4)?,
            remaining: a(TOPK_MAX_ROWS * 4)?,
            count_eq: a(TOPK_MAX_ROWS * 4)?,
            max_key: a(TOPK_MAX_ROWS * 4)?,
            out_cnt: a(TOPK_MAX_ROWS * 4)?,
        })
    }
}

/// 행별 GPU 상위-K 추출 결과(후보는 비정렬).
#[derive(Debug, Clone)]
pub struct TopkRow {
    pub cands: Vec<(u32, f32)>,
    pub max_logit: f32,
    pub lse_scaled: f32,
    /// 문턱 필터 pool 후보 수(진단용).
    pub pool_count: u32,
    /// 정확 radix 폴백 사용 여부(진단용).
    pub used_radix: bool,
}

impl<'d> Qwen4Exec<'d> {
    /// `logits`(`[rows][VOCAB]` f32)에서 행별 상위 `k`개와 통계를 GPU에서 추출한다.
    ///
    /// 1차 경로는 문턱 필터 3커널(block_max → pool+LSE → pool Top-K)이고,
    /// pool이 K 미만/용량 초과이면 정확 멀티블록 radix 3패스로 폴백한다.
    pub(crate) fn extract_topk_from(
        &self,
        logits: u64,
        rows: usize,
        k: usize,
        inv_temp: f32,
    ) -> Result<Vec<TopkRow>, String> {
        if rows == 0 || rows > TOPK_MAX_ROWS || k == 0 || k > TOPK_MAX_K {
            return Err(format!("topk 범위 오류: rows={rows} k={k}"));
        }
        let (rows_i, vocab_i, k_i) = (rows as i32, VOCAB as i32, k as i32);
        let (val, idx, stats) = (self.smp.val, self.smp.idx, self.smp.stats);
        let s = &self.smp;
        let grid_blocks = [16u32, rows as u32, 1u32];
        // 1) block_max + pool 메타 초기화
        let (bm, pcnt, ovf, lse) = (s.block_max, s.pool_cnt, s.overflow, s.lse_sum);
        let mut p = kargs![logits, rows_i, vocab_i, bm, pcnt, ovf, lse];
        unsafe {
            self.lay.launch("qwen4_topk_pool_max_f32", grid_blocks, 256, 0, &self.stream, &mut p)?;
        }
        // 2) 문턱 통과 후보 pool 수집 + 전체 sum_exp
        let (pval, pidx) = (s.pool_val, s.pool_idx);
        let mut p = kargs![logits, rows_i, vocab_i, inv_temp, bm, pval, pidx, pcnt, ovf, lse, stats];
        unsafe {
            self.lay.launch("qwen4_topk_pool_filter_f32", grid_blocks, 256, 0, &self.stream, &mut p)?;
        }
        // 3) pool에서 Top-K 선택(정렬 배출)
        let mut p = kargs![rows_i, k_i, inv_temp, pval, pidx, pcnt, ovf, lse, val, idx, stats];
        unsafe {
            self.lay.launch(
                "qwen4_topk_pool_select_f32",
                [rows as u32, 1, 1],
                256,
                0,
                &self.stream,
                &mut p,
            )?;
        }
        let mut raw_val = vec![0u8; rows * k * 4];
        let mut raw_idx = vec![0u8; rows * k * 4];
        let mut raw_stats = vec![0u8; rows * 4 * 4];
        self.drv.memcpy_d2h_async_at(&mut raw_stats, stats, &self.stream).map_err(|e| e.to_string())?;
        self.drv.memcpy_d2h_async_at(&mut raw_val, val, &self.stream).map_err(|e| e.to_string())?;
        self.drv.memcpy_d2h_async_at(&mut raw_idx, idx, &self.stream).map_err(|e| e.to_string())?;
        self.synchronize()?;
        let status_of = |r: usize| -> f32 {
            let o = r * 16 + 8;
            f32::from_le_bytes([raw_stats[o], raw_stats[o + 1], raw_stats[o + 2], raw_stats[o + 3]])
        };
        let pool_counts: Vec<u32> = (0..rows)
            .map(|r| {
                let o = r * 16 + 12;
                f32::from_le_bytes([raw_stats[o], raw_stats[o + 1], raw_stats[o + 2], raw_stats[o + 3]]) as u32
            })
            .collect();
        let need_radix = (0..rows).any(|r| status_of(r) != 0.0);
        if need_radix {
            self.extract_topk_radix(logits, rows, k, inv_temp, &mut raw_val, &mut raw_idx, &mut raw_stats)?;
        }
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut cands = Vec::with_capacity(k);
            for j in 0..k {
                let o = (r * k + j) * 4;
                let v = f32::from_le_bytes([raw_val[o], raw_val[o + 1], raw_val[o + 2], raw_val[o + 3]]);
                let id = i32::from_le_bytes([raw_idx[o], raw_idx[o + 1], raw_idx[o + 2], raw_idx[o + 3]]) as u32;
                cands.push((id, v));
            }
            let so = r * 16;
            let max_logit = f32::from_le_bytes([raw_stats[so], raw_stats[so + 1], raw_stats[so + 2], raw_stats[so + 3]]);
            let lse_scaled = f32::from_le_bytes([raw_stats[so + 4], raw_stats[so + 5], raw_stats[so + 6], raw_stats[so + 7]]);
            out.push(TopkRow { cands, max_logit, lse_scaled, pool_count: pool_counts[r], used_radix: need_radix });
        }
        Ok(out)
    }

    /// 정확 멀티블록 radix 3패스(11+11+10비트) 폴백.
    fn extract_topk_radix(
        &self,
        logits: u64,
        rows: usize,
        k: usize,
        inv_temp: f32,
        raw_val: &mut [u8],
        raw_idx: &mut [u8],
        raw_stats: &mut [u8],
    ) -> Result<(), String> {
        let (rows_i, vocab_i, k_i) = (rows as i32, VOCAB as i32, k as i32);
        let s = &self.smp;
        let (val, idx, stats) = (s.val, s.idx, s.stats);
        let (hist, prefix, mask, remaining) = (s.hist, s.prefix, s.mask, s.remaining);
        let (count_eq, max_key, lse, out_cnt) = (s.count_eq, s.max_key, s.lse_sum, s.out_cnt);
        let mut p = kargs![rows_i, k_i, hist, prefix, mask, remaining, count_eq, max_key, lse, out_cnt];
        unsafe {
            self.lay.launch("qwen4_topk_init_f32", [rows as u32, 1, 1], 256, 0, &self.stream, &mut p)?;
        }
        let grid_blocks = [16u32, rows as u32, 1u32];
        for pass in 0..3i32 {
            let mut p = kargs![logits, rows_i, vocab_i, pass, inv_temp, hist, prefix, mask, max_key, lse];
            unsafe {
                self.lay.launch("qwen4_topk_scan_f32", grid_blocks, 256, 0, &self.stream, &mut p)?;
            }
            let mut p = kargs![rows_i, pass, inv_temp, hist, prefix, mask, remaining, count_eq, max_key, lse, stats];
            unsafe {
                self.lay.launch("qwen4_topk_select_f32", [rows as u32, 1, 1], 32, 0, &self.stream, &mut p)?;
            }
        }
        let mut p = kargs![logits, rows_i, vocab_i, k_i, prefix, remaining, count_eq, out_cnt, val, idx];
        unsafe {
            self.lay.launch("qwen4_topk_gather_f32", grid_blocks, 256, 0, &self.stream, &mut p)?;
        }
        self.drv.memcpy_d2h_async_at(raw_stats, stats, &self.stream).map_err(|e| e.to_string())?;
        self.drv.memcpy_d2h_async_at(raw_val, val, &self.stream).map_err(|e| e.to_string())?;
        self.drv.memcpy_d2h_async_at(raw_idx, idx, &self.stream).map_err(|e| e.to_string())?;
        self.synchronize()
    }

    /// 검증창 로짓 `[rows][VOCAB]`에서 행별 상위 `k`개와 통계를 GPU로 추출한다.
    pub fn extract_verify_topk(
        &self,
        rows: usize,
        k: usize,
        inv_temp: f32,
    ) -> Result<Vec<TopkRow>, String> {
        let logits = self.v8.b.logits;
        self.extract_topk_from(logits, rows, k, inv_temp)
    }

    /// 검증창 로짓 `[rows][VOCAB]`에 페널티를 in-place 적용한다(반복→존재 순서, 추가 창 접두 포함).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_verify_penalties(
        &self,
        rows: usize,
        rep_ids: &[u32],
        gen_ids: &[u32],
        extra_rep: &[u32],
        extra_rep_n: &[i32],
        extra_gen: &[u32],
        extra_gen_n: &[i32],
        repeat_penalty: f32,
        presence_penalty: f32,
    ) -> Result<(), String> {
        if rows == 0 || rows > TOPK_MAX_ROWS {
            return Err(format!("페널티 rows 범위 오류: {rows}"));
        }
        let logits = self.v8.b.logits;
        let rp_on = repeat_penalty.is_finite() && (repeat_penalty - 1.0).abs() > 1e-9;
        let pp_on = presence_penalty.is_finite() && presence_penalty.abs() > 1e-9;
        let rep_bytes: Vec<u8> = rep_ids.iter().flat_map(|v| (*v as i32).to_le_bytes()).collect();
        let gen_bytes: Vec<u8> = gen_ids.iter().flat_map(|v| (*v as i32).to_le_bytes()).collect();
        let mut extra = vec![0i32; 144];
        for r in 0..rows {
            for i in 0..8 {
                extra[r * 8 + i] = *extra_rep.get(r * 8 + i).unwrap_or(&0) as i32;
                extra[72 + r * 8 + i] = *extra_gen.get(r * 8 + i).unwrap_or(&0) as i32;
            }
            extra[64 + r] = *extra_rep_n.get(r).unwrap_or(&0);
            extra[136 + r] = *extra_gen_n.get(r).unwrap_or(&0);
        }
        if rp_on && !rep_bytes.is_empty() {
            if rep_ids.len() > VOCAB {
                return Err(format!("repeat ids {} > VOCAB", rep_ids.len()));
            }
            self.drv
                .memcpy_h2d_async_at(self.smp.pen_rep, &rep_bytes, &self.stream)
                .map_err(|e| e.to_string())?;
        }
        if pp_on && !gen_bytes.is_empty() {
            if gen_ids.len() > VOCAB {
                return Err(format!("presence ids {} > VOCAB", gen_ids.len()));
            }
            self.drv
                .memcpy_h2d_async_at(self.smp.pen_gen, &gen_bytes, &self.stream)
                .map_err(|e| e.to_string())?;
        }
        let extra_any = extra_rep_n.iter().any(|&n| n > 0) || extra_gen_n.iter().any(|&n| n > 0);
        let extra_bytes: Vec<u8> = extra.iter().flat_map(|v| v.to_le_bytes()).collect();
        if extra_any {
            self.drv
                .memcpy_h2d_async_at(self.smp.pen_extra, &extra_bytes, &self.stream)
                .map_err(|e| e.to_string())?;
        }
        // 페이지러블 H2D는 드라이버가 내부 스테이징하므로 커널 전에 완료를 보장한다.
        self.synchronize()?;
        let rows_i = rows as i32;
        let vocab_i = VOCAB as i32;
        if rp_on && !rep_ids.is_empty() {
            let n = rep_ids.len() as i32;
            let ptr = self.smp.pen_rep;
            let mut p = kargs![logits, rows_i, vocab_i, ptr, n, repeat_penalty];
            unsafe {
                self.lay.launch(
                    "qwen4_penalty_repeat_f32",
                    [(rep_ids.len() as u32).div_ceil(256).max(1), 1, 1],
                    256,
                    0,
                    &self.stream,
                    &mut p,
                )?;
            }
        }
        if pp_on && !gen_ids.is_empty() {
            let n = gen_ids.len() as i32;
            let ptr = self.smp.pen_gen;
            let mut p = kargs![logits, rows_i, vocab_i, ptr, n, presence_penalty];
            unsafe {
                self.lay.launch(
                    "qwen4_penalty_presence_f32",
                    [(gen_ids.len() as u32).div_ceil(256).max(1), 1, 1],
                    256,
                    0,
                    &self.stream,
                    &mut p,
                )?;
            }
        }
        if extra_any {
            let base = self.smp.pen_extra;
            let (e_rep, e_rep_n) = (base, base + 64 * 4);
            let (e_gen, e_gen_n) = (base + 72 * 4, base + 136 * 4);
            let mut p = kargs![logits, rows_i, vocab_i, e_rep, e_rep_n, e_gen, e_gen_n, repeat_penalty, presence_penalty];
            unsafe {
                self.lay.launch(
                    "qwen4_penalty_extra_f32",
                    [rows as u32, 1, 1],
                    32,
                    0,
                    &self.stream,
                    &mut p,
                )?;
            }
        }
        Ok(())
    }
}
