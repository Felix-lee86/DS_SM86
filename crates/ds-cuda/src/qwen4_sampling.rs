//! Qwen4 Phase Q1 — GPU 상위-K 로짓 추출·페널티 스크래치 및 실행 헬퍼.
//!
//! 검증창/드래프터의 `[rows][248320]` 로짓에서 GPU에서 상위 K개 후보와
//! `(max_logit, logsumexp(logit/T))`를 추출해 호스트로은 `rows×K×8 B + rows×16 B`만
//! 전송한다. 페널티 활성 요청은 로짓에 in-place로 반복/존재 페널티를 적용한다.

use std::cell::RefCell;

use crate::driver::{DeviceBuf, PinnedBuf};
use crate::qwen4_gpu_exec::{dev_alloc, kargs, Qwen4Exec, VOCAB};

/// 한 번에 추출하는 최대 후보 수.
pub const TOPK_MAX_K: usize = 256;
/// 한 번에 추출하는 최대 행 수(검증창 M=8 및 Phase B 트리 검증창 M=16).
pub const TOPK_MAX_ROWS: usize = 16;
/// 어휘 분할 블록 수(로컬 Top-K 파티션: 범용 16 / 고속 1-pass K≤64는 64).
const TOPK_BLOCKS: usize = 16;
const TOPK_FAST_BLOCKS: usize = 64;

/// 상위-K 추출/페널티용 고정 VRAM 버퍼 주소 묶음.
pub struct SamplingScratch<'d> {
    pub(crate) val: u64,
    pub(crate) idx: u64,
    pub(crate) stats: u64,
    pub(crate) pen_rep: u64,
    pub(crate) pen_gen: u64,
    pub(crate) pen_extra: u64,
    /// 로컬 Top-K 후보 `[rows][16][K]`.
    pub(crate) local_val: u64,
    pub(crate) local_idx: u64,
    /// 블록별 max raw logit / sum_exp(double).
    pub(crate) block_max: u64,
    pub(crate) block_sum: u64,
    /// 핀드 출력 버퍼(stats + val + idx, 페이지러블 D2H 힙 할당 제거).
    pub(crate) pin_stats: RefCell<PinnedBuf<'d>>,
    pub(crate) pin_val: RefCell<PinnedBuf<'d>>,
    pub(crate) pin_idx: RefCell<PinnedBuf<'d>>,
}

impl<'d> SamplingScratch<'d> {
    pub(crate) fn new(
        drv: &'d crate::driver::CudaDriver,
        keep: &mut Vec<DeviceBuf<'d>>,
        vocab: usize,
    ) -> Result<Self, String> {
        let mut a = |bytes: usize| dev_alloc(drv, keep, bytes);
        let pin_stats = drv.mem_host_alloc(TOPK_MAX_ROWS * 4 * 4).map_err(|e| e.to_string())?;
        let pin_val = drv.mem_host_alloc(TOPK_MAX_ROWS * TOPK_MAX_K * 4).map_err(|e| e.to_string())?;
        let pin_idx = drv.mem_host_alloc(TOPK_MAX_ROWS * TOPK_MAX_K * 4).map_err(|e| e.to_string())?;
        Ok(Self {
            val: a(TOPK_MAX_ROWS * TOPK_MAX_K * 4)?,
            idx: a(TOPK_MAX_ROWS * TOPK_MAX_K * 4)?,
            stats: a(TOPK_MAX_ROWS * 4 * 4)?,
            pen_rep: a(vocab * 4)?,
            pen_gen: a(vocab * 4)?,
            // extra_rep[16][8] + extra_rep_n[16] + extra_gen[16][8] + extra_gen_n[16] = 288 i32
            pen_extra: a(288 * 4)?,
            local_val: a(TOPK_MAX_ROWS * TOPK_BLOCKS * TOPK_MAX_K * 4)?,
            local_idx: a(TOPK_MAX_ROWS * TOPK_BLOCKS * TOPK_MAX_K * 4)?,
            block_max: a(TOPK_MAX_ROWS * TOPK_FAST_BLOCKS * 4)?,
            block_sum: a(TOPK_MAX_ROWS * TOPK_FAST_BLOCKS * 8)?,
            pin_stats: RefCell::new(pin_stats),
            pin_val: RefCell::new(pin_val),
            pin_idx: RefCell::new(pin_idx),
        })
    }
}

/// 행별 GPU 상위-K 추출 결과(후보는 비정렬).
#[derive(Debug, Clone)]
pub struct TopkRow {
    pub cands: Vec<(u32, f32)>,
    pub max_logit: f32,
    pub lse_scaled: f32,
}

impl<'d> Qwen4Exec<'d> {
    /// `logits`(`[rows][VOCAB]` f32)에서 행별 상위 `k`개와 통계를 GPU에서 추출한다.
    ///
    /// 2커널: 블록별 로컬 Top-K(16×K 후보) → 전역 Top-K·LSE 결합. 전역 Top-K는 항상
    /// 블록별 로컬 Top-K 합집합에 포함되므로 문턱 초과/오버플로 없이 정확하다.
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
        let (bm, bs) = (s.block_max, s.block_sum);
        let (lval, lidx) = (s.local_val, s.local_idx);
        let use_fast = k <= 64 && VOCAB <= TOPK_FAST_BLOCKS * 256 * 16;
        let nblocks = if use_fast { TOPK_FAST_BLOCKS } else { TOPK_BLOCKS };
        let local_kernel = if use_fast { "qwen4_topk_local_fast_f32" } else { "qwen4_topk_local_f32" };
        let mut p = kargs![logits, rows_i, vocab_i, k_i, inv_temp, lval, lidx, bm, bs];
        unsafe {
            self.lay.launch(
                local_kernel,
                [nblocks as u32, rows as u32, 1],
                256,
                0,
                &self.stream,
                &mut p,
            )?;
        }
        let nb_i = nblocks as i32;
        let mut p = kargs![rows_i, nb_i, k_i, inv_temp, lval, lidx, bm, bs, val, idx, stats];
        unsafe {
            self.lay.launch(
                "qwen4_topk_final_f32",
                [rows as u32, 1, 1],
                256,
                0,
                &self.stream,
                &mut p,
            )?;
        }
        let mut pin_stats = s.pin_stats.borrow_mut();
        let mut pin_val = s.pin_val.borrow_mut();
        let mut pin_idx = s.pin_idx.borrow_mut();
        let stats_len = rows * 4 * 4;
        let cand_len = rows * k * 4;
        self.drv
            .memcpy_d2h_async_at(&mut pin_stats.as_mut_slice()[..stats_len], stats, &self.stream)
            .map_err(|e| e.to_string())?;
        self.drv
            .memcpy_d2h_async_at(&mut pin_val.as_mut_slice()[..cand_len], val, &self.stream)
            .map_err(|e| e.to_string())?;
        self.drv
            .memcpy_d2h_async_at(&mut pin_idx.as_mut_slice()[..cand_len], idx, &self.stream)
            .map_err(|e| e.to_string())?;
        self.synchronize()?;
        let raw_stats = &pin_stats.as_slice()[..stats_len];
        let raw_val = &pin_val.as_slice()[..cand_len];
        let raw_idx = &pin_idx.as_slice()[..cand_len];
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
            out.push(TopkRow { cands, max_logit, lse_scaled });
        }
        Ok(out)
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

    /// AR M=1 로짓 `[VOCAB]`에서 상위 `k`개와 통계를 GPU로 추출한다.
    pub fn extract_ar_topk(&self, k: usize, inv_temp: f32) -> Result<Vec<TopkRow>, String> {
        let logits = if self.fq2.is_some() { self.v8.b.logits } else { self.b.logits };
        self.extract_topk_from(logits, 1, k, inv_temp)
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
        self.apply_penalties_at(
            self.v8.b.logits,
            rows,
            rep_ids,
            gen_ids,
            extra_rep,
            extra_rep_n,
            extra_gen,
            extra_gen_n,
            repeat_penalty,
            presence_penalty,
        )
    }

    /// AR M=1 로짓 `[VOCAB]`에 페널티를 in-place 적용한다.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_ar_penalties(
        &self,
        rep_ids: &[u32],
        gen_ids: &[u32],
        repeat_penalty: f32,
        presence_penalty: f32,
    ) -> Result<(), String> {
        let logits = if self.fq2.is_some() { self.v8.b.logits } else { self.b.logits };
        self.apply_penalties_at(
            logits,
            1,
            rep_ids,
            gen_ids,
            &[],
            &[0],
            &[],
            &[0],
            repeat_penalty,
            presence_penalty,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_penalties_at(
        &self,
        logits: u64,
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
        let rp_on = repeat_penalty.is_finite() && (repeat_penalty - 1.0).abs() > 1e-9;
        let pp_on = presence_penalty.is_finite() && presence_penalty.abs() > 1e-9;
        let rep_bytes: Vec<u8> = rep_ids.iter().flat_map(|v| (*v as i32).to_le_bytes()).collect();
        let gen_bytes: Vec<u8> = gen_ids.iter().flat_map(|v| (*v as i32).to_le_bytes()).collect();
        let mut extra = vec![0i32; 288];
        for r in 0..rows {
            for i in 0..8 {
                extra[r * 8 + i] = *extra_rep.get(r * 8 + i).unwrap_or(&0) as i32;
                extra[144 + r * 8 + i] = *extra_gen.get(r * 8 + i).unwrap_or(&0) as i32;
            }
            extra[128 + r] = *extra_rep_n.get(r).unwrap_or(&0);
            extra[272 + r] = *extra_gen_n.get(r).unwrap_or(&0);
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
            let (e_rep, e_rep_n) = (base, base + 128 * 4);
            let (e_gen, e_gen_n) = (base + 144 * 4, base + 272 * 4);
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
