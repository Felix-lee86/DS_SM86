//! Qwen4 Step 2 — Pruned Unembed (2-bit / 3-bit 100% 수학적 무손실 `lm_head` 프루닝).
//!
//! Qwen4 `lm_head`는 `[248,320, 2048]` plain8 (`508 MiB`)로 매 라운드 타깃(`0.73 ms`) + 드래프터(`0.61 ms`) +
//! `topk`(`0.25~0.50 ms`)를 소비한다. 모델 로드 시 GPU에서 1회(~15 ms) `w_b2`(`127 MiB`) + `w_b3`(`64 MiB`) +
//! 행별 잔차 L2 노름 `err2/err3`(`1 MiB`)을 구축해 타깃·드래프터가 공유한다.
//! - 드래프터(`M=7`): `w_b2`(`127 MiB`) 스캔 → 상위 64시드 exact `plain8` → 정확한 `cval/cidx [7][16]` 직출력.
//! - 타깃 `T=0`(`M≤8`): `w_b2` 스캔 + Cauchy-Schwarz 상한 `UB` → 생존 ~0.5%만 exact `plain8` → 100% 무손실 `argmax`.
//! - 타깃 `T>0`(`M≤8`, `top_k ≤ 64`): `w_b2+w_b3`(`191 MiB`) 스캔 + `UB` → 생존 ~1.65%만 exact `plain8` → 100% 무손실 `Top-K`.

use crate::driver::{CudaDriver, DeviceBuf};
use crate::qwen4_gpu_exec::{dev_alloc, kargs, Qwen4Exec, VOCAB};
use crate::qwen4_verify::MM;

const Q4P_CTAS: usize = 128;
const Q4P_SEEDS_PER_CTA: usize = 4;
const Q4P_MAX_SURV: usize = 32_768;

/// Pruned Unembed 공용 인덱스(192 MiB) 및 타깃·드래프터 스크래치(약 8 MiB).
pub(crate) struct PrunedHeadState<'d> {
    _keep: Vec<DeviceBuf<'d>>,
    /// `[VOCAB][128]` u32 (상위 2비트 `u8 >> 6`, 127.1 MiB).
    pub(crate) w_b2: u64,
    /// `[VOCAB][64]` u32 (3번째 비트 `(u8 >> 5) & 1`, 63.6 MiB).
    pub(crate) w_b3: u64,
    /// `[VOCAB]` FP16 잔차 L2 노름 상한(2-bit / 3-bit).
    pub(crate) err2: u64,
    pub(crate) err3: u64,
    /// `[MM]` f32 `||x_rot||_2`, `vh = alpha * dot(V, hfin)`, 문턱 `tau`, 카운터 `surv_cnt`, `overflow`.
    pub(crate) xnorm: u64,
    pub(crate) vh: u64,
    pub(crate) tau: u64,
    pub(crate) surv_cnt: u64,
    pub(crate) overflow: u64,
    /// `[MM][VOCAB]` FP16 상한 버퍼(3.97 MiB).
    pub(crate) ub_buf: u64,
    /// `[MM][512]` 시드 값/인덱스.
    pub(crate) seed_val: u64,
    pub(crate) seed_idx: u64,
    /// `[MM][32768]` 생존 행 ID/정확 로짓.
    pub(crate) surv_ids: u64,
    pub(crate) surv_val: u64,
    pub(crate) total_bytes: usize,
}

impl<'d> PrunedHeadState<'d> {
    pub(crate) fn build(ex: &Qwen4Exec<'d>) -> Result<Self, String> {
        let drv: &'d CudaDriver = ex.drv;
        let lm = &ex.w.lm_head;
        if lm.n != VOCAB || lm.k != 2048 || !matches!(lm.kind, crate::qwen4_weights::LinearKind::Plain8) {
            return Err(format!("Pruned Unembed는 plain8 [{VOCAB}, 2048]만 지원(실제 [{}, {}])", lm.n, lm.k));
        }
        let mut keep = Vec::new();
        let mut total_bytes = 0usize;
        let mut a = |bytes: usize| -> Result<u64, String> {
            let sz = bytes.max(16);
            total_bytes += sz;
            dev_alloc(drv, &mut keep, sz)
        };
        let w_b2 = a(VOCAB * 128 * 4)?;
        let w_b3 = a(VOCAB * 64 * 4)?;
        let err2 = a(VOCAB * 2)?;
        let err3 = a(VOCAB * 2)?;
        let xnorm = a(MM * 4)?;
        let vh = a(MM * 4)?;
        let tau = a(MM * 4)?;
        let surv_cnt = a(MM * 4)?;
        let overflow = a(MM * 4)?;
        let ub_buf = a(MM * VOCAB * 2)?;
        let seed_val = a(MM * Q4P_CTAS * Q4P_SEEDS_PER_CTA * 4)?;
        let seed_idx = a(MM * Q4P_CTAS * Q4P_SEEDS_PER_CTA * 4)?;
        let surv_ids = a(MM * Q4P_MAX_SURV * 4)?;
        let surv_val = a(MM * Q4P_MAX_SURV * 4)?;

        let (u8p, srp, ni) = (lm.data, lm.s_row, VOCAB as i32);
        let mut p = kargs![u8p, srp, w_b2, w_b3, err2, err3, ni];
        unsafe {
            ex.fit.launch(
                "qwen4_pruned_build_index_f32",
                [VOCAB.div_ceil(8) as u32, 1, 1],
                256,
                0,
                &ex.stream,
                &mut p,
            )?;
        }
        ex.synchronize()?;
        Ok(Self {
            _keep: keep,
            w_b2,
            w_b3,
            err2,
            err3,
            xnorm,
            vh,
            tau,
            surv_cnt,
            overflow,
            ub_buf,
            seed_val,
            seed_idx,
            surv_ids,
            surv_val,
            total_bytes,
        })
    }
}

impl<'d> Qwen4Exec<'d> {
    /// Pruned Unembed 인덱스를 초기화한다(이미 초기화되어 있으면 no-op).
    pub fn init_pruned_head(&self) -> Result<usize, String> {
        if self.pruned.borrow().is_none() {
            let st = PrunedHeadState::build(self)?;
            *self.pruned.borrow_mut() = Some(st);
        }
        Ok(self.pruned.borrow().as_ref().unwrap().total_bytes)
    }

    pub fn pruned_head_ready(&self) -> bool {
        self.pruned.borrow().is_some()
    }

    fn kg_ptrs(&self) -> (u64, u64, f32) {
        let alpha = self.alpha.get();
        if alpha != 0.0 {
            if let Some(kg) = self.w.ko_gate.as_ref() {
                return (kg.v.as_raw(), kg.u.as_raw(), alpha);
            }
        }
        (0u64, 0u64, 0.0f32)
    }

    /// 드래프터 `lm_head` 초고속 2-bit 스캔 → 상위 64시드 exact `plain8` → `cval/cidx [m][16]` 직출력(m ≤ 8).
    pub(crate) fn pruned_draft_top16(
        &self,
        x_rot: u64,
        hfin: u64,
        out_cval: u64,
        out_cidx: u64,
        m: usize,
    ) -> Result<(), String> {
        let guard = self.pruned.borrow();
        let ph = guard.as_ref().ok_or("PrunedHead 미초기화")?;
        let lm = &self.w.lm_head;
        let (kg_v, kg_u, alpha) = self.kg_ptrs();
        let zero = 0u64;
        // 1) xnorm + KO-Gate vh
        {
            let (xn, vh) = (ph.xnorm, ph.vh);
            let mut p = kargs![x_rot, hfin, kg_v, alpha, xn, vh, zero, zero];
            unsafe { self.fit.launch("qwen4_pruned_prep_x_f32", [m as u32, 1, 1], 256, 0, &self.stream, &mut p)? };
        }
        // 2) 2-bit 스캔 (127 MiB)
        {
            let (xn, vh, wb2, sr, sv, si, ni, mi) =
                (ph.xnorm, ph.vh, ph.w_b2, lm.s_row, ph.seed_val, ph.seed_idx, VOCAB as i32, m as i32);
            let mut p = kargs![x_rot, xn, vh, kg_u, wb2, sr, sv, si, ni, mi];
            unsafe {
                self.fit
                    .launch("qwen4_pruned_scan_draft_b2_f32", [Q4P_CTAS as u32, 1, 1], 128, 0, &self.stream, &mut p)?
            };
        }
        // 3) 상위 64시드 exact plain8 → cval/cidx [m][16]
        {
            let (vh, u8p, sr, sv, si, ke, kt) = (ph.vh, lm.data, lm.s_row, ph.seed_val, ph.seed_idx, 64i32, 16i32);
            let mut p = kargs![x_rot, vh, kg_u, u8p, sr, sv, si, ke, kt, out_cval, out_cidx, zero];
            unsafe { self.fit.launch("qwen4_pruned_eval_seeds_f32", [m as u32, 1, 1], 256, 0, &self.stream, &mut p)? };
        }
        Ok(())
    }

    /// 타깃 `T=0` 100% 수학적 무손실 `lm_head` argmax (2-bit 스캔 + Cauchy-Schwarz 상한 + 생존 ~0.5% exact `plain8`).
    pub(crate) fn pruned_target_argmax(
        &self,
        x_rot: u64,
        hfin: u64,
        pv: u64,
        pi: u64,
        next_tok: u64,
        m: usize,
    ) -> Result<(), String> {
        let guard = self.pruned.borrow();
        let ph = guard.as_ref().ok_or("PrunedHead 미초기화")?;
        let lm = &self.w.lm_head;
        let (kg_v, kg_u, alpha) = self.kg_ptrs();
        let zero = 0u64;
        // 1) prep
        {
            let (xn, vh, sc, ov) = (ph.xnorm, ph.vh, ph.surv_cnt, ph.overflow);
            let mut p = kargs![x_rot, hfin, kg_v, alpha, xn, vh, sc, ov];
            unsafe { self.fit.launch("qwen4_pruned_prep_x_f32", [m as u32, 1, 1], 256, 0, &self.stream, &mut p)? };
        }
        // 2) 2-bit 스캔 + UB 기록
        {
            let (xn, vh, wb2, sr, e2, ub, sv, si, ni, mi) = (
                ph.xnorm, ph.vh, ph.w_b2, lm.s_row, ph.err2, ph.ub_buf, ph.seed_val, ph.seed_idx, VOCAB as i32,
                m as i32,
            );
            let mut p = kargs![x_rot, xn, vh, kg_u, wb2, sr, e2, ub, sv, si, ni, mi];
            unsafe {
                self.fit
                    .launch("qwen4_pruned_scan_target_b2_f32", [Q4P_CTAS as u32, 1, 1], 128, 0, &self.stream, &mut p)?
            };
        }
        // 3) 상위 16시드 exact → tau[m]
        {
            let (vh, u8p, sr, sv, si, ke, kt, tau) = (ph.vh, lm.data, lm.s_row, ph.seed_val, ph.seed_idx, 16i32, 1i32, ph.tau);
            let mut p = kargs![x_rot, vh, kg_u, u8p, sr, sv, si, ke, kt, zero, zero, tau];
            unsafe { self.fit.launch("qwen4_pruned_eval_seeds_f32", [m as u32, 1, 1], 256, 0, &self.stream, &mut p)? };
        }
        // 4) 생존 행 압축 수집
        {
            let (ub, tau, sids, sc, ov, ni) = (ph.ub_buf, ph.tau, ph.surv_ids, ph.surv_cnt, ph.overflow, VOCAB as i32);
            let mut p = kargs![ub, tau, sids, sc, ov, ni];
            unsafe { self.fit.launch("qwen4_pruned_collect_surv_f32", [128, m as u32, 1], 256, 0, &self.stream, &mut p)? };
        }
        // 5) 생존 행 exact plain8 argmax + 기존 argmax_final 재사용
        {
            let (vh, u8p, sr, sids, sc, ov, ni) = (ph.vh, lm.data, lm.s_row, ph.surv_ids, ph.surv_cnt, ph.overflow, VOCAB as i32);
            let mut p = kargs![x_rot, vh, kg_u, u8p, sr, sids, sc, ov, ni, pv, pi];
            unsafe { self.fit.launch("qwen4_pruned_surv_argmax_f32", [256, m as u32, 1], 256, 0, &self.stream, &mut p)? };
        }
        let mut p = kargs![pv, pi, next_tok];
        unsafe { self.lay.launch("qwen4_argmax_final_f32", [m as u32, 1, 1], 256, 0, &self.stream, &mut p) }
    }

    /// 타깃 `T>0` (`1 ≤ k ≤ 64`, 페널티 비활성) 100% 수학적 무손실 `lm_head` Top-K 추출 (3-bit 스캔 + 생존 ~1.65% exact).
    /// 검증창 그래프가 `skip_lm_head` 모드로 `v8.b.hrot`/`v8.b.hfin`까지 계산한 직후 호출한다.
    pub fn pruned_verify_topk(
        &self,
        rows: usize,
        k: usize,
        inv_temp: f32,
    ) -> Result<Vec<crate::qwen4_sampling::TopkRow>, String> {
        if rows == 0 || rows > MM || k == 0 || k > 64 {
            return Err(format!("pruned_verify_topk 범위 오류: rows={rows} k={k}"));
        }
        let (x_rot, hfin) = (self.v8.b.hrot, self.v8.b.hfin);
        let overflow_any = {
            let guard = self.pruned.borrow();
            let ph = guard.as_ref().ok_or("PrunedHead 미초기화")?;
            let lm = &self.w.lm_head;
            let (kg_v, kg_u, alpha) = self.kg_ptrs();
            let zero = 0u64;
            {
                let (xn, vh, sc, ov) = (ph.xnorm, ph.vh, ph.surv_cnt, ph.overflow);
                let mut p = kargs![x_rot, hfin, kg_v, alpha, xn, vh, sc, ov];
                unsafe { self.fit.launch("qwen4_pruned_prep_x_f32", [rows as u32, 1, 1], 256, 0, &self.stream, &mut p)? };
            }
            {
                let (xn, vh, wb2, wb3, sr, e3, ub, sv, si, ni, mi) = (
                    ph.xnorm, ph.vh, ph.w_b2, ph.w_b3, lm.s_row, ph.err3, ph.ub_buf, ph.seed_val, ph.seed_idx,
                    VOCAB as i32, rows as i32,
                );
                let mut p = kargs![x_rot, xn, vh, kg_u, wb2, wb3, sr, e3, ub, sv, si, ni, mi];
                unsafe {
                    self.fit
                        .launch("qwen4_pruned_scan_target_b3_f32", [Q4P_CTAS as u32, 1, 1], 128, 0, &self.stream, &mut p)?
                };
            }
            {
                let ke = (k * 2).clamp(32, 64) as i32;
                let kt = k as i32;
                let (vh, u8p, sr, sv, si, tau) = (ph.vh, lm.data, lm.s_row, ph.seed_val, ph.seed_idx, ph.tau);
                let mut p = kargs![x_rot, vh, kg_u, u8p, sr, sv, si, ke, kt, zero, zero, tau];
                unsafe { self.fit.launch("qwen4_pruned_eval_seeds_f32", [rows as u32, 1, 1], 256, 0, &self.stream, &mut p)? };
            }
            {
                let (ub, tau, sids, sc, ov, ni) = (ph.ub_buf, ph.tau, ph.surv_ids, ph.surv_cnt, ph.overflow, VOCAB as i32);
                let mut p = kargs![ub, tau, sids, sc, ov, ni];
                unsafe { self.fit.launch("qwen4_pruned_collect_surv_f32", [128, rows as u32, 1], 256, 0, &self.stream, &mut p)? };
            }
            {
                let (vh, u8p, sr, sids, sc, sval) = (ph.vh, lm.data, lm.s_row, ph.surv_ids, ph.surv_cnt, ph.surv_val);
                let mut p = kargs![x_rot, vh, kg_u, u8p, sr, sids, sc, sval];
                unsafe { self.fit.launch("qwen4_pruned_surv_eval_f32", [64, rows as u32, 1], 256, 0, &self.stream, &mut p)? };
            }
            {
                let (sval, sids, sc, ki, ov, oi, os) =
                    (ph.surv_val, ph.surv_ids, ph.surv_cnt, k as i32, self.smp.val, self.smp.idx, self.smp.stats);
                let mut p = kargs![sval, sids, sc, inv_temp, ki, ov, oi, os];
                unsafe { self.fit.launch("qwen4_pruned_surv_topk_f32", [rows as u32, 1, 1], 256, 0, &self.stream, &mut p)? };
            }
            let mut ov_raw = [0u8; MM * 4];
            self.drv.memcpy_d2h_async_at(&mut ov_raw[..rows * 4], ph.overflow, &self.stream).map_err(|e| e.to_string())?;
            let mut pin_stats = self.smp.pin_stats.borrow_mut();
            let mut pin_val = self.smp.pin_val.borrow_mut();
            let mut pin_idx = self.smp.pin_idx.borrow_mut();
            let stats_len = rows * 4 * 4;
            let cand_len = rows * k * 4;
            self.drv
                .memcpy_d2h_async_at(&mut pin_stats.as_mut_slice()[..stats_len], self.smp.stats, &self.stream)
                .map_err(|e| e.to_string())?;
            self.drv
                .memcpy_d2h_async_at(&mut pin_val.as_mut_slice()[..cand_len], self.smp.val, &self.stream)
                .map_err(|e| e.to_string())?;
            self.drv
                .memcpy_d2h_async_at(&mut pin_idx.as_mut_slice()[..cand_len], self.smp.idx, &self.stream)
                .map_err(|e| e.to_string())?;
            self.synchronize()?;
            let mut any_ov = false;
            for r in 0..rows {
                if i32::from_le_bytes([ov_raw[4 * r], ov_raw[4 * r + 1], ov_raw[4 * r + 2], ov_raw[4 * r + 3]]) != 0 {
                    any_ov = true;
                }
            }
            if !any_ov {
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
                    out.push(crate::qwen4_sampling::TopkRow { cands, max_logit, lse_scaled });
                }
                return Ok(out);
            }
            any_ov
        };
        // 극희귀 오버플로 시 full lm_head 폴백(100% 무손실 불변식)
        let _ = overflow_any;
        self.finish_verify_full_lm_head(rows)?;
        self.extract_verify_topk(rows, k, inv_temp)
    }

    /// 진단용: 마지막 생존 행 수(rows개)를 읽어 반환한다.
    pub fn read_pruned_surv_counts(&self, rows: usize) -> Result<Vec<i32>, String> {
        let guard = self.pruned.borrow();
        let ph = guard.as_ref().ok_or("PrunedHead 미초기화")?;
        let mut raw = vec![0u8; rows * 4];
        self.drv.memcpy_d2h_async_at(&mut raw, ph.surv_cnt, &self.stream).map_err(|e| e.to_string())?;
        self.synchronize()?;
        Ok(raw.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    /// 진단용: xnorm/tau/seed/ub/err 일부를 읽어 문자열로 반환한다.
    pub fn debug_pruned_stats(&self) -> Result<String, String> {
        let guard = self.pruned.borrow();
        let ph = guard.as_ref().ok_or("PrunedHead 미초기화")?;
        let rd_f32 = |ptr: u64, n: usize| -> Result<Vec<f32>, String> {
            let mut b = vec![0u8; n * 4];
            self.drv.memcpy_d2h_async_at(&mut b, ptr, &self.stream).map_err(|e| e.to_string())?;
            self.synchronize()?;
            Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        };
        let rd_i32 = |ptr: u64, n: usize| -> Result<Vec<i32>, String> {
            let mut b = vec![0u8; n * 4];
            self.drv.memcpy_d2h_async_at(&mut b, ptr, &self.stream).map_err(|e| e.to_string())?;
            self.synchronize()?;
            Ok(b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        };
        let rd_f16 = |ptr: u64, n: usize| -> Result<Vec<f32>, String> {
            let mut b = vec![0u8; n * 2];
            self.drv.memcpy_d2h_async_at(&mut b, ptr, &self.stream).map_err(|e| e.to_string())?;
            self.synchronize()?;
            Ok(b.chunks_exact(2)
                .map(|c| crate::f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        };
        let xn = rd_f32(ph.xnorm, 4)?;
        let vh = rd_f32(ph.vh, 4)?;
        let tau = rd_f32(ph.tau, 4)?;
        let sv = rd_f32(ph.seed_val, 8)?;
        let si = rd_i32(ph.seed_idx, 8)?;
        let e2 = rd_f16(ph.err2, 4)?;
        let e3 = rd_f16(ph.err3, 4)?;
        let ub = rd_f16(ph.ub_buf, 8)?;
        Ok(format!("xn={xn:.3?} vh={vh:.3?} tau={tau:.3?} e2={e2:.4?} e3={e3:.4?} ub0={ub:.2?} sv0={sv:.2?} si0={si:?}"))
    }
}
