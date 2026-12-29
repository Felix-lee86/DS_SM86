//! Qwen4 QSA(Query-Sparse Attention) GPU 경로(Phase 2B-1).
//!
//! `n_kv > 2051`에서 Full-Attn 층은 인덱서(4Q/1KV, dim 128)로 점수 상위 512블록(블록 = 4토큰)과 불완전 꼬리만 본다.
//! 커널은 `qwen4_qsa_sm86.cu`(수식 주석 참조). AR M=1(`full_attn`)과 M≤8 검증창(`full_attn_m`)이 같은 [`Qwen4Exec::qsa_attn`]을
//! 쓰므로 둘의 선택·어텐션 연산 순서가 동일하다(AR == 검증창 비트 일치 유지). `max_ctx ≤ 2051`이면 비활성(기존 dense 경로 그대로).

use crate::driver::{CudaDriver, DeviceBuf};
use crate::qwen4_gpu_exec::{dev_alloc, kargs, KMod, Qwen4Exec};
use crate::qwen4_slots::{qsa_blkk_stride, SlotBuf, SlotLayout};
use crate::qwen4_verify::MM;
use crate::qwen4_weights::Qwen4FullAttn;

/// 커널 cubin 이름.
pub const QWEN4_QSA_STEM: &str = "qwen4_qsa_sm86";
/// 이 길이 이하의 `n_kv`는 dense(= 예산 2048 + 비율 4 − 1).
pub const QSA_DENSE_MAX: usize = 2051;
/// 점수 상위 블록 수(예산 2048 / 비율 4).
pub const QSA_TOPK: usize = 512;
/// 원시 인덱서 키 링 슬롯 수(`qwen4_qsa_sm86.cu::Q4Q_IKC_RING`과 일치; 256K 기준 1.25 GiB → 40 MiB, 비트 동일).
pub const QSA_IKC_RING: usize = 8192;
const QSA_RATIO: usize = 4;
const IDX_PROJ_N: usize = 640; // (4 + 1) × 128

/// QSA 디바이스 버퍼(스크래치는 행 M개, 키 캐시는 Full-Attn 층 `na`개).
pub(crate) struct QsaState<'d> {
    pub(crate) k: KMod<'d>,
    /// `[MM][640]` 인덱서 투영.
    pub(crate) idx_proj: u64,
    /// `[MM][4][128]` 인덱서 쿼리.
    qidx: u64,
    /// `[MM][stride]` 블록 점수.
    scores: u64,
    /// `[MM][512]` 선택 블록 인덱스.
    sel: u64,
    /// `[n_slots][na][QSA_IKC_RING][128]` 원시 인덱서 키 링 할당 시작(슬롯 0, 직전 4토큰 블록 평균 전용).
    pub(crate) idxk: u64,
    /// `[n_slots][na][ctx/4 + 1][128]` 블록 키 할당 시작(슬롯 0, FP16, 256K에서 슬롯당 160 MiB).
    pub(crate) blkk: u64,
    /// Q4 GQA Split-KV 부분 결과: `[MM][16][8][2]` (m, l) + `[MM][16][8][256]` (acc, 1.0 MiB).
    gqa_ml: u64,
    gqa_acc: u64,
    stride: usize,
}

impl<'d> QsaState<'d> {
    pub(crate) fn stride(&self) -> usize {
        self.stride
    }

    pub(crate) fn new(
        drv: &'d CudaDriver,
        keep: &mut Vec<DeviceBuf<'d>>,
        k: KMod<'d>,
        slots: &SlotLayout,
    ) -> Result<Self, String> {
        let stride = qsa_blkk_stride(slots.slot_ctx);
        Ok(Self {
            k,
            idx_proj: dev_alloc(drv, keep, MM * IDX_PROJ_N * 4)?,
            qidx: dev_alloc(drv, keep, MM * 512 * 4)?,
            scores: dev_alloc(drv, keep, MM * stride * 4)?,
            sel: dev_alloc(drv, keep, MM * QSA_TOPK * 4)?,
            idxk: dev_alloc(drv, keep, slots.alloc_bytes(SlotBuf::QsaIdxk))?,
            blkk: dev_alloc(drv, keep, slots.alloc_bytes(SlotBuf::QsaBlkk))?,
            gqa_ml: dev_alloc(drv, keep, MM * 16 * 8 * 2 * 4)?,
            gqa_acc: dev_alloc(drv, keep, MM * 16 * 8 * 256 * 4)?,
            stride,
        })
    }
}

impl<'d> Qwen4Exec<'d> {
    /// QSA 활성 여부(`max_ctx > 2051`).
    pub fn qsa_enabled(&self) -> bool {
        self.qsa.is_some()
    }

    /// Full-Attn 1층의 어텐션 본체(prep/KV 기록 이후): 인덱서 투영·점수·top-k·희소(또는 dense) 어텐션.
    /// `x` = HC 믹스 입력 `blk_in`([m][2048]), `meta` = 디바이스 메타(`meta[0] = pos`).
    /// `idx_precomputed`: `side` 스트림에서 `index_qk_proj`를 이미 계산해 둔 경우 true.
    /// 입력 `q_in`/`g_in`([m][4096]), 출력 `out`([m][4096]). m ≤ 8.
    pub(crate) fn qsa_attn(
        &self,
        ai: usize,
        a: &Qwen4FullAttn,
        x: u64,
        meta: u64,
        q_in: u64,
        g_in: u64,
        out: u64,
        m: usize,
    ) -> Result<(), String> {
        self.qsa_attn_inner(ai, a, x, meta, q_in, g_in, out, m, false)
    }

    pub(crate) fn qsa_idx_proj_on(
        &self,
        st: &crate::driver::CudaStream<'d>,
        a: &Qwen4FullAttn,
        x: u64,
        m: usize,
    ) -> Result<(), String> {
        let qs = self.qsa.as_ref().ok_or("QSA 비활성")?;
        self.gemv_bf16_m(st, x, &a.index_qk_proj, qs.idx_proj, m)
    }

    pub(crate) fn qsa_attn_inner(
        &self,
        ai: usize,
        a: &Qwen4FullAttn,
        x: u64,
        meta: u64,
        q_in: u64,
        g_in: u64,
        out: u64,
        m: usize,
        idx_precomputed: bool,
    ) -> Result<(), String> {
        let qs = self.qsa.as_ref().ok_or("QSA 비활성")?;
        let ctx = self.cfg.max_ctx;
        // 1) 인덱서 투영 [m][640] (side 스트림 사전 계산이 아닐 때만)
        if !idx_precomputed {
            self.gemv_bf16_m(&self.stream, x, &a.index_qk_proj, qs.idx_proj, m)?;
        }
        // 2) 인덱서 q(RMSNorm+RoPE) + 원시 키 저장(8192행 링)
        let (ip, qn, qi, ik) = (
            qs.idx_proj,
            a.index_q_layernorm.ptr,
            qs.qidx,
            self.sp().idxk + (ai * QSA_IKC_RING * 128 * 4) as u64,
        );
        let mut p = kargs![ip, qn, meta, qi, ik];
        unsafe { qs.k.launch("qwen4_qsa_prep_f32", [5, m as u32, 1], 128, 0, &self.stream, &mut p)? };
        // 3) 4번째 토큰에서 블록 키 완성(FP16)
        let (kn, bk) = (a.index_k_layernorm.ptr, self.sp().blkk + (ai * qs.stride * 128 * 2) as u64);
        let mut p = kargs![ik, kn, meta, bk];
        unsafe { qs.k.launch("qwen4_qsa_blockkey_f32", [m as u32, 1, 1], 128, 0, &self.stream, &mut p)? };
        // 4) 점수(FP16 TC 1회 blkk 공유 로드, blkk 대역폭 8× 절감) + 5) 2패스 FP16 radix 선택
        let (sc, stride, rows) = (qs.scores, qs.stride as i32, m as i32);
        let mut p = kargs![qi, bk, meta, sc, stride, rows];
        let gx = (ctx / QSA_RATIO).div_ceil(64).min(256) as u32;
        unsafe { qs.k.launch("qwen4_qsa_score_tc_f16", [gx, 1, 1], 128, 0, &self.stream, &mut p)? };
        let sel = qs.sel;
        let mut p = kargs![sc, meta, sel, stride];
        unsafe { qs.k.launch("qwen4_qsa_select_f16", [m as u32, 1, 1], 1024, 0, &self.stream, &mut p)? };
        // 6) Q4 GQA-8Q 공유 KV + Split-KV(8) 어텐션(FP16 KV / INT8 KV 분기, Far면 Near/Far 분기 직독)
        let kv = self.kv_active(ai);
        let (kq, vq) = (kv.kq, kv.vq);
        let (pml, pacc) = (qs.gqa_ml, qs.gqa_acc);
        if self.cfg.kv_fp16 {
            let mut p = kargs![q_in, kq, vq, meta, sel, pml, pacc];
            unsafe {
                qs.k.launch("qwen4_attn_qsa_gqa_f16_tc_part", [2, m as u32, 8], 128, 0, &self.stream, &mut p)?
            };
        } else if self.far_on() {
            let (ks, vs, kqf, ksf, vqf, vsf) = (kv.ks, kv.vs, kv.kqf, kv.ksf, kv.vqf, kv.vsf);
            let near = self.slots.near_cap as i32;
            let mut p = kargs![q_in, kq, ks, vq, vs, meta, sel, pml, pacc, kqf, ksf, vqf, vsf, near];
            unsafe {
                qs.k.launch("qwen4_attn_qsa_gqa_i8_tc_far_part", [2, m as u32, 8], 128, 0, &self.stream, &mut p)?
            };
        } else {
            let (ks, vs) = (kv.ks, kv.vs);
            let mut p = kargs![q_in, kq, ks, vq, vs, meta, sel, pml, pacc];
            unsafe {
                qs.k.launch("qwen4_attn_qsa_gqa_i8_tc_part", [2, m as u32, 8], 128, 0, &self.stream, &mut p)?
            };
        }
        let mut p = kargs![pml, pacc, g_in, out];
        unsafe { qs.k.launch("qwen4_attn_qsa_gqa_merge_f32", [16, m as u32, 1], 256, 0, &self.stream, &mut p) }
    }

    /// C4 배치 Spec 슬롯 그룹(행 `row0..row0+m` = 슬롯 `g.slot`의 연속 위치)의 QSA 어텐션 본체.
    /// [`Self::qsa_attn_inner`](인덱서 투영 사전 계산)와 같은 커널·순서를 그룹 행 오프셋과 슬롯 상태 주소로 런치한다.
    pub(crate) fn qsa_attn_group(
        &self,
        ai: usize,
        a: &Qwen4FullAttn,
        kv: crate::qwen4_gpu_exec::KvLayer,
        g: &crate::qwen4_verify::SpecGrp,
        q_in: u64,
        g_in: u64,
        out: u64,
    ) -> Result<(), String> {
        let qs = self.qsa.as_ref().ok_or("배치 Spec은 QSA 활성(slot_ctx > 2051)이 필요하다")?;
        let (ctx, m, r, meta) = (self.cfg.max_ctx, g.m, g.row0, g.meta);
        let (ip, qn, qi, ik) = (
            qs.idx_proj + (r * IDX_PROJ_N * 4) as u64,
            a.index_q_layernorm.ptr,
            qs.qidx + (r * 512 * 4) as u64,
            g.sp.idxk + (ai * QSA_IKC_RING * 128 * 4) as u64,
        );
        let mut p = kargs![ip, qn, meta, qi, ik];
        unsafe { qs.k.launch("qwen4_qsa_prep_f32", [5, m as u32, 1], 128, 0, &self.stream, &mut p)? };
        let (kn, bk) = (a.index_k_layernorm.ptr, g.sp.blkk + (ai * qs.stride * 128 * 2) as u64);
        let mut p = kargs![ik, kn, meta, bk];
        unsafe { qs.k.launch("qwen4_qsa_blockkey_f32", [m as u32, 1, 1], 128, 0, &self.stream, &mut p)? };
        let (sc, stride, rows) = (qs.scores + (r * qs.stride * 2) as u64, qs.stride as i32, m as i32);
        let mut p = kargs![qi, bk, meta, sc, stride, rows];
        let gx = (ctx / QSA_RATIO).div_ceil(64).min(256) as u32;
        unsafe { qs.k.launch("qwen4_qsa_score_tc_f16", [gx, 1, 1], 128, 0, &self.stream, &mut p)? };
        let sel = qs.sel + (r * QSA_TOPK * 4) as u64;
        let mut p = kargs![sc, meta, sel, stride];
        unsafe { qs.k.launch("qwen4_qsa_select_f16", [m as u32, 1, 1], 1024, 0, &self.stream, &mut p)? };
        let (kq, vq) = (kv.kq, kv.vq);
        let (pml, pacc) = (qs.gqa_ml + (r * 16 * 8 * 2 * 4) as u64, qs.gqa_acc + (r * 16 * 8 * 256 * 4) as u64);
        if self.cfg.kv_fp16 {
            let mut p = kargs![q_in, kq, vq, meta, sel, pml, pacc];
            unsafe { qs.k.launch("qwen4_attn_qsa_gqa_f16_tc_part", [2, m as u32, 8], 128, 0, &self.stream, &mut p)? };
        } else if self.far_on() {
            let (ks, vs, kqf, ksf, vqf, vsf) = (kv.ks, kv.vs, kv.kqf, kv.ksf, kv.vqf, kv.vsf);
            let near = self.slots.near_cap as i32;
            let mut p = kargs![q_in, kq, ks, vq, vs, meta, sel, pml, pacc, kqf, ksf, vqf, vsf, near];
            unsafe {
                qs.k.launch("qwen4_attn_qsa_gqa_i8_tc_far_part", [2, m as u32, 8], 128, 0, &self.stream, &mut p)?
            };
        } else {
            let (ks, vs) = (kv.ks, kv.vs);
            let mut p = kargs![q_in, kq, ks, vq, vs, meta, sel, pml, pacc];
            unsafe { qs.k.launch("qwen4_attn_qsa_gqa_i8_tc_part", [2, m as u32, 8], 128, 0, &self.stream, &mut p)? };
        }
        let mut p = kargs![pml, pacc, g_in, out];
        unsafe { qs.k.launch("qwen4_attn_qsa_gqa_merge_f32", [16, m as u32, 1], 256, 0, &self.stream, &mut p) }
    }

    /// C4 배치 AR(행 r = 슬롯 `slot[r]`의 위치 `pos[r]`)의 QSA 어텐션 본체. 인덱서 투영은 `full_attn_m`이 이미 계산했다.
    /// 원시/블록 키·점수·선택·GQA는 행별 슬롯 파티션에 접근하는 `*_batch_slot_*` 커널(M=1 산술 그대로), 병합은 행 독립이라 공용.
    pub(crate) fn qsa_attn_batch(
        &self,
        ai: usize,
        a: &Qwen4FullAttn,
        q_in: u64,
        g_in: u64,
        out: u64,
        m: usize,
    ) -> Result<(), String> {
        let qs = self.qsa.as_ref().ok_or("배치 AR은 QSA 활성(slot_ctx > 2051)이 필요하다")?;
        let (ctx, sb, l) = (self.cfg.max_ctx, self.slot_base, &self.slots);
        let bm = self.batch_meta_ptr()?;
        let (ip, qn, qi) = (qs.idx_proj, a.index_q_layernorm.ptr, qs.qidx);
        let (ik, iks) = (sb.idxk + (ai * QSA_IKC_RING * 128 * 4) as u64, l.stride(SlotBuf::QsaIdxk) as u64);
        let mut p = kargs![ip, qn, bm, qi, ik, iks];
        unsafe { qs.k.launch("qwen4_qsa_prep_batch_slot_f32", [5, m as u32, 1], 128, 0, &self.stream, &mut p)? };
        let (kn, bk, bks) = (a.index_k_layernorm.ptr, sb.blkk + (ai * qs.stride * 128 * 2) as u64, l.stride(SlotBuf::QsaBlkk) as u64);
        let mut p = kargs![ik, iks, kn, bm, bk, bks];
        unsafe { qs.k.launch("qwen4_qsa_blockkey_batch_slot_f32", [m as u32, 1, 1], 128, 0, &self.stream, &mut p)? };
        let (sc, stride, sel) = (qs.scores, qs.stride as i32, qs.sel);
        let gx = (ctx / QSA_RATIO).div_ceil(64).min(256) as u32;
        let mut p = kargs![qi, bk, bks, bm, sc, stride];
        unsafe { qs.k.launch("qwen4_qsa_score_tc_batch_slot_f16", [gx, m as u32, 1], 128, 0, &self.stream, &mut p)? };
        let mut p = kargs![sc, bm, sel, stride];
        unsafe { qs.k.launch("qwen4_qsa_select_batch_slot_f16", [m as u32, 1, 1], 1024, 0, &self.stream, &mut p)? };
        let kv = self.kv_slot0(ai);
        let (kq, vq, kvs) = (kv.kq, kv.vq, l.stride(SlotBuf::Kq) as u64);
        let (pml, pacc) = (qs.gqa_ml, qs.gqa_acc);
        if self.cfg.kv_fp16 {
            let mut p = kargs![q_in, kq, vq, kvs, bm, sel, pml, pacc];
            unsafe {
                qs.k.launch("qwen4_attn_qsa_gqa_f16_tc_batch_slot_part", [2, m as u32, 8], 128, 0, &self.stream, &mut p)?
            };
        } else if self.far_on() {
            let (ks, vs, scs) = (kv.ks, kv.vs, l.stride(SlotBuf::Ks) as u64);
            let (kqf, ksf, vqf, vsf, fst, near) = (kv.kqf, kv.ksf, kv.vqf, kv.vsf, l.far_stride() as u64, l.near_cap as i32);
            let mut p = kargs![q_in, kq, ks, vq, vs, kvs, scs, bm, sel, pml, pacc, kqf, ksf, vqf, vsf, fst, near];
            unsafe {
                qs.k.launch("qwen4_attn_qsa_gqa_i8_tc_batch_slot_far_part", [2, m as u32, 8], 128, 0, &self.stream, &mut p)?
            };
        } else {
            let (ks, vs, scs) = (kv.ks, kv.vs, l.stride(SlotBuf::Ks) as u64);
            let mut p = kargs![q_in, kq, ks, vq, vs, kvs, scs, bm, sel, pml, pacc];
            unsafe {
                qs.k.launch("qwen4_attn_qsa_gqa_i8_tc_batch_slot_part", [2, m as u32, 8], 128, 0, &self.stream, &mut p)?
            };
        }
        let mut p = kargs![pml, pacc, g_in, out];
        unsafe { qs.k.launch("qwen4_attn_qsa_gqa_merge_f32", [16, m as u32, 1], 256, 0, &self.stream, &mut p) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qsa_constants_match_model_config() {
        // config: qsa_budget 2048, qsa_compress_ratio 4 → dense 한계 = 2048 + 4 − 1, top-k 블록 = 2048 / 4.
        assert_eq!(QSA_DENSE_MAX, 2048 + 4 - 1);
        assert_eq!(QSA_TOPK, 2048 / QSA_RATIO);
        assert_eq!(IDX_PROJ_N, 5 * 128);
        assert!(QSA_IKC_RING.is_power_of_two() && QSA_IKC_RING >= 4096 + QSA_RATIO);
    }
}
