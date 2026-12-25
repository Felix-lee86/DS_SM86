//! Qwen4 QSA(Query-Sparse Attention) GPU 경로(Phase 2B-1).
//!
//! `n_kv > 2051`에서 Full-Attn 층은 인덱서(4Q/1KV, dim 128)로 점수 상위 512블록(블록 = 4토큰)과 불완전 꼬리만 본다.
//! 커널은 `qwen4_qsa_sm86.cu`(수식 주석 참조). AR M=1(`full_attn`)과 M≤8 검증창(`full_attn_m`)이 같은 [`Qwen4Exec::qsa_attn`]을
//! 쓰므로 둘의 선택·어텐션 연산 순서가 동일하다(AR == 검증창 비트 일치 유지). `max_ctx ≤ 2051`이면 비활성(기존 dense 경로 그대로).

use crate::driver::{CudaDriver, DeviceBuf};
use crate::qwen4_gpu_exec::{dev_alloc, kargs, KMod, Qwen4Exec, KV_TOK_BYTES};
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
    idx_proj: u64,
    /// `[MM][4][128]` 인덱서 쿼리.
    qidx: u64,
    /// `[MM][stride]` 블록 점수.
    scores: u64,
    /// `[MM][512]` 선택 블록 인덱스.
    sel: u64,
    /// `[na][QSA_IKC_RING][128]` 원시 인덱서 키 링(직전 4토큰 블록 평균 전용).
    idxk: u64,
    /// `[na][ctx/4 + 1][128]` 블록 키(FP16, 256K에서 160 MiB).
    blkk: u64,
    stride: usize,
}

impl<'d> QsaState<'d> {
    pub(crate) fn idxk_ptr(&self) -> u64 {
        self.idxk
    }
    pub(crate) fn blkk_ptr(&self) -> u64 {
        self.blkk
    }
    pub(crate) fn stride(&self) -> usize {
        self.stride
    }

    pub(crate) fn new(
        drv: &'d CudaDriver,
        keep: &mut Vec<DeviceBuf<'d>>,
        k: KMod<'d>,
        na: usize,
        ctx: usize,
    ) -> Result<Self, String> {
        let stride = (ctx / QSA_RATIO + 1).next_multiple_of(8);
        Ok(Self {
            k,
            idx_proj: dev_alloc(drv, keep, MM * IDX_PROJ_N * 4)?,
            qidx: dev_alloc(drv, keep, MM * 512 * 4)?,
            scores: dev_alloc(drv, keep, MM * stride * 4)?,
            sel: dev_alloc(drv, keep, MM * QSA_TOPK * 4)?,
            idxk: dev_alloc(drv, keep, na * QSA_IKC_RING * 128 * 4)?,
            blkk: dev_alloc(drv, keep, na * stride * 128 * 2)?,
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
        let qs = self.qsa.as_ref().ok_or("QSA 비활성")?;
        let ctx = self.cfg.max_ctx;
        // 1) 인덱서 투영 [m][640]
        self.gemv_bf16_m(&self.stream, x, &a.index_qk_proj, qs.idx_proj, m)?;
        // 2) 인덱서 q(RMSNorm+RoPE) + 원시 키 저장(8192행 링)
        let (ip, qn, qi, ik) = (
            qs.idx_proj,
            a.index_q_layernorm.ptr,
            qs.qidx,
            qs.idxk + (ai * QSA_IKC_RING * 128 * 4) as u64,
        );
        let mut p = kargs![ip, qn, meta, qi, ik];
        unsafe { qs.k.launch("qwen4_qsa_prep_f32", [5, m as u32, 1], 128, 0, &self.stream, &mut p)? };
        // 3) 4번째 토큰에서 블록 키 완성(FP16)
        let (kn, bk) = (a.index_k_layernorm.ptr, qs.blkk + (ai * qs.stride * 128 * 2) as u64);
        let mut p = kargs![ik, kn, meta, bk];
        unsafe { qs.k.launch("qwen4_qsa_blockkey_f32", [m as u32, 1, 1], 128, 0, &self.stream, &mut p)? };
        // 4) 점수 + 5) 선택
        let (sc, stride) = (qs.scores, qs.stride as i32);
        let mut p = kargs![qi, bk, meta, sc, stride];
        let gx = (ctx / QSA_RATIO).div_ceil(64) as u32;
        unsafe { qs.k.launch("qwen4_qsa_score_f32", [gx, m as u32, 1], 256, 0, &self.stream, &mut p)? };
        let sel = qs.sel;
        let mut p = kargs![sc, meta, sel, stride];
        unsafe { qs.k.launch("qwen4_qsa_select_f32", [m as u32, 1, 1], 1024, 0, &self.stream, &mut p)? };
        // 6) 어텐션(FP16 KV / INT8 KV 분기)
        let kvb = if self.cfg.kv_fp16 { 2 } else { 1 };
        let kvo = (ai * ctx * KV_TOK_BYTES * kvb) as u64;
        let (kq, vq) = (self.b.kq + kvo, self.b.vq + kvo);
        if self.cfg.kv_fp16 {
            let mut p = kargs![q_in, g_in, kq, vq, meta, sel, out];
            unsafe { qs.k.launch("qwen4_attn_qsa_gate_f32", [16, m as u32, 1], 256, 0, &self.stream, &mut p) }
        } else {
            let so = (ai * ctx * 2 * 8 * 4) as u64;
            let (ks, vs) = (self.b.ks + so, self.b.vs + so);
            let mut p = kargs![q_in, g_in, kq, ks, vq, vs, meta, sel, out];
            unsafe { qs.k.launch("qwen4_attn_qsa_gate_i8_f32", [16, m as u32, 1], 256, 0, &self.stream, &mut p) }
        }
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
