//! DFlash2 5층 드래프터 형상 계약과 FITQ 스크래치 레이아웃.
//!
//! FITQ 추론 경로는 `.fitq` 드래프터를 사용하며, 레거시 NVFP4 `.basalt`
//! 가중치 매핑·적재 코드는 제거되었다.

use std::fmt;
use std::marker::PhantomData;

use crate::driver::CudaError;
use crate::muse_gpu_exec::{MUSE_VOCAB_SIZE, MUSE_VRAM_ALIGN};

/// 실제 Muse Glimmer 1.5 DFlash2 드래프터 형상/구조 상수.
pub const DFLASH_LAYERS: u32 = 5;
pub const DFLASH_BLOCK_SIZE: u32 = 16;
pub const DFLASH_MASK_TOKEN_ID: u32 = 201_818;
pub const DFLASH_TARGET_LAYERS: [u32; 5] = [1, 13, 25, 37, 49];
pub const DFLASH_HIDDEN_SIZE: u64 = 6_656;
pub const DFLASH_INTERMEDIATE_SIZE: u64 = 19_968;
pub const DFLASH_NUM_Q_HEADS: u32 = 32;
pub const DFLASH_NUM_KV_HEADS: u32 = 8;
pub const DFLASH_HEAD_DIM: u32 = 128;
pub const DFLASH_Q_DIM: u64 = DFLASH_NUM_Q_HEADS as u64 * DFLASH_HEAD_DIM as u64;
pub const DFLASH_KV_DIM: u64 = DFLASH_NUM_KV_HEADS as u64 * DFLASH_HEAD_DIM as u64;
pub const DFLASH_CONV_KERNEL: u32 = 2;
pub const DFLASH_CONV_GROUP: u32 = 16;
pub const DFLASH_CONV_DYN_DIM: u64 = 4 * DFLASH_HIDDEN_SIZE / DFLASH_CONV_GROUP as u64;
pub const DFLASH_SELECTOR_RANK: u32 = 256;
pub const DFLASH_SELECTOR_TOP_K: u32 = 16;
pub const DFLASH_SLIDING_WINDOW: u32 = 2_048;
pub const DFLASH_RING_CELLS: u64 = DFLASH_SLIDING_WINDOW as u64 + 64;
pub const DFLASH_VOCAB_SIZE: u64 = 202_048;
pub const DFLASH_ROPE_THETA: f32 = 500_000.0;
pub const DFLASH_RMS_EPS: f32 = 1e-5;
/// 검증 창(동적 DDTree M=32)에 해당하는 최대 행 수.
pub const DFLASH_MAX_ROWS: usize = 32;
/// 타깃 은닉 상태 캡처 버퍼가 수용하는 최대 행 수.
pub const DFLASH_CAPTURE_ROWS: usize = DFLASH_MAX_ROWS;
/// `dflash.*` 가중치 VRAM 예산.
pub const DFLASH_VRAM_BUDGET_BYTES: u64 = 2_200_000_000;

/// 드래프터 형상 계약.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DflashShapeSpec {
    pub layers: u32,
    pub hidden_size: u64,
    pub intermediate_size: u64,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub vocab_size: u64,
    pub block_size: u32,
    pub mask_token_id: u32,
    pub conv_kernel: u32,
    pub conv_group: u32,
    pub selector_rank: u32,
    pub selector_top_k: u32,
    pub sliding_window: u32,
    pub weight_group_size: u64,
}

impl Default for DflashShapeSpec {
    fn default() -> Self {
        Self {
            layers: DFLASH_LAYERS,
            hidden_size: DFLASH_HIDDEN_SIZE,
            intermediate_size: DFLASH_INTERMEDIATE_SIZE,
            num_q_heads: DFLASH_NUM_Q_HEADS,
            num_kv_heads: DFLASH_NUM_KV_HEADS,
            head_dim: DFLASH_HEAD_DIM,
            vocab_size: DFLASH_VOCAB_SIZE,
            block_size: DFLASH_BLOCK_SIZE,
            mask_token_id: DFLASH_MASK_TOKEN_ID,
            conv_kernel: DFLASH_CONV_KERNEL,
            conv_group: DFLASH_CONV_GROUP,
            selector_rank: DFLASH_SELECTOR_RANK,
            selector_top_k: DFLASH_SELECTOR_TOP_K,
            sliding_window: DFLASH_SLIDING_WINDOW,
            weight_group_size: 16,
        }
    }
}

impl DflashShapeSpec {
    pub fn muse_default() -> Self {
        Self::default()
    }

    pub fn validate(&self) -> Result<(), DflashWeightsError> {
        if self.layers != DFLASH_LAYERS {
            return Err(DflashWeightsError::InvalidSpec(format!(
                "드래프터 레이어 수는 {DFLASH_LAYERS}여야 함(현재 {})",
                self.layers
            )));
        }
        if self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_q_heads == 0
            || self.num_kv_heads == 0
            || self.head_dim == 0
            || self.vocab_size == 0
            || self.block_size == 0
            || self.conv_group == 0
            || self.weight_group_size == 0
        {
            return Err(DflashWeightsError::InvalidSpec(
                "드래프터 차원/헤드/블록은 1 이상이어야 함".into(),
            ));
        }
        let q_dim = self.q_dim()?;
        let kv_dim = self.kv_dim()?;
        let dyn_dim = self.conv_dyn_dim()?;
        for (name, dim) in [
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("q_dim", q_dim),
            ("kv_dim", kv_dim),
        ] {
            if dim % self.weight_group_size != 0 || dim % 128 != 0 {
                return Err(DflashWeightsError::InvalidSpec(format!(
                    "{name}={dim}이 정렬 조건의 배수가 아님"
                )));
            }
        }
        if self.hidden_size % u64::from(self.conv_group) != 0 {
            return Err(DflashWeightsError::InvalidSpec(
                "hidden_size가 conv_group의 배수가 아님".into(),
            ));
        }
        if self.conv_kernel != 2 {
            return Err(DflashWeightsError::InvalidSpec(
                "DFlash2 2-tap 컨볼루션만 지원".into(),
            ));
        }
        if dyn_dim == 0 || self.selector_rank == 0 || self.selector_rank > 1024 {
            return Err(DflashWeightsError::InvalidSpec(
                "conv dyn/selector rank 범위 오류".into(),
            ));
        }
        if self.selector_rank % 32 != 0 {
            return Err(DflashWeightsError::InvalidSpec(
                "selector_rank는 32의 배수여야 함".into(),
            ));
        }
        if self.block_size > 16 || self.mask_token_id as u64 >= self.vocab_size {
            return Err(DflashWeightsError::InvalidSpec(
                "block_size/mask_token_id 범위 오류".into(),
            ));
        }
        Ok(())
    }

    pub fn q_dim(&self) -> Result<u64, DflashWeightsError> {
        u64::from(self.num_q_heads)
            .checked_mul(u64::from(self.head_dim))
            .ok_or_else(|| DflashWeightsError::Overflow("q_dim".into()))
    }

    pub fn kv_dim(&self) -> Result<u64, DflashWeightsError> {
        u64::from(self.num_kv_heads)
            .checked_mul(u64::from(self.head_dim))
            .ok_or_else(|| DflashWeightsError::Overflow("kv_dim".into()))
    }

    pub fn conv_dyn_dim(&self) -> Result<u64, DflashWeightsError> {
        let groups = self
            .hidden_size
            .checked_div(u64::from(self.conv_group))
            .ok_or_else(|| DflashWeightsError::Overflow("conv groups".into()))?;
        groups
            .checked_mul(u64::from(self.conv_kernel) * 2)
            .ok_or_else(|| DflashWeightsError::Overflow("conv dyn".into()))
    }
}

/// DFlash 드래프터 형상/적재 오류.
#[derive(Debug, Clone, PartialEq)]
pub enum DflashWeightsError {
    InvalidSpec(String),
    Overflow(String),
    AllocationTooLarge(u64),
    Driver(CudaError),
}

impl fmt::Display for DflashWeightsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSpec(msg) => write!(f, "DFlash 형상 계약 오류: {msg}"),
            Self::Overflow(what) => write!(f, "DFlash 크기 계산 오버플로: {what}"),
            Self::AllocationTooLarge(bytes) => {
                write!(f, "DFlash 텐서 할당 크기가 usize 범위를 초과: {bytes} B")
            }
            Self::Driver(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for DflashWeightsError {}

impl From<CudaError> for DflashWeightsError {
    fn from(err: CudaError) -> Self {
        Self::Driver(err)
    }
}

fn checked_add(a: u64, b: u64, what: &str) -> Result<u64, DflashWeightsError> {
    a.checked_add(b)
        .ok_or_else(|| DflashWeightsError::Overflow(what.into()))
}

fn align_up(value: u64, align: u64) -> Result<u64, DflashWeightsError> {
    let rem = value % align;
    if rem == 0 {
        Ok(value)
    } else {
        checked_add(value, align - rem, "정렬 패딩")
    }
}

/// DFlash2 드래프터 고정 오프셋 스크래치 레이아웃.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DflashScratchLayout {
    pub capture_rows: usize,
    pub block_rows: usize,
    pub hidden: usize,
    pub inter: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub dyn_dim: usize,
    pub rank: usize,
    pub vocab_rows: usize,
    pub ring_cells: usize,
    pub taps: u64,
    pub ctx_act_bf16: u64,
    pub ctx_dacc: u64,
    pub ctx_tmp: u64,
    pub ctx_k: u64,
    pub ctx_v: u64,
    pub x: u64,
    pub xn: u64,
    pub bh: u64,
    pub dyn_buf: u64,
    pub bq: u64,
    pub bk: u64,
    pub bv: u64,
    pub bqo: u64,
    pub bao: u64,
    pub btmp: u64,
    pub gate: u64,
    pub up: u64,
    pub act_bf16: u64,
    pub normed_bf16: u64,
    pub top_ids: u64,
    pub top_lp: u64,
    pub sel_f32: u64,
    pub hraw: u64,
    pub draft_ids: u64,
    pub draft_conf: u64,
    pub block_tok: u64,
    pub block_pos: u64,
    pub ctx_pos: u64,
    pub ring_k: u64,
    pub ring_v: u64,
    pub ring_layer_bytes: u64,
    pub total_bytes: u64,
}

impl DflashScratchLayout {
    pub fn for_shape(spec: &DflashShapeSpec) -> Result<Self, DflashWeightsError> {
        let hidden = usize::try_from(spec.hidden_size)
            .map_err(|_| DflashWeightsError::AllocationTooLarge(spec.hidden_size))?;
        let inter = usize::try_from(spec.intermediate_size)
            .map_err(|_| DflashWeightsError::AllocationTooLarge(spec.intermediate_size))?;
        let q_dim = usize::try_from(spec.q_dim()?)
            .map_err(|_| DflashWeightsError::AllocationTooLarge(spec.hidden_size))?;
        let kv_dim = usize::try_from(spec.kv_dim()?)
            .map_err(|_| DflashWeightsError::AllocationTooLarge(spec.hidden_size))?;
        let dyn_dim = usize::try_from(spec.conv_dyn_dim()?)
            .map_err(|_| DflashWeightsError::AllocationTooLarge(spec.hidden_size))?;
        let rank = spec.selector_rank as usize;
        let vocab_rows = usize::try_from(spec.vocab_size)
            .map_err(|_| DflashWeightsError::AllocationTooLarge(spec.vocab_size))?;
        let ring_cells = spec.sliding_window as usize + 64;
        let capture_rows = DFLASH_CAPTURE_ROWS;
        let block_rows = spec.block_size as usize;
        if block_rows == 0 || block_rows > DFLASH_MAX_ROWS.min(16) {
            return Err(DflashWeightsError::InvalidSpec(
                "드래프터 블록 행 수 범위 오류".into(),
            ));
        }
        let mut cursor = 0u64;
        let mut take = |elems: usize, elem_bytes: usize, what: &str| -> Result<u64, DflashWeightsError> {
            let bytes = (elems as u64)
                .checked_mul(elem_bytes as u64)
                .ok_or_else(|| DflashWeightsError::Overflow(what.into()))?;
            let offset = align_up(cursor, MUSE_VRAM_ALIGN)?;
            cursor = checked_add(offset, bytes, what)?;
            Ok(offset)
        };
        let taps = take(5 * capture_rows * hidden, 4, "taps")?;
        let ctx_act_bf16 = take(capture_rows * hidden, 2, "ctx_act_bf16")?;
        let ctx_dacc = take(capture_rows * hidden, 4, "ctx_dacc")?;
        let ctx_tmp = take(capture_rows * hidden, 4, "ctx_tmp")?;
        let ctx_k = take(capture_rows * kv_dim, 4, "ctx_k")?;
        let ctx_v = take(capture_rows * kv_dim, 4, "ctx_v")?;
        let x = take(block_rows * hidden, 4, "x")?;
        let xn = take(block_rows * hidden, 4, "xn")?;
        let bh = take(block_rows * hidden, 4, "bh")?;
        let dyn_buf = take(block_rows * dyn_dim, 4, "dyn")?;
        let bq = take(block_rows * q_dim, 4, "bq")?;
        let bk = take(block_rows * kv_dim, 4, "bk")?;
        let bv = take(block_rows * kv_dim, 4, "bv")?;
        let bqo = take(block_rows * q_dim, 4, "bqo")?;
        let bao = take(block_rows * q_dim, 4, "bao")?;
        let btmp = take(block_rows * hidden, 4, "btmp")?;
        let gate = take(block_rows * inter, 4, "gate")?;
        let up = take(block_rows * inter, 4, "up")?;
        let act_bf16 = take(block_rows * inter, 2, "act_bf16")?;
        let normed_bf16 = take((block_rows - 1) * hidden, 2, "normed_bf16")?;
        let top_ids = take((block_rows - 1) * spec.selector_top_k as usize, 4, "top_ids")?;
        let top_lp = take((block_rows - 1) * spec.selector_top_k as usize, 4, "top_lp")?;
        let sel_f32 = take((block_rows - 1) * rank, 4, "sel_f32")?;
        let hraw = take(
            (block_rows - 1) * MUSE_VOCAB_SIZE as usize,
            4,
            "hraw",
        )?;
        let draft_ids = take(block_rows, 4, "draft_ids")?;
        let draft_conf = take(block_rows, 4, "draft_conf")?;
        let block_tok = take(block_rows, 4, "block_tok")?;
        let block_pos = take(block_rows, 4, "block_pos")?;
        let ctx_pos = take(capture_rows, 4, "ctx_pos")?;
        let ring_k = take(spec.layers as usize * ring_cells * kv_dim, 2, "ring_k")?;
        let ring_v = take(spec.layers as usize * ring_cells * kv_dim, 2, "ring_v")?;
        let ring_layer_bytes = (ring_cells as u64)
            .checked_mul(kv_dim as u64)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| DflashWeightsError::Overflow("ring layer bytes".into()))?;
        let total_bytes = align_up(cursor, MUSE_VRAM_ALIGN)?;
        Ok(Self {
            capture_rows,
            block_rows,
            hidden,
            inter,
            q_dim,
            kv_dim,
            dyn_dim,
            rank,
            vocab_rows,
            ring_cells,
            taps,
            ctx_act_bf16,
            ctx_dacc,
            ctx_tmp,
            ctx_k,
            ctx_v,
            x,
            xn,
            bh,
            dyn_buf,
            bq,
            bk,
            bv,
            bqo,
            bao,
            btmp,
            gate,
            up,
            act_bf16,
            normed_bf16,
            top_ids,
            top_lp,
            sel_f32,
            hraw,
            draft_ids,
            draft_conf,
            block_tok,
            block_pos,
            ctx_pos,
            ring_k,
            ring_v,
            ring_layer_bytes,
            total_bytes,
        })
    }

    pub fn layer_ring_offset(&self, layer: usize) -> u64 {
        layer as u64 * self.ring_layer_bytes
    }
}

/// FITQ 드래프터 모드에서 사용하는 자리표시자 가중치 핸들.
pub struct DflashVramWeights<'a> {
    pub shape: DflashShapeSpec,
    pub vram_bytes: u64,
    _marker: PhantomData<&'a ()>,
}

impl<'a> DflashVramWeights<'a> {
    pub(crate) fn empty_for_fitq() -> Self {
        Self {
            shape: DflashShapeSpec::default(),
            vram_bytes: 0,
            _marker: PhantomData,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_layout_is_aligned_and_covers_ring() {
        let spec = DflashShapeSpec::default();
        spec.validate().unwrap();
        let layout = DflashScratchLayout::for_shape(&spec).unwrap();
        assert_eq!(layout.block_rows, 16);
        assert_eq!(layout.capture_rows, DFLASH_CAPTURE_ROWS);
        assert_eq!(layout.total_bytes % MUSE_VRAM_ALIGN, 0);
        assert!(layout.ring_v > layout.ring_k);
        assert_eq!(layout.layer_ring_offset(1), layout.ring_layer_bytes);
    }
}
