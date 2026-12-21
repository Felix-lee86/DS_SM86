//! Muse Glimmer 1.5 `dflash.*` (DFlash2 5층 드래프터) 가중치 매핑·VRAM 스트리밍 로더.
//!
//! 실제 `Muse-Glimmer-1.5-30B-NVFP4.basalt` v2(선택적 `meta.drafter` 동반)의
//! `dflash.*` 텐서 125개(BF16 45 + NVFP4 40 + F32 40)를 그대로 반영한다.
//!
//! - 전역: `dflash.fc.{0..4}.weight` NVFP4 `[H, H]` + `.scale` F32,
//!   `dflash.hidden_norm.weight`/`dflash.norm.weight` BF16 `[H]`,
//!   `dflash.selector.hidden.weight` BF16 `[H, 256]`,
//!   `dflash.selector.pred`/`succ` BF16 `[256, 202048]`.
//! - 각 5층: `attn_norm`/`post_attention_norm` BF16 `[H]`,
//!   `attn_q_norm`/`attn_k_norm` BF16 `[128]`,
//!   `attn_conv.base`/`ffn_conv.base` BF16 `[H, 2, 2]`(저장 순서 `[outer][tap][H]`),
//!   `attn_conv.weight`/`ffn_conv.weight` BF16 `[4H/16, H]`(저장 순서 `[dyn][H]`),
//!   `attn_q` `[H, 4096]`, `attn_k`/`attn_v` `[H, 1024]`, `attn_output` `[4096, H]`,
//!   `ffn_gate`/`ffn_up` `[H, 19968]`, `ffn_down` `[19968, H]` NVFP4 + `.scale` F32.
//!
//! NVFP4 가중치는 기존 Muse 로더와 동일하게 128행×4그룹 타일 스케일을
//! VRAM 적재 시 1회 row-major로 선형화한다. 모든 GPU 할당·복사는
//! [`DflashVramWeights::load`] 시점에 1회 수행한다.

use std::fmt;

use ds_core::WeightPack;

use crate::driver::{CUcontext, CudaDriver, CudaError, CudaStream, DeviceBuf, CU_STREAM_NON_BLOCKING};
use crate::muse_weights::{untile_nvfp4_scales, MUSE_VRAM_ALIGN};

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
pub const DFLASH_CONV_DYN_DIM: u64 =
    4 * DFLASH_HIDDEN_SIZE / DFLASH_CONV_GROUP as u64;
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
/// `dflash.*` 가중치 VRAM 예산(실측 1,870,207,648 B + 정렬 여유).
pub const DFLASH_VRAM_BUDGET_BYTES: u64 = 2_200_000_000;

/// `dflash.*` 텐서 저장 형식.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DflashTensorStorage {
    NvFp4,
    Bf16,
    F32,
}

/// `dflash.*` 텐서 역할.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DflashWeightRole {
    FcWeight(u32),
    FcScale(u32),
    HiddenNorm,
    Norm,
    SelectorHidden,
    SelectorPred,
    SelectorSucc,
    LayerAttnNorm,
    LayerPostAttentionNorm,
    LayerAttnQNorm,
    LayerAttnKNorm,
    LayerAttnConvBase,
    LayerAttnConvWeight,
    LayerFfnConvBase,
    LayerFfnConvWeight,
    LayerAttnQ,
    LayerAttnK,
    LayerAttnV,
    LayerAttnOutput,
    LayerFfnGate,
    LayerFfnUp,
    LayerFfnDown,
    LayerAttnQScale,
    LayerAttnKScale,
    LayerAttnVScale,
    LayerAttnOutputScale,
    LayerFfnGateScale,
    LayerFfnUpScale,
    LayerFfnDownScale,
}

/// 드래프터 형상 계약. 기본값은 실제 Muse Glimmer 1.5 30B 팩 실측값이다.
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
        {
            return Err(DflashWeightsError::InvalidSpec(
                "드래프터 차원/헤드/블록은 1 이상이어야 함".into(),
            ));
        }
        if self.weight_group_size == 0 {
            return Err(DflashWeightsError::InvalidSpec(
                "NVFP4 weight_group_size는 1 이상".into(),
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
            if dim % self.weight_group_size != 0 {
                return Err(DflashWeightsError::InvalidSpec(format!(
                    "{name}={dim}이 NVFP4 그룹 {}의 배수가 아님",
                    self.weight_group_size
                )));
            }
        }
        for (name, rows) in [
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("q_dim", q_dim),
            ("kv_dim", kv_dim),
        ] {
            if rows % 128 != 0 {
                return Err(DflashWeightsError::InvalidSpec(format!(
                    "{name}={rows}는 128행 NVFP4 타일 배수여야 함"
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

/// `.basalt`에서 검증된 `dflash.*` 텐서 1건의 VRAM 매핑 정보.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DflashTensorRegion {
    pub name: String,
    pub role: DflashWeightRole,
    pub layer_index: Option<u32>,
    pub storage: DflashTensorStorage,
    pub shape: Vec<u64>,
    pub vram_offset: u64,
    pub vram_bytes: u64,
    pub byte_len: u64,
    pub payload_bytes: u64,
    pub scales_bytes: u64,
}

impl DflashTensorRegion {
    pub fn payload_vram_offset(&self) -> Result<u64, DflashWeightsError> {
        Ok(self.vram_offset)
    }

    pub fn scales_vram_offset(&self) -> Result<Option<u64>, DflashWeightsError> {
        if self.scales_bytes == 0 {
            return Ok(None);
        }
        self.vram_offset
            .checked_add(self.payload_bytes)
            .map(Some)
            .ok_or_else(|| DflashWeightsError::Overflow("scales vram offset".into()))
    }
}

/// 레이어 1개(0..5)의 `dflash.blk.L.*` 매핑.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DflashLayerRegions {
    pub layer_index: u32,
    pub attn_norm: DflashTensorRegion,
    pub post_attention_norm: DflashTensorRegion,
    pub attn_q_norm: DflashTensorRegion,
    pub attn_k_norm: DflashTensorRegion,
    pub attn_conv_base: DflashTensorRegion,
    pub attn_conv_weight: DflashTensorRegion,
    pub ffn_conv_base: DflashTensorRegion,
    pub ffn_conv_weight: DflashTensorRegion,
    pub attn_q: DflashTensorRegion,
    pub attn_q_scale: DflashTensorRegion,
    pub attn_k: DflashTensorRegion,
    pub attn_k_scale: DflashTensorRegion,
    pub attn_v: DflashTensorRegion,
    pub attn_v_scale: DflashTensorRegion,
    pub attn_output: DflashTensorRegion,
    pub attn_output_scale: DflashTensorRegion,
    pub ffn_gate: DflashTensorRegion,
    pub ffn_gate_scale: DflashTensorRegion,
    pub ffn_up: DflashTensorRegion,
    pub ffn_up_scale: DflashTensorRegion,
    pub ffn_down: DflashTensorRegion,
    pub ffn_down_scale: DflashTensorRegion,
}

impl DflashLayerRegions {
    pub fn regions(&self) -> Vec<&DflashTensorRegion> {
        vec![
            &self.attn_norm,
            &self.post_attention_norm,
            &self.attn_q_norm,
            &self.attn_k_norm,
            &self.attn_conv_base,
            &self.attn_conv_weight,
            &self.ffn_conv_base,
            &self.ffn_conv_weight,
            &self.attn_q,
            &self.attn_q_scale,
            &self.attn_k,
            &self.attn_k_scale,
            &self.attn_v,
            &self.attn_v_scale,
            &self.attn_output,
            &self.attn_output_scale,
            &self.ffn_gate,
            &self.ffn_gate_scale,
            &self.ffn_up,
            &self.ffn_up_scale,
            &self.ffn_down,
            &self.ffn_down_scale,
        ]
    }
}

/// GPU 없이 검증 가능한 `dflash.*` VRAM 매핑.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DflashTensorMap {
    pub spec: DflashShapeSpec,
    pub fc_weights: [DflashTensorRegion; 5],
    pub fc_scales: [DflashTensorRegion; 5],
    pub hidden_norm: DflashTensorRegion,
    pub norm: DflashTensorRegion,
    pub selector_hidden: DflashTensorRegion,
    pub selector_pred: DflashTensorRegion,
    pub selector_succ: DflashTensorRegion,
    pub layers: Vec<DflashLayerRegions>,
    pub total_bytes: u64,
}

#[derive(Debug, Clone)]
struct ExpectedTensor {
    name: String,
    role: DflashWeightRole,
    layer_index: Option<u32>,
    storage: DflashTensorStorage,
    shape: Vec<u64>,
    payload_bytes: u64,
    scales_bytes: u64,
    byte_len: u64,
}

/// DFlash 드래프터 가중치 매핑·적재 오류.
#[derive(Debug, Clone, PartialEq)]
pub enum DflashWeightsError {
    /// 팩에 `dflash.*` 텐서가 없음(안전 폴백 대상).
    DrafterAbsent,
    InvalidSpec(String),
    Overflow(String),
    MissingTensor(String),
    ShapeMismatch { name: String, expected: Vec<u64>, actual: Vec<u64> },
    ByteLenMismatch { name: String, expected: u64, actual: u64 },
    MissingTensorData(String),
    TensorDataTooSmall { name: String, expected: u64, actual: u64 },
    BudgetExceeded { required: u64, budget: u64 },
    NullContext,
    AllocationTooLarge(u64),
    Driver(CudaError),
}

impl fmt::Display for DflashWeightsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DrafterAbsent => write!(f, "팩에 dflash.* 드래프터 텐서가 없음"),
            Self::InvalidSpec(msg) => write!(f, "DFlash 형상 계약 오류: {msg}"),
            Self::Overflow(what) => write!(f, "DFlash 크기 계산 오버플로: {what}"),
            Self::MissingTensor(name) => write!(f, "DFlash 필수 텐서 누락: {name}"),
            Self::ShapeMismatch { name, expected, actual } => write!(
                f,
                "DFlash 텐서 형상 불일치({name}): 기대 {expected:?}, 실제 {actual:?}"
            ),
            Self::ByteLenMismatch { name, expected, actual } => write!(
                f,
                "DFlash 텐서 바이트 불일치({name}): 기대 {expected}, 실제 {actual}"
            ),
            Self::MissingTensorData(name) => write!(f, "DFlash 텐서 데이터 조회 실패: {name}"),
            Self::TensorDataTooSmall { name, expected, actual } => write!(
                f,
                "DFlash 텐서 데이터 잘림({name}): 필요 {expected}, 실제 {actual}"
            ),
            Self::BudgetExceeded { required, budget } => write!(
                f,
                "DFlash VRAM 예산 초과: 필요 {required} B > 예산 {budget} B"
            ),
            Self::NullContext => write!(f, "CUDA 컨텍스트가 null입니다"),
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

fn checked_mul(a: u64, b: u64, what: &str) -> Result<u64, DflashWeightsError> {
    a.checked_mul(b)
        .ok_or_else(|| DflashWeightsError::Overflow(what.into()))
}

fn align_up(value: u64, align: u64) -> Result<u64, DflashWeightsError> {
    if align == 0 || !align.is_power_of_two() {
        return Err(DflashWeightsError::InvalidSpec(format!(
            "정렬 단위가 2의 거듭제곱이 아님: {align}"
        )));
    }
    let mask = align - 1;
    checked_add(value, mask, "정렬 패딩").map(|v| v & !mask)
}

fn shape_elements(shape: &[u64], name: &str) -> Result<u64, DflashWeightsError> {
    let mut elems = 1u64;
    for &dim in shape {
        if dim == 0 {
            return Err(DflashWeightsError::InvalidSpec(format!(
                "{name}: 0 차원은 허용되지 않음"
            )));
        }
        elems = checked_mul(elems, dim, name)?;
    }
    Ok(elems)
}

fn expected_tensors(spec: DflashShapeSpec) -> Result<Vec<ExpectedTensor>, DflashWeightsError> {
    spec.validate()?;
    let hidden = spec.hidden_size;
    let inter = spec.intermediate_size;
    let vocab = spec.vocab_size;
    let q_dim = spec.q_dim()?;
    let kv_dim = spec.kv_dim()?;
    let dyn_dim = spec.conv_dyn_dim()?;
    let rank = u64::from(spec.selector_rank);
    let hd = u64::from(spec.head_dim);
    let group = spec.weight_group_size;
    let mut out = Vec::with_capacity(15 + 5 * spec.layers as usize);

    let mut push = |name: String,
                    role: DflashWeightRole,
                    layer_index: Option<u32>,
                    shape: Vec<u64>,
                    storage: DflashTensorStorage|
     -> Result<(), DflashWeightsError> {
        let elems = shape_elements(&shape, &name)?;
        let (payload_bytes, scales_bytes) = match storage {
            DflashTensorStorage::NvFp4 => {
                let payload = checked_add(elems, 1, &name)? / 2;
                let scales = checked_add(elems, group - 1, &name)? / group;
                (payload, scales)
            }
            DflashTensorStorage::Bf16 => (checked_mul(elems, 2, &name)?, 0),
            DflashTensorStorage::F32 => (checked_mul(elems, 4, &name)?, 0),
        };
        let byte_len = checked_add(payload_bytes, scales_bytes, &name)?;
        out.push(ExpectedTensor {
            name,
            role,
            layer_index,
            storage,
            shape,
            payload_bytes,
            scales_bytes,
            byte_len,
        });
        Ok(())
    };

    for j in 0..spec.layers {
        push(
            format!("dflash.fc.{j}.weight"),
            DflashWeightRole::FcWeight(j),
            None,
            vec![hidden, hidden],
            DflashTensorStorage::NvFp4,
        )?;
        push(
            format!("dflash.fc.{j}.scale"),
            DflashWeightRole::FcScale(j),
            None,
            vec![1],
            DflashTensorStorage::F32,
        )?;
    }
    push(
        "dflash.hidden_norm.weight".into(),
        DflashWeightRole::HiddenNorm,
        None,
        vec![hidden],
        DflashTensorStorage::Bf16,
    )?;
    push(
        "dflash.norm.weight".into(),
        DflashWeightRole::Norm,
        None,
        vec![hidden],
        DflashTensorStorage::Bf16,
    )?;
    push(
        "dflash.selector.hidden.weight".into(),
        DflashWeightRole::SelectorHidden,
        None,
        vec![hidden, rank],
        DflashTensorStorage::Bf16,
    )?;
    push(
        "dflash.selector.pred".into(),
        DflashWeightRole::SelectorPred,
        None,
        vec![rank, vocab],
        DflashTensorStorage::Bf16,
    )?;
    push(
        "dflash.selector.succ".into(),
        DflashWeightRole::SelectorSucc,
        None,
        vec![rank, vocab],
        DflashTensorStorage::Bf16,
    )?;

    for l in 0..spec.layers {
        let p = format!("dflash.blk.{l}.");
        let li = Some(l);
        push(format!("{p}attn_norm.weight"), DflashWeightRole::LayerAttnNorm, li, vec![hidden], DflashTensorStorage::Bf16)?;
        push(format!("{p}post_attention_norm.weight"), DflashWeightRole::LayerPostAttentionNorm, li, vec![hidden], DflashTensorStorage::Bf16)?;
        push(format!("{p}attn_q_norm.weight"), DflashWeightRole::LayerAttnQNorm, li, vec![hd], DflashTensorStorage::Bf16)?;
        push(format!("{p}attn_k_norm.weight"), DflashWeightRole::LayerAttnKNorm, li, vec![hd], DflashTensorStorage::Bf16)?;
        push(
            format!("{p}attn_conv.base"),
            DflashWeightRole::LayerAttnConvBase,
            li,
            vec![hidden, u64::from(spec.conv_kernel), 2],
            DflashTensorStorage::Bf16,
        )?;
        push(format!("{p}attn_conv.weight"), DflashWeightRole::LayerAttnConvWeight, li, vec![hidden, dyn_dim], DflashTensorStorage::Bf16)?;
        push(
            format!("{p}ffn_conv.base"),
            DflashWeightRole::LayerFfnConvBase,
            li,
            vec![hidden, u64::from(spec.conv_kernel), 2],
            DflashTensorStorage::Bf16,
        )?;
        push(format!("{p}ffn_conv.weight"), DflashWeightRole::LayerFfnConvWeight, li, vec![hidden, dyn_dim], DflashTensorStorage::Bf16)?;
        push(format!("{p}attn_q.weight"), DflashWeightRole::LayerAttnQ, li, vec![hidden, q_dim], DflashTensorStorage::NvFp4)?;
        push(format!("{p}attn_q.scale"), DflashWeightRole::LayerAttnQScale, li, vec![1], DflashTensorStorage::F32)?;
        push(format!("{p}attn_k.weight"), DflashWeightRole::LayerAttnK, li, vec![hidden, kv_dim], DflashTensorStorage::NvFp4)?;
        push(format!("{p}attn_k.scale"), DflashWeightRole::LayerAttnKScale, li, vec![1], DflashTensorStorage::F32)?;
        push(format!("{p}attn_v.weight"), DflashWeightRole::LayerAttnV, li, vec![hidden, kv_dim], DflashTensorStorage::NvFp4)?;
        push(format!("{p}attn_v.scale"), DflashWeightRole::LayerAttnVScale, li, vec![1], DflashTensorStorage::F32)?;
        push(format!("{p}attn_output.weight"), DflashWeightRole::LayerAttnOutput, li, vec![q_dim, hidden], DflashTensorStorage::NvFp4)?;
        push(format!("{p}attn_output.scale"), DflashWeightRole::LayerAttnOutputScale, li, vec![1], DflashTensorStorage::F32)?;
        push(format!("{p}ffn_gate.weight"), DflashWeightRole::LayerFfnGate, li, vec![hidden, inter], DflashTensorStorage::NvFp4)?;
        push(format!("{p}ffn_gate.scale"), DflashWeightRole::LayerFfnGateScale, li, vec![1], DflashTensorStorage::F32)?;
        push(format!("{p}ffn_up.weight"), DflashWeightRole::LayerFfnUp, li, vec![hidden, inter], DflashTensorStorage::NvFp4)?;
        push(format!("{p}ffn_up.scale"), DflashWeightRole::LayerFfnUpScale, li, vec![1], DflashTensorStorage::F32)?;
        push(format!("{p}ffn_down.weight"), DflashWeightRole::LayerFfnDown, li, vec![inter, hidden], DflashTensorStorage::NvFp4)?;
        push(format!("{p}ffn_down.scale"), DflashWeightRole::LayerFfnDownScale, li, vec![1], DflashTensorStorage::F32)?;
    }
    Ok(out)
}

impl DflashTensorMap {
    /// 기본 실측 형상으로 팩을 매핑한다.
    pub fn from_pack(pack: &WeightPack) -> Result<Self, DflashWeightsError> {
        Self::from_pack_with(
            pack,
            DflashShapeSpec::default(),
            DFLASH_VRAM_BUDGET_BYTES,
        )
    }

    /// 형상·예산을 지정해 팩을 매핑한다. `dflash.fc.0.weight`가 없으면
    /// [`DflashWeightsError::DrafterAbsent`]를 반환한다(호출자는 폴백).
    pub fn from_pack_with(
        pack: &WeightPack,
        spec: DflashShapeSpec,
        budget_bytes: u64,
    ) -> Result<Self, DflashWeightsError> {
        if pack.get_tensor("dflash.fc.0.weight").is_none() {
            return Err(DflashWeightsError::DrafterAbsent);
        }
        let expected = expected_tensors(spec)?;
        let mut regions = Vec::with_capacity(expected.len());
        let mut next_offset = 0u64;
        for exp in expected {
            let meta = pack
                .get_tensor(&exp.name)
                .ok_or_else(|| DflashWeightsError::MissingTensor(exp.name.clone()))?;
            if meta.shape() != exp.shape.as_slice() {
                return Err(DflashWeightsError::ShapeMismatch {
                    name: exp.name,
                    expected: exp.shape,
                    actual: meta.shape().to_vec(),
                });
            }
            if meta.byte_len() != exp.byte_len {
                return Err(DflashWeightsError::ByteLenMismatch {
                    name: exp.name,
                    expected: exp.byte_len,
                    actual: meta.byte_len(),
                });
            }
            let vram_bytes = align_up(exp.byte_len, MUSE_VRAM_ALIGN)?;
            regions.push(DflashTensorRegion {
                name: exp.name,
                role: exp.role,
                layer_index: exp.layer_index,
                storage: exp.storage,
                shape: exp.shape,
                vram_offset: next_offset,
                vram_bytes,
                byte_len: exp.byte_len,
                payload_bytes: exp.payload_bytes,
                scales_bytes: exp.scales_bytes,
            });
            next_offset = checked_add(next_offset, vram_bytes, "전체 VRAM 크기")?;
        }
        if next_offset > budget_bytes {
            return Err(DflashWeightsError::BudgetExceeded {
                required: next_offset,
                budget: budget_bytes,
            });
        }

        // 텐서 목록 순서(교차 배치)에 의존하지 않고 정확한 이름으로 매핑한다.
        let mut by_name: std::collections::HashMap<String, DflashTensorRegion> = regions
            .into_iter()
            .map(|region| (region.name.clone(), region))
            .collect();
        let mut take = |name: &str| -> Result<DflashTensorRegion, DflashWeightsError> {
            by_name.remove(name).ok_or_else(|| {
                DflashWeightsError::InvalidSpec(format!("DFlash 텐서 매핑 누락: {name}"))
            })
        };
        let fc_weights = [
            take("dflash.fc.0.weight")?,
            take("dflash.fc.1.weight")?,
            take("dflash.fc.2.weight")?,
            take("dflash.fc.3.weight")?,
            take("dflash.fc.4.weight")?,
        ];
        let fc_scales = [
            take("dflash.fc.0.scale")?,
            take("dflash.fc.1.scale")?,
            take("dflash.fc.2.scale")?,
            take("dflash.fc.3.scale")?,
            take("dflash.fc.4.scale")?,
        ];
        let hidden_norm = take("dflash.hidden_norm.weight")?;
        let norm = take("dflash.norm.weight")?;
        let selector_hidden = take("dflash.selector.hidden.weight")?;
        let selector_pred = take("dflash.selector.pred")?;
        let selector_succ = take("dflash.selector.succ")?;
        let mut layers = Vec::with_capacity(spec.layers as usize);
        for layer_index in 0..spec.layers {
            let p = format!("dflash.blk.{layer_index}.");
            layers.push(DflashLayerRegions {
                layer_index,
                attn_norm: take(&format!("{p}attn_norm.weight"))?,
                post_attention_norm: take(&format!("{p}post_attention_norm.weight"))?,
                attn_q_norm: take(&format!("{p}attn_q_norm.weight"))?,
                attn_k_norm: take(&format!("{p}attn_k_norm.weight"))?,
                attn_conv_base: take(&format!("{p}attn_conv.base"))?,
                attn_conv_weight: take(&format!("{p}attn_conv.weight"))?,
                ffn_conv_base: take(&format!("{p}ffn_conv.base"))?,
                ffn_conv_weight: take(&format!("{p}ffn_conv.weight"))?,
                attn_q: take(&format!("{p}attn_q.weight"))?,
                attn_q_scale: take(&format!("{p}attn_q.scale"))?,
                attn_k: take(&format!("{p}attn_k.weight"))?,
                attn_k_scale: take(&format!("{p}attn_k.scale"))?,
                attn_v: take(&format!("{p}attn_v.weight"))?,
                attn_v_scale: take(&format!("{p}attn_v.scale"))?,
                attn_output: take(&format!("{p}attn_output.weight"))?,
                attn_output_scale: take(&format!("{p}attn_output.scale"))?,
                ffn_gate: take(&format!("{p}ffn_gate.weight"))?,
                ffn_gate_scale: take(&format!("{p}ffn_gate.scale"))?,
                ffn_up: take(&format!("{p}ffn_up.weight"))?,
                ffn_up_scale: take(&format!("{p}ffn_up.scale"))?,
                ffn_down: take(&format!("{p}ffn_down.weight"))?,
                ffn_down_scale: take(&format!("{p}ffn_down.scale"))?,
            });
        }
        if let Some((extra, _)) = by_name.into_iter().next() {
            return Err(DflashWeightsError::InvalidSpec(format!(
                "예상보다 많은 DFlash 텐서 매핑: {extra}"
            )));
        }
        Ok(Self {
            spec,
            fc_weights,
            fc_scales,
            hidden_norm,
            norm,
            selector_hidden,
            selector_pred,
            selector_succ,
            layers,
            total_bytes: next_offset,
        })
    }

    pub fn tensor_count(&self) -> usize {
        15 + self.layers.len() * 22
    }

    pub fn validate_budget(&self, budget_bytes: u64) -> Result<(), DflashWeightsError> {
        if self.total_bytes > budget_bytes {
            return Err(DflashWeightsError::BudgetExceeded {
                required: self.total_bytes,
                budget: budget_bytes,
            });
        }
        Ok(())
    }

    pub fn regions(&self) -> Vec<&DflashTensorRegion> {
        let mut out = Vec::with_capacity(self.tensor_count());
        for r in &self.fc_weights {
            out.push(r);
        }
        for r in &self.fc_scales {
            out.push(r);
        }
        out.push(&self.hidden_norm);
        out.push(&self.norm);
        out.push(&self.selector_hidden);
        out.push(&self.selector_pred);
        out.push(&self.selector_succ);
        for layer in &self.layers {
            out.extend(layer.regions());
        }
        out
    }
}

fn region_scalar_f32(
    pack: &WeightPack,
    region: &DflashTensorRegion,
) -> Result<f32, DflashWeightsError> {
    let bytes = pack
        .tensor_bytes(&region.name)
        .ok_or_else(|| DflashWeightsError::MissingTensorData(region.name.clone()))?;
    let raw = bytes
        .get(..4)
        .ok_or_else(|| DflashWeightsError::TensorDataTooSmall {
            name: region.name.clone(),
            expected: 4,
            actual: bytes.len() as u64,
        })?;
    let arr: [u8; 4] = raw.try_into().map_err(|_| DflashWeightsError::TensorDataTooSmall {
        name: region.name.clone(),
        expected: 4,
        actual: bytes.len() as u64,
    })?;
    Ok(f32::from_le_bytes(arr))
}

fn load_region<'a>(
    driver: &'a CudaDriver,
    stream: &CudaStream<'_>,
    pack: &WeightPack,
    region: &DflashTensorRegion,
    buffers: &mut Vec<DeviceBuf<'a>>,
) -> Result<u64, DflashWeightsError> {
    let bytes = pack
        .tensor_bytes(&region.name)
        .ok_or_else(|| DflashWeightsError::MissingTensorData(region.name.clone()))?;
    let needed = usize::try_from(region.byte_len)
        .map_err(|_| DflashWeightsError::AllocationTooLarge(region.byte_len))?;
    if bytes.len() < needed {
        return Err(DflashWeightsError::TensorDataTooSmall {
            name: region.name.clone(),
            expected: region.byte_len,
            actual: bytes.len() as u64,
        });
    }
    let alloc = usize::try_from(region.vram_bytes)
        .map_err(|_| DflashWeightsError::AllocationTooLarge(region.vram_bytes))?;
    let buf = driver.mem_alloc(alloc)?;
    let ptr = buf.as_raw();
    match region.storage {
        DflashTensorStorage::NvFp4 => {
            let payload_len = usize::try_from(region.payload_bytes)
                .map_err(|_| DflashWeightsError::AllocationTooLarge(region.payload_bytes))?;
            let scales_len = usize::try_from(region.scales_bytes)
                .map_err(|_| DflashWeightsError::AllocationTooLarge(region.scales_bytes))?;
            let rows = *region.shape.last().ok_or_else(|| {
                DflashWeightsError::InvalidSpec(format!("{}: NVFP4 shape 누락", region.name))
            })?;
            let k = *region.shape.first().ok_or_else(|| {
                DflashWeightsError::InvalidSpec(format!("{}: NVFP4 K 차원 누락", region.name))
            })?;
            let groups = k / 16;
            let untiled = untile_nvfp4_scales(
                &bytes[payload_len..needed],
                rows,
                groups,
                &region.name,
            )
            .map_err(|err| DflashWeightsError::InvalidSpec(err.to_string()))?;
            if untiled.len() != scales_len || payload_len + scales_len != needed {
                return Err(DflashWeightsError::InvalidSpec(format!(
                    "{}: NVFP4 payload/scale 크기 불일치",
                    region.name
                )));
            }
            buf.copy_from_host(&bytes[..payload_len], stream)?;
            driver.memcpy_h2d_async_at(ptr + region.payload_bytes, &untiled, stream)?;
        }
        DflashTensorStorage::Bf16 | DflashTensorStorage::F32 => {
            buf.copy_from_host(&bytes[..needed], stream)?;
        }
    }
    buffers.push(buf);
    Ok(ptr)
}

/// NVFP4 투영 1개의 디바이스 바인딩.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DflashNvFp4Binding {
    pub packed: u64,
    pub scales: u64,
    pub tensor_scale: f32,
}

impl Default for DflashNvFp4Binding {
    fn default() -> Self {
        Self {
            packed: 0,
            scales: 0,
            tensor_scale: 1.0,
        }
    }
}

/// 드래프터 전역(FC/노름/셀렉터) 디바이스 바인딩.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DflashGlobalBindings {
    pub fc: [DflashNvFp4Binding; 5],
    pub hidden_norm: u64,
    pub norm: u64,
    pub selector_hidden: u64,
    pub selector_pred: u64,
    pub selector_succ: u64,
}

/// 드래프터 레이어 1개의 디바이스 바인딩.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DflashLayerBindings {
    pub attn_norm_weight: u64,
    pub post_attention_norm_weight: u64,
    pub attn_q_norm_weight: u64,
    pub attn_k_norm_weight: u64,
    /// BF16 `[outer=prepare/finish][tap=2][H]` = 4H 원소.
    pub attn_conv_base: u64,
    /// BF16 `[dyn=4H/16][H]` 행 우선.
    pub attn_conv_weight: u64,
    pub ffn_conv_base: u64,
    pub ffn_conv_weight: u64,
    pub attn_q: DflashNvFp4Binding,
    pub attn_k: DflashNvFp4Binding,
    pub attn_v: DflashNvFp4Binding,
    pub attn_output: DflashNvFp4Binding,
    pub ffn_gate: DflashNvFp4Binding,
    pub ffn_up: DflashNvFp4Binding,
    pub ffn_down: DflashNvFp4Binding,
}

/// `dflash.*` 가중치를 고정 VRAM 버퍼에 스트리밍 적재한 결과.
pub struct DflashVramWeights<'a> {
    _buffers: Vec<DeviceBuf<'a>>,
    pub globals: DflashGlobalBindings,
    pub layers: Vec<DflashLayerBindings>,
    pub vram_bytes: u64,
    pub shape: DflashShapeSpec,
}

impl<'a> DflashVramWeights<'a> {
    /// FITQ 드래프터 상태가 NVFP4 필드 자리에 보관하는 빈 자리표시자.
    pub(crate) fn empty_for_fitq() -> Self {
        Self {
            _buffers: Vec::new(),
            globals: DflashGlobalBindings {
                fc: [DflashNvFp4Binding::default(); 5],
                hidden_norm: 0,
                norm: 0,
                selector_hidden: 0,
                selector_pred: 0,
                selector_succ: 0,
            },
            layers: Vec::new(),
            vram_bytes: 0,
            shape: DflashShapeSpec::default(),
        }
    }

    /// `dflash.*`가 없는 팩이면 `Ok(None)`, 있으면 검증·적재한다.
    /// 부분 손상/형상 오류는 `Err`로 반환하며 호출자가 폴백을 결정한다.
    pub fn load_if_present(
        driver: &'a CudaDriver,
        context: CUcontext,
        pack: &WeightPack,
    ) -> Result<Option<Self>, DflashWeightsError> {
        let map = match DflashTensorMap::from_pack(pack) {
            Ok(map) => map,
            Err(DflashWeightsError::DrafterAbsent) => return Ok(None),
            Err(err) => return Err(err),
        };
        Self::load_with_map(driver, context, pack, &map).map(Some)
    }

    pub fn load(
        driver: &'a CudaDriver,
        context: CUcontext,
        pack: &WeightPack,
    ) -> Result<Self, DflashWeightsError> {
        Self::load_if_present(driver, context, pack)?
            .ok_or(DflashWeightsError::DrafterAbsent)
    }

    pub fn load_with_map(
        driver: &'a CudaDriver,
        context: CUcontext,
        pack: &WeightPack,
        map: &DflashTensorMap,
    ) -> Result<Self, DflashWeightsError> {
        if context.is_null() {
            return Err(DflashWeightsError::NullContext);
        }
        map.validate_budget(DFLASH_VRAM_BUDGET_BYTES)?;
        driver.ctx_set_current(context)?;
        let stream = driver.stream_create(CU_STREAM_NON_BLOCKING)?;
        let mut buffers = Vec::with_capacity(map.tensor_count());

        let load_nvfp4 = |packed_region: &DflashTensorRegion,
                          scale_region: &DflashTensorRegion,
                          buffers: &mut Vec<DeviceBuf<'a>>|
         -> Result<DflashNvFp4Binding, DflashWeightsError> {
            let packed = load_region(driver, &stream, pack, packed_region, buffers)?;
            let scales = packed
                .checked_add(packed_region.payload_bytes)
                .ok_or_else(|| DflashWeightsError::Overflow("scales device pointer".into()))?;
            let tensor_scale = region_scalar_f32(pack, scale_region)?;
            if !tensor_scale.is_finite() {
                return Err(DflashWeightsError::InvalidSpec(format!(
                    "{}: 비유한 tensor_scale",
                    scale_region.name
                )));
            }
            Ok(DflashNvFp4Binding {
                packed,
                scales,
                tensor_scale,
            })
        };

        let mut fc = [DflashNvFp4Binding::default(); 5];
        for j in 0..5 {
            fc[j] = load_nvfp4(&map.fc_weights[j], &map.fc_scales[j], &mut buffers)?;
        }
        let hidden_norm = load_region(driver, &stream, pack, &map.hidden_norm, &mut buffers)?;
        let norm = load_region(driver, &stream, pack, &map.norm, &mut buffers)?;
        let selector_hidden =
            load_region(driver, &stream, pack, &map.selector_hidden, &mut buffers)?;
        let selector_pred =
            load_region(driver, &stream, pack, &map.selector_pred, &mut buffers)?;
        let selector_succ =
            load_region(driver, &stream, pack, &map.selector_succ, &mut buffers)?;

        let mut layers = Vec::with_capacity(map.layers.len());
        for lr in &map.layers {
            let attn_norm_weight =
                load_region(driver, &stream, pack, &lr.attn_norm, &mut buffers)?;
            let post_attention_norm_weight =
                load_region(driver, &stream, pack, &lr.post_attention_norm, &mut buffers)?;
            let attn_q_norm_weight =
                load_region(driver, &stream, pack, &lr.attn_q_norm, &mut buffers)?;
            let attn_k_norm_weight =
                load_region(driver, &stream, pack, &lr.attn_k_norm, &mut buffers)?;
            let attn_conv_base =
                load_region(driver, &stream, pack, &lr.attn_conv_base, &mut buffers)?;
            let attn_conv_weight =
                load_region(driver, &stream, pack, &lr.attn_conv_weight, &mut buffers)?;
            let ffn_conv_base =
                load_region(driver, &stream, pack, &lr.ffn_conv_base, &mut buffers)?;
            let ffn_conv_weight =
                load_region(driver, &stream, pack, &lr.ffn_conv_weight, &mut buffers)?;
            layers.push(DflashLayerBindings {
                attn_norm_weight,
                post_attention_norm_weight,
                attn_q_norm_weight,
                attn_k_norm_weight,
                attn_conv_base,
                attn_conv_weight,
                ffn_conv_base,
                ffn_conv_weight,
                attn_q: load_nvfp4(&lr.attn_q, &lr.attn_q_scale, &mut buffers)?,
                attn_k: load_nvfp4(&lr.attn_k, &lr.attn_k_scale, &mut buffers)?,
                attn_v: load_nvfp4(&lr.attn_v, &lr.attn_v_scale, &mut buffers)?,
                attn_output: load_nvfp4(
                    &lr.attn_output,
                    &lr.attn_output_scale,
                    &mut buffers,
                )?,
                ffn_gate: load_nvfp4(&lr.ffn_gate, &lr.ffn_gate_scale, &mut buffers)?,
                ffn_up: load_nvfp4(&lr.ffn_up, &lr.ffn_up_scale, &mut buffers)?,
                ffn_down: load_nvfp4(&lr.ffn_down, &lr.ffn_down_scale, &mut buffers)?,
            });
        }
        stream.synchronize()?;
        Ok(Self {
            _buffers: buffers,
            globals: DflashGlobalBindings {
                fc,
                hidden_norm,
                norm,
                selector_hidden,
                selector_pred,
                selector_succ,
            },
            layers,
            vram_bytes: map.total_bytes,
            shape: map.spec,
        })
    }
}

/// 드래프터 순전파 스크래치의 고정 오프셋(256B 정렬).
///
/// 모든 버퍼는 [`DflashGpuState`](crate::DflashGpuState)가 로드 시 1회
/// 선할당하며, 추론 루프에서는 이 오프셋만 사용한다.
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
            (block_rows - 1) * crate::muse_weights::MUSE_VOCAB_SIZE as usize,
            4,
            "hraw",
        )?;
        let draft_ids = take(block_rows, 4, "draft_ids")?;
        let draft_conf = take(block_rows, 4, "draft_conf")?;
        let block_tok = take(block_rows, 4, "block_tok")?;
        let block_pos = take(block_rows, 4, "block_pos")?;
        let ctx_pos = take(capture_rows, 4, "ctx_pos")?;
        let ring_k = take(
            spec.layers as usize * ring_cells * kv_dim,
            2,
            "ring_k",
        )?;
        let ring_v = take(
            spec.layers as usize * ring_cells * kv_dim,
            2,
            "ring_v",
        )?;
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

    /// `(layer, cell)`의 K/V 반쪽 오프셋(바이트).
    pub fn layer_ring_offset(&self, layer: usize) -> u64 {
        layer as u64 * self.ring_layer_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ds_core::basalt_pack;
    use std::collections::HashMap;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_path(tag: &str) -> PathBuf {
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "ds_cuda_dflash_weights_{tag}_{}_{}.basalt",
            std::process::id(),
            seq
        ))
    }

    fn compact_spec() -> DflashShapeSpec {
        DflashShapeSpec {
            layers: DFLASH_LAYERS,
            hidden_size: 256,
            intermediate_size: 256,
            num_q_heads: 2,
            num_kv_heads: 2,
            head_dim: 64,
            vocab_size: 128,
            block_size: 16,
            mask_token_id: 120,
            conv_kernel: 2,
            conv_group: 16,
            selector_rank: 32,
            selector_top_k: 4,
            sliding_window: 64,
            weight_group_size: 16,
        }
    }

    fn dtype_json(storage: DflashTensorStorage) -> (&'static str, u32) {
        match storage {
            DflashTensorStorage::NvFp4 => ("NVFP4_PLANES", 45),
            DflashTensorStorage::Bf16 => ("BF16", 30),
            DflashTensorStorage::F32 => ("F32", 0),
        }
    }

    fn write_v2_section(buf: &mut [u8], index: usize, name: &str, offset: u64, byte_len: u64) {
        let entry = 64 + index * 128;
        let nb = name.as_bytes();
        assert!(nb.len() < 64);
        buf[entry..entry + nb.len()].copy_from_slice(nb);
        buf[entry + 64..entry + 72].copy_from_slice(&offset.to_le_bytes());
        buf[entry + 72..entry + 80].copy_from_slice(&byte_len.to_le_bytes());
        buf[entry + 80..entry + 112].copy_from_slice(&[0x5A; 32]);
        buf[entry + 112] = 0;
    }

    fn build_synthetic_pack(
        spec: DflashShapeSpec,
        omit: Option<&str>,
        tag: &str,
    ) -> PathBuf {
        let expected = expected_tensors(spec).expect("합성 텐서 목록");
        let gguf_start: usize = 4096;
        let mut meta_entries = Vec::new();
        let mut rel_entries = Vec::new();
        let mut rel_offset: u64 = 0;
        for exp in &expected {
            if omit == Some(exp.name.as_str()) {
                continue;
            }
            rel_offset = align_up(rel_offset, 4096).expect("정렬");
            let (type_name, type_id) = dtype_json(exp.storage);
            let shape_json = exp
                .shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            meta_entries.push(format!(
                "\"{}\":{{\"type\":\"{}\",\"type_id\":{},\"shape\":[{}],\"bytes\":{},\"offset\":{}}}",
                exp.name, type_name, type_id, shape_json, exp.byte_len, rel_offset,
            ));
            rel_entries.push((exp.name.clone(), rel_offset, exp.byte_len));
            rel_offset = checked_add(rel_offset, exp.byte_len, "합성 데이터").unwrap();
        }
        let gguf_len = rel_offset;
        let meta = format!(
            "{{\"format\":\"basalt\",\"version\":2,\"arch\":\"museglimmer\",\"tensors\":{{{}}}}}",
            meta_entries.join(",")
        )
        .into_bytes();
        let meta_offset = gguf_start + gguf_len as usize;
        let total = meta_offset + meta.len();
        let mut buf = vec![0u8; total];
        buf[0..8].copy_from_slice(&basalt_pack::MAGIC);
        buf[8..12].copy_from_slice(&basalt_pack::FORMAT_VERSION_V2.to_le_bytes());
        buf[12..16].copy_from_slice(&2u32.to_le_bytes());
        buf[16..24].copy_from_slice(&(total as u64).to_le_bytes());
        buf[24] = 0;
        buf[25] = 0;
        buf[32..64].copy_from_slice(&[0x44; 32]);
        write_v2_section(&mut buf, 0, "gguf", gguf_start as u64, gguf_len);
        write_v2_section(&mut buf, 1, "meta", meta_offset as u64, meta.len() as u64);
        for (name, off, _len) in &rel_entries {
            let start = gguf_start + *off as usize;
            if name.ends_with(".scale") {
                buf[start..start + 4].copy_from_slice(&0.25f32.to_le_bytes());
            }
        }
        buf[meta_offset..].copy_from_slice(&meta);
        let path = temp_path(tag);
        fs::write(&path, &buf).expect("합성 팩 기록");
        path
    }

    #[test]
    fn maps_all_125_dflash_tensors_and_rejects_absent_or_missing() {
        let spec = compact_spec();
        let path = build_synthetic_pack(spec, None, "map");
        let pack = WeightPack::open(&path).expect("합성 basalt v2 열기");
        let map = DflashTensorMap::from_pack_with(&pack, spec, DFLASH_VRAM_BUDGET_BYTES)
            .expect("dflash 매핑");
        assert_eq!(map.tensor_count(), 125);
        assert_eq!(map.layers.len(), 5);
        let mut names = HashMap::new();
        for r in map.regions() {
            assert!(names.insert(r.name.clone(), r.vram_offset).is_none());
            assert_eq!(r.vram_offset % MUSE_VRAM_ALIGN, 0);
            assert!(r.vram_bytes >= r.byte_len);
            if r.storage == DflashTensorStorage::NvFp4 {
                assert!(r.scales_bytes > 0);
                assert_eq!(r.byte_len, r.payload_bytes + r.scales_bytes);
            } else {
                assert_eq!(r.scales_bytes, 0);
            }
        }
        assert_eq!(names.len(), 125);
        for j in 0..5 {
            assert_eq!(map.fc_weights[j].name, format!("dflash.fc.{j}.weight"));
            assert_eq!(map.fc_scales[j].name, format!("dflash.fc.{j}.scale"));
            assert_eq!(map.fc_weights[j].storage, DflashTensorStorage::NvFp4);
            assert_eq!(map.fc_scales[j].storage, DflashTensorStorage::F32);
            assert_eq!(map.fc_weights[j].role, DflashWeightRole::FcWeight(j as u32));
            assert_eq!(map.fc_scales[j].role, DflashWeightRole::FcScale(j as u32));
            assert!(map.fc_weights[j].byte_len > 4);
            assert_eq!(map.fc_scales[j].byte_len, 4);
        }

        let absent_path = build_synthetic_pack(spec, Some("dflash.fc.0.weight"), "absent");
        let absent_pack = WeightPack::open(&absent_path).expect("absent 팩 열기");
        assert_eq!(
            DflashTensorMap::from_pack_with(&absent_pack, spec, DFLASH_VRAM_BUDGET_BYTES),
            Err(DflashWeightsError::DrafterAbsent)
        );

        let missing_path = build_synthetic_pack(spec, Some("dflash.blk.2.attn_k.weight"), "missing");
        let missing_pack = WeightPack::open(&missing_path).expect("missing 팩 열기");
        assert!(matches!(
            DflashTensorMap::from_pack_with(&missing_pack, spec, DFLASH_VRAM_BUDGET_BYTES),
            Err(DflashWeightsError::MissingTensor(name)) if name == "dflash.blk.2.attn_k.weight"
        ));
        let _ = fs::remove_file(path);
        let _ = fs::remove_file(absent_path);
        let _ = fs::remove_file(missing_path);
    }

    #[test]
    fn validates_actual_spec_layout_and_budget() {
        let spec = DflashShapeSpec::muse_default();
        spec.validate().expect("실측 DFlash 형상 계약");
        assert_eq!(spec.q_dim().unwrap(), 4096);
        assert_eq!(spec.kv_dim().unwrap(), 1024);
        assert_eq!(spec.conv_dyn_dim().unwrap(), 1664);
        assert_eq!(DFLASH_TARGET_LAYERS, [1, 13, 25, 37, 49]);
        let layout = DflashScratchLayout::for_shape(&spec).expect("스크래치 레이아웃");
        assert_eq!(layout.ring_cells, 2112);
        assert_eq!(layout.ring_layer_bytes, 2112 * 1024 * 2);
        for off in [
            layout.taps,
            layout.ctx_dacc,
            layout.x,
            layout.act_bf16,
            layout.hraw,
            layout.ring_k,
            layout.ring_v,
            layout.total_bytes,
        ] {
            assert_eq!(off % MUSE_VRAM_ALIGN, 0, "오프셋 정렬: {off}");
        }
        assert!(layout.total_bytes > 50 * 1024 * 1024);
        assert!(layout.total_bytes < 100 * 1024 * 1024);

        let bad = DflashShapeSpec {
            selector_rank: 31,
            ..spec
        };
        assert!(bad.validate().is_err());
    }
}
