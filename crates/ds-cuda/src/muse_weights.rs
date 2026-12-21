//! Phase 3 Muse `.basalt` v2 가중치 → RTX 3090 VRAM 스트리밍 로더.
//!
//! 실제 `Muse-Glimmer-1.5-30B-NVFP4.basalt` v2 스키마를 그대로 반영한다.
//! GGUF 축 순서 `[ne0, ne1]`(ne0 = 입력 연속 차원)을 사용하며, 주요 텐서는
//! 다음과 같다.
//!
//! - 전역: `token_embd.weight`/`output.weight` `[6656, 202112]`,
//!   각 `.scale` F32 `[1]`, `output_norm.weight` BF16 `[6656]`.
//! - 레이어: `attn_norm.weight`, `post_attention_norm.weight`,
//!   `ffn_norm.weight`, `post_ffw_norm.weight` BF16 `[6656]`,
//!   `attn_qgkv.weight` NVFP4 `[6656, 8704]`(Q/gate/K/V 행 스택),
//!   `attn_output.weight` NVFP4 `[4096, 6656]`,
//!   `ffn_gate.weight`/`ffn_up.weight` NVFP4 `[6656, 19968]`,
//!   `ffn_down.weight` NVFP4 `[19968, 6656]`.
//! - NVFP4 텐서는 모두 `<name>.scale`(weight_scale_2, F32)을 가지며,
//!   FFN 3개 투영은 추가로 `<name>.input_scale`(F32)을 가진다.
//! - NVFP4_PLANES 바이트 레이아웃은
//!   `[packed payload: elems/2 바이트][UE4M3 scales: elems/16 바이트]`이며
//!   scales는 128행 × 4그룹 타일 순서로 저장된다.
//!
//! - [`MuseTensorMap`]: GPU 없이 동작하는 순수 텐서 매퍼. 52개 레이어의
//!   이름·형상·바이트 크기를 검증하고, 256B 정렬 VRAM 오프셋과 NVFP4
//!   payload/scale 영역을 계산한다.
//! - [`MuseVramWeights`]: `CudaDriver` + `CUcontext`를 받아 각 텐서를 고정
//!   `DeviceBuf`로 스트리밍 복사하고, 레이어별 [`MuseLayerBindings`]와
//!   임베딩/LM-head/출력 norm 디바이스 포인터를 보관한다.
//!
//! 추론 루프 내 동적 GPU 할당은 0회다. 모든 할당·복사는 [`MuseVramWeights::load`]
//! 시점에 1회 수행되며, 23,040 MiB RTX 3090 예산을 초과하면 GPU 호출 전에
//! [`MuseWeightsError::BudgetExceeded`]를 반환한다.

use std::fmt;

use ds_core::WeightPack;

use crate::driver::{
    CUcontext, CudaDriver, CudaError, CudaStream, DeviceBuf, CU_STREAM_NON_BLOCKING,
};
use crate::muse_gpu_exec::{
    qgkv_attn_gate_binding, qgkv_projection_bindings, MuseLayerBindings, MuseProjBinding,
    MuseProjection, MUSE_HEAD_DIM, MUSE_HIDDEN_SIZE, MUSE_INTERMEDIATE_SIZE, MUSE_NUM_KV_HEADS,
    MUSE_NUM_LAYERS, MUSE_PROJECTION_COUNT,
};

/// Muse Glimmer 1.5 임베딩/LM-head 행 수(논리 어휘 202,048을 128행 타일로 0 패딩).
pub const MUSE_VOCAB_SIZE: u64 = 202_112;
/// Muse Glimmer 1.5 논리 어휘 크기(`gguf_kv.museglimmer.vocab_size`).
pub const MUSE_LOGICAL_VOCAB_SIZE: u64 = 202_048;
/// Muse 어텐션 Q 헤드 수(실제 `museglimmer.attention.head_count`).
pub const MUSE_ATTN_Q_HEADS: u32 = 32;
/// NVFP4 가중치 그룹 크기(UE4M3 스케일 1개당 원소 수).
pub const MUSE_WEIGHT_GROUP_SIZE: u64 = 16;
/// NVFP4 scale 타일 행 수.
pub const MUSE_SCALE_TILE_ROWS: u64 = 128;
/// NVFP4 scale 타일 그룹 수(그룹당 16원소 × 4그룹).
pub const MUSE_SCALE_TILE_GROUPS: u64 = 4;
/// VRAM 텐서 영역 정렬 단위(바이트).
pub const MUSE_VRAM_ALIGN: u64 = 256;
/// RTX 3090 Muse VRAM 예산(MiB). `23,040 MiB` = 22.5 GiB.
pub const MUSE_VRAM_BUDGET_MIB: u64 = 23_040;
/// RTX 3090 Muse VRAM 예산(바이트).
pub const MUSE_VRAM_BUDGET_BYTES: u64 = MUSE_VRAM_BUDGET_MIB * 1024 * 1024;

/// Muse 텐서 저장 형식.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MuseTensorStorage {
    /// BF16 norm 가중치(연속 2바이트/원소).
    Bf16,
    /// F32 스칼라 scale(`[1]`).
    F32,
    /// NVFP4 packed payload + UE4M3 scales.
    NvFp4,
}

/// Muse 가중치 텐서의 논리적 역할.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MuseWeightRole {
    TokenEmbedding,
    TokenEmbeddingScale,
    OutputWeight,
    OutputScale,
    OutputNorm,
    AttnNorm,
    AttnQGkv,
    AttnQGkvScale,
    AttnOutput,
    AttnOutputScale,
    PostAttentionNorm,
    FfnNorm,
    PostFfnNorm,
    FfnGate,
    FfnGateScale,
    FfnGateInputScale,
    FfnUp,
    FfnUpScale,
    FfnUpInputScale,
    FfnDown,
    FfnDownScale,
    FfnDownInputScale,
}

impl MuseWeightRole {
    /// 레이어 내부 텐서인지 여부.
    pub fn is_layer_tensor(self) -> bool {
        matches!(
            self,
            Self::AttnNorm
                | Self::AttnQGkv
                | Self::AttnQGkvScale
                | Self::AttnOutput
                | Self::AttnOutputScale
                | Self::PostAttentionNorm
                | Self::FfnNorm
                | Self::PostFfnNorm
                | Self::FfnGate
                | Self::FfnGateScale
                | Self::FfnGateInputScale
                | Self::FfnUp
                | Self::FfnUpScale
                | Self::FfnUpInputScale
                | Self::FfnDown
                | Self::FfnDownScale
                | Self::FfnDownInputScale
        )
    }
}

/// Muse 형상 계약. 기본값은 실제 Muse Glimmer 1.5 30B 설정이다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuseShapeSpec {
    /// 임베딩/LM-head 행 수(실제 팩은 128행 타일 정렬로 202,112).
    pub vocab_size: u64,
    pub hidden_size: u64,
    pub intermediate_size: u64,
    pub num_layers: u32,
    pub num_q_heads: u64,
    pub num_kv_heads: u64,
    pub head_dim: u64,
    pub weight_group_size: u64,
}

impl Default for MuseShapeSpec {
    fn default() -> Self {
        Self {
            vocab_size: MUSE_VOCAB_SIZE,
            hidden_size: u64::from(MUSE_HIDDEN_SIZE),
            intermediate_size: u64::from(MUSE_INTERMEDIATE_SIZE),
            num_layers: MUSE_NUM_LAYERS,
            num_q_heads: u64::from(MUSE_ATTN_Q_HEADS),
            num_kv_heads: u64::from(MUSE_NUM_KV_HEADS),
            head_dim: u64::from(MUSE_HEAD_DIM),
            weight_group_size: MUSE_WEIGHT_GROUP_SIZE,
        }
    }
}

impl MuseShapeSpec {
    /// 실제 Muse Glimmer 1.5 30B 형상 계약.
    pub fn muse_default() -> Self {
        Self::default()
    }

    /// 차원·레이어 수·NVFP4 그룹 크기 불변식을 검증한다.
    pub fn validate(&self) -> Result<(), MuseWeightsError> {
        if self.num_layers != MUSE_NUM_LAYERS {
            return Err(MuseWeightsError::InvalidSpec(format!(
                "Muse 레이어 수는 {MUSE_NUM_LAYERS}여야 함(현재 {})",
                self.num_layers
            )));
        }
        if self.vocab_size == 0
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_q_heads == 0
            || self.num_kv_heads == 0
            || self.head_dim == 0
        {
            return Err(MuseWeightsError::InvalidSpec(
                "Muse 차원은 1 이상이어야 함".into(),
            ));
        }
        if self.weight_group_size == 0 {
            return Err(MuseWeightsError::InvalidSpec(
                "NVFP4 weight_group_size는 1 이상이어야 함".into(),
            ));
        }
        let q_dim = self.q_dim()?;
        let kv_dim = self.kv_dim()?;
        for (name, dim) in [
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("q_dim", q_dim),
            ("kv_dim", kv_dim),
        ] {
            if dim % 16 != 0 {
                return Err(MuseWeightsError::InvalidSpec(format!(
                    "{name}={dim}은 NVFP4 그룹 정렬(16)의 배수여야 함"
                )));
            }
        }
        Ok(())
    }

    fn q_dim(&self) -> Result<u64, MuseWeightsError> {
        self.num_q_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| MuseWeightsError::Overflow("q_dim".into()))
    }

    fn kv_dim(&self) -> Result<u64, MuseWeightsError> {
        self.num_kv_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| MuseWeightsError::Overflow("kv_dim".into()))
    }

    /// 융합 `attn_qgkv` 출력 행 수(Q + gate + K + V).
    fn qgkv_rows(&self) -> Result<u64, MuseWeightsError> {
        let q = self.q_dim()?;
        let kv = self.kv_dim()?;
        let rows = q
            .checked_mul(2)
            .and_then(|v| v.checked_add(kv.checked_mul(2)?))
            .ok_or_else(|| MuseWeightsError::Overflow("qgkv_rows".into()))?;
        Ok(rows)
    }
}

/// `.basalt`에서 검증된 텐서 1건의 VRAM 매핑 정보다.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MuseTensorRegion {
    pub name: String,
    pub role: MuseWeightRole,
    pub layer_index: Option<u32>,
    pub storage: MuseTensorStorage,
    pub shape: Vec<u64>,
    /// 개념적 가중치 아레나 내 정렬된 VRAM 시작 오프셋.
    pub vram_offset: u64,
    /// 실제 디바이스 할당 크기(256B 정렬).
    pub vram_bytes: u64,
    /// 텐서 바이트 길이(payload + scales, 원본 패딩 제외).
    pub byte_len: u64,
    /// packed payload의 할당 내 상대 오프셋(항상 0).
    pub payload_offset: u64,
    /// packed payload 바이트 길이(BF16은 전체 가중치 바이트, F32는 4바이트).
    pub payload_bytes: u64,
    /// NVFP4 scale 영역의 할당 내 상대 오프셋(스케일 없으면 0).
    pub scales_offset: u64,
    /// NVFP4 scale 바이트 길이(BF16/F32는 0).
    pub scales_bytes: u64,
}

impl MuseTensorRegion {
    /// payload의 절대 VRAM 오프셋.
    pub fn payload_vram_offset(&self) -> Result<u64, MuseWeightsError> {
        self.vram_offset
            .checked_add(self.payload_offset)
            .ok_or_else(|| MuseWeightsError::Overflow("payload vram offset".into()))
    }

    /// scale 영역의 절대 VRAM 오프셋(스케일 축약 텐서면 `None`).
    pub fn scales_vram_offset(&self) -> Result<Option<u64>, MuseWeightsError> {
        if self.scales_bytes == 0 {
            return Ok(None);
        }
        let offset = self
            .vram_offset
            .checked_add(self.scales_offset)
            .ok_or_else(|| MuseWeightsError::Overflow("scales vram offset".into()))?;
        Ok(Some(offset))
    }
}

/// 1개 레이어에 속한 17개 텐서 매핑(실제 v2 스키마).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MuseLayerTensors {
    pub layer_index: u32,
    pub attn_norm: MuseTensorRegion,
    pub attn_qgkv: MuseTensorRegion,
    pub attn_qgkv_scale: MuseTensorRegion,
    pub attn_output: MuseTensorRegion,
    pub attn_output_scale: MuseTensorRegion,
    pub post_attention_norm: MuseTensorRegion,
    pub ffn_norm: MuseTensorRegion,
    pub post_ffw_norm: MuseTensorRegion,
    pub ffn_gate: MuseTensorRegion,
    pub ffn_gate_scale: MuseTensorRegion,
    pub ffn_gate_input_scale: MuseTensorRegion,
    pub ffn_up: MuseTensorRegion,
    pub ffn_up_scale: MuseTensorRegion,
    pub ffn_up_input_scale: MuseTensorRegion,
    pub ffn_down: MuseTensorRegion,
    pub ffn_down_scale: MuseTensorRegion,
    pub ffn_down_input_scale: MuseTensorRegion,
}

impl MuseLayerTensors {
    /// 투영 슬롯(`Q/gate/K/V/O/Gate/Up/Down`)에 대응하는 텐서 매핑.
    ///
    /// 실제 스키마에서 `Q/gate/K/V`는 `attn_qgkv.weight` 하나로 융합되어 있다.
    pub fn projection(&self, slot: MuseProjection) -> &MuseTensorRegion {
        match slot {
            MuseProjection::Q
            | MuseProjection::AttnGate
            | MuseProjection::K
            | MuseProjection::V => &self.attn_qgkv,
            MuseProjection::O => &self.attn_output,
            MuseProjection::Gate => &self.ffn_gate,
            MuseProjection::Up => &self.ffn_up,
            MuseProjection::Down => &self.ffn_down,
        }
    }
}

/// GPU 없이도 계산·검증 가능한 Muse 가중치 VRAM 매핑.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MuseTensorMap {
    pub spec: MuseShapeSpec,
    pub token_embd: MuseTensorRegion,
    pub token_embd_scale: MuseTensorRegion,
    pub output: MuseTensorRegion,
    pub output_scale: MuseTensorRegion,
    pub output_norm: MuseTensorRegion,
    pub layers: Vec<MuseLayerTensors>,
    /// 전체 고정 VRAM 사용량(바이트, 256B 정렬 합계).
    pub total_bytes: u64,
}

impl MuseTensorMap {
    /// 기본 Muse 형상 계약과 23,040 MiB 예산으로 `WeightPack`을 검증·매핑한다.
    pub fn from_pack(pack: &WeightPack) -> Result<Self, MuseWeightsError> {
        Self::from_pack_with(pack, MuseShapeSpec::default(), MUSE_VRAM_BUDGET_BYTES)
    }

    /// 지정 형상 계약·예산으로 `WeightPack`을 검증·매핑한다.
    pub fn from_pack_with(
        pack: &WeightPack,
        spec: MuseShapeSpec,
        budget_bytes: u64,
    ) -> Result<Self, MuseWeightsError> {
        build_map_from_lookup(
            |name| {
                pack.get_tensor(name)
                    .map(|meta| (meta.shape().to_vec(), meta.byte_len()))
            },
            spec,
            budget_bytes,
        )
    }

    /// 매핑된 전체 텐서 개수(전역 5 + 52×17).
    pub fn tensor_count(&self) -> usize {
        5 + self.layers.len() * 17
    }

    /// 0-based 레이어 매핑 조회.
    pub fn layer(&self, index: usize) -> Option<&MuseLayerTensors> {
        self.layers.get(index)
    }

    /// 명시된 예산 대비 VRAM 사용량을 검증한다.
    pub fn validate_budget(&self, budget_bytes: u64) -> Result<(), MuseWeightsError> {
        if self.total_bytes > budget_bytes {
            return Err(MuseWeightsError::BudgetExceeded {
                required: self.total_bytes,
                budget: budget_bytes,
            });
        }
        Ok(())
    }

    /// 모든 텐서 매핑을 결정적 순서로 수집한다(진단·테스트용).
    pub fn regions(&self) -> Vec<&MuseTensorRegion> {
        let mut out = Vec::with_capacity(self.tensor_count());
        out.push(&self.token_embd);
        out.push(&self.token_embd_scale);
        out.push(&self.output);
        out.push(&self.output_scale);
        out.push(&self.output_norm);
        for layer in &self.layers {
            out.push(&layer.attn_norm);
            out.push(&layer.attn_qgkv);
            out.push(&layer.attn_qgkv_scale);
            out.push(&layer.attn_output);
            out.push(&layer.attn_output_scale);
            out.push(&layer.post_attention_norm);
            out.push(&layer.ffn_norm);
            out.push(&layer.post_ffw_norm);
            out.push(&layer.ffn_gate);
            out.push(&layer.ffn_gate_scale);
            out.push(&layer.ffn_gate_input_scale);
            out.push(&layer.ffn_up);
            out.push(&layer.ffn_up_scale);
            out.push(&layer.ffn_up_input_scale);
            out.push(&layer.ffn_down);
            out.push(&layer.ffn_down_scale);
            out.push(&layer.ffn_down_input_scale);
        }
        out
    }
}

/// Muse 가중치 매핑·VRAM 로더 오류.
#[derive(Debug, Clone, PartialEq)]
pub enum MuseWeightsError {
    InvalidSpec(String),
    Overflow(String),
    MissingTensor(String),
    ShapeMismatch {
        name: String,
        expected: Vec<u64>,
        actual: Vec<u64>,
    },
    ByteLenTooSmall {
        name: String,
        expected: u64,
        actual: u64,
    },
    MissingTensorData(String),
    TensorDataTooSmall {
        name: String,
        expected: u64,
        actual: u64,
    },
    BudgetExceeded {
        required: u64,
        budget: u64,
    },
    NullContext,
    AllocationTooLarge(u64),
    Driver(CudaError),
}

impl fmt::Display for MuseWeightsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSpec(msg) => write!(f, "Muse 형상 계약 오류: {msg}"),
            Self::Overflow(what) => write!(f, "Muse 가중치 크기 계산 오버플로: {what}"),
            Self::MissingTensor(name) => write!(f, "Muse 필수 텐서 누락: {name}"),
            Self::ShapeMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "Muse 텐서 형상 불일치({name}): 기대 {expected:?}, 실제 {actual:?}"
            ),
            Self::ByteLenTooSmall {
                name,
                expected,
                actual,
            } => write!(
                f,
                "Muse 텐서 바이트 부족({name}): 필요 ≥ {expected}, 실제 {actual}"
            ),
            Self::MissingTensorData(name) => write!(f, "Muse 텐서 데이터 조회 실패: {name}"),
            Self::TensorDataTooSmall {
                name,
                expected,
                actual,
            } => write!(
                f,
                "Muse 텐서 데이터 잘림({name}): 필요 {expected}, 실제 {actual}"
            ),
            Self::BudgetExceeded { required, budget } => write!(
                f,
                "Muse VRAM 예산 초과: 필요 {required} B > 예산 {budget} B"
            ),
            Self::NullContext => write!(f, "CUDA 컨텍스트가 null입니다"),
            Self::AllocationTooLarge(bytes) => {
                write!(f, "Muse 텐서 할당 크기가 usize 범위를 초과: {bytes} B")
            }
            Self::Driver(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for MuseWeightsError {}

impl From<CudaError> for MuseWeightsError {
    fn from(err: CudaError) -> Self {
        Self::Driver(err)
    }
}

#[derive(Debug, Clone)]
struct ExpectedTensor {
    name: String,
    role: MuseWeightRole,
    layer_index: Option<u32>,
    storage: MuseTensorStorage,
    shape: Vec<u64>,
    payload_bytes: u64,
    scales_bytes: u64,
    byte_len: u64,
}

fn checked_add(a: u64, b: u64, what: &str) -> Result<u64, MuseWeightsError> {
    a.checked_add(b)
        .ok_or_else(|| MuseWeightsError::Overflow(what.into()))
}

fn checked_mul(a: u64, b: u64, what: &str) -> Result<u64, MuseWeightsError> {
    a.checked_mul(b)
        .ok_or_else(|| MuseWeightsError::Overflow(what.into()))
}

fn align_up(value: u64, align: u64) -> Result<u64, MuseWeightsError> {
    if align == 0 || !align.is_power_of_two() {
        return Err(MuseWeightsError::InvalidSpec(format!(
            "정렬 단위가 2의 거듭제곱이 아님: {align}"
        )));
    }
    let mask = align - 1;
    checked_add(value, mask, "정렬 패딩").map(|v| v & !mask)
}

fn shape_elements(shape: &[u64], name: &str) -> Result<u64, MuseWeightsError> {
    let mut elems = 1u64;
    for &dim in shape {
        if dim == 0 {
            return Err(MuseWeightsError::InvalidSpec(format!(
                "{name}: 0 차원은 허용되지 않음"
            )));
        }
        elems = checked_mul(elems, dim, name)?;
    }
    Ok(elems)
}

fn nvfp4_byte_split(
    shape: &[u64],
    group_size: u64,
    name: &str,
) -> Result<(u64, u64), MuseWeightsError> {
    if group_size == 0 {
        return Err(MuseWeightsError::InvalidSpec(
            "NVFP4 그룹 크기는 1 이상이어야 함".into(),
        ));
    }
    let elems = shape_elements(shape, name)?;
    let payload = checked_add(elems, 1, name)? / 2;
    let scales = checked_add(elems, group_size - 1, name)? / group_size;
    Ok((payload, scales))
}

fn bf16_bytes(shape: &[u64], name: &str) -> Result<u64, MuseWeightsError> {
    let elems = shape_elements(shape, name)?;
    checked_mul(elems, 2, name)
}

fn f32_bytes(shape: &[u64], name: &str) -> Result<u64, MuseWeightsError> {
    let elems = shape_elements(shape, name)?;
    checked_mul(elems, 4, name)
}

fn expected_tensors(spec: MuseShapeSpec) -> Result<Vec<ExpectedTensor>, MuseWeightsError> {
    spec.validate()?;
    let hidden = spec.hidden_size;
    let inter = spec.intermediate_size;
    let vocab = spec.vocab_size;
    let q_dim = spec.q_dim()?;
    let qgkv_rows = spec.qgkv_rows()?;
    let group = spec.weight_group_size;
    let mut out = Vec::with_capacity(5 + spec.num_layers as usize * 17);

    let mut push = |name: String,
                    role: MuseWeightRole,
                    layer_index: Option<u32>,
                    shape: Vec<u64>,
                    storage: MuseTensorStorage|
     -> Result<(), MuseWeightsError> {
        let (payload_bytes, scales_bytes) = match storage {
            MuseTensorStorage::NvFp4 => nvfp4_byte_split(&shape, group, &name)?,
            MuseTensorStorage::Bf16 => (bf16_bytes(&shape, &name)?, 0),
            MuseTensorStorage::F32 => (f32_bytes(&shape, &name)?, 0),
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

    push(
        "token_embd.weight".into(),
        MuseWeightRole::TokenEmbedding,
        None,
        vec![hidden, vocab],
        MuseTensorStorage::NvFp4,
    )?;
    push(
        "token_embd.scale".into(),
        MuseWeightRole::TokenEmbeddingScale,
        None,
        vec![1],
        MuseTensorStorage::F32,
    )?;
    push(
        "output.weight".into(),
        MuseWeightRole::OutputWeight,
        None,
        vec![hidden, vocab],
        MuseTensorStorage::NvFp4,
    )?;
    push(
        "output.scale".into(),
        MuseWeightRole::OutputScale,
        None,
        vec![1],
        MuseTensorStorage::F32,
    )?;
    push(
        "output_norm.weight".into(),
        MuseWeightRole::OutputNorm,
        None,
        vec![hidden],
        MuseTensorStorage::Bf16,
    )?;

    for layer in 0..spec.num_layers {
        let p = format!("blk.{layer}");
        push(
            format!("{p}.attn_norm.weight"),
            MuseWeightRole::AttnNorm,
            Some(layer),
            vec![hidden],
            MuseTensorStorage::Bf16,
        )?;
        push(
            format!("{p}.attn_qgkv.weight"),
            MuseWeightRole::AttnQGkv,
            Some(layer),
            vec![hidden, qgkv_rows],
            MuseTensorStorage::NvFp4,
        )?;
        push(
            format!("{p}.attn_qgkv.scale"),
            MuseWeightRole::AttnQGkvScale,
            Some(layer),
            vec![1],
            MuseTensorStorage::F32,
        )?;
        push(
            format!("{p}.attn_output.weight"),
            MuseWeightRole::AttnOutput,
            Some(layer),
            vec![q_dim, hidden],
            MuseTensorStorage::NvFp4,
        )?;
        push(
            format!("{p}.attn_output.scale"),
            MuseWeightRole::AttnOutputScale,
            Some(layer),
            vec![1],
            MuseTensorStorage::F32,
        )?;
        push(
            format!("{p}.post_attention_norm.weight"),
            MuseWeightRole::PostAttentionNorm,
            Some(layer),
            vec![hidden],
            MuseTensorStorage::Bf16,
        )?;
        push(
            format!("{p}.ffn_norm.weight"),
            MuseWeightRole::FfnNorm,
            Some(layer),
            vec![hidden],
            MuseTensorStorage::Bf16,
        )?;
        push(
            format!("{p}.post_ffw_norm.weight"),
            MuseWeightRole::PostFfnNorm,
            Some(layer),
            vec![hidden],
            MuseTensorStorage::Bf16,
        )?;
        push(
            format!("{p}.ffn_gate.weight"),
            MuseWeightRole::FfnGate,
            Some(layer),
            vec![hidden, inter],
            MuseTensorStorage::NvFp4,
        )?;
        push(
            format!("{p}.ffn_gate.scale"),
            MuseWeightRole::FfnGateScale,
            Some(layer),
            vec![1],
            MuseTensorStorage::F32,
        )?;
        push(
            format!("{p}.ffn_gate.input_scale"),
            MuseWeightRole::FfnGateInputScale,
            Some(layer),
            vec![1],
            MuseTensorStorage::F32,
        )?;
        push(
            format!("{p}.ffn_up.weight"),
            MuseWeightRole::FfnUp,
            Some(layer),
            vec![hidden, inter],
            MuseTensorStorage::NvFp4,
        )?;
        push(
            format!("{p}.ffn_up.scale"),
            MuseWeightRole::FfnUpScale,
            Some(layer),
            vec![1],
            MuseTensorStorage::F32,
        )?;
        push(
            format!("{p}.ffn_up.input_scale"),
            MuseWeightRole::FfnUpInputScale,
            Some(layer),
            vec![1],
            MuseTensorStorage::F32,
        )?;
        push(
            format!("{p}.ffn_down.weight"),
            MuseWeightRole::FfnDown,
            Some(layer),
            vec![inter, hidden],
            MuseTensorStorage::NvFp4,
        )?;
        push(
            format!("{p}.ffn_down.scale"),
            MuseWeightRole::FfnDownScale,
            Some(layer),
            vec![1],
            MuseTensorStorage::F32,
        )?;
        push(
            format!("{p}.ffn_down.input_scale"),
            MuseWeightRole::FfnDownInputScale,
            Some(layer),
            vec![1],
            MuseTensorStorage::F32,
        )?;
    }
    Ok(out)
}

fn build_map_from_lookup<F>(
    lookup: F,
    spec: MuseShapeSpec,
    budget_bytes: u64,
) -> Result<MuseTensorMap, MuseWeightsError>
where
    F: Fn(&str) -> Option<(Vec<u64>, u64)>,
{
    let expectations = expected_tensors(spec)?;
    let mut regions = Vec::with_capacity(expectations.len());
    let mut next_offset = 0u64;

    for exp in expectations {
        let (actual_shape, actual_byte_len) =
            lookup(&exp.name).ok_or_else(|| MuseWeightsError::MissingTensor(exp.name.clone()))?;
        if actual_shape != exp.shape {
            return Err(MuseWeightsError::ShapeMismatch {
                name: exp.name,
                expected: exp.shape,
                actual: actual_shape,
            });
        }
        if actual_byte_len < exp.byte_len {
            return Err(MuseWeightsError::ByteLenTooSmall {
                name: exp.name,
                expected: exp.byte_len,
                actual: actual_byte_len,
            });
        }
        let vram_bytes = align_up(exp.byte_len, MUSE_VRAM_ALIGN)?;
        let region = MuseTensorRegion {
            name: exp.name,
            role: exp.role,
            layer_index: exp.layer_index,
            storage: exp.storage,
            shape: exp.shape,
            vram_offset: next_offset,
            vram_bytes,
            byte_len: exp.byte_len,
            payload_offset: 0,
            payload_bytes: exp.payload_bytes,
            scales_offset: if exp.scales_bytes > 0 {
                exp.payload_bytes
            } else {
                0
            },
            scales_bytes: exp.scales_bytes,
        };
        next_offset = checked_add(next_offset, vram_bytes, "전체 VRAM 크기")?;
        regions.push(region);
    }

    if next_offset > budget_bytes {
        return Err(MuseWeightsError::BudgetExceeded {
            required: next_offset,
            budget: budget_bytes,
        });
    }

    let mut iter = regions.into_iter();
    let mut next_region = || -> Result<MuseTensorRegion, MuseWeightsError> {
        iter.next()
            .ok_or_else(|| MuseWeightsError::InvalidSpec("텐서 매핑 개수 불일치".into()))
    };
    let token_embd = next_region()?;
    let token_embd_scale = next_region()?;
    let output = next_region()?;
    let output_scale = next_region()?;
    let output_norm = next_region()?;
    let mut layers = Vec::with_capacity(spec.num_layers as usize);
    for layer in 0..spec.num_layers {
        layers.push(MuseLayerTensors {
            layer_index: layer,
            attn_norm: next_region()?,
            attn_qgkv: next_region()?,
            attn_qgkv_scale: next_region()?,
            attn_output: next_region()?,
            attn_output_scale: next_region()?,
            post_attention_norm: next_region()?,
            ffn_norm: next_region()?,
            post_ffw_norm: next_region()?,
            ffn_gate: next_region()?,
            ffn_gate_scale: next_region()?,
            ffn_gate_input_scale: next_region()?,
            ffn_up: next_region()?,
            ffn_up_scale: next_region()?,
            ffn_up_input_scale: next_region()?,
            ffn_down: next_region()?,
            ffn_down_scale: next_region()?,
            ffn_down_input_scale: next_region()?,
        });
    }
    if iter.next().is_some() {
        return Err(MuseWeightsError::InvalidSpec(
            "예상보다 많은 텐서 매핑".into(),
        ));
    }

    Ok(MuseTensorMap {
        spec,
        token_embd,
        token_embd_scale,
        output,
        output_scale,
        output_norm,
        layers,
        total_bytes: next_offset,
    })
}

fn ensure_context(context: CUcontext) -> Result<(), MuseWeightsError> {
    if context.is_null() {
        return Err(MuseWeightsError::NullContext);
    }
    Ok(())
}

fn load_region<'a>(
    driver: &'a CudaDriver,
    stream: &CudaStream<'_>,
    pack: &WeightPack,
    region: &MuseTensorRegion,
    buffers: &mut Vec<DeviceBuf<'a>>,
) -> Result<u64, MuseWeightsError> {
    let bytes = pack
        .tensor_bytes(&region.name)
        .ok_or_else(|| MuseWeightsError::MissingTensorData(region.name.clone()))?;
    let needed = usize::try_from(region.byte_len)
        .map_err(|_| MuseWeightsError::AllocationTooLarge(region.byte_len))?;
    if bytes.len() < needed {
        return Err(MuseWeightsError::TensorDataTooSmall {
            name: region.name.clone(),
            expected: region.byte_len,
            actual: bytes.len() as u64,
        });
    }
    let alloc = usize::try_from(region.vram_bytes)
        .map_err(|_| MuseWeightsError::AllocationTooLarge(region.vram_bytes))?;
    let buf = driver.mem_alloc(alloc)?;
    let ptr = buf.as_raw();
    match region.storage {
        MuseTensorStorage::NvFp4 => {
            let payload_len = usize::try_from(region.payload_bytes).map_err(|_| {
                MuseWeightsError::AllocationTooLarge(region.payload_bytes)
            })?;
            let scales_len = usize::try_from(region.scales_bytes).map_err(|_| {
                MuseWeightsError::AllocationTooLarge(region.scales_bytes)
            })?;
            let rows = *region.shape.last().ok_or_else(|| {
                MuseWeightsError::InvalidSpec(format!("{}: NVFP4 shape 누락", region.name))
            })?;
            let k = *region.shape.first().ok_or_else(|| {
                MuseWeightsError::InvalidSpec(format!("{}: NVFP4 K 차원 누락", region.name))
            })?;
            if k % 16 != 0 {
                return Err(MuseWeightsError::InvalidSpec(format!(
                    "{}: NVFP4 K={k}가 그룹 16의 배수가 아님",
                    region.name
                )));
            }
            let untiled =
                untile_nvfp4_scales(&bytes[payload_len..needed], rows, k / 16, &region.name)?;
            if untiled.len() != scales_len || payload_len + scales_len != needed {
                return Err(MuseWeightsError::InvalidSpec(format!(
                    "{}: NVFP4 payload/scale 크기 불일치",
                    region.name
                )));
            }
            buf.copy_from_host(&bytes[..payload_len], stream)?;
            driver.memcpy_h2d_async_at(ptr + region.payload_bytes, &untiled, stream)?;
        }
        MuseTensorStorage::Bf16 | MuseTensorStorage::F32 => {
            buf.copy_from_host(&bytes[..needed], stream)?;
        }
    }
    buffers.push(buf);
    Ok(ptr)
}

/// `.basalt` v2 `NVFP4_PLANES`의 128행×4그룹 타일 scale을 row-major
/// `[rows, groups]`로 1회 선형화한다.
///
/// 타일 저장 순서는 `convert/checkpoint_museglimmer.py::scale_tiles`와 같다:
/// `(row_block, group_block, r % 32, (r % 128) / 32, g % 4)`.
pub(crate) fn untile_nvfp4_scales(
    tiled: &[u8],
    rows: u64,
    groups: u64,
    name: &str,
) -> Result<Vec<u8>, MuseWeightsError> {
    if rows == 0 || groups == 0 || rows % MUSE_SCALE_TILE_ROWS != 0 || groups % MUSE_SCALE_TILE_GROUPS != 0 {
        return Err(MuseWeightsError::InvalidSpec(format!(
            "{name}: NVFP4 scale 타일 차원 오류(rows={rows}, groups={groups})"
        )));
    }
    let expected = rows
        .checked_mul(groups)
        .ok_or_else(|| MuseWeightsError::Overflow("NVFP4 scale 크기".into()))?;
    if expected != tiled.len() as u64 {
        return Err(MuseWeightsError::InvalidSpec(format!(
            "{name}: NVFP4 scale 바이트 불일치(기대 {expected}, 실제 {})",
            tiled.len()
        )));
    }
    let rows_usize = usize::try_from(rows).map_err(|_| {
        MuseWeightsError::AllocationTooLarge(rows)
    })?;
    let groups_usize = usize::try_from(groups).map_err(|_| {
        MuseWeightsError::AllocationTooLarge(groups)
    })?;
    let group_blocks = groups_usize / 4;
    let tile_row_block_bytes = group_blocks * 512;
    let mut out = vec![0u8; rows_usize * groups_usize];
    for r in 0..rows_usize {
        let rb = r / 128;
        let a = (r % 128) / 32;
        let b = r % 32;
        let tile_row_base = rb * tile_row_block_bytes + b * 16 + a * 4;
        let dst_row = &mut out[r * groups_usize..(r + 1) * groups_usize];
        for gb in 0..group_blocks {
            let src = tile_row_base + gb * 512;
            let dst = &mut dst_row[gb * 4..gb * 4 + 4];
            dst.copy_from_slice(&tiled[src..src + 4]);
        }
    }
    Ok(out)
}

/// F32 스칼라 scale 텐서(`<name>.scale`, `<name>.input_scale`) 값을 읽는다.
fn region_scalar_f32(
    pack: &WeightPack,
    region: &MuseTensorRegion,
) -> Result<f32, MuseWeightsError> {
    let bytes = pack
        .tensor_bytes(&region.name)
        .ok_or_else(|| MuseWeightsError::MissingTensorData(region.name.clone()))?;
    let raw = bytes
        .get(..4)
        .ok_or_else(|| MuseWeightsError::TensorDataTooSmall {
            name: region.name.clone(),
            expected: 4,
            actual: bytes.len() as u64,
        })?;
    let arr: [u8; 4] = raw
        .try_into()
        .map_err(|_| MuseWeightsError::TensorDataTooSmall {
            name: region.name.clone(),
            expected: 4,
            actual: bytes.len() as u64,
        })?;
    Ok(f32::from_le_bytes(arr))
}

fn scaled_ptr(ptr: u64, region: &MuseTensorRegion) -> Result<u64, MuseWeightsError> {
    if region.scales_bytes == 0 {
        return Ok(0);
    }
    ptr.checked_add(region.scales_offset)
        .ok_or_else(|| MuseWeightsError::Overflow("scales device pointer".into()))
}

fn proj_binding(packed: u64, scales: u64, tensor_scale: f32) -> MuseProjBinding {
    MuseProjBinding {
        packed,
        scales,
        input: 0,
        output: 0,
        tensor_scale,
    }
}

/// `.basalt` v2 가중치를 고정 VRAM 버퍼에 스트리밍 적재한 Muse 가중치.
///
/// 모든 `DeviceBuf`와 [`MuseLayerBindings`]는 적재 시점에 1회 생성되며,
/// 추론 루프에서는 추가 할당 없이 읽기 전용으로 참조한다.
pub struct MuseVramWeights<'a> {
    _buffers: Vec<DeviceBuf<'a>>,
    layers: Vec<MuseLayerBindings>,
    /// `token_embd.weight` NVFP4 packed 디바이스 포인터.
    pub embedding_ptr: u64,
    /// `token_embd.weight` NVFP4 scales 디바이스 포인터.
    pub embedding_scales_ptr: u64,
    /// `token_embd.scale` F32 디바이스 포인터.
    pub embedding_scale_ptr: u64,
    /// `token_embd.scale` 값(weight_scale_2).
    pub embedding_tensor_scale: f32,
    /// `output.weight`(LM-head) NVFP4 packed 디바이스 포인터.
    pub lm_head_ptr: u64,
    /// `output.weight`(LM-head) NVFP4 scales 디바이스 포인터.
    pub lm_head_scales_ptr: u64,
    /// `output.scale` F32 디바이스 포인터.
    pub lm_head_scale_ptr: u64,
    /// `output.scale` 값(weight_scale_2).
    pub lm_head_tensor_scale: f32,
    /// `output_norm.weight` BF16 디바이스 포인터.
    pub output_norm_ptr: u64,
    /// 고정 VRAM 총 사용량(바이트).
    pub vram_bytes: u64,
}

impl<'a> MuseVramWeights<'a> {
    /// `WeightPack`을 검증·매핑하고 CUDA 컨텍스트에 스트리밍 적재한다.
    ///
    /// `context`는 호출 스레드에 설정될 CUDA 컨텍스트 핸들이어야 하며,
    /// null이거나 예산 초과·텐서 누락 시 GPU 할당 전에 오류를 반환한다.
    pub fn load(
        driver: &'a CudaDriver,
        context: CUcontext,
        pack: &WeightPack,
    ) -> Result<Self, MuseWeightsError> {
        let map = MuseTensorMap::from_pack(pack)?;
        Self::load_with_map(driver, context, pack, &map)
    }

    /// 팩 경로 진입점과 동일한 계약의 명시적 별칭.
    ///
    /// `--model-path`로 열린 [`WeightPack`]을 그대로 전달해 52층 가중치를
    /// 고정 VRAM 버퍼로 스트리밍 적재한다.
    pub fn load_from_pack(
        driver: &'a CudaDriver,
        context: CUcontext,
        pack: &WeightPack,
    ) -> Result<Self, MuseWeightsError> {
        Self::load(driver, context, pack)
    }

    /// 사전 계산된 [`MuseTensorMap`]으로 VRAM 적재를 수행한다.
    pub fn load_with_map(
        driver: &'a CudaDriver,
        context: CUcontext,
        pack: &WeightPack,
        map: &MuseTensorMap,
    ) -> Result<Self, MuseWeightsError> {
        ensure_context(context)?;
        map.validate_budget(MUSE_VRAM_BUDGET_BYTES)?;
        driver.ctx_set_current(context)?;
        let stream = driver.stream_create(CU_STREAM_NON_BLOCKING)?;
        let mut buffers = Vec::with_capacity(map.tensor_count());

        let embedding_ptr = load_region(driver, &stream, pack, &map.token_embd, &mut buffers)?;
        let embedding_scales_ptr = scaled_ptr(embedding_ptr, &map.token_embd)?;
        let embedding_scale_ptr =
            load_region(driver, &stream, pack, &map.token_embd_scale, &mut buffers)?;
        let embedding_tensor_scale = region_scalar_f32(pack, &map.token_embd_scale)?;

        let lm_head_ptr = load_region(driver, &stream, pack, &map.output, &mut buffers)?;
        let lm_head_scales_ptr = scaled_ptr(lm_head_ptr, &map.output)?;
        let lm_head_scale_ptr =
            load_region(driver, &stream, pack, &map.output_scale, &mut buffers)?;
        let lm_head_tensor_scale = region_scalar_f32(pack, &map.output_scale)?;

        let output_norm_ptr = load_region(driver, &stream, pack, &map.output_norm, &mut buffers)?;

        let mut layers = Vec::with_capacity(map.layers.len());
        for layer in &map.layers {
            let attn_norm_ptr = load_region(driver, &stream, pack, &layer.attn_norm, &mut buffers)?;
            let qgkv_ptr = load_region(driver, &stream, pack, &layer.attn_qgkv, &mut buffers)?;
            let qgkv_scales_ptr = scaled_ptr(qgkv_ptr, &layer.attn_qgkv)?;
            let qgkv_scale_ptr =
                load_region(driver, &stream, pack, &layer.attn_qgkv_scale, &mut buffers)?;
            let qgkv_scale = region_scalar_f32(pack, &layer.attn_qgkv_scale)?;

            let attn_output_ptr =
                load_region(driver, &stream, pack, &layer.attn_output, &mut buffers)?;
            let attn_output_scales_ptr = scaled_ptr(attn_output_ptr, &layer.attn_output)?;
            let attn_output_scale_ptr = load_region(
                driver,
                &stream,
                pack,
                &layer.attn_output_scale,
                &mut buffers,
            )?;
            let attn_output_scale = region_scalar_f32(pack, &layer.attn_output_scale)?;

            let post_attention_norm_ptr = load_region(
                driver,
                &stream,
                pack,
                &layer.post_attention_norm,
                &mut buffers,
            )?;
            let ffn_norm_ptr = load_region(driver, &stream, pack, &layer.ffn_norm, &mut buffers)?;
            let post_ffw_norm_ptr =
                load_region(driver, &stream, pack, &layer.post_ffw_norm, &mut buffers)?;

            let gate_ptr = load_region(driver, &stream, pack, &layer.ffn_gate, &mut buffers)?;
            let gate_scales_ptr = scaled_ptr(gate_ptr, &layer.ffn_gate)?;
            let gate_scale_ptr =
                load_region(driver, &stream, pack, &layer.ffn_gate_scale, &mut buffers)?;
            let gate_scale = region_scalar_f32(pack, &layer.ffn_gate_scale)?;
            let gate_input_scale_ptr = load_region(
                driver,
                &stream,
                pack,
                &layer.ffn_gate_input_scale,
                &mut buffers,
            )?;

            let up_ptr = load_region(driver, &stream, pack, &layer.ffn_up, &mut buffers)?;
            let up_scales_ptr = scaled_ptr(up_ptr, &layer.ffn_up)?;
            let up_scale_ptr =
                load_region(driver, &stream, pack, &layer.ffn_up_scale, &mut buffers)?;
            let up_scale = region_scalar_f32(pack, &layer.ffn_up_scale)?;
            let up_input_scale_ptr = load_region(
                driver,
                &stream,
                pack,
                &layer.ffn_up_input_scale,
                &mut buffers,
            )?;

            let down_ptr = load_region(driver, &stream, pack, &layer.ffn_down, &mut buffers)?;
            let down_scales_ptr = scaled_ptr(down_ptr, &layer.ffn_down)?;
            let down_scale_ptr =
                load_region(driver, &stream, pack, &layer.ffn_down_scale, &mut buffers)?;
            let down_scale = region_scalar_f32(pack, &layer.ffn_down_scale)?;
            let down_input_scale_ptr = load_region(
                driver,
                &stream,
                pack,
                &layer.ffn_down_input_scale,
                &mut buffers,
            )?;

            let qgkv_binding = proj_binding(qgkv_ptr, qgkv_scales_ptr, qgkv_scale);
            let q_dim = MUSE_ATTN_Q_HEADS * MUSE_HEAD_DIM;
            let kv_dim = MUSE_NUM_KV_HEADS * MUSE_HEAD_DIM;
            let qgkv_projs =
                qgkv_projection_bindings(&qgkv_binding, MUSE_HIDDEN_SIZE, q_dim, kv_dim)
                    .map_err(|err| MuseWeightsError::InvalidSpec(err.to_string()))?;
            let attn_gate_binding =
                qgkv_attn_gate_binding(&qgkv_binding, MUSE_HIDDEN_SIZE, q_dim)
                    .map_err(|err| MuseWeightsError::InvalidSpec(err.to_string()))?;
            let o_binding =
                proj_binding(attn_output_ptr, attn_output_scales_ptr, attn_output_scale);
            let gate_binding = proj_binding(gate_ptr, gate_scales_ptr, gate_scale);
            let up_binding = proj_binding(up_ptr, up_scales_ptr, up_scale);
            let down_binding = proj_binding(down_ptr, down_scales_ptr, down_scale);

            let mut bindings = MuseLayerBindings::default();
            bindings.attn_norm_weight = attn_norm_ptr;
            bindings.post_attention_norm_weight = post_attention_norm_ptr;
            bindings.ffn_norm_weight = ffn_norm_ptr;
            bindings.post_ffw_norm_weight = post_ffw_norm_ptr;
            bindings.attn_qgkv = qgkv_binding;
            bindings.attn_qgkv_scale = qgkv_scale_ptr;
            bindings.attn_output_scale = attn_output_scale_ptr;
            bindings.ffn_gate_scale = gate_scale_ptr;
            bindings.ffn_up_scale = up_scale_ptr;
            bindings.ffn_down_scale = down_scale_ptr;
            bindings.ffn_gate_input_scale = gate_input_scale_ptr;
            bindings.ffn_up_input_scale = up_input_scale_ptr;
            bindings.ffn_down_input_scale = down_input_scale_ptr;
            let projections: [MuseProjBinding; MUSE_PROJECTION_COUNT] = [
                qgkv_projs[0],
                qgkv_projs[1],
                qgkv_projs[2],
                o_binding,
                gate_binding,
                up_binding,
                down_binding,
                attn_gate_binding,
            ];
            bindings.projections = projections;
            layers.push(bindings);
        }
        stream.synchronize()?;

        Ok(Self {
            _buffers: buffers,
            layers,
            embedding_ptr,
            embedding_scales_ptr,
            embedding_scale_ptr,
            embedding_tensor_scale,
            lm_head_ptr,
            lm_head_scales_ptr,
            lm_head_scale_ptr,
            lm_head_tensor_scale,
            output_norm_ptr,
            vram_bytes: map.total_bytes,
        })
    }

    /// 0-based 레이어의 디바이스 바인딩 조회.
    pub fn layer(&self, index: usize) -> Option<&MuseLayerBindings> {
        self.layers.get(index)
    }

    /// 전체 레이어 바인딩 슬라이스.
    pub fn layers(&self) -> &[MuseLayerBindings] {
        &self.layers
    }

    /// 적재된 레이어 수.
    pub fn layer_count(&self) -> usize {
        self.layers.len()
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

    fn compact_spec() -> MuseShapeSpec {
        MuseShapeSpec {
            vocab_size: 128,
            hidden_size: 64,
            intermediate_size: 128,
            num_layers: MUSE_NUM_LAYERS,
            num_q_heads: 1,
            num_kv_heads: 1,
            head_dim: 32,
            weight_group_size: 16,
        }
    }

    fn temp_path(tag: &str) -> PathBuf {
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "ds_cuda_muse_weights_{tag}_{}_{}.basalt",
            std::process::id(),
            seq
        ))
    }

    fn write_v2_section(buf: &mut [u8], index: usize, name: &str, offset: u64, byte_len: u64) {
        let entry = 64 + index * 128;
        let nb = name.as_bytes();
        assert!(nb.len() < 64);
        buf[entry..entry + nb.len()].copy_from_slice(nb);
        buf[entry + 64..entry + 72].copy_from_slice(&offset.to_le_bytes());
        buf[entry + 72..entry + 80].copy_from_slice(&byte_len.to_le_bytes());
        buf[entry + 80..entry + 112].copy_from_slice(&[0x5A; 32]);
        buf[112 + entry] = 0;
    }

    fn dtype_json(storage: MuseTensorStorage) -> (&'static str, u32) {
        match storage {
            MuseTensorStorage::NvFp4 => ("NVFP4_PLANES", 45),
            MuseTensorStorage::Bf16 => ("BF16", 30),
            MuseTensorStorage::F32 => ("F32", 0),
        }
    }

    /// 52개 레이어를 가진 합성 `.basalt` v2 팩 파일을 생성한다.
    fn build_synthetic_pack_file(
        spec: MuseShapeSpec,
        omit: Option<&str>,
        tag: &str,
    ) -> (PathBuf, Vec<String>) {
        let expected = expected_tensors(spec).expect("합성 텐서 목록");
        let gguf_start: usize = 4096;
        let mut meta_entries = Vec::new();
        let mut rel_offset: u64 = 0;
        let mut included = Vec::new();
        let mut rel_entries = Vec::new();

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
            included.push(exp.name.clone());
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
        buf[32..64].copy_from_slice(&[0x33; 32]);
        write_v2_section(&mut buf, 0, "gguf", gguf_start as u64, gguf_len);
        write_v2_section(&mut buf, 1, "meta", meta_offset as u64, meta.len() as u64);
        for (idx, (name, off, len)) in rel_entries.iter().enumerate() {
            let start = gguf_start + *off as usize;
            let len = *len as usize;
            if name.ends_with(".scale") || name.ends_with(".input_scale") {
                buf[start..start + 4].copy_from_slice(&0.5f32.to_le_bytes());
            } else {
                // 텐서별 식별 가능한 패턴(실제 내용 검증은 GPU 없이 메타만 확인).
                let fill = (idx % 251) as u8;
                buf[start] = fill;
                let _ = len;
            }
        }
        buf[meta_offset..].copy_from_slice(&meta);

        let path = temp_path(tag);
        fs::write(&path, &buf).expect("합성 팩 기록");
        (path, included)
    }

    #[test]
    fn maps_52_layer_synthetic_weight_pack_and_budget() {
        let spec = compact_spec();
        let (path, included) = build_synthetic_pack_file(spec, None, "map52");
        let pack = WeightPack::open(&path).expect("합성 basalt v2 열기");
        assert_eq!(included.len(), 889);

        let map = MuseTensorMap::from_pack_with(&pack, spec, MUSE_VRAM_BUDGET_BYTES)
            .expect("52층 매핑 성공");
        assert_eq!(map.layers.len(), 52);
        assert_eq!(map.tensor_count(), 5 + 52 * 17);
        assert_eq!(map.token_embd.name, "token_embd.weight");
        assert_eq!(map.token_embd.shape, vec![64, 128]);
        assert_eq!(map.token_embd_scale.name, "token_embd.scale");
        assert_eq!(map.token_embd_scale.shape, vec![1]);
        assert_eq!(map.token_embd_scale.storage, MuseTensorStorage::F32);
        assert_eq!(map.output.name, "output.weight");
        assert_eq!(map.output.shape, vec![64, 128]);
        assert_eq!(map.output_scale.name, "output.scale");
        assert_eq!(map.output_norm.name, "output_norm.weight");

        let layer0 = &map.layers[0];
        assert_eq!(layer0.attn_norm.name, "blk.0.attn_norm.weight");
        assert_eq!(layer0.attn_qgkv.name, "blk.0.attn_qgkv.weight");
        assert_eq!(layer0.attn_qgkv.shape, vec![64, 128]);
        assert_eq!(layer0.attn_qgkv_scale.name, "blk.0.attn_qgkv.scale");
        assert_eq!(layer0.attn_output.name, "blk.0.attn_output.weight");
        assert_eq!(layer0.attn_output.shape, vec![32, 64]);
        assert_eq!(layer0.attn_output_scale.name, "blk.0.attn_output.scale");
        assert_eq!(
            layer0.post_attention_norm.name,
            "blk.0.post_attention_norm.weight"
        );
        assert_eq!(layer0.ffn_norm.name, "blk.0.ffn_norm.weight");
        assert_eq!(layer0.post_ffw_norm.name, "blk.0.post_ffw_norm.weight");
        assert_eq!(layer0.ffn_gate.name, "blk.0.ffn_gate.weight");
        assert_eq!(layer0.ffn_gate.shape, vec![64, 128]);
        assert_eq!(layer0.ffn_gate_scale.name, "blk.0.ffn_gate.scale");
        assert_eq!(
            layer0.ffn_gate_input_scale.name,
            "blk.0.ffn_gate.input_scale"
        );
        assert_eq!(layer0.ffn_up.name, "blk.0.ffn_up.weight");
        assert_eq!(layer0.ffn_down.name, "blk.0.ffn_down.weight");
        assert_eq!(layer0.ffn_down.shape, vec![128, 64]);
        assert_eq!(map.layers[51].ffn_down.name, "blk.51.ffn_down.weight");
        assert_eq!(
            map.layers[51].ffn_down_input_scale.name,
            "blk.51.ffn_down.input_scale"
        );
        assert_eq!(
            layer0.projection(MuseProjection::Q).name,
            "blk.0.attn_qgkv.weight"
        );
        assert_eq!(
            layer0.projection(MuseProjection::K).name,
            "blk.0.attn_qgkv.weight"
        );
        assert_eq!(
            layer0.projection(MuseProjection::V).name,
            "blk.0.attn_qgkv.weight"
        );
        assert_eq!(
            layer0.projection(MuseProjection::O).name,
            "blk.0.attn_output.weight"
        );
        assert_eq!(
            region_scalar_f32(&pack, &map.token_embd_scale).expect("F32 scale 해석"),
            0.5
        );

        let regions = map.regions();
        assert_eq!(regions.len(), 889);
        let mut expected_offset = 0u64;
        for region in &regions {
            assert_eq!(region.vram_offset, expected_offset);
            assert_eq!(region.vram_offset % MUSE_VRAM_ALIGN, 0);
            assert_eq!(region.payload_offset, 0);
            assert!(region.payload_bytes > 0);
            match region.storage {
                MuseTensorStorage::NvFp4 => {
                    assert!(region.scales_bytes > 0);
                    assert_eq!(region.scales_offset, region.payload_bytes);
                }
                MuseTensorStorage::Bf16 | MuseTensorStorage::F32 => {
                    assert_eq!(region.scales_bytes, 0);
                    assert_eq!(region.scales_offset, 0);
                }
            }
            assert_eq!(region.byte_len, region.payload_bytes + region.scales_bytes);
            assert!(region.vram_bytes >= region.byte_len);
            expected_offset += region.vram_bytes;
        }
        assert_eq!(map.total_bytes, expected_offset);
        assert!(map.total_bytes <= MUSE_VRAM_BUDGET_BYTES);
        map.validate_budget(MUSE_VRAM_BUDGET_BYTES).unwrap();

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn rejects_missing_tensor_in_52_layer_pack() {
        let spec = compact_spec();
        let missing = "blk.37.ffn_down.weight";
        let (path, included) = build_synthetic_pack_file(spec, Some(missing), "missing");
        assert_eq!(included.len(), 888);
        let pack = WeightPack::open(&path).expect("누락 팩도 파일 자체는 유효");

        let err = MuseTensorMap::from_pack_with(&pack, spec, MUSE_VRAM_BUDGET_BYTES)
            .expect_err("누락 텐서는 거부되어야 함");
        match err {
            MuseWeightsError::MissingTensor(name) => assert_eq!(name, missing),
            other => panic!("MissingTensor 기대, 실제: {other:?}"),
        }
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn rejects_missing_scale_tensor() {
        let spec = compact_spec();
        let missing = "blk.12.ffn_down.input_scale";
        let (path, _included) = build_synthetic_pack_file(spec, Some(missing), "missing_scale");
        let pack = WeightPack::open(&path).expect("합성 팩 열기");
        let err = MuseTensorMap::from_pack_with(&pack, spec, MUSE_VRAM_BUDGET_BYTES)
            .expect_err("누락 scale 텐서는 거부되어야 함");
        match err {
            MuseWeightsError::MissingTensor(name) => assert_eq!(name, missing),
            other => panic!("MissingTensor 기대, 실제: {other:?}"),
        }
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn default_muse_layout_fits_3090_budget_and_rejects_overflow() {
        let spec = MuseShapeSpec::muse_default();
        let expected = expected_tensors(spec).unwrap();
        assert_eq!(expected.len(), 889);
        assert!(!expected
            .iter()
            .any(|t| t.name == "blk.0.attn_q.weight" || t.name == "blk.0.attn_k.weight"));
        let meta: HashMap<String, (Vec<u64>, u64)> = expected
            .into_iter()
            .map(|t| (t.name, (t.shape, t.byte_len)))
            .collect();
        let lookup = |name: &str| meta.get(name).cloned();

        let map = build_map_from_lookup(lookup, spec, MUSE_VRAM_BUDGET_BYTES)
            .expect("실제 Muse 52층은 예산 내");
        assert_eq!(map.layers.len(), 52);
        assert_eq!(map.total_bytes, 15_670_900_224);
        assert!(map.total_bytes <= MUSE_VRAM_BUDGET_BYTES);
        assert_eq!(map.token_embd.shape, vec![6656, 202_112]);
        assert_eq!(map.output.shape, vec![6656, 202_112]);
        assert_eq!(map.token_embd.byte_len, 756_707_328);
        assert_eq!(map.token_embd.payload_bytes, 672_628_736);
        assert_eq!(map.token_embd.scales_bytes, 84_078_592);
        assert_eq!(map.token_embd_scale.byte_len, 4);

        let layer0 = &map.layers[0];
        assert_eq!(layer0.attn_qgkv.shape, vec![6656, 8704]);
        assert_eq!(layer0.attn_qgkv.byte_len, 32_587_776);
        assert_eq!(layer0.attn_qgkv.payload_bytes, 28_966_912);
        assert_eq!(layer0.attn_qgkv.scales_bytes, 3_620_864);
        assert_eq!(layer0.attn_output.shape, vec![4096, 6656]);
        assert_eq!(layer0.attn_output.byte_len, 15_335_424);
        assert_eq!(layer0.ffn_gate.shape, vec![6656, 19968]);
        assert_eq!(layer0.ffn_gate.byte_len, 74_760_192);
        assert_eq!(layer0.ffn_up.shape, vec![6656, 19968]);
        assert_eq!(layer0.ffn_down.shape, vec![19968, 6656]);
        assert_eq!(layer0.ffn_down.byte_len, 74_760_192);

        let over = map.total_bytes - 1;
        let err =
            build_map_from_lookup(lookup, spec, over).expect_err("예산 1B 초과는 거부되어야 함");
        match err {
            MuseWeightsError::BudgetExceeded { required, budget } => {
                assert_eq!(required, map.total_bytes);
                assert_eq!(budget, over);
            }
            other => panic!("BudgetExceeded 기대, 실제: {other:?}"),
        }
    }

    #[test]
    fn rejects_wrong_shape_or_short_tensor_bytes() {
        let spec = compact_spec();
        let expected = expected_tensors(spec).unwrap();
        let meta: HashMap<String, (Vec<u64>, u64)> = expected
            .into_iter()
            .map(|t| (t.name.clone(), (t.shape, t.byte_len)))
            .collect();
        let mut short = meta.clone();
        short.get_mut("blk.5.attn_qgkv.weight").unwrap().1 -= 1;
        let err = build_map_from_lookup(
            |name| short.get(name).cloned(),
            spec,
            MUSE_VRAM_BUDGET_BYTES,
        )
        .expect_err("바이트 부족은 거부");
        assert!(matches!(err, MuseWeightsError::ByteLenTooSmall { .. }));

        // GGUF 축 순서를 뒤집은 [ne1, ne0] 형상은 거부되어야 한다.
        let mut bad_shape = meta.clone();
        bad_shape.get_mut("blk.5.ffn_down.weight").unwrap().0 = vec![64, 128];
        let err = build_map_from_lookup(
            |name| bad_shape.get(name).cloned(),
            spec,
            MUSE_VRAM_BUDGET_BYTES,
        )
        .expect_err("형상 불일치는 거부");
        assert!(matches!(err, MuseWeightsError::ShapeMismatch { .. }));

        let mut bad_scale = meta;
        bad_scale.get_mut("blk.5.ffn_up.scale").unwrap().1 = 3;
        let err = build_map_from_lookup(
            |name| bad_scale.get(name).cloned(),
            spec,
            MUSE_VRAM_BUDGET_BYTES,
        )
        .expect_err("scale 바이트 부족은 거부");
        assert!(matches!(err, MuseWeightsError::ByteLenTooSmall { .. }));
    }

    #[test]
    fn nvfp4_scale_tiles_are_linearized_row_major() {
        // converter `scale_tiles`와 동일한 순서로 타일을 만든 뒤 역변환 검증.
        let rows = 256usize;
        let groups = 8usize;
        let mut orig = vec![0u8; rows * groups];
        for r in 0..rows {
            for g in 0..groups {
                orig[r * groups + g] = ((r * 13 + g * 7 + 1) & 0xFF) as u8;
            }
        }
        let group_blocks = groups / 4;
        let mut tiled = vec![0u8; rows * groups];
        for r in 0..rows {
            let rb = r / 128;
            let a = (r % 128) / 32;
            let b = r % 32;
            for g in 0..groups {
                let gb = g / 4;
                let c = g % 4;
                let idx = ((((rb * group_blocks + gb) * 32 + b) * 4 + a) * 4) + c;
                tiled[idx] = orig[r * groups + g];
            }
        }
        let got = untile_nvfp4_scales(&tiled, rows as u64, groups as u64, "test").unwrap();
        assert_eq!(got, orig);
        // 타일 정렬이 아닌 형상은 거부한다.
        assert!(untile_nvfp4_scales(&tiled[..tiled.len() - 1], rows as u64, groups as u64, "bad").is_err());
        assert!(untile_nvfp4_scales(&tiled, 64, groups as u64, "bad_rows").is_err());
        assert!(untile_nvfp4_scales(&tiled, rows as u64, 2, "bad_groups").is_err());
    }

    #[test]
    fn missing_cuda_driver_returns_safe_error() {
        let err = match CudaDriver::load_from("__ds_sm86_missing_cuda_driver__") {
            Ok(_) => panic!("존재하지 않는 드라이버 라이브러리가 로드됨"),
            Err(err) => err,
        };
        let mapped: MuseWeightsError = err.into();
        assert!(matches!(
            mapped,
            MuseWeightsError::Driver(CudaError::DriverUnavailable(_))
        ));
        assert!(mapped.to_string().contains("CUDA 드라이버 사용 불가"));
    }

    #[test]
    fn null_context_is_rejected_before_gpu_ops() {
        let err = ensure_context(std::ptr::null_mut()).expect_err("null 컨텍스트 거부");
        assert_eq!(err, MuseWeightsError::NullContext);
    }
}
