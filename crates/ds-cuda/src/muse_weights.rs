//! Phase 3 Muse `.basalt` v2 가중치 → RTX 3090 VRAM 스트리밍 로더.
//!
//! - [`MuseTensorMap`]: GPU 없이 동작하는 순수 텐서 매퍼. 52개 레이어의
//!   이름·형상·바이트 크기를 검증하고, 256B 정렬 VRAM 오프셋과 NVFP4
//!   payload/scale 영역을 계산한다.
//! - [`MuseVramWeights`]: `CudaDriver` + `CUcontext`를 받아 각 텐서를 고정
//!   `DeviceBuf`로 스트리밍 복사하고, 레이어별 [`MuseLayerBindings`]와
//!   임베딩/LM-head/출력 norm 디바이스 포인터를 보관한다.
//!
//! NVFP4 텐서(`NVFP4_PLANES`)는 한 텐서 안에
//! `[packed payload: elems/2 바이트][UE4M3 scales: ceil(elems/16) 바이트]`로
//! 저장된다. 매퍼는 두 영역을 분리해 `packed`/`scales` 포인터로 바인딩한다.
//!
//! 추론 루프 내 동적 GPU 할당은 0회다. 모든 할당·복사는 [`MuseVramWeights::load`]
//! 시점에 1회 수행되며, 23,040 MiB RTX 3090 예산을 초과하면 GPU 호출 전에
//! [`MuseWeightsError::BudgetExceeded`]를 반환한다.

use std::fmt;

use ds_core::WeightPack;

use crate::driver::{
    CudaDriver, CudaError, CudaStream, DeviceBuf, CUcontext, CU_STREAM_NON_BLOCKING,
};
use crate::muse_gpu_exec::{
    MuseLayerBindings, MuseProjBinding, MuseProjection, MUSE_HEAD_DIM, MUSE_HIDDEN_SIZE,
    MUSE_INTERMEDIATE_SIZE, MUSE_NUM_KV_HEADS, MUSE_NUM_LAYERS, MUSE_PROJECTION_COUNT,
};

/// Muse Glimmer 1.5 어휘 크기(`meta.toml`의 `vocab_size`).
pub const MUSE_VOCAB_SIZE: u64 = 131_072;
/// NVFP4 가중치 그룹 크기(UE4M3 스케일 1개당 원소 수).
pub const MUSE_WEIGHT_GROUP_SIZE: u64 = 16;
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
    /// NVFP4 packed payload + UE4M3 scales.
    NvFp4,
}

/// Muse 가중치 텐서의 논리적 역할.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MuseWeightRole {
    TokenEmbedding,
    OutputWeight,
    OutputNorm,
    AttnNorm,
    AttnQ,
    AttnK,
    AttnV,
    AttnO,
    FfnNorm,
    FfnGate,
    FfnUp,
    FfnDown,
}

impl MuseWeightRole {
    /// 레이어 내부 텐서인지 여부.
    pub fn is_layer_tensor(self) -> bool {
        matches!(
            self,
            Self::AttnNorm
                | Self::AttnQ
                | Self::AttnK
                | Self::AttnV
                | Self::AttnO
                | Self::FfnNorm
                | Self::FfnGate
                | Self::FfnUp
                | Self::FfnDown
        )
    }
}

/// Muse 형상 계약. 기본값은 실제 Muse Glimmer 1.5 30B 설정이다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuseShapeSpec {
    pub vocab_size: u64,
    pub hidden_size: u64,
    pub intermediate_size: u64,
    pub num_layers: u32,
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
        let kv_dim = self
            .num_kv_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| MuseWeightsError::Overflow("kv_dim".into()))?;
        for (name, dim) in [
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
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

    fn kv_dim(&self) -> Result<u64, MuseWeightsError> {
        self.num_kv_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| MuseWeightsError::Overflow("kv_dim".into()))
    }
}

/// `.basalt`에서 검증된 텐서 1건의 VRAM 매핑 정보다.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MuseTensorRegion {
    pub name: String,
    pub role: MuseWeightRole,
    pub layer_index: Option<u32>,
    pub shape: Vec<u64>,
    /// 개념적 가중치 아레나 내 정렬된 VRAM 시작 오프셋.
    pub vram_offset: u64,
    /// 실제 디바이스 할당 크기(256B 정렬).
    pub vram_bytes: u64,
    /// 텐서 바이트 길이(payload + scales, 원본 패딩 제외).
    pub byte_len: u64,
    /// packed payload의 할당 내 상대 오프셋(항상 0).
    pub payload_offset: u64,
    /// packed payload 바이트 길이(BF16은 전체 가중치 바이트).
    pub payload_bytes: u64,
    /// NVFP4 scale 영역의 할당 내 상대 오프셋(스케일 없으면 0).
    pub scales_offset: u64,
    /// NVFP4 scale 바이트 길이(BF16은 0).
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

/// 1개 레이어에 속한 9개 텐서 매핑.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MuseLayerTensors {
    pub layer_index: u32,
    pub attn_norm: MuseTensorRegion,
    pub attn_q: MuseTensorRegion,
    pub attn_k: MuseTensorRegion,
    pub attn_v: MuseTensorRegion,
    pub attn_o: MuseTensorRegion,
    pub ffn_norm: MuseTensorRegion,
    pub ffn_gate: MuseTensorRegion,
    pub ffn_up: MuseTensorRegion,
    pub ffn_down: MuseTensorRegion,
}

impl MuseLayerTensors {
    /// 투영 슬롯(`Q/K/V/O/Gate/Up/Down`)에 대응하는 텐서 매핑.
    pub fn projection(&self, slot: MuseProjection) -> &MuseTensorRegion {
        match slot {
            MuseProjection::Q => &self.attn_q,
            MuseProjection::K => &self.attn_k,
            MuseProjection::V => &self.attn_v,
            MuseProjection::O => &self.attn_o,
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
    pub output: MuseTensorRegion,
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

    /// 매핑된 전체 텐서 개수(임베딩/출력/출력 norm + 52×9).
    pub fn tensor_count(&self) -> usize {
        3 + self.layers.len() * 9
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
        out.push(&self.output);
        out.push(&self.output_norm);
        for layer in &self.layers {
            out.push(&layer.attn_norm);
            out.push(&layer.attn_q);
            out.push(&layer.attn_k);
            out.push(&layer.attn_v);
            out.push(&layer.attn_o);
            out.push(&layer.ffn_norm);
            out.push(&layer.ffn_gate);
            out.push(&layer.ffn_up);
            out.push(&layer.ffn_down);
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

fn expected_tensors(spec: MuseShapeSpec) -> Result<Vec<ExpectedTensor>, MuseWeightsError> {
    spec.validate()?;
    let hidden = spec.hidden_size;
    let inter = spec.intermediate_size;
    let vocab = spec.vocab_size;
    let kv_dim = spec.kv_dim()?;
    let group = spec.weight_group_size;
    let mut out = Vec::with_capacity(3 + spec.num_layers as usize * 9);

    let mut push = |name: String,
                    role: MuseWeightRole,
                    layer_index: Option<u32>,
                    shape: Vec<u64>,
                    is_nvfp4: bool|
     -> Result<(), MuseWeightsError> {
        let (payload_bytes, scales_bytes) = if is_nvfp4 {
            nvfp4_byte_split(&shape, group, &name)?
        } else {
            (bf16_bytes(&shape, &name)?, 0)
        };
        let byte_len = checked_add(payload_bytes, scales_bytes, &name)?;
        out.push(ExpectedTensor {
            name,
            role,
            layer_index,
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
        vec![vocab, hidden],
        true,
    )?;
    push(
        "output.weight".into(),
        MuseWeightRole::OutputWeight,
        None,
        vec![vocab, hidden],
        true,
    )?;
    push(
        "output_norm.weight".into(),
        MuseWeightRole::OutputNorm,
        None,
        vec![hidden],
        false,
    )?;

    for layer in 0..spec.num_layers {
        let p = format!("blk.{layer}");
        push(
            format!("{p}.attn_norm.weight"),
            MuseWeightRole::AttnNorm,
            Some(layer),
            vec![hidden],
            false,
        )?;
        push(
            format!("{p}.attn_q.weight"),
            MuseWeightRole::AttnQ,
            Some(layer),
            vec![hidden, hidden],
            true,
        )?;
        push(
            format!("{p}.attn_k.weight"),
            MuseWeightRole::AttnK,
            Some(layer),
            vec![kv_dim, hidden],
            true,
        )?;
        push(
            format!("{p}.attn_v.weight"),
            MuseWeightRole::AttnV,
            Some(layer),
            vec![kv_dim, hidden],
            true,
        )?;
        push(
            format!("{p}.attn_o.weight"),
            MuseWeightRole::AttnO,
            Some(layer),
            vec![hidden, hidden],
            true,
        )?;
        push(
            format!("{p}.ffn_norm.weight"),
            MuseWeightRole::FfnNorm,
            Some(layer),
            vec![hidden],
            false,
        )?;
        push(
            format!("{p}.ffn_gate.weight"),
            MuseWeightRole::FfnGate,
            Some(layer),
            vec![inter, hidden],
            true,
        )?;
        push(
            format!("{p}.ffn_up.weight"),
            MuseWeightRole::FfnUp,
            Some(layer),
            vec![inter, hidden],
            true,
        )?;
        push(
            format!("{p}.ffn_down.weight"),
            MuseWeightRole::FfnDown,
            Some(layer),
            vec![hidden, inter],
            true,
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
    let output = next_region()?;
    let output_norm = next_region()?;
    let mut layers = Vec::with_capacity(spec.num_layers as usize);
    for layer in 0..spec.num_layers {
        layers.push(MuseLayerTensors {
            layer_index: layer,
            attn_norm: next_region()?,
            attn_q: next_region()?,
            attn_k: next_region()?,
            attn_v: next_region()?,
            attn_o: next_region()?,
            ffn_norm: next_region()?,
            ffn_gate: next_region()?,
            ffn_up: next_region()?,
            ffn_down: next_region()?,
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
        output,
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
    buf.copy_from_host(&bytes[..needed], stream)?;
    let ptr = buf.as_raw();
    buffers.push(buf);
    Ok(ptr)
}

fn scaled_ptr(ptr: u64, region: &MuseTensorRegion) -> Result<u64, MuseWeightsError> {
    if region.scales_bytes == 0 {
        return Ok(0);
    }
    ptr.checked_add(region.scales_offset)
        .ok_or_else(|| MuseWeightsError::Overflow("scales device pointer".into()))
}

fn proj_binding(
    packed: u64,
    region: &MuseTensorRegion,
) -> Result<MuseProjBinding, MuseWeightsError> {
    Ok(MuseProjBinding {
        packed,
        scales: scaled_ptr(packed, region)?,
        input: 0,
        output: 0,
        tensor_scale: 1.0,
    })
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
    /// `output.weight`(LM-head) NVFP4 packed 디바이스 포인터.
    pub lm_head_ptr: u64,
    /// `output.weight`(LM-head) NVFP4 scales 디바이스 포인터.
    pub lm_head_scales_ptr: u64,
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

        let embedding_ptr =
            load_region(driver, &stream, pack, &map.token_embd, &mut buffers)?;
        let embedding_scales_ptr = scaled_ptr(embedding_ptr, &map.token_embd)?;
        let lm_head_ptr = load_region(driver, &stream, pack, &map.output, &mut buffers)?;
        let lm_head_scales_ptr = scaled_ptr(lm_head_ptr, &map.output)?;
        let output_norm_ptr =
            load_region(driver, &stream, pack, &map.output_norm, &mut buffers)?;

        let mut layers = Vec::with_capacity(map.layers.len());
        for layer in &map.layers {
            let attn_norm_ptr =
                load_region(driver, &stream, pack, &layer.attn_norm, &mut buffers)?;
            let q_ptr = load_region(driver, &stream, pack, &layer.attn_q, &mut buffers)?;
            let k_ptr = load_region(driver, &stream, pack, &layer.attn_k, &mut buffers)?;
            let v_ptr = load_region(driver, &stream, pack, &layer.attn_v, &mut buffers)?;
            let o_ptr = load_region(driver, &stream, pack, &layer.attn_o, &mut buffers)?;
            let ffn_norm_ptr =
                load_region(driver, &stream, pack, &layer.ffn_norm, &mut buffers)?;
            let gate_ptr = load_region(driver, &stream, pack, &layer.ffn_gate, &mut buffers)?;
            let up_ptr = load_region(driver, &stream, pack, &layer.ffn_up, &mut buffers)?;
            let down_ptr = load_region(driver, &stream, pack, &layer.ffn_down, &mut buffers)?;

            let mut bindings = MuseLayerBindings::default();
            bindings.attn_norm_weight = attn_norm_ptr;
            bindings.ffn_norm_weight = ffn_norm_ptr;
            let projections: [MuseProjBinding; MUSE_PROJECTION_COUNT] = [
                proj_binding(q_ptr, &layer.attn_q)?,
                proj_binding(k_ptr, &layer.attn_k)?,
                proj_binding(v_ptr, &layer.attn_v)?,
                proj_binding(o_ptr, &layer.attn_o)?,
                proj_binding(gate_ptr, &layer.ffn_gate)?,
                proj_binding(up_ptr, &layer.ffn_up)?,
                proj_binding(down_ptr, &layer.ffn_down)?,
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
            lm_head_ptr,
            lm_head_scales_ptr,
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
            num_kv_heads: 2,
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
            let is_nvfp4 = exp.scales_bytes > 0;
            let shape_json = exp
                .shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            meta_entries.push(format!(
                "\"{}\":{{\"type\":\"{}\",\"type_id\":{},\"shape\":[{}],\"bytes\":{},\"offset\":{}}}",
                exp.name,
                if is_nvfp4 { "NVFP4_PLANES" } else { "BF16" },
                if is_nvfp4 { 45 } else { 30 },
                shape_json,
                exp.byte_len,
                rel_offset,
            ));
            rel_entries.push((exp.name.clone(), rel_offset, exp.byte_len));
            rel_offset = checked_add(rel_offset, exp.byte_len, "합성 데이터").unwrap();
            included.push(exp.name.clone());
        }

        let gguf_len = rel_offset;
        let meta = format!(
            "{{\"format\":\"basalt\",\"version\":2,\"arch\":\"Muse\",\"tensors\":{{{}}}}}",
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
            // 텐서별 식별 가능한 패턴(실제 내용 검증은 GPU 없이 메타만 확인).
            let fill = (idx % 251) as u8;
            let slice = &mut buf[start..start + *len as usize];
            slice[0] = fill;
            // 이름 길이 기반 패턴을 첫 바이트에만 기록해 대용량 합성 비용을 줄인다.
            let _ = name;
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
        assert_eq!(included.len(), 471);

        let map = MuseTensorMap::from_pack_with(&pack, spec, MUSE_VRAM_BUDGET_BYTES)
            .expect("52층 매핑 성공");
        assert_eq!(map.layers.len(), 52);
        assert_eq!(map.tensor_count(), 3 + 52 * 9);
        assert_eq!(map.token_embd.name, "token_embd.weight");
        assert_eq!(map.output.name, "output.weight");
        assert_eq!(map.output_norm.name, "output_norm.weight");
        assert_eq!(map.layers[0].attn_norm.name, "blk.0.attn_norm.weight");
        assert_eq!(map.layers[0].attn_q.name, "blk.0.attn_q.weight");
        assert_eq!(map.layers[0].attn_o.name, "blk.0.attn_o.weight");
        assert_eq!(map.layers[51].ffn_down.name, "blk.51.ffn_down.weight");

        let regions = map.regions();
        assert_eq!(regions.len(), 471);
        let mut expected_offset = 0u64;
        for region in &regions {
            assert_eq!(region.vram_offset, expected_offset);
            assert_eq!(region.vram_offset % MUSE_VRAM_ALIGN, 0);
            assert_eq!(region.payload_offset, 0);
            assert!(region.payload_bytes > 0);
            if matches!(
                region.role,
                MuseWeightRole::AttnNorm | MuseWeightRole::FfnNorm | MuseWeightRole::OutputNorm
            ) {
                assert_eq!(region.scales_bytes, 0);
                assert_eq!(region.scales_offset, 0);
            } else {
                assert!(region.scales_bytes > 0);
                assert_eq!(region.scales_offset, region.payload_bytes);
            }
            assert_eq!(
                region.byte_len,
                region.payload_bytes + region.scales_bytes
            );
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
        assert_eq!(included.len(), 470);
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
    fn default_muse_layout_fits_3090_budget_and_rejects_overflow() {
        let spec = MuseShapeSpec::muse_default();
        let expected = expected_tensors(spec).unwrap();
        let meta: HashMap<String, (Vec<u64>, u64)> = expected
            .into_iter()
            .map(|t| (t.name, (t.shape, t.byte_len)))
            .collect();
        let lookup = |name: &str| meta.get(name).cloned();

        let map = build_map_from_lookup(lookup, spec, MUSE_VRAM_BUDGET_BYTES)
            .expect("실제 Muse 52층은 예산 내");
        assert_eq!(map.layers.len(), 52);
        assert_eq!(map.total_bytes, 15_336_821_760);
        assert!(map.total_bytes <= MUSE_VRAM_BUDGET_BYTES);
        assert_eq!(map.token_embd.payload_bytes, 436_207_616);
        assert_eq!(map.token_embd.scales_bytes, 54_525_952);

        let over = map.total_bytes - 1;
        let err = build_map_from_lookup(lookup, spec, over)
            .expect_err("예산 1B 초과는 거부되어야 함");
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
        short.get_mut("blk.5.attn_q.weight").unwrap().1 -= 1;
        let err = build_map_from_lookup(
            |name| short.get(name).cloned(),
            spec,
            MUSE_VRAM_BUDGET_BYTES,
        )
        .expect_err("바이트 부족은 거부");
        assert!(matches!(err, MuseWeightsError::ByteLenTooSmall { .. }));

        let mut bad_shape = meta;
        bad_shape.get_mut("blk.5.attn_k.weight").unwrap().0[0] = 32;
        let err = build_map_from_lookup(
            |name| bad_shape.get(name).cloned(),
            spec,
            MUSE_VRAM_BUDGET_BYTES,
        )
        .expect_err("형상 불일치는 거부");
        assert!(matches!(err, MuseWeightsError::ShapeMismatch { .. }));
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
