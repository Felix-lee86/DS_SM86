//! Muse Glimmer 1.5 텐서 매핑 테이블 및 `.basalt` 검증 로더.
//!
//! 로드 시 1회 텐서 이름 → 역할/형상/양자화 포맷을 대조하고,
//! 할당 전에 차원 곱 오버플로와 경계 위반을 전수 거부한다.

use ds_core::{BasaltPack, DType, EngineError, Result, TensorMeta};

use super::{LayerKind, MuseMeta};

/// Muse 전용 Far 접근 정책.
///
/// `ds_core::FarAccessPolicy::DenseStaged`와 1:1 대응하며,
/// Muse Global 13층은 창당 1회 유효 구간만 VRAM Stage H2D 한다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FarAccessPolicy {
    DenseStaged,
    SparseMapped,
    /// Muse Global Dense: 유효 `[far_at..max_pos+1)`만 Stage H2D.
    MuseStageH2D,
}

impl FarAccessPolicy {
    pub fn to_core(self) -> ds_core::FarAccessPolicy {
        match self {
            Self::DenseStaged | Self::MuseStageH2D => ds_core::FarAccessPolicy::DenseStaged,
            Self::SparseMapped => ds_core::FarAccessPolicy::SparseMapped,
        }
    }
}

/// Muse 플러그인 기본 Far 접근 정책.
pub const MUSE_FAR_ACCESS_POLICY: FarAccessPolicy = FarAccessPolicy::MuseStageH2D;

pub fn far_access_policy(meta: &MuseMeta) -> Result<FarAccessPolicy> {
    match meta.far_access_policy.as_str() {
        "MuseStageH2D" | "dense_staged" => Ok(FarAccessPolicy::MuseStageH2D),
        other => Err(EngineError::InvalidConfig(format!(
            "지원하지 않는 Muse FarAccessPolicy: {other}"
        ))),
    }
}

/// 텐서의 논리적 역할.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorRole {
    TokenEmbedding,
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
    DrafterNorm,
    DrafterQ,
    DrafterK,
    DrafterV,
    DrafterO,
    DrafterGate,
    DrafterUp,
    DrafterDown,
}

/// 1개 레이어 텐서 템플릿(이름 패턴 + 기대 형상/포맷).
#[derive(Debug, Clone, Copy)]
pub struct TensorTemplate {
    pub name: &'static str,
    pub role: TensorRole,
    pub dtype: DType,
}

/// 레이어 텐서 순서(모든 레이어 공통).
pub const LAYER_TENSORS: &[TensorTemplate] = &[
    TensorTemplate { name: "attn_norm.weight", role: TensorRole::AttnNorm, dtype: DType::Bf16 },
    TensorTemplate { name: "attn_q.weight", role: TensorRole::AttnQ, dtype: DType::NvFp4 },
    TensorTemplate { name: "attn_k.weight", role: TensorRole::AttnK, dtype: DType::NvFp4 },
    TensorTemplate { name: "attn_v.weight", role: TensorRole::AttnV, dtype: DType::NvFp4 },
    TensorTemplate { name: "attn_o.weight", role: TensorRole::AttnO, dtype: DType::NvFp4 },
    TensorTemplate { name: "ffn_norm.weight", role: TensorRole::FfnNorm, dtype: DType::Bf16 },
    TensorTemplate { name: "ffn_gate.weight", role: TensorRole::FfnGate, dtype: DType::NvFp4 },
    TensorTemplate { name: "ffn_up.weight", role: TensorRole::FfnUp, dtype: DType::NvFp4 },
    TensorTemplate { name: "ffn_down.weight", role: TensorRole::FfnDown, dtype: DType::NvFp4 },
];

/// 드래프터 레이어 텐서 순서.
pub const DRAFTER_TENSORS: &[TensorTemplate] = &[
    TensorTemplate { name: "norm.weight", role: TensorRole::DrafterNorm, dtype: DType::Bf16 },
    TensorTemplate { name: "attn_q.weight", role: TensorRole::DrafterQ, dtype: DType::NvFp4 },
    TensorTemplate { name: "attn_k.weight", role: TensorRole::DrafterK, dtype: DType::NvFp4 },
    TensorTemplate { name: "attn_v.weight", role: TensorRole::DrafterV, dtype: DType::NvFp4 },
    TensorTemplate { name: "attn_o.weight", role: TensorRole::DrafterO, dtype: DType::NvFp4 },
    TensorTemplate { name: "ffn_gate.weight", role: TensorRole::DrafterGate, dtype: DType::NvFp4 },
    TensorTemplate { name: "ffn_up.weight", role: TensorRole::DrafterUp, dtype: DType::NvFp4 },
    TensorTemplate { name: "ffn_down.weight", role: TensorRole::DrafterDown, dtype: DType::NvFp4 },
];

/// 검증된 텐서 1건의 매핑 정보.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorBinding {
    pub name: String,
    pub role: TensorRole,
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub expected_bytes: u64,
    pub layer_index: Option<usize>,
    pub layer_kind: Option<LayerKind>,
    pub far_access: Option<FarAccessPolicy>,
}

fn checked_mul(a: u64, b: u64, ctx: &str) -> Result<u64> {
    a.checked_mul(b)
        .ok_or_else(|| EngineError::InvalidPack(format!("{ctx}: 차원 곱 오버플로")))
}

fn checked_add(a: u64, b: u64, ctx: &str) -> Result<u64> {
    a.checked_add(b)
        .ok_or_else(|| EngineError::InvalidPack(format!("{ctx}: 바이트 합산 오버플로")))
}

fn element_count(shape: &[u64], name: &str) -> Result<u64> {
    let mut n = 1u64;
    for &d in shape {
        if d == 0 {
            return Err(EngineError::InvalidPack(format!(
                "{name}: 0 차원은 허용되지 않음"
            )));
        }
        n = checked_mul(n, d, name)?;
    }
    Ok(n)
}

/// dtype·형상 기준 최소 저장 바이트(패딩 제외).
pub fn expected_tensor_bytes(
    name: &str,
    dtype: DType,
    shape: &[u64],
    weight_group_size: u32,
) -> Result<u64> {
    let elems = element_count(shape, name)?;
    match dtype {
        DType::NvFp4 | DType::MxFp4 => {
            let g = u64::from(weight_group_size.max(1));
            let payload = checked_add(elems, 1, name)? / 2;
            let scales = checked_add(elems, g - 1, name)? / g;
            checked_add(payload, scales, name)
        }
        DType::MxFp8 | DType::Int8 => Ok(elems),
        DType::Bf16 | DType::Fp16 => checked_mul(elems, 2, name),
        DType::Fp32 => checked_mul(elems, 4, name),
    }
}

fn binding(
    name: String,
    role: TensorRole,
    dtype: DType,
    shape: Vec<u64>,
    group: u32,
    layer_index: Option<usize>,
    layer_kind: Option<LayerKind>,
) -> Result<TensorBinding> {
    let expected_bytes = expected_tensor_bytes(&name, dtype, &shape, group)?;
    Ok(TensorBinding {
        name,
        role,
        dtype,
        shape,
        expected_bytes,
        layer_index,
        layer_kind,
        far_access: if layer_kind == Some(LayerKind::GlobalNoPe) {
            Some(MUSE_FAR_ACCESS_POLICY)
        } else {
            None
        },
    })
}

/// 메타데이터로부터 전체 텐서 매핑 테이블을 생성한다.
pub fn build_tensor_table(meta: &MuseMeta) -> Result<Vec<TensorBinding>> {
    meta.validate()?;
    let hidden = u64::from(meta.hidden_size);
    let inter = u64::from(meta.intermediate_size);
    let vocab = u64::from(meta.vocab_size);
    let kv_dim = checked_mul(
        u64::from(meta.num_kv_heads),
        u64::from(meta.head_dim),
        "kv_dim",
    )?;
    let group = meta.weight_group_size;
    let mut out = Vec::new();

    out.push(binding(
        "token_embd.weight".into(),
        TensorRole::TokenEmbedding,
        DType::NvFp4,
        vec![vocab, hidden],
        group,
        None,
        None,
    )?);
    out.push(binding(
        "output_norm.weight".into(),
        TensorRole::OutputNorm,
        DType::Bf16,
        vec![hidden],
        group,
        None,
        None,
    )?);

    for layer in 0..meta.num_layers as usize {
        let kind = meta.layer_kind(layer);
        for t in LAYER_TENSORS {
            let shape = match t.role {
                TensorRole::AttnNorm | TensorRole::FfnNorm => vec![hidden],
                TensorRole::AttnQ | TensorRole::AttnO => vec![hidden, hidden],
                TensorRole::AttnK | TensorRole::AttnV => vec![kv_dim, hidden],
                TensorRole::FfnGate | TensorRole::FfnUp => vec![inter, hidden],
                TensorRole::FfnDown => vec![hidden, inter],
                _ => unreachable!("레이어 템플릿 역할 불일치"),
            };
            out.push(binding(
                format!("blk.{layer}.{}", t.name),
                t.role,
                t.dtype,
                shape,
                group,
                Some(layer),
                Some(kind),
            )?);
        }
    }

    let dh = u64::from(meta.drafter_hidden_size);
    let di = u64::from(meta.drafter_intermediate_size);
    for layer in 0..meta.drafter_layers as usize {
        for t in DRAFTER_TENSORS {
            let shape = match t.role {
                TensorRole::DrafterNorm => vec![dh],
                TensorRole::DrafterQ | TensorRole::DrafterO => vec![dh, dh],
                TensorRole::DrafterK | TensorRole::DrafterV => vec![dh, dh],
                TensorRole::DrafterGate | TensorRole::DrafterUp => vec![di, dh],
                TensorRole::DrafterDown => vec![dh, di],
                _ => unreachable!("드래프터 템플릿 역할 불일치"),
            };
            out.push(binding(
                format!("dflash.{layer}.{}", t.name),
                t.role,
                t.dtype,
                shape,
                group,
                Some(layer),
                None,
            )?);
        }
    }
    Ok(out)
}

/// 매핑 테이블과 실제 `.basalt` 텐서 메타를 대조 검증한다.
pub fn validate_against_pack(table: &[TensorBinding], pack: &BasaltPack) -> Result<()> {
    for expected in table {
        let actual: &TensorMeta = pack.get_tensor(&expected.name).ok_or_else(|| {
            EngineError::InvalidPack(format!("필수 텐서 누락: {}", expected.name))
        })?;
        if actual.dtype != expected.dtype {
            return Err(EngineError::InvalidPack(format!(
                "{}: dtype 불일치(기대 {:?}, 실제 {:?})",
                expected.name, expected.dtype, actual.dtype
            )));
        }
        if actual.shape != expected.shape {
            return Err(EngineError::InvalidPack(format!(
                "{}: 형상 불일치(기대 {:?}, 실제 {:?})",
                expected.name, expected.shape, actual.shape
            )));
        }
        if actual.byte_len < expected.expected_bytes {
            return Err(EngineError::InvalidPack(format!(
                "{}: 바이트 부족(기대 ≥ {}, 실제 {})",
                expected.name, expected.expected_bytes, actual.byte_len
            )));
        }
        if actual.offset % 256 != 0 || actual.end_offset() < actual.offset {
            return Err(EngineError::InvalidPack(format!(
                "{}: 정렬/경계 위반",
                expected.name
            )));
        }
    }
    Ok(())
}
