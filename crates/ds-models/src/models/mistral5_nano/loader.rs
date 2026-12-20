//!
//! `.basalt` 텐서 매핑 + Nano 전용 Far 접근/오프로드 정책.
//!
//! - SDSA 8층 Far KV는 `NanoZeroCopy`(코어 `SparseMapped`)로 선택 Top-2048 행만
//!   Host Mapped Zero-Copy 직독한다.
//! - 인덱서 키는 전 컨텍스트(1M) 기준 1,296 MiB를 VRAM에 상주시킨다.
//! - 46.2 GiB 라우티드/공유 전문가 가중치는 CPU Pageable RAM(마스터)에 두고
//!   AVX2+FMA 스레드풀로 직접 연산/오프로드하며, VRAM에는 핫 슬롯 캐시만 둔다.

use ds_core::{BasaltPack, DType, EngineError, Result, TensorMeta};

use super::{FfnKind, LayerKind, NanoMeta};

/// Nano 전용 Far 접근 정책.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FarAccessPolicy {
    DenseStaged,
    SparseMapped,
    /// SDSA 8층: 인덱서 키만 VRAM 상주, 선택 행은 Host Mapped Zero-Copy 직독.
    NanoZeroCopy,
}

impl FarAccessPolicy {
    pub fn to_core(self) -> ds_core::FarAccessPolicy {
        match self {
            Self::DenseStaged => ds_core::FarAccessPolicy::DenseStaged,
            Self::SparseMapped | Self::NanoZeroCopy => ds_core::FarAccessPolicy::SparseMapped,
        }
    }
}

/// Nano 플러그인 기본 Far 접근 정책.
pub const NANO_FAR_ACCESS_POLICY: FarAccessPolicy = FarAccessPolicy::NanoZeroCopy;

/// 인덱서 키 VRAM 상주 계약 플래그.
pub const INDEXER_KEY_VRAM_RESIDENT: bool = true;

pub fn far_access_policy(meta: &NanoMeta) -> Result<FarAccessPolicy> {
    match meta.far_access_policy.as_str() {
        "NanoZeroCopy" | "nano_zero_copy" => Ok(FarAccessPolicy::NanoZeroCopy),
        other => Err(EngineError::InvalidConfig(format!(
            "지원하지 않는 Nano FarAccessPolicy: {other}"
        ))),
    }
}

/// CPU Pageable RAM 전문가 오프로드 정책.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuOffloadPolicy {
    /// 전문가 가중치 마스터가 VRAM이 아닌 CPU Pageable RAM에 있음.
    pub pageable_experts: bool,
    /// Xeon AVX2+FMA 오프로드 스레드풀 상한(MAXT).
    pub max_threads: u32,
    /// AVX-512 비의존 AVX2+FMA 필수.
    pub requires_avx2_fma: bool,
    /// 프롬프트 전문가 Fused ReLU² + Q8_1 단일 패스 양자화.
    pub fused_relu2_q8_1: bool,
}

pub fn cpu_offload_policy(meta: &NanoMeta) -> Result<CpuOffloadPolicy> {
    if meta.offload_policy != "cpu_pageable_avx2_fma" {
        return Err(EngineError::InvalidConfig(format!(
            "지원하지 않는 Nano 오프로드 정책: {}",
            meta.offload_policy
        )));
    }
    if meta.offload_max_threads == 0 {
        return Err(EngineError::InvalidConfig(
            "offload_max_threads는 1 이상이어야 함".into(),
        ));
    }
    Ok(CpuOffloadPolicy {
        pageable_experts: true,
        max_threads: meta.offload_max_threads,
        requires_avx2_fma: true,
        fused_relu2_q8_1: meta.offload_fused_relu2_q8_1,
    })
}

/// 인덱서 키 VRAM 상주 바이트(1M 컨텍스트에서 1,296 MiB).
pub fn indexer_key_vram_bytes(meta: &NanoMeta, max_context: u32) -> Result<u64> {
    let layers = u64::from(meta.num_sdsa_layers);
    let cell = u64::from(meta.indexer_key_cell_bytes);
    let ctx = u64::from(max_context);
    layers
        .checked_mul(ctx)
        .and_then(|v| v.checked_mul(cell))
        .ok_or_else(|| EngineError::InvalidPack("인덱서 키 VRAM 크기 오버플로".into()))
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
    IndexerK,
    FfnNorm,
    FfnGate,
    FfnUp,
    FfnDown,
    FfnGateInp,
    FfnSharedGate,
    FfnSharedUp,
    FfnSharedDown,
    FfnExpertGate,
    FfnExpertUp,
    FfnExpertDown,
    MtpNorm,
    MtpQ,
    MtpK,
    MtpV,
    MtpO,
    MtpGate,
    MtpUp,
    MtpDown,
}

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

fn push_binding(
    out: &mut Vec<TensorBinding>,
    meta: &NanoMeta,
    name: String,
    role: TensorRole,
    dtype: DType,
    shape: Vec<u64>,
    layer_index: Option<usize>,
    layer_kind: Option<LayerKind>,
) -> Result<()> {
    let expected_bytes = expected_tensor_bytes(&name, dtype, &shape, meta.weight_group_size)?;
    out.push(TensorBinding {
        name,
        role,
        dtype,
        shape,
        expected_bytes,
        layer_index,
        layer_kind,
        far_access: if layer_kind == Some(LayerKind::Sdsa) {
            Some(NANO_FAR_ACCESS_POLICY)
        } else {
            None
        },
    });
    Ok(())
}

/// 메타데이터로부터 전체 텐서 매핑 테이블을 생성한다.
pub fn build_tensor_table(meta: &NanoMeta) -> Result<Vec<TensorBinding>> {
    meta.validate()?;
    let hidden = u64::from(meta.hidden_size);
    let inter = u64::from(meta.intermediate_size);
    let expert_inter = u64::from(meta.expert_intermediate_size);
    let vocab = u64::from(meta.vocab_size);
    let dims = meta.num_attention_heads as u64;
    let kv_dim = checked_mul(
        u64::from(meta.num_kv_heads),
        u64::from(meta.head_dim),
        "kv_dim",
    )?;
    let _ = dims;
    let idx_dim = u64::from(meta.indexer_key_dim);
    let experts = u64::from(meta.num_experts);
    let mut out = Vec::new();

    push_binding(
        &mut out,
        meta,
        "token_embd.weight".into(),
        TensorRole::TokenEmbedding,
        DType::MxFp8,
        vec![vocab, hidden],
        None,
        None,
    )?;
    push_binding(
        &mut out,
        meta,
        "output_norm.weight".into(),
        TensorRole::OutputNorm,
        DType::Bf16,
        vec![hidden],
        None,
        None,
    )?;

    for layer in 0..meta.num_layers as usize {
        let kind = meta.layer_kind(layer);
        let p = format!("blk.{layer}");
        // 공통 어텐션/노름 텐서 (모든 블록).
        push_binding(
            &mut out,
            meta,
            format!("{p}.attn_norm.weight"),
            TensorRole::AttnNorm,
            DType::Bf16,
            vec![hidden],
            Some(layer),
            Some(kind),
        )?;
        push_binding(
            &mut out,
            meta,
            format!("{p}.attn_q.weight"),
            TensorRole::AttnQ,
            DType::MxFp8,
            vec![hidden, hidden],
            Some(layer),
            Some(kind),
        )?;
        push_binding(
            &mut out,
            meta,
            format!("{p}.attn_k.weight"),
            TensorRole::AttnK,
            DType::MxFp8,
            vec![kv_dim, hidden],
            Some(layer),
            Some(kind),
        )?;
        push_binding(
            &mut out,
            meta,
            format!("{p}.attn_v.weight"),
            TensorRole::AttnV,
            DType::MxFp8,
            vec![kv_dim, hidden],
            Some(layer),
            Some(kind),
        )?;
        push_binding(
            &mut out,
            meta,
            format!("{p}.attn_o.weight"),
            TensorRole::AttnO,
            DType::MxFp8,
            vec![hidden, hidden],
            Some(layer),
            Some(kind),
        )?;
        push_binding(
            &mut out,
            meta,
            format!("{p}.ffn_norm.weight"),
            TensorRole::FfnNorm,
            DType::Bf16,
            vec![hidden],
            Some(layer),
            Some(kind),
        )?;

        if kind == LayerKind::Sdsa {
            // SDSA 인덱서 키 투영(E4M3 키, 전 컨텍스트 VRAM 상주).
            push_binding(
                &mut out,
                meta,
                format!("{p}.attn_indexer_k.weight"),
                TensorRole::IndexerK,
                DType::MxFp8,
                vec![idx_dim, hidden],
                Some(layer),
                Some(kind),
            )?;
        }

        match meta.ffn_kind(layer) {
            FfnKind::Dense => {
                push_binding(
                    &mut out,
                    meta,
                    format!("{p}.ffn_gate.weight"),
                    TensorRole::FfnGate,
                    DType::MxFp8,
                    vec![inter, hidden],
                    Some(layer),
                    Some(kind),
                )?;
                push_binding(
                    &mut out,
                    meta,
                    format!("{p}.ffn_up.weight"),
                    TensorRole::FfnUp,
                    DType::MxFp8,
                    vec![inter, hidden],
                    Some(layer),
                    Some(kind),
                )?;
                push_binding(
                    &mut out,
                    meta,
                    format!("{p}.ffn_down.weight"),
                    TensorRole::FfnDown,
                    DType::MxFp8,
                    vec![hidden, inter],
                    Some(layer),
                    Some(kind),
                )?;
            }
            FfnKind::Moe => {
                push_binding(
                    &mut out,
                    meta,
                    format!("{p}.ffn_gate_inp.weight"),
                    TensorRole::FfnGateInp,
                    DType::MxFp8,
                    vec![experts, hidden],
                    Some(layer),
                    Some(kind),
                )?;
                push_binding(
                    &mut out,
                    meta,
                    format!("{p}.ffn_shared_gate.weight"),
                    TensorRole::FfnSharedGate,
                    DType::MxFp8,
                    vec![expert_inter, hidden],
                    Some(layer),
                    Some(kind),
                )?;
                push_binding(
                    &mut out,
                    meta,
                    format!("{p}.ffn_shared_up.weight"),
                    TensorRole::FfnSharedUp,
                    DType::MxFp8,
                    vec![expert_inter, hidden],
                    Some(layer),
                    Some(kind),
                )?;
                push_binding(
                    &mut out,
                    meta,
                    format!("{p}.ffn_shared_down.weight"),
                    TensorRole::FfnSharedDown,
                    DType::MxFp8,
                    vec![hidden, expert_inter],
                    Some(layer),
                    Some(kind),
                )?;
                push_binding(
                    &mut out,
                    meta,
                    format!("{p}.ffn_experts_gate.weight"),
                    TensorRole::FfnExpertGate,
                    DType::MxFp4,
                    vec![experts, expert_inter, hidden],
                    Some(layer),
                    Some(kind),
                )?;
                push_binding(
                    &mut out,
                    meta,
                    format!("{p}.ffn_experts_up.weight"),
                    TensorRole::FfnExpertUp,
                    DType::MxFp4,
                    vec![experts, expert_inter, hidden],
                    Some(layer),
                    Some(kind),
                )?;
                push_binding(
                    &mut out,
                    meta,
                    format!("{p}.ffn_experts_down.weight"),
                    TensorRole::FfnExpertDown,
                    DType::MxFp4,
                    vec![experts, hidden, expert_inter],
                    Some(layer),
                    Some(kind),
                )?;
            }
        }
    }

    // MTP spec4 초안기(1층, MXFP8 dense).
    let mi = u64::from(meta.mtp_intermediate_size);
    for layer in 0..meta.mtp_layers as usize {
        let p = format!("mtp.{layer}");
        push_binding(
            &mut out,
            meta,
            format!("{p}.norm.weight"),
            TensorRole::MtpNorm,
            DType::Bf16,
            vec![hidden],
            Some(layer),
            None,
        )?;
        push_binding(
            &mut out,
            meta,
            format!("{p}.attn_q.weight"),
            TensorRole::MtpQ,
            DType::MxFp8,
            vec![hidden, hidden],
            Some(layer),
            None,
        )?;
        push_binding(
            &mut out,
            meta,
            format!("{p}.attn_k.weight"),
            TensorRole::MtpK,
            DType::MxFp8,
            vec![kv_dim, hidden],
            Some(layer),
            None,
        )?;
        push_binding(
            &mut out,
            meta,
            format!("{p}.attn_v.weight"),
            TensorRole::MtpV,
            DType::MxFp8,
            vec![kv_dim, hidden],
            Some(layer),
            None,
        )?;
        push_binding(
            &mut out,
            meta,
            format!("{p}.attn_o.weight"),
            TensorRole::MtpO,
            DType::MxFp8,
            vec![hidden, hidden],
            Some(layer),
            None,
        )?;
        push_binding(
            &mut out,
            meta,
            format!("{p}.ffn_gate.weight"),
            TensorRole::MtpGate,
            DType::MxFp8,
            vec![mi, hidden],
            Some(layer),
            None,
        )?;
        push_binding(
            &mut out,
            meta,
            format!("{p}.ffn_up.weight"),
            TensorRole::MtpUp,
            DType::MxFp8,
            vec![mi, hidden],
            Some(layer),
            None,
        )?;
        push_binding(
            &mut out,
            meta,
            format!("{p}.ffn_down.weight"),
            TensorRole::MtpDown,
            DType::MxFp8,
            vec![hidden, mi],
            Some(layer),
            None,
        )?;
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
