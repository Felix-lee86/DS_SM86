//! 돌쇠엔진 `Hy4.1-flash` (`hy_v4_flash`) FITQ 2.0 가중치 로더 (Phase 1).
//!
//! 설계 문서: `docs/DESIGN_HY41.md` §3·§4.
//!
//! - [`Hy41CoreWeights`]: 42층 언어 코어(`L0..L41` Gated MLA + iHC + Indexer + Dense/LatentMoE +
//!   Engram 투영부와 헤드)를 GPU 슬랩에 적재하며 임베딩은 호스트에서 행별로 읽는다.
//! - 전문가·DFly·Engram 샤드 및 입력 부호는 매니페스트의 실제 참조를 따른다.
//! - 압축 배포본의 행 스케일은 최초 접근 시 한 번만 FP32로 확장한다.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use ds_core::fitq2_pack::{
    Fitq2Manifest, Fitq2Pack, Fitq2Storage, Fitq2TensorRecord, FqCode, FQ2_CODE_PLAIN8,
};

use crate::driver::{CUcontext, CudaDriver};
use crate::fitq2_weights::{
    resolve_a8_block_size, Fitq2GpuArena, Fitq2HostEncoding, Fitq2HostTables, Fitq2ProjBinding,
};

// ---------------------------------------------------------------------------
// Hy4.1-flash 아키텍처 상수 (DESIGN_HY41.md §3)
// ---------------------------------------------------------------------------

/// 언어 코어 층 수(`L0..L41`).
pub const HY41_NUM_LAYERS: usize = 42;
/// 은닉 차원.
pub const HY41_HIDDEN_SIZE: u32 = 3072;
/// iHC 스트림 수(`flat = 4 × 3072 = 12288`).
pub const HY41_HC_MULT: usize = 4;
/// LatentMoE 라우티드 전문가 수.
pub const HY41_NUM_EXPERTS: usize = 512;
/// DSA(Compressed Indexer) 12층(0-기준).
pub const HY41_DSA_LAYERS: [usize; 12] = [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41];
/// Engram 4층(0-기준).
pub const HY41_ENGRAM_LAYERS: [usize; 4] = [1, 11, 21, 31];
/// 내장 `DFly2.1` 드래프터 층 수.
pub const HY41_DFLY_LAYERS: usize = 5;
/// DFly2.1 드래프터가 KV를 공유하는 타깃 DSA층 5개(모두 32-head DSA).
pub const DFLY_TARGET_KV_LAYERS: [usize; HY41_DFLY_LAYERS] = [25, 29, 33, 37, 41];
/// 내장 `SigLIP2` 비전 층 수.
pub const HY41_VISION_LAYERS: usize = 27;
/// Engram `value/query/key` 투영 출력 차원(`ple_dim`).
pub const HY41_ENGRAM_DIM: usize = 3072;
/// Engram 헤드별 lookup 표 상수(16 헤드 × 96).
pub const HY41_ENGRAM_LOOKUP_HEADS: usize = 16;

// ---------------------------------------------------------------------------
// exact 파라미터 / 선형 투영(혼재 포맷)
// ---------------------------------------------------------------------------

/// `exact`(비양자화) 파라미터 dtype.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hy41ExactDtype {
    Bf16,
    F16,
    F32,
    I32,
}

impl Hy41ExactDtype {
    pub fn parse(dtype: &str) -> Result<Self, String> {
        match dtype {
            "BF16" => Ok(Self::Bf16),
            "F16" => Ok(Self::F16),
            "F32" => Ok(Self::F32),
            "I32" => Ok(Self::I32),
            other => Err(format!("Hy41 exact 미지원 dtype: {other}")),
        }
    }

    pub fn item_bytes(self) -> u64 {
        match self {
            Self::Bf16 | Self::F16 => 2,
            Self::F32 | Self::I32 => 4,
        }
    }
}

/// VRAM에 상주한 `exact` 텐서 1건(디바이스 주소 + dtype + shape).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hy41ExactParam {
    pub name: String,
    pub ptr: u64,
    pub dtype: Hy41ExactDtype,
    pub shape: Vec<u64>,
}

impl Hy41ExactParam {
    pub fn numel(&self) -> u64 {
        self.shape.iter().product()
    }

    pub fn nbytes(&self) -> u64 {
        self.numel() * self.dtype.item_bytes()
    }
}

/// 코어 선형 투영 1건. `packed(fq6)` / `plain8` / `exact(BF16 등)` 혼재를 그대로 수용한다.
#[derive(Debug, Clone, PartialEq)]
pub enum Hy41Linear {
    /// FITQ 2.0 `packed`(스트림 타일 + `s_row` + `out_signs`).
    Packed {
        tensor: String,
        binding: Fitq2ProjBinding,
    },
    /// FITQ 2.0 `plain8`(`u8` + `s_row` + `out_signs`).
    Plain8 {
        tensor: String,
        binding: Fitq2ProjBinding,
    },
    /// `exact`(BF16 등) 선형 텐서.
    Exact {
        tensor: String,
        ptr: u64,
        dtype: Hy41ExactDtype,
        shape: Vec<u64>,
    },
}

impl Hy41Linear {
    pub fn tensor_name(&self) -> &str {
        match self {
            Self::Packed { tensor, .. }
            | Self::Plain8 { tensor, .. }
            | Self::Exact { tensor, .. } => tensor,
        }
    }

    /// `packed`/`plain8` 공용 커널 바인딩. `exact`면 `None`.
    pub fn binding(&self) -> Option<&Fitq2ProjBinding> {
        match self {
            Self::Packed { binding, .. } | Self::Plain8 { binding, .. } => Some(binding),
            Self::Exact { .. } => None,
        }
    }

    /// 선형 텐서 `[N, K]` 차원.
    pub fn n_k(&self) -> (u32, u32) {
        match self {
            Self::Packed { binding, .. } | Self::Plain8 { binding, .. } => (binding.n, binding.k),
            Self::Exact { shape, .. } if shape.len() == 2 => (shape[0] as u32, shape[1] as u32),
            Self::Exact { shape, .. } => (shape.first().copied().unwrap_or(0) as u32, 1),
        }
    }

    /// FITQ 2.0 공유 ABI 코드 ID. `exact`면 `None`.
    pub fn code_id(&self) -> Option<u32> {
        self.binding().map(|b| b.code_id)
    }
}

// ---------------------------------------------------------------------------
// 층 구성요소
// ---------------------------------------------------------------------------

/// iHC pre-mix 파라미터(`hc_base [8]`, `hc_fn [8,12288]`, `hc_scale [2]`, 모두 FP32 exact).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hy41HcPreWeights {
    pub hc_base: Hy41ExactParam,
    pub hc_fn: Hy41ExactParam,
    pub hc_scale: Hy41ExactParam,
}

/// `model.hc_head`(4→1 collapse, 모두 FP32 exact).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hy41HcHeadWeights {
    pub hc_head_base: Hy41ExactParam,
    pub hc_head_fn: Hy41ExactParam,
    pub hc_head_scale: Hy41ExactParam,
}

/// DSA 12층 Compressed Indexer(exact 텐서 8종).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hy41IndexerWeights {
    pub query_projection: Hy41ExactParam,
    pub token_key_projection: Hy41ExactParam,
    pub token_key_norm: Hy41ExactParam,
    pub head_weight_projection: Hy41ExactParam,
    pub key_value_projection: Hy41ExactParam,
    pub key_gate_projection: Hy41ExactParam,
    pub intra_group_ape: Hy41ExactParam,
    pub key_norm: Hy41ExactParam,
}

/// Gated MLA(+선택적 Compressed Indexer) 가중치.
#[derive(Debug, Clone, PartialEq)]
pub struct Hy41AttnWeights {
    pub q_a_proj: Hy41Linear,
    pub q_a_layernorm: Hy41ExactParam,
    pub q_b_proj: Hy41Linear,
    pub kv_a_proj_with_mqa: Hy41Linear,
    pub kv_a_layernorm: Hy41ExactParam,
    pub kv_b_proj: Hy41Linear,
    pub linear_gate: Hy41Linear,
    pub o_proj: Hy41Linear,
    pub learnable_sink_param: Hy41ExactParam,
    pub post_proj_norm: Hy41ExactParam,
    /// DSA 12층에만 존재.
    pub indexer: Option<Hy41IndexerWeights>,
}

/// L0 Dense MLP(`3072→13824→3072`, unclamped SwiGLU + `post_fc2_norm`).
#[derive(Debug, Clone, PartialEq)]
pub struct Hy41DenseMlpWeights {
    pub gate_proj: Hy41Linear,
    pub up_proj: Hy41Linear,
    pub down_proj: Hy41Linear,
    pub post_fc2_norm: Hy41ExactParam,
}

/// 라우터(`mlp.gate.weight` BF16 + `e_score_correction_bias` FP32).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hy41RouterWeights {
    pub gate_weight: Hy41ExactParam,
    pub e_score_correction_bias: Hy41ExactParam,
}

/// LatentMoE 공유/저랭크 투영부(`L1..41`).
#[derive(Debug, Clone, PartialEq)]
pub struct Hy41MoeLayerWeights {
    pub router: Hy41RouterWeights,
    pub shared_experts: Hy41SharedExpertWeights,
    pub routed_expert_down_proj: Hy41Linear,
    pub routed_expert_up_proj: Hy41Linear,
    pub combine_output_norm: Hy41ExactParam,
}

/// Shared Expert(Muse/Qwen4 `fq6` 또는 `plain8`) 3종.
#[derive(Debug, Clone, PartialEq)]
pub struct Hy41SharedExpertWeights {
    pub gate_proj: Hy41Linear,
    pub up_proj: Hy41Linear,
    pub down_proj: Hy41Linear,
}

/// 층 MLP 종류(L0=Dense, L1..41=LatentMoE).
#[derive(Debug, Clone, PartialEq)]
pub enum Hy41LayerMlp {
    Dense(Hy41DenseMlpWeights),
    Moe(Hy41MoeLayerWeights),
}

/// Engram 4층(`L1,11,21,31`) 투영/정규화 가중치.
#[derive(Debug, Clone, PartialEq)]
pub struct Hy41EngramLayerWeights {
    pub key_projs: Vec<Hy41Linear>,
    pub key_proj_biases: Vec<Hy41ExactParam>,
    pub value_proj: Hy41Linear,
    pub value_proj_bias: Hy41ExactParam,
    pub lookup_per_head_norms: Vec<Hy41ExactParam>,
    pub norm_key: Vec<Hy41ExactParam>,
    pub norm_query: Vec<Hy41ExactParam>,
    pub unified_pre_gamma: Hy41ExactParam,
    pub unified_per_hc_scales: Vec<Hy41ExactParam>,
    /// 압축 ID 테이블(`I32 [120818]`, shard 00~01 상주).
    pub lookup_table: Hy41ExactParam,
    /// 거대 lookup 임베딩(`BF16 [164994380, 96]`, shard `23..26`) 메타 — Phase 3 NVMe mmap 대상.
    pub multi_head_embedding: Hy41AuxTensor,
}

/// 언어 코어 1층.
#[derive(Debug, Clone, PartialEq)]
pub struct Hy41LayerCore {
    pub layer: usize,
    pub is_dsa: bool,
    pub is_dense_mlp: bool,
    pub has_engram: bool,
    pub hc_attn: Hy41HcPreWeights,
    pub hc_mlp: Hy41HcPreWeights,
    pub input_layernorm: Hy41ExactParam,
    pub post_attention_layernorm: Hy41ExactParam,
    pub attn: Hy41AttnWeights,
    pub mlp: Hy41LayerMlp,
    pub engram: Option<Hy41EngramLayerWeights>,
}

// ---------------------------------------------------------------------------
// 언어 코어 VRAM 적재기
// ---------------------------------------------------------------------------

fn exact_param(pack: &Fitq2Pack, arena: &Fitq2GpuArena<'_>, name: &str) -> Result<Hy41ExactParam, String> {
    let meta = pack
        .tensor(name)
        .ok_or_else(|| format!("Hy41 필수 텐서 메타 누락: {name}"))?;
    let dtype = match &meta.storage {
        Fitq2Storage::Exact { dtype } => Hy41ExactDtype::parse(dtype)?,
        other => {
            return Err(format!(
                "Hy41 {name}: exact 텐서가 아님(실제 {other:?})"
            ))
        }
    };
    let ptr = arena.exact_ptr(name)?;
    Ok(Hy41ExactParam {
        name: name.to_string(),
        ptr,
        dtype,
        shape: meta.shape.clone(),
    })
}

pub(crate) fn linear(pack: &Fitq2Pack, arena: &Fitq2GpuArena<'_>, name: &str) -> Result<Hy41Linear, String> {
    let meta = pack
        .tensor(name)
        .ok_or_else(|| format!("Hy41 필수 텐서 메타 누락: {name}"))?;
    match &meta.storage {
        Fitq2Storage::Packed { .. } => Ok(Hy41Linear::Packed {
            tensor: name.to_string(),
            binding: arena.proj_binding(name)?,
        }),
        Fitq2Storage::Plain8 { .. } => Ok(Hy41Linear::Plain8 {
            tensor: name.to_string(),
            binding: arena.proj_binding(name)?,
        }),
        Fitq2Storage::Exact { dtype } => Ok(Hy41Linear::Exact {
            tensor: name.to_string(),
            ptr: arena.exact_ptr(name)?,
            dtype: Hy41ExactDtype::parse(dtype)?,
            shape: meta.shape.clone(),
        }),
        other => Err(format!(
            "Hy41 {name}: 코어 선형은 packed/plain8/exact만 허용(실제 {other:?})"
        )),
    }
}

/// 코어 VRAM에 올리지 않는 호스트 전용 선형(`kv_b_proj`). 형상·코덱 메타만 담고 디바이스 주소는 0이다.
/// 소비자는 `unpack_kv`(호스트 팩 언팩)뿐이며 커널 바인딩으로 쓰지 않는다.
pub(crate) fn host_linear(pack: &Fitq2Pack, name: &str) -> Result<Hy41Linear, String> {
    let meta = pack
        .tensor(name)
        .ok_or_else(|| format!("Hy41 필수 텐서 메타 누락: {name}"))?;
    let [n, k] = meta.shape[..] else {
        return Err(format!("Hy41 {name}: 선형 shape 랭크 오류 {:?}", meta.shape));
    };
    let (n, k) = (
        u32::try_from(n).map_err(|_| format!("{name}: N u32 초과"))?,
        u32::try_from(k).map_err(|_| format!("{name}: K u32 초과"))?,
    );
    let binding = |code_id, unit, centre_s8, rot_in: u64, rot_out: u64| Fitq2ProjBinding {
        streams: 0,
        s_row: 0,
        out_signs: 0,
        sign_in: 0,
        n,
        k,
        code_id,
        unit,
        centre_s8,
        rot_in: rot_in as u32,
        rot_out: rot_out as u32,
        a8_block_size: 0,
    };
    let tensor = name.to_string();
    match &meta.storage {
        Fitq2Storage::Packed {
            code,
            unit,
            rot_in,
            rot_out,
            ..
        } => Ok(Hy41Linear::Packed {
            tensor,
            binding: binding(code.code_id(), *unit, code.centre_s8(), *rot_in, *rot_out),
        }),
        Fitq2Storage::Plain8 { rot_in, rot_out, .. } => Ok(Hy41Linear::Plain8 {
            tensor,
            binding: binding(FQ2_CODE_PLAIN8, 1.0, 0.0, *rot_in, *rot_out),
        }),
        other => Err(format!(
            "Hy41 {name}: 호스트 선형은 packed/plain8만 허용(실제 {other:?})"
        )),
    }
}

fn exact_meta_nbytes(rec: &Fitq2TensorRecord) -> Result<u64, String> {
    let Fitq2Storage::Exact { dtype } = &rec.storage else {
        return Err("exact 텐서가 아님".into());
    };
    let item = match dtype.as_str() {
        "BF16" | "F16" | "I16" | "U16" => 2u64,
        "F32" | "I32" | "U32" => 4u64,
        "U8" | "I8" | "BOOL" => 1u64,
        "U64" | "I64" | "F64" => 8u64,
        other => return Err(format!("미지원 exact dtype: {other}")),
    };
    let numel: u64 = rec
        .shape
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| "shape numel 오버플로".to_string())?;
    numel
        .checked_mul(item)
        .ok_or_else(|| "exact 바이트 오버플로".to_string())
}

/// 실제 텐서 배치와 입력 부호 참조로 샤드를 고른다. 한 샤드에 여러 용도가 섞일 수 있다.
pub(crate) fn hy41_shards(m: &Fitq2Manifest, include_experts: bool) -> Vec<usize> {
    let mut selected = BTreeSet::new();
    for (name, rec) in &m.tensors {
        if matches!(rec.storage, Fitq2Storage::Signs { .. })
            || name.starts_with("vit.")
            || name.contains(".multi_head_embedding.embedding.weight")
            || (!include_experts && (name.contains(".mlp.experts.") || name.starts_with("model.dfly_layers.")))
        {
            continue;
        }
        selected.insert(rec.shard);
        if let Fitq2Storage::Packed { sign_in: Some(key), .. }
            | Fitq2Storage::Plain8 { sign_in: Some(key), .. } = &rec.storage
        {
            if let Some(sign) = m.tensors.get(key) {
                selected.insert(sign.shard);
            }
        }
    }
    selected.into_iter().collect()
}

/// 코어 VRAM에는 전문가와 대형 조회 테이블을 올리지 않는다.
pub fn is_hy41_core_vram_tensor(name: &str, _meta: &Fitq2TensorRecord) -> bool {
    if name.contains(".mlp.experts.") || name.contains(".multi_head_embedding.embedding.weight") {
        return false;
    }
    if name == "model.embed_tokens.weight" {
        return false;
    }
    // kv_b는 prewarm이 호스트 팩에서 직접 언팩해 BF16/FP32 `Cache.kv_b`로 올리므로 packed 사본은 VRAM 중복.
    if name.ends_with(".self_attn.kv_b_proj.weight") {
        return false;
    }
    name == "lm_head.weight"
        || name == "HEAD.in.lm_head"
        || name == "model.norm.weight"
        || name.starts_with("model.hc_head.")
        || name.starts_with("model.layers.")
        || (name.starts_with('L') && name.contains(".in."))
}

/// `Hy4.1-flash` 언어 코어 VRAM 상주 가중치.
pub struct Hy41CoreWeights<'d> {
    pack: Arc<Fitq2Pack>,
    arena: Fitq2GpuArena<'d>,
    host_tables: Fitq2HostTables,
    embed_tokens_name: String,
    pub lm_head: Hy41Linear,
    pub final_norm: Hy41ExactParam,
    pub hc_head: Hy41HcHeadWeights,
    pub layers: Vec<Hy41LayerCore>,
}

impl<'d> Hy41CoreWeights<'d> {
    /// 코어의 샤드만 열고 임베딩은 호스트에서 행 단위로 읽는다.
    pub fn load_core_only(
        dir: &Path,
        driver: &'d CudaDriver,
        context: CUcontext,
    ) -> Result<Self, String> {
        let pack = Arc::new(
            Fitq2Pack::open_matching(dir, |m| hy41_shards(m, false))
                .map_err(|e| format!("Hy41 코어 샤드 open_selected 실패: {e}"))?,
        );
        if let Some(mt) = pack.manifest().model_type() {
            if mt != "hy_v4_flash" {
                return Err(format!(
                    "Hy41 manifest model_type 불일치: 기대 hy_v4_flash, 실제 {mt}"
                ));
            }
        }

        let signs: BTreeSet<_> = pack.manifest().tensors.iter().filter_map(|(name, rec)| {
            if !is_hy41_core_vram_tensor(name, rec) { return None; }
            match &rec.storage {
                Fitq2Storage::Packed { sign_in, .. } | Fitq2Storage::Plain8 { sign_in, .. } => sign_in.as_deref(),
                _ => None,
            }
        }).collect();
        let arena = Fitq2GpuArena::load(driver, context, &pack, |name, rec| {
            is_hy41_core_vram_tensor(name, rec) || signs.contains(name)
        })
            .map_err(|e| format!("Hy41 코어 GPU 아레나 적재 실패: {e}"))?;

        let embed_tokens_name = "model.embed_tokens.weight".to_string();
        let host_tables = Fitq2HostTables::from_pack(Arc::clone(&pack), |name, _| {
            name == embed_tokens_name
        })?;
        let embed_tbl = host_tables
            .table(&embed_tokens_name)
            .ok_or_else(|| "Hy41 embed_tokens 호스트 테이블 누락".to_string())?;
        if !matches!(embed_tbl.encoding, Fitq2HostEncoding::Int8Row | Fitq2HostEncoding::ExactBf16)
            || embed_tbl.rows != 120_832
            || embed_tbl.cols != HY41_HIDDEN_SIZE as usize
        {
            return Err(format!(
                "Hy41 embed_tokens 형식 불일치: encoding={:?}, rows={}, cols={}",
                embed_tbl.encoding, embed_tbl.rows, embed_tbl.cols
            ));
        }

        let lm_head = linear(&pack, &arena, "lm_head.weight")?;
        let final_norm = exact_param(&pack, &arena, "model.norm.weight")?;
        let hc_head = Hy41HcHeadWeights {
            hc_head_base: exact_param(&pack, &arena, "model.hc_head.hc_head_base")?,
            hc_head_fn: exact_param(&pack, &arena, "model.hc_head.hc_head_fn")?,
            hc_head_scale: exact_param(&pack, &arena, "model.hc_head.hc_head_scale")?,
        };

        let mut layers = Vec::with_capacity(HY41_NUM_LAYERS);
        for layer in 0..HY41_NUM_LAYERS {
            layers.push(build_layer_core(&pack, &arena, layer)?);
        }

        Ok(Self {
            pack,
            arena,
            host_tables,
            embed_tokens_name,
            lm_head,
            final_norm,
            hc_head,
            layers,
        })
    }

    /// 코어 호스트 mmap(`Arc<Fitq2Pack>`) — embed 제로카피 조회·전문가 슬라이스 해석용.
    pub fn pack(&self) -> &Arc<Fitq2Pack> {
        &self.pack
    }

    /// 호스트 상주 `embed_tokens` 제로카피 테이블.
    pub fn embed_tokens_table(&self) -> Result<&crate::fitq2_weights::Fitq2HostTable, String> {
        self.host_tables
            .table(&self.embed_tokens_name)
            .ok_or_else(|| "Hy41 embed_tokens 호스트 테이블 누락".to_string())
    }

    /// 호스트 상주 테이블 전체(`embed_tokens` 1건, VRAM +0 B).
    pub fn host_tables(&self) -> &Fitq2HostTables {
        &self.host_tables
    }

    /// 코어 VRAM 슬랩 총 바이트(256B 정렬).
    pub fn total_vram_bytes(&self) -> u64 {
        self.arena.total_vram_bytes()
    }

    /// 코어 GPU 슬랩 개수.
    pub fn slab_count(&self) -> usize {
        self.arena.slab_count()
    }

    /// 코어 GPU 슬랩별 요약.
    pub fn slab_summaries(&self) -> &[crate::fitq2_weights::Fitq2SlabSummary] {
        self.arena.slab_summaries()
    }

    /// GPU 아레나 참조(후속 커널 바인딩용).
    pub fn arena(&self) -> &Fitq2GpuArena<'d> {
        &self.arena
    }
}

fn build_hc_pre(
    pack: &Fitq2Pack,
    arena: &Fitq2GpuArena<'_>,
    layer: usize,
    prefix: &str,
) -> Result<Hy41HcPreWeights, String> {
    Ok(Hy41HcPreWeights {
        hc_base: exact_param(pack, arena, &format!("model.layers.{layer}.{prefix}.hc_pre.hc_base"))?,
        hc_fn: exact_param(pack, arena, &format!("model.layers.{layer}.{prefix}.hc_pre.hc_fn"))?,
        hc_scale: exact_param(pack, arena, &format!("model.layers.{layer}.{prefix}.hc_pre.hc_scale"))?,
    })
}

fn build_indexer(
    pack: &Fitq2Pack,
    arena: &Fitq2GpuArena<'_>,
    layer: usize,
) -> Result<Hy41IndexerWeights, String> {
    let p = format!("model.layers.{layer}.self_attn.compressed_indexer");
    Ok(Hy41IndexerWeights {
        query_projection: exact_param(pack, arena, &format!("{p}.query_projection.weight"))?,
        token_key_projection: exact_param(pack, arena, &format!("{p}.token_key_projection.weight"))?,
        token_key_norm: exact_param(pack, arena, &format!("{p}.token_key_norm.weight"))?,
        head_weight_projection: exact_param(pack, arena, &format!("{p}.head_weight_projection.weight"))?,
        key_value_projection: exact_param(pack, arena, &format!("{p}.key_value_projection.weight"))?,
        key_gate_projection: exact_param(pack, arena, &format!("{p}.key_gate_projection.weight"))?,
        intra_group_ape: exact_param(pack, arena, &format!("{p}.intra_group_ape"))?,
        key_norm: exact_param(pack, arena, &format!("{p}.key_norm.weight"))?,
    })
}

fn build_attn(
    pack: &Fitq2Pack,
    arena: &Fitq2GpuArena<'_>,
    layer: usize,
    is_dsa: bool,
) -> Result<Hy41AttnWeights, String> {
    let p = format!("model.layers.{layer}.self_attn");
    let indexer = if is_dsa {
        Some(build_indexer(pack, arena, layer)?)
    } else {
        None
    };
    Ok(Hy41AttnWeights {
        q_a_proj: linear(pack, arena, &format!("{p}.q_a_proj.weight"))?,
        q_a_layernorm: exact_param(pack, arena, &format!("{p}.q_a_layernorm.weight"))?,
        q_b_proj: linear(pack, arena, &format!("{p}.q_b_proj.weight"))?,
        kv_a_proj_with_mqa: linear(pack, arena, &format!("{p}.kv_a_proj_with_mqa.weight"))?,
        kv_a_layernorm: exact_param(pack, arena, &format!("{p}.kv_a_layernorm.weight"))?,
        kv_b_proj: host_linear(pack, &format!("{p}.kv_b_proj.weight"))?,
        linear_gate: linear(pack, arena, &format!("{p}.linear_gate.weight"))?,
        o_proj: linear(pack, arena, &format!("{p}.o_proj.weight"))?,
        learnable_sink_param: exact_param(pack, arena, &format!("{p}.learnable_sink_param"))?,
        post_proj_norm: exact_param(pack, arena, &format!("{p}.post_proj_norm.weight"))?,
        indexer,
    })
}

fn build_dense_mlp(
    pack: &Fitq2Pack,
    arena: &Fitq2GpuArena<'_>,
    layer: usize,
) -> Result<Hy41DenseMlpWeights, String> {
    let p = format!("model.layers.{layer}.mlp");
    Ok(Hy41DenseMlpWeights {
        gate_proj: linear(pack, arena, &format!("{p}.gate_proj.weight"))?,
        up_proj: linear(pack, arena, &format!("{p}.up_proj.weight"))?,
        down_proj: linear(pack, arena, &format!("{p}.down_proj.weight"))?,
        post_fc2_norm: exact_param(pack, arena, &format!("{p}.post_fc2_norm.weight"))?,
    })
}

fn build_moe_layer(
    pack: &Fitq2Pack,
    arena: &Fitq2GpuArena<'_>,
    layer: usize,
) -> Result<Hy41MoeLayerWeights, String> {
    let p = format!("model.layers.{layer}.mlp");
    let router = Hy41RouterWeights {
        gate_weight: exact_param(pack, arena, &format!("{p}.gate.weight"))?,
        e_score_correction_bias: exact_param(pack, arena, &format!("{p}.gate.e_score_correction_bias"))?,
    };
    let shared_experts = Hy41SharedExpertWeights {
        gate_proj: linear(pack, arena, &format!("{p}.shared_experts.gate_proj.weight"))?,
        up_proj: linear(pack, arena, &format!("{p}.shared_experts.up_proj.weight"))?,
        down_proj: linear(pack, arena, &format!("{p}.shared_experts.down_proj.weight"))?,
    };
    Ok(Hy41MoeLayerWeights {
        router,
        shared_experts,
        routed_expert_down_proj: linear(pack, arena, &format!("{p}.routed_expert_down_proj.weight"))?,
        routed_expert_up_proj: linear(pack, arena, &format!("{p}.routed_expert_up_proj.weight"))?,
        combine_output_norm: exact_param(pack, arena, &format!("{p}.combine_output_norm.weight"))?,
    })
}

fn build_engram(
    pack: &Fitq2Pack,
    arena: &Fitq2GpuArena<'_>,
    layer: usize,
) -> Result<Hy41EngramLayerWeights, String> {
    let p = format!("model.layers.{layer}.engram_layer");
    let mut key_projs = Vec::with_capacity(4);
    let mut key_proj_biases = Vec::with_capacity(4);
    for i in 0..4 {
        key_projs.push(linear(pack, arena, &format!("{p}.key_projs.{i}.weight"))?);
        key_proj_biases.push(exact_param(pack, arena, &format!("{p}.key_projs.{i}.bias"))?);
    }
    let mut lookup_per_head_norms = Vec::with_capacity(HY41_ENGRAM_LOOKUP_HEADS);
    for i in 0..HY41_ENGRAM_LOOKUP_HEADS {
        lookup_per_head_norms.push(exact_param(
            pack,
            arena,
            &format!("{p}.lookup_per_head_norms.{i}.weight"),
        )?);
    }
    let mut norm_key = Vec::with_capacity(4);
    let mut norm_query = Vec::with_capacity(4);
    let mut unified_per_hc_scales = Vec::with_capacity(4);
    for i in 0..4 {
        norm_key.push(exact_param(pack, arena, &format!("{p}.norm_key.{i}.weight"))?);
        norm_query.push(exact_param(pack, arena, &format!("{p}.norm_query.{i}.weight"))?);
        unified_per_hc_scales.push(exact_param(
            pack,
            arena,
            &format!("{p}.unified_per_hc_scales.{i}"),
        )?);
    }
    let mut mhe_name = format!("{p}.multi_head_embedding.embedding.weight");
    if pack.tensor(&mhe_name).is_none() {
        mhe_name.push_str(".qweight");
    }
    let mhe_meta = pack
        .tensor(&mhe_name)
        .ok_or_else(|| format!("Hy41 필수 텐서 메타 누락: {mhe_name}"))?;
    let multi_head_embedding = aux_tensor_from_meta(&mhe_name, mhe_meta)?;

    Ok(Hy41EngramLayerWeights {
        key_projs,
        key_proj_biases,
        value_proj: linear(pack, arena, &format!("{p}.value_proj.weight"))?,
        value_proj_bias: exact_param(pack, arena, &format!("{p}.value_proj.bias"))?,
        lookup_per_head_norms,
        norm_key,
        norm_query,
        unified_pre_gamma: exact_param(pack, arena, &format!("{p}.unified_pre_gamma"))?,
        unified_per_hc_scales,
        lookup_table: exact_param(pack, arena, &format!("{p}.lookup_table"))?,
        multi_head_embedding,
    })
}

fn build_layer_core(
    pack: &Fitq2Pack,
    arena: &Fitq2GpuArena<'_>,
    layer: usize,
) -> Result<Hy41LayerCore, String> {
    let is_dsa = HY41_DSA_LAYERS.contains(&layer);
    let is_dense_mlp = layer == 0;
    let has_engram = HY41_ENGRAM_LAYERS.contains(&layer);
    let lp = format!("model.layers.{layer}");
    let mlp = if is_dense_mlp {
        Hy41LayerMlp::Dense(build_dense_mlp(pack, arena, layer)?)
    } else {
        Hy41LayerMlp::Moe(build_moe_layer(pack, arena, layer)?)
    };
    let engram = if has_engram {
        Some(build_engram(pack, arena, layer)?)
    } else {
        None
    };
    Ok(Hy41LayerCore {
        layer,
        is_dsa,
        is_dense_mlp,
        has_engram,
        hc_attn: build_hc_pre(pack, arena, layer, "hc_attn_layer")?,
        hc_mlp: build_hc_pre(pack, arena, layer, "hc_mlp_layer")?,
        input_layernorm: exact_param(pack, arena, &format!("{lp}.input_layernorm.weight"))?,
        post_attention_layernorm: exact_param(
            pack,
            arena,
            &format!("{lp}.post_attention_layernorm.weight"),
        )?,
        attn: build_attn(pack, arena, layer, is_dsa)?,
        mlp,
        engram,
    })
}

// ---------------------------------------------------------------------------
// 호스트 전문가 메타 인덱스 (shard 02..22 없이 manifest만으로 구축)
// ---------------------------------------------------------------------------

/// 매니페스트 shape/코드로 계산한 파트 바이트 범위(길이).
///
/// 실제 파일 오프셋은 safetensors 헤더에 있으며, 해당 샤드를 연 `Fitq2Pack`의
/// `part_bytes()`가 0-copy `&[u8]` 슬라이스를 반환한다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hy41PartRange {
    pub len: u64,
}

/// 라우티드 전문가 1 투영(`down` 또는 `gate_up`) 메타.
#[derive(Debug, Clone, PartialEq)]
pub struct Hy41HostExpertMeta {
    pub layer: u16,
    pub expert: u16,
    pub shard_idx: usize,
    pub code_id: u32,
    pub unit: f32,
    pub n: u32,
    pub k: u32,
    pub rot_in: u32,
    pub rot_out: u32,
    pub a8_block_size: u32,
    pub streams_range: Hy41PartRange,
    pub s_row_range: Hy41PartRange,
    pub out_signs_range: Hy41PartRange,
    /// 입력 부호(`sign_in`) 파트 바이트 길이.
    pub sign_in_range: Hy41PartRange,
    pub tensor_name: String,
    pub sign_in_name: Option<String>,
    pub sign_in_shard: Option<usize>,
}

/// 1층 라우티드 전문가 테이블(512개) + 공용 `gate_up` 입력 부호.
#[derive(Debug, Clone, PartialEq)]
pub struct Hy41LayerExpertTable {
    pub layer: usize,
    pub num_experts: usize,
    /// `L{L}.in.mlp.experts.gate_up` (층당 1개 공용 signs).
    pub gate_up_sign_in: Hy41SignsRef,
    pub down: Vec<Hy41HostExpertMeta>,
    pub gate_up: Vec<Hy41HostExpertMeta>,
}

/// signs 텐서 참조(`bits` 파트).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hy41SignsRef {
    pub name: String,
    pub shard: usize,
    pub range: Hy41PartRange,
}

/// 41층 × 512 전문가 메타 인덱스(총 20,992 전문가 × 2 투영).
#[derive(Debug, Clone, PartialEq)]
pub struct Hy41HostExpertIndex {
    tables: Vec<Hy41LayerExpertTable>,
}

impl Hy41HostExpertIndex {
    /// manifest만으로 인덱스를 구축한다(샤드 파일 무접촉).
    pub fn from_manifest(manifest: &Fitq2Manifest) -> Result<Self, String> {
        let layers: Vec<usize> = (1..HY41_NUM_LAYERS).collect();
        Self::from_manifest_layers(manifest, &layers, HY41_NUM_EXPERTS)
    }

    fn from_manifest_layers(
        manifest: &Fitq2Manifest,
        layers: &[usize],
        num_experts: usize,
    ) -> Result<Self, String> {
        let mut tables = Vec::with_capacity(layers.len());
        for &layer in layers {
            let expert_name = |e: usize, proj: &str| {
                let short = format!("model.layers.{layer}.mlp.experts.{e}.{proj}");
                if manifest.tensors.contains_key(&short) { short } else { format!("{short}_proj.weight") }
            };
            let mut down = Vec::with_capacity(num_experts);
            let mut gate_up = Vec::with_capacity(num_experts);
            for e in 0..num_experts {
                let down_name = expert_name(e, "down");
                let gate_name = expert_name(e, "gate_up");
                let drec = manifest
                    .tensors
                    .get(&down_name)
                    .ok_or_else(|| format!("Hy41 전문가 텐서 누락: {down_name}"))?;
                let grec = manifest
                    .tensors
                    .get(&gate_name)
                    .ok_or_else(|| format!("Hy41 전문가 텐서 누락: {gate_name}"))?;
                down.push(expert_meta(manifest, layer, e, &down_name, drec)?);
                gate_up.push(expert_meta(manifest, layer, e, &gate_name, grec)?);
            }
            let sign = gate_up.first().and_then(|g| g.sign_in_name.as_deref())
                .ok_or_else(|| format!("Hy41 L{layer} gate_up 입력 부호 누락"))?;
            if gate_up.iter().any(|g| g.sign_in_name.as_deref() != Some(sign)) {
                return Err(format!("Hy41 L{layer} gate_up 입력 부호가 공용이 아님"));
            }
            let gate_up_sign_in = signs_ref(sign, &manifest.tensors[sign])?;
            tables.push(Hy41LayerExpertTable {
                layer,
                num_experts,
                gate_up_sign_in,
                down,
                gate_up,
            });
        }
        Ok(Self { tables })
    }

    pub fn layers(&self) -> &[Hy41LayerExpertTable] {
        &self.tables
    }

    pub fn layer(&self, layer: usize) -> Option<&Hy41LayerExpertTable> {
        self.tables.iter().find(|t| t.layer == layer)
    }

    /// 인덱싱된 총 (층, 전문가) 수.
    pub fn expert_count(&self) -> usize {
        self.tables.iter().map(|t| t.num_experts).sum()
    }
}

impl Hy41LayerExpertTable {
    /// 해당 전문가의 실제 `mmap` 0-copy 슬라이스를 반환한다(해당 샤드가 열려 있어야 함).
    pub fn resolve<'a>(
        &'a self,
        pack: &'a Fitq2Pack,
        expert: usize,
    ) -> Result<Hy41ResolvedExpert<'a>, String> {
        if expert >= self.num_experts {
            return Err(format!(
                "Hy41 전문가 인덱스 범위 오류(L{}): {expert} >= {}",
                self.layer, self.num_experts
            ));
        }
        Ok(Hy41ResolvedExpert {
            down: resolve_proj(pack, &self.down[expert])?,
            gate_up: resolve_proj(pack, &self.gate_up[expert])?,
        })
    }
}

fn signs_ref(
    name: &str,
    rec: &Fitq2TensorRecord,
) -> Result<Hy41SignsRef, String> {
    let Fitq2Storage::Signs { .. } = &rec.storage else {
        return Err(format!("Hy41 {name}: signs 텐서가 아님({:?})", rec.storage));
    };
    let len = signs_bits_bytes(rec)?;
    Ok(Hy41SignsRef {
        name: name.to_string(),
        shard: rec.shard,
        range: Hy41PartRange { len },
    })
}

fn signs_bits_bytes(rec: &Fitq2TensorRecord) -> Result<u64, String> {
    match &rec.storage {
        Fitq2Storage::Signs { n, .. } => Ok(((n + 31) / 32) * 4),
        other => Err(format!("signs 파트 길이 계산 불가: {other:?}")),
    }
}

fn expert_meta(
    manifest: &Fitq2Manifest,
    layer: usize,
    expert: usize,
    tensor_name: &str,
    rec: &Fitq2TensorRecord,
) -> Result<Hy41HostExpertMeta, String> {
    if rec.shape.len() != 2 {
        return Err(format!(
            "Hy41 전문가 텐서 {tensor_name}: shape 랭크 오류 {:?}",
            rec.shape
        ));
    }
    let n = rec.shape[0] as u32;
    let k = rec.shape[1] as u32;
    let (code, unit, rot_in, rot_out, sign_in, streams_len, out_signs_len) = match &rec.storage {
        Fitq2Storage::Packed {
            code,
            unit,
            rot_in,
            rot_out,
            sign_in,
            ..
        } => {
            let w = code.words_per_tile() as u64;
            let streams = (k as u64 / 16) * (n as u64 / 16) * w * 4;
            let out_signs = if *rot_out > 1 {
                ((n as u64 + 31) / 32) * 4
            } else {
                0
            };
            (
                *code,
                *unit,
                *rot_in as u32,
                *rot_out as u32,
                sign_in.clone(),
                streams,
                out_signs,
            )
        }
        Fitq2Storage::Plain8 {
            rot_in,
            rot_out,
            sign_in,
        } => (
            FqCode::from_code_id(FQ2_CODE_PLAIN8).unwrap(),
            1.0f32,
            *rot_in as u32,
            *rot_out as u32,
            sign_in.clone(),
            n as u64 * k as u64,
            if *rot_out > 1 {
                ((n as u64 + 31) / 32) * 4
            } else {
                0
            },
        ),
        other => {
            return Err(format!(
                "Hy41 전문가 {tensor_name}: packed/plain8 아님({other:?})"
            ))
        }
    };
    let sign_in_name = sign_in;
    let (sign_in_shard, sign_in_len) = match &sign_in_name {
        Some(sname) => {
            let srec = manifest
                .tensors
                .get(sname)
                .ok_or_else(|| format!("Hy41 전문가 sign_in 메타 누락: {sname}"))?;
            (Some(srec.shard), signs_bits_bytes(srec)?)
        }
        None => (None, 0),
    };
    let a8_block_size = resolve_a8_block_size(manifest.a8_block_size, rot_in, k);
    Ok(Hy41HostExpertMeta {
        layer: layer as u16,
        expert: expert as u16,
        shard_idx: rec.shard,
        code_id: code.code_id(),
        unit,
        n,
        k,
        rot_in,
        rot_out,
        a8_block_size,
        streams_range: Hy41PartRange { len: streams_len },
        s_row_range: Hy41PartRange {
            len: n as u64 * 4,
        },
        out_signs_range: Hy41PartRange { len: out_signs_len },
        sign_in_range: Hy41PartRange { len: sign_in_len },
        tensor_name: tensor_name.to_string(),
        sign_in_name,
        sign_in_shard,
    })
}

/// 전문가 1 투영의 0-copy `mmap` 슬라이스 집합.
#[derive(Debug)]
pub struct Hy41ResolvedProj<'a> {
    pub meta: &'a Hy41HostExpertMeta,
    pub streams: &'a [u8],
    pub s_row: &'a [u8],
    pub out_signs: &'a [u8],
    pub sign_in: &'a [u8],
}

/// 전문가 1개의 `down` + `gate_up` 슬라이스.
#[derive(Debug)]
pub struct Hy41ResolvedExpert<'a> {
    pub down: Hy41ResolvedProj<'a>,
    pub gate_up: Hy41ResolvedProj<'a>,
}

fn resolve_proj<'a>(
    pack: &'a Fitq2Pack,
    meta: &'a Hy41HostExpertMeta,
) -> Result<Hy41ResolvedProj<'a>, String> {
    let streams = pack
        .part_bytes(&meta.tensor_name, "streams")
        .map_err(|e| format!("Hy41 전문가 {} 스트림 조회 실패: {e}", meta.tensor_name))?;
    let s_row = pack
        .part_bytes(&meta.tensor_name, "s_row")
        .map_err(|e| format!("Hy41 전문가 {} s_row 조회 실패: {e}", meta.tensor_name))?;
    let out_signs: &[u8] = if meta.rot_out > 1 {
        pack.part_bytes(&meta.tensor_name, "out_signs")
            .map_err(|e| format!("Hy41 전문가 {} out_signs 조회 실패: {e}", meta.tensor_name))?
    } else {
        &[]
    };
    let sign_in: &[u8] = match &meta.sign_in_name {
        Some(sname) => pack
            .part_bytes(sname, "bits")
            .map_err(|e| format!("Hy41 전문가 {sname}.bits 조회 실패: {e}"))?,
        None => &[],
    };
    if streams.len() as u64 != meta.streams_range.len
        || s_row.len() as u64 != meta.s_row_range.len
        || out_signs.len() as u64 != meta.out_signs_range.len
        || sign_in.len() as u64 != meta.sign_in_range.len
    {
        return Err(format!(
            "Hy41 전문가 {} 파트 길이 불일치(manifest 계산 vs mmap): streams {}/{} s_row {}/{} out_signs {}/{} sign_in {}/{}",
            meta.tensor_name,
            streams.len(),
            meta.streams_range.len,
            s_row.len(),
            meta.s_row_range.len,
            out_signs.len(),
            meta.out_signs_range.len,
            sign_in.len(),
            meta.sign_in_range.len
        ));
    }
    Ok(Hy41ResolvedProj {
        meta,
        streams,
        s_row,
        out_signs,
        sign_in,
    })
}

// ---------------------------------------------------------------------------
// 보조 모델 메타 (내장 DFly2.1 / SigLIP2 비전)
// ---------------------------------------------------------------------------

/// 보조(exact) 텐서 1건의 메타 + 제로카피 슬라이스 접근자.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hy41AuxTensor {
    pub name: String,
    pub shard: usize,
    pub kind: String,
    pub shape: Vec<u64>,
    pub nbytes: u64,
}

impl Hy41AuxTensor {
    /// 해당 샤드가 열린 `Fitq2Pack`에서 `exact` 데이터를 0-copy 슬라이스로 반환한다.
    pub fn bytes<'a>(&self, pack: &'a Fitq2Pack) -> Result<&'a [u8], String> {
        if self.kind != "exact" {
            return Err(format!("Hy41 보조 텐서 {}는 exact가 아님({})", self.name, self.kind));
        }
        let data = pack
            .part_bytes(&self.name, "data")
            .map_err(|e| format!("Hy41 보조 텐서 {} 조회 실패: {e}", self.name))?;
        if data.len() as u64 != self.nbytes {
            return Err(format!(
                "Hy41 보조 텐서 {} 크기 불일치: {} != {}",
                self.name,
                data.len(),
                self.nbytes
            ));
        }
        Ok(data)
    }
}

fn aux_tensor_from_meta(name: &str, rec: &Fitq2TensorRecord) -> Result<Hy41AuxTensor, String> {
    let kind = match &rec.storage {
        Fitq2Storage::Exact { .. } => "exact",
        Fitq2Storage::Packed { .. } => "packed",
        Fitq2Storage::Plain8 { .. } => "plain8",
        Fitq2Storage::Int8Row => "int8row",
        Fitq2Storage::PackedRow { .. } => "packedrow",
        Fitq2Storage::Signs { .. } => "signs",
    };
    let nbytes = match &rec.storage {
        Fitq2Storage::Exact { .. } => exact_meta_nbytes(rec)?,
        Fitq2Storage::Packed { code, rot_out, .. } => {
            let [n, k] = rec.shape[..] else { return Err(format!("{name} 선형 차원 오류")); };
            n / 16 * (k / 16) * code.words_per_tile() as u64 * 4 + n * 4
                + if *rot_out > 1 { n.div_ceil(32) * 4 } else { 0 }
        }
        other => return Err(format!("Hy41 보조 메타 {name}: 미지원 형식({other:?})")),
    };
    Ok(Hy41AuxTensor {
        name: name.to_string(),
        shard: rec.shard,
        kind: kind.to_string(),
        shape: rec.shape.clone(),
        nbytes,
    })
}

/// 내장 `DFly2.1` 드래프터(5층 + fusion + logit_correction + confidence_head) 메타.
#[derive(Debug, Clone, PartialEq)]
pub struct Hy41DflyMeta {
    pub layers: Vec<usize>,
    pub layer_tensors: BTreeMap<usize, Vec<Hy41AuxTensor>>,
    pub fusion_tensors: Vec<Hy41AuxTensor>,
    pub correction_tensors: Vec<Hy41AuxTensor>,
    pub confidence_tensors: Vec<Hy41AuxTensor>,
    pub norm_tensors: Vec<Hy41AuxTensor>,
    pub total_bytes: u64,
    pub max_shard: usize,
}

/// 내장 `SigLIP2` 비전 인코더(27층) 메타.
#[derive(Debug, Clone, PartialEq)]
pub struct Hy41VisionMeta {
    pub layers: Vec<usize>,
    pub embedding_tensors: Vec<Hy41AuxTensor>,
    pub layer_tensors: BTreeMap<usize, Vec<Hy41AuxTensor>>,
    pub perceive_tensors: Vec<Hy41AuxTensor>,
    pub total_bytes: u64,
    pub max_shard: usize,
}

fn parse_layer_index(name: &str, prefix: &str) -> Option<usize> {
    let rest = name.strip_prefix(prefix)?;
    let idx = rest.split('.').next()?;
    idx.parse::<usize>().ok()
}

/// manifest에서 `model.dfly_layers.*` 메타를 수집한다(샤드 파일 무접촉).
pub fn collect_dfly_meta(manifest: &Fitq2Manifest) -> Result<Hy41DflyMeta, String> {
    const LAYER_PREFIX: &str = "model.dfly_layers.";
    const FUSION_PREFIX: &str = "model.dfly_layers.mtp_fusion.";
    const CORR_PREFIX: &str = "model.dfly_layers.logit_correction.";
    const CONF_PREFIX: &str = "model.dfly_layers.confidence_head.";
    let mut layer_tensors: BTreeMap<usize, Vec<Hy41AuxTensor>> = BTreeMap::new();
    let mut fusion_tensors = Vec::new();
    let mut correction_tensors = Vec::new();
    let mut confidence_tensors = Vec::new();
    let mut norm_tensors = Vec::new();
    let mut total_bytes = 0u64;
    let mut max_shard = 0usize;

    for (name, rec) in &manifest.tensors {
        let Some(rest) = name.strip_prefix(LAYER_PREFIX) else {
            continue;
        };
        let tensor = aux_tensor_from_meta(name, rec)?;
        total_bytes = total_bytes
            .checked_add(tensor.nbytes)
            .ok_or_else(|| "Hy41 DFly 바이트 오버플로".to_string())?;
        max_shard = max_shard.max(tensor.shard);
        if let Some(l) = parse_layer_index(rest, "") {
            // `dfly_layers.{l}.*` (단, fusion/correction/confidence는 비숫자 접두사)
            layer_tensors.entry(l).or_default().push(tensor);
        } else if rest.starts_with("mtp_fusion.") {
            let _ = FUSION_PREFIX;
            fusion_tensors.push(tensor);
        } else if rest.starts_with("logit_correction.") {
            let _ = CORR_PREFIX;
            correction_tensors.push(tensor);
        } else if rest.starts_with("confidence_head.") {
            let _ = CONF_PREFIX;
            confidence_tensors.push(tensor);
        } else if rest.starts_with("final_norm.") {
            norm_tensors.push(tensor);
        } else {
            return Err(format!("Hy41 DFly 알 수 없는 텐서: {name}"));
        }
    }
    let layers: Vec<usize> = layer_tensors.keys().copied().collect();
    if layers.len() != HY41_DFLY_LAYERS {
        return Err(format!(
            "Hy41 DFly 층 수 불일치: 기대 {HY41_DFLY_LAYERS}, 실제 {}",
            layers.len()
        ));
    }
    Ok(Hy41DflyMeta {
        layers,
        layer_tensors,
        fusion_tensors,
        correction_tensors,
        confidence_tensors,
        norm_tensors,
        total_bytes,
        max_shard,
    })
}

/// manifest에서 `vit.*` 메타를 수집한다(샤드 파일 무접촉).
pub fn collect_vision_meta(manifest: &Fitq2Manifest) -> Result<Hy41VisionMeta, String> {
    let mut layer_tensors: BTreeMap<usize, Vec<Hy41AuxTensor>> = BTreeMap::new();
    let mut embedding_tensors = Vec::new();
    let mut perceive_tensors = Vec::new();
    let mut total_bytes = 0u64;
    let mut max_shard = 0usize;

    for (name, rec) in &manifest.tensors {
        let Some(rest) = name.strip_prefix("vit.") else {
            continue;
        };
        let tensor = aux_tensor_from_meta(name, rec)?;
        total_bytes = total_bytes
            .checked_add(tensor.nbytes)
            .ok_or_else(|| "Hy41 Vision 바이트 오버플로".to_string())?;
        max_shard = max_shard.max(tensor.shard);
        if rest.starts_with("layers.") {
            let l = parse_layer_index(rest, "layers.")
                .ok_or_else(|| format!("Hy41 Vision 층 인덱스 파싱 실패: {name}"))?;
            layer_tensors.entry(l).or_default().push(tensor);
        } else if rest.starts_with("embeddings.") {
            embedding_tensors.push(tensor);
        } else if rest.starts_with("perceive.") {
            perceive_tensors.push(tensor);
        } else {
            return Err(format!("Hy41 Vision 알 수 없는 텐서: {name}"));
        }
    }
    let layers: Vec<usize> = layer_tensors.keys().copied().collect();
    if layers.len() != HY41_VISION_LAYERS {
        return Err(format!(
            "Hy41 Vision 층 수 불일치: 기대 {HY41_VISION_LAYERS}, 실제 {}",
            layers.len()
        ));
    }
    Ok(Hy41VisionMeta {
        layers,
        embedding_tensors,
        layer_tensors,
        perceive_tensors,
        total_bytes,
        max_shard,
    })
}

// ---------------------------------------------------------------------------
// 단위 테스트
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use ds_core::fitq2_pack::compute_weights_sha256;
    use serde_json::{json, Map, Value};
    use std::collections::BTreeMap;

    fn packed_bytes_for_test(code: FqCode, n: u64, k: u64) -> (u64, u64, u64, u64) {
        let w = code.words_per_tile() as u64;
        let streams = (k / 16) * (n / 16) * w * 4;
        let s_row = n * 4;
        let out_signs = ((n + 31) / 32) * 4;
        let sign_in = ((k + 31) / 32) * 4;
        (streams, s_row, out_signs, sign_in)
    }

    #[test]
    fn expert_ranges_match_fitq2_packed_layout() {
        let code = FqCode::from_name("fq2").unwrap();
        let w = code.words_per_tile() as u64;
        // down: [1536,1536] fq2
        let (streams, s_row, out_signs, sign_in) = packed_bytes_for_test(code, 1536, 1536);
        assert_eq!(streams, 96 * 96 * w * 4);
        assert_eq!(s_row, 1536 * 4);
        assert_eq!(out_signs, 48 * 4);
        assert_eq!(sign_in, 48 * 4);
        // gate_up: [3072,1536] fq2
        let (streams_g, s_row_g, out_signs_g, sign_in_g) = packed_bytes_for_test(code, 3072, 1536);
        assert_eq!(streams_g, 96 * 192 * w * 4);
        assert_eq!(s_row_g, 3072 * 4);
        assert_eq!(out_signs_g, 96 * 4);
        assert_eq!(sign_in_g, 48 * 4);
    }

    #[test]
    fn host_expert_index_parses_manifest_only_and_resolves_shard_error() {
        // 최소 합성 매니페스트: L1 2전문가(down/gate_up fq2 + signs).
        let mut tensors = Map::new();
        let mut sign_names = vec!["L1.in.mlp.experts.gate_up".to_string()];
        tensors.insert(
            "L1.in.mlp.experts.gate_up".to_string(),
            json!({
                "kind": "signs", "layer": 1, "role": "signs",
                "shape": [128], "shard": 0, "block": 16, "n": 128,
                "parts": {"bits": "L1.in.mlp.experts.gate_up"}
            }),
        );
        for e in 0..2 {
            let down_name = format!("model.layers.1.mlp.experts.{e}.down");
            let gate_name = format!("model.layers.1.mlp.experts.{e}.gate_up");
            let down_sign = format!("L1.in.mlp.experts.{e}.down");
            sign_names.push(down_sign.clone());
            tensors.insert(
                down_sign.clone(),
                json!({
                    "kind": "signs", "layer": 1, "role": "signs",
                    "shape": [128], "shard": 0, "block": 16, "n": 128,
                    "parts": {"bits": down_sign}
                }),
            );
            tensors.insert(
                down_name.clone(),
                json!({
                    "kind": "packed", "layer": 1, "role": "experts",
                    "shape": [16, 128], "shard": 0, "code": "fq2",
                    "effort": "1x", "rot_in": 128, "rot_out": 16,
                    "sign_in": down_sign, "tile_order": "input_major",
                    "unit": 0.0625,
                    "parts": {"streams": "s", "s_row": "sr", "out_signs": "os"}
                }),
            );
            tensors.insert(
                gate_name.clone(),
                json!({
                    "kind": "packed", "layer": 1, "role": "experts",
                    "shape": [16, 128], "shard": 0, "code": "fq2",
                    "effort": "1x", "rot_in": 128, "rot_out": 16,
                    "sign_in": "L1.in.mlp.experts.gate_up", "tile_order": "input_major",
                    "unit": 0.125,
                    "parts": {"streams": "s", "s_row": "sr", "out_signs": "os"}
                }),
            );
        }
        let mut tensor_sha = BTreeMap::new();
        for name in tensors.keys() {
            tensor_sha.insert(name.clone(), "0".repeat(64));
        }
        let weights_sha = compute_weights_sha256(&tensors, &tensor_sha).unwrap();
        let manifest_json = json!({
            "format": "FITQ",
            "meta": {
                "snapshot": "2.0",
                "names": {
                    "embedding": "model.embed_tokens.weight",
                    "experts": "mlp.experts",
                    "head": "lm_head.weight",
                    "layers": "model.layers."
                },
                "partial": null,
                "a8_block_size": 128,
                "required_features": [],
                "shards": [{
                    "file": "model-00001-of-00002.safetensors",
                    "bytes": 256,
                    "data_offset": 256,
                    "sha256": "0".repeat(64)
                }],
                "tensor_sha256": Value::Object(
                    tensor_sha.into_iter().map(|(k, v)| (k, Value::String(v))).collect()
                ),
                "weights_sha256": weights_sha,
                "signature": "0".repeat(64)
            },
            "tensors": Value::Object(tensors),
            "tile_order": "input_major",
            "version": 2
        });
        let manifest = Fitq2Manifest::parse(&manifest_json).unwrap();
        let index = Hy41HostExpertIndex::from_manifest_layers(&manifest, &[1], 2).unwrap();
        assert_eq!(index.expert_count(), 2);
        let table = index.layer(1).unwrap();
        assert_eq!(table.gate_up_sign_in.name, "L1.in.mlp.experts.gate_up");
        assert_eq!(table.gate_up_sign_in.range.len, 16);
        let d0 = &table.down[0];
        assert_eq!(d0.shard_idx, 0);
        assert_eq!(d0.code_id, FqCode::from_name("fq2").unwrap().code_id());
        assert_eq!(d0.unit, 0.0625);
        assert_eq!(d0.tensor_name, "model.layers.1.mlp.experts.0.down");
        assert_eq!((d0.n, d0.k), (16, 128));
        // fq2 streams = (128/16)*(16/16)*words_per_tile*4
        assert_eq!(
            d0.streams_range.len,
            8 * FqCode::from_name("fq2").unwrap().words_per_tile() as u64 * 4
        );
        assert_eq!(d0.s_row_range.len, 16 * 4);
        assert_eq!(d0.out_signs_range.len, 4);
        assert_eq!(d0.sign_in_range.len, 16);
        assert_eq!(d0.sign_in_name.as_deref(), Some("L1.in.mlp.experts.0.down"));
        assert_eq!(
            table.gate_up[1].sign_in_name.as_deref(),
            Some("L1.in.mlp.experts.gate_up")
        );
        // 3번째 전문가는 manifest에 없으므로 명시적 에러.
        assert!(Hy41HostExpertIndex::from_manifest_layers(&manifest, &[1], 3).is_err());
        assert!(index.layer(2).is_none());
        let _ = sign_names;
    }

    #[test]
    fn aux_meta_collect_rejects_missing_aux() {
        // 빈 매니페스트(보조 텐서 없음)에서는 층 수 불일치로 명시적 에러.
        let mut tensors = Map::new();
        tensors.insert(
            "dummy".to_string(),
            json!({"kind": "signs", "layer": -1, "role": "signs", "shape": [16], "shard": 0, "block": 16, "n": 16, "parts": {"bits": "dummy"}}),
        );
        let mut tensor_sha = BTreeMap::new();
        tensor_sha.insert("dummy".to_string(), "0".repeat(64));
        let weights_sha = compute_weights_sha256(&tensors, &tensor_sha).unwrap();
        let manifest_json = json!({
            "format": "FITQ",
            "meta": {
                "snapshot": "2.0",
                "names": {
                    "embedding": "model.embed_tokens.weight",
                    "experts": "mlp.experts",
                    "head": "lm_head.weight",
                    "layers": "model.layers."
                },
                "partial": null,
                "required_features": [],
                "shards": [{
                    "file": "model-00001-of-00001.safetensors",
                    "bytes": 256,
                    "data_offset": 256,
                    "sha256": "0".repeat(64)
                }],
                "tensor_sha256": Value::Object(
                    tensor_sha.into_iter().map(|(k, v)| (k, Value::String(v))).collect()
                ),
                "weights_sha256": weights_sha,
                "signature": "0".repeat(64)
            },
            "tensors": Value::Object(tensors),
            "tile_order": "input_major",
            "version": 2
        });
        let manifest = Fitq2Manifest::parse(&manifest_json).unwrap();
        assert!(collect_dfly_meta(&manifest).is_err());
        assert!(collect_vision_meta(&manifest).is_err());
        // 전문가 인덱스는 41층×512 전문가가 없으므로 명시적 에러.
        assert!(Hy41HostExpertIndex::from_manifest(&manifest).is_err());
    }

    #[test]
    fn core_predicate_excludes_embed_and_non_core_shards() {
        let mk = |shard: usize| Fitq2TensorRecord {
            kind: "exact".into(),
            layer: -1,
            role: "x".into(),
            shape: vec![16],
            shard,
            parts: BTreeMap::from([("data".to_string(), "x".to_string())]),
            storage: Fitq2Storage::Exact { dtype: "BF16".into() },
        };
        assert!(is_hy41_core_vram_tensor("model.layers.0.input_layernorm.weight", &mk(0)));
        assert!(is_hy41_core_vram_tensor("L0.in.self_attn.q_a_proj", &mk(0)));
        assert!(is_hy41_core_vram_tensor("lm_head.weight", &mk(1)));
        assert!(is_hy41_core_vram_tensor("model.hc_head.hc_head_fn", &mk(1)));
        assert!(!is_hy41_core_vram_tensor("model.embed_tokens.weight", &mk(1)));
        assert!(!is_hy41_core_vram_tensor("vit.layers.0.input_layernorm.weight", &mk(1)));
        assert!(!is_hy41_core_vram_tensor("model.dfly_layers.0.input_layernorm.weight", &mk(0)));
        assert!(!is_hy41_core_vram_tensor("model.layers.1.mlp.experts.0.down", &mk(2)));
        assert!(!is_hy41_core_vram_tensor("model.layers.3.self_attn.kv_b_proj.weight", &mk(0)));
        assert!(is_hy41_core_vram_tensor("model.layers.3.self_attn.kv_a_proj_with_mqa.weight", &mk(0)));
        assert!(!is_hy41_core_vram_tensor("L1.in.mlp.experts.gate_up", &mk(2)));
        assert!(!is_hy41_core_vram_tensor(
            "model.layers.1.engram_layer.multi_head_embedding.embedding.weight",
            &mk(23)
        ));
    }

    /// 실모델(shard 00~01) 통합 스모크: 42층 코어 VRAM 적재 + 메타 검증 + VRAM 해제.
    ///
    /// 서버 GPU0에서 `flock /tmp/gpu3090.lock CUDA_VISIBLE_DEVICES=0 cargo test ... -- --ignored --nocapture`.
    #[test]
    #[ignore = "실모델(shard 00~01) + RTX 3090 GPU0 필요"]
    fn smoke_real_hy41_core_shards_00_01() {
        let dir = std::env::var("HY41_MODEL_DIR")
            .unwrap_or_else(|_| "/projects/models/fitq2/Hy4.1-flash-FITQ2-4bpw".to_string());
        let dir = Path::new(&dir);
        assert!(
            dir.join("fitq_manifest.json").is_file(),
            "manifest 없음: {}",
            dir.display()
        );

        // 1) 호스트 메타만으로 인덱스 구축(샤드 02..22 없이).
        let meta_pack = Fitq2Pack::open_matching(dir, |m| hy41_shards(m, false))
            .expect("Hy41 코어 샤드 open_selected");
        assert_eq!(meta_pack.opened_shards(), vec![0, 1]);
        let expert_index = Hy41HostExpertIndex::from_manifest(meta_pack.manifest())
            .expect("Hy41HostExpertIndex::from_manifest");
        assert_eq!(expert_index.layers().len(), 41);
        assert_eq!(expert_index.expert_count(), 41 * 512);
        let l1 = expert_index.layer(1).expect("L1 expert table");
        assert_eq!(l1.num_experts, 512);
        assert_eq!(l1.gate_up_sign_in.shard, 2);
        assert_eq!(
            l1.gate_up_sign_in.range.len,
            ((1536u64 + 31) / 32) * 4
        );
        let d0 = &l1.down[0];
        assert_eq!(d0.shard_idx, 2);
        // 샤드 2는 열지 않았으므로 슬라이스 해석은 명시적 에러.
        let err = l1.resolve(&meta_pack, 0).unwrap_err();
        assert!(err.contains("샤드 미로드"), "예상치 못한 에러: {err}");

        // 2) DFly2.1 / Vision 메타(모두 shard 0~1에 존재).
        let dfly = collect_dfly_meta(meta_pack.manifest()).expect("DFly meta");
        assert_eq!(dfly.layers.len(), HY41_DFLY_LAYERS);
        assert_eq!(dfly.layers, vec![0, 1, 2, 3, 4]);
        assert!(dfly.max_shard <= 1, "DFly가 shard 0~1 밖에 있음");
        assert_eq!(dfly.fusion_tensors.len(), 6);
        assert_eq!(dfly.correction_tensors.len(), 7);
        assert_eq!(dfly.confidence_tensors.len(), 2);
        assert_eq!(dfly.norm_tensors.len(), 1);
        let vision = collect_vision_meta(meta_pack.manifest()).expect("Vision meta");
        assert_eq!(vision.layers.len(), HY41_VISION_LAYERS);
        assert!(vision.max_shard <= 1, "Vision이 shard 0~1 밖에 있음");
        assert_eq!(vision.embedding_tensors.len(), 3);
        assert_eq!(vision.perceive_tensors.len(), 6);
        // 샤드 00~01로 실제 보조 텐서 0-copy 슬라이스 조회 가능.
        for t in dfly
            .layer_tensors
            .get(&0)
            .unwrap()
            .iter()
            .chain(vision.embedding_tensors.iter())
        {
            let bytes = t.bytes(&meta_pack).expect("aux bytes");
            assert_eq!(bytes.len() as u64, t.nbytes);
        }
        let dfly_bytes = dfly.total_bytes;
        let vision_bytes = vision.total_bytes;
        let _ = meta_pack;

        // 3) GPU0 VRAM 코어 적재.
        let driver = CudaDriver::load().expect("CUDA 드라이버 열기");
        driver.init().expect("CUDA 초기화");
        let ctx = driver.primary_ctx_retain(0).expect("GPU0 컨텍스트");
        driver.ctx_set_current(ctx).expect("컨텍스트 바인딩");

        {
            let w = Hy41CoreWeights::load_core_only(dir, &driver, ctx)
                .expect("Hy41CoreWeights::load_core_only");
            assert_eq!(w.layers.len(), HY41_NUM_LAYERS);
            assert_eq!(w.layers.iter().filter(|l| l.is_dsa).count(), 12);
            assert_eq!(w.layers.iter().filter(|l| l.is_dense_mlp).count(), 1);
            assert_eq!(w.layers.iter().filter(|l| l.has_engram).count(), 4);
            assert_eq!(
                w.layers.iter().filter(|l| l.attn.indexer.is_some()).count(),
                12
            );
            assert_eq!(
                w.layers.iter().filter(|l| l.engram.is_some()).count(),
                4
            );
            for l in &w.layers {
                if l.is_dense_mlp {
                    assert!(matches!(l.mlp, Hy41LayerMlp::Dense(_)));
                } else {
                    assert!(matches!(l.mlp, Hy41LayerMlp::Moe(_)));
                }
                assert_eq!(l.attn.q_a_proj.n_k(), (1024, 3072));
                assert!(matches!(
                    l.attn.q_a_proj,
                    Hy41Linear::Exact {
                        dtype: Hy41ExactDtype::Bf16,
                        ..
                    }
                ));
                let qb = l.attn.q_b_proj.binding().expect("q_b_proj binding");
                assert_eq!(qb.rot_in, 128);
                assert_eq!(qb.rot_out, 128);
                assert_ne!(qb.sign_in, 0);
                assert_eq!(l.hc_attn.hc_fn.shape, vec![8, 12288]);
                assert_eq!(l.hc_mlp.hc_scale.dtype, Hy41ExactDtype::F32);
                if l.is_dsa {
                    assert_eq!(l.attn.learnable_sink_param.shape, vec![32]);
                    let idx = l.attn.indexer.as_ref().unwrap();
                    assert_eq!(idx.query_projection.shape, vec![2048, 1024]);
                    assert_eq!(idx.intra_group_ape.shape, vec![4, 128]);
                    assert_eq!(idx.key_norm.shape, vec![128]);
                    // kv_b [14336,512] = 32H × 448
                    match &l.attn.kv_b_proj {
                        Hy41Linear::Packed { binding, .. } | Hy41Linear::Plain8 { binding, .. } => {
                            assert_eq!((binding.n, binding.k), (14336, 512))
                        }
                        _ => panic!("kv_b_proj가 exact"),
                    }
                } else {
                    assert_eq!(l.attn.learnable_sink_param.shape, vec![64]);
                    assert!(l.attn.indexer.is_none());
                    // kv_b [28672,512] = 64H × 448
                    match &l.attn.kv_b_proj {
                        Hy41Linear::Packed { binding, .. } | Hy41Linear::Plain8 { binding, .. } => {
                            assert_eq!((binding.n, binding.k), (28672, 512))
                        }
                        _ => panic!("kv_b_proj가 exact"),
                    }
                }
                if let Some(eng) = &l.engram {
                    assert_eq!(eng.key_projs.len(), 4);
                    assert_eq!(eng.lookup_per_head_norms.len(), 16);
                    assert_eq!(eng.value_proj_bias.shape, vec![3072]);
                    assert_eq!(eng.lookup_table.shape, vec![120818]);
                    assert_eq!(eng.lookup_table.dtype, Hy41ExactDtype::I32);
                    assert_eq!(eng.multi_head_embedding.shape.len(), 2);
                    assert_eq!(eng.multi_head_embedding.shape[1], 96);
                    assert!(
                        eng.multi_head_embedding.shard >= 23,
                        "Engram 거대 lookup은 shard 23~26이어야 함"
                    );
                }
            }
            assert_eq!(w.lm_head.n_k(), (120832, 3072));
            assert_eq!(w.lm_head.code_id(), Some(FQ2_CODE_PLAIN8));
            assert!(matches!(
                w.lm_head.binding().unwrap().rot_out,
                1
            ));
            assert_eq!(w.final_norm.shape, vec![3072]);
            assert_eq!(w.hc_head.hc_head_fn.shape, vec![4, 12288]);

            // embed_tokens 호스트 제로카피 행 역양자화 1행 검증.
            let tbl = w.embed_tokens_table().expect("embed table");
            assert_eq!(tbl.rows, 120_832);
            assert_eq!(tbl.cols, 3072);
            let mut row = vec![0.0f32; 3072];
            w.host_tables()
                .read_row_f32("model.embed_tokens.weight", 5, &mut row)
                .expect("embed row read");
            assert!(row.iter().all(|v| v.is_finite()));

            println!(
                "HY41_CORE_SMOKE: layers={} vram_bytes={} slabs={} host_tables_bytes={} dfly_bytes={} vision_bytes={} experts={}",
                w.layers.len(),
                w.total_vram_bytes(),
                w.slab_count(),
                w.host_tables().total_bytes(),
                dfly_bytes,
                vision_bytes,
                expert_index.expert_count()
            );
            for s in w.slab_summaries() {
                println!(
                    "  slab group={} base=0x{:x} bytes={} parts={}",
                    s.group, s.base_ptr, s.bytes, s.part_count
                );
            }
            // w drop → VRAM 해제(아래에서 GPU0 1 MiB 확인).
        }
        drop(driver);
        println!("HY41_CORE_SMOKE: dropped weights (VRAM released)");
    }
}
