//! Mistral-5-Nano 95B-A7B MoE (MXFP4/MXFP8) 모델 플러그인.
//!
//! 1폴더 5파일 계약: `meta.toml`, `loader.rs`, `plan.rs`, `mod.rs`, `tests.rs`.
//! 40블록 = 32 GDP + 8 SDSA, 28 MoE(512 routed + 1 shared) + 12 dense MLP,
//! MTP spec4(M=4), 1M 컨텍스트(`--kv-resident 32768`), `FarAccessPolicy::NanoZeroCopy`.

pub mod loader;
pub mod plan;
#[cfg(test)]
mod tests;

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use ds_core::{
    CacheRestoreMode, CommittedWindow, EngineError, MemoryBudget, PackHeader, Result,
};

use crate::contract::{ModelArch, RuntimeConfig, Sampler};

use loader::{
    build_tensor_table, cpu_offload_policy, far_access_policy, CpuOffloadPolicy, FarAccessPolicy,
    TensorBinding,
};
use plan::{plan_nano, NanoPlan};

pub const META_TOML: &str = include_str!("meta.toml");

/// 블록 종류(어텐션/상태 스캔 방식).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// GDP(Gated Delta Path) 32층.
    Gdp,
    /// SDSA(Sparse Delta Sparse Attention) 8층 — Far KV Zero-Copy.
    Sdsa,
}

/// FFN 종류.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnKind {
    /// Dense MLP 12층(32 GDP 중 4층 + 8 SDSA).
    Dense,
    /// MoE 28층(512 routed + 1 shared expert).
    Moe,
}

/// `meta.toml` 파싱 결과.
#[derive(Debug, Clone, PartialEq)]
pub struct NanoMeta {
    pub arch: String,
    pub model_id: String,
    pub chat_template: String,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub expert_intermediate_size: u32,
    pub num_layers: u32,
    pub num_gdp_layers: u32,
    pub num_sdsa_layers: u32,
    pub sdsa_layer_stride: u32,
    pub sdsa_layer_offset: u32,
    pub num_moe_layers: u32,
    pub num_dense_mlp_layers: u32,
    pub num_experts: u32,
    pub num_shared_experts: u32,
    pub num_experts_per_tok: u32,
    pub num_attention_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub vocab_size: u32,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub tied_embeddings: bool,
    pub max_context: u32,
    pub kv_resident_default: u32,
    pub weight_dtype: String,
    pub dense_weight_dtype: String,
    pub expert_weight_dtype: String,
    pub weight_group_size: u32,
    pub kv_dtype: String,
    pub kv_meta_bytes: u32,
    pub indexer_key_dtype: String,
    pub indexer_key_dim: u32,
    pub indexer_key_cell_bytes: u32,
    pub sdsa_topk: u32,
    pub far_access_policy: String,
    pub offload_policy: String,
    pub offload_max_threads: u32,
    pub offload_fused_relu2_q8_1: bool,
    pub rope_theta: f64,
    pub draft_kind: String,
    pub spec_draft_tokens: u32,
    pub spec_verify_rows: u32,
    pub mtp_layers: u32,
    pub mtp_intermediate_size: u32,
    pub lego_chunk_tokens: u32,
    pub lego_chunk_bytes: u64,
    pub lego_cache_chunks: u32,
}

const REQUIRED_KEYS: &[&str] = &[
    "arch",
    "model_id",
    "chat_template",
    "hidden_size",
    "intermediate_size",
    "expert_intermediate_size",
    "num_layers",
    "num_gdp_layers",
    "num_sdsa_layers",
    "sdsa_layer_stride",
    "sdsa_layer_offset",
    "num_moe_layers",
    "num_dense_mlp_layers",
    "num_experts",
    "num_shared_experts",
    "num_experts_per_tok",
    "num_attention_heads",
    "num_kv_heads",
    "head_dim",
    "vocab_size",
    "bos_token_id",
    "eos_token_id",
    "tied_embeddings",
    "max_context",
    "kv_resident_default",
    "weight_dtype",
    "dense_weight_dtype",
    "expert_weight_dtype",
    "weight_group_size",
    "kv_dtype",
    "kv_meta_bytes",
    "indexer_key_dtype",
    "indexer_key_dim",
    "indexer_key_cell_bytes",
    "sdsa_topk",
    "far_access_policy",
    "offload_policy",
    "offload_max_threads",
    "offload_fused_relu2_q8_1",
    "rope_theta",
    "draft_kind",
    "spec_draft_tokens",
    "spec_verify_rows",
    "mtp_layers",
    "mtp_intermediate_size",
    "lego_chunk_tokens",
    "lego_chunk_bytes",
    "lego_cache_chunks",
];

fn parse_string(raw: &str, key: &str) -> Result<String> {
    let s = raw
        .strip_prefix('"')
        .and_then(|v| v.strip_suffix('"'))
        .ok_or_else(|| EngineError::InvalidConfig(format!("meta.{key}: 문자열 형식 오류")))?;
    if s.is_empty() {
        return Err(EngineError::InvalidConfig(format!("meta.{key}: 빈 값")));
    }
    Ok(s.to_string())
}

fn parse_u32(raw: &str, key: &str) -> Result<u32> {
    raw.parse::<u32>()
        .map_err(|_| EngineError::InvalidConfig(format!("meta.{key}: u32 파싱 실패({raw})")))
}

fn parse_u64(raw: &str, key: &str) -> Result<u64> {
    raw.parse::<u64>()
        .map_err(|_| EngineError::InvalidConfig(format!("meta.{key}: u64 파싱 실패({raw})")))
}

fn parse_bool(raw: &str, key: &str) -> Result<bool> {
    match raw {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err(EngineError::InvalidConfig(format!(
            "meta.{key}: bool 파싱 실패({raw})"
        ))),
    }
}

fn parse_f64(raw: &str, key: &str) -> Result<f64> {
    raw.parse::<f64>()
        .map_err(|_| EngineError::InvalidConfig(format!("meta.{key}: f64 파싱 실패({raw})")))
}

fn parse_kv_lines(src: &str) -> Result<HashMap<String, String>> {
    let mut map = HashMap::new();
    for (lineno, raw_line) in src.lines().enumerate() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let (k, v) = line.split_once('=').ok_or_else(|| {
            EngineError::InvalidConfig(format!("meta {}행: '=' 누락", lineno + 1))
        })?;
        let key = k.trim();
        let val = v.trim();
        if key.is_empty() || val.is_empty() {
            return Err(EngineError::InvalidConfig(format!(
                "meta {}행: 빈 키/값",
                lineno + 1
            )));
        }
        if map.insert(key.to_string(), val.to_string()).is_some() {
            return Err(EngineError::InvalidConfig(format!("meta.{key}: 중복 키")));
        }
    }
    Ok(map)
}

impl NanoMeta {
    /// 컴파일 타임 내장 `meta.toml`을 파싱·검증한다.
    pub fn from_static() -> Result<Self> {
        Self::parse(META_TOML)
    }

    /// `meta.toml` 문자열을 파싱하고 계약 불변식을 검증한다.
    pub fn parse(src: &str) -> Result<Self> {
        let map = parse_kv_lines(src)?;
        let mut seen: HashSet<&str> = HashSet::with_capacity(map.len());
        for (k, _) in &map {
            if !REQUIRED_KEYS.contains(&k.as_str()) {
                return Err(EngineError::InvalidConfig(format!(
                    "meta: 알 수 없는 키 {k}"
                )));
            }
            seen.insert(k.as_str());
        }
        for key in REQUIRED_KEYS {
            if !seen.contains(key) {
                return Err(EngineError::InvalidConfig(format!(
                    "meta: 필수 키 누락 {key}"
                )));
            }
        }
        let get = |k: &str| -> &str { map.get(k).map(String::as_str).unwrap_or("") };

        let meta = NanoMeta {
            arch: parse_string(get("arch"), "arch")?,
            model_id: parse_string(get("model_id"), "model_id")?,
            chat_template: parse_string(get("chat_template"), "chat_template")?,
            hidden_size: parse_u32(get("hidden_size"), "hidden_size")?,
            intermediate_size: parse_u32(get("intermediate_size"), "intermediate_size")?,
            expert_intermediate_size: parse_u32(
                get("expert_intermediate_size"),
                "expert_intermediate_size",
            )?,
            num_layers: parse_u32(get("num_layers"), "num_layers")?,
            num_gdp_layers: parse_u32(get("num_gdp_layers"), "num_gdp_layers")?,
            num_sdsa_layers: parse_u32(get("num_sdsa_layers"), "num_sdsa_layers")?,
            sdsa_layer_stride: parse_u32(get("sdsa_layer_stride"), "sdsa_layer_stride")?,
            sdsa_layer_offset: parse_u32(get("sdsa_layer_offset"), "sdsa_layer_offset")?,
            num_moe_layers: parse_u32(get("num_moe_layers"), "num_moe_layers")?,
            num_dense_mlp_layers: parse_u32(
                get("num_dense_mlp_layers"),
                "num_dense_mlp_layers",
            )?,
            num_experts: parse_u32(get("num_experts"), "num_experts")?,
            num_shared_experts: parse_u32(get("num_shared_experts"), "num_shared_experts")?,
            num_experts_per_tok: parse_u32(
                get("num_experts_per_tok"),
                "num_experts_per_tok",
            )?,
            num_attention_heads: parse_u32(
                get("num_attention_heads"),
                "num_attention_heads",
            )?,
            num_kv_heads: parse_u32(get("num_kv_heads"), "num_kv_heads")?,
            head_dim: parse_u32(get("head_dim"), "head_dim")?,
            vocab_size: parse_u32(get("vocab_size"), "vocab_size")?,
            bos_token_id: parse_u32(get("bos_token_id"), "bos_token_id")?,
            eos_token_id: parse_u32(get("eos_token_id"), "eos_token_id")?,
            tied_embeddings: parse_bool(get("tied_embeddings"), "tied_embeddings")?,
            max_context: parse_u32(get("max_context"), "max_context")?,
            kv_resident_default: parse_u32(get("kv_resident_default"), "kv_resident_default")?,
            weight_dtype: parse_string(get("weight_dtype"), "weight_dtype")?,
            dense_weight_dtype: parse_string(get("dense_weight_dtype"), "dense_weight_dtype")?,
            expert_weight_dtype: parse_string(
                get("expert_weight_dtype"),
                "expert_weight_dtype",
            )?,
            weight_group_size: parse_u32(get("weight_group_size"), "weight_group_size")?,
            kv_dtype: parse_string(get("kv_dtype"), "kv_dtype")?,
            kv_meta_bytes: parse_u32(get("kv_meta_bytes"), "kv_meta_bytes")?,
            indexer_key_dtype: parse_string(get("indexer_key_dtype"), "indexer_key_dtype")?,
            indexer_key_dim: parse_u32(get("indexer_key_dim"), "indexer_key_dim")?,
            indexer_key_cell_bytes: parse_u32(
                get("indexer_key_cell_bytes"),
                "indexer_key_cell_bytes",
            )?,
            sdsa_topk: parse_u32(get("sdsa_topk"), "sdsa_topk")?,
            far_access_policy: parse_string(get("far_access_policy"), "far_access_policy")?,
            offload_policy: parse_string(get("offload_policy"), "offload_policy")?,
            offload_max_threads: parse_u32(
                get("offload_max_threads"),
                "offload_max_threads",
            )?,
            offload_fused_relu2_q8_1: parse_bool(
                get("offload_fused_relu2_q8_1"),
                "offload_fused_relu2_q8_1",
            )?,
            rope_theta: parse_f64(get("rope_theta"), "rope_theta")?,
            draft_kind: parse_string(get("draft_kind"), "draft_kind")?,
            spec_draft_tokens: parse_u32(get("spec_draft_tokens"), "spec_draft_tokens")?,
            spec_verify_rows: parse_u32(get("spec_verify_rows"), "spec_verify_rows")?,
            mtp_layers: parse_u32(get("mtp_layers"), "mtp_layers")?,
            mtp_intermediate_size: parse_u32(
                get("mtp_intermediate_size"),
                "mtp_intermediate_size",
            )?,
            lego_chunk_tokens: parse_u32(get("lego_chunk_tokens"), "lego_chunk_tokens")?,
            lego_chunk_bytes: parse_u64(get("lego_chunk_bytes"), "lego_chunk_bytes")?,
            lego_cache_chunks: parse_u32(get("lego_cache_chunks"), "lego_cache_chunks")?,
        };
        meta.validate()?;
        Ok(meta)
    }

    /// Mistral-5-Nano 95B-A7B 계약 불변식 검증.
    pub fn validate(&self) -> Result<()> {
        let err = |m: String| Err(EngineError::InvalidConfig(m));
        if self.arch != "Mistral5Nano" {
            return err(format!("arch는 Mistral5Nano여야 함(현재 {})", self.arch));
        }
        if self.num_layers == 0 || self.num_layers != self.num_gdp_layers + self.num_sdsa_layers {
            return err("num_layers != num_gdp_layers + num_sdsa_layers".into());
        }
        if self.num_layers != self.num_moe_layers + self.num_dense_mlp_layers {
            return err("num_layers != num_moe_layers + num_dense_mlp_layers".into());
        }
        if self.sdsa_layer_stride == 0 {
            return err("sdsa_layer_stride는 1 이상".into());
        }
        let mut gdp = 0u32;
        let mut sdsa = 0u32;
        let mut dense = 0u32;
        let mut moe = 0u32;
        for i in 0..self.num_layers as usize {
            match self.layer_kind(i) {
                LayerKind::Gdp => gdp += 1,
                LayerKind::Sdsa => sdsa += 1,
            }
            match self.ffn_kind(i) {
                FfnKind::Dense => dense += 1,
                FfnKind::Moe => moe += 1,
            }
        }
        if gdp != self.num_gdp_layers || sdsa != self.num_sdsa_layers {
            return err(format!(
                "GDP/SDSA 패턴 불일치: 계산(GDP {gdp}, SDSA {sdsa}) != 선언({}, {})",
                self.num_gdp_layers, self.num_sdsa_layers
            ));
        }
        if dense != self.num_dense_mlp_layers || moe != self.num_moe_layers {
            return err(format!(
                "Dense/MoE 패턴 불일치: 계산(Dense {dense}, MoE {moe}) != 선언({}, {})",
                self.num_dense_mlp_layers, self.num_moe_layers
            ));
        }
        if self.hidden_size == 0
            || self.intermediate_size == 0
            || self.expert_intermediate_size == 0
        {
            return err("hidden/intermediate 차원은 1 이상".into());
        }
        if self.num_attention_heads * self.head_dim != self.hidden_size {
            return err("num_attention_heads * head_dim != hidden_size".into());
        }
        if self.num_kv_heads == 0 || self.num_kv_heads > self.num_attention_heads {
            return err("num_kv_heads 범위 오류".into());
        }
        if self.num_experts == 0 || self.num_shared_experts != 1 {
            return err("Nano는 512 routed + 1 shared expert 구성이어야 함".into());
        }
        if self.num_experts_per_tok == 0 || self.num_experts_per_tok > self.num_experts {
            return err("num_experts_per_tok 범위 오류".into());
        }
        if self.num_experts != 512 || self.num_shared_experts != 1 {
            return err("Nano expert 계약은 512 routed + 1 shared".into());
        }
        if self.weight_dtype != "mxfp4"
            || self.expert_weight_dtype != "mxfp4"
            || self.dense_weight_dtype != "mxfp8"
        {
            return err("Nano는 MXFP4 전문가 + MXFP8 dense 가중치여야 함".into());
        }
        if self.weight_group_size == 0 {
            return err("weight_group_size는 1 이상".into());
        }
        if self.kv_dtype != "int8" || self.kv_meta_bytes == 0 {
            return err("Nano KV는 INT8 + 메타바이트 계약".into());
        }
        if self.indexer_key_dtype != "e4m3" || self.indexer_key_dim != 128 {
            return err("Nano 인덱서 키는 E4M3 128차원 계약".into());
        }
        if self.indexer_key_cell_bytes != 162 {
            return err("Nano 인덱서 키 셀은 162B(1M에서 1,296 MiB) 계약".into());
        }
        if self.sdsa_topk == 0 || self.sdsa_topk > self.max_context.max(1) {
            return err("sdsa_topk 범위 오류".into());
        }
        if !matches!(
            self.far_access_policy.as_str(),
            "NanoZeroCopy" | "nano_zero_copy"
        ) {
            return err(format!(
                "far_access_policy NanoZeroCopy 아님: {}",
                self.far_access_policy
            ));
        }
        if self.offload_policy != "cpu_pageable_avx2_fma" {
            return err(format!(
                "offload_policy cpu_pageable_avx2_fma 아님: {}",
                self.offload_policy
            ));
        }
        if self.offload_max_threads == 0 || self.offload_max_threads > 64 {
            return err("offload_max_threads 범위 오류".into());
        }
        if self.max_context == 0 || self.kv_resident_default == 0 {
            return err("max_context/kv_resident_default는 1 이상".into());
        }
        if self.kv_resident_default > self.max_context {
            return err("kv_resident_default > max_context".into());
        }
        if self.draft_kind != "mtp"
            || self.spec_draft_tokens != 3
            || self.spec_verify_rows != 4
        {
            return err("Nano는 MTP spec4(draft=3 / verify_rows=4) 계약".into());
        }
        if self.mtp_layers == 0 || self.mtp_intermediate_size == 0 {
            return err("MTP 레이어/차원은 1 이상".into());
        }
        if self.lego_chunk_tokens == 0
            || self.lego_chunk_bytes == 0
            || self.lego_cache_chunks == 0
        {
            return err("레고 KV 캐시 설정 오류".into());
        }
        Ok(())
    }

    /// 0-based 레이어 인덱스의 종류(GDP / SDSA).
    pub fn layer_kind(&self, idx: usize) -> LayerKind {
        let offset = self.sdsa_layer_offset as usize;
        let stride = self.sdsa_layer_stride as usize;
        if idx >= offset && stride > 0 && (idx - offset) % stride == 0 {
            LayerKind::Sdsa
        } else {
            LayerKind::Gdp
        }
    }

    /// 0-based 레이어 인덱스의 FFN 종류(Dense MLP / MoE).
    /// SDSA 8층과 최초 4개 GDP층은 Dense MLP, 나머지 28개 GDP층은 MoE.
    pub fn ffn_kind(&self, idx: usize) -> FfnKind {
        match self.layer_kind(idx) {
            LayerKind::Sdsa => FfnKind::Dense,
            LayerKind::Gdp => {
                let gdp_dense = self
                    .num_dense_mlp_layers
                    .saturating_sub(self.num_sdsa_layers) as usize;
                let gdp_ord = (0..idx)
                    .filter(|&i| self.layer_kind(i) == LayerKind::Gdp)
                    .count();
                if gdp_ord < gdp_dense {
                    FfnKind::Dense
                } else {
                    FfnKind::Moe
                }
            }
        }
    }

    /// 레이어별 INT8 KV 셀 바이트(K+V + 메타).
    pub fn kv_cell_bytes(&self) -> u64 {
        let kv_dim = u64::from(self.num_kv_heads) * u64::from(self.head_dim);
        kv_dim * 2 + u64::from(self.kv_meta_bytes)
    }
}

/// 상주 가중치 핸들(텐서 매핑 테이블 + Far/오프로드 정책).
#[derive(Debug, Clone)]
pub struct NanoWeights {
    pub tensors: Vec<TensorBinding>,
    pub far_access_policy: FarAccessPolicy,
    pub offload_policy: CpuOffloadPolicy,
}

/// 로드 시 1회 확정되는 실행 계획.
#[derive(Debug, Clone)]
pub struct NanoExecutionPlan {
    pub meta: NanoMeta,
    pub memory: NanoPlan,
}

/// 세션 상태(확정 KV 길이/설정).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NanoSessionState {
    pub committed_kv_len: u32,
    pub max_context: u32,
    pub kv_resident: u32,
}

impl Default for NanoSessionState {
    fn default() -> Self {
        Self {
            committed_kv_len: 0,
            max_context: 1 << 20,
            kv_resident: 32_768,
        }
    }
}

/// Mistral-5-Nano 95B-A7B 플러그인 구현체.
#[derive(Debug, Clone, Copy, Default)]
pub struct Mistral5Nano;

/// `registry!` 매크로가 참조하는 공용 플러그인 타입 별칭.
pub type Plugin = Mistral5Nano;

fn parse_meta_cached() -> Result<&'static NanoMeta> {
    static META: OnceLock<NanoMeta> = OnceLock::new();
    if let Some(meta) = META.get() {
        return Ok(meta);
    }
    let parsed = NanoMeta::from_static()?;
    let _ = META.set(parsed);
    META.get()
        .ok_or_else(|| EngineError::InvalidConfig("Nano 메타 캐시 초기화 실패".into()))
}

impl ModelArch for Mistral5Nano {
    type Weights = NanoWeights;
    type SessionState = NanoSessionState;
    type ExecutionPlan = NanoExecutionPlan;

    const ARCH_ID: &'static str = "Mistral5Nano";

    fn plan_memory(pack: &PackHeader, cfg: &RuntimeConfig) -> Result<MemoryBudget> {
        pack.validate()?;
        if pack.arch != Self::ARCH_ID {
            return Err(EngineError::InvalidPack(format!(
                "팩 arch '{}' != Mistral5Nano",
                pack.arch
            )));
        }
        let meta = parse_meta_cached()?;
        let plan = plan_nano(meta, cfg)?;
        Ok(plan.budget)
    }

    fn load(
        pack: &PackHeader,
        cfg: &RuntimeConfig,
    ) -> Result<(Self::Weights, Self::ExecutionPlan, Self::SessionState)> {
        pack.validate()?;
        if pack.arch != Self::ARCH_ID {
            return Err(EngineError::InvalidPack(format!(
                "팩 arch '{}' != Mistral5Nano",
                pack.arch
            )));
        }
        let meta = parse_meta_cached()?.clone();
        let memory = plan_nano(&meta, cfg)?;
        let tensors = build_tensor_table(&meta)?;
        let far_access = far_access_policy(&meta)?;
        let offload_policy = cpu_offload_policy(&meta)?;
        let weights = NanoWeights {
            tensors,
            far_access_policy: far_access,
            offload_policy,
        };
        let plan = NanoExecutionPlan { meta, memory };
        let state = NanoSessionState {
            committed_kv_len: 0,
            max_context: cfg.max_context,
            kv_resident: cfg.kv_resident,
        };
        Ok((weights, plan, state))
    }

    fn try_restore_cache(
        tokens: &[u32],
        _mode: CacheRestoreMode,
        state: &mut Self::SessionState,
    ) -> Result<usize> {
        if tokens.len() as u64 > u64::from(state.max_context) {
            return Err(EngineError::InvalidConfig(
                "복원 토큰 수가 max_context 초과".into(),
            ));
        }
        // Phase 0 계약 스텁: 실제 CPU/GPU 레고 KV 복원은 후속 Phase에서 연결.
        let _ = state;
        Ok(0)
    }

    fn forward_prefill_chunk(
        plan: &Self::ExecutionPlan,
        state: &mut Self::SessionState,
        chunk_tokens: &[u32],
        start_pos: u32,
    ) -> Result<()> {
        let end = (start_pos as u64)
            .checked_add(chunk_tokens.len() as u64)
            .ok_or_else(|| EngineError::InvalidConfig("프리필 위치 오버플로".into()))?;
        if end > u64::from(plan.memory.max_context) {
            return Err(EngineError::InvalidConfig(format!(
                "프리필 범위 {} > max_context {}",
                end, plan.memory.max_context
            )));
        }
        state.committed_kv_len = end as u32;
        Ok(())
    }

    fn step_decode_window(
        plan: &Self::ExecutionPlan,
        state: &mut Self::SessionState,
        _sampler: &mut Sampler,
    ) -> Result<CommittedWindow> {
        if state.committed_kv_len >= plan.memory.max_context {
            return Err(EngineError::InvalidConfig(
                "컨텍스트 한계 도달".into(),
            ));
        }
        state.committed_kv_len += 1;
        Ok(CommittedWindow {
            tokens: vec![0],
            accepted_draft_tokens: 0,
            proposed_draft_tokens: plan.meta.spec_draft_tokens,
        })
    }

    fn reset_session(state: &mut Self::SessionState) -> Result<()> {
        state.committed_kv_len = 0;
        Ok(())
    }
}
