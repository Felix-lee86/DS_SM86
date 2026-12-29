//! Hy4.1-flash (`hy_v4_flash`) LatentMoE 모델 플러그인.
//!
//! 1폴더 5파일 계약: `meta.toml`, `loader.rs`, `plan.rs`, `mod.rs`, `tests.rs`.
//! 42층 = DSA 12층(0,1,5,9,...,41) + SWA-512 30층, L0 Dense + L1..41 LatentMoE(top-16/512),
//! hidden=3072, vocab=120832, max_context=1048576, iHC 4스트림, Engram 4층, 내장 DFly2.1 5층.

pub mod gpu_runtime;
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

use loader::{far_access_policy, Hy41FarAccessPolicy};
use plan::{plan_hy41, Hy41Plan};

pub const META_TOML: &str = include_str!("meta.toml");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// DeepSeek-style Sparse Attention + Compressed Indexer (12층).
    Dsa,
    /// Sliding Window Attention 512 (30층).
    Swa,
}

/// `meta.toml` 파싱 결과.
#[derive(Debug, Clone, PartialEq)]
pub struct Hy41Meta {
    pub arch: String,
    pub model_id: String,
    pub model_type: String,
    pub chat_template: String,
    pub num_layers: u32,
    pub dsa_layers: u32,
    pub swa_layers: u32,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub max_context: u32,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub num_attention_heads: u32,
    pub swa_num_attention_heads: u32,
    pub num_kv_heads: u32,
    pub qk_head_dim: u32,
    pub qk_nope_head_dim: u32,
    pub qk_rope_head_dim: u32,
    pub v_head_dim: u32,
    pub kv_lora_rank: u32,
    pub q_lora_rank: u32,
    pub sliding_window: u32,
    pub partial_rotary_factor: f64,
    pub rope_theta: f64,
    pub swa_rope_theta: f64,
    pub index_n_heads: u32,
    pub index_head_dim: u32,
    pub index_topk: u32,
    pub compressed_indexer_compress_ratio: u32,
    pub compressed_indexer_group_topk: u32,
    pub first_k_dense_replace: u32,
    pub num_experts: u32,
    pub num_experts_per_tok: u32,
    pub routed_expert_hidden_size: u32,
    pub moe_intermediate_size: u32,
    pub intermediate_size: u32,
    pub routed_scaling_factor: f64,
    pub hc_mult: u32,
    pub hc_eps: f64,
    pub swiglu_limit: f64,
    pub engram_layers: u32,
    pub engram_max_ngram: u32,
    pub dfly_layers: u32,
    pub far_access_policy: String,
}

const REQUIRED_KEYS: &[&str] = &[
    "arch",
    "model_id",
    "model_type",
    "chat_template",
    "num_layers",
    "dsa_layers",
    "swa_layers",
    "hidden_size",
    "vocab_size",
    "max_context",
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "num_attention_heads",
    "swa_num_attention_heads",
    "num_kv_heads",
    "qk_head_dim",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "v_head_dim",
    "kv_lora_rank",
    "q_lora_rank",
    "sliding_window",
    "partial_rotary_factor",
    "rope_theta",
    "swa_rope_theta",
    "index_n_heads",
    "index_head_dim",
    "index_topk",
    "compressed_indexer_compress_ratio",
    "compressed_indexer_group_topk",
    "first_k_dense_replace",
    "num_experts",
    "num_experts_per_tok",
    "routed_expert_hidden_size",
    "moe_intermediate_size",
    "intermediate_size",
    "routed_scaling_factor",
    "hc_mult",
    "hc_eps",
    "swiglu_limit",
    "engram_layers",
    "engram_max_ngram",
    "dfly_layers",
    "far_access_policy",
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

impl Hy41Meta {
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

        let meta = Hy41Meta {
            arch: parse_string(get("arch"), "arch")?,
            model_id: parse_string(get("model_id"), "model_id")?,
            model_type: parse_string(get("model_type"), "model_type")?,
            chat_template: parse_string(get("chat_template"), "chat_template")?,
            num_layers: parse_u32(get("num_layers"), "num_layers")?,
            dsa_layers: parse_u32(get("dsa_layers"), "dsa_layers")?,
            swa_layers: parse_u32(get("swa_layers"), "swa_layers")?,
            hidden_size: parse_u32(get("hidden_size"), "hidden_size")?,
            vocab_size: parse_u32(get("vocab_size"), "vocab_size")?,
            max_context: parse_u32(get("max_context"), "max_context")?,
            bos_token_id: parse_u32(get("bos_token_id"), "bos_token_id")?,
            eos_token_id: parse_u32(get("eos_token_id"), "eos_token_id")?,
            pad_token_id: parse_u32(get("pad_token_id"), "pad_token_id")?,
            num_attention_heads: parse_u32(get("num_attention_heads"), "num_attention_heads")?,
            swa_num_attention_heads: parse_u32(
                get("swa_num_attention_heads"),
                "swa_num_attention_heads",
            )?,
            num_kv_heads: parse_u32(get("num_kv_heads"), "num_kv_heads")?,
            qk_head_dim: parse_u32(get("qk_head_dim"), "qk_head_dim")?,
            qk_nope_head_dim: parse_u32(get("qk_nope_head_dim"), "qk_nope_head_dim")?,
            qk_rope_head_dim: parse_u32(get("qk_rope_head_dim"), "qk_rope_head_dim")?,
            v_head_dim: parse_u32(get("v_head_dim"), "v_head_dim")?,
            kv_lora_rank: parse_u32(get("kv_lora_rank"), "kv_lora_rank")?,
            q_lora_rank: parse_u32(get("q_lora_rank"), "q_lora_rank")?,
            sliding_window: parse_u32(get("sliding_window"), "sliding_window")?,
            partial_rotary_factor: parse_f64(
                get("partial_rotary_factor"),
                "partial_rotary_factor",
            )?,
            rope_theta: parse_f64(get("rope_theta"), "rope_theta")?,
            swa_rope_theta: parse_f64(get("swa_rope_theta"), "swa_rope_theta")?,
            index_n_heads: parse_u32(get("index_n_heads"), "index_n_heads")?,
            index_head_dim: parse_u32(get("index_head_dim"), "index_head_dim")?,
            index_topk: parse_u32(get("index_topk"), "index_topk")?,
            compressed_indexer_compress_ratio: parse_u32(
                get("compressed_indexer_compress_ratio"),
                "compressed_indexer_compress_ratio",
            )?,
            compressed_indexer_group_topk: parse_u32(
                get("compressed_indexer_group_topk"),
                "compressed_indexer_group_topk",
            )?,
            first_k_dense_replace: parse_u32(get("first_k_dense_replace"), "first_k_dense_replace")?,
            num_experts: parse_u32(get("num_experts"), "num_experts")?,
            num_experts_per_tok: parse_u32(get("num_experts_per_tok"), "num_experts_per_tok")?,
            routed_expert_hidden_size: parse_u32(
                get("routed_expert_hidden_size"),
                "routed_expert_hidden_size",
            )?,
            moe_intermediate_size: parse_u32(
                get("moe_intermediate_size"),
                "moe_intermediate_size",
            )?,
            intermediate_size: parse_u32(get("intermediate_size"), "intermediate_size")?,
            routed_scaling_factor: parse_f64(
                get("routed_scaling_factor"),
                "routed_scaling_factor",
            )?,
            hc_mult: parse_u32(get("hc_mult"), "hc_mult")?,
            hc_eps: parse_f64(get("hc_eps"), "hc_eps")?,
            swiglu_limit: parse_f64(get("swiglu_limit"), "swiglu_limit")?,
            engram_layers: parse_u32(get("engram_layers"), "engram_layers")?,
            engram_max_ngram: parse_u32(get("engram_max_ngram"), "engram_max_ngram")?,
            dfly_layers: parse_u32(get("dfly_layers"), "dfly_layers")?,
            far_access_policy: parse_string(get("far_access_policy"), "far_access_policy")?,
        };
        meta.validate()?;
        Ok(meta)
    }

    /// Hy4.1-flash(`hy_v4_flash`) 계약 불변식 검증.
    pub fn validate(&self) -> Result<()> {
        let err = |m: String| Err(EngineError::InvalidConfig(m));
        if self.arch != "Hy41" {
            return err(format!("arch는 Hy41여야 함(현재 {})", self.arch));
        }
        if self.model_type != "hy_v4_flash" {
            return err(format!(
                "model_type은 hy_v4_flash여야 함(현재 {})",
                self.model_type
            ));
        }
        if self.num_layers != 42 || self.dsa_layers != 12 || self.swa_layers != 30 {
            return err(format!(
                "층 구성은 42=12 DSA+30 SWA여야 함(현재 {}/{}+{})",
                self.num_layers, self.dsa_layers, self.swa_layers
            ));
        }
        if self.dsa_layers + self.swa_layers != self.num_layers {
            return err("DSA+SWA 층 수 합이 num_layers와 불일치".into());
        }
        if self.hidden_size != 3072 || self.vocab_size != 120_832 {
            return err(format!(
                "hidden/vocab은 3072/120832여야 함(현재 {}/{})",
                self.hidden_size, self.vocab_size
            ));
        }
        if self.max_context != 1_048_576 {
            return err(format!(
                "max_context는 1048576이어야 함(현재 {})",
                self.max_context
            ));
        }
        if self.bos_token_id != 120_000 || self.eos_token_id != 120_025 || self.pad_token_id != 120_002 {
            return err(format!(
                "bos/eos/pad 토큰 ID는 120000/120025/120002여야 함(현재 {}/{}/{})",
                self.bos_token_id, self.eos_token_id, self.pad_token_id
            ));
        }
        if self.num_attention_heads == 0
            || self.swa_num_attention_heads == 0
            || self.num_kv_heads == 0
            || self.num_kv_heads > self.num_attention_heads
            || self.qk_head_dim == 0
            || self.qk_nope_head_dim == 0
            || self.qk_rope_head_dim == 0
            || self.v_head_dim == 0
            || self.kv_lora_rank == 0
            || self.q_lora_rank == 0
        {
            return err("어텐션/MLA 차원 설정 오류".into());
        }
        if self.qk_nope_head_dim + self.qk_rope_head_dim != self.qk_head_dim {
            return err("qk_nope + qk_rope != qk_head_dim".into());
        }
        if self.sliding_window == 0 {
            return err("sliding_window는 1 이상".into());
        }
        if !(self.partial_rotary_factor > 0.0 && self.partial_rotary_factor <= 1.0) {
            return err("partial_rotary_factor 범위 오류".into());
        }
        if !(self.rope_theta.is_finite() && self.rope_theta > 0.0)
            || !(self.swa_rope_theta.is_finite() && self.swa_rope_theta > 0.0)
        {
            return err("rope_theta는 유한 양수".into());
        }
        if self.index_n_heads == 0
            || self.index_head_dim == 0
            || self.index_topk == 0
            || self.compressed_indexer_compress_ratio == 0
            || self.compressed_indexer_group_topk == 0
        {
            return err("Compressed Indexer 설정은 1 이상".into());
        }
        if self.first_k_dense_replace != 1 {
            return err("first_k_dense_replace는 1이어야 함".into());
        }
        if self.num_experts == 0
            || self.num_experts_per_tok == 0
            || self.num_experts_per_tok > self.num_experts
        {
            return err("LatentMoE 전문가 설정 오류".into());
        }
        if self.routed_expert_hidden_size == 0
            || self.moe_intermediate_size == 0
            || self.intermediate_size == 0
        {
            return err("MoE/MLP intermediate는 1 이상".into());
        }
        if !(self.routed_scaling_factor.is_finite() && self.routed_scaling_factor > 0.0) {
            return err("routed_scaling_factor는 유한 양수".into());
        }
        if self.hc_mult == 0 || !(self.hc_eps.is_finite() && self.hc_eps > 0.0) {
            return err("iHC 설정 오류".into());
        }
        if !(self.swiglu_limit.is_finite() && self.swiglu_limit > 0.0) {
            return err("swiglu_limit은 유한 양수".into());
        }
        if self.engram_layers != 4 || self.engram_max_ngram == 0 || self.dfly_layers == 0 {
            return err("Engram/DFly 설정 오류".into());
        }
        if self.far_access_policy != "SparseMapped" && self.far_access_policy != "sparse_mapped" {
            return err(format!(
                "far_access_policy는 SparseMapped여야 함(현재 {})",
                self.far_access_policy
            ));
        }
        Ok(())
    }

    /// 0-based 레이어 인덱스의 종류(DSA / SWA).
    ///
    /// `config.json` `layer_types`와 동일하게 0,1 다음 5부터 4주기
    /// (0,1,5,9,13,17,21,25,29,33,37,41)가 DSA다.
    pub fn layer_kind(&self, idx: usize) -> LayerKind {
        if idx < 2 || (idx >= 5 && (idx - 5) % 4 == 0) {
            LayerKind::Dsa
        } else {
            LayerKind::Swa
        }
    }

    /// DSA 레이어 수(12).
    pub fn dsa_layers(&self) -> u32 {
        (0..self.num_layers as usize)
            .filter(|&i| self.layer_kind(i) == LayerKind::Dsa)
            .count() as u32
    }

    /// SWA 레이어 수(30).
    pub fn swa_layers(&self) -> u32 {
        self.num_layers.saturating_sub(self.dsa_layers())
    }

    /// 해당 레이어(0-기반)에 Engram 투영이 있는지(`L1,11,21,31`).
    pub fn has_engram(&self, idx: usize) -> bool {
        matches!(idx, 1 | 11 | 21 | 31)
    }

    /// DSA 1층·1토큰당 INT8 MLA KV 셀 바이트(`kv_lora + rope + 32B 스케일/메타`).
    pub fn kv_cell_bytes(&self) -> u64 {
        u64::from(self.kv_lora_rank) + u64::from(self.qk_rope_head_dim) + 32
    }
}

/// 상주 가중치 핸들(가중치 매핑 정책).
#[derive(Debug, Clone)]
pub struct Hy41Weights {
    pub far_access_policy: Hy41FarAccessPolicy,
}

/// 로드 시 1회 확정되는 실행 계획.
#[derive(Debug, Clone)]
pub struct Hy41ExecutionPlan {
    pub meta: Hy41Meta,
    pub memory: Hy41Plan,
}

/// 세션 상태(확정 KV 길이/설정).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hy41SessionState {
    pub committed_kv_len: u32,
    pub max_context: u32,
    pub kv_resident: u32,
}

impl Default for Hy41SessionState {
    fn default() -> Self {
        Self {
            committed_kv_len: 0,
            max_context: 1 << 20,
            kv_resident: 32_768,
        }
    }
}

/// Hy4.1-flash 플러그인 구현체.
#[derive(Debug, Clone, Copy, Default)]
pub struct Hy41Flash;

/// `registry!` 매크로가 참조하는 공용 플러그인 타입 별칭.
pub type Plugin = Hy41Flash;

fn parse_meta_cached() -> Result<&'static Hy41Meta> {
    static META: OnceLock<Hy41Meta> = OnceLock::new();
    if let Some(meta) = META.get() {
        return Ok(meta);
    }
    let parsed = Hy41Meta::from_static()?;
    let _ = META.set(parsed);
    META.get()
        .ok_or_else(|| EngineError::InvalidConfig("Hy41 메타 캐시 초기화 실패".into()))
}

impl ModelArch for Hy41Flash {
    type Weights = Hy41Weights;
    type SessionState = Hy41SessionState;
    type ExecutionPlan = Hy41ExecutionPlan;

    const ARCH_ID: &'static str = "Hy41";

    fn plan_memory(pack: &PackHeader, cfg: &RuntimeConfig) -> Result<MemoryBudget> {
        pack.validate()?;
        if pack.arch != Self::ARCH_ID {
            return Err(EngineError::InvalidPack(format!(
                "팩 arch '{}' != Hy41",
                pack.arch
            )));
        }
        let meta = parse_meta_cached()?;
        let plan = plan_hy41(meta, cfg)?;
        Ok(plan.budget)
    }

    fn load(
        pack: &PackHeader,
        cfg: &RuntimeConfig,
    ) -> Result<(Self::Weights, Self::ExecutionPlan, Self::SessionState)> {
        pack.validate()?;
        if pack.arch != Self::ARCH_ID {
            return Err(EngineError::InvalidPack(format!(
                "팩 arch '{}' != Hy41",
                pack.arch
            )));
        }
        let meta = parse_meta_cached()?.clone();
        let memory = plan_hy41(&meta, cfg)?;
        let far_access = far_access_policy(&meta)?;
        let weights = Hy41Weights {
            far_access_policy: far_access,
        };
        let plan = Hy41ExecutionPlan { meta, memory };
        let state = Hy41SessionState {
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
            return Err(EngineError::InvalidConfig("컨텍스트 한계 도달".into()));
        }
        state.committed_kv_len += 1;
        Ok(CommittedWindow {
            tokens: vec![0],
            accepted_draft_tokens: 0,
            proposed_draft_tokens: 0,
        })
    }

    fn reset_session(state: &mut Self::SessionState) -> Result<()> {
        state.committed_kv_len = 0;
        Ok(())
    }
}
