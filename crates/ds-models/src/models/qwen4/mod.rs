//! Qwen4-35B-A3B MoE FITQ 3.20bpw 모델 플러그인.
//!
//! 1폴더 5파일 계약: `meta.toml`, `loader.rs`, `plan.rs`, `mod.rs`, `tests.rs`.
//! 40층 = 30 GDN(linear_attention) + 10 FullAttn(full_attention_interval=4),
//! hidden=2048, vocab=248320, MoE 256전문가(top-8) + 공유전문가, PLE ple_layer_ids=[2](1-기반, 층 인덱스 1), DFlash2 5층.

pub mod gpu_runtime;
pub mod loader;
pub mod plan;
mod prefix_shared;
pub mod slots;
#[cfg(test)]
mod tests;

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use ds_core::{
    CacheRestoreMode, CommittedWindow, EngineError, MemoryBudget, PackHeader, Result,
};

use crate::contract::{ModelArch, RuntimeConfig, Sampler};

use loader::{far_access_policy, Qwen4FarAccessPolicy};
use plan::{plan_qwen4, Qwen4Plan};

pub const META_TOML: &str = include_str!("meta.toml");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Gated DeltaNet linear attention (30층).
    Gdn,
    /// Full Attention + QSA RoPE (10층).
    FullAttn,
}

/// `meta.toml` 파싱 결과.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Meta {
    pub arch: String,
    pub model_id: String,
    pub chat_template: String,
    pub num_layers: u32,
    pub full_attention_interval: u32,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub max_context: u32,
    pub num_attention_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub partial_rotary_factor: f64,
    pub rope_theta: f64,
    pub qsa_budget: u32,
    pub qsa_compress_ratio: u32,
    pub gdn_k_heads: u32,
    pub gdn_v_heads: u32,
    pub gdn_head_dim: u32,
    pub gdn_conv_kernel: u32,
    pub num_experts: u32,
    pub num_experts_per_tok: u32,
    pub moe_intermediate_size: u32,
    pub shared_expert_intermediate_size: u32,
    pub hc_count: u32,
    pub hc_lowrank: u32,
    pub ple_layer_id: u32,
    pub ple_ngram: u32,
    pub ple_heads: u32,
    pub ple_conv_kernel: u32,
    pub drafter_layers: u32,
    pub far_access_policy: String,
}

const REQUIRED_KEYS: &[&str] = &[
    "arch",
    "model_id",
    "chat_template",
    "num_layers",
    "full_attention_interval",
    "hidden_size",
    "vocab_size",
    "max_context",
    "num_attention_heads",
    "num_kv_heads",
    "head_dim",
    "partial_rotary_factor",
    "rope_theta",
    "qsa_budget",
    "qsa_compress_ratio",
    "gdn_k_heads",
    "gdn_v_heads",
    "gdn_head_dim",
    "gdn_conv_kernel",
    "num_experts",
    "num_experts_per_tok",
    "moe_intermediate_size",
    "shared_expert_intermediate_size",
    "hc_count",
    "hc_lowrank",
    "ple_layer_id",
    "ple_ngram",
    "ple_heads",
    "ple_conv_kernel",
    "drafter_layers",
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
            return Err(EngineError::InvalidConfig(format!(
                "meta.{key}: 중복 키"
            )));
        }
    }
    Ok(map)
}

impl Qwen4Meta {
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

        let meta = Qwen4Meta {
            arch: parse_string(get("arch"), "arch")?,
            model_id: parse_string(get("model_id"), "model_id")?,
            chat_template: parse_string(get("chat_template"), "chat_template")?,
            num_layers: parse_u32(get("num_layers"), "num_layers")?,
            full_attention_interval: parse_u32(
                get("full_attention_interval"),
                "full_attention_interval",
            )?,
            hidden_size: parse_u32(get("hidden_size"), "hidden_size")?,
            vocab_size: parse_u32(get("vocab_size"), "vocab_size")?,
            max_context: parse_u32(get("max_context"), "max_context")?,
            num_attention_heads: parse_u32(get("num_attention_heads"), "num_attention_heads")?,
            num_kv_heads: parse_u32(get("num_kv_heads"), "num_kv_heads")?,
            head_dim: parse_u32(get("head_dim"), "head_dim")?,
            partial_rotary_factor: parse_f64(
                get("partial_rotary_factor"),
                "partial_rotary_factor",
            )?,
            rope_theta: parse_f64(get("rope_theta"), "rope_theta")?,
            qsa_budget: parse_u32(get("qsa_budget"), "qsa_budget")?,
            qsa_compress_ratio: parse_u32(get("qsa_compress_ratio"), "qsa_compress_ratio")?,
            gdn_k_heads: parse_u32(get("gdn_k_heads"), "gdn_k_heads")?,
            gdn_v_heads: parse_u32(get("gdn_v_heads"), "gdn_v_heads")?,
            gdn_head_dim: parse_u32(get("gdn_head_dim"), "gdn_head_dim")?,
            gdn_conv_kernel: parse_u32(get("gdn_conv_kernel"), "gdn_conv_kernel")?,
            num_experts: parse_u32(get("num_experts"), "num_experts")?,
            num_experts_per_tok: parse_u32(get("num_experts_per_tok"), "num_experts_per_tok")?,
            moe_intermediate_size: parse_u32(
                get("moe_intermediate_size"),
                "moe_intermediate_size",
            )?,
            shared_expert_intermediate_size: parse_u32(
                get("shared_expert_intermediate_size"),
                "shared_expert_intermediate_size",
            )?,
            hc_count: parse_u32(get("hc_count"), "hc_count")?,
            hc_lowrank: parse_u32(get("hc_lowrank"), "hc_lowrank")?,
            ple_layer_id: parse_u32(get("ple_layer_id"), "ple_layer_id")?,
            ple_ngram: parse_u32(get("ple_ngram"), "ple_ngram")?,
            ple_heads: parse_u32(get("ple_heads"), "ple_heads")?,
            ple_conv_kernel: parse_u32(get("ple_conv_kernel"), "ple_conv_kernel")?,
            drafter_layers: parse_u32(get("drafter_layers"), "drafter_layers")?,
            far_access_policy: parse_string(get("far_access_policy"), "far_access_policy")?,
        };
        meta.validate()?;
        Ok(meta)
    }

    /// Qwen4-35B-A3B 계약 불변식 검증.
    pub fn validate(&self) -> Result<()> {
        let err = |m: String| Err(EngineError::InvalidConfig(m));
        if self.arch != "Qwen4" {
            return err(format!("arch는 Qwen4여야 함(현재 {})", self.arch));
        }
        if self.num_layers == 0 || self.full_attention_interval == 0 {
            return err("레이어 수/Full Attention 주기는 1 이상".into());
        }
        if self.full_attention_interval != 4 {
            return err(format!(
                "full_attention_interval은 4여야 함(현재 {})",
                self.full_attention_interval
            ));
        }
        if self.num_layers % self.full_attention_interval != 0 {
            return err("num_layers가 full_attention_interval로 나누어지지 않음".into());
        }
        if self.hidden_size == 0
            || self.vocab_size == 0
            || self.max_context == 0
            || self.num_attention_heads == 0
            || self.head_dim == 0
        {
            return err("핵심 차원/컨텍스트는 0일 수 없음".into());
        }
        if self.num_kv_heads == 0 || self.num_kv_heads > self.num_attention_heads {
            return err("num_kv_heads 범위 오류".into());
        }
        if !(self.partial_rotary_factor > 0.0 && self.partial_rotary_factor <= 1.0) {
            return err("partial_rotary_factor 범위 오류".into());
        }
        if !(self.rope_theta.is_finite() && self.rope_theta > 0.0) {
            return err("rope_theta는 유한 양수".into());
        }
        if self.qsa_budget == 0 || self.qsa_compress_ratio == 0 {
            return err("QSA 예산/압축비는 1 이상".into());
        }
        if self.gdn_k_heads == 0
            || self.gdn_v_heads == 0
            || self.gdn_head_dim == 0
            || self.gdn_conv_kernel == 0
        {
            return err("GDN 차원/커널은 1 이상".into());
        }
        if self.num_experts == 0
            || self.num_experts_per_tok == 0
            || self.num_experts_per_tok > self.num_experts
        {
            return err("MoE 전문가 설정 오류".into());
        }
        if self.moe_intermediate_size == 0 || self.shared_expert_intermediate_size == 0 {
            return err("MoE intermediate는 1 이상".into());
        }
        if self.hc_count == 0 || self.hc_lowrank == 0 {
            return err("HC 설정은 1 이상".into());
        }
        if self.ple_layer_id == 0 || self.ple_layer_id > self.num_layers || self.ple_ngram == 0 || self.ple_heads == 0 {
            return err("PLE 설정 오류".into());
        }
        if self.ple_conv_kernel == 0 || self.drafter_layers == 0 {
            return err("PLE 커널/드래프터 층은 1 이상".into());
        }
        if self.far_access_policy != "SparseMapped" && self.far_access_policy != "sparse_mapped" {
            return err(format!(
                "far_access_policy는 SparseMapped여야 함(현재 {})",
                self.far_access_policy
            ));
        }
        Ok(())
    }

    /// 0-based 레이어 인덱스의 종류(GDN / FullAttn).
    ///
    /// 실제 `config.json`의 `layer_types` 패턴과 동일하게
    /// 3, 7, 11, ..., 39(마지막=interval-1 주기)가 `full_attention`.
    pub fn layer_kind(&self, idx: usize) -> LayerKind {
        let interval = self.full_attention_interval as usize;
        if interval > 0 && idx % interval == interval - 1 {
            LayerKind::FullAttn
        } else {
            LayerKind::Gdn
        }
    }

    /// FullAttn 레이어 수(40층/4 = 10).
    pub fn full_layers(&self) -> u32 {
        (0..self.num_layers as usize)
            .filter(|&i| self.layer_kind(i) == LayerKind::FullAttn)
            .count() as u32
    }

    /// GDN 레이어 수(40 - 10 = 30).
    pub fn gdn_layers(&self) -> u32 {
        self.num_layers.saturating_sub(self.full_layers())
    }

    /// 해당 레이어(0-기반 인덱스)에 PLE n-gram 임베딩이 있는지.
    ///
    /// `ple_layer_id`는 HF `ple_layer_ids`와 같은 **1-기반** 번호(=2)이며, 실제 텐서는 `layers.1.ple.*`
    /// (0-기반 인덱스 1)이고 해당 층의 HC(attn) 이전에 적용된다(서버 HF/llama.cpp/TensorFold 1차 판독).
    pub fn has_ple(&self, idx: usize) -> bool {
        idx as u32 + 1 == self.ple_layer_id
    }

    /// INT8 FullAttn KV 셀 바이트(K+V + 32B 스케일/메타).
    pub fn kv_cell_bytes(&self) -> u64 {
        let kv_dim = u64::from(self.num_kv_heads) * u64::from(self.head_dim);
        kv_dim * 2 + 32
    }
}

/// 상주 가중치 핸들(텐서 매핑 테이블 + Far 정책).
#[derive(Debug, Clone)]
pub struct Qwen4Weights {
    pub far_access_policy: Qwen4FarAccessPolicy,
}

/// 로드 시 1회 확정되는 실행 계획.
#[derive(Debug, Clone)]
pub struct Qwen4ExecutionPlan {
    pub meta: Qwen4Meta,
    pub memory: Qwen4Plan,
}

/// 세션 상태(확정 KV 길이/설정).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4SessionState {
    pub committed_kv_len: u32,
    pub max_context: u32,
    pub kv_resident: u32,
}

impl Default for Qwen4SessionState {
    fn default() -> Self {
        Self {
            committed_kv_len: 0,
            max_context: 1 << 20,
            kv_resident: 32_768,
        }
    }
}

/// Qwen4 플러그인 구현체.
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4Moe;

/// `registry!` 매크로가 참조하는 공용 플러그인 타입 별칭.
pub type Plugin = Qwen4Moe;

fn parse_meta_cached() -> Result<&'static Qwen4Meta> {
    static META: OnceLock<Qwen4Meta> = OnceLock::new();
    if let Some(meta) = META.get() {
        return Ok(meta);
    }
    let parsed = Qwen4Meta::from_static()?;
    let _ = META.set(parsed);
    META.get().ok_or_else(|| {
        EngineError::InvalidConfig("Qwen4 메타 캐시 초기화 실패".into())
    })
}

impl ModelArch for Qwen4Moe {
    type Weights = Qwen4Weights;
    type SessionState = Qwen4SessionState;
    type ExecutionPlan = Qwen4ExecutionPlan;

    const ARCH_ID: &'static str = "Qwen4";

    fn plan_memory(pack: &PackHeader, cfg: &RuntimeConfig) -> Result<MemoryBudget> {
        pack.validate()?;
        if pack.arch != Self::ARCH_ID {
            return Err(EngineError::InvalidPack(format!(
                "팩 arch '{}' != Qwen4",
                pack.arch
            )));
        }
        let meta = parse_meta_cached()?;
        let plan = plan_qwen4(meta, cfg)?;
        Ok(plan.budget)
    }

    fn load(
        pack: &PackHeader,
        cfg: &RuntimeConfig,
    ) -> Result<(Self::Weights, Self::ExecutionPlan, Self::SessionState)> {
        pack.validate()?;
        if pack.arch != Self::ARCH_ID {
            return Err(EngineError::InvalidPack(format!(
                "팩 arch '{}' != Qwen4",
                pack.arch
            )));
        }
        let meta = parse_meta_cached()?.clone();
        let memory = plan_qwen4(&meta, cfg)?;
        let far_access = far_access_policy(&meta)?;
        let weights = Qwen4Weights {
            far_access_policy: far_access,
        };
        let plan = Qwen4ExecutionPlan { meta, memory };
        let state = Qwen4SessionState {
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
