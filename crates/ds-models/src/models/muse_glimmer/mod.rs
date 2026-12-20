//! Muse Glimmer 1.5 30B Dense NVFP4 모델 플러그인.
//!
//! 1폴더 5파일 계약: `meta.toml`, `loader.rs`, `plan.rs`, `mod.rs`, `tests.rs`.
//! 52층 = 39 SWA(2048) + 13 Global(NoPE), K=6656, N=19968, DFlash2 spec16(M=17).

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

use loader::{build_tensor_table, far_access_policy, FarAccessPolicy, TensorBinding};
use plan::{plan_muse, MusePlan};

pub const META_TOML: &str = include_str!("meta.toml");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Sliding Window Attention + RoPE (39층).
    Swa,
    /// Global Attention + NoPE (13층).
    GlobalNoPe,
}

/// `meta.toml` 파싱 결과.
#[derive(Debug, Clone, PartialEq)]
pub struct MuseMeta {
    pub arch: String,
    pub model_id: String,
    pub chat_template: String,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_layers: u32,
    pub num_swa_layers: u32,
    pub num_global_layers: u32,
    pub swa_window: u32,
    pub num_attention_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub vocab_size: u32,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub tied_embeddings: bool,
    pub max_context: u32,
    pub kv_resident_default: u32,
    pub global_layer_stride: u32,
    pub global_layer_offset: u32,
    pub weight_dtype: String,
    pub weight_group_size: u32,
    pub kv_dtype: String,
    pub kv_meta_bytes: u32,
    pub far_access_policy: String,
    pub swa_rope: String,
    pub global_rope: String,
    pub rope_theta: f64,
    pub draft_kind: String,
    pub spec_draft_tokens: u32,
    pub spec_verify_rows: u32,
    pub drafter_layers: u32,
    pub drafter_hidden_size: u32,
    pub drafter_intermediate_size: u32,
    pub drafter_weight_dtype: String,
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
    "num_layers",
    "num_swa_layers",
    "num_global_layers",
    "swa_window",
    "num_attention_heads",
    "num_kv_heads",
    "head_dim",
    "vocab_size",
    "bos_token_id",
    "eos_token_id",
    "tied_embeddings",
    "max_context",
    "kv_resident_default",
    "global_layer_stride",
    "global_layer_offset",
    "weight_dtype",
    "weight_group_size",
    "kv_dtype",
    "kv_meta_bytes",
    "far_access_policy",
    "swa_rope",
    "global_rope",
    "rope_theta",
    "draft_kind",
    "spec_draft_tokens",
    "spec_verify_rows",
    "drafter_layers",
    "drafter_hidden_size",
    "drafter_intermediate_size",
    "drafter_weight_dtype",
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
            return Err(EngineError::InvalidConfig(format!(
                "meta.{key}: 중복 키"
            )));
        }
    }
    Ok(map)
}

impl MuseMeta {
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

        let meta = MuseMeta {
            arch: parse_string(get("arch"), "arch")?,
            model_id: parse_string(get("model_id"), "model_id")?,
            chat_template: parse_string(get("chat_template"), "chat_template")?,
            hidden_size: parse_u32(get("hidden_size"), "hidden_size")?,
            intermediate_size: parse_u32(get("intermediate_size"), "intermediate_size")?,
            num_layers: parse_u32(get("num_layers"), "num_layers")?,
            num_swa_layers: parse_u32(get("num_swa_layers"), "num_swa_layers")?,
            num_global_layers: parse_u32(get("num_global_layers"), "num_global_layers")?,
            swa_window: parse_u32(get("swa_window"), "swa_window")?,
            num_attention_heads: parse_u32(get("num_attention_heads"), "num_attention_heads")?,
            num_kv_heads: parse_u32(get("num_kv_heads"), "num_kv_heads")?,
            head_dim: parse_u32(get("head_dim"), "head_dim")?,
            vocab_size: parse_u32(get("vocab_size"), "vocab_size")?,
            bos_token_id: parse_u32(get("bos_token_id"), "bos_token_id")?,
            eos_token_id: parse_u32(get("eos_token_id"), "eos_token_id")?,
            tied_embeddings: parse_bool(get("tied_embeddings"), "tied_embeddings")?,
            max_context: parse_u32(get("max_context"), "max_context")?,
            kv_resident_default: parse_u32(get("kv_resident_default"), "kv_resident_default")?,
            global_layer_stride: parse_u32(get("global_layer_stride"), "global_layer_stride")?,
            global_layer_offset: parse_u32(get("global_layer_offset"), "global_layer_offset")?,
            weight_dtype: parse_string(get("weight_dtype"), "weight_dtype")?,
            weight_group_size: parse_u32(get("weight_group_size"), "weight_group_size")?,
            kv_dtype: parse_string(get("kv_dtype"), "kv_dtype")?,
            kv_meta_bytes: parse_u32(get("kv_meta_bytes"), "kv_meta_bytes")?,
            far_access_policy: parse_string(get("far_access_policy"), "far_access_policy")?,
            swa_rope: parse_string(get("swa_rope"), "swa_rope")?,
            global_rope: parse_string(get("global_rope"), "global_rope")?,
            rope_theta: parse_f64(get("rope_theta"), "rope_theta")?,
            draft_kind: parse_string(get("draft_kind"), "draft_kind")?,
            spec_draft_tokens: parse_u32(get("spec_draft_tokens"), "spec_draft_tokens")?,
            spec_verify_rows: parse_u32(get("spec_verify_rows"), "spec_verify_rows")?,
            drafter_layers: parse_u32(get("drafter_layers"), "drafter_layers")?,
            drafter_hidden_size: parse_u32(get("drafter_hidden_size"), "drafter_hidden_size")?,
            drafter_intermediate_size: parse_u32(
                get("drafter_intermediate_size"),
                "drafter_intermediate_size",
            )?,
            drafter_weight_dtype: parse_string(
                get("drafter_weight_dtype"),
                "drafter_weight_dtype",
            )?,
            lego_chunk_tokens: parse_u32(get("lego_chunk_tokens"), "lego_chunk_tokens")?,
            lego_chunk_bytes: parse_u64(get("lego_chunk_bytes"), "lego_chunk_bytes")?,
            lego_cache_chunks: parse_u32(get("lego_cache_chunks"), "lego_cache_chunks")?,
        };
        meta.validate()?;
        Ok(meta)
    }

    /// Muse Glimmer 1.5 계약 불변식 검증.
    pub fn validate(&self) -> Result<()> {
        let err = |m: String| Err(EngineError::InvalidConfig(m));
        if self.arch != "Muse" {
            return err(format!("arch는 Muse여야 함(현재 {})", self.arch));
        }
        if self.num_layers != self.num_swa_layers + self.num_global_layers {
            return err("num_layers != num_swa_layers + num_global_layers".into());
        }
        if self.num_layers == 0 || self.swa_window == 0 {
            return err("레이어/ SWA 창 크기는 1 이상".into());
        }
        if self.swa_window != 2048 {
            return err(format!("Muse SWA 창은 2048이어야 함(현재 {})", self.swa_window));
        }
        if self.global_layer_stride == 0 {
            return err("global_layer_stride는 1 이상".into());
        }
        let mut global_count = 0u32;
        let mut swa_count = 0u32;
        for i in 0..self.num_layers as usize {
            match self.layer_kind(i) {
                LayerKind::Swa => swa_count += 1,
                LayerKind::GlobalNoPe => global_count += 1,
            }
        }
        if global_count != self.num_global_layers || swa_count != self.num_swa_layers {
            return err(format!(
                "레이어 패턴 불일치: 계산(SWA {swa_count}, Global {global_count}) != 선언(SWA {}, Global {})",
                self.num_swa_layers, self.num_global_layers
            ));
        }
        if self.num_attention_heads * self.head_dim != self.hidden_size {
            return err("num_attention_heads * head_dim != hidden_size".into());
        }
        if self.num_kv_heads == 0 || self.num_kv_heads > self.num_attention_heads {
            return err("num_kv_heads 범위 오류".into());
        }
        if self.weight_dtype != "nvfp4"
            || self.drafter_weight_dtype != "nvfp4"
            || self.kv_dtype != "int8"
        {
            return err("Muse는 NVFP4 가중치 + INT8 KV여야 함".into());
        }
        if self.weight_group_size == 0 {
            return err("weight_group_size는 1 이상".into());
        }
        if !matches!(self.far_access_policy.as_str(), "MuseStageH2D" | "dense_staged") {
            return err(format!(
                "far_access_policy MuseStageH2D 아님: {}",
                self.far_access_policy
            ));
        }
        if self.global_rope != "nope" || self.swa_rope != "rope" {
            return err("Muse는 SWA=rope / Global=NoPE 혼합이어야 함".into());
        }
        if self.spec_draft_tokens != 16 || self.spec_verify_rows != 17 {
            return err("DFlash2 spec16 계약은 draft=16 / verify_rows=17".into());
        }
        if self.max_context == 0 || self.kv_resident_default == 0 {
            return err("max_context/kv_resident_default는 1 이상".into());
        }
        if self.kv_resident_default > self.max_context {
            return err("kv_resident_default > max_context".into());
        }
        if self.lego_chunk_bytes == 0 || self.lego_cache_chunks == 0 {
            return err("레고 KV 캐시 설정 오류".into());
        }
        Ok(())
    }

    /// 0-based 레이어 인덱스의 종류(SWA / Global NoPE).
    pub fn layer_kind(&self, idx: usize) -> LayerKind {
        let offset = self.global_layer_offset as usize;
        let stride = self.global_layer_stride as usize;
        if idx >= offset && stride > 0 && (idx - offset) % stride == 0 {
            LayerKind::GlobalNoPe
        } else {
            LayerKind::Swa
        }
    }

    /// 레이어별 INT8 KV 셀 바이트(K+V + 메타).
    pub fn kv_cell_bytes(&self) -> u64 {
        let kv_dim = u64::from(self.num_kv_heads) * u64::from(self.head_dim);
        kv_dim * 2 + u64::from(self.kv_meta_bytes)
    }
}

/// 상주 가중치 핸들(텐서 매핑 테이블 + Far 정책).
#[derive(Debug, Clone)]
pub struct MuseWeights {
    pub tensors: Vec<TensorBinding>,
    pub far_access_policy: FarAccessPolicy,
}

/// 로드 시 1회 확정되는 실행 계획.
#[derive(Debug, Clone)]
pub struct MuseExecutionPlan {
    pub meta: MuseMeta,
    pub memory: MusePlan,
}

/// 세션 상태(확정 KV 길이/설정).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuseSessionState {
    pub committed_kv_len: u32,
    pub max_context: u32,
    pub kv_resident: u32,
}

impl Default for MuseSessionState {
    fn default() -> Self {
        Self {
            committed_kv_len: 0,
            max_context: 1 << 20,
            kv_resident: 32_768,
        }
    }
}

/// Muse Glimmer 1.5 플러그인 구현체.
#[derive(Debug, Clone, Copy, Default)]
pub struct MuseGlimmer;

/// `registry!` 매크로가 참조하는 공용 플러그인 타입 별칭.
pub type Plugin = MuseGlimmer;

fn parse_meta_cached() -> Result<&'static MuseMeta> {
    static META: OnceLock<MuseMeta> = OnceLock::new();
    if let Some(meta) = META.get() {
        return Ok(meta);
    }
    let parsed = MuseMeta::from_static()?;
    let _ = META.set(parsed);
    META.get().ok_or_else(|| {
        EngineError::InvalidConfig("Muse 메타 캐시 초기화 실패".into())
    })
}

impl ModelArch for MuseGlimmer {
    type Weights = MuseWeights;
    type SessionState = MuseSessionState;
    type ExecutionPlan = MuseExecutionPlan;

    const ARCH_ID: &'static str = "Muse";

    fn plan_memory(pack: &PackHeader, cfg: &RuntimeConfig) -> Result<MemoryBudget> {
        pack.validate()?;
        if pack.arch != Self::ARCH_ID {
            return Err(EngineError::InvalidPack(format!(
                "팩 arch '{}' != Muse",
                pack.arch
            )));
        }
        let meta = parse_meta_cached()?;
        let plan = plan_muse(meta, cfg)?;
        Ok(plan.budget)
    }

    fn load(
        pack: &PackHeader,
        cfg: &RuntimeConfig,
    ) -> Result<(Self::Weights, Self::ExecutionPlan, Self::SessionState)> {
        pack.validate()?;
        if pack.arch != Self::ARCH_ID {
            return Err(EngineError::InvalidPack(format!(
                "팩 arch '{}' != Muse",
                pack.arch
            )));
        }
        let meta = parse_meta_cached()?.clone();
        let memory = plan_muse(&meta, cfg)?;
        let tensors = build_tensor_table(&meta)?;
        let far_access = far_access_policy(&meta)?;
        let weights = MuseWeights {
            tensors,
            far_access_policy: far_access,
        };
        let plan = MuseExecutionPlan { meta, memory };
        let state = MuseSessionState {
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
        // Phase 0-5 계약 스텁: 실제 GPU 레고 KV 복원 커널은 Phase 1에서 연결.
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
            proposed_draft_tokens: 0,
        })
    }

    fn reset_session(state: &mut Self::SessionState) -> Result<()> {
        state.committed_kv_len = 0;
        Ok(())
    }
}
