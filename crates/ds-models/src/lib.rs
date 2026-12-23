//! 모델 플러그인 계약(`ModelArch`) 및 `registry!` 정적 enum 디스패치.
//!
//! Phase 0-5: Muse Glimmer 1.5 1폴더 5파일 플러그인 계약 구현.

pub mod block_kv_store;
pub mod contract;
pub mod engine;
pub mod guards;
pub mod models;
pub mod online_collect;
pub mod ram_kv_cache;
pub mod selective_prefill;
pub mod spec_decode;
pub mod vision_input;

pub use engine::{
    default_reasoning_effort_from, default_reasoning_effort_from_env, muse_decode_graph_eligible, muse_gpu_available, muse_verify_graph_eligible, CompletionStats,
    ExecutionBackend, InferenceEngine, LoadedPackInfo,
};
pub use guards::{
    first_non_finite_logit, max_repeat_token_limit, parse_max_repeat_token,
    reject_non_finite_logits, DecodeOutputFilter, RepeatTokenGuard, ScopeDropGuard,
    StopReason, StopSequenceFilter, TokenFlow, DEFAULT_MAX_REPEAT_TOKEN,
};
pub use spec_decode::gpu_spec_verify_enabled;
