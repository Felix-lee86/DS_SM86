//! 공통 타입·에러·팩 메타·`GenerationArena` 인터페이스.
//!
//! Phase 0-1 최소 골격이며, 후속 Phase에서 CUDA 구현이 이 계약을 채운다.

pub mod arena;
pub mod chat_template;
pub mod config;
pub mod cpu_moe;
pub mod fitq2_pack;
pub mod fitq_pack;
pub mod glimmer_tools;
pub mod hy41_chat;
pub mod json_grammar;
pub mod error;
pub mod lego_kv;
pub mod meta;
pub mod ordered_json;
pub mod paths;
pub mod qwen4_chat;
pub mod sampler;
pub mod vision_cache;
pub mod tokenizer;
pub mod types;

pub use arena::GenerationArena;
pub use config::{EngineConfig, DEFAULT_VRAM_LIMIT_MIB, MAX_VRAM_LIMIT_MIB};
pub use cpu_moe::{
    e8m0_to_f32, has_avx2_fma, mxfp4_dot_row, mxfp4_dot_row_scalar, CpuMoeExecutor,
    MoeBatchOutput, MoeBatchResult, MoeExpertRequest, Mxfp4Matrix, CPU_MOE_DEFAULT_MAX_THREADS,
    MXFP4_GROUP_SIZE,
};
#[cfg(target_arch = "x86_64")]
pub use cpu_moe::mxfp4_dot_row_avx2;
pub use fitq_pack::{
    verify_drafter_pairing, FitqCodeType, FitqDrafter, FitqDrafterTarget, FitqFile, FitqHeader,
    FitqKind, FitqNames, FitqPart, FitqRotation, FitqTensorMeta,
};
pub use error::{EngineError, Result};
pub use lego_kv::{
    ChunkMeta, LegoChunk, LegoKvCache, LegoPlan, RestoredChunk, DEFAULT_CHUNK_TOKENS,
    DEFAULT_LRU_SLOTS, SWA_TAIL_ROWS,
};
pub use meta::PackHeader;
pub use sampler::{
    coupled_spec_accept, spec_accept_by, spec_row_candidates, filtered_probs_f32, filtered_probs_sparse, gumbel_uniform, sample_gumbel_max_top_k, proposal_probs_sparse, rejection_verify_step, sample_logits, sample_sparse,
    SparseRejection, Sampler, SamplerConfig, SamplerRng, SparseDist, SparseDistError,
    SpeculativeVerifier, VerifyResult,
};
pub use chat_template::{
    eot_is_invalid_turn_end, last_message_recipient, ChannelDelta, MuseGlimmerOutputParser,
    OutputChannel, ReasoningEffort,
};
pub use hy41_chat::{
    parse_hy41_response, parse_hy41_tool_calls, render_hy41_chat, Hy41ChatOptions,
    Hy41Response, Hy41StreamParser, Hy41ToolCall, HY41_BOS_ID, HY41_EOS_ID, HY41_PAD_ID,
    HY41_THINK_CLOSE_ID, HY41_THINK_OPEN_ID,
};
pub use json_grammar::{
    parse_response_format, JsonGrammar, JsonGrammarState, JsonLogitMasker, MaskActivation,
    ResponseFormat, VocabByteIndex,
};
pub use qwen4_chat::{
    parse_qwen4_tool_calls, qwen4_effort_str, render_qwen4_chat, Qwen4ChatOptions, Qwen4StreamParser,
    Qwen4ToolCall, QWEN4_THINK_CLOSE_ID, QWEN4_THINK_OPEN_ID, QWEN4_TOOL_CALL_CLOSE_ID,
    QWEN4_TOOL_CALL_OPEN_ID,
};
pub use tokenizer::{
    ChatImage, ChatMessage, IMAGE_MARKER, IMAGE_PLACEHOLDER, IMAGE_TOKEN_ID, ChatTemplate, Role, TokenStreamDecoder, Tokenizer, Utf8StreamDecoder,
};
pub use types::{
    ArenaLayout, CacheRestoreMode, CommittedWindow, FarAccessPolicy, MemoryBudget, StepParams,
};
