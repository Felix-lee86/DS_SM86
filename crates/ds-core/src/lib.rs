//! 공통 타입·에러·팩 메타·`GenerationArena` 인터페이스.
//!
//! Phase 0-1 최소 골격이며, 후속 Phase에서 CUDA 구현이 이 계약을 채운다.

pub mod arena;
pub mod chat_template;
pub mod config;
pub mod cpu_moe;
pub mod basalt_pack;
pub mod ds86_pack;
pub mod fitq_pack;
pub mod error;
pub mod gguf_pack;
pub mod lego_kv;
pub mod meta;
pub mod safetensors_pack;
pub mod sampler;
pub mod tokenizer;
pub mod types;
pub mod weight_pack;

pub use arena::GenerationArena;
pub use config::{EngineConfig, DEFAULT_VRAM_LIMIT_MIB, MAX_VRAM_LIMIT_MIB};
pub use basalt_pack::{BasaltHeader, BasaltPack, BasaltSection, DType, TensorMeta};
pub use cpu_moe::{
    e8m0_to_f32, has_avx2_fma, mxfp4_dot_row, mxfp4_dot_row_scalar, CpuMoeExecutor,
    MoeBatchOutput, MoeBatchResult, MoeExpertRequest, Mxfp4Matrix, CPU_MOE_DEFAULT_MAX_THREADS,
    MXFP4_GROUP_SIZE,
};
#[cfg(target_arch = "x86_64")]
pub use cpu_moe::mxfp4_dot_row_avx2;
pub use ds86_pack::{Ds86PackHeader, Ds86PackReader, Ds86PackWriter};
pub use fitq_pack::{
    verify_drafter_pairing, FitqCodeType, FitqDrafter, FitqDrafterTarget, FitqFile, FitqHeader,
    FitqKind, FitqNames, FitqPart, FitqRotation, FitqTensorMeta,
};
pub use error::{EngineError, Result};
pub use gguf_pack::{GgmlType, GgufPack, GgufTensorMeta, GgufValue};
pub use lego_kv::{
    ChunkMeta, LegoChunk, LegoKvCache, LegoPlan, RestoredChunk, DEFAULT_CHUNK_TOKENS,
    DEFAULT_LRU_SLOTS, SWA_TAIL_ROWS,
};
pub use meta::PackHeader;
pub use safetensors_pack::{SafeTensorDType, SafeTensorMeta, SafetensorsPack};
pub use sampler::{
    filtered_probs_f32, sample_logits, Sampler, SamplerConfig, SamplerRng, SpeculativeVerifier,
    VerifyResult,
};
pub use chat_template::{
    ChannelDelta, MuseGlimmerOutputParser, OutputChannel, ReasoningEffort,
};
pub use tokenizer::{
    ChatMessage, ChatTemplate, Role, TokenStreamDecoder, Tokenizer, Utf8StreamDecoder,
};
pub use types::{
    ArenaLayout, CacheRestoreMode, CommittedWindow, FarAccessPolicy, MemoryBudget, StepParams,
};
pub use weight_pack::{
    convert_basalt_to_ds86, convert_safetensors_to_ds86, WeightPack, WeightTensorMeta,
};
