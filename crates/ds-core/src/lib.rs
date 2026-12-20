//! 공통 타입·에러·팩 메타·`GenerationArena` 인터페이스.
//!
//! Phase 0-1 최소 골격이며, 후속 Phase에서 CUDA 구현이 이 계약을 채운다.

pub mod arena;
pub mod config;
pub mod basalt_pack;
pub mod ds86_pack;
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
pub use basalt_pack::{BasaltHeader, BasaltPack, DType, TensorMeta};
pub use ds86_pack::{Ds86PackHeader, Ds86PackReader, Ds86PackWriter};
pub use error::{EngineError, Result};
pub use gguf_pack::{GgmlType, GgufPack, GgufTensorMeta, GgufValue};
pub use lego_kv::{
    ChunkMeta, LegoChunk, LegoKvCache, LegoPlan, RestoredChunk, DEFAULT_CHUNK_TOKENS,
    DEFAULT_LRU_SLOTS, SWA_TAIL_ROWS,
};
pub use meta::PackHeader;
pub use safetensors_pack::{SafeTensorDType, SafeTensorMeta, SafetensorsPack};
pub use sampler::{
    sample_logits, Sampler, SamplerConfig, SamplerRng, SpeculativeVerifier, VerifyResult,
};
pub use tokenizer::{
    ChatMessage, ChatTemplate, Role, TokenStreamDecoder, Tokenizer, Utf8StreamDecoder,
};
pub use types::{
    ArenaLayout, CacheRestoreMode, CommittedWindow, FarAccessPolicy, MemoryBudget, StepParams,
};
pub use weight_pack::{
    convert_safetensors_to_ds86, WeightPack, WeightTensorMeta,
};
