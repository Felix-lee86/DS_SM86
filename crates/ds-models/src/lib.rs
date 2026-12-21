//! 모델 플러그인 계약(`ModelArch`) 및 `registry!` 정적 enum 디스패치.
//!
//! Phase 0-5: Muse Glimmer 1.5 1폴더 5파일 플러그인 계약 구현.

pub mod contract;
pub mod engine;
pub mod models;
pub mod spec_decode;

pub use engine::{
    muse_decode_graph_eligible, muse_gpu_available, CompletionStats, ExecutionBackend,
    InferenceEngine, LoadedPackInfo,
};
