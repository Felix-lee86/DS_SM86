//! Phase 1-6 추론 파이프라인 오케스트레이터.
//!
//! `LoadedModel` 정적 enum 디스패치 위에 채팅 템플릿·토크나이저·레고 KV 캐시·
//! 샘플러·투기적 검증기·UTF-8 스트리밍 디코더를 하나의 완료 요청 흐름으로 연결한다.
//! 실제 GPU 커널은 후속 Phase에서 연결하되, 본 모듈은 CPU 시뮬레이션으로
//! 프롬프트 포맷 → 레고 캐시 매칭 → 프리필 → 디코드 → 통계 산출 E2E를 보장한다.

use std::time::Instant;

use ds_core::{
    CacheRestoreMode, ChatMessage, ChatTemplate, EngineError, LegoKvCache, PackHeader, Result,
    Sampler as CoreSampler, SamplerConfig, SpeculativeVerifier, Tokenizer, Utf8StreamDecoder,
    WeightPack,
};
use ds_cuda::{
    ArenaConfig, GenerationArena, MuseExecError, MuseGpuExecutor, MuseLayerPlan, StepMeta,
    MUSE_NUM_LAYERS,
};

use crate::contract::{ModelArch, RuntimeConfig, Sampler as ContractSampler};
use crate::models::mistral5_nano::{Mistral5Nano, NanoExecutionPlan, NanoSessionState};
use crate::models::muse_glimmer::{MuseExecutionPlan, MuseGlimmer, MuseSessionState};
use crate::models::{LoadedModel, ModelKind};

/// 추론 엔진 실행 백엔드.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionBackend {
    /// CPU 시뮬레이션 경로(모델 상태/캐시만 갱신).
    CpuSim,
    /// CUDA 드라이버 + `sm_86` cubin을 사용하는 Muse GPU 실행 경로.
    CudaSm86,
}

impl Default for ExecutionBackend {
    fn default() -> Self {
        Self::CpuSim
    }
}

/// 열린 가중치 팩의 요약 메타데이터.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedPackInfo {
    /// 팩 포맷 이름(`basalt`, `ds86`, `safetensors`).
    pub format: &'static str,
    /// 팩 포맷 버전(버전 정보가 없는 포맷은 0).
    pub format_version: u32,
    /// 팩에 포함된 텐서 수.
    pub tensor_count: usize,
    /// 팩 텐서 데이터 총 바이트 수.
    pub total_bytes: u64,
}

impl LoadedPackInfo {
    /// 열린 `WeightPack`에서 요약 메타데이터를 추출한다.
    pub fn from_weight_pack(pack: &WeightPack) -> Self {
        match pack {
            WeightPack::Ds86(p) => Self {
                format: "ds86",
                format_version: p.header().format_version,
                tensor_count: p.len(),
                total_bytes: p.tensors().iter().map(|t| t.byte_len).sum(),
            },
            WeightPack::Basalt(p) => Self {
                format: "basalt",
                format_version: p.header().format_version,
                tensor_count: p.len(),
                total_bytes: p.tensors().iter().map(|t| t.byte_len).sum(),
            },
            WeightPack::Safetensors(p) => Self {
                format: "safetensors",
                format_version: 0,
                tensor_count: p.len(),
                total_bytes: p.tensors().map(|t| t.byte_len).sum(),
            },
        }
    }
}

/// 완료 요청 1건의 실행 통계.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CompletionStats {
    /// 실제로 프리필 계산한 토큰 수(캐시 복원 토큰 제외).
    pub prefill_toks: usize,
    /// 디코드 루프에서 확정·방출한 토큰 수(스톱 토큰 제외).
    pub decode_toks: usize,
    /// 레고 KV 캐시에서 복원한 토큰 수.
    pub cached_toks: usize,
    /// 프리필 처리량(tokens/s). 계산 토큰이 없으면 0.
    pub prefill_tps: f64,
    /// 디코드 처리량(tokens/s). 방출 토큰이 없으면 0.
    pub decode_tps: f64,
    /// 스트리밍 디코더가 완성한 최종 출력 문자열.
    pub output: String,
}

/// 모델별 실행 계획·세션 상태 쌍(정적 enum).
#[derive(Debug)]
enum ModelRuntime {
    Muse {
        plan: MuseExecutionPlan,
        state: MuseSessionState,
    },
    Mistral5Nano {
        plan: NanoExecutionPlan,
        state: NanoSessionState,
    },
}

/// 프롬프트 실행 세그먼트(복원 또는 계산).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SegmentKind {
    Restore,
    Compute,
}

/// 추론 파이프라인 오케스트레이터.
pub struct InferenceEngine {
    kind: ModelKind,
    weights: LoadedModel,
    runtime: ModelRuntime,
    backend: ExecutionBackend,
    pack_info: Option<LoadedPackInfo>,
    muse_gpu: Option<MuseGpuExecutor>,
    tokenizer: Tokenizer,
    template: ChatTemplate,
    lego: LegoKvCache,
    sampler: CoreSampler,
    verifier: SpeculativeVerifier,
    model_sampler: ContractSampler,
    max_new_tokens: usize,
    prefill_chunk_tokens: usize,
}

impl InferenceEngine {
    /// 모델 팩과 토크나이저로 엔진을 로드한다.
    ///
    /// 채팅 템플릿은 모델 아키텍처 기본값(Muse→`Muse`, Nano→`Mistral`)을 사용한다.
    pub fn load(
        kind: ModelKind,
        pack: &PackHeader,
        cfg: RuntimeConfig,
        tokenizer: Tokenizer,
    ) -> Result<Self> {
        let template = match kind {
            ModelKind::Muse => ChatTemplate::Muse,
            ModelKind::Mistral5Nano => ChatTemplate::Mistral,
        };
        Self::load_with_template(kind, pack, cfg, tokenizer, template)
    }

    /// 채팅 템플릿을 명시해 엔진을 로드한다.
    pub fn load_with_template(
        kind: ModelKind,
        pack: &PackHeader,
        cfg: RuntimeConfig,
        tokenizer: Tokenizer,
        template: ChatTemplate,
    ) -> Result<Self> {
        let (weights, runtime) = match kind {
            ModelKind::Muse => {
                let (weights, plan, state) = <MuseGlimmer as ModelArch>::load(pack, &cfg)?;
                (
                    LoadedModel::Muse(weights),
                    ModelRuntime::Muse { plan, state },
                )
            }
            ModelKind::Mistral5Nano => {
                let (weights, plan, state) = <Mistral5Nano as ModelArch>::load(pack, &cfg)?;
                (
                    LoadedModel::Mistral5Nano(weights),
                    ModelRuntime::Mistral5Nano { plan, state },
                )
            }
        };

        // 스톱 토큰이 토크나이저에 없으면 요청 시작 전에 실패한다.
        let _ = template.stop_token_ids(&tokenizer)?;

        // Muse는 CUDA 드라이버와 sm_86 cubin이 모두 준비되면 자동으로 GPU 경로를
        // 선택하고, 그 외 환경에서는 조용히 CPU 시뮬레이션으로 폴백한다.
        let (backend, muse_gpu) = if kind == ModelKind::Muse {
            match create_muse_gpu_executor() {
                Ok(executor) => (ExecutionBackend::CudaSm86, Some(executor)),
                Err(_) => (ExecutionBackend::CpuSim, None),
            }
        } else {
            (ExecutionBackend::CpuSim, None)
        };

        Ok(Self {
            kind,
            weights,
            runtime,
            backend,
            pack_info: None,
            muse_gpu,
            tokenizer,
            template,
            lego: LegoKvCache::new(),
            sampler: CoreSampler::new(SamplerConfig::default()),
            verifier: SpeculativeVerifier::new(SamplerConfig::default()),
            model_sampler: ContractSampler::default(),
            max_new_tokens: 16,
            prefill_chunk_tokens: 2048,
        })
    }

    /// 레고 KV 캐시를 교체한다(테스트·설정용).
    pub fn with_lego_cache(mut self, lego: LegoKvCache) -> Self {
        self.lego = lego;
        self
    }

    /// 채팅 템플릿을 교체하고 스톱 토큰 존재를 검증한다.
    pub fn with_chat_template(mut self, template: ChatTemplate) -> Result<Self> {
        let _ = template.stop_token_ids(&self.tokenizer)?;
        self.template = template;
        Ok(self)
    }

    /// 요청당 최대 신규 디코드 토큰 수를 설정한다(0이면 디코드 생략).
    pub fn with_max_new_tokens(mut self, max_new_tokens: usize) -> Self {
        self.max_new_tokens = max_new_tokens;
        self
    }

    /// 프리필 청크 크기를 설정한다(최소 1토큰).
    pub fn with_prefill_chunk_tokens(mut self, chunk_tokens: usize) -> Self {
        self.prefill_chunk_tokens = chunk_tokens.max(1);
        self
    }

    /// 로드된 모델 종류.
    pub fn kind(&self) -> ModelKind {
        self.kind
    }

    /// 실행 백엔드를 명시적으로 선택한다.
    ///
    /// `CudaSm86`을 요청했지만 CUDA 드라이버/cubin이 없거나 Muse가 아니면
    /// 안전하게 `CpuSim`으로 폴백한다. 실제 확정된 백엔드는 [`Self::backend`]로 확인한다.
    pub fn with_backend(mut self, requested: ExecutionBackend) -> Self {
        let cuda_ready = if requested == ExecutionBackend::CudaSm86 && self.kind == ModelKind::Muse
        {
            if self.muse_gpu.is_none() {
                self.muse_gpu = create_muse_gpu_executor().ok();
            }
            self.muse_gpu.is_some()
        } else {
            false
        };
        self.backend = select_backend(self.kind, requested, cuda_ready);
        if self.backend != ExecutionBackend::CudaSm86 {
            self.muse_gpu = None;
        }
        self
    }

    /// 열린 가중치 팩의 요약 메타데이터를 보관한다.
    pub fn with_pack_info(mut self, info: LoadedPackInfo) -> Self {
        self.pack_info = Some(info);
        self
    }

    /// 현재 확정된 실행 백엔드.
    pub fn backend(&self) -> ExecutionBackend {
        self.backend
    }

    /// 로드된 가중치 팩 요약 메타데이터(팩을 열지 않았으면 `None`).
    pub fn pack_info(&self) -> Option<&LoadedPackInfo> {
        self.pack_info.as_ref()
    }

    /// 로드된 가중치 핸들(정적 enum).
    pub fn weights(&self) -> &LoadedModel {
        &self.weights
    }

    /// 현재 샘플러 상태.
    pub fn sampler(&self) -> &CoreSampler {
        &self.sampler
    }

    /// 현재 투기적 검증기 상태.
    pub fn verifier(&self) -> &SpeculativeVerifier {
        &self.verifier
    }

    /// 현재 레고 KV 캐시.
    pub fn lego_cache(&self) -> &LegoKvCache {
        &self.lego
    }

    /// 로짓을 현재 샘플러 설정으로 샘플링한다.
    pub fn sample_logits(&mut self, logits: &mut [f32]) -> u32 {
        self.sampler.sample(logits)
    }

    /// 완료 요청을 실행하고 최종 통계를 반환한다(출력 스트림은 버림).
    pub fn run_completion(
        &mut self,
        messages: &[ChatMessage],
        sampler_cfg: SamplerConfig,
        allow_approx_lego: bool,
    ) -> Result<CompletionStats> {
        self.run_completion_with_callback(messages, sampler_cfg, allow_approx_lego, |_| {})
    }

    /// 스트리밍 콜백을 받아 완료 요청을 실행한다.
    pub fn run_completion_with_callback<F>(
        &mut self,
        messages: &[ChatMessage],
        sampler_cfg: SamplerConfig,
        allow_approx_lego: bool,
        mut on_text: F,
    ) -> Result<CompletionStats>
    where
        F: FnMut(&str),
    {
        // 1) 채팅 템플릿 포맷 → 토큰화.
        let prompt = self.template.format(messages)?;
        let prompt_tokens = self.tokenizer.encode(&prompt)?;
        if prompt_tokens.is_empty() {
            return Err(EngineError::InvalidConfig("빈 프롬프트".into()));
        }
        if prompt_tokens.len() > self.max_context() {
            return Err(EngineError::InvalidConfig(format!(
                "프롬프트 토큰 {} > max_context {}",
                prompt_tokens.len(),
                self.max_context()
            )));
        }

        // 요청별 세션 초기화 후 샘플러/검증기 설정 동기화.
        self.reset_model_session()?;
        self.sampler = CoreSampler::new(sampler_cfg);
        self.verifier = SpeculativeVerifier::new(sampler_cfg);
        self.model_sampler = ContractSampler {
            temperature_milli: temperature_milli(&sampler_cfg),
        };

        // 2) 레고 KV 매칭: Exact/Approx 복원·재계산 계획 수립.
        let plan = self.lego.match_prompt(&prompt_tokens, allow_approx_lego);
        let cached_toks = plan.restored_tokens();

        // 3) 프리필: 복원 세그먼트와 재계산 세그먼트를 위치 순으로 실행.
        let prefill_started = Instant::now();
        let mut prefill_toks = 0usize;
        let mut segments: Vec<(usize, usize, SegmentKind)> = Vec::new();
        for chunk in &plan.restored_chunks {
            if chunk.restore_range.start < chunk.restore_range.end {
                segments.push((
                    chunk.restore_range.start,
                    chunk.restore_range.end,
                    SegmentKind::Restore,
                ));
            }
        }
        for range in &plan.recompute_ranges {
            if range.start < range.end {
                segments.push((range.start, range.end, SegmentKind::Compute));
            }
        }
        segments.sort_by_key(|&(start, _, _)| start);

        let store_mode_for_session = if allow_approx_lego && plan.mode == CacheRestoreMode::Approx {
            CacheRestoreMode::Approx
        } else {
            CacheRestoreMode::Exact
        };

        for (start, end, kind) in segments {
            let slice = &prompt_tokens[start..end];
            match kind {
                SegmentKind::Restore => {
                    // 실제 모델은 try_restore_cache가 KV를 복원한다. 스텁(0 반환)은
                    // CPU 시뮬레이션에서 나머지 구간을 프리필로 전진시켜 상태를 맞춘다.
                    let restored = self.restore_cache_tokens(slice, plan.mode)?;
                    if restored < slice.len() {
                        let remaining = &slice[restored..];
                        self.forward_prefill(
                            remaining,
                            u32::try_from(start + restored).map_err(|_| {
                                EngineError::InvalidConfig("프리필 위치 오버플로".into())
                            })?,
                        )?;
                    }
                }
                SegmentKind::Compute => {
                    for (offset, chunk) in slice.chunks(self.prefill_chunk_tokens).enumerate() {
                        let chunk_start = start + offset * self.prefill_chunk_tokens;
                        self.forward_prefill(
                            chunk,
                            u32::try_from(chunk_start).map_err(|_| {
                                EngineError::InvalidConfig("프리필 위치 오버플로".into())
                            })?,
                        )?;
                        prefill_toks += chunk.len();
                    }
                }
            }
        }
        let prefill_secs = prefill_started.elapsed().as_secs_f64();

        // 4) 디코드 루프: 스텝 창 확정 → 스톱 검사 → UTF-8 스트리밍 방출.
        let stop_ids = self.template.stop_token_ids(&self.tokenizer)?;
        let mut decoder = Utf8StreamDecoder::new();
        let mut output = String::new();
        let mut decode_toks = 0usize;
        let decode_started = Instant::now();

        while decode_toks < self.max_new_tokens {
            if self.remaining_context() == 0 {
                break;
            }
            let window = self.step_decode_window()?;
            if window.tokens.is_empty() {
                break;
            }

            let mut hit_stop = false;
            for token in window.tokens {
                if stop_ids.contains(&token) {
                    hit_stop = true;
                    break;
                }
                let token_bytes = self.tokenizer.token_bytes(token, true)?;
                decode_toks += 1;
                if let Some(bytes) = token_bytes {
                    let piece = decoder.push(&bytes);
                    if !piece.is_empty() {
                        output.push_str(&piece);
                        on_text(&piece);
                    }
                }
                if decode_toks >= self.max_new_tokens {
                    break;
                }
            }
            if hit_stop {
                break;
            }
        }
        let tail = decoder.finish();
        if !tail.is_empty() {
            output.push_str(&tail);
            on_text(&tail);
        }
        let decode_secs = decode_started.elapsed().as_secs_f64();

        // 5) 프롬프트를 레고 KV 캐시에 저장한다.
        // Approx 복원 세션 결과는 Exact 풀을 오염시키지 않도록 Approx 풀에만 저장한다.
        self.lego
            .store_prompt(&prompt_tokens, store_mode_for_session);

        let prefill_tps = if prefill_toks > 0 {
            prefill_toks as f64 / prefill_secs.max(1e-9)
        } else {
            0.0
        };
        let decode_tps = if decode_toks > 0 {
            decode_toks as f64 / decode_secs.max(1e-9)
        } else {
            0.0
        };

        Ok(CompletionStats {
            prefill_toks,
            decode_toks,
            cached_toks,
            prefill_tps,
            decode_tps,
            output,
        })
    }

    /// `run_completion_with_callback` 별칭(스트리밍 강조).
    pub fn run_completion_streaming<F>(
        &mut self,
        messages: &[ChatMessage],
        sampler_cfg: SamplerConfig,
        allow_approx_lego: bool,
        on_text: F,
    ) -> Result<CompletionStats>
    where
        F: FnMut(&str),
    {
        self.run_completion_with_callback(messages, sampler_cfg, allow_approx_lego, on_text)
    }

    fn max_context(&self) -> usize {
        match &self.runtime {
            ModelRuntime::Muse { plan, .. } => plan.memory.max_context as usize,
            ModelRuntime::Mistral5Nano { plan, .. } => plan.memory.max_context as usize,
        }
    }

    fn remaining_context(&self) -> usize {
        let (committed, max_context) = match &self.runtime {
            ModelRuntime::Muse { plan, state } => (state.committed_kv_len, plan.memory.max_context),
            ModelRuntime::Mistral5Nano { plan, state } => {
                (state.committed_kv_len, plan.memory.max_context)
            }
        };
        max_context.saturating_sub(committed) as usize
    }

    fn forward_prefill(&mut self, tokens: &[u32], start_pos: u32) -> Result<()> {
        if self.kind == ModelKind::Muse && self.backend == ExecutionBackend::CudaSm86 {
            let Self {
                muse_gpu, runtime, ..
            } = self;
            return match (muse_gpu.as_ref(), runtime) {
                (Some(gpu), ModelRuntime::Muse { plan, state }) => {
                    Self::forward_muse_gpu_prefill(gpu, plan, state, tokens, start_pos)
                }
                _ => Err(EngineError::Gpu("Muse CUDA 실행기 누락".into())),
            };
        }
        let Self {
            weights, runtime, ..
        } = self;
        match (weights, runtime) {
            (LoadedModel::Muse(_), ModelRuntime::Muse { plan, state }) => {
                <MuseGlimmer as ModelArch>::forward_prefill_chunk(plan, state, tokens, start_pos)
            }
            (LoadedModel::Mistral5Nano(_), ModelRuntime::Mistral5Nano { plan, state }) => {
                <Mistral5Nano as ModelArch>::forward_prefill_chunk(plan, state, tokens, start_pos)
            }
            _ => Err(EngineError::InvalidConfig(
                "모델 가중치와 실행 계획 불일치".into(),
            )),
        }
    }

    fn restore_cache_tokens(&mut self, tokens: &[u32], mode: CacheRestoreMode) -> Result<usize> {
        let Self {
            weights, runtime, ..
        } = self;
        match (weights, runtime) {
            (LoadedModel::Muse(_), ModelRuntime::Muse { state, .. }) => {
                <MuseGlimmer as ModelArch>::try_restore_cache(tokens, mode, state)
            }
            (LoadedModel::Mistral5Nano(_), ModelRuntime::Mistral5Nano { state, .. }) => {
                <Mistral5Nano as ModelArch>::try_restore_cache(tokens, mode, state)
            }
            _ => Err(EngineError::InvalidConfig(
                "모델 가중치와 실행 계획 불일치".into(),
            )),
        }
    }

    fn step_decode_window(&mut self) -> Result<ds_core::CommittedWindow> {
        if self.kind == ModelKind::Muse && self.backend == ExecutionBackend::CudaSm86 {
            let position = match &self.runtime {
                ModelRuntime::Muse { state, .. } => state.committed_kv_len,
                _ => return Err(EngineError::Gpu("Muse CUDA 디코드 상태 불일치".into())),
            };
            validate_muse_gpu_layers(position)?;
        }
        let Self {
            weights,
            runtime,
            model_sampler,
            ..
        } = self;
        match (weights, runtime) {
            (LoadedModel::Muse(_), ModelRuntime::Muse { plan, state }) => {
                <MuseGlimmer as ModelArch>::step_decode_window(plan, state, model_sampler)
            }
            (LoadedModel::Mistral5Nano(_), ModelRuntime::Mistral5Nano { plan, state }) => {
                <Mistral5Nano as ModelArch>::step_decode_window(plan, state, model_sampler)
            }
            _ => Err(EngineError::InvalidConfig(
                "모델 가중치와 실행 계획 불일치".into(),
            )),
        }
    }

    fn forward_muse_gpu_prefill(
        gpu: &MuseGpuExecutor,
        plan: &MuseExecutionPlan,
        state: &mut MuseSessionState,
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
        let session = gpu
            .open_session()
            .map_err(|err| EngineError::Gpu(format!("Muse GPU 세션 열기 실패: {err}")))?;
        validate_muse_gpu_layers(end.saturating_sub(1) as u32)?;
        session
            .synchronize()
            .map_err(|err| EngineError::Gpu(format!("Muse GPU 스트림 동기화 실패: {err}")))?;
        state.committed_kv_len = end as u32;
        Ok(())
    }

    fn reset_model_session(&mut self) -> Result<()> {
        let Self {
            weights, runtime, ..
        } = self;
        match (weights, runtime) {
            (LoadedModel::Muse(_), ModelRuntime::Muse { state, .. }) => {
                <MuseGlimmer as ModelArch>::reset_session(state)
            }
            (LoadedModel::Mistral5Nano(_), ModelRuntime::Mistral5Nano { state, .. }) => {
                <Mistral5Nano as ModelArch>::reset_session(state)
            }
            _ => Err(EngineError::InvalidConfig(
                "모델 가중치와 실행 계획 불일치".into(),
            )),
        }
    }
}

/// 요청 백엔드와 GPU 가용성을 기준으로 실제 실행 백엔드를 확정한다.
fn select_backend(
    kind: ModelKind,
    requested: ExecutionBackend,
    cuda_ready: bool,
) -> ExecutionBackend {
    if kind == ModelKind::Muse && requested == ExecutionBackend::CudaSm86 && cuda_ready {
        ExecutionBackend::CudaSm86
    } else {
        ExecutionBackend::CpuSim
    }
}

/// CUDA 드라이버와 sm_86 cubin이 모두 가용한지 확인한다.
pub fn muse_gpu_available() -> bool {
    create_muse_gpu_executor().is_ok()
}

fn create_muse_gpu_executor() -> std::result::Result<MuseGpuExecutor, MuseExecError> {
    let registry = ds_cuda::load_default_registry()?;
    let arena = GenerationArena::new(ArenaConfig::default());
    let executor = MuseGpuExecutor::new(registry, arena)?;
    // cubin/모듈이 실제로 로드되는지 세션을 열어 확인하고 즉시 정리한다.
    let session = executor.open_session()?;
    session.synchronize()?;
    drop(session);
    Ok(executor)
}

fn validate_muse_gpu_layers(position: u32) -> Result<()> {
    let meta = StepMeta::single(position);
    for layer in 0..MUSE_NUM_LAYERS {
        let plan = MuseLayerPlan::from_index(layer);
        let trace = plan
            .dispatch_trace(&meta)
            .map_err(|err| EngineError::Gpu(format!("Muse GPU 트레이스 생성 실패: {err}")))?;
        trace
            .validate()
            .map_err(|err| EngineError::Gpu(format!("Muse GPU 트레이스 검증 실패: {err}")))?;
    }
    Ok(())
}

fn temperature_milli(cfg: &SamplerConfig) -> u32 {
    if cfg.is_greedy() {
        return 0;
    }
    let scaled = f64::from(cfg.temperature) * 1000.0;
    scaled.round().clamp(0.0, f64::from(u32::MAX)) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_header(arch: &str) -> PackHeader {
        PackHeader {
            magic: *b"BASALTMF",
            format_version: 1,
            arch: arch.to_string(),
            sha256: [0xAB; 32],
        }
    }

    fn cfg_small() -> RuntimeConfig {
        RuntimeConfig {
            max_context: 128,
            kv_resident: 64,
        }
    }

    /// 스톱/템플릿 특수 토큰과 기본 ASCII 문자를 가진 테스트 토크나이저.
    /// 토큰 ID 0은 평문 `"x"`이므로 모델 스텁의 확정 토큰 0이 `"x"`로 디코드된다.
    fn test_tokenizer() -> Tokenizer {
        let json_text = r#"{
            "model": {
                "type": "BPE",
                "vocab": {
                    "x": 0, "h": 10, "i": 11, " ": 12, "\n": 13
                },
                "merges": []
            },
            "added_tokens": [
                {"id": 1, "content": "<s>", "special": true},
                {"id": 2, "content": "</s>", "special": true},
                {"id": 3, "content": "[INST]", "special": true},
                {"id": 4, "content": "[/INST]", "special": true},
                {"id": 5, "content": "[SYSTEM_PROMPT]", "special": true},
                {"id": 6, "content": "[/SYSTEM_PROMPT]", "special": true},
                {"id": 7, "content": "<|im_start|>", "special": true},
                {"id": 8, "content": "<|im_end|>", "special": true},
                {"id": 9, "content": "<|endoftext|>", "special": true}
            ]
        }"#;
        Tokenizer::from_json_str(json_text).expect("테스트 토크나이저 파싱")
    }

    #[test]
    fn muse_e2e_exact_cache_hit_on_second_run() {
        let pack = pack_header("Muse");
        let mut engine =
            InferenceEngine::load(ModelKind::Muse, &pack, cfg_small(), test_tokenizer())
                .expect("Muse 엔진 로드")
                .with_max_new_tokens(4);
        assert!(matches!(engine.weights(), LoadedModel::Muse(_)));
        assert_eq!(engine.kind(), ModelKind::Muse);

        let messages = vec![ChatMessage::user("hi")];
        let cfg = SamplerConfig::greedy();

        let mut streamed = String::new();
        let first = engine
            .run_completion_with_callback(&messages, cfg, false, |piece| {
                streamed.push_str(piece);
            })
            .expect("1회차 완료");
        assert!(first.prefill_toks > 0);
        assert_eq!(first.cached_toks, 0);
        assert_eq!(first.decode_toks, 4);
        assert_eq!(first.output, "xxxx");
        assert_eq!(streamed, first.output);
        assert!(first.prefill_tps.is_finite());
        assert!(first.decode_tps.is_finite() && first.decode_tps > 0.0);
        assert_eq!(engine.sampler().config, cfg);
        assert_eq!(engine.verifier().config, cfg);

        let second = engine
            .run_completion(&messages, cfg, false)
            .expect("2회차 완료");
        assert!(
            second.cached_toks > 0,
            "Exact 캐시 히트 시 cached_toks가 0보다 커야 함"
        );
        assert_eq!(second.cached_toks, first.prefill_toks);
        assert_eq!(second.prefill_toks, 0);
        assert_eq!(second.decode_toks, 4);
        assert_eq!(second.output, "xxxx");

        // 샘플러/검증기 헬퍼 연동 확인.
        let mut logits = vec![0.1, 0.9, 0.2];
        assert_eq!(engine.sample_logits(&mut logits), 1);
    }

    #[test]
    fn nano_e2e_static_dispatch_and_exact_cache_hit() {
        let pack = pack_header("Mistral5Nano");
        let mut engine = InferenceEngine::load(
            ModelKind::Mistral5Nano,
            &pack,
            cfg_small(),
            test_tokenizer(),
        )
        .expect("Nano 엔진 로드")
        .with_max_new_tokens(3)
        .with_prefill_chunk_tokens(2);
        assert!(matches!(engine.weights(), LoadedModel::Mistral5Nano(_)));
        assert_eq!(engine.kind(), ModelKind::Mistral5Nano);

        let messages = vec![ChatMessage::user("hi")];
        let cfg = SamplerConfig {
            temperature: 0.7,
            top_k: 16,
            top_p: 0.9,
            seed: 42,
        };

        let mut streamed = String::new();
        let first = engine
            .run_completion_streaming(&messages, cfg, false, |piece| {
                streamed.push_str(piece);
            })
            .expect("1회차 완료");
        assert!(first.prefill_toks > 0);
        assert_eq!(first.cached_toks, 0);
        assert_eq!(first.decode_toks, 3);
        assert_eq!(first.output, "xxx");
        assert_eq!(streamed, first.output);
        assert_eq!(engine.sampler().config, cfg);
        assert_eq!(engine.verifier().config, cfg);

        let second = engine
            .run_completion(&messages, cfg, false)
            .expect("2회차 완료");
        assert!(second.cached_toks > 0);
        assert_eq!(second.cached_toks, first.prefill_toks);
        assert_eq!(second.prefill_toks, 0);
        assert_eq!(second.decode_toks, 3);
        assert_eq!(second.output, "xxx");
    }

    #[test]
    fn max_new_tokens_zero_skips_decode_and_still_stores_prompt() {
        let pack = pack_header("Muse");
        let mut engine =
            InferenceEngine::load(ModelKind::Muse, &pack, cfg_small(), test_tokenizer())
                .expect("Muse 엔진 로드")
                .with_max_new_tokens(0);
        let messages = vec![ChatMessage::user("hi")];
        let stats = engine
            .run_completion(&messages, SamplerConfig::greedy(), false)
            .expect("완료");
        assert_eq!(stats.decode_toks, 0);
        assert_eq!(stats.decode_tps, 0.0);
        assert!(stats.prefill_toks > 0);
        assert_eq!(stats.output, "");

        let cached = engine
            .run_completion(&messages, SamplerConfig::greedy(), false)
            .expect("캐시 히트 완료");
        assert!(cached.cached_toks > 0);
        assert_eq!(cached.prefill_toks, 0);
    }

    #[test]
    fn backend_selection_requires_muse_and_ready_cuda() {
        assert_eq!(
            select_backend(ModelKind::Muse, ExecutionBackend::CudaSm86, true),
            ExecutionBackend::CudaSm86
        );
        assert_eq!(
            select_backend(ModelKind::Muse, ExecutionBackend::CudaSm86, false),
            ExecutionBackend::CpuSim
        );
        assert_eq!(
            select_backend(ModelKind::Muse, ExecutionBackend::CpuSim, true),
            ExecutionBackend::CpuSim
        );
        assert_eq!(
            select_backend(ModelKind::Mistral5Nano, ExecutionBackend::CudaSm86, true),
            ExecutionBackend::CpuSim
        );
    }

    #[test]
    fn explicit_cuda_request_and_cpu_override_are_safe() {
        let pack = pack_header("Muse");
        let messages = vec![ChatMessage::user("hi")];

        let mut cpu_engine =
            InferenceEngine::load(ModelKind::Muse, &pack, cfg_small(), test_tokenizer())
                .expect("Muse 엔진 로드")
                .with_backend(ExecutionBackend::CpuSim)
                .with_max_new_tokens(1);
        assert_eq!(cpu_engine.backend(), ExecutionBackend::CpuSim);
        let stats = cpu_engine
            .run_completion(&messages, SamplerConfig::greedy(), false)
            .expect("CPU 오버라이드 완료");
        assert_eq!(stats.decode_toks, 1);

        let requested = if muse_gpu_available() {
            ExecutionBackend::CudaSm86
        } else {
            ExecutionBackend::CpuSim
        };
        let mut engine =
            InferenceEngine::load(ModelKind::Muse, &pack, cfg_small(), test_tokenizer())
                .expect("Muse 엔진 로드")
                .with_backend(ExecutionBackend::CudaSm86)
                .with_max_new_tokens(1);
        assert_eq!(engine.backend(), requested);
        let stats = engine
            .run_completion(&messages, SamplerConfig::greedy(), false)
            .expect("요청 백엔드(또는 CPU 폴백) 완료");
        assert_eq!(stats.decode_toks, 1);
    }

    #[test]
    fn nano_never_selects_cuda_backend() {
        let pack = pack_header("Mistral5Nano");
        let engine = InferenceEngine::load(
            ModelKind::Mistral5Nano,
            &pack,
            cfg_small(),
            test_tokenizer(),
        )
        .expect("Nano 엔진 로드")
        .with_backend(ExecutionBackend::CudaSm86);
        assert_eq!(engine.backend(), ExecutionBackend::CpuSim);
    }
}
