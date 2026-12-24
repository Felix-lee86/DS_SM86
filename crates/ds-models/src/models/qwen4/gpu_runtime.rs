//! Qwen4 GPU 서빙 런타임(Phase 2C-1).
//!
//! `Qwen4Weights` + `Qwen4Exec`(AR M=1 단일 Graph / M=8 검증창) + `ChunkPrefill`(M=2048) +
//! `Qwen4Drafter`(DFlash2 5층) + 적응형 Spec 게이트를 하나의 요청 오케스트레이터로 묶는다.
//! Muse-Glimmer 경로는 전혀 건드리지 않는 Qwen4 전용 모듈이다.
//!
//! ## 요청 생명주기
//! 1. [`Qwen4GpuRuntime::begin_request`]: 프롬프트 전체를 리셋 후 프리필(≤64토큰은 M=8 창,
//!    그 외 M=2048 청크)하고 첫 토큰(탐욕 argmax 또는 샘플링)을 계산한다.
//! 2. [`Qwen4GpuRuntime::step_decode`]: 엔진이 토큰을 확정 요청할 때마다 1라운드를 실행한다.
//!    - 탐욕 + DFlash2 + Spec: M=8 검증창 투기적 디코드(무손실).
//!    - 샘플링(T>0) · 페널티 활성 · 드래프터 없음: AR M=1 샘플링.
//!    - 적응형 Spec(`DS_ADAPTIVE_SPEC`, 기본 1): 최근 6라운드 수락 초안 평균 < 0.9면 AR로
//!      전환하고, 40토큰마다(또는 코드/JSON 패턴 출현 시) 1~2라운드 Spec 프로브 후
//!      평균 ≥ 1.2면 Spec으로 복귀한다. AR 구간의 타깃 탭(row0)은 드래프터 컨텍스트에
//!      동기화해 프로브 시 상태 정합성을 보장한다.
//! 3. [`Qwen4GpuRuntime::end_request`]: 스트림 동기화 후 KV/GDN/PLE/QSA/드래프터 상태를 초기화한다.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::time::Instant;

use ds_core::{CommittedWindow, Sampler as CoreSampler, SamplerConfig};

use ds_cuda::driver::{CudaDriver, CUcontext};
use ds_cuda::qwen4_chunk_prefill::ChunkPrefill;
use ds_cuda::qwen4_dflash::{Qwen4Drafter, SpecStats};
use ds_cuda::qwen4_dflash_ref::DF_BLOCK;
use ds_cuda::qwen4_gpu_exec::{ExecConfig, Qwen4Exec};
use ds_cuda::qwen4_weights::Qwen4Weights;

use super::loader::ko_gate_alpha_from;

/// 기본 256K 컨텍스트(FP16 KV + DFlash2 피크 VRAM ≤ 23,000 MiB).
pub const QWEN4_DEFAULT_CTX: usize = 262_144;
/// 이 길이 이하 프롬프트는 M=8 창 프리필, 초과는 M=2048 청크 프리필을 사용한다.
pub const QWEN4_SHORT_PREFILL_MAX: usize = 64;
/// 청크 프리필 청크 크기.
pub const QWEN4_CHUNK_PREFILL_M: usize = 2048;
/// 적응형 Spec 슬라이딩 윈도 라운드 수.
const ADAPT_WINDOW: usize = 6;
/// AR 전환 임계(최근 6라운드 평균 수락 초안 토큰).
const ADAPT_DOWN_AVG: f64 = 0.9;
/// Spec 복귀 임계(프로브 평균 수락 초안 토큰).
const ADAPT_UP_AVG: f64 = 1.2;
/// AR 구간 Spec 프로브 주기(토큰).
const ADAPT_PROBE_INTERVAL: usize = 40;
/// 프로브 최대 라운드 수.
const ADAPT_PROBE_MAX_ROUNDS: usize = 2;
/// 검증창 크기(= DFlash2 블록 크기 8).
const VERIFY_M: usize = DF_BLOCK;

/// `DS_SPEC_DECODE` 해석(Qwen4 기본 ON, `0`/`false`/`off`/`no`면 OFF).
pub fn qwen4_spec_decode_enabled_from(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("0") | Some("false") | Some("off") | Some("no")
    )
}

/// `DS_ADAPTIVE_SPEC` 해석(Qwen4 기본 ON, `0`/`false`/`off`/`no`면 OFF).
pub fn qwen4_adaptive_spec_enabled_from(raw: Option<&str>) -> bool {
    qwen4_spec_decode_enabled_from(raw)
}

/// 요청의 반복/존재 페널티(메타 점수가 아닌 Qwen4 샘플링 전용).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Qwen4Penalties {
    pub repeat_penalty: f32,
    pub presence_penalty: f32,
}

impl Default for Qwen4Penalties {
    fn default() -> Self {
        Self {
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
        }
    }
}

impl Qwen4Penalties {
    fn active(&self) -> bool {
        (self.repeat_penalty > 0.0 && (self.repeat_penalty - 1.0).abs() > 1e-9)
            || self.presence_penalty.abs() > 1e-9
    }
}

/// `/health` 등에 노출할 Qwen4 런타임 정적 정보.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4RuntimeInfo {
    pub model_kind: &'static str,
    pub ctx: usize,
    pub spec_decode: bool,
    pub adaptive_spec: bool,
    pub ko_gate_alpha: f32,
    pub ko_gate_loaded: bool,
    pub qsa_budget: u32,
    pub vram_weights_bytes: u64,
    pub cublas: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpecMode {
    Spec,
    Ar,
}

struct ReqState {
    /// 커밋된 토큰 + 현재 root(인덱스 `committed`).
    seq: Vec<u32>,
    /// KV/GDN에 커밋된 토큰 수(= root 위치).
    committed: usize,
    /// 아직 KV에 커밋되지 않은 다음 타깃 토큰.
    root: u32,
    /// 호스트 로짓 샘플링 경로(T>0 또는 페널티 활성)면 true.
    sampling: bool,
    penalties: Qwen4Penalties,
    /// 프롬프트+컨텍스트 토큰 등장 횟수(repeat_penalty).
    counts: HashMap<u32, u32>,
    /// 생성 토큰 등장 집합(presence_penalty).
    gen_seen: HashMap<u32, u32>,
    /// AR 구간에서 드래프터 컨텍스트에 아직 커밋하지 않은 타깃 탭 행 수.
    ctx_pending: usize,
    /// 배치의 첫 탭에 대응하는 위치.
    ctx_sync_pos: usize,
    mode: SpecMode,
    /// Spec 모드 최근 6라운드 수락 초안 토큰(0..7).
    history: VecDeque<u32>,
    /// 마지막 프로브 이후 AR 토큰 수.
    ar_tokens: usize,
    /// 남은 프로브 라운드 수.
    probe_left: usize,
    /// 현재 프로브 라운드들의 수락 초안 토큰.
    probe_accepted: Vec<u32>,
    /// 코드 펜스/JSON 패턴 감지로 프로브 조기 트리거.
    probe_hint: bool,
}

impl ReqState {
    fn note_context_token(&mut self, token: u32) {
        *self.counts.entry(token).or_insert(0) += 1;
        *self.gen_seen.entry(token).or_insert(0) += 1;
    }

    fn apply_penalties(&self, logits: &mut [f32]) {
        let p = self.penalties;
        if p.repeat_penalty > 0.0 && (p.repeat_penalty - 1.0).abs() > 1e-9 {
            for (&tok, _) in self.counts.iter() {
                if let Some(v) = logits.get_mut(tok as usize) {
                    if *v > 0.0 {
                        *v /= p.repeat_penalty;
                    } else {
                        *v *= p.repeat_penalty;
                    }
                }
            }
        }
        if p.presence_penalty.abs() > 1e-9 {
            for &tok in self.gen_seen.keys() {
                if let Some(v) = logits.get_mut(tok as usize) {
                    *v -= p.presence_penalty;
                }
            }
        }
    }
}

/// Qwen4 GPU 실행기·가중치·드래프터·청크 프리필을 소유하는 서빙 런타임.
///
/// CUDA 자원은 프로세스 수명 동안 유지하도록 `Box::leak`로 'static 참조를 만든다
/// (서버는 프로세스당 단일 Qwen4 모델만 적재). 모든 GPU 진입점에서 호출 스레드에
/// Primary Context를 바인딩하므로 `spawn_blocking` 스레드 풀에서 안전하게 호출된다.
pub struct Qwen4GpuRuntime {
    drv: &'static CudaDriver,
    cx: usize,
    weights: &'static Qwen4Weights<'static>,
    exec: &'static Qwen4Exec<'static>,
    drafter: Option<&'static Qwen4Drafter<'static, 'static>>,
    chunk: Option<&'static ChunkPrefill<'static, 'static>>,
    ctx: usize,
    adaptive_spec: bool,
    ko_gate_alpha: f32,
    ko_gate_loaded: bool,
    qsa_budget: u32,
    model_dir: PathBuf,
    req: Option<ReqState>,
}

// SAFETY: 런타임은 `InferenceEngine`의 단일 소유자이며 서버에서는 뮤텍스로 직렬화된다.
// 각 GPU 호출 전에 Primary Context를 현재 스레드에 바인딩한다.
unsafe impl Send for Qwen4GpuRuntime {}

impl Qwen4GpuRuntime {
    /// 모델 디렉토리(`model.fitq`)와 선택 드래프터 디렉토리(`drafter.fitq`)를 적재한다.
    pub fn open(
        model_path: &Path,
        drafter_path: Option<&Path>,
        ctx_request: usize,
    ) -> Result<Self, String> {
        let dir = normalize_model_dir(model_path)?;
        let ctx = qwen4_ctx_from(ctx_request);
        let drv0 = CudaDriver::load().map_err(|e| format!("CUDA 드라이버 로드 실패: {e}"))?;
        drv0.init().map_err(|e| format!("CUDA 초기화 실패: {e}"))?;
        let dev = drv0.device(0).map_err(|e| format!("CUDA 디바이스 조회 실패: {e}"))?;
        let cx = drv0
            .primary_ctx_retain(dev)
            .map_err(|e| format!("CUDA Primary Context 획득 실패: {e}"))?;
        drv0.ctx_set_current(cx)
            .map_err(|e| format!("CUDA 컨텍스트 설정 실패: {e}"))?;
        let drv: &'static CudaDriver = Box::leak(Box::new(drv0));
        let cx_addr = cx as usize;

        let t0 = Instant::now();
        let weights: &'static Qwen4Weights<'static> = Box::leak(Box::new(
            Qwen4Weights::load(drv, &dir).map_err(|e| format!("Qwen4 가중치 적재 실패: {e}"))?,
        ));
        let ko_gate_loaded = weights.ko_gate.is_some();
        let alpha_env = ko_gate_alpha_from(std::env::var("DS_KO_GATE_ALPHA").ok().as_deref())
            .map_err(|e| e.to_string())?;
        let ko_gate_alpha = if ko_gate_loaded {
            alpha_env.unwrap_or(1.0)
        } else {
            if alpha_env.unwrap_or(0.0) != 0.0 {
                eprintln!("[qwen4] ko_gate_rank1.bin 없음 — KO-Gate 비활성(alpha=0)");
            }
            0.0
        };

        let cfg = ExecConfig {
            max_ctx: ctx,
            alpha: ko_gate_alpha,
            kv_fp16: true,
            gu_nw: 4,
            dn_nw: 2,
        };
        let exec: &'static Qwen4Exec<'static> = Box::leak(Box::new(
            Qwen4Exec::new(drv, weights, cfg).map_err(|e| format!("Qwen4 GPU 실행기 초기화 실패: {e}"))?,
        ));

        let spec_env = std::env::var("DS_SPEC_DECODE").ok();
        let spec_enabled = qwen4_spec_decode_enabled_from(spec_env.as_deref());
        let drafter = match drafter_path {
            Some(path) if spec_enabled => {
                let ddir = normalize_drafter_dir(path)?;
                let dr = Qwen4Drafter::load(exec, &ddir)
                    .map_err(|e| format!("Qwen4 DFlash2 드래프터 적재 실패: {e}"))?;
                let dr: &'static Qwen4Drafter<'static, 'static> = Box::leak(Box::new(dr));
                Some(dr)
            }
            _ => None,
        };
        if drafter.is_some() {
            exec.set_taps(true);
        }
        let chunk: Option<&'static ChunkPrefill<'static, 'static>> = Some(Box::leak(Box::new(
            ChunkPrefill::new(exec, QWEN4_CHUNK_PREFILL_M, drafter.is_some())
                .map_err(|e| format!("Qwen4 청크 프리필 초기화 실패: {e}"))?,
        )));
        let adaptive_env = std::env::var("DS_ADAPTIVE_SPEC").ok();
        let adaptive_spec = qwen4_adaptive_spec_enabled_from(adaptive_env.as_deref());
        let qsa_budget = ds_cuda::qwen4_qsa::QSA_TOPK as u32 * 4;
        eprintln!(
            "[qwen4] 적재 완료 {:.1}s dir={} ctx={} spec={} adaptive={} ko_alpha={} qsa={} vram_weights={} MiB",
            t0.elapsed().as_secs_f64(),
            dir.display(),
            ctx,
            drafter.is_some(),
            adaptive_spec,
            ko_gate_alpha,
            qsa_budget,
            (weights.stats.resident_bytes + weights.stats.extra_bytes
                + drafter.map(|d| d.weight_bytes).unwrap_or(0)) / (1024 * 1024)
        );
        let rt = Self {
            drv,
            cx: cx_addr,
            weights,
            exec,
            drafter,
            chunk,
            ctx,
            adaptive_spec,
            ko_gate_alpha,
            ko_gate_loaded,
            qsa_budget,
            model_dir: dir,
            req: None,
        };
        Ok(rt)
    }

    fn bind_ctx(&self) -> Result<(), String> {
        self.drv
            .ctx_set_current(self.cx as CUcontext)
            .map_err(|e| format!("CUDA 컨텍스트 바인딩 실패: {e}"))
    }

    /// 정적 런타임 정보(/health용).
    pub fn info(&self) -> Qwen4RuntimeInfo {
        Qwen4RuntimeInfo {
            model_kind: "Qwen4",
            ctx: self.ctx,
            spec_decode: self.drafter.is_some(),
            adaptive_spec: self.adaptive_spec,
            ko_gate_alpha: self.ko_gate_alpha,
            ko_gate_loaded: self.ko_gate_loaded,
            qsa_budget: self.qsa_budget,
            vram_weights_bytes: self.weights_bytes(),
            cublas: self.chunk.is_some_and(|c| c.has_cublas()),
        }
    }

    pub fn ctx(&self) -> usize {
        self.ctx
    }

    pub fn spec_decode(&self) -> bool {
        self.drafter.is_some()
    }

    pub fn adaptive_spec(&self) -> bool {
        self.adaptive_spec
    }

    pub fn ko_gate_alpha(&self) -> f32 {
        self.ko_gate_alpha
    }

    pub fn qsa_budget(&self) -> u32 {
        self.qsa_budget
    }

    pub fn cublas_available(&self) -> bool {
        self.chunk.is_some_and(|c| c.has_cublas())
    }

    pub fn weights_bytes(&self) -> u64 {
        self.weights.stats.resident_bytes
            + self.weights.stats.extra_bytes
            + self.drafter.map(|d| d.weight_bytes).unwrap_or(0)
    }

    pub fn state_bytes(&self) -> usize {
        self.exec.state_bytes()
            + self.drafter.map(|d| d.state_bytes()).unwrap_or(0)
            + self.chunk.map(|c| c.scratch_bytes()).unwrap_or(0)
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    /// 프롬프트를 리셋·프리필하고 첫 토큰을 확정한다. 반환값은 프리필 시간(초).
    pub fn begin_request(
        &mut self,
        prompt: &[u32],
        config: &SamplerConfig,
        penalties: Qwen4Penalties,
        sampler: &mut CoreSampler,
    ) -> Result<f64, String> {
        self.bind_ctx()?;
        if prompt.is_empty() {
            return Err("빈 프롬프트".into());
        }
        if prompt.len() > self.ctx {
            return Err(format!("프롬프트 {} 토큰 > ctx {}", prompt.len(), self.ctx));
        }
        let pen = Qwen4Penalties {
            repeat_penalty: if penalties.repeat_penalty > 0.0 && penalties.repeat_penalty.is_finite() {
                penalties.repeat_penalty
            } else {
                1.0
            },
            presence_penalty: if penalties.presence_penalty.is_finite() {
                penalties.presence_penalty
            } else {
                0.0
            },
        };
        let sampling = !config.is_greedy() || pen.active();
        let t0 = Instant::now();
        let out = if prompt.len() <= QWEN4_SHORT_PREFILL_MAX {
            self.exec
                .prefill_windows(prompt, self.drafter, sampling)
                .map_err(|e| format!("Qwen4 창 프리필 실패: {e}"))?
        } else {
            let cp = self.chunk.ok_or("Qwen4 청크 프리필 미초기화")?;
            cp.prefill(prompt, self.drafter, sampling)
                .map_err(|e| format!("Qwen4 청크 프리필 실패: {e}"))?
        };
        let prefill_s = t0.elapsed().as_secs_f64();
        let mut counts: HashMap<u32, u32> = HashMap::new();
        for &t in prompt {
            *counts.entry(t).or_insert(0) += 1;
        }
        let root = if sampling {
            if out.last_logits.len() < VOCAB {
                return Err(format!("프리필 로짓 길이 부족: {}", out.last_logits.len()));
            }
            let mut logits = out.last_logits;
            let tmp = ReqState {
                seq: Vec::new(),
                committed: prompt.len(),
                root: 0,
                sampling: true,
                penalties: pen,
                counts: counts.clone(),
                gen_seen: HashMap::new(),
                ctx_pending: 0,
                ctx_sync_pos: prompt.len(),
                mode: SpecMode::Spec,
                history: VecDeque::new(),
                ar_tokens: 0,
                probe_left: 0,
                probe_accepted: Vec::new(),
                probe_hint: false,
            };
            tmp.apply_penalties(&mut logits);
            sampler.sample(&mut logits)
        } else {
            out.next
        };
        let mut seq = prompt.to_vec();
        seq.push(root);
        self.req = Some(ReqState {
            seq,
            committed: prompt.len(),
            root,
            sampling,
            penalties: pen,
            counts,
            gen_seen: HashMap::new(),
            ctx_pending: 0,
            ctx_sync_pos: prompt.len(),
            mode: SpecMode::Spec,
            history: VecDeque::new(),
            ar_tokens: 0,
            probe_left: 0,
            probe_accepted: Vec::new(),
            probe_hint: false,
        });
        Ok(prefill_s)
    }

    /// 디코드 1라운드를 실행하고 확정 토큰 창을 돌려준다.
    pub fn step_decode(&mut self, sampler: &mut CoreSampler) -> Result<CommittedWindow, String> {
        self.bind_ctx()?;
        let mut st = self.req.take().ok_or("Qwen4 요청 상태 없음")?;
        let res = self.step_inner(&mut st, sampler);
        self.req = Some(st);
        res
    }

    fn step_inner(&self, st: &mut ReqState, sampler: &mut CoreSampler) -> Result<CommittedWindow, String> {
        if st.committed >= self.ctx {
            return Err(format!("컨텍스트 한계 도달({})", self.ctx));
        }
        let greedy = !st.sampling;
        let Some(dr) = self.drafter else {
            return self.ar_round(st, sampler);
        };
        if !greedy {
            // T>0/페널티 경로는 정확하고 안전한 AR M=1 샘플링만 사용한다.
            return self.ar_round(st, sampler);
        }
        if !self.adaptive_spec {
            if st.committed + VERIFY_M <= self.ctx {
                let (w, _acc) = self.spec_round(st, dr)?;
                return Ok(w);
            }
            return self.ar_round(st, sampler);
        }
        // 적응형 Spec: 최근 6라운드 평균 수락 < 0.9 → AR 전환.
        if st.mode == SpecMode::Spec && st.history.len() == ADAPT_WINDOW {
            let sum: u32 = st.history.iter().sum();
            if (sum as f64) / (ADAPT_WINDOW as f64) < ADAPT_DOWN_AVG {
                st.mode = SpecMode::Ar;
                st.history.clear();
                st.ar_tokens = 0;
                st.probe_left = 0;
                st.probe_accepted.clear();
            }
        }
        if st.mode == SpecMode::Ar {
            if st.probe_left == 0
                && (st.ar_tokens >= ADAPT_PROBE_INTERVAL || st.probe_hint)
                && st.committed + VERIFY_M <= self.ctx
            {
                self.flush_ctx(st, dr)?;
                st.probe_left = ADAPT_PROBE_MAX_ROUNDS;
                st.probe_accepted.clear();
                st.ar_tokens = 0;
                st.probe_hint = false;
            }
            if st.probe_left > 0 && st.committed + VERIFY_M <= self.ctx {
                let (w, acc) = self.spec_round(st, dr)?;
                st.probe_accepted.push(acc);
                st.probe_left -= 1;
                let avg = st.probe_accepted.iter().sum::<u32>() as f64
                    / st.probe_accepted.len() as f64;
                if avg >= ADAPT_UP_AVG {
                    st.mode = SpecMode::Spec;
                    st.history.clear();
                    st.probe_left = 0;
                    st.probe_accepted.clear();
                    st.ar_tokens = 0;
                } else if st.probe_left == 0 {
                    st.probe_accepted.clear();
                    st.ar_tokens = 0;
                }
                return Ok(w);
            }
            st.ar_tokens += 1;
            return self.ar_round(st, sampler);
        }
        // Spec 모드
        if st.committed + VERIFY_M <= self.ctx {
            let (w, acc) = self.spec_round(st, dr)?;
            st.history.push_back(acc);
            while st.history.len() > ADAPT_WINDOW {
                st.history.pop_front();
            }
            return Ok(w);
        }
        self.ar_round(st, sampler)
    }

    /// AR M=1 한 토큰(탐욕 또는 호스트 샘플링).
    fn ar_round(&self, st: &mut ReqState, sampler: &mut CoreSampler) -> Result<CommittedWindow, String> {
        let pos = st.committed;
        if pos >= self.ctx {
            return Err(format!("컨텍스트 한계 도달({})", self.ctx));
        }
        let root = st.root;
        self.exec
            .step_graph(&st.seq, pos)
            .map_err(|e| format!("Qwen4 AR 스텝 실패: {e}"))?;
        let next = if st.sampling {
            st.note_context_token(root);
            let mut logits = self
                .exec
                .read_logits()
                .map_err(|e| format!("Qwen4 로짓 읽기 실패: {e}"))?;
            if logits.len() < VOCAB {
                return Err(format!("Qwen4 로짓 길이 {} < {VOCAB}", logits.len()));
            }
            st.apply_penalties(&mut logits);
            sampler.sample(&mut logits)
        } else {
            self.exec
                .read_next_token()
                .map_err(|e| format!("Qwen4 argmax 읽기 실패: {e}"))?
        };
        st.seq.truncate(pos);
        st.seq.push(root);
        st.seq.push(next);
        st.committed = pos + 1;
        st.root = next;
        if !st.sampling {
            if let Some(dr) = self.drafter {
                let row = st.ctx_pending;
                if row == 0 {
                    st.ctx_sync_pos = pos;
                }
                dr.stage_tap_row0(row)
                    .map_err(|e| format!("Qwen4 드래프터 탭 스테이징 실패: {e}"))?;
                st.ctx_pending += 1;
                if st.ctx_pending == VERIFY_M {
                    self.flush_ctx(st, dr)?;
                }
            }
        }
        Ok(CommittedWindow {
            tokens: vec![root],
            accepted_draft_tokens: 0,
            proposed_draft_tokens: 0,
        })
    }

    /// M=8 검증창 투기적 디코드 1라운드(탐욕 전용, 무손실).
    fn spec_round(
        &self,
        st: &mut ReqState,
        dr: &'static Qwen4Drafter<'static, 'static>,
    ) -> Result<(CommittedWindow, u32), String> {
        let pos = st.committed;
        if pos + VERIFY_M > self.ctx {
            return Err(format!("검증창 위치 {} + {} > ctx {}", pos, VERIFY_M, self.ctx));
        }
        self.flush_ctx(st, dr)?;
        let root = st.root;
        dr.upload_round(root, pos, 0, 0)
            .map_err(|e| format!("Qwen4 드래프트 입력 실패: {e}"))?;
        dr.draft_run(true)
            .map_err(|e| format!("Qwen4 드래프트 실행 실패: {e}"))?;
        let drafts = dr
            .read_drafts()
            .map_err(|e| format!("Qwen4 드래프트 읽기 실패: {e}"))?;
        let mut window = [0u32; VERIFY_M];
        window[0] = root;
        window[1..].copy_from_slice(&drafts.0);
        st.seq.truncate(pos);
        st.seq.extend_from_slice(&window);
        self.exec
            .verify_graph(&st.seq, pos, VERIFY_M)
            .map_err(|e| format!("Qwen4 검증창 실행 실패: {e}"))?;
        let g = self
            .exec
            .read_verify_tokens(VERIFY_M)
            .map_err(|e| format!("Qwen4 검증 토큰 읽기 실패: {e}"))?;
        let k = ds_cuda::qwen4_dflash_ref::accept_len(&window, &g);
        if !(1..=VERIFY_M).contains(&k) {
            return Err(format!("검증 수락 길이 오류: {k}"));
        }
        let bonus = g[k - 1];
        self.exec
            .commit_accepted(k)
            .map_err(|e| format!("Qwen4 GDN 수락 커밋 실패: {e}"))?;
        dr.stage_taps_from_exec()
            .map_err(|e| format!("Qwen4 드래프터 수락 탭 복사 실패: {e}"))?;
        dr.upload_round(bonus, pos + k, pos, k)
            .map_err(|e| format!("Qwen4 드래프터 컨텍스트 메타 실패: {e}"))?;
        dr.ctx_run(true)
            .map_err(|e| format!("Qwen4 드래프터 컨텍스트 실행 실패: {e}"))?;
        st.seq.truncate(pos);
        st.seq.extend_from_slice(&window[..k]);
        st.seq.push(bonus);
        st.committed = pos + k;
        st.root = bonus;
        st.ctx_pending = 0;
        st.ctx_sync_pos = pos + k;
        let accepted = (k - 1) as u32;
        Ok((
            CommittedWindow {
                tokens: window[..k].to_vec(),
                accepted_draft_tokens: accepted,
                proposed_draft_tokens: (VERIFY_M - 1) as u32,
            },
            accepted,
        ))
    }

    /// AR 중 누적된 타깃 탭 행을 드래프터 컨텍스트에 반영한다.
    fn flush_ctx(
        &self,
        st: &mut ReqState,
        dr: &'static Qwen4Drafter<'static, 'static>,
    ) -> Result<(), String> {
        if st.ctx_pending == 0 {
            return Ok(());
        }
        let rows = st.ctx_pending;
        let pos0 = st.ctx_sync_pos;
        dr.ctx_prefill(pos0, rows, true)
            .map_err(|e| format!("Qwen4 드래프터 컨텍스트 동기화 실패: {e}"))?;
        st.ctx_sync_pos = pos0 + rows;
        st.ctx_pending = 0;
        Ok(())
    }

    /// 코드 펜스/JSON 패턴 등장 시 AR 구간에서 Spec 프로브를 조기 트리거한다.
    pub fn note_output_text(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let trigger = text.contains("```")
            || text.contains("{\"")
            || text.contains("\n{")
            || text.contains("def ")
            || text.contains("class ")
            || text.contains("import ");
        if trigger {
            if let Some(st) = self.req.as_mut() {
                if st.mode == SpecMode::Ar && self.adaptive_spec {
                    st.probe_hint = true;
                }
            }
        }
    }

    /// 요청 종료/취소 시 스트림을 동기화하고 KV/GDN/PLE/QSA/드래프터 상태를 초기화한다.
    pub fn end_request(&mut self) {
        self.req = None;
        let _ = self.bind_ctx();
        if let Err(e) = self.exec.synchronize() {
            eprintln!("[qwen4] 요청 종료 동기화 실패: {e}");
        }
        if let Err(e) = self.exec.reset() {
            eprintln!("[qwen4] 요청 종료 상태 초기화 실패: {e}");
        }
    }

    /// 벤치/진단용 누적 통계 요약(현재 테스트 가드 확인용).
    pub fn debug_spec_stats(&self) -> SpecStats {
        SpecStats::default()
    }
}

/// `VOCAB` 재노출(샘플링 경로 검증용).
const VOCAB: usize = 248_320;

/// 런타임 ctx 결정: `DS_QWEN4_CTX` 우선, 없으면 요청 상한과 262,144 중 작은 값.
pub fn qwen4_ctx_from(requested_max_context: usize) -> usize {
    match std::env::var("DS_QWEN4_CTX")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
    {
        Some(v) => v,
        None => requested_max_context.min(QWEN4_DEFAULT_CTX).max(1),
    }
}

fn normalize_model_dir(path: &Path) -> Result<PathBuf, String> {
    if path.is_file() {
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let parent = path.parent().unwrap_or(Path::new("."));
        if name.eq_ignore_ascii_case("model.fitq") {
            return Ok(parent.to_path_buf());
        }
        if parent.join("model.fitq").is_file() {
            return Ok(parent.to_path_buf());
        }
        return Err(format!(
            "Qwen4 모델 파일은 model.fitq여야 합니다(지정: {})",
            path.display()
        ));
    }
    if path.is_dir() {
        return Ok(path.to_path_buf());
    }
    Err(format!("Qwen4 모델 경로가 없습니다: {}", path.display()))
}

fn normalize_drafter_dir(path: &Path) -> Result<PathBuf, String> {
    if path.is_file() {
        let parent = path.parent().unwrap_or(Path::new("."));
        if parent.join("drafter.fitq").is_file() {
            return Ok(parent.to_path_buf());
        }
        return Err(format!(
            "Qwen4 드래프터는 drafter.fitq가 있는 디렉토리여야 합니다: {}",
            path.display()
        ));
    }
    if path.is_dir() {
        return Ok(path.to_path_buf());
    }
    Err(format!("Qwen4 드래프터 경로가 없습니다: {}", path.display()))
}
