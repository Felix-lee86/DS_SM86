//! C4 Continuous Batcher — `DS_MAX_RUNNING ≥ 2`에서 단일 GPU 스케줄러 스레드가 슬롯 4개 + 대기열을 소유한다.
//!
//! 구성(KISS: 모델 비의존 코어 1개 + 모델 어댑터 1개):
//! * [`Scheduler`] + [`SlotBackend`]: 모델 비의존 상태기계(대기 → Prefill → Decode → 회수). Phase 2(Muse)는 어댑터만 추가한다.
//! * [`Qwen4Backend`]: Qwen4 런타임의 슬롯 API(`slot_begin/slot_prefill_step/slot_decode/slot_end`) + 토큰→텍스트 출력 필터.
//! * [`SchedHandle`]: HTTP 블로킹 태스크가 Job을 제출하고 텍스트/완료 이벤트를 받는 창구.
//!
//! tick 규칙(Basalt #4753/#4754):
//! 1. 회수: 취소(클라이언트 끊김·stop hit)·타임아웃 슬롯을 즉시 `finish` → Parked(배치 M에서 제외, 패딩 0).
//! 2. 입장: 빈 슬롯에 대기 Job 배정. 배타 Job(이미지)은 활성 슬롯이 0일 때만 들어가고, 그동안 다른 입장은 없다.
//! 2.5 [C4-P27-2] Decode와 Prefill이 함께 있으면 `unified_step`(1-Pass)을 먼저 시도하고, `None`이면 3·4로 분리 실행.
//! 3. Decode 우선: Decode 슬롯 전원을 한 번에 1라운드(B=1 단독 Spec/AR, B≥2 배치 AR).
//! 4. Bounded Prefill: Prefill 슬롯 1개(가장 먼저 들어온 것)만 전진. Decode가 있으면 `interleave_chunk`(256), 없으면 `idle_chunk`(4096).

mod muse;
pub use muse::spawn_muse;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use ds_core::{ChatMessage, Qwen4ChatOptions, ReasoningEffort, Sampler as CoreSampler, SamplerConfig};
use ds_models::models::qwen4::gpu_runtime::Qwen4Penalties;
use ds_models::{max_repeat_token_limit, CompletionStats, DecodeOutputFilter, InferenceEngine, StopReason, TokenFlow};

/// 스케줄러 → 요청 이벤트.
#[derive(Debug)]
pub enum SchedEvent<S> {
    /// 확정 텍스트 조각.
    Text(String),
    /// 종료(취소면 그때까지의 부분 통계).
    Done(Result<S, String>),
}

/// 제출 단위.
pub struct Job<R, S> {
    pub req: R,
    /// 단독 처리 필요(이미지 요청): 활성 슬롯이 비었을 때만 입장, 처리 중 다른 입장 없음.
    pub exclusive: bool,
    pub events: mpsc::Sender<SchedEvent<S>>,
    pub cancel: Arc<AtomicBool>,
    pub deadline: Instant,
}

/// 슬롯 1개의 디코드 1라운드 결과.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct SlotStep {
    pub text: String,
    pub done: bool,
}

/// 모델 어댑터 계약.
pub trait SlotBackend {
    type Req;
    type Stats;
    /// 슬롯에 요청을 배정한다. `true`면 프리필까지 끝나 바로 Decode(예: 이미지 단독 경로).
    fn begin(&mut self, slot: usize, req: &Self::Req) -> Result<bool, String>;
    /// 프리필을 최대 `max_chunk` 토큰 전진. `true`면 끝(Decode 준비). `decode_active`: 다른 슬롯이 디코드 중인가.
    fn prefill(&mut self, slot: usize, max_chunk: usize, decode_active: bool) -> Result<bool, String>;
    /// Decode 슬롯 전원 1라운드(`slots` 오름차순). 반환은 `slots`와 같은 순서.
    fn decode(&mut self, slots: &[usize]) -> Result<Vec<SlotStep>, String>;
    /// 슬롯 회수(GPU·호스트 상태 초기화). 반환 `(남은 꼬리 텍스트, 통계)`.
    fn finish(&mut self, slot: usize, cancelled: bool) -> (String, Self::Stats);
    /// [C4-P27-2] Decode 슬롯 전원 1라운드 + Prefill 슬롯 최대 `max_chunk` 토큰을 1-Pass로 실행.
    /// `Ok(Some((steps, pf_done)))`: `steps`는 `decode_slots` 순서, `pf_done`이면 프리필 슬롯이 Decode 준비.
    /// `Ok(None)`: 미지원(모델·형상·버퍼) → 스케줄러가 기존 분리 `decode` + `prefill`을 실행한다.
    fn unified_step(
        &mut self,
        _decode_slots: &[usize],
        _prefill_slot: usize,
        _max_chunk: usize,
    ) -> Result<Option<(Vec<SlotStep>, bool)>, String> {
        Ok(None)
    }
}

/// 스케줄러 설정.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedConfig {
    pub max_slots: usize,
    /// 활성 Decode가 있을 때 프리필 1스텝 상한(`DS_PREFILL_INTERLEAVE_CHUNK`, 기본 256).
    pub interleave_chunk: usize,
    /// 활성 Decode가 없을 때 프리필 1스텝 상한(`DS_PREFILL_IDLE_CHUNK`, 기본 4096).
    pub idle_chunk: usize,
}

/// Qwen4 인터리빙 기본 청크.
pub const INTERLEAVE_CHUNK_DEFAULT: usize = 256;
/// [C4-P26-2A] Muse 인터리빙 기본 청크: `M<=64` 패킹 직독 프리필(`DS_MUSE_PACKED_PREFILL_MAX`) 상한과 같다.
pub const MUSE_INTERLEAVE_CHUNK_DEFAULT: usize = 64;

impl SchedConfig {
    pub fn from_env(max_slots: usize) -> Self {
        Self::from_values(max_slots, INTERLEAVE_CHUNK_DEFAULT, |k| std::env::var(k).ok())
    }

    /// Muse: 사용자가 `DS_PREFILL_INTERLEAVE_CHUNK`를 명시하면 그 값, 아니면 64.
    pub fn from_env_muse(max_slots: usize) -> Self {
        Self::from_values(max_slots, MUSE_INTERLEAVE_CHUNK_DEFAULT, |k| std::env::var(k).ok())
    }

    pub fn from_values(max_slots: usize, interleave_default: usize, get: impl Fn(&str) -> Option<String>) -> Self {
        let env = |k: &str, d: usize| get(k).and_then(|v| v.trim().parse::<usize>().ok()).filter(|&v| v > 0).unwrap_or(d);
        Self {
            max_slots,
            interleave_chunk: env("DS_PREFILL_INTERLEAVE_CHUNK", interleave_default),
            idle_chunk: env("DS_PREFILL_IDLE_CHUNK", 4096),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Prefill,
    Decode,
}

struct Running<R, S> {
    job: Job<R, S>,
    phase: Phase,
    order: u64,
}

/// tick 1회의 동작 기록(테스트·로그용).
#[derive(Debug, Default, Clone, PartialEq)]
pub struct TickReport {
    pub admitted: Vec<usize>,
    pub decoded: Vec<usize>,
    pub prefilled: Option<(usize, usize)>,
    pub finished: Vec<usize>,
}

/// 모델 비의존 슬롯 스케줄러.
pub struct Scheduler<R, S> {
    cfg: SchedConfig,
    slots: Vec<Option<Running<R, S>>>,
    queue: VecDeque<Job<R, S>>,
    order: u64,
}

impl<R, S> Scheduler<R, S> {
    pub fn new(cfg: SchedConfig) -> Self {
        Self { cfg, slots: (0..cfg.max_slots).map(|_| None).collect(), queue: VecDeque::new(), order: 0 }
    }

    pub fn submit(&mut self, job: Job<R, S>) {
        self.queue.push_back(job);
    }

    /// 할 일이 없는가(활성 슬롯 0 + 대기 0).
    pub fn is_idle(&self) -> bool {
        self.queue.is_empty() && self.slots.iter().all(Option::is_none)
    }

    pub fn active(&self) -> usize {
        self.slots.iter().flatten().count()
    }

    #[cfg(test)]
    pub fn queued(&self) -> usize {
        self.queue.len()
    }

    fn retire<B: SlotBackend<Req = R, Stats = S>>(&mut self, b: &mut B, slot: usize, result: Option<String>, rep: &mut TickReport) {
        let Some(run) = self.slots[slot].take() else { return };
        let cancelled = result.is_some() || run.job.cancel.load(Ordering::Relaxed);
        let (tail, stats) = b.finish(slot, cancelled);
        if !tail.is_empty() {
            let _ = run.job.events.send(SchedEvent::Text(tail));
        }
        let _ = run.job.events.send(SchedEvent::Done(match result {
            Some(e) => Err(e),
            None => Ok(stats),
        }));
        rep.finished.push(slot);
    }

    /// 디코드 1라운드 결과를 슬롯별 텍스트로 내보내고 완료·끊김·오류 슬롯을 회수한다.
    fn emit_decode<B: SlotBackend<Req = R, Stats = S>>(
        &mut self,
        b: &mut B,
        decode: &[usize],
        steps: Result<Vec<SlotStep>, String>,
        rep: &mut TickReport,
    ) {
        match steps {
            Ok(steps) if steps.len() == decode.len() => {
                for (&s, step) in decode.iter().zip(steps) {
                    let run = self.slots[s].as_ref().expect("decode 슬롯");
                    let lost = !step.text.is_empty() && run.job.events.send(SchedEvent::Text(step.text)).is_err();
                    if lost {
                        run.job.cancel.store(true, Ordering::Relaxed);
                    }
                    if step.done || lost {
                        self.retire(b, s, None, rep);
                    }
                }
            }
            Ok(steps) => {
                let e = format!("디코드 결과 {}개 ≠ 슬롯 {}개", steps.len(), decode.len());
                for &s in decode {
                    self.retire(b, s, Some(e.clone()), rep);
                }
            }
            Err(e) => {
                for &s in decode {
                    self.retire(b, s, Some(e.clone()), rep);
                }
            }
        }
        rep.decoded = decode.to_vec();
    }

    /// 스케줄 1스텝.
    pub fn tick<B: SlotBackend<Req = R, Stats = S>>(&mut self, b: &mut B) -> TickReport {
        let mut rep = TickReport::default();
        let now = Instant::now();
        // 1) 회수: 취소·타임아웃(대기열 포함).
        for s in 0..self.slots.len() {
            let verdict = match &self.slots[s] {
                Some(r) if now >= r.job.deadline => Some(Some("요청 처리 시간이 타임아웃을 초과했습니다".to_string())),
                Some(r) if r.job.cancel.load(Ordering::Relaxed) => Some(None),
                _ => None,
            };
            if let Some(err) = verdict {
                self.retire(b, s, err, &mut rep);
            }
        }
        self.queue.retain(|j| {
            let gone = j.cancel.load(Ordering::Relaxed) || now >= j.deadline;
            if gone {
                let _ = j.events.send(SchedEvent::Done(Err("요청이 시작 전에 취소/타임아웃되었습니다".into())));
            }
            !gone
        });
        // 2) 입장(FIFO, 배타 Job은 활성 0일 때만).
        let exclusive_running = self.slots.iter().flatten().any(|r| r.job.exclusive);
        if !exclusive_running {
            while let Some(free) = self.slots.iter().position(Option::is_none) {
                let Some(front) = self.queue.front() else { break };
                if front.exclusive && self.active() > 0 {
                    break;
                }
                let job = self.queue.pop_front().expect("front 확인");
                let exclusive = job.exclusive;
                self.order += 1;
                match b.begin(free, &job.req) {
                    Ok(ready) => {
                        let phase = if ready { Phase::Decode } else { Phase::Prefill };
                        self.slots[free] = Some(Running { job, phase, order: self.order });
                        rep.admitted.push(free);
                    }
                    Err(e) => {
                        self.slots[free] = Some(Running { job, phase: Phase::Prefill, order: self.order });
                        self.retire(b, free, Some(e), &mut rep);
                    }
                }
                if exclusive {
                    break;
                }
            }
        }
        let decode: Vec<usize> =
            (0..self.slots.len()).filter(|&s| matches!(&self.slots[s], Some(r) if r.phase == Phase::Decode)).collect();
        let pf = (0..self.slots.len())
            .filter_map(|s| match &self.slots[s] {
                Some(r) if r.phase == Phase::Prefill => Some((r.order, s)),
                _ => None,
            })
            .min()
            .map(|(_, s)| s);
        // 2.5) [C4-P27-2] Decode + Prefill 동시 존재 → 1-Pass 통합(미지원이면 아래 분리 경로).
        if let (Some(s), false) = (pf, decode.is_empty()) {
            let cap = self.cfg.interleave_chunk;
            match b.unified_step(&decode, s, cap) {
                Ok(None) => {}
                Ok(Some((steps, pf_done))) => {
                    self.emit_decode(b, &decode, Ok(steps), &mut rep);
                    if pf_done {
                        if let Some(r) = self.slots[s].as_mut() {
                            r.phase = Phase::Decode;
                        }
                    }
                    rep.prefilled = Some((s, cap));
                    return rep;
                }
                Err(e) => {
                    self.emit_decode(b, &decode, Err(e.clone()), &mut rep);
                    self.retire(b, s, Some(e), &mut rep);
                    return rep;
                }
            }
        }
        // 3) Decode 우선: Decode 슬롯 전원 1라운드.
        if !decode.is_empty() {
            let steps = b.decode(&decode);
            self.emit_decode(b, &decode, steps, &mut rep);
        }
        // 4) Bounded Prefill: 가장 먼저 들어온 Prefill 슬롯 1개만.
        if let Some(s) = pf {
            let decode_active = self.slots.iter().flatten().any(|r| r.phase == Phase::Decode);
            let cap = if decode_active { self.cfg.interleave_chunk } else { self.cfg.idle_chunk };
            match b.prefill(s, cap, decode_active) {
                Ok(done) => {
                    if done {
                        if let Some(r) = self.slots[s].as_mut() {
                            r.phase = Phase::Decode;
                        }
                    }
                    rep.prefilled = Some((s, cap));
                }
                Err(e) => self.retire(b, s, Some(e), &mut rep),
            }
        }
        rep
    }
}

// ───────────────────────────── 제출 창구 + 스레드 ─────────────────────────────

/// HTTP 블로킹 태스크용 제출 창구.
pub struct SchedHandle<R, S> {
    tx: Mutex<mpsc::Sender<Job<R, S>>>,
    timeout: Duration,
    max_slots: usize,
}

impl<R, S> SchedHandle<R, S> {
    pub fn new(tx: mpsc::Sender<Job<R, S>>, timeout: Duration, max_slots: usize) -> Self {
        Self { tx: Mutex::new(tx), timeout, max_slots }
    }

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    /// Job을 제출하고 완료까지 텍스트 조각마다 `on_text`를 호출한다(블로킹). `on_text`가 false면 취소를 알리고
    /// 스케줄러가 슬롯을 회수해 부분 통계를 돌려줄 때까지 남은 이벤트를 버린다.
    pub fn run(&self, req: R, exclusive: bool, cancel: Arc<AtomicBool>, mut on_text: impl FnMut(&str) -> bool) -> Result<S, String> {
        let (events, rx) = mpsc::channel();
        let job = Job { req, exclusive, events, cancel: cancel.clone(), deadline: Instant::now() + self.timeout };
        self.tx
            .lock()
            .map_err(|_| "스케줄러 잠금 실패".to_string())?
            .send(job)
            .map_err(|_| "C4 스케줄러가 종료되었습니다".to_string())?;
        for ev in rx {
            match ev {
                SchedEvent::Text(t) => {
                    if !cancel.load(Ordering::Relaxed) && !t.is_empty() && !on_text(&t) {
                        cancel.store(true, Ordering::Relaxed);
                    }
                }
                SchedEvent::Done(r) => return r,
            }
        }
        Err("C4 스케줄러가 응답 없이 종료되었습니다".into())
    }
}

/// Qwen4 스케줄러 스레드를 띄운다(엔진 잠금은 tick마다 잡고 놓는다).
pub fn spawn_qwen4(
    engine: Arc<Mutex<InferenceEngine>>,
    cfg: SchedConfig,
    timeout: Duration,
) -> Result<SchedHandle<Qwen4Req, CompletionStats>, String> {
    let (tx, rx) = mpsc::channel::<Job<Qwen4Req, CompletionStats>>();
    let n = cfg.max_slots;
    std::thread::Builder::new()
        .name("ds-c4-scheduler".into())
        .spawn(move || {
            let mut sched = Scheduler::new(cfg);
            let mut runs: Vec<Option<Qwen4Run>> = (0..n).map(|_| None).collect();
            loop {
                if sched.is_idle() {
                    match rx.recv() {
                        Ok(j) => sched.submit(j),
                        Err(_) => return,
                    }
                }
                while let Ok(j) = rx.try_recv() {
                    sched.submit(j);
                }
                let mut eng = engine.lock().unwrap_or_else(|p| p.into_inner());
                let mut be = Qwen4Backend { eng: &mut eng, runs: &mut runs };
                sched.tick(&mut be);
            }
        })
        .map_err(|e| format!("C4 스케줄러 스레드 생성 실패: {e}"))?;
    eprintln!("[c4] 스케줄러 시작: 슬롯 {n}, interleave {} / idle {} 토큰", cfg.interleave_chunk, cfg.idle_chunk);
    Ok(SchedHandle::new(tx, timeout, n))
}

// ───────────────────────────── Qwen4 어댑터 ─────────────────────────────

/// Qwen4 요청(HTTP 계층이 파싱한 값 그대로).
#[derive(Debug, Clone)]
pub struct Qwen4Req {
    pub messages: Vec<ChatMessage>,
    pub sampler: SamplerConfig,
    pub max_tokens: Option<usize>,
    pub reasoning: ReasoningEffort,
    pub penalties: (f32, f32),
}

/// 슬롯별 출력·통계 상태.
pub struct Qwen4Run {
    sampler: CoreSampler,
    filter: DecodeOutputFilter,
    output: String,
    decode_toks: usize,
    max_new: usize,
    committed: usize,
    ctx: usize,
    prompt_len: usize,
    /// 공유 Prefix에서 복원한 토큰 수(DS_MAX_RUNNING ≥ 2).
    cached: usize,
    t0: Instant,
    prefill_secs: f64,
    decode_t0: Option<Instant>,
    rounds: usize,
    spec_rounds: usize,
    engine_secs: f64,
    stopped: bool,
    abnormal: bool,
    /// `response_format` JSON 제약 마스커(배타 입장 B=1 슬롯에서만 존재).
    json: Option<ds_core::JsonLogitMasker>,
}

impl Qwen4Run {
    fn mark_decode_ready(&mut self) {
        self.prefill_secs = self.t0.elapsed().as_secs_f64();
        self.decode_t0 = Some(Instant::now());
    }

    fn stats(&self, cancelled: bool) -> CompletionStats {
        let decode_secs = self.decode_t0.map_or(0.0, |t| t.elapsed().as_secs_f64());
        let per_round = |s: f64| if self.rounds > 0 { s * 1000.0 / self.rounds as f64 } else { 0.0 };
        let prefill = self.prompt_len.saturating_sub(self.cached);
        CompletionStats {
            prefill_toks: prefill,
            decode_toks: self.decode_toks,
            reached_length: !self.stopped
                && !cancelled
                && !self.abnormal
                && (self.decode_toks >= self.max_new || self.committed >= self.ctx),
            cached_toks: self.cached,
            prefill_tps: if prefill > 0 { prefill as f64 / self.prefill_secs.max(1e-9) } else { 0.0 },
            decode_tps: if self.decode_toks > 0 { self.decode_toks as f64 / decode_secs.max(1e-9) } else { 0.0 },
            cuda_graph_hits: 0,
            cuda_graph_captures: 0,
            decode_rounds: self.rounds,
            spec_rounds: self.spec_rounds,
            engine_round_ms: per_round(self.engine_secs),
            http_round_ms: per_round(decode_secs),
            output: self.output.clone(),
        }
    }
}

/// tick마다 잠근 엔진 + 지속 슬롯 상태를 묶은 어댑터.
pub struct Qwen4Backend<'a> {
    pub eng: &'a mut InferenceEngine,
    pub runs: &'a mut [Option<Qwen4Run>],
}

impl Qwen4Backend<'_> {
    fn gpu(&mut self) -> Result<&mut ds_models::models::qwen4::gpu_runtime::Qwen4GpuRuntime, String> {
        self.eng.qwen4_gpu_mut().ok_or_else(|| "Qwen4 GPU 런타임 없음".to_string())
    }
}

impl SlotBackend for Qwen4Backend<'_> {
    type Req = Qwen4Req;
    type Stats = CompletionStats;

    fn begin(&mut self, slot: usize, req: &Qwen4Req) -> Result<bool, String> {
        let tools = req.messages.first().map(|m| m.tools.as_slice()).unwrap_or(&[]);
        let prompt = ds_core::render_qwen4_chat(
            &req.messages,
            tools,
            &Qwen4ChatOptions { reasoning_effort: Some(req.reasoning), add_generation_prompt: true, preserve_thinking: true },
        )
        .map_err(|e| format!("프롬프트 렌더링 실패: {e}"))?;
        let tokens = self.eng.tokenizer().encode(&prompt).map_err(|e| format!("프롬프트 토큰화 실패: {e}"))?;
        let stop_ids = self.eng.decode_stop_token_ids().map_err(|e| format!("종료 토큰 조회 실패: {e}"))?;
        let filter = DecodeOutputFilter::new(stop_ids, self.eng.stop_sequences().to_vec(), max_repeat_token_limit());
        let max_new = req.max_tokens.unwrap_or_else(|| self.eng.max_new_tokens());
        let images: Vec<ds_core::ChatImage> = req.messages.iter().flat_map(|m| m.images.iter().cloned()).collect();
        let pen = Qwen4Penalties { repeat_penalty: req.penalties.0, presence_penalty: req.penalties.1 };
        let mut run = Qwen4Run {
            sampler: CoreSampler::new(req.sampler),
            filter,
            output: String::new(),
            decode_toks: 0,
            max_new,
            committed: tokens.len(),
            ctx: 0,
            prompt_len: tokens.len(),
            cached: 0,
            t0: Instant::now(),
            prefill_secs: 0.0,
            decode_t0: None,
            rounds: 0,
            spec_rounds: 0,
            engine_secs: 0.0,
            stopped: false,
            abnormal: false,
            json: self
                .eng
                .json_masker_for(&req.messages, req.reasoning)
                .map_err(|e| format!("response_format 마스커 생성 실패: {e}"))?,
        };
        let gpu = self.gpu()?;
        run.ctx = gpu.ctx();
        let r = gpu.slot_begin(slot, &tokens, &images, &req.sampler, pen, &mut run.sampler, run.json.as_mut());
        let (ready, eff) = match r {
            Ok(v) => v,
            Err(e) => {
                gpu.slot_end(slot);
                return Err(e);
            }
        };
        run.committed = eff;
        run.prompt_len = eff;
        if ready {
            run.mark_decode_ready();
        }
        self.runs[slot] = Some(run);
        Ok(ready)
    }

    fn prefill(&mut self, slot: usize, max_chunk: usize, decode_active: bool) -> Result<bool, String> {
        let mut run = self.runs[slot].take().ok_or_else(|| format!("슬롯 {slot} 실행 상태 없음"))?;
        // 다른 슬롯이 디코드 중이면 드래프터 컨텍스트를 건드리지 않는다(B=1 Spec 수락률 보호, 무손실이라 정확성 무관).
        let r = self.gpu().and_then(|g| {
            let r = g.slot_prefill_step(slot, max_chunk, !decode_active, &mut run.sampler, run.json.as_mut());
            run.cached = g.slot_cached_tokens(slot);
            r
        });
        if let Ok(true) = r {
            run.mark_decode_ready();
        }
        self.runs[slot] = Some(run);
        r
    }

    fn decode(&mut self, slots: &[usize]) -> Result<Vec<SlotStep>, String> {
        if slots.windows(2).any(|w| w[0] >= w[1]) {
            return Err("디코드 슬롯은 오름차순·중복 없음이어야 한다".into());
        }
        let t = Instant::now();
        let windows = {
            let mut samplers: Vec<&mut CoreSampler> = Vec::with_capacity(slots.len());
            let mut masker: Option<&mut ds_core::JsonLogitMasker> = None;
            for (i, run) in self.runs.iter_mut().enumerate() {
                if slots.contains(&i) {
                    let run = run.as_mut().ok_or_else(|| format!("슬롯 {i} 실행 상태 없음"))?;
                    samplers.push(&mut run.sampler);
                    if let Some(m) = run.json.as_mut() {
                        masker = Some(m);
                    }
                }
            }
            let gpu = self.eng.qwen4_gpu_mut().ok_or("Qwen4 GPU 런타임 없음")?;
            gpu.slot_decode(slots, &mut samplers, masker)?
        };
        let dt = t.elapsed().as_secs_f64();
        let tok = self.eng.tokenizer();
        let mut out = Vec::with_capacity(slots.len());
        for (&s, w) in slots.iter().zip(windows) {
            let run = self.runs[s].as_mut().expect("슬롯 상태 확인됨");
            run.rounds += 1;
            run.engine_secs += dt;
            if w.proposed_draft_tokens > 0 {
                run.spec_rounds += 1;
            }
            let mut text = String::new();
            if w.tokens.is_empty() {
                run.abnormal = true;
            }
            run.committed = run.committed.saturating_add(w.tokens.len());
            for token in w.tokens {
                let bytes = if run.filter.is_stop_token(token) {
                    None
                } else {
                    tok.token_bytes(token, false).map_err(|e| format!("토큰 복원 실패: {e}"))?
                };
                match run.filter.push_token(token, bytes.as_deref()) {
                    TokenFlow::Continue(piece) => {
                        run.decode_toks += 1;
                        text.push_str(&piece);
                    }
                    TokenFlow::Stop { emitted, reason } => {
                        text.push_str(&emitted);
                        if reason != StopReason::StopToken {
                            run.decode_toks += 1;
                        }
                        if reason == StopReason::CircuitBreaker {
                            run.abnormal = true;
                        }
                        run.stopped = true;
                        break;
                    }
                }
                if run.decode_toks >= run.max_new {
                    break;
                }
            }
            run.output.push_str(&text);
            let done = run.stopped || run.abnormal || run.decode_toks >= run.max_new || run.committed >= run.ctx;
            out.push(SlotStep { text, done });
        }
        Ok(out)
    }

    fn finish(&mut self, slot: usize, cancelled: bool) -> (String, CompletionStats) {
        let run = self.runs[slot].take();
        if let Some(g) = self.eng.qwen4_gpu_mut() {
            g.slot_end(slot);
        }
        let Some(mut run) = run else { return (String::new(), CompletionStats::default()) };
        let tail = if cancelled { String::new() } else { run.filter.finish() };
        run.output.push_str(&tail);
        (tail, run.stats(cancelled))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 모의 백엔드: 프롬프트 길이만큼 프리필, 슬롯별 고유 접두어로 `n`개 토큰을 생성한다.
    #[derive(Default)]
    struct Mock {
        /// 슬롯 → (요청 id, 남은 프리필, 생성 수, 목표 수)
        slots: Vec<Option<(String, usize, usize, usize)>>,
        log: Vec<String>,
        resets: Vec<usize>,
        /// `Some(true)`: 통합 1-Pass 지원, `Some(false)`: 통합 실패(Err), `None`: 미지원(기본 폴백).
        unified: Option<bool>,
    }

    #[derive(Clone)]
    struct MReq {
        id: String,
        prompt: usize,
        gen: usize,
    }

    impl Mock {
        fn new(n: usize) -> Self {
            Self { slots: (0..n).map(|_| None).collect(), ..Default::default() }
        }
    }

    impl SlotBackend for Mock {
        type Req = MReq;
        type Stats = usize;
        fn begin(&mut self, slot: usize, r: &MReq) -> Result<bool, String> {
            assert!(self.slots[slot].is_none(), "회수 안 된 슬롯 {slot} 재배정");
            if r.id == "bad" {
                return Err("begin 실패".into());
            }
            self.slots[slot] = Some((r.id.clone(), r.prompt, 0, r.gen));
            Ok(r.prompt == 0)
        }
        fn prefill(&mut self, slot: usize, max_chunk: usize, decode_active: bool) -> Result<bool, String> {
            let s = self.slots[slot].as_mut().unwrap();
            let n = s.1.min(max_chunk);
            s.1 -= n;
            self.log.push(format!("P{slot}:{n}:{}", if decode_active { "d" } else { "i" }));
            Ok(s.1 == 0)
        }
        fn decode(&mut self, slots: &[usize]) -> Result<Vec<SlotStep>, String> {
            self.log.push(format!("D{slots:?}"));
            Ok(slots
                .iter()
                .map(|&s| {
                    let st = self.slots[s].as_mut().unwrap();
                    assert_eq!(st.1, 0, "프리필 미완료 슬롯이 디코드됨");
                    st.2 += 1;
                    SlotStep { text: format!("{}#{} ", st.0, st.2), done: st.2 >= st.3 }
                })
                .collect())
        }
        fn finish(&mut self, slot: usize, _cancelled: bool) -> (String, usize) {
            self.resets.push(slot);
            (String::new(), self.slots[slot].take().map_or(0, |s| s.2))
        }
        fn unified_step(
            &mut self,
            decode_slots: &[usize],
            prefill_slot: usize,
            max_chunk: usize,
        ) -> Result<Option<(Vec<SlotStep>, bool)>, String> {
            match self.unified {
                None => Ok(None),
                Some(false) => Err("통합 패스 실패".into()),
                Some(true) => {
                    let n = self.log.len();
                    let steps = self.decode(decode_slots)?;
                    let done = self.prefill(prefill_slot, max_chunk, true)?;
                    let parts: Vec<String> = self.log.drain(n..).collect();
                    self.log.push(format!("U{}", parts.join("+")));
                    Ok(Some((steps, done)))
                }
            }
        }
    }

    fn cfg(n: usize) -> SchedConfig {
        SchedConfig { max_slots: n, interleave_chunk: 256, idle_chunk: 4096 }
    }

    fn job(id: &str, prompt: usize, gen: usize) -> (Job<MReq, usize>, mpsc::Receiver<SchedEvent<usize>>, Arc<AtomicBool>) {
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let j = Job {
            req: MReq { id: id.into(), prompt, gen },
            exclusive: false,
            events: tx,
            cancel: cancel.clone(),
            deadline: Instant::now() + Duration::from_secs(60),
        };
        (j, rx, cancel)
    }

    fn drain(rx: &mpsc::Receiver<SchedEvent<usize>>) -> (String, Option<Result<usize, String>>) {
        let (mut text, mut done) = (String::new(), None);
        while let Ok(ev) = rx.try_recv() {
            match ev {
                SchedEvent::Text(t) => text.push_str(&t),
                SchedEvent::Done(r) => done = Some(r),
            }
        }
        (text, done)
    }

    fn run_to_idle(s: &mut Scheduler<MReq, usize>, b: &mut Mock) -> usize {
        let mut ticks = 0;
        while !s.is_idle() {
            s.tick(b);
            ticks += 1;
            assert!(ticks < 10_000, "스케줄러가 진행하지 않는다");
        }
        ticks
    }

    #[test]
    fn four_concurrent_jobs_admit_decode_and_finish_without_crosstalk() {
        let mut s = Scheduler::new(cfg(4));
        let mut b = Mock::new(4);
        let ids = ["ALPHA", "BETA", "GAMMA", "DELTA"];
        let mut rxs = Vec::new();
        for id in ids {
            let (j, rx, _) = job(id, 300, 20);
            s.submit(j);
            rxs.push(rx);
        }
        let rep = s.tick(&mut b);
        assert_eq!(rep.admitted, vec![0, 1, 2, 3]);
        run_to_idle(&mut s, &mut b);
        for (id, rx) in ids.iter().zip(&rxs) {
            let (text, done) = drain(rx);
            assert_eq!(done, Some(Ok(20)));
            let want: String = (1..=20).map(|k| format!("{id}#{k} ")).collect();
            assert_eq!(text, want, "{id} 출력에 다른 슬롯 내용이 섞이면 안 된다");
        }
        assert_eq!(b.resets.len(), 4);
        // 4슬롯이 모두 Decode에 들어간 뒤에는 한 라운드에 4개가 함께 디코드된다(배치 B=4).
        assert!(b.log.iter().any(|l| l == "D[0, 1, 2, 3]"), "{:?}", b.log);
    }

    #[test]
    fn fifth_job_waits_for_free_slot() {
        let mut s = Scheduler::new(cfg(4));
        let mut b = Mock::new(4);
        let mut rxs = Vec::new();
        for i in 0..5 {
            let (j, rx, _) = job(&format!("J{i}"), 0, 2 + i);
            s.submit(j);
            rxs.push(rx);
        }
        s.tick(&mut b);
        assert_eq!((s.active(), s.queued()), (4, 1));
        run_to_idle(&mut s, &mut b);
        for rx in &rxs {
            assert!(matches!(drain(rx).1, Some(Ok(_))));
        }
    }

    #[test]
    fn cancel_reclaims_slot_immediately_and_spares_others() {
        let mut s = Scheduler::new(cfg(4));
        let mut b = Mock::new(4);
        let (j0, rx0, _) = job("KEEP", 0, 6);
        let (j1, rx1, c1) = job("DROP", 0, 100);
        s.submit(j0);
        s.submit(j1);
        s.tick(&mut b);
        s.tick(&mut b);
        c1.store(true, Ordering::Relaxed);
        let rep = s.tick(&mut b);
        assert_eq!(rep.finished, vec![1], "취소 슬롯은 다음 tick 즉시 회수");
        assert_eq!(rep.decoded, vec![0], "회수 슬롯은 배치에서 제외(패딩 0)");
        assert_eq!(b.resets, vec![1]);
        let (_, done) = drain(&rx1);
        assert!(matches!(done, Some(Ok(n)) if n < 100), "부분 통계로 종료");
        // 회수된 슬롯 재사용 + 다른 슬롯 출력 무오염.
        let (j2, rx2, _) = job("NEW", 0, 2);
        s.submit(j2);
        let rep = s.tick(&mut b);
        assert_eq!(rep.admitted, vec![1]);
        run_to_idle(&mut s, &mut b);
        let (t0, d0) = drain(&rx0);
        assert_eq!(d0, Some(Ok(6)));
        assert!(t0.split_whitespace().all(|w| w.starts_with("KEEP#")));
        assert_eq!(drain(&rx2), ("NEW#1 NEW#2 ".into(), Some(Ok(2))));
    }

    #[test]
    fn dropped_receiver_cancels_like_disconnect() {
        let mut s = Scheduler::new(cfg(2));
        let mut b = Mock::new(2);
        let (j, rx, _) = job("GONE", 0, 50);
        s.submit(j);
        drop(rx);
        s.tick(&mut b);
        assert!(s.is_idle(), "텍스트 송신 실패 = 연결 끊김 → 즉시 회수");
        assert_eq!(b.resets, vec![0]);
    }

    #[test]
    fn decode_has_priority_and_prefill_interleaves_bounded_chunks() {
        let mut s = Scheduler::new(cfg(4));
        let mut b = Mock::new(4);
        let mut rxs = Vec::new();
        for i in 0..3 {
            let (j, rx, _) = job(&format!("D{i}"), 0, 40);
            s.submit(j);
            rxs.push(rx);
        }
        s.tick(&mut b);
        // 디코드 3개 진행 중 8K 콜드 프리필 투입.
        let (j, rx_cold, _) = job("COLD", 8192, 3);
        s.submit(j);
        let mut prefill_ticks = 0;
        loop {
            let rep = s.tick(&mut b);
            if let Some((_, cap)) = rep.prefilled {
                prefill_ticks += 1;
                assert_eq!(cap, 256, "디코드 진행 중에는 bounded chunk");
                assert!(!rep.decoded.is_empty(), "같은 tick에 디코드가 먼저 수행됨");
            }
            if matches!(b.slots[3], Some((_, 0, _, _))) {
                break;
            }
        }
        assert_eq!(prefill_ticks, 8192 / 256, "매 tick 전진(starvation 0)");
        run_to_idle(&mut s, &mut b);
        assert!(matches!(drain(&rx_cold).1, Some(Ok(3))));
        // 디코드 라운드 사이에 프리필이 끼었을 뿐 디코드 슬롯은 매 tick 진행했다.
        let gaps = b.log.windows(2).filter(|w| w[0].starts_with('P') && w[1].starts_with('P')).count();
        assert_eq!(gaps, 0, "디코드 없이 프리필만 연속 2회 없어야 한다: {:?}", b.log);
        for rx in &rxs {
            assert!(matches!(drain(rx).1, Some(Ok(40))));
        }
    }

    /// 3디코드 + 8K 콜드 프리필을 끝까지 돌려 (슬롯별 출력, 로그)를 반환한다.
    fn interleave_run(unified: Option<bool>) -> (Vec<(String, Option<Result<usize, String>>)>, Vec<String>) {
        let mut s = Scheduler::new(cfg(4));
        let mut b = Mock { unified, ..Mock::new(4) };
        let mut rxs = Vec::new();
        for i in 0..3 {
            let (j, rx, _) = job(&format!("D{i}"), 0, 40);
            s.submit(j);
            rxs.push(rx);
        }
        s.tick(&mut b);
        let (j, rx, _) = job("COLD", 8192, 3);
        s.submit(j);
        rxs.push(rx);
        run_to_idle(&mut s, &mut b);
        (rxs.iter().map(drain).collect(), b.log)
    }

    #[test]
    fn unified_step_runs_decode_and_prefill_in_one_call_with_same_outputs() {
        let (sep, sep_log) = interleave_run(None);
        let (uni, uni_log) = interleave_run(Some(true));
        assert_eq!(uni, sep, "통합 경로도 슬롯별 출력·완료 통계가 분리 경로와 같다");
        // 디코드+프리필이 함께 있는 tick은 전부 통합 1회(U), 분리 D/P가 같은 tick에 섞이지 않는다.
        let u: Vec<_> = uni_log.iter().filter(|l| l.starts_with('U')).collect();
        assert_eq!(u.len(), 8192 / 256, "프리필 청크마다 통합 1회: {uni_log:?}");
        assert!(u.iter().all(|l| l.contains("+P3:256:d")), "{u:?}");
        assert!(!uni_log.iter().any(|l| l.starts_with('P')), "디코드 중 분리 프리필 없음");
        assert!(sep_log.iter().any(|l| l.starts_with("P3:256:d")) && !sep_log.iter().any(|l| l.starts_with('U')));
        // 기본(미지원) 백엔드는 기존 순서 그대로: 디코드 직후 프리필.
        let first_p = sep_log.iter().position(|l| l.starts_with('P')).unwrap();
        assert!(sep_log[first_p - 1].starts_with('D'));
    }

    #[test]
    fn unified_step_error_retires_decode_and_prefill_slots() {
        let mut s = Scheduler::new(cfg(4));
        let mut b = Mock { unified: Some(false), ..Mock::new(4) };
        let (j, rx_d, _) = job("DEC", 0, 40);
        s.submit(j);
        s.tick(&mut b);
        let (j, rx_p, _) = job("PF", 1024, 3);
        s.submit(j);
        s.tick(&mut b);
        let rep = s.tick(&mut b);
        assert!(s.is_idle(), "{rep:?}");
        assert!(matches!(drain(&rx_d).1, Some(Err(e)) if e.contains("통합")));
        assert!(matches!(drain(&rx_p).1, Some(Err(e)) if e.contains("통합")));
        assert_eq!(b.resets.len(), 2);
    }

    #[test]
    fn unified_not_called_without_both_phases() {
        // 디코드만 / 프리필만이면 통합 경로를 타지 않는다(실패 백엔드여도 정상 완료).
        let mut s = Scheduler::new(cfg(4));
        let mut b = Mock { unified: Some(false), ..Mock::new(4) };
        let (j, rx, _) = job("SOLO", 5000, 3);
        s.submit(j);
        run_to_idle(&mut s, &mut b);
        assert!(matches!(drain(&rx).1, Some(Ok(3))));
        assert!(!b.log.iter().any(|l| l.starts_with('U')));
    }

    #[test]
    fn idle_prefill_uses_max_chunk() {
        let mut s = Scheduler::new(cfg(4));
        let mut b = Mock::new(4);
        let (j, _rx, _) = job("SOLO", 10_000, 1);
        s.submit(j);
        let rep = s.tick(&mut b);
        assert_eq!(rep.prefilled, Some((0, 4096)));
        assert_eq!(b.log[0], "P0:4096:i", "디코드 없을 때 최대 청크 + 드래프터 허용");
    }

    #[test]
    fn exclusive_job_waits_for_empty_slots_and_blocks_admission() {
        let mut s = Scheduler::new(cfg(4));
        let mut b = Mock::new(4);
        let (j0, _r0, _) = job("TXT", 0, 3);
        s.submit(j0);
        s.tick(&mut b);
        let (mut jx, rx_img, _) = job("IMG", 0, 2);
        jx.exclusive = true;
        let (j2, _r2, _) = job("AFTER", 0, 1);
        s.submit(jx);
        s.submit(j2);
        s.tick(&mut b);
        assert_eq!(s.active(), 1, "활성 슬롯이 있으면 배타 Job은 대기, 뒤 Job도 FIFO 대기");
        while s.active() > 0 {
            s.tick(&mut b);
        }
        let rep = s.tick(&mut b);
        assert_eq!(rep.admitted, vec![0], "빈 순간 배타 Job 단독 입장");
        assert_eq!(s.active(), 1);
        run_to_idle(&mut s, &mut b);
        assert!(matches!(drain(&rx_img).1, Some(Ok(2))));
    }

    #[test]
    fn begin_error_and_timeout_are_reported_and_slot_freed() {
        let mut s = Scheduler::new(cfg(2));
        let mut b = Mock::new(2);
        let (j, rx, _) = job("bad", 0, 1);
        s.submit(j);
        s.tick(&mut b);
        assert!(matches!(drain(&rx).1, Some(Err(_))));
        let (mut j, rx, _) = job("SLOW", 0, 1000);
        j.deadline = Instant::now();
        s.submit(j);
        s.tick(&mut b);
        s.tick(&mut b);
        assert!(s.is_idle());
        assert!(matches!(drain(&rx).1, Some(Err(e)) if e.contains("타임아웃")));
    }

    #[test]
    fn handle_run_streams_text_and_returns_stats() {
        let (tx, rx) = mpsc::channel::<Job<MReq, usize>>();
        let h = SchedHandle::new(tx, Duration::from_secs(5), 2);
        let worker = std::thread::spawn(move || {
            let mut s = Scheduler::new(cfg(2));
            let mut b = Mock::new(2);
            let j = rx.recv().unwrap();
            s.submit(j);
            run_to_idle(&mut s, &mut b);
        });
        let mut got = String::new();
        let r = h.run(MReq { id: "H".into(), prompt: 10, gen: 3 }, false, Arc::default(), |t| {
            got.push_str(t);
            true
        });
        worker.join().unwrap();
        assert_eq!(r, Ok(3));
        assert_eq!(got, "H#1 H#2 H#3 ");
    }

    #[test]
    fn muse_interleave_chunk_default_64_and_user_override_wins() {
        let none = |_: &str| None;
        assert_eq!(SchedConfig::from_values(4, MUSE_INTERLEAVE_CHUNK_DEFAULT, none).interleave_chunk, 64);
        assert_eq!(SchedConfig::from_values(4, INTERLEAVE_CHUNK_DEFAULT, none).interleave_chunk, 256);
        let user = |k: &str| (k == "DS_PREFILL_INTERLEAVE_CHUNK").then(|| "128".to_string());
        assert_eq!(SchedConfig::from_values(4, MUSE_INTERLEAVE_CHUNK_DEFAULT, user).interleave_chunk, 128);
        let bad = |_: &str| Some("0".to_string());
        let c = SchedConfig::from_values(2, MUSE_INTERLEAVE_CHUNK_DEFAULT, bad);
        assert_eq!((c.interleave_chunk, c.idle_chunk), (64, 4096));
    }

    #[test]
    fn sched_config_env_defaults() {
        let c = SchedConfig::from_env(4);
        assert_eq!(c.max_slots, 4);
        assert!(c.interleave_chunk > 0 && c.idle_chunk >= c.interleave_chunk);
    }
}
