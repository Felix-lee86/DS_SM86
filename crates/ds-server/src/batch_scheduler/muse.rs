//! Muse GPU 슬롯 어댑터. 엔진이 샘플러와 다음 토큰을 슬롯별로 보존한다.
use super::*;
use ds_models::engine::{MuseBatchInput, UnifiedPrefill};
use ds_models::selective_prefill::{select_prompt_tokens, SelectivePrefillConfig};

pub fn spawn_muse(
    engine: Arc<Mutex<InferenceEngine>>,
    cfg: SchedConfig,
    timeout: Duration,
) -> Result<SchedHandle<Qwen4Req, CompletionStats>, String> {
    let (tx, rx) = mpsc::channel();
    let n = cfg.max_slots;
    std::thread::Builder::new()
        .name("ds-c4-muse".into())
        .spawn(move || {
            let mut scheduler = Scheduler::new(cfg);
            let mut runs: Vec<_> = (0..n).map(|_| None).collect();
            loop {
                if scheduler.is_idle() {
                    let Ok(job) = rx.recv() else { return };
                    scheduler.submit(job);
                }
                while let Ok(job) = rx.try_recv() {
                    scheduler.submit(job)
                }
                let mut eng = engine.lock().unwrap_or_else(|p| p.into_inner());
                scheduler.tick(&mut MuseBackend {
                    eng: &mut eng,
                    runs: &mut runs,
                });
            }
        })
        .map_err(|e| e.to_string())?;
    eprintln!(
        "[c4] Muse 슬롯 {n}, 디코드 중 {} / 유휴 {} 토큰",
        cfg.interleave_chunk, cfg.idle_chunk
    );
    Ok(SchedHandle::new(tx, timeout, n))
}

struct Run {
    tokens: Vec<u32>,
    boundary: usize,
    cache: bool,
    greedy: bool,
    filter: DecodeOutputFilter,
    pos: usize,
    limit: usize,
    start: Instant,
    decode_start: Option<Instant>,
    stopped: bool,
    stats: CompletionStats,
}

struct MuseBackend<'a> {
    eng: &'a mut InferenceEngine,
    runs: &'a mut [Option<Run>],
}

impl Run {
    /// 이번 프리필 구간 끝: 시스템 경계(공유 Prefix 저장 지점) 전이면 경계, 아니면 프롬프트 끝.
    fn chunk_end(&self) -> usize {
        if self.pos < self.boundary {
            self.boundary
        } else {
            self.tokens.len()
        }
    }
}

impl MuseBackend<'_> {
    /// 동시 입장 후 첫 슬롯이 새로 저장한 스냅샷도 첫 프리필 직전에 조회한다.
    fn restore_first(&mut self, slot: usize) -> Result<(), String> {
        let r = self.runs[slot].as_mut().ok_or("Muse 요청 없음")?;
        if r.pos == 0 && r.cache {
            r.pos = self
                .eng
                .restore_slot_prefix(slot, &r.tokens)
                .map_err(|e| e.to_string())?;
            r.stats.cached_toks = r.pos;
        }
        Ok(())
    }

    /// 프리필 `n`토큰 확정: 구간 끝이면 공유 Prefix 저장.
    fn advance_prefill(&mut self, slot: usize, n: usize, head: bool) -> Result<(), String> {
        let r = self.runs[slot].as_mut().ok_or("Muse 요청 없음")?;
        let end = r.chunk_end();
        r.pos += n;
        r.stats.prefill_toks += n;
        if r.cache && r.pos == end {
            self.eng
                .save_slot_prefix(slot, &r.tokens[..end], head)
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// 프롬프트 끝까지 확정됐으면 디코드 시계를 시작하고 `true`.
    fn prefill_done(&mut self, slot: usize) -> bool {
        let Some(r) = self.runs[slot].as_mut() else { return false };
        let done = r.pos == r.tokens.len();
        if done {
            r.decode_start = Some(Instant::now())
        }
        done
    }

    /// 디코드 창(커밋 토큰) → 출력 필터·통계 → 슬롯별 텍스트. `dt`: 이번 라운드 엔진 시간(ms).
    fn emit_windows(
        &mut self,
        slots: &[usize],
        windows: Vec<ds_core::CommittedWindow>,
        dt: f64,
    ) -> Result<Vec<SlotStep>, String> {
        let mut steps = Vec::with_capacity(slots.len());
        for (&s, w) in slots.iter().zip(windows) {
            let r = self.runs[s].as_mut().unwrap();
            let stats = &mut r.stats;
            stats.decode_rounds += 1;
            stats.spec_rounds += usize::from(w.proposed_draft_tokens > 0);
            stats.engine_round_ms += dt;
            r.pos += w.tokens.len();
            r.stopped = w.tokens.is_empty();
            let mut text = String::new();
            for token in w.tokens {
                let bytes = if r.filter.is_stop_token(token) {
                    None
                } else {
                    self.eng
                        .tokenizer()
                        .token_bytes(token, false)
                        .map_err(|e| e.to_string())?
                };
                match r.filter.push_token(token, bytes.as_deref()) {
                    TokenFlow::Continue(piece) => {
                        stats.decode_toks += 1;
                        text.push_str(&piece)
                    }
                    TokenFlow::Stop { emitted, reason } => {
                        text.push_str(&emitted);
                        stats.decode_toks += usize::from(reason != StopReason::StopToken);
                        r.stopped = true;
                        break;
                    }
                }
                if stats.decode_toks >= r.limit {
                    break;
                }
            }
            stats.output.push_str(&text);
            steps.push(SlotStep {
                text,
                done: r.stopped || stats.decode_toks >= r.limit,
            });
        }
        Ok(steps)
    }
}

impl SlotBackend for MuseBackend<'_> {
    type Req = Qwen4Req;
    type Stats = CompletionStats;

    fn begin(&mut self, slot: usize, req: &Self::Req) -> Result<bool, String> {
        let start = Instant::now();
        self.eng.reset_slot(slot).map_err(|e| e.to_string())?;
        self.eng
            .set_slot_sampler(slot, req.sampler)
            .map_err(|e| e.to_string())?;
        // JSON 제약(배타 입장 B=1): 프리필 헤드 Host 로짓 + `step_single_slot` 마스킹. 공유 Prefix 조회 전에 설치한다.
        self.eng
            .begin_slot_json(&req.messages, req.reasoning)
            .map_err(|e| e.to_string())?;
        let tok = self.eng.tokenizer();
        let prompt =
            crate::format_chat_prompt(crate::ModelKind::Muse, tok, &req.messages, req.reasoning)?;
        let mut tokens = tok.encode(&prompt).map_err(|e| e.to_string())?;
        let images: Vec<_> = req.messages.iter().flat_map(|m| m.images.iter()).collect();
        let cache = images.is_empty() && self.eng.shared_prefix_enabled();
        // 시스템 메시지 경계에서 링 전체를 보존한다. 캐시를 끈 콜드 요청도 같은 행 수로 계산한다.
        let mut boundary = 0;
        if images.is_empty() {
            let sel = select_prompt_tokens(&tokens, SelectivePrefillConfig::from_env());
            if sel.applied {
                tokens = sel.tokens
            } else if req.messages.first().is_some_and(|m| {
                matches!(m.role, ds_core::Role::System | ds_core::Role::Developer) || !m.tools.is_empty()
            }) {
                if let Some(eot) = tok.token_id("<|eot|>") {
                    boundary = tokens.iter().position(|&id| id == eot).map_or(0, |p| p + 1);
                }
            }
        } else {
            tokens = self
                .eng
                .expand_slot_images(slot, &tokens, &images)
                .map_err(|e| e.to_string())?;
        }
        let ctx = self
            .eng
            .muse_slot_layout()
            .ok_or("Muse 슬롯 없음")?
            .slot_ctx;
        if tokens.is_empty() || tokens.len() >= ctx {
            return Err(format!(
                "Muse 입력 길이 {} 또는 컨텍스트 {ctx} 오류",
                tokens.len()
            ));
        }
        let filter = DecodeOutputFilter::new(
            self.eng
                .decode_stop_token_ids()
                .map_err(|e| e.to_string())?,
            self.eng.stop_sequences().to_vec(),
            max_repeat_token_limit(),
        );
        let limit = req
            .max_tokens
            .unwrap_or_else(|| self.eng.max_new_tokens())
            .min(ctx - tokens.len());
        let mut run = Run {
            tokens,
            boundary,
            cache,
            greedy: req.sampler.is_greedy(),
            filter,
            pos: 0,
            limit,
            start,
            decode_start: None,
            stopped: false,
            stats: CompletionStats::default(),
        };
        if cache {
            run.pos = self
                .eng
                .restore_slot_prefix(slot, &run.tokens)
                .map_err(|e| e.to_string())?;
            run.stats.cached_toks = run.pos;
        }
        let ready = run.pos == run.tokens.len();
        if ready {
            run.decode_start = Some(Instant::now())
        }
        self.runs[slot] = Some(run);
        Ok(ready)
    }

    fn prefill(&mut self, slot: usize, max_chunk: usize, _: bool) -> Result<bool, String> {
        self.restore_first(slot)?;
        let r = self.runs[slot].as_mut().ok_or("Muse 요청 없음")?;
        let len = r.tokens.len();
        if r.pos < len {
            let end = r.chunk_end();
            let head = end == len && len - r.pos <= max_chunk;
            let n = self
                .eng
                .prefill_step(slot, &r.tokens[r.pos..end], r.pos, max_chunk, head)
                .map_err(|e| e.to_string())?;
            self.advance_prefill(slot, n, head)?;
        }
        Ok(self.prefill_done(slot))
    }

    /// [C4-P27-2] 디코드 슬롯(≤3) 1라운드 + 프리필 슬롯 P행을 통합 1-Pass로. 부적격이면 토큰을 꺼내기 전에 `None`.
    fn unified_step(
        &mut self,
        slots: &[usize],
        pf: usize,
        max_chunk: usize,
    ) -> Result<Option<(Vec<SlotStep>, bool)>, String> {
        self.restore_first(pf)?;
        let r = self.runs[pf].as_ref().ok_or("Muse 요청 없음")?;
        let len = r.tokens.len();
        if r.pos >= len {
            return Ok(None);
        }
        let stop = r.chunk_end().min(r.pos + max_chunk);
        let upf = UnifiedPrefill { slot: pf, pos: r.pos, tokens: &r.tokens[r.pos..stop], ends_prompt: stop == len };
        let mut pairs = Vec::with_capacity(slots.len());
        for &s in slots {
            pairs.push((s, self.runs[s].as_ref().ok_or("Muse 요청 없음")?.pos));
        }
        let Some(shape) = self.eng.plan_unified(&pairs, &upf) else {
            return Ok(None);
        };
        let t = Instant::now();
        let mut inputs = Vec::with_capacity(slots.len());
        for &(slot, pos) in &pairs {
            let token = self.eng.slot_next_token(slot).map_err(|e| e.to_string())?;
            inputs.push(MuseBatchInput { slot, pos, token });
        }
        let out = self.eng.step_unified(&inputs, upf, shape).map_err(|e| e.to_string())?;
        self.advance_prefill(pf, out.prefilled, shape.head)?;
        let steps = self.emit_windows(slots, out.windows, t.elapsed().as_secs_f64() * 1000.)?;
        Ok(Some((steps, self.prefill_done(pf))))
    }

    fn decode(&mut self, slots: &[usize]) -> Result<Vec<SlotStep>, String> {
        let t = Instant::now();
        let windows = if let [s] = slots {
            vec![self.eng.step_single_slot(*s).map_err(|e| e.to_string())?]
        } else {
            let mut inputs = Vec::with_capacity(slots.len());
            let mut greedy = true;
            for &slot in slots {
                let run = self.runs[slot].as_ref().ok_or("Muse 요청 없음")?;
                greedy &= run.greedy;
                let token = self.eng.slot_next_token(slot).map_err(|e| e.to_string())?;
                inputs.push(MuseBatchInput {
                    slot,
                    pos: run.pos,
                    token,
                });
            }
            if self.eng.slot_json_active() {
                return Err("JSON 제약 슬롯은 단독(B=1)으로만 디코드한다".into());
            }
            // [C4-P26-2A2] B=2..4 + DFlash2 → 배치 Spec(B×K ≤ 16, 슬롯당 acc_b 토큰). 아니면 기존 배치 AR.
            if self.eng.batch_spec_ready(&inputs) {
                self.eng.step_batch_spec(&inputs).map_err(|e| e.to_string())?
            } else {
                self.eng.step_batch_ar(&inputs).map_err(|e| e.to_string())?;
                if greedy {
                    self.eng
                        .read_batch_tokens(inputs.len())
                        .map_err(|e| e.to_string())?;
                } else {
                    self.eng
                        .read_batch_logits(inputs.len())
                        .map_err(|e| e.to_string())?;
                }
                inputs
                    .into_iter()
                    .map(|i| ds_core::CommittedWindow {
                        tokens: vec![i.token],
                        ..Default::default()
                    })
                    .collect()
            }
        };
        self.emit_windows(slots, windows, t.elapsed().as_secs_f64() * 1000.)
    }

    fn finish(&mut self, slot: usize, cancelled: bool) -> (String, CompletionStats) {
        if let Err(e) = self.eng.reset_slot(slot) {
            eprintln!("[Muse] 슬롯 {slot} 초기화 실패: {e}")
        }
        self.eng.clear_slot_json();
        let Some(mut r) = self.runs[slot].take() else {
            return Default::default();
        };
        let tail = if cancelled {
            String::new()
        } else {
            r.filter.finish()
        };
        let mut stats = r.stats;
        stats.output.push_str(&tail);
        stats.reached_length = !cancelled && !r.stopped && stats.decode_toks >= r.limit;
        if let Some(t) = r.decode_start {
            let secs = t.elapsed().as_secs_f64().max(1e-9);
            stats.prefill_tps = stats.prefill_toks as f64 / (t - r.start).as_secs_f64().max(1e-9);
            stats.decode_tps = stats.decode_toks as f64 / secs;
            let rounds = stats.decode_rounds.max(1) as f64;
            stats.engine_round_ms /= rounds;
            stats.http_round_ms = secs * 1000. / rounds;
        }
        (tail, stats)
    }
}
