//! 추론 안전장치(서킷 브레이커·스톱 필터·요청 정리 RAII 가드).
//!
//! - NaN/Inf 로짓 감지 시 즉시 생성 중단 경고를 남긴다.
//! - 동일 토큰 ID 연속 반복(`DS_MAX_REPEAT_TOKEN`, 기본 64) 시 생성을 중단한다.
//! - 스톱 토큰 ID/문자열 시퀀스를 토큰 단위로 순차 검사하고 이후 토큰을 폐기한다.
//! - 멀티바이트 UTF-8 토큰 경계를 안전하게 버퍼링한다.

use ds_core::Utf8StreamDecoder;

/// 동일 토큰 연속 반복 서킷 브레이커 기본 임계값.
pub const DEFAULT_MAX_REPEAT_TOKEN: usize = 64;

/// 환경변수 문자열을 반복 임계값으로 해석한다.
///
/// 양의 정수만 허용하며, 미설정·0·파싱 실패 시 기본값 64로 폴백한다.
pub fn parse_max_repeat_token(raw: Option<&str>) -> usize {
    match raw.map(str::trim).and_then(|s| s.parse::<usize>().ok()) {
        Some(limit) if limit > 0 => limit,
        _ => DEFAULT_MAX_REPEAT_TOKEN,
    }
}

/// `DS_MAX_REPEAT_TOKEN` 환경변수 기반 반복 임계값(기본 64).
pub fn max_repeat_token_limit() -> usize {
    parse_max_repeat_token(std::env::var("DS_MAX_REPEAT_TOKEN").ok().as_deref())
}

/// 로짓 슬라이스에서 첫 번째 비유한(NaN/±Inf) 원소 `(index, value)`를 찾는다.
pub fn first_non_finite_logit(logits: &[f32]) -> Option<(usize, f32)> {
    logits
        .iter()
        .enumerate()
        .find_map(|(idx, &value)| (!value.is_finite()).then_some((idx, value)))
}

/// 비유한 로짓이 있으면 경고 로그를 남기고 `true`를 반환한다.
pub fn reject_non_finite_logits(stage: &str, logits: &[f32]) -> bool {
    let Some((idx, value)) = first_non_finite_logit(logits) else {
        return false;
    };
    let nan_count = logits.iter().filter(|value| value.is_nan()).count();
    let inf_count = logits.iter().filter(|value| value.is_infinite()).count();
    eprintln!(
        "[circuit-breaker] 로짓 NaN/Inf 감지(stage={stage}, index={idx}, value={value}, nan={nan_count}, inf={inf_count}) — 생성을 중단합니다"
    );
    true
}

/// 동일 토큰 ID 연속 반복 감지기.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepeatTokenGuard {
    limit: usize,
    last_token: Option<u32>,
    streak: usize,
    tripped: bool,
}

impl RepeatTokenGuard {
    /// `limit`회 연속 동일 토큰(최소 1)에서 트립하는 가드를 만든다.
    pub fn new(limit: usize) -> Self {
        Self {
            limit: limit.max(1),
            last_token: None,
            streak: 0,
            tripped: false,
        }
    }

    /// 토큰을 관찰한다. 임계값 도달 시 `true`를 반환하고 이후 계속 `true`다.
    pub fn observe(&mut self, token_id: u32) -> bool {
        if self.tripped {
            return true;
        }
        if self.last_token == Some(token_id) {
            self.streak = self.streak.saturating_add(1);
        } else {
            self.last_token = Some(token_id);
            self.streak = 1;
        }
        if self.streak >= self.limit {
            self.tripped = true;
            return true;
        }
        false
    }

    pub fn limit(&self) -> usize {
        self.limit
    }

    pub fn streak(&self) -> usize {
        self.streak
    }

    pub fn tripped(&self) -> bool {
        self.tripped
    }
}

/// 임계값이 있는 스톱 시퀀스 필터.
///
/// 입력 텍스트에서 가장 이른 스톱 시퀀스를 찾아 그 직전까지만 방출하고,
/// 시퀀스의 접두와 일치할 수 있는 꼬리는 다음 조각을 위해 보류한다.
#[derive(Debug, Clone, Default)]
pub struct StopSequenceFilter {
    sequences: Vec<String>,
    pending: String,
    stopped: bool,
    matched: Option<String>,
}

impl StopSequenceFilter {
    pub fn new(sequences: Vec<String>) -> Self {
        Self {
            sequences: sequences
                .into_iter()
                .filter(|sequence| !sequence.is_empty())
                .collect(),
            pending: String::new(),
            stopped: false,
            matched: None,
        }
    }

    /// 텍스트 조각을 추가하고 스톱 시퀀스 이전의 안전한 텍스트만 반환한다.
    pub fn push(&mut self, piece: &str) -> String {
        if self.stopped || piece.is_empty() {
            return String::new();
        }
        if self.sequences.is_empty() {
            return piece.to_string();
        }
        self.pending.push_str(piece);

        let mut earliest: Option<(usize, usize, usize)> = None;
        for (seq_idx, sequence) in self.sequences.iter().enumerate() {
            if let Some(pos) = self.pending.find(sequence.as_str()) {
                let candidate = (pos, sequence.len(), seq_idx);
                let better = earliest.map_or(true, |current| {
                    candidate.0 < current.0
                        || (candidate.0 == current.0 && candidate.1 > current.1)
                });
                if better {
                    earliest = Some(candidate);
                }
            }
        }
        if let Some((pos, _len, seq_idx)) = earliest {
            let emitted = self.pending[..pos].to_string();
            self.matched = Some(self.sequences[seq_idx].clone());
            self.pending.clear();
            self.stopped = true;
            return emitted;
        }

        // 완전 일치는 아직 없음: 스톱 시퀀스의 접두가 될 수 있는 최장 접미를 보류한다.
        let mut hold = 0usize;
        for sequence in &self.sequences {
            let max_len = sequence.len().min(self.pending.len());
            for len in (1..=max_len).rev() {
                if !sequence.is_char_boundary(len)
                    || !self.pending.is_char_boundary(self.pending.len() - len)
                {
                    continue;
                }
                if self.pending.ends_with(&sequence[..len]) {
                    if len > hold {
                        hold = len;
                    }
                    break;
                }
            }
        }
        let split = self.pending.len() - hold;
        let emitted = self.pending[..split].to_string();
        let rest = self.pending[split..].to_string();
        self.pending = rest;
        emitted
    }

    /// 필터가 스톱 시퀀스를 매칭했는지.
    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// 매칭된 스톱 시퀀스(있는 경우).
    pub fn matched_sequence(&self) -> Option<&str> {
        self.matched.as_deref()
    }

    /// 종료 시 보류 중인 비스톱 텍스트를 방출한다.
    pub fn finish(&mut self) -> String {
        if self.stopped {
            self.pending.clear();
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }
}

/// 스톱 조건 사유.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// 템플릿 스톱 토큰 ID 매칭.
    StopToken,
    /// 스톱 문자열 시퀀스 매칭.
    StopSequence,
    /// 반복 서킷 브레이커 트립.
    CircuitBreaker,
}

/// 한 토큰 처리 결과.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenFlow {
    /// 계속 진행하며, 방출할 텍스트 조각(빈 문자열 가능).
    Continue(String),
    /// 즉시 중단하며, 방출할 접두 텍스트와 중단 사유.
    Stop {
        emitted: String,
        reason: StopReason,
    },
}

/// 토큰 1개 단위의 순차 디코딩·스톱·반복 필터.
#[derive(Debug)]
pub struct DecodeOutputFilter {
    utf8: Utf8StreamDecoder,
    stop_sequences: StopSequenceFilter,
    stop_token_ids: Vec<u32>,
    repeat: RepeatTokenGuard,
    stopped: Option<StopReason>,
}

impl DecodeOutputFilter {
    pub fn new(stop_token_ids: Vec<u32>, stop_sequences: Vec<String>, max_repeat: usize) -> Self {
        Self {
            utf8: Utf8StreamDecoder::new(),
            stop_sequences: StopSequenceFilter::new(stop_sequences),
            stop_token_ids,
            repeat: RepeatTokenGuard::new(max_repeat),
            stopped: None,
        }
    }

    /// 토큰이 스톱 토큰 ID인지.
    pub fn is_stop_token(&self, token_id: u32) -> bool {
        self.stop_token_ids.contains(&token_id)
    }

    /// 현재 중단 상태(중단 전이면 `None`).
    pub fn stop_reason(&self) -> Option<StopReason> {
        self.stopped
    }

    /// 토큰 1개를 순차 처리한다.
    ///
    /// 이미 중단된 뒤 들어온 토큰은 모두 폐기된다.
    pub fn push_token(&mut self, token_id: u32, bytes: Option<&[u8]>) -> TokenFlow {
        if let Some(reason) = self.stopped {
            return TokenFlow::Stop {
                emitted: String::new(),
                reason,
            };
        }
        if self.stop_token_ids.contains(&token_id) {
            self.stopped = Some(StopReason::StopToken);
            return TokenFlow::Stop {
                emitted: String::new(),
                reason: StopReason::StopToken,
            };
        }

        let mut emitted = String::new();
        if let Some(bytes) = bytes {
            let text = self.utf8.push(bytes);
            if !text.is_empty() {
                emitted.push_str(&self.stop_sequences.push(&text));
            }
            if self.stop_sequences.is_stopped() {
                self.stopped = Some(StopReason::StopSequence);
                return TokenFlow::Stop {
                    emitted,
                    reason: StopReason::StopSequence,
                };
            }
        }

        if self.repeat.observe(token_id) {
            eprintln!(
                "[circuit-breaker] 동일 토큰 ID 연속 {}회 반복 감지(token_id={token_id}) — 생성을 중단합니다",
                self.repeat.limit()
            );
            self.stopped = Some(StopReason::CircuitBreaker);
            return TokenFlow::Stop {
                emitted,
                reason: StopReason::CircuitBreaker,
            };
        }
        TokenFlow::Continue(emitted)
    }

    /// 남은 UTF-8 꼬리와 스톱 필터 보류분을 정리해 방출한다.
    pub fn finish(&mut self) -> String {
        let mut out = String::new();
        let tail = self.utf8.finish();
        if !tail.is_empty() && !self.stop_sequences.is_stopped() {
            out.push_str(&self.stop_sequences.push(&tail));
        }
        out.push_str(&self.stop_sequences.finish());
        out
    }
}

/// 스코프 종료(정상·오류·panic/drop) 시 클로저를 1회 실행하는 RAII 가드.
pub struct ScopeDropGuard<F: FnMut()> {
    on_drop: Option<F>,
}

impl<F: FnMut()> ScopeDropGuard<F> {
    pub fn new(on_drop: F) -> Self {
        Self {
            on_drop: Some(on_drop),
        }
    }

    /// 정상 완료 경로에서 정리 콜백을 실행하지 않도록 가드를 해제한다.
    pub fn disarm(&mut self) {
        self.on_drop = None;
    }
}

impl<F: FnMut()> Drop for ScopeDropGuard<F> {
    fn drop(&mut self) {
        if let Some(mut on_drop) = self.on_drop.take() {
            on_drop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    #[test]
    fn non_finite_logit_detection_covers_nan_inf_and_finite() {
        assert_eq!(first_non_finite_logit(&[1.0, 2.0, -3.5]), None);
        let (idx, val) = first_non_finite_logit(&[f32::NAN, 1.0]).unwrap();
        assert_eq!(idx, 0);
        assert!(val.is_nan());
        let (idx, val) = first_non_finite_logit(&[0.0, f32::INFINITY, 1.0]).unwrap();
        assert_eq!(idx, 1);
        assert!(val.is_infinite() && val.is_sign_positive());
        let (idx, val) = first_non_finite_logit(&[0.0, f32::NEG_INFINITY]).unwrap();
        assert_eq!(idx, 1);
        assert!(val.is_infinite() && val.is_sign_negative());
        assert!(reject_non_finite_logits("test", &[1.0, f32::NAN]));
        assert!(!reject_non_finite_logits("test", &[1.0, 2.0]));
    }

    #[test]
    fn max_repeat_env_parser_defaults_to_64_and_accepts_positive_override() {
        assert_eq!(DEFAULT_MAX_REPEAT_TOKEN, 64);
        assert_eq!(parse_max_repeat_token(None), 64);
        assert_eq!(parse_max_repeat_token(Some("")), 64);
        assert_eq!(parse_max_repeat_token(Some("0")), 64);
        assert_eq!(parse_max_repeat_token(Some("-1")), 64);
        assert_eq!(parse_max_repeat_token(Some("abc")), 64);
        assert_eq!(parse_max_repeat_token(Some("64")), 64);
        assert_eq!(parse_max_repeat_token(Some(" 128 ")), 128);
    }

    #[test]
    fn repeat_guard_trips_on_64th_identical_token_and_resets_on_change() {
        let mut guard = RepeatTokenGuard::new(DEFAULT_MAX_REPEAT_TOKEN);
        for count in 1..=63usize {
            assert!(!guard.observe(7), "count={count}");
        }
        assert_eq!(guard.streak(), 63);
        assert!(guard.observe(7));
        assert!(guard.tripped());
        assert_eq!(guard.streak(), 64);
        // 트립 후에는 계속 true.
        assert!(guard.observe(7));

        let mut guard = RepeatTokenGuard::new(DEFAULT_MAX_REPEAT_TOKEN);
        for _ in 0..63 {
            assert!(!guard.observe(7));
        }
        // 다른 토큰으로 연속이 끊기면 초기화된다.
        assert!(!guard.observe(8));
        assert_eq!(guard.streak(), 1);
        assert!(!guard.tripped());
        assert!(!guard.observe(8));
        assert_eq!(guard.streak(), 2);

        // 커스텀 임계값.
        let mut custom = RepeatTokenGuard::new(3);
        assert!(!custom.observe(1));
        assert!(!custom.observe(1));
        assert!(custom.observe(1));
        assert!(custom.tripped());
    }

    #[test]
    fn decode_filter_stops_on_stop_token_and_discards_following_tokens() {
        let mut filter = DecodeOutputFilter::new(vec![9], vec![], 64);
        let mut out = String::new();
        let flows = [(1u32, b'A'), (2, b'B'), (9, b'!'), (3, b'C'), (4, b'D')];
        let mut stopped_at = None;
        for (idx, (token, byte)) in flows.iter().enumerate() {
            match filter.push_token(*token, Some(&[*byte])) {
                TokenFlow::Continue(piece) => out.push_str(&piece),
                TokenFlow::Stop { emitted, reason } => {
                    out.push_str(&emitted);
                    stopped_at = Some((idx, reason));
                    break;
                }
            }
        }
        assert_eq!(out, "AB");
        assert_eq!(stopped_at, Some((2, StopReason::StopToken)));
        assert_eq!(filter.stop_reason(), Some(StopReason::StopToken));
        // 이미 중단된 뒤 들어온 토큰은 폐기된다.
        assert_eq!(
            filter.push_token(3, Some(b"C")),
            TokenFlow::Stop {
                emitted: String::new(),
                reason: StopReason::StopToken,
            }
        );
        assert_eq!(filter.finish(), "");
    }

    #[test]
    fn stop_sequence_matches_across_tokens_and_drops_later_accepted_tokens() {
        // 한 투기적 창에서 확정된 16개 토큰을 순차 처리한다.
        let mut filter = DecodeOutputFilter::new(vec![], vec!["STOP".into()], 64);
        let tokens = ["h", "i", "S", "TO", "P", "after1", "after2"];
        let mut out = String::new();
        for (idx, token) in tokens.iter().enumerate().take(16) {
            match filter.push_token(idx as u32, Some(token.as_bytes())) {
                TokenFlow::Continue(piece) => out.push_str(&piece),
                TokenFlow::Stop { emitted, reason } => {
                    out.push_str(&emitted);
                    assert_eq!(reason, StopReason::StopSequence);
                    assert_eq!(idx, 4);
                    break;
                }
            }
        }
        assert_eq!(out, "hi");
        assert_eq!(filter.stop_reason(), Some(StopReason::StopSequence));
        assert_eq!(filter.finish(), "");
        // 중단 이후 토큰은 추가 출력 없음.
        assert!(matches!(
            filter.push_token(99, Some(b"late")),
            TokenFlow::Stop {
                reason: StopReason::StopSequence,
                ..
            }
        ));
    }

    #[test]
    fn spec_window_up_to_16_tokens_stops_and_discards_remaining_tokens() {
        // 16개 수락 토큰 중 12번째에서 스톱 시퀀스 매칭: 이후 4개는 폐기된다.
        let mut filter = DecodeOutputFilter::new(vec![], vec!["<END>".to_string()], 64);
        let mut tokens: Vec<String> = (0..12).map(|i| format!("{i},")).collect();
        tokens.extend(["<E".to_string(), "ND>".to_string()]);
        tokens.extend(["tail1".to_string(), "tail2".to_string()]);
        assert_eq!(tokens.len(), 16);
        let mut out = String::new();
        let mut reason = None;
        for (idx, token) in tokens.iter().enumerate() {
            match filter.push_token(idx as u32, Some(token.as_bytes())) {
                TokenFlow::Continue(piece) => out.push_str(&piece),
                TokenFlow::Stop { emitted, reason: r } => {
                    out.push_str(&emitted);
                    reason = Some(r);
                    assert_eq!(idx, 13);
                    break;
                }
            }
        }
        let expected: String = (0..12).map(|i| format!("{i},")).collect();
        assert_eq!(out, expected);
        assert_eq!(reason, Some(StopReason::StopSequence));
        assert_eq!(filter.finish(), "");
    }

    #[test]
    fn stop_sequence_inside_token_emits_only_prefix() {
        let mut filter = DecodeOutputFilter::new(vec![], vec!["END".into()], 64);
        match filter.push_token(1, Some(b"abcENDdef")) {
            TokenFlow::Stop { emitted, reason } => {
                assert_eq!(emitted, "abc");
                assert_eq!(reason, StopReason::StopSequence);
            }
            other => panic!("예상치 못한 결과: {other:?}"),
        }
        assert_eq!(filter.finish(), "");
    }

    #[test]
    fn stop_sequence_filter_holds_prefix_and_flushes_on_finish() {
        let mut stop = StopSequenceFilter::new(vec!["STOP".into()]);
        assert_eq!(stop.push("AB"), "AB");
        assert_eq!(stop.push("ST"), "");
        assert!(!stop.is_stopped());
        assert_eq!(stop.finish(), "ST");

        let mut filter = DecodeOutputFilter::new(vec![], vec!["STOP".into()], 64);
        assert_eq!(
            filter.push_token(1, Some(b"ABST")),
            TokenFlow::Continue("AB".into())
        );
        assert_eq!(filter.finish(), "ST");
    }

    #[test]
    fn utf8_multibyte_split_across_tokens_is_not_broken_and_sequential_filter_preserves_it() {
        // "한" = ED 95 9C, "글" = EA B8 80 을 토큰 경계에서 쪼갠다.
        let mut filter = DecodeOutputFilter::new(vec![], vec!["끝".into()], 64);
        let pieces: [&[u8]; 6] = [
            &[0xED, 0x95],
            &[0x9C],
            &[0xEA],
            &[0xB8, 0x80],
            "끝".as_bytes(),
            b"tail",
        ];
        let mut out = String::new();
        let mut reason = None;
        for (idx, bytes) in pieces.iter().enumerate() {
            match filter.push_token(idx as u32, Some(bytes)) {
                TokenFlow::Continue(piece) => {
                    assert!(!piece.contains(char::REPLACEMENT_CHARACTER));
                    out.push_str(&piece);
                }
                TokenFlow::Stop { emitted, reason: r } => {
                    assert!(!emitted.contains(char::REPLACEMENT_CHARACTER));
                    out.push_str(&emitted);
                    reason = Some(r);
                    break;
                }
            }
        }
        assert_eq!(out, "한글");
        assert_eq!(reason, Some(StopReason::StopSequence));
        assert_eq!(filter.finish(), "");
    }

    #[test]
    fn decode_filter_circuit_breaker_stops_on_64th_repeat() {
        let mut filter = DecodeOutputFilter::new(vec![], vec![], DEFAULT_MAX_REPEAT_TOKEN);
        let mut out = String::new();
        for i in 0..70u32 {
            match filter.push_token(5, Some(b"x")) {
                TokenFlow::Continue(piece) => out.push_str(&piece),
                TokenFlow::Stop { emitted, reason } => {
                    out.push_str(&emitted);
                    assert_eq!(reason, StopReason::CircuitBreaker);
                    assert_eq!(i, 63);
                    break;
                }
            }
        }
        assert_eq!(out.len(), 64);
        assert_eq!(filter.stop_reason(), Some(StopReason::CircuitBreaker));
    }

    #[test]
    fn scope_drop_guard_runs_on_success_error_and_panic() {
        let counter = Arc::new(AtomicUsize::new(0));
        {
            let c = Arc::clone(&counter);
            let _guard = ScopeDropGuard::new(move || {
                c.fetch_add(1, Ordering::SeqCst);
            });
        }
        assert_eq!(counter.load(Ordering::SeqCst), 1);

        let result: Result<(), &str> = (|| {
            let c = Arc::clone(&counter);
            let _guard = ScopeDropGuard::new(move || {
                c.fetch_add(1, Ordering::SeqCst);
            });
            Err("failure")
        })();
        assert!(result.is_err());
        assert_eq!(counter.load(Ordering::SeqCst), 2);

        let unwound = catch_unwind(AssertUnwindSafe(|| {
            let c = Arc::clone(&counter);
            let _guard = ScopeDropGuard::new(move || {
                c.fetch_add(1, Ordering::SeqCst);
            });
            panic!("boom");
        }));
        assert!(unwound.is_err());
        assert_eq!(counter.load(Ordering::SeqCst), 3);
    }
}
