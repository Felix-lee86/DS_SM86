//! 무동기화·논블로킹 온라인 검증 수집기.
//!
//! 추론 스레드는 고정 크기 SPSC 링 버퍼에 레코드를 밀어넣기만 하며(절대 블록하지 않음),
//! 백그라운드 플러시 스레드가 배치/주기 단위로 JSONL 샤드 파일을 생성한다.
//! 링 버퍼가 가득 차면 drop-on-full로 즉시 폐기하고 `dropped_total`만 증가시킨다.
//! 샤드는 `.tmp`에 완전히 기록한 뒤 `.shard`로 atomic rename 하여 부분 파일을 노출하지 않는다.
//! 외부 크레이트 추가 없이 `--offline` 빌드를 유지하기 위해 JSONL 직렬화는 직접 수행한다.

use std::cell::UnsafeCell;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// 레코드 스키마 버전.
pub const SCHEMA_VER: u32 = 1;
const DEFAULT_DIR: &str = "online_collect";
const DEFAULT_PREFIX_LEN: usize = 256;
const DEFAULT_RING_CAP: usize = 4096;
const DEFAULT_FLUSH_BATCH: usize = 256;
const DEFAULT_FLUSH_MS: u64 = 2000;

/// 환경변수 기반 수집기 설정.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OnlineCollectConfig {
    pub enabled: bool,
    pub dir: PathBuf,
    pub prefix_len: usize,
    pub topk: bool,
    pub ring_cap: usize,
    pub flush_batch: usize,
    pub flush_ms: u64,
}

impl Default for OnlineCollectConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            dir: PathBuf::from(DEFAULT_DIR),
            prefix_len: DEFAULT_PREFIX_LEN,
            topk: false,
            ring_cap: DEFAULT_RING_CAP,
            flush_batch: DEFAULT_FLUSH_BATCH,
            flush_ms: DEFAULT_FLUSH_MS,
        }
    }
}

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|v| *v > 0)
        .unwrap_or(default)
}

impl OnlineCollectConfig {
    /// 환경변수에서 설정을 읽는다.
    pub fn from_env() -> Self {
        let defaults = Self::default();
        let enabled = std::env::var("DS_ONLINE_COLLECT")
            .map(|v| v.trim() == "1")
            .unwrap_or(false);
        let dir = std::env::var("DS_ONLINE_COLLECT_DIR")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(PathBuf::from)
            .unwrap_or(defaults.dir);
        let topk = std::env::var("DS_ONLINE_COLLECT_TOPK")
            .map(|v| v.trim() == "1")
            .unwrap_or(false);
        Self {
            enabled,
            dir,
            prefix_len: env_usize("DS_ONLINE_COLLECT_PREFIX_LEN", DEFAULT_PREFIX_LEN),
            topk,
            ring_cap: env_usize("DS_ONLINE_COLLECT_RING_CAP", DEFAULT_RING_CAP),
            flush_batch: env_usize("DS_ONLINE_COLLECT_FLUSH_BATCH", DEFAULT_FLUSH_BATCH),
            flush_ms: env_usize("DS_ONLINE_COLLECT_FLUSH_MS", DEFAULT_FLUSH_MS as usize) as u64,
        }
    }
}

/// 검증 표본 1건. `top_k_ids`/`top_k_logits`는 `DS_ONLINE_COLLECT_TOPK=1`일 때만 채운다.
#[derive(Clone, Debug, PartialEq)]
pub struct VerifyCollectRecord {
    pub schema_ver: u32,
    pub model_type: String,
    pub config_sha256: String,
    pub req_id: String,
    pub step_idx: u64,
    pub ts_ms: u64,
    pub temperature: f32,
    pub prefix_token_ids: Vec<u32>,
    pub draft_token_ids: Vec<u32>,
    pub accepted_len: u32,
    pub mismatch_pos: u32,
    pub target_token_id: u32,
    pub top_k_ids: Option<Vec<u32>>,
    pub top_k_logits: Option<Vec<f32>>,
}

impl VerifyCollectRecord {
    /// 새 레코드(스키마 버전 1, 선택 필드 없음)를 만든다.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model_type: impl Into<String>,
        config_sha256: impl Into<String>,
        req_id: impl Into<String>,
        step_idx: u64,
        ts_ms: u64,
        temperature: f32,
        prefix_token_ids: Vec<u32>,
        draft_token_ids: Vec<u32>,
        accepted_len: u32,
        mismatch_pos: u32,
        target_token_id: u32,
    ) -> Self {
        Self {
            schema_ver: SCHEMA_VER,
            model_type: model_type.into(),
            config_sha256: config_sha256.into(),
            req_id: req_id.into(),
            step_idx,
            ts_ms,
            temperature,
            prefix_token_ids,
            draft_token_ids,
            accepted_len,
            mismatch_pos,
            target_token_id,
            top_k_ids: None,
            top_k_logits: None,
        }
    }
}

/// 고정 크기 CPU SPSC 링 버퍼. 생산자는 `try_push`, 소비자는 `pop`만 호출한다.
struct Ring {
    buf: Box<[UnsafeCell<Option<VerifyCollectRecord>>]>,
    head: AtomicUsize,
    tail: AtomicUsize,
    cap: usize,
    dropped: AtomicU64,
}

// SAFETY: 슬롯은 생산자(tail)와 소비자(head)가 Release/Acquire 인덱스로 서로 배타적으로 접근한다.
unsafe impl Send for Ring {}
unsafe impl Sync for Ring {}

impl Ring {
    fn new(cap: usize) -> Self {
        let cap = cap.max(1);
        let mut slots = Vec::with_capacity(cap);
        for _ in 0..cap {
            slots.push(UnsafeCell::new(None));
        }
        Self {
            buf: slots.into_boxed_slice(),
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
            cap,
            dropped: AtomicU64::new(0),
        }
    }

    /// 가득 찼으면 블록하지 않고 드롭한다.
    fn try_push(&self, record: VerifyCollectRecord) -> bool {
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        if tail.wrapping_sub(head) >= self.cap {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let idx = tail % self.cap;
        // SAFETY: tail-head < cap이므로 소비자가 이 슬롯을 읽지 않는다.
        unsafe {
            *self.buf[idx].get() = Some(record);
        }
        self.tail.store(tail.wrapping_add(1), Ordering::Release);
        true
    }

    fn pop(&self) -> Option<VerifyCollectRecord> {
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        if head == tail {
            return None;
        }
        let idx = head % self.cap;
        // SAFETY: head != tail이므로 생산자가 이 슬롯에 쓰지 않는다.
        let record = unsafe { (*self.buf[idx].get()).take() };
        self.head.store(head.wrapping_add(1), Ordering::Release);
        record
    }

    fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
}

struct FlushState {
    stop: Mutex<bool>,
    cv: Condvar,
}

/// 온라인 검증 수집기. `try_push`는 생산자 스레드에서 논블로킹으로 호출한다.
pub struct OnlineCollector {
    config: OnlineCollectConfig,
    ring: Option<Arc<Ring>>,
    state: Option<Arc<FlushState>>,
    handle: Option<JoinHandle<()>>,
}

impl OnlineCollector {
    /// 설정으로 수집기를 시작한다. 비활성이면 스레드/버퍼를 만들지 않는다.
    pub fn new(config: OnlineCollectConfig) -> Self {
        if !config.enabled {
            return Self {
                config,
                ring: None,
                state: None,
                handle: None,
            };
        }
        let ring = Arc::new(Ring::new(config.ring_cap));
        let state = Arc::new(FlushState {
            stop: Mutex::new(false),
            cv: Condvar::new(),
        });
        let worker_ring = Arc::clone(&ring);
        let worker_state = Arc::clone(&state);
        let worker_cfg = config.clone();
        let handle = thread::Builder::new()
            .name("ds-online-collect".to_string())
            .spawn(move || run_worker(worker_ring, worker_state, worker_cfg))
            .ok();
        Self {
            config,
            ring: Some(ring),
            state: Some(state),
            handle,
        }
    }

    /// 환경변수 설정으로 수집기를 시작한다.
    pub fn from_env() -> Self {
        Self::new(OnlineCollectConfig::from_env())
    }

    pub fn config(&self) -> &OnlineCollectConfig {
        &self.config
    }

    pub fn is_enabled(&self) -> bool {
        self.config.enabled
    }

    /// 레코드를 논블로킹으로 밀어넣는다. 비활성 시 no-op(true), 가득 차면 드롭(false).
    pub fn try_push(&self, record: VerifyCollectRecord) -> bool {
        match &self.ring {
            Some(ring) => ring.try_push(record),
            None => true,
        }
    }

    /// drop-on-full로 폐기된 레코드 수.
    pub fn dropped_total(&self) -> u64 {
        self.ring.as_ref().map(|r| r.dropped()).unwrap_or(0)
    }
}

impl Drop for OnlineCollector {
    fn drop(&mut self) {
        if let (Some(state), Some(handle)) = (&self.state, self.handle.take()) {
            if let Ok(mut stop) = state.stop.lock() {
                *stop = true;
            }
            state.cv.notify_all();
            let _ = handle.join();
        }
        if self.is_enabled() {
            eprintln!(
                "[online-collect] shutdown dropped_total={} flushed",
                self.dropped_total()
            );
        }
    }
}

fn run_worker(ring: Arc<Ring>, state: Arc<FlushState>, config: OnlineCollectConfig) {
    let mut pending: Vec<VerifyCollectRecord> = Vec::new();
    let mut seq: u64 = 0;
    let mut last_flush = Instant::now();
    let flush_period = Duration::from_millis(config.flush_ms.max(1));

    loop {
        while let Some(record) = ring.pop() {
            pending.push(record);
        }
        let stopping = state.stop.lock().map(|g| *g).unwrap_or(true);
        let elapsed = last_flush.elapsed();
        let flush_due = !pending.is_empty()
            && (pending.len() >= config.flush_batch || elapsed >= flush_period || stopping);
        if flush_due {
            flush_records(&config, &pending, seq);
            seq = seq.wrapping_add(1);
            pending.clear();
            last_flush = Instant::now();
        }
        if stopping {
            // 종료 직전 남은 레코드 안전 플러시.
            while let Some(record) = ring.pop() {
                pending.push(record);
            }
            if !pending.is_empty() {
                flush_records(&config, &pending, seq);
            }
            break;
        }
        let wait_for = if pending.is_empty() {
            flush_period
        } else {
            flush_period.saturating_sub(last_flush.elapsed())
        };
        let wait_for = wait_for.max(Duration::from_millis(1));
        let guard = match state.stop.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if !*guard {
            let _ = state.cv.wait_timeout(guard, wait_for);
        }
    }
}

/// 샤드 1개를 `.tmp`에 기록·동기화한 뒤 `.shard`로 atomic rename 한다.
fn flush_records(config: &OnlineCollectConfig, records: &[VerifyCollectRecord], seq: u64) {
    if records.is_empty() {
        return;
    }
    if fs::create_dir_all(&config.dir).is_err() {
        return;
    }
    let ts_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let stem = format!("shard-{}-{}-{}", std::process::id(), ts_ms, seq);
    let tmp_path = config.dir.join(format!("{stem}.tmp"));
    let shard_path = config.dir.join(format!("{stem}.shard"));
    let copy = match encode_records(records) {
        Ok(s) => s,
        Err(_) => return,
    };
    let file = match File::create(&tmp_path) {
        Ok(f) => f,
        Err(_) => return,
    };
    let mut writer = BufWriter::new(file);
    let write_ok = writer
        .write_all(&copy)
        .and_then(|_| writer.flush())
        .and_then(|_| writer.get_ref().sync_all())
        .is_ok();
    drop(writer);
    if !write_ok || fs::rename(&tmp_path, &shard_path).is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
}

fn encode_records(records: &[VerifyCollectRecord]) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    for record in records {
        encode_record(&mut out, record)?;
        out.push(b'\n');
    }
    Ok(out)
}

fn encode_json_string(out: &mut Vec<u8>, s: &str) -> io::Result<()> {
    out.push(b'"');
    for ch in s.chars() {
        match ch {
            '"' => out.extend_from_slice(b"\\\""),
            '\\' => out.extend_from_slice(b"\\\\"),
            '\n' => out.extend_from_slice(b"\\n"),
            '\r' => out.extend_from_slice(b"\\r"),
            '\t' => out.extend_from_slice(b"\\t"),
            c if (c as u32) < 0x20 => {
                write!(out, "\\u{:04x}", c as u32)?;
            }
            c => {
                let mut buf = [0u8; 4];
                out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
            }
        }
    }
    out.push(b'"');
    Ok(())
}

fn encode_u32_array(out: &mut Vec<u8>, values: &[u32]) -> io::Result<()> {
    out.push(b'[');
    for (i, v) in values.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write!(out, "{v}")?;
    }
    out.push(b']');
    Ok(())
}

fn encode_f32(out: &mut Vec<u8>, v: f32) -> io::Result<()> {
    if v.is_finite() {
        write!(out, "{v}")
    } else {
        out.extend_from_slice(b"null");
        Ok(())
    }
}

fn encode_f32_array(out: &mut Vec<u8>, values: &[f32]) -> io::Result<()> {
    out.push(b'[');
    for (i, v) in values.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        encode_f32(out, *v)?;
    }
    out.push(b']');
    Ok(())
}

fn encode_record(out: &mut Vec<u8>, r: &VerifyCollectRecord) -> io::Result<()> {
    write!(out, "{{\"schema_ver\":{}", r.schema_ver)?;
    out.extend_from_slice(b",\"model_type\":");
    encode_json_string(out, &r.model_type)?;
    out.extend_from_slice(b",\"config_sha256\":");
    encode_json_string(out, &r.config_sha256)?;
    out.extend_from_slice(b",\"req_id\":");
    encode_json_string(out, &r.req_id)?;
    write!(
        out,
        ",\"step_idx\":{},\"ts_ms\":{},\"temperature\":",
        r.step_idx, r.ts_ms
    )?;
    encode_f32(out, r.temperature)?;
    out.extend_from_slice(b",\"prefix_token_ids\":");
    encode_u32_array(out, &r.prefix_token_ids)?;
    out.extend_from_slice(b",\"draft_token_ids\":");
    encode_u32_array(out, &r.draft_token_ids)?;
    write!(
        out,
        ",\"accepted_len\":{},\"mismatch_pos\":{},\"target_token_id\":{}",
        r.accepted_len, r.mismatch_pos, r.target_token_id
    )?;
    if let Some(ids) = &r.top_k_ids {
        out.extend_from_slice(b",\"top_k_ids\":");
        encode_u32_array(out, ids)?;
    }
    if let Some(logits) = &r.top_k_logits {
        out.extend_from_slice(b",\"top_k_logits\":");
        encode_f32_array(out, logits)?;
    }
    out.extend_from_slice(b"}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "ds-online-collect-test-{}-{}-{}",
            tag,
            std::process::id(),
            nanos
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    fn sample(i: u64) -> VerifyCollectRecord {
        let mut r = VerifyCollectRecord::new(
            "muse-glimmer",
            "sha256-abc",
            format!("req-{i}"),
            i,
            1_700_000_000_000 + i,
            0.7,
            vec![1, 2, 3, 4],
            vec![10, 11],
            1,
            1,
            42,
        );
        if i % 2 == 0 {
            r.top_k_ids = Some((0..16).collect());
            r.top_k_logits = Some((0..16).map(|x| x as f32 * 0.5).collect());
        }
        r
    }

    fn shard_files(dir: &PathBuf) -> Vec<PathBuf> {
        let mut files: Vec<PathBuf> = fs::read_dir(dir)
            .map(|rd| {
                rd.filter_map(|e| e.ok())
                    .map(|e| e.path())
                    .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("shard"))
                    .collect()
            })
            .unwrap_or_default();
        files.sort();
        files
    }

    #[test]
    fn config_from_env_parses_and_defaults() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = temp_dir("env");
        let vars = [
            ("DS_ONLINE_COLLECT", "1"),
            ("DS_ONLINE_COLLECT_TOPK", "1"),
            ("DS_ONLINE_COLLECT_PREFIX_LEN", "128"),
            ("DS_ONLINE_COLLECT_RING_CAP", "64"),
            ("DS_ONLINE_COLLECT_FLUSH_BATCH", "16"),
            ("DS_ONLINE_COLLECT_FLUSH_MS", "50"),
        ];
        let dir_str = dir.to_string_lossy().to_string();
        std::env::set_var("DS_ONLINE_COLLECT_DIR", &dir_str);
        for (k, v) in vars {
            std::env::set_var(k, v);
        }
        let cfg = OnlineCollectConfig::from_env();
        for (k, _) in vars {
            std::env::remove_var(k);
        }
        std::env::remove_var("DS_ONLINE_COLLECT_DIR");
        assert!(cfg.enabled);
        assert!(cfg.topk);
        assert_eq!(cfg.prefix_len, 128);
        assert_eq!(cfg.ring_cap, 64);
        assert_eq!(cfg.flush_batch, 16);
        assert_eq!(cfg.flush_ms, 50);
        assert_eq!(cfg.dir, dir);

        let defaults = OnlineCollectConfig::from_env();
        assert!(!defaults.enabled);
        assert!(!defaults.topk);
        assert_eq!(defaults.prefix_len, DEFAULT_PREFIX_LEN);
        assert_eq!(defaults.ring_cap, DEFAULT_RING_CAP);
        assert_eq!(defaults.flush_batch, DEFAULT_FLUSH_BATCH);
        assert_eq!(defaults.flush_ms, DEFAULT_FLUSH_MS);
    }

    #[test]
    fn try_push_microbench_10k_under_10us_each() {
        let dir = temp_dir("bench");
        let cfg = OnlineCollectConfig {
            enabled: true,
            dir: dir.clone(),
            prefix_len: 256,
            topk: false,
            ring_cap: 16_384,
            flush_batch: 8_192,
            flush_ms: 60_000,
        };
        let collector = OnlineCollector::new(cfg);
        let n = 10_000u64;
        let start = Instant::now();
        for i in 0..n {
            assert!(collector.try_push(sample(i)));
        }
        let per_push_ms = start.elapsed().as_secs_f64() * 1000.0 / n as f64;
        assert!(
            per_push_ms < 0.01,
            "try_push 평균 {per_push_ms:.6} ms가 0.01 ms를 초과"
        );
        drop(collector);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ring_full_drops_immediately_and_counts() {
        // 내부 링 버퍼 단위의 결정적 drop-on-full 검증.
        let ring = Ring::new(4);
        for i in 0..4 {
            assert!(ring.try_push(sample(i)));
        }
        for i in 4..100 {
            assert!(!ring.try_push(sample(i)));
        }
        assert_eq!(ring.dropped(), 96);
        for i in 0..4 {
            assert_eq!(ring.pop().unwrap().step_idx, i);
        }
        assert!(ring.pop().is_none());
        assert_eq!(ring.dropped(), 96);

        // 수집기 경유 검증: 플러시 주기를 길게 두어 소비자 wake 전에 가득 채운다.
        let dir = temp_dir("drop");
        let cfg = OnlineCollectConfig {
            enabled: true,
            dir: dir.clone(),
            prefix_len: 16,
            topk: false,
            ring_cap: 4,
            flush_batch: 1_000,
            flush_ms: 60_000,
        };
        let collector = OnlineCollector::new(cfg);
        for i in 0..100_000 {
            let _ = collector.try_push(sample(i));
        }
        assert!(
            collector.dropped_total() > 0,
            "링 버퍼 포화 시 dropped_total이 증가해야 함"
        );
        drop(collector);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn flush_atomic_rename_and_jsonl_integrity() {
        let dir = temp_dir("flush");
        let cfg = OnlineCollectConfig {
            enabled: true,
            dir: dir.clone(),
            prefix_len: 8,
            topk: true,
            ring_cap: 512,
            flush_batch: 32,
            flush_ms: 10,
        };
        let collector = OnlineCollector::new(cfg);
        for i in 0..40 {
            assert!(collector.try_push(sample(i)));
        }
        assert_eq!(collector.dropped_total(), 0);
        drop(collector);
        let shards = shard_files(&dir);
        assert!(!shards.is_empty(), "샤드 파일이 생성되지 않음");
        let mut tmp_left = 0;
        for entry in fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|s| s.to_str()) == Some("tmp") {
                tmp_left += 1;
            }
        }
        assert_eq!(tmp_left, 0, "임시 파일이 남아 있음");

        let mut all = Vec::new();
        for shard in &shards {
            let text = fs::read_to_string(shard).unwrap();
            for line in text.lines() {
                let v: serde_json::Value = serde_json::from_str(line).unwrap();
                all.push(v);
            }
        }
        assert_eq!(all.len(), 40);
        for (idx, v) in all.iter().enumerate() {
            let i = v["step_idx"].as_u64().unwrap();
            assert_eq!(v["schema_ver"].as_u64().unwrap(), SCHEMA_VER as u64);
            assert_eq!(v["model_type"].as_str().unwrap(), "muse-glimmer");
            assert_eq!(v["config_sha256"].as_str().unwrap(), "sha256-abc");
            assert_eq!(v["req_id"].as_str().unwrap(), format!("req-{i}"));
            assert_eq!(v["ts_ms"].as_u64().unwrap(), 1_700_000_000_000 + i);
            assert_eq!(v["temperature"].as_f64().unwrap() as f32, 0.7f32);
            assert_eq!(v["prefix_token_ids"], serde_json::json!([1, 2, 3, 4]));
            assert_eq!(v["draft_token_ids"], serde_json::json!([10, 11]));
            assert_eq!(v["accepted_len"].as_u64().unwrap(), 1);
            assert_eq!(v["mismatch_pos"].as_u64().unwrap(), 1);
            assert_eq!(v["target_token_id"].as_u64().unwrap(), 42);
            if i % 2 == 0 {
                assert_eq!(v["top_k_ids"].as_array().unwrap().len(), 16);
                assert_eq!(v["top_k_logits"].as_array().unwrap().len(), 16);
            } else {
                assert!(v.get("top_k_ids").is_none());
                assert!(v.get("top_k_logits").is_none());
            }
            let _ = idx;
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn disabled_collector_is_noop() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = temp_dir("disabled");
        std::env::set_var("DS_ONLINE_COLLECT", "0");
        std::env::set_var("DS_ONLINE_COLLECT_DIR", dir.to_string_lossy().to_string());
        std::env::remove_var("DS_ONLINE_COLLECT_TOPK");
        std::env::remove_var("DS_ONLINE_COLLECT_PREFIX_LEN");
        std::env::remove_var("DS_ONLINE_COLLECT_RING_CAP");
        std::env::remove_var("DS_ONLINE_COLLECT_FLUSH_BATCH");
        std::env::remove_var("DS_ONLINE_COLLECT_FLUSH_MS");
        let collector = OnlineCollector::from_env();
        std::env::remove_var("DS_ONLINE_COLLECT");
        std::env::remove_var("DS_ONLINE_COLLECT_DIR");
        assert!(!collector.is_enabled());
        for i in 0..100 {
            assert!(collector.try_push(sample(i)));
        }
        assert_eq!(collector.dropped_total(), 0);
        drop(collector);
        assert!(!dir.exists(), "비활성 수집기가 디렉터리를 생성함");
    }
}
