//! Hy4.1-flash Engram 4L(`L1, L11, L21, L31`) 런타임.
//!
//! - 공식 `fitq/convert/families/hy_v4_flash.py` (`_HyV4EngramHasher` + `HyV4FlashEngram`) 100% 준거.
//! - 126.7 GB 거대 BF16 테이블(`shard 23..26`)을 `mmap` 대신 Linux `O_DIRECT` 4KB 정렬 `pread`로
//!   읽어 OS 페이지캐시 오염 `0 B`를 유지(78 GiB MoE 전문가 RAM 상주 보호).
//! - 토큰당 16행 × 192 B = 3 KB만 읽어 CPU 16헤드 RMSNorm 후 GPU `plain8` 5투영 + 1융합 커널 실행.

use crate::cubin_registry::KernelId::Hy41EngramApply;
use crate::driver::{CudaDriver, DeviceBuf};
use crate::hy41_exec::Hy41Exec;
use crate::hy41_weights::{Hy41CoreWeights, Hy41EngramLayerWeights, Hy41ExactParam};
use crate::ops_ref::bf16_to_f32;
use ds_core::fitq2_pack::Fitq2Manifest;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs::File;
use std::io::Read;
#[cfg(not(target_os = "linux"))]
use std::io::{Seek, SeekFrom};
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

const D: usize = 3072;
const HEAD_DIM: usize = 96;
const N_COLS: usize = 16;
const PLE_DIM: usize = N_COLS * HEAD_DIM; // 1536
const ROW_BYTES: usize = HEAD_DIM * 2; // BF16 96 = 192 B
const MAX_M: usize = 16;
const ENGRAM_NORM_EPS: f32 = 1.1920929e-7;
const ENGRAM_LAYERS: [usize; 4] = [1, 11, 21, 31];

type Result<T> = std::result::Result<T, String>;
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

macro_rules! args {
    ($($x:expr),* $(,)?) => { &mut [$(&$x as *const _ as *mut c_void),*] };
}

// ---------------------------------------------------------------------------
// NumPy `np.random.default_rng(seed).integers(0, bound, size=3, dtype=int64)`
// (SeedSequence + PCG64 XSL-RR + Lemire bounded uint64 정확 포팅)
// ---------------------------------------------------------------------------

struct NpSeedSeq {
    mixer: [u32; 4],
}

impl NpSeedSeq {
    fn from_u64(seed: u64) -> Self {
        const INIT_A: u32 = 0x43b0d7e5;
        const MULT_A: u32 = 0x931e8875;
        const MIX_MULT_L: u32 = 0xca01f9dd;
        const MIX_MULT_R: u32 = 0x4973f715;
        const XSHIFT: u32 = 16;

        let lo = seed as u32;
        let hi = (seed >> 32) as u32;
        let entropy: &[u32] = if hi == 0 { &[lo] } else { &[lo, hi] };

        let mut hash_const = INIT_A;
        let mut hashmix = |mut v: u32| -> u32 {
            v ^= hash_const;
            hash_const = hash_const.wrapping_mul(MULT_A);
            v = v.wrapping_mul(hash_const);
            v ^ (v >> XSHIFT)
        };
        let mix = |x: u32, y: u32| -> u32 {
            let r = MIX_MULT_L.wrapping_mul(x).wrapping_sub(MIX_MULT_R.wrapping_mul(y));
            r ^ (r >> XSHIFT)
        };

        let mut mixer = [0u32; 4];
        for i in 0..4 {
            let e = if i < entropy.len() { entropy[i] } else { 0 };
            mixer[i] = hashmix(e);
        }
        for i_src in 0..4 {
            for i_dst in 0..4 {
                if i_src != i_dst {
                    mixer[i_dst] = mix(mixer[i_dst], hashmix(mixer[i_src]));
                }
            }
        }
        Self { mixer }
    }

    fn generate_u64_4(&self) -> [u64; 4] {
        const INIT_B: u32 = 0x8b51f9dd;
        const MULT_B: u32 = 0x58f38ded;
        const XSHIFT: u32 = 16;

        let mut hash_const = INIT_B;
        let mut words = [0u32; 8];
        for (idx, dst) in words.iter_mut().enumerate() {
            let mut v = self.mixer[idx & 3] ^ hash_const;
            hash_const = hash_const.wrapping_mul(MULT_B);
            v = v.wrapping_mul(hash_const);
            *dst = v ^ (v >> XSHIFT);
        }
        let mut out = [0u64; 4];
        for i in 0..4 {
            out[i] = (words[2 * i] as u64) | ((words[2 * i + 1] as u64) << 32);
        }
        out
    }
}

struct NpPcg64 {
    state: u128,
    inc: u128,
}

impl NpPcg64 {
    const MULT: u128 = (2549297995355413924u128 << 64) | 4865540595714422341u128;

    fn from_seed(seed: u64) -> Self {
        let s = NpSeedSeq::from_u64(seed).generate_u64_4();
        let init_state = ((s[0] as u128) << 64) | (s[1] as u128);
        let init_seq = ((s[2] as u128) << 64) | (s[3] as u128);
        let mut rng = Self {
            state: 0,
            inc: (init_seq << 1) | 1,
        };
        rng.step();
        rng.state = rng.state.wrapping_add(init_state);
        rng.step();
        rng
    }

    #[inline]
    fn step(&mut self) {
        self.state = self.state.wrapping_mul(Self::MULT).wrapping_add(self.inc);
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.step();
        let hi = (self.state >> 64) as u64;
        let lo = self.state as u64;
        let rot = (self.state >> 122) as u32;
        (hi ^ lo).rotate_right(rot)
    }

    /// NumPy `random_bounded_uint64(off=0, rng=high-1)` (Lemire method).
    fn bounded_u64(&mut self, rng_inclusive: u64) -> u64 {
        let range = (rng_inclusive as u128) + 1;
        let mut m = (self.next_u64() as u128) * range;
        let mut left = m as u64;
        if left < (range as u64) {
            let threshold = (rng_inclusive.wrapping_neg().wrapping_sub(1)) % (range as u64);
            while left < threshold {
                m = (self.next_u64() as u128) * range;
                left = m as u64;
            }
        }
        (m >> 64) as u64
    }
}

/// 공식 `engram_ngram_multipliers(seed, max_ngram_size=3, comp_vocab)`와 비트 동일.
pub fn engram_ngram_multipliers(seed: u64, comp_vocab: usize) -> [i64; 3] {
    let bound = ((i64::MAX / (comp_vocab.max(1) as i64)) / 2).max(1) as u64;
    let mut rng = NpPcg64::from_seed(seed);
    let mut out = [0i64; 3];
    for slot in &mut out {
        let v = rng.bounded_u64(bound - 1) as i64;
        *slot = v * 2 + 1;
    }
    out
}

// ---------------------------------------------------------------------------
// config.json 파싱
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Hy41EngramConfig {
    pub pad_id: u32,
    pub image_token_id: Option<u32>,
    pub seed: u64,
    pub vocab_size: usize,
    /// 0-based layer_id -> [[8 primes for 2-gram], [8 primes for 3-gram]]
    pub head_vocab_sizes: BTreeMap<usize, [[i64; 8]; 2]>,
}

impl Hy41EngramConfig {
    pub fn from_dir(dir: &Path) -> Result<Option<Self>> {
        let raw = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| format!("Hy41 config.json 읽기 실패: {e}"))?;
        let root: serde_json::Value =
            serde_json::from_str(&raw).map_err(|e| format!("Hy41 config.json 파싱 실패: {e}"))?;
        let tc = root.get("text_config").unwrap_or(&root);
        let Some(ids) = tc.get("engram_layer_ids").and_then(|v| v.as_array()) else {
            return Ok(None);
        };
        if ids.is_empty() {
            return Ok(None);
        }
        let vocab_size = tc
            .get("vocab_size")
            .and_then(|v| v.as_u64())
            .ok_or("Hy41 text_config.vocab_size 누락")? as usize;
        let pad_id = tc
            .get("engram_pad_id")
            .or_else(|| tc.get("pad_token_id"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32;
        let image_token_id = root
            .get("image_token_id")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32);
        let seed = tc.get("engram_seed").and_then(|v| v.as_u64()).unwrap_or(0);
        let sizes_obj = tc
            .get("engram_layer_head_vocab_sizes")
            .and_then(|v| v.as_object())
            .ok_or("Hy41 engram_layer_head_vocab_sizes 누락")?;

        let mut head_vocab_sizes = BTreeMap::new();
        for id_v in ids {
            let one_based = id_v.as_u64().ok_or("engram_layer_ids 정수 오류")? as usize;
            let lid = one_based
                .checked_sub(1)
                .ok_or("engram_layer_ids 1-based 오류")?;
            let orders = sizes_obj
                .get(&one_based.to_string())
                .and_then(|v| v.as_array())
                .ok_or_else(|| format!("engram_layer_head_vocab_sizes[{one_based}] 누락"))?;
            if orders.len() != 2 {
                return Err(format!("Engram L{lid} order 길이 != 2"));
            }
            let mut arr = [[0i64; 8]; 2];
            for (oi, o) in orders.iter().enumerate() {
                let ps = o.as_array().ok_or("Engram primes 배열 오류")?;
                if ps.len() != 8 {
                    return Err(format!("Engram L{lid} order {oi} head 수 != 8"));
                }
                for (hi, pv) in ps.iter().enumerate() {
                    arr[oi][hi] = pv.as_i64().ok_or("Engram prime 정수 오류")?;
                }
            }
            head_vocab_sizes.insert(lid, arr);
        }
        Ok(Some(Self {
            pad_id,
            image_token_id,
            seed,
            vocab_size,
            head_vocab_sizes,
        }))
    }
}

// ---------------------------------------------------------------------------
// Zero-Cache-Pollution NVMe 테이블 리더 (`O_DIRECT` 4KB 정렬 pread)
// ---------------------------------------------------------------------------

struct DirectTableFile {
    #[cfg(target_os = "linux")]
    fd: i32,
    #[cfg(target_os = "linux")]
    direct: bool,
    #[cfg(not(target_os = "linux"))]
    file: File,
    data_offset: u64,
    num_rows: usize,
}

#[cfg(target_os = "linux")]
impl Drop for DirectTableFile {
    fn drop(&mut self) {
        extern "C" {
            fn close(fd: i32) -> i32;
        }
        unsafe {
            close(self.fd);
        }
    }
}

impl DirectTableFile {
    fn open(path: &Path, tensor_key: &str, expected_rows: usize) -> Result<Self> {
        let mut f = File::open(path).map_err(|e| format!("Engram 샤드 열기 실패 {path:?}: {e}"))?;
        let mut hlen_buf = [0u8; 8];
        f.read_exact(&mut hlen_buf).map_err(err)?;
        let hlen = u64::from_le_bytes(hlen_buf);
        if hlen > 64 * 1024 * 1024 {
            return Err("Engram safetensors 헤더 크기 초과".into());
        }
        let mut hdr_bytes = vec![0u8; hlen as usize];
        f.read_exact(&mut hdr_bytes).map_err(err)?;
        let hdr: serde_json::Value = serde_json::from_slice(&hdr_bytes).map_err(err)?;
        let entry = hdr
            .get(tensor_key)
            .ok_or_else(|| format!("Engram 샤드 내 텐서 누락: {tensor_key}"))?;
        let offs = entry
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .ok_or("Engram data_offsets 누락")?;
        let start = offs[0].as_u64().ok_or("offset0 오류")?;
        let end = offs[1].as_u64().ok_or("offset1 오류")?;
        let want_bytes = (expected_rows as u64) * (ROW_BYTES as u64);
        if end.saturating_sub(start) != want_bytes {
            return Err(format!(
                "Engram 테이블 바이트 불일치: got={}, want={want_bytes}",
                end.saturating_sub(start)
            ));
        }
        let data_offset = 8 + hlen + start;

        #[cfg(target_os = "linux")]
        {
            use std::ffi::CString;
            use std::os::unix::ffi::OsStrExt;
            extern "C" {
                fn open(path: *const i8, oflag: i32, ...) -> i32;
                fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
            }
            const O_RDONLY: i32 = 0;
            const O_DIRECT: i32 = 0o40000;
            const POSIX_FADV_RANDOM: i32 = 1;
            let cpath = CString::new(path.as_os_str().as_bytes()).map_err(err)?;
            let fd = unsafe { open(cpath.as_ptr(), O_RDONLY | O_DIRECT) };
            if fd >= 0 {
                return Ok(Self {
                    fd,
                    direct: true,
                    data_offset,
                    num_rows: expected_rows,
                });
            }
            let fd2 = unsafe { open(cpath.as_ptr(), O_RDONLY) };
            if fd2 < 0 {
                return Err(format!("Engram 파일 open 실패: {path:?}"));
            }
            unsafe {
                posix_fadvise(fd2, 0, 0, POSIX_FADV_RANDOM);
            }
            Ok(Self {
                fd: fd2,
                direct: false,
                data_offset,
                num_rows: expected_rows,
            })
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = f.seek(SeekFrom::Start(0));
            Ok(Self {
                file: f,
                data_offset,
                num_rows: expected_rows,
            })
        }
    }

    #[cfg(target_os = "linux")]
    fn is_direct(&self) -> bool {
        self.direct
    }

    #[cfg(not(target_os = "linux"))]
    fn is_direct(&self) -> bool {
        false
    }

    /// 단일 행(192 B)을 페이지캐시 오염 없이 읽는다.
    fn read_row(&self, row: usize, dst: &mut [u8; ROW_BYTES]) -> Result<()> {
        if row >= self.num_rows {
            return Err(format!("Engram 행 범위 초과: {row} >= {}", self.num_rows));
        }
        let abs_off = self.data_offset + (row as u64) * (ROW_BYTES as u64);

        #[cfg(target_os = "linux")]
        {
            extern "C" {
                fn pread(fd: i32, buf: *mut c_void, count: usize, offset: i64) -> isize;
                fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
            }
            const POSIX_FADV_DONTNEED: i32 = 4;
            if self.direct {
                #[repr(align(4096))]
                struct Aligned8K([u8; 8192]);
                let mut buf = Aligned8K([0u8; 8192]);
                let aligned_off = abs_off & !4095u64;
                let inner_off = (abs_off - aligned_off) as usize;
                let need = if inner_off + ROW_BYTES <= 4096 { 4096 } else { 8192 };
                let n = unsafe {
                    pread(
                        self.fd,
                        buf.0.as_mut_ptr().cast(),
                        need,
                        aligned_off as i64,
                    )
                };
                if n < (inner_off + ROW_BYTES) as isize {
                    return Err(format!("Engram O_DIRECT pread 부족: n={n}"));
                }
                dst.copy_from_slice(&buf.0[inner_off..inner_off + ROW_BYTES]);
                return Ok(());
            } else {
                let n = unsafe { pread(self.fd, dst.as_mut_ptr().cast(), ROW_BYTES, abs_off as i64) };
                if n != ROW_BYTES as isize {
                    return Err(format!("Engram pread 부족: n={n}"));
                }
                unsafe {
                    posix_fadvise(self.fd, (abs_off & !4095u64) as i64, 8192, POSIX_FADV_DONTNEED);
                }
                return Ok(());
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let mut f = self.file.try_clone().map_err(err)?;
            f.seek(SeekFrom::Start(abs_off)).map_err(err)?;
            f.read_exact(dst).map_err(err)?;
            Ok(())
        }
    }
}

// ---------------------------------------------------------------------------
// 층별 Engram 상태 + 백그라운드 O_DIRECT 프리페치 + GPU 런타임
// ---------------------------------------------------------------------------

struct EngramHostLayer {
    layer_id: usize,
    token_map: Vec<i64>,
    pad_mapped: i64,
    primes: [[i64; 8]; 2],
    offsets: [i64; N_COLS],
    multipliers: [i64; 3],
    /// CPU 16헤드 RMSNorm 가중치 (`[16][96] f32`).
    head_norms: [[f32; HEAD_DIM]; N_COLS],
    table: DirectTableFile,
}

struct EngramLayerGpu<'d> {
    /// 연속 `[4, 3072]` BF16 장치 버퍼(커널 단순 인덱싱용, 층당 96 KB).
    key_bias_4: DeviceBuf<'d>,
    norm_key_4: DeviceBuf<'d>,
    norm_query_4: DeviceBuf<'d>,
    hc_scales_4: DeviceBuf<'d>,
}

type PrefetchItem = Result<(Vec<f32>, Vec<u8>, u64)>;

struct PrefetchState {
    gen: u64,
    shutdown: bool,
    prev_tokens: [Option<u32>; 2],
    cur_tokens: Vec<u32>,
    ready: [Option<PrefetchItem>; 4],
}

struct PrefetchShared {
    pad_id: u32,
    image_token_id: Option<u32>,
    host_layers: Vec<EngramHostLayer>,
    state: Mutex<PrefetchState>,
    req_cv: Condvar,
    done_cv: Condvar,
}

fn layer_slot_idx(layer_id: usize) -> Option<usize> {
    ENGRAM_LAYERS.iter().position(|&l| l == layer_id)
}

fn compute_layer_lookup(
    ls: &EngramHostLayer,
    pad_id: u32,
    image_token_id: Option<u32>,
    prev_tokens: [Option<u32>; 2],
    cur_tokens: &[u32],
) -> PrefetchItem {
    let m = cur_tokens.len();
    let map_tok = |tok: u32| -> i64 {
        let idx = tok as usize;
        if idx < ls.token_map.len() {
            ls.token_map[idx]
        } else {
            ls.pad_mapped
        }
    };
    let tok_rel = |rel: isize| -> i64 {
        if rel < 0 {
            let idx = (rel + 2) as usize; // -2 -> 0, -1 -> 1
            if rel >= -2 {
                prev_tokens[idx].map(map_tok).unwrap_or(ls.pad_mapped)
            } else {
                ls.pad_mapped
            }
        } else {
            let r = rel as usize;
            if r < m {
                map_tok(cur_tokens[r])
            } else {
                ls.pad_mapped
            }
        }
    };

    let mut row_ids = vec![0usize; m * N_COLS];
    let mut keep = vec![0u8; m];
    for t in 0..m {
        let tid = cur_tokens[t];
        let is_keep = tid != pad_id && image_token_id.is_none_or(|img| tid != img);
        keep[t] = u8::from(is_keep);
        let ti = t as isize;
        let c0 = tok_rel(ti);
        let c1 = tok_rel(ti - 1);
        let c2 = tok_rel(ti - 2);
        let p0 = c0.wrapping_mul(ls.multipliers[0]);
        let p1 = c1.wrapping_mul(ls.multipliers[1]);
        let p2 = c2.wrapping_mul(ls.multipliers[2]);
        let h2 = p0 ^ p1;
        let h3 = h2 ^ p2;
        let base = t * N_COLS;
        for j in 0..8 {
            row_ids[base + j] = (h2.rem_euclid(ls.primes[0][j]) + ls.offsets[j]) as usize;
            row_ids[base + 8 + j] =
                (h3.rem_euclid(ls.primes[1][j]) + ls.offsets[8 + j]) as usize;
        }
    }

    // 유니크 행 중복 제거 후 NVMe O_DIRECT 병렬 pread (최대 4스레드 — CPU MoE 워커와 경합 최소화)
    let mut uniq = row_ids.clone();
    uniq.sort_unstable();
    uniq.dedup();
    let n_uniq = uniq.len();
    let mut uniq_rows = vec![[0u8; ROW_BYTES]; n_uniq];
    let table = &ls.table;
    if n_uniq <= 4 {
        for (idx, &r) in uniq.iter().enumerate() {
            table.read_row(r, &mut uniq_rows[idx])?;
        }
    } else {
        let n_threads = n_uniq.min(4);
        let chunk = (n_uniq + n_threads - 1) / n_threads;
        let err_slot = Mutex::new(None::<String>);
        thread::scope(|s| {
            for (ci, dst_chunk) in uniq_rows.chunks_mut(chunk).enumerate() {
                let start = ci * chunk;
                let ids_chunk = &uniq[start..start + dst_chunk.len()];
                let err_ref = &err_slot;
                s.spawn(move || {
                    for (i, &r) in ids_chunk.iter().enumerate() {
                        if let Err(e) = table.read_row(r, &mut dst_chunk[i]) {
                            let mut g = err_ref.lock().unwrap();
                            if g.is_none() {
                                *g = Some(e);
                            }
                            return;
                        }
                    }
                });
            }
        });
        if let Some(e) = err_slot.into_inner().unwrap() {
            return Err(e);
        }
    }

    // CPU 16헤드 RMSNorm (BF16 -> f32 -> RMSNorm)
    let mut emb_host = vec![0.0f32; m * PLE_DIM];
    for t in 0..m {
        for col in 0..N_COLS {
            let r = row_ids[t * N_COLS + col];
            let ui = uniq.binary_search(&r).unwrap();
            let raw = &uniq_rows[ui];
            let mut vals = [0.0f32; HEAD_DIM];
            let mut sq = 0.0f32;
            for d in 0..HEAD_DIM {
                let v = bf16_to_f32(u16::from_le_bytes([raw[2 * d], raw[2 * d + 1]]));
                vals[d] = v;
                sq += v * v;
            }
            let inv = 1.0f32 / (sq / (HEAD_DIM as f32) + ENGRAM_NORM_EPS).sqrt();
            let wn = &ls.head_norms[col];
            let dst =
                &mut emb_host[t * PLE_DIM + col * HEAD_DIM..t * PLE_DIM + (col + 1) * HEAD_DIM];
            for d in 0..HEAD_DIM {
                dst[d] = vals[d] * inv * wn[d];
            }
        }
    }
    Ok((emb_host, keep, n_uniq as u64))
}

/// Hy4.1 Engram 4L(`L1/11/21/31`) 호스트+GPU 통합 런타임(백그라운드 O_DIRECT 프리페치 지원).
pub struct Hy41EngramRuntime<'d> {
    driver: &'d CudaDriver,
    shared: Arc<PrefetchShared>,
    prefetch_thread: Option<JoinHandle<()>>,
    prefetch_active: bool,
    gpu_layers: BTreeMap<usize, EngramLayerGpu<'d>>,
    emb_dev: DeviceBuf<'d>,
    keys_dev: DeviceBuf<'d>,
    val_dev: DeviceBuf<'d>,
    keep_dev: DeviceBuf<'d>,
    pub lookup_ms: f64,
    pub apply_ms: f64,
    pub total_rows_read: u64,
}

impl Drop for Hy41EngramRuntime<'_> {
    fn drop(&mut self) {
        {
            let mut st = self.shared.state.lock().unwrap();
            st.shutdown = true;
            self.shared.req_cv.notify_all();
        }
        if let Some(h) = self.prefetch_thread.take() {
            let _ = h.join();
        }
    }
}

fn d2h_vec(
    driver: &CudaDriver,
    stream: &crate::driver::CudaStream<'_>,
    p: &Hy41ExactParam,
    bytes: usize,
) -> Result<Vec<u8>> {
    let mut buf = vec![0u8; bytes];
    driver
        .memcpy_d2h_async_at(&mut buf, p.ptr, stream)
        .map_err(err)?;
    stream.synchronize().map_err(err)?;
    Ok(buf)
}

fn pack_bf16_4<'d>(
    driver: &'d CudaDriver,
    stream: &crate::driver::CudaStream<'_>,
    params: &[Hy41ExactParam],
) -> Result<DeviceBuf<'d>> {
    if params.len() != 4 {
        return Err("Engram 4-스트림 파라미터 수 오류".into());
    }
    let row_bytes = D * 2;
    let mut host = vec![0u8; 4 * row_bytes];
    for (i, p) in params.iter().enumerate() {
        let mut tmp = vec![0u8; row_bytes];
        driver
            .memcpy_d2h_async_at(&mut tmp, p.ptr, stream)
            .map_err(err)?;
        stream.synchronize().map_err(err)?;
        host[i * row_bytes..(i + 1) * row_bytes].copy_from_slice(&tmp);
    }
    let dev = driver.mem_alloc(host.len()).map_err(err)?;
    dev.copy_from_host(&host, stream).map_err(err)?;
    stream.synchronize().map_err(err)?;
    Ok(dev)
}

impl<'d> Hy41EngramRuntime<'d> {
    /// 모델 디렉토리에 `shard 23..26`이 모두 존재하면 활성화, 일부라도 없으면 `Ok(None)`.
    pub fn try_new(
        driver: &'d CudaDriver,
        stream: &crate::driver::CudaStream<'_>,
        w: &Hy41CoreWeights<'d>,
        manifest: &Fitq2Manifest,
        model_dir: &Path,
    ) -> Result<Option<Self>> {
        if std::env::var("HY41_DISABLE_ENGRAM").ok().as_deref() == Some("1") {
            return Ok(None);
        }
        let Some(cfg) = Hy41EngramConfig::from_dir(model_dir)? else {
            return Ok(None);
        };
        let mut host_layers = Vec::with_capacity(ENGRAM_LAYERS.len());
        let mut gpu_layers = BTreeMap::new();
        for &lid in &ENGRAM_LAYERS {
            let Some(ew) = w.layers.get(lid).and_then(|l| l.engram.as_ref()) else {
                return Ok(None);
            };
            let shard_idx = ew.multi_head_embedding.shard;
            let Some(shard_meta) = manifest.shards.get(shard_idx) else {
                return Ok(None);
            };
            let shard_path = model_dir.join(&shard_meta.file);
            if !shard_path.is_file() {
                return Ok(None);
            }
            let expected_rows = ew.multi_head_embedding.shape[0] as usize;
            let tensor_key = manifest
                .tensors
                .get(&ew.multi_head_embedding.name)
                .and_then(|m| m.parts.get("data"))
                .ok_or_else(|| format!("Engram manifest data 키 누락: L{lid}"))?;
            let table = DirectTableFile::open(&shard_path, tensor_key, expected_rows)?;

            // lookup_table D2H (I32 [N])
            let lt_len = ew.lookup_table.shape[0] as usize;
            let lt_raw = d2h_vec(driver, stream, &ew.lookup_table, lt_len * 4)?;
            let mut token_map: Vec<i64> = lt_raw
                .chunks_exact(4)
                .map(|b| i32::from_le_bytes(b.try_into().unwrap()) as i64)
                .collect();
            let pad_mapped = if (cfg.pad_id as usize) < token_map.len() {
                token_map[cfg.pad_id as usize]
            } else {
                0
            };
            if token_map.len() < cfg.vocab_size {
                token_map.resize(cfg.vocab_size, pad_mapped);
            }
            let comp_vocab = (token_map.iter().copied().max().unwrap_or(0) + 1) as usize;
            let primes = *cfg
                .head_vocab_sizes
                .get(&lid)
                .ok_or_else(|| format!("Engram L{lid} primes 누락"))?;
            let mut offsets = [0i64; N_COLS];
            let mut acc = 0i64;
            for oi in 0..2 {
                for hi in 0..8 {
                    let col = oi * 8 + hi;
                    offsets[col] = acc;
                    acc += primes[oi][hi];
                }
            }
            let seed = cfg.seed + 10007u64 * ((lid + 1) as u64);
            let multipliers = engram_ngram_multipliers(seed, comp_vocab);

            // lookup_per_head_norms D2H (16 x [96] BF16 -> f32)
            let mut head_norms = [[0.0f32; HEAD_DIM]; N_COLS];
            for (ci, np) in ew.lookup_per_head_norms.iter().enumerate() {
                let raw = d2h_vec(driver, stream, np, HEAD_DIM * 2)?;
                for (di, b) in raw.chunks_exact(2).enumerate() {
                    head_norms[ci][di] = bf16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                }
            }

            let key_bias_4 = pack_bf16_4(driver, stream, &ew.key_proj_biases)?;
            let norm_key_4 = pack_bf16_4(driver, stream, &ew.norm_key)?;
            let norm_query_4 = pack_bf16_4(driver, stream, &ew.norm_query)?;
            let hc_scales_4 = pack_bf16_4(driver, stream, &ew.unified_per_hc_scales)?;

            host_layers.push(EngramHostLayer {
                layer_id: lid,
                token_map,
                pad_mapped,
                primes,
                offsets,
                multipliers,
                head_norms,
                table,
            });
            gpu_layers.insert(
                lid,
                EngramLayerGpu {
                    key_bias_4,
                    norm_key_4,
                    norm_query_4,
                    hc_scales_4,
                },
            );
        }

        let shared = Arc::new(PrefetchShared {
            pad_id: cfg.pad_id,
            image_token_id: cfg.image_token_id,
            host_layers,
            state: Mutex::new(PrefetchState {
                gen: 0,
                shutdown: false,
                prev_tokens: [None, None],
                cur_tokens: Vec::new(),
                ready: [None, None, None, None],
            }),
            req_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });
        let bg_shared = Arc::clone(&shared);
        let prefetch_thread = thread::Builder::new()
            .name("hy41-engram-prefetch".into())
            .spawn(move || {
                let mut last_gen = 0u64;
                loop {
                    let (cur_gen, prev_tokens, cur_tokens) = {
                        let mut st = bg_shared.state.lock().unwrap();
                        while !st.shutdown && st.gen == last_gen {
                            st = bg_shared.req_cv.wait(st).unwrap();
                        }
                        if st.shutdown {
                            return;
                        }
                        (st.gen, st.prev_tokens, st.cur_tokens.clone())
                    };
                    last_gen = cur_gen;
                    for (slot, ls) in bg_shared.host_layers.iter().enumerate() {
                        let res = compute_layer_lookup(
                            ls,
                            bg_shared.pad_id,
                            bg_shared.image_token_id,
                            prev_tokens,
                            &cur_tokens,
                        );
                        let mut st = bg_shared.state.lock().unwrap();
                        if st.gen != cur_gen || st.shutdown {
                            break;
                        }
                        st.ready[slot] = Some(res);
                        bg_shared.done_cv.notify_all();
                    }
                }
            })
            .map_err(|e| format!("Engram 프리페치 스레드 생성 실패: {e}"))?;

        let emb_dev = driver.mem_alloc(MAX_M * PLE_DIM * 4).map_err(err)?;
        let keys_dev = driver.mem_alloc(4 * MAX_M * D * 4).map_err(err)?;
        let val_dev = driver.mem_alloc(MAX_M * D * 4).map_err(err)?;
        let keep_dev = driver.mem_alloc(MAX_M).map_err(err)?;

        Ok(Some(Self {
            driver,
            shared,
            prefetch_thread: Some(prefetch_thread),
            prefetch_active: false,
            gpu_layers,
            emb_dev,
            keys_dev,
            val_dev,
            keep_dev,
            lookup_ms: 0.0,
            apply_ms: 0.0,
            total_rows_read: 0,
        }))
    }

    pub fn is_direct_io(&self) -> bool {
        self.shared.host_layers.iter().all(|l| l.table.is_direct())
    }

    pub fn layer_count(&self) -> usize {
        self.shared.host_layers.len()
    }

    /// L0 진입 직전 호출: L1→L11→L21→L31 NVMe O_DIRECT pread + 16헤드 RMSNorm을 백그라운드에서 선행 시작한다.
    pub fn begin_prefetch(&mut self, history: &[u32], cur_tokens: &[u32], start_pos: usize) {
        if cur_tokens.is_empty() || cur_tokens.len() > MAX_M {
            self.prefetch_active = false;
            return;
        }
        let prev2 = (start_pos >= 2)
            .then(|| history.get(start_pos - 2).copied())
            .flatten();
        let prev1 = (start_pos >= 1)
            .then(|| history.get(start_pos - 1).copied())
            .flatten();
        let mut st = self.shared.state.lock().unwrap();
        st.prev_tokens = [prev2, prev1];
        st.cur_tokens.clear();
        st.cur_tokens.extend_from_slice(cur_tokens);
        st.ready = [None, None, None, None];
        st.gen = st.gen.wrapping_add(1);
        self.shared.req_cv.notify_one();
        self.prefetch_active = true;
    }

    /// 현재 위치 `start_pos`에 연속 입력되는 `cur_tokens` (`M=1..16`)에 대해 `layer_id` Engram을
    /// `exec.streams()` (`[M, 4, 3072]`)에 잔차 가산한다.
    pub fn apply_layer(
        &mut self,
        layer_id: usize,
        exec: &mut Hy41Exec<'_, 'd>,
        ew: &Hy41EngramLayerWeights,
        history: &[u32],
        cur_tokens: &[u32],
        start_pos: usize,
    ) -> Result<()> {
        let Some(slot) = layer_slot_idx(layer_id) else {
            return Ok(());
        };
        let Some(lg) = self.gpu_layers.get(&layer_id) else {
            return Ok(());
        };
        let m = cur_tokens.len();
        if m == 0 || m > MAX_M {
            return Err(format!("Engram M 범위 오류: {m}"));
        }

        let t0 = std::time::Instant::now();
        let (emb_host, keep, n_uniq) = if self.prefetch_active {
            let mut st = self.shared.state.lock().unwrap();
            while st.ready[slot].is_none() {
                st = self.shared.done_cv.wait(st).unwrap();
            }
            let item = st.ready[slot].take().unwrap()?;
            if slot + 1 == self.shared.host_layers.len() {
                self.prefetch_active = false;
            }
            item
        } else {
            let prev2 = (start_pos >= 2)
                .then(|| history.get(start_pos - 2).copied())
                .flatten();
            let prev1 = (start_pos >= 1)
                .then(|| history.get(start_pos - 1).copied())
                .flatten();
            compute_layer_lookup(
                &self.shared.host_layers[slot],
                self.shared.pad_id,
                self.shared.image_token_id,
                [prev2, prev1],
                cur_tokens,
            )?
        };
        self.total_rows_read += n_uniq;
        self.lookup_ms += t0.elapsed().as_secs_f64() * 1e3;

        // GPU H2D + 5개 plain8 선형(key_projs[0..4], value_proj) + 융합 커널 1회
        let t1 = std::time::Instant::now();
        let emb_bytes = unsafe {
            std::slice::from_raw_parts(emb_host.as_ptr().cast::<u8>(), emb_host.len() * 4)
        };
        self.driver
            .memcpy_h2d_async_at(self.emb_dev.as_raw(), emb_bytes, exec.stream())
            .map_err(err)?;
        self.driver
            .memcpy_h2d_async_at(self.keep_dev.as_raw(), &keep, exec.stream())
            .map_err(err)?;

        let key_stride = (m * D * 4) as u64;
        for h in 0..4 {
            exec.exec_linear(
                &ew.key_projs[h],
                self.emb_dev.as_raw(),
                self.keys_dev.as_raw() + (h as u64) * key_stride,
                m,
                D,
                PLE_DIM,
            )?;
        }
        exec.exec_linear(
            &ew.value_proj,
            self.emb_dev.as_raw(),
            self.val_dev.as_raw(),
            m,
            D,
            PLE_DIM,
        )?;

        let streams_ptr = exec.streams();
        let keys_ptr = self.keys_dev.as_raw();
        let val_ptr = self.val_dev.as_raw();
        let kb_ptr = lg.key_bias_4.as_raw();
        let vb_ptr = ew.value_proj_bias.ptr;
        let nk_ptr = lg.norm_key_4.as_raw();
        let nq_ptr = lg.norm_query_4.as_raw();
        let pg_ptr = ew.unified_pre_gamma.ptr;
        let hs_ptr = lg.hc_scales_4.as_raw();
        let keep_ptr = self.keep_dev.as_raw();
        let m_i32 = m as i32;
        exec.launch_mla(
            Hy41EngramApply,
            [m as u32, 4, 1],
            256,
            args![
                streams_ptr,
                keys_ptr,
                val_ptr,
                kb_ptr,
                vb_ptr,
                nk_ptr,
                nq_ptr,
                pg_ptr,
                hs_ptr,
                keep_ptr,
                m_i32
            ],
        )?;
        let _ = self.shared.host_layers[slot].layer_id;
        self.apply_ms += t1.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numpy_pcg64_multipliers_exact_match() {
        // 공식 Python `engram_ngram_multipliers(seed, 3, 92620)` 실측값과 4층 12개 비트 완전 일치 검증
        assert_eq!(
            engram_ngram_multipliers(20014, 92620),
            [81853575799317, 39690085502883, 24229915018165]
        );
        assert_eq!(
            engram_ngram_multipliers(120084, 92620),
            [19457948045719, 44729556510419, 84779352922315]
        );
        assert_eq!(
            engram_ngram_multipliers(220154, 92620),
            [72974230057307, 21530602121221, 55998057243097]
        );
        assert_eq!(
            engram_ngram_multipliers(320224, 92620),
            [29128509562787, 16745155128523, 22474588302733]
        );
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    #[ignore = "실제 Hy41 shard 00~01 + 23~26 및 GPU0 필요"]
    fn hy41_engram_l1_golden_parity() -> Result<()> {
        let root = std::env::var("HY41_MODEL_DIR")
            .unwrap_or_else(|_| "/projects/models/fitq2/Hy4.1-flash-FITQ2-4bpw".into());
        let dir = Path::new(&root);
        let prompt = [802u32, 8778, 299, 12749, 341];
        let driver = CudaDriver::load().map_err(err)?;
        driver.init().map_err(err)?;
        let ctx = driver.primary_ctx_retain(0).map_err(err)?;
        driver.ctx_set_current(ctx).map_err(err)?;
        let w = Hy41CoreWeights::load_core_only(dir, &driver, ctx)?;
        let mut exec = Hy41Exec::new(&driver, &w, 64)?;
        let mut engram = Hy41EngramRuntime::try_new(
            &driver,
            exec.stream(),
            &w,
            w.pack().manifest(),
            dir,
        )?
        .ok_or("Engram shard 23~26 미존재")?;
        assert_eq!(engram.layer_count(), 4);
        eprintln!(
            "ENGRAM_INIT layers={} direct_io={}",
            engram.layer_count(),
            engram.is_direct_io()
        );

        let m = prompt.len();
        exec.embed_tokens(&prompt)?;
        exec.run_attn_block(0, 0, m)?;
        exec.run_l0_dense_mlp(m)?;
        let n_elems = m * 4 * D;
        let mut before_raw = vec![0u8; n_elems * 4];
        driver
            .memcpy_d2h_async_at(&mut before_raw, exec.streams(), exec.stream())
            .map_err(err)?;
        exec.stream().synchronize().map_err(err)?;

        let ew = w.layers[1].engram.as_ref().ok_or("L1 engram 없음")?;
        engram.apply_layer(1, &mut exec, ew, &[], &prompt, 0)?;
        let mut after_m5_raw = vec![0u8; n_elems * 4];
        driver
            .memcpy_d2h_async_at(&mut after_m5_raw, exec.streams(), exec.stream())
            .map_err(err)?;
        exec.stream().synchronize().map_err(err)?;

        // M=1 x 5 vs M=5 비트 정합 확인
        let mut after_m1_all = Vec::with_capacity(n_elems);
        for t in 0..m {
            let row_bytes = 4 * D * 4;
            driver
                .memcpy_h2d_async_at(
                    exec.streams(),
                    &before_raw[t * row_bytes..(t + 1) * row_bytes],
                    exec.stream(),
                )
                .map_err(err)?;
            engram.apply_layer(1, &mut exec, ew, &prompt[..t], &prompt[t..t + 1], t)?;
            let mut one_raw = vec![0u8; row_bytes];
            driver
                .memcpy_d2h_async_at(&mut one_raw, exec.streams(), exec.stream())
                .map_err(err)?;
            exec.stream().synchronize().map_err(err)?;
            for b in one_raw.chunks_exact(4) {
                after_m1_all.push(f32::from_le_bytes(b.try_into().unwrap()));
            }
        }
        let after_m5: Vec<f32> = after_m5_raw
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let bit_diff = after_m5
            .iter()
            .zip(&after_m1_all)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let max_m1_m5 = after_m5
            .iter()
            .zip(&after_m1_all)
            .map(|(a, b)| (*a as f64 - *b as f64).abs())
            .fold(0.0f64, f64::max);

        // 공식 PyTorch HyV4FlashEngram 대조
        let tmp = std::env::temp_dir().join(format!("hy41_engram_ref_{}", std::process::id()));
        std::fs::create_dir_all(&tmp).map_err(err)?;
        let before_path = tmp.join("before.bin");
        let ref_path = tmp.join("ref.bin");
        std::fs::write(&before_path, &before_raw).map_err(err)?;
        let py = r#"
import sys, json, mmap, struct, numpy as np, torch
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, '/projects/tools/fitq2')
from fitq.format.reader import HxFile
from fitq.format.codes import snapshot_of
from fitq.convert.families import hy_v4_flash as H
from fitq.convert.families._common import engram_ngram_multipliers, engram_hash_ngrams

root, before_p, ref_p = map(Path, sys.argv[1:4])
torch.set_grad_enabled(False)
cfg_raw = json.loads((root/'config.json').read_text())
tc = SimpleNamespace(**cfg_raw['text_config'])
man = json.loads((root/'fitq_manifest.json').read_text())
hx = HxFile.__new__(HxFile)
hx.version = 2
hx.snapshot = snapshot_of(man['meta'])
hx.device = torch.device('cpu')
hx.tensors = {k:v for k,v in man['tensors'].items() if v['shard'] < 2}
hx.skipped = {}
hx._shard_mms = []
hx._v2_part_offsets = {}
for i in range(2):
    with (root / man['meta']['shards'][i]['file']).open('rb') as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    hx._shard_mms.append(mm)
    start = 8 + int.from_bytes(mm[:8], 'little')
    hdr = json.loads(mm[8:start])
    for name, e in hx.tensors.items():
        if e['shard'] == i:
            loc = hx._v2_part_offsets[name] = {}
            for p, key in e['parts'].items():
                a, b = hdr[key]['data_offsets']
                loc[p] = (a + start, b - a)

layout = H._HyV4EngramLayout.from_cfg(tc, cfg_raw)
mod = H.HyV4FlashEngram(tc, layout)
pref = 'model.layers.1.engram_layer.'
for k, v in mod.named_parameters():
    v.copy_(hx.weight(pref + k))
mod = mod.to(device='cuda', dtype=torch.bfloat16)

tm = hx.weight(pref + 'lookup_table').to(torch.int64).cpu().numpy()
pad_val = int(tm[layout.pad_id])
if len(tm) < int(tc.vocab_size):
    tm = np.concatenate([tm, np.full(int(tc.vocab_size) - len(tm), pad_val, dtype=np.int64)])
ids = np.array([[802, 8778, 299, 12749, 341]], dtype=np.int64)
comp = tm[ids]
orders = layout.head_vocab_sizes[1]
primes = np.array(orders, dtype=np.int64)
flat = [p for o in orders for p in o]
offsets = np.cumsum([0, *flat[:-1]], dtype=np.int64)
muls = engram_ngram_multipliers(layout.seed + 10007 * 2, layout.max_ngram_size, int(tm.max()) + 1)
row_ids = engram_hash_ngrams(comp, pad_val, layout.max_ngram_size, muls, primes, offsets)

mhe_meta = man['tensors'][pref + 'multi_head_embedding.embedding.weight']
sh_file = root / man['meta']['shards'][mhe_meta['shard']]['file']
with sh_file.open('rb') as f:
    hl = struct.unpack('<Q', f.read(8))[0]
    sh_hdr = json.loads(f.read(hl))
    a, b = sh_hdr[mhe_meta['parts']['data']]['data_offsets']
    base = 8 + hl + a
    raw_rows = np.empty((1, 5, 16, 96), dtype=np.uint16)
    for t in range(5):
        for c in range(16):
            f.seek(base + int(row_ids[0, t, c]) * 192)
            raw_rows[0, t, c] = np.frombuffer(f.read(192), dtype=np.uint16)

pre = torch.from_numpy(raw_rows.view(np.int16)).view(torch.bfloat16)
keep = torch.ones((1, 5), dtype=torch.bool)
mod.set_precomputed(pre, keep)
h_in = torch.from_numpy(np.fromfile(before_p, dtype=np.float32).reshape(1, 5, 4, 3072)).to(device='cuda', dtype=torch.bfloat16)
out = mod(h_in).float().cpu().contiguous().numpy()
out.tofile(ref_p)
"#;
        let status = std::process::Command::new("/projects/tools/fitq2/.venv/bin/python")
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .args(["-c", py, &root])
            .arg(&before_path)
            .arg(&ref_path)
            .status()
            .map_err(err)?;
        let ref_bytes = std::fs::read(&ref_path).map_err(err);
        let _ = std::fs::remove_dir_all(&tmp);
        if !status.success() {
            return Err(format!("Engram Python 참조 실패: {status}"));
        }
        let ref_f32: Vec<f32> = ref_bytes?
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let (mut dot, mut x2, mut y2, mut max_abs) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in after_m5.iter().zip(&ref_f32) {
            let (a, b) = (a as f64, b as f64);
            dot += a * b;
            x2 += a * a;
            y2 += b * b;
            max_abs = max_abs.max((a - b).abs());
        }
        let cos = dot / (x2 * y2).sqrt();
        eprintln!(
            "ENGRAM_L1_GOLDEN cos={cos:.10} max_abs={max_abs:.6e} m1_vs_m5_bit_diff={bit_diff}/{n_elems} m1_vs_m5_max={max_m1_m5:.6e} lookup_ms={:.3} apply_ms={:.3}",
            engram.lookup_ms, engram.apply_ms
        );
        drop(engram);
        drop(exec);
        drop(w);
        driver.primary_ctx_release(0).map_err(err)?;
        assert!(cos >= 0.9995, "Engram L1 골든 코사인 미달: {cos}");
        Ok(())
    }
}
