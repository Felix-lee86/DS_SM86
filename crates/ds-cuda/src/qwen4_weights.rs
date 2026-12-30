//! Qwen4 전용 FITQ VRAM 가중치 로더(Muse-Glimmer `fitq_weights`와 완전히 분리).
//!
//! `model.fitq`의 텍스트 가중치 중 VRAM 상주분(약 13.5 GiB)을 **파일 순서를 보존한 소수의 연속 슬랩**으로
//! 적재한다. 파트 오프셋이 전부 64바이트 정렬이므로 슬랩 안에서도 정렬이 유지되고, 텐서 32,357개를
//! 개별 `cuMemAlloc` 하지 않는다(실모델은 슬랩 3개). 텐서별 디바이스 주소는 `슬랩 기준주소 + (파일 오프셋 − 슬랩 시작)`이다.
//!
//! - VRAM 상주: 40층 HC/GDN/Full-Attn/MLP(라우터·공유 전문가·256 라우티드 전문가 mixed-tier 포인터 테이블),
//!   층 1 PLE 투영 가중치, 최종 HC 믹서, `lm_head`(plain8) + `ko_gate_rank1.bin`.
//! - 호스트 상주(VRAM 0): `embed_tokens`와 `ngram_embedding.shard_*`(int8row) — 파일 오프셋 인덱스만 보관하고
//!   토큰/해시 행을 시크 읽기로 조회한다. `model.visual.*`는 Phase 3까지 제외한다.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;
use std::sync::Arc;
use ds_core::fitq2_pack::{detect_fitq_format, FitqFormatVersion, Fitq2Storage, Fitq2Pack, Fitq2Manifest, Fitq2TensorMeta};
use crate::fitq2_weights::{Fitq2GpuArena, Fitq2HostTables, Fitq2HostTable};

use serde_json::Value;

use crate::driver::{CudaDriver, DeviceBuf, CU_STREAM_NON_BLOCKING};
use crate::qwen4_fitq_ref::{decode_int8row_row, FitqFileRef, FitqTier};
use crate::qwen4_forward_ref::KoGate;
pub use crate::qwen4_fitq2::Qwen4Stage;

/// 라우티드 전문가 수(층당).
pub const QWEN4_NUM_EXPERTS: usize = 256;
/// 호스트→디바이스 스테이징 청크 크기.
const STAGING_CHUNK: usize = 128 << 20;
/// 이 간격 이하로 떨어진 상주 파트는 같은 슬랩으로 합친다(정렬 패딩 흡수).
const SPAN_MERGE_GAP: u64 = 4096;
/// 전문가 포인터 테이블 1세트(전문가 256개)의 바이트 크기와 필드 오프셋.
const TBL_STREAMS: usize = 0;
const TBL_SROW: usize = 8 * QWEN4_NUM_EXPERTS;
const TBL_OUT_SIGNS: usize = 16 * QWEN4_NUM_EXPERTS;
const TBL_SIGN_IN: usize = 24 * QWEN4_NUM_EXPERTS;
const TBL_TIER: usize = 32 * QWEN4_NUM_EXPERTS;
const TBL_UNIT: usize = 36 * QWEN4_NUM_EXPERTS;
const TBL_SET_BYTES: usize = 40 * QWEN4_NUM_EXPERTS;

// ───────────────────────────── 텐서 서술자 ─────────────────────────────

/// 선형 가중치 저장 방식.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearKind {
    Packed(FitqTier),
    Plain8,
}

/// `packed`/`plain8` 선형(회전 기저) 1건의 디바이스 바인딩. 주소 0은 "없음"(회전 없음)이다.
#[derive(Clone, Debug)]
pub struct GpuLinear {
    /// v2에서는 이 코드가 저장 방식을 결정한다. kind는 v1 ABI 전용.
    pub fitq2_code: Option<u32>,
    pub kind: LinearKind,
    pub n: usize,
    pub k: usize,
    /// packed: 타일 스트림(u32), plain8: `u8` 행렬.
    pub data: u64,
    /// fp16 `[N]` 행 스케일.
    pub s_row: u64,
    /// `rot_out > 1`일 때 `[N]` 부호 비트(LSB-first u32), 아니면 0.
    pub out_signs: u64,
    /// `rot_in > 1`일 때 `[K]` 부호 비트(다른 텐서와 공유 가능), 아니면 0.
    pub sign_in: u64,
    pub unit: f32,
    pub rot_in: usize,
    pub rot_out: usize,
}

/// `exact` 텐서 dtype.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExactDtype {
    Bf16,
    F32,
    F16,
    I64,
}

impl ExactDtype {
    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "BF16" => Ok(Self::Bf16),
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "I64" => Ok(Self::I64),
            o => Err(format!("지원하지 않는 exact dtype {o:?}")),
        }
    }
}

/// `exact` 텐서(BF16/F32 등 원본 값 그대로).
#[derive(Clone, Debug)]
pub struct GpuExact {
    /// v1의 BF16 투영 중 v2에서 압축된 K/V, 인덱서 및 공유 전문가.
    pub quant: Option<Box<GpuLinear>>,
    pub ptr: u64,
    pub dtype: ExactDtype,
    pub shape: Vec<usize>,
}

impl GpuExact {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// 상주 텐서 1건.
#[derive(Clone, Debug)]
pub enum Qwen4Tensor {
    Linear(GpuLinear),
    Exact(GpuExact),
    /// 회전 부호 비트(`ceil(n/32)` u32 워드).
    Signs { bits: u64, n: usize },
}

// ───────────────────────────── 층 구조 ─────────────────────────────

/// Hyper-Connection 1세트(`attn_hyper_connection` / `mlp_hyper_connection`).
#[derive(Clone, Debug)]
pub struct Qwen4Hc {
    pub hc_norm: GpuExact,
    pub block_inject: GpuExact,
    /// plain8 `[256, 8192]` (`rot_in=8192`, `rot_out=128`).
    pub down: GpuLinear,
    /// plain8 `[8192, 256]` (`rot_in=256`, `rot_out=128`).
    pub up: GpuLinear,
}

/// Gated DeltaNet(선형 어텐션) 층 가중치.
#[derive(Clone, Debug)]
pub struct Qwen4Gdn {
    pub a_log: GpuExact,
    pub conv1d: GpuExact,
    pub dt_bias: GpuExact,
    pub in_proj_a: GpuExact,
    pub in_proj_b: GpuExact,
    pub in_proj_qkv: GpuLinear,
    pub in_proj_z: GpuLinear,
    pub out_proj: GpuLinear,
    pub norm: GpuExact,
}

/// Full Attention 층 가중치(QSA 인덱서 포함).
#[derive(Clone, Debug)]
pub struct Qwen4FullAttn {
    pub q_proj: GpuLinear,
    pub k_proj: GpuExact,
    pub v_proj: GpuExact,
    pub o_proj: GpuLinear,
    pub q_norm: GpuExact,
    pub k_norm: GpuExact,
    pub index_qk_proj: GpuExact,
    pub index_k_layernorm: GpuExact,
    pub index_q_layernorm: GpuExact,
}

/// 토큰 믹서(층 종류에 따라 하나).
#[derive(Clone, Debug)]
pub enum Qwen4Mixer {
    Gdn(Qwen4Gdn),
    Full(Qwen4FullAttn),
}

/// 한 층의 라우티드 전문가 256개(`gate_up` 또는 `down`) 메타 + GPU 포인터 테이블.
///
/// 테이블은 `QWEN4_NUM_EXPERTS`개 엔트리의 SoA 배열로, Phase 1B-2b/Phase 2 MoE 커널이 전문가 인덱스로 즉시 간접 참조한다:
/// `u64 streams[256]`, `u64 s_row[256]`, `u64 out_signs[256]`, `u64 sign_in[256]`, `u32 tier[256]`, `f32 unit[256]`.
#[derive(Clone, Debug)]
pub struct ExpertSet {
    pub n: usize,
    pub k: usize,
    pub rot_in: usize,
    pub rot_out: usize,
    pub codes: Vec<u32>,
    pub tiers: Vec<FitqTier>,
    pub streams: Vec<u64>,
    pub s_row: Vec<u64>,
    pub out_signs: Vec<u64>,
    pub sign_in: Vec<u64>,
    pub unit: Vec<f32>,
    /// 256개 전문가가 같은 `sign_in` 텐서를 공유하는지(실측: `gate_up`=공유, `down`=전문가별).
    pub sign_in_shared: bool,
    /// 디바이스 포인터 테이블 시작 주소(`tier`/`unit` 포함 1세트 10 KiB).
    pub table: u64,
}

impl ExpertSet {
    pub fn streams_table(&self) -> u64 {
        self.table + TBL_STREAMS as u64
    }
    pub fn s_row_table(&self) -> u64 {
        self.table + TBL_SROW as u64
    }
    pub fn out_signs_table(&self) -> u64 {
        self.table + TBL_OUT_SIGNS as u64
    }
    pub fn sign_in_table(&self) -> u64 {
        self.table + TBL_SIGN_IN as u64
    }
    pub fn tier_table(&self) -> u64 {
        self.table + TBL_TIER as u64
    }
    pub fn unit_table(&self) -> u64 {
        self.table + TBL_UNIT as u64
    }

    /// 전문가 `e`의 단일 GEMV 서술자(디바이스 포인터는 테이블이 아니라 직접 값).
    pub fn linear(&self, e: usize) -> GpuLinear {
        GpuLinear {
            fitq2_code: self.codes.get(e).copied(),
            kind: self.tiers.get(e).copied().map_or(LinearKind::Plain8, LinearKind::Packed),
            n: self.n,
            k: self.k,
            data: self.streams[e],
            s_row: self.s_row[e],
            out_signs: self.out_signs[e],
            sign_in: self.sign_in[e],
            unit: self.unit[e],
            rot_in: self.rot_in,
            rot_out: self.rot_out,
        }
    }

    fn pack_table(&self) -> Vec<u8> {
        let mut b = vec![0u8; TBL_SET_BYTES];
        for e in 0..QWEN4_NUM_EXPERTS {
            let put64 = |b: &mut [u8], base: usize, v: u64| b[base + 8 * e..base + 8 * e + 8].copy_from_slice(&v.to_le_bytes());
            put64(&mut b, TBL_STREAMS, self.streams[e]);
            put64(&mut b, TBL_SROW, self.s_row[e]);
            put64(&mut b, TBL_OUT_SIGNS, self.out_signs[e]);
            put64(&mut b, TBL_SIGN_IN, self.sign_in[e]);
            b[TBL_TIER + 4 * e..TBL_TIER + 4 * e + 4].copy_from_slice(&self.codes.get(e).copied().unwrap_or_else(|| tier_id(self.tiers[e])).to_le_bytes());
            b[TBL_UNIT + 4 * e..TBL_UNIT + 4 * e + 4].copy_from_slice(&self.unit[e].to_le_bytes());
        }
        b
    }
}

/// 테이블에 기록되는 코덱 번호(`FitqTier::ALL` 순서: t2=0 … t6=6).
pub fn tier_id(t: FitqTier) -> u32 {
    FitqTier::ALL.iter().position(|&x| x == t).unwrap() as u32
}

/// MLP(MoE) 층 가중치.
#[derive(Clone, Debug)]
pub struct Qwen4Mlp {
    /// 라우터 `[256, 2048]` BF16.
    pub gate: GpuExact,
    pub shared_gate_proj: GpuExact,
    pub shared_up_proj: GpuExact,
    pub shared_down_proj: GpuExact,
    /// `[1, 2048]` BF16.
    pub shared_expert_gate: GpuExact,
    pub gate_up: ExpertSet,
    pub down: ExpertSet,
}

/// 40층 중 한 층의 VRAM 상주 가중치.
#[derive(Clone, Debug)]
pub struct Qwen4Layer {
    pub index: usize,
    pub attn_hc: Qwen4Hc,
    pub mlp_hc: Qwen4Hc,
    pub mixer: Qwen4Mixer,
    pub mlp: Qwen4Mlp,
}

/// 층 1 PLE GPU 가중치 + 호스트 상수(`I64` 상수 테이블).
#[derive(Clone, Debug)]
pub struct Qwen4Ple {
    pub layer: usize,
    pub key_proj: GpuLinear,
    pub value_proj: GpuLinear,
    pub conv1d: GpuExact,
    pub norm_conv: GpuExact,
    pub norm_key: GpuExact,
    pub norm_query: GpuExact,
    pub layer_multipliers: Vec<i64>,
    pub ngram_heads_offsets: Vec<i64>,
    pub ngram_heads_vocab_sizes: Vec<i64>,
}

/// 최종 `hyper_connection_mixer`(전부 BF16 exact).
#[derive(Clone, Debug)]
pub struct Qwen4FinalMixer {
    pub hc_norm: GpuExact,
    /// `[256, 8192]`
    pub down: GpuExact,
    /// `[8192, 256]`
    pub up: GpuExact,
}

/// KO-Gate rank-r 차분(디바이스).
pub struct Qwen4KoGate<'d> {
    pub rank: usize,
    pub vocab: usize,
    pub hidden: usize,
    pub alpha_default: f32,
    pub v: DeviceBuf<'d>,
    pub u: DeviceBuf<'d>,
}

// ───────────────────────────── 호스트 상주 테이블 ─────────────────────────────

/// 호스트 상주 `int8row` 테이블(파일 오프셋 인덱스만 보관, 행은 시크 읽기).
#[derive(Clone, Debug)]
pub struct HostTable {
    pub rows: usize,
    pub d: usize,
    v2: Option<Fitq2HostTable>,
    scale_abs: u64,
    u8_abs: u64,
}

/// 읽기 전용 파일 메모리 매핑(Unix mmap, 외부 크레이트 0). 실패 시 포지셔널 I/O로 폴백한다.
struct RoMmap {
    ptr: *const u8,
    len: usize,
}

// SAFETY: 읽기 전용 불변 매핑이므로 스레드 간 공유 안전.
unsafe impl Send for RoMmap {}
unsafe impl Sync for RoMmap {}

impl RoMmap {
    #[cfg(unix)]
    fn map(file: &File) -> Option<Self> {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
        }
        const PROT_READ: i32 = 1;
        const MAP_PRIVATE: i32 = 2;
        let len = usize::try_from(file.metadata().ok()?.len()).ok()?;
        if len == 0 {
            return None;
        }
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
        if ptr.is_null() || ptr as usize == usize::MAX {
            return None;
        }
        Some(Self { ptr: ptr as *const u8, len })
    }

    #[cfg(not(unix))]
    fn map(_file: &File) -> Option<Self> {
        None
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        // SAFETY: map에서 유효한 [ptr, ptr+len) 읽기 전용 매핑을 확보했고 Drop 전까지 유지된다.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

#[cfg(unix)]
impl Drop for RoMmap {
    fn drop(&mut self) {
        extern "C" {
            fn munmap(addr: *mut u8, len: usize) -> i32;
        }
        unsafe {
            let _ = munmap(self.ptr as *mut u8, self.len);
        }
    }
}

/// `embed_tokens` + PLE `ngram_embedding.shard_*` 호스트 상주 조회기.
pub struct Qwen4HostTables {
    file: Option<File>,
    v2: Option<Fitq2HostTables>,
    mmap: Option<RoMmap>,
    embed: Option<HostTable>,
    ple_shards: Vec<HostTable>,
    pub tables: HashMap<String, HostTable>,
}

/// 파일의 지정 오프셋에서 정확히 버퍼 크기만큼 읽는다(포지셔널 I/O, 파일 커서·잠금 불필요 → 병렬 조회 안전).
fn read_exact_at(file: &File, mut buf: &mut [u8], mut off: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        while !buf.is_empty() {
            let n = file.read_at(buf, off)?;
            if n == 0 {
                return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "read_at EOF"));
            }
            off += n as u64;
            buf = &mut buf[n..];
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        while !buf.is_empty() {
            let n = file.seek_read(buf, off)?;
            if n == 0 {
                return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "seek_read EOF"));
            }
            off += n as u64;
            buf = &mut buf[n..];
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, buf, off);
        Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "포지셔널 읽기 미지원"))
    }
}

impl Qwen4HostTables {
    fn new(file: Option<File>, v2: Option<Fitq2HostTables>, tables: HashMap<String, HostTable>, ple_layer: usize) -> Self {
        let mmap = file.as_ref().and_then(RoMmap::map);
        let embed = tables.get(EMBED_NAME).cloned();
        let mut ple_shards = Vec::new();
        for s in 0.. {
            let name = format!("model.language_model.layers.{ple_layer}.ple.ple_embedding.ngram_embedding.shard_{s}.weight");
            match tables.get(&name) {
                Some(t) => ple_shards.push(t.clone()),
                None => break,
            }
        }
        Self { file, v2, mmap, embed, ple_shards, tables }
    }

    /// 테이블 이름 목록과 총 바이트(`scale + u8`).
    pub fn total_bytes(&self) -> u64 {
        if let Some(h) = &self.v2 { return h.total_bytes(); }
        self.tables.values().map(|t| (t.rows * 2 + t.rows * t.d) as u64).sum()
    }

    /// 테이블 `t`의 단일 행 `row`를 0-alloc으로 `dst[..t.d]`에 역양자화한다(mmap 시 syscall 0회).
    #[inline]
    pub fn decode_row_into(&self, t: &HostTable, row: usize, dst: &mut [f32]) -> Result<(), String> {
        if row >= t.rows {
            return Err(format!("호스트 테이블 행 범위 초과: {row} >= {}", t.rows));
        }
        if dst.len() < t.d {
            return Err(format!("출력 버퍼 부족: {} < {}", dst.len(), t.d));
        }
        if let Some(v2) = &self.v2 {
            return v2.read_table_row_f32(t.v2.as_ref().ok_or("FITQ2 테이블 누락")?, row, &mut dst[..t.d]);
        }
        let s_off = t.scale_abs + 2 * row as u64;
        let u_off = t.u8_abs + (row * t.d) as u64;
        if let Some(ref m) = self.mmap {
            let bytes = m.as_slice();
            let si = s_off as usize;
            let ui = u_off as usize;
            if si + 2 > bytes.len() || ui + t.d > bytes.len() {
                return Err("호스트 테이블 mmap 오프셋 범위 초과".into());
            }
            let scale = crate::ops_ref::f16_to_f32(u16::from_le_bytes([bytes[si], bytes[si + 1]]));
            decode_int8row_row(&bytes[ui..ui + t.d], scale, &mut dst[..t.d]);
            return Ok(());
        }
        let file = self.file.as_ref().ok_or("호스트 파일 누락")?;
        let mut sb = [0u8; 2];
        read_exact_at(file, &mut sb, s_off).map_err(|e| e.to_string())?;
        let scale = crate::ops_ref::f16_to_f32(u16::from_le_bytes(sb));
        if t.d <= 2048 {
            let mut q = [0u8; 2048];
            read_exact_at(file, &mut q[..t.d], u_off).map_err(|e| e.to_string())?;
            decode_int8row_row(&q[..t.d], scale, &mut dst[..t.d]);
        } else {
            let mut q = vec![0u8; t.d];
            read_exact_at(file, &mut q, u_off).map_err(|e| e.to_string())?;
            decode_int8row_row(&q, scale, &mut dst[..t.d]);
        }
        Ok(())
    }

    /// `embed_tokens.weight[token]`(2048값)을 0-alloc으로 `dst`에 기록한다.
    #[inline]
    pub fn embed_into(&self, token: usize, dst: &mut [f32]) -> Result<(), String> {
        let t = self.embed.as_ref().ok_or_else(|| format!("호스트 테이블 {EMBED_NAME:?} 없음"))?;
        self.decode_row_into(t, token, dst)
    }

    /// 캐시된 PLE 샤드 `shard`의 행 `row`를 0-alloc으로 `dst`에 기록하고 열 수(`t.d`)를 반환한다.
    #[inline]
    pub fn ple_shard_into(&self, shard: usize, row: usize, dst: &mut [f32]) -> Result<usize, String> {
        let t = self
            .ple_shards
            .get(shard)
            .ok_or_else(|| format!("PLE 호스트 샤드 shard_{shard} 없음"))?;
        self.decode_row_into(t, row, dst)?;
        Ok(t.d)
    }

    /// PLE 샤드 `shard`의 열 수(행을 병렬 조회하기 전에 목적지 오프셋을 미리 정하는 데 쓴다).
    pub fn ple_shard_cols(&self, shard: usize) -> Option<usize> {
        self.ple_shards.get(shard).map(|t| t.d)
    }

    /// `int8row` 테이블에서 행들을 원본 기저 fp32로 복원한다(mmap 시 syscall 0회).
    pub fn int8row_rows(&self, name: &str, rows: &[usize]) -> Result<(usize, Vec<f32>), String> {
        let t = self
            .tables
            .get(name)
            .ok_or_else(|| format!("호스트 테이블 {name:?} 없음"))?;
        let mut out = vec![0f32; rows.len() * t.d];
        for (i, &r) in rows.iter().enumerate() {
            self.decode_row_into(t, r, &mut out[i * t.d..(i + 1) * t.d])?;
        }
        Ok((t.d, out))
    }

    /// `embed_tokens.weight[token]`(2048값).
    pub fn embed_row(&self, token: usize) -> Result<Vec<f32>, String> {
        self.int8row_rows(EMBED_NAME, &[token]).map(|(_, v)| v)
    }
}

const EMBED_NAME: &str = "model.language_model.embed_tokens.weight";

// ───────────────────────────── 적재 통계 ─────────────────────────────

/// 로딩 실측.
#[derive(Clone, Debug, Default)]
pub struct Qwen4LoadStats {
    /// VRAM 상주 가중치 바이트(슬랩 합).
    pub resident_bytes: u64,
    /// 포인터 테이블 등 부가 VRAM 바이트.
    pub extra_bytes: u64,
    pub spans: usize,
    pub resident_tensors: usize,
    pub host_tables: usize,
    pub host_table_bytes: u64,
    pub skipped_vision: usize,
    pub seconds: f64,
    /// 어떤 구조체에도 귀속되지 않은 상주 텐서 이름(정상 모델은 비어 있어야 함).
    pub unclaimed: Vec<String>,
}

// ───────────────────────────── 슬랩 계획(순수 함수) ─────────────────────────────

/// `[start, end)` 파일 구간 목록을 `gap` 이하 간격이면 합쳐 정렬된 슬랩 구간으로 만든다.
pub fn merge_spans(mut ranges: Vec<(u64, u64)>, gap: u64) -> Vec<(u64, u64)> {
    ranges.retain(|r| r.1 > r.0);
    ranges.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (s, e) in ranges {
        match out.last_mut() {
            Some(last) if s <= last.1.saturating_add(gap) => last.1 = last.1.max(e),
            _ => out.push((s, e)),
        }
    }
    out
}

struct SpanMap {
    /// (파일 시작, 파일 끝, 디바이스 기준주소)
    spans: Vec<(u64, u64, u64)>,
}

impl SpanMap {
    fn addr(&self, file_off: u64, len: u64) -> Result<u64, String> {
        let i = self.spans.partition_point(|s| s.0 <= file_off);
        if i == 0 {
            return Err(format!("파일 오프셋 {file_off}이 어떤 슬랩에도 속하지 않는다"));
        }
        let s = self.spans[i - 1];
        if file_off + len > s.1 {
            return Err(format!("구간 [{file_off}+{len}]이 슬랩 [{}, {})을 넘는다", s.0, s.1));
        }
        Ok(s.2 + (file_off - s.0))
    }
}

// ───────────────────────────── 헤더 해석 ─────────────────────────────

fn rec_str<'a>(rec: &'a Value, key: &str) -> Option<&'a str> {
    rec.get(key).and_then(|v| v.as_str())
}

fn rec_usize(rec: &Value, key: &str) -> Result<usize, String> {
    rec.get(key)
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .ok_or_else(|| format!("키 {key:?}가 정수가 아니다"))
}

fn rec_shape(rec: &Value) -> Result<Vec<usize>, String> {
    rec.get("shape")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "shape가 배열이 아니다".to_string())?
        .iter()
        .map(|v| v.as_u64().map(|x| x as usize).ok_or_else(|| "shape 원소 오류".to_string()))
        .collect()
}

/// 파트 `(상대 오프셋, 길이)`.
fn part_range(rec: &Value, part: &str) -> Option<(u64, u64)> {
    let a = rec.get("parts")?.get(part)?.as_array()?;
    Some((a.first()?.as_u64()?, a.get(1)?.as_u64()?))
}

/// VRAM 상주 대상인가(비전·임베딩·PLE 해시 테이블 제외).
fn is_vram_resident(name: &str, rec: &Value) -> bool {
    if name.starts_with("model.visual") || rec_str(rec, "role") == Some("vision") {
        return false;
    }
    if name == EMBED_NAME || name.contains("ngram_embedding.shard") {
        return false;
    }
    true
}

struct Loader<'a> {
    tensors: &'a serde_json::Map<String, Value>,
    payload_base: u64,
    map: SpanMap,
}

impl Loader<'_> {
    fn dev(&self, name: &str, part: &str) -> Result<u64, String> {
        let rec = self.tensors.get(name).ok_or_else(|| format!("텐서 {name:?}가 헤더에 없다"))?;
        let (off, len) = part_range(rec, part).ok_or_else(|| format!("{name}.{part} 파트 없음"))?;
        self.map.addr(self.payload_base + off, len).map_err(|e| format!("{name}.{part}: {e}"))
    }

    fn build(&self, name: &str, rec: &Value) -> Result<Qwen4Tensor, String> {
        let kind = rec_str(rec, "kind").ok_or_else(|| format!("{name}: kind 없음"))?;
        match kind {
            "packed" | "plain8" => {
                let shape = rec_shape(rec)?;
                if shape.len() != 2 {
                    return Err(format!("{name}: 2차원이 아니다"));
                }
                let (rot_in, rot_out) = (rec_usize(rec, "rot_in")?, rec_usize(rec, "rot_out")?);
                let sign_in = if rot_in > 1 {
                    let sname = rec_str(rec, "sign_in").ok_or_else(|| format!("{name}: sign_in 없음"))?;
                    self.dev(sname, "bits")?
                } else {
                    0
                };
                let out_signs = if rot_out > 1 { self.dev(name, "out_signs")? } else { 0 };
                let (kind_v, data, unit) = if kind == "packed" {
                    let code = rec_str(rec, "code").ok_or_else(|| format!("{name}: code 없음"))?;
                    let tier = FitqTier::from_code(code).ok_or_else(|| format!("{name}: 알 수 없는 코덱 {code}"))?;
                    let unit = rec.get("unit").and_then(|v| v.as_f64()).ok_or_else(|| format!("{name}: unit 없음"))? as f32;
                    (LinearKind::Packed(tier), self.dev(name, "streams")?, unit)
                } else {
                    (LinearKind::Plain8, self.dev(name, "u8")?, 1.0)
                };
                Ok(Qwen4Tensor::Linear(GpuLinear {
                    fitq2_code: None,
                    kind: kind_v,
                    n: shape[0],
                    k: shape[1],
                    data,
                    s_row: self.dev(name, "s_row")?,
                    out_signs,
                    sign_in,
                    unit,
                    rot_in,
                    rot_out,
                }))
            }
            "exact" => Ok(Qwen4Tensor::Exact(GpuExact {
                quant: None,
                ptr: self.dev(name, "data")?,
                dtype: ExactDtype::parse(rec_str(rec, "dtype").ok_or_else(|| format!("{name}: dtype 없음"))?)?,
                shape: rec_shape(rec)?,
            })),
            "signs" => Ok(Qwen4Tensor::Signs {
                bits: self.dev(name, "bits")?,
                n: rec_usize(rec, "n")?,
            }),
            other => Err(format!("{name}: VRAM 상주 불가 kind {other:?}")),
        }
    }
}

struct Registry {
    map: HashMap<String, Qwen4Tensor>,
    claimed: HashSet<String>,
}

impl Registry {
    fn lin(&mut self, name: String) -> Result<GpuLinear, String> {
        match self.map.get(&name) {
            Some(Qwen4Tensor::Linear(l)) => {
                self.claimed.insert(name);
                Ok(l.clone())
            }
            Some(_) => Err(format!("{name}: 선형(packed/plain8)이 아니다")),
            None => Err(format!("{name}: 상주 텐서가 없다")),
        }
    }

    fn ex(&mut self, name: String) -> Result<GpuExact, String> {
        match self.map.get(&name) {
            Some(Qwen4Tensor::Exact(e)) => {
                self.claimed.insert(name);
                Ok(e.clone())
            }
            Some(_) => Err(format!("{name}: exact가 아니다")),
            None => Err(format!("{name}: 상주 텐서가 없다")),
        }
    }

    fn projection(&mut self, name: String) -> Result<GpuExact, String> {
        if matches!(self.map.get(&name), Some(Qwen4Tensor::Linear(l)) if l.fitq2_code.is_some()) {
            let l = self.lin(name)?;
            Ok(GpuExact { ptr: 0, dtype: ExactDtype::Bf16, shape: vec![l.n, l.k], quant: Some(Box::new(l)) })
        } else {
            self.ex(name)
        }
    }

    fn has(&self, name: &str) -> bool {
        self.map.contains_key(name)
    }

    fn hc(&mut self, p: &str) -> Result<Qwen4Hc, String> {
        Ok(Qwen4Hc {
            hc_norm: self.ex(format!("{p}.hc_norm.weight"))?,
            block_inject: self.ex(format!("{p}.block_inject_weight.weight"))?,
            down: self.lin(format!("{p}.input_mix_weight_down.weight"))?,
            up: self.lin(format!("{p}.input_mix_weight_up.weight"))?,
        })
    }

    fn expert_set(&mut self, layer: usize, which: &str) -> Result<ExpertSet, String> {
        let mut set = ExpertSet {
            n: 0,
            k: 0,
            rot_in: 0,
            rot_out: 0,
            codes: Vec::new(),
            tiers: Vec::with_capacity(QWEN4_NUM_EXPERTS),
            streams: Vec::new(),
            s_row: Vec::new(),
            out_signs: Vec::new(),
            sign_in: Vec::new(),
            unit: Vec::new(),
            sign_in_shared: true,
            table: 0,
        };
        for e in 0..QWEN4_NUM_EXPERTS {
            let name = format!("model.language_model.layers.{layer}.mlp.experts.{e}.{which}");
            let l = self.lin(name.clone())?;
            if let Some(code) = l.fitq2_code {
                set.codes.push(code);
            } else if let LinearKind::Packed(tier) = l.kind {
                set.tiers.push(tier);
            } else {
                return Err(format!("{name}: 전문가는 packed여야 한다"));
            };
            if e == 0 {
                set.n = l.n;
                set.k = l.k;
                set.rot_in = l.rot_in;
                set.rot_out = l.rot_out;
            } else if (l.n, l.k, l.rot_in, l.rot_out) != (set.n, set.k, set.rot_in, set.rot_out) {
                return Err(format!("{name}: 전문가 간 shape/회전 불일치"));
            }
            set.streams.push(l.data);
            set.s_row.push(l.s_row);
            set.out_signs.push(l.out_signs);
            set.sign_in.push(l.sign_in);
            set.unit.push(l.unit);
        }
        set.sign_in_shared = set.sign_in.iter().all(|&p| p == set.sign_in[0]);
        Ok(set)
    }
}

// ───────────────────────────── 로더 본체 ─────────────────────────────

impl Qwen4Stage {
    fn resident_filter<'a>(&'a self, mf: &'a Fitq2Manifest) -> impl Fn(&str, &Fitq2TensorMeta) -> bool + 'a {
        // 비전/MTP의 부호도 role=signs이므로 본체가 참조하는 부호만 선택한다.
        let mut signs = HashSet::new();
        for (_, t) in mf
            .tensors
            .iter()
            .filter(|(name, t)| self.includes(name) && !matches!(t.role.as_str(), "vision" | "mtp"))
        {
            if let Fitq2Storage::Packed { sign_in: Some(s), .. } | Fitq2Storage::Plain8 { sign_in: Some(s), .. } =
                &t.storage
            {
                signs.insert(s.as_str());
            }
        }
        move |name: &str, t: &Fitq2TensorMeta| match t.role.as_str() {
            "signs" => signs.contains(name),
            "table" | "table_const" | "embedding" | "vision" | "mtp" => false,
            _ => self.includes(name),
        }
    }
}

/// Qwen4 VRAM 상주 가중치 묶음. 필드 소유권 = 디바이스 슬랩(드롭 시 VRAM 반납).
pub struct Qwen4Weights<'d> {
    pub fitq_version: u8,
    pub fitq2_pack: Option<Arc<Fitq2Pack>>,
    _arena: Option<Fitq2GpuArena<'d>>,
    _spans: Vec<DeviceBuf<'d>>,
    _tables: Option<DeviceBuf<'d>>,
    pub tensors: HashMap<String, Qwen4Tensor>,
    pub layers: Vec<Qwen4Layer>,
    pub ple: Option<Qwen4Ple>,
    pub(crate) stage: Qwen4Stage,
    output: Option<(Qwen4FinalMixer, GpuLinear)>,
    pub ko_gate: Option<Qwen4KoGate<'d>>,
    pub host: Qwen4HostTables,
    pub stats: Qwen4LoadStats,
}

impl<'d> Qwen4Weights<'d> {
    /// `model_dir/model.fitq`(+ 선택 `ko_gate_rank1.bin`)을 현재 CUDA 컨텍스트에 적재한다.
    ///
    /// 호출 전에 `driver.ctx_set_current(ctx)`가 되어 있어야 한다.
    pub fn load(driver: &'d CudaDriver, model_dir: impl AsRef<Path>) -> Result<Self, String> {
        let t0 = Instant::now();
        let dir = model_dir.as_ref();
        if detect_fitq_format(dir) == FitqFormatVersion::V2 {
            let pack = Arc::new(Fitq2Pack::open(dir).map_err(|e| e.to_string())?);
            return Self::load_stage(driver, dir, pack, Qwen4Stage::all(), t0);
        }
        let fitq_path: PathBuf = dir.join("model.fitq");
        let fq = FitqFileRef::open(&fitq_path)?;
        let tensors = fq
            .header()
            .get("tensors")
            .and_then(|v| v.as_object())
            .ok_or_else(|| "헤더에 tensors가 없다".to_string())?;
        let mut file = File::open(&fitq_path).map_err(|e| format!("{} 열기 실패: {e}", fitq_path.display()))?;
        let payload_base = {
            let mut pre = [0u8; 16];
            file.read_exact(&mut pre).map_err(|e| e.to_string())?;
            16 + u64::from_le_bytes(pre[8..16].try_into().unwrap())
        };

        // 1) 상주/호스트/제외 분류 + 상주 파트 구간 수집
        let mut ranges = Vec::new();
        let mut host_tables = HashMap::new();
        let mut stats = Qwen4LoadStats::default();
        for (name, rec) in tensors {
            if is_vram_resident(name, rec) {
                let parts = rec.get("parts").and_then(|v| v.as_object()).ok_or_else(|| format!("{name}: parts 없음"))?;
                for p in parts.keys() {
                    let (off, len) = part_range(rec, p).ok_or_else(|| format!("{name}.{p}: 구간 오류"))?;
                    ranges.push((payload_base + off, payload_base + off + len));
                }
                stats.resident_tensors += 1;
            } else if name.starts_with("model.visual") || rec_str(rec, "role") == Some("vision") {
                stats.skipped_vision += 1;
            } else {
                if rec_str(rec, "kind") != Some("int8row") {
                    return Err(format!("{name}: 호스트 상주는 int8row만 지원한다"));
                }
                let shape = rec_shape(rec)?;
                let (sc, u8p) = (
                    part_range(rec, "scale").ok_or_else(|| format!("{name}.scale 없음"))?,
                    part_range(rec, "u8").ok_or_else(|| format!("{name}.u8 없음"))?,
                );
                host_tables.insert(
                    name.clone(),
                    HostTable { v2: None, rows: shape[0], d: shape[1], scale_abs: payload_base + sc.0, u8_abs: payload_base + u8p.0 },
                );
            }
        }
        let spans = merge_spans(ranges, SPAN_MERGE_GAP);
        stats.spans = spans.len();
        stats.host_tables = host_tables.len();

        // 2) 슬랩 할당 + 순차 H2D(핀드 스테이징 2중 버퍼)
        let stream = driver.stream_create(CU_STREAM_NON_BLOCKING).map_err(|e| e.to_string())?;
        let mut staging = [
            driver.mem_host_alloc(STAGING_CHUNK).map_err(|e| e.to_string())?,
            driver.mem_host_alloc(STAGING_CHUNK).map_err(|e| e.to_string())?,
        ];
        let events = [
            driver.event_create(0).map_err(|e| e.to_string())?,
            driver.event_create(0).map_err(|e| e.to_string())?,
        ];
        let mut bufs = Vec::new();
        let mut map_spans = Vec::new();
        let mut chunk_idx = 0usize;
        for &(s, e) in &spans {
            let len = (e - s) as usize;
            let buf = driver.mem_alloc(len).map_err(|er| format!("슬랩 {} MiB 할당 실패: {er}", len >> 20))?;
            let base = buf.as_raw();
            let mut done = 0usize;
            while done < len {
                let n = STAGING_CHUNK.min(len - done);
                let b = chunk_idx % 2;
                if chunk_idx >= 2 {
                    events[b].synchronize().map_err(|er| er.to_string())?;
                }
                file.seek(SeekFrom::Start(s + done as u64)).map_err(|er| er.to_string())?;
                file.read_exact(&mut staging[b].as_mut_slice()[..n]).map_err(|er| format!("모델 읽기 실패: {er}"))?;
                driver
                    .memcpy_h2d_async_at(base + done as u64, &staging[b].as_slice()[..n], &stream)
                    .map_err(|er| er.to_string())?;
                events[b].record(&stream).map_err(|er| er.to_string())?;
                chunk_idx += 1;
                done += n;
            }
            map_spans.push((s, e, base));
            stats.resident_bytes += len as u64;
            bufs.push(buf);
        }
        stream.synchronize().map_err(|e| e.to_string())?;
        drop(staging);

        // 3) 텐서 서술자
        let loader = Loader { tensors, payload_base, map: SpanMap { spans: map_spans } };
        let mut reg = Registry { map: HashMap::new(), claimed: HashSet::new() };
        for (name, rec) in tensors {
            if is_vram_resident(name, rec) {
                reg.map.insert(name.clone(), loader.build(name, rec)?);
            }
        }

        let ple_layer = host_tables.keys().find_map(|name| {
            name.strip_prefix("model.language_model.layers.")?.split_once(".ple.")?.0.parse().ok()
        }).unwrap_or(1);
        let host = Qwen4HostTables::new(Some(file), None, host_tables, ple_layer);
        Self::assemble(driver, dir, t0, reg, stats, bufs, host, None, None, Qwen4Stage::all(), stream, |name| fq.read_exact_i64(name))
    }

    /// 두 GPU가 한 팩의 매핑을 공유한다. 현재 GPU에 해당 구간만 적재한다.
    pub fn load_stage(driver: &'d CudaDriver, dir: &Path, pack: Arc<Fitq2Pack>, stage: Qwen4Stage, t0: Instant) -> Result<Self, String> {
        let mf = pack.manifest();
        if mf.model_type() != Some("qwen4_moe")
            || mf.names.embedding != EMBED_NAME
            || mf.names.layers != "model.language_model.layers."
            || mf.names.head != "lm_head.weight"
            || mf.names.experts != "mlp.experts"
            || mf.a8_block_size != Some(128)
        {
            return Err("Qwen4 FITQ2 이름 또는 A8 블록 계약 불일치".into());
        }
        let h = Fitq2HostTables::from_pack(pack.clone(), |name, t| matches!(t.role.as_str(), "table" | "embedding") && stage.includes(name))?;
        let mut tables = HashMap::new();
        for name in mf.tensors.keys() {
            if let Some(t) = h.table(name) {
                tables.insert(
                    name.clone(),
                    HostTable {
                        rows: t.rows,
                        d: t.cols,
                        v2: Some(t.clone()),
                        scale_abs: 0,
                        u8_abs: 0,
                    },
                );
            }
        }
        let host = Qwen4HostTables::new(None, Some(h), tables, 1);
        if host.ple_shards.len() != 128 * usize::from(stage.load_ple)
            || host.ple_shards.iter().any(|t| t.d != 128)
            || host.embed.as_ref().map(|t| (t.rows, t.d)) != stage.load_embed.then_some((248320, 2048))
            || host.tables.len() != host.ple_shards.len() + usize::from(stage.load_embed)
        {
            return Err("FITQ2 임베딩 또는 128개 PLE 샤드 불일치".into());
        }
        let resident = stage.resident_filter(mf);
        if mf.tensors.values().filter(|t| t.role == "table_const").count() != 3 {
            return Err("FITQ2 PLE 상수 개수 불일치".into());
        }
        let arena = Fitq2GpuArena::load_on_current_ctx(driver, &pack, &resident)?;
        let mut reg = Registry {
            map: HashMap::new(),
            claimed: HashSet::new(),
        };
        for (name, meta) in &mf.tensors {
            if !resident(name, meta) {
                continue;
            }
            let tensor = match &meta.storage {
                Fitq2Storage::Packed { .. } | Fitq2Storage::Plain8 { .. } => {
                    let l = arena.proj_binding(name)?;
                    if l.rot_in != 128
                        || l.a8_block_size != 128
                        || l.k % 128 != 0
                        || l.rot_out != if name == &mf.names.head { 1 } else { 128 }
                        || l.n % l.rot_out.max(16) != 0
                    {
                        return Err(format!("{name}: FITQ2 텍스트 회전/차원 불일치"));
                    }
                    Qwen4Tensor::Linear(GpuLinear {
                        fitq2_code: Some(l.code_id),
                        kind: LinearKind::Plain8,
                        n: l.n as usize,
                        k: l.k as usize,
                        data: l.streams,
                        s_row: l.s_row,
                        sign_in: l.sign_in,
                        out_signs: l.out_signs,
                        unit: l.unit,
                        rot_in: l.rot_in as usize,
                        rot_out: l.rot_out as usize,
                    })
                }
                Fitq2Storage::Exact { dtype } if dtype == "BF16" => Qwen4Tensor::Exact(GpuExact {
                    quant: None,
                    ptr: arena.exact_ptr(name)?,
                    dtype: ExactDtype::Bf16,
                    shape: meta.shape.iter().map(|&v| v as usize).collect(),
                }),
                Fitq2Storage::Signs { n, .. } => Qwen4Tensor::Signs {
                    bits: arena.tensor_part_ptr(name, "bits").ok_or("부호 파트 누락")?,
                    n: *n as usize,
                },
                _ => return Err(format!("{name}: 지원하지 않는 FITQ2 본체 텐서")),
            };
            reg.map.insert(name.clone(), tensor);
        }
        drop(resident);
        let stats = Qwen4LoadStats {
            resident_bytes: arena.total_vram_bytes(),
            spans: arena.slab_count(),
            resident_tensors: reg.map.len(),
            host_tables: host.tables.len(),
            skipped_vision: mf.tensors.values().filter(|v| v.role == "vision").count(),
            ..Default::default()
        };
        let stream = driver
            .stream_create(CU_STREAM_NON_BLOCKING)
            .map_err(|e| e.to_string())?;
        Self::assemble(
            driver,
            dir,
            t0,
            reg,
            stats,
            Vec::new(),
            host,
            Some(pack.clone()),
            Some(arena),
            stage,
            stream,
            |name| {
                if !matches!(pack.tensor(name).map(|t| &t.storage), Some(Fitq2Storage::Exact { dtype }) if dtype == "I64")
                {
                    return Err(format!("{name}: PLE I64 상수 누락"));
                }
                let data = pack.part_bytes(name, "data").map_err(|e| e.to_string())?;
                let len = if name.ends_with("layer_multipliers") { 3 } else { 16 };
                if data.len() != 8 * len {
                    return Err(format!("{name}: PLE 상수 길이 불일치"));
                }
                Ok(data
                    .chunks_exact(8)
                    .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
                    .collect())
            },
        )
    }

    fn assemble(driver: &'d CudaDriver, dir: &Path, t0: Instant, mut reg: Registry,
        mut stats: Qwen4LoadStats, bufs: Vec<DeviceBuf<'d>>, host: Qwen4HostTables,
        fitq2_pack: Option<Arc<Fitq2Pack>>, arena: Option<Fitq2GpuArena<'d>>, mut stage: Qwen4Stage,
        stream: crate::driver::CudaStream<'d>, read_i64: impl Fn(&str) -> Result<Vec<i64>, String>) -> Result<Self, String> {
        // 4) 층 구조 조립
        let lm = "model.language_model.layers.";
        let n_layers = reg
            .map
            .keys()
            .filter_map(|n| n.strip_prefix(lm))
            .filter_map(|r| r.split('.').next()?.parse::<usize>().ok())
            .max()
            .map(|m| m + 1)
            .ok_or_else(|| "층 텐서가 없다".to_string())?;
        if fitq2_pack.is_none() {
            stage.layers.end = n_layers;
        } else if n_layers != stage.layers.end {
            return Err(format!("FITQ2 구간 {:?}의 마지막 층 누락", stage.layers));
        }
        let mut layers = Vec::with_capacity(stage.layers.len());
        let mut table_bytes: Vec<u8> = Vec::new();
        let mut ple = None;
        for l in stage.layers.clone() {
            let p = format!("{lm}{l}");
            let attn_hc = reg.hc(&format!("{p}.attn_hyper_connection"))?;
            let mlp_hc = reg.hc(&format!("{p}.mlp_hyper_connection"))?;
            let mixer = if reg.has(&format!("{p}.self_attn.q_proj.weight")) {
                Qwen4Mixer::Full(Qwen4FullAttn {
                    q_proj: reg.lin(format!("{p}.self_attn.q_proj.weight"))?,
                    k_proj: reg.projection(format!("{p}.self_attn.k_proj.weight"))?,
                    v_proj: reg.projection(format!("{p}.self_attn.v_proj.weight"))?,
                    o_proj: reg.lin(format!("{p}.self_attn.o_proj.weight"))?,
                    q_norm: reg.ex(format!("{p}.self_attn.q_norm.weight"))?,
                    k_norm: reg.ex(format!("{p}.self_attn.k_norm.weight"))?,
                    index_qk_proj: reg.projection(format!("{p}.self_attn.indexer.index_qk_proj.weight"))?,
                    index_k_layernorm: reg.ex(format!("{p}.self_attn.indexer.k_layernorm.weight"))?,
                    index_q_layernorm: reg.ex(format!("{p}.self_attn.indexer.q_layernorm.weight"))?,
                })
            } else {
                Qwen4Mixer::Gdn(Qwen4Gdn {
                    a_log: reg.ex(format!("{p}.linear_attn.A_log"))?,
                    conv1d: reg.ex(format!("{p}.linear_attn.conv1d.weight"))?,
                    dt_bias: reg.ex(format!("{p}.linear_attn.dt_bias"))?,
                    in_proj_a: reg.ex(format!("{p}.linear_attn.in_proj_a.weight"))?,
                    in_proj_b: reg.ex(format!("{p}.linear_attn.in_proj_b.weight"))?,
                    in_proj_qkv: reg.lin(format!("{p}.linear_attn.in_proj_qkv.weight"))?,
                    in_proj_z: reg.lin(format!("{p}.linear_attn.in_proj_z.weight"))?,
                    out_proj: reg.lin(format!("{p}.linear_attn.out_proj.weight"))?,
                    norm: reg.ex(format!("{p}.linear_attn.norm.weight"))?,
                })
            };
            let mut gate_up = reg.expert_set(l, "gate_up")?;
            let mut down = reg.expert_set(l, "down")?;
            gate_up.table = table_bytes.len() as u64; // 임시: 테이블 슬랩 내 오프셋(적재 후 절대 주소로 치환)
            table_bytes.extend_from_slice(&gate_up.pack_table());
            down.table = table_bytes.len() as u64;
            table_bytes.extend_from_slice(&down.pack_table());
            let mlp = Qwen4Mlp {
                gate: reg.ex(format!("{p}.mlp.gate.weight"))?,
                shared_gate_proj: reg.projection(format!("{p}.mlp.shared_expert.gate_proj.weight"))?,
                shared_up_proj: reg.projection(format!("{p}.mlp.shared_expert.up_proj.weight"))?,
                shared_down_proj: reg.projection(format!("{p}.mlp.shared_expert.down_proj.weight"))?,
                shared_expert_gate: reg.ex(format!("{p}.mlp.shared_expert_gate.weight"))?,
                gate_up,
                down,
            };
            if reg.has(&format!("{p}.ple.conv1d.weight")) {
                let i64s = |reg: &mut Registry, n: &str| -> Result<Vec<i64>, String> {
                    let full = format!("{p}.ple.ple_embedding.{n}");
                    reg.claimed.insert(full.clone());
                    read_i64(&full)
                };
                ple = Some(Qwen4Ple {
                    layer: l,
                    key_proj: reg.lin(format!("{p}.ple.key_proj.weight"))?,
                    value_proj: reg.lin(format!("{p}.ple.value_proj.weight"))?,
                    conv1d: reg.ex(format!("{p}.ple.conv1d.weight"))?,
                    norm_conv: reg.ex(format!("{p}.ple.norm_conv.weight"))?,
                    norm_key: reg.ex(format!("{p}.ple.norm_key.weight"))?,
                    norm_query: reg.ex(format!("{p}.ple.norm_query.weight"))?,
                    layer_multipliers: i64s(&mut reg, "layer_multipliers")?,
                    ngram_heads_offsets: i64s(&mut reg, "ngram_heads_offsets")?,
                    ngram_heads_vocab_sizes: i64s(&mut reg, "ngram_heads_vocab_sizes")?,
                });
            }
            layers.push(Qwen4Layer { index: l, attn_hc, mlp_hc, mixer, mlp });
        }
        let output = if stage.load_head {
            let fm = "model.language_model.hyper_connection_mixer";
            let mixer = Qwen4FinalMixer {
                hc_norm: reg.ex(format!("{fm}.hc_norm.weight"))?,
                down: reg.ex(format!("{fm}.input_mix_weight_down.weight"))?,
                up: reg.ex(format!("{fm}.input_mix_weight_up.weight"))?,
            };
            Some((mixer, reg.lin("lm_head.weight".to_string())?))
        } else {
            None
        };

        // 5) 전문가 포인터 테이블 업로드 후 주소 확정
        let tables = if table_bytes.is_empty() {
            None
        } else {
            let tb = driver.mem_alloc(table_bytes.len()).map_err(|e| e.to_string())?;
            driver
                .memcpy_h2d_async_at(tb.as_raw(), &table_bytes, &stream)
                .map_err(|e| e.to_string())?;
            stream.synchronize().map_err(|e| e.to_string())?;
            for ly in &mut layers {
                ly.mlp.gate_up.table += tb.as_raw();
                ly.mlp.down.table += tb.as_raw();
            }
            stats.extra_bytes += table_bytes.len() as u64;
            Some(tb)
        };

        // 6) KO-Gate(선택)
        let ko_path = dir.join("ko_gate_rank1.bin");
        let ko_gate = if stage.load_head && ko_path.is_file() {
            let bytes = std::fs::read(&ko_path).map_err(|e| format!("KO-Gate 읽기 실패: {e}"))?;
            let ko = KoGate::parse(&bytes)?;
            let up = |data: &[f32]| -> Result<DeviceBuf<'d>, String> {
                let raw: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
                let b = driver.mem_alloc(raw.len()).map_err(|e| e.to_string())?;
                driver.memcpy_h2d_async_at(b.as_raw(), &raw, &stream).map_err(|e| e.to_string())?;
                stream.synchronize().map_err(|e| e.to_string())?;
                Ok(b)
            };
            let v = up(&ko.v)?;
            let u = up(&ko.u)?;
            stats.extra_bytes += (v.len() + u.len()) as u64;
            Some(Qwen4KoGate { rank: ko.rank, vocab: ko.vocab, hidden: ko.hidden, alpha_default: ko.alpha_default, v, u })
        } else {
            None
        };

        // 7) 귀속 점검(signs는 sign_in/out 참조용이라 제외)
        let mut unclaimed: Vec<String> = reg
            .map
            .iter()
            .filter(|(n, t)| !matches!(t, Qwen4Tensor::Signs { .. }) && !reg.claimed.contains(*n))
            .map(|(n, _)| n.clone())
            .collect();
        unclaimed.sort();
        stats.unclaimed = unclaimed;

        if fitq2_pack.is_some() && (!stats.unclaimed.is_empty() || stage.load_ple != ple.is_some()
            || layers.iter().any(|l| {
                let m = &l.mlp;
                !m.gate_up.sign_in_shared || (m.gate_up.n, m.gate_up.k, m.down.n, m.down.k) != (1024, 2048, 2048, 512)
                    || m.shared_gate_proj.quant.is_none() || m.shared_up_proj.quant.is_none()
                    || m.shared_down_proj.quant.is_none()
            }) || output.as_ref().is_some_and(|(_, lm)| (lm.n, lm.k) != (248320, 2048))) {
            return Err(format!("FITQ2 층/전문가/헤드 계약 불일치 또는 미귀속 {:?}", stats.unclaimed));
        }
        stats.host_table_bytes = host.total_bytes();
        stats.seconds = t0.elapsed().as_secs_f64();
        Ok(Self {
            fitq_version: if fitq2_pack.is_some() { 2 } else { 1 },
            fitq2_pack, _arena: arena,
            _spans: bufs,
            _tables: tables,
            tensors: reg.map,
            layers,
            ple,
            stage,
            output,
            ko_gate,
            host,
            stats,
        })
    }

    /// 첫 PP 구간에는 최종 HC 믹서와 출력 투영이 없다.
    pub fn output(&self) -> Result<(&Qwen4FinalMixer, &GpuLinear), String> {
        self.output.as_ref().map(|(fm, lm)| (fm, lm)).ok_or_else(|| "Qwen4 첫 PP 구간에는 헤드가 없다".into())
    }

    /// 이름으로 선형 텐서를 찾는다(검증/벤치용).
    pub fn linear(&self, name: &str) -> Result<&GpuLinear, String> {
        match self.tensors.get(name) {
            Some(Qwen4Tensor::Linear(l)) => Ok(l),
            _ => Err(format!("{name}: 선형 텐서가 아니다")),
        }
    }

    /// 이름으로 exact 텐서를 찾는다(검증/벤치용).
    pub fn exact(&self, name: &str) -> Result<&GpuExact, String> {
        match self.tensors.get(name) {
            Some(Qwen4Tensor::Exact(e)) => Ok(e),
            _ => Err(format!("{name}: exact 텐서가 아니다")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pp_weight_filter_has_one_owner_per_layer_and_endpoint() {
        let plan = crate::pp::PpPlan { devices: [0, 1], split: 28, n_layers: 40 };
        let stages = Qwen4Stage::partition(&plan).unwrap();
        for i in 0..40 {
            for suffix in ["mlp.experts.255.down", "attn_hyper_connection.hc_norm.weight"] {
                let name = format!("model.language_model.layers.{i}.{suffix}");
                assert!(Qwen4Stage::all().includes(&name));
                assert_eq!(stages.each_ref().map(|s| s.includes(&name)), [i < 28, i >= 28]);
            }
        }
        for name in [EMBED_NAME, "model.language_model.layers.1.ple.key_proj.weight",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_127.weight"] {
            assert_eq!(stages.each_ref().map(|s| s.includes(name)), [true, false]);
        }
        for name in ["lm_head.weight", "model.language_model.hyper_connection_mixer.hc_norm.weight"] {
            assert_eq!(stages.each_ref().map(|s| s.includes(name)), [false, true]);
        }
    }

    /// 실팩이 있으면 GPU 없이 슬랩·공유 부호·투영 바인딩까지 전수 검증한다.
    #[test]
    fn pp_pack_cpu_slab_bindings() -> Result<(), String> {
        use crate::fitq2_weights::{plan_gpu_slabs, Fitq2ArenaIndex};
        let Some(dir) = std::env::var_os("DS_QWEN4_PP_TEST_PACK") else { return Ok(()) };
        let pack = Fitq2Pack::open(Path::new(&dir)).map_err(|e| e.to_string())?;
        let mf = pack.manifest();
        let stages = Qwen4Stage::partition(&crate::pp::PpPlan { devices: [0, 1], split: 28, n_layers: 40 })?;
        let all = Qwen4Stage::all();
        let full = all.resident_filter(mf);
        let mut covered = HashSet::new();
        for stage in stages {
            let filter = stage.resident_filter(mf);
            let plans = plan_gpu_slabs(&pack, &filter)?;
            let bases: Vec<_> = (1..=plans.len() as u64).map(|i| i << 40).collect();
            let index = Fitq2ArenaIndex::build(&pack, &plans, &bases)?;
            let mut projections = 0;
            for (name, t) in &mf.tensors {
                if !filter(name, t) { continue; }
                assert!(full(name, t));
                assert!(covered.insert(name) || t.role == "signs", "중복 적재: {name}");
                if matches!(t.storage, Fitq2Storage::Packed { .. } | Fitq2Storage::Plain8 { .. }) {
                    index.proj_binding(name)?;
                    projections += 1;
                }
            }
            eprintln!("Qwen4 PP {:?} 투영 {projections}개, 슬랩 {} B", stage.layers, index.total_vram_bytes());
        }
        assert_eq!(covered.len(), mf.tensors.iter().filter(|(n, t)| full(n, t)).count());
        Ok(())
    }

    #[test]
    fn merge_spans_joins_small_gaps_only() {
        let r = vec![(100, 200), (0, 50), (200, 300), (50, 90), (10_000, 10_100), (300, 301)];
        // 0-50,50-90 → 합쳐지고, 90→100 간격 10(≤4096)도 합쳐져 0..301; 10_000은 간격 9699 > 4096 → 분리
        assert_eq!(merge_spans(r, 4096), vec![(0, 301), (10_000, 10_100)]);
        assert_eq!(merge_spans(vec![(0, 10), (20, 30)], 5), vec![(0, 10), (20, 30)]);
        assert_eq!(merge_spans(vec![(5, 5)], 4096), Vec::<(u64, u64)>::new());
    }

    #[test]
    fn span_map_translates_and_rejects() {
        let m = SpanMap { spans: vec![(100, 200, 1_000), (500, 600, 9_000)] };
        assert_eq!(m.addr(100, 10).unwrap(), 1_000);
        assert_eq!(m.addr(150, 50).unwrap(), 1_050);
        assert_eq!(m.addr(500, 1).unwrap(), 9_000);
        assert!(m.addr(150, 51).is_err());
        assert!(m.addr(50, 1).is_err());
        assert!(m.addr(300, 1).is_err());
    }

    #[test]
    fn tier_ids_follow_all_order() {
        for (i, t) in FitqTier::ALL.iter().enumerate() {
            assert_eq!(tier_id(*t), i as u32);
        }
    }

    #[test]
    fn expert_table_layout_is_soa() {
        let mut set = ExpertSet {
            n: 1024,
            k: 2048,
            rot_in: 2048,
            rot_out: 128,
            codes: Vec::new(),
            tiers: vec![FitqTier::T4; QWEN4_NUM_EXPERTS],
            streams: (0..QWEN4_NUM_EXPERTS as u64).map(|e| 0x1000 + e).collect(),
            s_row: (0..QWEN4_NUM_EXPERTS as u64).map(|e| 0x2000 + e).collect(),
            out_signs: (0..QWEN4_NUM_EXPERTS as u64).map(|e| 0x3000 + e).collect(),
            sign_in: vec![0x4000; QWEN4_NUM_EXPERTS],
            unit: vec![0.5; QWEN4_NUM_EXPERTS],
            sign_in_shared: true,
            table: 0,
        };
        set.tiers[7] = FitqTier::T6;
        let b = set.pack_table();
        assert_eq!(b.len(), TBL_SET_BYTES);
        let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        assert_eq!(u64_at(TBL_STREAMS + 8 * 3), 0x1003);
        assert_eq!(u64_at(TBL_SROW + 8 * 255), 0x20FF + 0);
        assert_eq!(u64_at(TBL_OUT_SIGNS + 8 * 1), 0x3001);
        assert_eq!(u64_at(TBL_SIGN_IN + 8 * 200), 0x4000);
        assert_eq!(u32::from_le_bytes(b[TBL_TIER + 28..TBL_TIER + 32].try_into().unwrap()), 6);
        assert_eq!(f32::from_le_bytes(b[TBL_UNIT + 4..TBL_UNIT + 8].try_into().unwrap()), 0.5);
        assert_eq!(set.linear(7).kind, LinearKind::Packed(FitqTier::T6));
        // v2는 모든 코드(plain8 포함)를 변환 없이 같은 오프셋에 기록한다.
        set.tiers.clear();
        set.codes = (0..256).map(|i| i % 16).collect();
        let b = set.pack_table();
        for e in 0..256 {
            let off = TBL_TIER + e * 4;
            let code = u32::from_le_bytes(b[off..off + 4].try_into().unwrap());
            assert_eq!(code, (e % 16) as u32);
            assert_eq!(set.linear(e).fitq2_code, Some(code));
        }
    }

    #[test]
    fn residency_rules() {
        let vis = serde_json::json!({"kind": "exact", "role": "vision"});
        let plain = serde_json::json!({"kind": "exact", "role": "attn"});
        assert!(!is_vram_resident("model.visual.blocks.0.attn.qkv.weight", &plain));
        assert!(!is_vram_resident("x", &vis));
        assert!(!is_vram_resident(EMBED_NAME, &plain));
        assert!(!is_vram_resident("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_5.weight", &plain));
        assert!(is_vram_resident("lm_head.weight", &plain));
    }
}
