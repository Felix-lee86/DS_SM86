//! Muse-Glimmer 비전(ViT 50층 + 3층 프로젝터) 제로-VRAM 스트리밍 인코더.
//!
//! - 가중치는 호스트 힙 메모리에만 상주한다(`VisionWeights`, 상주 VRAM 0 B, CUDA 불필요).
//! - 실행기(`VisionExecutor`)는 Pinned 스테이징 2슬롯(호스트)을 거쳐 레이어 단위로
//!   H2D 스트리밍하며, 호출자가 넘긴 **기존 프리필 스크래치** 안에서만 활성화와
//!   레이어 가중치 Ping-Pong 슬롯 2개를 사용한다(별도 H2D 스트림으로 오버랩).
//! - residual `x`는 FP32, GEMM은 cuBLAS BF16(FP32 누산), 요소 연산은 `vision_sm86.cu`.
//!
//! 수치 스펙은 `/tmp/vision_golden/README.md`(Stage 1 골든)를 따른다.

use std::ffi::c_void;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::cublas_bf16::{CublasBf16, CublasBf16Error};
use crate::driver::{CudaDriver, CudaError, CudaEvent, CudaFunc, CudaModule, CudaStream, PinnedBuf};
use crate::ops_ref::{bf16_to_f32, f32_to_bf16_rne};
use ds_core::fitq2_pack::{decode_fq_tile, dequant_fq_value, Fitq2Pack, Fitq2Storage, FqCode};

// ------------------------------------------------------------------ 상수
pub const VISION_HIDDEN: usize = 1536;
pub const VISION_INTER: usize = 8960;
pub const VISION_LAYERS: usize = 50;
pub const VISION_HEADS: usize = 16;
pub const VISION_HEAD_DIM: usize = 96;
pub const VISION_PATCH: usize = 14;
/// `C=3 × 14 × 14`(temporal 2개 합산 후).
pub const VISION_PATCH_K: usize = 588;
/// cuBLAS 16B 정렬을 위해 0 패딩한 K.
pub const VISION_PATCH_K_PAD: usize = 592;
pub const VISION_POS_SIDE: usize = 32;
pub const VISION_WINDOW: usize = 32;
pub const VISION_SHUFFLED: usize = 6144;
pub const VISION_ADAPTER: usize = 4096;
pub const VISION_OUT_DIM: usize = 6656;
pub const VISION_LN_EPS: f32 = 1e-5;
pub const VISION_MERGE_UNIT: usize = 28;
/// 스크래치 최소 요구(프리필 스크래치 규격).
pub const VISION_MIN_SCRATCH_BYTES: u64 = 312 << 20;

/// 입력 정규화(평균/표준편차). 골든 레퍼런스는 ImageNet 값을 쓴다.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisionNorm {
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl VisionNorm {
    /// Stage 1 골든(`ref_vision.py`)이 사용한 ImageNet 정규화.
    pub const IMAGENET: Self = Self {
        mean: [0.485, 0.456, 0.406],
        std: [0.229, 0.224, 0.225],
    };
    /// `(p/255 - 0.5)/0.5`.
    pub const HALF: Self = Self {
        mean: [0.5; 3],
        std: [0.5; 3],
    };
}

// ------------------------------------------------------------------ 오류
#[derive(Debug)]
pub enum VisionError {
    Cuda(CudaError),
    Cublas(CublasBf16Error),
    Io(std::io::Error),
    Format(String),
    Scratch(String),
}

impl std::fmt::Display for VisionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cuda(e) => write!(f, "비전 CUDA 오류: {e}"),
            Self::Cublas(e) => write!(f, "비전 cuBLAS 오류: {e}"),
            Self::Io(e) => write!(f, "비전 I/O 오류: {e}"),
            Self::Format(m) => write!(f, "비전 포맷 오류: {m}"),
            Self::Scratch(m) => write!(f, "비전 스크래치 오류: {m}"),
        }
    }
}

impl std::error::Error for VisionError {}

impl From<CudaError> for VisionError {
    fn from(e: CudaError) -> Self {
        Self::Cuda(e)
    }
}
impl From<CublasBf16Error> for VisionError {
    fn from(e: CublasBf16Error) -> Self {
        Self::Cublas(e)
    }
}
impl From<std::io::Error> for VisionError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

pub type VisionResult<T> = Result<T, VisionError>;

// -------------------------------------------------------------- SafeTensors
#[derive(Debug, Clone)]
pub struct StTensor {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: u64,
    pub end: u64,
}

/// 최소 SafeTensors 리더(헤더 파싱 + 텐서 바이트 순차/임의 읽기).
pub struct SafeTensorsFile {
    file: File,
    data_base: u64,
    tensors: std::collections::BTreeMap<String, StTensor>,
}

impl SafeTensorsFile {
    pub fn open(path: &Path) -> VisionResult<Self> {
        let mut file = File::open(path)?;
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)?;
        let header_len = u64::from_le_bytes(len_buf);
        if header_len == 0 || header_len > (256 << 20) {
            return Err(VisionError::Format(format!("비정상 헤더 길이 {header_len}")));
        }
        let mut header = vec![0u8; header_len as usize];
        file.read_exact(&mut header)?;
        let tensors = parse_safetensors_header(&header)?;
        Ok(Self {
            file,
            data_base: 8 + header_len,
            tensors,
        })
    }

    pub fn tensor(&self, name: &str) -> VisionResult<&StTensor> {
        self.tensors
            .get(name)
            .ok_or_else(|| VisionError::Format(format!("텐서 없음: {name}")))
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// 텐서 바이트를 `dst`에 정확히 읽는다(dtype BF16, shape 검증).
    pub fn read_bf16_into(
        &mut self,
        name: &str,
        shape: &[usize],
        dst: &mut [u8],
    ) -> VisionResult<()> {
        let t = self.tensor(name)?.clone();
        if t.dtype != "BF16" || t.shape != shape {
            return Err(VisionError::Format(format!(
                "{name}: dtype/shape 불일치 {} {:?} (기대 BF16 {:?})",
                t.dtype, t.shape, shape
            )));
        }
        let nbytes = (t.end - t.start) as usize;
        if nbytes != dst.len() {
            return Err(VisionError::Format(format!(
                "{name}: 바이트 {nbytes} != 대상 {}",
                dst.len()
            )));
        }
        self.file.seek(SeekFrom::Start(self.data_base + t.start))?;
        self.file.read_exact(dst)?;
        Ok(())
    }
}

/// SafeTensors JSON 헤더 → 텐서 맵(`__metadata__` 제외).
pub fn parse_safetensors_header(
    header: &[u8],
) -> VisionResult<std::collections::BTreeMap<String, StTensor>> {
    let v: serde_json::Value =
        serde_json::from_slice(header).map_err(|e| VisionError::Format(format!("JSON: {e}")))?;
    let obj = v
        .as_object()
        .ok_or_else(|| VisionError::Format("헤더가 객체가 아님".into()))?;
    let mut out = std::collections::BTreeMap::new();
    for (name, val) in obj {
        if name == "__metadata__" {
            continue;
        }
        let bad = || VisionError::Format(format!("텐서 항목 오류: {name}"));
        let dtype = val["dtype"].as_str().ok_or_else(bad)?.to_string();
        let shape = val["shape"]
            .as_array()
            .ok_or_else(bad)?
            .iter()
            .map(|x| x.as_u64().map(|u| u as usize))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(bad)?;
        let offs = val["data_offsets"].as_array().ok_or_else(bad)?;
        if offs.len() != 2 {
            return Err(bad());
        }
        let start = offs[0].as_u64().ok_or_else(bad)?;
        let end = offs[1].as_u64().ok_or_else(bad)?;
        out.insert(
            name.clone(),
            StTensor {
                dtype,
                shape,
                start,
                end,
            },
        );
    }
    Ok(out)
}

// ------------------------------------------------------------ 가중치 레이아웃
const fn align256(x: usize) -> usize {
    (x + 255) & !255
}

/// 레이어 1개 패키지 내부 오프셋(바이트, 256 정렬). q|k|v 가중치/바이어스는 연결 저장.
#[derive(Debug, Clone, Copy)]
pub struct LayerPack {
    pub qkv_w: usize,
    pub qkv_b: usize,
    pub proj_w: usize,
    pub proj_b: usize,
    pub fc1_w: usize,
    pub fc1_b: usize,
    pub fc2_w: usize,
    pub fc2_b: usize,
    pub n1_w: usize,
    pub n1_b: usize,
    pub n2_w: usize,
    pub n2_b: usize,
    pub total: usize,
}

pub const fn layer_pack() -> LayerPack {
    let h = VISION_HIDDEN;
    let mut off = 0usize;
    let qkv_w = off;
    off = align256(off + 3 * h * h * 2);
    let qkv_b = off;
    off = align256(off + 3 * h * 2);
    let proj_w = off;
    off = align256(off + h * h * 2);
    let proj_b = off;
    off = align256(off + h * 2);
    let fc1_w = off;
    off = align256(off + VISION_INTER * h * 2);
    let fc1_b = off;
    off = align256(off + VISION_INTER * 2);
    let fc2_w = off;
    off = align256(off + h * VISION_INTER * 2);
    let fc2_b = off;
    off = align256(off + h * 2);
    let n1_w = off;
    off = align256(off + h * 2);
    let n1_b = off;
    off = align256(off + h * 2);
    let n2_w = off;
    off = align256(off + h * 2);
    let n2_b = off;
    off = align256(off + h * 2);
    LayerPack {
        qkv_w,
        qkv_b,
        proj_w,
        proj_b,
        fc1_w,
        fc1_b,
        fc2_w,
        fc2_b,
        n1_w,
        n1_b,
        n2_w,
        n2_b,
        total: off,
    }
}

/// 슬롯 1개 크기(4 KiB 정렬).
pub const fn slot_bytes() -> usize {
    (layer_pack().total + 4095) & !4095
}

/// misc 패키지: patch_w hi[1536,592] | patch_w lo | ln_pre w,b | ln_post w,b.
const MISC_PATCH_W: usize = 0;
const MISC_PATCH_WLO: usize = align256(VISION_HIDDEN * VISION_PATCH_K_PAD * 2);
const MISC_LNPRE_W: usize = align256(MISC_PATCH_WLO + VISION_HIDDEN * VISION_PATCH_K_PAD * 2);
const MISC_LNPRE_B: usize = align256(MISC_LNPRE_W + VISION_HIDDEN * 2);
const MISC_LNPOST_W: usize = align256(MISC_LNPRE_B + VISION_HIDDEN * 2);
const MISC_LNPOST_B: usize = align256(MISC_LNPOST_W + VISION_HIDDEN * 2);
const MISC_BYTES: usize = align256(MISC_LNPOST_B + VISION_HIDDEN * 2);

const PROJ_BYTES: [usize; 3] = [
    VISION_ADAPTER * VISION_SHUFFLED * 2,
    VISION_ADAPTER * VISION_ADAPTER * 2,
    VISION_OUT_DIM * VISION_ADAPTER * 2,
];

/// `scratch_weights`에 필요한 최소 바이트(슬롯 2 + misc).
pub const fn vision_weight_scratch_bytes() -> usize {
    2 * slot_bytes() + MISC_BYTES
}

/// 슬롯 `slots`개(1=저-VRAM 단일 슬롯 스트리밍, 2=Ping-Pong) + misc에 필요한 바이트.
pub const fn vision_weight_scratch_bytes_for(slots: usize) -> usize {
    slots * slot_bytes() + MISC_BYTES
}

/// 24GB 고속 경로(2슬롯) 판정 하한: 활성화·가중치 스크래치가 각각 300 MiB 이상.
pub const VISION_PINGPONG_MIN_BYTES: u64 = 300 << 20;
/// 저-VRAM 모드 MLP 행 청크(활성화 상한 축소).
const LOW_MLP_CHUNK: usize = 128;

/// 비전 스크래치 분할 계획(추가 VRAM 0 B).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionScratchPlan {
    /// 가중치 슬롯 수(2=Ping-Pong 24GB 경로, 1=저-VRAM 단일 슬롯).
    pub slots: usize,
    pub act: u64,
    pub act_bytes: u64,
    pub wts: u64,
    pub w_bytes: u64,
}

impl VisionScratchPlan {
    /// 저-VRAM 모드 여부.
    pub fn low_vram(&self) -> bool {
        self.slots == 1
    }
}

/// 프리필 스크래치 포인터에서 비전 분할을 계산한다.
///
/// - 24GB: `out_i32`/`out2_i32` 각각 300 MiB 이상이면 기존 배치(활성화=out_i32, 가중치=out2) 그대로.
/// - 저-VRAM: `arena_start..workspace`(프리필 시작 직전 100% 유휴)를 `[가중치 1슬롯+misc | 활성화]`로 분할.
pub fn plan_vision_scratch(
    arena_start: u64,
    out_i32: u64,
    out2_i32: u64,
    workspace: u64,
) -> VisionScratchPlan {
    let act_bytes = out2_i32.saturating_sub(out_i32);
    let w_bytes = workspace.saturating_sub(out2_i32);
    if act_bytes >= VISION_PINGPONG_MIN_BYTES && w_bytes >= VISION_PINGPONG_MIN_BYTES {
        return VisionScratchPlan { slots: 2, act: out_i32, act_bytes, wts: out2_i32, w_bytes };
    }
    let start = (arena_start + 255) & !255;
    let w_len = ((vision_weight_scratch_bytes_for(1) + 255) & !255) as u64;
    let act = start + w_len;
    VisionScratchPlan {
        slots: 1,
        act,
        act_bytes: workspace.saturating_sub(act),
        wts: start,
        w_bytes: w_len.min(workspace.saturating_sub(start)),
    }
}

/// 활성화 바이트 `act_bytes`에 들어가는 최대 출력 토큰 수(패치/4).
pub fn vision_max_out_tokens_for(act_bytes: u64, low: bool) -> usize {
    let (mut lo, mut hi) = (0usize, 4096usize);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if act_scratch_bytes(4 * mid, low) <= act_bytes {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// 호스트 힙 가중치(상주 VRAM 0 B).
pub struct VisionWeights {
    data: Vec<u8>,
    pos_table: Vec<f32>,
    layers_off: usize,
    proj_off: [usize; 3],
}

/// SafeTensors(BF16 exact) 또는 FITQ 2.0(`fitq_manifest.json`, `exact`+`fq6 packed`+`plain8`) 통합 비전 소스.
enum VisionSource {
    SafeTensors(SafeTensorsFile),
    Fitq2(Fitq2Pack),
}

/// 정규화된 블록 FWHT(`block`은 2의 거듭제곱, in-place).
fn fwht_blocks_norm(row: &mut [f32], block: usize) {
    if block <= 1 {
        return;
    }
    let norm = 1.0f32 / (block as f32).sqrt();
    for chunk in row.chunks_exact_mut(block) {
        let mut step = 1usize;
        while step < block {
            let stride = step * 2;
            let mut i = 0usize;
            while i < block {
                for j in 0..step {
                    let a = chunk[i + j];
                    let b = chunk[i + j + step];
                    chunk[i + j] = a + b;
                    chunk[i + j + step] = a - b;
                }
                i += stride;
            }
            step = stride;
        }
        for v in chunk.iter_mut() {
            *v *= norm;
        }
    }
}

/// `signs` 비트팩(LSB-first `u32` 워드)의 `1` 비트 위치 부호를 반전한다.
fn apply_sign_bits(row: &mut [f32], sign_bytes: &[u8]) {
    for (i, v) in row.iter_mut().enumerate() {
        let w = i >> 3;
        if w < sign_bytes.len() && ((sign_bytes[w] >> (i & 7)) & 1) != 0 {
            *v = -*v;
        }
    }
}

/// FITQ 2.0 `packed` 행렬(`rot_out == 1`)을 역양자화 + 입력 역회전(`H_in D_in`)해 BF16으로 기록한다.
/// 수학: `y = W_q (H_in D_in x) = (W_q H_in D_in) x` (`H_in` 대칭이므로 행마다 `fwht` 후 `D_in` 적용).
#[allow(clippy::too_many_arguments)]
fn dequant_fitq2_packed_to_bf16(
    code: FqCode,
    streams_bytes: &[u8],
    s_row_bytes: &[u8],
    sign_in_bytes: Option<&[u8]>,
    n_rows: usize,
    k_cols: usize,
    unit: f32,
    rot_in: usize,
    dst: &mut [u8],
) -> VisionResult<()> {
    if n_rows % 16 != 0 || k_cols % 16 != 0 {
        return Err(VisionError::Format(format!(
            "FITQ2 packed 비전 shape [{n_rows}, {k_cols}]가 16의 배수가 아님"
        )));
    }
    if rot_in > 1 && (!rot_in.is_power_of_two() || k_cols % rot_in != 0) {
        return Err(VisionError::Format(format!(
            "FITQ2 packed 비전 rot_in={rot_in}이 K={k_cols}와 호환되지 않음"
        )));
    }
    let tile_rows = n_rows / 16;
    let tile_cols = k_cols / 16;
    let w_tile = code.words_per_tile();
    let expected_sbytes = tile_rows * tile_cols * w_tile * 4;
    if streams_bytes.len() != expected_sbytes || s_row_bytes.len() != n_rows * 4 {
        return Err(VisionError::Format(format!(
            "FITQ2 packed 비전 파트 크기 불일치(streams={}, s_row={})",
            streams_bytes.len(),
            s_row_bytes.len()
        )));
    }
    if dst.len() != n_rows * k_cols * 2 {
        return Err(VisionError::Format("FITQ2 packed 비전 출력 버퍼 길이 불일치".into()));
    }

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 16)
        .min(tile_rows);
    let tile_rows_per_chunk = tile_rows.div_ceil(n_threads);
    let row_bytes = k_cols * 2;
    let chunk_bytes = tile_rows_per_chunk * 16 * row_bytes;

    std::thread::scope(|scope| -> VisionResult<()> {
        let mut handles = Vec::with_capacity(n_threads);
        for (ci, dst_chunk) in dst.chunks_mut(chunk_bytes).enumerate() {
            let ni0 = ci * tile_rows_per_chunk;
            let ni1 = (ni0 + tile_rows_per_chunk).min(tile_rows);
            handles.push(scope.spawn(move || -> VisionResult<()> {
                let mut tw = vec![0u32; w_tile];
                let mut rows16 = vec![0.0f32; 16 * k_cols];
                for ni in ni0..ni1 {
                    for ki in 0..tile_cols {
                        let tile_idx = ki * tile_rows + ni;
                        let off = tile_idx * w_tile * 4;
                        for (j, ch) in streams_bytes[off..off + w_tile * 4].chunks_exact(4).enumerate() {
                            tw[j] = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                        }
                        let qtile = decode_fq_tile(code, &tw)
                            .map_err(|e| VisionError::Format(format!("FITQ2 비전 타일 디코드 실패: {e}")))?;
                        for r in 0..16 {
                            let gr = ni * 16 + r;
                            let sr = f32::from_le_bytes(
                                s_row_bytes[gr * 4..gr * 4 + 4].try_into().unwrap(),
                            );
                            let dst_row = &mut rows16[r * k_cols + ki * 16..r * k_cols + ki * 16 + 16];
                            for c in 0..16 {
                                dst_row[c] = dequant_fq_value(code, qtile[r * 16 + c], unit, sr);
                            }
                        }
                    }
                    let local_ni = ni - ni0;
                    for r in 0..16 {
                        let row = &mut rows16[r * k_cols..(r + 1) * k_cols];
                        if rot_in > 1 {
                            fwht_blocks_norm(row, rot_in);
                        }
                        if let Some(sb) = sign_in_bytes {
                            apply_sign_bits(row, sb);
                        }
                        let out_off = (local_ni * 16 + r) * row_bytes;
                        let out_row = &mut dst_chunk[out_off..out_off + row_bytes];
                        for (c, &val) in row.iter().enumerate() {
                            let bf = f32_to_bf16_rne(val).to_le_bytes();
                            out_row[2 * c] = bf[0];
                            out_row[2 * c + 1] = bf[1];
                        }
                    }
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join()
                .map_err(|_| VisionError::Format("FITQ2 비전 디코드 워커 패닉".into()))??;
        }
        Ok(())
    })
}

impl VisionSource {
    fn open(path: &Path) -> VisionResult<Self> {
        let fitq2_dir = if path.is_file()
            && path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case("fitq_manifest.json"))
        {
            path.parent().map(Path::to_path_buf)
        } else if path.is_dir() && path.join("fitq_manifest.json").is_file() {
            Some(path.to_path_buf())
        } else {
            None
        };
        if let Some(dir) = fitq2_dir {
            let pack = Fitq2Pack::open(&dir)
                .map_err(|e| VisionError::Format(format!("FITQ2 비전 팩 열기 실패: {e}")))?;
            return Ok(Self::Fitq2(pack));
        }
        Ok(Self::SafeTensors(SafeTensorsFile::open(path)?))
    }

    fn read_bf16_into(&mut self, name: &str, expected_shape: &[usize], dst: &mut [u8]) -> VisionResult<()> {
        match self {
            Self::SafeTensors(st) => st.read_bf16_into(name, expected_shape, dst),
            Self::Fitq2(pack) => {
                let meta = pack
                    .tensor(name)
                    .ok_or_else(|| VisionError::Format(format!("FITQ2 비전 텐서 누락: {name}")))?;
                let got_shape: Vec<usize> = meta.shape.iter().map(|&d| d as usize).collect();
                if got_shape.as_slice() != expected_shape {
                    return Err(VisionError::Format(format!(
                        "FITQ2 비전 {name}: shape {got_shape:?} != 기대 {expected_shape:?}"
                    )));
                }
                match &meta.storage {
                    Fitq2Storage::Exact { dtype } if dtype == "BF16" => {
                        let src = pack
                            .part_bytes(name, "data")
                            .map_err(|e| VisionError::Format(format!("{name}.data 조회 실패: {e}")))?;
                        if src.len() != dst.len() {
                            return Err(VisionError::Format(format!(
                                "{name}.data 바이트 {} != 기대 {}",
                                src.len(),
                                dst.len()
                            )));
                        }
                        dst.copy_from_slice(src);
                        Ok(())
                    }
                    Fitq2Storage::Exact { dtype } if dtype == "F32" => {
                        let src = pack
                            .part_bytes(name, "data")
                            .map_err(|e| VisionError::Format(format!("{name}.data 조회 실패: {e}")))?;
                        if src.len() != dst.len() * 2 {
                            return Err(VisionError::Format(format!("{name}.data F32 크기 불일치")));
                        }
                        for (d, ch) in dst.chunks_exact_mut(2).zip(src.chunks_exact(4)) {
                            let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                            d.copy_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
                        }
                        Ok(())
                    }
                    Fitq2Storage::Packed {
                        code,
                        rot_in,
                        rot_out,
                        sign_in,
                        unit,
                        ..
                    } => {
                        if *rot_out != 1 || expected_shape.len() != 2 {
                            return Err(VisionError::Format(format!(
                                "FITQ2 비전 {name}: 2D rot_out=1만 지원(shape={expected_shape:?}, rot_out={rot_out})"
                            )));
                        }
                        let streams = pack
                            .part_bytes(name, "streams")
                            .map_err(|e| VisionError::Format(format!("{name}.streams 조회 실패: {e}")))?;
                        let s_row = pack
                            .part_bytes(name, "s_row")
                            .map_err(|e| VisionError::Format(format!("{name}.s_row 조회 실패: {e}")))?;
                        let sign_bytes = match sign_in.as_deref() {
                            Some(sname) => Some(
                                pack.part_bytes(sname, "bits")
                                    .map_err(|e| VisionError::Format(format!("{sname}.bits 조회 실패: {e}")))?,
                            ),
                            None => None,
                        };
                        dequant_fitq2_packed_to_bf16(
                            *code,
                            streams,
                            s_row,
                            sign_bytes,
                            expected_shape[0],
                            expected_shape[1],
                            *unit,
                            *rot_in as usize,
                            dst,
                        )
                    }
                    other => Err(VisionError::Format(format!(
                        "FITQ2 비전 {name}: 미지원 스토리지 {other:?}"
                    ))),
                }
            }
        }
    }
}

impl VisionWeights {
    /// `vision.safetensors` 또는 FITQ 2.0 `fitq_manifest.json`을 읽어 레이어 단위 연속 패키지로 호스트 힙 버퍼에 적재한다.
    pub fn load(path: &Path) -> VisionResult<Self> {
        let mut st = VisionSource::open(path)?;
        let layers_off = MISC_BYTES;
        let proj_base = layers_off + VISION_LAYERS * slot_bytes();
        let mut proj_off = [0usize; 3];
        let mut cur = proj_base;
        for (i, b) in PROJ_BYTES.iter().enumerate() {
            proj_off[i] = cur;
            cur = align256(cur + b);
        }
        let mut data = vec![0u8; cur];
        let buf = &mut data[..];
        let p = "model.vision_tower.";
        let h = VISION_HIDDEN;

        // patch_embedding [1536,1176] → temporal 합산 [1536,588] → K 패딩 592.
        let mut raw = vec![0u8; h * 1176 * 2];
        st.read_bf16_into(
            &format!("{p}patch_embedder.patch_embedding.weight"),
            &[h, 1176],
            &mut raw,
        )?;
        let raw16: Vec<u16> = raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        for r in 0..h {
            for j in 0..VISION_PATCH_K {
                let a = bf16_to_f32(raw16[r * 1176 + j]);
                let b = bf16_to_f32(raw16[r * 1176 + VISION_PATCH_K + j]);
                let sum = a + b;
                let hi = f32_to_bf16_rne(sum);
                let lo = f32_to_bf16_rne(sum - bf16_to_f32(hi));
                let o = (r * VISION_PATCH_K_PAD + j) * 2;
                buf[MISC_PATCH_W + o..MISC_PATCH_W + o + 2].copy_from_slice(&hi.to_le_bytes());
                buf[MISC_PATCH_WLO + o..MISC_PATCH_WLO + o + 2].copy_from_slice(&lo.to_le_bytes());
            }
        }
        for (name, off) in [
            ("ln_pre.weight", MISC_LNPRE_W),
            ("ln_pre.bias", MISC_LNPRE_B),
            ("ln_post.weight", MISC_LNPOST_W),
            ("ln_post.bias", MISC_LNPOST_B),
        ] {
            st.read_bf16_into(&format!("{p}{name}"), &[h], &mut buf[off..off + h * 2])?;
        }

        // 위치 임베딩 테이블(보간용 FP32 호스트 복사본).
        let mut pos_raw = vec![0u8; VISION_POS_SIDE * VISION_POS_SIDE * h * 2];
        st.read_bf16_into(
            &format!("{p}patch_embedder.position_embedding_table.weight"),
            &[VISION_POS_SIDE * VISION_POS_SIDE, h],
            &mut pos_raw,
        )?;
        let pos_table = pos_raw
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();

        // 레이어 50개.
        let lp = layer_pack();
        for il in 0..VISION_LAYERS {
            let base = layers_off + il * slot_bytes();
            let lay = format!("{p}layers.{il}.");
            let dst = &mut buf[base..base + slot_bytes()];
            let w2 = h * h * 2;
            for (k, nm) in ["q_proj", "k_proj", "v_proj"].iter().enumerate() {
                st.read_bf16_into(
                    &format!("{lay}attn.{nm}.weight"),
                    &[h, h],
                    &mut dst[lp.qkv_w + k * w2..lp.qkv_w + (k + 1) * w2],
                )?;
                st.read_bf16_into(
                    &format!("{lay}attn.{nm}.bias"),
                    &[h],
                    &mut dst[lp.qkv_b + k * h * 2..lp.qkv_b + (k + 1) * h * 2],
                )?;
            }
            let items: [(&str, &[usize], usize, usize); 10] = [
                ("attn.proj.weight", &[h, h], lp.proj_w, h * h * 2),
                ("attn.proj.bias", &[h], lp.proj_b, h * 2),
                ("mlp.fc1.weight", &[VISION_INTER, h], lp.fc1_w, VISION_INTER * h * 2),
                ("mlp.fc1.bias", &[VISION_INTER], lp.fc1_b, VISION_INTER * 2),
                ("mlp.fc2.weight", &[h, VISION_INTER], lp.fc2_w, h * VISION_INTER * 2),
                ("mlp.fc2.bias", &[h], lp.fc2_b, h * 2),
                ("norm1.weight", &[h], lp.n1_w, h * 2),
                ("norm1.bias", &[h], lp.n1_b, h * 2),
                ("norm2.weight", &[h], lp.n2_w, h * 2),
                ("norm2.bias", &[h], lp.n2_b, h * 2),
            ];
            for (nm, shape, off, len) in items {
                st.read_bf16_into(&format!("{lay}{nm}"), shape, &mut dst[off..off + len])?;
            }
        }

        // 프로젝터(어댑터 fc1/fc2 + vision_projection).
        let proj_names = [
            ("model.vision_adapter.fc1.weight", [VISION_ADAPTER, VISION_SHUFFLED]),
            ("model.vision_adapter.fc2.weight", [VISION_ADAPTER, VISION_ADAPTER]),
            ("model.vision_projection.weight", [VISION_OUT_DIM, VISION_ADAPTER]),
        ];
        for (i, (nm, shape)) in proj_names.iter().enumerate() {
            st.read_bf16_into(nm, shape, &mut buf[proj_off[i]..proj_off[i] + PROJ_BYTES[i]])?;
        }
        Ok(Self {
            data,
            pos_table,
            layers_off,
            proj_off,
        })
    }

    pub fn host_bytes(&self) -> usize {
        self.data.len()
    }

    pub fn pos_table(&self) -> &[f32] {
        &self.pos_table
    }

    fn misc(&self) -> &[u8] {
        &self.data[..MISC_BYTES]
    }

    fn layer(&self, il: usize) -> &[u8] {
        let o = self.layers_off + il * slot_bytes();
        &self.data[o..o + layer_pack().total]
    }

    fn proj(&self, i: usize) -> &[u8] {
        let o = self.proj_off[i];
        &self.data[o..o + PROJ_BYTES[i]]
    }
}

// ---------------------------------------------------------------- 전처리
/// HF `smart_resize` 이식. 반환은 (target_w, target_h) 픽셀(`patch28`의 배수).
pub fn muse_glimmer_grid_size(
    width: usize,
    height: usize,
    patch28: usize,
    max_tokens: usize,
) -> (usize, usize) {
    let (h, w) = (height as f64, width as f64);
    let ps = patch28 as f64;
    let mut iph = h / ps;
    let mut ipw = w / ps;
    let ratio = if iph > 0.0 { ipw / iph } else { 1.0 };
    let maxt = max_tokens as f64;
    if iph * ipw > maxt {
        iph = (maxt / ratio).sqrt();
        ipw = iph * ratio;
    }
    let mut cands: Vec<(usize, usize)> = Vec::new();
    for a in [iph.floor() as usize, iph.ceil() as usize] {
        for b in [ipw.floor() as usize, ipw.ceil() as usize] {
            if a >= 1 && b >= 1 && a * b <= max_tokens && !cands.contains(&(a, b)) {
                cands.push((a, b));
            }
        }
    }
    if cands.is_empty() {
        cands.push((
            (iph.round_ties_even() as usize).max(1),
            (ipw.round_ties_even() as usize).max(1),
        ));
    }
    let target = h / w;
    let mut best = cands[0];
    let mut best_d = f64::MAX;
    for &(a, b) in &cands {
        let d = (a as f64 / b as f64 - target).abs();
        if d < best_d {
            best_d = d;
            best = (a, b);
        }
    }
    (best.1 * patch28, best.0 * patch28)
}

/// 전처리 결과(CPU). 모든 인덱스는 i32.
pub struct VisionInput {
    pub grid_h: usize,
    pub grid_w: usize,
    /// 패치 수 `grid_h*grid_w`.
    pub n: usize,
    /// 출력 토큰 수 `n/4`.
    pub n_out: usize,
    /// BF16 hi/lo `[2n, 592]`(행 [0,n)=hi, [n,2n)=lo; raster 패치 순서, 원소 순서 C,ph,pw, K 패딩 0).
    pub patches: Vec<u16>,
    /// FP32 `[n,1536]` raster 위치 임베딩(HF zeros 보간).
    pub pos_emb: Vec<f32>,
    pub sp_perm: Vec<i32>,
    pub inv_perm: Vec<i32>,
    pub ds_perm: Vec<i32>,
    /// sp 정렬 기준 1-indexed 좌표.
    pub pos_w: Vec<i32>,
    pub pos_h: Vec<i32>,
    pub sp_slens: Vec<usize>,
    /// sp 정렬 행별 window `[start,end)`.
    pub row_range_win: Vec<[i32; 2]>,
}

/// HF `get_vision_window_index`(window=32 패치) → (sp_perm, 윈도우별 길이).
pub fn window_perm(grid_h: usize, grid_w: usize) -> (Vec<i32>, Vec<usize>) {
    let mut perm = Vec::with_capacity(grid_h * grid_w);
    let mut slens = Vec::new();
    for wy in 0..grid_h.div_ceil(VISION_WINDOW) {
        for wx in 0..grid_w.div_ceil(VISION_WINDOW) {
            let y1 = ((wy + 1) * VISION_WINDOW).min(grid_h);
            let x1 = ((wx + 1) * VISION_WINDOW).min(grid_w);
            let before = perm.len();
            for y in wy * VISION_WINDOW..y1 {
                for x in wx * VISION_WINDOW..x1 {
                    perm.push((y * grid_w + x) as i32);
                }
            }
            slens.push(perm.len() - before);
        }
    }
    (perm, slens)
}

/// 2×2 Pixel-Shuffle 순서: `ds_perm[o*4+s]` = raster 패치 인덱스(`s=ry*2+rx`).
pub fn pixel_shuffle_perm(grid_h: usize, grid_w: usize) -> Vec<i32> {
    let mut out = Vec::with_capacity(grid_h * grid_w);
    for by in 0..grid_h / 2 {
        for bx in 0..grid_w / 2 {
            for s in 0..4 {
                out.push(((2 * by + s / 2) * grid_w + 2 * bx + s % 2) as i32);
            }
        }
    }
    out
}

fn interp_axis(size: usize, side: usize) -> Vec<([usize; 2], [f32; 2])> {
    (0..size)
        .map(|i| {
            let src = (i as f32 + 0.5) * side as f32 / size as f32 - 0.5;
            let fl = src.floor();
            let mut taps = [0usize; 2];
            let mut wts = [0f32; 2];
            for o in 0..2 {
                let raw = fl as i64 + o as i64;
                taps[o] = raw.clamp(0, side as i64 - 1) as usize;
                let dist = (src - fl - o as f32).abs();
                let mut w = (1.0 - dist).max(0.0);
                if raw < 0 || raw > side as i64 - 1 {
                    w = 0.0; // HF padding_mode="zeros"
                }
                wts[o] = w;
            }
            (taps, wts)
        })
        .collect()
}

/// 위치 임베딩 테이블 `[32*32, 1536]` → bilinear(`align_corners=False`, zeros) `[gh*gw, 1536]`.
pub fn interpolate_pos_emb(table: &[f32], grid_h: usize, grid_w: usize) -> Vec<f32> {
    let side = VISION_POS_SIDE;
    let ha = interp_axis(grid_h, side);
    let wa = interp_axis(grid_w, side);
    let mut out = vec![0f32; grid_h * grid_w * VISION_HIDDEN];
    for y in 0..grid_h {
        for x in 0..grid_w {
            let dst = &mut out[(y * grid_w + x) * VISION_HIDDEN..][..VISION_HIDDEN];
            let (ht, hw) = &ha[y];
            let (wt, ww) = &wa[x];
            for a in 0..2 {
                for b in 0..2 {
                    let wgt = hw[a] * ww[b];
                    let src = &table[(ht[a] * side + wt[b]) * VISION_HIDDEN..][..VISION_HIDDEN];
                    for (d, s) in dst.iter_mut().zip(src) {
                        *d += s * wgt;
                    }
                }
            }
        }
    }
    out
}

/// raw RGB(HWC u8, 크기는 28의 배수) → 비전 입력. `pos_table`은 `VisionWeights::pos_table()`.
pub fn preprocess_rgb_patches(
    rgb: &[u8],
    height: usize,
    width: usize,
    pos_table: &[f32],
    norm: &VisionNorm,
) -> VisionResult<VisionInput> {
    if rgb.len() != height * width * 3 {
        return Err(VisionError::Format(format!(
            "RGB 길이 {} != {}x{}x3",
            rgb.len(),
            height,
            width
        )));
    }
    if height % VISION_MERGE_UNIT != 0 || width % VISION_MERGE_UNIT != 0 || height == 0 || width == 0
    {
        return Err(VisionError::Format(format!(
            "이미지 크기 {width}x{height}가 28의 배수가 아님"
        )));
    }
    let (gh, gw) = (height / VISION_PATCH, width / VISION_PATCH);
    let n = gh * gw;
    let mut patches_lo = vec![0u16; n * VISION_PATCH_K_PAD];
    let mut patches = vec![0u16; 2 * n * VISION_PATCH_K_PAD];
    for gy in 0..gh {
        for gx in 0..gw {
            let row = &mut patches[(gy * gw + gx) * VISION_PATCH_K_PAD..][..VISION_PATCH_K_PAD];
            for c in 0..3 {
                for ph in 0..VISION_PATCH {
                    for pw in 0..VISION_PATCH {
                        let y = gy * VISION_PATCH + ph;
                        let x = gx * VISION_PATCH + pw;
                        let p = rgb[(y * width + x) * 3 + c] as f32;
                        let v = (p / 255.0 - norm.mean[c]) / norm.std[c];
                        let hi = f32_to_bf16_rne(v);
                        row[c * 196 + ph * 14 + pw] = hi;
                        patches_lo[((gy * gw + gx) * VISION_PATCH_K_PAD) + c * 196 + ph * 14 + pw] =
                            f32_to_bf16_rne(v - bf16_to_f32(hi));
                    }
                }
            }
        }
    }
    patches[n * VISION_PATCH_K_PAD..].copy_from_slice(&patches_lo);
    let (sp_perm, sp_slens) = window_perm(gh, gw);
    let mut inv_perm = vec![0i32; n];
    for (r, &o) in sp_perm.iter().enumerate() {
        inv_perm[o as usize] = r as i32;
    }
    let pos_w = sp_perm.iter().map(|&o| (o as usize % gw) as i32 + 1).collect();
    let pos_h = sp_perm.iter().map(|&o| (o as usize / gw) as i32 + 1).collect();
    let mut row_range_win = Vec::with_capacity(n);
    let mut start = 0i32;
    for &l in &sp_slens {
        for _ in 0..l {
            row_range_win.push([start, start + l as i32]);
        }
        start += l as i32;
    }
    Ok(VisionInput {
        grid_h: gh,
        grid_w: gw,
        n,
        n_out: n / 4,
        patches,
        pos_emb: interpolate_pos_emb(pos_table, gh, gw),
        sp_perm,
        inv_perm,
        ds_perm: pixel_shuffle_perm(gh, gw),
        pos_w,
        pos_h,
        sp_slens,
        row_range_win,
    })
}

// ------------------------------------------------------------- 스크래치 배치
/// MLP 행 청크 크기(활성화 스크래치 상한 제어).
const MLP_CHUNK: usize = 512;

#[derive(Debug, Clone, Copy)]
struct ActLayout {
    x: u64,
    xtmp: u64,
    /// BF16 hi/lo `[2n,1536]`(GEMM 입력).
    h: u64,
    /// FP32 `[2n,4608]`(GEMM 출력 → hi/lo 합산 후 앞 n행이 qkv).
    qkv: u64,
    /// BF16 hi/lo `[2n,1536]`(어텐션 출력).
    attn: u64,
    /// FP32 `[2ch,8960]`(MLP fc1 GEMM 출력 / 프로젝터 GEMM 출력 공용).
    mlp_c: u64,
    mlp_c_bytes: u64,
    /// BF16 hi/lo `[2ch,8960]`(gelu 출력).
    mlp_a: u64,
    /// FP32 `[2n,1536]`(GEMM 출력; 시작 시 pos_emb 임시 보관).
    y: u64,
    patches: u64,
    sp_perm: u64,
    inv_perm: u64,
    ds_perm: u64,
    pos_w: u64,
    pos_h: u64,
    rr_win: u64,
    rr_glob: u64,
    total: u64,
}

fn act_layout(base: u64, n: usize, low: bool) -> ActLayout {
    let mut cur = 0u64;
    let mut take = |bytes: usize| {
        let o = base + cur;
        cur += align256(bytes) as u64;
        o
    };
    let ch = n.min(if low { LOW_MLP_CHUNK } else { MLP_CHUNK });
    let x = take(n * VISION_HIDDEN * 4);
    let xtmp = take(n * VISION_HIDDEN * 4);
    let h = take(2 * n * VISION_HIDDEN * 2);
    let qkv = take(2 * n * 3 * VISION_HIDDEN * 4);
    let attn = take(2 * n * VISION_HIDDEN * 2);
    // 프로젝터 FP32 출력 `[2*n_out, 6656]`도 같은 버퍼를 쓴다. 24GB 모드도 큰 이미지(~690토큰 초과)에서
    // 청크 버퍼보다 커지므로 항상 둘 중 큰 쪽으로 잡는다(작은 이미지는 레이아웃 불변).
    let mlp_c_bytes = ((2 * ch * VISION_INTER * 4) as u64)
        .max((2 * (n / 4) * VISION_OUT_DIM * 4) as u64);
    let mlp_c = take(mlp_c_bytes as usize);
    let mlp_a = take(2 * ch * VISION_INTER * 2);
    let y = take(2 * n * VISION_HIDDEN * 4);
    let patches = take(2 * n * VISION_PATCH_K_PAD * 2);
    let sp_perm = take(n * 4);
    let inv_perm = take(n * 4);
    let ds_perm = take(n * 4);
    let pos_w = take(n * 4);
    let pos_h = take(n * 4);
    let rr_win = take(n * 8);
    let rr_glob = take(n * 8);
    ActLayout {
        x,
        xtmp,
        h,
        qkv,
        attn,
        mlp_c,
        mlp_c_bytes,
        mlp_a,
        y,
        patches,
        sp_perm,
        inv_perm,
        ds_perm,
        pos_w,
        pos_h,
        rr_win,
        rr_glob,
        total: cur,
    }
}

/// `n`개 패치에 필요한 활성화 스크래치 바이트.
pub fn vision_act_scratch_bytes(n_patches: usize) -> u64 {
    act_layout(0, n_patches, false).total
}

fn act_scratch_bytes(n_patches: usize, low: bool) -> u64 {
    act_layout(0, n_patches, low).total
}

/// 저-VRAM 모드에서 `n`개 패치에 필요한 활성화 스크래치 바이트.
pub fn vision_act_scratch_bytes_low(n_patches: usize) -> u64 {
    act_layout(0, n_patches, true).total
}

// ------------------------------------------------------------------ 실행기
/// 인코딩 결과.
pub struct VisionOutput {
    pub n_out: usize,
    /// `[n_out, 6656]` FP32(프로젝터 출력).
    pub projected: Vec<f32>,
    /// `projected`에 scaleless RMSNorm(eps 1e-5) 적용.
    pub projected_norm: Vec<f32>,
    /// 디버그 탭(요청 시): 레이어 0/49 직후 residual(`sp` 정렬, `[n,1536]`).
    pub after_layer0: Vec<f32>,
    pub after_layer49: Vec<f32>,
}

const KERNEL_FILE_ENV: &str = "DS_VISION_CUBIN";

pub struct VisionExecutor<'d> {
    driver: &'d CudaDriver,
    module: CudaModule<'d>,
    /// 단독 실행용 자체 cuBLAS/스트림(공유 모드에서는 `None` → 세션 것을 재사용, 추가 VRAM 0).
    own: Option<(CublasBf16, CudaStream<'d>)>,
    copy: CudaStream<'d>,
    /// Pinned 스테이징(호스트): 슬롯 `slots`개 + misc.
    staging: PinnedBuf<'d>,
    /// 가중치 슬롯 수(2=Ping-Pong, 1=저-VRAM 단일 슬롯 스트리밍).
    slots: usize,
}

// SAFETY: 실행기는 엔진 뮤텍스 아래에서 단일 소유로만 쓰이며, 사용 전에 세션이
// `vision_encode`에서 CUDA 컨텍스트를 현재 스레드에 바인딩한다.
unsafe impl Send for VisionExecutor<'_> {}

macro_rules! kargs {
    ($($a:ident),* $(,)?) => { [$( &$a as *const _ as *mut c_void ),*] };
}

fn grid_for(total: usize, block: usize) -> u32 {
    total.div_ceil(block).clamp(1, 8192) as u32
}

unsafe fn launch(
    f: &CudaFunc<'_, '_>,
    grid: u32,
    block: u32,
    stream: &CudaStream<'_>,
    params: &mut [*mut c_void],
) -> VisionResult<()> {
    f.launch_raw(
        [grid, 1, 1],
        [block, 1, 1],
        0,
        stream,
        params.as_mut_ptr(),
        std::ptr::null_mut(),
    )?;
    Ok(())
}

/// 4분할 스레드 병렬 memcpy(호스트 대역폭 포화용).
fn par_copy(dst: *mut u8, src: &[u8]) {
    const PARTS: usize = 4;
    let d = dst as usize;
    let chunk = src.len().div_ceil(PARTS);
    std::thread::scope(|sc| {
        for i in 0..PARTS {
            let a = (i * chunk).min(src.len());
            let b = ((i + 1) * chunk).min(src.len());
            let part = &src[a..b];
            sc.spawn(move || unsafe {
                std::ptr::copy_nonoverlapping(part.as_ptr(), (d as *mut u8).add(a), part.len());
            });
        }
    });
}

fn as_bytes_i32(v: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}
fn as_bytes_u16(v: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}
fn as_bytes_f32(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}
fn as_bytes_f32_mut(v: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), std::mem::size_of_val(v)) }
}

impl<'d> VisionExecutor<'d> {
    /// 현재 스레드에 CUDA 컨텍스트가 current여야 한다.
    pub fn new(driver: &'d CudaDriver) -> VisionResult<Self> {
        let mut e = Self::new_shared(driver)?;
        let cublas = CublasBf16::load()?;
        let compute = driver.stream_create(crate::driver::CU_STREAM_NON_BLOCKING)?;
        e.own = Some((cublas, compute));
        Ok(e)
    }

    /// 공유 모드: cuBLAS 핸들과 compute 스트림은 호출자(MuseGpuSession) 것을 쓴다.
    pub fn new_shared(driver: &'d CudaDriver) -> VisionResult<Self> {
        Self::new_shared_slots(driver, 2)
    }

    /// 슬롯 수 지정 공유 모드(`1`=저-VRAM 단일 슬롯: Pinned 스테이징도 1슬롯만).
    pub fn new_shared_slots(driver: &'d CudaDriver, slots: usize) -> VisionResult<Self> {
        let slots = slots.clamp(1, 2);
        // 조회 순서: 환경변수 경로 → 내장(embedded) → 빌드 시 디스크 경로.
        let image = match std::env::var(KERNEL_FILE_ENV).ok() {
            Some(path) => std::fs::read(&path)?,
            None => match crate::cubin_registry::embedded_cubin("vision_sm86") {
                Some(bytes) => bytes.to_vec(),
                None => {
                    let path = option_env!("DS_SM86_CUBIN_VISION_SM86").ok_or_else(|| {
                        VisionError::Format("vision_sm86 cubin 없음(mock 빌드, DS_CUBIN_DIR 참고)".into())
                    })?;
                    std::fs::read(path)?
                }
            },
        };
        let module = driver.module_load_data(&image)?;
        let copy = driver.stream_create(crate::driver::CU_STREAM_NON_BLOCKING)?;
        let staging = driver.mem_host_alloc(vision_weight_scratch_bytes_for(slots))?;
        Ok(Self {
            driver,
            module,
            own: None,
            copy,
            staging,
            slots,
        })
    }

    /// 호스트 힙 → Pinned 스테이징(`region` 시작 오프셋, 병렬 memcpy) → 디바이스 H2D(복사 스트림).
    /// 스테이징이 재사용되므로 직전 H2D(`ev_done`) 완료를 호스트에서 먼저 기다린다.
    fn stage_and_copy(
        &self,
        region: usize,
        src: &[u8],
        dst_dev: u64,
        wait_comp: Option<&CudaEvent<'_>>,
        ev_done: &CudaEvent<'_>,
    ) -> VisionResult<()> {
        ev_done.synchronize()?;
        let base = self.staging.as_mut_ptr() as *mut u8;
        let dst = unsafe { base.add(region) };
        par_copy(dst, src);
        if let Some(e) = wait_comp {
            self.copy.wait_event(e)?;
        }
        let staged = unsafe { std::slice::from_raw_parts(dst as *const u8, src.len()) };
        self.driver.memcpy_h2d_async_at(dst_dev, staged, &self.copy)?;
        ev_done.record(&self.copy)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn gemm(
        &self,
        cublas: &CublasBf16,
        compute: &CudaStream<'_>,
        m: usize,
        n: usize,
        k: usize,
        a: u64,
        w: u64,
        c: u64,
        out_f32: bool,
    ) -> VisionResult<()> {
        cublas.gemm_bf16_row_nt(
            m,
            n,
            k,
            a as *const u8,
            w as *const u8,
            c as *mut u8,
            out_f32,
            compute.handle(),
        )?;
        Ok(())
    }

    fn enqueue_h2d(&self, compute: &CudaStream<'_>, dst: u64, src: &[u8]) -> VisionResult<()> {
        self.driver.memcpy_h2d_async_at(dst, src, compute)?;
        Ok(())
    }

    /// 입력 1장을 기존 스크래치 안에서 인코딩한다(추가 VRAM 할당 없음).
    ///
    /// `scratch_act`/`scratch_weights`는 각각 `act_bytes`/`weight_bytes` 이상인 디바이스 포인터.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_on_scratch(
        &self,
        weights: &VisionWeights,
        input: &VisionInput,
        scratch_act: u64,
        act_bytes: u64,
        scratch_weights: u64,
        weight_bytes: u64,
        capture_taps: bool,
    ) -> VisionResult<VisionOutput> {
        let (cublas, compute) = self
            .own
            .as_ref()
            .ok_or_else(|| VisionError::Format("공유 모드 실행기는 encode_shared 사용".into()))?;
        self.encode_shared(cublas, compute, weights, input, scratch_act, act_bytes, scratch_weights, weight_bytes, capture_taps)
    }

    /// 호출자의 cuBLAS/스트림으로 인코딩한다(추가 VRAM 0).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_shared(
        &self,
        cublas: &CublasBf16,
        compute: &CudaStream<'d>,
        weights: &VisionWeights,
        input: &VisionInput,
        scratch_act: u64,
        act_bytes: u64,
        scratch_weights: u64,
        weight_bytes: u64,
        capture_taps: bool,
    ) -> VisionResult<VisionOutput> {
        let n = input.n;
        let n_out = input.n_out;
        let low = self.slots == 1;
        let lay = act_layout(scratch_act, n, low);
        let chunk = if low { LOW_MLP_CHUNK } else { MLP_CHUNK };
        let nsl = self.slots;
        if act_bytes < lay.total {
            return Err(VisionError::Scratch(format!(
                "활성화 스크래치 부족: 필요 {} 가용 {act_bytes}",
                lay.total
            )));
        }
        if (weight_bytes as usize) < vision_weight_scratch_bytes_for(nsl) {
            return Err(VisionError::Scratch(format!(
                "가중치 스크래치 부족: 필요 {} 가용 {weight_bytes}",
                vision_weight_scratch_bytes_for(nsl)
            )));
        }
        let lp = layer_pack();
        let slot = slot_bytes() as u64;
        // 단일 슬롯 모드에서는 slot_ptr[1]이 slot_ptr[0]과 같은 슬롯(항상 s = il % nsl 로만 접근).
        let slot_ptr = [scratch_weights, scratch_weights + slot * (nsl as u64 - 1)];
        let misc_ptr = scratch_weights + nsl as u64 * slot;

        let m = &self.module;
        let f_ln_bf = m.function("vision_layernorm_f32_to_bf16_kernel")?;
        let f_ln_f32 = m.function("vision_layernorm_f32_to_f32_kernel")?;
        let f_bias = m.function("vision_add_bias_split_f32_kernel")?;
        let f_res = m.function("vision_add_bias_residual_f32_kernel")?;
        let f_gelu = m.function("vision_add_bias_gelu_erf_bf16_kernel")?;
        let f_rope = m.function("vision_rope_2d_bf16_kernel")?;
        let f_attn = m.function("vision_attn_bf16_kernel")?;
        let f_gather = m.function("vision_gather_rows_f32_kernel")?;
        let f_shuffle = m.function("vision_pixel_shuffle_bf16_kernel")?;
        let f_rms = m.function("vision_rmsnorm_f32_inplace_kernel")?;

        let ev_copy = [self.driver.event_create(0)?, self.driver.event_create(0)?];
        let ev_comp = [self.driver.event_create(0)?, self.driver.event_create(0)?];
        let ev_misc = self.driver.event_create(0)?;

        // --- 가중치 스트리밍 시작(보조 H2D 스트림).
        let stage_off = [0usize, slot_bytes() * (nsl - 1)];
        let misc_stage = nsl * slot_bytes();
        self.stage_and_copy(misc_stage, weights.misc(), misc_ptr, None, &ev_misc)?;
        for il in 0..nsl {
            self.stage_and_copy(stage_off[il], weights.layer(il), slot_ptr[il], None, &ev_copy[il])?;
        }

        // --- 입력 업로드 + 패치 임베딩 + 위치 임베딩 + sp 재배열 + ln_pre.
        self.enqueue_h2d(compute, lay.patches, as_bytes_u16(&input.patches))?;
        self.enqueue_h2d(compute, lay.sp_perm, as_bytes_i32(&input.sp_perm))?;
        self.enqueue_h2d(compute, lay.inv_perm, as_bytes_i32(&input.inv_perm))?;
        self.enqueue_h2d(compute, lay.ds_perm, as_bytes_i32(&input.ds_perm))?;
        self.enqueue_h2d(compute, lay.pos_w, as_bytes_i32(&input.pos_w))?;
        self.enqueue_h2d(compute, lay.pos_h, as_bytes_i32(&input.pos_h))?;
        let rr_win: Vec<i32> = input.row_range_win.iter().flatten().copied().collect();
        let rr_glob: Vec<i32> = (0..n).flat_map(|_| [0, n as i32]).collect();
        self.enqueue_h2d(compute, lay.rr_win, as_bytes_i32(&rr_win))?;
        self.enqueue_h2d(compute, lay.rr_glob, as_bytes_i32(&rr_glob))?;
        self.enqueue_h2d(compute, lay.x, as_bytes_f32(&input.pos_emb))?;
        compute.wait_event(&ev_misc)?;

        let (rows_i, hid_i) = (n as i32, VISION_HIDDEN as i32);
        let eps = VISION_LN_EPS;
        let hidden_bytes = (VISION_HIDDEN * 4) as u64; // FP32 행 바이트
        let hl_bytes = (VISION_HIDDEN * 2) as u64; // BF16 행 바이트
        unsafe {
            // 패치 임베딩: (hi+lo 픽셀) × (hi+lo 가중치) 3항(lo·lo 생략). x에는 pos_emb가 선적재됨.
            let (x, y, xtmp, cbuf) = (lay.x, lay.y, lay.xtmp, lay.qkv);
            let wlo = misc_ptr + MISC_PATCH_WLO as u64;
            self.gemm(cublas, compute, 2 * n, VISION_HIDDEN, VISION_PATCH_K_PAD, lay.patches, misc_ptr + MISC_PATCH_W as u64, cbuf, true)?;
            self.gemm(cublas, compute, n, VISION_HIDDEN, VISION_PATCH_K_PAD, lay.patches, wlo, y, true)?;
            let null_bias = 0u64;
            let (zero, one0) = (0i32, 1i32);
            launch(
                &f_res,
                grid_for(n * VISION_HIDDEN, 256),
                256,
                compute,
                &mut kargs!(x, cbuf, null_bias, rows_i, hid_i, one0),
            )?;
            launch(
                &f_res,
                grid_for(n * VISION_HIDDEN, 256),
                256,
                compute,
                &mut kargs!(x, y, null_bias, rows_i, hid_i, zero),
            )?;
            let sp = lay.sp_perm;
            launch(
                &f_gather,
                grid_for(n * VISION_HIDDEN, 256),
                256,
                compute,
                &mut kargs!(x, sp, xtmp, rows_i, hid_i),
            )?;
            let (lw, lb) = (
                misc_ptr + MISC_LNPRE_W as u64,
                misc_ptr + MISC_LNPRE_B as u64,
            );
            launch(
                &f_ln_f32,
                n as u32,
                256,
                compute,
                &mut kargs!(xtmp, lw, lb, x, eps),
            )?;
        }

        // --- 50개 레이어.
        let scale_log2e = (1.0f32 / (VISION_HEAD_DIM as f32).sqrt()) * std::f32::consts::LOG2_E;
        let (n_i, qkv_cols) = (n as i32, (3 * VISION_HIDDEN) as i32);
        let inter_i = VISION_INTER as i32;
        let one = 1i32;
        let mut after_layer0 = Vec::new();
        let mut after_layer49 = Vec::new();
        for il in 0..VISION_LAYERS {
            let s = il % nsl;
            let w = slot_ptr[s];
            compute.wait_event(&ev_copy[s])?;
            let is_global = il == VISION_LAYERS - 1 || (il + 1) % 4 == 0;
            let rr = if is_global { lay.rr_glob } else { lay.rr_win };
            unsafe {
                let (x, qkv, y) = (lay.x, lay.qkv, lay.y);
                let (h_hi, h_lo) = (lay.h, lay.h + (n as u64) * hl_bytes);
                let (a_hi, a_lo) = (lay.attn, lay.attn + (n as u64) * hl_bytes);
                // 어텐션 블록.
                let (nw, nb) = (w + lp.n1_w as u64, w + lp.n1_b as u64);
                launch(&f_ln_bf, n as u32, 256, compute, &mut kargs!(x, nw, nb, h_hi, h_lo, eps))?;
                self.gemm(cublas, compute, 2 * n, 3 * VISION_HIDDEN, VISION_HIDDEN, lay.h, w + lp.qkv_w as u64, qkv, true)?;
                let qb = w + lp.qkv_b as u64;
                launch(
                    &f_bias,
                    grid_for(n * 3 * VISION_HIDDEN, 256),
                    256,
                    compute,
                    &mut kargs!(qkv, qb, rows_i, qkv_cols),
                )?;
                let (pw, ph) = (lay.pos_w, lay.pos_h);
                launch(
                    &f_rope,
                    grid_for(n * VISION_HEADS * 48 * 2, 256),
                    256,
                    compute,
                    &mut kargs!(qkv, pw, ph, n_i),
                )?;
                launch(
                    &f_attn,
                    (n * VISION_HEADS).div_ceil(4) as u32,
                    128,
                    compute,
                    &mut kargs!(qkv, rr, a_hi, a_lo, n_i, scale_log2e),
                )?;
                self.gemm(cublas, compute, 2 * n, VISION_HIDDEN, VISION_HIDDEN, lay.attn, w + lp.proj_w as u64, y, true)?;
                let pb = w + lp.proj_b as u64;
                launch(
                    &f_res,
                    grid_for(n * VISION_HIDDEN, 256),
                    256,
                    compute,
                    &mut kargs!(x, y, pb, rows_i, hid_i, one),
                )?;
                // MLP 블록(행 청크).
                let mut r0 = 0usize;
                while r0 < n {
                    let cr = (n - r0).min(chunk);
                    let cr_i = cr as i32;
                    let xc = lay.x + r0 as u64 * hidden_bytes;
                    let (c_hi, c_lo) = (lay.h, lay.h + cr as u64 * hl_bytes);
                    let (nw, nb) = (w + lp.n2_w as u64, w + lp.n2_b as u64);
                    launch(&f_ln_bf, cr as u32, 256, compute, &mut kargs!(xc, nw, nb, c_hi, c_lo, eps))?;
                    let cbuf = lay.mlp_c;
                    self.gemm(cublas, compute, 2 * cr, VISION_INTER, VISION_HIDDEN, lay.h, w + lp.fc1_w as u64, cbuf, true)?;
                    let b1 = w + lp.fc1_b as u64;
                    let (g_hi, g_lo) = (
                        lay.mlp_a,
                        lay.mlp_a + (cr * VISION_INTER * 2) as u64,
                    );
                    launch(
                        &f_gelu,
                        grid_for(cr * VISION_INTER, 256),
                        256,
                        compute,
                        &mut kargs!(cbuf, b1, g_hi, g_lo, cr_i, inter_i),
                    )?;
                    self.gemm(cublas, compute, 2 * cr, VISION_HIDDEN, VISION_INTER, lay.mlp_a, w + lp.fc2_w as u64, y, true)?;
                    let b2 = w + lp.fc2_b as u64;
                    launch(
                        &f_res,
                        grid_for(cr * VISION_HIDDEN, 256),
                        256,
                        compute,
                        &mut kargs!(xc, y, b2, cr_i, hid_i, one),
                    )?;
                    r0 += cr;
                }
            }
            if capture_taps && (il == 0 || il == VISION_LAYERS - 1) {
                let mut v = vec![0f32; n * VISION_HIDDEN];
                self.driver
                    .memcpy_d2h_async_at(as_bytes_f32_mut(&mut v), lay.x, compute)?;
                compute.synchronize()?;
                if il == 0 {
                    after_layer0 = v;
                } else {
                    after_layer49 = v;
                }
            }
            ev_comp[s].record(compute)?;
            if il + nsl < VISION_LAYERS {
                self.stage_and_copy(
                    stage_off[s],
                    weights.layer(il + nsl),
                    slot_ptr[s],
                    Some(&ev_comp[s]),
                    &ev_copy[s],
                )?;
            }
        }

        // --- 프로젝터 가중치 스트리밍(fc1→슬롯0, fc2→슬롯1; proj→슬롯0은 fc1 GEMM 후).
        // 단일 슬롯: fc1만 먼저(fc2는 fc1 GEMM 후, proj는 fc2 GEMM 후 순차 H2D, 각 <= 55 MiB).
        for i in 0..nsl {
            self.stage_and_copy(
                stage_off[i],
                weights.proj(i),
                slot_ptr[i],
                Some(&ev_comp[i]),
                &ev_copy[i],
            )?;
        }

        // --- inv_perm → ln_post → 2×2 Pixel-Shuffle → 프로젝터(전 GEMM FP32 출력, 입력 hi/lo 분할).
        let (nout_i, adapter_i, out_i) = (n_out as i32, VISION_ADAPTER as i32, VISION_OUT_DIM as i32);
        let need_c = (2 * n_out * VISION_OUT_DIM * 4) as u64;
        if need_c > lay.mlp_c_bytes {
            return Err(VisionError::Scratch(format!(
                "프로젝터 FP32 출력 {need_c} B > MLP 청크 버퍼 {} B",
                lay.mlp_c_bytes
            )));
        }
        let enc_hi = lay.qkv;
        let enc_lo = enc_hi + (n_out * VISION_SHUFFLED * 2) as u64;
        let a1_hi = enc_lo + (n_out * VISION_SHUFFLED * 2) as u64;
        let a1_lo = a1_hi + (n_out * VISION_ADAPTER * 2) as u64;
        let a2_hi = a1_lo + (n_out * VISION_ADAPTER * 2) as u64;
        let a2_lo = a2_hi + (n_out * VISION_ADAPTER * 2) as u64;
        let cbuf = lay.mlp_c;
        unsafe {
            let (x, xtmp) = (lay.x, lay.xtmp);
            let (h_hi, h_lo) = (lay.h, lay.h + (n as u64) * hl_bytes);
            let inv = lay.inv_perm;
            launch(
                &f_gather,
                grid_for(n * VISION_HIDDEN, 256),
                256,
                compute,
                &mut kargs!(x, inv, xtmp, rows_i, hid_i),
            )?;
            let (lw, lb) = (
                misc_ptr + MISC_LNPOST_W as u64,
                misc_ptr + MISC_LNPOST_B as u64,
            );
            launch(&f_ln_bf, n as u32, 256, compute, &mut kargs!(xtmp, lw, lb, h_hi, h_lo, eps))?;
            let ds = lay.ds_perm;
            for (src, dst) in [(h_hi, enc_hi), (h_lo, enc_lo)] {
                launch(
                    &f_shuffle,
                    grid_for(n_out * 4 * VISION_HIDDEN, 256),
                    256,
                    compute,
                    &mut kargs!(src, ds, dst, nout_i),
                )?;
            }
            let null_bias = 0u64;
            // fc1: [n_out,6144] → [n_out,4096] + GELU.
            compute.wait_event(&ev_copy[0])?;
            self.gemm(cublas, compute, 2 * n_out, VISION_ADAPTER, VISION_SHUFFLED, enc_hi, slot_ptr[0], cbuf, true)?;
            launch(
                &f_gelu,
                grid_for(n_out * VISION_ADAPTER, 256),
                256,
                compute,
                &mut kargs!(cbuf, null_bias, a1_hi, a1_lo, nout_i, adapter_i),
            )?;
            ev_comp[0].record(compute)?;
            // 2슬롯: proj→슬롯0 / 단일 슬롯: fc2→슬롯0(proj는 fc2 GEMM 후).
            let next = if nsl == 2 { 2 } else { 1 };
            self.stage_and_copy(
                stage_off[0],
                weights.proj(next),
                slot_ptr[0],
                Some(&ev_comp[0]),
                &ev_copy[0],
            )?;
            // fc2: 4096 → 4096 + GELU.
            compute.wait_event(&ev_copy[nsl - 1])?;
            self.gemm(cublas, compute, 2 * n_out, VISION_ADAPTER, VISION_ADAPTER, a1_hi, slot_ptr[1], cbuf, true)?;
            launch(
                &f_gelu,
                grid_for(n_out * VISION_ADAPTER, 256),
                256,
                compute,
                &mut kargs!(cbuf, null_bias, a2_hi, a2_lo, nout_i, adapter_i),
            )?;
            if nsl == 1 {
                ev_comp[0].record(compute)?;
                self.stage_and_copy(
                    stage_off[0],
                    weights.proj(2),
                    slot_ptr[0],
                    Some(&ev_comp[0]),
                    &ev_copy[0],
                )?;
            }
            // proj: 4096 → 6656(FP32), hi/lo 합산.
            compute.wait_event(&ev_copy[0])?;
            self.gemm(cublas, compute, 2 * n_out, VISION_OUT_DIM, VISION_ADAPTER, a2_hi, slot_ptr[0], cbuf, true)?;
            launch(
                &f_bias,
                grid_for(n_out * VISION_OUT_DIM, 256),
                256,
                compute,
                &mut kargs!(cbuf, null_bias, nout_i, out_i),
            )?;
        }
        compute.synchronize()?;
        self.copy.synchronize()?;

        let mut projected = vec![0f32; n_out * VISION_OUT_DIM];
        self.driver.memcpy_d2h_async_at(as_bytes_f32_mut(&mut projected), lay.mlp_c, compute)?;
        compute.synchronize()?;
        unsafe {
            let (p, eps_rms) = (lay.mlp_c, VISION_LN_EPS);
            launch(
                &f_rms,
                n_out as u32,
                256,
                compute,
                &mut kargs!(p, out_i, eps_rms),
            )?;
        }
        let mut projected_norm = vec![0f32; n_out * VISION_OUT_DIM];
        self.driver.memcpy_d2h_async_at(as_bytes_f32_mut(&mut projected_norm), lay.mlp_c, compute)?;
        compute.synchronize()?;
        Ok(VisionOutput {
            n_out,
            projected,
            projected_norm,
            after_layer0,
            after_layer49,
        })
    }
}

// ------------------------------------------------------------------ 테스트
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_size_matches_hf_smart_resize() {
        // 448x448 → 16x16 유닛(256 토큰), 640x360 → 23x13 유닛(299 토큰).
        assert_eq!(muse_glimmer_grid_size(448, 448, 28, 4096), (448, 448));
        assert_eq!(muse_glimmer_grid_size(640, 360, 28, 4096), (644, 364));
        // 토큰 상한 초과 시 축소.
        let (w, h) = muse_glimmer_grid_size(8000, 8000, 28, 4096);
        assert!((w / 28) * (h / 28) <= 4096 && w == h);
    }

    #[test]
    fn layer_pack_layout_is_aligned_and_sized() {
        let lp = layer_pack();
        let payload = 4 * 1536 * 1536 * 2 + 2 * 8960 * 1536 * 2;
        assert!(lp.total >= payload && lp.total < payload + (64 << 10));
        for o in [lp.qkv_w, lp.qkv_b, lp.proj_w, lp.fc1_w, lp.fc1_b, lp.fc2_w, lp.n2_b] {
            assert_eq!(o % 256, 0);
        }
        // 74 MB급 레이어, 슬롯 2개 + misc는 프리필 스크래치 312 MiB 안.
        assert!((vision_weight_scratch_bytes() as u64) < VISION_MIN_SCRATCH_BYTES);
        assert_eq!(slot_bytes() % 4096, 0);
    }

    #[test]
    fn act_scratch_fits_312mib_for_1196_patches() {
        assert!(vision_act_scratch_bytes(1196) < VISION_MIN_SCRATCH_BYTES);
        assert!(vision_act_scratch_bytes(1024) < vision_act_scratch_bytes(1196));
    }

    #[test]
    fn scratch_plan_24gb_keeps_pingpong_layout() {
        let mib = 1u64 << 20;
        let (out, out2, ws) = (1000 * mib, 1312 * mib, 1624 * mib);
        let p = plan_vision_scratch(900 * mib, out, out2, ws);
        assert_eq!(p, VisionScratchPlan { slots: 2, act: out, act_bytes: 312 * mib, wts: out2, w_bytes: 312 * mib });
        assert!(!p.low_vram());
    }

    #[test]
    fn scratch_plan_low_vram_single_slot_fits_arena_with_zero_extra() {
        let mib = 1u64 << 20;
        // 12GB 모드 아레나 273 MiB(out2 75 MiB 단독 → 2슬롯 불가).
        let (start, out, out2, ws) = (0x1000u64, 120 * mib, 195 * mib, 273 * mib);
        let p = plan_vision_scratch(start, out, out2, ws);
        assert!(p.low_vram());
        // 가중치(1슬롯+misc) → 활성화가 겹치지 않고 아레나 안에 끝난다(추가 할당 0 B).
        assert_eq!(p.wts, start);
        assert!(p.wts + p.w_bytes <= p.act);
        assert!(p.act + p.act_bytes <= ws);
        assert!(p.w_bytes as usize >= vision_weight_scratch_bytes_for(1));
        // 1슬롯(74 MiB 레이어) + misc < 2슬롯.
        assert!(vision_weight_scratch_bytes_for(1) < vision_weight_scratch_bytes_for(2) / 2 + (8 << 20));
    }

    #[test]
    fn normal_mode_projector_output_fits_mlp_buffer_at_max_tokens() {
        // 24GB 2슬롯 활성화 312 MiB: 수용 상한 토큰에서도 프로젝터 FP32 출력이 mlp_c에 들어가야 한다.
        let fit = vision_max_out_tokens_for(312 << 20, false);
        assert!(fit >= 800, "fit={fit}");
        let lay = act_layout(0, 4 * fit, false);
        assert!(lay.mlp_c_bytes >= (2 * fit * VISION_OUT_DIM * 4) as u64);
        assert!(lay.total <= 312 << 20);
        // 작은 이미지(1196 패치)는 기존 청크 버퍼 크기 그대로.
        assert_eq!(act_layout(0, 1196, false).mlp_c_bytes, (2 * 512 * VISION_INTER * 4) as u64);
    }

    #[test]
    fn low_vram_act_budget_accepts_test_images_and_clamps() {
        let mib = 1u64 << 20;
        // 활성화 195 MiB 가정: 448x448(1024패치)·640x360(1196패치) 무리사이즈 수용.
        assert!(vision_act_scratch_bytes_low(1024) < 195 * mib);
        assert!(vision_act_scratch_bytes_low(1196) < 195 * mib);
        let fit = vision_max_out_tokens_for(195 * mib, true);
        assert!(fit >= 512, "fit={fit}");
        // 예산이 작으면 단조 감소하며 항상 act_bytes 이하.
        let small = vision_max_out_tokens_for(60 * mib, true);
        assert!(small < fit && vision_act_scratch_bytes_low(4 * small) <= 60 * mib);
        // 프로젝터 FP32 출력(2*n_out*6656*4)이 mlp_c에 들어간다.
        let lay = act_layout(0, 1196, true);
        assert!(lay.mlp_c_bytes >= (2 * 299 * VISION_OUT_DIM * 4) as u64);
    }

    #[test]
    fn window_perm_blocks_and_slens() {
        let (perm, slens) = window_perm(26, 46);
        assert_eq!(perm.len(), 26 * 46);
        assert_eq!(slens, vec![26 * 32, 26 * 14]);
        assert_eq!(&perm[..3], &[0, 1, 2]);
        assert_eq!(perm[32], 46); // 두 번째 행 시작
        let mut sorted = perm.clone();
        sorted.sort();
        assert!(sorted.iter().enumerate().all(|(i, &v)| v as usize == i));
        let (p32, s32) = window_perm(32, 32);
        assert_eq!(s32, vec![1024]);
        assert!(p32.iter().enumerate().all(|(i, &v)| v as usize == i));
    }

    #[test]
    fn pixel_shuffle_perm_order() {
        let p = pixel_shuffle_perm(4, 4);
        assert_eq!(&p[..4], &[0, 1, 4, 5]);
        assert_eq!(&p[4..8], &[2, 3, 6, 7]);
        assert_eq!(&p[8..12], &[8, 9, 12, 13]);
    }

    #[test]
    fn pos_emb_identity_at_32x32_and_zero_pad_edges() {
        let mut table = vec![0f32; 1024 * VISION_HIDDEN];
        for (i, v) in table.iter_mut().enumerate() {
            *v = (i % 977) as f32 * 0.001;
        }
        let e = interpolate_pos_emb(&table, 32, 32);
        assert_eq!(e.len(), table.len());
        assert!(e.iter().zip(&table).all(|(a, b)| (a - b).abs() < 1e-6));
        // 26x46: 가장자리 탭은 zeros 패딩으로 가중치가 줄어든다(border clamp와 다름).
        let e2 = interpolate_pos_emb(&table, 26, 46);
        assert_eq!(e2.len(), 26 * 46 * VISION_HIDDEN);
        assert!(e2.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn preprocess_normalizes_and_builds_indices() {
        let (h, w) = (56usize, 84usize);
        let rgb: Vec<u8> = (0..h * w * 3).map(|i| (i % 251) as u8).collect();
        let table = vec![0.5f32; 1024 * VISION_HIDDEN];
        let inp = preprocess_rgb_patches(&rgb, h, w, &table, &VisionNorm::HALF).unwrap();
        assert_eq!((inp.grid_h, inp.grid_w, inp.n, inp.n_out), (4, 6, 24, 6));
        assert_eq!(inp.patches.len(), 2 * 24 * VISION_PATCH_K_PAD);
        // 첫 패치 첫 원소: 채널 0 픽셀(0,0)=0 → (0-0.5)/0.5 = -1.
        assert_eq!(bf16_to_f32(inp.patches[0]), -1.0);
        // K 패딩은 0.
        assert_eq!(inp.patches[VISION_PATCH_K], 0);
        // pos는 1-indexed, sp_perm=항등(단일 윈도우).
        assert_eq!(inp.pos_w[0], 1);
        assert_eq!(inp.pos_w[7], 2);
        assert_eq!(inp.pos_h[7], 2);
        assert_eq!(inp.row_range_win[5], [0, 24]);
        assert!(preprocess_rgb_patches(&rgb[..10], h, w, &table, &VisionNorm::HALF).is_err());
        assert!(preprocess_rgb_patches(&rgb, h, w + 1, &table, &VisionNorm::HALF).is_err());
    }

    #[test]
    fn safetensors_header_parse_and_read() {
        let hdr = br#"{"__metadata__":{"format":"pt"},"a.w":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}"#;
        let t = parse_safetensors_header(hdr).unwrap();
        assert_eq!(t.len(), 1);
        let a = &t["a.w"];
        assert_eq!((a.dtype.as_str(), a.shape.clone(), a.start, a.end), ("BF16", vec![2, 2], 0, 8));

        let dir = std::env::temp_dir().join(format!("ds_vision_st_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.safetensors");
        let mut bytes = (hdr.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(hdr);
        bytes.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        std::fs::write(&path, &bytes).unwrap();
        let mut st = SafeTensorsFile::open(&path).unwrap();
        let mut dst = [0u8; 8];
        st.read_bf16_into("a.w", &[2, 2], &mut dst).unwrap();
        assert_eq!(dst, [1, 2, 3, 4, 5, 6, 7, 8]);
        assert!(st.read_bf16_into("a.w", &[4], &mut dst).is_err());
        assert!(st.read_bf16_into("none", &[2, 2], &mut dst).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ---------------- Linux RTX 3090 골든 검증(수동 실행) ----------------
    fn read_npy_f32(path: &Path) -> Vec<f32> {
        let b = std::fs::read(path).unwrap();
        assert_eq!(&b[..6], b"\x93NUMPY");
        let (hl, off) = if b[6] == 1 {
            (u16::from_le_bytes([b[8], b[9]]) as usize, 10)
        } else {
            (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12)
        };
        let hdr = std::str::from_utf8(&b[off..off + hl]).unwrap();
        assert!(hdr.contains("<f4") && hdr.contains("False"), "{hdr}");
        b[off + hl..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn compare(name: &str, got: &[f32], want: &[f32]) -> f64 {
        assert_eq!(got.len(), want.len(), "{name} 길이");
        let (mut dot, mut ng, mut nw, mut maxd, mut sumd) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for (&a, &b) in got.iter().zip(want) {
            let (a, b) = (a as f64, b as f64);
            dot += a * b;
            ng += a * a;
            nw += b * b;
            let d = (a - b).abs();
            maxd = maxd.max(d);
            sumd += d;
        }
        let cos = dot / (ng.sqrt() * nw.sqrt());
        println!(
            "[golden] {name}: cos={cos:.6} max_abs={maxd:.4e} mean_abs={:.4e}",
            sumd / got.len() as f64
        );
        cos
    }

    #[test]
    #[ignore = "Linux RTX 3090 + /tmp/vision_golden 필요"]
    fn vision_golden_parity() {
        let st_path = std::env::var("DS_VISION_SAFETENSORS").unwrap_or_else(|_| {
            "/projects/models/fitq/Muse-Glimmer-1.5-30B-FITQ-t4/vision.safetensors".into()
        });
        let golden = std::env::var("DS_VISION_GOLDEN").unwrap_or_else(|_| "/tmp/vision_golden".into());
        let driver = CudaDriver::load().unwrap();
        driver.init().unwrap();
        let dev = driver.device(0).unwrap();
        let ctx = driver.primary_ctx_retain(dev).unwrap();
        driver.ctx_set_current(ctx).unwrap();

        let (free0, _) = driver.mem_get_info().unwrap();
        let t0 = std::time::Instant::now();
        let weights = VisionWeights::load(Path::new(&st_path)).unwrap();
        let (free1, _) = driver.mem_get_info().unwrap();
        println!(
            "[golden] load {:.2}s host={} MiB VRAM 증가={} B",
            t0.elapsed().as_secs_f64(),
            weights.host_bytes() >> 20,
            free0 as i64 - free1 as i64
        );
        assert_eq!(free0, free1, "VisionWeights::load는 VRAM을 쓰면 안 됨");

        let exec = VisionExecutor::new(&driver).unwrap();
        let (free2, _) = driver.mem_get_info().unwrap();
        println!(
            "[golden] 실행기 생성(모듈·cuBLAS·스트림·Pinned 스테이징) VRAM 증가={} B",
            free1 as i64 - free2 as i64
        );
        // 프리필 스크래치 대역(테스트에서는 별도 할당으로 모사).
        let act = driver.mem_alloc(VISION_MIN_SCRATCH_BYTES as usize).unwrap();
        let wts = driver.mem_alloc(VISION_MIN_SCRATCH_BYTES as usize).unwrap();
        let mut failed = false;
        for tag in ["test_sign", "test_rect"] {
            let raw = std::fs::read(format!("{golden}/{tag}_rgb.bin")).unwrap();
            let h = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
            let w = u32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
            let input =
                preprocess_rgb_patches(&raw[8..], h, w, weights.pos_table(), &VisionNorm::IMAGENET)
                    .unwrap();
            println!("[golden] {tag}: {w}x{h} grid={}x{} n={} n_out={}", input.grid_w, input.grid_h, input.n, input.n_out);
            let mut best = f64::MAX;
            let mut out = None;
            for run in 0..4 {
                let t = std::time::Instant::now();
                let o = exec
                    .encode_on_scratch(
                        &weights,
                        &input,
                        act.as_raw(),
                        act.len() as u64,
                        wts.as_raw(),
                        wts.len() as u64,
                        run == 0,
                    )
                    .unwrap();
                let ms = t.elapsed().as_secs_f64() * 1e3;
                println!("[golden] {tag} run{run}: {ms:.1} ms");
                if run > 0 {
                    best = best.min(ms);
                }
                if run == 0 {
                    out = Some(o);
                }
            }
            println!("[golden] {tag} best-of-3(워밍업 후) = {best:.1} ms");
            let o = out.unwrap();
            let dir = format!("{golden}/{tag}");
            let c0 = compare("after_layer0", &o.after_layer0, &read_npy_f32(Path::new(&format!("{dir}/after_layer0.npy"))));
            let c49 = compare("after_layer49", &o.after_layer49, &read_npy_f32(Path::new(&format!("{dir}/after_layer49.npy"))));
            let cp = compare("projected", &o.projected, &read_npy_f32(Path::new(&format!("{dir}/projected.npy"))));
            let cn = compare("projected_perception_norm", &o.projected_norm, &read_npy_f32(Path::new(&format!("{dir}/projected_perception_norm.npy"))));
            let _ = (c0, c49);
            failed |= cp < 0.999 || cn < 0.999;
        }
        assert!(!failed, "코사인 유사도 0.999 미달");
    }

    #[test]
    fn fitq2_packed_vision_unrotate_matches_rotated_matvec() {
        // W_orig x == W_q (H_in D_in x) 검증 (N=16, K=128, fq6, rot_in=128, sign_in)
        let n = 16usize;
        let k = 128usize;
        let code = FqCode::from_name("fq6").unwrap();
        let w_tile = code.words_per_tile();
        let tile_cols = k / 16;
        let mut streams_u32 = Vec::with_capacity(tile_cols * w_tile);
        for i in 0..(tile_cols * w_tile) {
            streams_u32.push(((i as u32).wrapping_mul(2654435761)) ^ 0x5a3c_1927);
        }
        let streams_bytes: Vec<u8> = streams_u32
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let s_row: Vec<f32> = (0..n).map(|r| 0.05 + 0.01 * r as f32).collect();
        let s_row_bytes: Vec<u8> = s_row.iter().flat_map(|v| v.to_le_bytes()).collect();
        let sign_bytes: Vec<u8> = (0..(k / 8)).map(|i| (0xA5u8).wrapping_add(i as u8 * 17)).collect();
        let unit = 0.035497755f32;

        let mut bf16_out = vec![0u8; n * k * 2];
        dequant_fitq2_packed_to_bf16(
            code,
            &streams_bytes,
            &s_row_bytes,
            Some(&sign_bytes),
            n,
            k,
            unit,
            128,
            &mut bf16_out,
        )
        .unwrap();

        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.13).sin()).collect();
        // 참조: x' = H_128 (D_in x), y_ref = W_q x'
        let mut x_rot = x.clone();
        apply_sign_bits(&mut x_rot, &sign_bytes);
        fwht_blocks_norm(&mut x_rot, 128);
        let q_mat = ds_core::fitq2_pack::decode_fq_matrix(code, &streams_u32, n, k).unwrap();
        let w_q = ds_core::fitq2_pack::dequant_fq_matrix(code, &q_mat, n, k, unit, &s_row).unwrap();
        let mut max_err = 0.0f32;
        for r in 0..n {
            let mut y_ref = 0.0f32;
            let mut y_got = 0.0f32;
            for c in 0..k {
                y_ref += w_q[r * k + c] * x_rot[c];
                let o = (r * k + c) * 2;
                let w_bf = bf16_to_f32(u16::from_le_bytes([bf16_out[o], bf16_out[o + 1]]));
                y_got += w_bf * x[c];
            }
            max_err = max_err.max((y_ref - y_got).abs());
        }
        assert!(max_err < 0.05, "FITQ2 packed 비전 역회전 오차 초과: {max_err}");
    }
}
