//! Qwen4-35B-A3B Zero-VRAM ViT 비전 인코더(Phase 3).
//!
//! `model.fitq`에 내장된 `model.visual.*` 333개 텐서(~428.5 MiB)의 파일 오프셋만 호스트에 인덱싱해
//! **상주 VRAM `+0 MiB`**를 유지한다. 이미지 요청 시에만 기존 `ChunkPrefill` 스크래치와 `CublasF16`을
//! 빌려 레이어별 On-Demand GPU 스트리밍(27층 ViT + 2×2 PatchMerger → `2048`차원 임베딩)을 수행한다.

use std::collections::HashMap;
use std::sync::Arc;
use ds_core::fitq2_pack::{Fitq2Pack, Fitq2Storage, FqCode};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::driver::{CudaDriver, CudaStream};
use crate::qwen4_cublas::CublasF16;
use crate::qwen4_fitq_ref::{decode_int8row_row, FitqFileRef};
use crate::qwen4_gpu_exec::{kargs, KMod};

/// Qwen4 비전 cubin 이름.
pub const QWEN4_VISION_STEM: &str = "qwen4_vision_sm86";
/// Qwen4 ViT 파라미터 상수(`config.json::vision_config` 100% 일치).
pub const Q4V_DEPTH: usize = 27;
pub const Q4V_HIDDEN: usize = 1152;
pub const Q4V_INTER: usize = 4304;
pub const Q4V_HEADS: usize = 16;
pub const Q4V_HD: usize = 72; // 1152 / 16
pub const Q4V_PATCH: usize = 16;
pub const Q4V_TPATCH: usize = 2;
pub const Q4V_MERGE: usize = 2;
pub const Q4V_FACTOR: usize = Q4V_PATCH * Q4V_MERGE; // 32
pub const Q4V_POS_SIDE: usize = 48; // sqrt(2304)
pub const Q4V_MERGER_IN: usize = Q4V_HIDDEN * Q4V_MERGE * Q4V_MERGE; // 4608
pub const Q4V_OUT_DIM: usize = 2048;
/// Qwen4 특수 토큰 ID(`config.json`).
pub const QWEN4_VISION_START_ID: u32 = 248053;
pub const QWEN4_VISION_END_ID: u32 = 248054;
pub const QWEN4_IMAGE_TOKEN_ID: u32 = 248056;
/// 기본 최대 이미지 LLM 토큰 수(1024 → 최대 4096 패치 = 1024×1024 해상도, 스크래치 ~210 MiB).
pub const Q4V_DEFAULT_MAX_TOKENS: usize = 1024;
/// 최소 픽셀(65,536 = 256×256 = 64 머지 토큰).
pub const Q4V_MIN_PIXELS: usize = 65_536;

/// 파일 내 단일 바이너리 파트 구간.
#[derive(Clone, Copy, Debug)]
struct FileSpan {
    abs_off: u64,
    len: usize,
}

/// `int8row` 호스트 텐서 메타.
#[derive(Clone, Copy, Debug)]
struct Int8RowSpec {
    rows: usize,
    cols: usize,
    scale: FileSpan,
    u8_data: FileSpan,
    fq6: Option<(FileSpan, u32, f32)>,
}

#[derive(Clone, Copy, Debug)]
struct BlockSpec {
    norm1_w: FileSpan,
    norm1_b: FileSpan,
    qkv_w: Int8RowSpec,
    qkv_b: FileSpan,
    proj_w: Int8RowSpec,
    proj_b: FileSpan,
    norm2_w: FileSpan,
    norm2_b: FileSpan,
    fc1_w: Int8RowSpec,
    fc1_b: FileSpan,
    fc2_w: Int8RowSpec,
    fc2_b: FileSpan,
}

/// `model.fitq` 내부 `model.visual.*` 메타 인덱스(VRAM 0 B, 호스트 복사 0 B).
pub struct Qwen4VisionIndex {
    fitq_path: PathBuf,
    patch_w: FileSpan, // BF16 [1152, 3, 2, 16, 16] = [1152, 1536]
    patch_b: FileSpan, // BF16 [1152]
    pos_embed: Int8RowSpec, // int8row [2304, 1152]
    blocks: Vec<BlockSpec>, // 27층
    merger_norm_w: FileSpan,
    merger_norm_b: FileSpan,
    merger_fc1_w: Int8RowSpec, // [4608, 4608]
    merger_fc1_b: FileSpan,
    merger_fc2_w: Int8RowSpec, // [2048, 4608]
    merger_fc2_b: FileSpan,
}

impl Qwen4VisionIndex {
    /// `model.fitq` 헤더에서 `model.visual.*` 333개 텐서가 모두 있으면 인덱스를 생성한다(없으면 `Ok(None)`).
    pub fn open(fitq_path: &Path) -> Result<Option<Self>, String> {
        let fref = FitqFileRef::open(fitq_path)?;
        let base = fref.payload_base();
        let has_any = fref.tensor_names().iter().any(|k| k.starts_with("model.visual."));
        if !has_any {
            return Ok(None);
        }
        let get_exact = |name: &str| -> Result<FileSpan, String> {
            let rec = fref.tensor(name).map_err(|_| format!("비전 텐서 누락: {name}"))?;
            let parts = rec.get("parts").and_then(|v| v.as_object()).ok_or_else(|| format!("{name}.parts 없음"))?;
            let arr = parts.get("data").and_then(|v| v.as_array()).ok_or_else(|| format!("{name}.data 없음"))?;
            let off = arr.first().and_then(|v| v.as_u64()).ok_or_else(|| format!("{name}.data[0]"))?;
            let len = arr.get(1).and_then(|v| v.as_u64()).ok_or_else(|| format!("{name}.data[1]"))? as usize;
            Ok(FileSpan { abs_off: base + off, len })
        };
        let get_i8 = |name: &str| -> Result<Int8RowSpec, String> {
            let rec = fref.tensor(name).map_err(|_| format!("비전 int8row 텐서 누락: {name}"))?;
            let shape = rec.get("shape").and_then(|v| v.as_array()).ok_or_else(|| format!("{name}.shape 없음"))?;
            let rows = shape.first().and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let cols = shape.get(1).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let parts = rec.get("parts").and_then(|v| v.as_object()).ok_or_else(|| format!("{name}.parts 없음"))?;
            let sc = parts.get("scale").and_then(|v| v.as_array()).ok_or_else(|| format!("{name}.scale 없음"))?;
            let u8p = parts.get("u8").and_then(|v| v.as_array()).ok_or_else(|| format!("{name}.u8 없음"))?;
            Ok(Int8RowSpec {
                fq6: None,
                rows,
                cols,
                scale: FileSpan {
                    abs_off: base + sc[0].as_u64().unwrap_or(0),
                    len: sc[1].as_u64().unwrap_or(0) as usize,
                },
                u8_data: FileSpan {
                    abs_off: base + u8p[0].as_u64().unwrap_or(0),
                    len: u8p[1].as_u64().unwrap_or(0) as usize,
                },
            })
        };

        Self::build(fitq_path, get_exact, get_i8)
    }

    fn build(fitq_path: &Path, get_exact: impl Fn(&str) -> Result<FileSpan, String>,
        get_i8: impl Fn(&str) -> Result<Int8RowSpec, String>) -> Result<Option<Self>, String> {
        let mut blocks = Vec::with_capacity(Q4V_DEPTH);
        for l in 0..Q4V_DEPTH {
            let p = format!("model.visual.blocks.{l}");
            blocks.push(BlockSpec {
                norm1_w: get_exact(&format!("{p}.norm1.weight"))?,
                norm1_b: get_exact(&format!("{p}.norm1.bias"))?,
                qkv_w: get_i8(&format!("{p}.attn.qkv.weight"))?,
                qkv_b: get_exact(&format!("{p}.attn.qkv.bias"))?,
                proj_w: get_i8(&format!("{p}.attn.proj.weight"))?,
                proj_b: get_exact(&format!("{p}.attn.proj.bias"))?,
                norm2_w: get_exact(&format!("{p}.norm2.weight"))?,
                norm2_b: get_exact(&format!("{p}.norm2.bias"))?,
                fc1_w: get_i8(&format!("{p}.mlp.linear_fc1.weight"))?,
                fc1_b: get_exact(&format!("{p}.mlp.linear_fc1.bias"))?,
                fc2_w: get_i8(&format!("{p}.mlp.linear_fc2.weight"))?,
                fc2_b: get_exact(&format!("{p}.mlp.linear_fc2.bias"))?,
            });
        }

        Ok(Some(Self {
            fitq_path: fitq_path.to_path_buf(),
            patch_w: get_exact("model.visual.patch_embed.proj.weight")?,
            patch_b: get_exact("model.visual.patch_embed.proj.bias")?,
            pos_embed: get_i8("model.visual.pos_embed.weight")?,
            blocks,
            merger_norm_w: get_exact("model.visual.merger.norm.weight")?,
            merger_norm_b: get_exact("model.visual.merger.norm.bias")?,
            merger_fc1_w: get_i8("model.visual.merger.linear_fc1.weight")?,
            merger_fc1_b: get_exact("model.visual.merger.linear_fc1.bias")?,
            merger_fc2_w: get_i8("model.visual.merger.linear_fc2.weight")?,
            merger_fc2_b: get_exact("model.visual.merger.linear_fc2.bias")?,
        }))
    }
}

/// 공식 `Qwen2VLImageProcessor.smart_resize` (`factor=32`, `min_pixels=65536`, `max_pixels=max_tokens*1024`).
/// 반환: `(target_width, target_height)` (모두 32의 배수).
pub fn qwen4_smart_resize(w: usize, h: usize, max_tokens: usize) -> Result<(usize, usize), String> {
    if w == 0 || h == 0 {
        return Err(format!("잘못된 이미지 크기 {w}x{h}"));
    }
    let ratio = (w.max(h) as f64) / (w.min(h) as f64);
    if ratio > 200.0 {
        return Err(format!("이미지 종횡비 초과({ratio:.1} > 200)"));
    }
    let factor = Q4V_FACTOR as f64;
    let max_pixels = (max_tokens.max(64) * Q4V_FACTOR * Q4V_FACTOR) as f64;
    let min_pixels = Q4V_MIN_PIXELS as f64;
    let mut h_bar = ((h as f64 / factor).round() * factor) as usize;
    let mut w_bar = ((w as f64 / factor).round() * factor) as usize;
    h_bar = h_bar.max(Q4V_FACTOR);
    w_bar = w_bar.max(Q4V_FACTOR);
    if (h_bar * w_bar) as f64 > max_pixels {
        let beta = ((h * w) as f64 / max_pixels).sqrt();
        h_bar = (((h as f64 / beta / factor).floor() * factor) as usize).max(Q4V_FACTOR);
        w_bar = (((w as f64 / beta / factor).floor() * factor) as usize).max(Q4V_FACTOR);
    } else if ((h_bar * w_bar) as f64) < min_pixels {
        let beta = (min_pixels / (h * w) as f64).sqrt();
        h_bar = (((h as f64 * beta / factor).ceil() * factor) as usize).max(Q4V_FACTOR);
        w_bar = (((w as f64 * beta / factor).ceil() * factor) as usize).max(Q4V_FACTOR);
    }
    // 안전 상한 재보장
    while (h_bar / Q4V_FACTOR) * (w_bar / Q4V_FACTOR) > max_tokens.max(64) {
        if h_bar >= w_bar && h_bar > Q4V_FACTOR {
            h_bar -= Q4V_FACTOR;
        } else if w_bar > Q4V_FACTOR {
            w_bar -= Q4V_FACTOR;
        } else {
            break;
        }
    }
    Ok((w_bar, h_bar))
}

/// RGB(`w × h × 3`, `w, h`는 32의 배수) → Qwen4 공식 패치 순서 `[S, 1536]` f32 및 `(grid_h, grid_w)`.
///
/// 공식 순서: `(grid_h/2, grid_w/2, merge_h=2, merge_w=2)` 블록 우선,
/// 각 패치 내부는 `(C=3, T=2, pH=16, pW=16)` (정지 이미지는 T=2 복제, 정규화 `(v/255 - 0.5)/0.5`).
pub fn qwen4_extract_patches(rgb: &[u8], w: usize, h: usize) -> Result<(Vec<f32>, usize, usize), String> {
    if w == 0 || h == 0 || w % Q4V_FACTOR != 0 || h % Q4V_FACTOR != 0 {
        return Err(format!("Qwen4 이미지는 {Q4V_FACTOR}의 배수여야 합니다: {w}x{h}"));
    }
    if rgb.len() != w * h * 3 {
        return Err(format!("RGB 바이트 길이 불일치: {} != {}", rgb.len(), w * h * 3));
    }
    let grid_h = h / Q4V_PATCH;
    let grid_w = w / Q4V_PATCH;
    let mh = grid_h / Q4V_MERGE;
    let mw = grid_w / Q4V_MERGE;
    let seq = grid_h * grid_w;
    let patch_dim = 3 * Q4V_TPATCH * Q4V_PATCH * Q4V_PATCH; // 1536
    let mut out = vec![0.0f32; seq * patch_dim];
    let mut p_idx = 0usize;
    for bh in 0..mh {
        for bw in 0..mw {
            for ih in 0..Q4V_MERGE {
                for iw in 0..Q4V_MERGE {
                    let y0 = (bh * Q4V_MERGE + ih) * Q4V_PATCH;
                    let x0 = (bw * Q4V_MERGE + iw) * Q4V_PATCH;
                    let dst = &mut out[p_idx * patch_dim..(p_idx + 1) * patch_dim];
                    for c in 0..3 {
                        for py in 0..Q4V_PATCH {
                            let row_off = (y0 + py) * w;
                            for px in 0..Q4V_PATCH {
                                let v = rgb[(row_off + x0 + px) * 3 + c] as f32 * (2.0 / 255.0) - 1.0;
                                // T=0, T=1 동일 프레임 복제: [c, t, py, px]
                                let base_t0 = ((c * 2) * Q4V_PATCH + py) * Q4V_PATCH + px;
                                let base_t1 = ((c * 2 + 1) * Q4V_PATCH + py) * Q4V_PATCH + px;
                                dst[base_t0] = v;
                                dst[base_t1] = v;
                            }
                        }
                    }
                    p_idx += 1;
                }
            }
        }
    }
    Ok((out, grid_h, grid_w))
}

/// 공식 `fast_pos_embed_interpolate` (48×48 양선형 보간 → `(mh, mw, 2, 2)` 순열, `[S, 1152]` f32).
fn compute_pos_embed_host(
    file: Option<&mut File>,
    fp16: Option<&[u8]>,
    spec: &Int8RowSpec,
    grid_h: usize,
    grid_w: usize,
) -> Result<Vec<f32>, String> {
    let mut sc_bytes = Vec::new();
    let mut u8_bytes = Vec::new();
    if let Some(file) = file {
        sc_bytes.resize(spec.scale.len, 0);
        u8_bytes.resize(spec.u8_data.len, 0);
        file.seek(SeekFrom::Start(spec.scale.abs_off)).map_err(|e| format!("pos_embed scale seek: {e}"))?;
        file.read_exact(&mut sc_bytes).map_err(|e| format!("pos_embed scale read: {e}"))?;
        file.seek(SeekFrom::Start(spec.u8_data.abs_off)).map_err(|e| format!("pos_embed u8 seek: {e}"))?;
        file.read_exact(&mut u8_bytes).map_err(|e| format!("pos_embed u8 read: {e}"))?;

    }
    // 필요한 행만 디코드(캐시)
    let mut row_cache: HashMap<usize, Vec<f32>> = HashMap::new();
    let side = Q4V_POS_SIDE;
    let h_idxs: Vec<f32> = (0..grid_h)
        .map(|i| if grid_h == 1 { 0.0 } else { (i as f32) * ((side - 1) as f32) / ((grid_h - 1) as f32) })
        .collect();
    let w_idxs: Vec<f32> = (0..grid_w)
        .map(|j| if grid_w == 1 { 0.0 } else { (j as f32) * ((side - 1) as f32) / ((grid_w - 1) as f32) })
        .collect();

    let mh = grid_h / Q4V_MERGE;
    let mw = grid_w / Q4V_MERGE;
    let mut out = vec![0.0f32; grid_h * grid_w * Q4V_HIDDEN];
    let mut p_idx = 0usize;
    for bh in 0..mh {
        for bw in 0..mw {
            for ih in 0..Q4V_MERGE {
                for iw in 0..Q4V_MERGE {
                    let hi = bh * Q4V_MERGE + ih;
                    let wi = bw * Q4V_MERGE + iw;
                    let hf = h_idxs[hi];
                    let wf = w_idxs[wi];
                    let h0 = (hf.floor() as usize).min(side - 1);
                    let w0 = (wf.floor() as usize).min(side - 1);
                    let h1 = (h0 + 1).min(side - 1);
                    let w1 = (w0 + 1).min(side - 1);
                    let dh = hf - h0 as f32;
                    let dw = wf - w0 as f32;
                    let ids = [h0 * side + w0, h0 * side + w1, h1 * side + w0, h1 * side + w1];
                    let ws = [(1.0 - dh) * (1.0 - dw), (1.0 - dh) * dw, dh * (1.0 - dw), dh * dw];
                    let dst = &mut out[p_idx * Q4V_HIDDEN..(p_idx + 1) * Q4V_HIDDEN];
                    for (id, wt) in ids.into_iter().zip(ws) {
                        let r = row_cache.entry(id).or_insert_with(|| {
                            if let Some(data) = fp16 {
                                let off = id * spec.cols * 2;
                                return data[off..off + spec.cols * 2].chunks_exact(2)
                                    .map(|v| crate::ops_ref::f16_to_f32(u16::from_le_bytes([v[0],v[1]]))).collect();
                            }
                            let mut row = vec![0.0f32; spec.cols];
                            let scale = crate::ops_ref::f16_to_f32(u16::from_le_bytes([
                                sc_bytes[2 * id],
                                sc_bytes[2 * id + 1],
                            ]));
                            decode_int8row_row(
                                &u8_bytes[id * spec.cols..(id + 1) * spec.cols],
                                scale,
                                &mut row,
                            );
                            row
                        });
                        for d in 0..Q4V_HIDDEN {
                            dst[d] += r[d] * wt;
                        }
                    }
                    p_idx += 1;
                }
            }
        }
    }
    Ok(out)
}

/// 공식 `rot_pos_emb` (`theta=10000.0`, `dim = hd/2 = 36`, 각 축 18주파수 → `cos/sin [S, 36]`).
fn compute_vision_rope_host(grid_h: usize, grid_w: usize) -> (Vec<f32>, Vec<f32>) {
    let dim = Q4V_HD / 2; // 36
    let half = dim / 2; // 18
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / 10000.0_f64.powf((2 * i) as f64 / dim as f64))
        .collect();
    let seq = grid_h * grid_w;
    let mut cos_v = vec![0.0f32; seq * dim];
    let mut sin_v = vec![0.0f32; seq * dim];
    let mh = grid_h / Q4V_MERGE;
    let mw = grid_w / Q4V_MERGE;
    let mut p_idx = 0usize;
    for bh in 0..mh {
        for bw in 0..mw {
            for ih in 0..Q4V_MERGE {
                for iw in 0..Q4V_MERGE {
                    let r = (bh * Q4V_MERGE + ih) as f64;
                    let c = (bw * Q4V_MERGE + iw) as f64;
                    let base = p_idx * dim;
                    for i in 0..half {
                        let ar = r * inv_freq[i];
                        cos_v[base + i] = ar.cos() as f32;
                        sin_v[base + i] = ar.sin() as f32;
                        let ac = c * inv_freq[i];
                        cos_v[base + half + i] = ac.cos() as f32;
                        sin_v[base + half + i] = ac.sin() as f32;
                    }
                    p_idx += 1;
                }
            }
        }
    }
    (cos_v, sin_v)
}

/// 빌려 쓸 수 있는 디바이스 스크래치 슬라이스 묶음(추가 VRAM 할당 0 B).
#[derive(Clone, Copy, Debug)]
pub struct VisionScratchPool {
    /// 기본 대형 영역(≥ 160 MiB 권장: `hidden`, `norm_f16`, `tmp_f32`, `Q/K/V`, `cos/sin`).
    pub act_ptr: u64,
    pub act_bytes: usize,
    /// 가중치 스테이징 영역(≥ 64 MiB 권장: `w_u8`, `w_scale`, `w_f16`, `norm/bias`).
    pub w_ptr: u64,
    pub w_bytes: usize,
}

impl VisionScratchPool {
    /// 이 스크래치 풀로 수용 가능한 최대 이미지 LLM 토큰 수(64..=1024).
    pub fn max_image_tokens(&self) -> usize {
        if self.w_bytes < 64 * 1024 * 1024 {
            return 0;
        }
        // 패치 S개당 필요한 act 바이트:
        // hidden(S*1152*4) + norm_f16(S*4304*2) + tmp_f32(S*4304*4) + QKV(3*S*1152*2) + cos/sin(2*S*36*4)
        // = S * (4608 + 8608 + 17216 + 6912 + 288) = S * 37,632 B (+ 여유 4 MiB)
        let avail = self.act_bytes.saturating_sub(4 * 1024 * 1024);
        let max_patches = avail / 37_632;
        (max_patches / 4).min(Q4V_DEFAULT_MAX_TOKENS)
    }
}

/// Zero-VRAM Qwen4 ViT GPU 스트리밍 실행기(상주 VRAM 0 B).
pub struct Qwen4VisionExec<'d> {
    drv: &'d CudaDriver,
    k: KMod<'d>,
    index: Qwen4VisionIndex,
    v2: Option<VisionV2<'d>>,
}

struct VisionV2<'d> {
    pack: Arc<Fitq2Pack>,
    // v2의 FileSpan.abs_off는 단일 파일 오프셋 대신 mmap 파트 색인이다.
    parts: Vec<(String, &'static str)>,
    k: KMod<'d>,
}

impl<'d> Qwen4VisionExec<'d> {
    /// `model.fitq`에 `model.visual.*`가 있으면 실행기를 생성한다(상주 VRAM 0 B).
    pub fn new(drv: &'d CudaDriver, fitq_path: &Path) -> Result<Option<Self>, String> {
        let Some(index) = Qwen4VisionIndex::open(fitq_path)? else {
            return Ok(None);
        };
        let k = KMod::load(drv, QWEN4_VISION_STEM)?;
        Ok(Some(Self { drv, k, index, v2: None }))
    }

    pub fn new_v2(drv: &'d CudaDriver, pack: Arc<Fitq2Pack>) -> Result<Option<Self>, String> {
        if !pack.manifest().tensors.values().any(|t| t.role == "vision") {
            return Ok(None);
        }
        let parts = std::cell::RefCell::new(Vec::new());
        let span = |name: &str, part: &'static str| -> Result<FileSpan, String> {
            let len = pack.part_bytes(name, part).map_err(|e| e.to_string())?.len();
            let mut refs = parts.borrow_mut();
            let abs_off = refs.len() as u64;
            refs.push((name.to_owned(), part));
            Ok(FileSpan { abs_off, len })
        };
        let exact = |name: &str| {
            let spec = pack.tensor(name).ok_or_else(|| format!("{name} 누락"))?;
            if !matches!(&spec.storage, Fitq2Storage::Exact { dtype } if dtype == "BF16") {
                return Err(format!("{name}: 비전 BF16 계약 위반"));
            }
            let s = span(name, "data")?;
            let expected = if name.ends_with("patch_embed.proj.weight") {
                1152 * 1536
            } else if name.ends_with("attn.qkv.bias") {
                3456
            } else if name.ends_with("merger.linear_fc1.bias") {
                4608
            } else if name.ends_with("merger.linear_fc2.bias") {
                2048
            } else if name.ends_with("mlp.linear_fc1.bias") {
                4304
            } else {
                1152
            };
            if s.len != 2 * expected {
                return Err(format!("{name}: 비전 텐서 크기 불일치"));
            }
            Ok(s)
        };
        let linear = |name: &str| {
            let spec = pack.tensor(name).ok_or_else(|| format!("{name} 누락"))?;
            let Fitq2Storage::Packed {
                code: FqCode::Fq6,
                unit,
                rot_in,
                rot_out: 1,
                sign_in: Some(sign),
                ..
            } = &spec.storage
            else {
                return Err(format!("{name}: 비전 fq6 계약 위반"));
            };
            let (rows, cols) = if name.ends_with("pos_embed.weight") {
                (2304, 1152)
            } else if name.ends_with("attn.qkv.weight") {
                (3456, 1152)
            } else if name.ends_with("mlp.linear_fc1.weight") {
                (4304, 1152)
            } else if name.ends_with("mlp.linear_fc2.weight") {
                (1152, 4304)
            } else if name.ends_with("merger.linear_fc1.weight") {
                (4608, 4608)
            } else if name.ends_with("merger.linear_fc2.weight") {
                (2048, 4608)
            } else {
                (1152, 1152)
            };
            if spec.shape != [rows as u64, cols as u64] || *rot_in != if cols == 4304 { 16 } else { 128 } {
                return Err(format!("{name}: 비전 차원/회전 불일치"));
            }
            Ok(Int8RowSpec {
                rows,
                cols,
                scale: span(name, "s_row")?,
                u8_data: span(name, "streams")?,
                fq6: Some((span(sign, "bits")?, *rot_in as u32, *unit)),
            })
        };
        let index = Qwen4VisionIndex::build(pack.dir(), exact, linear)?.ok_or("비전 인덱스 누락")?;
        let k = KMod::load(drv, QWEN4_VISION_STEM)?;
        let v2 = VisionV2 {
            pack,
            parts: parts.into_inner(),
            k: KMod::load(drv, "fitq2_sm86")?,
        };
        Ok(Some(Self {
            drv,
            k,
            index,
            v2: Some(v2),
        }))
    }

    /// 이미지 1장(32배수 RGB)을 Zero-VRAM 스트리밍으로 인코딩 → `(llm_tokens_h, llm_tokens_w, embeds[N*2048])`.
    pub fn encode_image(
        &self,
        stream: &CudaStream<'d>,
        cb: &CublasF16,
        pool: VisionScratchPool,
        rgb: &[u8],
        w: usize,
        h: usize,
    ) -> Result<(usize, usize, Vec<f32>), String> {
        let (patches, grid_h, grid_w) = qwen4_extract_patches(rgb, w, h)?;
        let s = grid_h * grid_w;
        let max_toks = pool.max_image_tokens();
        if s / 4 > max_toks {
            return Err(format!(
                "이미지 토큰 수({})가 스크래치 상한({})을 초과합니다",
                s / 4,
                max_toks
            ));
        }
        let mut file = if self.v2.is_some() { None } else {
            Some(File::open(&self.index.fitq_path).map_err(|e| format!("비전 fitq 열기 실패: {e}"))?)
        };
        let (cos_h, sin_h) = compute_vision_rope_host(grid_h, grid_w);

        // ── 활성화 스크래치 슬라이싱 (256B 정렬, 추가 VRAM 0 B) ──
        let align256 = |n: usize| (n + 255) & !255;
        let mut off = 0usize;
        let mut alloc_act = |bytes: usize| -> Result<u64, String> {
            let p = pool.act_ptr + off as u64;
            off += align256(bytes);
            if off > pool.act_bytes {
                return Err(format!("비전 활성화 스크래치 초과: {off} > {}", pool.act_bytes));
            }
            Ok(p)
        };
        let hidden_d = alloc_act(s * Q4V_HIDDEN * 4)?;
        let norm_f16_d = alloc_act((s * Q4V_INTER).max(s * 1536) * 2)?;
        let tmp_f32_d = alloc_act((s * Q4V_INTER).max(s * Q4V_HIDDEN).max((s / 4) * Q4V_MERGER_IN) * 4)?;
        let qkv_size = Q4V_HEADS * s * Q4V_HD * 2;
        let q_d = alloc_act(qkv_size)?;
        let k_d = alloc_act(qkv_size)?;
        let v_d = alloc_act(qkv_size)?;
        let cos_d = alloc_act(s * (Q4V_HD / 2) * 4)?;
        let sin_d = alloc_act(s * (Q4V_HD / 2) * 4)?;

        // ── 가중치 스테이징 스크래치 슬라이싱 (64 MiB 풀 재사용) ──
        let mut woff = 0usize;
        let mut alloc_w = |bytes: usize| -> Result<u64, String> {
            let p = pool.w_ptr + woff as u64;
            woff += align256(bytes);
            if woff > pool.w_bytes {
                return Err(format!("비전 가중치 스크래치 초과: {woff} > {}", pool.w_bytes));
            }
            Ok(p)
        };
        let wf16_d = alloc_w(Q4V_MERGER_IN * Q4V_MERGER_IN * 2)?; // 40.5 MiB (최대 [4608,4608] f16)
        let wu8_d = alloc_w(Q4V_MERGER_IN * Q4V_MERGER_IN)?; // 20.25 MiB (최대 [4608,4608] u8)
        let wsc_d = alloc_w(Q4V_MERGER_IN * 4)?;
        let sign_d = alloc_w(Q4V_MERGER_IN / 8)?;
        let wb1_d = alloc_w(Q4V_MERGER_IN * 2)?; // 9 KiB (bias / norm_w)
        let wb2_d = alloc_w(Q4V_MERGER_IN * 2)?; // 9 KiB (norm_b)

        let mut hbuf: Vec<u8> = Vec::with_capacity(Q4V_MERGER_IN * Q4V_MERGER_IN);
        let read_to_gpu = |f: &mut Option<File>, span: FileSpan, dst: u64, buf: &mut Vec<u8>| -> Result<(), String> {
            if let Some(src) = &self.v2 {
                let (name, part) = &src.parts[span.abs_off as usize];
                let data = src.pack.part_bytes(name,part).map_err(|e|e.to_string())?;
                return self.drv.memcpy_h2d_async_at(dst,data,stream).map_err(|e|e.to_string());
            }
            let f = f.as_mut().ok_or("비전 파일 없음")?;
            buf.resize(span.len, 0);
            f.seek(SeekFrom::Start(span.abs_off)).map_err(|e| format!("vision seek: {e}"))?;
            f.read_exact(buf).map_err(|e| format!("vision read: {e}"))?;
            self.drv
                .memcpy_h2d_async_at(dst, buf.as_slice(), stream)
                .map_err(|e| format!("vision h2d: {e}"))?;
            stream.synchronize().map_err(|e| format!("vision sync: {e}"))
        };

        let load_linear_as_f16 = |f: &mut Option<File>, spec: Int8RowSpec, buf: &mut Vec<u8>| -> Result<(), String> {
            read_to_gpu(f, spec.scale, wsc_d, buf)?;
            if let Some((sign,rot,unit)) = spec.fq6 {
                let km = &self.v2.as_ref().ok_or("비전 FITQ2 누락")?.k;
                read_to_gpu(f, sign, sign_d, buf)?;
                // FP16 목적지를 압축 스트림의 임시 저장소로 먼저 사용한다.
                read_to_gpu(f, spec.u8_data, wf16_d, buf)?;
                let (n,k,id) = (spec.rows as u32, spec.cols as u32, FqCode::Fq6.code_id());
                let mut p = kargs![wf16_d,wu8_d,n,k,id];
                unsafe { km.launch("fitq2_unpack_s8_kernel",[n.div_ceil(64),k.div_ceil(32),1],128,0,stream,&mut p)? };
                let mut p = kargs![wu8_d,wsc_d,sign_d,wf16_d,k,rot,unit];
                return unsafe { km.launch("fitq2_q4_vision_f16_kernel",[k.div_ceil(128),n,1],32,0,stream,&mut p) };
            }
            read_to_gpu(f, spec.u8_data, wu8_d, buf)?;
            let (n, k) = (spec.rows as i32, spec.cols as i32);
            let mut p = kargs![wu8_d, wsc_d, wf16_d, n, k];
            let gx = (spec.rows * spec.cols).div_ceil(256) as u32;
            unsafe { self.k.launch("q4v_dequant_int8row_f16", [gx, 1, 1], 256, 0, stream, &mut p) }
        };

        let pos = &self.index.pos_embed;
        let pos_emb = if self.v2.is_some() {
            load_linear_as_f16(&mut file, *pos, &mut hbuf)?;
            hbuf.resize(pos.rows * pos.cols * 2, 0);
            self.drv.memcpy_d2h_async_at(&mut hbuf,wf16_d,stream).map_err(|e|e.to_string())?;
            stream.synchronize().map_err(|e|e.to_string())?;
            compute_pos_embed_host(None, Some(&hbuf), pos, grid_h, grid_w)?
        } else {
            compute_pos_embed_host(file.as_mut(), None, pos, grid_h, grid_w)?
        };

        let f32_bytes = |sl: &[f32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(sl.as_ptr().cast::<u8>(), sl.len() * 4) }
        };

        // 0) cos/sin 업로드
        self.drv.memcpy_h2d_async_at(cos_d, f32_bytes(&cos_h), stream).map_err(|e| e.to_string())?;
        self.drv.memcpy_h2d_async_at(sin_d, f32_bytes(&sin_h), stream).map_err(|e| e.to_string())?;
        stream.synchronize().map_err(|e| e.to_string())?;

        // 1) PatchEmbed: patches [S, 1536] f32 → f16 × patch_w [1152, 1536] bf16→f16 → hidden [S, 1152] f32
        self.drv.memcpy_h2d_async_at(tmp_f32_d, f32_bytes(&patches), stream).map_err(|e| e.to_string())?;
        stream.synchronize().map_err(|e| e.to_string())?;
        let n_pix = (s * 1536) as i32;
        let mut p = kargs![tmp_f32_d, norm_f16_d, n_pix];
        unsafe { self.k.launch("q4v_f32_to_f16", [(s * 1536).div_ceil(256) as u32, 1, 1], 256, 0, stream, &mut p)? };
        read_to_gpu(&mut file, self.index.patch_w, wu8_d, &mut hbuf)?;
        let n_pw = (Q4V_HIDDEN * 1536) as i32;
        let mut p = kargs![wu8_d, wf16_d, n_pw];
        unsafe { self.k.launch("q4v_bf16_to_f16", [(Q4V_HIDDEN * 1536).div_ceil(256) as u32, 1, 1], 256, 0, stream, &mut p)? };
        unsafe { cb.gemm_f16_nt(s, Q4V_HIDDEN, 1536, norm_f16_d, wf16_d, hidden_d, 0.0, stream.handle())? };
        // + bias + pos_emb
        read_to_gpu(&mut file, self.index.patch_b, wb1_d, &mut hbuf)?;
        self.drv.memcpy_h2d_async_at(tmp_f32_d, f32_bytes(&pos_emb), stream).map_err(|e| e.to_string())?;
        stream.synchronize().map_err(|e| e.to_string())?;
        let (si, di) = (s as i32, Q4V_HIDDEN as i32);
        let mut p = kargs![hidden_d, wb1_d, tmp_f32_d, si, di];
        unsafe { self.k.launch("q4v_add_bias_pos_f32", [(s * Q4V_HIDDEN).div_ceil(256) as u32, 1, 1], 256, 0, stream, &mut p)? };

        // 2) 27층 ViT 블록 On-Demand 스트리밍
        for blk in &self.index.blocks {
            // (a) norm1 → norm_f16_d [S, 1152]
            read_to_gpu(&mut file, blk.norm1_w, wb1_d, &mut hbuf)?;
            read_to_gpu(&mut file, blk.norm1_b, wb2_d, &mut hbuf)?;
            let mut p = kargs![hidden_d, wb1_d, wb2_d, norm_f16_d, di];
            unsafe { self.k.launch("q4v_layernorm_f16", [s as u32, 1, 1], 256, 0, stream, &mut p)? };

            // (b) QKV GEMM → tmp_f32_d [S, 3456]
            load_linear_as_f16(&mut file, blk.qkv_w, &mut hbuf)?;
            unsafe { cb.gemm_f16_nt(s, Q4V_HIDDEN * 3, Q4V_HIDDEN, norm_f16_d, wf16_d, tmp_f32_d, 0.0, stream.handle())? };

            // (c) QKV bias + 2D RoPE → Q, K, V [16, S, 72] f16
            read_to_gpu(&mut file, blk.qkv_b, wb1_d, &mut hbuf)?;
            let mut p = kargs![tmp_f32_d, wb1_d, cos_d, sin_d, q_d, k_d, v_d, si];
            unsafe { self.k.launch("q4v_qkv_rope_f16", [Q4V_HEADS as u32, s as u32, 1], 64, 0, stream, &mut p)? };

            // (d) Full bidirectional Attention → norm_f16_d [S, 1152] f16
            let mut p = kargs![q_d, k_d, v_d, norm_f16_d, si];
            unsafe { self.k.launch("q4v_attn_hd72_f16", [Q4V_HEADS as u32, s as u32, 1], 128, 0, stream, &mut p)? };

            // (e) Attn proj → tmp_f32_d [S, 1152], hidden += tmp + proj_b
            load_linear_as_f16(&mut file, blk.proj_w, &mut hbuf)?;
            unsafe { cb.gemm_f16_nt(s, Q4V_HIDDEN, Q4V_HIDDEN, norm_f16_d, wf16_d, tmp_f32_d, 0.0, stream.handle())? };
            read_to_gpu(&mut file, blk.proj_b, wb1_d, &mut hbuf)?;
            let one = 1i32;
            let mut p = kargs![hidden_d, tmp_f32_d, wb1_d, si, di, one];
            unsafe { self.k.launch("q4v_res_add_bias_f32", [(s * Q4V_HIDDEN).div_ceil(256) as u32, 1, 1], 256, 0, stream, &mut p)? };

            // (f) norm2 → norm_f16_d [S, 1152]
            read_to_gpu(&mut file, blk.norm2_w, wb1_d, &mut hbuf)?;
            read_to_gpu(&mut file, blk.norm2_b, wb2_d, &mut hbuf)?;
            let mut p = kargs![hidden_d, wb1_d, wb2_d, norm_f16_d, di];
            unsafe { self.k.launch("q4v_layernorm_f16", [s as u32, 1, 1], 256, 0, stream, &mut p)? };

            // (g) MLP fc1 → tmp_f32_d [S, 4304] → bias + gelu_pytorch_tanh → norm_f16_d [S, 4304]
            load_linear_as_f16(&mut file, blk.fc1_w, &mut hbuf)?;
            unsafe { cb.gemm_f16_nt(s, Q4V_INTER, Q4V_HIDDEN, norm_f16_d, wf16_d, tmp_f32_d, 0.0, stream.handle())? };
            read_to_gpu(&mut file, blk.fc1_b, wb1_d, &mut hbuf)?;
            let (inter_i, mode_tanh) = (Q4V_INTER as i32, 0i32);
            let mut p = kargs![tmp_f32_d, wb1_d, norm_f16_d, si, inter_i, mode_tanh];
            unsafe { self.k.launch("q4v_bias_gelu_f16", [(s * Q4V_INTER).div_ceil(256) as u32, 1, 1], 256, 0, stream, &mut p)? };

            // (h) MLP fc2 → tmp_f32_d [S, 1152], hidden += tmp + fc2_b
            load_linear_as_f16(&mut file, blk.fc2_w, &mut hbuf)?;
            unsafe { cb.gemm_f16_nt(s, Q4V_HIDDEN, Q4V_INTER, norm_f16_d, wf16_d, tmp_f32_d, 0.0, stream.handle())? };
            read_to_gpu(&mut file, blk.fc2_b, wb1_d, &mut hbuf)?;
            let mut p = kargs![hidden_d, tmp_f32_d, wb1_d, si, di, one];
            unsafe { self.k.launch("q4v_res_add_bias_f32", [(s * Q4V_HIDDEN).div_ceil(256) as u32, 1, 1], 256, 0, stream, &mut p)? };
        }

        // 3) PatchMerger (use_postshuffle_norm=false): norm [S, 1152] → view [S/4, 4608] → fc1 + exact GELU → fc2 [S/4, 2048]
        read_to_gpu(&mut file, self.index.merger_norm_w, wb1_d, &mut hbuf)?;
        read_to_gpu(&mut file, self.index.merger_norm_b, wb2_d, &mut hbuf)?;
        let mut p = kargs![hidden_d, wb1_d, wb2_d, norm_f16_d, di];
        unsafe { self.k.launch("q4v_layernorm_f16", [s as u32, 1, 1], 256, 0, stream, &mut p)? };

        let sm = s / 4; // 머지된 LLM 이미지 토큰 수
        load_linear_as_f16(&mut file, self.index.merger_fc1_w, &mut hbuf)?;
        unsafe { cb.gemm_f16_nt(sm, Q4V_MERGER_IN, Q4V_MERGER_IN, norm_f16_d, wf16_d, tmp_f32_d, 0.0, stream.handle())? };
        read_to_gpu(&mut file, self.index.merger_fc1_b, wb1_d, &mut hbuf)?;
        let (smi, mi_i, mode_erf) = (sm as i32, Q4V_MERGER_IN as i32, 1i32);
        let mut p = kargs![tmp_f32_d, wb1_d, norm_f16_d, smi, mi_i, mode_erf];
        unsafe { self.k.launch("q4v_bias_gelu_f16", [(sm * Q4V_MERGER_IN).div_ceil(256) as u32, 1, 1], 256, 0, stream, &mut p)? };

        load_linear_as_f16(&mut file, self.index.merger_fc2_w, &mut hbuf)?;
        unsafe { cb.gemm_f16_nt(sm, Q4V_OUT_DIM, Q4V_MERGER_IN, norm_f16_d, wf16_d, tmp_f32_d, 0.0, stream.handle())? };
        read_to_gpu(&mut file, self.index.merger_fc2_b, wb1_d, &mut hbuf)?;
        let (out_i, zero) = (Q4V_OUT_DIM as i32, 0i32);
        let mut p = kargs![hidden_d, tmp_f32_d, wb1_d, smi, out_i, zero];
        unsafe { self.k.launch("q4v_res_add_bias_f32", [(sm * Q4V_OUT_DIM).div_ceil(256) as u32, 1, 1], 256, 0, stream, &mut p)? };

        // 4) 최종 임베딩 [sm, 2048] f32 호스트 복사
        let mut out = vec![0.0f32; sm * Q4V_OUT_DIM];
        let out_bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), out.len() * 4) };
        self.drv.memcpy_d2h_async_at(out_bytes, hidden_d, stream).map_err(|e| e.to_string())?;
        stream.synchronize().map_err(|e| e.to_string())?;
        Ok((grid_h / Q4V_MERGE, grid_w / Q4V_MERGE, out))
    }
}

/// 3D M-RoPE 위치 인덱스 계산(`modeling_qwen3_5_moe.py::get_rope_index` 100% 일치).
///
/// 입력: 확장된 프롬프트 토큰열(`tokens`, 각 이미지마다 `llm_h * llm_w`개의 `QWEN4_IMAGE_TOKEN_ID` 포함)
/// 및 이미지별 `(llm_h, llm_w)` 그리드 목록.
/// 반환: `(mrope_pos: Vec<[i32; 3]>, mrope_delta: i32)`.
pub fn qwen4_build_mrope_positions(
    tokens: &[u32],
    image_grids: &[(usize, usize)],
) -> Result<(Vec<[i32; 3]>, i32), String> {
    let mut pos = Vec::with_capacity(tokens.len());
    let mut cur: i32 = 0;
    let mut img_idx = 0usize;
    let mut i = 0usize;
    while i < tokens.len() {
        if tokens[i] == QWEN4_IMAGE_TOKEN_ID {
            let &(lh, lw) = image_grids
                .get(img_idx)
                .ok_or_else(|| format!("M-RoPE 이미지 그리드 부족: idx={img_idx}"))?;
            let n = lh * lw;
            if i + n > tokens.len() || tokens[i..i + n].iter().any(|&t| t != QWEN4_IMAGE_TOKEN_ID) {
                return Err(format!("이미지 토큰 연속 길이 불일치: pos={i}, 기대={n}"));
            }
            for iy in 0..lh {
                for ix in 0..lw {
                    pos.push([cur, cur + iy as i32, cur + ix as i32]);
                }
            }
            cur += lh.max(lw) as i32;
            img_idx += 1;
            i += n;
        } else {
            pos.push([cur, cur, cur]);
            cur += 1;
            i += 1;
        }
    }
    if img_idx != image_grids.len() {
        return Err(format!("미소비 이미지 그리드: {img_idx} != {}", image_grids.len()));
    }
    let delta = cur - tokens.len() as i32;
    Ok((pos, delta))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_produces_32_multiples_within_budget() {
        let (w, h) = qwen4_smart_resize(1920, 1080, 1024).unwrap();
        assert_eq!(w % 32, 0);
        assert_eq!(h % 32, 0);
        assert!((w / 32) * (h / 32) <= 1024);
        assert!(w * h >= Q4V_MIN_PIXELS);

        let (w2, h2) = qwen4_smart_resize(64, 64, 1024).unwrap();
        assert_eq!(w2 % 32, 0);
        assert_eq!(h2 % 32, 0);
        assert!(w2 * h2 >= Q4V_MIN_PIXELS);
    }

    #[test]
    fn mrope_positions_match_hf_get_rope_index() {
        // [text, text, vision_start, img×6 (2×3), vision_end, text]
        let tokens = vec![10, 11, QWEN4_VISION_START_ID, QWEN4_IMAGE_TOKEN_ID, QWEN4_IMAGE_TOKEN_ID,
            QWEN4_IMAGE_TOKEN_ID, QWEN4_IMAGE_TOKEN_ID, QWEN4_IMAGE_TOKEN_ID, QWEN4_IMAGE_TOKEN_ID,
            QWEN4_VISION_END_ID, 20];
        let (pos, delta) = qwen4_build_mrope_positions(&tokens, &[(2, 3)]).unwrap();
        assert_eq!(pos.len(), tokens.len());
        assert_eq!(pos[0], [0, 0, 0]);
        assert_eq!(pos[2], [2, 2, 2]); // vision_start
        // image start p0 = 3, grid (2, 3) → max(2,3)=3 → next = 6
        assert_eq!(pos[3], [3, 3, 3]); // (0,0)
        assert_eq!(pos[5], [3, 3, 5]); // (0,2)
        assert_eq!(pos[6], [3, 4, 3]); // (1,0)
        assert_eq!(pos[8], [3, 4, 5]); // (1,2)
        assert_eq!(pos[9], [6, 6, 6]); // vision_end
        assert_eq!(pos[10], [7, 7, 7]); // text
        assert_eq!(delta, 8 - 11); // -3
    }
}
