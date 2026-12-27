//! Hy4.1-flash Zero-VRAM SigLIP2 비전 인코더(`vit.*` 441 exact BF16 텐서, FITQ2 `shard 1`).
//!
//! 수식 기준은 공식 `transformers/models/hy_v4_vl/modeling_hy_v4_vl.py::HYV4VLVisionModel`이다.
//!
//! 1. PatchEmbed: `Conv2d(3→1152, k=16, s=16, bias)` = 패치 `[S, 768]` × `W[1152, 768]ᵀ` + bias.
//! 2. 위치 임베딩: `position_embedding.weight[1:]`(`128×128`) → `F.interpolate(scale_factor=((h+0.1)/128,
//!    (w+0.1)/128), bilinear, align_corners=False)` → `[S, 1152]` 래스터 순서로 가산.
//!    공식 비전 타워에는 **RoPE가 없다**(`rope_2d_theta`는 config 잔재, 모델 코드에서 미사용).
//! 3. 27층 pre-LN 블록: `LayerNorm(eps=1e-5)` → q/k/v(+bias) → 16헤드 `hd=72` 비인과 SDPA(`1/√72`) →
//!    o_proj(+bias) 잔차 → `LayerNorm` → fc1(+bias) → exact GELU(erf) → fc2(+bias) 잔차.
//! 4. PatchMerger(`vit.perceive.*`): `RMSNorm(eps=1e-5)` → `Conv2d(1152→4608, k=2, s=2)` → GELU(erf) →
//!    `Conv2d(4608→3072, k=1)` → 행마다 끝에 `image_newline[3072]` 1개 삽입 →
//!    `num_tokens = (gh/2) × (gw/2 + 1)`.
//!
//! 상주 VRAM `+0 B`: [`Hy41VisionEncoder::index_only`]는 `shard 1` mmap + 메타 검증만 수행한다.
//! [`Hy41VisionEncoder::encode_image`]는 호출 동안에만 cubin 모듈(`qwen4_vision_sm86` 공용 커널)·cuBLAS 핸들·
//! 활성화/단일 층 가중치 스테이징 버퍼를 RAII로 잡고, 반환 시 모두 해제한다.
//! 가중치는 mmap 제로카피 슬라이스를 텐서 단위로 H2D 스트리밍(BF16 → FP16 변환 후 cuBLAS FP16·FP32 누산)한다.
//!
//! 수치 메모: 재사용 커널 `q4v_layernorm_f16`의 eps는 `1e-6`(공식 `1e-5`)이며, ViT 은닉 분산(≫1e-3)에서
//! 상대 오차 ~1e-6 수준이라 골든 정합(`cos ≥ 0.999`)에 영향이 없다(실측은 `#[ignore]` 골든 테스트).

use std::path::Path;

use ds_core::fitq2_pack::{Fitq2Pack, Fitq2Storage};

use crate::cubin_registry::embedded_cubin;
use crate::driver::{CudaDriver, CudaFunc, CudaStream, DeviceBuf};
use crate::ops_ref::bf16_to_f32;
use crate::qwen4_cublas::CublasF16;
use crate::qwen4_gpu_exec::kargs;
use crate::qwen4_vision::QWEN4_VISION_STEM;

/// `vit.*` 텐서가 들어 있는 FITQ2 샤드 인덱스(`fitq_manifest.json::tensors[*].shard`).
pub const HY41V_SHARD: usize = 1;
/// `vit.*` 텐서 총수(임베딩 3 + 27층×16 + perceive 6).
pub const HY41V_TENSOR_COUNT: usize = 441;
pub const HY41V_DEPTH: usize = 27;
pub const HY41V_HIDDEN: usize = 1152;
pub const HY41V_INTER: usize = 4304;
pub const HY41V_HEADS: usize = 16;
pub const HY41V_HD: usize = 72;
pub const HY41V_PATCH: usize = 16;
pub const HY41V_MERGE: usize = 2;
/// `patch_size × merge_size`(smart_resize factor).
pub const HY41V_FACTOR: usize = HY41V_PATCH * HY41V_MERGE;
/// 패치 벡터 차원 `C=3 × 16 × 16`(temporal_patch_size=1).
pub const HY41V_PATCH_DIM: usize = 3 * HY41V_PATCH * HY41V_PATCH;
/// 위치 임베딩 격자 한 변(`max_image_size 2048 / 16`).
pub const HY41V_POS_EDGE: usize = 128;
/// `position_embedding` 행 수(`128² + 1`, 0행은 cls 미사용).
pub const HY41V_POS_ROWS: usize = HY41V_POS_EDGE * HY41V_POS_EDGE + 1;
/// PatchMerger conv 입력 차원(`1152 × 2 × 2`).
pub const HY41V_MERGE_IN: usize = HY41V_HIDDEN * HY41V_MERGE * HY41V_MERGE;
/// 텍스트 주입 임베딩 차원(`out_hidden_size`).
pub const HY41V_OUT_DIM: usize = 3072;
/// `rms_norm_eps`(= `layer_norm_eps`, config attribute_map).
pub const HY41V_NORM_EPS: f32 = 1e-5;
/// `processor_config.json::image_processor`.
pub const HY41V_MIN_PIXELS: usize = 4096;
pub const HY41V_MAX_PIXELS: usize = 4_194_304;
pub const HY41V_IMAGE_MEAN: f32 = 0.5;
pub const HY41V_IMAGE_STD: f32 = 0.5;
const RESCALE: f32 = 0.003_921_568_627_450_98;

/// 전처리된 이미지(래스터 순서 패치, 공식 `HYV4VLImageProcessor.patchify` 1:1).
#[derive(Clone, Debug)]
pub struct Hy41ImageGrid {
    /// `[grid_h × grid_w, 768]` f32, 각 패치 내부는 `(C, pH, pW)`, 값은 `(v/255 - 0.5)/0.5`.
    pub patches: Vec<f32>,
    /// 패치 격자 높이/너비(리사이즈 픽셀 / 16, 모두 짝수).
    pub grid_h: usize,
    pub grid_w: usize,
}

impl Hy41ImageGrid {
    pub fn num_patches(&self) -> usize {
        self.grid_h * self.grid_w
    }

    /// `image_newline` 포함 최종 이미지 토큰 수 `(gh/2) × (gw/2 + 1)`.
    pub fn num_tokens(&self) -> usize {
        (self.grid_h / HY41V_MERGE) * (self.grid_w / HY41V_MERGE + 1)
    }
}

/// 비전 인코딩 결과(텍스트 임베딩 스트림에 그대로 주입).
#[derive(Clone, Debug)]
pub struct Hy41VisionOutput {
    /// `[num_tokens, 3072]` f32 — 머지 행마다 끝에 `image_newline`이 들어간 최종 임베딩.
    pub embeddings: Vec<f32>,
    /// 머지 격자 행 수(`grid_h / 2`).
    pub grid_h: usize,
    /// 머지 격자 열 수(`grid_w / 2`, newline 제외).
    pub grid_w: usize,
    /// `grid_h × (grid_w + 1)`.
    pub num_tokens: usize,
}

/// 441개 `vit.*` 텐서 이름과 기대 shape(공식 체크포인트 레이아웃).
pub fn hy41_vit_tensor_specs() -> Vec<(String, Vec<u64>)> {
    let (d, i) = (HY41V_HIDDEN as u64, HY41V_INTER as u64);
    let mut v: Vec<(String, Vec<u64>)> = vec![
        ("vit.embeddings.patch_embedding.weight".into(), vec![d, 3, 16, 16]),
        ("vit.embeddings.patch_embedding.bias".into(), vec![d]),
        ("vit.embeddings.position_embedding.weight".into(), vec![HY41V_POS_ROWS as u64, d]),
    ];
    for l in 0..HY41V_DEPTH {
        let p = format!("vit.layers.{l}");
        for n in ["input_layernorm", "post_attention_layernorm"] {
            v.push((format!("{p}.{n}.weight"), vec![d]));
            v.push((format!("{p}.{n}.bias"), vec![d]));
        }
        for n in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            v.push((format!("{p}.self_attn.{n}.weight"), vec![d, d]));
            v.push((format!("{p}.self_attn.{n}.bias"), vec![d]));
        }
        v.push((format!("{p}.mlp.dense_h_to_4h.weight"), vec![i, d]));
        v.push((format!("{p}.mlp.dense_h_to_4h.bias"), vec![i]));
        v.push((format!("{p}.mlp.dense_4h_to_h.weight"), vec![d, i]));
        v.push((format!("{p}.mlp.dense_4h_to_h.bias"), vec![d]));
    }
    let (mi, o) = (HY41V_MERGE_IN as u64, HY41V_OUT_DIM as u64);
    v.push(("vit.perceive.norm.weight".into(), vec![d]));
    v.push(("vit.perceive.proj.0.weight".into(), vec![mi, d, 2, 2]));
    v.push(("vit.perceive.proj.0.bias".into(), vec![mi]));
    v.push(("vit.perceive.proj.2.weight".into(), vec![o, mi, 1, 1]));
    v.push(("vit.perceive.proj.2.bias".into(), vec![o]));
    v.push(("vit.perceive.image_newline".into(), vec![o]));
    v
}

/// Python `round()`(banker's rounding, half-to-even).
fn round_half_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 {
        2.0 * (x / 2.0).round()
    } else {
        r
    }
}

/// 공식 `smart_resize(height, width, factor=32, min_pixels=4096, max_pixels=4194304)` → `(h, w)`.
pub fn hy41_smart_resize(height: usize, width: usize) -> Result<(usize, usize), String> {
    if height == 0 || width == 0 {
        return Err(format!("잘못된 이미지 크기 {width}x{height}"));
    }
    let (h, w) = (height as f64, width as f64);
    if h.max(w) / h.min(w) > 200.0 {
        return Err(format!("이미지 종횡비 초과({:.1} > 200)", h.max(w) / h.min(w)));
    }
    let f = HY41V_FACTOR as f64;
    let mut h_bar = round_half_even(h / f) * f;
    let mut w_bar = round_half_even(w / f) * f;
    if h_bar * w_bar > HY41V_MAX_PIXELS as f64 {
        let beta = (h * w / HY41V_MAX_PIXELS as f64).sqrt();
        h_bar = f.max((h / beta / f).floor() * f);
        w_bar = f.max((w / beta / f).floor() * f);
    } else if h_bar * w_bar < HY41V_MIN_PIXELS as f64 {
        let beta = (HY41V_MIN_PIXELS as f64 / (h * w)).sqrt();
        h_bar = (h * beta / f).ceil() * f;
        w_bar = (w * beta / f).ceil() * f;
    }
    Ok((h_bar as usize, w_bar as usize))
}

/// PIL/torchvision `antialias=True` bicubic(`a = -0.5`) 1차원 가중치: 출력별 `(시작, 가중치들)`.
fn bicubic_aa_weights(in_size: usize, out_size: usize) -> Vec<(usize, Vec<f32>)> {
    let cubic = |x: f64| -> f64 {
        let a = -0.5;
        let x = x.abs();
        if x < 1.0 {
            ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
        } else if x < 2.0 {
            (((x - 5.0) * x + 8.0) * x - 4.0) * a
        } else {
            0.0
        }
    };
    let scale = in_size as f64 / out_size as f64;
    let ss = scale.max(1.0);
    let support = 2.0 * ss;
    (0..out_size)
        .map(|o| {
            let center = (o as f64 + 0.5) * scale;
            let lo = ((center - support + 0.5).floor().max(0.0)) as usize;
            let hi = ((center + support + 0.5).floor() as usize).min(in_size);
            let mut ws: Vec<f64> = (lo..hi).map(|j| cubic((j as f64 - center + 0.5) / ss)).collect();
            let sum: f64 = ws.iter().sum();
            if sum != 0.0 {
                ws.iter_mut().for_each(|w| *w /= sum);
            }
            (lo, ws.into_iter().map(|w| w as f32).collect())
        })
        .collect()
}

/// RGB8 bicubic 리사이즈(분리형, 가로 → 세로, u8 반올림·클램프).
fn resize_rgb_bicubic(rgb: &[u8], w: usize, h: usize, ow: usize, oh: usize) -> Vec<u8> {
    let wx = bicubic_aa_weights(w, ow);
    let wy = bicubic_aa_weights(h, oh);
    let mut tmp = vec![0.0f32; h * ow * 3];
    for y in 0..h {
        for (x, (lo, ws)) in wx.iter().enumerate() {
            for c in 0..3 {
                let mut acc = 0.0f32;
                for (k, wt) in ws.iter().enumerate() {
                    acc += rgb[(y * w + lo + k) * 3 + c] as f32 * wt;
                }
                tmp[(y * ow + x) * 3 + c] = acc;
            }
        }
    }
    let mut out = vec![0u8; oh * ow * 3];
    for (y, (lo, ws)) in wy.iter().enumerate() {
        for x in 0..ow {
            for c in 0..3 {
                let mut acc = 0.0f32;
                for (k, wt) in ws.iter().enumerate() {
                    acc += tmp[((lo + k) * ow + x) * 3 + c] * wt;
                }
                out[(y * ow + x) * 3 + c] = acc.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// 공식 전처리: smart_resize(factor 32, stretch) → rescale/normalize(mean=std=0.5) → 래스터 패치화.
///
/// `rgb`는 `height × width × 3` HWC u8. 크기가 이미 목표와 같으면 리사이즈를 생략한다(공식과 동일 결과).
pub fn preprocess_rgb(rgb: &[u8], width: usize, height: usize) -> Result<Hy41ImageGrid, String> {
    if rgb.len() != width * height * 3 {
        return Err(format!("RGB 바이트 길이 불일치: {} != {}", rgb.len(), width * height * 3));
    }
    let (rh, rw) = hy41_smart_resize(height, width)?;
    let resized;
    let src: &[u8] = if (rh, rw) == (height, width) {
        rgb
    } else {
        resized = resize_rgb_bicubic(rgb, width, height, rw, rh);
        &resized
    };
    let (gh, gw) = (rh / HY41V_PATCH, rw / HY41V_PATCH);
    let mut patches = vec![0.0f32; gh * gw * HY41V_PATCH_DIM];
    let pp = HY41V_PATCH * HY41V_PATCH;
    for gy in 0..gh {
        for gx in 0..gw {
            let dst = &mut patches[(gy * gw + gx) * HY41V_PATCH_DIM..][..HY41V_PATCH_DIM];
            for py in 0..HY41V_PATCH {
                let row = (gy * HY41V_PATCH + py) * rw + gx * HY41V_PATCH;
                for px in 0..HY41V_PATCH {
                    let pix = &src[(row + px) * 3..][..3];
                    for c in 0..3 {
                        dst[c * pp + py * HY41V_PATCH + px] =
                            (pix[c] as f32 * RESCALE - HY41V_IMAGE_MEAN) / HY41V_IMAGE_STD;
                    }
                }
            }
        }
    }
    Ok(Hy41ImageGrid { patches, grid_h: gh, grid_w: gw })
}

/// PyTorch `upsample_bilinear2d(align_corners=False, scale_factor=s)` 1축 인덱스/가중치.
/// `ratio = (float)(1/s)`, `src = max(ratio·(dst+0.5) − 0.5, 0)`.
fn bilinear_axis(out: usize, in_size: usize) -> Vec<(usize, usize, f32)> {
    let scale = (out as f64 + 0.1) / in_size as f64;
    let ratio = (1.0 / scale) as f32;
    (0..out)
        .map(|o| {
            let src = (ratio * (o as f32 + 0.5) - 0.5).max(0.0);
            let i0 = (src as usize).min(in_size - 1);
            let l = (src - i0 as f32).clamp(0.0, 1.0);
            let i1 = if i0 < in_size - 1 { i0 + 1 } else { i0 };
            (i0, i1, l)
        })
        .collect()
}

/// 공식 `interpolate_pos_encoding` → `[gh × gw, 1152]` f32(래스터). `table`은 `[16385, 1152]` BF16 원시 바이트.
fn interpolate_pos_embed(table: &[u8], gh: usize, gw: usize) -> Vec<f32> {
    let d = HY41V_HIDDEN;
    let row = |id: usize| &table[(1 + id) * d * 2..(2 + id) * d * 2];
    let ay = bilinear_axis(gh, HY41V_POS_EDGE);
    let ax = bilinear_axis(gw, HY41V_POS_EDGE);
    let mut out = vec![0.0f32; gh * gw * d];
    for (y, &(y0, y1, ly)) in ay.iter().enumerate() {
        for (x, &(x0, x1, lx)) in ax.iter().enumerate() {
            let taps = [
                (y0 * HY41V_POS_EDGE + x0, (1.0 - ly) * (1.0 - lx)),
                (y0 * HY41V_POS_EDGE + x1, (1.0 - ly) * lx),
                (y1 * HY41V_POS_EDGE + x0, ly * (1.0 - lx)),
                (y1 * HY41V_POS_EDGE + x1, ly * lx),
            ];
            let dst = &mut out[(y * gw + x) * d..][..d];
            for (id, wt) in taps {
                for (o, b) in dst.iter_mut().zip(row(id).chunks_exact(2)) {
                    *o += wt * bf16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                }
            }
        }
    }
    out
}

/// `RMSNorm(eps=1e-5)·weight` 후 `Conv2d(k=2, s=2)` 입력 순서 `(c, kh, kw)`로 모은다 → `[S/4, 4608]`.
fn rmsnorm_gather_2x2(hidden: &[f32], norm_w: &[f32], gh: usize, gw: usize) -> Vec<f32> {
    let d = HY41V_HIDDEN;
    let (mh, mw) = (gh / 2, gw / 2);
    let mut normed = vec![0.0f32; hidden.len()];
    for (src, dst) in hidden.chunks_exact(d).zip(normed.chunks_exact_mut(d)) {
        let ms = src.iter().map(|v| v * v).sum::<f32>() / d as f32;
        let inv = 1.0 / (ms + HY41V_NORM_EPS).sqrt();
        for ((o, v), w) in dst.iter_mut().zip(src).zip(norm_w) {
            *o = w * (v * inv);
        }
    }
    let mut out = vec![0.0f32; mh * mw * HY41V_MERGE_IN];
    for i in 0..mh {
        for j in 0..mw {
            let dst = &mut out[(i * mw + j) * HY41V_MERGE_IN..][..HY41V_MERGE_IN];
            for kh in 0..2 {
                for kw in 0..2 {
                    let src = &normed[((2 * i + kh) * gw + 2 * j + kw) * d..][..d];
                    for (c, v) in src.iter().enumerate() {
                        dst[c * 4 + kh * 2 + kw] = *v;
                    }
                }
            }
        }
    }
    out
}

/// 머지 격자 `[mh × mw, 3072]` 각 행 끝에 `image_newline`을 넣어 `[mh × (mw+1), 3072]`로 만든다.
fn insert_newlines(merged: &[f32], newline: &[f32], mh: usize, mw: usize) -> Vec<f32> {
    let o = HY41V_OUT_DIM;
    let mut out = Vec::with_capacity(mh * (mw + 1) * o);
    for r in 0..mh {
        out.extend_from_slice(&merged[r * mw * o..(r + 1) * mw * o]);
        out.extend_from_slice(newline);
    }
    out
}

fn bf16_bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2).map(|v| bf16_to_f32(u16::from_le_bytes([v[0], v[1]]))).collect()
}

fn f32_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) }
}

fn f32_bytes_mut(v: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), v.len() * 4) }
}

/// Hy4.1-flash 비전 인코더(인덱스 상주 VRAM 0 B, 인코딩 중에만 임시 GPU 자원 사용).
pub struct Hy41VisionEncoder {
    pack: Fitq2Pack,
}

impl Hy41VisionEncoder {
    /// `shard 1`만 mmap하고 441개 `vit.*` exact BF16 텐서 메타·바이트 길이를 검증한다(VRAM 0 B).
    pub fn index_only(model_dir: &Path) -> Result<Self, String> {
        let pack = Fitq2Pack::open_selected(model_dir, &[HY41V_SHARD]).map_err(|e| format!("Hy4.1 비전 샤드 열기 실패: {e}"))?;
        let specs = hy41_vit_tensor_specs();
        let n_vit = pack.manifest().tensors.keys().filter(|k| k.starts_with("vit.")).count();
        if n_vit != HY41V_TENSOR_COUNT || specs.len() != HY41V_TENSOR_COUNT {
            return Err(format!("vit.* 텐서 수 불일치: manifest {n_vit}, 기대 {HY41V_TENSOR_COUNT}"));
        }
        for (name, shape) in &specs {
            let t = pack.tensor(name).ok_or_else(|| format!("{name} 누락"))?;
            if !matches!(&t.storage, Fitq2Storage::Exact { dtype } if dtype == "BF16") || t.shape != *shape || t.shard != HY41V_SHARD {
                return Err(format!("{name}: exact BF16 {shape:?} shard {HY41V_SHARD} 계약 위반"));
            }
            let len = pack.part_bytes(name, "data").map_err(|e| e.to_string())?.len();
            if len as u64 != 2 * shape.iter().product::<u64>() {
                return Err(format!("{name}: 바이트 길이 불일치 {len}"));
            }
        }
        Ok(Self { pack })
    }

    fn bf16(&self, name: &str) -> Result<&[u8], String> {
        self.pack.part_bytes(name, "data").map_err(|e| format!("{name}: {e}"))
    }

    /// 이미지 1장을 인코딩해 `image_newline` 포함 `[num_tokens, 3072]` 임베딩을 반환한다.
    /// 반환 시점에 이 호출이 잡은 모든 GPU 자원(모듈·cuBLAS·버퍼)은 해제된다(상주 VRAM 델타 0 B).
    pub fn encode_image(&self, driver: &CudaDriver, stream: &CudaStream<'_>, grid: &Hy41ImageGrid) -> Result<Hy41VisionOutput, String> {
        let (gh, gw) = (grid.grid_h, grid.grid_w);
        let s = gh * gw;
        if s == 0 || gh % 2 != 0 || gw % 2 != 0 || grid.patches.len() != s * HY41V_PATCH_DIM {
            return Err(format!("잘못된 이미지 격자 {gh}x{gw} (patches {})", grid.patches.len()));
        }
        let (mh, mw) = (gh / 2, gw / 2);
        let sm = mh * mw;
        let pos = interpolate_pos_embed(self.bf16("vit.embeddings.position_embedding.weight")?, gh, gw);

        let image = embedded_cubin(QWEN4_VISION_STEM).ok_or_else(|| format!("내장 cubin `{QWEN4_VISION_STEM}` 없음"))?;
        let module = driver.module_load_data(image).map_err(|e| format!("cubin 로드 실패: {e}"))?;
        let func = |n: &str| module.function(n).map_err(|e| format!("{n} 조회 실패: {e}"));
        let (k_f32_f16, k_bf16_f16, k_bias_pos) = (func("q4v_f32_to_f16")?, func("q4v_bf16_to_f16")?, func("q4v_add_bias_pos_f32")?);
        let (k_ln, k_qkv, k_attn) = (func("q4v_layernorm_f16")?, func("q4v_qkv_rope_f16")?, func("q4v_attn_hd72_f16")?);
        let (k_gelu, k_res) = (func("q4v_bias_gelu_f16")?, func("q4v_res_add_bias_f32")?);
        let cb = CublasF16::load()?;

        let alloc = |bytes: usize| driver.mem_alloc(bytes).map_err(|e| format!("비전 임시 VRAM 할당 실패({bytes} B): {e}"));
        let hidden = alloc(s * HY41V_HIDDEN * 4)?;
        let act16 = alloc(s * HY41V_INTER * 2)?;
        let tmp32 = alloc(s * HY41V_INTER * 4)?;
        let (q, k, v) = (alloc(s * HY41V_HIDDEN * 2)?, alloc(s * HY41V_HIDDEN * 2)?, alloc(s * HY41V_HIDDEN * 2)?);
        let (cos, sin) = (alloc(s * 36 * 4)?, alloc(s * 36 * 4)?);
        let wbf = alloc(HY41V_MERGE_IN * HY41V_MERGE_IN * 2)?;
        let w16 = alloc(HY41V_MERGE_IN * HY41V_MERGE_IN * 2)?;
        let (b1, b2) = (alloc(HY41V_MERGE_IN * 2)?, alloc(HY41V_MERGE_IN * 2)?);
        let p = |b: &DeviceBuf<'_>| b.as_raw();
        let st = stream.handle();

        let h2d = |dst: u64, src: &[u8]| driver.memcpy_h2d_async_at(dst, src, stream).map_err(|e| format!("비전 H2D: {e}"));
        let launch = |f: &CudaFunc<'_, '_>, g: [u32; 3], blk: u32, params: &mut [*mut std::ffi::c_void]| unsafe {
            f.launch_raw(g, [blk, 1, 1], 0, stream, params.as_mut_ptr(), std::ptr::null_mut()).map_err(|e| format!("비전 커널 launch: {e}"))
        };
        let blocks = |n: usize| [n.div_ceil(256) as u32, 1, 1];
        // 텐서들을 wbf에 이어 붙여 올린 뒤 FP16 w16으로 변환한다.
        let load_w16 = |names: &[String]| -> Result<(), String> {
            let mut off = 0usize;
            for n in names {
                let b = self.bf16(n)?;
                h2d(p(&wbf) + off as u64, b)?;
                off += b.len();
            }
            let (src, dst, total) = (p(&wbf), p(&w16), (off / 2) as i32);
            launch(&k_bf16_f16, blocks(off / 2), 256, &mut kargs![src, dst, total])
        };
        let load_b = |dst: &DeviceBuf<'_>, names: &[String]| -> Result<(), String> {
            let mut off = 0usize;
            for n in names {
                let b = self.bf16(n)?;
                h2d(p(dst) + off as u64, b)?;
                off += b.len();
            }
            Ok(())
        };
        let gemm = |m: usize, n: usize, kk: usize, x: u64, c: u64| unsafe { cb.gemm_f16_nt(m, n, kk, x, p(&w16), c, 0.0, st) };
        let one = |x: &str| vec![x.to_string()];
        let (si, di) = (s as i32, HY41V_HIDDEN as i32);
        let (hid_d, act_d, tmp_d, q_d, k_d, v_d, cos_d, sin_d, b1_d, b2_d) =
            (p(&hidden), p(&act16), p(&tmp32), p(&q), p(&k), p(&v), p(&cos), p(&sin), p(&b1), p(&b2));

        // 0) RoPE 항등 테이블(cos=1, sin=0): 공식 비전 타워에는 RoPE가 없으므로 공용 QKV 분리 커널을 항등으로 쓴다.
        let ones = vec![1.0f32; s * 36];
        h2d(cos_d, f32_bytes(&ones))?;
        h2d(sin_d, f32_bytes(&vec![0.0f32; s * 36]))?;

        // 1) PatchEmbed + bias + 보간 위치 임베딩
        h2d(tmp_d, f32_bytes(&grid.patches))?;
        let n_pix = (s * HY41V_PATCH_DIM) as i32;
        launch(&k_f32_f16, blocks(s * HY41V_PATCH_DIM), 256, &mut kargs![tmp_d, act_d, n_pix])?;
        load_w16(&one("vit.embeddings.patch_embedding.weight"))?;
        gemm(s, HY41V_HIDDEN, HY41V_PATCH_DIM, act_d, hid_d)?;
        load_b(&b1, &one("vit.embeddings.patch_embedding.bias"))?;
        h2d(tmp_d, f32_bytes(&pos))?;
        launch(&k_bias_pos, blocks(s * HY41V_HIDDEN), 256, &mut kargs![hid_d, b1_d, tmp_d, si, di])?;

        // 2) 27층 블록(텐서 단위 On-Demand 스트리밍, 층간 가중치 상주 없음)
        let (add, assign, erf) = (1i32, 0i32, 1i32);
        let inter_i = HY41V_INTER as i32;
        for l in 0..HY41V_DEPTH {
            let n = |x: &str| format!("vit.layers.{l}.{x}");
            load_b(&b1, &[n("input_layernorm.weight")])?;
            load_b(&b2, &[n("input_layernorm.bias")])?;
            launch(&k_ln, [s as u32, 1, 1], 256, &mut kargs![hid_d, b1_d, b2_d, act_d, di])?;

            load_w16(&[n("self_attn.q_proj.weight"), n("self_attn.k_proj.weight"), n("self_attn.v_proj.weight")])?;
            gemm(s, 3 * HY41V_HIDDEN, HY41V_HIDDEN, act_d, tmp_d)?;
            load_b(&b1, &[n("self_attn.q_proj.bias"), n("self_attn.k_proj.bias"), n("self_attn.v_proj.bias")])?;
            launch(&k_qkv, [HY41V_HEADS as u32, s as u32, 1], 64, &mut kargs![tmp_d, b1_d, cos_d, sin_d, q_d, k_d, v_d, si])?;
            launch(&k_attn, [HY41V_HEADS as u32, s as u32, 1], 128, &mut kargs![q_d, k_d, v_d, act_d, si])?;

            load_w16(&[n("self_attn.o_proj.weight")])?;
            gemm(s, HY41V_HIDDEN, HY41V_HIDDEN, act_d, tmp_d)?;
            load_b(&b1, &[n("self_attn.o_proj.bias")])?;
            launch(&k_res, blocks(s * HY41V_HIDDEN), 256, &mut kargs![hid_d, tmp_d, b1_d, si, di, add])?;

            load_b(&b1, &[n("post_attention_layernorm.weight")])?;
            load_b(&b2, &[n("post_attention_layernorm.bias")])?;
            launch(&k_ln, [s as u32, 1, 1], 256, &mut kargs![hid_d, b1_d, b2_d, act_d, di])?;

            load_w16(&[n("mlp.dense_h_to_4h.weight")])?;
            gemm(s, HY41V_INTER, HY41V_HIDDEN, act_d, tmp_d)?;
            load_b(&b1, &[n("mlp.dense_h_to_4h.bias")])?;
            launch(&k_gelu, blocks(s * HY41V_INTER), 256, &mut kargs![tmp_d, b1_d, act_d, si, inter_i, erf])?;

            load_w16(&[n("mlp.dense_4h_to_h.weight")])?;
            gemm(s, HY41V_HIDDEN, HY41V_INTER, act_d, tmp_d)?;
            load_b(&b1, &[n("mlp.dense_4h_to_h.bias")])?;
            launch(&k_res, blocks(s * HY41V_HIDDEN), 256, &mut kargs![hid_d, tmp_d, b1_d, si, di, add])?;
        }

        // 3) PatchMerger: RMSNorm + 2×2 gather(CPU, 소규모) → conv2x2(GEMM) + GELU → conv1x1(GEMM)
        let mut hid_h = vec![0.0f32; s * HY41V_HIDDEN];
        driver.memcpy_d2h_async_at(f32_bytes_mut(&mut hid_h), hid_d, stream).map_err(|e| format!("비전 D2H: {e}"))?;
        stream.synchronize().map_err(|e| format!("비전 sync: {e}"))?;
        let norm_w = bf16_bytes_to_f32(self.bf16("vit.perceive.norm.weight")?);
        let gathered = rmsnorm_gather_2x2(&hid_h, &norm_w, gh, gw);
        h2d(tmp_d, f32_bytes(&gathered))?;
        let n_g = (sm * HY41V_MERGE_IN) as i32;
        launch(&k_f32_f16, blocks(sm * HY41V_MERGE_IN), 256, &mut kargs![tmp_d, act_d, n_g])?;
        load_w16(&one("vit.perceive.proj.0.weight"))?;
        gemm(sm, HY41V_MERGE_IN, HY41V_MERGE_IN, act_d, tmp_d)?;
        load_b(&b1, &one("vit.perceive.proj.0.bias"))?;
        let (smi, mi_i, out_i) = (sm as i32, HY41V_MERGE_IN as i32, HY41V_OUT_DIM as i32);
        launch(&k_gelu, blocks(sm * HY41V_MERGE_IN), 256, &mut kargs![tmp_d, b1_d, act_d, smi, mi_i, erf])?;
        load_w16(&one("vit.perceive.proj.2.weight"))?;
        gemm(sm, HY41V_OUT_DIM, HY41V_MERGE_IN, act_d, tmp_d)?;
        load_b(&b1, &one("vit.perceive.proj.2.bias"))?;
        launch(&k_res, blocks(sm * HY41V_OUT_DIM), 256, &mut kargs![hid_d, tmp_d, b1_d, smi, out_i, assign])?;
        let mut merged = vec![0.0f32; sm * HY41V_OUT_DIM];
        driver.memcpy_d2h_async_at(f32_bytes_mut(&mut merged), hid_d, stream).map_err(|e| format!("비전 D2H: {e}"))?;
        stream.synchronize().map_err(|e| format!("비전 sync: {e}"))?;

        // 4) image_newline 삽입(행마다 1개)
        let newline = bf16_bytes_to_f32(self.bf16("vit.perceive.image_newline")?);
        let embeddings = insert_newlines(&merged, &newline, mh, mw);
        Ok(Hy41VisionOutput { num_tokens: mh * (mw + 1), embeddings, grid_h: mh, grid_w: mw })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vit_tensor_specs_count_and_unique() {
        let specs = hy41_vit_tensor_specs();
        assert_eq!(specs.len(), HY41V_TENSOR_COUNT);
        let uniq: std::collections::HashSet<_> = specs.iter().map(|(n, _)| n.clone()).collect();
        assert_eq!(uniq.len(), HY41V_TENSOR_COUNT);
    }

    #[test]
    fn smart_resize_matches_official() {
        assert_eq!(hy41_smart_resize(512, 512).unwrap(), (512, 512));
        // round(500/32)=round(15.625)=16, round(300/32)=round(9.375)=9
        assert_eq!(hy41_smart_resize(500, 300).unwrap(), (512, 288));
        // Python banker's rounding: round(16.5)=16, round(17.5)=18
        assert_eq!(hy41_smart_resize(528, 560).unwrap(), (512, 576));
        // min_pixels 4096 미만 → 확대(ceil)
        let (h, w) = hy41_smart_resize(10, 10).unwrap();
        assert_eq!((h, w), (64, 64));
        // max_pixels 초과 → 축소
        let (h, w) = hy41_smart_resize(4000, 3000).unwrap();
        assert!(h * w <= HY41V_MAX_PIXELS && h % 32 == 0 && w % 32 == 0);
        assert!(hy41_smart_resize(10, 3000).is_err());
    }

    #[test]
    fn preprocess_raster_patch_order_and_normalize() {
        let (w, h) = (64usize, 32usize);
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                rgb[(y * w + x) * 3] = x as u8;
                rgb[(y * w + x) * 3 + 1] = y as u8;
                rgb[(y * w + x) * 3 + 2] = 255;
            }
        }
        // 64x32(2048 < min_pixels 4096) → 확대 ceil → 96x64(가로x세로)
        let (rh, rw) = hy41_smart_resize(h, w).unwrap();
        assert_eq!((rh, rw), (64, 96));
        let g = preprocess_rgb(&rgb, w, h).unwrap();
        assert_eq!((g.grid_h, g.grid_w), (rh / 16, rw / 16));
        assert_eq!(g.patches.len(), g.num_patches() * HY41V_PATCH_DIM);
        assert_eq!(g.num_tokens(), (g.grid_h / 2) * (g.grid_w / 2 + 1));

        // 리사이즈 없는 경로: 64x64 이미지에서 패치 (gy=1, gx=2)의 (c=0, py=3, px=5) = x=37
        let (w, h) = (64usize, 64usize);
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                rgb[(y * w + x) * 3] = (x * 4) as u8;
                rgb[(y * w + x) * 3 + 1] = (y * 4) as u8;
                rgb[(y * w + x) * 3 + 2] = 255;
            }
        }
        let g = preprocess_rgb(&rgb, w, h).unwrap();
        assert_eq!((g.grid_h, g.grid_w), (4, 4));
        let patch = &g.patches[(4 + 2) * HY41V_PATCH_DIM..][..HY41V_PATCH_DIM];
        let want = |v: f32| (v * RESCALE - 0.5) / 0.5;
        assert!((patch[3 * 16 + 5] - want(37.0 * 4.0)).abs() < 1e-6);
        assert!((patch[256 + 3 * 16 + 5] - want(19.0 * 4.0)).abs() < 1e-6);
        assert!((patch[512] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn bicubic_resize_identity_and_constant() {
        let (w, h) = (8usize, 6usize);
        let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i * 7 % 251) as u8).collect();
        assert_eq!(resize_rgb_bicubic(&rgb, w, h, w, h), rgb);
        let flat = vec![77u8; w * h * 3];
        assert!(resize_rgb_bicubic(&flat, w, h, 13, 3).iter().all(|&v| v == 77));
    }

    #[test]
    fn bilinear_axis_matches_torch_scale_factor_mapping() {
        // out=32, in=128: scale=(32.1)/128, ratio=(float)(128/32.1)
        let a = bilinear_axis(32, 128);
        let ratio = (128.0f64 / 32.1) as f32;
        for (o, &(i0, i1, l)) in a.iter().enumerate() {
            let src = (ratio * (o as f32 + 0.5) - 0.5).max(0.0);
            assert_eq!(i0, src as usize);
            assert_eq!(i1, (i0 + 1).min(127));
            assert!((l - (src - i0 as f32)).abs() < 1e-7);
        }
        // 첫 출력: src = 0.5*ratio - 0.5 ≈ 1.4938
        assert_eq!(a[0].0, 1);
    }

    #[test]
    fn pos_embed_interpolation_weights_sum_to_one() {
        // 모든 행이 같은 값이면 보간 결과도 같은 값이어야 한다.
        let d = HY41V_HIDDEN;
        let mut table = vec![0u8; HY41V_POS_ROWS * d * 2];
        let one = crate::ops_ref::f32_to_bf16_rne(1.5).to_le_bytes();
        for c in table.chunks_exact_mut(2) {
            c.copy_from_slice(&one);
        }
        let out = interpolate_pos_embed(&table, 4, 6);
        assert_eq!(out.len(), 24 * d);
        assert!(out.iter().all(|v| (v - 1.5).abs() < 1e-6));
    }

    #[test]
    fn rmsnorm_gather_conv_order_and_newline() {
        let (gh, gw, d) = (2usize, 4usize, HY41V_HIDDEN);
        // 각 패치 벡터는 상수 → RMSNorm 후 1.0(eps 무시 수준) × weight
        let mut hidden = vec![0.0f32; gh * gw * d];
        for p in 0..gh * gw {
            hidden[p * d..(p + 1) * d].iter_mut().for_each(|v| *v = 100.0 * (p as f32 + 1.0));
        }
        let w: Vec<f32> = (0..d).map(|c| c as f32).collect();
        let g = rmsnorm_gather_2x2(&hidden, &w, gh, gw);
        assert_eq!(g.len(), 2 * HY41V_MERGE_IN);
        // 출력 토큰 1 (i=0, j=1), c=5, kh=1, kw=0 → 패치 (1, 2) → 정규화 1 × w[5]
        let v = g[HY41V_MERGE_IN + 5 * 4 + 2];
        assert!((v - 5.0).abs() < 1e-3, "{v}");

        let merged: Vec<f32> = (0..2 * 3 * HY41V_OUT_DIM).map(|i| i as f32).collect();
        let nl = vec![-1.0f32; HY41V_OUT_DIM];
        let out = insert_newlines(&merged, &nl, 2, 3);
        assert_eq!(out.len(), 2 * 4 * HY41V_OUT_DIM);
        assert_eq!(out[3 * HY41V_OUT_DIM], -1.0);
        assert_eq!(out[4 * HY41V_OUT_DIM], merged[3 * HY41V_OUT_DIM]);
        assert_eq!(out[8 * HY41V_OUT_DIM - 1], -1.0);
    }

    fn read_f32(path: &Path) -> Vec<f32> {
        let b = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    fn cos_maxabs(a: &[f32], b: &[f32]) -> (f64, f64) {
        let (mut dot, mut na, mut nb, mut mx) = (0f64, 0f64, 0f64, 0f64);
        for (x, y) in a.iter().zip(b) {
            let (x, y) = (*x as f64, *y as f64);
            dot += x * y;
            na += x * x;
            nb += y * y;
            mx = mx.max((x - y).abs());
        }
        (dot / (na.sqrt() * nb.sqrt()), mx)
    }

    /// 512×512 합성 이미지(좌적/우청 + 세로 녹색 그라데이션) — 골든 스크립트와 동일한 정수식.
    fn synth_512() -> Vec<u8> {
        let mut rgb = vec![0u8; 512 * 512 * 3];
        for y in 0..512usize {
            for x in 0..512usize {
                let px = &mut rgb[(y * 512 + x) * 3..][..3];
                px[0] = ((511 - x) * 255 / 511) as u8;
                px[1] = (y * 255 / 511) as u8;
                px[2] = (x * 255 / 511) as u8;
            }
        }
        rgb
    }

    #[test]
    #[ignore = "Linux RTX 3090 + Hy4.1-flash FITQ2 + 공식 PyTorch 골든 필요"]
    fn hy41_vision_golden_parity() {
        let model = std::env::var("DS_HY41_MODEL_DIR").unwrap_or_else(|_| "/projects/models/fitq2/Hy4.1-flash-FITQ2-4bpw".into());
        let golden = std::env::var("DS_HY41_VISION_GOLDEN").unwrap_or_else(|_| "/projects/scratch/hy41_vision_golden".into());
        let driver = CudaDriver::load().unwrap();
        driver.init().unwrap();
        let dev = driver.device(0).unwrap();
        let ctx = driver.primary_ctx_retain(dev).unwrap();
        driver.ctx_set_current(ctx).unwrap();
        let stream = driver.stream_create(crate::driver::CU_STREAM_NON_BLOCKING).unwrap();

        let (free0, _) = driver.mem_get_info().unwrap();
        let t = std::time::Instant::now();
        let enc = Hy41VisionEncoder::index_only(Path::new(&model)).unwrap();
        let (free1, _) = driver.mem_get_info().unwrap();
        println!("[hy41v] index_only {:.3}s VRAM 델타 {} B", t.elapsed().as_secs_f64(), free0 as i64 - free1 as i64);
        assert_eq!(free0, free1, "index_only는 VRAM을 쓰면 안 됨");

        let grid = preprocess_rgb(&synth_512(), 512, 512).unwrap();
        let pv = read_f32(&Path::new(&golden).join("pixel_values.f32"));
        let (pc, pm) = cos_maxabs(&grid.patches, &pv);
        println!("[hy41v] pixel_values cos={pc:.9} max_abs={pm:.3e} (n={} vs {})", grid.patches.len(), pv.len());
        assert_eq!(grid.patches.len(), pv.len());
        assert!(pm < 1e-6);

        // cuBLAS 첫 FP16 GEMM은 CUDA 지연 모듈 로딩으로 라이브러리 커널 코드를 프로세스 수명 동안 적재한다
        // (실측 4 MiB, 인코더 할당과 무관). 작은 GEMM 1회로 이를 분리 측정한 뒤 인코딩 호출 단위 델타를 잰다.
        let (fc0, _) = driver.mem_get_info().unwrap();
        {
            let cb = CublasF16::load().unwrap();
            let (a, c) = (driver.mem_alloc(64 * 64 * 2).unwrap(), driver.mem_alloc(64 * 64 * 4).unwrap());
            unsafe { cb.gemm_f16_nt(64, 64, 64, a.as_raw(), a.as_raw(), c.as_raw(), 0.0, stream.handle()).unwrap() };
            stream.synchronize().unwrap();
        }
        let (fc1, _) = driver.mem_get_info().unwrap();
        println!("[hy41v] cuBLAS 지연 커널 로딩(프로세스 1회) 잔여 {} B — 인코더 할당 무관", fc0 as i64 - fc1 as i64);

        let want = read_f32(&Path::new(&golden).join("vit_out.f32"));
        for run in 1..=2 {
            let (fa, _) = driver.mem_get_info().unwrap();
            let t = std::time::Instant::now();
            let out = enc.encode_image(&driver, &stream, &grid).unwrap();
            let sec = t.elapsed().as_secs_f64();
            let (fb, _) = driver.mem_get_info().unwrap();
            let (c, m) = cos_maxabs(&out.embeddings, &want);
            println!(
                "[hy41v] run{run}: {sec:.3}s tokens={} (grid {}x{}+newline) cos={c:.6} max_abs={m:.4e} VRAM 델타 {} B",
                out.num_tokens, out.grid_h, out.grid_w, fa as i64 - fb as i64
            );
            assert_eq!(out.num_tokens, grid.num_tokens());
            assert_eq!(out.embeddings.len(), want.len());
            assert!(c >= 0.999, "cos {c}");
            assert_eq!(fa, fb, "인코딩 전후 상주 VRAM 델타는 0 B여야 함");
            if run == 2 {
                assert!(sec < 1.5, "인코딩 {sec:.3}s ≥ 1.5s");
            }
        }
    }
}
