//! FITQ(`.fitq`) 가중치 VRAM 로더.
//!
//! - [`FitqVramWeights`]: 52층 본체 + 임베딩(BF16 exact) + LM-head(plain8) +
//!   회전 부호 벡터를 단일 VRAM 버퍼로 업로드하고 레이어 바인딩을 만든다.
//! - [`FitqDrafterWeights`]: DFlash2 5층 드래프터(fc/5L/conv_proj/selector)를
//!   같은 레이아웃으로 적재한다. selector 코드북(plain8 룩업)은 적재 시 BF16으로
//!   디코드한다.
//! - [`FitqProjBinding`]: `fitq_sm86.cu` GEMM 1건의 디바이스 포인터/스칼라.

use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use ds_core::fitq2_pack::{
    detect_fitq_format, Fitq2Pack, Fitq2Storage, FitqFormatVersion, FqCode, FQ2_CODE_PLAIN8,
};
use ds_core::fitq_pack::{FitqCodeType, FitqFile, FitqKind, FitqTensorMeta};

use crate::driver::{CUcontext, CudaDriver, DeviceBuf, CU_STREAM_NON_BLOCKING};
use crate::fitq2_weights::{
    resolve_a8_block_size, Fitq2GpuArena, Fitq2HostTables, Fitq2ProjBinding,
};
use crate::muse_gpu_exec::{
    MuseLayerBindings, MuseProjection, MUSE_HIDDEN_SIZE, MUSE_INTERMEDIATE_SIZE,
    MUSE_LOGICAL_VOCAB_SIZE, MUSE_NUM_LAYERS, MUSE_PROJECTION_COUNT, MUSE_VOCAB_SIZE,
};

/// `fitq_sm86.cu` GEMM 코드 모드(0=t4, 1=t2, 2=plain8, 3=t3).
pub const FITQ_MODE_T4: u8 = 0;
pub const FITQ_MODE_T2: u8 = 1;
pub const FITQ_MODE_PLAIN8: u8 = 2;
pub const FITQ_MODE_T3: u8 = 3;

/// FITQ 선형 1건의 디바이스 바인딩.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitqProjBinding {
    pub streams: u64,
    pub s_row: u64,
    pub out_signs: u64,
    pub sign_in: u64,
    pub n: u32,
    pub k: u32,
    pub unit: f32,
    pub mode: u8,
    pub rot_in: u32,
    pub rot_out: u32,
    /// split-K 워크스페이스 분할 수(1이면 기존 단일 launch 커널 사용).
    pub splitws: u32,
    /// FITQ 2.0 바인딩(있으면 `fitq2_sm86` 커널 경로 사용, `None`이면 기존 FITQ 1.0 경로 100% 동일).
    pub v2: Option<Fitq2ProjBinding>,
}

impl Default for FitqProjBinding {
    fn default() -> Self {
        Self {
            streams: 0,
            s_row: 0,
            out_signs: 0,
            sign_in: 0,
            n: 0,
            k: 0,
            unit: 1.0,
            mode: FITQ_MODE_T4,
            rot_in: 1,
            rot_out: 1,
            splitws: 1,
            v2: None,
        }
    }
}

impl FitqProjBinding {
    /// FITQ 2.0 [`Fitq2ProjBinding`]에서 통합 투영 바인딩을 생성한다.
    pub fn from_v2(b: Fitq2ProjBinding) -> Self {
        Self {
            streams: b.streams,
            s_row: b.s_row,
            out_signs: b.out_signs,
            sign_in: b.sign_in,
            n: b.n,
            k: b.k,
            unit: b.unit,
            mode: if b.code_id == FQ2_CODE_PLAIN8 {
                FITQ_MODE_PLAIN8
            } else {
                FITQ_MODE_T4
            },
            rot_in: b.rot_in,
            rot_out: b.rot_out,
            splitws: 1,
            v2: Some(b),
        }
    }

    /// FITQ 2.0 바인딩인지 여부.
    #[inline]
    pub fn is_fitq2(&self) -> bool {
        self.v2.is_some()
    }
}

struct PartPtrs {
    map: HashMap<(String, String), u64>,
}

impl PartPtrs {
    fn part(&self, tensor: &str, part: &str) -> Result<u64, String> {
        self.map
            .get(&(tensor.to_string(), part.to_string()))
            .copied()
            .ok_or_else(|| format!("FITQ VRAM 파트 누락: {tensor}.{part}"))
    }

    fn opt(&self, tensor: &str, part: &str) -> u64 {
        self.map
            .get(&(tensor.to_string(), part.to_string()))
            .copied()
            .unwrap_or(0)
    }
}

fn align_up(v: u64, a: u64) -> Result<u64, String> {
    if a == 0 || !a.is_power_of_two() {
        return Err(format!("정렬 단위 오류: {a}"));
    }
    Ok((v.checked_add(a - 1).ok_or("정렬 오버플로")?) & !(a - 1))
}

/// FitqFile의 모든 파트(또는 skip/헤드 패딩)를 단일 VRAM 버퍼에 업로드한다.
fn upload_parts<'a>(
    driver: &'a CudaDriver,
    context: CUcontext,
    file: &FitqFile,
    skip: &dyn Fn(&str) -> bool,
    pad_head: bool,
    adjust_pre_norms: bool,
) -> Result<(DeviceBuf<'a>, PartPtrs, u64), String> {
    if context.is_null() {
        return Err("FITQ 적재 CUDA 컨텍스트 null".into());
    }
    driver
        .ctx_set_current(context)
        .map_err(|e| format!("FITQ 컨텍스트 설정 실패: {e}"))?;
    let stream = driver
        .stream_create(CU_STREAM_NON_BLOCKING)
        .map_err(|e| format!("FITQ 스트림 생성 실패: {e}"))?;
    let head_name = file.header().names.as_ref().map(|n| n.head.clone());
    struct Plan {
        tensor: String,
        part: String,
        src_nbytes: u64,
        dst_off: u64,
        dst_nbytes: u64,
    }
    let mut plans = Vec::new();
    let mut cursor = 0u64;
    for (tname, meta) in file.tensors() {
        if skip(tname.as_str()) {
            continue;
        }
        for (pname, part) in &meta.parts {
            let pad_this = pad_head
                && head_name.as_deref() == Some(tname.as_str())
                && matches!(pname.as_str(), "u8" | "s_row" | "streams");
            let dst_nbytes = if pad_this {
                if pname == "streams" {
                    // t4 LM-head: [vocab/16 x K/16 타일] x (W u32) 로 패딩(0 채움, s_row=0이라 로짓 0).
                    let k = *meta.shape.get(1).ok_or("FITQ LM-head shape 누락")?;
                    let w = match &meta.kind {
                        FitqKind::Packed { tier } => tier.words_per_tile() as u64,
                        _ => return Err("FITQ LM-head streams 패딩은 packed 전용".into()),
                    };
                    (MUSE_VOCAB_SIZE / 16)
                        .checked_mul(k / 16)
                        .and_then(|v| v.checked_mul(w * 4))
                        .ok_or("FITQ LM-head 패딩 크기 오버플로")?
                } else if pname == "u8" {
                    let k = *meta.shape.get(1).ok_or("FITQ LM-head shape 누락")?;
                    MUSE_VOCAB_SIZE
                        .checked_mul(k)
                        .ok_or("FITQ LM-head 패딩 크기 오버플로")?
                } else {
                    MUSE_VOCAB_SIZE.checked_mul(2).ok_or("FITQ LM-head s_row 크기 오버플로")?
                }
            } else {
                part.nbytes
            };
            let off = align_up(cursor, 256)?;
            cursor = off
                .checked_add(dst_nbytes)
                .ok_or("FITQ VRAM 오프셋 오버플로")?;
            plans.push(Plan {
                tensor: tname.clone(),
                part: pname.clone(),
                src_nbytes: part.nbytes,
                dst_off: off,
                dst_nbytes,
            });
        }
    }
    if cursor == 0 {
        return Err("FITQ 업로드할 파트가 없음".into());
    }
    let total = usize::try_from(cursor).map_err(|_| "FITQ VRAM 크기 usize 초과")?;
    let buf = driver
        .mem_alloc(total)
        .map_err(|e| format!("FITQ VRAM {total} B 할당 실패: {e}"))?;
    let base = buf.as_raw();
    let mut map = HashMap::with_capacity(plans.len());
    let zero_pad_max = 1usize << 20;
    let zeros = vec![0u8; zero_pad_max];
    for p in plans {
        let bytes = file
            .part_bytes(&p.tensor, &p.part)
            .map_err(|e| format!("FITQ 파트 조회 실패 {}.{}: {e}", p.tensor, p.part))?;
        if bytes.len() as u64 != p.src_nbytes {
            return Err(format!(
                "FITQ 파트 길이 불일치 {}.{}: {} != {}",
                p.tensor,
                p.part,
                bytes.len(),
                p.src_nbytes
            ));
        }
        let adjusted;
        let src: &[u8] = if adjust_pre_norms
            && p.part == "data"
            && (p.tensor.ends_with("input_layernorm.weight")
                || p.tensor.ends_with("pre_feedforward_layernorm.weight"))
        {
            adjusted = add_one_bf16(bytes);
            &adjusted
        } else {
            bytes
        };
        driver
            .memcpy_h2d_async_at(base + p.dst_off, src, &stream)
            .map_err(|e| format!("FITQ 파트 H2D 실패 {}.{}: {e}", p.tensor, p.part))?;
        if p.dst_nbytes > p.src_nbytes {
            let mut remain = (p.dst_nbytes - p.src_nbytes) as usize;
            let mut off = p.dst_off + p.src_nbytes;
            while remain > 0 {
                let chunk = remain.min(zeros.len());
                driver
                    .memcpy_h2d_async_at(base + off, &zeros[..chunk], &stream)
                    .map_err(|e| format!("FITQ 패딩 H2D 실패: {e}"))?;
                off += chunk as u64;
                remain -= chunk;
            }
        }
        map.insert((p.tensor, p.part), base + p.dst_off);
    }
    driver
        .stream_synchronize(&stream)
        .map_err(|e| format!("FITQ H2D 동기화 실패: {e}"))?;
    Ok((buf, PartPtrs { map }, cursor))
}

/// LM-head 허용 모드: plain8(기존) 또는 t4(저-VRAM t3 모델, 641 MiB).
pub fn lm_head_mode_ok(mode: u8) -> bool {
    mode == FITQ_MODE_PLAIN8 || mode == FITQ_MODE_T4
}

fn proj_binding(
    file: &FitqFile,
    ptrs: &PartPtrs,
    name: &str,
) -> Result<FitqProjBinding, String> {
    let meta: &FitqTensorMeta = file
        .tensor(name)
        .ok_or_else(|| format!("FITQ 텐서 누락: {name}"))?;
    if meta.shape.len() != 2 {
        return Err(format!("FITQ 선형 shape 랭크 오류: {name}"));
    }
    let (mode, unit) = match &meta.kind {
        FitqKind::Packed { tier } => match tier {
            FitqCodeType::T4 => (FITQ_MODE_T4, meta.unit.ok_or("FITQ unit 누락")? as f32),
            FitqCodeType::T2 => (FITQ_MODE_T2, meta.unit.ok_or("FITQ unit 누락")? as f32),
            FitqCodeType::T3 => (FITQ_MODE_T3, meta.unit.ok_or("FITQ unit 누락")? as f32),
            other => {
                return Err(format!(
                    "FITQ 코드 타입 미지원(커널 t4/t3/t2만): {name} = {}",
                    other.name()
                ))
            }
        },
        FitqKind::Plain8 => (FITQ_MODE_PLAIN8, 1.0f32),
        other => {
            return Err(format!(
                "FITQ 선형 kind 오류: {name} = {other:?}"
            ))
        }
    };
    let primary = if mode == FITQ_MODE_PLAIN8 { "u8" } else { "streams" };
    let streams = ptrs.part(name, primary)?;
    let s_row = ptrs.part(name, "s_row")?;
    let out_signs = ptrs.opt(name, "out_signs");
    let sign_in = match &meta.sign_ref {
        Some(sign_name) => ptrs.part(sign_name, "bits")?,
        None => 0,
    };
    let n = u32::try_from(meta.shape[0]).map_err(|_| "FITQ N 범위 초과")?;
    let k = u32::try_from(meta.shape[1]).map_err(|_| "FITQ K 범위 초과")?;
    let rot_in = u32::try_from(meta.rot_in).map_err(|_| "FITQ rot_in 범위 초과")?;
    let rot_out = u32::try_from(meta.rot_out).map_err(|_| "FITQ rot_out 범위 초과")?;
    if rot_in != 1 && sign_in == 0 {
        return Err(format!("FITQ {name}: rot_in>1인데 입력 부호 벡터 누락"));
    }
    if rot_out > 1 && out_signs == 0 {
        return Err(format!("FITQ {name}: rot_out>1인데 out_signs 누락"));
    }
    Ok(FitqProjBinding {
        streams,
        s_row,
        out_signs,
        sign_in,
        n,
        k,
        unit,
        mode,
        rot_in,
        rot_out,
        splitws: 1,
        v2: None,
    })
}

fn exact_ptr(file: &FitqFile, ptrs: &PartPtrs, name: &str) -> Result<u64, String> {
    let meta = file
        .tensor(name)
        .ok_or_else(|| format!("FITQ 텐서 누락: {name}"))?;
    if !matches!(meta.kind, FitqKind::Exact { .. }) {
        return Err(format!("FITQ exact 아님: {name}"));
    }
    ptrs.part(name, "data")
}


fn add_one_bf16(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    for chunk in bytes.chunks_exact(2) {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        let v = f32::from_bits((bits as u32) << 16) + 1.0f32;
        let vb = v.to_bits();
        let rounding = 0x7fff + ((vb >> 16) & 1);
        let b = (vb.wrapping_add(rounding) >> 16) as u16;
        out.extend_from_slice(&b.to_le_bytes());
    }
    out
}

/// 드래프터 Hybrid Core-Exact + Special-Exact + Tail-SVD Shortlist LM-Head VRAM 가중치.
pub struct FitqLmHeadSvd<'a> {
    _buf: DeviceBuf<'a>,
    /// FITQ 2.0 `plain8` LM-head의 F32 `s_row`를 드래프터 `plain8`/shortlist 커널용 F16으로 변환한 사본(404 KB).
    _lm_srow_f16: Option<DeviceBuf<'a>>,
    pub vt: FitqProjBinding,
    pub u: FitqProjBinding,
    pub rank: u32,
    pub core_vocab: u32,
    pub spec_start: u32,
    pub tail_vocab: u32,
    pub padded_tail: u32,
    pub vram_bytes: u64,
}

impl<'a> FitqLmHeadSvd<'a> {
    /// FITQ 2.0 `plain8` LM-head용 F16 `s_row` 디바이스 주소(FITQ 1.0이면 0).
    pub fn lm_srow_f16_ptr(&self) -> u64 {
        self._lm_srow_f16.as_ref().map_or(0, DeviceBuf::as_raw)
    }
}

/// IEEE 754 `f32` → `f16` (RNE 반올림) 비트 변환(드래프터 SVD `s_row` F32→F16 변환용).
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 | ((mant >> 13) as u16) } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let round = m + half - 1 + ((m >> shift) & 1);
        return sign | (round >> shift) as u16;
    }
    let round = mant + 0x0000_0fff + ((mant >> 13) & 1);
    if (round & 0x0080_0000) != 0 {
        let e2 = e + 1;
        return if e2 >= 31 { sign | 0x7c00 } else { sign | ((e2 as u16) << 10) };
    }
    sign | ((e as u16) << 10) | ((round >> 13) as u16)
}

/// `DS_SPEC_DECODE`가 켜져 드래프터가 실제로 쓰이는지(`ds-models`의 해석과 동일: `1`/`true`/`on`).
fn spec_decode_env_on() -> bool {
    matches!(
        std::env::var("DS_SPEC_DECODE").ok().as_deref().map(str::trim),
        Some("1") | Some("true") | Some("TRUE") | Some("on") | Some("ON")
    )
}

/// 드래프터 SVD LM-Head(`lmhead_svd512.bin`/`384.bin`) 누락 경고문. 속도 영향과 내려받기 안내를 포함한다.
pub fn lm_head_svd_missing_message(dir: &std::path::Path) -> String {
    format!(
        "[fitq-svd] 경고: 드래프터 SVD LM-Head 파일이 없어 원본 LM-Head로 폴백합니다 \
         ({d}/lmhead_svd512.bin, lmhead_svd384.bin 모두 없음). 한국어 디코드가 약 125 → 70 tok/s로 느려집니다. \
         https://github.com/Felix-lee86/DS_SM86/releases/tag/v2.0.0 에서 lmhead_svd512.bin(97,754,688 B)을 받아 \
         모델 폴더에 두거나 DS_DRAFT_SVD_PATH로 지정한 뒤 재기동하고, /health의 \"draft_svd\": true를 확인하세요.",
        d = dir.display()
    )
}

fn load_lm_head_svd<'a>(
    driver: &'a CudaDriver,
    context: CUcontext,
    model_path: &std::path::Path,
    expected_k: u32,
    expected_padded_vocab: u32,
    sign_in: u64,
    rot_in: u32,
) -> Option<FitqLmHeadSvd<'a>> {
    if std::env::var("DS_DRAFT_SVD_HEAD").ok().as_deref() == Some("0") {
        return None;
    }
    let candidate = if let Ok(p) = std::env::var("DS_DRAFT_SVD_PATH") {
        std::path::PathBuf::from(p)
    } else {
        let dir = if model_path.is_dir() {
            model_path
        } else {
            ds_core::paths::parent_or_cwd(model_path)?
        };
        let p512 = dir.join("lmhead_svd512.bin");
        let p384 = dir.join("lmhead_svd384.bin");
        if p512.is_file() {
            p512
        } else if p384.is_file() {
            p384
        } else {
            if spec_decode_env_on() {
                eprintln!("{}", lm_head_svd_missing_message(dir));
            }
            return None;
        }
    };
    let bytes = match std::fs::read(&candidate) {
        Ok(bytes) => bytes,
        Err(err) => {
            eprintln!(
                "[fitq-svd] 경고: SVD LM-Head 파일을 읽지 못해 원본 LM-Head로 폴백합니다: {} ({err})",
                candidate.display()
            );
            return None;
        }
    };
    let is_v2 = bytes.len() >= 64 && &bytes[0..8] == b"DS86SVD2";
    let is_v1 = bytes.len() >= 64 && &bytes[0..8] == b"DS86SVD1";
    if !is_v2 && !is_v1 {
        eprintln!(
            "[fitq-svd] 경고: SVD LM-Head 파일 형식(DS86SVD1/2)이 아니어서 무시합니다: {}",
            candidate.display()
        );
        return None;
    }
    let vocab = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
    let padded_tail = u32::from_le_bytes(bytes[12..16].try_into().ok()?);
    let k = u32::from_le_bytes(bytes[16..20].try_into().ok()?);
    let rank = u32::from_le_bytes(bytes[20..24].try_into().ok()?);
    let core_vocab = if is_v2 {
        u32::from_le_bytes(bytes[56..60].try_into().ok()?)
    } else {
        0
    };
    let spec_start = if is_v2 {
        u32::from_le_bytes(bytes[60..64].try_into().ok()?)
    } else {
        0
    };
    let tail_end = if spec_start > 0 { spec_start } else { vocab };
    let tail_vocab = tail_end.checked_sub(core_vocab)?;
    let spec_ok = spec_start == 0
        || (spec_start > core_vocab && spec_start < vocab && spec_start % 128 == 0);
    if k != expected_k
        || !spec_ok
        || padded_tail < tail_vocab
        || padded_tail > expected_padded_vocab
        || padded_tail % 128 != 0
        || core_vocab % 128 != 0
        || rank == 0
        || rank % 128 != 0
    {
        eprintln!(
            "[fitq-svd] 규격 불일치 무시: {} (k={k}, core={core_vocab}, spec={spec_start}, padded_tail={padded_tail}, rank={rank})",
            candidate.display()
        );
        return None;
    }
    let align64 = |n: usize| (n + 63) & !63;
    let vt_u8_len = rank as usize * k as usize;
    let vt_sr_len = rank as usize * 2;
    let u_u8_len = padded_tail as usize * rank as usize;
    let u_sr_len = padded_tail as usize * 2;
    let off_vt_u8 = 64usize;
    let off_vt_sr = off_vt_u8 + align64(vt_u8_len);
    let off_u_u8 = off_vt_sr + align64(vt_sr_len);
    let off_u_sr = off_u_u8 + align64(u_u8_len);
    let total_need = off_u_sr + align64(u_sr_len);
    if bytes.len() < total_need {
        eprintln!("[fitq-svd] 파일 길이 부족 무시: {}", candidate.display());
        return None;
    }
    let payload = &bytes[64..total_need];
    driver.ctx_set_current(context).ok()?;
    let stream = driver.stream_create(CU_STREAM_NON_BLOCKING).ok()?;
    let buf = driver.mem_alloc(payload.len()).ok()?;
    driver.memcpy_h2d_async_at(buf.as_raw(), payload, &stream).ok()?;
    driver.stream_synchronize(&stream).ok()?;
    let base = buf.as_raw();
    let vt = FitqProjBinding {
        streams: base + (off_vt_u8 - 64) as u64,
        s_row: base + (off_vt_sr - 64) as u64,
        out_signs: 0,
        sign_in,
        n: rank,
        k,
        unit: 1.0,
        mode: FITQ_MODE_PLAIN8,
        rot_in,
        rot_out: 1,
        splitws: 8,
        v2: None,
    };
    let u = FitqProjBinding {
        streams: base + (off_u_u8 - 64) as u64,
        s_row: base + (off_u_sr - 64) as u64,
        out_signs: 0,
        sign_in: 0,
        n: padded_tail,
        k: rank,
        unit: 1.0,
        mode: FITQ_MODE_PLAIN8,
        rot_in: 1,
        rot_out: 1,
        splitws: 1,
        v2: None,
    };
    eprintln!(
        "[fitq-svd] Hybrid Draft LM-Head 활성: {} (core={core_vocab}, spec_start={spec_start}, tail={tail_vocab}, rank={rank}, {:.1} MiB)",
        candidate.display(),
        payload.len() as f64 / (1024.0 * 1024.0)
    );
    Some(FitqLmHeadSvd {
        _buf: buf,
        _lm_srow_f16: None,
        vt,
        u,
        rank,
        core_vocab,
        spec_start,
        tail_vocab,
        padded_tail,
        vram_bytes: payload.len() as u64,
    })
}

/// FITQ 타깃(52층 본체, FITQ 1.0 / 2.0 공용) VRAM 가중치.
pub struct FitqVramWeights<'a> {
    _buf: Option<DeviceBuf<'a>>,
    _v2_arena: Option<Fitq2GpuArena<'a>>,
    _v2_extra_bufs: Vec<DeviceBuf<'a>>,
    pub file: Option<FitqFile>,
    v2_host_tables: Option<Fitq2HostTables>,
    v2_embed_name: Option<String>,
    pub is_fitq2: bool,
    /// `layers[0]`의 전역 층 번호(단일 GPU = 0, PP 스테이지 1 = 분할점).
    pub layer_start: usize,
    pub layers: Vec<MuseLayerBindings>,
    pub embedding_ptr: Option<u64>,
    pub output_norm_ptr: u64,
    pub lm_head: FitqProjBinding,
    /// FITQ 2.0 `exact` BF16 LM-head 디바이스 주소(`[202048, 6656]` row-major). 0이면 양자화 head.
    pub lm_head_bf16: u64,
    /// `lm_head_bf16`의 실제 행 수(논리 vocab, 202,048). 로짓 행 stride는 `lm_head.n`(202,112).
    pub lm_head_bf16_rows: u32,
    pub lm_svd: Option<FitqLmHeadSvd<'a>>,
    pub vram_bytes: u64,
    pub model_type: String,
    pub config_sha256: String,
}

impl<'a> FitqVramWeights<'a> {
    /// FITQ 타깃 파일을 검증·업로드한다. `embed_on_host`면 2.5GiB 임베딩을 VRAM에 올리지 않는다.
    pub fn load(
        driver: &'a CudaDriver,
        context: CUcontext,
        file: FitqFile,
        embed_on_host: bool,
    ) -> Result<Self, String> {
        let names = file
            .header()
            .names
            .clone()
            .ok_or("FITQ meta.names 누락")?;
        if names.layers.is_empty() || names.embedding.is_empty() || names.head.is_empty() {
            return Err("FITQ meta.names 빈 값".into());
        }
        let embedding_name = names.embedding.clone();
        let head_name = names.head.clone();
        let skip = if embed_on_host {
            Some(embedding_name.as_str())
        } else {
            None
        };
        let (buf, ptrs, vram_bytes) = upload_parts(driver, context, &file, &|t| Some(t) == skip, true, true)?;
        let embedding_ptr = if embed_on_host {
            None
        } else {
            Some(exact_ptr(&file, &ptrs, &embedding_name)?)
        };
        let output_norm_ptr = exact_ptr(&file, &ptrs, "model.language_model.norm.weight")?;
        let mut lm_head = proj_binding(&file, &ptrs, &head_name)?;
        lm_head.n = MUSE_VOCAB_SIZE as u32;

        let layer_prefix = names.layers.clone();
        let mut layers = Vec::with_capacity(MUSE_NUM_LAYERS as usize);
        for l in 0..MUSE_NUM_LAYERS {
            let p = format!("{layer_prefix}{l}.");
            let mut b = MuseLayerBindings::default();
            b.fitq_enabled = true;
            b.attn_norm_weight = exact_ptr(&file, &ptrs, &format!("{p}input_layernorm.weight"))?;
            b.post_attention_norm_weight =
                exact_ptr(&file, &ptrs, &format!("{p}post_attention_layernorm.weight"))?;
            b.ffn_norm_weight =
                exact_ptr(&file, &ptrs, &format!("{p}pre_feedforward_layernorm.weight"))?;
            b.post_ffw_norm_weight =
                exact_ptr(&file, &ptrs, &format!("{p}post_feedforward_layernorm.weight"))?;
            let slots: [(MuseProjection, &str); MUSE_PROJECTION_COUNT] = [
                (MuseProjection::Q, "self_attn.q_proj.weight"),
                (MuseProjection::K, "self_attn.k_proj.weight"),
                (MuseProjection::V, "self_attn.v_proj.weight"),
                (MuseProjection::O, "self_attn.o_proj.weight"),
                (MuseProjection::Gate, "mlp.gate_proj.weight"),
                (MuseProjection::Up, "mlp.up_proj.weight"),
                (MuseProjection::Down, "mlp.down_proj.weight"),
                (MuseProjection::AttnGate, "self_attn.gate_proj.weight"),
            ];
            for (slot, suffix) in slots {
                let name = format!("{p}{suffix}");
                let mut fb = proj_binding(&file, &ptrs, &name)?;
                if fb.mode == FITQ_MODE_T4 || fb.mode == FITQ_MODE_T3 {
                    let want = match (suffix, fb.n) {
                        ("self_attn.q_proj.weight", 4096) => 4,
                        ("self_attn.gate_proj.weight", 4096) => 4,
                        ("self_attn.o_proj.weight", 6656) => 3,
                        ("mlp.down_proj.weight", 6656) => 3,
                        // N=256 K/V는 타일 2개뿐이라 split-K 없이는 2블록만 돈다.
                        ("self_attn.k_proj.weight", 256) => 13,
                        ("self_attn.v_proj.weight", 256) => 13,
                        _ => 1,
                    };
                    fb.splitws = low_sm_cap(fb.n, want);
                }
                b.fitq_projs[slot as usize] = fb;
            }
            layers.push(b);
        }
        let model_type = file
            .model_type()
            .unwrap_or("muse_glimmer")
            .to_string();
        let config_sha256 = file
            .header()
            .config_sha256
            .clone()
            .or_else(|| file.header().model_type.clone())
            .unwrap_or_default();
        // LM-head는 plain8 또는 t4(저-VRAM t3 모델), 임베딩은 BF16, 나머지 packed 검증.
        if !lm_head_mode_ok(lm_head.mode) || lm_head.rot_out != 1 {
            return Err("FITQ LM-head plain8|t4 / rot_out=1 계약 위반".into());
        }
        // SVD 드래프터 헤드는 plain8·t4 LM-head 모두 사용한다(t3 폴더의 t4 헤드 포함).
        let lm_svd = if lm_head_mode_ok(lm_head.mode) {
            load_lm_head_svd(
                driver,
                context,
                file.path(),
                lm_head.k,
                lm_head.n,
                lm_head.sign_in,
                lm_head.rot_in,
            )
        } else {
            None
        };
        let total_vram = vram_bytes + lm_svd.as_ref().map_or(0, |s| s.vram_bytes);
        Ok(Self {
            _buf: Some(buf),
            _v2_arena: None,
            _v2_extra_bufs: Vec::new(),
            file: Some(file),
            v2_host_tables: None,
            v2_embed_name: None,
            is_fitq2: false,
            layer_start: 0,
            layers,
            embedding_ptr,
            output_norm_ptr,
            lm_head,
            lm_head_bf16: 0,
            lm_head_bf16_rows: 0,
            lm_svd,
            vram_bytes: total_vram,
            model_type,
            config_sha256,
        })
    }

    /// FITQ 2.0(`fitq_manifest.json` + sharded safetensors) Muse 타깃 가중치를 VRAM에 적재한다.
    ///
    /// - `embed_on_host == true`이면 임베딩 테이블은 VRAM에서 제외하고 [`Fitq2HostTables`] 0-alloc `mmap`으로 조회한다.
    /// - 52층 정식 체크포인트와 합성 1~2층 테스트 체크포인트를 동일 코드 경로로 지원한다.
    pub fn load_v2(
        driver: &'a CudaDriver,
        context: CUcontext,
        pack: Arc<Fitq2Pack>,
        embed_on_host: bool,
    ) -> Result<Self, String> {
        Self::load_v2_range(driver, context, pack, embed_on_host, 0..usize::MAX, true, true)
    }

    /// [`Self::load_v2`]의 층 범위 버전(멀티 GPU PP 스테이지 적재).
    ///
    /// - `layer_range`: VRAM에 올릴 전역 층 범위(검출된 층 수로 잘라냄, 비면 오류).
    ///   범위 밖 `{layers}{l}.*` 가중치는 업로드하지 않는다(회전 부호 등 비층 텐서는 유지).
    /// - `load_embed == false`: 임베딩(VRAM·호스트 테이블 모두) 미적재 → `embedding_ptr = None`.
    /// - `load_head == false`: LM-head·SVD 헤드 미적재 → `lm_head` 기본값, `output_norm_ptr = 0`.
    ///
    /// `load_v2`는 `0..MAX, true, true`로 호출하므로 단일 GPU 경로는 기존과 동일하다.
    pub fn load_v2_range(
        driver: &'a CudaDriver,
        context: CUcontext,
        pack: Arc<Fitq2Pack>,
        embed_on_host: bool,
        layer_range: Range<usize>,
        load_embed: bool,
        load_head: bool,
    ) -> Result<Self, String> {
        let names = pack.manifest().names.clone();
        if names.layers.is_empty() || names.embedding.is_empty() || names.head.is_empty() {
            return Err("FITQ2 meta.names 빈 값".into());
        }
        let embedding_name = names.embedding.clone();
        let head_name = names.head.clone();
        let layer_prefix = names.layers.clone();

        let embed_meta = pack
            .tensor(&embedding_name)
            .ok_or_else(|| format!("FITQ2 임베딩 텐서 누락: {embedding_name}"))?;
        let embed_is_int8row = matches!(embed_meta.storage, Fitq2Storage::Int8Row);
        let head_meta = pack
            .tensor(&head_name)
            .ok_or_else(|| format!("FITQ2 LM-head 텐서 누락: {head_name}"))?;
        let head_is_exact_bf16 =
            muse_v2_head_is_exact_bf16(&head_meta.storage, &head_meta.shape);
        let head_needs_pad = load_head
            && !head_is_exact_bf16
            && head_meta.shape.len() == 2
            && head_meta.shape[0] == MUSE_LOGICAL_VOCAB_SIZE
            && MUSE_LOGICAL_VOCAB_SIZE < MUSE_VOCAB_SIZE;

        let arena = Fitq2GpuArena::load(driver, context, &pack, |tname, meta| {
            if meta.role == "vision" || is_muse_vision_tensor(tname) {
                return false;
            }
            if (!load_embed || embed_on_host || embed_is_int8row) && tname == embedding_name {
                return false;
            }
            if (!load_head || head_needs_pad) && tname == head_name {
                return false;
            }
            layer_index_of(tname, &layer_prefix).map_or(true, |l| layer_range.contains(&l))
        })?;

        let mut extra_bufs = Vec::new();
        let mut extra_vram = 0u64;

        let v2_host_tables = if load_embed && embed_on_host {
            Some(Fitq2HostTables::from_pack(Arc::clone(&pack), |tname, _| {
                tname == embedding_name
            })?)
        } else {
            None
        };
        let embedding_ptr = if !load_embed || embed_on_host {
            None
        } else if embed_is_int8row {
            let (buf, bytes) =
                upload_v2_int8row_embedding_bf16(driver, context, &pack, &embedding_name)?;
            let ptr = buf.as_raw();
            extra_bufs.push(buf);
            extra_vram += bytes;
            Some(ptr)
        } else {
            Some(arena.exact_ptr(&embedding_name)?)
        };

        let output_norm_candidates = [
            "model.language_model.norm.weight".to_string(),
            format!(
                "{}norm.weight",
                layer_prefix.trim_end_matches("layers.")
            ),
            "model.norm.weight".to_string(),
        ];
        let output_norm_ptr = if !load_head {
            0
        } else {
            output_norm_candidates
                .iter()
                .find_map(|cand| arena.exact_ptr(cand).ok())
                .ok_or_else(|| {
                    format!(
                        "FITQ2 output_norm 텐서 누락(후보: {:?})",
                        output_norm_candidates
                    )
                })?
        };

        let (lm_head, lm_head_bf16, lm_head_bf16_rows) = if !load_head {
            (FitqProjBinding::default(), 0, 0)
        } else if head_is_exact_bf16 {
            // exact BF16 head: cuBLAS BF16 GEMM(FP32 누산)으로 실행, 로짓 stride는 MUSE_VOCAB_SIZE(ldc) 유지.
            let ptr = arena.exact_ptr(&head_name)?;
            let k = u32::try_from(head_meta.shape[1]).map_err(|_| "FITQ2 LM-head K u32 초과".to_string())?;
            let rows = head_meta.shape[0] as u32;
            let binding = FitqProjBinding {
                streams: ptr,
                s_row: ptr,
                sign_in: ptr,
                n: MUSE_VOCAB_SIZE as u32,
                k,
                rot_in: 1,
                rot_out: 1,
                ..FitqProjBinding::default()
            };
            (binding, ptr, rows)
        } else {
            let mut head_v2 = if head_needs_pad {
                // 아레나 중복 적재(1.34 GiB)를 피하기 위해 메타+sign_in만 조합 후 pad_v2_lm_head로 1회 업로드.
                build_unloaded_v2_head_binding(&pack, &arena, &head_name)?
            } else {
                arena.proj_binding(&head_name)?
            };
            if head_v2.rot_out != 1 {
                return Err(format!(
                    "FITQ2 Muse LM-head는 rot_out=1만 지원(실제 {})",
                    head_v2.rot_out
                ));
            }

            // 정식 Muse vocab(202,048)은 M>1 배치 로짓 stride(MUSE_VOCAB_SIZE=202,112)와 일치하도록 64행 제로 패딩.
            if head_v2.n == MUSE_LOGICAL_VOCAB_SIZE as u32 && head_v2.n < MUSE_VOCAB_SIZE as u32 {
                let (padded_head, bufs, bytes) =
                    pad_v2_lm_head(driver, context, &pack, &head_name, head_v2, MUSE_VOCAB_SIZE as u32)?;
                head_v2 = padded_head;
                extra_bufs.extend(bufs);
                extra_vram += bytes;
            }
            let lm_head = FitqProjBinding::from_v2(head_v2);
            (lm_head, 0, 0)
        };

        // 레이어 수 자동 탐색(정식 52층 또는 합성 미니 테스트 체크포인트).
        let mut num_layers = 0u32;
        while pack
            .tensor(&format!("{layer_prefix}{num_layers}.self_attn.q_proj.weight"))
            .is_some()
        {
            num_layers += 1;
            if num_layers > MUSE_NUM_LAYERS {
                break;
            }
        }
        if num_layers == 0 {
            return Err(format!(
                "FITQ2 Muse 레이어를 찾을 수 없음(prefix={layer_prefix})"
            ));
        }

        let layer_end = layer_range.end.min(num_layers as usize);
        if layer_range.start >= layer_end {
            return Err(format!(
                "FITQ2 층 범위 {:?}가 검출 층 수 {num_layers}와 겹치지 않음",
                layer_range
            ));
        }
        let mut layers = Vec::with_capacity(layer_end - layer_range.start);
        let slots: [(MuseProjection, &str); MUSE_PROJECTION_COUNT] = [
            (MuseProjection::Q, "self_attn.q_proj.weight"),
            (MuseProjection::K, "self_attn.k_proj.weight"),
            (MuseProjection::V, "self_attn.v_proj.weight"),
            (MuseProjection::O, "self_attn.o_proj.weight"),
            (MuseProjection::Gate, "mlp.gate_proj.weight"),
            (MuseProjection::Up, "mlp.up_proj.weight"),
            (MuseProjection::Down, "mlp.down_proj.weight"),
            (MuseProjection::AttnGate, "self_attn.gate_proj.weight"),
        ];
        for l in layer_range.start..layer_end {
            let p = format!("{layer_prefix}{l}.");
            let mut b = MuseLayerBindings::default();
            b.fitq_enabled = true;
            b.fitq2_enabled = true;
            b.attn_norm_weight = arena.exact_ptr(&format!("{p}input_layernorm.weight"))?;
            b.post_attention_norm_weight =
                arena.exact_ptr(&format!("{p}post_attention_layernorm.weight"))?;
            b.ffn_norm_weight =
                arena.exact_ptr(&format!("{p}pre_feedforward_layernorm.weight"))?;
            b.post_ffw_norm_weight =
                arena.exact_ptr(&format!("{p}post_feedforward_layernorm.weight"))?;
            for (slot, suffix) in slots {
                let name = format!("{p}{suffix}");
                let v2 = arena.proj_binding(&name)?;
                b.fitq_projs[slot as usize] = FitqProjBinding::from_v2(v2);
            }
            layers.push(b);
        }

        let lm_svd = if load_head
            && lm_head_bf16 == 0
            && lm_head.v2.is_some_and(|v| v.code_id == FQ2_CODE_PLAIN8 && v.rot_out == 1)
        {
            load_lm_head_svd(
                driver,
                context,
                pack.dir(),
                lm_head.k,
                lm_head.n,
                lm_head.sign_in,
                lm_head.rot_in,
            )
            .and_then(|mut svd| {
                // FITQ 2.0 plain8 s_row(F32)를 드래프터 Core/Special/Stage2A 커널용 F16(404 KB)으로 1회 변환 업로드.
                let orig_sr = pack.part_bytes(&head_name, "s_row").ok()?;
                let mut f16_bytes = vec![0u8; lm_head.n as usize * 2];
                for (i, ch) in orig_sr.chunks_exact(4).enumerate().take(lm_head.n as usize) {
                    let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    f16_bytes[2 * i..2 * i + 2].copy_from_slice(&f32_to_f16_bits(v).to_le_bytes());
                }
                driver.ctx_set_current(context).ok()?;
                let stream = driver.stream_create(CU_STREAM_NON_BLOCKING).ok()?;
                let buf = driver.mem_alloc(f16_bytes.len()).ok()?;
                driver.memcpy_h2d_async(&buf, &f16_bytes, &stream).ok()?;
                driver.stream_synchronize(&stream).ok()?;
                svd.vram_bytes += f16_bytes.len() as u64;
                svd._lm_srow_f16 = Some(buf);
                Some(svd)
            })
        } else {
            None
        };

        let model_type = pack
            .manifest()
            .model_type()
            .unwrap_or("muse_glimmer")
            .to_string();
        let config_sha256 = pack
            .manifest()
            .config_sha256()
            .unwrap_or_default()
            .to_string();
        let total_vram = arena.total_vram_bytes()
            + extra_vram
            + lm_svd.as_ref().map_or(0, |s| s.vram_bytes);
        Ok(Self {
            _buf: None,
            _v2_arena: Some(arena),
            _v2_extra_bufs: extra_bufs,
            file: None,
            v2_host_tables,
            v2_embed_name: Some(embedding_name),
            is_fitq2: true,
            layer_start: layer_range.start,
            layers,
            embedding_ptr,
            output_norm_ptr,
            lm_head,
            lm_head_bf16,
            lm_head_bf16_rows,
            lm_svd,
            vram_bytes: total_vram,
            model_type,
            config_sha256,
        })
    }

    /// 경로의 포맷(`fitq_manifest.json` → FITQ 2.0, `.fitq` → FITQ 1.0)을 자동 판별해 적재한다.
    pub fn load_auto(
        driver: &'a CudaDriver,
        context: CUcontext,
        path: &Path,
        embed_on_host: bool,
    ) -> Result<Self, String> {
        let v2_dir = if path.is_file()
            && path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case("fitq_manifest.json"))
        {
            ds_core::paths::parent_or_cwd(path).map(Path::to_path_buf)
        } else if path.is_dir() && detect_fitq_format(path) == FitqFormatVersion::V2 {
            Some(path.to_path_buf())
        } else {
            None
        };
        if let Some(dir) = v2_dir {
            let pack = Arc::new(
                Fitq2Pack::open(&dir)
                    .map_err(|e| format!("FITQ2 팩 열기 실패({}): {e}", dir.display()))?,
            );
            return Self::load_v2(driver, context, pack, embed_on_host);
        }
        let fitq_path = if path.is_dir() {
            path.join("model.fitq")
        } else {
            path.to_path_buf()
        };
        let file = FitqFile::open(&fitq_path)
            .map_err(|e| format!("FITQ1 파일 열기 실패({}): {e}", fitq_path.display()))?;
        Self::load(driver, context, file, embed_on_host)
    }

    /// 전역 층 번호 `index`의 바인딩(이 적재 범위 밖이면 `None`).
    pub fn layer(&self, index: usize) -> Option<&MuseLayerBindings> {
        self.layers.get(index.checked_sub(self.layer_start)?)
    }

    /// 적재된 전역 층 범위.
    pub fn layer_range(&self) -> Range<usize> {
        self.layer_start..self.layer_start + self.layers.len()
    }

    /// 호스트 임베딩 모드에서 선택 토큰의 BF16 행 바이트 슬라이스(v1 / v2 exact BF16).
    pub fn embedding_host_row(&self, token: u32) -> Option<&[u8]> {
        if let Some(file) = &self.file {
            let name = file.header().names.as_ref()?.embedding.as_str();
            let meta = file.tensor(name)?;
            let k = *meta.shape.get(1)? as usize;
            let bytes = file.primary_bytes(name).ok()?;
            let start = token as usize * k * 2;
            let end = start + k * 2;
            return bytes.get(start..end);
        }
        let tables = self.v2_host_tables.as_ref()?;
        let name = self.v2_embed_name.as_deref()?;
        let tbl = tables.table(name)?;
        if tbl.encoding != crate::fitq2_weights::Fitq2HostEncoding::ExactBf16 {
            return None;
        }
        let data = tables.pack().part_bytes(name, "data").ok()?;
        let start = token as usize * tbl.cols * 2;
        let end = start + tbl.cols * 2;
        data.get(start..end)
    }

    /// 호스트 임베딩 모드에서 선택 토큰 행을 0-alloc으로 `dst`(`f32`)에 디코드한다.
    ///
    /// FITQ 2.0은 [`Fitq2HostTables::read_row_f32`] 제로카피 `mmap`을 직접 호출하고,
    /// FITQ 1.0은 기존 BF16 행을 `f32`로 변환한다.
    pub fn read_embedding_host_row_f32(&self, token: u32, dst: &mut [f32]) -> bool {
        if let (Some(tables), Some(name)) = (&self.v2_host_tables, &self.v2_embed_name) {
            return tables.read_row_f32(name, token as usize, dst).is_ok();
        }
        let Some(bytes) = self.embedding_host_row(token) else {
            return false;
        };
        if dst.len() * 2 > bytes.len() {
            return false;
        }
        for (d, ch) in dst.iter_mut().zip(bytes.chunks_exact(2)) {
            let v = u16::from_le_bytes([ch[0], ch[1]]);
            *d = f32::from_bits((v as u32) << 16);
        }
        true
    }
}

/// `"{layer_prefix}{l}.…"` 형태 텐서 이름의 층 번호(층 텐서가 아니면 `None`).
pub fn layer_index_of(tname: &str, layer_prefix: &str) -> Option<usize> {
    if layer_prefix.is_empty() {
        return None;
    }
    let rest = tname.strip_prefix(layer_prefix)?;
    let (digits, tail) = rest.split_once('.')?;
    if digits.is_empty() || tail.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

/// Muse 비전 타워/어댑터/프로젝션 텐서 및 비전 전용 회전 부호(`VISION.*`) 여부.
/// FITQ 2.0에서 role이 `native`·`signs`여도 텍스트 VRAM 상주에서 제외한다.
pub fn is_muse_vision_tensor(name: &str) -> bool {
    if name.starts_with("VISION.") {
        return true;
    }
    let n = name.strip_prefix("model.").unwrap_or(name);
    n.starts_with("vision_tower.")
        || n.starts_with("vision_adapter.")
        || n.starts_with("vision_projection.")
        || n.starts_with("vision_model.")
        || n.starts_with("multi_modal_projector.")
}

/// FITQ 2.0 팩의 `meta.names.head` 텐서가 exact BF16 LM-head인지 판정한다.
pub fn fitq2_pack_has_exact_bf16_head(pack: &Fitq2Pack) -> bool {
    pack.tensor(&pack.manifest().names.head)
        .is_some_and(|m| muse_v2_head_is_exact_bf16(&m.storage, &m.shape))
}

/// FITQ 2.0 Muse LM-head가 `exact` BF16 `[vocab, hidden]` 행렬인지 판정한다.
pub fn muse_v2_head_is_exact_bf16(storage: &Fitq2Storage, shape: &[u64]) -> bool {
    matches!(storage, Fitq2Storage::Exact { dtype } if dtype == "BF16")
        && shape.len() == 2
        && shape[0] >= 1
        && shape[0] <= MUSE_VOCAB_SIZE
        && shape[1] % 8 == 0
}

/// `int8row` 행 청크(`u8 [rows, cols]` + `scale F16 [rows]`)를 `FORMAT.md:80` 수식
/// `w = fp32(scale[r]) * fp32(u[r, c] - 128)`으로 BF16 little-endian 바이트에 디코드한다.
fn decode_int8row_to_bf16_chunk(
    u8_rows: &[u8],
    scales_f16: &[u8],
    cols: usize,
    out_bf16: &mut [u8],
) -> Result<(), String> {
    if cols == 0 || u8_rows.len() % cols != 0 {
        return Err(format!(
            "FITQ2 int8row 청크 크기 오류: len={}, cols={cols}",
            u8_rows.len()
        ));
    }
    let rows = u8_rows.len() / cols;
    if scales_f16.len() != rows * 2 || out_bf16.len() != rows * cols * 2 {
        return Err(format!(
            "FITQ2 int8row 버퍼 길이 불일치: rows={rows}, cols={cols}, scale={}, out={}",
            scales_f16.len(),
            out_bf16.len()
        ));
    }
    for r in 0..rows {
        let s = f16_to_f32(u16::from_le_bytes([scales_f16[2 * r], scales_f16[2 * r + 1]]));
        let src = &u8_rows[r * cols..(r + 1) * cols];
        let dst = &mut out_bf16[r * cols * 2..(r + 1) * cols * 2];
        for (c, &u) in src.iter().enumerate() {
            let bf = f32_to_bf16_bits(s * ((u as i32 - 128) as f32)).to_le_bytes();
            dst[2 * c] = bf[0];
            dst[2 * c + 1] = bf[1];
        }
    }
    Ok(())
}

/// FITQ 2.0 `int8row` 임베딩을 로드 시 호스트에서 1회 청크 스트리밍 BF16 디코드해 VRAM에 적재한다.
/// (24GB 풀속도 티어에서 CUDA Graph를 100% 유지하면서 커널 변경 없이 임베딩 룩업을 지원한다.)
fn upload_v2_int8row_embedding_bf16<'a>(
    driver: &'a CudaDriver,
    context: CUcontext,
    pack: &Fitq2Pack,
    embedding_name: &str,
) -> Result<(DeviceBuf<'a>, u64), String> {
    let meta = pack
        .tensor(embedding_name)
        .ok_or_else(|| format!("FITQ2 임베딩 텐서 누락: {embedding_name}"))?;
    if !matches!(meta.storage, Fitq2Storage::Int8Row) || meta.shape.len() != 2 {
        return Err(format!(
            "FITQ2 {embedding_name}: 2D int8row 임베딩이 아님({:?}, {:?})",
            meta.storage, meta.shape
        ));
    }
    let rows = usize::try_from(meta.shape[0])
        .map_err(|_| format!("FITQ2 {embedding_name}: rows 범위 초과"))?;
    let cols = usize::try_from(meta.shape[1])
        .map_err(|_| format!("FITQ2 {embedding_name}: cols 범위 초과"))?;
    let u8_all = pack
        .part_bytes(embedding_name, "u8")
        .map_err(|e| format!("FITQ2 {embedding_name}.u8 조회 실패: {e}"))?;
    let scale_all = pack
        .part_bytes(embedding_name, "scale")
        .map_err(|e| format!("FITQ2 {embedding_name}.scale 조회 실패: {e}"))?;
    if u8_all.len() != rows * cols || scale_all.len() != rows * 2 {
        return Err(format!(
            "FITQ2 {embedding_name}: int8row 파트 크기 불일치(u8={}, scale={}, rows={rows}, cols={cols})",
            u8_all.len(),
            scale_all.len()
        ));
    }
    let total_bytes = rows
        .checked_mul(cols)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| format!("FITQ2 {embedding_name}: BF16 VRAM 크기 오버플로"))?;

    driver
        .ctx_set_current(context)
        .map_err(|e| format!("FITQ2 int8row 임베딩 컨텍스트 설정 실패: {e}"))?;
    let stream = driver
        .stream_create(CU_STREAM_NON_BLOCKING)
        .map_err(|e| format!("FITQ2 int8row 임베딩 스트림 생성 실패: {e}"))?;
    let dev = driver
        .mem_alloc(total_bytes)
        .map_err(|e| format!("FITQ2 int8row 임베딩 BF16 VRAM 할당 실패({total_bytes}B): {e}"))?;

    const CHUNK_ROWS: usize = 4096;
    let mut stage = vec![0u8; CHUNK_ROWS.min(rows) * cols * 2];
    let mut row0 = 0usize;
    while row0 < rows {
        let take = CHUNK_ROWS.min(rows - row0);
        let out_slice = &mut stage[..take * cols * 2];
        decode_int8row_to_bf16_chunk(
            &u8_all[row0 * cols..(row0 + take) * cols],
            &scale_all[row0 * 2..(row0 + take) * 2],
            cols,
            out_slice,
        )?;
        let dst_off = (row0 * cols * 2) as u64;
        driver
            .memcpy_h2d_async_at(dev.as_raw() + dst_off, out_slice, &stream)
            .map_err(|e| format!("FITQ2 int8row 임베딩 H2D 실패(row={row0}): {e}"))?;
        stream
            .synchronize()
            .map_err(|e| format!("FITQ2 int8row 임베딩 동기화 실패(row={row0}): {e}"))?;
        row0 += take;
    }
    Ok((dev, total_bytes as u64))
}

/// 아레나에서 제외한 패딩 대상 `lm_head`의 초기 [`Fitq2ProjBinding`] 메타와 `sign_in` 주소를 조립한다.
fn build_unloaded_v2_head_binding(
    pack: &Fitq2Pack,
    arena: &Fitq2GpuArena<'_>,
    head_name: &str,
) -> Result<Fitq2ProjBinding, String> {
    let meta = pack
        .tensor(head_name)
        .ok_or_else(|| format!("FITQ2 LM-head 텐서 누락: {head_name}"))?;
    if meta.shape.len() != 2 {
        return Err(format!(
            "FITQ2 LM-head shape 랭크 오류({head_name}): {:?}",
            meta.shape
        ));
    }
    let n = u32::try_from(meta.shape[0]).map_err(|_| format!("{head_name}: N u32 초과"))?;
    let k = u32::try_from(meta.shape[1]).map_err(|_| format!("{head_name}: K u32 초과"))?;
    let (code_id, unit, centre_s8, rot_in, rot_out, sign_in_name) = match &meta.storage {
        Fitq2Storage::Packed {
            code,
            rot_in,
            rot_out,
            sign_in,
            unit,
            ..
        } => (
            code.code_id(),
            *unit,
            code.centre_s8(),
            u32::try_from(*rot_in).map_err(|_| format!("{head_name}: rot_in 초과"))?,
            u32::try_from(*rot_out).map_err(|_| format!("{head_name}: rot_out 초과"))?,
            sign_in.as_deref(),
        ),
        Fitq2Storage::Plain8 {
            rot_in,
            rot_out,
            sign_in,
        } => (
            FQ2_CODE_PLAIN8,
            1.0f32,
            0.0f32,
            u32::try_from(*rot_in).map_err(|_| format!("{head_name}: rot_in 초과"))?,
            u32::try_from(*rot_out).map_err(|_| format!("{head_name}: rot_out 초과"))?,
            sign_in.as_deref(),
        ),
        other => {
            return Err(format!(
                "FITQ2 {head_name}: 선형(packed/plain8) 텐서가 아님({other:?})"
            ));
        }
    };
    let sign_in = if rot_in > 1 {
        let sname = sign_in_name
            .ok_or_else(|| format!("FITQ2 {head_name}: rot_in>1인데 sign_in 누락"))?;
        arena
            .tensor_part_ptr(sname, "bits")
            .ok_or_else(|| format!("FITQ2 {head_name}의 입력 부호 {sname}.bits 주소 누락"))?
    } else {
        0
    };
    let a8_block_size = resolve_a8_block_size(pack.manifest().a8_block_size, rot_in, k);
    Ok(Fitq2ProjBinding {
        streams: 0,
        s_row: 0,
        out_signs: 0,
        sign_in,
        n,
        k,
        code_id,
        unit,
        centre_s8,
        rot_in,
        rot_out,
        a8_block_size,
    })
}

/// FITQ 2.0 LM-head의 행 수를 `target_n`(예: `202,048 → 202,112`)으로 제로 패딩 업로드한다.
fn pad_v2_lm_head<'a>(
    driver: &'a CudaDriver,
    context: CUcontext,
    pack: &Fitq2Pack,
    head_name: &str,
    mut head: Fitq2ProjBinding,
    target_n: u32,
) -> Result<(Fitq2ProjBinding, Vec<DeviceBuf<'a>>, u64), String> {
    if target_n < head.n || target_n % 16 != 0 {
        return Err(format!(
            "FITQ2 LM-head 패딩 크기 오류: {} -> {target_n}",
            head.n
        ));
    }
    driver
        .ctx_set_current(context)
        .map_err(|e| format!("FITQ2 LM-head 패딩 컨텍스트 설정 실패: {e}"))?;
    let stream = driver
        .stream_create(CU_STREAM_NON_BLOCKING)
        .map_err(|e| format!("FITQ2 LM-head 패딩 스트림 생성 실패: {e}"))?;

    let orig_sr = pack
        .part_bytes(head_name, "s_row")
        .map_err(|e| format!("FITQ2 LM-head s_row 조회 실패: {e}"))?;
    let mut pad_sr = vec![0u8; target_n as usize * 4];
    pad_sr[..orig_sr.len()].copy_from_slice(orig_sr);
    let sr_buf = driver
        .mem_alloc(pad_sr.len())
        .map_err(|e| format!("FITQ2 LM-head s_row 패딩 VRAM 할당 실패: {e}"))?;
    driver
        .memcpy_h2d_async(&sr_buf, &pad_sr, &stream)
        .map_err(|e| format!("FITQ2 LM-head s_row 패딩 H2D 실패: {e}"))?;

    let (st_buf, st_bytes) = if head.code_id == FQ2_CODE_PLAIN8 {
        let orig_u8 = pack
            .part_bytes(head_name, "u8")
            .map_err(|e| format!("FITQ2 LM-head u8 조회 실패: {e}"))?;
        let total = target_n as usize * head.k as usize;
        let buf = driver
            .mem_alloc(total)
            .map_err(|e| format!("FITQ2 LM-head u8 패딩 VRAM 할당 실패: {e}"))?;
        driver
            .memcpy_h2d_async_at(buf.as_raw(), orig_u8, &stream)
            .map_err(|e| format!("FITQ2 LM-head u8 H2D 실패: {e}"))?;
        let pad_tail = vec![0u8; total - orig_u8.len()];
        if !pad_tail.is_empty() {
            driver
                .memcpy_h2d_async_at(buf.as_raw() + orig_u8.len() as u64, &pad_tail, &stream)
                .map_err(|e| format!("FITQ2 LM-head u8 패딩 tail H2D 실패: {e}"))?;
        }
        (buf, total as u64)
    } else {
        let code = FqCode::from_code_id(head.code_id)
            .ok_or_else(|| format!("FITQ2 LM-head 알 수 없는 code_id {}", head.code_id))?;
        let w = code.words_per_tile();
        let k_tiles = (head.k / 16) as usize;
        let orig_nt = (head.n / 16) as usize;
        let pad_nt = (target_n / 16) as usize;
        let orig_streams = pack
            .part_bytes(head_name, "streams")
            .map_err(|e| format!("FITQ2 LM-head streams 조회 실패: {e}"))?;
        let row_src_bytes = orig_nt * w * 4;
        let row_dst_bytes = pad_nt * w * 4;
        let mut padded = vec![0u8; k_tiles * row_dst_bytes];
        for kb in 0..k_tiles {
            let s0 = kb * row_src_bytes;
            let d0 = kb * row_dst_bytes;
            padded[d0..d0 + row_src_bytes].copy_from_slice(&orig_streams[s0..s0 + row_src_bytes]);
        }
        let buf = driver
            .mem_alloc(padded.len())
            .map_err(|e| format!("FITQ2 LM-head streams 패딩 VRAM 할당 실패: {e}"))?;
        driver
            .memcpy_h2d_async(&buf, &padded, &stream)
            .map_err(|e| format!("FITQ2 LM-head streams 패딩 H2D 실패: {e}"))?;
        (buf, padded.len() as u64)
    };

    stream
        .synchronize()
        .map_err(|e| format!("FITQ2 LM-head 패딩 동기화 실패: {e}"))?;
    head.streams = st_buf.as_raw();
    head.s_row = sr_buf.as_raw();
    head.n = target_n;
    let extra_bytes = pad_sr.len() as u64 + st_bytes;
    Ok((head, vec![sr_buf, st_buf], extra_bytes))
}

/// FITQ DFlash2 드래프터 레이어 1개 바인딩.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitqDrafterLayer {
    pub attn_norm: u64,
    pub post_attention_norm: u64,
    pub q_norm: u64,
    pub k_norm: u64,
    pub attn_conv_base: u64,
    pub attn_conv: FitqProjBinding,
    pub ffn_conv_base: u64,
    pub ffn_conv: FitqProjBinding,
    pub attn_q: FitqProjBinding,
    pub attn_k: FitqProjBinding,
    pub attn_v: FitqProjBinding,
    pub attn_o: FitqProjBinding,
    pub ffn_gate: FitqProjBinding,
    pub ffn_up: FitqProjBinding,
    pub ffn_down: FitqProjBinding,
}

/// FITQ DFlash2 드래프터(FITQ 1.0 / 2.0 공용) VRAM 가중치.
pub struct FitqDrafterWeights<'a> {
    _buf: Option<DeviceBuf<'a>>,
    _v2_arena: Option<Fitq2GpuArena<'a>>,
    _codebook_bufs: Vec<DeviceBuf<'a>>,
    pub file: Option<FitqFile>,
    pub is_fitq2: bool,
    pub hot_vocab_ptr: Option<u64>,
    pub hot_vocab_len: u32,
    pub fc: FitqProjBinding,
    pub hidden_norm: u64,
    pub norm: u64,
    pub selector_hidden: FitqProjBinding,
    pub selector_pred: u64,
    pub selector_succ: u64,
    pub layers: Vec<FitqDrafterLayer>,
    pub vram_bytes: u64,
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    let out = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            let mut e = 127 - 14;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3ff;
            (sign << 31) | ((e as u32) << 23) | (f << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | 0x7f80_0000 | (frac << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(out)
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        // NaN는 조용한 NaN로 보존
        return ((bits >> 16) as u16) | 0x0040;
    }
    let rounding = 0x7fff + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding) >> 16) as u16
}

/// plain8 `[rows, cols]`(u8, s_row fp16)을 BF16 행렬로 CPU 디코드한다.
fn decode_plain8_to_bf16(meta: &FitqTensorMeta, bytes_u8: &[u8], bytes_s: &[u8]) -> Result<Vec<u8>, String> {
    if meta.shape.len() != 2 {
        return Err("검색 plain8 shape 오류".into());
    }
    let rows = meta.shape[0] as usize;
    let cols = meta.shape[1] as usize;
    if bytes_u8.len() < rows * cols || bytes_s.len() < rows * 2 {
        return Err("검색 plain8 파트 크기 부족".into());
    }
    let mut out = Vec::with_capacity(rows * cols * 2);
    for r in 0..rows {
        let sbits = u16::from_le_bytes([bytes_s[r * 2], bytes_s[r * 2 + 1]]);
        let scale = f16_to_f32(sbits);
        let row = &bytes_u8[r * cols..(r + 1) * cols];
        for &u in row {
            let v = scale * (u as i32 - 128) as f32;
            out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
    }
    Ok(out)
}

/// FITQ 1.0 selector 코드북을 BF16 행렬 바이트로 만든다.
/// `plain8`(u8 + s_row fp16)은 CPU 디코드, `exact BF16`(`data`)은 크기 검증 후 그대로 쓴다.
/// `part`는 파트 이름 → 원본 바이트 조회 함수다.
fn selector_book_bf16<'b>(
    meta: &FitqTensorMeta,
    part: impl Fn(&str) -> Result<&'b [u8], String>,
) -> Result<Vec<u8>, String> {
    let name = &meta.name;
    match &meta.kind {
        FitqKind::Plain8 => decode_plain8_to_bf16(meta, part("u8")?, part("s_row")?),
        FitqKind::Exact { dtype } if dtype == "BF16" => {
            let data = part("data")?;
            check_exact_bf16_book(meta, data.len())?;
            Ok(data.to_vec())
        }
        other => Err(format!(
            "FITQ 코드북 형식 미지원 {name}: {other:?} (plain8 | exact BF16만)"
        )),
    }
}

/// exact BF16 코드북의 `data` 길이가 `[rows, cols]` BF16과 정확히 일치하는지 검증한다.
fn check_exact_bf16_book(meta: &FitqTensorMeta, data_len: usize) -> Result<(), String> {
    let name = &meta.name;
    if meta.shape.len() != 2 {
        return Err(format!("FITQ 코드북 shape 오류 {name}: {:?}", meta.shape));
    }
    let want = meta.shape[0]
        .checked_mul(meta.shape[1])
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| format!("FITQ 코드북 크기 오버플로 {name}"))?;
    if data_len as u64 != want {
        return Err(format!(
            "FITQ 코드북 exact BF16 크기 불일치 {name}: {data_len} != {want}"
        ));
    }
    Ok(())
}

impl<'a> FitqDrafterWeights<'a> {
    /// `load_selector=false`(저-VRAM 12GB급 DDTree off)이면 selector 코드북을 적재하지 않는다.
    /// `skip_codebook_upload`=true이면 코드북 원본(u8/s_row)도 VRAM에 올리지 않는다
    /// (BF16 디코드는 호스트 사본에서 수행하므로 GPU 원본은 불필요).
    pub fn load(
        driver: &'a CudaDriver,
        context: CUcontext,
        file: FitqFile,
        load_selector: bool,
        skip_codebook_upload: bool,
    ) -> Result<Self, String> {
        let names = file.header().names.clone().ok_or("FITQ drafter names 누락")?;
        let skip_book = |t: &str| {
            skip_codebook_upload
                && (t == "candidate_selector.predecessor_codebook"
                    || t == "candidate_selector.successor_codebook")
        };
        let (buf, ptrs, vram_bytes) = upload_parts(driver, context, &file, &skip_book, false, false)?;
        let mut fc = proj_binding(&file, &ptrs, "fc.weight")?;
        if fc.mode != FITQ_MODE_PLAIN8 {
            fc.splitws = low_sm_cap(fc.n, 6);
        }
        let hidden_norm = exact_ptr(&file, &ptrs, "hidden_norm.weight")?;
        let norm = exact_ptr(&file, &ptrs, "norm.weight")?;
        // plain8 selector/conv 투영은 타일이 2~13개뿐이라 split-K로 SM을 채운다.
        let selector_hidden = with_splitws(
            proj_binding(&file, &ptrs, "candidate_selector.hidden_projection.weight")?,
            13,
        );
        let prefix = names.layers.clone();
        let mut layers = Vec::with_capacity(5);
        for l in 0..5 {
            let p = format!("{prefix}{l}.");
            let mut attn_q = proj_binding(&file, &ptrs, &format!("{p}self_attn.q_proj.weight"))?;
            if attn_q.mode != FITQ_MODE_PLAIN8 {
                attn_q.splitws = low_sm_cap(attn_q.n, 5);
            }
            let mut ffn_down =
                proj_binding(&file, &ptrs, &format!("{p}mlp.down_proj.weight"))?;
            if ffn_down.mode != FITQ_MODE_PLAIN8 {
                ffn_down.splitws =
                    low_sm_cap(ffn_down.n, if ffn_down.mode == FITQ_MODE_T2 { 4 } else { 3 });
            }
            layers.push(FitqDrafterLayer {
                attn_norm: exact_ptr(&file, &ptrs, &format!("{p}input_layernorm.weight"))?,
                post_attention_norm: exact_ptr(
                    &file,
                    &ptrs,
                    &format!("{p}post_attention_layernorm.weight"),
                )?,
                q_norm: exact_ptr(&file, &ptrs, &format!("{p}self_attn.q_norm.weight"))?,
                k_norm: exact_ptr(&file, &ptrs, &format!("{p}self_attn.k_norm.weight"))?,
                attn_conv_base: exact_ptr(
                    &file,
                    &ptrs,
                    &format!("{p}attention_conv.base_kernel"),
                )?,
                attn_conv: with_splitws(
                    proj_binding(&file, &ptrs, &format!("{p}attention_conv.kernel_projection.weight"))?,
                    6,
                ),
                ffn_conv_base: exact_ptr(&file, &ptrs, &format!("{p}mlp_conv.base_kernel"))?,
                ffn_conv: with_splitws(
                    proj_binding(&file, &ptrs, &format!("{p}mlp_conv.kernel_projection.weight"))?,
                    6,
                ),
                attn_q,
                attn_k: with_splitws(
                    proj_binding(&file, &ptrs, &format!("{p}self_attn.k_proj.weight"))?,
                    6,
                ),
                attn_v: with_splitws(
                    proj_binding(&file, &ptrs, &format!("{p}self_attn.v_proj.weight"))?,
                    6,
                ),
                // 52개 타일만으로는 SM이 남는다. 3분할로 두 블록씩 배치한다.
                attn_o: with_splitws(
                    proj_binding(&file, &ptrs, &format!("{p}self_attn.o_proj.weight"))?,
                    3,
                ),
                ffn_gate: proj_binding(&file, &ptrs, &format!("{p}mlp.gate_proj.weight"))?,
                ffn_up: proj_binding(&file, &ptrs, &format!("{p}mlp.up_proj.weight"))?,
                ffn_down,
            });
        }
        // selector 코드북(pred/succ): plain8은 적재 시 BF16으로 디코드, exact BF16은 그대로 쓴다.
        let mut _codebook_bufs = Vec::new();
        let decode_book = |name: &str,
                           bufs: &mut Vec<DeviceBuf<'a>>|
         -> Result<u64, String> {
            let meta = file
                .tensor(name)
                .ok_or_else(|| format!("FITQ 코드북 누락: {name}"))?;
            // exact BF16 코드북이 이미 업로드됐으면 그 주소를 그대로 쓴다(load_v2와 동일).
            if matches!(&meta.kind, FitqKind::Exact { dtype } if dtype == "BF16") {
                let ptr = ptrs.opt(name, "data");
                if ptr != 0 {
                    let len = file
                        .part_bytes(name, "data")
                        .map_err(|e| format!("FITQ 코드북 data 조회 실패 {name}: {e}"))?
                        .len();
                    check_exact_bf16_book(meta, len)?;
                    return Ok(ptr);
                }
            }
            let decoded = selector_book_bf16(meta, |part| {
                file.part_bytes(name, part)
                    .map_err(|e| format!("FITQ 코드북 {part} 조회 실패 {name}: {e}"))
            })?;
            let dev = driver
                .mem_alloc(decoded.len())
                .map_err(|e| format!("FITQ 코드북 VRAM 할당 실패 {name}: {e}"))?;
            let stream = driver
                .stream_create(CU_STREAM_NON_BLOCKING)
                .map_err(|e| format!("FITQ 코드북 스트림 실패: {e}"))?;
            dev.copy_from_host(&decoded, &stream)
                .map_err(|e| format!("FITQ 코드북 복사 실패 {name}: {e}"))?;
            stream
                .synchronize()
                .map_err(|e| format!("FITQ 코드북 동기화 실패 {name}: {e}"))?;
            let ptr = dev.as_raw();
            bufs.push(dev);
            Ok(ptr)
        };
        // DDTree off(저-VRAM 12GB급 기본)이면 코드북(BF16 ~201 MiB)을 적재하지 않는다.
        // 이때 선형 체인 드래프트는 selector 호환성 가산 없이 Top-1 경로를 쓴다(검증은 무손실).
        let (selector_pred, selector_succ) = if load_selector {
            (
                decode_book("candidate_selector.predecessor_codebook", &mut _codebook_bufs)?,
                decode_book("candidate_selector.successor_codebook", &mut _codebook_bufs)?,
            )
        } else {
            (0, 0)
        };
        Ok(Self {
            _buf: Some(buf),
            _v2_arena: None,
            _codebook_bufs,
            file: Some(file),
            is_fitq2: false,
            hot_vocab_ptr: None,
            hot_vocab_len: 0,
            fc,
            hidden_norm,
            norm,
            selector_hidden,
            selector_pred,
            selector_succ,
            layers,
            vram_bytes,
        })
    }

    /// FITQ 2.0 DFlash2 드래프터(`fq4`/`fq5`/`fq6`/`plain8` 혼합 + 선택적 `hot_vocab`)를 VRAM에 적재한다.
    pub fn load_v2(
        driver: &'a CudaDriver,
        context: CUcontext,
        pack: Arc<Fitq2Pack>,
        load_selector: bool,
        skip_codebook_upload: bool,
    ) -> Result<Self, String> {
        let prefix = pack.manifest().names.layers.clone();
        let skip_book = |t: &str| {
            skip_codebook_upload
                && (t == "candidate_selector.predecessor_codebook"
                    || t == "candidate_selector.successor_codebook")
        };
        let arena = Fitq2GpuArena::load(driver, context, &pack, |t, _| !skip_book(t))?;

        let fc = FitqProjBinding::from_v2(arena.proj_binding("fc.weight")?);
        let hidden_norm = arena.exact_ptr("hidden_norm.weight")?;
        let norm = arena.exact_ptr("norm.weight")?;
        let selector_hidden =
            FitqProjBinding::from_v2(arena.proj_binding("candidate_selector.hidden_projection.weight")?);

        // 선택적 `hot_vocab` (`exact U32`, K % 128 == 0) 지원
        let (hot_vocab_ptr, hot_vocab_len) = if let Some(hv_meta) = pack.tensor("hot_vocab") {
            let ptr = arena.exact_ptr("hot_vocab")?;
            let len = hv_meta
                .shape
                .first()
                .copied()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| "FITQ2 drafter hot_vocab shape 오류".to_string())?;
            (Some(ptr), len)
        } else {
            (None, 0)
        };

        let mut num_layers = 0usize;
        while pack
            .tensor(&format!("{prefix}{num_layers}.self_attn.q_proj.weight"))
            .is_some()
        {
            num_layers += 1;
            if num_layers >= 5 {
                break;
            }
        }
        if num_layers == 0 {
            return Err(format!(
                "FITQ2 DFlash2 드래프터 레이어 누락(prefix={prefix})"
            ));
        }

        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let p = format!("{prefix}{l}.");
            layers.push(FitqDrafterLayer {
                attn_norm: arena.exact_ptr(&format!("{p}input_layernorm.weight"))?,
                post_attention_norm: arena.exact_ptr(&format!("{p}post_attention_layernorm.weight"))?,
                q_norm: arena.exact_ptr(&format!("{p}self_attn.q_norm.weight"))?,
                k_norm: arena.exact_ptr(&format!("{p}self_attn.k_norm.weight"))?,
                attn_conv_base: arena.exact_ptr(&format!("{p}attention_conv.base_kernel"))?,
                attn_conv: FitqProjBinding::from_v2(
                    arena.proj_binding(&format!("{p}attention_conv.kernel_projection.weight"))?,
                ),
                ffn_conv_base: arena.exact_ptr(&format!("{p}mlp_conv.base_kernel"))?,
                ffn_conv: FitqProjBinding::from_v2(
                    arena.proj_binding(&format!("{p}mlp_conv.kernel_projection.weight"))?,
                ),
                attn_q: FitqProjBinding::from_v2(
                    arena.proj_binding(&format!("{p}self_attn.q_proj.weight"))?,
                ),
                attn_k: FitqProjBinding::from_v2(
                    arena.proj_binding(&format!("{p}self_attn.k_proj.weight"))?,
                ),
                attn_v: FitqProjBinding::from_v2(
                    arena.proj_binding(&format!("{p}self_attn.v_proj.weight"))?,
                ),
                attn_o: FitqProjBinding::from_v2(
                    arena.proj_binding(&format!("{p}self_attn.o_proj.weight"))?,
                ),
                ffn_gate: FitqProjBinding::from_v2(
                    arena.proj_binding(&format!("{p}mlp.gate_proj.weight"))?,
                ),
                ffn_up: FitqProjBinding::from_v2(
                    arena.proj_binding(&format!("{p}mlp.up_proj.weight"))?,
                ),
                ffn_down: FitqProjBinding::from_v2(
                    arena.proj_binding(&format!("{p}mlp.down_proj.weight"))?,
                ),
            });
        }

        let mut _codebook_bufs = Vec::new();
        let mut codebook_vram = 0u64;
        let decode_book_v2 = |name: &str,
                              bufs: &mut Vec<DeviceBuf<'a>>,
                              bytes_acc: &mut u64|
         -> Result<u64, String> {
            let meta = pack
                .tensor(name)
                .ok_or_else(|| format!("FITQ2 코드북 누락: {name}"))?;
            let decoded: Vec<u8> = match &meta.storage {
                Fitq2Storage::Exact { dtype } if dtype == "BF16" => {
                    if let Ok(ptr) = arena.exact_ptr(name) {
                        return Ok(ptr);
                    }
                    pack.part_bytes(name, "data")
                        .map_err(|e| format!("FITQ2 코드북 data 조회 실패 {name}: {e}"))?
                        .to_vec()
                }
                Fitq2Storage::Plain8 { .. } => {
                    let rows = meta.shape[0] as usize;
                    let cols = meta.shape[1] as usize;
                    let u8s = pack
                        .part_bytes(name, "u8")
                        .map_err(|e| format!("FITQ2 코드북 u8 조회 실패 {name}: {e}"))?;
                    let sr = pack
                        .part_bytes(name, "s_row")
                        .map_err(|e| format!("FITQ2 코드북 s_row 조회 실패 {name}: {e}"))?;
                    let mut out = Vec::with_capacity(rows * cols * 2);
                    for r in 0..rows {
                        let scale = f32::from_le_bytes([
                            sr[r * 4],
                            sr[r * 4 + 1],
                            sr[r * 4 + 2],
                            sr[r * 4 + 3],
                        ]);
                        for &u in &u8s[r * cols..(r + 1) * cols] {
                            let v = scale * (u as i32 - 128) as f32;
                            out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                        }
                    }
                    out
                }
                Fitq2Storage::Int8Row => {
                    let rows = meta.shape[0] as usize;
                    let cols = meta.shape[1] as usize;
                    let u8s = pack
                        .part_bytes(name, "u8")
                        .map_err(|e| format!("FITQ2 코드북 u8 조회 실패 {name}: {e}"))?;
                    let sc = pack
                        .part_bytes(name, "scale")
                        .map_err(|e| format!("FITQ2 코드북 scale 조회 실패 {name}: {e}"))?;
                    let mut out = Vec::with_capacity(rows * cols * 2);
                    for r in 0..rows {
                        let scale = f16_to_f32(u16::from_le_bytes([sc[r * 2], sc[r * 2 + 1]]));
                        for &u in &u8s[r * cols..(r + 1) * cols] {
                            let v = scale * (u as i32 - 128) as f32;
                            out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                        }
                    }
                    out
                }
                other => {
                    return Err(format!(
                        "FITQ2 코드북 {name}: 미지원 storage {other:?}"
                    ));
                }
            };
            driver
                .ctx_set_current(context)
                .map_err(|e| format!("FITQ2 코드북 컨텍스트 실패: {e}"))?;
            let dev = driver
                .mem_alloc(decoded.len())
                .map_err(|e| format!("FITQ2 코드북 VRAM 할당 실패 {name}: {e}"))?;
            let stream = driver
                .stream_create(CU_STREAM_NON_BLOCKING)
                .map_err(|e| format!("FITQ2 코드북 스트림 실패: {e}"))?;
            dev.copy_from_host(&decoded, &stream)
                .map_err(|e| format!("FITQ2 코드북 복사 실패 {name}: {e}"))?;
            stream
                .synchronize()
                .map_err(|e| format!("FITQ2 코드북 동기화 실패 {name}: {e}"))?;
            let ptr = dev.as_raw();
            *bytes_acc += decoded.len() as u64;
            bufs.push(dev);
            Ok(ptr)
        };

        let (selector_pred, selector_succ) = if load_selector
            && pack
                .tensor("candidate_selector.predecessor_codebook")
                .is_some()
            && pack
                .tensor("candidate_selector.successor_codebook")
                .is_some()
        {
            (
                decode_book_v2(
                    "candidate_selector.predecessor_codebook",
                    &mut _codebook_bufs,
                    &mut codebook_vram,
                )?,
                decode_book_v2(
                    "candidate_selector.successor_codebook",
                    &mut _codebook_bufs,
                    &mut codebook_vram,
                )?,
            )
        } else {
            (0, 0)
        };

        let vram_bytes = arena.total_vram_bytes() + codebook_vram;
        Ok(Self {
            _buf: None,
            _v2_arena: Some(arena),
            _codebook_bufs,
            file: None,
            is_fitq2: true,
            hot_vocab_ptr,
            hot_vocab_len,
            fc,
            hidden_norm,
            norm,
            selector_hidden,
            selector_pred,
            selector_succ,
            layers,
            vram_bytes,
        })
    }
}

// MUSE_HIDDEN_SIZE/MUSE_INTERMEDIATE_SIZE가 드래프터 계약과 동일함을 컴파일 타임 확인.
const _: () = assert!(MUSE_HIDDEN_SIZE == 6656);
const _: () = assert!(MUSE_INTERMEDIATE_SIZE == 19968);

/// 투영에 split-K 분할 수를 지정한다(T4/T2/plain8 모두 K%128==0일 때 split-K 지원).
fn with_splitws(mut fb: FitqProjBinding, splits: u32) -> FitqProjBinding {
    fb.splitws = low_sm_cap(fb.n, splits);
    fb
}

/// 저-SM 카드(`DS_LOW_SM=1`, SM<=36: RTX 3060 28 SM 등)는 split-K 병합 오버헤드가 크므로
/// 분할 수를 `min(splitws, 2)`(K/V N=256은 `min(splitws, 6)`)로 줄인다. 그 외는 그대로다.
pub fn low_sm_cap_for(low_sm: bool, n: u32, splits: u32) -> u32 {
    if !low_sm {
        return splits;
    }
    splits.min(if n == 256 { 6 } else { 2 })
}

fn low_sm_cap(n: u32, splits: u32) -> u32 {
    low_sm_cap_for(std::env::var("DS_LOW_SM").ok().as_deref() == Some("1"), n, splits)
}

#[cfg(test)]
mod low_sm_tests {
    use super::{
        lm_head_mode_ok, lm_head_svd_missing_message, low_sm_cap_for, FITQ_MODE_PLAIN8,
        FITQ_MODE_T2, FITQ_MODE_T3, FITQ_MODE_T4,
    };

    #[test]
    fn lm_head_mode_accepts_plain8_and_t4_for_svd_head() {
        // FITQ-t3(저-VRAM) 본체의 t4 LM-head도 SVD 드래프터 헤드를 적재한다.
        assert!(lm_head_mode_ok(FITQ_MODE_PLAIN8));
        assert!(lm_head_mode_ok(FITQ_MODE_T4));
        assert!(!lm_head_mode_ok(FITQ_MODE_T2));
        assert!(!lm_head_mode_ok(FITQ_MODE_T3));
    }

    #[test]
    fn low_sm_caps_splitws() {
        assert_eq!(low_sm_cap_for(false, 4096, 4), 4);
        assert_eq!(low_sm_cap_for(false, 256, 13), 13);
        assert_eq!(low_sm_cap_for(true, 4096, 4), 2);
        assert_eq!(low_sm_cap_for(true, 6656, 3), 2);
        assert_eq!(low_sm_cap_for(true, 6656, 1), 1);
        assert_eq!(low_sm_cap_for(true, 256, 13), 6);
    }

    #[test]
    fn svd_missing_message_has_speed_impact_and_download_guide() {
        let msg = lm_head_svd_missing_message(std::path::Path::new("/m/model"));
        assert!(msg.contains("lmhead_svd512.bin"));
        assert!(msg.contains("125 → 70 tok/s"));
        assert!(msg.contains("releases/tag/v2.0.0"));
        assert!(msg.contains("DS_DRAFT_SVD_PATH"));
        assert!(msg.contains("\"draft_svd\": true"));
        assert!(msg.contains("/m/model"));
    }
}

#[cfg(test)]
mod selector_book_tests {
    use super::{f32_to_bf16_bits, selector_book_bf16};
    use ds_core::fitq_pack::{FitqKind, FitqTensorMeta};
    use std::collections::BTreeMap;

    fn meta(kind: FitqKind, shape: Vec<u64>) -> FitqTensorMeta {
        FitqTensorMeta {
            name: "candidate_selector.predecessor_codebook".into(),
            kind,
            layer: -1,
            role: "draft".into(),
            shape,
            parts: BTreeMap::new(),
            offset: 0,
            nbytes: 0,
            sha256: String::new(),
            rot_in: 1,
            rot_out: 1,
            sign_ref: None,
            unit: None,
            centre: None,
            effort: None,
            l: None,
            ks: None,
            v: None,
        }
    }

    fn bf16(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|&x| f32_to_bf16_bits(x).to_le_bytes()).collect()
    }

    #[test]
    fn plain8_book_decodes_to_bf16() {
        // 2x2, s_row = [1.0, 0.5](fp16), u8 128 기준 부호화.
        let m = meta(FitqKind::Plain8, vec![2, 2]);
        let u8s = [129u8, 126, 132, 128];
        let s_row = [0x00u8, 0x3c, 0x00, 0x38];
        let out = selector_book_bf16(&m, |p| match p {
            "u8" => Ok(&u8s[..]),
            "s_row" => Ok(&s_row[..]),
            _ => Err(format!("unexpected {p}")),
        })
        .unwrap();
        assert_eq!(out, bf16(&[1.0, -2.0, 2.0, 0.0]));
    }

    #[test]
    fn exact_bf16_book_is_passed_through() {
        let m = meta(FitqKind::Exact { dtype: "BF16".into() }, vec![2, 3]);
        let data = bf16(&[0.5, -1.0, 3.0, 0.0, 7.0, -0.25]);
        let out = selector_book_bf16(&m, |p| match p {
            "data" => Ok(&data[..]),
            _ => Err(format!("unexpected {p}")),
        })
        .unwrap();
        assert_eq!(out, data);
    }

    #[test]
    fn exact_bf16_book_rejects_wrong_size_and_rank() {
        let data = vec![0u8; 10];
        let m = meta(FitqKind::Exact { dtype: "BF16".into() }, vec![2, 3]);
        let e = selector_book_bf16(&m, |_| Ok(&data[..])).unwrap_err();
        assert!(e.contains("크기 불일치"), "{e}");
        let m = meta(FitqKind::Exact { dtype: "BF16".into() }, vec![5]);
        let e = selector_book_bf16(&m, |_| Ok(&data[..])).unwrap_err();
        assert!(e.contains("shape"), "{e}");
    }

    #[test]
    fn book_rejects_unsupported_dtype_and_kind() {
        let data = vec![0u8; 24];
        let m = meta(FitqKind::Exact { dtype: "F32".into() }, vec![2, 3]);
        assert!(selector_book_bf16(&m, |_| Ok(&data[..])).unwrap_err().contains("미지원"));
        let m = meta(FitqKind::Int8Row, vec![2, 3]);
        assert!(selector_book_bf16(&m, |_| Ok(&data[..])).unwrap_err().contains("미지원"));
    }
}

#[cfg(test)]
mod fitq2_muse_tests {
    use super::*;
    use crate::fitq2_exec::{fitq2_a8_scratch_layout, Fitq2Kernels};
    use crate::fitq2_weights::{plan_gpu_slabs, Fitq2ArenaIndex};
    use ds_core::fitq2_pack::{
        compute_weights_sha256, decode_fq_matrix, factored_epilogue, quantize_a8_blocks,
        signed_i8_plain8, signed_i8_q, FQ2_CODE_FQ3, FQ2_CODE_FQ4, FQ2_CODE_FQ5, FQ2_CODE_FQ6,
    };
    use serde_json::{json, Map, Value};
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    const ZERO_SHA: &str = "0000000000000000000000000000000000000000000000000000000000000000";

    fn temp_dir(tag: &str) -> PathBuf {
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "ds86_muse_v2_{}_{}_{tag}",
            std::process::id(),
            ns
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn u32s_bytes(v: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 4);
        for x in v {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    fn f32s_bytes(v: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 4);
        for x in v {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    fn bf16s_bytes(v: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 2);
        for &x in v {
            out.extend_from_slice(&f32_to_bf16_bits(x).to_le_bytes());
        }
        out
    }

    fn build_safetensors_file(tensors: &[(&str, &str, Vec<u64>, Vec<u8>)]) -> (Vec<u8>, u64) {
        let mut header = Map::new();
        header.insert(
            "__metadata__".to_string(),
            json!({
                "format": "fitq",
                "version": "2.0",
                "tile_order": "input_major",
                "manifest": "fitq_manifest.json"
            }),
        );
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = data.len() as u64;
            data.extend_from_slice(bytes);
            let end = data.len() as u64;
            header.insert(
                (*name).to_string(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end]
                }),
            );
        }
        let base = serde_json::to_vec(&Value::Object(header)).unwrap();
        let pad = (256 - ((8 + base.len()) % 256)) % 256;
        let mut header_bytes = base;
        header_bytes.extend(std::iter::repeat(b' ').take(pad));
        let header_len = header_bytes.len() as u64;
        let data_offset = 8 + header_len;
        let mut out = Vec::new();
        out.extend_from_slice(&header_len.to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&data);
        (out, data_offset)
    }

    fn deterministic_words(n: usize, seed: u32) -> Vec<u32> {
        let mut s = seed.wrapping_mul(0x9E37_79B9) ^ 0xA5A5_1357;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                s
            })
            .collect()
    }

    fn deterministic_srow(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| 0.05 + 0.002 * (((i + seed * 7) % 19) as f32))
            .collect()
    }

    fn fht128_cpu(buf: &mut [f32]) {
        assert_eq!(buf.len(), 128);
        let mut h = 1usize;
        while h < 128 {
            let mut i = 0;
            while i < 128 {
                for j in i..i + h {
                    let a = buf[j];
                    let b = buf[j + h];
                    buf[j] = a + b;
                    buf[j + h] = a - b;
                }
                i += 2 * h;
            }
            h *= 2;
        }
        let norm = (128.0f32).sqrt().recip();
        for x in buf.iter_mut() {
            *x *= norm;
        }
    }

    fn apply_signs_cpu(buf: &mut [f32], signs: &[u32]) {
        for (i, v) in buf.iter_mut().enumerate() {
            if (signs[i >> 5] >> (i & 31)) & 1 != 0 {
                *v = -*v;
            }
        }
    }

    struct MiniBuilder {
        shards: [Vec<(String, &'static str, Vec<u64>, Vec<u8>)>; 2],
        tensors: Map<String, Value>,
        tensor_sha: BTreeMap<String, String>,
    }

    impl MiniBuilder {
        fn new() -> Self {
            Self {
                shards: [Vec::new(), Vec::new()],
                tensors: Map::new(),
                tensor_sha: BTreeMap::new(),
            }
        }

        fn add_signs(&mut self, name: String, n: u64, layer: Option<usize>, seed: u32) {
            let words = deterministic_words(((n + 31) / 32) as usize, seed);
            let st_key = format!("{name}.bits");
            self.shards[0].push((
                st_key.clone(),
                "U32",
                vec![(n + 31) / 32],
                u32s_bytes(&words),
            ));
            let rec = json!({
                "kind": "signs",
                "layer": layer.map(|l| l as i64).unwrap_or(-1),
                "parts": { "bits": st_key },
                "role": "signs",
                "shape": [n],
                "shard": 0,
                "block": 128,
                "n": n
            });
            self.tensors.insert(name.clone(), rec);
            self.tensor_sha.insert(name, ZERO_SHA.to_string());
        }

        #[allow(clippy::too_many_arguments)]
        fn add_packed(
            &mut self,
            shard_idx: usize,
            name: String,
            layer: Option<usize>,
            role: &str,
            n: u64,
            k: u64,
            code: FqCode,
            sign_in: String,
            rot_out: u64,
            seed: u32,
        ) {
            let kt = (k / 16) as usize;
            let nt = (n / 16) as usize;
            let w = code.words_per_tile();
            let words = deterministic_words(kt * nt * w, seed);
            let s_row = deterministic_srow(n as usize, seed as usize);
            let k_streams = format!("{name}.streams");
            let k_srow = format!("{name}.s_row");
            self.shards[shard_idx].push((
                k_streams.clone(),
                "U32",
                vec![k / 16, n / 16, w as u64],
                u32s_bytes(&words),
            ));
            self.shards[shard_idx].push((k_srow.clone(), "F32", vec![n], f32s_bytes(&s_row)));
            let mut parts = json!({ "streams": k_streams, "s_row": k_srow });
            if rot_out > 1 {
                let k_os = format!("{name}.out_signs");
                let os_words = deterministic_words(((n + 31) / 32) as usize, seed + 99);
                self.shards[shard_idx].push((
                    k_os.clone(),
                    "U32",
                    vec![(n + 31) / 32],
                    u32s_bytes(&os_words),
                ));
                parts["out_signs"] = json!(k_os);
            }
            let unit = f32::from_bits(code.default_unit_bits()) as f64;
            let rec = json!({
                "kind": "packed",
                "layer": layer.map(|l| l as i64).unwrap_or(-1),
                "parts": parts,
                "role": role,
                "shape": [n, k],
                "shard": shard_idx,
                "code": code.name(),
                "effort": "1x",
                "rot_in": 128,
                "rot_out": rot_out,
                "sign_in": sign_in,
                "tile_order": "input_major",
                "unit": unit
            });
            self.tensors.insert(name.clone(), rec);
            self.tensor_sha.insert(name, ZERO_SHA.to_string());
        }

        fn add_plain8(
            &mut self,
            shard_idx: usize,
            name: String,
            role: &str,
            n: u64,
            k: u64,
            sign_in: &str,
            seed: usize,
        ) {
            let u8s: Vec<u8> = (0..(n * k) as usize)
                .map(|i| ((i * 13 + seed) % 256) as u8)
                .collect();
            let sr = deterministic_srow(n as usize, seed);
            let k_u8 = format!("{name}.u8");
            let k_sr = format!("{name}.s_row");
            self.shards[shard_idx].push((k_u8.clone(), "U8", vec![n, k], u8s));
            self.shards[shard_idx].push((k_sr.clone(), "F32", vec![n], f32s_bytes(&sr)));
            self.tensors.insert(
                name.clone(),
                json!({
                    "kind": "plain8",
                    "layer": -1,
                    "parts": { "u8": k_u8, "s_row": k_sr },
                    "role": role,
                    "shape": [n, k],
                    "shard": shard_idx,
                    "rot_in": 128,
                    "rot_out": 1,
                    "sign_in": sign_in
                }),
            );
            self.tensor_sha.insert(name, ZERO_SHA.to_string());
        }

        fn add_exact(
            &mut self,
            shard_idx: usize,
            name: String,
            layer: Option<usize>,
            dtype: &'static str,
            shape: Vec<u64>,
            bytes: Vec<u8>,
        ) {
            self.shards[shard_idx].push((name.clone(), dtype, shape.clone(), bytes));
            let rec = json!({
                "kind": "exact",
                "layer": layer.map(|l| l as i64).unwrap_or(-1),
                "dtype": dtype,
                "parts": { "data": name },
                "role": "norm",
                "shape": shape,
                "shard": shard_idx
            });
            self.tensors.insert(name.clone(), rec);
            self.tensor_sha.insert(name, ZERO_SHA.to_string());
        }
    }

    /// 2층 합성 미니 Muse FITQ 2.0 체크포인트(`fq4` + `fq3` + `plain8` 혼합, 2샤드)를 생성한다.
    fn build_mini_muse_v2(dir: &Path, num_layers: usize) {
        const H: u64 = 128;
        const INTER: u64 = 256;
        const VOCAB: u64 = 128;
        let mut b = MiniBuilder::new();
        let prefix = "model.language_model.layers.";
        let ones_h = bf16s_bytes(&vec![0.125f32; H as usize]);

        for l in 0..num_layers {
            let s_attn = format!("L{l}.in.attn");
            let s_o = format!("L{l}.in.o");
            let s_ffn = format!("L{l}.in.ffn");
            let s_down = format!("L{l}.in.down");
            b.add_signs(s_attn.clone(), H, Some(l), (l as u32) * 10 + 1);
            b.add_signs(s_o.clone(), H, Some(l), (l as u32) * 10 + 2);
            b.add_signs(s_ffn.clone(), H, Some(l), (l as u32) * 10 + 3);
            b.add_signs(s_down.clone(), INTER, Some(l), (l as u32) * 10 + 4);

            let p = format!("{prefix}{l}.");
            for norm in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "pre_feedforward_layernorm.weight",
                "post_feedforward_layernorm.weight",
            ] {
                b.add_exact(1, format!("{p}{norm}"), Some(l), "BF16", vec![H], ones_h.clone());
            }
            // fq4 / fq3 혼합
            b.add_packed(0, format!("{p}self_attn.q_proj.weight"), Some(l), "attn", H, H, FqCode::Fq4, s_attn.clone(), 128, (l as u32) * 30 + 1);
            b.add_packed(0, format!("{p}self_attn.k_proj.weight"), Some(l), "attn", H, H, FqCode::Fq3, s_attn.clone(), 128, (l as u32) * 30 + 2);
            b.add_packed(0, format!("{p}self_attn.v_proj.weight"), Some(l), "attn", H, H, FqCode::Fq3, s_attn.clone(), 128, (l as u32) * 30 + 3);
            b.add_packed(0, format!("{p}self_attn.gate_proj.weight"), Some(l), "attn", H, H, FqCode::Fq3, s_attn, 128, (l as u32) * 30 + 4);
            b.add_packed(0, format!("{p}self_attn.o_proj.weight"), Some(l), "attn", H, H, FqCode::Fq4, s_o, 128, (l as u32) * 30 + 5);
            b.add_packed(0, format!("{p}mlp.gate_proj.weight"), Some(l), "mlp", INTER, H, FqCode::Fq4, s_ffn.clone(), 128, (l as u32) * 30 + 6);
            b.add_packed(0, format!("{p}mlp.up_proj.weight"), Some(l), "mlp", INTER, H, FqCode::Fq3, s_ffn, 128, (l as u32) * 30 + 7);
            b.add_packed(0, format!("{p}mlp.down_proj.weight"), Some(l), "mlp", H, INTER, FqCode::Fq4, s_down, 128, (l as u32) * 30 + 8);
        }

        b.add_exact(1, "model.language_model.norm.weight".to_string(), None, "BF16", vec![H], ones_h);
        let embed_vals: Vec<f32> = (0..(VOCAB * H) as usize)
            .map(|i| ((i % 37) as f32 - 18.0) * 0.0625)
            .collect();
        b.add_exact(
            1,
            "model.language_model.embed_tokens.weight".to_string(),
            None,
            "BF16",
            vec![VOCAB, H],
            bf16s_bytes(&embed_vals),
        );
        b.add_signs("lm.in".to_string(), H, None, 777);
        b.add_plain8(1, "lm_head.weight".to_string(), "head", VOCAB, H, "lm.in", 88);

        let s0_refs: Vec<(&str, &str, Vec<u64>, Vec<u8>)> = b.shards[0]
            .iter()
            .map(|(k, d, s, v)| (k.as_str(), *d, s.clone(), v.clone()))
            .collect();
        let s1_refs: Vec<(&str, &str, Vec<u64>, Vec<u8>)> = b.shards[1]
            .iter()
            .map(|(k, d, s, v)| (k.as_str(), *d, s.clone(), v.clone()))
            .collect();
        let (s0_bytes, off0) = build_safetensors_file(&s0_refs);
        let (s1_bytes, off1) = build_safetensors_file(&s1_refs);
        let f0 = "model-00001-of-00002.safetensors";
        let f1 = "model-00002-of-00002.safetensors";
        std::fs::write(dir.join(f0), &s0_bytes).unwrap();
        std::fs::write(dir.join(f1), &s1_bytes).unwrap();

        let wsha = compute_weights_sha256(&b.tensors, &b.tensor_sha).unwrap();
        let manifest = json!({
            "format": "FITQ",
            "version": 2,
            "tile_order": "input_major",
            "meta": {
                "snapshot": "2.0",
                "partial": null,
                "a8_block_size": 128,
                "names": {
                    "layers": prefix,
                    "embedding": "model.language_model.embed_tokens.weight",
                    "head": "lm_head.weight",
                    "experts": "mlp.experts."
                },
                "model": {
                    "model_type": "muse_glimmer",
                    "config_sha256": ZERO_SHA
                },
                "shards": [
                    { "file": f0, "bytes": s0_bytes.len(), "data_offset": off0, "sha256": ZERO_SHA, "group": "weights" },
                    { "file": f1, "bytes": s1_bytes.len(), "data_offset": off1, "sha256": ZERO_SHA, "group": "aux" }
                ],
                "weights_sha256": wsha,
                "signature": ZERO_SHA,
                "tensor_sha256": b.tensor_sha
            },
            "tensors": b.tensors
        });
        std::fs::write(
            dir.join("fitq_manifest.json"),
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();
    }

    /// 합성 1층 FITQ 2.0 DFlash2 드래프터(`fq4`/`fq5`/`fq6`/`plain8` + `hot_vocab`) 생성.
    fn build_mini_drafter_v2(dir: &Path) {
        const H: u64 = 128;
        let mut b = MiniBuilder::new();
        b.add_signs("d.in".to_string(), H, None, 505);
        let bf16_h = bf16s_bytes(&vec![1.0f32; H as usize]);
        b.add_exact(0, "hidden_norm.weight".to_string(), None, "BF16", vec![H], bf16_h.clone());
        b.add_exact(0, "norm.weight".to_string(), None, "BF16", vec![H], bf16_h.clone());
        let hv_u32: Vec<u32> = (0..128u32).collect();
        b.add_exact(0, "hot_vocab".to_string(), None, "U32", vec![128], u32s_bytes(&hv_u32));

        b.add_packed(0, "fc.weight".to_string(), None, "draft", H, H, FqCode::Fq6, "d.in".to_string(), 1, 11);
        b.add_plain8(0, "candidate_selector.hidden_projection.weight".to_string(), "draft", H, H, "d.in", 12);

        let p = "layers.0.";
        for norm in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
            "attention_conv.base_kernel",
            "mlp_conv.base_kernel",
        ] {
            b.add_exact(0, format!("{p}{norm}"), Some(0), "BF16", vec![H], bf16_h.clone());
        }
        b.add_plain8(0, format!("{p}attention_conv.kernel_projection.weight"), "draft", H, H, "d.in", 21);
        b.add_plain8(0, format!("{p}mlp_conv.kernel_projection.weight"), "draft", H, H, "d.in", 22);
        b.add_packed(0, format!("{p}self_attn.q_proj.weight"), Some(0), "draft", H, H, FqCode::Fq4, "d.in".to_string(), 1, 23);
        b.add_packed(0, format!("{p}self_attn.k_proj.weight"), Some(0), "draft", H, H, FqCode::Fq5, "d.in".to_string(), 1, 24);
        b.add_packed(0, format!("{p}self_attn.v_proj.weight"), Some(0), "draft", H, H, FqCode::Fq5, "d.in".to_string(), 1, 25);
        b.add_packed(0, format!("{p}self_attn.o_proj.weight"), Some(0), "draft", H, H, FqCode::Fq6, "d.in".to_string(), 1, 26);
        b.add_packed(0, format!("{p}mlp.gate_proj.weight"), Some(0), "draft", H, H, FqCode::Fq4, "d.in".to_string(), 1, 27);
        b.add_packed(0, format!("{p}mlp.up_proj.weight"), Some(0), "draft", H, H, FqCode::Fq5, "d.in".to_string(), 1, 28);
        b.add_packed(0, format!("{p}mlp.down_proj.weight"), Some(0), "draft", H, H, FqCode::Fq6, "d.in".to_string(), 1, 29);

        let refs: Vec<(&str, &str, Vec<u64>, Vec<u8>)> = b.shards[0]
            .iter()
            .map(|(k, d, s, v)| (k.as_str(), *d, s.clone(), v.clone()))
            .collect();
        let (bytes, off) = build_safetensors_file(&refs);
        let f0 = "drafter-00001-of-00001.safetensors";
        std::fs::write(dir.join(f0), &bytes).unwrap();
        let wsha = compute_weights_sha256(&b.tensors, &b.tensor_sha).unwrap();
        let manifest = json!({
            "format": "FITQ",
            "version": 2,
            "tile_order": "input_major",
            "meta": {
                "snapshot": "2.0",
                "partial": null,
                "a8_block_size": 128,
                "names": {
                    "layers": "layers.",
                    "embedding": "unused",
                    "head": "unused",
                    "experts": "mlp.experts."
                },
                "model": {
                    "model_type": "muse_dflash2",
                    "config_sha256": ZERO_SHA
                },
                "shards": [
                    { "file": f0, "bytes": bytes.len(), "data_offset": off, "sha256": ZERO_SHA, "group": "draft" }
                ],
                "weights_sha256": wsha,
                "signature": ZERO_SHA,
                "tensor_sha256": b.tensor_sha
            },
            "tensors": b.tensors
        });
        std::fs::write(
            dir.join("fitq_manifest.json"),
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn mini_muse_v2_cpu_layout_bindings_and_host_embed() {
        let dir = temp_dir("cpu_2l");
        build_mini_muse_v2(&dir, 2);
        assert_eq!(detect_fitq_format(&dir), FitqFormatVersion::V2);
        let pack = Arc::new(Fitq2Pack::open(&dir).expect("FITQ2 미니 Muse 열기"));
        assert_eq!(pack.manifest().model_type(), Some("muse_glimmer"));

        // GPU 슬랩 계획 + 순수 인덱스 검증(embed_on_host=true)
        let embed_name = pack.manifest().names.embedding.clone();
        let plans = plan_gpu_slabs(&pack, |t, _| t != embed_name).unwrap();
        let bases: Vec<u64> = (0..plans.len()).map(|i| 0x1000_0000u64 + (i as u64) * 0x100_0000).collect();
        let idx = Fitq2ArenaIndex::build(&pack, &plans, &bases).unwrap();

        for l in 0..2 {
            let p = format!("model.language_model.layers.{l}.");
            let q = FitqProjBinding::from_v2(idx.proj_binding(&format!("{p}self_attn.q_proj.weight")).unwrap());
            let k = FitqProjBinding::from_v2(idx.proj_binding(&format!("{p}self_attn.k_proj.weight")).unwrap());
            assert!(q.is_fitq2());
            assert_eq!(q.v2.unwrap().code_id, FQ2_CODE_FQ4);
            assert_eq!(k.v2.unwrap().code_id, FQ2_CODE_FQ3);
            assert_eq!(q.v2.unwrap().a8_block_size, 128);
            assert_eq!(q.rot_in, 128);
            assert_eq!(q.rot_out, 128);
        }
        let head = FitqProjBinding::from_v2(idx.proj_binding("lm_head.weight").unwrap());
        assert_eq!(head.v2.unwrap().code_id, FQ2_CODE_PLAIN8);
        assert_eq!(head.rot_out, 1);

        // 0-alloc mmap 호스트 테이블 조회 검증
        let host = Fitq2HostTables::from_pack(Arc::clone(&pack), |t, _| t == embed_name).unwrap();
        let mut row = vec![0.0f32; 128];
        host.read_row_f32(&embed_name, 5, &mut row).unwrap();
        let expected_first = ((5 * 128) % 37) as f32 - 18.0;
        assert!((row[0] - expected_first * 0.0625).abs() < 1e-2);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn layer_index_of_parses_only_layer_tensors() {
        let p = "model.language_model.layers.";
        assert_eq!(layer_index_of("model.language_model.layers.0.self_attn.q_proj.weight", p), Some(0));
        assert_eq!(layer_index_of("model.language_model.layers.51.mlp.down_proj.weight", p), Some(51));
        assert_eq!(layer_index_of("model.language_model.norm.weight", p), None);
        assert_eq!(layer_index_of("model.language_model.layers.x.q", p), None);
        assert_eq!(layer_index_of("model.language_model.layers.3", p), None);
        assert_eq!(layer_index_of("L3.in.ffn", p), None, "회전 부호 등 비층 텐서는 유지");
        assert_eq!(layer_index_of("lm_head.weight", ""), None);
    }

    #[test]
    fn mini_muse_v2_pp_stage_range_filter_keeps_only_stage_layers_and_signs() {
        // PP 스테이지 1([2..4)) 적재 술어: 범위 밖 층 가중치·임베딩·(스테이지 0이면) 헤드 제외, 부호 유지.
        let dir = temp_dir("cpu_pp4l");
        build_mini_muse_v2(&dir, 4);
        let pack = Arc::new(Fitq2Pack::open(&dir).expect("FITQ2 미니 Muse 열기"));
        let names = pack.manifest().names.clone();
        let range = 2usize..4;
        let plans = plan_gpu_slabs(&pack, |t, _| {
            t != names.embedding
                && layer_index_of(t, &names.layers).map_or(true, |l| range.contains(&l))
        })
        .unwrap();
        let bases: Vec<u64> = (0..plans.len()).map(|i| 0x1000_0000u64 + (i as u64) * 0x100_0000).collect();
        let idx = Fitq2ArenaIndex::build(&pack, &plans, &bases).unwrap();
        for l in 0..4 {
            let q = idx.proj_binding(&format!("{}{l}.self_attn.q_proj.weight", names.layers));
            assert_eq!(q.is_ok(), range.contains(&l), "층 {l} 적재 여부");
        }
        assert!(idx.proj_binding(&names.head).is_ok(), "스테이지 1은 LM-head 유지");
        assert!(idx.exact_ptr(&names.embedding).is_err(), "스테이지 1은 임베딩 제외");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "RTX 3090 GPU 및 임베디드 fitq2_sm86.cubin 필요"]
    fn mini_muse_v2_gpu_load_and_fitq2_kernels_accuracy() {
        let dir = temp_dir("gpu_2l");
        let ddir = temp_dir("gpu_draft");
        build_mini_muse_v2(&dir, 2);
        build_mini_drafter_v2(&ddir);

        let driver = CudaDriver::load().expect("CUDA 드라이버 열기");
        driver.init().expect("CUDA 초기화");
        let ctx = driver.primary_ctx_retain(0).expect("GPU0 컨텍스트");
        driver.ctx_set_current(ctx).expect("컨텍스트 바인딩");
        let stream = driver.stream_create(CU_STREAM_NON_BLOCKING).expect("스트림");

        let pack = Arc::new(Fitq2Pack::open(&dir).expect("FITQ2 미니 Muse 열기"));
        let w_vram = FitqVramWeights::load_v2(&driver, ctx, Arc::clone(&pack), false)
            .expect("FitqVramWeights::load_v2(VRAM embed)");
        assert!(w_vram.is_fitq2);
        assert_eq!(w_vram.layers.len(), 2);
        assert!(w_vram.embedding_ptr.is_some());
        assert!(w_vram.layers[0].fitq2_enabled);
        assert_eq!(
            w_vram.layers[0].fitq_projs[MuseProjection::Q as usize]
                .v2
                .unwrap()
                .code_id,
            FQ2_CODE_FQ4
        );
        assert_eq!(
            w_vram.layers[0].fitq_projs[MuseProjection::K as usize]
                .v2
                .unwrap()
                .code_id,
            FQ2_CODE_FQ3
        );
        assert_eq!(w_vram.lm_head.v2.unwrap().code_id, FQ2_CODE_PLAIN8);

        let w_host = FitqVramWeights::load_v2(&driver, ctx, Arc::clone(&pack), true)
            .expect("FitqVramWeights::load_v2(Host mmap embed)");
        assert!(w_host.embedding_ptr.is_none());
        let mut emb_row = vec![0.0f32; 128];
        assert!(w_host.read_embedding_host_row_f32(3, &mut emb_row));
        let exp_e0 = (((3 * 128) % 37) as f32 - 18.0) * 0.0625;
        assert!((emb_row[0] - exp_e0).abs() < 1e-2);

        // DFlash2 FITQ 2.0 드래프터(fq4/fq5/fq6/plain8 + hot_vocab) 적재 확인
        let dpack = Arc::new(Fitq2Pack::open(&ddir).expect("FITQ2 미니 드래프터 열기"));
        let drafter = FitqDrafterWeights::load_v2(&driver, ctx, dpack, false, true)
            .expect("FitqDrafterWeights::load_v2");
        assert!(drafter.is_fitq2);
        assert_eq!(drafter.hot_vocab_len, 128);
        assert!(drafter.hot_vocab_ptr.is_some());
        assert_eq!(drafter.fc.v2.unwrap().code_id, FQ2_CODE_FQ6);
        assert_eq!(drafter.layers[0].attn_q.v2.unwrap().code_id, FQ2_CODE_FQ4);
        assert_eq!(drafter.layers[0].attn_k.v2.unwrap().code_id, FQ2_CODE_FQ5);
        assert_eq!(drafter.selector_hidden.v2.unwrap().code_id, FQ2_CODE_PLAIN8);

        // Fitq2Kernels 로드 + fq4 / fq3 / plain8 실행 정합성 검증 (M=1 GEMV & M=4 MMA)
        let kernels = Fitq2Kernels::load(&driver).expect("Fitq2Kernels::load");
        let m_max = 4u32;
        let k_dim = 128u32;
        let n_dim = 128u32;

        let x_host: Vec<f32> = (0..(m_max * k_dim) as usize)
            .map(|i| ((i as f32 * 0.137).sin()) * 0.75 + 0.05)
            .collect();
        let x_dev = driver.mem_alloc(x_host.len() * 4).unwrap();
        driver
            .memcpy_h2d_async(&x_dev, &f32s_bytes(&x_host), &stream)
            .unwrap();
        let (a_off, s_off, sum_off, scratch_bytes) =
            fitq2_a8_scratch_layout(m_max as usize, k_dim as usize).unwrap();
        let scratch = driver.mem_alloc(scratch_bytes).unwrap();
        let y_dev = driver.mem_alloc((m_max * n_dim) as usize * 4).unwrap();
        let q_s8_dev = driver.mem_alloc((n_dim * k_dim) as usize).unwrap();

        let cases: [(&str, Fitq2ProjBinding, Option<FqCode>, &str); 3] = [
            (
                "model.language_model.layers.0.self_attn.q_proj.weight",
                w_vram.layers[0].fitq_projs[MuseProjection::Q as usize]
                    .v2
                    .unwrap(),
                Some(FqCode::Fq4),
                "L0.in.attn",
            ),
            (
                "model.language_model.layers.0.self_attn.k_proj.weight",
                w_vram.layers[0].fitq_projs[MuseProjection::K as usize]
                    .v2
                    .unwrap(),
                Some(FqCode::Fq3),
                "L0.in.attn",
            ),
            (
                "lm_head.weight",
                w_vram.lm_head.v2.unwrap(),
                None,
                "lm.in",
            ),
        ];

        for (tname, proj, code_opt, sign_name) in cases {
            // 1) unpack_s8 0-비트 일치 검증
            kernels
                .unpack_s8(
                    &stream,
                    proj.streams,
                    q_s8_dev.as_raw(),
                    proj.n,
                    proj.k,
                    proj.code_id,
                )
                .unwrap();
            stream.synchronize().unwrap();
            let mut q_gpu = vec![0u8; (proj.n * proj.k) as usize];
            driver.memcpy_d2h_async(&mut q_gpu, &q_s8_dev, &stream).unwrap();
            stream.synchronize().unwrap();

            let q_ref_i8: Vec<i8> = if let Some(code) = code_opt {
                let st_bytes = pack.part_bytes(tname, "streams").unwrap();
                let words: Vec<u32> = st_bytes
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let q_u8 =
                    decode_fq_matrix(code, &words, proj.n as usize, proj.k as usize).unwrap();
                q_u8.into_iter().map(|q| signed_i8_q(code, q)).collect()
            } else {
                pack.part_bytes(tname, "u8")
                    .unwrap()
                    .iter()
                    .map(|&u| signed_i8_plain8(u))
                    .collect()
            };
            for (idx, (&g, &r)) in q_gpu.iter().zip(q_ref_i8.iter()).enumerate() {
                assert_eq!(g as i8, r, "{tname} unpack_s8 불일치 idx={idx}");
            }

            // 2) CPU 참조 RHT + block-128 A8 + factored_epilogue + inverse RHT
            let sign_in_words: Vec<u32> = pack
                .part_bytes(sign_name, "bits")
                .unwrap()
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let s_row_ref: Vec<f32> = pack
                .part_bytes(tname, "s_row")
                .unwrap()
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let out_signs_ref: Option<Vec<u32>> = if proj.rot_out > 1 {
                Some(
                    pack.part_bytes(tname, "out_signs")
                        .unwrap()
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect(),
                )
            } else {
                None
            };

            for &m in &[1u32, 4u32] {
                kernels
                    .quant_a8_b128_f32(
                        &stream,
                        x_dev.as_raw(),
                        proj.sign_in,
                        scratch.as_raw() + a_off,
                        scratch.as_raw() + s_off,
                        scratch.as_raw() + sum_off,
                        m,
                        proj.k,
                        proj.rot_in,
                    )
                    .unwrap();
                kernels
                    .linear_f32(
                        &stream,
                        &proj,
                        scratch.as_raw() + a_off,
                        scratch.as_raw() + s_off,
                        scratch.as_raw() + sum_off,
                        y_dev.as_raw(),
                        m,
                    )
                    .unwrap();
                stream.synchronize().unwrap();
                let mut y_bytes = vec![0u8; (m * proj.n) as usize * 4];
                driver
                    .memcpy_d2h_async_at(&mut y_bytes, y_dev.as_raw(), &stream)
                    .unwrap();
                stream.synchronize().unwrap();
                let y_gpu: Vec<f32> = y_bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();

                let mut max_err = 0.0f32;
                for row in 0..m as usize {
                    let mut x_rot = x_host[row * k_dim as usize..(row + 1) * k_dim as usize].to_vec();
                    apply_signs_cpu(&mut x_rot, &sign_in_words);
                    fht128_cpu(&mut x_rot);
                    let a8 = quantize_a8_blocks(&x_rot, 128).unwrap();
                    let mut y_ref = vec![0.0f32; proj.n as usize];
                    for r in 0..proj.n as usize {
                        let mut dot = 0i32;
                        for col in 0..proj.k as usize {
                            dot += (q_ref_i8[r * proj.k as usize + col] as i32)
                                * (a8.a[col] as i32);
                        }
                        y_ref[r] = factored_epilogue(
                            s_row_ref[r],
                            proj.unit,
                            &a8.scale,
                            &[dot as i64],
                            &a8.sum_a,
                            proj.centre_s8,
                        )
                        .unwrap();
                    }
                    if let Some(os) = &out_signs_ref {
                        fht128_cpu(&mut y_ref);
                        apply_signs_cpu(&mut y_ref, os);
                    }
                    for r in 0..proj.n as usize {
                        let err = (y_gpu[row * proj.n as usize + r] - y_ref[r]).abs();
                        max_err = max_err.max(err);
                    }
                }
                assert!(
                    max_err < 1e-3,
                    "{tname} (M={m}) GPU vs CPU 참조 최대 오차 초과: {max_err}"
                );
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&ddir);
    }
}

#[cfg(test)]
mod muse_fitq2_k6_tests {
    use super::{is_muse_vision_tensor, muse_v2_head_is_exact_bf16};
    use crate::muse_gpu_exec::{MUSE_LOGICAL_VOCAB_SIZE, MUSE_VOCAB_SIZE};
    use ds_core::fitq2_pack::{FqCode, Fitq2Storage};

    #[test]
    fn exact_bf16_lm_head_detected_only_for_bf16_vocab_matrix() {
        let bf16 = Fitq2Storage::Exact { dtype: "BF16".into() };
        assert!(muse_v2_head_is_exact_bf16(&bf16, &[MUSE_LOGICAL_VOCAB_SIZE, 6656]));
        assert!(muse_v2_head_is_exact_bf16(&bf16, &[MUSE_VOCAB_SIZE, 6656]));
        assert!(!muse_v2_head_is_exact_bf16(&bf16, &[MUSE_VOCAB_SIZE + 1, 6656]));
        assert!(!muse_v2_head_is_exact_bf16(&bf16, &[6656]));
        let f32x = Fitq2Storage::Exact { dtype: "F32".into() };
        assert!(!muse_v2_head_is_exact_bf16(&f32x, &[MUSE_LOGICAL_VOCAB_SIZE, 6656]));
        let packed = Fitq2Storage::Packed {
            code: FqCode::from_name("fq6").unwrap(),
            effort: "default".into(),
            rot_in: 128,
            rot_out: 1,
            sign_in: None,
            tile_order: "input_major".into(),
            unit: 1.0,
        };
        assert!(!muse_v2_head_is_exact_bf16(&packed, &[MUSE_LOGICAL_VOCAB_SIZE, 6656]));
    }

    #[test]
    fn muse_language_model_namespace_vision_tensors_excluded_from_text_vram() {
        for name in [
            "model.vision_tower.encoder.layers.0.self_attn.q_proj.weight",
            "model.vision_adapter.fc1.weight",
            "model.vision_projection.weight",
            "VISION.in.model.vision_adapter.fc1",
        ] {
            assert!(is_muse_vision_tensor(name), "{name}");
        }
        for name in [
            "model.language_model.embed_tokens.weight",
            "model.language_model.layers.0.self_attn.q_proj.weight",
            "model.language_model.norm.weight",
            "lm_head.weight",
        ] {
            assert!(!is_muse_vision_tensor(name), "{name}");
        }
    }

    #[test]
    fn int8row_embedding_bf16_decode_matches_format_spec() {
        // scale[0] = 0.5 (F16 0x3800), scale[1] = 2.0 (F16 0x4000)
        let scales: Vec<u8> = [0x3800u16, 0x4000u16]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        // row 0: [0, 128, 255] -> [-64.0, 0.0, +63.5]
        // row 1: [127, 129, 255] -> [-2.0, +2.0, +254.0]
        let u8s = [0u8, 128, 255, 127, 129, 255];
        let mut out = vec![0u8; 6 * 2];
        super::decode_int8row_to_bf16_chunk(&u8s, &scales, 3, &mut out).unwrap();
        let got: Vec<f32> = out
            .chunks_exact(2)
            .map(|c| crate::ops_ref::bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        assert_eq!(got, vec![-64.0, 0.0, 63.5, -2.0, 2.0, 254.0]);
    }
}
