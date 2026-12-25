//! FITQ(`.fitq`) 가중치 VRAM 로더.
//!
//! - [`FitqVramWeights`]: 52층 본체 + 임베딩(BF16 exact) + LM-head(plain8) +
//!   회전 부호 벡터를 단일 VRAM 버퍼로 업로드하고 레이어 바인딩을 만든다.
//! - [`FitqDrafterWeights`]: DFlash2 5층 드래프터(fc/5L/conv_proj/selector)를
//!   같은 레이아웃으로 적재한다. selector 코드북(plain8 룩업)은 적재 시 BF16으로
//!   디코드한다.
//! - [`FitqProjBinding`]: `fitq_sm86.cu` GEMM 1건의 디바이스 포인터/스칼라.

use std::collections::HashMap;

use ds_core::fitq_pack::{FitqCodeType, FitqFile, FitqKind, FitqTensorMeta};

use crate::driver::{CUcontext, CudaDriver, DeviceBuf, CU_STREAM_NON_BLOCKING};
use crate::muse_gpu_exec::{
    MuseLayerBindings, MuseProjection, MUSE_HIDDEN_SIZE, MUSE_INTERMEDIATE_SIZE,
    MUSE_NUM_LAYERS, MUSE_PROJECTION_COUNT,
};
use crate::muse_gpu_exec::MUSE_VOCAB_SIZE;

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
        }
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
    pub vt: FitqProjBinding,
    pub u: FitqProjBinding,
    pub rank: u32,
    pub core_vocab: u32,
    pub spec_start: u32,
    pub tail_vocab: u32,
    pub padded_tail: u32,
    pub vram_bytes: u64,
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
        let dir = model_path.parent()?;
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
    };
    eprintln!(
        "[fitq-svd] Hybrid Draft LM-Head 활성: {} (core={core_vocab}, spec_start={spec_start}, tail={tail_vocab}, rank={rank}, {:.1} MiB)",
        candidate.display(),
        payload.len() as f64 / (1024.0 * 1024.0)
    );
    Some(FitqLmHeadSvd {
        _buf: buf,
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

/// FITQ 타깃(52층 본체) VRAM 가중치.
pub struct FitqVramWeights<'a> {
    _buf: DeviceBuf<'a>,
    pub file: FitqFile,
    pub layers: Vec<MuseLayerBindings>,
    pub embedding_ptr: Option<u64>,
    pub output_norm_ptr: u64,
    pub lm_head: FitqProjBinding,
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
            _buf: buf,
            file,
            layers,
            embedding_ptr,
            output_norm_ptr,
            lm_head,
            lm_svd,
            vram_bytes: total_vram,
            model_type,
            config_sha256,
        })
    }

    pub fn layer(&self, index: usize) -> Option<&MuseLayerBindings> {
        self.layers.get(index)
    }

    /// 호스트 임베딩 모드에서 선택 토큰의 BF16 행 바이트 슬라이스.
    pub fn embedding_host_row(&self, token: u32) -> Option<&[u8]> {
        let name = self.file.header().names.as_ref()?.embedding.as_str();
        let meta = self.file.tensor(name)?;
        let k = *meta.shape.get(1)? as usize;
        let bytes = self.file.primary_bytes(name).ok()?;
        let start = token as usize * k * 2;
        let end = start + k * 2;
        bytes.get(start..end)
    }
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

/// FITQ DFlash2 드래프터 VRAM 가중치.
pub struct FitqDrafterWeights<'a> {
    _buf: DeviceBuf<'a>,
    _codebook_bufs: Vec<DeviceBuf<'a>>,
    pub file: FitqFile,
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
        // selector 코드북(pred/succ)은 plain8 룩업 테이블이므로 적재 시 BF16으로 디코드한다.
        let mut _codebook_bufs = Vec::new();
        let decode_book = |name: &str,
                           bufs: &mut Vec<DeviceBuf<'a>>|
         -> Result<u64, String> {
            let meta = file
                .tensor(name)
                .ok_or_else(|| format!("FITQ 코드북 누락: {name}"))?;
            let u8 = file
                .part_bytes(name, "u8")
                .map_err(|e| format!("FITQ 코드북 u8 조회 실패 {name}: {e}"))?;
            let sr = file
                .part_bytes(name, "s_row")
                .map_err(|e| format!("FITQ 코드북 s_row 조회 실패 {name}: {e}"))?;
            let decoded = decode_plain8_to_bf16(meta, u8, sr)?;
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
            _buf: buf,
            _codebook_bufs,
            file,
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
