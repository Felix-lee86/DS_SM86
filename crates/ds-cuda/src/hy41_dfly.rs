//! 내장 `DFly2.1` 5층 투기 디코더 (`model.dfly_layers.*`, exact BF16, shard 00~01).
//!
//! 공식 vLLM `dfly.py`/`dfly_speculator.py` 계약을 그대로 따른다:
//! - 입력 블록 `[anchor, 120009 × (K-1)]`, 위치 `pos..pos+K-1`
//! - `mtp_fusion(fuse012)`: slot 0/1/2에 `gate/gate1/gate2 · eh_proj([enorm(block0), hnorm(target_hidden)])` 가산
//! - 5층 Dense Gated-MLA(32H, θ=1e7, sink, `post_proj_norm`) + Dense SwiGLU(limit=0)
//! - 타깃 DSA층 `[25,29,33,37,41]`의 커밋 KV(`0..pos`) + 자체 임시 `staged` KV(`pos..pos+K`)를
//!   기존 `hy41_gated_mla_decode_kernel(kv_mode=8|타깃 KV 모드(INT8 0·FP32 3), ring=0)`로 재사용(타깃 KV 무오염)
//! - `logit_correction(rank=128, 7 slots)` + 순차 7토큰 드래프트 + confidence 통계

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::collections::BTreeMap;
use std::ffi::c_void;

use ds_core::fitq2_pack::{Fitq2Pack, Fitq2Storage};

use crate::cubin_registry::embedded_cubin;
use crate::cubin_registry::KernelId::{Hy41GatedMlaDecode, Hy41MlaKvAppendI8, Hy41SwigluClamped};
use crate::driver::{CudaDriver, CudaModule, CudaStream, DeviceBuf};
use crate::hy41_exec::Hy41Exec;
use crate::hy41_weights::{
    Hy41CoreWeights, Hy41ExactDtype, Hy41ExactParam, HY41_HIDDEN_SIZE,
};
use crate::ops_ref::bf16_to_f32;

const D: usize = HY41_HIDDEN_SIZE as usize;
const VOCAB: usize = 120832;
const DFLY_LAYERS: usize = 5;
const DFLY_INTER: usize = 9216;
const DFLY_KMAX: usize = 7;
const DFLY_MAX_ROWS: usize = 8;
const MASK_TOKEN_ID: u32 = 120009;
const CORR_RANK: usize = 128;
const CORR_DIM: usize = 2 * D;
/// 드래프터가 KV를 공유하는 타깃 DSA층(모두 32-head DSA).
pub const DFLY_TARGET_KV_LAYERS: [usize; DFLY_LAYERS] = [25, 29, 33, 37, 41];
const ROPE_THETA: f32 = 1e7f32;

type Result<T> = std::result::Result<T, String>;

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn f32_bytes(v: &[f32]) -> &[u8] {
    // SAFETY: f32는 패딩이 없고 반환 슬라이스 수명은 원본과 같다.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}
fn parse_f32(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}
/// `HY41_DFLY_DUMP=<dir>`: 처음 `HY41_DFLY_DUMP_N`(기본 2)회 드래프트의 입력·중간·출력을 덤프(골든 대조용).
static DUMP_SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
fn dump_dir() -> Option<String> {
    let dir = std::env::var("HY41_DFLY_DUMP").ok()?;
    let n = std::env::var("HY41_DFLY_DUMP_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2usize);
    let i = DUMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    (i < n).then(|| format!("{dir}/r{i}"))
}
fn dump_dev(
    driver: &CudaDriver,
    st: &CudaStream<'_>,
    pre: &Option<String>,
    tag: &str,
    ptr: u64,
    bytes: usize,
) -> Result<()> {
    let Some(pre) = pre else { return Ok(()) };
    let mut raw = vec![0u8; bytes];
    driver.memcpy_d2h_async_at(&mut raw, ptr, st).map_err(err)?;
    st.synchronize().map_err(err)?;
    std::fs::write(format!("{pre}_{tag}.bin"), raw).map_err(err)
}
fn dump_host(pre: &Option<String>, tag: &str, raw: &[u8]) -> Result<()> {
    let Some(pre) = pre else { return Ok(()) };
    std::fs::write(format!("{pre}_{tag}.bin"), raw).map_err(err)
}
macro_rules! kargs {
    ($($x:expr),* $(,)?) => {
        &mut [$( &$x as *const _ as *mut c_void ),*]
    };
}

fn launch_mod(
    module: &CudaModule<'_>,
    name: &str,
    gx: usize,
    gy: usize,
    block: u32,
    st: &CudaStream<'_>,
    p: &mut [*mut c_void],
) -> Result<()> {
    let f = module.function(name).map_err(err)?;
    // SAFETY: 각 호출은 해당 cubin 커널의 포인터/스칼라 ABI 순서를 따른다.
    unsafe {
        f.launch_raw(
            [gx as u32, gy as u32, 1],
            [block, 1, 1],
            0,
            st,
            p.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    }
    .map_err(|e| format!("{name}: {e}"))
}

pub struct DflyLayerWeights {
    input_layernorm: Hy41ExactParam,
    q_a_proj: Hy41ExactParam,
    q_a_layernorm: Hy41ExactParam,
    q_b_proj: Hy41ExactParam,
    kv_a_proj_with_mqa: Hy41ExactParam,
    kv_a_layernorm: Hy41ExactParam,
    kv_b_proj: Hy41ExactParam,
    linear_gate: Hy41ExactParam,
    o_proj: Hy41ExactParam,
    post_proj_norm: Hy41ExactParam,
    post_attention_layernorm: Hy41ExactParam,
    mlp_gate_proj: Hy41ExactParam,
    mlp_up_proj: Hy41ExactParam,
    mlp_down_proj: Hy41ExactParam,
}

pub struct DflyFusion {
    enorm: Hy41ExactParam,
    hnorm: Hy41ExactParam,
    eh_proj: Hy41ExactParam,
}

pub struct DflyCorrection {
    hidden_norm: Hy41ExactParam,
    embed_norm: Hy41ExactParam,
    gate_proj: Hy41ExactParam,
    up_proj: Hy41ExactParam,
    down_proj: Hy41ExactParam,
    out_proj: Hy41ExactParam,
    conf_w: Vec<f32>,
    conf_b: f32,
}

#[derive(Debug, Clone)]
pub struct DflyDraft {
    pub drafts: Vec<u32>,
    /// 채택된 드래프트 슬롯별 `sigmoid(confidence_head(cat(h, low)))` = 앞 슬롯 수락 조건부 수락률 추정.
    pub confidences: Vec<f32>,
    /// 동적 K로 절단됐다면 절단 슬롯까지의 누적 수락률 `Π conf`(`< floor`).
    pub stop_conf: Option<f32>,
}

/// 동적 K `auto` 기본 floor: 누적 수락률 `Π conf` 하한(CPU 오프로드 비중이 큰 4.0bpw 기준).
pub const DFLY_FLOOR_AUTO: f32 = 0.58;
/// 동적 K 기본 최대 슬롯 수.
pub const DFLY_DEFAULT_MAX_K: usize = 5;

/// `HY41_DFLY_FLOOR`(`auto` 또는 `0.0..=0.99`, 미설정=0.0 고정 K)를 해석한다.
pub fn dfly_floor_from_env() -> f32 {
    match std::env::var("HY41_DFLY_FLOOR").ok().as_deref().map(str::trim) {
        Some("auto") => DFLY_FLOOR_AUTO,
        Some(v) => v.parse::<f32>().map_or(0.0, |f| f.clamp(0.0, 0.99)),
        None => 0.0,
    }
}

/// `HY41_DFLY_MAX_K`(기본 5, `1..=7`)를 해석한다.
pub fn dfly_max_k_from_env() -> usize {
    std::env::var("HY41_DFLY_MAX_K")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(DFLY_DEFAULT_MAX_K)
        .clamp(1, DFLY_KMAX)
}

pub struct Hy41Dfly<'d> {
    driver: &'d CudaDriver,
    _arena: DeviceBuf<'d>,
    layers: Vec<DflyLayerWeights>,
    fusion: DflyFusion,
    corr: DflyCorrection,
    final_norm: Hy41ExactParam,
    dflash_mod: CudaModule<'d>,
    embed_mod: CudaModule<'d>,
    arena_bytes: usize,
    scratch_bytes: usize,
    // GPU 작업 버퍼
    sinks: DeviceBuf<'d>,
    /// fuse012 `gate/gate1/gate2` FP32 `[3,D]`.
    gates: DeviceBuf<'d>,
    /// logit_correction `slot_scale` FP32 `[7]`.
    slot_scale: DeviceBuf<'d>,
    stages: Vec<DeviceBuf<'d>>,
    /// 타깃층 KV가 INT8(`kv_mode=0`)일 때 스테이지 FP16 블록 스케일 `[행,18]`.
    stage_scales: Vec<DeviceBuf<'d>>,
    h: DeviceBuf<'d>,
    hf: DeviceBuf<'d>,
    cat: DeviceBuf<'d>,
    a1024: DeviceBuf<'d>,
    q_buf: DeviceBuf<'d>,
    gate_buf: DeviceBuf<'d>,
    kv_a: DeviceBuf<'d>,
    latent: DeviceBuf<'d>,
    pe: DeviceBuf<'d>,
    attn_out: DeviceBuf<'d>,
    tmp3072: DeviceBuf<'d>,
    th: DeviceBuf<'d>,
    mlp_g: DeviceBuf<'d>,
    mlp_u: DeviceBuf<'d>,
    hc_gate: DeviceBuf<'d>,
    hc_up: DeviceBuf<'d>,
    low: DeviceBuf<'d>,
    ec: DeviceBuf<'d>,
    base_logits: DeviceBuf<'d>,
    delta_logits: DeviceBuf<'d>,
    id_buf: DeviceBuf<'d>,
}

impl<'d> Hy41Dfly<'d> {
    pub fn new(driver: &'d CudaDriver, pack: &Fitq2Pack, stream: &CudaStream<'_>) -> Result<Self> {
        let mut names: Vec<String> = Vec::new();
        let layer_suffixes = [
            "input_layernorm.weight",
            "self_attn.q_a_proj.weight",
            "self_attn.q_a_layernorm.weight",
            "self_attn.q_b_proj.weight",
            "self_attn.kv_a_proj_with_mqa.weight",
            "self_attn.kv_a_layernorm.weight",
            "self_attn.kv_b_proj.weight",
            "self_attn.linear_gate.weight",
            "self_attn.o_proj.weight",
            "self_attn.post_proj_norm.weight",
            "self_attn.learnable_sink_param",
            "post_attention_layernorm.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ];
        for d in 0..DFLY_LAYERS {
            for s in layer_suffixes {
                names.push(format!("model.dfly_layers.{d}.{s}"));
            }
        }
        for s in [
            "mtp_fusion.enorm.weight",
            "mtp_fusion.hnorm.weight",
            "mtp_fusion.eh_proj.weight",
            "mtp_fusion.gate",
            "mtp_fusion.gate1",
            "mtp_fusion.gate2",
            "logit_correction.hidden_norm.weight",
            "logit_correction.embed_norm.weight",
            "logit_correction.gate_proj.weight",
            "logit_correction.up_proj.weight",
            "logit_correction.down_proj.weight",
            "logit_correction.out_proj.weight",
            "logit_correction.slot_scale",
            "confidence_head.proj.weight",
            "confidence_head.proj.bias",
            "final_norm.weight",
        ] {
            names.push(format!("model.dfly_layers.{s}"));
        }

        // 1) exact BF16 아레나 계획(256B 정렬) 후 일괄 H2D.
        let mut off = 0usize;
        let mut plan: Vec<(String, Vec<u64>, &[u8], usize)> = Vec::with_capacity(names.len());
        for name in &names {
            let meta = pack
                .tensor(name)
                .ok_or_else(|| format!("Hy41 DFly 텐서 메타 누락: {name}"))?;
            match &meta.storage {
                Fitq2Storage::Exact { dtype } if dtype == "BF16" => {}
                other => {
                    return Err(format!(
                        "Hy41 DFly {name}: exact BF16 필요(실제 {other:?})"
                    ))
                }
            }
            let shape = meta.shape.clone();
            let n: u64 = shape.iter().product();
            let bytes_len = n as usize * 2;
            let data = pack
                .part_bytes(name, "data")
                .map_err(|e| format!("Hy41 DFly {name} data 조회 실패: {e}"))?;
            if data.len() != bytes_len {
                return Err(format!(
                    "Hy41 DFly {name} 크기 불일치: {} != {bytes_len}",
                    data.len()
                ));
            }
            off = (off + 255) & !255;
            plan.push((name.clone(), shape, data, off));
            off += bytes_len;
        }
        let arena = driver.mem_alloc(off.max(256)).map_err(err)?;
        for (_, _, data, tensor_off) in &plan {
            driver
                .memcpy_h2d_async_at(arena.as_raw() + *tensor_off as u64, data, stream)
                .map_err(err)?;
        }
        stream.synchronize().map_err(err)?;
        let mut map: BTreeMap<String, Hy41ExactParam> = BTreeMap::new();
        for (name, shape, _, tensor_off) in &plan {
            map.insert(
                name.clone(),
                Hy41ExactParam {
                    name: name.clone(),
                    ptr: arena.as_raw() + *tensor_off as u64,
                    dtype: Hy41ExactDtype::Bf16,
                    shape: shape.clone(),
                },
            );
        }
        let get = |n: &str| -> Result<Hy41ExactParam> {
            map.get(n)
                .cloned()
                .ok_or_else(|| format!("Hy41 DFly 텐서 누락: {n}"))
        };
        let read_host = |n: &str| -> Result<Vec<f32>> {
            let data = pack
                .part_bytes(n, "data")
                .map_err(|e| format!("Hy41 DFly {n}.data 조회 실패: {e}"))?;
            Ok(data
                .chunks_exact(2)
                .map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]])))
                .collect())
        };

        let mut layers = Vec::with_capacity(DFLY_LAYERS);
        let mut sinks_host: Vec<f32> = Vec::with_capacity(DFLY_LAYERS * 32);
        for d in 0..DFLY_LAYERS {
            let p = format!("model.dfly_layers.{d}");
            let sink = read_host(&format!("{p}.self_attn.learnable_sink_param"))?;
            if sink.len() != 32 {
                return Err(format!("Hy41 DFly L{d} sink 원소 수 오류 {}", sink.len()));
            }
            sinks_host.extend_from_slice(&sink);
            layers.push(DflyLayerWeights {
                input_layernorm: get(&format!("{p}.input_layernorm.weight"))?,
                q_a_proj: get(&format!("{p}.self_attn.q_a_proj.weight"))?,
                q_a_layernorm: get(&format!("{p}.self_attn.q_a_layernorm.weight"))?,
                q_b_proj: get(&format!("{p}.self_attn.q_b_proj.weight"))?,
                kv_a_proj_with_mqa: get(&format!("{p}.self_attn.kv_a_proj_with_mqa.weight"))?,
                kv_a_layernorm: get(&format!("{p}.self_attn.kv_a_layernorm.weight"))?,
                kv_b_proj: get(&format!("{p}.self_attn.kv_b_proj.weight"))?,
                linear_gate: get(&format!("{p}.self_attn.linear_gate.weight"))?,
                o_proj: get(&format!("{p}.self_attn.o_proj.weight"))?,
                post_proj_norm: get(&format!("{p}.self_attn.post_proj_norm.weight"))?,
                post_attention_layernorm: get(&format!(
                    "{p}.post_attention_layernorm.weight"
                ))?,
                mlp_gate_proj: get(&format!("{p}.mlp.gate_proj.weight"))?,
                mlp_up_proj: get(&format!("{p}.mlp.up_proj.weight"))?,
                mlp_down_proj: get(&format!("{p}.mlp.down_proj.weight"))?,
            });
        }

        let gate0 = read_host("model.dfly_layers.mtp_fusion.gate")?;
        let gate1 = read_host("model.dfly_layers.mtp_fusion.gate1")?;
        let gate2 = read_host("model.dfly_layers.mtp_fusion.gate2")?;
        for (tag, g) in [("gate", &gate0), ("gate1", &gate1), ("gate2", &gate2)] {
            if g.len() != D {
                return Err(format!("Hy41 DFly {tag} 길이 오류 {}", g.len()));
            }
        }
        let fusion = DflyFusion {
            enorm: get("model.dfly_layers.mtp_fusion.enorm.weight")?,
            hnorm: get("model.dfly_layers.mtp_fusion.hnorm.weight")?,
            eh_proj: get("model.dfly_layers.mtp_fusion.eh_proj.weight")?,
        };
        let gates_host: Vec<f32> = [gate0, gate1, gate2].concat();
        let slot_scale = read_host("model.dfly_layers.logit_correction.slot_scale")?;
        if slot_scale.len() != 7 {
            return Err(format!("Hy41 DFly slot_scale 길이 오류 {}", slot_scale.len()));
        }
        let conf_w = read_host("model.dfly_layers.confidence_head.proj.weight")?;
        let conf_b_vec = read_host("model.dfly_layers.confidence_head.proj.bias")?;
        if conf_w.len() != D + CORR_RANK || conf_b_vec.len() != 1 {
            return Err(format!(
                "Hy41 DFly confidence_head 형상 오류: w={}, b={}",
                conf_w.len(),
                conf_b_vec.len()
            ));
        }
        let corr = DflyCorrection {
            hidden_norm: get("model.dfly_layers.logit_correction.hidden_norm.weight")?,
            embed_norm: get("model.dfly_layers.logit_correction.embed_norm.weight")?,
            gate_proj: get("model.dfly_layers.logit_correction.gate_proj.weight")?,
            up_proj: get("model.dfly_layers.logit_correction.up_proj.weight")?,
            down_proj: get("model.dfly_layers.logit_correction.down_proj.weight")?,
            out_proj: get("model.dfly_layers.logit_correction.out_proj.weight")?,
            conf_w,
            conf_b: conf_b_vec[0],
        };
        let final_norm = get("model.dfly_layers.final_norm.weight")?;

        // 2) 런타임 커널 모듈(원소 add + argmax) 및 스크래치 버퍼.
        let dflash_mod = driver
            .module_load_data(embedded_cubin("dflash2").ok_or("dflash2 내장 cubin 누락")?)
            .map_err(err)?;
        let embed_mod = driver
            .module_load_data(embedded_cubin("embed_lmhead").ok_or("embed_lmhead 내장 cubin 누락")?)
            .map_err(err)?;
        let alloc = |nbytes: usize| driver.mem_alloc(nbytes).map_err(err);
        let f32buf = |n: usize| alloc(n * 4);
        let sinks = alloc(sinks_host.len() * 4)?;
        sinks
            .copy_from_host(f32_bytes(&sinks_host), stream)
            .map_err(err)?;
        let gates = alloc(gates_host.len() * 4)?;
        gates.copy_from_host(f32_bytes(&gates_host), stream).map_err(err)?;
        let slot_scale_dev = alloc(slot_scale.len() * 4)?;
        slot_scale_dev
            .copy_from_host(f32_bytes(&slot_scale), stream)
            .map_err(err)?;
        let mut stages = Vec::with_capacity(DFLY_LAYERS);
        let mut stage_scales = Vec::with_capacity(DFLY_LAYERS);
        for _ in 0..DFLY_LAYERS {
            stages.push(f32buf(DFLY_MAX_ROWS * 576)?);
            stage_scales.push(alloc(DFLY_MAX_ROWS * 18 * 2)?);
        }
        let h = f32buf(DFLY_MAX_ROWS * D)?;
        let hf = f32buf(DFLY_MAX_ROWS * D)?;
        let cat = f32buf(CORR_DIM)?;
        let a1024 = f32buf(DFLY_MAX_ROWS * 1024)?;
        let q_buf = f32buf(DFLY_MAX_ROWS * 8192)?;
        let gate_buf = f32buf(DFLY_MAX_ROWS * 8192)?;
        let kv_a = f32buf(DFLY_MAX_ROWS * 576)?;
        let latent = f32buf(DFLY_MAX_ROWS * 512)?;
        let pe = f32buf(DFLY_MAX_ROWS * 64)?;
        let attn_out = f32buf(DFLY_MAX_ROWS * 8192)?;
        let tmp3072 = f32buf(DFLY_MAX_ROWS * D)?;
        let th = f32buf(D)?;
        let mlp_g = f32buf(DFLY_MAX_ROWS * DFLY_INTER)?;
        let mlp_u = f32buf(DFLY_MAX_ROWS * DFLY_INTER)?;
        let hc_gate = f32buf(D)?;
        let hc_up = f32buf(D)?;
        let low = f32buf(CORR_RANK)?;
        let ec = f32buf(D)?;
        let base_logits = f32buf(DFLY_MAX_ROWS * VOCAB)?;
        let delta_logits = f32buf(VOCAB)?;
        let id_buf = alloc(64)?;
        stream.synchronize().map_err(err)?;
        let scratch_bytes = (stages.len() + 20) * DFLY_MAX_ROWS * D * 4
            + (DFLY_MAX_ROWS * VOCAB + VOCAB) * 4
            + 64;
        Ok(Self {
            driver,
            _arena: arena,
            layers,
            fusion,
            corr,
            final_norm,
            dflash_mod,
            embed_mod,
            arena_bytes: off,
            scratch_bytes,
            sinks,
            gates,
            slot_scale: slot_scale_dev,
            stages,
            stage_scales,
            h,
            hf,
            cat,
            a1024,
            q_buf,
            gate_buf,
            kv_a,
            latent,
            pe,
            attn_out,
            tmp3072,
            th,
            mlp_g,
            mlp_u,
            hc_gate,
            hc_up,
            low,
            ec,
            base_logits,
            delta_logits,
            id_buf,
        })
    }

    pub fn arena_bytes(&self) -> usize {
        self.arena_bytes
    }

    pub fn scratch_bytes(&self) -> usize {
        self.scratch_bytes
    }

    fn add_inplace(
        &self,
        exec: &Hy41Exec<'_, '_>,
        acc: u64,
        src: u64,
        n: usize,
    ) -> Result<()> {
        let ni = n as i32;
        launch_mod(
            &self.dflash_mod,
            "dflash_add_f32_kernel",
            n.div_ceil(256),
            1,
            256,
            exec.stream(),
            kargs![acc, src, ni],
        )
    }

    /// `K`개 토큰을 투기 드래프트한다. `start`는 앵커 토큰의 절대 위치(`= 커밋된 KV 수`).
    pub fn draft(
        &self,
        exec: &Hy41Exec<'_, '_>,
        core: &Hy41CoreWeights<'_>,
        anchor: u32,
        target_hidden: &[f32],
        start: usize,
        k: usize,
    ) -> Result<DflyDraft> {
        self.draft_dynamic(exec, core, anchor, target_hidden, start, k, 0.0)
    }

    /// 동적 K 드래프트: 누적 수락률 `Π_{j<=i} conf_j < floor`가 되는 슬롯 `i`부터 버린다.
    /// 반환 `drafts.len()`이 실제 `k`(`0..=max_k`). `floor<=0`이면 고정 `max_k`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_dynamic(
        &self,
        exec: &Hy41Exec<'_, '_>,
        core: &Hy41CoreWeights<'_>,
        anchor: u32,
        target_hidden: &[f32],
        start: usize,
        k: usize,
        floor: f32,
    ) -> Result<DflyDraft> {
        if !(1..=DFLY_KMAX).contains(&k) {
            return Err(format!("Hy41 DFly K 범위 오류 {k}"));
        }
        if target_hidden.len() != D {
            return Err(format!(
                "Hy41 DFly target_hidden 길이 오류 {} != {D}",
                target_hidden.len()
            ));
        }
        if start + k > exec.cap() {
            return Err(format!(
                "Hy41 DFly 위치 범위 초과 start={start} K={k} cap={}",
                exec.cap()
            ));
        }
        let st = exec.stream();
        let driver = self.driver;
        let mut blocks_host = vec![0f32; k * D];
        for r in 0..k {
            let tok = if r == 0 { anchor } else { MASK_TOKEN_ID };
            core.host_tables().read_row_f32(
                "model.embed_tokens.weight",
                tok as usize,
                &mut blocks_host[r * D..(r + 1) * D],
            )?;
        }
        let dump = dump_dir();
        dump_host(&dump, "x0", f32_bytes(&blocks_host))?;
        dump_host(&dump, "th", f32_bytes(target_hidden))?;
        let h_ptr = self.h.as_raw();
        self.h
            .copy_from_host(f32_bytes(&blocks_host), st)
            .map_err(err)?;
        self.th
            .copy_from_host(f32_bytes(target_hidden), st)
            .map_err(err)?;

        // 1) mtp_fusion(fuse012): slot 0(+1,+2)에 gate·eh_proj([enorm(block0), hnorm(target_hidden)]) 가산.
        let cat_ptr = self.cat.as_raw();
        let tmp_ptr = self.tmp3072.as_raw();
        exec.norm_out(&self.fusion.enorm, h_ptr, cat_ptr, 1, D)?;
        exec.norm_out(
            &self.fusion.hnorm,
            self.th.as_raw(),
            cat_ptr + (D * 4) as u64,
            1,
            D,
        )?;
        exec.exact_proj(&self.fusion.eh_proj, cat_ptr, tmp_ptr, 1, D, CORR_DIM)?;
        // slot r<3: h[r] += gate_r ⊙ fused (곱·합 각각 반올림 = 기존 호스트 f32 경로와 비트 동일, 왕복 0회).
        let gates_ptr = self.gates.as_raw();
        exec.launch_mla_named(
            "hy41_dfly_gate_add_kernel",
            D.div_ceil(256),
            k.min(3),
            256,
            kargs![h_ptr, gates_ptr, tmp_ptr, D as i32],
        )?;

        // 2) 5층 Dense Gated-MLA + Dense SwiGLU.
        let a1024_ptr = self.a1024.as_raw();
        let q_ptr = self.q_buf.as_raw();
        let gate_ptr = self.gate_buf.as_raw();
        let kv_a_ptr = self.kv_a.as_raw();
        let latent_ptr = self.latent.as_raw();
        let pe_ptr = self.pe.as_raw();
        let attn_out_ptr = self.attn_out.as_raw();
        let mlp_g_ptr = self.mlp_g.as_raw();
        let mlp_u_ptr = self.mlp_u.as_raw();
        let pos_ptr = exec.pos_ptr_at(start);
        // 공식 Index Share: 앵커 직전 행(a-1)이 `>=2048`이면 그 행의 타깃층 선택 + 블록 인과 꼬리(커널 kv_mode&16).
        let sparse = start > 2048;
        let n_act = k * DFLY_INTER;
        for d in 0..DFLY_LAYERS {
            let lw = &self.layers[d];
            exec.norm_out(&lw.input_layernorm, h_ptr, tmp_ptr, k, D)?;
            exec.exact_proj(&lw.q_a_proj, tmp_ptr, a1024_ptr, k, 1024, D)?;
            exec.norm_out(&lw.q_a_layernorm, a1024_ptr, a1024_ptr, k, 1024)?;
            exec.exact_proj(&lw.q_b_proj, a1024_ptr, q_ptr, k, 8192, 1024)?;
            exec.exact_proj(&lw.kv_a_proj_with_mqa, tmp_ptr, kv_a_ptr, k, 576, D)?;
            // kv_a[k,576] → latent(RMSNorm, BF16 가중치)+pe: 행별 memcpy 2회+norm과 비트 동일(1커널).
            let kv_ln = lw.kv_a_layernorm.ptr;
            exec.launch_mla_named(
                "hy41_kv_split_norm_kernel",
                k,
                1,
                256,
                kargs![kv_a_ptr, kv_ln, latent_ptr, pe_ptr, 1i32, 1e-5f32],
            )?;
            exec.exact_proj(&lw.linear_gate, tmp_ptr, gate_ptr, k, 8192, D)?;
            exec.rope_at(q_ptr, pe_ptr, start, k, 32, 256, ROPE_THETA)?;
            let stage_ptr = self.stages[d].as_raw();
            // 디코드 커널의 mode는 타깃 캐시·스테이지 공용이므로 스테이지도 타깃과 같은 형식으로 쓴다.
            let (cache_ptr, cache_sc, mode) = exec
                .layer_kv(DFLY_TARGET_KV_LAYERS[d])
                .ok_or_else(|| {
                    format!(
                        "Hy41 DFly 타깃층 KV 캐시 누락: L{}",
                        DFLY_TARGET_KV_LAYERS[d]
                    )
                })?;
            let stage_sc = if mode == 0 {
                self.stage_scales[d].as_raw()
            } else {
                0u64
            };
            let kv_mode = mode | 8 | 16;
            if dump.is_some() {
                let esz = if mode == 0 { 1 } else { 4 };
                dump_dev(driver, st, &dump, &format!("kv{d}"), cache_ptr, start * 576 * esz)?;
                if mode == 0 {
                    dump_dev(driver, st, &dump, &format!("kvs{d}"), cache_sc, start * 18 * 2)?;
                }
            }
            exec.launch_id(
                Hy41MlaKvAppendI8,
                18,
                k,
                32,
                kargs![latent_ptr, pe_ptr, pos_ptr, stage_ptr, stage_sc, mode, -1i32],
            )?;
            let sink_ptr = self.sinks.as_raw() + (d * 32 * 4) as u64;
            let sel_ptr = if sparse { exec.dfly_sel_rows(d, k, start)? } else { 0u64 };
            exec.launch_id(
                Hy41GatedMlaDecode,
                32,
                k,
                256,
                kargs![
                    q_ptr,
                    gate_ptr,
                    lw.kv_b_proj.ptr,
                    sink_ptr,
                    cache_ptr,
                    cache_sc,
                    stage_ptr,
                    stage_sc,
                    pos_ptr,
                    sel_ptr,
                    attn_out_ptr,
                    kv_mode,
                    0i32
                ],
            )?;
            exec.exact_proj(&lw.o_proj, attn_out_ptr, tmp_ptr, k, D, 8192)?;
            exec.norm_out(&lw.post_proj_norm, tmp_ptr, tmp_ptr, k, D)?;
            self.add_inplace(exec, h_ptr, tmp_ptr, k * D)?;
            exec.norm_out(&lw.post_attention_layernorm, h_ptr, tmp_ptr, k, D)?;
            exec.exact_proj(&lw.mlp_gate_proj, tmp_ptr, mlp_g_ptr, k, DFLY_INTER, D)?;
            exec.exact_proj(&lw.mlp_up_proj, tmp_ptr, mlp_u_ptr, k, DFLY_INTER, D)?;
            exec.launch_id(
                Hy41SwigluClamped,
                (n_act + 255) / 256,
                1,
                256,
                kargs![mlp_g_ptr, mlp_u_ptr, mlp_g_ptr, n_act as i32, 0f32],
            )?;
            exec.exact_proj(&lw.mlp_down_proj, mlp_g_ptr, tmp_ptr, k, D, DFLY_INTER)?;
            self.add_inplace(exec, h_ptr, tmp_ptr, k * D)?;
            dump_dev(driver, st, &dump, &format!("h{d}"), h_ptr, k * D * 4)?;
        }

        // 3) 최종 정규화 + 타깃 lm_head 기저 로짓.
        let hf_ptr = self.hf.as_raw();
        exec.norm_out(&self.final_norm, h_ptr, hf_ptr, k, D)?;
        exec.any_linear(&core.lm_head, hf_ptr, self.base_logits.as_raw(), k, VOCAB, D)?;
        dump_dev(driver, st, &dump, "base", self.base_logits.as_raw(), k * VOCAB * 4)?;

        // 4) logit_correction + 순차 K토큰 드래프트. 슬롯당 호스트 대기 1회(low·id 일괄 D2H).
        // confidence는 슬롯별 "앞 슬롯 수락 조건부" 수락률(AngelSpec teacher-forced Σmin(p,q))이므로
        // 동적 K는 누적곱 Π conf 로 절단한다(Strata DflyConfidenceGate와 동일 정의).
        let mut ec_host = vec![0f32; D];
        core.host_tables().read_row_f32(
            "model.embed_tokens.weight",
            anchor as usize,
            &mut ec_host,
        )?;
        let ec_ptr = self.ec.as_raw();
        self.ec
            .copy_from_host(f32_bytes(&ec_host), st)
            .map_err(err)?;
        let hc_gate_ptr = self.hc_gate.as_raw();
        let hc_up_ptr = self.hc_up.as_raw();
        let low_ptr = self.low.as_raw();
        let delta_ptr = self.delta_logits.as_raw();
        let base_ptr = self.base_logits.as_raw();
        let id_ptr = self.id_buf.as_raw();
        let mut hf_host: Vec<f32> = Vec::new();
        let mut dump_ec: Vec<f32> = Vec::new();
        let mut dump_low: Vec<f32> = Vec::new();
        let mut drafts = Vec::with_capacity(k);
        let mut confidences = Vec::with_capacity(k);
        let mut stop_conf = None;
        let mut cum = 1f32;
        for step in 0..k {
            let h_row_ptr = hf_ptr + (step * D * 4) as u64;
            exec.norm_out(&self.corr.hidden_norm, h_row_ptr, cat_ptr, 1, D)?;
            exec.norm_out(
                &self.corr.embed_norm,
                ec_ptr,
                cat_ptr + (D * 4) as u64,
                1,
                D,
            )?;
            exec.exact_proj(&self.corr.gate_proj, cat_ptr, hc_gate_ptr, 1, D, CORR_DIM)?;
            exec.exact_proj(&self.corr.up_proj, cat_ptr, hc_up_ptr, 1, D, CORR_DIM)?;
            exec.launch_id(
                Hy41SwigluClamped,
                (D + 255) / 256,
                1,
                256,
                kargs![hc_gate_ptr, hc_up_ptr, hc_gate_ptr, D as i32, 0f32],
            )?;
            exec.exact_proj(
                &self.corr.down_proj,
                hc_gate_ptr,
                low_ptr,
                1,
                CORR_RANK,
                D,
            )?;
            // low *= slot_scale[step] (호스트 f32 곱과 비트 동일).
            let scale_ptr = self.slot_scale.as_raw() + (step * 4) as u64;
            exec.launch_mla_named(
                "hy41_scale_f32_kernel",
                CORR_RANK.div_ceil(256),
                1,
                256,
                kargs![low_ptr, scale_ptr, CORR_RANK as i32],
            )?;
            exec.exact_proj(
                &self.corr.out_proj,
                low_ptr,
                delta_ptr,
                1,
                VOCAB,
                CORR_RANK,
            )?;
            let base_row = base_ptr + (step * VOCAB * 4) as u64;
            let ni = VOCAB as i32;
            launch_mod(
                &self.dflash_mod,
                "dflash_add_f32_kernel",
                VOCAB.div_ceil(256),
                1,
                256,
                st,
                kargs![base_row, delta_ptr, ni],
            )?;
            let (ld, vocab) = (VOCAB as u32, VOCAB as u32);
            let rows = 1i32;
            launch_mod(
                &self.embed_mod,
                "argmax_f32_kernel",
                1,
                1,
                256,
                st,
                kargs![base_row, ld, vocab, id_ptr, rows],
            )?;
            if step == 0 {
                let mut hf_raw = vec![0u8; k * D * 4];
                driver
                    .memcpy_d2h_async_at(&mut hf_raw, hf_ptr, st)
                    .map_err(err)?;
                dump_host(&dump, "hf", &hf_raw)?;
                hf_host = parse_f32(&hf_raw);
            }
            let mut low_raw = vec![0u8; CORR_RANK * 4];
            let mut id_raw = [0u8; 4];
            driver
                .memcpy_d2h_async_at(&mut low_raw, low_ptr, st)
                .map_err(err)?;
            driver
                .memcpy_d2h_async_at(&mut id_raw, id_ptr, st)
                .map_err(err)?;
            st.synchronize().map_err(err)?;
            let low_vals = parse_f32(&low_raw);
            if dump.is_some() {
                dump_ec.extend_from_slice(&ec_host);
                dump_low.extend_from_slice(&low_vals);
            }
            // confidence_head(cat(h[step], low)).
            let hrow = &hf_host[step * D..(step + 1) * D];
            let mut dot = self.corr.conf_b;
            for i in 0..D {
                dot += self.corr.conf_w[i] * hrow[i];
            }
            for i in 0..CORR_RANK {
                dot += self.corr.conf_w[D + i] * low_vals[i];
            }
            let conf = 1.0 / (1.0 + (-dot).exp());
            cum *= conf;
            if floor > 0.0 && cum < floor {
                stop_conf = Some(cum);
                break;
            }
            confidences.push(conf);
            let tok = u32::from_le_bytes(id_raw);
            drafts.push(tok);
            if step + 1 < k {
                core.host_tables().read_row_f32(
                    "model.embed_tokens.weight",
                    tok as usize,
                    &mut ec_host,
                )?;
                self.ec
                    .copy_from_host(f32_bytes(&ec_host), st)
                    .map_err(err)?;
            }
        }
        if dump.is_some() {
            let meta = format!(
                "anchor={anchor} start={start} k={k} sparse={} drafts={drafts:?} conf={confidences:?}\n",
                start + k > 2048
            );
            dump_host(&dump, "meta", meta.as_bytes())?;
            dump_host(&dump, "ec", f32_bytes(&dump_ec))?;
            dump_host(&dump, "low", f32_bytes(&dump_low))?;
            dump_host(&dump, "conf", f32_bytes(&confidences))?;
        }
        Ok(DflyDraft {
            drafts,
            confidences,
            stop_conf,
        })
    }
}

