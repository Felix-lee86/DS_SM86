//! Qwen4 **청크 프리필**(Phase 2B-2): 토큰 M = 256~2048개를 한 번에 40층 통과시키는 독립 엔진.
//!
//! 기존 M≤8 검증창 코드는 건드리지 않는다. 가중치를 청크당 1회만 읽도록 dense 투영과 MoE 전문가 그룹 GEMM을 FITQ 타일 즉시 디코드
//! + `mma.m16n8k16`(`qwen4_prefill_sm86.cu`)로 실행하고, 행 단위 커널(HC·회전·어텐션 prep·QSA·swiglu·reduce)은 기존 커널을
//! `grid.y = 토큰`로 그대로 재사용한다. GDN은 상태를 레지스터에 둔 청크 순차 점화 커널, PLE는 16행 부분 배치(링 32 슬롯 보호)다.
//! 청크 종료 시 KV·GDN S/링·PLE 히스토리·(요청 시) DFlash2 탭이 `M≤8` 창/`spec_continue`와 호환되는 상태로 남는다.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::time::Instant;

use crate::driver::{CudaEvent, DeviceBuf, PinnedBuf};
use crate::qwen4_cublas::CublasF16;
use crate::qwen4_dflash::Qwen4Drafter;
use crate::qwen4_gpu_exec::{
    dev_alloc, kargs, KMod, Pend, Qwen4Exec, D, GDN_RING_SLOTS, KV_SCALE_BYTES, PLE_DIM, VOCAB,
    WIDE,
};
use crate::qwen4_prefill::PrefillOut;
use crate::qwen4_vision::VisionScratchPool;
use crate::qwen4_qsa::{QSA_DENSE_MAX, QSA_IKC_RING, QWEN4_QSA_STEM};
use crate::qwen4_verify::TAP_LAYERS;
use crate::qwen4_weights::{ExpertSet, GpuExact, GpuLinear, LinearKind, Qwen4Layer, Qwen4Mixer};

/// 커널 cubin 이름(`kernels/sm86/qwen4_prefill_sm86.cu`).
pub const QWEN4_PREFILL_STEM: &str = "qwen4_prefill_sm86";
const PF_TB: usize = 64;
const QSA_QB: usize = 256;
const PLE_SUB: usize = 16;
const TAP_ROW: usize = 5 * D;
const NEXP: usize = 256;

/// 코덱별 중심의 소수부(`qwen4_pf_decode.cuh`의 `PfTier::FRAC`과 같아야 한다).
fn tier_frac(code: &str) -> f32 {
    match code {
        "t2" | "t2p5" | "t3" => 32347.0f32 / 256.0 - 126.0,
        "t3p5" => 0.0,
        _ => 0.5,
    }
}

/// INT8 경로 무손실 s8 변환 오프셋(OFF = C8 − floor(c), `qwen4_prefill_sm86.cu`의 `PfI8::C8`과 같아야 한다).
fn tier_off(code: &str) -> f32 {
    match code {
        "t2" | "t2p5" | "t3" => 2.0,
        _ => 0.0,
    }
}

fn s(e: impl ToString) -> String {
    e.to_string()
}

/// 청크 스크래치(모든 버퍼는 [M][...] 또는 슬롯 [8M][...]).
struct CBufs {
    inbuf: u64, // [emb M·2048 f32][ple M·2048 f32][meta i32 …]
    emb_in: u64,
    ple_in: u64,
    meta: u64,
    res: u64,
    xn: u64,
    xr: u64,
    gate_rot: u64,
    xh_big: u64,
    xl_big: u64,
    xl_blk: u64,
    xl_rot: u64,
    xl_dn: u64,
    xl_sh: u64,
    sumx_big: u64,
    xh_blk: u64,
    xh_rot: u64,
    sumx_rot: u64,
    blk_in: u64,
    xrot: u64,
    mixer_rot: u64,
    blk_moe: u64,
    y_sh: u64,
    inj_a: u64,
    inj_m: u64,
    lo: u64,
    lo2: u64,
    qkv: u64,
    cvb: u64,
    zbuf: u64,
    gated: u64,
    gated_rot: u64,
    attn_out: u64,
    attn_rot: u64,
    qbuf: u64,
    gbuf: u64,
    qrot: u64,
    kraw: u64,
    vraw: u64,
    ab_a: u64,
    ab_b: u64,
    idx_proj: u64,
    qidx: u64,
    sel: u64,
    scores: u64,
    logits: u64,
    top_ids: u64,
    top_w: u64,
    sg: u64,
    sh_g: u64,
    sh_u: u64,
    sh_h: u64,
    y_gu: u64,
    xdn: u64,
    xdn_h: u64,
    sumx_dn: u64,
    y_dn: u64,
    cnt: u64,
    off: u64,
    cursor: u64,
    wl: u64,
    nwl: u64,
    sorted: u64,
    taps: u64,
    /// cuBLAS 경로 f16 가중치 언팩 스크래치(최대 N·K = 8192·2048).
    wbuf: u64,
    /// FP16 누산 GEMM 출력 f16 스크래치([M][8192]).
    f16_out: u64,
    /// INT8 경로 토큰 스케일(sx) [M] / [M] / [8M]. s8 데이터는 xh_* 버퍼, Σq는 sumx_* 버퍼에 얹는다.
    sx_big: u64,
    sx_rot: u64,
    sx_dn: u64,
    /// HC 정규화 그룹별 1/rms [M][4](xn 재계산용).
    hc_inv: u64,
    /// M-RoPE 3D 위치 버퍼 [M][3] i32 (48 KiB @ M=4096, 이미지 프리필 시에만 사용).
    mrope: u64,
}

pub struct ChunkPrefill<'e, 'd> {
    ex: &'e Qwen4Exec<'d>,
    pf: KMod<'d>,
    qk: KMod<'d>,
    m: usize,
    b: CBufs,
    vision_pool: VisionScratchPool,
    _keep: Vec<DeviceBuf<'d>>,
    pinned: RefCell<Vec<PinnedBuf<'d>>>,
    pin_ev: Vec<CudaEvent<'d>>,
    pin_ring: Cell<usize>,
    pin_used: Vec<Cell<bool>>,
    prof: bool,
    prof_last: Cell<Instant>,
    prof_acc: RefCell<BTreeMap<&'static str, f64>>,
    /// 호스트 입력 준비 누적 초.
    pub host_s: Cell<f64>,
    /// 탭을 기록 중인가(청크마다 설정).
    taps_on: Cell<bool>,
    /// M-RoPE 3D 프리필 활성 여부(이미지 요청 시에만 true).
    mrope_on: Cell<bool>,
    /// 활성 hi/lo 분할 비트마스크(1 = BF16 exact·라우터, 2 = dense FITQ, 4 = MoE). 환경변수 `PF_HL`.
    hl: u32,
    cb: Option<CublasF16>,
    /// HC 정규화+RHT를 직접 f16 출력으로 융합(`PF_HC_FUSE=0` 폴백).
    hc_fuse: bool,
    /// dense 가중치를 실값 f16으로 직접 언팩해 에필로그 제거(`PF_FUSED_DEQUANT=0` 폴백).
    fused_deq: bool,
    /// dense GEMM을 `CUBLAS_COMPUTE_16F`(f16 누산)로 실행(`PF_ACC16=0` 폴백).
    acc16: bool,
    /// 호스트 입력 준비 스레드 수(`PF_HOST_THREADS`, 기본 물리 코어 수).
    host_threads: usize,
    moe2: bool,
    /// INT8 MoE 워프당 16행 타일 수(1|2, `PF_MOE_RT`, 기본 2). 2면 B 프래그먼트·활성 타일 L2 재읽기가 절반이다.
    moe_rt: usize,
    /// FITQ dense·MoE를 INT8 텐서코어(`mma.m16n8k32.s8`)로 실행(`PF_I8=0` 폴백: f16 경로).
    i8: bool,
    /// INT8 적용 구간 비트(1 = MoE, 2 = dense 투영, 4 = HC). `PF_I8_MASK`, 기본 7.
    i8_mask: u32,
    attn_tc: bool,
    /// 어텐션 v2(QKᵀ·PV 텐서코어, `PF_ATTN_V2=0` 폴백: v1 `pf_attn_tc`).
    attn_v2: bool,
    rec2: bool,
    score_tc: bool,
    /// INT8 dense 투영을 s8 언팩 + cuBLAS INT8 GEMM + 에필로그로 실행(`PF_DCUBLAS=0` 폴백: 수제 `pf_gemm_dense_i8_*`).
    dcublas: bool,
    /// GDN 점화식을 64토큰 서브청크 WY(`pf_gdn_wy` + `pf_gdn_chunk`)로 실행(`PF_WY=0` 폴백: `pf_gdn_rec2`).
    wy: Cell<bool>,
    /// GDN WY/Chunk를 FP16 텐서코어(`pf_gdn_wy_f16` + `pf_gdn_chunk_f16`, S 원본 FP32 유지)로 실행(`PF_WY_F16=0` 폴백: TF32).
    wy_f16: bool,
    /// 디버그: WY를 이 층 이상에서만 적용(검증 시 입력을 같게 둔다).
    wy_from: Cell<usize>,
    /// 디버그: `(층, 단계)` 직후 중단(1 = attn HC, 2 = 토큰믹서, 3 = mlp HC, 4 = MoE).
    stop: Cell<Option<(usize, u32)>>,
    /// MoE 중간 출력(`y_gu`/`y_dn`) FP16 직결(`PF_MOE_F16=0`으로 FP32 폴백).
    moe_f16: bool,
    /// HC up Plain8 GEMM + mix_out 단일 커널 융합(`PF_HC_UP_FUSE=0`으로 cuBLAS 폴백).
    hc_up_fuse: bool,
    /// FITQ2 프리필 전용 경로(양자화 공유 + cp.async GEMM, `PF_FQ2_FAST=0`으로 `Batch` 폴백).
    fq2p: Option<crate::qwen4_fitq2_prefill::Fq2Prefill<'d>>,
    /// 직전 FITQ2 HC가 blk_in을 이 `sign_in`으로 스크래치에 양자화해 두었는가(0 = 없음). 소비자가 `take`한다.
    fq2_pre: Cell<u64>,
    /// C4-P26-1: 다 읽은 청크 입력(dead scratch) L2 discard(옵트인 `DS_L2_DISCARD=1`일 때만, 아니면·mock이면 `None`).
    l2: Option<crate::l2_discard::L2Discard<'d>>,
}

impl<'e, 'd> ChunkPrefill<'e, 'd> {
    /// 청크 크기 `m`(8의 배수 권장)으로 스크래치를 할당한다.
    pub fn new(ex: &'e Qwen4Exec<'d>, m: usize, with_taps: bool) -> Result<Self, String> {
        if m == 0 || m % 8 != 0 {
            return Err(format!("청크 크기 {m}는 8의 배수여야 한다"));
        }
        if ex.qsa_enabled() && m > QSA_IKC_RING - 4 {
            return Err(format!("청크 크기 {m}는 QSA IKC 링 상한({})을 초과할 수 없다", QSA_IKC_RING - 4));
        }
        let hl: u32 = std::env::var("PF_HL").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let cb = if std::env::var("PF_CUBLAS").map(|v| v != "0").unwrap_or(true) { CublasF16::load().ok() } else { None };
        let use_cublas = cb.is_some();
        let hc_fuse = std::env::var("PF_HC_FUSE").map(|v| v != "0").unwrap_or(true);
        let fused_deq = std::env::var("PF_FUSED_DEQUANT").map(|v| v != "0").unwrap_or(true);
        let acc16 = std::env::var("PF_ACC16").map(|v| v != "0").unwrap_or(false);
        let host_threads = std::env::var("PF_HOST_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(crate::host_pool::physical_cores)
            .max(1);
        let drv = ex.drv;
        let pf = KMod::load(drv, QWEN4_PREFILL_STEM)?;
        let qk = KMod::load(drv, QWEN4_QSA_STEM)?;
        let mut keep: Vec<DeviceBuf<'d>> = Vec::new();
        // FP16 KV에서는 INT8 KV 스케일 배열(ks/vs, 층당 ctx·32 B)이 쓰이지 않으므로 청크 스크래치를 그 영역에 얹어 VRAM을 아낀다.
        // INT8 KV에서는 ks/vs가 실제 KV 스케일 버퍼이므로 절대 별칭하지 않고 전용 할당을 사용한다.
        let na = ex.attn_index.iter().flatten().count();
        let mut pool: Vec<(u64, usize)> = if ex.cfg.kv_fp16 {
            let bytes = na * ex.slot_layout().near_cap * KV_SCALE_BYTES;
            vec![(ex.sp().ks, bytes), (ex.sp().vs, bytes)]
        } else {
            Vec::new()
        };
        // M=512에서 qc와 gate_rot은 각각 32/16 MiB라 512² 비전에 부족하다.
        // 비전 인코딩이 끝난 뒤 프리필하므로 같은 연속 영역을 아래 청크 할당에 전부 재사용한다.
        let small_vision = if use_cublas && (512..2048).contains(&m) {
            let act_bytes = 48 << 20;
            let w_bytes = 64 << 20;
            let bytes = act_bytes + w_bytes;
            let base = if let Some(&(ptr, _)) = pool.iter().find(|r| r.1 >= bytes) {
                ptr
            } else {
                let ptr = dev_alloc(drv, &mut keep, bytes)?;
                pool.insert(0, (ptr, bytes));
                ptr
            };
            Some(VisionScratchPool { act_ptr: base, act_bytes, w_ptr: base + act_bytes as u64, w_bytes })
        } else {
            None
        };
        let mut a = |bytes: usize| -> Result<u64, String> {
            let need = (bytes.max(16) + 255) & !255usize;
            for r in pool.iter_mut() {
                if r.1 >= need {
                    let p = r.0;
                    r.0 += need as u64;
                    r.1 -= need;
                    return Ok(p);
                }
            }
            dev_alloc(drv, &mut keep, bytes)
        };
        let f = |n: usize| n * 4 * m;
        let stride = (ex.cfg.max_ctx / 4 + 1).next_multiple_of(8);
        let meta_n = 2 + m.div_ceil(QSA_QB)
            + if ex.w.stage.load_ple { 2 + m.div_ceil(PLE_SUB) + 2 } else { 0 };
        let input_rows = if ex.w.stage.load_embed { 2 * m * D * 4 } else { 0 };
        let in_bytes = input_rows + meta_n * 4;
        let inbuf = a(in_bytes)?;
        let wl_cap = (8 * m).div_ceil(PF_TB) + NEXP;
        // 수명이 겹치지 않는 버퍼 상호 배타 별칭 (M=4096 스크래치 -656 MiB 절감 → 512K에서도 M=4096 기본 수용!):
        // - qc = [qkv|cvb] (256M@4K): HC 때는 xn/xr, FullAttn 때는 qrot, MoE 때는 y_dn으로 재사용
        // - zbuf/gated/gated_rot (64M×3): FullAttn 때는 qbuf/gbuf/attn_rot, MoE 때는 xdn=zbuf로 재사용
        // - kraw/vraw (8M×2): MoE 때는 sh_g/sh_u로 재사용
        // - gate_rot (128M): MoE 때는 y_gu로 재사용
        let qc = a(f(WIDE) * 2)?;
        let gate_rot = a(f(WIDE))?;
        let zbuf = a(f(4096))?;
        let gated = a(f(4096))?;
        let gated_rot = a(f(4096))?;
        let kraw = a(f(512))?;
        let vraw = a(f(512))?;
        let b = CBufs {
            inbuf,
            emb_in: inbuf,
            ple_in: if ex.w.stage.load_ple { inbuf + (m * D * 4) as u64 } else { 0 },
            meta: inbuf + input_rows as u64,
            res: a(f(WIDE))?,
            xn: qc,
            xr: qc + f(WIDE) as u64,
            gate_rot,
            xh_big: a(2 * m * WIDE)?,
            xl_big: a(if hl != 0 { 2 * m * WIDE } else { 16 })?,
            xl_blk: a(if hl != 0 { 2 * m * D } else { 16 })?,
            xl_rot: a(if hl != 0 { 2 * m * D } else { 16 })?,
            xl_dn: a(if hl != 0 { 2 * 8 * m * 512 } else { 16 })?,
            xl_sh: a(if hl != 0 { 2 * m * 512 } else { 16 })?,
            sumx_big: a(f(1))?,
            xh_blk: a(2 * m * D)?,
            xh_rot: a(2 * m * D)?,
            sumx_rot: a(f(1))?,
            blk_in: a(f(D))?,
            xrot: a(f(D))?,
            mixer_rot: a(f(D))?,
            blk_moe: a(f(D))?,
            y_sh: a(f(D))?,
            inj_a: a(f(4))?,
            inj_m: a(f(4))?,
            lo: a(f(256))?,
            lo2: a(f(256))?,
            qkv: qc,
            cvb: qc + f(WIDE) as u64,
            zbuf,
            gated,
            gated_rot,
            attn_out: a(f(4096))?,
            attn_rot: gated_rot,
            qbuf: zbuf,
            gbuf: gated,
            qrot: qc,
            kraw,
            vraw,
            ab_a: a(f(32))?,
            ab_b: a(f(32))?,
            idx_proj: a(f(640))?,
            qidx: a(f(512))?,
            sel: a(f(512))?,
            scores: a(QSA_QB * stride * 4)?,
            logits: a(f(256))?,
            top_ids: a(f(8))?,
            top_w: a(f(8))?,
            sg: a(f(1))?,
            sh_g: kraw,
            sh_u: vraw,
            sh_h: a((if ex.fq2.is_some() { 4 } else { 2 }) * m * 512)?,
            y_gu: gate_rot,
            xdn: zbuf,
            xdn_h: a(2 * 8 * m * 512)?,
            sumx_dn: a(f(8))?,
            y_dn: qc,
            cnt: a(NEXP * 4)?,
            off: a(NEXP * 4)?,
            cursor: a(NEXP * 4)?,
            wl: a(wl_cap * 16)?,
            nwl: a(16)?,
            sorted: a(f(8))?,
            taps: if with_taps { a(f(TAP_ROW))? } else { 0 },
            // FITQ2: s8 언팩(WBUF) + (옵트인) FP16 언팩(2·WBUF, 트랙 G-2).
            wbuf: a(if !use_cublas { 16 } else if ex.fq2.is_some() { crate::qwen4_fitq2::WBUF } else { 2 * 8192 * 2048 })?,
            f16_out: a(if use_cublas && acc16 { 2 * m * WIDE } else { 16 })?,
            sx_big: a(f(1))?,
            sx_rot: a(f(1))?,
            sx_dn: a(f(8))?,
            hc_inv: a(f(4))?,
            mrope: a(m * 12)?,
        };
        let mut pinned = Vec::new();
        let mut pin_ev = Vec::new();
        for _ in 0..3 {
            pinned.push(drv.mem_host_alloc(in_bytes).map_err(s)?);
            pin_ev.push(drv.event_create(0).map_err(s)?);
        }
        Ok(Self {
            ex,
            pf,
            qk,
            m,
            vision_pool: small_vision.unwrap_or(VisionScratchPool {
                act_ptr: b.y_dn,
                act_bytes: m * WIDE * 8,
                w_ptr: b.gate_rot,
                w_bytes: m * WIDE * 4,
            }),
            b,
            _keep: keep,
            pinned: RefCell::new(pinned),
            pin_ev,
            pin_ring: Cell::new(0),
            pin_used: (0..3).map(|_| Cell::new(false)).collect(),
            prof: std::env::var("PF_PROFILE").is_ok(),
            prof_last: Cell::new(Instant::now()),
            prof_acc: RefCell::new(BTreeMap::new()),
            host_s: Cell::new(0.0),
            taps_on: Cell::new(false),
            mrope_on: Cell::new(false),
            hl,
            cb,
            hc_fuse,
            fused_deq,
            acc16,
            host_threads,
            moe2: std::env::var("PF_MOE2").map(|v| v != "0").unwrap_or(true),
            moe_rt: std::env::var("PF_MOE_RT").ok().and_then(|v| v.parse().ok()).filter(|v| *v == 1 || *v == 2).unwrap_or(2),
            i8: hl == 0 && std::env::var("PF_I8").map(|v| v != "0").unwrap_or(true),
            i8_mask: std::env::var("PF_I8_MASK").ok().and_then(|v| v.parse().ok()).unwrap_or(7),
            attn_tc: std::env::var("PF_ATTN_TC").map(|v| v != "0").unwrap_or(true),
            attn_v2: std::env::var("PF_ATTN_V2").map(|v| v != "0").unwrap_or(true),
            score_tc: std::env::var("PF_SCORE_TC").map(|v| v != "0").unwrap_or(true),
            rec2: std::env::var("PF_REC2").map(|v| v != "0").unwrap_or(true),
            wy_from: Cell::new(0),
            wy: Cell::new(std::env::var("PF_WY").map(|v| v != "0").unwrap_or(true)),
            wy_f16: std::env::var("PF_WY_F16").map(|v| v != "0").unwrap_or(true),
            dcublas: use_cublas && std::env::var("PF_DCUBLAS").map(|v| v != "0").unwrap_or(true),
            stop: Cell::new(None),
            moe_f16: std::env::var("PF_MOE_F16").map(|v| v != "0").unwrap_or(true),
            hc_up_fuse: std::env::var("PF_HC_UP_FUSE").map(|v| v != "0").unwrap_or(true),
            fq2p: if ex.fq2.is_some() && use_cublas && std::env::var("PF_FQ2_FAST").map(|v| v != "0").unwrap_or(true) {
                Some(crate::qwen4_fitq2_prefill::Fq2Prefill::load(drv)?)
            } else {
                None
            },
            fq2_pre: Cell::new(0),
            l2: crate::l2_discard::L2Discard::load(drv),
        })
    }

    /// 청크 스크래치 바이트 합.
    pub fn scratch_bytes(&self) -> usize {
        self._keep.iter().map(|b| b.len()).sum()
    }

    /// `PF_PROFILE=1`일 때 단계별 누적 초(동기화 포함 측정).
    pub fn profile(&self) -> Vec<(&'static str, f64)> {
        self.prof_acc.borrow().iter().map(|(k, v)| (*k, *v)).collect()
    }

    /// cuBLAS f16 경로 사용 가능 여부(/health 표시용).
    pub fn has_cublas(&self) -> bool {
        self.cb.is_some()
    }

    /// 내부 cuBLAS 핸들 참조(Zero-VRAM 비전 인코더 공유용).
    pub fn cublas(&self) -> Option<&CublasF16> {
        self.cb.as_ref()
    }

    /// 이미지 인코딩이 끝나면 청크 프리필이 같은 스크래치를 재사용한다.
    pub fn vision_scratch_pool(&self) -> VisionScratchPool {
        self.vision_pool
    }

    fn tick(&self, name: &'static str) -> Result<(), String> {
        if self.prof {
            self.ex.stream.synchronize().map_err(s)?;
            let now = Instant::now();
            *self.prof_acc.borrow_mut().entry(name).or_insert(0.0) += (now - self.prof_last.get()).as_secs_f64();
            self.prof_last.set(now);
        }
        Ok(())
    }

    // ───────────────────────────── GEMM 런치 ─────────────────────────────

    fn lo(&self, grp: u32, xl: u64) -> u64 {
        if self.hl & grp != 0 {
            xl
        } else {
            0
        }
    }

    /// FP16 언팩 + cublasGemmEx 경로(dense 큰 투영).
    /// 기본(`fused_deq`)은 w = unit·s_row·(q − CENTRE) 실값 f16으로 직접 언팩해 에필로그를 생략한다.
    /// `acc16`이면 `CUBLAS_COMPUTE_16F`로 누산해 f16 출력 후 f32로 변환한다.
    fn gemm_lin_cublas(&self, l: &GpuLinear, xh: u64, xl: u64, sumx: u64, y: u64, m: usize) -> Result<(), String> {
        let cb = self.cb.as_ref().ok_or("cuBLAS 없음")?;
        let st = &self.ex.stream;
        let (n, k) = (l.n, l.k);
        let w16 = self.b.wbuf;
        let mut frac = 0.0f32;
        let mut unit = 1.0f32;
        match l.kind {
            LinearKind::Packed(t) => {
                unit = l.unit;
                frac = tier_frac(t.code());
                let ki = k as i32;
                if self.fused_deq {
                    let name = self.ex.nm(format!("pf_dequant_real_{}", t.code()));
                    let (data, sr) = (l.data, l.s_row);
                    let mut p = kargs![data, w16, sr, unit, ki];
                    unsafe { self.pf.launch(name, [(n / 16) as u32, (k / 16).div_ceil(8) as u32, 1], 256, 0, st, &mut p)? };
                } else {
                    let name = self.ex.nm(format!("pf_dequant_{}", t.code()));
                    let data = l.data;
                    let mut p = kargs![data, w16, ki];
                    unsafe { self.pf.launch(name, [(n / 16) as u32, (k / 16).div_ceil(8) as u32, 1], 256, 0, st, &mut p)? };
                }
            }
            LinearKind::Plain8 => {
                if self.fused_deq {
                    let (data, sr, ki, ni) = (l.data, l.s_row, k as i32, (n * k) as i32);
                    let mut p = kargs![data, w16, sr, ki, ni];
                    unsafe { self.pf.launch("pf_dequant_p8_real", [(n * k).div_ceil(1024) as u32, 1, 1], 256, 0, st, &mut p)? };
                } else {
                    let (data, ni) = (l.data, (n * k) as i32);
                    let mut p = kargs![data, w16, ni];
                    unsafe { self.pf.launch("pf_dequant_p8", [(n * k).div_ceil(1024) as u32, 1, 1], 256, 0, st, &mut p)? };
                }
            }
        };
        if self.acc16 {
            let y16 = self.b.f16_out;
            unsafe {
                cb.gemm_f16_nt_acc16(m, n, k, xh, w16, y16, false, st.handle())?;
                if self.lo(2, xl) != 0 {
                    cb.gemm_f16_nt_acc16(m, n, k, xl, w16, y16, true, st.handle())?;
                }
            }
            let cnt = (m * n) as i32;
            let mut p = kargs![y16, y, cnt];
            unsafe { self.pf.launch("pf_f16_to_f32", [((m * n) as u32).div_ceil(1024), 1, 1], 256, 0, st, &mut p)? };
        } else {
            unsafe {
                cb.gemm_f16_nt(m, n, k, xh, w16, y, 0.0, st.handle())?;
                if self.lo(2, xl) != 0 {
                    cb.gemm_f16_nt(m, n, k, xl, w16, y, 1.0, st.handle())?;
                }
            }
        }
        if self.fused_deq {
            return Ok(());
        }
        let (sr, ni) = (l.s_row, n as i32);
        let mut p = kargs![y, sumx, sr, unit, frac, ni];
        unsafe { self.pf.launch("pf_epilogue", [n.div_ceil(256) as u32, m as u32, 1], 256, 0, st, &mut p) }
    }

    /// BF16 exact 가중치 [N][K]를 f16으로 언팩해 cublasGemmEx로 곱한다.
    fn gemm_bf_cublas(&self, w: &GpuExact, xh: u64, xl: u64, y: u64, m: usize) -> Result<(), String> {
        let cb = self.cb.as_ref().ok_or("cuBLAS 없음")?;
        let st = &self.ex.stream;
        let (n, k) = (w.shape[0], w.shape[1]);
        let (w16, wp, n2) = (self.b.wbuf, w.ptr, (n * k / 2) as i32);
        let mut p = kargs![wp, w16, n2];
        unsafe { self.pf.launch("pf_dequant_bf", [((n * k / 2) as usize).div_ceil(256) as u32, 1, 1], 256, 0, st, &mut p)? };
        unsafe {
            cb.gemm_f16_nt(m, n, k, xh, w16, y, 0.0, st.handle())?;
            if self.lo(1, xl) != 0 {
                cb.gemm_f16_nt(m, n, k, xl, w16, y, 1.0, st.handle())?;
            }
        }
        Ok(())
    }

    /// `sx != 0`이면 INT8 경로(xh = s8 교차 배치, sumx = Σq, sx = 토큰 스케일).
    fn gemm_lin(&self, l: &GpuLinear, xh: u64, xl: u64, sumx: u64, sx: u64, y: u64, m: usize) -> Result<(), String> {
        if sx != 0 {
            if !self.lin_i8(l) {
                return Err(format!("INT8 경로 불가 형상 N={} K={}", l.n, l.k));
            }
            if self.dcublas_ok(l, m) {
                return self.gemm_lin_i8_cublas(l, xh, sumx, sx, y, m, false).map(|_| ());
            }
            let name: &'static str = match l.kind {
                LinearKind::Packed(t) => self.ex.nm(format!("pf_gemm_dense_i8_{}", t.code())),
                LinearKind::Plain8 => "pf_gemm_dense_i8_p8",
            };
            let unit = match l.kind {
                LinearKind::Packed(_) => l.unit,
                LinearKind::Plain8 => 1.0f32,
            };
            let (w, sr, n, k, mi) = (l.data, l.s_row, l.n as i32, l.k as i32, m as i32);
            let mut p = kargs![xh, sx, sumx, w, sr, unit, y, n, k, mi];
            return unsafe {
                self.pf.launch(name, [(l.n / 64) as u32, m.div_ceil(PF_TB) as u32, 1], 128, 0, &self.ex.stream, &mut p)
            };
        }
        if self.cb.is_some() && l.n >= 256 && m >= 128 {
            return self.gemm_lin_cublas(l, xh, xl, sumx, y, m);
        }
        let xl = self.lo(2, xl);
        let (name, unit): (&'static str, f32) = match l.kind {
            LinearKind::Packed(t) => (self.ex.nm(format!("pf_gemm_dense_{}", t.code())), l.unit),
            LinearKind::Plain8 => ("pf_gemm_dense_p8", 1.0),
        };
        let (w, sr, n, k, mi) = (l.data, l.s_row, l.n as i32, l.k as i32, m as i32);
        let mut p = kargs![xh, xl, sumx, w, sr, unit, y, n, k, mi];
        unsafe {
            self.pf.launch(name, [l.n.div_ceil(64) as u32, m.div_ceil(PF_TB) as u32, 1], 128, 0, &self.ex.stream, &mut p)
        }
    }

    fn dcublas_ok(&self, l: &GpuLinear, m: usize) -> bool {
        self.dcublas && m >= 128 && l.n * l.k <= 2 * 8192 * 2048
    }

    /// 좁고 긴 형상(N ≤ 512, K ≥ 4096: HC down)은 split-K로 병렬도를 확보한다. 분할 수(1 = 미사용).
    /// M > 2048이면 이미 그리드가 충분히 넓으므로 splits를 절반(4)으로 줄여 모든 꼬리 길이(예: 3952)에서도 wbuf 32 MiB 안에 수용한다.
    fn splitk(l: &GpuLinear, m: usize) -> usize {
        if l.n <= 512 && l.k >= 4096 && l.k % 1024 == 0 {
            if m > 2048 { (l.k / 2048).max(2) } else { l.k / 1024 }
        } else {
            1
        }
    }

    /// INT8 dense GEMM. `defer`이고 cuBLAS 경로면 y에 s32 누산만 남기고 `Some((unit, corr))`을 돌려준다(소비 커널이 에필로그 융합).
    fn gemm_lin_defer(&self, l: &GpuLinear, xh: u64, xl: u64, sumx: u64, sx: u64, y: u64, m: usize) -> Result<Option<(f32, f32)>, String> {
        if sx != 0 && self.dcublas_ok(l, m) && Self::splitk(l, m) == 1 {
            return self.gemm_lin_i8_cublas(l, xh, sumx, sx, y, m, true);
        }
        self.gemm_lin(l, xh, xl, sumx, sx, y, m)?;
        Ok(None)
    }

    /// INT8 dense: FITQ/plain8 → s8(교차 배치) 언팩 → cublasGemmEx(INT8, INT32 출력 = y 자리) → 제자리 f32 에필로그.
    fn gemm_lin_i8_cublas(&self, l: &GpuLinear, xq: u64, sq: u64, sx: u64, y: u64, m: usize, defer: bool) -> Result<Option<(f32, f32)>, String> {
        let cb = self.cb.as_ref().ok_or("cuBLAS 없음")?;
        let st = &self.ex.stream;
        let (n, k, w8) = (l.n, l.k, self.b.wbuf);
        let (unit, corr) = match l.kind {
            LinearKind::Packed(t) => {
                let name = self.ex.nm(format!("pf_unpack_s8_{}", t.code()));
                let (data, ki) = (l.data, k as i32);
                let mut p = kargs![data, w8, ki];
                unsafe { self.pf.launch(name, [(n / 16) as u32, (k / 32).div_ceil(8) as u32, 1], 256, 0, st, &mut p)? };
                (l.unit, tier_off(t.code()) - tier_frac(t.code()))
            }
            LinearKind::Plain8 => {
                let (data, ng) = (l.data, (n * k / 32) as i32);
                let mut p = kargs![data, w8, ng];
                unsafe { self.pf.launch("pf_unpack_s8_p8", [(n * k / 32).div_ceil(256) as u32, 1, 1], 256, 0, st, &mut p)? };
                (1.0f32, 0.0f32)
            }
        };
        let (sr, ni) = (l.s_row, n as i32);
        let splits = Self::splitk(l, m);
        if splits > 1 {
            // 부분합 [splits][m][n] s32는 언팩 가중치 뒤 wbuf 여유 공간(32 MiB 중 N·K 이후)에 둔다.
            let cpart = w8 + ((n * k + 255) & !255usize) as u64;
            if (n * k + 255) / 256 * 256 + splits * m * n * 4 > 2 * 8192 * 2048 {
                return Err(format!("split-K 스크래치 부족 N={n} K={k} M={m}"));
            }
            unsafe { cb.gemm_i8_nt_splitk(m, n, k, splits, xq, w8, cpart, st.handle())? };
            let (sp, mi) = (splits as i32, m as i32);
            let mut p = kargs![cpart, sp, y, sx, sq, sr, unit, corr, ni, mi];
            unsafe { self.pf.launch("pf_epi_i8_sum", [n.div_ceil(1024) as u32, m as u32, 1], 256, 0, st, &mut p)? };
            return Ok(None);
        }
        unsafe { cb.gemm_i8_nt(m, n, k, xq, w8, y, st.handle())? };
        if defer {
            return Ok(Some((unit, corr)));
        }
        let mut p = kargs![y, sx, sq, sr, unit, corr, ni];
        unsafe { self.pf.launch("pf_epi_i8", [n.div_ceil(1024) as u32, m as u32, 1], 256, 0, st, &mut p)? };
        Ok(None)
    }

    /// 지연 에필로그 + 출력 회전(qkv/z): y(s32) → f32 회전 결과 제자리.
    fn rht_out_i8(&self, y: u64, signs: u64, sx: u64, sq: u64, sr: u64, (unit, corr): (f32, f32), n: usize, m: usize) -> Result<(), String> {
        let (ni, mi) = (n as i32, m as i32);
        let mut p = kargs![y, signs, sx, sq, sr, unit, corr, ni, mi];
        unsafe { self.pf.launch("pf_rht_out_i8", [(m * (n / 128)).div_ceil(4) as u32, 1, 1], 128, 0, &self.ex.stream, &mut p) }
    }

    fn gemm_bf(&self, w: &GpuExact, xh: u64, xl: u64, y: u64, m: usize) -> Result<(), String> {
        if self.cb.is_some() && w.shape[0] >= 32 && m >= 128 {
            return self.gemm_bf_cublas(w, xh, xl, y, m);
        }
        let xl = self.lo(1, xl);
        let (n, k) = (w.shape[0], w.shape[1]);
        let (wp, zero, unit, ni, ki, mi) = (w.ptr, 0u64, 1.0f32, n as i32, k as i32, m as i32);
        let mut p = kargs![xh, xl, zero, wp, zero, unit, y, ni, ki, mi];
        unsafe {
            self.pf.launch("pf_gemm_dense_bf", [n.div_ceil(64) as u32, m.div_ceil(PF_TB) as u32, 1], 128, 0, &self.ex.stream, &mut p)
        }
    }

    /// f32 [rows][k] → f16 + 행 합.
    fn cvt(&self, x: u64, xh: u64, xl: u64, sumx: u64, k: usize, rows: usize, grp: u32) -> Result<(), String> {
        let xl = self.lo(grp, xl);
        let ki = k as i32;
        let mut p = kargs![x, xh, xl, sumx, ki];
        unsafe { self.pf.launch("pf_cvt_f16", [rows as u32, 1, 1], 256, 0, &self.ex.stream, &mut p) }
    }

    /// FITQ 소비자용 활성 준비: INT8 경로면 s8+sx+Σq(반환 sx), 아니면 f16(+lo)+Σx(반환 0).
    /// `cls`: INT8 구간 비트(1 = MoE, 2 = dense, 4 = HC).
    fn act(&self, x: u64, xh: u64, xl: u64, sumx: u64, sx: u64, k: usize, rows: usize, grp: u32, cls: u32) -> Result<u64, String> {
        if self.i8 && self.i8_mask & cls != 0 && k % 128 == 0 && k <= 8192 {
            let ki = k as i32;
            let mut p = kargs![x, xh, sx, sumx, ki];
            unsafe { self.pf.launch("pf_quant_i8", [rows as u32, 1, 1], 256, 0, &self.ex.stream, &mut p)? };
            return Ok(sx);
        }
        self.cvt(x, xh, xl, sumx, k, rows, grp)?;
        Ok(0)
    }

    /// INT8 dense 경로를 쓸 수 있는 형상인가.
    fn lin_i8(&self, l: &GpuLinear) -> bool {
        self.i8 && l.n % 64 == 0 && l.k % 128 == 0
    }

    fn rot_in2048(&self, x: u64, sign: u64, y: u64, k: usize, m: usize) -> Result<(), String> {
        let mut p = kargs![x, sign, y];
        unsafe { self.ex.lay.launch("qwen4_rot_in2048_f32", [(k / 2048) as u32, m as u32, 1], 256, 0, &self.ex.stream, &mut p) }
    }

    fn rht_out(&self, x: u64, signs: u64, y: u64, n: usize, m: usize) -> Result<(), String> {
        let (ni, mi, roti, scale) = (n as i32, m as i32, 128i32, 1.0f32 / (128.0f32).sqrt());
        let mut p = kargs![x, signs, y, ni, mi, roti, scale];
        let warps = m * (n / 128);
        unsafe { self.ex.fit.launch("qwen4_rht_out_f32", [warps.div_ceil(4) as u32, 1, 1], 128, 0, &self.ex.stream, &mut p) }
    }

    // ───────────────────────────── 블록 ─────────────────────────────

    fn batch(&self, m: usize) -> crate::qwen4_fitq2::Batch<'_, 'd> {
        self.ex.batch(&self.ex.stream, m).chunk(self.b.xh_big, self.cb.as_ref(), self.b.wbuf)
    }

    /// FITQ2 프리필 전용 경로(모든 형상이 지원될 때만). 없으면 호출자가 `batch`로 폴백한다.
    fn fast(&self, m: usize, ls: &[&GpuLinear]) -> Option<crate::qwen4_fitq2_prefill::Pf<'_, 'd>> {
        let x = self.fq2p.as_ref()?;
        if !ls.iter().all(|l| crate::qwen4_fitq2_prefill::Fq2Prefill::ok(l, m)) {
            return None;
        }
        Some(crate::qwen4_fitq2_prefill::Pf { x, st: &self.ex.stream, scratch: self.b.xh_big, wbuf: self.b.wbuf, rows: m })
    }

    /// 반환: `hc_mix`가 `xh_rot(s8)+sx_rot+sumx_rot` 및 `xh_blk(f16)`을 직출력 완료했는지 여부.
    fn hc_mix(&self, hc: &crate::qwen4_weights::Qwen4Hc, pend: Option<Pend>, inj_out: u64, rot_sign: u64, tap: u64, m: usize, want_rot_i8: bool, want_blk_f32: bool) -> Result<bool, String> {
        let b = &self.b;
        let st = &self.ex.stream;
        if self.ex.fq2.is_some() {
            self.fq2_pre.set(0);
            let mixer = !want_blk_f32;
            if let Some(f) = self.fast(m, &[&hc.down, &hc.up]) {
                // 트랙 G-5: HC 청크 융합(`Pf::hc`, 기존 경로와 비트 동일). 믹서 입력이면 다음 투영 A8까지 직출력.
                let pb = pend.map_or([0, 0, 0], |p| [p.blk, p.inj, p.osign]);
                let pre = if mixer { rot_sign } else { 0 };
                f.hc(hc, pb, [b.res, b.hc_inv, b.lo, b.gate_rot, b.blk_in, inj_out, tap], pre)?;
                self.fq2_pre.set(pre);
            } else {
                self.batch(m).hc(hc, pend, inj_out, tap, [b.res, b.xn, b.lo, b.lo2, b.gate_rot, b.blk_in])?;
            }
            self.tick("hc")?;
            return Ok(false);
        }
        let (pb, pi, po) = pend.map_or((0, 0, 0), |p| (p.blk, p.inj, p.osign));
        let (res, hcn, injw, sg, xn) = (b.res, hc.hc_norm.ptr, hc.block_inject.ptr, hc.down.sign_in, b.xn);
        let xl_big = if self.hl & 2 != 0 { b.xl_big } else { 0 };
        let sx1;
        // up GEMM 에필로그를 mix_out에 융합하는 경로면 xn f32를 쓰지 않는다(mix_out이 res·inv로 재계산; 디버그 중단 시에만 기록).
        let fuse_up = self.hc_fuse && self.i8 && self.i8_mask & 4 != 0 && self.dcublas_ok(&hc.up, m) && Self::splitk(&hc.up, m) == 1;
        let fast_512 = fuse_up && self.stop.get().is_none() && self.hl == 0;
        if fast_512 {
            let (xq, sx, sq, inv) = (b.xh_big, b.sx_big, b.sumx_big, b.hc_inv);
            let mut p = kargs![res, pb, pi, po, hcn, injw, sg, xq, sx, sq, inj_out, inv];
            unsafe { self.pf.launch("pf_hc_norm_rht_i8_512", [1, m as u32, 1], 512, 0, st, &mut p)? };
            sx1 = sx;
        } else if self.hc_fuse && self.i8 && self.i8_mask & 4 != 0 {
            let (xq, sx, sq, inv) = (b.xh_big, b.sx_big, b.sumx_big, b.hc_inv);
            let xr_dbg = if self.stop.get().is_some() { b.xr } else { 0 };
            let xn = if fuse_up && self.stop.get().is_none() { 0 } else { xn };
            let mut p = kargs![res, pb, pi, po, hcn, injw, sg, xn, xq, sx, sq, xr_dbg, inj_out, inv];
            unsafe { self.pf.launch("pf_hc_norm_rht_i8", [1, m as u32, 1], 1024, 0, st, &mut p)? };
            sx1 = sx;
        } else if self.hc_fuse {
            // xr f32 왕복 제거: 회전 결과를 xh/xl/sumx로 직접 기록한다(디버그 중단 시에만 xr도 기록).
            let xh = b.xh_big;
            let sumx = b.sumx_big;
            let xr_dbg = if self.stop.get().is_some() { b.xr } else { 0 };
            let mut p = kargs![res, pb, pi, po, hcn, injw, sg, xn, xh, xl_big, sumx, xr_dbg, inj_out];
            unsafe { self.pf.launch("pf_hc_norm_rht_f16", [1, m as u32, 1], 1024, 0, st, &mut p)? };
            sx1 = 0;
        } else {
            let xr = b.xr;
            let mut p = kargs![res, pb, pi, po, hcn, injw, sg, xn, xr, inj_out];
            unsafe { self.ex.lay.launch("qwen4_hc_norm_rht_f32", [1, m as u32, 1], 1024, 0, st, &mut p)? };
            sx1 = self.act(b.xr, b.xh_big, b.xl_big, b.sumx_big, b.sx_big, WIDE, m, 2, 4)?;
        }
        self.gemm_lin(&hc.down, b.xh_big, xl_big, b.sumx_big, sx1, b.lo, m)?;
        let (lo, osg, isg, lo2) = (b.lo, hc.down.out_signs, hc.up.sign_in, b.lo2);
        let sx2 = if fast_512 {
            let (xq, sx, sq) = (b.xh_big, b.sx_big, b.sumx_big);
            let mut p = kargs![lo, osg, isg, xq, sx, sq];
            unsafe { self.pf.launch("pf_hc_mid_i8", [1, m as u32, 1], 64, 0, st, &mut p)? };
            sx
        } else {
            let mut p = kargs![lo, osg, isg, lo2];
            unsafe { self.ex.lay.launch("qwen4_hc_mid_f32", [1, m as u32, 1], 64, 0, st, &mut p)? };
            self.act(b.lo2, b.xh_big, b.xl_big, b.sumx_big, b.sx_big, 256, m, 2, 4)?
        };
        let mut fused_out = false;
        let use_up_mix = fast_512
            && self.hc_up_fuse
            && matches!(hc.up.kind, LinearKind::Plain8)
            && hc.up.n == WIDE
            && hc.up.k == 256;
        if use_up_mix {
            let (xq, wu8, sr, uo, inv, bi, xhb) = (b.xh_big, hc.up.data, hc.up.s_row, hc.up.out_signs, b.hc_inv, b.blk_in, b.xh_blk);
            let xhb_out = if want_rot_i8 && rot_sign != 0 { xhb } else { 0 };
            let mi = m as i32;
            let mut p = kargs![xq, sx2, wu8, sr, uo, res, inv, hcn, bi, xhb_out, tap, mi];
            unsafe { self.pf.launch("pf_hc_up_mix_i8", [16, m.div_ceil(32) as u32, 1], 128, 0, st, &mut p)? };
            if want_rot_i8 && rot_sign != 0 {
                let (xqr, sxr, sqr) = (b.xh_rot, b.sx_rot, b.sumx_rot);
                let mut p = kargs![bi, rot_sign, xqr, sxr, sqr];
                unsafe { self.pf.launch("pf_rot_in2048_i8_2k", [1, m as u32, 1], 256, 0, st, &mut p)? };
                fused_out = true;
            }
        } else {
            let du = self.gemm_lin_defer(&hc.up, b.xh_big, xl_big, b.sumx_big, sx2, b.gate_rot, m)?;
            let (gr, uo, xn2, bi, xo) = (b.gate_rot, hc.up.out_signs, b.xn, b.blk_in, b.xrot);
            if let Some((unit, corr)) = du {
                if !fuse_up {
                    return Err("HC up 에필로그 융합 조건 불일치".into());
                }
                let (sq, sr, inv) = (b.sumx_big, hc.up.s_row, b.hc_inv);
                if fast_512 && want_rot_i8 && rot_sign != 0 {
                    let (xhb, xqr, sxr, sqr) = (b.xh_blk, b.xh_rot, b.sx_rot, b.sumx_rot);
                    let bi_out = if want_blk_f32 { bi } else { 0 };
                    let mut p = kargs![gr, uo, sx2, sq, sr, unit, corr, res, inv, hcn, rot_sign, bi_out, xhb, xqr, sxr, sqr, tap];
                    unsafe { self.pf.launch("pf_hc_mix_out_i8_512", [1, m as u32, 1], 512, 0, st, &mut p)? };
                    fused_out = true;
                } else {
                    let mut p = kargs![gr, uo, sx2, sq, sr, unit, corr, res, inv, hcn, rot_sign, bi, xo, tap];
                    unsafe { self.pf.launch("pf_hc_mix_out_i8", [1, m as u32, 1], 1024, 0, st, &mut p)? };
                }
            } else {
                let mut p = kargs![gr, uo, xn2, rot_sign, bi, xo, tap];
                unsafe { self.ex.lay.launch("qwen4_hc_mix_out_f32", [1, m as u32, 1], 1024, 0, st, &mut p)? };
            }
        }
        self.tick("hc")?;
        Ok(fused_out)
    }

    fn gdn(&self, l: usize, g: &crate::qwen4_weights::Qwen4Gdn, m: usize, pre_quant: bool) -> Result<u64, String> {
        let b = &self.b;
        let ex = self.ex;
        let st = &ex.stream;
        let gi = ex.gdn_index[l].ok_or("GDN 인덱스")?;
        if g.in_proj_z.sign_in != g.in_proj_qkv.sign_in {
            return Err(format!("층 {l}: in_proj_z와 in_proj_qkv의 sign_in이 다르다"));
        }
        // 고속 경로는 GEMM 에필로그의 인라인 H128(`qwen4_rht_out_f32`와 비트 동일)로 출력 회전을 끝낸다.
        let mut rotated = false;
        let pre = self.fq2_pre.take();
        let (dq, dz) = if ex.fq2.is_some() {
            if let Some(f) = self.fast(m, &[&g.in_proj_qkv, &g.in_proj_z]) {
                let inl = g.in_proj_qkv.rot_out == 128 && g.in_proj_z.rot_out == 128;
                let pre = if pre == g.in_proj_qkv.sign_in { pre } else { 0 };
                f.dense_group_pre(b.blk_in, pre, &[(&g.in_proj_qkv, b.qkv, !inl), (&g.in_proj_z, b.zbuf, !inl)])?;
                rotated = inl;
            } else {
                let batch = self.batch(m);
                batch.dense(b.blk_in, &g.in_proj_qkv, b.qkv, true)?;
                batch.dense(b.blk_in, &g.in_proj_z, b.zbuf, true)?;
            }
            (None, None)
        } else {
            let sx = if pre_quant {
                b.sx_rot
            } else {
                self.act(b.xrot, b.xh_rot, b.xl_rot, b.sumx_rot, b.sx_rot, D, m, 2, 2)?
            };
            let dq = self.gemm_lin_defer(&g.in_proj_qkv, b.xh_rot, b.xl_rot, b.sumx_rot, sx, b.qkv, m)?;
            let dz = self.gemm_lin_defer(&g.in_proj_z, b.xh_rot, b.xl_rot, b.sumx_rot, sx, b.zbuf, m)?;
            (dq, dz)
        };
        if !pre_quant {
            self.cvt(b.blk_in, b.xh_blk, b.xl_blk, 0, D, m, 1)?;
        }
        self.gemm_bf(&g.in_proj_a, b.xh_blk, b.xl_blk, b.ab_a, m)?;
        self.gemm_bf(&g.in_proj_b, b.xh_blk, b.xl_blk, b.ab_b, m)?;
        self.tick("gdn_proj")?;
        match dq {
            Some(e) => self.rht_out_i8(b.qkv, g.in_proj_qkv.out_signs, b.sx_rot, b.sumx_rot, g.in_proj_qkv.s_row, e, WIDE, m)?,
            None if !rotated => self.rht_out(b.qkv, g.in_proj_qkv.out_signs, b.qkv, WIDE, m)?,
            None => {}
        }
        match dz {
            Some(e) => self.rht_out_i8(b.zbuf, g.in_proj_z.out_signs, b.sx_rot, b.sumx_rot, g.in_proj_z.s_row, e, 4096, m)?,
            None if !rotated => self.rht_out(b.zbuf, g.in_proj_z.out_signs, b.zbuf, 4096, m)?,
            None => {}
        }
        let ring = ex.sp().gdn_ring + (gi * GDN_RING_SLOTS * WIDE * 4) as u64;
        let sst = ex.sp().gdn_s + (gi * 32 * 16384 * 4) as u64;
        let (qkv, cw, meta, cvb, mi) = (b.qkv, g.conv1d.ptr, b.meta, b.cvb, m as i32);
        let mut p = kargs![qkv, ring, cw, meta, cvb, mi];
        unsafe { self.pf.launch("pf_gdn_conv_norm", [m.div_ceil(64) as u32, 32, 1], 256, 0, st, &mut p)? };
        let mut p = kargs![qkv, ring, meta, mi];
        unsafe { self.pf.launch("pf_gdn_ring_commit", [32, 3, 1], 256, 0, st, &mut p)? };
        let (aa, ab, al, dtb, o) = (b.ab_a, b.ab_b, g.a_log.ptr, g.dt_bias.ptr, b.attn_out);
        let nch = m.div_ceil(64);
        let ms = self.m;
        let aq_bytes = 32 * nch * 64 * 64 * 4;
        if self.wy.get() && ex.w.layers[l].index >= self.wy_from.get() && ms >= 64 && aq_bytes + 32 * ms * 4 <= 4096 * 4 * ms {
            // Ũ/W → qkv 버퍼(conv·링 커밋 후 죽음, [32][ms][128] × 2), Aqkᵀ·g → gated 버퍼(게이트 전까지 비어 있음).
            let (ut, wt) = (b.qkv, b.qkv + (32 * ms * 128 * 4) as u64);
            let (aq, gl, msi) = (b.gated, b.gated + aq_bytes as u64, ms as i32);
            let (k1, k2) = if self.wy_f16 { ("pf_gdn_wy_f16", "pf_gdn_chunk_f16") } else { ("pf_gdn_wy", "pf_gdn_chunk") };
            let mut p = kargs![cvb, aa, ab, al, dtb, ut, wt, aq, gl, mi, msi];
            unsafe { self.pf.launch(k1, [32, nch as u32, 1], 256, 0, st, &mut p)? };
            let mut p = kargs![cvb, ut, wt, aq, gl, sst, o, mi, msi];
            unsafe { self.pf.launch(k2, [128, 1, 1], 256, 0, st, &mut p)? };
        } else if self.rec2 {
            let mut p = kargs![cvb, aa, ab, al, dtb, sst, o, mi];
            unsafe { self.pf.launch("pf_gdn_rec2", [128, 1, 1], 256, 0, st, &mut p)? };
        } else {
            let mut p = kargs![cvb, aa, ab, al, dtb, sst, o, mi];
            unsafe { self.pf.launch("pf_gdn_rec", [32, 1, 1], 256, 0, st, &mut p)? };
        }
        let (z, nw) = (b.zbuf, g.norm.ptr);
        if ex.fq2.is_some() {
            if let Some(f) = self.fast(m, &[&g.out_proj]).filter(|_| self.stop.get().is_none() && g.out_proj.k == 4096) {
                f.gdn_gate(o, z, nw, g.out_proj.sign_in)?;
                self.tick("gdn_rec")?;
                f.gemm(&g.out_proj, b.mixer_rot, true)?;
            } else {
                let gt = b.gated;
                let mut p = kargs![o, z, nw, gt];
                unsafe { self.pf.launch("pf_gdn_gate", [32, m as u32, 1], 128, 0, st, &mut p)? };
                self.tick("gdn_rec")?;
                self.batch(m).dense(gt, &g.out_proj, b.mixer_rot, true)?;
            }
            self.tick("gdn_out")?;
            return Ok(g.out_proj.out_signs);
        }
        let sx = if self.i8 && self.i8_mask & 2 != 0 && self.stop.get().is_none() {
            self.tick("gdn_rec")?;
            let (sg, xq, sx_, sq) = (g.out_proj.sign_in, b.xh_big, b.sx_big, b.sumx_big);
            let mut p = kargs![o, z, nw, sg, xq, sx_, sq];
            unsafe { self.pf.launch("pf_gdn_gate_rot_i8", [1, m as u32, 1], 256, 0, st, &mut p)? };
            sx_
        } else {
            let gt = b.gated;
            let mut p = kargs![o, z, nw, gt];
            unsafe { self.pf.launch("pf_gdn_gate", [32, m as u32, 1], 128, 0, st, &mut p)? };
            self.tick("gdn_rec")?;
            self.rot_in2048(b.gated, g.out_proj.sign_in, b.gated_rot, 4096, m)?;
            self.act(b.gated_rot, b.xh_big, b.xl_big, b.sumx_big, b.sx_big, 4096, m, 2, 2)?
        };
        self.gemm_lin(&g.out_proj, b.xh_big, b.xl_big, b.sumx_big, sx, b.mixer_rot, m)?;
        self.tick("gdn_out")?;
        Ok(g.out_proj.out_signs)
    }

    fn full_attn(&self, l: usize, a: &crate::qwen4_weights::Qwen4FullAttn, pos0: usize, m: usize, pre_quant: bool) -> Result<u64, String> {
        let b = &self.b;
        let ex = self.ex;
        let st = &ex.stream;
        let ai = ex.attn_index[l].ok_or("Attn 인덱스")?;
        let pre = self.fq2_pre.take();
        if ex.fq2.is_some() {
            let (kl, vl) = (a.k_proj.quant.as_deref().ok_or("FITQ2 K 누락")?, a.v_proj.quant.as_deref().ok_or("FITQ2 V 누락")?);
            if let Some(f) = self.fast(m, &[&a.q_proj, kl, vl]) {
                let pre = if pre == a.q_proj.sign_in { pre } else { 0 };
                f.dense_group_pre(b.blk_in, pre, &[(&a.q_proj, b.qrot, true), (kl, b.kraw, false), (vl, b.vraw, false)])?;
            } else {
                let batch = self.batch(m);
                batch.dense(b.blk_in, &a.q_proj, b.qrot, true)?;
                batch.dense(b.blk_in, kl, b.kraw, false)?;
                batch.dense(b.blk_in, vl, b.vraw, false)?;
            }
        } else {
            let sx = if pre_quant {
                b.sx_rot
            } else {
                self.act(b.xrot, b.xh_rot, b.xl_rot, b.sumx_rot, b.sx_rot, D, m, 2, 2)?
            };
            self.gemm_lin(&a.q_proj, b.xh_rot, b.xl_rot, b.sumx_rot, sx, b.qrot, m)?;
            if !pre_quant {
                self.cvt(b.blk_in, b.xh_blk, b.xl_blk, 0, D, m, 1)?;
            }
            self.gemm_bf(&a.k_proj, b.xh_blk, b.xl_blk, b.kraw, m)?;
            self.gemm_bf(&a.v_proj, b.xh_blk, b.xl_blk, b.vraw, m)?;
        }
        self.tick("attn_proj")?;
        let (qr, qo, kr, vr, qn, kn, meta) = (b.qrot, a.q_proj.out_signs, b.kraw, b.vraw, a.q_norm.ptr, a.k_norm.ptr, b.meta);
        let (qb, gb) = (b.qbuf, b.gbuf);
        let kvm = if ex.cfg.kv_fp16 { 1i32 } else { 0i32 };
        let kv = ex.kv_active(ai);
        let (kq, ks, vq, vs) = (kv.kq, kv.ks, kv.vq, kv.vs);
        let (kqf, ksf, vqf, vsf, near) = (kv.kqf, kv.ksf, kv.vqf, kv.vsf, ex.slot_layout().near_cap as i32);
        let far = ex.far_on();
        if far {
            // Far: 1D(mrope_pos·rope_delta = null) 경로는 qwen4_attn_prep_kv_f32와 비트 동일.
            let (mr, zero_rd) = (if self.mrope_on.get() { b.mrope } else { 0u64 }, 0u64);
            let mut p = kargs![qr, qo, kr, vr, qn, kn, meta, qb, gb, kq, ks, vq, vs, kvm, mr, zero_rd, kqf, ksf, vqf, vsf, near];
            unsafe { ex.lay.launch("qwen4_attn_prep_kv_mrope_far_f32", [18, m as u32, 1], 256, 0, st, &mut p)? };
        } else if self.mrope_on.get() {
            let (mr, zero_rd) = (b.mrope, 0u64);
            let mut p = kargs![qr, qo, kr, vr, qn, kn, meta, qb, gb, kq, ks, vq, vs, kvm, mr, zero_rd];
            unsafe { ex.lay.launch("qwen4_attn_prep_kv_mrope_f32", [18, m as u32, 1], 256, 0, st, &mut p)? };
        } else {
            let mut p = kargs![qr, qo, kr, vr, qn, kn, meta, qb, gb, kq, ks, vq, vs, kvm];
            unsafe { ex.lay.launch("qwen4_attn_prep_kv_f32", [18, m as u32, 1], 256, 0, st, &mut p)? };
        }
        let sel = b.sel;
        if let Some(qs) = ex.qsa.as_ref() {
            // 인덱서: 투영 → q(RMSNorm+RoPE)/원시 키(8192행 링) → 블록 키 → (희소 구간이 있으면) 점수·top-512
            if let Some(l) = &a.index_qk_proj.quant {
                match self.fast(m, &[l]) {
                    Some(f) => f.dense_group(b.blk_in, &[(l, b.idx_proj, false)])?,
                    None => self.batch(m).dense(b.blk_in, l, b.idx_proj, false)?,
                }
            } else {
                self.gemm_bf(&a.index_qk_proj, b.xh_blk, b.xl_blk, b.idx_proj, m)?;
            }
            let (ip, iqn, qi, ik) = (
                b.idx_proj,
                a.index_q_layernorm.ptr,
                b.qidx,
                ex.sp().idxk + (ai * QSA_IKC_RING * 128 * 4) as u64,
            );
            let mut p = kargs![ip, iqn, meta, qi, ik];
            unsafe { self.qk.launch("qwen4_qsa_prep_f32", [5, m as u32, 1], 128, 0, st, &mut p)? };
            let (ikn, bk) = (a.index_k_layernorm.ptr, ex.sp().blkk + (ai * qs.stride() * 128 * 2) as u64);
            let mut p = kargs![ik, ikn, meta, bk];
            unsafe { self.qk.launch("qwen4_qsa_blockkey_f32", [m as u32, 1, 1], 128, 0, st, &mut p)? };
            if pos0 + m > QSA_DENSE_MAX {
                let stride = qs.stride() as i32;
                let gx = ((pos0 + m) / 4).div_ceil(64).max(1) as u32;
                let nsb = m.div_ceil(QSA_QB);
                for sb in 0..nsb {
                    let r0 = sb * QSA_QB;
                    let rows = (m - r0).min(QSA_QB);
                    let qsb = b.qidx + (r0 * 512 * 4) as u64;
                    let msb = b.meta + (4 * (1 + sb)) as u64;
                    let sc = b.scores;
                    let ssb = b.sel + (r0 * 512 * 4) as u64;
                    if self.score_tc {
                        let rws = rows as i32;
                        let mut p = kargs![qsb, bk, msb, sc, stride, rws];
                        unsafe { self.pf.launch("pf_qsa_score_tc_f16", [gx, rows.div_ceil(256) as u32, 1], 128, 0, st, &mut p)? };
                        let mut p = kargs![sc, msb, ssb, stride];
                        unsafe { self.qk.launch("qwen4_qsa_select_f16", [rows as u32, 1, 1], 1024, 0, st, &mut p)? };
                    } else {
                        let mut p = kargs![qsb, bk, msb, sc, stride];
                        unsafe { self.qk.launch("qwen4_qsa_score_f32", [gx, rows as u32, 1], 256, 0, st, &mut p)? };
                        let mut p = kargs![sc, msb, ssb, stride];
                        unsafe { self.qk.launch("qwen4_qsa_select_f32", [rows as u32, 1, 1], 1024, 0, st, &mut p)? };
                    }
                }
            }
        }
        self.tick("qsa_idx")?;
        let (qi, gi_, out) = (b.qbuf, b.gbuf, b.attn_out);
        if ex.cfg.kv_fp16 {
            let mut p = kargs![qi, gi_, kq, vq, meta, sel, out];
            if self.attn_tc {
                let name = if self.attn_v2 { "pf_attn_tc2" } else { "pf_attn_tc" };
                unsafe { self.pf.launch(name, [2, m as u32, 1], 128, 0, st, &mut p)? };
            } else {
                unsafe { self.qk.launch("qwen4_attn_qsa_gate_f32", [16, m as u32, 1], 256, 0, st, &mut p)? };
            }
        } else {
            let mut p = kargs![qi, gi_, kq, ks, vq, vs, meta, sel, out];
            if far {
                if !self.attn_tc {
                    return Err("Far Pinned RAM KV는 TC 프리필 어텐션 필요(PF_ATTN_TC=0 금지)".into());
                }
                let mut p = kargs![qi, gi_, kq, ks, vq, vs, meta, sel, out, kqf, ksf, vqf, vsf, near];
                unsafe { self.pf.launch("pf_attn_tc2_i8_far", [m as u32, 2, 1], 128, 0, st, &mut p)? };
            } else if self.attn_tc {
                unsafe { self.pf.launch("pf_attn_tc2_i8", [m as u32, 2, 1], 128, 0, st, &mut p)? };
            } else {
                unsafe { self.qk.launch("qwen4_attn_qsa_gate_i8_f32", [16, m as u32, 1], 256, 0, st, &mut p)? };
            }
        }
        self.tick("attn_core")?;
        if ex.fq2.is_some() {
            match self.fast(m, &[&a.o_proj]) {
                Some(f) => f.dense_group(b.attn_out, &[(&a.o_proj, b.mixer_rot, true)])?,
                None => self.batch(m).dense(b.attn_out, &a.o_proj, b.mixer_rot, true)?,
            }
            self.tick("attn_out")?;
            return Ok(a.o_proj.out_signs);
        }
        let sx = if self.i8 && self.i8_mask & 2 != 0 && self.stop.get().is_none() {
            let (ao, sg, xq, sx_, sq) = (b.attn_out, a.o_proj.sign_in, b.xh_big, b.sx_big, b.sumx_big);
            let mut p = kargs![ao, sg, xq, sx_, sq];
            unsafe { self.pf.launch("pf_rot_in2048_i8_4k", [1, m as u32, 1], 256, 0, st, &mut p)? };
            sx_
        } else {
            self.rot_in2048(b.attn_out, a.o_proj.sign_in, b.attn_rot, 4096, m)?;
            self.act(b.attn_rot, b.xh_big, b.xl_big, b.sumx_big, b.sx_big, 4096, m, 2, 2)?
        };
        self.gemm_lin(&a.o_proj, b.xh_big, b.xl_big, b.sumx_big, sx, b.mixer_rot, m)?;
        self.tick("attn_out")?;
        Ok(a.o_proj.out_signs)
    }

    fn moe_gemm(&self, set: &ExpertSet, xh: u64, xl: u64, sumx: u64, sx: u64, y: u64, m: usize, gu: bool, f16_out: bool) -> Result<(), String> {
        let b = &self.b;
        if sx != 0 {
            if set.n % 64 != 0 || set.k % 128 != 0 {
                return Err(format!("MoE INT8 경로 불가 형상 N={} K={}", set.n, set.k));
            }
            let (ts, tr, tt, tu) = (set.streams_table(), set.s_row_table(), set.tier_table(), set.unit_table());
            let (wl, nwl, sorted) = (b.wl, b.nwl, b.sorted);
            let (n, k, gm) = (set.n as i32, set.k as i32, gu as i32);
            let wl_cap = (8 * m).div_ceil(PF_TB) + NEXP;
            let mut p = kargs![xh, sx, sumx, ts, tr, tt, tu, wl, nwl, sorted, y, n, k, gm];
            let rt = if set.n % 128 == 0 { self.moe_rt } else { 1 };
            let name = if rt == 2 && f16_out {
                "pf_gemm_moe_i8r2_f16"
            } else if rt == 2 {
                "pf_gemm_moe_i8r2"
            } else {
                "pf_gemm_moe_i8"
            };
            return unsafe { self.pf.launch(name, [(set.n / (64 * rt)) as u32, wl_cap as u32, 1], 128, 0, &self.ex.stream, &mut p) };
        }
        let xl = self.lo(4, xl);
        let (ts, tr, tt, tu) = (set.streams_table(), set.s_row_table(), set.tier_table(), set.unit_table());
        let (wl, nwl, sorted) = (b.wl, b.nwl, b.sorted);
        let (n, k, gm) = (set.n as i32, set.k as i32, gu as i32);
        let wl_cap = (8 * m).div_ceil(PF_TB) + NEXP;
        if self.hl & 4 == 0 && self.moe2 {
            let mut p = kargs![xh, sumx, ts, tr, tt, tu, wl, nwl, sorted, y, n, k, gm];
            return unsafe { self.pf.launch("pf_gemm_moe2", [set.n.div_ceil(64) as u32, wl_cap as u32, 1], 128, 0, &self.ex.stream, &mut p) };
        }
        let mut p = kargs![xh, xl, sumx, ts, tr, tt, tu, wl, nwl, sorted, y, n, k, gm];
        unsafe { self.pf.launch("pf_gemm_moe", [set.n.div_ceil(64) as u32, wl_cap as u32, 1], 128, 0, &self.ex.stream, &mut p) }
    }

    fn moe(&self, ly: &Qwen4Layer, m: usize, pre_quant: bool) -> Result<(), String> {
        let b = &self.b;
        let st = &self.ex.stream;
        let mlp = &ly.mlp;
        let mi = m as i32;
        if !pre_quant {
            self.cvt(b.blk_in, b.xh_blk, b.xl_blk, 0, D, m, 1)?;
        }
        self.gemm_bf(&mlp.gate, b.xh_blk, b.xl_blk, b.logits, m)?;
        {
            let (x, wsg, lg, ids, tw, sg) = (b.blk_in, mlp.shared_expert_gate.ptr, b.logits, b.top_ids, b.top_w, b.sg);
            let mut p = kargs![x, wsg, lg, ids, tw, sg, mi];
            unsafe { self.pf.launch("pf_router_top8", [m.div_ceil(8) as u32, 1, 1], 256, 0, st, &mut p)? };
            let (cnt, off, cur, wl, nwl, sorted) = (b.cnt, b.off, b.cursor, b.wl, b.nwl, b.sorted);
            let nz = NEXP as i32;
            let mut p = kargs![cnt, nz];
            unsafe { self.pf.launch("pf_zero_i32", [1, 1, 1], 256, 0, st, &mut p)? };
            let ns = (8 * m) as i32;
            let mut p = kargs![ids, cnt, ns];
            unsafe { self.pf.launch("pf_moe_count", [(8 * m).div_ceil(256) as u32, 1, 1], 256, 0, st, &mut p)? };
            let mut p = kargs![cnt, off, cur, wl, nwl];
            unsafe { self.pf.launch("pf_moe_plan", [1, 1, 1], 256, 0, st, &mut p)? };
            let mut p = kargs![ids, off, cur, sorted, ns];
            unsafe { self.pf.launch("pf_moe_scatter", [(8 * m).div_ceil(256) as u32, 1, 1], 256, 0, st, &mut p)? };
            if self.ex.fq2.is_some() {
                self.tick("route")?;
                let sh: Vec<&GpuLinear> = [&mlp.shared_gate_proj, &mlp.shared_up_proj, &mlp.shared_down_proj]
                    .iter()
                    .filter_map(|e| e.quant.as_deref())
                    .collect();
                match self.fast(m, &sh).filter(|_| sh.len() == 3) {
                    Some(f) => f.shared(mlp, x, b.sh_g, b.sh_u, b.sh_h, b.y_sh)?,
                    None => self.batch(m).shared(mlp, x, b.sh_g, b.sh_u, b.sh_h, b.y_sh)?,
                }
                self.tick("shared")?;
                match self.fast(m, &[]).filter(|_| m > 16) {
                    Some(f) => f.routed(mlp, x, ids, [wl, nwl, sorted, off], b.y_gu, b.y_dn)?,
                    None => self.batch(m).grouped(wl, nwl, sorted).routed(mlp, x, ids, b.y_gu, b.y_dn)?,
                }
                self.tick("moe_routed")?;
                let (ydn, dos, ysh, bo) = (b.y_dn, mlp.down.out_signs_table(), b.y_sh, b.blk_moe);
                let mut p = kargs![ydn, ids, tw, dos, ysh, sg, bo];
                return unsafe { self.ex.fit.launch("qwen4_moe_down_reduce_f32", [16, m as u32, 1], 256, 0, st, &mut p) };
            }
        }
        self.tick("route")?;
        // 공유 전문가
        self.gemm_bf(&mlp.shared_gate_proj, b.xh_blk, b.xl_blk, b.sh_g, m)?;
        self.gemm_bf(&mlp.shared_up_proj, b.xh_blk, b.xl_blk, b.sh_u, m)?;
        {
            let (g, u, h, hl, n) = (b.sh_g, b.sh_u, b.sh_h, self.lo(1, b.xl_sh), (m * 512) as i32);
            let mut p = kargs![g, u, h, hl, n];
            unsafe { self.pf.launch("pf_swiglu_f16", [(m * 512).div_ceil(256) as u32, 1, 1], 256, 0, st, &mut p)? };
        }
        self.gemm_bf(&mlp.shared_down_proj, b.sh_h, b.xl_sh, b.y_sh, m)?;
        self.tick("shared")?;
        // 라우티드 전문가: gate_up → swiglu+rht(+INT8 직결 융합) → down → reduce
        let sx = if pre_quant {
            b.sx_rot
        } else {
            self.act(b.xrot, b.xh_rot, b.xl_rot, b.sumx_rot, b.sx_rot, D, m, 4, 1)?
        };
        let use_moe_f16 = self.moe_f16 && self.i8 && self.i8_mask & 1 != 0 && self.moe_rt == 2 && self.stop.get().is_none() && sx != 0;
        let gu = &mlp.gate_up;
        self.moe_gemm(gu, b.xh_rot, b.xl_rot, b.sumx_rot, sx, b.y_gu, m, true, use_moe_f16)?;
        self.tick("moe_gu")?;
        let dn = &mlp.down;
        let sx = if self.i8 && self.i8_mask & 1 != 0 && self.stop.get().is_none() {
            let (ygu, ids, osg, dsin, xq, sxd, sqd) =
                (b.y_gu, b.top_ids, gu.out_signs_table(), dn.sign_in_table(), b.xdn_h, b.sx_dn, b.sumx_dn);
            let mut p = kargs![ygu, ids, osg, dsin, xq, sxd, sqd];
            let kname = if use_moe_f16 { "pf_moe_swiglu_rht_i8_f16" } else { "pf_moe_swiglu_rht_i8" };
            unsafe { self.pf.launch(kname, [8, m as u32, 1], 256, 0, st, &mut p)? };
            sxd
        } else {
            let (ygu, ids, osg, dsin, xdn) = (b.y_gu, b.top_ids, gu.out_signs_table(), dn.sign_in_table(), b.xdn);
            let mut p = kargs![ygu, ids, osg, dsin, xdn];
            unsafe { self.ex.fit.launch("qwen4_moe_swiglu_rht_f32", [8, m as u32, 1], 256, 0, st, &mut p)? };
            self.act(b.xdn, b.xdn_h, b.xl_dn, b.sumx_dn, b.sx_dn, 512, 8 * m, 4, 1)?
        };
        self.tick("moe_act")?;
        self.moe_gemm(dn, b.xdn_h, b.xl_dn, b.sumx_dn, sx, b.y_dn, m, false, use_moe_f16)?;
        self.tick("moe_dn")?;
        let (ydn, ids, tw, dos, ysh, sg, bo) = (b.y_dn, b.top_ids, b.top_w, dn.out_signs_table(), b.y_sh, b.sg, b.blk_moe);
        let mut p = kargs![ydn, ids, tw, dos, ysh, sg, bo];
        if use_moe_f16 {
            unsafe { self.pf.launch("pf_moe_down_reduce_f16", [16, m as u32, 1], 256, 0, st, &mut p)? };
        } else {
            unsafe { self.ex.fit.launch("qwen4_moe_down_reduce_f32", [16, m as u32, 1], 256, 0, st, &mut p)? };
        }
        self.tick("moe_red")
    }

    /// 층 1 PLE: 입력 회전 → key/value 투영(GEMM) → 16행 부분 배치로 히스토리 링(32슬롯)을 보호하며 앞단·뒷단 커널.
    fn ple(&self, m: usize) -> Result<(), String> {
        let b = &self.b;
        let ex = self.ex;
        let st = &ex.stream;
        let p = ex.w.ple.as_ref().ok_or("PLE 없음")?;
        if p.key_proj.sign_in != p.value_proj.sign_in {
            return Err("PLE key/value sign_in이 다르다".into());
        }
        let (key_rot, val_rot, gs) = (b.gate_rot, b.mixer_rot, b.xr);
        if ex.fq2.is_some() {
            if let Some(f) = self.fast(m, &[&p.key_proj, &p.value_proj]) {
                f.dense_group(b.ple_in, &[(&p.key_proj, key_rot, true), (&p.value_proj, val_rot, true)])?;
            } else {
                let batch = self.batch(m);
                batch.dense(b.ple_in, &p.key_proj, key_rot, true)?;
                batch.dense(b.ple_in, &p.value_proj, val_rot, true)?;
            }
        } else {
            self.rot_in2048(b.ple_in, p.key_proj.sign_in, b.xrot, PLE_DIM, m)?;
            let sx = self.act(b.xrot, b.xh_rot, b.xl_rot, b.sumx_rot, b.sx_rot, PLE_DIM, m, 2, 2)?;
            self.gemm_lin(&p.key_proj, b.xh_rot, b.xl_rot, b.sumx_rot, sx, key_rot, m)?;
            self.gemm_lin(&p.value_proj, b.xh_rot, b.xl_rot, b.sumx_rot, sx, val_rot, m)?;
        }
        let (ko, vo) = (p.key_proj.out_signs, p.value_proj.out_signs);
        let (nk, nq, nc, cw, hist) = (p.norm_key.ptr, p.norm_query.ptr, p.norm_conv.ptr, p.conv1d.ptr, ex.sp().ple_hist);
        let nsb = m.div_ceil(PLE_SUB);
        let meta_base = b.meta + (4 * (2 + self.m.div_ceil(QSA_QB) + 1)) as u64;
        for sb in 0..nsb {
            let r0 = sb * PLE_SUB;
            let rows = (m - r0).min(PLE_SUB);
            let (res, kr, vr, g2, meta) = (
                b.res + (r0 * WIDE * 4) as u64,
                key_rot + (r0 * WIDE * 4) as u64,
                val_rot + (r0 * D * 4) as u64,
                gs + (r0 * WIDE * 4) as u64,
                meta_base + (4 * sb) as u64,
            );
            for mode in [1i32, 2i32] {
                let mut a = kargs![res, kr, vr, ko, vo, nk, nq, nc, cw, hist, meta, g2, mode];
                unsafe { ex.lay.launch("qwen4_ple_fused_f32", [1, rows as u32, 1], 1024, 0, st, &mut a)? };
            }
        }
        self.tick("ple")
    }

    /// 청크 하나를 스트림에 쌓는다. 반환: 마지막 층 MoE 출력이 대기 중(블록 = `blk_moe`, inj = `inj_m`).
    fn enqueue_chunk(&self, pos0: usize, m: usize) -> Result<(), String> {
        let ex = self.ex;
        let b = &self.b;
        if ex.w.stage.load_embed {
            let (emb, res) = (b.emb_in, b.res);
            let mut p = kargs![emb, res];
            unsafe { ex.lay.launch("qwen4_embed_init_m_f32", [32, m as u32, 1], 256, 0, &ex.stream, &mut p)? };
        }
        let mut pend: Option<Pend> = None;
        for (l, ly) in ex.w.layers.iter().enumerate() {
            if ex.w.ple.as_ref().is_some_and(|p| p.layer == ly.index) {
                if let Some(p) = pend.take() {
                    if p.osign != 0 {
                        return Err("층 1 직전 대기 블록은 회전 기저가 아니어야 한다".into());
                    }
                    ex.combine_rows(b.res, p.blk, p.inj, m)?;
                }
                self.ple(m)?;
            }
            let rot_sign = match &ly.mixer {
                Qwen4Mixer::Gdn(g) => g.in_proj_qkv.sign_in,
                Qwen4Mixer::Full(a) => a.q_proj.sign_in,
            };
            let tap = if self.taps_on.get() {
                match TAP_LAYERS.iter().position(|&t| t + 1 == ly.index) {
                    Some(k) => b.taps + (k * D * 4) as u64,
                    None => 0,
                }
            } else {
                0
            };
            let pq_attn = self.hc_mix(&ly.attn_hc, pend.take(), b.inj_a, rot_sign, tap, m, self.i8 && self.i8_mask & 2 != 0, false)?;
            if self.stop.get() == Some((l, 1)) {
                return Ok(());
            }
            let osign = match &ly.mixer {
                Qwen4Mixer::Gdn(g) => self.gdn(l, g, m, pq_attn)?,
                Qwen4Mixer::Full(a) => self.full_attn(l, a, pos0, m, pq_attn)?,
            };
            if self.stop.get() == Some((l, 2)) {
                return Ok(());
            }
            pend = Some(Pend { blk: b.mixer_rot, inj: b.inj_a, osign });
            let gu_sign = ly.mlp.gate_up.sign_in[0];
            let pq_moe = self.hc_mix(&ly.mlp_hc, pend.take(), b.inj_m, gu_sign, 0, m, self.i8 && self.i8_mask & 1 != 0, true)?;
            if self.stop.get() == Some((l, 3)) {
                return Ok(());
            }
            self.moe(ly, m, pq_moe)?;
            if self.stop.get() == Some((l, 4)) {
                return Ok(());
            }
            pend = Some(Pend { blk: b.blk_moe, inj: b.inj_m, osign: 0 });
        }
        Ok(())
    }

    // ───────────────────────────── 호스트 입력 ─────────────────────────────

    /// 동기 업로드(디버그·단발 경로): 링 슬롯을 채우고 H2D까지 직접 수행한다.
    fn upload(&self, tokens: &[u32], pos0: usize, m: usize, images: Option<&std::collections::HashMap<usize, Vec<f32>>>) -> Result<(), String> {
        let ring = self.pin_ring.get();
        self.pin_ring.set((ring + 1) % 3);
        if self.pin_used[ring].get() {
            self.pin_ev[ring].synchronize().map_err(s)?;
        }
        let t0 = Instant::now();
        {
            let mut ps = self.pinned.borrow_mut();
            let buf = ps[ring].as_mut_slice();
            if self.ex.w.stage.load_embed {
                fill_inputs_inner(buf, self.m, self.host_threads, &self.ex.w.host, self.ex.ple_hash()?,
                    self.ex.ple_rows_per_shard, tokens, images, pos0, m)?;
            } else {
                fill_positions(buf, pos0, m);
            }
        }
        self.host_s.set(self.host_s.get() + t0.elapsed().as_secs_f64());
        self.h2d_ring(ring, m)
    }

    /// 링 슬롯 `ring`의 채워진 입력(실제 `m`행)을 입력 버퍼로 비동기 복사하고 이벤트를 남긴다.
    /// `m < cap_m`이면 emb·ple 각 `m`행 + meta만 3분할 복사한다([`chunk_h2d_segments`], 커널 오프셋 불변).
    fn h2d_ring(&self, ring: usize, m: usize) -> Result<(), String> {
        let ps = self.pinned.borrow();
        let host = ps[ring].as_slice();
        if self.ex.w.stage.load_embed {
            for (off, len) in chunk_h2d_segments(self.m, m, D, host.len()) {
                self.ex.drv.memcpy_h2d_async_at(self.b.inbuf + off as u64, &host[off..off + len], &self.ex.stream).map_err(s)?;
            }
        } else {
            self.ex.drv.memcpy_h2d_async_at(self.b.meta, host, &self.ex.stream).map_err(s)?;
        }
        self.pin_ev[ring].record(&self.ex.stream).map_err(s)?;
        self.pin_used[ring].set(true);
        Ok(())
    }

    /// 마지막 청크 입력(emb·ple 각 `m`행)은 enqueue된 커널이 다 읽었고 다음 청크 H2D가 덮어쓰므로 dead scratch다.
    /// 같은 스트림 순서로 L2 discard(각 구간 ≥ 8 MiB일 때만, 그 외 no-op).
    fn discard_inputs(&self, m: usize) -> Result<(), String> {
        let Some(l2) = &self.l2 else { return Ok(()) };
        let rows = m * D * 4;
        l2.discard(&self.ex.stream, self.b.emb_in, rows)?;
        l2.discard(&self.ex.stream, self.b.ple_in, rows)
    }

    // ───────────────────────────── 디버그 ─────────────────────────────

    /// 디버그: 청크 하나를 `(layer, stage)` 직후까지만 실행한다(호출 전 `ex.reset()` 필요). 중간 버퍼는 `read_buf`로 읽는다.
    pub fn debug_stop(&self, tokens: &[u32], pos0: usize, m: usize, layer: usize, stage: u32) -> Result<(), String> {
        self.upload(tokens, pos0, m, None)?;
        self.stop.set(Some((layer, stage)));
        let r = self.enqueue_chunk(pos0, m);
        self.stop.set(None);
        r?;
        self.ex.stream.synchronize().map_err(s)
    }

    /// 디버그: GDN WY 경로 on/off(검증용).
    pub fn set_wy(&self, on: bool, from_layer: usize) {
        self.wy.set(on);
        self.wy_from.set(from_layer);
    }

    /// 디버그: 층 `l`(GDN)의 상태 S [32][16384].
    pub fn read_gdn_state(&self, l: usize) -> Result<Vec<f32>, String> {
        let gi = self.ex.gdn_index[l].ok_or("GDN 층 아님")?;
        self.ex.read_f32(self.ex.sp().gdn_s + (gi * 32 * 16384 * 4) as u64, 32 * 16384)
    }

    /// 디버그: 중간 버퍼 `[rows][행 길이]`(이름은 `Qwen4Exec::read_buf8`와 같다).
    pub fn read_buf(&self, name: &str, rows: usize) -> Result<Vec<f32>, String> {
        let b = &self.b;
        let (addr, n) = match name {
            "res" => (b.res, WIDE),
            "xn" => (b.xn, WIDE),
            "blk_in" => (b.blk_in, D),
            "xrot" => (b.xrot, D),
            "inj_a" => (b.inj_a, 4),
            "inj_m" => (b.inj_m, 4),
            "qkv" => (b.qkv, WIDE),
            "zbuf" => (b.zbuf, 4096),
            "gated" => (b.gated, 4096),
            "mixer_rot" => (b.mixer_rot, D),
            "blk_moe" => (b.blk_moe, D),
            "y_sh" => (b.y_sh, D),
            "lo" => (b.lo, 256),
            "lo2" => (b.lo2, 256),
            "gate_rot" => (b.gate_rot, WIDE),
            "xr" => (b.xr, WIDE),
            "top_w" => (b.top_w, 8),
            "y_gu" => (b.y_gu, 8192),
            "xdn" => (b.xdn, 4096),
            "y_dn" => (b.y_dn, 16384),
            "attn_out" => (b.attn_out, 4096),
            "qbuf" => (b.qbuf, 4096),
            _ => return Err(format!("알 수 없는 버퍼 {name}")),
        };
        self.ex.read_f32(addr, n * rows)
    }

    // ───────────────────────────── 공개 API ─────────────────────────────

    /// 청크 프리필. `reset()` 후 `tokens` 전체를 처리하고 마지막 토큰의 출력을 돌려준다(이후 `spec_continue`/`step_graph` 가능).
    pub fn prefill(&self, tokens: &[u32], dr: Option<&Qwen4Drafter<'_, '_>>, want_logits: bool) -> Result<PrefillOut, String> {
        self.prefill_from(tokens, 0, dr, want_logits, true)
    }

    fn upload_mrope(&self, positions: &[[i32; 3]]) -> Result<(), String> {
        let bytes = unsafe {
            std::slice::from_raw_parts(positions.as_ptr().cast::<u8>(), std::mem::size_of_val(positions))
        };
        self.ex.drv.memcpy_h2d_async_at(self.b.mrope, bytes, &self.ex.stream).map_err(s)
    }

    /// PP에서는 짧은 프롬프트도 같은 청크 경로를 쓴다. 각 GPU에 위치를 올리고 HC만 전달한다.
    pub fn prefill_pp(
        &self, dst: &Self, bridge: &mut crate::pp::PpBridge<'d>, ctx0: crate::driver::CUcontext,
        tokens: &[u32], want_logits: bool,
        mm: Option<(&std::collections::HashMap<usize, Vec<f32>>, &[[i32; 3]], i32)>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<PrefillOut, String> {
        let len = tokens.len();
        if len == 0 || len > self.ex.cfg.max_ctx.min(dst.ex.cfg.max_ctx) || self.m != dst.m
            || mm.is_some_and(|(_, pos, _)| pos.len() != len) {
            return Err(format!("Qwen4 PP 프리필 범위 오류: {len}"));
        }
        let t0 = Instant::now();
        self.ex.check_pp_pair(dst.ex)?;
        let mut last = 0;
        for pos in (0..len).step_by(self.m) {
            if cancel.is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed)) {
                // 두 GPU 스트림을 모두 비운 뒤 중단한다(다음 요청은 pos 0에서 두 스테이지 모두 reset).
                self.ex.drv.ctx_set_current(ctx0).map_err(s)?;
                let _ = self.ex.synchronize();
                let _ = dst.ex.synchronize();
                return Err(crate::CANCELLED_ERR.into());
            }
            let m = self.m.min(len - pos);
            last = m;
            self.ex.drv.ctx_set_current(ctx0).map_err(s)?;
            if pos == 0 {
                self.ex.reset()?;
            }
            self.upload(tokens, pos, m, mm.map(|x| x.0))?;
            self.enqueue_pp_chunk(pos, m, mm.map(|x| x.1))?;
            let b = &self.b;
            self.ex.combine_rows(b.res, b.blk_moe, b.inj_m, m)?;
            if let Some((_, _, delta)) = mm.filter(|_| pos + m == len) {
                self.ex.set_mrope_delta(delta)?;
            }
            self.ex.pp_transfer(dst.ex, bridge, b.res, dst.b.res, m)?;
            if pos == 0 {
                dst.ex.reset()?;
            }
            dst.upload(tokens, pos, m, None)?;
            dst.enqueue_pp_chunk(pos, m, mm.map(|x| x.1))?;
            if pos + m < len {
                // Peer 복사는 송신 스트림을 쓰므로 다음 전송 전 수신 버퍼 사용 완료를 보장한다.
                dst.ex.synchronize()?;
            }
        }
        dst.final_row(last, want_logits, t0, len.div_ceil(self.m), mm.map(|x| x.2))
    }

    fn enqueue_pp_chunk(&self, pos: usize, m: usize, positions: Option<&[[i32; 3]]>) -> Result<(), String> {
        if let Some(rows) = positions {
            self.upload_mrope(&rows[pos..pos + m])?;
        }
        self.mrope_on.set(positions.is_some());
        let result = self.enqueue_chunk(pos, m);
        self.mrope_on.set(false);
        result
    }

    /// 멀티모달(비전) 청크 프리필: `img_embeds`에 등록된 위치의 토큰 임베딩을 ViT 출력(`2048` f32)으로 교체하고
    /// 3D 인터리브 M-RoPE(`mrope_pos`)로 프리필한 뒤, 디코드용 `rope_delta`를 설정한다.
    pub fn prefill_mm(
        &self,
        tokens: &[u32],
        img_embeds: &std::collections::HashMap<usize, Vec<f32>>,
        mrope_pos: &[[i32; 3]],
        mrope_delta: i32,
        dr: Option<&Qwen4Drafter<'_, '_>>,
        want_logits: bool,
    ) -> Result<PrefillOut, String> {
        self.prefill_mm_cancellable(tokens, img_embeds, mrope_pos, mrope_delta, dr, want_logits, None)
    }

    /// 취소 플래그(`cancel`)를 청크 경계마다 검사하며 멀티모달 청크 프리필을 수행한다.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_mm_cancellable(
        &self,
        tokens: &[u32],
        img_embeds: &std::collections::HashMap<usize, Vec<f32>>,
        mrope_pos: &[[i32; 3]],
        mrope_delta: i32,
        dr: Option<&Qwen4Drafter<'_, '_>>,
        want_logits: bool,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<PrefillOut, String> {
        let p = tokens.len();
        let ex = self.ex;
        if p == 0 || p > ex.cfg.max_ctx || mrope_pos.len() != p {
            return Err(format!("멀티모달 프리필 범위 오류: len={p}, mrope={}, max_ctx={}", mrope_pos.len(), ex.cfg.max_ctx));
        }
        if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
            return Err(crate::CANCELLED_ERR.into());
        }
        ex.reset()?;
        self.prof_acc.borrow_mut().clear();
        self.host_s.set(0.0);
        let t0 = Instant::now();
        self.prof_last.set(t0);
        let drafter_from = p.saturating_sub(2048 + 8);
        let nch = p.div_ceil(self.m);
        let mut m_last = 0usize;
        self.mrope_on.set(true);
        let run_res = (|| -> Result<(), String> {
            for c in 0..nch {
                if cancel.is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed)) {
                    let _ = ex.synchronize();
                    return Err(crate::CANCELLED_ERR.into());
                }
                let pos0 = c * self.m;
                let m = (p - pos0).min(self.m);
                m_last = m;
                let ring = c % 3;
                if c >= 3 {
                    self.pin_ev[ring].synchronize().map_err(s)?;
                }
                {
                    let mut ps = self.pinned.borrow_mut();
                    fill_inputs_mm(
                        ps[ring].as_mut_slice(),
                        self.m,
                        self.host_threads,
                        &ex.w.host,
                        ex.ple_hash()?,
                        ex.ple_rows_per_shard,
                        tokens,
                        img_embeds,
                        pos0,
                        m,
                    )?;
                }
                self.h2d_ring(ring, m)?;
                self.upload_mrope(&mrope_pos[pos0..pos0 + m])?;
                let need_taps = dr.is_some() && pos0 + m > drafter_from;
                self.taps_on.set(need_taps && self.b.taps != 0);
                self.enqueue_chunk(pos0, m)?;
                if let (Some(dr), true) = (dr, self.taps_on.get()) {
                    let mut r = 0usize;
                    while r < m {
                        let rows = (m - r).min(8);
                        if pos0 + r + rows > drafter_from {
                            let src = self.b.taps + (r * TAP_ROW * 4) as u64;
                            ex.drv.memcpy_dtod_async_at(ex.taps_ptr(), src, rows * TAP_ROW * 4, &ex.stream).map_err(s)?;
                            dr.stage_taps_from_exec()?;
                            dr.ctx_prefill(pos0 + r, rows, true)?;
                        }
                        r += rows;
                    }
                }
            }
            Ok(())
        })();
        self.mrope_on.set(false);
        run_res?;
        self.final_row(m_last, want_logits, t0, nch, Some(mrope_delta))
    }

    /// C4 스케줄러용 bounded 프리필 1스텝(Basalt #4753): 슬롯 `slot`을 활성화하고 `tokens[start_pos..end]`만 처리한다
    /// (`end = min(len, start_pos + max_chunk_tokens)`). 활성 디코드가 있으면 호출자가 128~256, 유휴면 큰 값을 준다.
    /// `start_pos == 0`이면 그 슬롯을 리셋한다. 위치는 선형 전진이라 쪼개 호출해도 상태가 이어진다(Prefix 재개와 같은 경로).
    /// head(lm_head·argmax)는 `run_head && end == len`일 때만 실행한다(`want_logits`면 마지막 로짓도 돌려준다).
    /// `dr`을 주면 프롬프트 **전체 길이** 기준 마지막 2,056토큰의 탭으로 드래프터 컨텍스트를 채운다(단독 경로와 같은 창).
    pub fn prefill_step(
        &self,
        slot: usize,
        tokens: &[u32],
        start_pos: usize,
        max_chunk_tokens: usize,
        run_head: bool,
        dr: Option<&Qwen4Drafter<'_, '_>>,
        want_logits: bool,
    ) -> Result<PrefillStep, String> {
        let (next_pos, last) = prefill_step_bounds(tokens.len(), start_pos, max_chunk_tokens)?;
        self.ex.select_slot(slot)?;
        let head = run_head && last;
        let out = self.prefill_span(tokens, start_pos, next_pos, dr, want_logits && head, head, None)?;
        Ok(PrefillStep { next_pos, done: last, out })
    }

    /// `start_pos == 0`이면 `reset()`, `> 0`이면 기존 상태(Prefix 복원 직후)에서 `start_pos..`만 청크 프리필한다.
    /// `run_head == false`면 마지막 토큰 head(lm_head)를 생략하고 상태만 `tokens.len()`까지 전진시킨다(체크포인트 저장용).
    pub fn prefill_from(
        &self,
        tokens: &[u32],
        start_pos: usize,
        dr: Option<&Qwen4Drafter<'_, '_>>,
        want_logits: bool,
        run_head: bool,
    ) -> Result<PrefillOut, String> {
        self.prefill_from_cancellable(tokens, start_pos, dr, want_logits, run_head, None)
    }

    /// 취소 플래그(`cancel`)를 생산 스레드와 GPU 소비 루프 양쪽에서 청크 경계마다 검사하며 [`Self::prefill_from`]을 수행한다.
    pub fn prefill_from_cancellable(
        &self,
        tokens: &[u32],
        start_pos: usize,
        dr: Option<&Qwen4Drafter<'_, '_>>,
        want_logits: bool,
        run_head: bool,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<PrefillOut, String> {
        self.prefill_span(tokens, start_pos, tokens.len(), dr, want_logits, run_head, cancel)
    }

    /// `tokens[start_pos..end]`만 청크 프리필한다(드래프터 탭 창은 `tokens.len()` 기준). `end == len`이면 [`Self::prefill_from`]과 같다.
    #[allow(clippy::too_many_arguments)]
    fn prefill_span(
        &self,
        tokens: &[u32],
        start_pos: usize,
        end: usize,
        dr: Option<&Qwen4Drafter<'_, '_>>,
        want_logits: bool,
        run_head: bool,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<PrefillOut, String> {
        let p = end;
        let ex = self.ex;
        if p == 0 || start_pos >= p || p > tokens.len() || tokens.len() > ex.cfg.max_ctx {
            return Err(format!(
                "프롬프트 범위 오류: start_pos {start_pos}, end {p}, len {}, max_ctx {}",
                tokens.len(),
                ex.cfg.max_ctx
            ));
        }
        if cancel.is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed)) {
            return Err(crate::CANCELLED_ERR.into());
        }
        if start_pos == 0 {
            ex.reset()?;
        }
        self.prof_acc.borrow_mut().clear();
        self.host_s.set(0.0);
        let t0 = Instant::now();
        self.prof_last.set(t0);
        let drafter_from = tokens.len().saturating_sub(2048 + 8);
        let rem = p - start_pos;
        let nch = rem.div_ceil(self.m);
        let bufs: Vec<SendBuf> = {
            let mut ps = self.pinned.borrow_mut();
            ps.iter_mut()
                .map(|b| {
                    let sl = b.as_mut_slice();
                    SendBuf(sl.as_mut_ptr(), sl.len())
                })
                .collect()
        };
        let (host, ph, shards, cap_m, threads) = (&ex.w.host, ex.ple_hash()?, ex.ple_rows_per_shard, self.m, self.host_threads);
        let (tx_ready, rx_ready) = std::sync::mpsc::channel::<Result<(), String>>();
        let (tx_free, rx_free) = std::sync::mpsc::channel::<()>();
        let (m_last, host_secs) = std::thread::scope(|sc| -> Result<(usize, f64), String> {
            let bufs = &bufs;
            let producer = sc.spawn(move || -> f64 {
                let mut total = 0.0f64;
                for c in 0..nch {
                    if cancel.is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed)) {
                        break;
                    }
                    if c >= 3 && rx_free.recv().is_err() {
                        break;
                    }
                    if cancel.is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed)) {
                        break;
                    }
                    let pos0 = start_pos + c * cap_m;
                    let m = (p - pos0).min(cap_m);
                    let t = Instant::now();
                    // SAFETY: 슬롯 c%3은 허가 규약상 지금 이 스레드만 접근한다.
                    let r = fill_inputs(unsafe { bufs[c % 3].slice() }, cap_m, threads, host, ph, shards, tokens, pos0, m);
                    total += t.elapsed().as_secs_f64();
                    let failed = r.is_err();
                    if tx_ready.send(r).is_err() || failed {
                        break;
                    }
                }
                total
            });
            let run = (|| -> Result<usize, String> {
                let mut m_last = 0usize;
                for c in 0..nch {
                    if cancel.is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed)) {
                        let _ = ex.synchronize();
                        return Err(crate::CANCELLED_ERR.into());
                    }
                    let pos0 = start_pos + c * self.m;
                    let m = (p - pos0).min(self.m);
                    m_last = m;
                    match rx_ready.recv() {
                        Ok(r) => r?,
                        Err(_) => {
                            if cancel.is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed)) {
                                let _ = ex.synchronize();
                                return Err(crate::CANCELLED_ERR.into());
                            }
                            return Err("호스트 입력 생산 스레드 종료".to_string());
                        }
                    }
                    if cancel.is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed)) {
                        let _ = ex.synchronize();
                        return Err(crate::CANCELLED_ERR.into());
                    }
                    let ring = c % 3;
                    self.h2d_ring(ring, m)?;
                    if c >= 1 {
                        self.pin_ev[(c - 1) % 3].synchronize().map_err(s)?;
                        let _ = tx_free.send(());
                    }
                    self.tick("host_upload")?;
                    let need_taps = dr.is_some() && pos0 + m > drafter_from;
                    self.taps_on.set(need_taps && self.b.taps != 0);
                    self.enqueue_chunk(pos0, m)?;
                    if let (Some(dr), true) = (dr, self.taps_on.get()) {
                        let mut r = 0usize;
                        while r < m {
                            let rows = (m - r).min(8);
                            if pos0 + r + rows > drafter_from {
                                let src = self.b.taps + (r * TAP_ROW * 4) as u64;
                                ex.drv.memcpy_dtod_async_at(ex.taps_ptr(), src, rows * TAP_ROW * 4, &ex.stream).map_err(s)?;
                                dr.stage_taps_from_exec()?;
                                dr.ctx_prefill(pos0 + r, rows, true)?;
                            }
                            r += rows;
                        }
                    }
                }
                Ok(m_last)
            })();
            drop(tx_free);
            drop(rx_ready);
            let total = producer.join().map_err(|_| "호스트 입력 생산 스레드 패닉".to_string())?;
            run.map(|ml| (ml, total))
        })?;
        self.host_s.set(host_secs);
        self.discard_inputs(m_last)?;
        if !run_head {
            ex.synchronize()?;
            return Ok(PrefillOut { next: 0, last_logits: Vec::new(), seconds: t0.elapsed().as_secs_f64(), windows: nch });
        }
        self.final_row(m_last, want_logits, t0, nch, None)
    }

    fn final_row(&self, m_last: usize, want_logits: bool, t0: Instant, nch: usize, delta: Option<i32>) -> Result<PrefillOut, String> {
        let ex = self.ex;
        let b = &self.b;
        let last = m_last - 1;
        ex.head_last_row(
            b.res + (last * WIDE * 4) as u64,
            b.blk_moe + (last * D * 4) as u64,
            b.inj_m + (last * 16) as u64,
        )?;
        if let Some(delta) = delta {
            ex.set_mrope_delta(delta)?;
        }
        let next = *ex.read_verify_tokens(1)?.last().ok_or("빈 검증 토큰")?;
        let last_logits = if want_logits { ex.read_verify_logits(1)?[..VOCAB].to_vec() } else { Vec::new() };
        Ok(PrefillOut { next, last_logits, seconds: t0.elapsed().as_secs_f64(), windows: nch })
    }
}

/// [`ChunkPrefill::prefill_step`] 결과.
#[derive(Debug)]
pub struct PrefillStep {
    /// 다음 호출의 `start_pos`(= 이번에 처리한 끝 위치).
    pub next_pos: usize,
    /// 프롬프트 끝까지 처리했는가.
    pub done: bool,
    /// head를 돌린 마지막 스텝이면 `next`가 첫 생성 토큰(그 외 0).
    pub out: PrefillOut,
}

/// bounded 프리필 1스텝의 끝 위치와 마지막 여부(`max_chunk_tokens == 0`·범위 밖이면 오류).
pub fn prefill_step_bounds(len: usize, start_pos: usize, max_chunk_tokens: usize) -> Result<(usize, bool), String> {
    if max_chunk_tokens == 0 {
        return Err("max_chunk_tokens는 1 이상이어야 한다".into());
    }
    if start_pos >= len {
        return Err(format!("프리필 시작 위치 {start_pos} ≥ 프롬프트 길이 {len}"));
    }
    let end = len.min(start_pos.saturating_add(max_chunk_tokens));
    Ok((end, end == len))
}

/// 핀드 버퍼 포인터(호스트 입력 생산 스레드로 넘기는 용도). 소비(H2D)와 생산은 링 슬롯 수명 규약으로 겹치지 않는다.
struct SendBuf(*mut u8, usize);
// SAFETY: 슬롯은 한 시점에 생산 스레드 또는 H2D 소비 중 하나만 접근한다(prefill의 허가 채널 + 이벤트 동기화).
unsafe impl Send for SendBuf {}
unsafe impl Sync for SendBuf {}
impl SendBuf {
    /// SAFETY: 호출자가 슬롯 배타 접근을 보장해야 한다.
    #[allow(clippy::mut_from_ref)]
    unsafe fn slice(&self) -> &mut [u8] {
        std::slice::from_raw_parts_mut(self.0, self.1)
    }
}

/// 입력 버퍼 `[emb cap_m·d·4][ple cap_m·d·4][meta]`(전체 `total_bytes`) 중 실제 `m`행 분량 H2D 구간 `(오프셋, 길이)`.
/// 호스트·디바이스 레이아웃이 같아 오프셋을 공유한다. `m >= cap_m`이면 기존 단일 연속 복사 1회.
pub fn chunk_h2d_segments(cap_m: usize, m: usize, d: usize, total_bytes: usize) -> Vec<(usize, usize)> {
    let half = cap_m * d * 4;
    if m >= cap_m || 2 * half > total_bytes {
        return vec![(0, total_bytes)];
    }
    let rows = m * d * 4;
    vec![(0, rows), (half, rows), (2 * half, total_bytes - 2 * half)]
}

/// 호스트 입력 한 청크(토큰별 임베딩·PLE f32 + 메타 i32)를 핀드 버퍼 `buf`에 채운다. `cap_m`은 버퍼 용량 청크 크기.
#[allow(clippy::too_many_arguments)]
fn fill_inputs(
    buf: &mut [u8],
    cap_m: usize,
    threads: usize,
    host: &crate::qwen4_weights::Qwen4HostTables,
    ph: &crate::qwen4_forward_ref::PleHash,
    shards: usize,
    tokens: &[u32],
    pos0: usize,
    m: usize,
) -> Result<(), String> {
    fill_inputs_inner(buf, cap_m, threads, host, ph, shards, tokens, None, pos0, m)
}

#[allow(clippy::too_many_arguments)]
fn fill_inputs_mm(
    buf: &mut [u8],
    cap_m: usize,
    threads: usize,
    host: &crate::qwen4_weights::Qwen4HostTables,
    ph: &crate::qwen4_forward_ref::PleHash,
    shards: usize,
    tokens: &[u32],
    img_embeds: &std::collections::HashMap<usize, Vec<f32>>,
    pos0: usize,
    m: usize,
) -> Result<(), String> {
    fill_inputs_inner(buf, cap_m, threads, host, ph, shards, tokens, Some(img_embeds), pos0, m)
}

#[allow(clippy::too_many_arguments)]
fn fill_inputs_inner(
    buf: &mut [u8],
    cap_m: usize,
    threads: usize,
    host: &crate::qwen4_weights::Qwen4HostTables,
    ph: &crate::qwen4_forward_ref::PleHash,
    shards: usize,
    tokens: &[u32],
    img_embeds: Option<&std::collections::HashMap<usize, Vec<f32>>>,
    pos0: usize,
    m: usize,
) -> Result<(), String> {
    let row_bytes = D * 4;
    let half = cap_m * row_bytes;
    let (emb_ple, meta_bytes) = buf.split_at_mut(2 * half);
    let (emb_all, ple_all) = emb_ple.split_at_mut(half);
    let m_bytes = m * row_bytes;
    let (emb_m, ple_m) = (&mut emb_all[..m_bytes], &mut ple_all[..m_bytes]);
    let nt = threads.min(m).max(1);
    let per = m.div_ceil(nt);
    std::thread::scope(|sc| -> Result<(), String> {
        let mut handles = Vec::new();
        let mut base = 0usize;
        for (ep, pp) in emb_m.chunks_mut(per * row_bytes).zip(ple_m.chunks_mut(per * row_bytes)) {
            let cnt = ep.len() / row_bytes;
            let b0 = base;
            base += cnt;
            handles.push(sc.spawn(move || -> Result<(), String> {
                let mut emb = [0f32; D];
                let mut ple = [0f32; D];
                for j in 0..cnt {
                    let i = b0 + j;
                    let gpos = pos0 + i;
                    crate::qwen4_gpu_exec::token_inputs_into(host, ph, shards, tokens, gpos, &mut emb, &mut ple)?;
                    if let Some(map) = img_embeds {
                        if let Some(v) = map.get(&gpos) {
                            emb.copy_from_slice(&v[..D]);
                        }
                    }
                    let eo = j * row_bytes;
                    crate::qwen4_gpu_exec::copy_f32_le(&emb, &mut ep[eo..eo + row_bytes]);
                    crate::qwen4_gpu_exec::copy_f32_le(&ple, &mut pp[eo..eo + row_bytes]);
                }
                Ok(())
            }));
        }
        let mut err: Option<String> = None;
        for h in handles {
            match h.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) if err.is_none() => err = Some(e),
                Err(_) if err.is_none() => err = Some("호스트 입력 스레드 패닉".into()),
                _ => {}
            }
        }
        match err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    })?;
    fill_positions(meta_bytes, pos0, m);
    let ple_base = 2 + cap_m.div_ceil(QSA_QB) + 1;
    for sb in 0..m.div_ceil(PLE_SUB) {
        let off = (ple_base + sb) * 4;
        meta_bytes[off..off + 4].copy_from_slice(&((pos0 + sb * PLE_SUB) as i32).to_le_bytes());
    }
    Ok(())
}

/// 두 번째 구간은 임베딩과 PLE 없이 이 위치 메타만 업로드한다.
fn fill_positions(meta_bytes: &mut [u8], pos0: usize, m: usize) {
    let mut put = |i: usize, v: usize| meta_bytes[4 * i..4 * i + 4].copy_from_slice(&(v as i32).to_le_bytes());
    put(0, pos0);
    for sb in 0..m.div_ceil(QSA_QB) {
        put(1 + sb, pos0 + sb * QSA_QB);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pp_stage1_positions_cover_short_tail_and_each_qsa_subblock() {
        for (pos0, m) in [(0, 1usize), (4096, 4096), (8192, QSA_QB + 1)] {
            let mut buf = vec![0; (2 + m.div_ceil(QSA_QB)) * 4];
            fill_positions(&mut buf, pos0, m);
            let get = |i: usize| i32::from_le_bytes(buf[i * 4..i * 4 + 4].try_into().unwrap()) as usize;
            assert_eq!(get(0), pos0);
            for sb in 0..m.div_ceil(QSA_QB) {
                assert_eq!(get(1 + sb), pos0 + sb * QSA_QB);
            }
        }
    }

    #[test]
    fn tier_frac_matches_kernel_centres() {
        // 커널: t2/t2p5/t3 = 32347/256 → floor 126, t3p5 = 21.0, t4 = 28.5, t5 = 114.5, t6 = 112.5
        assert!((tier_frac("t2") - 0.35546875).abs() < 1e-7);
        assert_eq!(tier_frac("t3p5"), 0.0);
        for c in ["t4", "t5", "t6"] {
            assert_eq!(tier_frac(c), 0.5);
        }
    }

    #[test]
    fn prefill_step_bounds_split_prompt_into_bounded_chunks() {
        // 활성 디코드가 있을 때 256 토큰씩 쪼개면 위치가 겹침·누락 없이 끝까지 전진한다.
        let (len, cap) = (1000usize, 256usize);
        let (mut pos, mut steps) = (0usize, Vec::new());
        loop {
            let (end, last) = prefill_step_bounds(len, pos, cap).unwrap();
            assert!(end > pos && end - pos <= cap);
            steps.push((pos, end));
            pos = end;
            if last {
                break;
            }
        }
        assert_eq!(steps, vec![(0, 256), (256, 512), (512, 768), (768, 1000)]);
        // 유휴 시 큰 청크 한 번.
        assert_eq!(prefill_step_bounds(len, 0, usize::MAX).unwrap(), (1000, true));
        assert!(prefill_step_bounds(len, 1000, 256).is_err());
        assert!(prefill_step_bounds(len, 0, 0).is_err());
    }

    #[test]
    fn chunk_h2d_segments_copy_only_live_rows() {
        let meta_n = 2 + 4096usize.div_ceil(QSA_QB) + 2 + 4096usize.div_ceil(PLE_SUB) + 2;
        let total = 2 * 4096 * D * 4 + meta_n * 4;
        assert_eq!(total, 67_109_976, "nsys 실측 H2D 크기와 일치");
        // m = cap_m: 기존 단일 연속 복사(4096청크 무회귀).
        assert_eq!(chunk_h2d_segments(4096, 4096, D, total), vec![(0, total)]);
        // m = 256: emb 2 MiB + ple 2 MiB + meta ~1.1 KB.
        let seg = chunk_h2d_segments(4096, 256, D, total);
        let half = 4096 * D * 4;
        assert_eq!(seg, vec![(0, 2 << 20), (half, 2 << 20), (2 * half, meta_n * 4)]);
        let sum: usize = seg.iter().map(|(_, l)| l).sum();
        assert_eq!(sum, (4 << 20) + meta_n * 4);
        assert!(meta_n * 4 < 1200);
        for (off, len) in seg {
            assert!(off + len <= total, "버퍼 밖 복사 금지");
        }
    }

    #[test]
    fn work_list_capacity_bounds_tile_count() {
        // 전문가당 ceil(cnt/64) 항목의 합 ≤ ceil(슬롯/64) + 256.
        let m = 2048usize;
        let slots = 8 * m;
        let cap = slots.div_ceil(PF_TB) + NEXP;
        let worst: usize = (0..NEXP).map(|e| (slots / NEXP + usize::from(e < slots % NEXP)).div_ceil(PF_TB)).sum();
        assert!(worst <= cap);
        assert_eq!(PF_TB % 8, 0);
    }
}
