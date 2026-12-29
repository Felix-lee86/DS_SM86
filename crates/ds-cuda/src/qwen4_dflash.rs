//! Qwen4 DFlash2 5층 드래프터 GPU 실행기 + 투기적 디코드 루프(Phase 2A-2).
//!
//! * `drafter.fitq`(plain8 47 + exact BF16 34, 회전 0)를 슬랩 1개로 적재한다. 타깃 `embed_tokens`/`lm_head`는 공유(중복 적재 0).
//! * 타깃 탭 버퍼([`Qwen4Exec::taps_ptr`], `[M][5·2048]` f32)를 디바이스 D2D로만 소비한다(호스트 왕복 0).
//! * 라운드: `ctx` 그래프(수락된 탭 → fc·RMSNorm → 층별 K/V 링 기록) + `draft` 그래프(블록 8행 5층 → 헤드 → 후보 선택 경로).
//!   두 그래프 모두 위치·수락 수는 디바이스 메타(`inb + 8192`)에서 읽으므로 라운드마다 재캡처가 없다.
//! * 수식·마스크(인과 + 2048 윈도)는 [`crate::qwen4_dflash_ref`]의 CPU 참조와 1:1이다.

use std::cell::{Cell, RefCell};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

use crate::driver::{CudaDriver, CudaEvent, CudaGraphExec, DeviceBuf, PinnedBuf, StreamCaptureMode, CU_STREAM_NON_BLOCKING};
use crate::qwen4_dflash_ref::{accept_len, DF_BLOCK, DF_FF, DF_H, DF_LAYERS, DF_MASK_ID, DF_RANK, DF_TAPS, DF_TOPK};
use crate::qwen4_fitq_gpu::rows_wpr;
use crate::qwen4_fitq_ref::FitqFileRef;
use crate::qwen4_gpu_exec::{dev_alloc, kargs, zero_fill, KMod, Qwen4Exec, VOCAB};
use crate::qwen4_weights::{GpuExact, GpuLinear, LinearKind};

pub const QWEN4_DFLASH_STEM: &str = "qwen4_dflash2_sm86";
/// 링 셀 수(위치 & 4095).
pub const DF_CAP: usize = 4096;
const NSPLIT: usize = 64;
const PSTR: usize = 132;
const NB1: usize = 31;
/// 호스트→디바이스 입력 버퍼: 앵커 임베딩 `[2048]` f32 + 메타 `{s, ctx_pos0, k_acc, anchor}` i32 4개.
const INB_META: u64 = (DF_H * 4) as u64;
const INB_BYTES: usize = DF_H * 4 + 16;

/// `qwen4_dflash2_gemv_tc_kw*` 커널 인자(C `Q4DMat`/`Q4DMats`와 바이트 레이아웃 동일).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Q4DMat {
    u8: u64,
    s: u64,
    y: u64,
    n: i32,
    blk0: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Q4DMats {
    m: [Q4DMat; 3],
    x: u64,
    nmat: i32,
    k: i32,
    mrows: i32,
    pad: i32,
}

struct DfLayer {
    input_ln: GpuExact,
    post_ln: GpuExact,
    attn_base: GpuExact,
    mlp_base: GpuExact,
    attn_kproj: GpuLinear,
    mlp_kproj: GpuLinear,
    q: GpuLinear,
    k: GpuLinear,
    v: GpuLinear,
    o: GpuLinear,
    q_norm: GpuExact,
    k_norm: GpuExact,
    gate: GpuLinear,
    up: GpuLinear,
    down: GpuLinear,
}

struct DfBufs {
    inb: u64,
    mask_emb: u64,
    h: u64,
    xn: u64,
    x2: u64,
    dyn_: u64,
    qb: u64,
    kb: u64,
    vb: u64,
    qo: u64,
    ao: u64,
    tmp: u64,
    gb: u64,
    ub: u64,
    act: u64,
    part: u64,
    hn: u64,
    hrot: u64,
    hp: u64,
    logits: u64,
    pval: u64,
    pidx: u64,
    cval: u64,
    cidx: u64,
    drafts: u64,
    tree_out: u64,
    cond_u: u64,
    cond_out: u64,
    cstage: u64,
    cfc: u64,
    chn: u64,
    ckb: u64,
    cvb: u64,
    ring_k: u64,
    ring_v: u64,
    dbg: u64,
    kg_vh: u64,
}

/// 호스트가 읽는 드래프트 한 번의 결과.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Drafts(pub [u32; 7]);

// 입력은 [슬롯별 앵커 임베딩][슬롯별 링 K/V 주소, 위치, 토큰] 순서다.
const SLOT_BYTES: usize = 24;

pub struct DraftSlot {
    pub slot: usize,
    pub anchor: u32,
    pub pos: usize,
    pub cfg: ds_core::SamplerConfig,
}

struct BatchDraft<'d> {
    km: KMod<'d>,
    topk: RefCell<crate::topk_gpu::TopK<'d>>,
    input: DeviceBuf<'d>,
    pin: RefCell<PinnedBuf<'d>>,
    graphs: [RefCell<Option<CudaGraphExec<'d>>>; 3],
    alpha: Cell<f32>,
}

pub struct Qwen4Drafter<'a, 'd: 'a> {
    ex: &'a Qwen4Exec<'d>,
    drv: &'d CudaDriver,
    _slab: DeviceBuf<'d>,
    keep: Vec<DeviceBuf<'d>>,
    km: KMod<'d>,
    fc: GpuLinear,
    hidden_norm: GpuExact,
    norm: GpuExact,
    hproj: GpuLinear,
    pred: u64,
    succ: u64,
    layers: Vec<DfLayer>,
    b: DfBufs,
    pin: RefCell<PinnedBuf<'d>>,
    pin_ev: CudaEvent<'d>,
    pin_used: Cell<bool>,
    pin_out: RefCell<PinnedBuf<'d>>,
    pin_tree_out: RefCell<PinnedBuf<'d>>,
    pin_cond_in: RefCell<PinnedBuf<'d>>,
    pin_cond_out: RefCell<PinnedBuf<'d>>,
    ctx_graph: RefCell<Option<CudaGraphExec<'d>>>,
    draft_graph: RefCell<Option<CudaGraphExec<'d>>>,
    /// `draft_graph` 캡처 시점의 `KO-Gate alpha`(변경 시 자동 재캡처).
    draft_alpha: Cell<f32>,
    dump_layers: Cell<bool>,
    /// 진단용: 블록 내부 어텐션을 양방향으로(공식은 인과 = false).
    block_mode: Cell<bool>,
    /// 텐서코어 GEMV 사용(기본). `Q4D_TC=0`이면 범용 plain8 r4_m8 커널로(A/B 비교용).
    use_tc: Cell<bool>,
    /// 슬랩(가중치) 바이트.
    pub weight_bytes: u64,
    /// 슬롯별 컨텍스트 K/V 링 `(ring_k, ring_v)`(인덱스 = 슬롯, `[0]` = 기본 링). 길이 1이면 슬롯 공유(단일 슬롯·기존 동작).
    rings: Vec<(u64, u64)>,
    /// 현재 바인딩된 링 슬롯(= 실행기 활성 슬롯을 [`Self::follow`]로 따라간다).
    cur: Cell<usize>,
    /// 비활성 슬롯이 보관하는 `(ctx 그래프, draft 그래프, draft α)`(링 주소를 굽기 때문에 슬롯별).
    parked: RefCell<Vec<SlotGraphs<'d>>>,
    batch: Option<BatchDraft<'d>>,
}

type SlotGraphs<'d> = (Option<CudaGraphExec<'d>>, Option<CudaGraphExec<'d>>, f32);

fn s(e: impl ToString) -> String {
    e.to_string()
}

fn rec_part(rec: &serde_json::Value, part: &str) -> Result<(u64, u64), String> {
    let a = rec.get("parts").and_then(|v| v.get(part)).and_then(|v| v.as_array()).ok_or_else(|| format!("{part} 파트 없음"))?;
    Ok((a[0].as_u64().ok_or("off")?, a[1].as_u64().ok_or("len")?))
}

// 독립 드래프터 자신의 해시(source)가 아니라 변환 당시 본체의 해시(target)와 비교한다.
fn validate_fitq2_pair(target_hash: &str, drafter: &serde_json::Value) -> Result<(), String> {
    let target = &drafter["target"];
    let cfg = &drafter["source"]["config"];
    let df = &cfg["dflash_config"];
    if target_hash.len() != 64
        || !target_hash.bytes().all(|b| b.is_ascii_hexdigit())
        || target["model_type"] != "qwen4_moe"
        || target["config_sha256"] != target_hash
    {
        return Err("FITQ2 본체와 DFlash2 target.config_sha256 또는 모델 종류 불일치".into());
    }
    if cfg["hidden_size"] != DF_H
        || cfg["draft_vocab_size"] != VOCAB
        || df["block_size"] != DF_BLOCK
        || df["mask_token_id"] != DF_MASK_ID
        || df["target_layer_ids"] != serde_json::json!(crate::qwen4_verify::TAP_LAYERS)
    {
        return Err("FITQ2 본체와 DFlash2 은닉 폭·어휘·창·탭 계약 불일치".into());
    }
    Ok(())
}

impl<'a, 'd: 'a> Qwen4Drafter<'a, 'd> {
    /// `drafter_dir/drafter.fitq`를 VRAM에 적재하고 그래프·버퍼를 준비한다. 타깃 임베딩·`lm_head`·스트림은 `ex`의 것을 쓴다.
    pub fn load(ex: &'a Qwen4Exec<'d>, drafter_dir: impl AsRef<std::path::Path>) -> Result<Self, String> {
        let drv: &'d CudaDriver = ex.drv;
        let path = drafter_dir.as_ref().join("drafter.fitq");
        let fq = FitqFileRef::open(&path)?;
        if let Some(pack) = &ex.w.fitq2_pack {
            let target_hash = pack.manifest().config_sha256().ok_or("FITQ2 본체 설정 해시 누락")?;
            validate_fitq2_pair(target_hash, &fq.header()["meta"]["drafter"])?;
        }
        let tensors = fq.header().get("tensors").and_then(|v| v.as_object()).ok_or("헤더에 tensors가 없다")?;
        let mut file = File::open(&path).map_err(|e| format!("{} 열기 실패: {e}", path.display()))?;
        let file_len = file.metadata().map_err(s)?.len();
        let mut pre = [0u8; 16];
        file.read_exact(&mut pre).map_err(s)?;
        let payload_base = 16 + u64::from_le_bytes(pre[8..16].try_into().unwrap());
        let payload = (file_len - payload_base) as usize;

        // 슬랩 1개(파일 페이로드 전체) 적재
        let slab = drv.mem_alloc(payload).map_err(|e| format!("드래프터 슬랩 {} MiB 할당 실패: {e}", payload >> 20))?;
        let base = slab.as_raw();
        {
            const CH: usize = 64 << 20;
            let st = drv.stream_create(CU_STREAM_NON_BLOCKING).map_err(s)?;
            let mut stage = drv.mem_host_alloc(CH).map_err(s)?;
            file.seek(SeekFrom::Start(payload_base)).map_err(s)?;
            let mut done = 0usize;
            while done < payload {
                let n = CH.min(payload - done);
                file.read_exact(&mut stage.as_mut_slice()[..n]).map_err(|e| format!("드래프터 읽기 실패: {e}"))?;
                drv.memcpy_h2d_async_at(base + done as u64, &stage.as_slice()[..n], &st).map_err(s)?;
                st.synchronize().map_err(s)?;
                done += n;
            }
        }
        let dev = |name: &str, part: &str| -> Result<u64, String> {
            let rec = tensors.get(name).ok_or_else(|| format!("텐서 {name:?}가 헤더에 없다"))?;
            let (off, _) = rec_part(rec, part).map_err(|e| format!("{name}: {e}"))?;
            Ok(base + off)
        };
        let lin = |name: &str, n: usize, k: usize| -> Result<GpuLinear, String> {
            let rec = tensors.get(name).ok_or_else(|| format!("텐서 {name:?}가 헤더에 없다"))?;
            let shape: Vec<usize> = rec["shape"].as_array().ok_or("shape")?.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect();
            if rec["kind"].as_str() != Some("plain8") || shape != [n, k] || rec["rot_in"].as_u64() != Some(1) || rec["rot_out"].as_u64() != Some(1) {
                return Err(format!("{name}: plain8 [{n},{k}] rot 1 계약 위반(kind {:?}, shape {shape:?})", rec["kind"]));
            }
            Ok(GpuLinear {
                fitq2_code: None,
                kind: LinearKind::Plain8,
                n,
                k,
                data: dev(name, "u8")?,
                s_row: dev(name, "s_row")?,
                out_signs: 0,
                sign_in: 0,
                unit: 1.0,
                rot_in: 1,
                rot_out: 1,
            })
        };
        let ex_t = |name: &str, shape: &[usize]| -> Result<GpuExact, String> {
            let rec = tensors.get(name).ok_or_else(|| format!("텐서 {name:?}가 헤더에 없다"))?;
            let sh: Vec<usize> = rec["shape"].as_array().ok_or("shape")?.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect();
            if rec["kind"].as_str() != Some("exact") || rec["dtype"].as_str() != Some("BF16") || sh != shape {
                return Err(format!("{name}: exact BF16 {shape:?} 계약 위반"));
            }
            Ok(GpuExact { quant: None, ptr: dev(name, "data")?, dtype: crate::qwen4_weights::ExactDtype::Bf16, shape: sh })
        };
        let mut layers = Vec::new();
        for l in 0..DF_LAYERS {
            let p = format!("layers.{l}.");
            layers.push(DfLayer {
                input_ln: ex_t(&format!("{p}input_layernorm.weight"), &[DF_H])?,
                post_ln: ex_t(&format!("{p}post_attention_layernorm.weight"), &[DF_H])?,
                attn_base: ex_t(&format!("{p}attention_conv.base_kernel"), &[2, 2, DF_H])?,
                mlp_base: ex_t(&format!("{p}mlp_conv.base_kernel"), &[2, 2, DF_H])?,
                attn_kproj: lin(&format!("{p}attention_conv.kernel_projection.weight"), 512, DF_H)?,
                mlp_kproj: lin(&format!("{p}mlp_conv.kernel_projection.weight"), 512, DF_H)?,
                q: lin(&format!("{p}self_attn.q_proj.weight"), 2048, DF_H)?,
                k: lin(&format!("{p}self_attn.k_proj.weight"), 256, DF_H)?,
                v: lin(&format!("{p}self_attn.v_proj.weight"), 256, DF_H)?,
                o: lin(&format!("{p}self_attn.o_proj.weight"), DF_H, 2048)?,
                q_norm: ex_t(&format!("{p}self_attn.q_norm.weight"), &[128])?,
                k_norm: ex_t(&format!("{p}self_attn.k_norm.weight"), &[128])?,
                gate: lin(&format!("{p}mlp.gate_proj.weight"), DF_FF, DF_H)?,
                up: lin(&format!("{p}mlp.up_proj.weight"), DF_FF, DF_H)?,
                down: lin(&format!("{p}mlp.down_proj.weight"), DF_H, DF_FF)?,
            });
        }
        let fc = lin("fc.weight", DF_H, DF_TAPS)?;
        let hidden_norm = ex_t("hidden_norm.weight", &[DF_H])?;
        let norm = ex_t("norm.weight", &[DF_H])?;
        let hproj = lin("candidate_selector.hidden_projection.weight", DF_RANK, DF_H)?;
        let pred = dev("candidate_selector.predecessor_codebook", "data")?;
        let succ = dev("candidate_selector.successor_codebook", "data")?;
        for n in ["candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"] {
            let sh = &tensors[n]["shape"];
            if sh != &serde_json::json!([VOCAB, DF_RANK]) {
                return Err(format!("{n}: shape {sh} != [{VOCAB},{DF_RANK}]"));
            }
        }
        let expected_rot = if ex.fq2.is_some() { 128 } else { 2048 };
        if ex.w.lm_head.rot_in != expected_rot || ex.w.lm_head.n != VOCAB {
            return Err(format!("lm_head 계약 위반: rot_in {} n {}", ex.w.lm_head.rot_in, ex.w.lm_head.n));
        }

        let km = KMod::load(drv, QWEN4_DFLASH_STEM)?;
        let mut keep: Vec<DeviceBuf<'d>> = Vec::new();
        let mut a = |bytes: usize| dev_alloc(drv, &mut keep, bytes);
        let f = |n: usize| n * 4;
        let ring = DF_LAYERS * DF_CAP * 256 * 4;
        let b = DfBufs {
            inb: a(INB_BYTES + 16)?,
            mask_emb: a(f(7 * DF_H))?,
            h: a(f(8 * DF_H))?,
            xn: a(f(8 * DF_H))?,
            x2: a(f(8 * DF_H))?,
            dyn_: a(f(8 * 512))?,
            qb: a(f(8 * 2048))?,
            kb: a(f(8 * 256))?,
            vb: a(f(8 * 256))?,
            qo: a(f(8 * 2048))?,
            ao: a(f(8 * 2048))?,
            tmp: a(f(8 * DF_H))?,
            gb: a(f(8 * DF_FF))?,
            ub: a(f(8 * DF_FF))?,
            act: a(f(8 * DF_FF))?,
            part: a(f(2 * NSPLIT * 64 * PSTR))?,
            hn: a(f(8 * DF_H))?,
            hrot: a(f(8 * DF_H))?,
            hp: a(f(8 * DF_RANK))?,
            logits: a(f(7 * VOCAB))?,
            pval: a(f(7 * NB1 * DF_TOPK))?,
            pidx: a(f(7 * NB1 * DF_TOPK))?,
            cval: a(f(7 * DF_TOPK))?,
            cidx: a(f(7 * DF_TOPK))?,
            drafts: a(64)?,
            tree_out: a(256)?,
            cond_u: a(64)?,
            cond_out: a(32 + 7 * DF_TOPK * 4 + 7 * DF_TOPK * 8)?,
            cstage: a(f(8 * DF_TAPS))?,
            cfc: a(f(8 * DF_H))?,
            chn: a(f(8 * DF_H))?,
            ckb: a(f(8 * 256))?,
            cvb: a(f(8 * 256))?,
            ring_k: a(ring)?,
            ring_v: a(ring)?,
            dbg: a(f(DF_LAYERS * 8 * DF_H))?,
            kg_vh: a(32)?,
        };
        // 마스크 임베딩 7행(타깃 임베딩, 한 번만)
        let me = ex.w.host.embed_row(DF_MASK_ID as usize)?;
        let mut raw = Vec::with_capacity(7 * DF_H * 4);
        for _ in 0..7 {
            for v in &me {
                raw.extend_from_slice(&v.to_le_bytes());
            }
        }
        drv.memcpy_h2d_async_at(b.mask_emb, &raw, &ex.stream).map_err(s)?;
        ex.stream.synchronize().map_err(s)?;
        let pin = drv.mem_host_alloc(INB_BYTES + 16).map_err(s)?;
        let pin_out = drv.mem_host_alloc(64).map_err(s)?;
        let pin_tree_out = drv.mem_host_alloc(256).map_err(s)?;
        let pin_cond_in = drv.mem_host_alloc(64).map_err(s)?;
        let pin_cond_out = drv.mem_host_alloc(32 + 7 * DF_TOPK * 4 + 7 * DF_TOPK * 8).map_err(s)?;
        let pin_ev = drv.event_create(0).map_err(s)?;
        let rings0 = (b.ring_k, b.ring_v);
        Ok(Self {
            ex,
            drv,
            _slab: slab,
            keep,
            km,
            fc,
            hidden_norm,
            norm,
            hproj,
            pred,
            succ,
            layers,
            b,
            pin: RefCell::new(pin),
            pin_ev,
            pin_used: Cell::new(false),
            pin_out: RefCell::new(pin_out),
            pin_tree_out: RefCell::new(pin_tree_out),
            pin_cond_in: RefCell::new(pin_cond_in),
            pin_cond_out: RefCell::new(pin_cond_out),
            ctx_graph: RefCell::new(None),
            draft_graph: RefCell::new(None),
            draft_alpha: Cell::new(ex.alpha.get()),
            dump_layers: Cell::new(false),
            block_mode: Cell::new(std::env::var("Q4D_BLOCK_MODE").map_or(false, |v| v == "1")),
            use_tc: Cell::new(std::env::var("Q4D_TC").map_or(true, |v| v != "0")),
            weight_bytes: payload as u64,
            rings: vec![rings0],
            cur: Cell::new(0),
            parked: RefCell::new(vec![Default::default()]),
            batch: None,
        })
    }

    /// 슬롯 `n`개 각각에 독립 컨텍스트 링을 둔다(슬롯 1..n 링 추가 할당·0 초기화, 슬롯당 `2 × ring_bytes` = 40 MiB).
    /// 이후 드래프터 링·그래프는 실행기 활성 슬롯([`Qwen4Exec::select_slot`])을 따라 전환된다(C4-P26-2B 슬롯 격리).
    pub fn enable_slots(&mut self, n: usize) -> Result<(), String> {
        let bytes = self.ring_bytes();
        // 모듈·버퍼 준비가 하나라도 실패하면 기존 슬롯 수와 그래프 배열을 함께 유지한다.
        let mut rings = self.rings.clone();
        while rings.len() < n {
            let rk = dev_alloc(self.drv, &mut self.keep, bytes)?;
            let rv = dev_alloc(self.drv, &mut self.keep, bytes)?;
            zero_fill(self.drv, &self.ex.stream, rk, bytes)?;
            zero_fill(self.drv, &self.ex.stream, rv, bytes)?;
            rings.push((rk, rv));
        }
        if n > 1 && self.batch.is_none() {
            let bytes = crate::qwen4_slots::QWEN4_MAX_SLOTS * (DF_H * 4 + SLOT_BYTES);
            self.batch = Some(BatchDraft {
                km: KMod::load(self.drv, "qwen4_dflash_batch_sm86")?,
                topk: RefCell::new(crate::topk_gpu::TopK::new(self.drv)?),
                input: self.drv.mem_alloc(bytes).map_err(s)?,
                pin: RefCell::new(self.drv.mem_host_alloc(bytes).map_err(s)?),
                graphs: Default::default(),
                alpha: Cell::new(self.ex.alpha.get()),
            });
        }
        self.ex.stream.synchronize().map_err(s)?;
        self.parked.get_mut().resize_with(rings.len(), Default::default);
        self.rings = rings;
        Ok(())
    }

    /// 슬롯별 독립 링 수(1이면 슬롯 공유).
    pub fn slot_rings(&self) -> usize {
        self.rings.len()
    }

    /// 실행기 활성 슬롯의 링·그래프로 전환한다(같은 슬롯이거나 링이 공유면 no-op).
    fn follow(&self) {
        let (s, cur) = (self.ex.active_slot(), self.cur.get());
        if s == cur || s >= self.rings.len() {
            return;
        }
        let mut parked = self.parked.borrow_mut();
        parked[cur] = (self.ctx_graph.take(), self.draft_graph.take(), self.draft_alpha.get());
        let (c, d, a) = std::mem::take(&mut parked[s]);
        *self.ctx_graph.borrow_mut() = c;
        *self.draft_graph.borrow_mut() = d;
        self.draft_alpha.set(a);
        self.cur.set(s);
    }

    /// 가중치 제외 상태/스크래치 VRAM 바이트.
    pub fn state_bytes(&self) -> usize {
        self.keep.iter().map(|b| b.len()).sum()
    }

    /// 디버그: 층마다 잔차 `h`를 `dbg`에 덤프한다(그래프 무효화).
    pub fn set_debug_dump(&self, on: bool) {
        self.dump_layers.set(on);
        *self.draft_graph.borrow_mut() = None;
    }

    // ───────────────────────────── 커널 런치 ─────────────────────────────

    fn gemv(&self, x: u64, l: &GpuLinear, y: u64, m: usize) -> Result<(), String> {
        let wpr = rows_wpr(l.n);
        let name = self.ex.nm(format!("qwen4_fitq_gemv_plain8_w{wpr}_r4_m8"));
        let (n, k, mi) = (l.n as i32, l.k as i32, m as i32);
        let (data, s_row) = (l.data, l.s_row);
        let rpb = (8 / wpr) * 4;
        let mut p = kargs![x, data, s_row, y, n, k, mi];
        unsafe { self.ex.fit.launch(name, [l.n.div_ceil(rpb) as u32, 1, 1], 256, 0, &self.ex.stream, &mut p) }
    }

    /// 같은 입력 `x`([m][K] f32)에 대한 plain8 선형 1~3개를 텐서코어 GEMV 한 번의 런치로 계산한다(`kw` = K 분할 워프 수 1/2/4).
    fn gemm(&self, x: u64, mats: &[(&GpuLinear, u64)], m: usize, kw: usize) -> Result<(), String> {
        if !self.use_tc.get() {
            for (l, y) in mats {
                self.gemv(x, l, *y, m)?;
            }
            return Ok(());
        }
        if mats.is_empty() || mats.len() > 3 || m == 0 || m > 8 || !matches!(kw, 1 | 2 | 4) {
            return Err(format!("gemm 인자 오류: mats {} m {m} kw {kw}", mats.len()));
        }
        let k = mats[0].0.k;
        if k % 1024 != 0 || (k / kw) % (1024 / kw) != 0 {
            return Err(format!("gemm: K={k}/kw={kw} 부적합"));
        }
        let tiles = 4 / kw;
        let mut p = Q4DMats { x, nmat: mats.len() as i32, k: k as i32, mrows: m as i32, ..Default::default() };
        let mut blk = 0usize;
        for (i, (l, y)) in mats.iter().enumerate() {
            if l.k != k || l.n % 16 != 0 {
                return Err(format!("gemm: 행렬 {i} 형상 {}x{} 부적합", l.n, l.k));
            }
            p.m[i] = Q4DMat { u8: l.data, s: l.s_row, y: *y, n: l.n as i32, blk0: blk as i32 };
            blk += (l.n / 16).div_ceil(tiles);
        }
        let name = match kw {
            1 => "qwen4_dflash2_gemv_tc_kw1",
            2 => "qwen4_dflash2_gemv_tc_kw2",
            _ => "qwen4_dflash2_gemv_tc_kw4",
        };
        let mut args = [&p as *const Q4DMats as *mut std::ffi::c_void];
        unsafe { self.km.launch(name, [blk as u32, 1, 1], 128, 0, &self.ex.stream, &mut args) }
    }

    fn rms(&self, x: u64, w: &GpuExact, y: u64, rows: usize) -> Result<(), String> {
        let wp = w.ptr;
        let mut p = kargs![x, wp, y];
        unsafe { self.km.launch("qwen4_dflash2_rms_f32", [rows as u32, 1, 1], 256, 0, &self.ex.stream, &mut p) }
    }

    fn conv(&self, n: usize, width: usize, x: u64, dyn_: u64, base: u64, out: u64, doff: i32) -> Result<(), String> {
        if n > 1 {
            let k = width as i32;
            let mut p = kargs![x, dyn_, base, out, doff, k];
            let blocks = (n * width * DF_H / 256) as u32;
            let km = &self.batch.as_ref().unwrap().km;
            return unsafe { km.launch("q4db_conv", [blocks, 1, 1], 256, 0, &self.ex.stream, &mut p) };
        }
        let name = if doff != 0 { "qwen4_dflash2_conv_add_f32" } else { "qwen4_dflash2_conv_set_f32" };
        let mut p = kargs![x, dyn_, base, out, doff];
        unsafe { self.km.launch(name, [(8 * DF_H / 256) as u32, 1, 1], 256, 0, &self.ex.stream, &mut p) }
    }

    fn meta(&self) -> u64 {
        self.b.inb + INB_META
    }

    fn ring(&self, l: usize) -> (u64, u64) {
        let off = (l * DF_CAP * 256 * 4) as u64;
        let (rk, rv) = self.rings[self.cur.get()];
        (rk + off, rv + off)
    }

    /// 컨텍스트 갱신(fc → hidden_norm → 층별 K/V 링). 입력 `cstage [8][10240]`, 메타 `{ctx_pos0, k_acc}`.
    fn enqueue_ctx(&self) -> Result<(), String> {
        let b = &self.b;
        self.gemm(b.cstage, &[(&self.fc, b.cfc)], 8, 4)?;
        self.rms(b.cfc, &self.hidden_norm, b.chn, 8)?;
        for (l, ly) in self.layers.iter().enumerate() {
            self.gemm(b.chn, &[(&ly.k, b.ckb), (&ly.v, b.cvb)], 8, 4)?;
            let (rk, rv) = self.ring(l);
            let (kb, vb, kn, meta) = (b.ckb, b.cvb, ly.k_norm.ptr, self.meta());
            let mut p = kargs![kb, vb, kn, rk, rv, meta];
            unsafe { self.km.launch("qwen4_dflash2_ctx_kv_f32", [8, 2, 1], 128, 0, &self.ex.stream, &mut p)? };
        }
        Ok(())
    }

    /// 한 슬롯은 기존 8행, 다중 슬롯은 B×K≤8행을 같은 가중치 타일에 넣는다.
    fn enqueue_draft(&self, n: usize, width: usize) -> Result<(), String> {
        let b = &self.b;
        let st = &self.ex.stream;
        let rows = n * width;
        let steps = width - 1;
        let head = n * steps;
        let batch = self.batch.as_ref().filter(|_| n > 1);
        let input = batch.map_or(b.inb, |bs| bs.input.as_raw());
        let stride = (DF_H * 4) as u64;
        let meta = input + n as u64 * stride;
        for i in 0..n as u64 {
            let dst = b.h + i * width as u64 * stride;
            self.drv.memcpy_dtod_async_at(dst, input + i * stride, DF_H * 4, st).map_err(s)?;
            self.drv.memcpy_dtod_async_at(dst + stride, b.mask_emb, steps * DF_H * 4, st).map_err(s)?;
        }
        for (l, ly) in self.layers.iter().enumerate() {
            self.rms(b.h, &ly.input_ln, b.xn, rows)?;
            self.gemm(b.xn, &[(&ly.attn_kproj, b.dyn_)], rows, 4)?;
            self.conv(n, width, b.xn, b.dyn_, ly.attn_base.ptr, b.x2, 0)?;
            self.gemm(b.x2, &[(&ly.q, b.qb), (&ly.k, b.kb), (&ly.v, b.vb)], rows, 4)?;
            let (q, k, v, qn, kn, qo) = (b.qb, b.kb, b.vb, ly.q_norm.ptr, ly.k_norm.ptr, b.qo);
            let (part, bmode) = (b.part, self.block_mode.get() as i32);
            if let Some(bs) = batch {
                let layer = l as i32;
                let mut p = kargs![q, k, v, qn, kn, meta, layer, qo];
                unsafe { bs.km.launch("q4db_prep", [width as u32, 18, n as u32], 128, 0, st, &mut p)? };
                let mut p = kargs![qo, meta, layer, part, bmode];
                unsafe { bs.km.launch("q4db_attn", [2, NSPLIT as u32, n as u32], 32 * width as u32, 0, st, &mut p)? };
            } else {
                let (rk, rv) = self.ring(l);
                let mut p = kargs![q, k, v, qn, kn, rk, rv, meta, qo];
                unsafe { self.km.launch("qwen4_dflash2_qk_prep_f32", [8, 18, 1], 128, 0, st, &mut p)? };
                let mut p = kargs![qo, rk, rv, meta, part, bmode];
                unsafe { self.km.launch("qwen4_dflash2_attn_part_f32", [2, NSPLIT as u32, 1], 256, 0, st, &mut p)? };
            }
            {
                let (part, out) = (b.part, b.ao);
                let mut p = kargs![part, out];
                unsafe { self.km.launch("qwen4_dflash2_attn_merge_f32", [16, rows as u32, 1], 128, 0, st, &mut p)? };
            }
            self.gemm(b.ao, &[(&ly.o, b.tmp)], rows, 4)?;
            self.conv(n, width, b.tmp, b.dyn_, ly.attn_base.ptr + (2 * DF_H * 2) as u64, b.h, 256)?;
            self.rms(b.h, &ly.post_ln, b.xn, rows)?;
            self.gemm(b.xn, &[(&ly.mlp_kproj, b.dyn_)], rows, 4)?;
            self.conv(n, width, b.xn, b.dyn_, ly.mlp_base.ptr, b.x2, 0)?;
            self.gemm(b.x2, &[(&ly.gate, b.gb), (&ly.up, b.ub)], rows, 2)?;
            {
                let (g, u, out) = (b.gb, b.ub, b.act);
                let mut p = kargs![g, u, out];
                unsafe { self.km.launch("qwen4_dflash2_swiglu_f32", [(rows * DF_FF / 256) as u32, 1, 1], 256, 0, st, &mut p)? };
            }
            self.gemm(b.act, &[(&ly.down, b.tmp)], rows, 4)?;
            self.conv(n, width, b.tmp, b.dyn_, ly.mlp_base.ptr + (2 * DF_H * 2) as u64, b.h, 256)?;
            if n == 1 && self.dump_layers.get() {
                self.drv.memcpy_dtod_async_at(b.dbg + (l * 8 * DF_H * 4) as u64, b.h, 8 * DF_H * 4, st).map_err(s)?;
            }
        }
        // 헤드: norm → 각 슬롯의 앵커를 제외하고 회전(타깃 lm_head 회전 기저) → 로짓 → top-16 → 선택기 경로
        self.rms(b.h, &self.norm, b.hn, rows)?;
        let hn1 = if n == 1 {
            b.hn + stride
        } else {
            // 사용이 끝난 정규화 버퍼에 슬롯별 제안 행만 모아 LM-head를 한 번 호출한다.
            for i in 0..n {
                let src = b.hn + (i * width + 1) as u64 * stride;
                let dst = b.xn + (i * steps) as u64 * stride;
                self.drv.memcpy_dtod_async_at(dst, src, steps * DF_H * 4, st).map_err(s)?;
            }
            b.xn
        };
        if self.ex.fq2.is_none() {
            let (x, sg, y) = (hn1, self.ex.w.lm_head.sign_in, b.hrot);
            let mut p = kargs![x, sg, y];
            unsafe { self.ex.lay.launch("qwen4_rot_in2048_f32", [1, head as u32, 1], 256, 0, st, &mut p)? };
        }
        // 타깃과 동일한 KO-Gate(alpha)를 드래프터 로짓에도 적용(rank-1이면 lm_head 커널 내 1방 융합: apply_ko_gate 7 MB R+W 제거!).
        let alpha = self.ex.alpha.get();
        let lm = &self.ex.w.lm_head;
        // KO-Gate rank-1 헤드 융합: FITQ2는 lm_head 에필로그(H14, 타깃과 같은 커널), FITQ1은 TC GEMV.
        let fused_kg = alpha != 0.0
            && self.ex.w.ko_gate.as_ref().is_some_and(|kg| kg.rank == 1)
            && (self.ex.fq2.is_some() || (self.use_tc.get() && lm.k % 1024 == 0 && lm.n % 16 == 0));
        if fused_kg && self.ex.fq2.is_some() {
            let kg = self.ex.w.ko_gate.as_ref().ok_or("ko_gate_rank1.bin 없음")?;
            let (h, vv, vh, hid) = (hn1, kg.v.as_raw(), b.kg_vh, kg.hidden as i32);
            let mut p = kargs![h, vv, vh, hid, alpha];
            unsafe { self.ex.fit.launch("qwen4_ko_gate_vh_f32", [head as u32, 1, 1], 256, 0, st, &mut p)? };
            self.ex.batch(st, head).dense_kg(hn1, lm, b.logits, vh, kg.u.as_raw())?;
        } else if fused_kg {
            let kg = self.ex.w.ko_gate.as_ref().ok_or("ko_gate_rank1.bin 없음")?;
            let (h, vv, vh, hid) = (hn1, kg.v.as_raw(), b.kg_vh, kg.hidden as i32);
            let mut p = kargs![h, vv, vh, hid, alpha];
            unsafe { self.ex.fit.launch("qwen4_ko_gate_vh_f32", [head as u32, 1, 1], 256, 0, st, &mut p)? };
            let mut pm = Q4DMats { x: b.hrot, nmat: 1, k: lm.k as i32, mrows: head as i32, ..Default::default() };
            pm.m[0] = Q4DMat { u8: lm.data, s: lm.s_row, y: b.logits, n: lm.n as i32, blk0: 0 };
            let blk = (lm.n / 16).div_ceil(4);
            let kgu = kg.u.as_raw();
            let mut args = [
                &pm as *const Q4DMats as *mut std::ffi::c_void,
                &vh as *const u64 as *mut std::ffi::c_void,
                &kgu as *const u64 as *mut std::ffi::c_void,
            ];
            unsafe { self.km.launch("qwen4_dflash2_gemv_tc_kw1_kg", [blk as u32, 1, 1], 128, 0, st, &mut args)? };
        } else {
            if self.ex.fq2.is_some() {
                self.ex.batch(st, head).dense(hn1, &self.ex.w.lm_head, b.logits, false)?;
            } else {
                self.gemm(b.hrot, &[(&self.ex.w.lm_head, b.logits)], head, 1)?;
            }
            if alpha != 0.0 {
                if let Some(kg) = self.ex.w.ko_gate.as_ref() {
                    let (h, vv, u, lg, hid, voc, rk) = (
                        hn1,
                        kg.v.as_raw(),
                        kg.u.as_raw(),
                        b.logits,
                        kg.hidden as i32,
                        kg.vocab as i32,
                        kg.rank as i32,
                    );
                    let mut p = kargs![h, vv, u, lg, hid, voc, rk, alpha];
                    unsafe {
                        self.ex.fit.launch(
                            "qwen4_apply_ko_gate_f32",
                            [VOCAB.div_ceil(256) as u32, head as u32, 1],
                            256,
                            0,
                            st,
                            &mut p,
                        )?
                    };
                }
            }
        }
        self.gemm(hn1, &[(&self.hproj, b.hp)], head, 4)?;
        {
            let (lg, pv, pi) = (b.logits, b.pval, b.pidx);
            let mut p = kargs![lg, pv, pi];
            unsafe { self.km.launch("qwen4_dflash2_topk1_f32", [NB1 as u32, head as u32, 1], 256, 0, st, &mut p)? };
            let (cv, ci) = (b.cval, b.cidx);
            let mut p = kargs![pv, pi, cv, ci];
            unsafe { self.km.launch("qwen4_dflash2_topk2_f32", [head as u32, 1, 1], 32, 0, st, &mut p)? };
            let (hp, pr, su, dr) = (b.hp, self.pred, self.succ, b.drafts);
            if let Some(bs) = batch {
                let len = steps as i32;
                let mut p = kargs![cv, ci, hp, pr, su, meta, dr, len];
                unsafe { bs.km.launch("q4db_select", [n as u32, 1, 1], 512, 0, st, &mut p)? };
            } else {
                let mut p = kargs![cv, ci, hp, pr, su, meta, dr];
                unsafe { self.km.launch("qwen4_dflash2_select_path_f32", [1, 1, 1], 512, 0, st, &mut p)? };
            }
        }
        Ok(())
    }

    fn run_graph(
        &self,
        slot: &RefCell<Option<CudaGraphExec<'d>>>,
        use_graph: bool,
        f: impl Fn() -> Result<(), String>,
    ) -> Result<(), String> {
        if !use_graph {
            return f();
        }
        if slot.borrow().is_none() {
            self.ex.stream.synchronize().map_err(s)?;
            self.ex.stream.begin_capture(StreamCaptureMode::ThreadLocal).map_err(s)?;
            let r = f();
            let g = self.ex.stream.end_capture().map_err(s)?;
            r?;
            *slot.borrow_mut() = Some(g.instantiate(0).map_err(s)?);
        }
        slot.borrow().as_ref().unwrap().launch(&self.ex.stream).map_err(s)
    }

    // ───────────────────────────── 호스트 API ─────────────────────────────

    /// 앵커 임베딩 + 메타(`s` = 앵커 위치, `ctx_pos0`/`k_acc` = 컨텍스트로 추가할 탭 행의 시작 위치·수, `anchor` = 앵커 토큰)를 올린다.
    pub fn upload_round(&self, anchor: u32, s_pos: usize, ctx_pos0: usize, k_acc: usize) -> Result<(), String> {
        let mut emb = [0f32; DF_H];
        self.ex.w.host.embed_into(anchor as usize, &mut emb)?;
        self.write_inb(Some(&emb), [s_pos as i32, ctx_pos0 as i32, k_acc as i32, anchor as i32])
    }

    /// 메타만 올린다(프리필 청크의 컨텍스트 갱신용).
    pub fn upload_meta(&self, s_pos: usize, ctx_pos0: usize, k_acc: usize, anchor: u32) -> Result<(), String> {
        self.write_inb(None, [s_pos as i32, ctx_pos0 as i32, k_acc as i32, anchor as i32])
    }

    fn write_inb(&self, emb: Option<&[f32]>, meta: [i32; 4]) -> Result<(), String> {
        if self.pin_used.get() {
            self.pin_ev.synchronize().map_err(s)?;
        }
        let mut pin = self.pin.borrow_mut();
        let sl = pin.as_mut_slice();
        let (off, len) = match emb {
            Some(e) => {
                crate::qwen4_gpu_exec::copy_f32_le(e, &mut sl[..e.len() * 4]);
                (0usize, INB_BYTES)
            }
            None => (INB_META as usize, 16),
        };
        for (i, m) in meta.iter().enumerate() {
            let o = INB_META as usize + 4 * i;
            sl[o..o + 4].copy_from_slice(&m.to_le_bytes());
        }
        self.drv
            .memcpy_h2d_async_at(self.b.inb + off as u64, &sl[off..off + len], &self.ex.stream)
            .map_err(s)?;
        self.pin_ev.record(&self.ex.stream).map_err(s)?;
        self.pin_used.set(true);
        Ok(())
    }

    /// 타깃 탭 버퍼 8행 → 드래프터 스테이징(D2D).
    pub fn stage_taps_from_exec(&self) -> Result<(), String> {
        self.drv
            .memcpy_dtod_async_at(self.b.cstage, self.ex.taps_ptr(), 8 * DF_TAPS * 4, &self.ex.stream)
            .map_err(s)
    }

    /// 타깃 탭 버퍼 행 0(M=1 AR 스텝 결과) → 스테이징 행 `row`.
    pub fn stage_tap_row0(&self, row: usize) -> Result<(), String> {
        self.drv
            .memcpy_dtod_async_at(self.b.cstage + (row * DF_TAPS * 4) as u64, self.ex.taps_ptr(), DF_TAPS * 4, &self.ex.stream)
            .map_err(s)
    }

    /// 호스트 탭 `[rows][10240]`를 스테이징에 올린다(단위 테스트·참조 대조용).
    pub fn stage_taps_host(&self, taps: &[f32], rows: usize) -> Result<(), String> {
        let raw: Vec<u8> = taps[..rows * DF_TAPS].iter().flat_map(|v| v.to_le_bytes()).collect();
        self.drv.memcpy_h2d_async_at(self.b.cstage, &raw, &self.ex.stream).map_err(s)?;
        self.ex.stream.synchronize().map_err(s)
    }

    /// 타깃 탭 버퍼 행 `row0..row0+rows` → 스테이징 행 `0..rows`(배치 Spec 슬롯 그룹의 수락 행).
    pub fn stage_taps_rows(&self, row0: usize, rows: usize) -> Result<(), String> {
        if rows == 0 || row0 + rows > 8 {
            return Err(format!("탭 행 범위 오류: {row0} + {rows} > 8"));
        }
        let src = self.ex.taps_ptr() + (row0 * DF_TAPS * 4) as u64;
        self.drv
            .memcpy_dtod_async_at(self.b.cstage, src, rows * DF_TAPS * 4, &self.ex.stream)
            .map_err(s)
    }

    pub fn ctx_run(&self, use_graph: bool) -> Result<(), String> {
        self.follow();
        self.run_graph(&self.ctx_graph, use_graph, || self.enqueue_ctx())
    }

    pub fn draft_run(&self, use_graph: bool) -> Result<(), String> {
        self.follow();
        let cur_alpha = self.ex.alpha.get();
        if self.draft_alpha.get().to_bits() != cur_alpha.to_bits() {
            *self.draft_graph.borrow_mut() = None;
            self.draft_alpha.set(cur_alpha);
        }
        self.run_graph(&self.draft_graph, use_graph, || self.enqueue_draft(1, 8))
    }

    /// B개 앵커와 링 주소를 한 번에 전송한다. 그래프에는 슬롯 번호나 순서가 고정되지 않는다.
    pub fn draft_batch(&self, slots: &[DraftSlot]) -> Result<Vec<u32>, String> {
        let bs = self.batch.as_ref().ok_or("배치 드래프터 미초기화")?;
        let n = slots.len();
        let width = crate::qwen4_slots::batch_spec_k(n).ok_or("배치 크기 오류")?;
        let st = &self.ex.stream;
        let mut pin = bs.pin.borrow_mut();
        let (emb, meta) = pin.as_mut_slice().split_at_mut(n * DF_H * 4);
        for (i, slot) in slots.iter().enumerate() {
            if slots[..i].iter().any(|r| r.slot == slot.slot) || slot.pos > i32::MAX as usize - width {
                return Err("배치 드래프터 슬롯 중복 또는 위치 오류".into());
            }
            let &(rk, rv) = self.rings.get(slot.slot).ok_or("슬롯 링 없음")?;
            let mut row = [0f32; DF_H];
            self.ex.w.host.embed_into(slot.anchor as usize, &mut row)?;
            crate::qwen4_gpu_exec::copy_f32_le(&row, &mut emb[i*DF_H*4..(i+1)*DF_H*4]);
            let dst = &mut meta[i*SLOT_BYTES..(i+1)*SLOT_BYTES];
            dst[..8].copy_from_slice(&rk.to_le_bytes());
            dst[8..16].copy_from_slice(&rv.to_le_bytes());
            dst[16..20].copy_from_slice(&(slot.pos as i32).to_le_bytes());
            dst[20..].copy_from_slice(&slot.anchor.to_le_bytes());
        }
        self.drv.memcpy_h2d_async_at(bs.input.as_raw(), &pin.as_slice()[..n*(DF_H*4+SLOT_BYTES)], st).map_err(s)?;
        let alpha = self.ex.alpha.get();
        if bs.alpha.replace(alpha).to_bits() != alpha.to_bits() {
            for graph in &bs.graphs { graph.take(); }
        }
        self.run_graph(&bs.graphs[n-2], true, || self.enqueue_draft(n, width))?;
        self.batch_tokens(slots, width - 1, false)
    }

    /// 직전 배치 검증의 타깃 표본. 초안과 슬롯·절대 위치 계산을 공유한다.
    pub fn batch_targets(&self, slots: &[DraftSlot]) -> Result<Vec<u32>, String> {
        let width = crate::qwen4_slots::batch_spec_k(slots.len()).ok_or("배치 크기 오류")?;
        self.batch_tokens(slots, width, true)
    }

    fn batch_tokens(&self, slots: &[DraftSlot], len: usize, target: bool) -> Result<Vec<u32>, String> {
        let bs = self.batch.as_ref().ok_or("배치 드래프터 미초기화")?;
        let count = slots.len() * len;
        let greedy = |r: &DraftSlot| !(r.cfg.temperature.is_finite() && r.cfg.temperature > 0.01);
        let mut tokens = if !slots.iter().any(greedy) {
            vec![0; count]
        } else if target {
            self.ex.read_verify_tokens(count)?
        } else {
            self.read_drafts()?.0[..count].to_vec()
        };
        if !slots.iter().all(greedy) {
            let rows: Vec<_> = slots.iter().flat_map(|r| (0..len).map(move |i| (r.cfg, r.pos + i + 1))).collect();
            let logits = if target { self.ex.v8.b.logits } else { self.b.logits };
            bs.topk.borrow_mut().sample_at(&self.ex.stream, logits, VOCAB, VOCAB, &rows, &mut tokens)?;
        }
        Ok(tokens)
    }

    /// 드래프트 7개를 읽는다(28 B D2H, 스트림 동기화).
    pub fn read_drafts(&self) -> Result<Drafts, String> {
        let mut out = self.pin_out.borrow_mut();
        self.drv.memcpy_d2h_async_at(&mut out.as_mut_slice()[..28], self.b.drafts, &self.ex.stream).map_err(s)?;
        self.ex.stream.synchronize().map_err(s)?;
        let b = out.as_slice();
        let mut d = [0u32; 7];
        for (i, x) in d.iter_mut().enumerate() {
            *x = i32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]) as u32;
        }
        Ok(Drafts(d))
    }

    /// T>0 드래프트 분포용: 방금 `draft_run`이 계산한 7행 로짓에서 상위 `k` 후보·통계를 추출한다.
    pub fn draft_topk(&self, k: usize, inv_temp: f32) -> Result<Vec<crate::qwen4_sampling::TopkRow>, String> {
        self.ex.extract_topk_from(self.b.logits, 7, k, inv_temp)
    }

    /// T>0 무손실 조건부 드래프트 샘플링: `draft_run`이 이미 계산한 `cval/cidx/hp`와 `pred/succ`
    /// 전이 스코어러를 사용해 위치 `p=0..6`을 조건부로 연쇄 샘플링한다(`draft_topk` 248K 스캔 생략).
    /// 반환: `(drafts[7], 위치별 정규화 (ids, probs) 쌍)`.
    pub fn sample_cond_drafts(
        &self,
        u_rand: &[f64; 7],
        inv_temp: f32,
        trans_beta: f32,
        top_k: u32,
        top_p: f32,
        min_p: f32,
    ) -> Result<([u32; 7], Vec<(Vec<u32>, Vec<f64>)>), String> {
        const OFF_CIDX: usize = 32;
        const OFF_PROBS: usize = OFF_CIDX + 7 * DF_TOPK * 4;
        const OUT_BYTES: usize = OFF_PROBS + 7 * DF_TOPK * 8;
        let b = &self.b;
        let st = &self.ex.stream;
        {
            let mut pin_in = self.pin_cond_in.borrow_mut();
            let sl = pin_in.as_mut_slice();
            for (i, &u) in u_rand.iter().enumerate() {
                sl[i * 8..(i + 1) * 8].copy_from_slice(&u.to_le_bytes());
            }
            self.drv.memcpy_h2d_async_at(b.cond_u, &sl[..56], st).map_err(s)?;
        }
        let (cv, ci, hp, pr, su, meta, ur) = (b.cval, b.cidx, b.hp, self.pred, self.succ, self.meta(), b.cond_u);
        let (od, oc, op) = (b.cond_out, b.cond_out + OFF_CIDX as u64, b.cond_out + OFF_PROBS as u64);
        let tk = top_k as i32;
        let mut p = kargs![cv, ci, hp, pr, su, meta, ur, inv_temp, trans_beta, tk, top_p, min_p, od, oc, op];
        unsafe { self.km.launch("qwen4_dflash2_sample_cond_f32", [1, 1, 1], 512, 0, st, &mut p)? };
        let mut pin_out = self.pin_cond_out.borrow_mut();
        self.drv
            .memcpy_d2h_async_at(&mut pin_out.as_mut_slice()[..OUT_BYTES], b.cond_out, st)
            .map_err(s)?;
        self.ex.stream.synchronize().map_err(s)?;
        let raw = pin_out.as_slice();
        let mut drafts = [0u32; 7];
        for (i, d) in drafts.iter_mut().enumerate() {
            *d = i32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]]) as u32;
        }
        let mut dists = Vec::with_capacity(7);
        for pos in 0..7 {
            let mut ids = Vec::with_capacity(DF_TOPK);
            let mut probs = Vec::with_capacity(DF_TOPK);
            for j in 0..DF_TOPK {
                let idx = pos * DF_TOPK + j;
                let po = OFF_PROBS + idx * 8;
                let pr_val = f64::from_le_bytes(raw[po..po + 8].try_into().unwrap());
                if pr_val > 0.0 && pr_val.is_finite() {
                    let co = OFF_CIDX + idx * 4;
                    let id = i32::from_le_bytes([raw[co], raw[co + 1], raw[co + 2], raw[co + 3]]) as u32;
                    ids.push(id);
                    probs.push(pr_val);
                }
            }
            dists.push((ids, probs));
        }
        Ok((drafts, dists))
    }

    /// 드래프터 컨텍스트 K/V 링 1개당 바이트 크기 및 `(ring_k, ring_v)` 디바이스 주소(Prefix 스냅샷용).
    pub fn ring_bytes(&self) -> usize {
        DF_LAYERS * DF_CAP * 256 * 4
    }

    /// 드래프터 탭 스테이징 버퍼 `[8][10240]` f32 디바이스 주소(트리 커밋 수집용).
    pub fn cstage_ptr(&self) -> u64 {
        self.b.cstage
    }

    /// Phase B: 방금 실행한 `draft_run`의 `cval/cidx/hp` + `pred/succ`로 추가 드래프트 호출 없이
    /// 16노드 Best-First 확률-최적 트리(`Tree16`)를 GPU에서 구축해 읽어온다(256 B D2H, ~0.04 ms).
    pub fn build_tree16(&self, edge_scale: f32) -> Result<crate::qwen4_tree::Tree16, String> {
        let (cv, ci, hp, pr, su, meta, out) =
            (self.b.cval, self.b.cidx, self.b.hp, self.pred, self.succ, self.meta(), self.b.tree_out);
        let mut p = kargs![cv, ci, hp, pr, su, meta, edge_scale, out];
        unsafe { self.km.launch("qwen4_dflash2_build_tree16_f32", [1, 1, 1], 512, 0, &self.ex.stream, &mut p)? };
        let mut pin = self.pin_tree_out.borrow_mut();
        self.drv.memcpy_d2h_async_at(&mut pin.as_mut_slice()[..256], out, &self.ex.stream).map_err(s)?;
        self.ex.stream.synchronize().map_err(s)?;
        let sl = pin.as_slice();
        let mut raw = [0i32; 64];
        for i in 0..64 {
            raw[i] = i32::from_le_bytes([sl[4 * i], sl[4 * i + 1], sl[4 * i + 2], sl[4 * i + 3]]);
        }
        crate::qwen4_tree::Tree16::from_raw_bfs(&raw)
    }

    pub fn ring_ptrs(&self) -> (u64, u64) {
        self.follow();
        self.rings[self.cur.get()]
    }

    /// 프리필 청크: 스테이징 행 `rows`개(위치 `pos0..`)를 컨텍스트로 기록한다(그래프 한 번 + 동기화).
    pub fn ctx_prefill(&self, pos0: usize, rows: usize, use_graph: bool) -> Result<(), String> {
        self.upload_meta(0, pos0, rows, 0)?;
        self.ctx_run(use_graph)?;
        self.ex.stream.synchronize().map_err(s)
    }

    // ───────────────────────────── 디버그 읽기 ─────────────────────────────

    fn rd(&self, addr: u64, n: usize) -> Result<Vec<f32>, String> {
        self.ex.read_f32(addr, n)
    }

    /// 블록 마지막 RMSNorm 결과 `[8][2048]`.
    pub fn read_hidden(&self) -> Result<Vec<f32>, String> {
        self.rd(self.b.hn, 8 * DF_H)
    }

    /// 후보 선택기 은닉 투영 `hp [7][256]`.
    pub fn read_hp(&self) -> Result<Vec<f32>, String> {
        self.rd(self.b.hp, 7 * DF_RANK)
    }

    /// 층 `l`(0..5) 직후 잔차 `[8][2048]`(`set_debug_dump(true)` 필요).
    pub fn read_layer_h(&self, l: usize) -> Result<Vec<f32>, String> {
        self.rd(self.b.dbg + (l * 8 * DF_H * 4) as u64, 8 * DF_H)
    }

    /// 행 1..7 로짓 `[7][VOCAB]`.
    pub fn read_logits7(&self) -> Result<Vec<f32>, String> {
        self.rd(self.b.logits, 7 * VOCAB)
    }

    /// 행별 후보 16개 `(id, logit)`.
    pub fn read_cands(&self) -> Result<Vec<Vec<(u32, f32)>>, String> {
        let v = self.rd(self.b.cval, 7 * DF_TOPK)?;
        self.ex.synchronize()?;
        let mut raw = vec![0u8; 7 * DF_TOPK * 4];
        self.drv.memcpy_d2h_async_at(&mut raw, self.b.cidx, &self.ex.stream).map_err(s)?;
        self.ex.stream.synchronize().map_err(s)?;
        let ids: Vec<u32> = raw.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32).collect();
        Ok((0..7).map(|p| (0..DF_TOPK).map(|k| (ids[p * DF_TOPK + k], v[p * DF_TOPK + k])).collect()).collect())
    }

    /// 어텐션 링 한 위치의 K(층 `l`, 위치 `pos`): `[2][128]`(링 기록 검증용).
    pub fn read_ring_k(&self, l: usize, pos: usize) -> Result<Vec<f32>, String> {
        self.follow();
        let (rk, _) = self.ring(l);
        self.rd(rk + ((pos & (DF_CAP - 1)) * 256 * 4) as u64, 256)
    }

    pub fn read_ring_v(&self, l: usize, pos: usize) -> Result<Vec<f32>, String> {
        self.follow();
        let (_, rv) = self.ring(l);
        self.rd(rv + ((pos & (DF_CAP - 1)) * 256 * 4) as u64, 256)
    }
}

// ───────────────────────────── 투기적 디코드 루프 ─────────────────────────────

/// 라운드 통계(호스트 벽시계, 단계마다 스트림 동기화가 있는 지점에서 측정).
#[derive(Default, Debug, Clone)]
pub struct SpecStats {
    pub rounds: usize,
    pub prefill_s: f64,
    pub decode_s: f64,
    /// 드래프트 단계(앵커 임베딩 H2D + 컨텍스트 갱신 + 드래프트 + 28 B D2H 동기화).
    pub draft_s: f64,
    /// 검증 창(호스트 입력 준비 + H2D + 그래프 + 8토큰 D2H).
    pub verify_s: f64,
    /// `commit_accepted`(GDN 재생 + 동기화) + 호스트 수락 판정.
    pub commit_s: f64,
    /// 수락 길이 k(1..=8) 히스토그램(인덱스 = k).
    pub k_hist: [usize; 9],
    /// 생성된 토큰 수(prefill 이후, n_gen 절단 전).
    pub produced: usize,
}

impl SpecStats {
    /// 라운드당 평균 수락 드래프트 수(= k − 1).
    pub fn avg_acc(&self) -> f64 {
        if self.rounds == 0 {
            return 0.0;
        }
        let tot: usize = (1..=8).map(|k| self.k_hist[k] * (k - 1)).sum();
        tot as f64 / self.rounds as f64
    }
    /// 라운드당 평균 진행 토큰(= k).
    pub fn tok_per_round(&self) -> f64 {
        if self.rounds == 0 {
            return 0.0;
        }
        let tot: usize = (1..=8).map(|k| self.k_hist[k] * k).sum();
        tot as f64 / self.rounds as f64
    }
}

#[derive(Debug, Clone)]
pub struct SpecOut {
    pub tokens: Vec<u32>,
    pub stats: SpecStats,
}

/// 투기적 탐욕 디코드. 호출 전 `ex.set_taps(true)`가 켜져 있어야 한다(꺼져 있으면 탭이 0이라 드래프트가 무의미하다).
/// 결과 토큰 열은 `Qwen4Exec::generate`(AR M=1)와 같아야 한다(무손실). `stop_on_eos`면 종료 토큰(248046/248044)까지(포함)만 돌려준다.
/// 한계: 검증창이 `max_ctx`를 넘는 위치(`pos + 8 > max_ctx`)에서는 오류를 낸다(AR은 `max_ctx`까지 갈 수 있다).
pub fn spec_generate(
    ex: &Qwen4Exec<'_>,
    dr: &Qwen4Drafter<'_, '_>,
    prompt: &[u32],
    n_gen: usize,
    use_graph: bool,
    stop_on_eos: bool,
) -> Result<SpecOut, String> {
    let mut st = SpecStats::default();
    ex.reset()?;
    let p = prompt.len();
    if p == 0 {
        return Err("빈 프롬프트".into());
    }
    let toks: Vec<u32> = prompt.to_vec();
    let t0 = Instant::now();
    // 프리필: M=1 AR 그래프(탭 행 0 → 스테이징) + 8행 청크마다 컨텍스트 기록
    let mut chunk0 = 0usize;
    for pos in 0..p {
        if use_graph {
            ex.step_graph(&toks, pos)?;
        } else {
            ex.step_eager(&toks, pos, false)?;
        }
        dr.stage_tap_row0(pos - chunk0)?;
        if pos + 1 - chunk0 == 8 || pos + 1 == p {
            dr.ctx_prefill(chunk0, pos + 1 - chunk0, use_graph)?;
            chunk0 = pos + 1;
        }
    }
    let root = ex.read_next_token()?;
    st.prefill_s = t0.elapsed().as_secs_f64();
    spec_continue(ex, dr, toks, root, n_gen, use_graph, stop_on_eos, st)
}

/// 프리필이 끝난 상태(`toks` = 프롬프트 전체가 처리됨, `root` = 프리필이 낸 첫 토큰, 드래프터 컨텍스트 적재 완료)에서
/// 투기적 디코드 루프를 이어간다. 청크 프리필(`Qwen4Exec::prefill_windows`) 직후에도 쓴다.
pub fn spec_continue(
    ex: &Qwen4Exec<'_>,
    dr: &Qwen4Drafter<'_, '_>,
    prompt: Vec<u32>,
    root: u32,
    n_gen: usize,
    use_graph: bool,
    stop_on_eos: bool,
    mut st: SpecStats,
) -> Result<SpecOut, String> {
    let mut toks = prompt;
    let p = toks.len();
    let mut root = root;
    let t1 = Instant::now();
    let mut out: Vec<u32> = vec![root];
    let mut pos = p;
    // 첫 드래프트(컨텍스트는 프리필에서 완료)
    let td = Instant::now();
    dr.upload_round(root, pos, 0, 0)?;
    dr.draft_run(use_graph)?;
    let mut drafts = dr.read_drafts()?;
    st.draft_s += td.elapsed().as_secs_f64();
    let is_eos = |t: u32| t == 248046 || t == 248044;
    let mut scanned = 0usize; // out[..scanned]에는 EOS가 없다
    while out.len() < n_gen {
        if stop_on_eos {
            if let Some(i) = out[scanned..].iter().position(|&t| is_eos(t)) {
                out.truncate(scanned + i + 1);
                break;
            }
            scanned = out.len();
        }
        let mut window = [0u32; DF_BLOCK];
        window[0] = root;
        window[1..].copy_from_slice(&drafts.0);
        toks.truncate(pos);
        toks.extend_from_slice(&window);
        let tv = Instant::now();
        if use_graph {
            ex.verify_graph(&toks, pos, DF_BLOCK)?;
        } else {
            ex.verify_eager(&toks, pos, DF_BLOCK)?;
        }
        let g = ex.read_verify_tokens(DF_BLOCK)?;
        st.verify_s += tv.elapsed().as_secs_f64();
        let tc = Instant::now();
        let k = accept_len(&window, &g);
        let bonus = g[k - 1];
        ex.commit_accepted(k)?;
        st.commit_s += tc.elapsed().as_secs_f64();
        st.k_hist[k] += 1;
        st.rounds += 1;
        out.extend_from_slice(&window[1..k]);
        out.push(bonus);
        toks.truncate(pos);
        toks.extend_from_slice(&window[..k]);
        // 컨텍스트 갱신(수락된 탭 k행) + 다음 드래프트
        let td = Instant::now();
        dr.stage_taps_from_exec()?;
        dr.upload_round(bonus, pos + k, pos, k)?;
        dr.ctx_run(use_graph)?;
        dr.draft_run(use_graph)?;
        drafts = dr.read_drafts()?;
        st.draft_s += td.elapsed().as_secs_f64();
        pos += k;
        root = bonus;
    }
    st.decode_s = t1.elapsed().as_secs_f64();
    st.produced = out.len();
    if stop_on_eos {
        if let Some(i) = out.iter().position(|&t| is_eos(t)) {
            out.truncate(i + 1);
        }
    }
    out.truncate(n_gen);
    Ok(SpecOut { tokens: out, stats: st })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fitq2_checks_target_hash_and_taps_before_upload() {
        let hash = "a".repeat(64);
        let mut header = serde_json::json!({
            "target": {"config_sha256":hash, "model_type":"qwen4_moe"},
            "source": {"config_sha256":"b".repeat(64), "config":{
                "hidden_size":2048, "draft_vocab_size":248320,
                "dflash_config":{"block_size":8,"mask_token_id":248077,"target_layer_ids":[19,23,27,31,35]}
            }}
        });
        assert!(validate_fitq2_pair(&hash, &header).is_ok());
        assert!(validate_fitq2_pair(&"b".repeat(64), &header).is_err());
        header["source"]["config"]["dflash_config"]["target_layer_ids"][0] = 18.into();
        assert!(validate_fitq2_pair(&hash, &header).is_err());
    }


    #[test]
    fn batch_row_layout() {
        assert_eq!(SLOT_BYTES, 2*8 + 2*4);
        for n in 2..=4 {
            let k = crate::qwen4_slots::batch_spec_k(n).unwrap();
            assert!(n*k <= DF_BLOCK && n*(k-1) <= 7);
            assert!(matches!(k*32, 64 | 128));
            assert_eq!(1024 % (k*32), 0);
            assert_eq!((n*DF_H*4) % 8, 0);
        }
    }

    #[test]
    fn layout_constants_match_kernel() {
        // 링: 가장 오래된 가시 키(s-2047)와 블록 끝(s+7)이 같은 셀로 겹치지 않으려면 셀 수 > 2047+8, 2의 거듭제곱(위치 & 4095)
        assert!(DF_CAP.is_power_of_two() && DF_CAP > 2047 + 8);
        // 어텐션 부분결과 행: [m, l, pad, pad, acc128] (float4 정렬)
        assert_eq!(PSTR, 4 + 128);
        assert_eq!(PSTR % 4, 0);
        // top-k 1단계: 블록당 8192 원소 × 31블록이 어휘를 덮는다
        assert!(NB1 * 8192 >= VOCAB && (NB1 - 1) * 8192 < VOCAB);
        // 입력 버퍼: 앵커 임베딩 8 KiB + 메타 16 B
        assert_eq!(INB_BYTES, 8192 + 16);
        assert_eq!(INB_META, 8192);
    }

    #[test]
    fn spec_stats_averages() {
        let mut s = SpecStats::default();
        s.rounds = 4;
        s.k_hist[1] = 1;
        s.k_hist[3] = 2;
        s.k_hist[8] = 1;
        // 수락 드래프트: 0 + 2·2 + 7 = 11 → 2.75, 진행 토큰: 1 + 6 + 8 = 15 → 3.75
        assert!((s.avg_acc() - 2.75).abs() < 1e-12);
        assert!((s.tok_per_round() - 3.75).abs() < 1e-12);
    }
}
