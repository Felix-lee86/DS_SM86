//! Qwen4 40층 GPU `AR M=1` 실행기(Phase 1B-2b).
//!
//! 레거시 비융합 프로토타입 없이 처음부터 **CUDA Graph 친화 융합 커널**(`qwen4_layers_sm86.cu` +
//! `qwen4_fitq_sm86.cu`의 Grouped MoE)로 구성한다. 한 토큰의 40층 + 최종 믹서 + `lm_head` + KO-Gate + argmax가
//! 고정 주소 버퍼와 디바이스 메타(`meta[0] = pos`)만 읽으므로, [`Qwen4Exec::step_graph`]는 토큰마다
//! 호스트 입력(임베딩·PLE n-gram 임베딩·pos) 비동기 H2D 1회 + `cuGraphLaunch` 1회로 끝난다.
//!
//! 정확성은 CPU 참조 `qwen4_forward_ref.rs`(HF와 cos 0.9999999999989)와 층 단위로 대조한다
//! (`debug_layers`: 지연 combine을 끄고 층마다 잔차를 덤프).

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::c_void;
use std::time::Instant;

use crate::cubin_registry::embedded_cubin;
use crate::driver::{
    CudaDriver, CudaEvent, CudaFunc, CudaGraphExec, CudaModule, CudaStream, DeviceBuf, PinnedBuf, StreamCaptureMode,
    CU_MEMHOSTALLOC_DEVICEMAP, CU_MEMHOSTALLOC_PORTABLE, CU_STREAM_NON_BLOCKING,
};
use crate::qwen4_fitq_gpu::{packed_nw, rows_wpr, QWEN4_CUBIN_STEM};
use crate::qwen4_forward_ref::{qwen4_ple_rows, PleHash};
use crate::qwen4_slots::{FarPart, SlotBuf, SlotLayout};
use crate::qwen4_weights::{
    GpuExact, GpuLinear, LinearKind, Qwen4Hc, Qwen4Layer, Qwen4Mixer, Qwen4Weights, QWEN4_NUM_EXPERTS,
};

/// 레이어 커널 cubin 이름(`kernels/sm86/qwen4_layers_sm86.cu`).
pub const QWEN4_LAYERS_STEM: &str = "qwen4_layers_sm86";

pub(crate) const D: usize = 2048;
pub(crate) const WIDE: usize = 8192;
pub(crate) const N_LAYERS: usize = 40;
pub(crate) const VOCAB: usize = 248_320;
pub(crate) const PLE_DIM: usize = 2048;
/// Full-Attn 층의 KV 헤드 수 × 헤드 차원(INT8 KV 한 토큰 바이트 = 2×256).
pub(crate) const KV_TOK_BYTES: usize = 2 * 256;
// 층·토큰당 K 또는 V 한쪽의 32원소 블록별 FP16 스케일.
pub(crate) const KV_SCALE_BYTES: usize = (KV_TOK_BYTES / 32) * 2;

macro_rules! kargs {
    ($($a:ident),* $(,)?) => { [$( &$a as *const _ as *mut ::std::ffi::c_void ),*] };
}
pub(crate) use kargs;

/// 실행기 설정.
#[derive(Clone, Debug)]
pub struct ExecConfig {
    /// KV 캐시 최대 토큰 수(INT8 KV: 토큰당 10층 × 2 × 512 B + 스케일).
    pub max_ctx: usize,
    /// KO-Gate 강도(0이면 생략).
    pub alpha: f32,
    /// true(기본): KV를 FP16으로 저장(CPU 참조와 토큰 단위 정합, 256K에서도 3090에 적재 가능). false = INT8(토큰·헤드·32차원 그룹별 absmax).
    pub kv_fp16: bool,
    /// Grouped MoE GEMV 블록당 워프 수(gate_up ∈ {4,8,16}, down ∈ {2,4,8,16}).
    pub gu_nw: usize,
    pub dn_nw: usize,
}

impl Default for ExecConfig {
    fn default() -> Self {
        Self { max_ctx: 4096, alpha: 0.0, kv_fp16: true, gu_nw: 4, dn_nw: 2 }
    }
}

/// 함수 캐시를 가진 cubin 모듈(모듈은 프로세스 수명 동안 유지하도록 누수시킨다).
pub(crate) struct KMod<'d> {
    module: &'d CudaModule<'d>,
    funcs: RefCell<HashMap<&'static str, CudaFunc<'d, 'd>>>,
}

impl<'d> KMod<'d> {
    pub(crate) fn load(driver: &'d CudaDriver, stem: &str) -> Result<Self, String> {
        let image = embedded_cubin(stem)
            .ok_or_else(|| format!("내장 cubin `{stem}`이 없다(mock 빌드: nvcc 필요 또는 DS_CUBIN_DIR 지정)"))?;
        let module = driver.module_load_data(image).map_err(|e| format!("cubin {stem} 로드 실패: {e}"))?;
        let module: &'d CudaModule<'d> = Box::leak(Box::new(module));
        Ok(Self { module, funcs: RefCell::new(HashMap::new()) })
    }

    pub(crate) unsafe fn launch(
        &self,
        name: &'static str,
        grid: [u32; 3],
        block: u32,
        smem: u32,
        stream: &CudaStream<'_>,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        let mut m = self.funcs.borrow_mut();
        if !m.contains_key(name) {
            let f = self.module.function(name).map_err(|e| format!("{name} 조회 실패: {e}"))?;
            m.insert(name, f);
        }
        m[name]
            .launch_raw(grid, [block, 1, 1], smem, stream, params.as_mut_ptr(), std::ptr::null_mut())
            .map_err(|e| format!("{name} launch 실패: {e}"))
    }
}

/// 이름 문자열을 한 번만 누수시켜 `&'static str`로 돌려준다.
pub(crate) fn intern(cache: &RefCell<HashMap<String, &'static str>>, s: String) -> &'static str {
    let mut c = cache.borrow_mut();
    if let Some(v) = c.get(&s) {
        return v;
    }
    let leaked: &'static str = Box::leak(s.clone().into_boxed_str());
    c.insert(s, leaked);
    leaked
}

/// 디바이스 버퍼 묶음(주소는 `u64`).
pub(crate) struct Bufs {
    pub(crate) res: u64,
    /// HC front 커널 핑퐁용 두 번째 잔차 버퍼(블록 0만 쓰고 나머지 블록은 res_in을 읽으므로 인플레이스 불가).
    pub(crate) res_b: u64,
    pub(crate) xn: u64,
    pub(crate) xr: u64,
    pub(crate) inj_a: u64,
    pub(crate) inj_m: u64,
    pub(crate) lo: u64,
    pub(crate) lo2: u64,
    pub(crate) gate_rot: u64,
    pub(crate) blk_in: u64,
    pub(crate) xrot: u64,
    pub(crate) qkv: u64,
    pub(crate) zbuf: u64,
    pub(crate) gated: u64,
    pub(crate) gated_rot: u64,
    pub(crate) mixer_rot: u64,
    pub(crate) blk_attn: u64,
    pub(crate) kraw: u64,
    pub(crate) vraw: u64,
    pub(crate) qrot: u64,
    pub(crate) qbuf: u64,
    pub(crate) gbuf: u64,
    pub(crate) attn_out: u64,
    pub(crate) attn_rot: u64,
    pub(crate) router_logits: u64,
    pub(crate) counter: u64,
    pub(crate) top_ids: u64,
    pub(crate) top_w: u64,
    pub(crate) sg: u64,
    pub(crate) y_gu: u64,
    pub(crate) xdn: u64,
    pub(crate) y_dn: u64,
    pub(crate) sh_h: u64,
    pub(crate) y_sh: u64,
    pub(crate) blk_moe: u64,
    pub(crate) emb_rot: u64,
    pub(crate) key_rot: u64,
    pub(crate) val_rot: u64,
    pub(crate) hfin: u64,
    pub(crate) hrot: u64,
    pub(crate) logits: u64,
    pub(crate) part_val: u64,
    pub(crate) part_idx: u64,
    pub(crate) next_tok: u64,
    /// `[emb 2048 f32][ple 2048 f32][meta 4 i32]`
    pub(crate) inbuf: u64,
    pub(crate) dump: u64,
}

/// 시퀀스(슬롯)별 상태 버퍼의 주소 묶음. [`Qwen4Exec::sp`]가 활성 슬롯 주소를, `slot_base`가 슬롯 0(= 종류별 할당 시작)을 준다.
/// 단일 경로(AR·검증창·트리·청크 프리필)는 활성 슬롯만 보고, 배치 AR 커널은 `slot_base + slot × stride`로 행별 슬롯에 접근한다.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SlotPtrs {
    pub(crate) gdn_s: u64,
    pub(crate) gdn_ring: u64,
    pub(crate) ple_hist: u64,
    pub(crate) kq: u64,
    pub(crate) ks: u64,
    pub(crate) vq: u64,
    pub(crate) vs: u64,
    /// M-RoPE 디코드 위치 오프셋(`i32` 1개, 텍스트=0, 이미지=mrope_delta).
    pub(crate) rope_delta: u64,
    /// QSA 원시 인덱서 키 링 `[na][QSA_IKC_RING][128]` f32(QSA 비활성이면 0).
    pub(crate) idxk: u64,
    /// QSA 블록 키 `[na][ctx/4 + 1][128]` f16(QSA 비활성이면 0).
    pub(crate) blkk: u64,
}

impl SlotPtrs {
    /// 슬롯 0 기준 주소에 슬롯 `s`의 파티션 오프셋을 더한다.
    pub(crate) fn at(&self, l: &SlotLayout, s: usize) -> Result<Self, String> {
        let off = |b: SlotBuf, base: u64| -> Result<u64, String> {
            if base == 0 { return Ok(0); }
            Ok(base + l.range(b, s)?.0 as u64)
        };
        Ok(Self {
            gdn_s: off(SlotBuf::GdnS, self.gdn_s)?,
            gdn_ring: off(SlotBuf::GdnRing, self.gdn_ring)?,
            ple_hist: off(SlotBuf::PleHist, self.ple_hist)?,
            kq: off(SlotBuf::Kq, self.kq)?,
            ks: off(SlotBuf::Ks, self.ks)?,
            vq: off(SlotBuf::Vq, self.vq)?,
            vs: off(SlotBuf::Vs, self.vs)?,
            rope_delta: off(SlotBuf::RopeDelta, self.rope_delta)?,
            idxk: off(SlotBuf::QsaIdxk, self.idxk)?,
            blkk: off(SlotBuf::QsaBlkk, self.blkk)?,
        })
    }
}

/// FullAttn 층 1개의 KV 커널 인자: VRAM Near 주소 + Far Pinned RAM 가상 기저(Far 0이면 0).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct KvLayer {
    pub(crate) kq: u64,
    pub(crate) ks: u64,
    pub(crate) vq: u64,
    pub(crate) vs: u64,
    pub(crate) kqf: u64,
    pub(crate) ksf: u64,
    pub(crate) vqf: u64,
    pub(crate) vsf: u64,
}

/// 비활성 슬롯이 보관하는 캡처 그래프(슬롯 전환 시 활성 캐시와 맞바꾼다 → 재캡처 0).
#[derive(Default)]
pub(crate) struct SlotGraphs<'d> {
    ar: Option<CudaGraphExec<'d>>,
    v8: HashMap<usize, CudaGraphExec<'d>>,
}

pub(crate) const INBUF_BYTES: usize = (D + PLE_DIM) * 4 + 16;
pub(crate) const OFF_PLE: u64 = (D * 4) as u64;
pub(crate) const OFF_META: u64 = ((D + PLE_DIM) * 4) as u64;
/// GDN conv 링 슬롯 수(위치 & 15): M≤8 검증창 + 롤백용 과거 3슬롯.
pub(crate) const GDN_RING_SLOTS: usize = 16;
/// PLE conv 히스토리 슬롯 수(위치 & 31): 과거 9토큰 + M≤8 검증창.
pub(crate) const PLE_HIST_SLOTS: usize = 32;
pub(crate) const DUMP_SLOTS: usize = N_LAYERS + 2;
pub(crate) const PIN_RING: usize = 8;
/// `CU_EVENT_DISABLE_TIMING`
pub(crate) const CU_EVENT_DISABLE_TIMING: u32 = 2;

/// 실행 모드(캡처·이거 공통).
#[derive(Clone, Copy, Debug)]
struct Mode {
    /// true: combine을 다음 HC 커널에 융합(실전). false: 층마다 combine 후 잔차 덤프(검증용).
    fused_combine: bool,
    /// 디버그: `(층, 단계)` 직후 중단(1 = attn HC, 2 = 토큰믹서, 3 = mlp HC, 4 = MoE). `fused_combine=false`와 함께 쓴다.
    stop: Option<(usize, u32)>,
}

/// 지연 combine 대기 항목: 블록 출력(`osign != 0`이면 회전 기저 출력)과 inject 4개.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pend {
    pub(crate) blk: u64,
    pub(crate) inj: u64,
    pub(crate) osign: u64,
}

/// 한 번 생성 실행의 결과.
#[derive(Debug, Default)]
pub struct GenOut {
    /// 생성된 토큰(프롬프트 제외).
    pub tokens: Vec<u32>,
    /// 마지막 프롬프트 토큰 위치의 로짓(KO-Gate 적용 후, 정확도 대조용).
    pub first_logits: Vec<f32>,
    /// 프롬프트 처리 시간(초).
    pub prefill_s: f64,
    /// 생성 구간 시간(초)과 토큰 수.
    pub decode_s: f64,
}

pub struct Qwen4Exec<'d> {
    pub(crate) drv: &'d CudaDriver,
    pub(crate) w: &'d Qwen4Weights<'d>,
    pub(crate) stream: CudaStream<'d>,
    /// 공유 전문가를 라우티드 경로와 병렬로 돌리는 보조 스트림(캡처 시 그래프 분기).
    pub(crate) side: CudaStream<'d>,
    pub(crate) ev_fork: CudaEvent<'d>,
    pub(crate) ev_join: CudaEvent<'d>,
    pub(crate) fq2: Option<crate::qwen4_fitq2::Fitq2Exec<'d>>,
    /// 마지막 AR 스텝이 검증창(M=1) 경로로 실행됐는지 — 결과 버퍼(`v8.b` vs `b`) 선택 기준.
    pub(crate) ar_v8: Cell<bool>,
    pub(crate) fit: KMod<'d>,
    pub(crate) lay: KMod<'d>,
    pub(crate) names: RefCell<HashMap<String, &'static str>>,
    pub(crate) keep: Vec<DeviceBuf<'d>>,
    pub(crate) b: Bufs,
    /// 입력 핀드 버퍼 링(이전 비동기 복사가 끝나기 전에 덮어쓰지 않도록 이벤트로 보호).
    pub(crate) pinned: RefCell<Vec<PinnedBuf<'d>>>,
    pub(crate) pin_events: Vec<CudaEvent<'d>>,
    pub(crate) pin_ring: Cell<usize>,
    pub(crate) pin_used: Vec<Cell<bool>>,
    pub(crate) pinned_out: RefCell<PinnedBuf<'d>>,
    pub(crate) cfg: ExecConfig,
    /// 현재 잔차가 들어 있는 버퍼(0 = res, 1 = res_b).
    pub(crate) res_cur: Cell<usize>,
    pub(crate) alpha: Cell<f32>,
    pub(crate) graph: RefCell<Option<CudaGraphExec<'d>>>,
    pub(crate) ple_hash: Option<PleHash>,
    pub(crate) ple_rows_per_shard: usize,
    pub(crate) gdn_index: Vec<Option<usize>>,
    pub(crate) attn_index: Vec<Option<usize>>,
    /// 검증창(M=1..8) 전용 상태(스크래치·GDN 롤백 캐시·그래프).
    pub(crate) v8: crate::qwen4_verify::VerifyState<'d>,
    /// Phase B: M≤16 확률-최적 트리 검증창 상태(첫 호출 시 lazy-init).
    pub(crate) t16: RefCell<Option<crate::qwen4_tree::TreeState<'d>>>,
    /// Q1 GPU 상위-K 로짓 추출·페널티 스크래치.
    pub(crate) smp: crate::qwen4_sampling::SamplingScratch<'d>,
    /// QSA 인덱서 상태(`max_ctx > 2051`일 때만).
    pub(crate) qsa: Option<crate::qwen4_qsa::QsaState<'d>>,
    /// 호스트 입력(임베딩·PLE) 준비에 쓴 누적 시간(초).
    pub host_prep_s: Cell<f64>,
    /// 디코드 입력 행(임베딩·PLE) 병렬 조회용 고정 스레드풀(콜드 PLE 폴트 지연을 큐 깊이만큼 겹친다).
    pub(crate) host_pool: crate::host_pool::HostPool,
    /// 슬롯 파티션 레이아웃(`n_slots == 1`이면 기존 단일 할당과 동일).
    pub(crate) slots: SlotLayout,
    /// 슬롯 0 주소(= 종류별 할당 시작). 배치 커널 인자.
    pub(crate) slot_base: SlotPtrs,
    /// 활성 슬롯 주소(단일 경로가 읽는다).
    sp: Cell<SlotPtrs>,
    active_slot: Cell<usize>,
    /// 비활성 슬롯의 캡처 그래프 보관소(`[n_slots]`, 활성 슬롯 칸은 비어 있다).
    slot_graphs: RefCell<Vec<SlotGraphs<'d>>>,
    /// 배치 AR(M=B≤4) 상태(`n_slots > 1`일 때만).
    pub(crate) bst: Option<crate::qwen4_batch::BatchState<'d>>,
    /// Far Pinned RAM KV 아레나(`[n_slots][Kq|Ks|Vq|Vs]`, DEVICEMAP·UVA 주소 = 호스트 주소). Far 0이면 None.
    far: Option<PinnedBuf<'d>>,
}

/// O(1) GPU Prefix 스냅샷 버퍼(방안 ③: GDN S 60M + GDN ring 15M + PLE hist 1M + 선택 드래프터 링 40M = 116 MiB).
pub struct PrefixStateBuf<'d> {
    gdn_s: DeviceBuf<'d>,
    gdn_ring: DeviceBuf<'d>,
    ple_hist: DeviceBuf<'d>,
    dr_rk: Option<DeviceBuf<'d>>,
    dr_rv: Option<DeviceBuf<'d>>,
    pub total_bytes: usize,
}

pub(crate) fn dev_alloc<'d>(drv: &'d CudaDriver, keep: &mut Vec<DeviceBuf<'d>>, bytes: usize) -> Result<u64, String> {
    let b = drv.mem_alloc(bytes.max(16)).map_err(|e| format!("VRAM {bytes} B 할당 실패: {e}"))?;
    let p = b.as_raw();
    keep.push(b);
    Ok(p)
}

pub(crate) fn zero_fill(drv: &CudaDriver, st: &CudaStream<'_>, ptr: u64, bytes: usize) -> Result<(), String> {
    const CH: usize = 16 << 20;
    let zeros = vec![0u8; CH.min(bytes.max(1))];
    let mut off = 0usize;
    while off < bytes {
        let n = zeros.len().min(bytes - off);
        drv.memcpy_h2d_async_at(ptr + off as u64, &zeros[..n], st).map_err(|e| e.to_string())?;
        st.synchronize().map_err(|e| e.to_string())?;
        off += n;
    }
    Ok(())
}

/// f32 슬라이스를 리틀엔디언 바이트 슬라이스에 고속 복사한다(리틀엔디언 호스트는 memcpy 1회).
#[inline]
pub(crate) fn copy_f32_le(src: &[f32], dst: &mut [u8]) {
    debug_assert_eq!(src.len() * 4, dst.len());
    #[cfg(target_endian = "little")]
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr() as *const u8, dst.as_mut_ptr(), dst.len());
    }
    #[cfg(not(target_endian = "little"))]
    for (c, x) in dst.chunks_exact_mut(4).zip(src.iter()) {
        c.copy_from_slice(&x.to_le_bytes());
    }
}

/// 위치 `pos`의 토큰 임베딩(`D`)·PLE n-gram 임베딩(`PLE_DIM`)을 0-alloc으로 `emb_dst`/`ple_dst`에 기록한다.
#[inline]
pub(crate) fn token_inputs_into(
    host: &crate::qwen4_weights::Qwen4HostTables,
    ple_hash: &PleHash,
    ple_rows_per_shard: usize,
    tokens: &[u32],
    pos: usize,
    emb_dst: &mut [f32; D],
    ple_dst: &mut [f32; PLE_DIM],
) -> Result<(), String> {
    host.embed_into(tokens[pos] as usize, emb_dst)?;
    let rows = qwen4_ple_rows(ple_hash, tokens, pos);
    let mut off = 0usize;
    for r in rows {
        let (shard, lo) = (r / ple_rows_per_shard, r % ple_rows_per_shard);
        let d = host.ple_shard_into(shard, lo, &mut ple_dst[off..])?;
        off += d;
    }
    if off != PLE_DIM {
        return Err(format!("입력 PLE 길이 오류 {off} != {PLE_DIM}"));
    }
    Ok(())
}

/// 위치 `pos`의 토큰 임베딩·PLE n-gram 임베딩을 조회한다(공유 참조 전용 → 스레드 병렬 호출 안전).
#[allow(dead_code)]
pub(crate) fn token_inputs_at(
    host: &crate::qwen4_weights::Qwen4HostTables,
    ple_hash: &PleHash,
    ple_rows_per_shard: usize,
    tokens: &[u32],
    pos: usize,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let mut emb = [0f32; D];
    let mut ple = [0f32; PLE_DIM];
    token_inputs_into(host, ple_hash, ple_rows_per_shard, tokens, pos, &mut emb, &mut ple)?;
    Ok((emb.to_vec(), ple.to_vec()))
}

impl<'d> Qwen4Exec<'d> {
    pub fn new(drv: &'d CudaDriver, w: &'d Qwen4Weights<'d>, cfg: ExecConfig) -> Result<Self, String> {
        Self::new_slots(drv, w, cfg, 1)
    }

    /// `n_slots`(1..=4)개 시퀀스 슬롯의 상태 버퍼를 고정 파티션으로 할당한다(`cfg.max_ctx` = 슬롯당 컨텍스트).
    /// `n_slots == 1`이면 [`Self::new`]와 같다(할당 바이트·실행 경로 동일).
    pub fn new_slots(drv: &'d CudaDriver, w: &'d Qwen4Weights<'d>, cfg: ExecConfig, n_slots: usize) -> Result<Self, String> {
        let near = cfg.max_ctx;
        Self::new_slots_far(drv, w, cfg, n_slots, near)
    }

    /// [`Self::new_slots`] + Far Pinned RAM KV: 위치 `< near_cap`만 VRAM, `near_cap..max_ctx`는 슬롯별 Pinned RAM(Zero-Copy).
    /// `near_cap == cfg.max_ctx`면 [`Self::new_slots`]와 같다(Far 0, 기존 커널·할당 그대로).
    pub fn new_slots_far(
        drv: &'d CudaDriver,
        w: &'d Qwen4Weights<'d>,
        cfg: ExecConfig,
        n_slots: usize,
        near_cap: usize,
    ) -> Result<Self, String> {
        if w.stage.layers.len() != N_LAYERS && n_slots != 1 {
            return Err("Qwen4 PP는 단일 슬롯 전용이다".into());
        }
        let stream = drv.stream_create(CU_STREAM_NON_BLOCKING).map_err(|e| e.to_string())?;
        let side = drv.stream_create(CU_STREAM_NON_BLOCKING).map_err(|e| e.to_string())?;
        let ev_fork = drv.event_create(CU_EVENT_DISABLE_TIMING).map_err(|e| e.to_string())?;
        let ev_join = drv.event_create(CU_EVENT_DISABLE_TIMING).map_err(|e| e.to_string())?;
        let fit = KMod::load(drv, QWEN4_CUBIN_STEM)?;
        let lay = KMod::load(drv, QWEN4_LAYERS_STEM)?;
        let (ple_hash, rows) = if w.stage.load_ple {
            let ple = w.ple.as_ref().ok_or("PLE 가중치가 없다")?;
            if ple.layer != 1 {
                return Err(format!("PLE 층이 1이 아니다: {}", ple.layer));
            }
            let shard0 = format!("model.language_model.layers.{}.ple.ple_embedding.ngram_embedding.shard_0.weight", ple.layer);
            let rows = w.host.tables.get(&shard0).ok_or("PLE shard_0 호스트 테이블이 없다")?.rows;
            let ple_hash = PleHash {
                eos: 248044,
                ngram: 3,
                heads_per_ngram: 8,
                multipliers: ple.layer_multipliers.clone(),
                offsets: ple.ngram_heads_offsets.clone(),
                vocab_sizes: ple.ngram_heads_vocab_sizes.clone(),
            };
            (Some(ple_hash), rows)
        } else {
            (None, 0)
        };

        let mut keep: Vec<DeviceBuf<'d>> = Vec::new();
        let mut a = |bytes: usize| dev_alloc(drv, &mut keep, bytes);
        let f = |n: usize| n * 4;
        if w.layers.len() != w.stage.layers.len() || w.stage.layers.end > N_LAYERS
            || (w.fitq_version == 1 && w.layers.len() != N_LAYERS) {
            return Err(format!("Qwen4 층 범위 불일치: {:?}", w.stage.layers));
        }
        let slots = w.stage.layout(n_slots, cfg.max_ctx, cfg.kv_fp16, near_cap)?;
        let ng = slots.ng;
        let mut gdn_index = vec![None; w.layers.len()];
        let mut attn_index = vec![None; w.layers.len()];
        for (i, layer) in w.layers.iter().enumerate() {
            let (full, local) = w.stage.local_index(w.stage.layers.start + i);
            if layer.index != w.stage.layers.start + i || full != matches!(layer.mixer, Qwen4Mixer::Full(_)) {
                return Err(format!("Qwen4 층 {} GDN/FullAttn 순서 불일치", layer.index));
            }
            if full {
                attn_index[i] = Some(local);
            } else {
                gdn_index[i] = Some(local);
            }
        }
        let far = match slots.far_alloc_bytes() {
            0 => None,
            n => Some(
                drv.mem_host_alloc_with_flags(n, CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP)
                    .map_err(|e| format!("Far Pinned RAM KV {n} B 할당 실패: {e}"))?,
            ),
        };
        let b = Bufs {
            res: a(f(WIDE))?,
            res_b: a(f(WIDE))?,
            xn: a(f(WIDE))?,
            xr: a(f(WIDE))?,
            inj_a: a(16)?,
            inj_m: a(16)?,
            lo: a(f(256))?,
            lo2: a(f(256))?,
            gate_rot: a(f(WIDE))?,
            blk_in: a(f(D))?,
            xrot: a(f(D))?,
            qkv: a(f(WIDE))?,
            zbuf: a(f(4096))?,
            gated: a(f(4096))?,
            gated_rot: a(f(4096))?,
            mixer_rot: a(f(D))?,
            blk_attn: a(f(D))?,
            kraw: a(f(512))?,
            vraw: a(f(512))?,
            qrot: a(f(WIDE))?,
            qbuf: a(f(4096))?,
            gbuf: a(f(4096))?,
            attn_out: a(f(4096))?,
            attn_rot: a(f(4096))?,
            router_logits: a(f(QWEN4_NUM_EXPERTS))?,
            counter: a(16)?,
            top_ids: a(32)?,
            top_w: a(32)?,
            sg: a(16)?,
            y_gu: a(f(8 * 1024))?,
            xdn: a(f(8 * 512))?,
            y_dn: a(f(8 * 2048))?,
            sh_h: a(f(512))?,
            y_sh: a(f(D))?,
            blk_moe: a(f(D))?,
            emb_rot: if slots.has_ple { a(f(PLE_DIM))? } else { 0 },
            key_rot: if slots.has_ple { a(f(WIDE))? } else { 0 },
            val_rot: if slots.has_ple { a(f(D))? } else { 0 },
            hfin: a(f(D))?,
            hrot: a(f(D))?,
            logits: a(f(VOCAB))?,
            part_val: a(f(256))?,
            part_idx: a(f(256))?,
            next_tok: a(16)?,
            inbuf: if slots.has_ple { a(INBUF_BYTES)? } else { 0 },
            dump: a(f(DUMP_SLOTS * WIDE))?,
        };
        let mut sa = |buf: SlotBuf| match slots.alloc_bytes(buf) {
            0 => Ok(0),
            bytes => dev_alloc(drv, &mut keep, bytes),
        };
        let mut slot_base = SlotPtrs {
            gdn_s: sa(SlotBuf::GdnS)?,
            gdn_ring: sa(SlotBuf::GdnRing)?,
            kq: sa(SlotBuf::Kq)?,
            ks: sa(SlotBuf::Ks)?,
            vq: sa(SlotBuf::Vq)?,
            vs: sa(SlotBuf::Vs)?,
            rope_delta: sa(SlotBuf::RopeDelta)?,
            ple_hist: sa(SlotBuf::PleHist)?,
            idxk: 0,
            blkk: 0,
        };
        let v8 = crate::qwen4_verify::VerifyState::new(drv, &mut keep, ng, slots.has_ple)?;
        let qsa = if slots.na > 0 && slots.qsa() {
            let k = KMod::load(drv, crate::qwen4_qsa::QWEN4_QSA_STEM)?;
            let q = crate::qwen4_qsa::QsaState::new(drv, &mut keep, k, &slots)?;
            (slot_base.idxk, slot_base.blkk) = (q.idxk, q.blkk);
            Some(q)
        } else {
            None
        };
        let bst = if n_slots > 1 { Some(crate::qwen4_batch::BatchState::new(drv, &mut keep, n_slots)?) } else { None };
        let smp = crate::qwen4_sampling::SamplingScratch::new(drv, &mut keep, VOCAB)?;
        let mut pinned = Vec::new();
        let mut pin_events = Vec::new();
        for _ in 0..if slots.has_ple { PIN_RING } else { 0 } {
            pinned.push(drv.mem_host_alloc(INBUF_BYTES).map_err(|e| e.to_string())?);
            pin_events.push(drv.event_create(0).map_err(|e| e.to_string())?);
        }
        let pinned_out = drv.mem_host_alloc(16).map_err(|e| e.to_string())?;
        let fq2 = if w.fitq_version == 2 {
            Some(crate::qwen4_fitq2::Fitq2Exec::new(drv, &mut keep)?)
        } else { None };
        let ex = Self {
            fq2,
            ar_v8: Cell::new(false),
            drv,
            w,
            stream,
            side,
            ev_fork,
            ev_join,
            fit,
            lay,
            names: RefCell::new(HashMap::new()),
            keep,
            b,
            pinned: RefCell::new(pinned),
            pin_events,
            pin_ring: Cell::new(0),
            pin_used: (0..PIN_RING).map(|_| Cell::new(false)).collect(),
            pinned_out: RefCell::new(pinned_out),
            alpha: Cell::new(cfg.alpha),
            cfg,
            res_cur: Cell::new(0),
            graph: RefCell::new(None),
            ple_hash,
            ple_rows_per_shard: rows,
            gdn_index,
            attn_index,
            v8,
            t16: RefCell::new(None),
            smp,
            qsa,
            host_prep_s: Cell::new(0.0),
            host_pool: crate::host_pool::HostPool::new(if w.stage.load_embed {
                crate::host_pool::decode_queue_depth() - 1
            } else { 0 }),
            slots,
            slot_base,
            sp: Cell::new(slot_base),
            active_slot: Cell::new(0),
            slot_graphs: RefCell::new((0..n_slots).map(|_| SlotGraphs::default()).collect()),
            bst,
            far,
        };
        for s in 1..n_slots {
            ex.reset_slot(s)?;
        }
        ex.reset()?;
        Ok(ex)
    }

    /// O(1) GPU Prefix 스냅샷 슬롯 1개를 VRAM에 할당한다(약 76 MiB, 드래프터 포함 시 116 MiB).
    pub fn alloc_prefix_buf(&self, dr: Option<&crate::qwen4_dflash::Qwen4Drafter<'_, 'd>>) -> Result<PrefixStateBuf<'d>, String> {
        if self.w.stage.layers.len() != N_LAYERS {
            return Err("Qwen4 PP는 Prefix 캐시를 지원하지 않는다".into());
        }
        let ng = self.gdn_index.iter().flatten().count();
        let sz_s = ng * 32 * 16384 * 4;
        let sz_r = ng * GDN_RING_SLOTS * WIDE * 4;
        let sz_p = PLE_HIST_SLOTS * WIDE * 4;
        let gdn_s = self.drv.mem_alloc(sz_s).map_err(|e| format!("prefix gdn_s 할당 실패: {e}"))?;
        let gdn_ring = self.drv.mem_alloc(sz_r).map_err(|e| format!("prefix gdn_ring 할당 실패: {e}"))?;
        let ple_hist = self.drv.mem_alloc(sz_p).map_err(|e| format!("prefix ple_hist 할당 실패: {e}"))?;
        let (dr_rk, dr_rv, dr_b) = if let Some(d) = dr {
            let rb = d.ring_bytes();
            let rk = self.drv.mem_alloc(rb).map_err(|e| format!("prefix dr_rk 할당 실패: {e}"))?;
            let rv = self.drv.mem_alloc(rb).map_err(|e| format!("prefix dr_rv 할당 실패: {e}"))?;
            (Some(rk), Some(rv), rb * 2)
        } else {
            (None, None, 0)
        };
        Ok(PrefixStateBuf { gdn_s, gdn_ring, ple_hist, dr_rk, dr_rv, total_bytes: sz_s + sz_r + sz_p + dr_b })
    }

    /// 현재 시점의 재귀 상태(GDN S/ring + PLE hist + 드래프터 링)를 GPU D2D로 스냅샷에 저장한다(~0.14 ms).
    pub fn save_prefix_state(&self, dst: &PrefixStateBuf<'d>, dr: Option<&crate::qwen4_dflash::Qwen4Drafter<'_, 'd>>) -> Result<(), String> {
        let st = &self.stream;
        self.drv.memcpy_dtod_async_at(dst.gdn_s.as_raw(), self.sp().gdn_s, dst.gdn_s.len(), st).map_err(|e| e.to_string())?;
        self.drv.memcpy_dtod_async_at(dst.gdn_ring.as_raw(), self.sp().gdn_ring, dst.gdn_ring.len(), st).map_err(|e| e.to_string())?;
        self.drv.memcpy_dtod_async_at(dst.ple_hist.as_raw(), self.sp().ple_hist, dst.ple_hist.len(), st).map_err(|e| e.to_string())?;
        if let (Some(d), Some(rk), Some(rv)) = (dr, &dst.dr_rk, &dst.dr_rv) {
            let (sk, sv) = d.ring_ptrs();
            self.drv.memcpy_dtod_async_at(rk.as_raw(), sk, rk.len(), st).map_err(|e| e.to_string())?;
            self.drv.memcpy_dtod_async_at(rv.as_raw(), sv, rv.len(), st).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// 저장된 스냅샷을 GPU D2D로 복원한다(KV·QSA blkk는 위치 0..chk-1에 이미 상주, ~0.14 ms).
    pub fn restore_prefix_state(&self, src: &PrefixStateBuf<'d>, dr: Option<&crate::qwen4_dflash::Qwen4Drafter<'_, 'd>>) -> Result<(), String> {
        let st = &self.stream;
        let sp = self.sp();
        self.drv.memcpy_dtod_async_at(sp.gdn_s, src.gdn_s.as_raw(), src.gdn_s.len(), st).map_err(|e| e.to_string())?;
        self.drv.memcpy_dtod_async_at(sp.gdn_ring, src.gdn_ring.as_raw(), src.gdn_ring.len(), st).map_err(|e| e.to_string())?;
        self.drv.memcpy_dtod_async_at(sp.ple_hist, src.ple_hist.as_raw(), src.ple_hist.len(), st).map_err(|e| e.to_string())?;
        if let (Some(d), Some(rk), Some(rv)) = (dr, &src.dr_rk, &src.dr_rv) {
            let (dk, dv) = d.ring_ptrs();
            self.drv.memcpy_dtod_async_at(dk, rk.as_raw(), rk.len(), st).map_err(|e| e.to_string())?;
            self.drv.memcpy_dtod_async_at(dv, rv.as_raw(), rv.len(), st).map_err(|e| e.to_string())?;
        }
        self.reset_verify()?;
        Ok(())
    }

    /// 총 상태/스크래치 VRAM(가중치 제외) 바이트.
    pub fn state_bytes(&self) -> usize {
        self.keep.iter().map(|b| b.len()).sum()
    }

    /// 새 시퀀스 시작(활성 슬롯): GDN 상태·conv 링·PLE 히스토리·라우터 카운터를 0으로 되돌린다(KV는 pos 기반이라 불필요).
    pub fn reset(&self) -> Result<(), String> {
        let b = &self.b;
        let sp = self.sp();
        let ng = self.gdn_index.iter().flatten().count();
        zero_fill(self.drv, &self.stream, sp.gdn_s, ng * 32 * 16384 * 4)?;
        zero_fill(self.drv, &self.stream, sp.gdn_ring, ng * GDN_RING_SLOTS * WIDE * 4)?;
        zero_fill(self.drv, &self.stream, sp.ple_hist, self.slots.bytes(SlotBuf::PleHist))?;
        zero_fill(self.drv, &self.stream, b.counter, 16)?;
        zero_fill(self.drv, &self.stream, sp.rope_delta, 16)?;
        if let Some(fq) = &self.fq2 {
            zero_fill(self.drv, &self.stream, fq.hc_cnt, 64)?;
        }
        self.reset_verify()?;
        Ok(())
    }

    /// 슬롯 `s`의 시퀀스 상태(GDN S·링, PLE 히스토리, M-RoPE 델타)만 0으로 되돌린다. 다른 슬롯·공유 스크래치는 무접촉.
    /// KV·QSA 키는 위치 인덱스라 지울 필요가 없다(새 시퀀스는 위치 0부터 덮어쓴다).
    pub fn reset_slot(&self, s: usize) -> Result<(), String> {
        let p = self.slot_base.at(&self.slots, s)?;
        let l = &self.slots;
        zero_fill(self.drv, &self.stream, p.gdn_s, l.bytes(SlotBuf::GdnS))?;
        zero_fill(self.drv, &self.stream, p.gdn_ring, l.bytes(SlotBuf::GdnRing))?;
        zero_fill(self.drv, &self.stream, p.ple_hist, l.bytes(SlotBuf::PleHist))?;
        zero_fill(self.drv, &self.stream, p.rope_delta, l.bytes(SlotBuf::RopeDelta))
    }

    /// 활성 슬롯 주소(단일 경로 전용).
    #[inline]
    pub(crate) fn sp(&self) -> SlotPtrs {
        self.sp.get()
    }

    /// 슬롯 수(`DS_MAX_RUNNING`).
    pub fn n_slots(&self) -> usize {
        self.slots.n_slots
    }

    /// 슬롯 파티션 레이아웃(Near/Far 경계 포함).
    pub fn slot_layout(&self) -> SlotLayout {
        self.slots
    }

    /// Far Pinned RAM KV 활성(`near_cap < max_ctx`).
    pub fn far_on(&self) -> bool {
        self.far.is_some()
    }

    /// FullAttn 층 `ai`의 KV 인자. `sp`/`slot`은 같은 슬롯(활성 슬롯 또는 배치 커널용 슬롯 0)이어야 한다.
    /// Near 층 간격 = `near_cap`(Far 0이면 `max_ctx`와 같아 기존 산식 그대로).
    pub(crate) fn kv_layer(&self, sp: &SlotPtrs, slot: usize, ai: usize) -> KvLayer {
        let l = &self.slots;
        let kvb = if self.cfg.kv_fp16 { 2 } else { 1 };
        let kvo = (ai * l.near_cap * KV_TOK_BYTES * kvb) as u64;
        let so = (ai * l.near_cap * KV_SCALE_BYTES) as u64;
        let fv = |p| match &self.far {
            Some(f) => l.far_virtual(f.as_ptr() as u64 + (slot * l.far_stride()) as u64, ai, p),
            None => 0,
        };
        KvLayer {
            kq: sp.kq + kvo,
            ks: sp.ks + so,
            vq: sp.vq + kvo,
            vs: sp.vs + so,
            kqf: fv(FarPart::Kq),
            ksf: fv(FarPart::Ks),
            vqf: fv(FarPart::Vq),
            vsf: fv(FarPart::Vs),
        }
    }

    /// 활성 슬롯(단일 경로)의 층 `ai` KV 인자.
    pub(crate) fn kv_active(&self, ai: usize) -> KvLayer {
        self.kv_layer(&self.sp(), self.active_slot(), ai)
    }

    /// 배치 커널용(슬롯 0 기준) 층 `ai` KV 인자. 슬롯 s = + s × stride(Near) / + s × far_stride(Far).
    pub(crate) fn kv_slot0(&self, ai: usize) -> KvLayer {
        self.kv_layer(&self.slot_base, 0, ai)
    }

    /// 슬롯 `s`의 공유 Prefix 스냅샷 세그먼트 `(디바이스 주소, 바이트)`([`SlotLayout::prefix_segments`]).
    pub fn slot_prefix_segments(&self, s: usize, len: usize) -> Result<Vec<(u64, usize)>, String> {
        let b = &self.slot_base;
        self.slots
            .prefix_segments(s, len)?
            .into_iter()
            .map(|(k, off, n)| {
                let base = match k {
                    SlotBuf::GdnS => b.gdn_s,
                    SlotBuf::GdnRing => b.gdn_ring,
                    SlotBuf::PleHist => b.ple_hist,
                    SlotBuf::Kq => b.kq,
                    SlotBuf::Ks => b.ks,
                    SlotBuf::Vq => b.vq,
                    SlotBuf::Vs => b.vs,
                    SlotBuf::RopeDelta => b.rope_delta,
                    SlotBuf::QsaIdxk => b.idxk,
                    SlotBuf::QsaBlkk => b.blkk,
                };
                if base == 0 {
                    return Err(format!("{k:?} 버퍼 없음"));
                }
                Ok((base + off as u64, n))
            })
            .collect()
    }

    /// 공유 Prefix 스냅샷 바이트(= 116 MiB 고정 상태 + `len × 11,520`).
    pub fn slot_prefix_bytes(&self, len: usize) -> Result<usize, String> {
        Ok(self.slots.prefix_segments(0, len)?.iter().map(|x| x.2).sum())
    }

    /// 슬롯 `s`의 `[0, len)` 상태를 연속 버퍼 `buf`(≥ [`Self::slot_prefix_bytes`])로 D2D 비동기 저장(실행 스트림).
    pub fn save_slot_prefix(&self, s: usize, buf: u64, len: usize) -> Result<(), String> {
        self.copy_segments(buf, &self.slot_prefix_segments(s, len)?, false)
    }

    /// 버퍼 `buf`의 스냅샷을 슬롯 `s`에 D2D 비동기 복원하고 검증창 카운터를 초기화한다(단독 Prefix 복원과 같은 계약).
    pub fn restore_slot_prefix(&self, s: usize, buf: u64, len: usize) -> Result<(), String> {
        self.copy_segments(buf, &self.slot_prefix_segments(s, len)?, true)?;
        self.reset_verify()
    }

    fn copy_segments(&self, buf: u64, segs: &[(u64, usize)], restore: bool) -> Result<(), String> {
        let mut at = buf;
        for &(ptr, n) in segs {
            let (dst, src) = if restore { (ptr, at) } else { (at, ptr) };
            self.drv.memcpy_dtod_async_at(dst, src, n, &self.stream).map_err(|e| e.to_string())?;
            at += n as u64;
        }
        Ok(())
    }

    /// 현재 활성 슬롯(단일 경로 AR·Spec·청크 프리필의 대상).
    pub fn active_slot(&self) -> usize {
        self.active_slot.get()
    }

    /// 단일 경로(AR·검증창·트리·청크 프리필·Prefix 스냅샷)의 대상 슬롯을 바꾼다. 같은 슬롯이면 no-op.
    /// 상태 주소를 교체하고 캡처 그래프 캐시를 슬롯별 보관소와 맞바꾼다(재캡처 0). 트리 그래프는 폐기(lazy 재캡처).
    /// 드래프터 컨텍스트는 슬롯별이 아니다 → 호출자가 B=1 복귀 계약(`ctx_pending` 재동기화)을 책임진다.
    pub fn select_slot(&self, s: usize) -> Result<(), String> {
        let cur = self.active_slot.get();
        if s == cur {
            return Ok(());
        }
        let next = self.slot_base.at(&self.slots, s)?;
        let mut store = self.slot_graphs.borrow_mut();
        store[cur].ar = self.graph.borrow_mut().take();
        store[cur].v8 = self.v8.take_graphs();
        *self.graph.borrow_mut() = store[s].ar.take();
        self.v8.put_graphs(std::mem::take(&mut store[s].v8));
        if let Some(t) = self.t16.borrow().as_ref() {
            t.clear_graphs();
        }
        self.sp.set(next);
        self.active_slot.set(s);
        Ok(())
    }

    /// 모든 슬롯 보관 그래프·배치 그래프를 폐기한다(α·탭 등 그래프에 구운 설정 변경 시).
    pub(crate) fn clear_stored_graphs(&self) {
        for g in self.slot_graphs.borrow_mut().iter_mut() {
            *g = SlotGraphs::default();
        }
        if let Some(bs) = &self.bst {
            bs.clear_graphs();
        }
    }

    /// M-RoPE 디코드 위치 오프셋을 설정한다(텍스트=0, 이미지=mrope_delta; 그래프 무효화 불필요).
    pub fn set_mrope_delta(&self, delta: i32) -> Result<(), String> {
        let bytes = delta.to_le_bytes();
        self.drv
            .memcpy_h2d_async_at(self.sp().rope_delta, &bytes, &self.stream)
            .map_err(|e| e.to_string())?;
        self.stream.synchronize().map_err(|e| e.to_string())
    }

    /// 실행기 메인 CUDA 스트림 참조(Zero-VRAM 비전 스트리밍 공유용).
    pub fn stream(&self) -> &CudaStream<'d> {
        &self.stream
    }

    /// KO-Gate α를 바꾼다(그래프는 α를 커널 인자로 굽기 때문에 무효화한다).
    pub fn set_alpha(&self, alpha: f32) {
        if self.alpha.get() != alpha {
            self.alpha.set(alpha);
            *self.graph.borrow_mut() = None;
            self.v8.clear_graphs(); // 검증창 그래프도 α를 커널 인자로 굽는다(미무효화 시 AR과 KO-Gate 적용이 달라진다)
            if let Some(t) = self.t16.borrow().as_ref() {
                t.clear_graphs();
            }
            self.clear_stored_graphs();
        }
    }

    // ───────────────────────────── 호스트 입력 ─────────────────────────────

    pub(crate) fn ple_hash(&self) -> Result<&PleHash, String> {
        self.ple_hash.as_ref().ok_or_else(|| "Qwen4 두 번째 PP 구간은 토큰 입력을 받지 않는다".into())
    }

    /// 위치 `pos`(= `tokens.len()-1` 또는 임의 위치)의 임베딩 행·PLE n-gram 임베딩을 0-alloc으로 채운다.
    #[inline]
    pub(crate) fn token_inputs_into(
        &self,
        tokens: &[u32],
        pos: usize,
        emb_dst: &mut [f32; D],
        ple_dst: &mut [f32; PLE_DIM],
    ) -> Result<(), String> {
        token_inputs_into(&self.w.host, self.ple_hash()?, self.ple_rows_per_shard, tokens, pos, emb_dst, ple_dst)
    }

    /// 토큰 `tokens[pos..pos+m]`의 임베딩·PLE n-gram 입력을 고정 풀로 **행 단위 병렬** 조회해 `buf`에 LE f32로 쓴다.
    /// 토큰 i의 임베딩은 `buf[i·D·4..]`, PLE는 `buf[ple_off + i·PLE_DIM·4..]`. 값은 직렬 조회와 비트 동일하다
    /// (같은 행 디코드를 같은 위치에 쓸 뿐이며 순서만 다르다). 콜드 PLE에서는 메이저 폴트가 큐 깊이만큼 겹친다.
    pub(crate) fn fill_host_rows(
        &self,
        tokens: &[u32],
        pos: usize,
        m: usize,
        buf: &mut [u8],
        ple_off: usize,
    ) -> Result<(), String> {
        #[derive(Clone, Copy)]
        enum Row {
            Emb(usize),
            Ple(usize, usize),
        }
        let host = &self.w.host;
        let rps = self.ple_rows_per_shard;
        let ph = self.ple_hash()?;
        if m > 8 || m * D * 4 > ple_off || ple_off > buf.len().saturating_sub(m * PLE_DIM * 4) {
            return Err("호스트 입력 버퍼 범위 오류".into());
        }
        // 1) 직렬: 해시로 행 목록과 겹치지 않는 목적지 구간을 정한다(디스크 접근 없음).
        let mut rows: Vec<(Row, usize, usize)> = Vec::with_capacity(m * 17);
        for i in 0..m {
            rows.push((Row::Emb(tokens[pos + i] as usize), i * D * 4, D));
            let mut col = 0usize;
            for r in qwen4_ple_rows(ph, tokens, pos + i) {
                let (shard, lo) = (r / rps, r % rps);
                let d = host.ple_shard_cols(shard).ok_or_else(|| format!("PLE 호스트 샤드 shard_{shard} 없음"))?;
                if d > D || d > PLE_DIM - col {
                    return Err(format!("PLE 행 너비 오류 {d}"));
                }
                rows.push((Row::Ple(shard, lo), ple_off + (i * PLE_DIM + col) * 4, d));
                col += d;
            }
            if col != PLE_DIM {
                return Err(format!("입력 PLE 길이 오류 {col} != {PLE_DIM}"));
            }
        }
        // 2) 병렬: 참여 스레드 수(큐 깊이)로 행을 스트라이드 분배한다.
        let base = buf.as_mut_ptr() as usize;
        let groups = (self.host_pool.workers() + 1).min(rows.len()).max(1);
        let err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
        let task = |g: usize| {
            let mut tmp = [0f32; D];
            for &(row, off, cols) in rows.iter().skip(g).step_by(groups) {
                let r = match row {
                    Row::Emb(t) => host.embed_into(t, &mut tmp),
                    Row::Ple(shard, lo) => host.ple_shard_into(shard, lo, &mut tmp).map(|_| ()),
                };
                match r {
                    // SAFETY: 행마다 [off, off+cols·4) 구간이 서로 겹치지 않고(행 목록 구성) buf 범위 안이며(위 검사),
                    // buf는 `run`이 반환할 때까지 살아 있다.
                    Ok(()) => copy_f32_le(&tmp[..cols], unsafe {
                        std::slice::from_raw_parts_mut((base + off) as *mut u8, cols * 4)
                    }),
                    Err(e) => {
                        err.lock().unwrap_or_else(|p| p.into_inner()).get_or_insert(e);
                    }
                }
            }
        };
        self.host_pool.run(groups, &task)?;
        match err.into_inner().unwrap_or_else(|p| p.into_inner()) {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// 토큰 1개의 입력을 핀드 버퍼(링)에 쓰고 디바이스 `inbuf`로 비동기 복사한다.
    fn upload_inputs(&self, tokens: &[u32], pos: usize) -> Result<(), String> {
        if self.w.stage.layers.len() != N_LAYERS {
            return Err("Qwen4 PP는 step_pp 경로 전용이다".into());
        }
        let ring = self.pin_ring.get();
        self.pin_ring.set((ring + 1) % PIN_RING);
        if self.pin_used[ring].get() {
            self.pin_events[ring].synchronize().map_err(|e| e.to_string())?;
        }
        let t0 = Instant::now();
        {
            let mut emb = [0f32; D];
            let mut ple = [0f32; PLE_DIM];
            self.token_inputs_into(tokens, pos, &mut emb, &mut ple)?;
            let mut ps = self.pinned.borrow_mut();
            let s = ps[ring].as_mut_slice();
            copy_f32_le(&emb, &mut s[..D * 4]);
            copy_f32_le(&ple, &mut s[D * 4..(D + PLE_DIM) * 4]);
            let m = (D + PLE_DIM) * 4;
            s[m..m + 4].copy_from_slice(&(pos as i32).to_le_bytes());
            s[m + 4..m + 8].copy_from_slice(&((pos + 1) as i32).to_le_bytes());
        }
        self.host_prep_s.set(self.host_prep_s.get() + t0.elapsed().as_secs_f64());
        let ps = self.pinned.borrow();
        self.drv
            .memcpy_h2d_async_at(self.b.inbuf, &ps[ring].as_slice()[..INBUF_BYTES], &self.stream)
            .map_err(|e| e.to_string())?;
        self.pin_events[ring].record(&self.stream).map_err(|e| e.to_string())?;
        self.pin_used[ring].set(true);
        Ok(())
    }

    // ───────────────────────────── 커널 런치 헬퍼 ─────────────────────────────

    /// 현재 잔차 버퍼 주소.
    fn resp(&self) -> u64 {
        if self.res_cur.get() == 0 { self.b.res } else { self.b.res_b }
    }

    pub(crate) fn nm(&self, s: String) -> &'static str {
        intern(&self.names, s)
    }

    /// 선형 종류(packed 코덱 / plain8)에 따라 알맞은 GEMV를 고른다.
    fn gemv_lin(&self, x: u64, l: &GpuLinear, y: u64) -> Result<(), String> {
        if l.fitq2_code.is_some() { return self.batch(&self.stream, 1).dense(x, l, y, l.rot_out == 128); }
        match l.kind {
            LinearKind::Packed(_) => self.gemv_packed(x, l, y),
            LinearKind::Plain8 => self.gemv_plain8(x, l, y),
        }
    }

    fn gemv_packed(&self, x: u64, l: &GpuLinear, y: u64) -> Result<(), String> {
        let LinearKind::Packed(tier) = l.kind else { return Err("packed 선형이 아니다".into()) };
        let nw = packed_nw(l.n, l.k);
        let name = self.nm(format!("qwen4_fitq_gemv_{}_w{nw}_m1", tier.code()));
        let (n, k, m, unit) = (l.n as i32, l.k as i32, 1i32, l.unit);
        let (data, s_row) = (l.data, l.s_row);
        let mut p = kargs![x, data, s_row, y, n, k, m, unit];
        unsafe { self.fit.launch(name, [(l.n / 16) as u32, 1, 1], (nw * 32) as u32, 0, &self.stream, &mut p) }
    }

    fn gemv_plain8(&self, x: u64, l: &GpuLinear, y: u64) -> Result<(), String> {
        if l.kind != LinearKind::Plain8 {
            return Err("plain8 선형이 아니다".into());
        }
        let wpr = rows_wpr(l.n);
        let name = self.nm(format!("qwen4_fitq_gemv_plain8_w{wpr}_m1"));
        let (n, k, m) = (l.n as i32, l.k as i32, 1i32);
        let (data, s_row) = (l.data, l.s_row);
        let rpb = 8 / wpr;
        let mut p = kargs![x, data, s_row, y, n, k, m];
        unsafe { self.fit.launch(name, [l.n.div_ceil(rpb) as u32, 1, 1], 256, 0, &self.stream, &mut p) }
    }

    fn gemv_bf16(&self, x: u64, w: &GpuExact, y: u64) -> Result<(), String> {
        self.gemv_bf16_on(&self.stream, x, w, y)
    }

    fn gemv_bf16_on(&self, st: &CudaStream<'d>, x: u64, w: &GpuExact, y: u64) -> Result<(), String> {
        if let Some(l) = &w.quant { return self.batch(st, 1).dense(x, l, y, false); }
        let (n, k) = (w.shape[0], w.shape[1]);
        let wpr = rows_wpr(n);
        let name = self.nm(format!("qwen4_gemv_bf16_f32_w{wpr}_m1"));
        let (ni, ki, mi) = (n as i32, k as i32, 1i32);
        let wp = w.ptr;
        let rpb = 8 / wpr;
        let mut p = kargs![x, wp, y, ni, ki, mi];
        unsafe { self.fit.launch(name, [n.div_ceil(rpb) as u32, 1, 1], 256, 0, st, &mut p) }
    }

    /// 출력 역회전 `y = S_out·H_128(x)`(rot_out=128, 행 N, M=1).
    fn rht_out(&self, x: u64, signs: u64, y: u64, n: usize) -> Result<(), String> {
        let (ni, mi, roti, scale) = (n as i32, 1i32, 128i32, 1.0f32 / (128.0f32).sqrt());
        let mut p = kargs![x, signs, y, ni, mi, roti, scale];
        let warps = n / 128;
        unsafe { self.fit.launch("qwen4_rht_out_f32", [warps.div_ceil(4) as u32, 1, 1], 128, 0, &self.stream, &mut p) }
    }

    fn rot_in2048(&self, x: u64, sign: u64, y: u64, k: usize) -> Result<(), String> {
        let mut p = kargs![x, sign, y];
        unsafe { self.lay.launch("qwen4_rot_in2048_f32", [(k / 2048) as u32, 1, 1], 256, 0, &self.stream, &mut p) }
    }

    fn combine(&self, blk: u64, inj: u64) -> Result<(), String> {
        self.combine_rows(self.resp(), blk, inj, 1)
    }

    pub(crate) fn combine_rows(&self, res: u64, blk: u64, inj: u64, m: usize) -> Result<(), String> {
        let mut p = kargs![res, blk, inj];
        unsafe { self.lay.launch("qwen4_hc_combine_f32", [32, m as u32, 1], 256, 0, &self.stream, &mut p) }
    }

    /// 대기 중인 블록 출력을 잔차에 즉시 반영한다(회전 기저 출력이면 역회전 후).
    fn apply_pending(&self, p: Pend) -> Result<(), String> {
        if p.osign != 0 {
            self.rht_out(p.blk, p.osign, self.b.blk_attn, D)?;
            self.combine(self.b.blk_attn, p.inj)
        } else {
            self.combine(p.blk, p.inj)
        }
    }

    pub(crate) fn check_pp_pair(&self, dst: &Self) -> Result<(), String> {
        let (first, second) = (&self.w.stage, &dst.w.stage);
        if !first.load_embed || first.load_head || second.load_embed || !second.load_head
            || first.layers.end != second.layers.start || self.cfg.max_ctx != dst.cfg.max_ctx {
            return Err("Qwen4 PP 송수신 구간 또는 컨텍스트 불일치".into());
        }
        Ok(())
    }

    /// 마지막 MoE의 지연 합산을 끝낸 HC 잔차만 전송한다. 반환 시 수신 컨텍스트가 활성이다.
    pub(crate) fn pp_transfer(&self, dst: &Self, bridge: &mut crate::pp::PpBridge<'d>, src_res: u64, dst_res: u64, m: usize) -> Result<(), String> {
        use crate::pp::PpSide;
        bridge.copy(
            PpSide { driver: self.drv, stream: &self.stream }, src_res,
            PpSide { driver: dst.drv, stream: &dst.stream }, dst_res,
            m * WIDE * size_of::<f32>(),
        ).map_err(|e| format!("Qwen4 PP 잔차 전송 실패: {e}"))
    }

    fn dump_res(&self, slot: usize) -> Result<(), String> {
        self.drv
            .memcpy_dtod_async_at(self.b.dump + (slot * WIDE * 4) as u64, self.resp(), WIDE * 4, &self.stream)
            .map_err(|e| e.to_string())
    }

    // ───────────────────────────── 블록 단위 ─────────────────────────────

    /// HC 입력 믹스 3커널(지연 combine 포함): front(combine+RMSNorm+회전+down) → up_mid(mid+up, inject dot 병렬) → mix_out.
    /// 결과: `blk_in`(토큰믹서/FFN 입력), `xrot`(회전 입력), `inj_out`. 잔차는 res/res_b 핑퐁.
    fn hc_mix(&self, hc: &Qwen4Hc, pend: Option<Pend>, inj_out: u64, rot_sign: u64, tap: u64) -> Result<(), String> {
        let b = &self.b;
        if self.fq2.is_some() {
            return self.batch(&self.stream, 1).hc(hc, pend, inj_out, tap,
                [self.resp(), b.xn, b.lo, b.lo2, b.gate_rot, b.blk_in]);
        }
        let (pb, pi, po) = pend.map_or((0, 0, 0), |p| (p.blk, p.inj, p.osign));
        let cur = self.resp();
        let nxt = if self.res_cur.get() == 0 { b.res_b } else { b.res };
        let (hcn, sg, wd, sd, xn, lo) = (hc.hc_norm.ptr, hc.down.sign_in, hc.down.data, hc.down.s_row, b.xn, b.lo);
        let mut p = kargs![cur, nxt, pb, pi, po, hcn, sg, wd, sd, xn, lo];
        unsafe { self.lay.launch("qwen4_hc_front_f32", [64, 1, 1], 1024, 0, &self.stream, &mut p)? };
        self.res_cur.set(1 - self.res_cur.get());
        let (osg, isg, wu, su, gr, injw) = (hc.down.out_signs, hc.up.sign_in, hc.up.data, hc.up.s_row, b.gate_rot, hc.block_inject.ptr);
        let mut p = kargs![lo, osg, isg, wu, su, gr, xn, injw, inj_out];
        unsafe { self.lay.launch("qwen4_hc_up_mid_f32", [513, 1, 1], 256, 0, &self.stream, &mut p)? };
        let (gr, uo, xn2, bi, xo) = (b.gate_rot, hc.up.out_signs, b.xn, b.blk_in, b.xrot);
        let mut p = kargs![gr, uo, xn2, rot_sign, bi, xo, tap];
        unsafe { self.lay.launch("qwen4_hc_mix_out_f32", [1, 1, 1], 1024, 0, &self.stream, &mut p) }
    }

    /// 반환: 출력 `mixer_rot`(회전 기저)의 역회전 부호 비트 주소.
    fn gdn(&self, l: usize, g: &crate::qwen4_weights::Qwen4Gdn) -> Result<u64, String> {
        let b = &self.b;
        let gi = self.gdn_index[l].ok_or("GDN 인덱스")?;
        if g.in_proj_z.sign_in != g.in_proj_qkv.sign_in {
            return Err(format!("층 {l}: in_proj_z와 in_proj_qkv의 sign_in이 다르다"));
        }
        self.gemv_lin(if self.fq2.is_some() { b.blk_in } else { b.xrot }, &g.in_proj_qkv, b.qkv)?;
        self.gemv_lin(if self.fq2.is_some() { b.blk_in } else { b.xrot }, &g.in_proj_z, b.zbuf)?;
        let (qkv, z, x, qo, zo) = (b.qkv, b.zbuf, b.blk_in, g.in_proj_qkv.out_signs, g.in_proj_z.out_signs);
        let (wa, wb, cw, al, dt, nw) = (g.in_proj_a.ptr, g.in_proj_b.ptr, g.conv1d.ptr, g.a_log.ptr, g.dt_bias.ptr, g.norm.ptr);
        let ring = self.sp().gdn_ring + (gi * GDN_RING_SLOTS * WIDE * 4) as u64;
        let s = self.sp().gdn_s + (gi * 32 * 16384 * 4) as u64;
        let (meta, out) = (b.inbuf + OFF_META, b.gated);
        let mut p = kargs![qkv, z, x, qo, zo, wa, wb, cw, al, dt, nw, ring, s, meta, out];
        unsafe { self.lay.launch("qwen4_gdn_step_fused_f32", [32, 1, 1], 256, 0, &self.stream, &mut p)? };
        if self.fq2.is_some() {
            self.gemv_lin(b.gated, &g.out_proj, b.mixer_rot)?;
        } else {
            self.rot_in2048(b.gated, g.out_proj.sign_in, b.gated_rot, 4096)?;
            self.gemv_lin(b.gated_rot, &g.out_proj, b.mixer_rot)?;
        }
        Ok(g.out_proj.out_signs)
    }

    fn full_attn(&self, l: usize, a: &crate::qwen4_weights::Qwen4FullAttn) -> Result<u64, String> {
        let b = &self.b;
        let ai = self.attn_index[l].ok_or("Attn 인덱스")?;
        self.gemv_lin(if self.fq2.is_some() { b.blk_in } else { b.xrot }, &a.q_proj, b.qrot)?;
        self.gemv_bf16(b.blk_in, &a.k_proj, b.kraw)?;
        self.gemv_bf16(b.blk_in, &a.v_proj, b.vraw)?;
        let (qr, qo, kr, vr, qn, kn, meta) =
            (b.qrot, a.q_proj.out_signs, b.kraw, b.vraw, a.q_norm.ptr, a.k_norm.ptr, b.inbuf + OFF_META);
        let (qb, gb) = (b.qbuf, b.gbuf);
        let kvm = if self.cfg.kv_fp16 { 1i32 } else { 0i32 };
        let kv = self.kv_active(ai);
        let (kq, ks, vq, vs) = (kv.kq, kv.ks, kv.vq, kv.vs);
        let (zero_ptr, rd) = (0u64, self.sp().rope_delta);
        if self.far_on() {
            let (kqf, ksf, vqf, vsf, near) = (kv.kqf, kv.ksf, kv.vqf, kv.vsf, self.slots.near_cap as i32);
            let mut p = kargs![qr, qo, kr, vr, qn, kn, meta, qb, gb, kq, ks, vq, vs, kvm, zero_ptr, rd, kqf, ksf, vqf, vsf, near];
            unsafe { self.lay.launch("qwen4_attn_prep_kv_mrope_far_f32", [18, 1, 1], 256, 0, &self.stream, &mut p)? };
        } else {
            let mut p = kargs![qr, qo, kr, vr, qn, kn, meta, qb, gb, kq, ks, vq, vs, kvm, zero_ptr, rd];
            unsafe { self.lay.launch("qwen4_attn_prep_kv_mrope_f32", [18, 1, 1], 256, 0, &self.stream, &mut p)? };
        }
        let (qi, gi_, out) = (b.qbuf, b.gbuf, b.attn_out);
        if self.qsa.is_some() {
            self.qsa_attn(ai, a, b.blk_in, meta, qi, gi_, out, 1)?;
        } else {
            let mut p = kargs![qi, gi_, kq, ks, vq, vs, meta, out, kvm];
            unsafe { self.lay.launch("qwen4_attn_decode_gate_f32", [16, 1, 1], 256, 0, &self.stream, &mut p)? };
        }
        if self.fq2.is_some() {
            self.batch(&self.stream, 1).dense(b.attn_out, &a.o_proj, b.mixer_rot, true)?;
        } else {
            self.rot_in2048(b.attn_out, a.o_proj.sign_in, b.attn_rot, 4096)?;
            self.gemv_lin(b.attn_rot, &a.o_proj, b.mixer_rot)?;
        }
        Ok(a.o_proj.out_signs)
    }

    fn moe(&self, ly: &Qwen4Layer) -> Result<(), String> {
        let b = &self.b;
        let m = &ly.mlp;
        let (x, wr, wsg, lg, cnt, ids, tw, sg) =
            (b.blk_in, m.gate.ptr, m.shared_expert_gate.ptr, b.router_logits, b.counter, b.top_ids, b.top_w, b.sg);
        // 공유 전문가(blk_in만 필요)는 보조 스트림으로 분기해 라우터·gate_up과 겹친다.
        self.ev_fork.record(&self.stream).map_err(|e| e.to_string())?;
        self.side.wait_event(&self.ev_fork).map_err(|e| e.to_string())?;
        if self.fq2.is_some() {
            self.batch(&self.side, 1).shared(m, b.blk_in, b.kraw, b.vraw, b.sh_h, b.y_sh)?;
        } else {
            let (wg, wu, sh) = (m.shared_gate_proj.ptr, m.shared_up_proj.ptr, b.sh_h);
            let mut p = kargs![x, wg, wu, sh];
            unsafe { self.fit.launch("qwen4_shared_gu_swiglu_bf16", [64, 1, 1], 256, 0, &self.side, &mut p)? };
            self.gemv_bf16_on(&self.side, b.sh_h, &m.shared_down_proj, b.y_sh)?;
        }
        self.ev_join.record(&self.side).map_err(|e| e.to_string())?;
        let mut p = kargs![x, wr, wsg, lg, cnt, ids, tw, sg];
        unsafe { self.fit.launch("qwen4_moe_router_top8_f32", [32, 1, 1], 256, 0, &self.stream, &mut p)? };
        if self.fq2.is_some() {
            self.batch(&self.stream, 1).routed(m, b.blk_in, b.top_ids, b.y_gu, b.y_dn)?;
        } else {
            let gu = &m.gate_up;
            let (xr, ts, tr, tt, tu, ygu) =
                (b.xrot, gu.streams_table(), gu.s_row_table(), gu.tier_table(), gu.unit_table(), b.y_gu);
            let (n, k) = (gu.n as i32, gu.k as i32);
            let mut p = kargs![xr, ts, tr, tt, tu, ids, ygu, n, k];
            let nm = self.nm(format!("qwen4_moe_gemv_gu_w{}", self.cfg.gu_nw));
            unsafe { self.fit.launch(nm, [(gu.n / 16) as u32, 8, 1], (self.cfg.gu_nw * 32) as u32, 0, &self.stream, &mut p)? };
            let dn = &m.down;
            let (osg, dsin, xdn) = (gu.out_signs_table(), dn.sign_in_table(), b.xdn);
            let mut p = kargs![ygu, ids, osg, dsin, xdn];
            unsafe { self.fit.launch("qwen4_moe_swiglu_rht_f32", [8, 1, 1], 256, 0, &self.stream, &mut p)? };
            let (ts, tr, tt, tu, ydn) = (dn.streams_table(), dn.s_row_table(), dn.tier_table(), dn.unit_table(), b.y_dn);
            let (n, k) = (dn.n as i32, dn.k as i32);
            let mut p = kargs![xdn, ts, tr, tt, tu, ids, ydn, n, k];
            let nm = self.nm(format!("qwen4_moe_gemv_dn_w{}", self.cfg.dn_nw));
            unsafe { self.fit.launch(nm, [(dn.n / 16) as u32, 8, 1], (self.cfg.dn_nw * 32) as u32, 0, &self.stream, &mut p)? };
        }
        let dn = &m.down;
        let ydn = b.y_dn;
        self.stream.wait_event(&self.ev_join).map_err(|e| e.to_string())?;
        let (dos, ysh, bo) = (dn.out_signs_table(), b.y_sh, b.blk_moe);
        let mut p = kargs![ydn, ids, tw, dos, ysh, sg, bo];
        unsafe { self.fit.launch("qwen4_moe_down_reduce_f32", [16, 1, 1], 256, 0, &self.stream, &mut p) }
    }

    fn ple(&self) -> Result<(), String> {
        let b = &self.b;
        let p = self.w.ple.as_ref().ok_or("PLE 없음")?;
        if p.key_proj.sign_in != p.value_proj.sign_in {
            return Err("PLE key/value sign_in이 다르다".into());
        }
        if self.fq2.is_some() {
            let batch = self.batch(&self.stream, 1);
            batch.dense(b.inbuf + OFF_PLE, &p.key_proj, b.key_rot, true)?;
            batch.dense(b.inbuf + OFF_PLE, &p.value_proj, b.val_rot, true)?;
        } else {
            self.rot_in2048(b.inbuf + OFF_PLE, p.key_proj.sign_in, b.emb_rot, PLE_DIM)?;
            self.gemv_plain8(b.emb_rot, &p.key_proj, b.key_rot)?;
            self.gemv_plain8(b.emb_rot, &p.value_proj, b.val_rot)?;
        }
        let (res, kr, vr, ko, vo) = (self.resp(), b.key_rot, b.val_rot, p.key_proj.out_signs, p.value_proj.out_signs);
        let (nk, nq, nc, cw, hist, meta) =
            (p.norm_key.ptr, p.norm_query.ptr, p.norm_conv.ptr, p.conv1d.ptr, self.sp().ple_hist, b.inbuf + OFF_META);
        let (gs, mode) = (self.v8.ple_gated_ptr(), 0i32);
        let mut a = kargs![res, kr, vr, ko, vo, nk, nq, nc, cw, hist, meta, gs, mode];
        unsafe { self.lay.launch("qwen4_ple_fused_f32", [1, 1, 1], 1024, 0, &self.stream, &mut a) }
    }

    fn head(&self, pend: Option<Pend>) -> Result<(), String> {
        let b = &self.b;
        let (fm, lm) = self.w.output()?;
        let (pb, pi, po) = pend.map_or((0, 0, 0), |p| (p.blk, p.inj, p.osign));
        let (res, hcn, zero, xn, xr, inj) = (self.resp(), fm.hc_norm.ptr, 0u64, b.xn, b.xr, b.inj_a);
        let mut p = kargs![res, pb, pi, po, hcn, zero, zero, xn, xr, inj];
        unsafe { self.lay.launch("qwen4_hc_norm_rht_f32", [1, 1, 1], 1024, 0, &self.stream, &mut p)? };
        self.gemv_bf16(b.xn, &fm.down, b.lo)?;
        let (lo, lo2) = (b.lo, b.lo2);
        let mut p = kargs![lo, zero, zero, lo2];
        unsafe { self.lay.launch("qwen4_hc_mid_f32", [1, 1, 1], 64, 0, &self.stream, &mut p)? };
        self.gemv_bf16(b.lo2, &fm.up, b.gate_rot)?;
        let (gr, xn2, hf, hr, lsg) = (b.gate_rot, b.xn, b.hfin, b.hrot, if self.fq2.is_some() { 0 } else { lm.sign_in });
        let mut p = kargs![gr, zero, xn2, lsg, hf, hr, zero];
        unsafe { self.lay.launch("qwen4_hc_mix_out_f32", [1, 1, 1], 1024, 0, &self.stream, &mut p)? };
        self.gemv_lin(if self.fq2.is_some() { b.hfin } else { b.hrot }, lm, b.logits)?;
        let alpha = self.alpha.get();
        if alpha != 0.0 {
            let kg = self.w.ko_gate.as_ref().ok_or("ko_gate_rank1.bin 없음")?;
            let (h, v, u, lg, hid, voc, rk) =
                (b.hfin, kg.v.as_raw(), kg.u.as_raw(), b.logits, kg.hidden as i32, kg.vocab as i32, kg.rank as i32);
            let mut p = kargs![h, v, u, lg, hid, voc, rk, alpha];
            unsafe {
                self.fit.launch("qwen4_apply_ko_gate_f32", [VOCAB.div_ceil(256) as u32, 1, 1], 256, 0, &self.stream, &mut p)?
            };
        }
        let (lg, pv, pidx, nt, n) = (b.logits, b.part_val, b.part_idx, b.next_tok, VOCAB as i32);
        let mut p = kargs![lg, n, pv, pidx];
        unsafe { self.lay.launch("qwen4_argmax_part_f32", [256, 1, 1], 256, 0, &self.stream, &mut p)? };
        let mut p = kargs![pv, pidx, nt];
        unsafe { self.lay.launch("qwen4_argmax_final_f32", [1, 1, 1], 256, 0, &self.stream, &mut p) }
    }

    /// 한 토큰의 전 과정을 스트림에 쌓는다(이거·캡처 공통).
    fn enqueue(&self, mode: Mode) -> Result<(), String> {
        let b = &self.b;
        let emb = b.inbuf;
        self.res_cur.set(0);
        let res = b.res;
        {
            let mut p = kargs![emb, res];
            unsafe { self.lay.launch("qwen4_embed_init_f32", [32, 1, 1], 256, 0, &self.stream, &mut p)? };
        }
        if !mode.fused_combine {
            self.dump_res(0)?;
        }
        let mut pend: Option<Pend> = None;
        for (l, ly) in self.w.layers.iter().enumerate() {
            if self.w.ple.as_ref().is_some_and(|p| p.layer == ly.index) {
                if let Some(p) = pend.take() {
                    self.apply_pending(p)?;
                }
                self.ple()?;
                if !mode.fused_combine {
                    self.dump_res(N_LAYERS + 1)?;
                }
            }
            let rot_sign = match &ly.mixer {
                Qwen4Mixer::Gdn(g) => g.in_proj_qkv.sign_in,
                Qwen4Mixer::Full(a) => a.q_proj.sign_in,
            };
            self.hc_mix(&ly.attn_hc, pend.take(), b.inj_a, rot_sign, self.v8.tap_ptr(l))?;
            if mode.stop == Some((l, 1)) {
                return Ok(());
            }
            let osign = match &ly.mixer {
                Qwen4Mixer::Gdn(g) => self.gdn(l, g)?,
                Qwen4Mixer::Full(a) => self.full_attn(l, a)?,
            };
            if mode.fused_combine {
                pend = Some(Pend { blk: b.mixer_rot, inj: b.inj_a, osign });
            } else {
                self.rht_out(b.mixer_rot, osign, b.blk_attn, D)?;
                if mode.stop == Some((l, 2)) {
                    return Ok(());
                }
                self.combine(b.blk_attn, b.inj_a)?;
            }
            let gu_sign = ly.mlp.gate_up.sign_in[0];
            self.hc_mix(&ly.mlp_hc, pend.take(), b.inj_m, gu_sign, 0)?;
            if mode.stop == Some((l, 3)) {
                return Ok(());
            }
            self.moe(ly)?;
            if mode.stop == Some((l, 4)) {
                return Ok(());
            }
            if mode.fused_combine {
                pend = Some(Pend { blk: b.blk_moe, inj: b.inj_m, osign: 0 });
            } else {
                self.combine(b.blk_moe, b.inj_m)?;
                self.dump_res(1 + l)?;
            }
        }
        self.head(pend)
    }

    // ───────────────────────────── 공개 API ─────────────────────────────

    fn sync(&self) -> Result<(), String> {
        self.stream.synchronize().map_err(|e| e.to_string())
    }

    /// 이거(직접 런치) 한 토큰. 잔차 덤프 모드(`debug_layers`)면 층별 잔차를 `dump`에 남긴다.
    pub fn step_eager(&self, tokens: &[u32], pos: usize, debug_layers: bool) -> Result<(), String> {
        self.ar_v8.set(false);
        self.upload_inputs(tokens, pos)?;
        self.enqueue(Mode { fused_combine: !debug_layers, stop: None })?;
        Ok(())
    }

    /// 디버그: `(layer, stage)` 직후 중단(층별 combine 모드). 중간 버퍼는 `read_buf`로 읽는다.
    pub fn step_stop(&self, tokens: &[u32], pos: usize, layer: usize, stage: u32) -> Result<(), String> {
        self.ar_v8.set(false);
        self.upload_inputs(tokens, pos)?;
        self.enqueue(Mode { fused_combine: false, stop: Some((layer, stage)) })
    }

    /// 디버그용 중간 버퍼 읽기(이름: res, xn, xr, inj_a, inj_m, blk_in, xrot, blk_attn, blk_moe, qkv, zbuf, gated, y_sh, sh_h).
    pub fn read_buf(&self, name: &str) -> Result<Vec<f32>, String> {
        let b = &self.b;
        let (addr, n) = match name {
            "res" => (self.resp(), WIDE),
            "xn" => (b.xn, WIDE),
            "xr" => (b.xr, WIDE),
            "inj_a" => (b.inj_a, 4),
            "inj_m" => (b.inj_m, 4),
            "blk_in" => (b.blk_in, D),
            "xrot" => (b.xrot, D),
            "blk_attn" => (b.blk_attn, D),
            "blk_moe" => (b.blk_moe, D),
            "qkv" => (b.qkv, WIDE),
            "zbuf" => (b.zbuf, 4096),
            "gated" => (b.gated, 4096),
            "y_sh" => (b.y_sh, D),
            "sh_h" => (b.sh_h, 512),
            "sg" => (b.sg, 1),
            "attn_out" => (b.attn_out, 4096),
            "qbuf" => (b.qbuf, 4096),
            "kraw" => (b.kraw, 512),
            "lo" => (b.lo, 256),
            "lo2" => (b.lo2, 256),
            "gate_rot" => (b.gate_rot, WIDE),
            "mixer_rot" => (b.mixer_rot, D),
            "top_w" => (b.top_w, 8),
            "y_gu" => (b.y_gu, 8192),
            "xdn" => (b.xdn, 4096),
            "y_dn" => (b.y_dn, 16384),
            _ => return Err(format!("알 수 없는 버퍼 {name}")),
        };
        self.read_f32(addr, n)
    }

    /// CUDA Graph 한 토큰(첫 호출 시 캡처). 호스트 입력 H2D 1회 + `cuGraphLaunch` 1회.
    ///
    /// 기본은 검증창(M=8)과 같은 커널·누적 순서의 M=1 경로라 AR 출력이 Spec(검증창 argmax)과 비트 동일하다.
    /// FITQ1의 전용 M=1 GEMV 경로는 누적 순서가 달라 근소차 토큰에서 argmax가 갈린다(`DS_QWEN4_AR_VERIFY=0`으로만 사용).
    pub fn step_graph(&self, tokens: &[u32], pos: usize) -> Result<(), String> {
        if self.w.stage.layers.len() != N_LAYERS {
            return Err("Qwen4 PP는 CUDA Graph 대신 step_pp를 사용한다".into());
        }
        let via_verify = self.fq2.is_some() || ar_verify_default();
        self.ar_v8.set(via_verify);
        if via_verify {
            return self.step_verify_ar_graph(tokens, pos);
        }
        self.upload_inputs(tokens, pos)?;
        if self.graph.borrow().is_none() {
            self.sync()?;
            self.stream.begin_capture(StreamCaptureMode::ThreadLocal).map_err(|e| e.to_string())?;
            let r = self.enqueue(Mode { fused_combine: true, stop: None });
            let g = self.stream.end_capture().map_err(|e| e.to_string())?;
            r?;
            let exec = g.instantiate(0).map_err(|e| e.to_string())?;
            *self.graph.borrow_mut() = Some(exec);
        }
        let gr = self.graph.borrow();
        gr.as_ref().unwrap().launch(&self.stream).map_err(|e| e.to_string())
    }

    /// 마지막으로 실행한 토큰의 argmax 결과(4 B D2H).
    pub fn read_next_token(&self) -> Result<u32, String> {
        let mut out = self.pinned_out.borrow_mut();
        let ptr = if self.ar_v8.get() { self.v8.b.next_tok } else { self.b.next_tok };
        self.drv
            .memcpy_d2h_async_at(&mut out.as_mut_slice()[..4], ptr, &self.stream)
            .map_err(|e| e.to_string())?;
        self.sync()?;
        let s = out.as_slice();
        Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as u32)
    }

    pub(crate) fn read_f32(&self, addr: u64, n: usize) -> Result<Vec<f32>, String> {
        self.sync()?;
        let mut raw = vec![0u8; n * 4];
        self.drv.memcpy_d2h_async_at(&mut raw, addr, &self.stream).map_err(|e| e.to_string())?;
        self.sync()?;
        Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    pub fn read_logits(&self) -> Result<Vec<f32>, String> {
        let ptr = if self.ar_v8.get() { self.v8.b.logits } else { self.b.logits };
        self.read_f32(ptr, VOCAB)
    }

    pub fn read_hfinal(&self) -> Result<Vec<f32>, String> {
        let ptr = if self.ar_v8.get() { self.v8.b.hfin } else { self.b.hfin };
        self.read_f32(ptr, D)
    }

    /// 덤프 슬롯: 0 = emb, `1 + l` = L{l} 이후, `41` = PLE 이후.
    pub fn read_dump(&self, slot: usize) -> Result<Vec<f32>, String> {
        self.read_f32(self.b.dump + (slot * WIDE * 4) as u64, WIDE)
    }

    pub fn read_router(&self) -> Result<(Vec<i32>, Vec<f32>), String> {
        let mut raw = vec![0u8; 32];
        self.sync()?;
        self.drv.memcpy_d2h_async_at(&mut raw, self.b.top_ids, &self.stream).map_err(|e| e.to_string())?;
        self.sync()?;
        let ids = raw.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let w = self.read_f32(self.b.top_w, 8)?;
        Ok((ids, w))
    }

    pub fn synchronize(&self) -> Result<(), String> {
        self.sync()
    }

    /// PP 종료 시 오류로 합류하지 못한 공유 전문가 보조 스트림도 비운다.
    pub fn synchronize_for_drop(&self) -> Result<(), String> {
        let main = self.sync();
        let side = self.side.synchronize().map_err(|e| e.to_string());
        main.and(side)
    }

    /// 프롬프트를 소비하고 `n_gen`개를 탐욕 생성한다. `use_graph`로 이거/그래프를 고른다.
    /// 종료 토큰(`248046`, `248044`)을 만나면 멈춘다(`stop_on_eos`).
    pub fn generate(
        &self,
        prompt: &[u32],
        n_gen: usize,
        use_graph: bool,
        stop_on_eos: bool,
        want_first_logits: bool,
    ) -> Result<GenOut, String> {
        self.reset()?;
        let mut toks: Vec<u32> = prompt.to_vec();
        let mut out = GenOut::default();
        let t0 = Instant::now();
        for pos in 0..prompt.len() {
            if use_graph {
                self.step_graph(&toks, pos)?;
            } else {
                self.step_eager(&toks, pos, false)?;
            }
        }
        let mut next = self.read_next_token()?;
        if want_first_logits {
            out.first_logits = self.read_logits()?;
        }
        out.prefill_s = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        for _ in 0..n_gen {
            out.tokens.push(next);
            if stop_on_eos && (next == 248046 || next == 248044) {
                break;
            }
            toks.push(next);
            let pos = toks.len() - 1;
            if use_graph {
                self.step_graph(&toks, pos)?;
            } else {
                self.step_eager(&toks, pos, false)?;
            }
            next = self.read_next_token()?;
        }
        out.decode_s = t1.elapsed().as_secs_f64();
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intern_returns_same_static_str() {
        let c = RefCell::new(HashMap::new());
        let a = intern(&c, "qwen4_x".to_string());
        let b = intern(&c, "qwen4_x".to_string());
        assert!(std::ptr::eq(a, b));
        assert_eq!(c.borrow().len(), 1);
    }

    #[test]
    fn config_defaults_use_fp16_kv_and_tuned_moe_warps() {
        let c = ExecConfig::default();
        assert!(c.kv_fp16);
        assert_eq!((c.gu_nw, c.dn_nw), (4, 2));
        assert_eq!(c.alpha, 0.0);
    }

    #[test]
    fn input_buffer_layout_matches_kernel_meta_offsets() {
        // [emb 2048 f32][ple 2048 f32][meta 4 i32]
        assert_eq!(OFF_PLE, 8192);
        assert_eq!(OFF_META, 16384);
        assert_eq!(INBUF_BYTES, 16384 + 16);
        assert_eq!(DUMP_SLOTS, N_LAYERS + 2);
    }
}

/// FITQ1 AR을 검증창 M=1 경로로 실행할지(기본 켬, `DS_QWEN4_AR_VERIFY=0`이면 전용 M=1 GEMV 경로).
fn ar_verify_default() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("DS_QWEN4_AR_VERIFY")
            .map_or(true, |v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
    })
}
