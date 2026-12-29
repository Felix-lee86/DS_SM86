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
    CU_STREAM_NON_BLOCKING,
};
use crate::qwen4_fitq_gpu::{packed_nw, rows_wpr, QWEN4_CUBIN_STEM};
use crate::qwen4_forward_ref::{qwen4_ple_rows, PleHash};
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
    pub(crate) ple_hist: u64,
    pub(crate) hfin: u64,
    pub(crate) hrot: u64,
    pub(crate) logits: u64,
    pub(crate) part_val: u64,
    pub(crate) part_idx: u64,
    pub(crate) next_tok: u64,
    /// `[emb 2048 f32][ple 2048 f32][meta 4 i32]`
    pub(crate) inbuf: u64,
    pub(crate) dump: u64,
    pub(crate) gdn_s: u64,
    pub(crate) gdn_ring: u64,
    pub(crate) kq: u64,
    pub(crate) ks: u64,
    pub(crate) vq: u64,
    pub(crate) vs: u64,
    /// M-RoPE 디코드 위치 오프셋(`i32` 1개, 텍스트=0, 이미지=mrope_delta).
    pub(crate) rope_delta: u64,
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
    pub(crate) ple_hash: PleHash,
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

/// Host RAM 멀티-세션 LRU Prefix/KV 캐시용 스냅샷 덤프.
///
/// 재귀 상태(`gdn_s`/`gdn_ring`/`ple_hist`/드래프터 링)는 반드시 체크포인트 시점의
/// [`PrefixStateBuf`]에서 읽어와야 하며, Full-Attn KV(`0..checkpoint_len`)와
/// QSA `blkk`(`0..checkpoint_len/4`)는 체크포인트 이후 읽기 전용이므로 VRAM에서
/// 필요한 구간만 레이어별로 조밀하게 복사한다.
#[derive(Clone, Debug)]
pub struct Qwen4PrefixHostDump {
    pub checkpoint_len: usize,
    pub kv_fp16: bool,
    pub gdn_s: Vec<u8>,
    pub gdn_ring: Vec<u8>,
    pub ple_hist: Vec<u8>,
    pub dr_rk: Option<Vec<u8>>,
    pub dr_rv: Option<Vec<u8>>,
    pub kq: Vec<u8>,
    pub vq: Vec<u8>,
    pub ks: Vec<u8>,
    pub vs: Vec<u8>,
    pub qsa_blkk: Option<Vec<u8>>,
}

impl Qwen4PrefixHostDump {
    /// 호스트 RAM 점유 바이트 합계.
    pub fn approx_bytes(&self) -> usize {
        self.gdn_s.len()
            + self.gdn_ring.len()
            + self.ple_hist.len()
            + self.dr_rk.as_ref().map_or(0, Vec::len)
            + self.dr_rv.as_ref().map_or(0, Vec::len)
            + self.kq.len()
            + self.vq.len()
            + self.ks.len()
            + self.vs.len()
            + self.qsa_blkk.as_ref().map_or(0, Vec::len)
    }

    /// 드래프터 링 스냅샷 포함 여부.
    pub fn has_drafter(&self) -> bool {
        self.dr_rk.is_some() && self.dr_rv.is_some()
    }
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
        let stream = drv.stream_create(CU_STREAM_NON_BLOCKING).map_err(|e| e.to_string())?;
        let side = drv.stream_create(CU_STREAM_NON_BLOCKING).map_err(|e| e.to_string())?;
        let ev_fork = drv.event_create(CU_EVENT_DISABLE_TIMING).map_err(|e| e.to_string())?;
        let ev_join = drv.event_create(CU_EVENT_DISABLE_TIMING).map_err(|e| e.to_string())?;
        let fit = KMod::load(drv, QWEN4_CUBIN_STEM)?;
        let lay = KMod::load(drv, QWEN4_LAYERS_STEM)?;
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

        let mut keep: Vec<DeviceBuf<'d>> = Vec::new();
        let mut a = |bytes: usize| dev_alloc(drv, &mut keep, bytes);
        let f = |n: usize| n * 4;
        let mut gdn_index = vec![None; N_LAYERS];
        let mut attn_index = vec![None; N_LAYERS];
        let (mut ng, mut na) = (0usize, 0usize);
        for (i, l) in w.layers.iter().enumerate() {
            match l.mixer {
                Qwen4Mixer::Gdn(_) => {
                    gdn_index[i] = Some(ng);
                    ng += 1;
                }
                Qwen4Mixer::Full(_) => {
                    attn_index[i] = Some(na);
                    na += 1;
                }
            }
        }
        if w.layers.len() != N_LAYERS {
            return Err(format!("층 수 {} != {N_LAYERS}", w.layers.len()));
        }
        let ctx = cfg.max_ctx;
        let kvb = if cfg.kv_fp16 { 2 } else { 1 };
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
            emb_rot: a(f(PLE_DIM))?,
            key_rot: a(f(WIDE))?,
            val_rot: a(f(D))?,
            ple_hist: a(f(PLE_HIST_SLOTS * WIDE))?,
            hfin: a(f(D))?,
            hrot: a(f(D))?,
            logits: a(f(VOCAB))?,
            part_val: a(f(256))?,
            part_idx: a(f(256))?,
            next_tok: a(16)?,
            inbuf: a(INBUF_BYTES)?,
            dump: a(f(DUMP_SLOTS * WIDE))?,
            gdn_s: a(ng * 32 * 16384 * 4)?,
            gdn_ring: a(ng * GDN_RING_SLOTS * WIDE * 4)?,
            kq: a(na * ctx * KV_TOK_BYTES * kvb)?,
            ks: a(na * ctx * KV_SCALE_BYTES)?,
            vq: a(na * ctx * KV_TOK_BYTES * kvb)?,
            vs: a(na * ctx * KV_SCALE_BYTES)?,
            rope_delta: a(16)?,
        };
        let v8 = crate::qwen4_verify::VerifyState::new(drv, &mut keep, ng)?;
        let qsa = if cfg.max_ctx > crate::qwen4_qsa::QSA_DENSE_MAX {
            let k = KMod::load(drv, crate::qwen4_qsa::QWEN4_QSA_STEM)?;
            Some(crate::qwen4_qsa::QsaState::new(drv, &mut keep, k, na, cfg.max_ctx)?)
        } else {
            None
        };
        let smp = crate::qwen4_sampling::SamplingScratch::new(drv, &mut keep, VOCAB)?;
        let mut pinned = Vec::new();
        let mut pin_events = Vec::new();
        for _ in 0..PIN_RING {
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
            host_pool: crate::host_pool::HostPool::new(crate::host_pool::decode_queue_depth() - 1),
        };
        ex.reset()?;
        Ok(ex)
    }

    /// O(1) GPU Prefix 스냅샷 슬롯 1개를 VRAM에 할당한다(약 76 MiB, 드래프터 포함 시 116 MiB).
    pub fn alloc_prefix_buf(&self, dr: Option<&crate::qwen4_dflash::Qwen4Drafter<'_, 'd>>) -> Result<PrefixStateBuf<'d>, String> {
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
        self.drv.memcpy_dtod_async_at(dst.gdn_s.as_raw(), self.b.gdn_s, dst.gdn_s.len(), st).map_err(|e| e.to_string())?;
        self.drv.memcpy_dtod_async_at(dst.gdn_ring.as_raw(), self.b.gdn_ring, dst.gdn_ring.len(), st).map_err(|e| e.to_string())?;
        self.drv.memcpy_dtod_async_at(dst.ple_hist.as_raw(), self.b.ple_hist, dst.ple_hist.len(), st).map_err(|e| e.to_string())?;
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
        self.drv.memcpy_dtod_async_at(self.b.gdn_s, src.gdn_s.as_raw(), src.gdn_s.len(), st).map_err(|e| e.to_string())?;
        self.drv.memcpy_dtod_async_at(self.b.gdn_ring, src.gdn_ring.as_raw(), src.gdn_ring.len(), st).map_err(|e| e.to_string())?;
        self.drv.memcpy_dtod_async_at(self.b.ple_hist, src.ple_hist.as_raw(), src.ple_hist.len(), st).map_err(|e| e.to_string())?;
        if let (Some(d), Some(rk), Some(rv)) = (dr, &src.dr_rk, &src.dr_rv) {
            let (dk, dv) = d.ring_ptrs();
            self.drv.memcpy_dtod_async_at(dk, rk.as_raw(), rk.len(), st).map_err(|e| e.to_string())?;
            self.drv.memcpy_dtod_async_at(dv, rv.as_raw(), rv.len(), st).map_err(|e| e.to_string())?;
        }
        self.reset_verify()?;
        Ok(())
    }

    /// FP16 KV 사용 여부.
    pub fn kv_fp16(&self) -> bool {
        self.cfg.kv_fp16
    }

    /// 실행기 최대 컨텍스트 길이.
    pub fn max_ctx(&self) -> usize {
        self.cfg.max_ctx
    }

    /// 체크포인트 시점의 Host RAM 덤프 예상 바이트 수(다운로드 전 메모리 여유 검사에 사용).
    pub fn estimate_prefix_dump_bytes(&self, prefix_buf: &PrefixStateBuf<'d>, checkpoint_len: usize) -> usize {
        let na = self.attn_index.iter().flatten().count();
        let kvb = if self.cfg.kv_fp16 { 2 } else { 1 };
        let kv_bytes = na * checkpoint_len * KV_TOK_BYTES * kvb * 2;
        let sc_bytes = if self.cfg.kv_fp16 {
            0
        } else {
            na * checkpoint_len * KV_SCALE_BYTES * 2
        };
        let qsa_bytes = if self.qsa.is_some() {
            na * (checkpoint_len / 4) * 128 * 2
        } else {
            0
        };
        prefix_buf.total_bytes + kv_bytes + sc_bytes + qsa_bytes
    }

    /// 체크포인트 `checkpoint_len`(4-정렬)의 재귀 상태(`prefix_buf`) + Full-Attn KV(`0..checkpoint_len`) +
    /// QSA `blkk`(`0..checkpoint_len/4`)를 Host RAM으로 D2H 다운로드한다.
    pub fn download_prefix_snapshot(
        &self,
        prefix_buf: &PrefixStateBuf<'d>,
        checkpoint_len: usize,
    ) -> Result<Qwen4PrefixHostDump, String> {
        if checkpoint_len == 0 || checkpoint_len % 4 != 0 || checkpoint_len > self.cfg.max_ctx {
            return Err(format!(
                "Qwen4 Prefix D2H 체크포인트 범위 오류: {checkpoint_len} (max_ctx={})",
                self.cfg.max_ctx
            ));
        }
        self.stream.synchronize().map_err(|e| e.to_string())?;
        let st = &self.stream;
        let na = self.attn_index.iter().flatten().count();
        let ctx = self.cfg.max_ctx;
        let kvb = if self.cfg.kv_fp16 { 2 } else { 1 };
        let layer_kv_stride = ctx * KV_TOK_BYTES * kvb;
        let len_kv = checkpoint_len * KV_TOK_BYTES * kvb;
        let len_sc = checkpoint_len * KV_SCALE_BYTES;
        let len_blk = (checkpoint_len / 4) * 128 * 2;

        // 비동기 D2H 대상 버퍼를 모두 먼저 할당한 뒤 SyncOnDrop 가드를 선언한다.
        // Rust는 지역 변수를 역순 드롭하므로, 중간 오류 발생 시에도 가드가 먼저 스트림을
        // 동기화한 뒤에야 버퍼가 해제되어 DMA UAF를 원천 차단한다.
        let mut gdn_s = vec![0u8; prefix_buf.gdn_s.len()];
        let mut gdn_ring = vec![0u8; prefix_buf.gdn_ring.len()];
        let mut ple_hist = vec![0u8; prefix_buf.ple_hist.len()];
        let mut dr_rk = prefix_buf.dr_rk.as_ref().map(|b| vec![0u8; b.len()]);
        let mut dr_rv = prefix_buf.dr_rv.as_ref().map(|b| vec![0u8; b.len()]);
        let mut kq = vec![0u8; na * len_kv];
        let mut vq = vec![0u8; na * len_kv];
        let mut ks = if self.cfg.kv_fp16 { Vec::new() } else { vec![0u8; na * len_sc] };
        let mut vs = if self.cfg.kv_fp16 { Vec::new() } else { vec![0u8; na * len_sc] };
        let mut qsa_blkk = self.qsa.as_ref().map(|_| vec![0u8; na * len_blk]);

        struct SyncOnDrop<'a, 'd>(&'a CudaStream<'d>, bool);
        impl Drop for SyncOnDrop<'_, '_> {
            fn drop(&mut self) {
                if self.1 {
                    let _ = self.0.synchronize();
                }
            }
        }
        let mut sync_guard = SyncOnDrop(st, true);

        self.drv
            .memcpy_d2h_async_at(&mut gdn_s, prefix_buf.gdn_s.as_raw(), st)
            .map_err(|e| e.to_string())?;
        self.drv
            .memcpy_d2h_async_at(&mut gdn_ring, prefix_buf.gdn_ring.as_raw(), st)
            .map_err(|e| e.to_string())?;
        self.drv
            .memcpy_d2h_async_at(&mut ple_hist, prefix_buf.ple_hist.as_raw(), st)
            .map_err(|e| e.to_string())?;
        if let (Some(dst), Some(src)) = (dr_rk.as_mut(), prefix_buf.dr_rk.as_ref()) {
            self.drv
                .memcpy_d2h_async_at(dst, src.as_raw(), st)
                .map_err(|e| e.to_string())?;
        }
        if let (Some(dst), Some(src)) = (dr_rv.as_mut(), prefix_buf.dr_rv.as_ref()) {
            self.drv
                .memcpy_d2h_async_at(dst, src.as_raw(), st)
                .map_err(|e| e.to_string())?;
        }
        for ai in 0..na {
            let src_off = (ai * layer_kv_stride) as u64;
            let dst = ai * len_kv..(ai + 1) * len_kv;
            self.drv
                .memcpy_d2h_async_at(&mut kq[dst.clone()], self.b.kq + src_off, st)
                .map_err(|e| e.to_string())?;
            self.drv
                .memcpy_d2h_async_at(&mut vq[dst], self.b.vq + src_off, st)
                .map_err(|e| e.to_string())?;
        }
        // FP16 KV 모드에서는 b.ks/b.vs가 청크 프리필 스크래치 풀로 재활용되므로 INT8 모드에서만 보존한다.
        if !self.cfg.kv_fp16 {
            let layer_sc_stride = ctx * KV_SCALE_BYTES;
            for ai in 0..na {
                let src_off = (ai * layer_sc_stride) as u64;
                let dst = ai * len_sc..(ai + 1) * len_sc;
                self.drv
                    .memcpy_d2h_async_at(&mut ks[dst.clone()], self.b.ks + src_off, st)
                    .map_err(|e| e.to_string())?;
                self.drv
                    .memcpy_d2h_async_at(&mut vs[dst], self.b.vs + src_off, st)
                    .map_err(|e| e.to_string())?;
            }
        }
        if let (Some(qs), Some(blkk)) = (&self.qsa, qsa_blkk.as_mut()) {
            let layer_blk_stride = qs.stride() * 128 * 2;
            for ai in 0..na {
                let src_off = (ai * layer_blk_stride) as u64;
                let dst = ai * len_blk..(ai + 1) * len_blk;
                self.drv
                    .memcpy_d2h_async_at(&mut blkk[dst], qs.blkk_ptr() + src_off, st)
                    .map_err(|e| e.to_string())?;
            }
        }
        st.synchronize().map_err(|e| e.to_string())?;
        sync_guard.1 = false;
        drop(sync_guard);
        Ok(Qwen4PrefixHostDump {
            checkpoint_len,
            kv_fp16: self.cfg.kv_fp16,
            gdn_s,
            gdn_ring,
            ple_hist,
            dr_rk,
            dr_rv,
            kq,
            vq,
            ks,
            vs,
            qsa_blkk,
        })
    }

    /// Host RAM 스냅샷을 `dst_buf` 및 VRAM KV/QSA 버퍼로 H2D 복원하고 활성 GPU 상태(`b.gdn_s` 등)에 반영한다.
    pub fn upload_prefix_snapshot(
        &self,
        dump: &Qwen4PrefixHostDump,
        dst_buf: &PrefixStateBuf<'d>,
        dr: Option<&crate::qwen4_dflash::Qwen4Drafter<'_, 'd>>,
    ) -> Result<(), String> {
        let sp = dump.checkpoint_len;
        if sp == 0 || sp % 4 != 0 || sp > self.cfg.max_ctx {
            return Err(format!("Qwen4 Prefix H2D 체크포인트 범위 오류: {sp}"));
        }
        if dump.kv_fp16 != self.cfg.kv_fp16 {
            return Err("Qwen4 Prefix H2D KV dtype 불일치".into());
        }
        if dump.gdn_s.len() != dst_buf.gdn_s.len()
            || dump.gdn_ring.len() != dst_buf.gdn_ring.len()
            || dump.ple_hist.len() != dst_buf.ple_hist.len()
        {
            return Err("Qwen4 Prefix H2D 재귀 상태 크기 불일치".into());
        }
        if dump.dr_rk.is_some() != dst_buf.dr_rk.is_some()
            || dump.dr_rv.is_some() != dst_buf.dr_rv.is_some()
        {
            return Err("Qwen4 Prefix H2D 드래프터 구성 불일치".into());
        }
        if dump.qsa_blkk.is_some() != self.qsa.is_some() {
            return Err("Qwen4 Prefix H2D QSA 구성 불일치".into());
        }
        let na = self.attn_index.iter().flatten().count();
        let ctx = self.cfg.max_ctx;
        let kvb = if self.cfg.kv_fp16 { 2 } else { 1 };
        let layer_kv_stride = ctx * KV_TOK_BYTES * kvb;
        let len_kv = sp * KV_TOK_BYTES * kvb;
        if dump.kq.len() != na * len_kv || dump.vq.len() != na * len_kv {
            return Err("Qwen4 Prefix H2D KV 크기 불일치".into());
        }
        if !self.cfg.kv_fp16 {
            let len_sc = sp * KV_SCALE_BYTES;
            if dump.ks.len() != na * len_sc || dump.vs.len() != na * len_sc {
                return Err("Qwen4 Prefix H2D KV 스케일 크기 불일치".into());
            }
        }
        let st = &self.stream;
        struct SyncOnDrop<'a, 'd>(&'a CudaStream<'d>, bool);
        impl Drop for SyncOnDrop<'_, '_> {
            fn drop(&mut self) {
                if self.1 {
                    let _ = self.0.synchronize();
                }
            }
        }
        let mut sync_guard = SyncOnDrop(st, true);
        self.drv
            .memcpy_h2d_async_at(dst_buf.gdn_s.as_raw(), &dump.gdn_s, st)
            .map_err(|e| e.to_string())?;
        self.drv
            .memcpy_h2d_async_at(dst_buf.gdn_ring.as_raw(), &dump.gdn_ring, st)
            .map_err(|e| e.to_string())?;
        self.drv
            .memcpy_h2d_async_at(dst_buf.ple_hist.as_raw(), &dump.ple_hist, st)
            .map_err(|e| e.to_string())?;
        if let (Some(src), Some(dst)) = (&dump.dr_rk, &dst_buf.dr_rk) {
            if src.len() != dst.len() {
                return Err("Qwen4 Prefix H2D dr_rk 크기 불일치".into());
            }
            self.drv
                .memcpy_h2d_async_at(dst.as_raw(), src, st)
                .map_err(|e| e.to_string())?;
        }
        if let (Some(src), Some(dst)) = (&dump.dr_rv, &dst_buf.dr_rv) {
            if src.len() != dst.len() {
                return Err("Qwen4 Prefix H2D dr_rv 크기 불일치".into());
            }
            self.drv
                .memcpy_h2d_async_at(dst.as_raw(), src, st)
                .map_err(|e| e.to_string())?;
        }
        for ai in 0..na {
            let dst_off = (ai * layer_kv_stride) as u64;
            let src = ai * len_kv..(ai + 1) * len_kv;
            self.drv
                .memcpy_h2d_async_at(self.b.kq + dst_off, &dump.kq[src.clone()], st)
                .map_err(|e| e.to_string())?;
            self.drv
                .memcpy_h2d_async_at(self.b.vq + dst_off, &dump.vq[src], st)
                .map_err(|e| e.to_string())?;
        }
        if !self.cfg.kv_fp16 {
            let layer_sc_stride = ctx * KV_SCALE_BYTES;
            let len_sc = sp * KV_SCALE_BYTES;
            for ai in 0..na {
                let dst_off = (ai * layer_sc_stride) as u64;
                let src = ai * len_sc..(ai + 1) * len_sc;
                self.drv
                    .memcpy_h2d_async_at(self.b.ks + dst_off, &dump.ks[src.clone()], st)
                    .map_err(|e| e.to_string())?;
                self.drv
                    .memcpy_h2d_async_at(self.b.vs + dst_off, &dump.vs[src], st)
                    .map_err(|e| e.to_string())?;
            }
        }
        if let (Some(qs), Some(blkk)) = (&self.qsa, &dump.qsa_blkk) {
            let blocks = sp / 4;
            let layer_blk_stride = qs.stride() * 128 * 2;
            let len_blk = blocks * 128 * 2;
            if blkk.len() != na * len_blk {
                return Err("Qwen4 Prefix H2D QSA blkk 크기 불일치".into());
            }
            for ai in 0..na {
                let dst_off = (ai * layer_blk_stride) as u64;
                let src = ai * len_blk..(ai + 1) * len_blk;
                self.drv
                    .memcpy_h2d_async_at(qs.blkk_ptr() + dst_off, &blkk[src], st)
                    .map_err(|e| e.to_string())?;
            }
        }
        self.restore_prefix_state(dst_buf, dr)?;
        // 멀티모달 요청 직후 텍스트 RAM 캐시를 복원할 때 이전 요청의 M-RoPE 오프셋·카운터 잔류를 방지한다.
        zero_fill(self.drv, st, self.b.counter, 16)?;
        zero_fill(self.drv, st, self.b.rope_delta, 16)?;
        if let Some(fq) = &self.fq2 {
            zero_fill(self.drv, st, fq.hc_cnt, 64)?;
        }
        st.synchronize().map_err(|e| e.to_string())?;
        sync_guard.1 = false;
        Ok(())
    }

    /// 총 상태/스크래치 VRAM(가중치 제외) 바이트.
    pub fn state_bytes(&self) -> usize {
        self.keep.iter().map(|b| b.len()).sum()
    }

    /// 새 시퀀스 시작: GDN 상태·conv 링·PLE 히스토리·라우터 카운터를 0으로 되돌린다(KV는 pos 기반이라 불필요).
    pub fn reset(&self) -> Result<(), String> {
        let b = &self.b;
        let ng = self.gdn_index.iter().flatten().count();
        zero_fill(self.drv, &self.stream, b.gdn_s, ng * 32 * 16384 * 4)?;
        zero_fill(self.drv, &self.stream, b.gdn_ring, ng * GDN_RING_SLOTS * WIDE * 4)?;
        zero_fill(self.drv, &self.stream, b.ple_hist, PLE_HIST_SLOTS * WIDE * 4)?;
        zero_fill(self.drv, &self.stream, b.counter, 16)?;
        zero_fill(self.drv, &self.stream, b.rope_delta, 16)?;
        if let Some(fq) = &self.fq2 {
            zero_fill(self.drv, &self.stream, fq.hc_cnt, 64)?;
        }
        self.reset_verify()?;
        Ok(())
    }

    /// M-RoPE 디코드 위치 오프셋을 설정한다(텍스트=0, 이미지=mrope_delta; 그래프 무효화 불필요).
    pub fn set_mrope_delta(&self, delta: i32) -> Result<(), String> {
        let bytes = delta.to_le_bytes();
        self.drv
            .memcpy_h2d_async_at(self.b.rope_delta, &bytes, &self.stream)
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
        }
    }

    // ───────────────────────────── 호스트 입력 ─────────────────────────────

    /// 위치 `pos`(= `tokens.len()-1` 또는 임의 위치)의 임베딩 행·PLE n-gram 임베딩을 0-alloc으로 채운다.
    #[inline]
    pub(crate) fn token_inputs_into(
        &self,
        tokens: &[u32],
        pos: usize,
        emb_dst: &mut [f32; D],
        ple_dst: &mut [f32; PLE_DIM],
    ) -> Result<(), String> {
        token_inputs_into(&self.w.host, &self.ple_hash, self.ple_rows_per_shard, tokens, pos, emb_dst, ple_dst)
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
        if m > 8 || m * D * 4 > ple_off || ple_off > buf.len().saturating_sub(m * PLE_DIM * 4) {
            return Err("호스트 입력 버퍼 범위 오류".into());
        }
        // 1) 직렬: 해시로 행 목록과 겹치지 않는 목적지 구간을 정한다(디스크 접근 없음).
        let mut rows: Vec<(Row, usize, usize)> = Vec::with_capacity(m * 17);
        for i in 0..m {
            rows.push((Row::Emb(tokens[pos + i] as usize), i * D * 4, D));
            let mut col = 0usize;
            for r in qwen4_ple_rows(&self.ple_hash, tokens, pos + i) {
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
        let res = self.resp();
        let mut p = kargs![res, blk, inj];
        unsafe { self.lay.launch("qwen4_hc_combine_f32", [32, 1, 1], 256, 0, &self.stream, &mut p) }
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
        let ring = b.gdn_ring + (gi * GDN_RING_SLOTS * WIDE * 4) as u64;
        let s = b.gdn_s + (gi * 32 * 16384 * 4) as u64;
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

    fn full_attn(&self, l: usize, a: &crate::qwen4_weights::Qwen4FullAttn, max_ctx: usize) -> Result<u64, String> {
        let b = &self.b;
        let ai = self.attn_index[l].ok_or("Attn 인덱스")?;
        self.gemv_lin(if self.fq2.is_some() { b.blk_in } else { b.xrot }, &a.q_proj, b.qrot)?;
        self.gemv_bf16(b.blk_in, &a.k_proj, b.kraw)?;
        self.gemv_bf16(b.blk_in, &a.v_proj, b.vraw)?;
        let (qr, qo, kr, vr, qn, kn, meta) =
            (b.qrot, a.q_proj.out_signs, b.kraw, b.vraw, a.q_norm.ptr, a.k_norm.ptr, b.inbuf + OFF_META);
        let (qb, gb) = (b.qbuf, b.gbuf);
        let kvb = if self.cfg.kv_fp16 { 2 } else { 1 };
        let kvm = if self.cfg.kv_fp16 { 1i32 } else { 0i32 };
        let kvo = (ai * max_ctx * KV_TOK_BYTES * kvb) as u64;
        let so = (ai * max_ctx * KV_SCALE_BYTES) as u64;
        let (kq, ks, vq, vs) = (b.kq + kvo, b.ks + so, b.vq + kvo, b.vs + so);
        let (zero_ptr, rd) = (0u64, b.rope_delta);
        let mut p = kargs![qr, qo, kr, vr, qn, kn, meta, qb, gb, kq, ks, vq, vs, kvm, zero_ptr, rd];
        unsafe { self.lay.launch("qwen4_attn_prep_kv_mrope_f32", [18, 1, 1], 256, 0, &self.stream, &mut p)? };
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
            (p.norm_key.ptr, p.norm_query.ptr, p.norm_conv.ptr, p.conv1d.ptr, b.ple_hist, b.inbuf + OFF_META);
        let (gs, mode) = (self.v8.ple_gated_ptr(), 0i32);
        let mut a = kargs![res, kr, vr, ko, vo, nk, nq, nc, cw, hist, meta, gs, mode];
        unsafe { self.lay.launch("qwen4_ple_fused_f32", [1, 1, 1], 1024, 0, &self.stream, &mut a) }
    }

    fn head(&self, pend: Option<Pend>) -> Result<(), String> {
        let b = &self.b;
        let fm = &self.w.final_mixer;
        let lm = &self.w.lm_head;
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
            if l == 1 {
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
                Qwen4Mixer::Full(a) => self.full_attn(l, a, self.cfg.max_ctx)?,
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
