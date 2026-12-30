//! Qwen4 FITQ2 2장 PP의 적재·소유권. 단일 GPU의 프로세스 수명 자원과 분리한다.
use super::*;
use crate::engine::PpHealthInfo;
use ds_core::fitq2_pack::Fitq2Pack;
use ds_cuda::qwen4_weights::Qwen4Stage;
use ds_cuda::{PpBridge, PpEndpoint, PpPlan};
use std::cell::RefCell;
use std::ptr::NonNull;
use std::sync::Arc;

type Weights = Qwen4Weights<'static>;
type Exec = Qwen4Exec<'static>;
type Chunk = ChunkPrefill<'static, 'static>;

fn err(e: impl ToString) -> String {
    e.to_string()
}

/// 실행기 → 가중치 → 드라이버 참조가 가리키는 힙 주소를 고정한다.
/// 내부 'static 참조는 런타임 밖으로 내보내지 않는다. 소유자는 선언 순서대로 해제된다.
struct Owned<T>(NonNull<T>);

impl<T> Owned<T> {
    fn new(value: T) -> Self {
        Self(NonNull::new(Box::into_raw(Box::new(value))).unwrap())
    }

    /// SAFETY: 참조의 모든 사용이 소유자의 drop 전에 끝나야 한다.
    unsafe fn get(&self) -> &'static T {
        unsafe { self.0.as_ref() }
    }
}

impl<T> Drop for Owned<T> {
    fn drop(&mut self) {
        // SAFETY: new에서 얻은 유일한 소유 포인터다. 의존 자원은 먼저 해제했다.
        unsafe { drop(Box::from_raw(self.0.as_ptr())) }
    }
}

struct Context {
    drv: &'static CudaDriver,
    dev: i32,
    ep: PpEndpoint,
}

impl Context {
    fn bind(&self) -> Result<(), String> {
        self.drv
            .ctx_set_current(self.ep.context as CUcontext)
            .map_err(err)
    }

    fn free(&self) -> Result<u64, String> {
        self.bind()?;
        self.drv.mem_get_info().map(|(free, _)| free).map_err(err)
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        if let Err(e) = self.drv.primary_ctx_release(self.dev) {
            eprintln!("[qwen4-pp] GPU {} 컨텍스트 해제 실패: {e}", self.dev);
        }
    }
}

struct Stage {
    // 순서 유지: Drop에서 컨텍스트를 바인딩한 뒤 Pinned → 청크 → 실행기 → 가중치 → 컨텍스트.
    bridge: Option<RefCell<PpBridge<'static>>>,
    vision: Option<Owned<Qwen4VisionExec<'static>>>,
    chunk: Option<Owned<Chunk>>,
    exec: Option<Owned<Exec>>,
    weights: Option<Owned<Weights>>,
    ctx: Context,
    before: u64,
}

impl Stage {
    fn new(drv: &'static CudaDriver, ordinal: i32) -> Result<Self, String> {
        let dev = drv.device(ordinal).map_err(err)?;
        let ep = PpEndpoint::new(ordinal, drv.primary_ctx_retain(dev).map_err(err)?);
        let ctx = Context { drv, dev, ep };
        let before = ctx.free()?;
        Ok(Self {
            bridge: None,
            vision: None,
            chunk: None,
            exec: None,
            weights: None,
            ctx,
            before,
        })
    }

    fn load(&mut self, dir: &Path, pack: Arc<Fitq2Pack>, spec: Qwen4Stage) -> Result<(), String> {
        self.ctx.bind()?;
        let weights = Qwen4Weights::load_stage(self.ctx.drv, dir, pack, spec, Instant::now())?;
        self.weights = Some(Owned::new(weights));
        Ok(())
    }

    fn weights(&self) -> &'static Weights {
        // SAFETY: load 후 한 번만 설치하고 실행기보다 늦게 해제한다.
        unsafe { self.weights.as_ref().unwrap().get() }
    }

    fn exec(&self) -> &'static Exec {
        // SAFETY: 실행기는 청크와 런타임의 마지막 호출보다 오래 산다.
        unsafe { self.exec.as_ref().unwrap().get() }
    }

    fn chunk(&self) -> &'static Chunk {
        // SAFETY: 청크 참조는 런타임 내부에서만 사용한다.
        unsafe { self.chunk.as_ref().unwrap().get() }
    }

    fn init(&mut self, cfg: ExecConfig, near: usize, m: usize) -> Result<(), String> {
        self.ctx.bind()?;
        self.exec = Some(Owned::new(Qwen4Exec::new_slots_far(
            self.ctx.drv,
            self.weights(),
            cfg,
            1,
            near,
        )?));
        self.chunk = Some(Owned::new(ChunkPrefill::new(self.exec(), m, false)?));
        Ok(())
    }

    fn used(&self) -> Result<u64, String> {
        Ok(self.before.saturating_sub(self.ctx.free()?))
    }
}

impl Drop for Stage {
    fn drop(&mut self) {
        // 생성 도중 실패해도 이미 설치한 자원은 이 GPU에서만 해제한다.
        if let Err(e) = self.ctx.bind() {
            // 다른 GPU가 current인 채로 해제하지 않는다. Primary Context 참조만 반환한다.
            eprintln!("[qwen4-pp] GPU {} 해제 전 바인딩 실패: {e}", self.ctx.dev);
            std::mem::forget(self.bridge.take());
            std::mem::forget(self.vision.take());
            std::mem::forget(self.chunk.take());
            std::mem::forget(self.exec.take());
            std::mem::forget(self.weights.take());
        } else if self.exec.is_some() {
            let _ = self.exec().synchronize_for_drop();
        }
    }
}

pub(super) struct Pipeline {
    second: Stage,
    first: Stage,
    _driver: Owned<CudaDriver>,
    plan: PpPlan,
    pub(super) info: Option<PpHealthInfo>,
}

/// 두 GPU의 가용 KV 예산을 FullAttn 10층 기준으로 환산한다. GDN·청크는 고정 예약에 포함된다.
fn kv_budget(budgets: [u64; 2], stages: &[Qwen4Stage; 2]) -> u64 {
    let full = Qwen4Stage::LAYERS / Qwen4Stage::FULL_INTERVAL;
    stages
        .iter()
        .zip(budgets)
        .filter_map(|(stage, bytes)| {
            bytes
                .saturating_mul(full as u64)
                .checked_div(stage.full_count() as u64)
        })
        .min()
        .unwrap_or(0)
}

pub(super) fn validate(slots: usize, fitq2: bool) -> Result<(), String> {
    if slots != 1 {
        return Err(format!(
            "Qwen4 DS_PP_DEVICES 2장은 DS_MAX_RUNNING=1 전용입니다(입력 {slots})"
        ));
    }
    if !fitq2 {
        return Err("Qwen4 DS_PP_DEVICES 2장은 FITQ 2.0 팩 전용입니다".into());
    }
    Ok(())
}

impl Pipeline {
    pub(super) fn load(drv: CudaDriver, devices: [i32; 2], dir: &Path) -> Result<Self, String> {
        let driver = Owned::new(drv);
        // SAFETY: 지역 변수도 Pipeline 필드도 second → first → driver 순으로 해제된다.
        let drv = unsafe { driver.get() };
        let mut first = Stage::new(drv, devices[0])?;
        let mut second = Stage::new(drv, devices[1])?;
        let plan = PpPlan::from_env(Qwen4Stage::LAYERS, Qwen4Stage::FULL_INTERVAL, |_| {
            Ok((first.before, second.before))
        })?
        .filter(|p| p.devices == devices)
        .ok_or("Qwen4 PP 초기화 중 DS_PP_DEVICES 변경")?;
        let [s0, s1] = Qwen4Stage::partition(&plan)?;
        let pack = Arc::new(Fitq2Pack::open(dir).map_err(err)?);
        first.load(dir, pack.clone(), s0)?;
        second.load(dir, pack, s1)?;
        second.bridge = Some(RefCell::new(
            PpBridge::new(drv, first.ctx.ep, drv, second.ctx.ep).map_err(err)?,
        ));
        Ok(Self {
            second,
            first,
            _driver: driver,
            plan,
            info: None,
        })
    }

    pub(super) fn stage0(&self) -> (&'static CudaDriver, usize, &'static Weights) {
        (
            self.first.ctx.drv,
            self.first.ctx.ep.context,
            self.first.weights(),
        )
    }

    pub(super) fn free_mib(&self) -> u64 {
        self.first.before.min(self.second.before) >> 20
    }

    pub(super) fn kv_budget(&self, fp16: bool, limit: Option<u64>) -> Result<u64, String> {
        let mut budgets = [0; 2];
        for (i, stage) in [&self.first, &self.second].into_iter().enumerate() {
            let free = (stage.before >> 20).min(limit.unwrap_or(u64::MAX));
            let used = stage.used()?;
            let available = free.saturating_sub(fitq2_reserve_mib(free, fp16)) << 20;
            if available <= used {
                return Err(format!(
                    "Qwen4 PP GPU {} 가중치·스크래치 VRAM 부족",
                    stage.ctx.dev
                ));
            }
            budgets[i] = available - used;
        }
        Ok(kv_budget(budgets, &Qwen4Stage::partition(&self.plan)?))
    }

    pub(super) fn head_weights(&self) -> &'static Weights {
        self.second.weights()
    }

    pub(super) fn head(&self) -> &'static Exec {
        self.second.exec()
    }

    pub(super) fn init(
        &mut self,
        cfg: ExecConfig,
        near: usize,
        m: usize,
    ) -> Result<(&'static Exec, &'static Chunk), String> {
        self.first.init(cfg.clone(), near, m)?;
        self.second.init(cfg, near, m)?;
        self.first.ctx.bind()?;
        Ok((self.first.exec(), self.first.chunk()))
    }

    pub(super) fn vision(
        &mut self,
        v: Qwen4VisionExec<'static>,
    ) -> &'static Qwen4VisionExec<'static> {
        self.first.vision = Some(Owned::new(v));
        // SAFETY: 비전 실행기는 첫 GPU에서 청크보다 먼저 해제된다.
        unsafe { self.first.vision.as_ref().unwrap().get() }
    }

    pub(super) fn finish(&mut self, near: usize) -> Result<(), String> {
        let info = PpHealthInfo {
            devices: self.plan.devices,
            split_layer: self.plan.split as u32,
            transport: self
                .second
                .bridge
                .as_ref()
                .unwrap()
                .borrow()
                .transport()
                .as_str(),
            stage1_vram_bytes: self.second.used()?,
            stage0_vram_bytes: self.first.used()?,
            near_cells: near.try_into().map_err(err)?,
        };
        eprintln!("[qwen4-pp] {info:?} 단일 슬롯 eager, Graph·Spec·Prefix 비활성");
        self.info = Some(info);
        Ok(())
    }

    pub(super) fn state_bytes(&self) -> usize {
        self.head().state_bytes() + self.second.chunk().scratch_bytes()
    }

    pub(super) fn prefill(
        &self,
        tokens: &[u32],
        want_logits: bool,
        mm: Option<(&HashMap<usize, Vec<f32>>, &[[i32; 3]], i32)>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<ds_cuda::qwen4_prefill::PrefillOut, String> {
        self.first.chunk().prefill_pp(
            self.second.chunk(),
            &mut self.second.bridge.as_ref().unwrap().borrow_mut(),
            self.first.ctx.ep.context as CUcontext,
            tokens,
            want_logits,
            mm,
            cancel,
        )
    }

    pub(super) fn step(&self, tokens: &[u32], pos: usize) -> Result<(), String> {
        self.first.exec().step_pp(
            self.head(),
            &mut self.second.bridge.as_ref().unwrap().borrow_mut(),
            tokens,
            pos,
        )
    }

    pub(super) fn reset_head(&self) -> Result<(), String> {
        self.second.ctx.bind()?;
        self.head().synchronize()?;
        self.head().reset()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pp_rejects_batch_and_legacy_packs_before_cuda() {
        assert_eq!(validate(1, true), Ok(()));
        for n in 2..=4 {
            assert!(validate(n, true).unwrap_err().contains("DS_MAX_RUNNING=1"));
        }
        assert!(validate(1, false).unwrap_err().contains("FITQ 2.0"));
    }

    #[test]
    fn pp_near_budget_is_limited_by_either_gpu() {
        let stages = Qwen4Stage::partition(&PpPlan {
            devices: [0, 1],
            split: 28,
            n_layers: 40,
        })
        .unwrap();
        assert_eq!(kv_budget([700, 600], &stages), 1000);
        assert_eq!(kv_budget([1400, 300], &stages), 1000);
        assert_eq!(kv_budget([1400, 0], &stages), 0);
    }

    #[test]
    fn pp_eager_and_cache_guards() {
        let src = include_str!("../gpu_runtime.rs").replace("\r\n", "\n");
        for needle in [
            "pp.is_none() && qwen4_spec_decode_enabled_from",
            "pp.is_none() && qwen4_adaptive_spec_enabled_from",
            "pp.is_none() && qwen4_prefix_cache_enabled_from",
            "let shared_prefix_env = if max_running > 1",
            "pp.step(&st.seq, pos)\n        } else {\n            self.exec.step_graph",
            "pp.prefill(prompt, need_host_logits, None, cancel)?",
        ] {
            assert!(src.contains(needle), "PP 분기 누락: {needle}");
        }
    }

    #[test]
    fn pp_drop_order_is_receiver_then_sender_then_driver() {
        // Rust 구조체 필드는 선언 순서대로 Drop된다. 실패 경로도 동일한 Stage를 사용한다.
        let src = include_str!("pp.rs").split("#[cfg(test)]").next().unwrap();
        for (start, fields) in [
            ("struct Pipeline {", &["second:", "first:", "_driver:"][..]),
            (
                "struct Stage {",
                &["bridge:", "vision:", "chunk:", "exec:", "weights:", "ctx:"][..],
            ),
        ] {
            let mut rest = src.split_once(start).unwrap().1.split('}').next().unwrap();
            for field in fields {
                rest = rest.split_once(field).unwrap().1;
            }
        }
        let drop_stage = src.split_once("impl Drop for Stage").unwrap().1;
        assert!(
            drop_stage.find("self.ctx.bind()").unwrap()
                < drop_stage.find("self.exec().synchronize_for_drop()").unwrap()
        );
    }
}
