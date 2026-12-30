//! Muse 2장 Pipeline Parallel(PP) — 공용 [`ds_cuda::pp`] 인프라 위의 Muse 결합부.
//!
//! - 스테이지 0(GPU `d0`): 임베딩 + 층 `[0..split)`. 기존 `MuseGpuState` 필드(세션·KV 풀·스크래치)를
//!   그대로 쓰되 KV 풀은 자기 층 수만큼만 할당한다(엔진 `plan.memory`를 스테이지 0 계획으로 대체).
//! - 스테이지 1(GPU `d1`): 층 `[split..52)` + final_norm + LM-head ([`MusePpStage1`]).
//! - 경계: 잔차 `attn_norm_in`(`M × hidden × 4 B`)만 [`PpBridge`]로 전송한다.
//! - KV 바인딩은 스테이지 로컬 인덱스(`compose_layer_bindings_at(layer, layer_start, …)`)라
//!   단일 GPU(`layer_start = 0`)는 기존과 비트 단위로 동일하다.
//!
//! 1차 범위: 단일 슬롯(`DS_MAX_RUNNING=1`) Prefill(청크) + AR M=1 디코드, eager 실행.
//! PP 모드에서는 CUDA Graph·DFlash2 Spec·Prefix/RAM/블록 KV 캐시를 명시적으로 끈다(후속 PP-P2).
use super::*;
use std::ops::Range;

use ds_core::GenerationArena as _;
use ds_cuda::{PpBridge, PpEndpoint, PpPlan, PpSide};

/// Muse 블록(SWA×3 + Global) 경계 정렬 배수.
pub(super) const MUSE_PP_ALIGN: usize = 4;
/// 자동 KV 산정 시 허용하는 최소 Near 셀(이보다 작으면 기동 거부).
const MUSE_PP_MIN_NEAR_CELLS: u32 = 4_096;
/// Near 셀 산정 단위(Global 블록 바운드 64토큰 정렬).
const MUSE_PP_NEAR_ALIGN: u32 = 64;

/// `/health` `pp` 필드 원천.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MusePpInfo {
    pub devices: [i32; 2],
    pub split_layer: u32,
    pub transport: &'static str,
    /// 스테이지별 이 엔진이 점유한 VRAM(적재 전후 `cuMemGetInfo` 여유량 차이).
    pub stage0_vram_bytes: u64,
    pub stage1_vram_bytes: u64,
    /// 병목 스테이지 기준으로 확정한 Near(VRAM 상주) KV 셀.
    pub near_cells: u32,
}

/// `DS_PP_DEVICES`가 2장 PP를 요청했는지(형식 오류는 그대로 전달).
pub(super) fn pp_requested() -> std::result::Result<bool, String> {
    ds_cuda::parse_pp_devices(std::env::var("DS_PP_DEVICES").ok().as_deref()).map(|d| d.is_some())
}

/// 스테이지 0 디바이스 순번(PP 미지정이면 0 — 기존 경로).
pub(super) fn stage0_device() -> std::result::Result<i32, MuseExecError> {
    ds_cuda::parse_pp_devices(std::env::var("DS_PP_DEVICES").ok().as_deref())
        .map(|d| d.map_or(0, |[d0, _]| d0))
        .map_err(MuseExecError::InvalidConfig)
}

/// 전역 층 `[start, end)`의 Global NoPE 층 수(`layer % 4 == 3`; `[0, l)`에는 `l / 4`개).
pub(super) fn muse_globals_in(start: u32, end: u32) -> u32 {
    (end / 4).saturating_sub(start / 4)
}

fn add(a: u64, b: u64, what: &str) -> std::result::Result<u64, String> {
    a.checked_add(b).ok_or_else(|| format!("Muse PP {what} 합산 오버플로"))
}

fn mul(a: u64, b: u64, what: &str) -> std::result::Result<u64, String> {
    a.checked_mul(b).ok_or_else(|| format!("Muse PP {what} 곱셈 오버플로"))
}

/// Near 셀 수를 바꾼 전체 메모리 계획(Far는 Pinned 호스트라 `far_cells`만 보정).
pub(super) fn muse_with_near_cells(
    memory: &MusePlan,
    meta: &MuseMeta,
    near_cells: u32,
) -> std::result::Result<MusePlan, String> {
    let near_cells = near_cells.min(memory.max_context);
    let far_cells = memory.max_context - near_cells;
    let globals = u64::from(meta.num_global_layers);
    let cell = memory.kv_cell_bytes;
    Ok(MusePlan {
        near_cells,
        far_cells,
        near_kv_bytes: mul(mul(u64::from(near_cells), globals, "Near")?, cell, "Near KV")?,
        pinned_far_kv_bytes: mul(mul(u64::from(far_cells), globals, "Far")?, cell, "Far KV")?,
        ..*memory
    })
}

/// 전역 층 범위 `layers`만 맡는 스테이지의 KV/스크래치/Pinned 계획.
///
/// Near KV·SWA 링·Global 바운드·Far Pinned·WindowKvScratch를 자기 층 수만큼만 잡는다.
/// PP 모드는 DFlash2를 끄므로 드래프터 링은 0 B다. 예산(`budget`)은 전체 계획 값을 유지한다
/// (스테이지 요구량 ≤ 전체 요구량).
pub(super) fn muse_stage_memory(
    memory: &MusePlan,
    meta: &MuseMeta,
    layers: Range<u32>,
) -> std::result::Result<MusePlan, String> {
    if layers.start >= layers.end || layers.end > meta.num_layers {
        return Err(format!("Muse PP 스테이지 층 범위 오류: {layers:?} / {}층", meta.num_layers));
    }
    let n_local = u64::from(layers.end - layers.start);
    let n_global = u64::from(muse_globals_in(layers.start, layers.end));
    let n_swa = n_local - n_global;
    let cell = memory.kv_cell_bytes;
    let window_per_layer = memory.window_scratch_bytes / u64::from(meta.num_layers);
    let global_bounds_bytes = if memory.global_bounds_bytes == 0 {
        0
    } else {
        let per_layer = mul(
            u64::from(memory.max_context / 64),
            mul(u64::from(meta.num_kv_heads), 272, "블록 바운드")?,
            "블록 바운드",
        )?;
        let raw = mul(per_layer, n_global, "Global 바운드")?;
        add(raw, 255, "Global 바운드 정렬")? & !255
    };
    Ok(MusePlan {
        near_kv_bytes: mul(mul(u64::from(memory.near_cells), n_global, "Near")?, cell, "Near KV")?,
        swa_ring_bytes: mul(mul(u64::from(meta.swa_window), n_swa, "SWA")?, cell, "SWA 링")?,
        drafter_ring_bytes: 0,
        window_scratch_bytes: mul(window_per_layer, n_local, "WindowKvScratch")?,
        global_bounds_bytes,
        pinned_far_kv_bytes: mul(mul(u64::from(memory.far_cells), n_global, "Far")?, cell, "Far KV")?,
        ..*memory
    })
}

/// 스테이지가 가중치 외에 디바이스에 잡는 바이트(KV 풀 + 스크래치 + 토큰 ID + 로짓).
pub(super) fn muse_stage_device_bytes(stage: &MusePlan) -> std::result::Result<u64, String> {
    let config = muse_arena_config(0, stage)?;
    let logits = mul(MUSE_VOCAB_SIZE, MAX_STEP_ROWS as u64 * 4, "로짓")?;
    let token_ids = u64::from(MUSE_PREFILL_BATCH_ROWS) * 4;
    add(
        add(add(config.kv_pool_bytes, config.scratch_bytes, "KV+스크래치")?, logits, "로짓")?,
        token_ids,
        "토큰 ID",
    )
}

/// 병목 스테이지(가중치 적재 후 여유 VRAM) 기준 Near 셀 상한을 정한다.
///
/// 요청 Near 셀(`memory.near_cells`)이 두 스테이지 모두에 들어가면 그대로, 아니면
/// 64토큰 정렬로 줄인다. `reserve`는 스테이지마다 남길 런타임 여유(cuBLAS·세션 버퍼 등).
pub(super) fn muse_pp_fit_near_cells(
    memory: &MusePlan,
    meta: &MuseMeta,
    split: u32,
    free: [u64; 2],
    reserve: u64,
) -> std::result::Result<u32, String> {
    let base = muse_with_near_cells(memory, meta, 0)?;
    let mut near = memory.near_cells;
    for (stage, range) in [0..split, split..meta.num_layers].into_iter().enumerate() {
        let n_global = u64::from(muse_globals_in(range.start, range.end));
        let fixed = muse_stage_device_bytes(&muse_stage_memory(&base, meta, range.clone())?)?;
        let avail = free[stage].saturating_sub(reserve);
        if avail < fixed {
            return Err(format!(
                "Muse PP 스테이지 {stage}(층 {range:?}) VRAM 부족: 여유 {} MiB < 고정 요구 {} MiB + 예약 {} MiB (DS_PP_SPLIT 조정 필요)",
                free[stage] >> 20,
                fixed >> 20,
                reserve >> 20
            ));
        }
        if n_global == 0 {
            continue;
        }
        let per_cell = mul(n_global, memory.kv_cell_bytes, "Near 셀")?;
        let cap = (avail - fixed) / per_cell;
        if cap < u64::from(near) {
            near = (cap as u32 / MUSE_PP_NEAR_ALIGN) * MUSE_PP_NEAR_ALIGN;
        }
    }
    if near < memory.near_cells && near < MUSE_PP_MIN_NEAR_CELLS {
        return Err(format!(
            "Muse PP 병목 스테이지 여유로 Near KV {near} 셀만 가능(< 최소 {MUSE_PP_MIN_NEAR_CELLS}, 요청 {}) — DS_PP_SPLIT 또는 DS_KV_RESIDENT 조정 필요",
            memory.near_cells
        ));
    }
    Ok(near)
}

/// 스테이지 1(GPU `d1`) 소유 상태. 필드 선언 순서 = drop 순서이며 `executor`가 마지막이다.
pub(super) struct MusePpStage1 {
    plan: PpPlan,
    /// 스테이지 0 메모리 계획(엔진 `plan.memory`를 이 값으로 대체, 층 `[0..split)`).
    pub(super) stage0_memory: MusePlan,
    /// 스테이지 1 실행 계획(층 `[split..52)`).
    exec_plan: MuseExecutionPlan,
    free_before: [u64; 2],
    vram_bytes: [u64; 2],
    bridge: PpBridge<'static>,
    fitq: FitqVramWeights<'static>,
    session: MuseGpuSession<'static>,
    kv_pool: Option<DeviceBuf<'static>>,
    scratch: Option<DeviceBuf<'static>>,
    pinned_host: Option<PinnedBuf<'static>>,
    token_ids: Option<DeviceBuf<'static>>,
    logits_dev: Option<DeviceBuf<'static>>,
    executor: Box<MuseGpuExecutor>,
}

impl Drop for MusePpStage1 {
    fn drop(&mut self) {
        // 스테이지 1 자원(세션·버퍼·Pinned)은 자기 컨텍스트를 current로 둔 채 반납한다.
        let _ = self.executor.driver().ctx_set_current(self.executor.context());
    }
}

/// 가중치 적재 전 단계: 스테이지 1 실행기 생성 + 가용 VRAM 기반 분할 확정.
pub(super) struct MusePpLoader {
    plan: PpPlan,
    free_before: [u64; 2],
    executor: Box<MuseGpuExecutor>,
}

fn mem_free(driver: &CudaDriver, context: ds_cuda::driver::CUcontext) -> std::result::Result<u64, String> {
    driver
        .ctx_set_current(context)
        .and_then(|_| driver.mem_get_info())
        .map(|(free, _)| free)
        .map_err(|e| format!("Muse PP VRAM 조회 실패: {e}"))
}

impl MusePpLoader {
    /// `DS_PP_DEVICES` 미지정이면 `Ok(None)`(단일 GPU 경로 그대로).
    pub(super) fn open(gpu: &MuseGpuState, slots: usize) -> std::result::Result<Option<Self>, String> {
        let Some([d0, d1]) =
            ds_cuda::parse_pp_devices(std::env::var("DS_PP_DEVICES").ok().as_deref())?
        else {
            return Ok(None);
        };
        if slots != 1 {
            return Err(format!(
                "DS_PP_DEVICES 2장 PP는 DS_MAX_RUNNING=1 전용(현재 {slots}) — 다중 슬롯 PP는 후속 단계"
            ));
        }
        if gpu.executor.device() != d0 {
            return Err(format!(
                "Muse PP 스테이지 0 디바이스 불일치: 실행기 {} != DS_PP_DEVICES[0]={d0}",
                gpu.executor.device()
            ));
        }
        let registry = ds_cuda::load_default_registry().map_err(|e| e.to_string())?;
        let executor = Box::new(
            MuseGpuExecutor::new_on_device(d1, registry, GenerationArena::new(ArenaConfig::default()))
                .map_err(|e| format!("Muse PP 스테이지 1(GPU {d1}) 실행기 생성 실패: {e}"))?,
        );
        let free1 = mem_free(executor.driver(), executor.context())?;
        let free0 = mem_free(gpu.executor.driver(), gpu.executor.context())?;
        let plan = PpPlan::from_env(MUSE_NUM_LAYERS as usize, MUSE_PP_ALIGN, |_| Ok((free0, free1)))?
            .ok_or_else(|| "DS_PP_DEVICES 재해석 불일치".to_string())?;
        eprintln!(
            "[pp] Muse 2장 PP: GPU{d0} 층 [0..{}) + GPU{d1} 층 [{}..{}) (여유 VRAM {} / {} MiB) — Graph·Spec·Prefix 캐시 비활성, eager",
            plan.split,
            plan.split,
            plan.n_layers,
            free0 >> 20,
            free1 >> 20
        );
        Ok(Some(Self { plan, free_before: [free0, free1], executor }))
    }

    pub(super) fn split(&self) -> usize {
        self.plan.split
    }

    /// 스테이지 1 가중치·KV·스크래치·세션·브리지를 구성하고 스테이지 0 메모리 계획을 돌려준다.
    ///
    /// 호출 전 스테이지 0 가중치가 적재되어 있어야 한다(병목 스테이지 여유 측정).
    /// 반환 시 스테이지 0 컨텍스트가 current다.
    pub(super) fn finish(
        self,
        driver0: &'static CudaDriver,
        context0: ds_cuda::driver::CUcontext,
        target: std::sync::Arc<ds_core::fitq2_pack::Fitq2Pack>,
        memory: &MusePlan,
        meta: &MuseMeta,
    ) -> std::result::Result<MusePpStage1, String> {
        let Self { plan, free_before, mut executor } = self;
        let split = plan.split as u32;
        let context1 = executor.context();
        // SAFETY: `executor`는 Box라 `MusePpStage1`로 이동해도 주소가 고정되며, 이 드라이버를
        // 빌리는 모든 자원은 `MusePpStage1` 필드 순서상 `executor`보다 먼저 drop된다.
        let driver1: &'static CudaDriver = unsafe { &*(executor.driver() as *const CudaDriver) };
        let fitq = FitqVramWeights::load_v2_range(
            driver1,
            context1,
            target,
            false,
            plan.stage_range(1),
            false,
            true,
        )
        .map_err(|e| format!("Muse PP 스테이지 1 가중치 적재 실패: {e}"))?;
        if fitq.layer_range() != plan.stage_range(1) {
            return Err(format!(
                "Muse PP 스테이지 1 층 범위 불일치: 적재 {:?} != 계획 {:?}(52층 팩 필요)",
                fitq.layer_range(),
                plan.stage_range(1)
            ));
        }
        let free = [mem_free(driver0, context0)?, mem_free(driver1, context1)?];
        let near = muse_pp_fit_near_cells(memory, meta, split, free, memory.runtime_reserve_bytes)?;
        if near != memory.near_cells {
            eprintln!(
                "[pp] 병목 스테이지 VRAM 기준 Near KV {} → {near} 셀(여유 {} / {} MiB)",
                memory.near_cells,
                free[0] >> 20,
                free[1] >> 20
            );
        }
        let full = muse_with_near_cells(memory, meta, near)?;
        let stage0_memory = muse_stage_memory(&full, meta, 0..split)?;
        let stage1_memory = muse_stage_memory(&full, meta, split..meta.num_layers)?;

        let mut arena = GenerationArena::new(muse_arena_config(0, &stage1_memory)?);
        let layout = arena
            .plan(stage1_memory.budget)
            .map_err(|e| format!("Muse PP 스테이지 1 아레나 예산 검증 실패: {e}"))?;
        arena
            .allocate(layout)
            .map_err(|e| format!("Muse PP 스테이지 1 아레나 선할당 실패: {e}"))?;
        let regions = arena
            .regions()
            .ok_or_else(|| "Muse PP 스테이지 1 아레나 영역 누락".to_string())?;
        *executor.arena_mut() = arena;
        // SAFETY: 위와 동일(세션은 `executor`보다 먼저 drop).
        let executor_ref: &'static MuseGpuExecutor =
            unsafe { &*(executor.as_ref() as *const MuseGpuExecutor) };
        let mut session = executor_ref
            .open_session()
            .map_err(|e| format!("Muse PP 스테이지 1 세션 생성 실패: {e}"))?;
        session
            .configure_fitq_with_bf16_head(fitq.lm_head, fitq.lm_head_bf16, fitq.lm_head_bf16_rows)
            .map_err(|e| format!("Muse PP 스테이지 1 세션 설정 실패: {e}"))?;
        driver1
            .ctx_set_current(context1)
            .map_err(|e| format!("Muse PP 스테이지 1 컨텍스트 설정 실패: {e}"))?;
        let alloc = |bytes: u64, what: &str| -> std::result::Result<Option<DeviceBuf<'static>>, String> {
            if bytes == 0 {
                return Ok(None);
            }
            let len = usize::try_from(bytes).map_err(|_| format!("Muse PP {what} usize 초과"))?;
            driver1
                .mem_alloc(len)
                .map(Some)
                .map_err(|e| format!("Muse PP 스테이지 1 {what} VRAM 할당 실패({bytes} B): {e}"))
        };
        let kv_pool = alloc(regions.kv_pages.size, "KV 풀")?;
        let scratch = alloc(regions.scratch.size, "스크래치")?;
        let token_ids = alloc(u64::from(MUSE_PREFILL_BATCH_ROWS) * 4, "토큰 ID")?;
        let logits_dev = alloc(MUSE_VOCAB_SIZE * MAX_STEP_ROWS as u64 * 4, "로짓")?;
        let pinned_host = if regions.pinned_host.size == 0 {
            None
        } else {
            let len = usize::try_from(regions.pinned_host.size)
                .map_err(|_| "Muse PP Pinned 크기 usize 초과".to_string())?;
            Some(
                driver1
                    .mem_host_alloc_with_flags(
                        len,
                        ds_cuda::CU_MEMHOSTALLOC_PORTABLE | ds_cuda::CU_MEMHOSTALLOC_DEVICEMAP,
                    )
                    .map_err(|e| format!("Muse PP 스테이지 1 Pinned 할당 실패: {e}"))?,
            )
        };
        let bridge = PpBridge::new(
            driver0,
            PpEndpoint::new(plan.devices[0], context0),
            driver1,
            PpEndpoint::new(plan.devices[1], context1),
        )
        .map_err(|e| format!("Muse PP 경계 전송기 초기화 실패: {e}"))?;
        let free1_after = mem_free(driver1, context1)?;
        driver0
            .ctx_set_current(context0)
            .map_err(|e| format!("Muse PP 스테이지 0 컨텍스트 복원 실패: {e}"))?;
        eprintln!(
            "[pp] 스테이지 1 준비: 층 [{split}..{}) 가중치 {} MiB, KV 풀 {} MiB, 스크래치 {} MiB, 전송 {}",
            meta.num_layers,
            fitq.vram_bytes >> 20,
            regions.kv_pages.size >> 20,
            regions.scratch.size >> 20,
            bridge.transport()
        );
        Ok(MusePpStage1 {
            plan,
            stage0_memory,
            exec_plan: MuseExecutionPlan { meta: meta.clone(), memory: stage1_memory },
            free_before,
            vram_bytes: [0, free_before[1].saturating_sub(free1_after)],
            bridge,
            fitq,
            session,
            kv_pool,
            scratch,
            pinned_host,
            token_ids,
            logits_dev,
            executor,
        })
    }
}

/// 스테이지 1 층 실행 단위.
pub(super) enum Stage1Step<'m> {
    /// 청크 프리필(`rows >= 2`, 시작 위치).
    Prefill { start_pos: u32 },
    /// AR M=1 디코드.
    Decode { meta: &'m StepMeta },
}

impl MusePpStage1 {
    pub(super) fn split(&self) -> u32 {
        self.plan.split as u32
    }

    pub(super) fn weights_bytes(&self) -> u64 {
        self.fitq.vram_bytes
    }

    /// 스테이지 0 세션 설정용 LM-head 메타(스테이지 0은 헤드 커널을 실행하지 않는다).
    pub(super) fn head_binding(&self) -> (ds_cuda::FitqProjBinding, u64, u32) {
        (self.fitq.lm_head, self.fitq.lm_head_bf16, self.fitq.lm_head_bf16_rows)
    }

    /// 스테이지 0 적재 완료 후 스테이지 0 점유 VRAM을 기록한다(스테이지 0 컨텍스트 current 전제).
    pub(super) fn record_stage0_vram(&mut self, driver0: &CudaDriver, context0: ds_cuda::driver::CUcontext) {
        if let Ok(free) = mem_free(driver0, context0) {
            self.vram_bytes[0] = self.free_before[0].saturating_sub(free);
        }
    }

    pub(super) fn info(&self) -> MusePpInfo {
        MusePpInfo {
            devices: self.plan.devices,
            split_layer: self.split(),
            transport: self.bridge.transport().as_str(),
            stage0_vram_bytes: self.vram_bytes[0],
            stage1_vram_bytes: self.vram_bytes[1],
            near_cells: self.stage0_memory.near_cells,
        }
    }

    fn regions_bases(&self) -> Result<(ArenaRegions, MuseArenaBases)> {
        let regions = self
            .executor
            .arena()
            .regions()
            .ok_or_else(|| EngineError::Gpu("Muse PP 스테이지 1 아레나 미할당".into()))?;
        Ok((
            regions,
            MuseArenaBases {
                kv: self.kv_pool.as_ref().map_or(0, DeviceBuf::as_raw),
                scratch: self.scratch.as_ref().map_or(0, DeviceBuf::as_raw),
                pinned: self.pinned_host.as_ref().map_or(0, |b| b.as_ptr() as u64),
            },
        ))
    }

    fn compose(&self, layer: u32, regions: &ArenaRegions, bases: MuseArenaBases) -> Result<MuseLayerBindings> {
        let weight = self
            .fitq
            .layer(layer as usize)
            .ok_or_else(|| EngineError::Gpu(format!("Muse PP 스테이지 1 층 {layer} 가중치 누락")))?;
        compose_layer_bindings_at(layer, self.split(), weight, regions, bases, &self.exec_plan)
    }

    /// 스테이지 0 잔차를 받아 스테이지 1 층 `[split..52)`을 실행하고 스테이지 1 첫 층 바인딩을 돌려준다.
    fn run_layers(
        &mut self,
        src_session: &MuseGpuSession<'static>,
        src_driver: &CudaDriver,
        src_residual: u64,
        rows: u32,
        step: Stage1Step<'_>,
    ) -> Result<MuseLayerBindings> {
        let (regions, bases) = self.regions_bases()?;
        let split = self.split();
        let first = self.compose(split, &regions, bases)?;
        let bytes = rows as usize * self.exec_plan.meta.hidden_size as usize * 4;
        self.bridge
            .copy(
                PpSide { driver: src_driver, stream: src_session.stream() },
                src_residual,
                PpSide { driver: self.executor.driver(), stream: self.session.stream() },
                first.attn_norm_in,
                bytes,
            )
            .map_err(|e| EngineError::Gpu(format!("Muse PP 경계 전송 실패({bytes} B): {e}")))?;
        let positions: Vec<u32> = match &step {
            Stage1Step::Prefill { start_pos } => (0..rows).map(|i| start_pos + i).collect(),
            Stage1Step::Decode { meta } => meta.pos[..1].to_vec(),
        };
        self.session
            .write_step_positions(&positions, &[], &first)
            .map_err(|e| EngineError::Gpu(format!("Muse PP 스테이지 1 위치 H2D 실패: {e}")))?;
        let mut layers = Vec::with_capacity((MUSE_NUM_LAYERS - split) as usize);
        layers.push(first);
        for layer in split + 1..MUSE_NUM_LAYERS {
            layers.push(self.compose(layer, &regions, bases)?);
        }
        match step {
            Stage1Step::Prefill { start_pos } => {
                // 단일 GPU 프리필과 같은 층간 PostFfwNorm+AttnNorm 융합(스테이지 경계는 융합하지 않음).
                self.session.link_fitq_graph_layers(&mut layers);
                let cell_bytes = u32::try_from(self.exec_plan.memory.kv_cell_bytes)
                    .map_err(|_| EngineError::InvalidConfig("Muse KV 셀 바이트 범위 초과".into()))?;
                for (layer, b) in (split..MUSE_NUM_LAYERS).zip(layers.iter()) {
                    self.session
                        .launch_prefill_layer_batch(MuseLayerPlan::from_index(layer).kind, start_pos, rows, b, cell_bytes)
                        .map_err(|e| EngineError::Gpu(format!("Muse PP 배치 레이어 {layer} 실행 실패: {e}")))?;
                }
            }
            Stage1Step::Decode { meta } => {
                for (layer, b) in (split..MUSE_NUM_LAYERS).zip(layers.iter()) {
                    self.session
                        .launch_layer(MuseLayerPlan::from_index(layer).kind, meta, b)
                        .map_err(|e| EngineError::Gpu(format!("Muse PP 레이어 {layer} launch_layer 실패: {e}")))?;
                }
                update_global_block_bounds_with(
                    &self.session,
                    &self.exec_plan,
                    split..MUSE_NUM_LAYERS,
                    |layer| self.compose(layer, &regions, bases),
                    meta.pos[0],
                    1,
                )?;
            }
        }
        Ok(first)
    }

    fn head_weights(&self) -> MuseHeadWeights {
        MuseHeadWeights {
            output_norm: self.fitq.output_norm_ptr,
            lm_head: self.fitq.lm_head.streams,
            lm_head_scales: self.fitq.lm_head.s_row,
            lm_head_tensor_scale: 1.0,
        }
    }
}

/// 스테이지 0 층 실행 직후 호출: 경계 전송 → 스테이지 1 층 → (필요 시) 스테이지 1 헤드.
///
/// 성공·실패와 무관하게 반환 시 스테이지 0 컨텍스트를 current로 복원한다.
pub(super) fn pp_run_stage1(
    gpu: &mut MuseGpuState,
    residual0: u64,
    rows: u32,
    step: Stage1Step<'_>,
    head: Option<(GpuSampleMode, &SamplerConfig, u32, &str)>,
) -> Result<()> {
    let MuseGpuState {
        session,
        pp_stage1,
        logits_host,
        precomputed_token,
        executor,
        ..
    } = gpu;
    let stage1 = pp_stage1
        .as_mut()
        .ok_or_else(|| EngineError::Gpu("Muse PP 스테이지 1 상태 누락".into()))?;
    let result = (|| -> Result<()> {
        let first = stage1.run_layers(session, executor.driver(), residual0, rows, step)?;
        let Some((sample_mode, sampler_cfg, step_pos, label)) = head else {
            return Ok(());
        };
        let hidden_dim = stage1.exec_plan.meta.hidden_size;
        let hidden_last = first.attn_norm_in + u64::from(rows - 1) * u64::from(hidden_dim) * 4;
        let head_weights = stage1.head_weights();
        *precomputed_token = run_muse_head(
            &mut stage1.session,
            stage1.logits_dev.as_ref(),
            stage1.token_ids.as_ref(),
            logits_host,
            hidden_last,
            first.attn_norm_out,
            first.eps,
            head_weights,
            hidden_dim,
            sample_mode,
            sampler_cfg,
            step_pos,
            label,
        )?;
        Ok(())
    })();
    let _ = executor.driver().ctx_set_current(executor.context());
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::muse_glimmer::plan::plan_muse;

    fn full_plan(max_context: u32, kv_resident: u32) -> (MuseMeta, MusePlan) {
        let meta = MuseMeta::from_static().expect("Muse 메타");
        let memory = plan_muse(&meta, &RuntimeConfig { max_context, kv_resident }).expect("Muse 계획");
        (meta, memory)
    }

    #[test]
    fn globals_in_matches_single_gpu_formula() {
        // 단일 GPU: [0, l)의 Global 수 = l / 4 (compose_layer_bindings 기존 식과 동일).
        for l in 0..=MUSE_NUM_LAYERS {
            assert_eq!(muse_globals_in(0, l), l / 4);
        }
        assert_eq!(muse_globals_in(0, 52), 13);
        assert_eq!(muse_globals_in(0, 36) + muse_globals_in(36, 52), 13);
        assert_eq!(muse_globals_in(36, 52), 4);
        // 4배수가 아닌 명시 분할도 합은 보존된다.
        assert_eq!(muse_globals_in(0, 30) + muse_globals_in(30, 52), 13);
        for start in 0..52u32 {
            let expected = (start..52).filter(|l| l % 4 == 3).count() as u32;
            assert_eq!(muse_globals_in(start, 52), expected, "start={start}");
        }
    }

    #[test]
    fn stage_memories_partition_full_kv_exactly() {
        let (meta, memory) = full_plan(262_144, 32_768);
        for split in [36u32, 28, 24, 30, 1, 51] {
            let s0 = muse_stage_memory(&memory, &meta, 0..split).unwrap();
            let s1 = muse_stage_memory(&memory, &meta, split..52).unwrap();
            assert_eq!(s0.near_kv_bytes + s1.near_kv_bytes, memory.near_kv_bytes, "split={split}");
            assert_eq!(s0.swa_ring_bytes + s1.swa_ring_bytes, memory.swa_ring_bytes);
            assert_eq!(s0.pinned_far_kv_bytes + s1.pinned_far_kv_bytes, memory.pinned_far_kv_bytes);
            assert_eq!(s0.window_scratch_bytes + s1.window_scratch_bytes, memory.window_scratch_bytes);
            assert!(s0.global_bounds_bytes + s1.global_bounds_bytes <= memory.global_bounds_bytes + 512);
            assert_eq!((s0.drafter_ring_bytes, s1.drafter_ring_bytes), (0, 0));
            for s in [&s0, &s1] {
                assert_eq!((s.near_cells, s.far_cells, s.max_context), (memory.near_cells, memory.far_cells, memory.max_context));
                assert_eq!(s.workspace_bytes, memory.workspace_bytes);
                assert_eq!(s.global_bounds_bytes % 256, 0);
            }
        }
        assert!(muse_stage_memory(&memory, &meta, 10..10).is_err());
        assert!(muse_stage_memory(&memory, &meta, 0..53).is_err());
    }

    #[test]
    fn stage_kv_bindings_use_stage_local_offsets_within_stage_pools() {
        let (meta, memory) = full_plan(128, 64);
        let mut weight = MuseLayerBindings::default();
        weight.attn_norm_weight = 0x1111_0000;
        let split = 36u32;
        let mut counts = (0usize, 0usize);
        for range in [0..split, split..52] {
            let stage = muse_stage_memory(&memory, &meta, range.clone()).unwrap();
            let plan = MuseExecutionPlan { meta: meta.clone(), memory: stage };
            let mut arena = GenerationArena::new(muse_arena_config(0, &stage).unwrap());
            let layout = arena.plan(stage.budget).unwrap();
            arena.allocate(layout).unwrap();
            let regions = arena.regions().unwrap();
            let bases = MuseArenaBases { kv: 0x1_0000_0000, scratch: 0x2_0000_0000, pinned: 0x3_0000_0000 };
            let mut seen = std::collections::HashSet::new();
            for layer in range.clone() {
                let b = compose_layer_bindings_at(layer, range.start, &weight, &regions, bases, &plan).unwrap();
                assert!(b.kv_scratch < bases.scratch + stage.window_scratch_bytes);
                if layer % 4 == 3 {
                    counts.1 += 1;
                    assert!(seen.insert(b.global_near));
                    assert!(b.global_near + 64 * stage.kv_cell_bytes <= bases.kv + stage.near_kv_bytes);
                    assert!(b.far_host + 64 * stage.kv_cell_bytes <= bases.pinned + stage.pinned_far_kv_bytes);
                } else {
                    counts.0 += 1;
                    assert!(seen.insert(b.swa_ring));
                    assert!(b.swa_ring + u64::from(meta.swa_window) * stage.kv_cell_bytes <= bases.kv + regions.kv_pages.size);
                }
            }
            // 스테이지 밖 층(스테이지 시작 이전)은 거부한다.
            if range.start > 0 {
                assert!(compose_layer_bindings_at(range.start - 1, range.start, &weight, &regions, bases, &plan).is_err());
            }
        }
        assert_eq!(counts, (39, 13));
    }

    #[test]
    fn single_gpu_composition_is_bit_identical_with_layer_start_zero() {
        let (meta, memory) = full_plan(128, 64);
        let plan = MuseExecutionPlan { meta, memory };
        let mut arena = GenerationArena::new(muse_arena_config(0, &memory).unwrap());
        let layout = arena.plan(memory.budget).unwrap();
        arena.allocate(layout).unwrap();
        let regions = arena.regions().unwrap();
        let bases = MuseArenaBases { kv: 0x1_0000_0000, scratch: 0x2_0000_0000, pinned: 0x3_0000_0000 };
        let weight = MuseLayerBindings::default();
        for layer in 0..MUSE_NUM_LAYERS {
            let a = compose_layer_bindings(layer, &weight, &regions, bases, &plan).unwrap();
            let b = compose_layer_bindings_at(layer, 0, &weight, &regions, bases, &plan).unwrap();
            assert_eq!(a, b, "layer {layer}");
        }
    }

    #[test]
    fn near_cells_fit_keeps_request_when_both_stages_fit() {
        let (meta, memory) = full_plan(262_144, 32_768);
        let reserve = 512 << 20;
        let near = muse_pp_fit_near_cells(&memory, &meta, 36, [8 << 30, 4 << 30], reserve).unwrap();
        assert_eq!(near, 32_768);
    }

    #[test]
    fn near_cells_fit_shrinks_to_bottleneck_stage_and_rejects_too_small() {
        let (meta, memory) = full_plan(262_144, 32_768);
        let reserve = 512 << 20;
        let base = muse_with_near_cells(&memory, &meta, 0).unwrap();
        let fixed1 = muse_stage_device_bytes(&muse_stage_memory(&base, &meta, 36..52).unwrap()).unwrap();
        // 스테이지 1(Global 4층)에 Near 16,384셀 + 여유 1000 B만 남는 경우.
        let per_cell = 4 * memory.kv_cell_bytes;
        let free1 = reserve + fixed1 + 16_384 * per_cell + 1000;
        let near = muse_pp_fit_near_cells(&memory, &meta, 36, [16 << 30, free1], reserve).unwrap();
        assert_eq!(near, 16_384);
        assert_eq!(near % 64, 0);
        // 고정 요구량조차 못 담으면 명확한 오류.
        let err = muse_pp_fit_near_cells(&memory, &meta, 36, [16 << 30, reserve], reserve).unwrap_err();
        assert!(err.contains("스테이지 1"), "{err}");
        // 최소 4096셀 미만이면 거부.
        let tiny = reserve + fixed1 + 1_000 * per_cell;
        assert!(muse_pp_fit_near_cells(&memory, &meta, 36, [16 << 30, tiny], reserve).is_err());
    }

    #[test]
    fn with_near_cells_moves_cells_between_vram_near_and_pinned_far() {
        let (meta, memory) = full_plan(262_144, 32_768);
        let shrunk = muse_with_near_cells(&memory, &meta, 16_384).unwrap();
        assert_eq!(shrunk.near_cells + shrunk.far_cells, memory.max_context);
        assert_eq!(shrunk.near_kv_bytes * 2, memory.near_kv_bytes);
        assert!(shrunk.pinned_far_kv_bytes > memory.pinned_far_kv_bytes);
        let same = muse_with_near_cells(&memory, &meta, memory.near_cells).unwrap();
        assert_eq!(same, memory);
    }

    #[test]
    fn pp_modes_are_wired_off_for_graph_spec_and_prefix_cache() {
        // PP 모드 안전 분기 계약: Graph·Spec·워밍업(Spec 검증)·Prefix 캐시는 PP에서 비활성.
        let src = include_str!("../engine.rs").replace("\r\n", "\n");
        for needle in [
            "&& gpu.pp_stage1.is_none()\n        && muse_cuda_graph_enabled()",
            "&& gpu.pp_stage1.is_none()\n                    && draft_k > 0",
            "if gpu.pp_stage1.is_some() {\n                return Ok(());",
            "plan.memory = pp.stage0_memory;\n            self.prefix_cache_enabled = false;",
        ] {
            assert!(src.contains(needle), "PP 안전 분기 누락: {needle:?}");
        }
    }
}
