//! Muse Glimmer 1.5 30B Dense NVFP4 메모리 예산 플래너.
//!
//! - 주 연산 GPU: RTX 3090 24GiB (Phase 1 Go 게이트 피크 ≤ 22,500 MiB)
//! - Pinned Host: Far KV + DMA/스텝 링만 한정 (≤ 7.0 GiB)
//! - RTX 3060: 음성 스택 보호를 위해 **0 B** 완전 격리

use ds_core::{EngineError, MemoryBudget, Result};

use crate::contract::RuntimeConfig;
use super::MuseMeta;

pub const MIB: u64 = 1024 * 1024;
pub const GIB: u64 = MIB * 1024;

/// RTX 3090 24GiB 전체 VRAM.
pub const DEVICE_3090_BYTES: u64 = 24 * GIB;
/// Phase 1 Go 게이트: 1M/`--kv-resident 32768` 피크 VRAM 상한.
pub const DEVICE_3090_GATE_BYTES: u64 = 22_500 * MIB;
/// Pinned Host RAM 상한.
pub const PINNED_HOST_GATE_BYTES: u64 = 7 * GIB;
/// RTX 3060 추론 예산(음성 스택 격리, 항상 0 B).
pub const SECONDARY_GPU_BUDGET_BYTES: u64 = 0;

/// 디코드/프리필 그래프 작업 공간(M=4096 FITQ cuBLAS INT8 프리필 + DFlash2 탭 수집, 중복 FFN 버퍼 alias 적용).
pub const GRAPH_WORKSPACE_BYTES: u64 = 1360 * MIB;
/// 프리필 스크래치 행 수에 맞춘 작업 공간 바이트.
///
/// 24GB 모드(행 4096)는 기존 `GRAPH_WORKSPACE_BYTES` 그대로다. 저-VRAM 모드(행 < 4096)는
/// `engine.rs::compose_layer_bindings`가 `take()`하는 행 비례 버퍼 합 + 여유 4 MiB.
pub fn workspace_bytes_for_rows(meta: &MuseMeta, rows: u64) -> u64 {
    if rows >= u64::from(ds_cuda::MUSE_PREFILL_BATCH_ROWS) {
        return GRAPH_WORKSPACE_BYTES;
    }
    let hidden = u64::from(meta.hidden_size);
    let inter = u64::from(meta.intermediate_size);
    let q_dim = u64::from(ds_cuda::MUSE_NUM_Q_HEADS) * u64::from(meta.head_dim);
    let kv_dim = u64::from(meta.num_kv_heads) * u64::from(meta.head_dim);
    let qgkv_rows = 2 * q_dim + 2 * kv_dim;
    let max_n = inter.max(qgkv_rows).max(hidden);
    let max_k = inter.max(hidden).max(q_dim);
    let m_cap = (rows + 15) & !15;
    let ffn_split = ds_cuda::weight_i8_n_split(inter, hidden);
    let weight_i8 = (qgkv_rows * hidden)
        .max(hidden * q_dim)
        .max(inter * hidden / ffn_split)
        .max(hidden * inter / ffn_split);
    let (out2, _) = ds_cuda::out2_layout(m_cap, max_n, inter, hidden);
    let sum = rows * 4 * 2                                   // positions, ancestor
        + hidden * 4 * rows * 2                              // attn_norm_in, ffn_norm_in
        + q_dim * 4 * rows * 4                               // q_rope_in/out, attn_gate_out, attn_out
        + kv_dim * 4 * rows * 3                              // k_rope_in/out, v_in
        + 64 * 8 * rows                                      // rope_table
        + weight_i8
        + max_n * 4 + inter * 4 * 2                          // weight scales
        + m_cap * max_k + m_cap * 4                          // act_i8, act_scale
        + m_cap * max_n * 4                                  // out_i32
        + out2
        + ds_cuda::MUSE_W8A8_WORKSPACE_BYTES
        + ds_cuda::ATTN_SPLITKV_SCRATCH_BYTES;
    // take()마다 256 B 정렬(최대 24회) + 여유 4 MiB
    sum + 24 * 256 + 4 * MIB
}

/// CUDA 문맥/런타임 예약.
pub const RUNTIME_RESERVE_BYTES: u64 = 512 * MIB;
/// Pinned DMA 링 + 고정 StepMeta.
pub const PINNED_RING_BYTES: u64 = 68 * MIB;
/// 토크나이저/기타 Pageable 오버헤드.
pub const PAGEABLE_MISC_BYTES: u64 = 64 * MIB;

/// 할당 전 정적 계산 결과.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MusePlan {
    pub max_context: u32,
    pub near_cells: u32,
    pub far_cells: u32,
    pub kv_cell_bytes: u64,
    pub weights_main_bytes: u64,
    pub weights_drafter_bytes: u64,
    pub near_kv_bytes: u64,
    pub swa_ring_bytes: u64,
    pub drafter_ring_bytes: u64,
    pub window_scratch_bytes: u64,
    pub far_stage_bytes: u64,
    /// Global NoPE 64토큰 블록 Exact-Bound 인덱스 바이트(블록당 272 B × KV헤드 × 13층).
    pub global_bounds_bytes: u64,
    pub workspace_bytes: u64,
    pub runtime_reserve_bytes: u64,
    pub pinned_far_kv_bytes: u64,
    pub pinned_ring_bytes: u64,
    pub lego_cache_bytes: u64,
    pub pageable_misc_bytes: u64,
    pub secondary_gpu_bytes: u64,
    pub budget: MemoryBudget,
}

impl MusePlan {
    /// 3090 24GiB 및 Pinned 7GiB 상한을 검증한다.
    pub fn validate_gates(&self) -> Result<()> {
        if self.budget.vram_bytes > DEVICE_3090_BYTES {
            return Err(EngineError::BudgetExceeded(format!(
                "VRAM {} B > RTX 3090 24GiB {} B",
                self.budget.vram_bytes, DEVICE_3090_BYTES
            )));
        }
        if self.budget.vram_bytes > DEVICE_3090_GATE_BYTES {
            return Err(EngineError::BudgetExceeded(format!(
                "1M Go 게이트 VRAM {} B > {} MiB",
                self.budget.vram_bytes,
                DEVICE_3090_GATE_BYTES / MIB
            )));
        }
        if self.budget.pinned_bytes > PINNED_HOST_GATE_BYTES {
            return Err(EngineError::BudgetExceeded(format!(
                "Pinned Host {} B > 7GiB {} B",
                self.budget.pinned_bytes, PINNED_HOST_GATE_BYTES
            )));
        }
        if self.secondary_gpu_bytes != SECONDARY_GPU_BUDGET_BYTES {
            return Err(EngineError::BudgetExceeded(format!(
                "RTX 3060 예산은 0 B여야 함(현재 {} B)",
                self.secondary_gpu_bytes
            )));
        }
        Ok(())
    }

    /// 지정된 GPU VRAM 상한 대비 검증(예: 24GiB 통과, 12GiB 3060 거부).
    pub fn validate_against_vram(&self, vram_limit_bytes: u64) -> Result<()> {
        if self.budget.vram_bytes > vram_limit_bytes {
            return Err(EngineError::BudgetExceeded(format!(
                "VRAM {} B > 장치 상한 {} B",
                self.budget.vram_bytes, vram_limit_bytes
            )));
        }
        Ok(())
    }
}

/// RTX 3060 예산 요청 검증: 0 B 외에는 즉시 거부.
pub fn validate_secondary_gpu_budget(requested_bytes: u64) -> Result<()> {
    if requested_bytes != SECONDARY_GPU_BUDGET_BYTES {
        return Err(EngineError::BudgetExceeded(format!(
            "RTX 3060 격리 위반: 요청 {} B (허용 0 B)",
            requested_bytes
        )));
    }
    Ok(())
}

fn checked_add(a: u64, b: u64, what: &str) -> Result<u64> {
    a.checked_add(b)
        .ok_or_else(|| EngineError::InvalidPack(format!("{what} 합산 오버플로")))
}

fn checked_mul(a: u64, b: u64, what: &str) -> Result<u64> {
    a.checked_mul(b)
        .ok_or_else(|| EngineError::InvalidPack(format!("{what} 곱셈 오버플로")))
}

fn align_up(v: u64, align: u64) -> Result<u64> {
    let rem = v % align;
    if rem == 0 {
        Ok(v)
    } else {
        checked_add(v, align - rem, "정렬 패딩")
    }
}

/// NVFP4 저장 바이트: 4bit 페이로드 + 1바이트 E4M3 스케일/그룹.
fn nvfp4_weight_bytes(params: u64, group_size: u64) -> Result<u64> {
    let payload = checked_add(params, 1, "NVFP4 페이로드")? / 2;
    let scales = checked_add(params, group_size - 1, "NVFP4 스케일")? / group_size;
    align_up(checked_add(payload, scales, "NVFP4 합계")?, 256)
}

/// Dense NVFP4 모델의 3090/Pinned RAM 예산을 산출한다.
pub fn plan_muse(meta: &MuseMeta, cfg: &RuntimeConfig) -> Result<MusePlan> {
    plan_muse_with_rows(meta, cfg, ds_cuda::muse_scratch_rows())
}

/// 프리필 스크래치 행(`scratch_rows`)을 명시해 계획한다(12GB 자동 산정의 후보 비용 계산용).
pub fn plan_muse_with_rows(meta: &MuseMeta, cfg: &RuntimeConfig, scratch_rows: u32) -> Result<MusePlan> {
    meta.validate()?;

    if cfg.max_context == 0 {
        return Err(EngineError::InvalidConfig("max_context는 1 이상".into()));
    }
    if cfg.max_context > meta.max_context {
        return Err(EngineError::InvalidConfig(format!(
            "max_context {} > 모델 상한 {}",
            cfg.max_context, meta.max_context
        )));
    }
    if cfg.kv_resident == 0 {
        return Err(EngineError::InvalidConfig(
            "kv_resident는 1 이상이어야 함".into(),
        ));
    }
    if cfg.kv_resident > meta.max_context {
        return Err(EngineError::InvalidConfig(format!(
            "kv_resident {} > 모델 상한 {}",
            cfg.kv_resident, meta.max_context
        )));
    }

    let near_cells = cfg.kv_resident.min(cfg.max_context);
    let far_cells = cfg.max_context - near_cells;

    let hidden = u64::from(meta.hidden_size);
    let inter = u64::from(meta.intermediate_size);
    let layers = u64::from(meta.num_layers);
    let vocab = u64::from(meta.vocab_size);
    let drafter_layers = u64::from(meta.drafter_layers);
    let dh = u64::from(meta.drafter_hidden_size);
    let di = u64::from(meta.drafter_intermediate_size);
    let group = u64::from(meta.weight_group_size);

    // 본체 파라미터: dense 52층 (Q/K/V/O + Gate/Up/Down) + 임베딩(공유)
    let attn = checked_mul(4, checked_mul(hidden, hidden, "hidden^2")?, "attn")?;
    let ffn = checked_mul(3, checked_mul(hidden, inter, "hidden*inter")?, "ffn")?;
    let per_layer = checked_add(attn, ffn, "레이어 파라미터")?;
    let mut params_main = checked_mul(layers, per_layer, "전체 레이어")?;
    params_main = checked_add(params_main, checked_mul(vocab, hidden, "임베딩")?, "총 파라미터")?;
    if !meta.tied_embeddings {
        params_main = checked_add(params_main, checked_mul(vocab, hidden, "lm_head")?, "비공유 헤드")?;
    }
    let norm_params = checked_add(
        checked_mul(
            layers,
            checked_mul(2, hidden, "본체 norm")?,
            "레이어 norm",
        )?,
        hidden,
        "출력 norm",
    )?;
    let weights_main_bytes = checked_add(
        nvfp4_weight_bytes(params_main, group)?,
        checked_mul(norm_params, 2, "BF16 norm")?,
        "본체 가중치",
    )?;

    // DFlash2 5층 드래프터(NVFP4)
    let d_attn = checked_mul(4, checked_mul(dh, dh, "drafter hidden^2")?, "drafter attn")?;
    let d_ffn = checked_mul(3, checked_mul(dh, di, "drafter hidden*inter")?, "drafter ffn")?;
    let drafter_params = checked_mul(
        drafter_layers,
        checked_add(d_attn, d_ffn, "drafter 레이어")?,
        "drafter 전체",
    )?;
    let drafter_norms = checked_mul(
        drafter_layers,
        checked_mul(2, dh, "drafter norm")?,
        "drafter norm 합",
    )?;
    let weights_drafter_bytes = checked_add(
        nvfp4_weight_bytes(drafter_params, group)?,
        checked_mul(drafter_norms, 2, "drafter BF16 norm")?,
        "드래프터 가중치",
    )?;

    // INT8 KV: K+V(kv_dim=num_kv_heads*head_dim) + 스케일/메타바이트
    let kv_dim = checked_mul(
        u64::from(meta.num_kv_heads),
        u64::from(meta.head_dim),
        "kv_dim",
    )?;
    let kv_cell_bytes = checked_add(
        checked_mul(2, kv_dim, "K+V")?,
        u64::from(meta.kv_meta_bytes),
        "KV 셀",
    )?;

    let near_kv_bytes = checked_mul(
        checked_mul(u64::from(near_cells), u64::from(meta.num_global_layers), "Near Global")?,
        kv_cell_bytes,
        "Near KV 바이트",
    )?;
    let swa_ring_bytes = checked_mul(
        checked_mul(u64::from(meta.swa_window), u64::from(meta.num_swa_layers), "SWA 링")?,
        kv_cell_bytes,
        "SWA 링 바이트",
    )?;
    let drafter_ring_bytes = checked_mul(
        checked_mul(u64::from(meta.swa_window), drafter_layers, "드래프터 링")?,
        kv_cell_bytes,
        "드래프터 링 바이트",
    )?;
    let window_scratch_bytes = checked_mul(
        checked_mul(layers, u64::from(meta.spec_verify_rows.max(scratch_rows)), "WindowKvScratch")?,
        kv_cell_bytes,
        "WindowKvScratch 바이트",
    )?;

    let workspace_bytes = workspace_bytes_for_rows(
        meta,
        u64::from(meta.spec_verify_rows.max(scratch_rows)),
    );

    // Zero-Copy Pinned Far KV: GPU 커널이 DEVICEMAP Pinned RAM의 소수 선별 블록만
    // 직접 읽으므로 별도 VRAM 스테이징 버퍼(570~1,040 MiB)가 불필요하다(0 B).
    let far_stage_bytes = 0u64;

    // Global NoPE 64토큰 블록 Exact-Bound 요약 버퍼(max_context 전체 상주: 1M=110.5 MiB).
    let bound_blocks = u64::from(cfg.max_context / 64);
    let per_block_bound_bytes = checked_mul(u64::from(meta.num_kv_heads), 272, "블록 바운드")?;
    let global_bounds_bytes = align_up(
        checked_mul(
            checked_mul(bound_blocks, u64::from(meta.num_global_layers), "Global 바운드 블록")?,
            per_block_bound_bytes,
            "Global 바운드 바이트",
        )?,
        256,
    )?;

    let vram_bytes = checked_add(
        checked_add(
            checked_add(
                checked_add(
                    checked_add(
                        checked_add(
                            checked_add(
                                checked_add(
                                    checked_add(weights_main_bytes, weights_drafter_bytes, "가중치")?,
                                    near_kv_bytes,
                                    "Near KV",
                                )?,
                                swa_ring_bytes,
                                "SWA 링",
                            )?,
                            drafter_ring_bytes,
                            "드래프터 링",
                        )?,
                        window_scratch_bytes,
                        "Window scratch",
                    )?,
                    far_stage_bytes,
                    "Far stage",
                )?,
                global_bounds_bytes,
                "Global 블록 바운드",
            )?,
            workspace_bytes,
            "워크스페이스",
        )?,
        RUNTIME_RESERVE_BYTES,
        "런타임 예약",
    )?;

    // Pinned Host: Global 13층 Far KV + 고정 DMA/메타 링
    let pinned_far_kv_bytes = checked_mul(
        checked_mul(u64::from(far_cells), u64::from(meta.num_global_layers), "Pinned Far")?,
        kv_cell_bytes,
        "Pinned Far KV 바이트",
    )?;
    let pinned_bytes = checked_add(pinned_far_kv_bytes, PINNED_RING_BYTES, "Pinned 합계")?;

    // Pageable Host: 레고 KV 캐시(8청크) + 토크나이저/기타
    let lego_cache_bytes = checked_mul(
        u64::from(meta.lego_cache_chunks),
        meta.lego_chunk_bytes,
        "레고 캐시",
    )?;
    let pageable_bytes = checked_add(lego_cache_bytes, PAGEABLE_MISC_BYTES, "Pageable 합계")?;

    let plan = MusePlan {
        max_context: cfg.max_context,
        near_cells,
        far_cells,
        kv_cell_bytes,
        weights_main_bytes,
        weights_drafter_bytes,
        near_kv_bytes,
        swa_ring_bytes,
        drafter_ring_bytes,
        window_scratch_bytes,
        far_stage_bytes,
        global_bounds_bytes,
        workspace_bytes,
        runtime_reserve_bytes: RUNTIME_RESERVE_BYTES,
        pinned_far_kv_bytes,
        pinned_ring_bytes: PINNED_RING_BYTES,
        lego_cache_bytes,
        pageable_misc_bytes: PAGEABLE_MISC_BYTES,
        secondary_gpu_bytes: SECONDARY_GPU_BUDGET_BYTES,
        budget: MemoryBudget {
            vram_bytes,
            pinned_bytes,
            pageable_bytes,
        },
    };
    plan.validate_gates()?;
    Ok(plan)
}
