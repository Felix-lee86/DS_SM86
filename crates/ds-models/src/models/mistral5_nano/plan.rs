//! Mistral-5-Nano 95B-A7B MoE 메모리 예산 플래너.
//!
//! - 주 연산 GPU: RTX 3090 24GiB (1M/`--kv-resident 32768` Go 게이트 ≤ 22,500 MiB)
//!   - 인덱서 키 1,296 MiB VRAM 상주 + SDSA 8층 Near KV + 3090 전문가 핫 슬롯(~163/층)
//! - Pinned Host: SDSA Far KV + DMA/MoE 전송 링만 한정 (≤ 7.0 GiB)
//! - Pageable Host: 라우티드/공유/라우터 전문가 마스터(~46.2 GiB) + 레고 캐시
//! - RTX 3060: 음성 스택 보호를 위해 **0 B** 완전 격리

use ds_core::{EngineError, MemoryBudget, Result};

use crate::contract::RuntimeConfig;
use super::loader::indexer_key_vram_bytes;
use super::{FfnKind, NanoMeta};

pub const MIB: u64 = 1024 * 1024;
pub const GIB: u64 = MIB * 1024;

/// RTX 3090 24GiB 전체 VRAM.
pub const DEVICE_3090_BYTES: u64 = 24 * GIB;
/// Phase 2 Go 게이트: 1M/`--kv-resident 32768` 피크 VRAM 상한.
pub const DEVICE_3090_GATE_BYTES: u64 = 22_500 * MIB;
/// Pinned Host RAM 상한.
pub const PINNED_HOST_GATE_BYTES: u64 = 7 * GIB;
/// RTX 3060 추론 예산(음성 스택 격리, 항상 0 B).
pub const SECONDARY_GPU_BUDGET_BYTES: u64 = 0;

/// 디코드 GEMM/그래프 작업 공간.
pub const GRAPH_WORKSPACE_BYTES: u64 = 256 * MIB;
/// CUDA 문맥/런타임 예약.
pub const RUNTIME_RESERVE_BYTES: u64 = 512 * MIB;
/// Pinned DMA 링 + 고정 StepMeta.
pub const PINNED_RING_BYTES: u64 = 64 * MIB;
/// Pinned MoE 오프로드 전송 링.
pub const PINNED_MOE_RING_BYTES: u64 = 128 * MIB;
/// GDP 32층 순환 상태(층당 1 MiB).
pub const GDP_STATE_BYTES_PER_LAYER: u64 = MIB;
/// 토크나이저/기타 Pageable 오버헤드.
pub const PAGEABLE_MISC_BYTES: u64 = 64 * MIB;

/// 할당 전 정적 계산 결과.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NanoPlan {
    pub max_context: u32,
    pub near_cells: u32,
    pub far_cells: u32,
    pub kv_cell_bytes: u64,
    pub indexer_keys_bytes: u64,
    pub weights_dense_bytes: u64,
    pub weights_shared_bytes: u64,
    pub weights_router_bytes: u64,
    pub near_kv_bytes: u64,
    pub gdp_state_bytes: u64,
    pub window_scratch_bytes: u64,
    pub sdsa_scratch_bytes: u64,
    pub workspace_bytes: u64,
    pub runtime_reserve_bytes: u64,
    pub expert_slot_bytes: u64,
    pub expert_slot_stride_bytes: u64,
    pub total_routed_experts: u64,
    pub resident_experts_per_layer: u32,
    pub resident_experts_total: u64,
    pub resident_expert_tier_bytes: u64,
    pub pinned_far_kv_bytes: u64,
    pub pinned_ring_bytes: u64,
    pub pinned_moe_ring_bytes: u64,
    pub pageable_experts_bytes: u64,
    pub lego_cache_bytes: u64,
    pub pageable_misc_bytes: u64,
    pub secondary_gpu_bytes: u64,
    pub budget: MemoryBudget,
}

impl NanoPlan {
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

/// MXFP4 저장 바이트: 4bit 페이로드 + 1바이트 E8M0 스케일/그룹(32), 256B 정렬.
fn mxfp4_weight_bytes(params: u64, group_size: u64) -> Result<u64> {
    let payload = checked_add(params, 1, "MXFP4 페이로드")? / 2;
    let scales = checked_add(params, group_size - 1, "MXFP4 스케일")? / group_size;
    align_up(checked_add(payload, scales, "MXFP4 합계")?, 256)
}

/// MXFP8 저장 바이트(256B 정렬).
fn mxfp8_weight_bytes(params: u64) -> Result<u64> {
    align_up(params, 256)
}

/// MoE + GDP/SDSA 하이브리드 Nano 모델의 3090/Pinned/Pageable 예산을 산출한다.
pub fn plan_nano(meta: &NanoMeta, cfg: &RuntimeConfig) -> Result<NanoPlan> {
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
    let expert_inter = u64::from(meta.expert_intermediate_size);
    let layers = u64::from(meta.num_layers);
    let gdp_layers = u64::from(meta.num_gdp_layers);
    let sdsa_layers = u64::from(meta.num_sdsa_layers);
    let moe_layers = u64::from(meta.num_moe_layers);
    let dense_layers = u64::from(meta.num_dense_mlp_layers);
    let experts = u64::from(meta.num_experts);
    let vocab = u64::from(meta.vocab_size);
    let kv_dim = checked_mul(
        u64::from(meta.num_kv_heads),
        u64::from(meta.head_dim),
        "kv_dim",
    )?;
    let group = u64::from(meta.weight_group_size);

    // ---- VRAM 상주 dense/어텐션/임베딩/MTP 가중치(MXFP8) ----
    let attn_params_per_layer = checked_add(
        checked_mul(2, checked_mul(hidden, hidden, "hidden^2")?, "Q/O")?,
        checked_mul(2, checked_mul(kv_dim, hidden, "kv*hidden")?, "K/V")?,
        "어텐션 파라미터",
    )?;
    let emb_bytes = mxfp8_weight_bytes(checked_mul(vocab, hidden, "임베딩")?)?;
    let attn_bytes = mxfp8_weight_bytes(checked_mul(
        layers,
        attn_params_per_layer,
        "전체 어텐션",
    )?)?;
    let indexer_weight_params = checked_mul(
        sdsa_layers,
        checked_mul(
            u64::from(meta.indexer_key_dim),
            hidden,
            "인덱서 투영",
        )?,
        "SDSA 인덱서",
    )?;
    let indexer_weight_bytes = mxfp8_weight_bytes(indexer_weight_params)?;
    let dense_mlp_params = checked_mul(
        dense_layers,
        checked_mul(3, checked_mul(hidden, inter, "hidden*inter")?, "SwiGLU")?,
        "dense MLP",
    )?;
    let dense_mlp_bytes = mxfp8_weight_bytes(dense_mlp_params)?;

    // BF16 norm: 본체 2/L + 출력 1, MTP 2/M 이하 단순 합산.
    let norm_params = checked_add(
        checked_add(
            checked_mul(
                layers,
                checked_mul(2, hidden, "본체 norm")?,
                "전체 norm",
            )?,
            hidden,
            "출력 norm",
        )?,
        checked_mul(
            u64::from(meta.mtp_layers),
            checked_mul(2, hidden, "MTP norm")?,
            "MTP norm",
        )?,
        "norm 합계",
    )?;
    let norm_bytes = align_up(checked_mul(norm_params, 2, "BF16 norm")?, 256)?;

    let mtp_layers = u64::from(meta.mtp_layers);
    let mtp_inter = u64::from(meta.mtp_intermediate_size);
    let mtp_params = checked_add(
        checked_mul(
            mtp_layers,
            checked_add(
                attn_params_per_layer,
                checked_mul(3, checked_mul(hidden, mtp_inter, "MTP MLP")?, "MTP SwiGLU")?,
                "MTP 레이어",
            )?,
            "MTP 전체",
        )?,
        0,
        "MTP",
    )?;
    let mtp_bytes = mxfp8_weight_bytes(mtp_params)?;

    let weights_dense_bytes = checked_add(
        checked_add(
            checked_add(
                checked_add(
                    checked_add(emb_bytes, attn_bytes, "본체 dense")?,
                    indexer_weight_bytes,
                    "인덱서 투영",
                )?,
                dense_mlp_bytes,
                "dense MLP",
            )?,
            norm_bytes,
            "norm",
        )?,
        mtp_bytes,
        "MTP",
    )?;

    // 공유 1전문가 + 라우터(MXFP8), VRAM 캐시 + Pageable 마스터 이중 계상 아님.
    let shared_params = checked_mul(
        moe_layers,
        checked_mul(3, checked_mul(hidden, expert_inter, "shared")?, "shared SwiGLU")?,
        "전체 shared",
    )?;
    let weights_shared_bytes = mxfp8_weight_bytes(shared_params)?;
    let router_params = checked_mul(
        moe_layers,
        checked_mul(experts, hidden, "router")?,
        "전체 router",
    )?;
    let weights_router_bytes = mxfp8_weight_bytes(router_params)?;

    // 인덱서 키: 8 SDSA × ctx × 162B = 1,296 MiB @ 1M.
    let indexer_keys_bytes = indexer_key_vram_bytes(meta, cfg.max_context)?;

    // ---- KV/어텐션 상태 ----
    let kv_cell_bytes = checked_add(
        checked_mul(2, kv_dim, "K+V")?,
        u64::from(meta.kv_meta_bytes),
        "KV 셀",
    )?;
    let near_kv_bytes = checked_mul(
        checked_mul(u64::from(near_cells), sdsa_layers, "Near SDSA")?,
        kv_cell_bytes,
        "Near KV",
    )?;
    let gdp_state_bytes = checked_mul(
        gdp_layers,
        GDP_STATE_BYTES_PER_LAYER,
        "GDP 상태",
    )?;
    let window_scratch_bytes = checked_mul(
        checked_mul(layers, u64::from(meta.spec_verify_rows), "WindowKvScratch")?,
        kv_cell_bytes,
        "WindowKvScratch 바이트",
    )?;
    // SDSA Top-2048 gather 버퍼 + 32정렬 인덱서 점수 버퍼(2×ctx×4B).
    let sdsa_scratch_bytes = {
        let gather = checked_mul(
            checked_mul(sdsa_layers, u64::from(meta.sdsa_topk), "SDSA TopK")?,
            kv_cell_bytes,
            "SDSA gather",
        )?;
        let scores = checked_mul(
            checked_mul(2, u64::from(cfg.max_context), "score_cap")?,
            4,
            "idx_scores",
        )?;
        align_up(
            checked_add(gather, scores, "SDSA scratch")?,
            256,
        )?
    };

    let base_vram_bytes = checked_add(
        checked_add(
            checked_add(
                checked_add(
                    checked_add(
                        checked_add(
                            checked_add(
                                checked_add(
                                    checked_add(
                                        checked_add(
                                            weights_dense_bytes,
                                            weights_shared_bytes,
                                            "가중치 base",
                                        )?,
                                        weights_router_bytes,
                                        "라우터",
                                    )?,
                                    indexer_keys_bytes,
                                    "인덱서 키",
                                )?,
                                near_kv_bytes,
                                "Near KV",
                            )?,
                            gdp_state_bytes,
                            "GDP 상태",
                        )?,
                        window_scratch_bytes,
                        "Window scratch",
                    )?,
                    sdsa_scratch_bytes,
                    "SDSA scratch",
                )?,
                GRAPH_WORKSPACE_BYTES,
                "워크스페이스",
            )?,
            RUNTIME_RESERVE_BYTES,
            "런타임 예약",
        )?,
        0,
        "base VRAM",
    )?;

    // ---- 3090 VRAM 전문가 티어(핫 슬롯 ~163/층) ----
    // 라우티드 전문가 1개 = gate/up/down 3행렬 MXFP4.
    let matrix_params = checked_mul(hidden, expert_inter, "전문가 행렬")?;
    let expert_slot_bytes = checked_mul(
        3,
        mxfp4_weight_bytes(matrix_params, group)?,
        "전문가 슬롯",
    )?;
    let expert_slot_stride_bytes = checked_mul(moe_layers, expert_slot_bytes, "층당 슬롯")?;
    let total_routed_experts = checked_mul(moe_layers, experts, "전체 라우티드")?;

    let available = DEVICE_3090_GATE_BYTES.checked_sub(base_vram_bytes).ok_or_else(|| {
        EngineError::BudgetExceeded(format!(
            "Nano base VRAM {} B > Go 게이트 {} B",
            base_vram_bytes, DEVICE_3090_GATE_BYTES
        ))
    })?;
    let max_slots = available / expert_slot_stride_bytes;
    let resident_experts_per_layer = max_slots.min(experts) as u32;
    let resident_experts_total =
        u64::from(resident_experts_per_layer) * moe_layers;
    let resident_expert_tier_bytes =
        checked_mul(resident_experts_total, expert_slot_bytes, "resident tier")?;
    let vram_bytes = checked_add(
        base_vram_bytes,
        resident_expert_tier_bytes,
        "총 VRAM",
    )?;

    // ---- Pinned Host: SDSA 8층 Far KV + DMA/MoE 링 ----
    let pinned_far_kv_bytes = checked_mul(
        checked_mul(u64::from(far_cells), sdsa_layers, "Pinned Far")?,
        kv_cell_bytes,
        "Pinned Far KV",
    )?;
    let pinned_bytes = checked_add(
        checked_add(pinned_far_kv_bytes, PINNED_RING_BYTES, "Pinned 링")?,
        PINNED_MOE_RING_BYTES,
        "Pinned MoE 링",
    )?;

    // ---- Pageable Host: 전문가 마스터(라우티드+공유+라우터) + 레고 캐시 ----
    let routed_master_bytes = checked_mul(
        total_routed_experts,
        expert_slot_bytes,
        "Pageable 라우티드",
    )?;
    let pageable_experts_bytes = checked_add(
        checked_add(routed_master_bytes, weights_shared_bytes, "Pageable shared")?,
        weights_router_bytes,
        "Pageable router",
    )?;
    let lego_cache_bytes = checked_mul(
        u64::from(meta.lego_cache_chunks),
        meta.lego_chunk_bytes,
        "레고 캐시",
    )?;
    let pageable_bytes = checked_add(
        checked_add(pageable_experts_bytes, lego_cache_bytes, "Pageable 캐시")?,
        PAGEABLE_MISC_BYTES,
        "Pageable 합계",
    )?;

    let plan = NanoPlan {
        max_context: cfg.max_context,
        near_cells,
        far_cells,
        kv_cell_bytes,
        indexer_keys_bytes,
        weights_dense_bytes,
        weights_shared_bytes,
        weights_router_bytes,
        near_kv_bytes,
        gdp_state_bytes,
        window_scratch_bytes,
        sdsa_scratch_bytes,
        workspace_bytes: GRAPH_WORKSPACE_BYTES,
        runtime_reserve_bytes: RUNTIME_RESERVE_BYTES,
        expert_slot_bytes,
        expert_slot_stride_bytes,
        total_routed_experts,
        resident_experts_per_layer,
        resident_experts_total,
        resident_expert_tier_bytes,
        pinned_far_kv_bytes,
        pinned_ring_bytes: PINNED_RING_BYTES,
        pinned_moe_ring_bytes: PINNED_MOE_RING_BYTES,
        pageable_experts_bytes,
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

/// 예산 산식의 가독성을 위한 더미 참조(테스트/문서용).
pub fn dense_layer_count(meta: &NanoMeta) -> usize {
    (0..meta.num_layers as usize)
        .filter(|&i| meta.ffn_kind(i) == FfnKind::Dense)
        .count()
}
