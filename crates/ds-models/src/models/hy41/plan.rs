//! Hy4.1-flash (`hy_v4_flash`) LatentMoE 메모리 예산 플래너.
//!
//! ## RTX 3090 24GiB 예산 계산 근거 (docs/DESIGN_HY41.md §2)
//! - 언어 코어 상주 가중치(FITQ 2.0): **5.38 GiB** (VRAM).
//! - 내장 `DFly2.1` 5층 드래프터: **0.62 GiB** (VRAM).
//! - Hot-Expert GPU LRU 슬롯 풀: **13.50 GiB** (VRAM, 설계상 13.5~15.5 GiB 중 보수값).
//! - DSA 12층 INT8 MLA KV: `kv_lora_rank(512) + qk_rope(64) + 32B 메타` = 608 B/셀.
//!   256K(262,144) 전량 상주 시 `262,144 * 12 * 608 = 1,912,602,624 B ≈ 1.78 GiB`.
//! - SWA 30층 고정 링 + 스냅샷/활성화: **1.50 GiB**.
//! - CUDA 문맥/런타임 예약: **0.50 GiB**.
//!
//! 합계(256K, kv_resident=256K) = 5.38 + 0.62 + 13.50 + 1.78 + 1.50 + 0.50 ≈ **23.28 GiB ≤ 24 GiB**.
//! Engram 4층 테이블(118 GiB)은 NVMe `MADV_RANDOM` mmap 호스트 자산으로 VRAM 예산에서 제외한다.

use ds_core::{EngineError, MemoryBudget, Result};

use crate::contract::RuntimeConfig;
use super::Hy41Meta;

pub const MIB: u64 = 1024 * 1024;
pub const GIB: u64 = MIB * 1024;

/// RTX 3090 24GiB 전체 VRAM.
pub const DEVICE_3090_BYTES: u64 = 24 * GIB;
/// 언어 코어 상주 가중치(FITQ 2.0) VRAM 예산 = 5.38 GiB.
pub const WEIGHTS_MAIN_BYTES: u64 = (538 * GIB) / 100;
/// 내장 DFly2.1 5층 드래프터 VRAM 예산 = 0.62 GiB.
pub const WEIGHTS_DRAFTER_BYTES: u64 = (62 * GIB) / 100;
/// Hot-Expert GPU LRU 슬롯 풀 = 13.50 GiB.
pub const HOT_EXPERT_POOL_BYTES: u64 = (135 * GIB) / 10;
/// Engram 4층 테이블 host/NVMe mmap 예산 = 118 GiB(VRAM 제외).
pub const ENGRAM_TABLE_HOST_BYTES: u64 = 118 * GIB;
/// SWA-512 고정 링 + 스냅샷/활성화 예약 = 1.50 GiB.
pub const SNAPSHOT_ACTIVATION_BYTES: u64 = (3 * GIB) / 2;
/// CUDA 문맥/런타임 예약 = 0.50 GiB.
pub const RUNTIME_RESERVE_BYTES: u64 = 512 * MIB;
/// 토크나이저/기타 Pageable 오버헤드.
pub const PAGEABLE_MISC_BYTES: u64 = 64 * MIB;

/// 할당 전 정적 계산 결과.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hy41Plan {
    pub max_context: u32,
    pub near_cells: u32,
    pub far_cells: u32,
    pub dsa_layers: u32,
    pub swa_layers: u32,
    pub kv_cell_bytes: u64,
    pub weights_main_bytes: u64,
    pub weights_drafter_bytes: u64,
    pub hot_expert_pool_bytes: u64,
    pub engram_table_host_bytes: u64,
    pub near_kv_bytes: u64,
    pub far_kv_bytes: u64,
    pub snapshot_activation_bytes: u64,
    pub runtime_reserve_bytes: u64,
    pub pageable_misc_bytes: u64,
    pub budget: MemoryBudget,
}

impl Hy41Plan {
    /// 3090 24GiB VRAM 상한 검증.
    pub fn validate_gates(&self) -> Result<()> {
        if self.budget.vram_bytes > DEVICE_3090_BYTES {
            return Err(EngineError::BudgetExceeded(format!(
                "VRAM {} B > RTX 3090 24GiB {} B",
                self.budget.vram_bytes, DEVICE_3090_BYTES
            )));
        }
        Ok(())
    }

    /// 지정된 GPU VRAM 상한 대비 검증(예: 24GiB 통과, 12GiB 거부).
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

fn checked_add(a: u64, b: u64, what: &str) -> Result<u64> {
    a.checked_add(b)
        .ok_or_else(|| EngineError::InvalidPack(format!("{what} 합산 오버플로")))
}

fn checked_mul(a: u64, b: u64, what: &str) -> Result<u64> {
    a.checked_mul(b)
        .ok_or_else(|| EngineError::InvalidPack(format!("{what} 곱셈 오버플로")))
}

/// Hy4.1-flash 정적 메모리 예산을 산출한다.
pub fn plan_hy41(meta: &Hy41Meta, cfg: &RuntimeConfig) -> Result<Hy41Plan> {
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
    let dsa_layers = meta.dsa_layers();
    let swa_layers = meta.swa_layers();
    let kv_cell_bytes = meta.kv_cell_bytes();

    let near_kv_bytes = checked_mul(
        checked_mul(
            u64::from(near_cells),
            u64::from(dsa_layers),
            "Near DSA KV 셀",
        )?,
        kv_cell_bytes,
        "Near KV 바이트",
    )?;
    let far_kv_bytes = checked_mul(
        checked_mul(
            u64::from(far_cells),
            u64::from(dsa_layers),
            "Far DSA KV 셀",
        )?,
        kv_cell_bytes,
        "Far KV 바이트",
    )?;

    let vram_bytes = checked_add(
        checked_add(
            checked_add(
                checked_add(
                    checked_add(
                        WEIGHTS_MAIN_BYTES,
                        WEIGHTS_DRAFTER_BYTES,
                        "가중치 본체+드래프터",
                    )?,
                    HOT_EXPERT_POOL_BYTES,
                    "Hot-Expert 풀",
                )?,
                near_kv_bytes,
                "Near KV",
            )?,
            SNAPSHOT_ACTIVATION_BYTES,
            "스냅샷/활성화",
        )?,
        RUNTIME_RESERVE_BYTES,
        "런타임 예약",
    )?;

    let pinned_bytes = far_kv_bytes;
    let pageable_bytes = checked_add(
        ENGRAM_TABLE_HOST_BYTES,
        PAGEABLE_MISC_BYTES,
        "Pageable 합계",
    )?;

    let plan = Hy41Plan {
        max_context: cfg.max_context,
        near_cells,
        far_cells,
        dsa_layers,
        swa_layers,
        kv_cell_bytes,
        weights_main_bytes: WEIGHTS_MAIN_BYTES,
        weights_drafter_bytes: WEIGHTS_DRAFTER_BYTES,
        hot_expert_pool_bytes: HOT_EXPERT_POOL_BYTES,
        engram_table_host_bytes: ENGRAM_TABLE_HOST_BYTES,
        near_kv_bytes,
        far_kv_bytes,
        snapshot_activation_bytes: SNAPSHOT_ACTIVATION_BYTES,
        runtime_reserve_bytes: RUNTIME_RESERVE_BYTES,
        pageable_misc_bytes: PAGEABLE_MISC_BYTES,
        budget: MemoryBudget {
            vram_bytes,
            pinned_bytes,
            pageable_bytes,
        },
    };
    plan.validate_gates()?;
    Ok(plan)
}
