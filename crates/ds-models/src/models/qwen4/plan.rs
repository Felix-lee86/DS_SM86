//! Qwen4-35B-A3B MoE FITQ 3.20bpw 메모리 예산 플래너.
//!
//! ## RTX 3090 24GiB 예산 계산 근거
//! - 가중치 본체(FITQ 3.20bpw): **13.93 GiB** (VRAM).
//! - DFlash2 5층 드래프터(FITQ 8.00bpw): **0.49 GiB** (VRAM).
//! - PLE n-gram 테이블(int8row 19.4 GiB): host mmap/pageable로만 두고 VRAM 예산에서 제외.
//! - FullAttn 10층 INT8 KV 셀: `2 * (kv_heads * head_dim) + 32B 메타` = 1,056 B/셀.
//!   256K(262,144) 전량 상주 시 `262,144 * 10 * 1,056 = 2,768,240,640 B ≈ 2.58 GiB`.
//! - GDN 30층 재귀 상태 스냅샷 + 프리필/디코드 활성화: **3.00 GiB** 고정 예약.
//! - CUDA 문맥/런타임 예약: **0.50 GiB**.
//!
//! 합계(256K, kv_resident=256K) = 13.93 + 0.49 + 2.58 + 3.00 + 0.50 ≈ **20.50 GiB ≤ 24 GiB**.
//! 같은 계산식으로 12 GiB 장치 상한은 가중치만으로도 초과(14.42 GiB)하므로 즉시 거부된다.

use ds_core::{EngineError, MemoryBudget, Result};

use crate::contract::RuntimeConfig;
use super::Qwen4Meta;

pub const MIB: u64 = 1024 * 1024;
pub const GIB: u64 = MIB * 1024;

/// RTX 3090 24GiB 전체 VRAM.
pub const DEVICE_3090_BYTES: u64 = 24 * GIB;
/// 본체 가중치(FITQ 3.20bpw, 35B-A3B) VRAM 예산 = 13.93 GiB.
pub const WEIGHTS_MAIN_BYTES: u64 = (1393 * GIB) / 100;
/// DFlash2 5층 드래프터(FITQ 8.00bpw) VRAM 예산 = 0.49 GiB.
pub const WEIGHTS_DRAFTER_BYTES: u64 = (49 * GIB) / 100;
/// PLE n-gram 테이블(int8row) host pageable 예산 = 19.4 GiB.
pub const PLE_TABLE_HOST_BYTES: u64 = (194 * GIB) / 10;
/// GDN 재귀 상태 스냅샷 + 활성화/워크스페이스 예약 = 3.00 GiB.
pub const SNAPSHOT_ACTIVATION_BYTES: u64 = 3 * GIB;
/// CUDA 문맥/런타임 예약 = 0.50 GiB.
pub const RUNTIME_RESERVE_BYTES: u64 = 512 * MIB;
/// 토크나이저/기타 Pageable 오버헤드.
pub const PAGEABLE_MISC_BYTES: u64 = 64 * MIB;

/// 할당 전 정적 계산 결과.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4Plan {
    pub max_context: u32,
    pub near_cells: u32,
    pub far_cells: u32,
    pub full_layers: u32,
    pub gdn_layers: u32,
    pub kv_cell_bytes: u64,
    pub weights_main_bytes: u64,
    pub weights_drafter_bytes: u64,
    pub ple_table_host_bytes: u64,
    pub near_kv_bytes: u64,
    pub far_kv_bytes: u64,
    pub snapshot_activation_bytes: u64,
    pub runtime_reserve_bytes: u64,
    pub pageable_misc_bytes: u64,
    pub budget: MemoryBudget,
}

impl Qwen4Plan {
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

/// Qwen4 정적 메모리 예산을 산출한다.
pub fn plan_qwen4(meta: &Qwen4Meta, cfg: &RuntimeConfig) -> Result<Qwen4Plan> {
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
    let full_layers = meta.full_layers();
    let gdn_layers = meta.gdn_layers();
    let kv_cell_bytes = meta.kv_cell_bytes();

    let near_kv_bytes = checked_mul(
        checked_mul(
            u64::from(near_cells),
            u64::from(full_layers),
            "Near FullAttn KV 셀",
        )?,
        kv_cell_bytes,
        "Near KV 바이트",
    )?;
    let far_kv_bytes = checked_mul(
        checked_mul(
            u64::from(far_cells),
            u64::from(full_layers),
            "Far FullAttn KV 셀",
        )?,
        kv_cell_bytes,
        "Far KV 바이트",
    )?;

    let vram_bytes = checked_add(
        checked_add(
            checked_add(
                checked_add(
                    WEIGHTS_MAIN_BYTES,
                    WEIGHTS_DRAFTER_BYTES,
                    "가중치 본체+드래프터",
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
        PLE_TABLE_HOST_BYTES,
        PAGEABLE_MISC_BYTES,
        "Pageable 합계",
    )?;

    let plan = Qwen4Plan {
        max_context: cfg.max_context,
        near_cells,
        far_cells,
        full_layers,
        gdn_layers,
        kv_cell_bytes,
        weights_main_bytes: WEIGHTS_MAIN_BYTES,
        weights_drafter_bytes: WEIGHTS_DRAFTER_BYTES,
        ple_table_host_bytes: PLE_TABLE_HOST_BYTES,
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
