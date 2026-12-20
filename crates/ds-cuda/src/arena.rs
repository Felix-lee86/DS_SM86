//! `sm_86` 전용 KV/메타데이터 아레나 오프셋 계산기.
//!
//! 추론 루프 중 동적 할당(`cuMemAlloc`/`cuMemFree`) 0회를 보장하기 위해
//! 모든 슬롯 오프셋을 로드 시점에 정적으로 계산·정렬·검증한다.

use ds_core::{
    ArenaLayout, EngineError, GenerationArena as GenerationArenaContract, MemoryBudget, Result,
};

/// 디바이스(VRAM) 영역 정렬 단위.
pub const DEVICE_ALIGN: u64 = 256;
/// 호스트 Pinned 영역 정렬 단위.
pub const HOST_ALIGN: u64 = 64;
/// 투기적 검증 창의 최대 행 수(루트 1 + 후보 16).
pub const WINDOW_ROWS: u32 = 17;

/// `align`의 배수로 올림한다. `align`은 0이 아닌 2의 거듭제곱이어야 한다.
#[inline]
pub fn align_up(value: u64, align: u64) -> Result<u64> {
    if align == 0 || !align.is_power_of_two() {
        return Err(EngineError::InvalidConfig(format!(
            "유효하지 않은 정렬 단위: {align}"
        )));
    }
    let mask = align - 1;
    value
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| EngineError::InvalidConfig("정렬 계산 오버플로".into()))
}

/// 아레나 주소 구간 `[offset, offset + size)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AddressRange {
    pub offset: u64,
    pub size: u64,
}

impl AddressRange {
    /// 구간 끝(배타).
    #[inline]
    pub fn end(&self) -> Result<u64> {
        self.offset
            .checked_add(self.size)
            .ok_or_else(|| EngineError::InvalidConfig("주소 구간 오버플로".into()))
    }

    /// 상대 오프셋·길이가 이 구간 안에 완전히 포함되는지 검증한다.
    pub fn contains(&self, rel_offset: u64, len: u64) -> Result<()> {
        let end = rel_offset
            .checked_add(len)
            .ok_or_else(|| EngineError::InvalidConfig("슬롯 오프셋 오버플로".into()))?;
        if end > self.size {
            return Err(EngineError::InvalidConfig(format!(
                "슬롯 범위 초과: rel_offset={rel_offset}, len={len}, size={}",
                self.size
            )));
        }
        Ok(())
    }
}

/// 아레나 선할당 설정(바이트).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaConfig {
    pub weights_bytes: u64,
    pub kv_pool_bytes: u64,
    pub pinned_host_bytes: u64,
    pub scratch_bytes: u64,
    pub align: u64,
}

impl Default for ArenaConfig {
    fn default() -> Self {
        Self {
            weights_bytes: 0,
            kv_pool_bytes: 0,
            pinned_host_bytes: 0,
            scratch_bytes: 0,
            align: DEVICE_ALIGN,
        }
    }
}

/// 검증 완료된 아레나 고정 주소 배치.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ArenaRegions {
    pub weights: AddressRange,
    pub kv_pages: AddressRange,
    pub pinned_host: AddressRange,
    pub scratch: AddressRange,
    pub total_bytes: u64,
}

/// 고정 주소 `GenerationArena`.
///
/// 세션 전환(`reset`)은 주소와 `generation`을 변경하지 않으며,
/// 재할당(`allocate`) 시에만 `generation`이 증가한다.
#[derive(Debug, Clone)]
pub struct GenerationArena {
    config: ArenaConfig,
    regions: Option<ArenaRegions>,
    generation: u32,
    session_epoch: u64,
    allocation_count: u64,
}

impl GenerationArena {
    /// 설정으로 아레나 계산기를 만든다(아직 미할당).
    pub fn new(config: ArenaConfig) -> Self {
        Self {
            config,
            regions: None,
            generation: 0,
            session_epoch: 0,
            allocation_count: 0,
        }
    }

    /// 현재 설정.
    pub fn config(&self) -> ArenaConfig {
        self.config
    }

    /// 고정 주소 배치(미할당 시 `None`).
    pub fn regions(&self) -> Option<ArenaRegions> {
        self.regions
    }

    /// 세션 전환 횟수.
    pub fn session_epoch(&self) -> u64 {
        self.session_epoch
    }

    /// 누적 선할당 횟수(추론 중 0회 증가여야 한다).
    pub fn allocation_count(&self) -> u64 {
        self.allocation_count
    }

    /// 예산 검증 후 `ArenaLayout`을 계산한다. 할당은 수행하지 않는다.
    pub fn calculate_layout(&self, budget: MemoryBudget) -> Result<ArenaLayout> {
        let align = self.config.align;
        if align == 0 || !align.is_power_of_two() {
            return Err(EngineError::InvalidConfig(format!(
                "유효하지 않은 아레나 정렬: {align}"
            )));
        }

        let weights_aligned = align_up(self.config.weights_bytes, align)?;
        let kv_aligned = align_up(self.config.kv_pool_bytes, align)?;
        let scratch_aligned = align_up(self.config.scratch_bytes, align)?;

        let vram_required = weights_aligned
            .checked_add(kv_aligned)
            .and_then(|v| v.checked_add(scratch_aligned))
            .ok_or_else(|| EngineError::InvalidConfig("VRAM 아레나 크기 오버플로".into()))?;

        if vram_required > budget.vram_bytes {
            return Err(EngineError::BudgetExceeded(format!(
                "VRAM 예산 초과: 필요 {vram_required} B > 예산 {} B",
                budget.vram_bytes
            )));
        }

        let pinned_aligned = align_up(self.config.pinned_host_bytes, HOST_ALIGN)?;
        if pinned_aligned > budget.pinned_bytes {
            return Err(EngineError::BudgetExceeded(format!(
                "Pinned RAM 예산 초과: 필요 {pinned_aligned} B > 예산 {} B",
                budget.pinned_bytes
            )));
        }

        let total_bytes = vram_required
            .checked_add(pinned_aligned)
            .ok_or_else(|| EngineError::InvalidConfig("전체 아레나 크기 오버플로".into()))?;

        Ok(ArenaLayout {
            weights: weights_aligned,
            kv_pages: kv_aligned,
            pinned_host: pinned_aligned,
            scratch: scratch_aligned,
            total_bytes,
        })
    }

    /// 주어진 `ArenaLayout`으로부터 고정 오프셋을 계산한다.
    fn build_regions(&self, layout: ArenaLayout) -> Result<ArenaRegions> {
        let align = self.config.align;
        if layout.weights % align != 0
            || layout.kv_pages % align != 0
            || layout.scratch % align != 0
            || layout.pinned_host % HOST_ALIGN != 0
        {
            return Err(EngineError::InvalidConfig(
                "ArenaLayout 크기가 정렬 단위에 맞지 않습니다".into(),
            ));
        }

        let kv_offset = layout.weights;
        let scratch_offset = kv_offset
            .checked_add(layout.kv_pages)
            .ok_or_else(|| EngineError::InvalidConfig("scratch 오프셋 오버플로".into()))?;
        let vram_end = scratch_offset
            .checked_add(layout.scratch)
            .ok_or_else(|| EngineError::InvalidConfig("VRAM 끝 오프셋 오버플로".into()))?;
        let expected_total = vram_end
            .checked_add(layout.pinned_host)
            .ok_or_else(|| EngineError::InvalidConfig("전체 크기 오버플로".into()))?;
        if expected_total != layout.total_bytes {
            return Err(EngineError::InvalidConfig(format!(
                "ArenaLayout.total_bytes 불일치: 기대 {expected_total} B, 실제 {} B",
                layout.total_bytes
            )));
        }

        Ok(ArenaRegions {
            weights: AddressRange {
                offset: 0,
                size: layout.weights,
            },
            kv_pages: AddressRange {
                offset: kv_offset,
                size: layout.kv_pages,
            },
            scratch: AddressRange {
                offset: scratch_offset,
                size: layout.scratch,
            },
            pinned_host: AddressRange {
                offset: 0,
                size: layout.pinned_host,
            },
            total_bytes: layout.total_bytes,
        })
    }
}

impl GenerationArenaContract for GenerationArena {
    fn generation(&self) -> u32 {
        self.generation
    }

    fn plan(&self, budget: MemoryBudget) -> Result<ArenaLayout> {
        self.calculate_layout(budget)
    }

    fn allocate(&mut self, layout: ArenaLayout) -> Result<()> {
        let regions = self.build_regions(layout)?;
        self.regions = Some(regions);
        self.allocation_count = self.allocation_count.saturating_add(1);
        self.generation = self.generation.checked_add(1).ok_or_else(|| {
            EngineError::InvalidConfig("아레나 세대 번호 오버플로".into())
        })?;
        Ok(())
    }

    fn reset(&mut self) -> Result<()> {
        if self.regions.is_none() {
            return Err(EngineError::InvalidConfig(
                "할당되지 않은 아레나를 초기화할 수 없습니다".into(),
            ));
        }
        self.session_epoch = self.session_epoch.saturating_add(1);
        Ok(())
    }
}

/// `WindowKvScratch` 선할당 슬롯 오프셋 계산기.
///
/// 배치 형태는 `[layers][rows][cell_bytes]`이며, 각 행 슬롯은 `align` 경계에
/// 정렬된다. 모든 계산은 검증된 산술로 오버플로를 차단한다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowKvScratchLayout {
    pub layers: u32,
    pub rows: u32,
    pub cell_bytes: u64,
    pub align: u64,
    pub row_stride: u64,
    pub layer_stride: u64,
    pub total_bytes: u64,
}

impl WindowKvScratchLayout {
    /// 기본 정렬(`DEVICE_ALIGN`)로 검증·계산한다.
    pub fn new(layers: u32, rows: u32, cell_bytes: u64) -> Result<Self> {
        Self::with_align(layers, rows, cell_bytes, DEVICE_ALIGN)
    }

    /// 지정 정렬로 검증·계산한다.
    pub fn with_align(layers: u32, rows: u32, cell_bytes: u64, align: u64) -> Result<Self> {
        if layers == 0 {
            return Err(EngineError::InvalidConfig("WindowKvScratch layers=0".into()));
        }
        if rows == 0 || rows > WINDOW_ROWS {
            return Err(EngineError::InvalidConfig(format!(
                "WindowKvScratch rows 범위 위반: {rows} (1..={WINDOW_ROWS})"
            )));
        }
        if cell_bytes == 0 {
            return Err(EngineError::InvalidConfig(
                "WindowKvScratch cell_bytes=0".into(),
            ));
        }
        if align == 0 || !align.is_power_of_two() {
            return Err(EngineError::InvalidConfig(format!(
                "WindowKvScratch 유효하지 않은 정렬: {align}"
            )));
        }

        let row_stride = align_up(cell_bytes, align)?;
        let layer_stride = row_stride
            .checked_mul(u64::from(rows))
            .ok_or_else(|| EngineError::InvalidConfig("layer_stride 오버플로".into()))?;
        let total_bytes = layer_stride
            .checked_mul(u64::from(layers))
            .ok_or_else(|| EngineError::InvalidConfig("scratch 전체 크기 오버플로".into()))?;

        Ok(Self {
            layers,
            rows,
            cell_bytes,
            align,
            row_stride,
            layer_stride,
            total_bytes,
        })
    }

    /// `(layer, row)` 슬롯의 바이트 오프셋. 범위를 벗어나면 오류.
    pub fn slot_offset(&self, layer: u32, row: u32) -> Result<u64> {
        if layer >= self.layers {
            return Err(EngineError::InvalidConfig(format!(
                "WindowKvScratch layer 범위 초과: {layer} >= {}",
                self.layers
            )));
        }
        if row >= self.rows {
            return Err(EngineError::InvalidConfig(format!(
                "WindowKvScratch row 범위 초과: {row} >= {}",
                self.rows
            )));
        }
        let layer_base = self
            .layer_stride
            .checked_mul(u64::from(layer))
            .ok_or_else(|| EngineError::InvalidConfig("slot layer 오프셋 오버플로".into()))?;
        let offset = layer_base
            .checked_add(self.row_stride * u64::from(row))
            .ok_or_else(|| EngineError::InvalidConfig("slot row 오프셋 오버플로".into()))?;
        // 슬롯이 전체 예약 범위를 벗어나지 않는지 연역적으로 재검증.
        if offset
            .checked_add(self.cell_bytes)
            .map_or(true, |end| end > self.total_bytes)
        {
            return Err(EngineError::InvalidConfig(
                "WindowKvScratch 슬롯이 예약 범위를 벗어남".into(),
            ));
        }
        Ok(offset)
    }

    /// `(layer, row)` 슬롯의 주소 구간.
    pub fn slot_range(&self, layer: u32, row: u32) -> Result<AddressRange> {
        Ok(AddressRange {
            offset: self.slot_offset(layer, row)?,
            size: self.cell_bytes,
        })
    }

    /// 전체 예약 범위를 `scratch` 아레나 구간 안에서 검증한다.
    pub fn validate_within(&self, scratch: AddressRange) -> Result<()> {
        scratch.contains(0, self.total_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn budget(vram: u64, pinned: u64) -> MemoryBudget {
        MemoryBudget {
            vram_bytes: vram,
            pinned_bytes: pinned,
            pageable_bytes: 0,
        }
    }

    #[test]
    fn align_up_rounds_and_rejects_bad_align() {
        assert_eq!(align_up(0, 256).unwrap(), 0);
        assert_eq!(align_up(1, 256).unwrap(), 256);
        assert_eq!(align_up(256, 256).unwrap(), 256);
        assert_eq!(align_up(257, 256).unwrap(), 512);
        assert!(align_up(1, 0).is_err());
        assert!(align_up(1, 3).is_err());
        assert!(align_up(u64::MAX, 256).is_err());
    }

    #[test]
    fn plan_rejects_budget_exceeded_before_allocate() {
        let cfg = ArenaConfig {
            weights_bytes: 1000,
            kv_pool_bytes: 2000,
            pinned_host_bytes: 5000,
            scratch_bytes: 600,
            align: 256,
        };
        let arena = GenerationArena::new(cfg);
        // VRAM 필요: 1024 + 2048 + 768 = 3840, Pinned 필요: 5056
        let err = arena.plan(budget(3839, 100_000)).unwrap_err();
        assert!(matches!(err, EngineError::BudgetExceeded(_)));
        assert!(arena.regions().is_none());
        assert_eq!(arena.allocation_count(), 0);

        let err = arena.plan(budget(100_000, 5055)).unwrap_err();
        assert!(matches!(err, EngineError::BudgetExceeded(_)));

        let layout = arena.plan(budget(3840, 5056)).unwrap();
        assert_eq!(layout.weights, 1024);
        assert_eq!(layout.kv_pages, 2048);
        assert_eq!(layout.scratch, 768);
        assert_eq!(layout.pinned_host, 5056);
        assert_eq!(layout.total_bytes, 3840 + 5056);
    }

    #[test]
    fn allocate_offsets_are_aligned_and_reset_keeps_addresses() {
        let cfg = ArenaConfig {
            weights_bytes: 1024,
            kv_pool_bytes: 2048,
            pinned_host_bytes: 4096,
            scratch_bytes: 768,
            align: DEVICE_ALIGN,
        };
        let mut arena = GenerationArena::new(cfg);
        let layout = arena.plan(budget(1 << 20, 1 << 20)).unwrap();
        arena.allocate(layout).unwrap();

        let regions = arena.regions().unwrap();
        assert_eq!(regions.weights.offset % DEVICE_ALIGN, 0);
        assert_eq!(regions.kv_pages.offset % DEVICE_ALIGN, 0);
        assert_eq!(regions.kv_pages.offset, layout.weights);
        assert_eq!(regions.scratch.offset, layout.weights + layout.kv_pages);
        assert_eq!(regions.scratch.offset % DEVICE_ALIGN, 0);
        assert_eq!(regions.pinned_host.offset % HOST_ALIGN, 0);
        assert_eq!(regions.weights.end().unwrap(), regions.kv_pages.offset);
        assert_eq!(regions.kv_pages.end().unwrap(), regions.scratch.offset);

        let gen_before = arena.generation();
        let alloc_before = arena.allocation_count();
        arena.reset().unwrap();
        arena.reset().unwrap();
        assert_eq!(arena.generation(), gen_before);
        assert_eq!(arena.allocation_count(), alloc_before);
        assert_eq!(arena.session_epoch(), 2);
        assert_eq!(arena.regions().unwrap(), regions);
    }

    #[test]
    fn unallocated_reset_fails_and_bad_layout_fails() {
        let mut arena = GenerationArena::new(ArenaConfig::default());
        assert!(arena.reset().is_err());
        let bad = ArenaLayout {
            weights: 3,
            kv_pages: 0,
            pinned_host: 0,
            scratch: 0,
            total_bytes: 3,
        };
        assert!(arena.allocate(bad).is_err());
        assert_eq!(arena.generation(), 0);
        assert_eq!(arena.allocation_count(), 0);
    }

    #[test]
    fn reallocate_bumps_generation() {
        let mut arena = GenerationArena::new(ArenaConfig {
            weights_bytes: 256,
            ..Default::default()
        });
        let layout = arena.plan(budget(1 << 20, 0)).unwrap();
        arena.allocate(layout).unwrap();
        assert_eq!(arena.generation(), 1);
        arena.allocate(layout).unwrap();
        assert_eq!(arena.generation(), 2);
        assert_eq!(arena.allocation_count(), 2);
    }

    #[test]
    fn window_kv_scratch_slots_are_aligned_and_bounded() {
        let layout = WindowKvScratchLayout::new(52, WINDOW_ROWS, 100).unwrap();
        // cell_bytes=100 -> row_stride 256 정렬
        assert_eq!(layout.row_stride, 256);
        assert_eq!(layout.layer_stride, 256 * 17);
        assert_eq!(layout.total_bytes, 256 * 17 * 52);
        for layer in 0..52 {
            for row in 0..17 {
                let off = layout.slot_offset(layer, row).unwrap();
                assert_eq!(off % DEVICE_ALIGN, 0);
                let range = layout.slot_range(layer, row).unwrap();
                assert_eq!(range.size, 100);
                assert!(range.end().unwrap() <= layout.total_bytes);
                // 슬롯 간 겹침 없음
                let next_row = if row + 1 < 17 {
                    layout.slot_offset(layer, row + 1).unwrap()
                } else if layer + 1 < 52 {
                    layout.slot_offset(layer + 1, 0).unwrap()
                } else {
                    layout.total_bytes
                };
                assert!(range.end().unwrap() <= next_row);
            }
        }
        assert!(layout.slot_offset(52, 0).is_err());
        assert!(layout.slot_offset(0, 17).is_err());
        assert!(layout.slot_range(0, 16).is_ok());
        layout
            .validate_within(AddressRange {
                offset: 0,
                size: layout.total_bytes,
            })
            .unwrap();
        assert!(layout
            .validate_within(AddressRange {
                offset: 0,
                size: layout.total_bytes - 1,
            })
            .is_err());
    }

    #[test]
    fn window_kv_scratch_rejects_invalid_args_and_overflow() {
        assert!(WindowKvScratchLayout::new(0, 17, 64).is_err());
        assert!(WindowKvScratchLayout::new(1, 0, 64).is_err());
        assert!(WindowKvScratchLayout::new(1, 18, 64).is_err());
        assert!(WindowKvScratchLayout::new(1, 17, 0).is_err());
        assert!(WindowKvScratchLayout::new(1, 17, u64::MAX).is_err());
        assert!(WindowKvScratchLayout::with_align(1, 17, 64, 12).is_err());
        let tight = WindowKvScratchLayout::with_align(4, 17, 64, 64).unwrap();
        assert_eq!(tight.row_stride, 64);
        assert_eq!(tight.total_bytes, 64 * 17 * 4);
    }
}
