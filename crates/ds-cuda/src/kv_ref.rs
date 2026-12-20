//! `kernels/sm86/kv_stage.cu` 커널 3종의 Rust CPU 참조 구현과
//! 런치 파라미터 계산기.
//!
//! - [`kv_stage_far_2d_ref`]: 실제 사용 셀만 Host Pinned Far → VRAM Stage로 복사
//! - [`kv_append_int8_ref`]: 새 토큰 K/V 헤드별 INT8 양자화 후 Near/Far 기록
//! - [`lego_swa_tail_rerope_ref`]: 레고 KV SWA 꼬리 Pre-RoPE FP16 K를
//!   새 절대 위치로 NeoX RoPE 재회전 + INT8 양자화 후 링버퍼 복원
//!
//! KV 셀 AoS 레이아웃(`cell_bytes`는 16바이트 배수로 패딩):
//! `[k_scale: f32 * heads][v_scale: f32 * heads][k_q: i8 * heads * dim][v_q: i8 * heads * dim]`

use crate::ops_ref::{f16_to_f32, KernelError};

/// Far KV 스테이징 커널의 워프/블록 상수.
pub const KV_STAGE_WARPS_PER_BLOCK: u32 = 8;
/// KV/레고 커널 공통 블록 스레드 수(256 = 8워프).
pub const KV_STAGE_BLOCK_THREADS: u32 = 256;
/// 레고 KV SWA 꼬리 보존 행 수.
pub const LEGO_SWA_TAIL_ROWS: usize = 2048;
/// 대칭 INT8 양자화 최대 절대값.
pub const KV_QUANT_MAX_ABS: f32 = 127.0;

/// 2D 그리드를 포함한 KV 계열 커널 런치 파라미터.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvLaunch {
    pub grid_x: u32,
    pub grid_y: u32,
    pub block_x: u32,
    pub shared_mem_bytes: u32,
}

/// KV 셀 AoS 레이아웃 오프셋.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvCellLayout {
    pub num_heads: usize,
    pub head_dim: usize,
    pub cell_bytes: usize,
    pub k_scale_offset: usize,
    pub v_scale_offset: usize,
    pub k_q_offset: usize,
    pub v_q_offset: usize,
}

impl KvCellLayout {
    /// 헤드 수와 헤드 차원으로 셀 레이아웃을 계산한다.
    /// `cell_bytes`는 16바이트 정렬(`uint4` 스테이징 복사)로 올림한다.
    pub fn for_shape(num_heads: usize, head_dim: usize) -> Result<Self, KernelError> {
        if num_heads == 0 {
            return Err(err("num_heads는 1 이상이어야 합니다"));
        }
        if head_dim == 0 {
            return Err(err("head_dim은 1 이상이어야 합니다"));
        }
        let n = num_heads
            .checked_mul(head_dim)
            .ok_or_else(|| err("num_heads * head_dim 오버플로"))?;
        let scale_bytes = num_heads
            .checked_mul(4)
            .ok_or_else(|| err("스케일 바이트 오버플로"))?;
        let k_q_offset = scale_bytes
            .checked_mul(2)
            .ok_or_else(|| err("K q 오프셋 오버플로"))?;
        let v_q_offset = k_q_offset
            .checked_add(n)
            .ok_or_else(|| err("V q 오프셋 오버플로"))?;
        let raw = v_q_offset
            .checked_add(n)
            .ok_or_else(|| err("KV 셀 크기 오버플로"))?;
        let cell_bytes = raw
            .checked_add(15)
            .ok_or_else(|| err("KV 셀 정렬 오버플로"))?
            & !15usize;
        Ok(Self {
            num_heads,
            head_dim,
            cell_bytes,
            k_scale_offset: 0,
            v_scale_offset: scale_bytes,
            k_q_offset,
            v_q_offset,
        })
    }
}

fn err(message: impl Into<String>) -> KernelError {
    KernelError {
        message: message.into(),
    }
}

fn round_ties_even_f32(value: f32) -> f32 {
    if !value.is_finite() {
        return value;
    }
    let floor = value.floor();
    let diff = value - floor;
    if diff > 0.5 {
        floor + 1.0
    } else if diff < 0.5 {
        floor
    } else if (floor % 2.0) == 0.0 {
        floor
    } else {
        floor + 1.0
    }
}

fn quantize_i8(value: f32, inv_scale: f32) -> i8 {
    round_ties_even_f32(value * inv_scale).clamp(-127.0, 127.0) as i8
}

fn ceil_div(a: usize, b: usize) -> Outcome<usize> {
    a.checked_add(b - 1)
        .map(|v| v / b)
        .ok_or_else(|| err("그리드 크기 오버플로"))
}

type Outcome<T> = Result<T, KernelError>;

fn as_i32(value: usize, name: &str) -> Outcome<i32> {
    i32::try_from(value).map_err(|_| err(format!("{name}가 int32 범위를 초과했습니다")))
}

/// Far 스테이징 시 실제로 복사해야 하는 셀 수.
///
/// `needed_cells = min(max_pos + 1, ctx) - far_at` (음수는 0).
pub fn kv_stage_needed_cells(max_pos: usize, ctx: usize, far_at: usize) -> usize {
    if far_at >= ctx {
        return 0;
    }
    let end = max_pos.saturating_add(1).min(ctx);
    end.saturating_sub(far_at)
}

/// Host Pinned Far KV → VRAM Stage 복사 CPU 참조 구현.
///
/// 스테이지는 레이어마다 `stage_cells` 셀 용량을 가지며, 각 레이어의
/// `[far_at .. far_at + needed)` 셀을 스테이지 상대 인덱스 `0..needed`로 복사한다.
/// 반환값은 실제 복사한 총 바이트 수다.
pub fn kv_stage_far_2d_ref(
    host_far: &[u8],
    vram_stage: &mut [u8],
    layers: usize,
    ctx: usize,
    far_at: usize,
    max_pos: usize,
    stage_cells: usize,
    cell_bytes: usize,
) -> Outcome<usize> {
    if layers == 0 {
        return Err(err("layers는 1 이상이어야 합니다"));
    }
    if cell_bytes == 0 || cell_bytes % 16 != 0 {
        return Err(err("cell_bytes는 16의 양수 배수여야 합니다"));
    }
    as_i32(layers, "layers")?;
    as_i32(ctx, "ctx")?;
    as_i32(far_at, "far_at")?;
    as_i32(max_pos, "max_pos")?;
    as_i32(stage_cells, "stage_cells")?;
    as_i32(cell_bytes, "cell_bytes")?;
    if far_at > ctx {
        return Ok(0);
    }
    if stage_cells == 0 {
        return Ok(0);
    }

    let host_stride = ctx
        .checked_mul(cell_bytes)
        .ok_or_else(|| err("호스트 레이어 크기 오버플로"))?;
    let stage_stride = stage_cells
        .checked_mul(cell_bytes)
        .ok_or_else(|| err("스테이지 레이어 크기 오버플로"))?;
    let host_need = layers
        .checked_mul(host_stride)
        .ok_or_else(|| err("호스트 버퍼 크기 오버플로"))?;
    let stage_need = layers
        .checked_mul(stage_stride)
        .ok_or_else(|| err("스테이지 버퍼 크기 오버플로"))?;
    if host_far.len() < host_need {
        return Err(err(format!(
            "host_far 길이({})가 필요 크기({host_need})보다 작습니다",
            host_far.len()
        )));
    }
    if vram_stage.len() < stage_need {
        return Err(err(format!(
            "vram_stage 길이({})가 필요 크기({stage_need})보다 작습니다",
            vram_stage.len()
        )));
    }

    let needed = kv_stage_needed_cells(max_pos, ctx, far_at).min(stage_cells);
    if needed == 0 {
        return Ok(0);
    }
    for layer in 0..layers {
        for cell in 0..needed {
            let src = layer * host_stride + (far_at + cell) * cell_bytes;
            let dst = layer * stage_stride + cell * cell_bytes;
            vram_stage[dst..dst + cell_bytes]
                .copy_from_slice(&host_far[src..src + cell_bytes]);
        }
    }
    Ok(layers * needed * cell_bytes)
}

fn write_scale(cell: &mut [u8], offset: usize, head: usize, scale: f32) {
    let at = offset + head * 4;
    cell[at..at + 4].copy_from_slice(&scale.to_le_bytes());
}

fn quantize_head_into(
    input_f16: &[u16],
    cell: &mut [u8],
    scale_offset: usize,
    q_offset: usize,
    head_dim: usize,
    head: usize,
) {
    let src = &input_f16[head * head_dim..(head + 1) * head_dim];
    let mut absmax = 0.0_f32;
    for &bits in src {
        absmax = absmax.max(f16_to_f32(bits).abs());
    }
    let scale = absmax / KV_QUANT_MAX_ABS;
    write_scale(cell, scale_offset, head, scale);
    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
    let q_base = q_offset + head * head_dim;
    for (i, &bits) in src.iter().enumerate() {
        cell[q_base + i] = quantize_i8(f16_to_f32(bits), inv) as u8;
    }
}

/// 새 토큰 K/V를 헤드별 INT8 양자화해 Near 또는 Far 버퍼에 기록하는 CPU 참조.
///
/// `pos < far_at`이면 `near_buf[pos]`, 아니면 `far_buf[pos]` 셀에 쓴다.
/// `pos >= ctx` 또는 Near 용량 초과는 커널과 동일하게 무시(no-op)한다.
pub fn kv_append_int8_ref(
    k_f16: &[u16],
    v_f16: &[u16],
    near_buf: &mut [u8],
    far_buf: &mut [u8],
    pos: usize,
    far_at: usize,
    ctx: usize,
    near_cells: usize,
    num_heads: usize,
    head_dim: usize,
) -> Outcome<()> {
    let layout = KvCellLayout::for_shape(num_heads, head_dim)?;
    let n = num_heads
        .checked_mul(head_dim)
        .ok_or_else(|| err("num_heads * head_dim 오버플로"))?;
    if k_f16.len() != n {
        return Err(err(format!(
            "k_f16 길이({})가 num_heads*head_dim({n})와 다릅니다",
            k_f16.len()
        )));
    }
    if v_f16.len() != n {
        return Err(err(format!(
            "v_f16 길이({})가 num_heads*head_dim({n})와 다릅니다",
            v_f16.len()
        )));
    }
    as_i32(pos, "pos")?;
    as_i32(far_at, "far_at")?;
    as_i32(ctx, "ctx")?;
    as_i32(near_cells, "near_cells")?;
    as_i32(layout.cell_bytes, "cell_bytes")?;
    if pos >= ctx || far_at > ctx {
        return Ok(());
    }

    let near_need = near_cells
        .checked_mul(layout.cell_bytes)
        .ok_or_else(|| err("near 버퍼 크기 오버플로"))?;
    let far_need = ctx
        .checked_mul(layout.cell_bytes)
        .ok_or_else(|| err("far 버퍼 크기 오버플로"))?;
    if near_buf.len() < near_need {
        return Err(err(format!(
            "near_buf 길이({})가 필요 크기({near_need})보다 작습니다",
            near_buf.len()
        )));
    }
    if far_buf.len() < far_need {
        return Err(err(format!(
            "far_buf 길이({})가 필요 크기({far_need})보다 작습니다",
            far_buf.len()
        )));
    }

    let use_near = pos < far_at;
    if use_near && pos >= near_cells {
        return Ok(());
    }
    let start = pos * layout.cell_bytes;
    let target = if use_near {
        &mut near_buf[start..start + layout.cell_bytes]
    } else {
        &mut far_buf[start..start + layout.cell_bytes]
    };
    for head in 0..num_heads {
        quantize_head_into(
            k_f16,
            target,
            layout.k_scale_offset,
            layout.k_q_offset,
            head_dim,
            head,
        );
        quantize_head_into(
            v_f16,
            target,
            layout.v_scale_offset,
            layout.v_q_offset,
            head_dim,
            head,
        );
    }
    Ok(())
}

/// 레고 KV SWA 꼬리 Pre-RoPE FP16 K 재회전 + INT8 양자화 CPU 참조.
///
/// `k_pre_rope_f16`은 `[num_rows, num_heads, head_dim]` FP16 비트 패턴이며,
/// 각 행의 새 절대 위치는 `new_base_pos + row`, 링 슬롯은
/// `(new_base_pos + row) % ring_cells`이다. 셀의 K 영역만 갱신한다.
pub fn lego_swa_tail_rerope_ref(
    k_pre_rope_f16: &[u16],
    ring_buf: &mut [u8],
    num_rows: usize,
    num_heads: usize,
    head_dim: usize,
    ring_cells: usize,
    new_base_pos: i32,
    theta: f32,
) -> Outcome<()> {
    if num_rows == 0 {
        return Err(err("num_rows는 1 이상이어야 합니다"));
    }
    if head_dim % 2 != 0 {
        return Err(err("head_dim은 NeoX 절반 분할을 위해 짝수여야 합니다"));
    }
    if !theta.is_finite() || theta <= 0.0 {
        return Err(err("theta는 0보다 큰 유한값이어야 합니다"));
    }
    if new_base_pos < 0 {
        return Err(err("new_base_pos는 0 이상이어야 합니다"));
    }
    if ring_cells == 0 {
        return Err(err("ring_cells는 1 이상이어야 합니다"));
    }
    let layout = KvCellLayout::for_shape(num_heads, head_dim)?;
    as_i32(num_rows, "num_rows")?;
    as_i32(ring_cells, "ring_cells")?;
    let last_pos = (new_base_pos as i64) + (num_rows as i64) - 1;
    if last_pos > i32::MAX as i64 {
        return Err(err("복원 위치가 int32 범위를 초과했습니다"));
    }
    let expected = num_rows
        .checked_mul(num_heads)
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| err("입력 크기 오버플로"))?;
    if k_pre_rope_f16.len() != expected {
        return Err(err(format!(
            "k_pre_rope_f16 길이({})가 기대 크기({expected})와 다릅니다",
            k_pre_rope_f16.len()
        )));
    }
    let ring_need = ring_cells
        .checked_mul(layout.cell_bytes)
        .ok_or_else(|| err("링 버퍼 크기 오버플로"))?;
    if ring_buf.len() < ring_need {
        return Err(err(format!(
            "ring_buf 길이({})가 필요 크기({ring_need})보다 작습니다",
            ring_buf.len()
        )));
    }

    let half_dim = head_dim / 2;
    let inv_dim = 1.0_f32 / head_dim as f32;
    let mut rotated = vec![0.0_f32; head_dim];
    let mut cos_half = vec![0.0_f32; half_dim];
    let mut sin_half = vec![0.0_f32; half_dim];

    for row in 0..num_rows {
        let pos = new_base_pos + row as i32;
        let slot = (pos as usize) % ring_cells;
        for i in 0..half_dim {
            let freq = theta.powf(-2.0_f32 * i as f32 * inv_dim);
            let angle = pos as f32 * freq;
            let (sin, cos) = angle.sin_cos();
            sin_half[i] = sin;
            cos_half[i] = cos;
        }
        let cell_start = slot * layout.cell_bytes;
        let cell = &mut ring_buf[cell_start..cell_start + layout.cell_bytes];
        for head in 0..num_heads {
            let base = (row * num_heads + head) * head_dim;
            for i in 0..half_dim {
                let x0 = f16_to_f32(k_pre_rope_f16[base + i]);
                let x1 = f16_to_f32(k_pre_rope_f16[base + i + half_dim]);
                rotated[i] = x0 * cos_half[i] - x1 * sin_half[i];
                rotated[i + half_dim] = x1 * cos_half[i] + x0 * sin_half[i];
            }
            let mut absmax = 0.0_f32;
            for &v in &rotated {
                absmax = absmax.max(v.abs());
            }
            let scale = absmax / KV_QUANT_MAX_ABS;
            write_scale(cell, layout.k_scale_offset, head, scale);
            let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            let q_base = layout.k_q_offset + head * head_dim;
            for (i, &v) in rotated.iter().enumerate() {
                cell[q_base + i] = quantize_i8(v, inv) as u8;
            }
        }
    }
    Ok(())
}

/// `kv_stage_far_2d_kernel` 런치 파라미터 계산기.
pub fn kv_stage_far_2d_launch(
    layers: usize,
    ctx: usize,
    far_at: usize,
    stage_cells: usize,
    cell_bytes: usize,
) -> Outcome<KvLaunch> {
    if layers == 0 {
        return Err(err("layers는 1 이상이어야 합니다"));
    }
    if cell_bytes == 0 || cell_bytes % 16 != 0 {
        return Err(err("cell_bytes는 16의 양수 배수여야 합니다"));
    }
    as_i32(layers, "layers")?;
    as_i32(ctx, "ctx")?;
    as_i32(far_at, "far_at")?;
    as_i32(stage_cells, "stage_cells")?;
    as_i32(cell_bytes, "cell_bytes")?;
    if layers > 65535 {
        // blockIdx.y 최대 65535 (그리드 y 차원 한도)를 넘는 레이어 수 방지.
        return Err(err("layers가 CUDA grid.y 한도를 초과했습니다"));
    }
    let warps = KV_STAGE_WARPS_PER_BLOCK as usize;
    let bound_cells = if far_at >= ctx {
        0
    } else {
        (ctx - far_at).min(stage_cells)
    };
    let grid_x = if bound_cells == 0 {
        1
    } else {
        ceil_div(bound_cells, warps)?
    };
    Ok(KvLaunch {
        grid_x: grid_x as u32,
        grid_y: layers as u32,
        block_x: KV_STAGE_BLOCK_THREADS,
        shared_mem_bytes: 0,
    })
}

/// `kv_append_int8_kernel` 런치 파라미터 계산기.
pub fn kv_append_int8_launch(num_heads: usize, head_dim: usize) -> Outcome<KvLaunch> {
    if head_dim == 0 {
        return Err(err("head_dim은 1 이상이어야 합니다"));
    }
    let layout = KvCellLayout::for_shape(num_heads, head_dim)?;
    as_i32(layout.cell_bytes, "cell_bytes")?;
    let warps = KV_STAGE_WARPS_PER_BLOCK as usize;
    let grid_x = ceil_div(num_heads, warps)?;
    Ok(KvLaunch {
        grid_x: grid_x as u32,
        grid_y: 1,
        block_x: KV_STAGE_BLOCK_THREADS,
        shared_mem_bytes: 0,
    })
}

/// `lego_swa_tail_rerope_kernel` 런치 파라미터 계산기.
pub fn lego_swa_tail_rerope_launch(
    num_rows: usize,
    num_heads: usize,
    head_dim: usize,
    ring_cells: usize,
    theta: f32,
) -> Outcome<KvLaunch> {
    if num_rows == 0 {
        return Err(err("num_rows는 1 이상이어야 합니다"));
    }
    if head_dim % 2 != 0 {
        return Err(err("head_dim은 짝수여야 합니다"));
    }
    if !theta.is_finite() || theta <= 0.0 {
        return Err(err("theta는 0보다 큰 유한값이어야 합니다"));
    }
    if ring_cells == 0 {
        return Err(err("ring_cells는 1 이상이어야 합니다"));
    }
    KvCellLayout::for_shape(num_heads, head_dim)?;
    as_i32(num_rows, "num_rows")?;
    as_i32(ring_cells, "ring_cells")?;
    if num_heads > 65535 {
        return Err(err("num_heads가 CUDA grid.y 한도를 초과했습니다"));
    }
    let shared = (KV_STAGE_WARPS_PER_BLOCK as usize)
        .checked_mul(head_dim)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| err("공유 메모리 크기 오버플로"))?;
    if shared > 48 * 1024 {
        return Err(err("공유 메모리 크기가 48 KiB를 초과했습니다"));
    }
    let warps = KV_STAGE_WARPS_PER_BLOCK as usize;
    let grid_x = ceil_div(num_rows, warps)?;
    Ok(KvLaunch {
        grid_x: grid_x as u32,
        grid_y: num_heads as u32,
        block_x: KV_STAGE_BLOCK_THREADS,
        shared_mem_bytes: shared as u32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops_ref::{f32_to_f16_rne, ROPE_DEFAULT_THETA};

    fn f16s(values: &[f32]) -> Vec<u16> {
        values.iter().map(|&v| f32_to_f16_rne(v)).collect()
    }

    fn read_scale(cell: &[u8], offset: usize, head: usize) -> f32 {
        let at = offset + head * 4;
        f32::from_le_bytes(cell[at..at + 4].try_into().unwrap())
    }

    #[test]
    fn cell_layout_aligns_16_and_rejects_bad_shape() {
        let layout = KvCellLayout::for_shape(4, 128).unwrap();
        assert_eq!(layout.k_scale_offset, 0);
        assert_eq!(layout.v_scale_offset, 16);
        assert_eq!(layout.k_q_offset, 32);
        assert_eq!(layout.v_q_offset, 32 + 512);
        assert_eq!(layout.cell_bytes % 16, 0);
        assert_eq!(layout.cell_bytes, 1056);

        let tiny = KvCellLayout::for_shape(1, 1).unwrap();
        assert_eq!(tiny.k_q_offset, 8);
        assert_eq!(tiny.v_q_offset, 9);
        assert_eq!(tiny.cell_bytes, 16);

        assert!(KvCellLayout::for_shape(0, 8).is_err());
        assert!(KvCellLayout::for_shape(1, 0).is_err());
    }

    #[test]
    fn far_stage_copies_only_needed_cells_across_layers() {
        let layers = 2usize;
        let ctx = 8usize;
        let far_at = 3usize;
        let stage_cells = 6usize;
        let cell_bytes = 32usize;
        let mut host = vec![0u8; layers * ctx * cell_bytes];
        for layer in 0..layers {
            for pos in 0..ctx {
                for b in 0..cell_bytes {
                    host[(layer * ctx + pos) * cell_bytes + b] =
                        (layer * 100 + pos) as u8 ^ (b as u8);
                }
            }
        }
        let mut stage = vec![0xAAu8; layers * stage_cells * cell_bytes];
        let copied =
            kv_stage_far_2d_ref(&host, &mut stage, layers, ctx, far_at, 5, stage_cells, cell_bytes)
                .unwrap();
        assert_eq!(kv_stage_needed_cells(5, ctx, far_at), 3);
        assert_eq!(copied, layers * 3 * cell_bytes);
        for layer in 0..layers {
            for cell in 0..3 {
                let src = &host[(layer * ctx + far_at + cell) * cell_bytes
                    ..(layer * ctx + far_at + cell + 1) * cell_bytes];
                let dst = &stage[(layer * stage_cells + cell) * cell_bytes
                    ..(layer * stage_cells + cell + 1) * cell_bytes];
                assert_eq!(src, dst, "layer={layer} cell={cell}");
            }
            for cell in 3..stage_cells {
                let dst = &stage[(layer * stage_cells + cell) * cell_bytes
                    ..(layer * stage_cells + cell + 1) * cell_bytes];
                assert!(dst.iter().all(|&b| b == 0xAA), "미사용 셀 오염 layer={layer} cell={cell}");
            }
        }

        // max_pos가 컨텍스트 끝을 넘으면 ctx - far_at로 상한 클램프.
        let mut stage2 = vec![0u8; layers * stage_cells * cell_bytes];
        let copied2 =
            kv_stage_far_2d_ref(&host, &mut stage2, layers, ctx, far_at, 999, stage_cells, cell_bytes)
                .unwrap();
        assert_eq!(copied2, layers * (ctx - far_at) * cell_bytes);
        assert_eq!(kv_stage_needed_cells(999, ctx, far_at), ctx - far_at);

        // max_pos + 1 <= far_at이면 복사 0.
        let mut stage3 = vec![0x55u8; layers * stage_cells * cell_bytes];
        let copied3 =
            kv_stage_far_2d_ref(&host, &mut stage3, layers, ctx, far_at, 2, stage_cells, cell_bytes)
                .unwrap();
        assert_eq!(copied3, 0);
        assert!(stage3.iter().all(|&b| b == 0x55));

        // far_at > ctx도 no-op.
        let copied4 =
            kv_stage_far_2d_ref(&host, &mut stage3, layers, ctx, ctx + 1, 5, stage_cells, cell_bytes)
                .unwrap();
        assert_eq!(copied4, 0);

        // 경계/검증 오류.
        assert!(kv_stage_far_2d_ref(&host, &mut stage, 0, ctx, far_at, 5, stage_cells, cell_bytes).is_err());
        assert!(kv_stage_far_2d_ref(&host, &mut stage, layers, ctx, far_at, 5, stage_cells, 24).is_err());
        assert!(kv_stage_far_2d_ref(&host[..10], &mut stage, layers, ctx, far_at, 5, stage_cells, cell_bytes).is_err());
        assert!(kv_stage_far_2d_ref(&host, &mut stage[..10], layers, ctx, far_at, 5, stage_cells, cell_bytes).is_err());
    }

    #[test]
    fn append_int8_near_far_boundary_and_quantization() {
        let heads = 2usize;
        let dim = 4usize;
        let layout = KvCellLayout::for_shape(heads, dim).unwrap();
        let near_cells = 3usize;
        let far_at = 3usize;
        let ctx = 6usize;
        let mut near = vec![0u8; near_cells * layout.cell_bytes];
        let mut far = vec![0u8; ctx * layout.cell_bytes];

        let k = f16s(&[1.0, -0.5, 0.25, -2.0, 0.0, 0.0, 0.0, 0.0]);
        let v = f16s(&[0.0, 2.0, -1.0, 0.5, 4.0, -4.0, 1.0, 2.0]);
        kv_append_int8_ref(&k, &v, &mut near, &mut far, 2, far_at, ctx, near_cells, heads, dim)
            .unwrap();
        // pos=2 < far_at → Near 셀 2만 기록.
        let near_cell = &near[2 * layout.cell_bytes..3 * layout.cell_bytes];
        assert!(far.iter().all(|&b| b == 0), "Near 기록 시 Far 변경 금지");
        for head in 0..heads {
            let ks = read_scale(near_cell, layout.k_scale_offset, head);
            let vs = read_scale(near_cell, layout.v_scale_offset, head);
            if head == 1 {
                assert_eq!(ks, 0.0);
                let qbase = layout.k_q_offset + head * dim;
                assert!(near_cell[qbase..qbase + dim].iter().all(|&b| b == 0));
            } else {
                assert!(ks > 0.0);
                for i in 0..dim {
                    let q = near_cell[layout.k_q_offset + head * dim + i] as i8 as i32;
                    assert!((-127..=127).contains(&q));
                    let x = f16_to_f32(k[head * dim + i]);
                    let deq = q as f32 * ks;
                    assert!((deq - x).abs() <= ks * 0.51 + 1e-5, "K head{head} i{i}");
                }
            }
            assert!(vs > 0.0);
            for i in 0..dim {
                let qv = near_cell[layout.v_q_offset + head * dim + i] as i8 as i32;
                assert!((-127..=127).contains(&qv));
                let xv = f16_to_f32(v[head * dim + i]);
                let deqv = qv as f32 * vs;
                assert!((deqv - xv).abs() <= vs * 0.51 + 1e-5, "V head{head} i{i}");
            }
        }
        // 최대 절대값은 ±127로 포화되어야 한다(head0 K: -2.0 → absmax).
        let q_absmax = near_cell[layout.k_q_offset + 3] as i8;
        assert_eq!(q_absmax, -127);

        // pos=far_at=3 → Far 셀 3 기록, Near 불변.
        let near_before = near.clone();
        kv_append_int8_ref(&k, &v, &mut near, &mut far, 3, far_at, ctx, near_cells, heads, dim)
            .unwrap();
        assert_eq!(near, near_before);
        assert!(far[3 * layout.cell_bytes..4 * layout.cell_bytes].iter().any(|&b| b != 0));
        assert!(far[..3 * layout.cell_bytes].iter().all(|&b| b == 0));

        // pos >= ctx 또는 Near 용량 초과 → no-op.
        let far_before = far.clone();
        kv_append_int8_ref(&k, &v, &mut near, &mut far, ctx, far_at, ctx, near_cells, heads, dim)
            .unwrap();
        assert_eq!(far, far_before);
        // near_cells=2, far_at=3, pos=2 → Near 용량 초과 no-op.
        let mut tiny_near = vec![0u8; 2 * layout.cell_bytes];
        kv_append_int8_ref(&k, &v, &mut tiny_near, &mut far, 2, far_at, ctx, 2, heads, dim)
            .unwrap();
        assert!(tiny_near.iter().all(|&b| b == 0));

        // 검증 오류.
        assert!(kv_append_int8_ref(&k[..4], &v, &mut near, &mut far, 0, far_at, ctx, near_cells, heads, dim).is_err());
        assert!(kv_append_int8_ref(&k, &v, &mut near[..1], &mut far, 0, far_at, ctx, near_cells, heads, dim).is_err());
        assert!(kv_append_int8_ref(&k, &v, &mut near, &mut far, 0, far_at, ctx, near_cells, 0, dim).is_err());
    }

    fn rerope_expected(vals: &[f32], pos: i32, theta: f32) -> Vec<f32> {
        let dim = vals.len();
        let half = dim / 2;
        let mut out = vec![0.0_f32; dim];
        for i in 0..half {
            let freq = theta.powf(-2.0 * i as f32 / dim as f32);
            let (sin, cos) = ((pos as f32) * freq).sin_cos();
            out[i] = vals[i] * cos - vals[i + half] * sin;
            out[i + half] = vals[i + half] * cos + vals[i] * sin;
        }
        out
    }

    #[test]
    fn lego_tail_rerope_matches_formula_and_ring_wrap() {
        let rows = 6usize;
        let heads = 2usize;
        let dim = 4usize;
        let ring_cells = 4usize;
        let new_base_pos = 2i32;
        let layout = KvCellLayout::for_shape(heads, dim).unwrap();
        let mut ring = vec![0xCCu8; ring_cells * layout.cell_bytes];
        // V 영역은 별도 패턴으로 초기화해 K 복원이 V를 건드리지 않는지 확인.
        for slot in 0..ring_cells {
            let base = slot * layout.cell_bytes;
            ring[base + layout.v_scale_offset..base + layout.k_q_offset].fill(0x5A);
            let vq = base + layout.v_q_offset;
            let vq_end = vq + heads * dim;
            ring[vq..vq_end].fill(0x5A);
        }
        let mut vals = Vec::with_capacity(rows * heads * dim);
        for r in 0..rows {
            for h in 0..heads {
                for i in 0..dim {
                    vals.push(((r * 7 + h * 3 + i) as f32 * 0.25) - 1.5);
                }
            }
        }
        let k_f16 = f16s(&vals);
        lego_swa_tail_rerope_ref(
            &k_f16,
            &mut ring,
            rows,
            heads,
            dim,
            ring_cells,
            new_base_pos,
            ROPE_DEFAULT_THETA,
        )
        .unwrap();

        // 마지막으로 각 슬롯을 덮어쓴 행: pos = 2..7 → slot 0:row2, slot1:row3,
        // slot2:row4(pos6), slot3:row5(pos7).
        let last_row = [2usize, 3, 4, 5];
        for slot in 0..ring_cells {
            let row = last_row[slot];
            let pos = new_base_pos + row as i32;
            let cell = &ring[slot * layout.cell_bytes..(slot + 1) * layout.cell_bytes];
            for h in 0..heads {
                let src: Vec<f32> = (0..dim)
                    .map(|i| f16_to_f32(k_f16[(row * heads + h) * dim + i]))
                    .collect();
                let expected = rerope_expected(&src, pos, ROPE_DEFAULT_THETA);
                let scale = read_scale(cell, layout.k_scale_offset, h);
                assert!(scale > 0.0);
                for i in 0..dim {
                    let q = cell[layout.k_q_offset + h * dim + i] as i8 as i32;
                    assert!((-127..=127).contains(&q));
                    let deq = q as f32 * scale;
                    assert!(
                        (deq - expected[i]).abs() <= scale * 0.51 + 1e-4,
                        "slot={slot} head={h} i={i}"
                    );
                }
            }
            // V 영역 불변.
            let vq = layout.v_q_offset;
            assert!(
                cell[vq..vq + heads * dim].iter().all(|&b| b == 0x5A),
                "slot={slot} V q 오염"
            );
            for b in layout.v_scale_offset..layout.k_q_offset {
                assert_eq!(cell[b], 0x5A, "slot={slot} V scale 오염");
            }
        }

        // 위치가 바뀌면 회전 결과도 달라져야 한다.
        let mut ring_a = vec![0u8; ring_cells * layout.cell_bytes];
        let mut ring_b = vec![0u8; ring_cells * layout.cell_bytes];
        let one = f16s(&[1.0, 2.0, 3.0, 4.0]);
        lego_swa_tail_rerope_ref(&one, &mut ring_a, 1, 1, 4, 4, 0, ROPE_DEFAULT_THETA).unwrap();
        lego_swa_tail_rerope_ref(&one, &mut ring_b, 1, 1, 4, 4, 5, ROPE_DEFAULT_THETA).unwrap();
        assert_ne!(
            &ring_a[layout.k_q_offset..layout.k_q_offset + 4],
            &ring_b[layout.k_q_offset..layout.k_q_offset + 4]
        );
    }

    #[test]
    fn lego_tail_rerope_zero_input_and_validation() {
        let mut ring = vec![0x77u8; 4 * 16];
        let zeros = vec![0u16; 4];
        lego_swa_tail_rerope_ref(&zeros, &mut ring, 1, 1, 4, 4, 0, 10000.0).unwrap();
        // K scale/q는 0, V 영역은 그대로.
        assert_eq!(read_scale(&ring, 0, 0), 0.0);
        assert!(ring[8..12].iter().all(|&b| b == 0));
        assert!(ring[12..16].iter().all(|&b| b == 0x77));

        let one = f16s(&[1.0, 2.0, 3.0, 4.0]);
        assert!(lego_swa_tail_rerope_ref(&one, &mut ring, 1, 1, 3, 4, 0, 10000.0).is_err());
        assert!(lego_swa_tail_rerope_ref(&one, &mut ring, 1, 1, 4, 0, 0, 10000.0).is_err());
        assert!(lego_swa_tail_rerope_ref(&one, &mut ring, 1, 1, 4, 4, -1, 10000.0).is_err());
        assert!(lego_swa_tail_rerope_ref(&one, &mut ring, 1, 1, 4, 4, 0, 0.0).is_err());
        assert!(lego_swa_tail_rerope_ref(&one, &mut ring, 0, 1, 4, 4, 0, 10000.0).is_err());
        assert!(lego_swa_tail_rerope_ref(&one[..3], &mut ring, 1, 1, 4, 4, 0, 10000.0).is_err());
        assert!(lego_swa_tail_rerope_ref(&one, &mut ring[..8], 1, 1, 4, 4, 0, 10000.0).is_err());
    }

    #[test]
    fn launch_calculators_cover_boundaries() {
        let s = kv_stage_far_2d_launch(2, 8, 3, 6, 32).unwrap();
        assert_eq!(
            s,
            KvLaunch {
                grid_x: 1,
                grid_y: 2,
                block_x: KV_STAGE_BLOCK_THREADS,
                shared_mem_bytes: 0
            }
        );
        // 17셀 → ceil(17/8)=3 블록.
        let s17 = kv_stage_far_2d_launch(1, 32, 15, 17, 16).unwrap();
        assert_eq!(s17.grid_x, 3);
        assert!(kv_stage_far_2d_launch(0, 8, 3, 6, 32).is_err());
        assert!(kv_stage_far_2d_launch(2, 8, 3, 6, 24).is_err());

        let a = kv_append_int8_launch(32, 128).unwrap();
        assert_eq!(a.grid_x, 4);
        assert_eq!(a.grid_y, 1);
        assert!(kv_append_int8_launch(0, 128).is_err());
        assert!(kv_append_int8_launch(32, 0).is_err());

        let l = lego_swa_tail_rerope_launch(LEGO_SWA_TAIL_ROWS, 8, 128, 4128, 10000.0).unwrap();
        assert_eq!(l.grid_x, (LEGO_SWA_TAIL_ROWS as u32).div_ceil(8));
        assert_eq!(l.grid_y, 8);
        assert_eq!(l.shared_mem_bytes, 8 * 128 * 4);
        assert!(lego_swa_tail_rerope_launch(1, 8, 127, 16, 10000.0).is_err());
        assert!(lego_swa_tail_rerope_launch(0, 8, 128, 16, 10000.0).is_err());
        assert!(lego_swa_tail_rerope_launch(1, 8, 128, 16, f32::NAN).is_err());
        // 공유 메모리 48 KiB 초과 방지.
        assert!(lego_swa_tail_rerope_launch(1, 1, 2048, 16, 10000.0).is_err());
    }

    #[test]
    fn cuda_kernel_source_contract_present() {
        let src = include_str!("../../../kernels/sm86/kv_stage.cu");
        assert!(src.contains("kv_stage_far_2d_kernel"));
        assert!(src.contains("kv_append_int8_kernel"));
        assert!(src.contains("lego_swa_tail_rerope_kernel"));
        assert!(src.contains("uint4"));
        assert!(src.contains("needed"));
        assert!(src.contains("stage_cells"));
        assert!(src.contains("__shfl_xor_sync"));
        assert!(src.contains("127.0f"));
        assert!(src.contains("sincosf"));
        assert!(src.contains("__float2int_rn"));
        assert!(src.contains("ring_cells"));
    }
}
