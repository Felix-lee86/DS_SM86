//! `kernels/sm86/attn_sm86.cu` 커널 2종의 Rust CPU 참조 구현.
//!
//! - [`attn_swa_decode_i8_ref`]: Muse SWA 39층용 2,048 링버퍼 INT8 KV
//!   디코드/검증(`M=1..17`, 최대 32행) 어텐션. FP32 온라인 소프트맥스,
//!   GQA, 인과+창 마스크, 링버퍼 래핑, WindowKvScratch 조상 필터를 반영한다.
//! - [`attn_global_nope_i8_ref`]: Muse Global 13층용 NoPE INT8 KV 어텐션.
//!   `near` VRAM + `far_staged` VRAM을 하나의 인과 시퀀스로 통합 스캔한다.
//!
//! INT8 KV 셀 AoS 레이아웃(`cell_bytes`는 16바이트 배수):
//!   `[k_scale: f32 * num_kv_heads][v_scale: f32 * num_kv_heads]`
//!   `[k_q: i8 * num_kv_heads * head_dim][v_q: i8 * num_kv_heads * head_dim]`
//!
//! GPU 커널과 동일한 순서(커밋 시퀀스 → 스크래치 행)와 수학 규칙을 사용해
//! 경계·링 래핑·GQA·인과 마스크를 로컬 CPU에서 검증한다.

use crate::ops_ref::KernelError;

/// Muse SWA 링버퍼/창 길이.
pub const MUSE_SWA_WINDOW: usize = 2_048;
/// 조상 비트마스크(`u32`)로 지원하는 최대 검증 행 수.
pub const ATTN_MAX_ROWS: usize = 32;
/// 한 스레드가 차원 1개를 소유하는 런치 규약의 최대 `head_dim`.
pub const ATTN_MAX_HEAD_DIM: usize = 1_024;
/// CUDA 워프 크기.
pub const ATTN_WARP_SIZE: u32 = 32;
/// 블록 축소용 공유메모리 `red[32]` 플로트 수.
pub const ATTN_SHARED_RED_FLOATS: u32 = 32;
/// 커널 정적 공유메모리(`red[32] * 4B`) 크기.
pub const ATTN_SHARED_BYTES: u32 = ATTN_SHARED_RED_FLOATS * 4;
/// CUDA 블록 최대 스레드 수.
pub const ATTN_MAX_BLOCK_THREADS: u32 = 1_024;

fn err(message: impl Into<String>) -> KernelError {
    KernelError {
        message: message.into(),
    }
}

/// INT8 KV 셀 AoS 레이아웃.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct I8KvCellLayout {
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub cell_bytes: usize,
    pub k_scale_offset: usize,
    pub v_scale_offset: usize,
    pub k_q_offset: usize,
    pub v_q_offset: usize,
}

impl I8KvCellLayout {
    /// 헤드 수와 헤드 차원으로 셀 레이아웃을 계산한다.
    /// `cell_bytes`는 16바이트 정렬(`uint4`)로 올림한다.
    pub fn new(num_kv_heads: usize, head_dim: usize) -> Result<Self, KernelError> {
        if num_kv_heads == 0 {
            return Err(err("num_kv_heads는 1 이상이어야 합니다"));
        }
        if head_dim == 0 {
            return Err(err("head_dim은 1 이상이어야 합니다"));
        }
        let n = num_kv_heads
            .checked_mul(head_dim)
            .ok_or_else(|| err("num_kv_heads * head_dim 오버플로"))?;
        let scale_bytes = num_kv_heads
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
            num_kv_heads,
            head_dim,
            cell_bytes,
            k_scale_offset: 0,
            v_scale_offset: scale_bytes,
            k_q_offset,
            v_q_offset,
        })
    }
}

/// 한 KV 헤드의 스케일과 INT8 K/V 벡터를 셀에 기록한다.
///
/// `cell` 길이는 최소 `layout.cell_bytes`, `k_q`/`v_q` 길이는 `layout.head_dim`이어야 한다.
pub fn write_i8_kv_cell(
    cell: &mut [u8],
    layout: &I8KvCellLayout,
    kv_head: usize,
    k_scale: f32,
    v_scale: f32,
    k_q: &[i8],
    v_q: &[i8],
) -> Result<(), KernelError> {
    if kv_head >= layout.num_kv_heads {
        return Err(err(format!(
            "kv_head({kv_head})가 num_kv_heads({}) 범위를 벗어났습니다",
            layout.num_kv_heads
        )));
    }
    if cell.len() < layout.cell_bytes {
        return Err(err(format!(
            "cell 길이({})가 cell_bytes({})보다 작습니다",
            cell.len(),
            layout.cell_bytes
        )));
    }
    if k_q.len() != layout.head_dim {
        return Err(err(format!(
            "k_q 길이({})가 head_dim({})과 다릅니다",
            k_q.len(),
            layout.head_dim
        )));
    }
    if v_q.len() != layout.head_dim {
        return Err(err(format!(
            "v_q 길이({})가 head_dim({})과 다릅니다",
            v_q.len(),
            layout.head_dim
        )));
    }

    let ks = layout.k_scale_offset + kv_head * 4;
    cell[ks..ks + 4].copy_from_slice(&k_scale.to_le_bytes());
    let vs = layout.v_scale_offset + kv_head * 4;
    cell[vs..vs + 4].copy_from_slice(&v_scale.to_le_bytes());

    let kb = layout.k_q_offset + kv_head * layout.head_dim;
    for (i, &q) in k_q.iter().enumerate() {
        cell[kb + i] = q as u8;
    }
    let vb = layout.v_q_offset + kv_head * layout.head_dim;
    for (i, &v) in v_q.iter().enumerate() {
        cell[vb + i] = v as u8;
    }
    Ok(())
}

fn read_f32_le(buf: &[u8], offset: usize) -> f32 {
    let bytes: [u8; 4] = buf[offset..offset + 4]
        .try_into()
        .expect("검증된 셀 안의 4바이트 스케일");
    f32::from_le_bytes(bytes)
}

fn read_i8(buf: &[u8], offset: usize) -> i8 {
    buf[offset] as i8
}

/// FP32 온라인 소프트맥스 누적기.
struct OnlineSoftmax {
    head_dim: usize,
    m: f32,
    l: f32,
    acc: Vec<f32>,
}

impl OnlineSoftmax {
    fn new(head_dim: usize) -> Self {
        Self {
            head_dim,
            m: f32::NEG_INFINITY,
            l: 0.0,
            acc: vec![0.0; head_dim],
        }
    }

    fn consume(
        &mut self,
        cell: &[u8],
        layout: &I8KvCellLayout,
        kv_head: usize,
        q: &[f32],
    ) {
        let k_scale = read_f32_le(cell, layout.k_scale_offset + kv_head * 4);
        let v_scale = read_f32_le(cell, layout.v_scale_offset + kv_head * 4);
        let k_base = layout.k_q_offset + kv_head * layout.head_dim;
        let v_base = layout.v_q_offset + kv_head * layout.head_dim;

        let mut dot = 0.0_f32;
        for d in 0..self.head_dim {
            let kq = read_i8(cell, k_base + d) as f32;
            dot = q[d].mul_add(kq, dot);
        }
        let score = dot * k_scale;
        let new_m = self.m.max(score);
        let alpha = if self.m == f32::NEG_INFINITY {
            0.0
        } else {
            (self.m - new_m).exp()
        };
        let p = (score - new_m).exp();
        self.l = self.l * alpha + p;
        for d in 0..self.head_dim {
            let v = read_i8(cell, v_base + d) as f32 * v_scale;
            self.acc[d] = self.acc[d] * alpha + p * v;
        }
        self.m = new_m;
    }

    fn finish_into(&self, out: &mut [f32]) {
        let inv_l = if self.l > 0.0 { 1.0 / self.l } else { 0.0 };
        for (dst, &src) in out.iter_mut().zip(self.acc.iter()) {
            *dst = src * inv_l;
        }
    }
}

/// SWA 디코드/검증 커널 설정.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwaDecodeConfig {
    pub rows: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub ring_cells: usize,
    pub swa_window: usize,
    pub committed_len: usize,
}

/// Global NoPE 어텐션 커널 설정.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlobalNopeConfig {
    pub rows: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub near_cells: usize,
    pub far_stage_cells: usize,
    pub committed_len: usize,
}

fn to_i32(value: usize, name: &str) -> Result<i32, KernelError> {
    i32::try_from(value).map_err(|_| err(format!("{name}가 int32 범위를 초과했습니다")))
}

fn validate_common(
    rows: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    committed_len: usize,
) -> Result<I8KvCellLayout, KernelError> {
    if rows == 0 || rows > ATTN_MAX_ROWS {
        return Err(err(format!(
            "rows({rows})는 1..={ATTN_MAX_ROWS} 범위여야 합니다"
        )));
    }
    if num_q_heads == 0 {
        return Err(err("num_q_heads는 1 이상이어야 합니다"));
    }
    if num_kv_heads == 0 {
        return Err(err("num_kv_heads는 1 이상이어야 합니다"));
    }
    if num_q_heads % num_kv_heads != 0 {
        return Err(err(format!(
            "num_q_heads({num_q_heads})가 num_kv_heads({num_kv_heads})의 배수가 아닙니다"
        )));
    }
    if head_dim == 0 || head_dim > ATTN_MAX_HEAD_DIM {
        return Err(err(format!(
            "head_dim({head_dim})은 1..={ATTN_MAX_HEAD_DIM} 범위여야 합니다"
        )));
    }
    to_i32(rows, "rows")?;
    to_i32(num_q_heads, "num_q_heads")?;
    to_i32(num_kv_heads, "num_kv_heads")?;
    to_i32(head_dim, "head_dim")?;
    to_i32(committed_len, "committed_len")?;
    let layout = I8KvCellLayout::new(num_kv_heads, head_dim)?;
    to_i32(layout.cell_bytes, "cell_bytes")?;
    Ok(layout)
}

fn validate_swa_config(cfg: &SwaDecodeConfig) -> Result<I8KvCellLayout, KernelError> {
    let layout = validate_common(
        cfg.rows,
        cfg.num_q_heads,
        cfg.num_kv_heads,
        cfg.head_dim,
        cfg.committed_len,
    )?;
    if cfg.ring_cells == 0 {
        return Err(err("ring_cells는 1 이상이어야 합니다"));
    }
    if cfg.swa_window == 0 {
        return Err(err("swa_window는 1 이상이어야 합니다"));
    }
    to_i32(cfg.ring_cells, "ring_cells")?;
    to_i32(cfg.swa_window, "swa_window")?;
    Ok(layout)
}

fn validate_global_config(cfg: &GlobalNopeConfig) -> Result<I8KvCellLayout, KernelError> {
    let layout = validate_common(
        cfg.rows,
        cfg.num_q_heads,
        cfg.num_kv_heads,
        cfg.head_dim,
        cfg.committed_len,
    )?;
    to_i32(cfg.near_cells, "near_cells")?;
    to_i32(cfg.far_stage_cells, "far_stage_cells")?;
    let _capacity = cfg
        .near_cells
        .checked_add(cfg.far_stage_cells)
        .ok_or_else(|| err("near_cells + far_stage_cells 오버플로"))?;
    Ok(layout)
}

fn checked_mul(a: usize, b: usize, what: &str) -> Result<usize, KernelError> {
    a.checked_mul(b)
        .ok_or_else(|| err(format!("{what} 오버플로")))
}

fn validate_gqa_mask_inputs(
    positions: &[i32],
    ancestor_mask: &[u32],
    rows: usize,
) -> Result<(), KernelError> {
    if positions.len() != rows {
        return Err(err(format!(
            "positions 길이({})가 rows({rows})와 다릅니다",
            positions.len()
        )));
    }
    if ancestor_mask.len() != rows {
        return Err(err(format!(
            "ancestor_mask 길이({})가 rows({rows})와 다릅니다",
            ancestor_mask.len()
        )));
    }
    for (i, &p) in positions.iter().enumerate() {
        if p < 0 {
            return Err(err(format!("positions[{i}]={p}가 음수입니다")));
        }
    }
    Ok(())
}

/// SWA 2,048 링버퍼 INT8 KV 디코드/검증 CPU 참조 구현.
///
/// - `kv_ring`: `ring_cells * cell_bytes` (슬롯 `pos % ring_cells`에 커밋된 위치 `pos` 저장).
/// - `kv_scratch`: `rows * cell_bytes` (검증 창의 신규 K/V 행).
/// - `positions[row]`: 각 질의 행의 절대 위치.
/// - `ancestor_mask[row]`: 비트 `j`가 1이면 스크래치 행 `j`를 조상(및 자기 자신)으로 허용.
///
/// 마스크 규칙: 커밋 키는 `pos - swa_window + 1 <= p <= min(committed_len-1, pos)`
/// 및 링 잔존 구간(`p >= committed_len - ring_cells`), 스크래치는
/// `ancestor_mask` 비트 + `pj <= pos` + 창 하한을 모두 만족해야 한다.
pub fn attn_swa_decode_i8_ref(
    q: &[f32],
    kv_ring: &[u8],
    kv_scratch: &[u8],
    positions: &[i32],
    ancestor_mask: &[u32],
    cfg: SwaDecodeConfig,
) -> Result<Vec<f32>, KernelError> {
    let layout = validate_swa_config(&cfg)?;
    let q_len = checked_mul(
        checked_mul(cfg.rows, cfg.num_q_heads, "rows * num_q_heads")?,
        cfg.head_dim,
        "rows * num_q_heads * head_dim",
    )?;
    if q.len() != q_len {
        return Err(err(format!(
            "q 길이({})가 rows*num_q_heads*head_dim({q_len})와 다릅니다",
            q.len()
        )));
    }
    validate_gqa_mask_inputs(positions, ancestor_mask, cfg.rows)?;
    let ring_len = checked_mul(cfg.ring_cells, layout.cell_bytes, "ring_cells * cell_bytes")?;
    if kv_ring.len() != ring_len {
        return Err(err(format!(
            "kv_ring 길이({})가 ring_cells*cell_bytes({ring_len})와 다릅니다",
            kv_ring.len()
        )));
    }
    let scratch_len = checked_mul(cfg.rows, layout.cell_bytes, "rows * cell_bytes")?;
    if kv_scratch.len() != scratch_len {
        return Err(err(format!(
            "kv_scratch 길이({})가 rows*cell_bytes({scratch_len})와 다릅니다",
            kv_scratch.len()
        )));
    }

    let group = cfg.num_q_heads / cfg.num_kv_heads;
    let ring_cells_i64 = cfg.ring_cells as i64;
    let swa_window_i64 = cfg.swa_window as i64;
    let committed_i64 = cfg.committed_len as i64;
    let mut out = vec![0.0_f32; q_len];

    for row in 0..cfg.rows {
        let pos = i64::from(positions[row]);
        let scratch_lo = (pos - swa_window_i64 + 1).max(0);
        let ring_lo = (committed_i64 - ring_cells_i64).max(0);
        let lo = (pos - swa_window_i64 + 1).max(0).max(ring_lo);
        let hi = (committed_i64 - 1).min(pos);
        let mask = ancestor_mask[row];

        for q_head in 0..cfg.num_q_heads {
            let kv_head = q_head / group;
            let q_base = (row * cfg.num_q_heads + q_head) * cfg.head_dim;
            let q_slice = &q[q_base..q_base + cfg.head_dim];
            let mut soft = OnlineSoftmax::new(cfg.head_dim);

            if lo <= hi {
                for p in lo..=hi {
                    let slot = (p as usize) % cfg.ring_cells;
                    let cell = &kv_ring
                        [slot * layout.cell_bytes..(slot + 1) * layout.cell_bytes];
                    soft.consume(cell, &layout, kv_head, q_slice);
                }
            }

            for j in 0..cfg.rows {
                if (mask >> j) & 1 == 0 {
                    continue;
                }
                let pj = i64::from(positions[j]);
                if pj < 0 || pj > pos || pj < scratch_lo {
                    continue;
                }
                let cell =
                    &kv_scratch[j * layout.cell_bytes..(j + 1) * layout.cell_bytes];
                soft.consume(cell, &layout, kv_head, q_slice);
            }

            soft.finish_into(&mut out[q_base..q_base + cfg.head_dim]);
        }
    }
    Ok(out)
}

/// Global NoPE INT8 KV 어텐션 CPU 참조 구현.
///
/// - `kv_near`: `near_cells * cell_bytes` (위치 `[0, near_cells)`).
/// - `kv_far_staged`: `far_stage_cells * cell_bytes` (위치 `near_cells`부터 연속).
/// - `kv_scratch`: `rows * cell_bytes` (검증 창 신규 행, 조상 마스크+인과 적용).
///
/// 커밋 시퀀스는 `min(committed_len, pos+1, near_cells+far_stage_cells)`까지
/// near → far_staged 순서로 통합 스캔한다. NoPE이므로 회전을 적용하지 않는다.
pub fn attn_global_nope_i8_ref(
    q: &[f32],
    kv_near: &[u8],
    kv_far_staged: &[u8],
    kv_scratch: &[u8],
    positions: &[i32],
    ancestor_mask: &[u32],
    cfg: GlobalNopeConfig,
) -> Result<Vec<f32>, KernelError> {
    let layout = validate_global_config(&cfg)?;
    let q_len = checked_mul(
        checked_mul(cfg.rows, cfg.num_q_heads, "rows * num_q_heads")?,
        cfg.head_dim,
        "rows * num_q_heads * head_dim",
    )?;
    if q.len() != q_len {
        return Err(err(format!(
            "q 길이({})가 rows*num_q_heads*head_dim({q_len})와 다릅니다",
            q.len()
        )));
    }
    validate_gqa_mask_inputs(positions, ancestor_mask, cfg.rows)?;
    let near_len = checked_mul(cfg.near_cells, layout.cell_bytes, "near_cells * cell_bytes")?;
    if kv_near.len() != near_len {
        return Err(err(format!(
            "kv_near 길이({})가 near_cells*cell_bytes({near_len})와 다릅니다",
            kv_near.len()
        )));
    }
    let far_len = checked_mul(
        cfg.far_stage_cells,
        layout.cell_bytes,
        "far_stage_cells * cell_bytes",
    )?;
    if kv_far_staged.len() != far_len {
        return Err(err(format!(
            "kv_far_staged 길이({})가 far_stage_cells*cell_bytes({far_len})와 다릅니다",
            kv_far_staged.len()
        )));
    }
    let scratch_len = checked_mul(cfg.rows, layout.cell_bytes, "rows * cell_bytes")?;
    if kv_scratch.len() != scratch_len {
        return Err(err(format!(
            "kv_scratch 길이({})가 rows*cell_bytes({scratch_len})와 다릅니다",
            kv_scratch.len()
        )));
    }

    let group = cfg.num_q_heads / cfg.num_kv_heads;
    let near_cells_i64 = cfg.near_cells as i64;
    let capacity = near_cells_i64 + cfg.far_stage_cells as i64;
    let committed_i64 = cfg.committed_len as i64;
    let mut out = vec![0.0_f32; q_len];

    for row in 0..cfg.rows {
        let pos = i64::from(positions[row]);
        let mut valid_end = committed_i64.min(pos + 1).min(capacity);
        if valid_end < 0 {
            valid_end = 0;
        }
        let mask = ancestor_mask[row];

        for q_head in 0..cfg.num_q_heads {
            let kv_head = q_head / group;
            let q_base = (row * cfg.num_q_heads + q_head) * cfg.head_dim;
            let q_slice = &q[q_base..q_base + cfg.head_dim];
            let mut soft = OnlineSoftmax::new(cfg.head_dim);

            if valid_end > 0 {
                let near_end = valid_end.min(near_cells_i64);
                for p in 0..near_end {
                    let idx = p as usize;
                    let cell = &kv_near
                        [idx * layout.cell_bytes..(idx + 1) * layout.cell_bytes];
                    soft.consume(cell, &layout, kv_head, q_slice);
                }
                if valid_end > near_cells_i64 {
                    for p in near_cells_i64..valid_end {
                        let idx = (p - near_cells_i64) as usize;
                        let cell = &kv_far_staged
                            [idx * layout.cell_bytes..(idx + 1) * layout.cell_bytes];
                        soft.consume(cell, &layout, kv_head, q_slice);
                    }
                }
            }

            for j in 0..cfg.rows {
                if (mask >> j) & 1 == 0 {
                    continue;
                }
                let pj = i64::from(positions[j]);
                if pj < 0 || pj > pos {
                    continue;
                }
                let cell =
                    &kv_scratch[j * layout.cell_bytes..(j + 1) * layout.cell_bytes];
                soft.consume(cell, &layout, kv_head, q_slice);
            }

            soft.finish_into(&mut out[q_base..q_base + cfg.head_dim]);
        }
    }
    Ok(out)
}

/// 어텐션 커널 런치 파라미터(2D 그리드 + 블록 + 공유메모리).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttnLaunch {
    pub grid_x: u32,
    pub grid_y: u32,
    pub block_x: u32,
    pub shared_mem_bytes: u32,
}

fn make_launch(
    rows: usize,
    num_q_heads: usize,
    head_dim: usize,
) -> Result<AttnLaunch, KernelError> {
    let grid_x = u32::try_from(rows).map_err(|_| err("rows가 u32 범위를 초과했습니다"))?;
    let grid_y =
        u32::try_from(num_q_heads).map_err(|_| err("num_q_heads가 u32 범위를 초과했습니다"))?;
    let hd = u32::try_from(head_dim).map_err(|_| err("head_dim이 u32 범위를 초과했습니다"))?;
    let block_x = hd
        .checked_add(ATTN_WARP_SIZE - 1)
        .ok_or_else(|| err("block_x 정렬 오버플로"))?
        / ATTN_WARP_SIZE
        * ATTN_WARP_SIZE;
    if block_x == 0 || block_x > ATTN_MAX_BLOCK_THREADS {
        return Err(err(format!(
            "block_x({block_x})가 1..={ATTN_MAX_BLOCK_THREADS} 범위를 벗어났습니다"
        )));
    }
    Ok(AttnLaunch {
        grid_x,
        grid_y,
        block_x,
        shared_mem_bytes: ATTN_SHARED_BYTES,
    })
}

/// SWA 커널 런치 파라미터 계산.
pub fn attn_swa_decode_i8_launch(cfg: &SwaDecodeConfig) -> Result<AttnLaunch, KernelError> {
    validate_swa_config(cfg)?;
    make_launch(cfg.rows, cfg.num_q_heads, cfg.head_dim)
}

/// Global NoPE 커널 런치 파라미터 계산.
pub fn attn_global_nope_i8_launch(cfg: &GlobalNopeConfig) -> Result<AttnLaunch, KernelError> {
    validate_global_config(cfg)?;
    make_launch(cfg.rows, cfg.num_q_heads, cfg.head_dim)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_cell(
        layout: &I8KvCellLayout,
        kv_head: usize,
        k_scale: f32,
        v_scale: f32,
        k_q: &[i8],
        v_q: &[i8],
    ) -> Vec<u8> {
        let mut cell = vec![0u8; layout.cell_bytes];
        write_i8_kv_cell(&mut cell, layout, kv_head, k_scale, v_scale, k_q, v_q).unwrap();
        cell
    }

    fn read_cell_f32(cell: &[u8], offset: usize) -> f32 {
        read_f32_le(cell, offset)
    }

    /// 테스트용 단순 전-키 softmax(참조 구현 검증용).
    fn naive_attention(
        q: &[f32],
        cells: &[&[u8]],
        layout: &I8KvCellLayout,
        kv_head: usize,
    ) -> Vec<f32> {
        let mut scores = Vec::with_capacity(cells.len());
        let mut values = Vec::with_capacity(cells.len());
        for cell in cells {
            let ks = read_cell_f32(cell, layout.k_scale_offset + kv_head * 4);
            let vs = read_cell_f32(cell, layout.v_scale_offset + kv_head * 4);
            let kb = layout.k_q_offset + kv_head * layout.head_dim;
            let vb = layout.v_q_offset + kv_head * layout.head_dim;
            let mut dot = 0.0_f32;
            for d in 0..layout.head_dim {
                dot += q[d] * (read_i8(cell, kb + d) as f32);
            }
            scores.push(dot * ks);
            let mut v = Vec::with_capacity(layout.head_dim);
            for d in 0..layout.head_dim {
                v.push(read_i8(cell, vb + d) as f32 * vs);
            }
            values.push(v);
        }
        if scores.is_empty() {
            return vec![0.0; layout.head_dim];
        }
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
        let denom: f32 = exps.iter().sum();
        let mut out = vec![0.0_f32; layout.head_dim];
        for (e, v) in exps.iter().zip(values.iter()) {
            for d in 0..layout.head_dim {
                out[d] += (e / denom) * v[d];
            }
        }
        out
    }

    fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= tol,
                "index {i}: actual={a} expected={e} (tol={tol})"
            );
        }
    }

    #[test]
    fn cell_layout_matches_muse_shape_and_aligns_16() {
        let layout = I8KvCellLayout::new(2, 128).unwrap();
        assert_eq!(layout.k_scale_offset, 0);
        assert_eq!(layout.v_scale_offset, 8);
        assert_eq!(layout.k_q_offset, 16);
        assert_eq!(layout.v_q_offset, 272);
        assert_eq!(layout.cell_bytes, 528);
        assert_eq!(layout.cell_bytes % 16, 0);

        assert!(I8KvCellLayout::new(0, 128).is_err());
        assert!(I8KvCellLayout::new(2, 0).is_err());
        assert!(I8KvCellLayout::new(usize::MAX, 2).is_err());
    }

    #[test]
    fn write_cell_places_scales_and_quantized_vectors() {
        let layout = I8KvCellLayout::new(2, 4).unwrap();
        assert_eq!(layout.cell_bytes, 32);
        let cell = make_cell(&layout, 1, 0.5, -0.25, &[1, -2, 3, -4], &[5, -6, 7, -8]);

        assert_eq!(read_f32_le(&cell, layout.k_scale_offset + 4), 0.5);
        assert_eq!(read_f32_le(&cell, layout.v_scale_offset + 4), -0.25);
        let kb = layout.k_q_offset + 4;
        assert_eq!(read_i8(&cell, kb), 1);
        assert_eq!(read_i8(&cell, kb + 1), -2);
        assert_eq!(read_i8(&cell, kb + 2), 3);
        assert_eq!(read_i8(&cell, kb + 3), -4);
        let vb = layout.v_q_offset + 4;
        assert_eq!(read_i8(&cell, vb), 5);
        assert_eq!(read_i8(&cell, vb + 3), -8);

        let mut short = vec![0u8; 31];
        assert!(write_i8_kv_cell(&mut short, &layout, 0, 1.0, 1.0, &[0; 4], &[0; 4]).is_err());
        let mut cell = vec![0u8; layout.cell_bytes];
        assert!(write_i8_kv_cell(&mut cell, &layout, 2, 1.0, 1.0, &[0; 4], &[0; 4]).is_err());
        assert!(write_i8_kv_cell(&mut cell, &layout, 0, 1.0, 1.0, &[0; 3], &[0; 4]).is_err());
        assert!(write_i8_kv_cell(&mut cell, &layout, 0, 1.0, 1.0, &[0; 4], &[0; 3]).is_err());
    }

    #[test]
    fn swa_reference_matches_naive_softmax_single_row() {
        let cfg = SwaDecodeConfig {
            rows: 1,
            num_q_heads: 2,
            num_kv_heads: 1,
            head_dim: 4,
            ring_cells: 4,
            swa_window: 4,
            committed_len: 3,
        };
        let layout = I8KvCellLayout::new(1, 4).unwrap();
        let mut ring = vec![0u8; cfg.ring_cells * layout.cell_bytes];
        let mut scratch = vec![0u8; cfg.rows * layout.cell_bytes];

        for p in 0..3usize {
            let cell = make_cell(
                &layout,
                0,
                0.25,
                0.125,
                &[p as i8 + 1, -1, 2, 0],
                &[3, -2, 1, p as i8],
            );
            ring[p * layout.cell_bytes..(p + 1) * layout.cell_bytes].copy_from_slice(&cell);
        }
        let cur = make_cell(&layout, 0, 0.5, 0.25, &[1, 1, -1, 2], &[4, 0, -1, 2]);
        scratch.copy_from_slice(&cur);

        let q = vec![0.1_f32, -0.2, 0.3, 0.4, -0.3, 0.2, 0.1, -0.1];
        let out = attn_swa_decode_i8_ref(
            &q,
            &ring,
            &scratch,
            &[3],
            &[1u32],
            cfg,
        )
        .unwrap();

        for q_head in 0..2usize {
            let q_slice = &q[q_head * 4..(q_head + 1) * 4];
            let cells: Vec<&[u8]> = (0..3)
                .map(|p| &ring[p * layout.cell_bytes..(p + 1) * layout.cell_bytes])
                .chain(std::iter::once(&scratch[0..layout.cell_bytes]))
                .collect();
            let expected = naive_attention(q_slice, &cells, &layout, 0);
            assert_close(&out[q_head * 4..(q_head + 1) * 4], &expected, 1e-5);
        }
    }

    #[test]
    fn swa_ring_wraps_and_respects_window_and_residency() {
        // 링 4칸, 창 3, 커밋 10토큰 → 질의 pos=10은 p=8,9만 커밋에서 보고
        // slot 0,1을 읽어야 한다. p=6(slot 2)의 큰 값은 무시되어야 한다.
        let cfg = SwaDecodeConfig {
            rows: 1,
            num_q_heads: 1,
            num_kv_heads: 1,
            head_dim: 2,
            ring_cells: 4,
            swa_window: 3,
            committed_len: 10,
        };
        let layout = I8KvCellLayout::new(1, 2).unwrap();
        let mut ring = vec![0u8; cfg.ring_cells * layout.cell_bytes];
        // p=8 -> slot 0, p=9 -> slot 1
        let cell8 = make_cell(&layout, 0, 1.0, 1.0, &[1, 0], &[2, -1]);
        let cell9 = make_cell(&layout, 0, 1.0, 1.0, &[0, 1], &[1, 3]);
        let cell6 = make_cell(&layout, 0, 100.0, 100.0, &[100, 100], &[120, -120]);
        ring[0..layout.cell_bytes].copy_from_slice(&cell8);
        ring[layout.cell_bytes..2 * layout.cell_bytes].copy_from_slice(&cell9);
        ring[2 * layout.cell_bytes..3 * layout.cell_bytes].copy_from_slice(&cell6);
        // slot 3(p=7)도 창 밖이므로 큰 값.
        let cell7 = make_cell(&layout, 0, 100.0, 100.0, &[90, -90], &[-120, 120]);
        ring[3 * layout.cell_bytes..4 * layout.cell_bytes].copy_from_slice(&cell7);

        let scratch_cell = make_cell(&layout, 0, 1.0, 1.0, &[1, 1], &[0, 4]);
        let q = [0.5_f32, -0.25];
        let out = attn_swa_decode_i8_ref(
            &q,
            &ring,
            &scratch_cell,
            &[10],
            &[1u32],
            cfg,
        )
        .unwrap();
        let expected = naive_attention(
            &q,
            &[&cell8, &cell9, &scratch_cell],
            &layout,
            0,
        );
        assert_close(&out, &expected, 1e-5);
    }

    #[test]
    fn swa_tree_verify_17_rows_applies_ancestor_and_causal_masks() {
        let cfg = SwaDecodeConfig {
            rows: 17,
            num_q_heads: 1,
            num_kv_heads: 1,
            head_dim: 2,
            ring_cells: MUSE_SWA_WINDOW,
            swa_window: MUSE_SWA_WINDOW,
            committed_len: 0,
        };
        let layout = I8KvCellLayout::new(1, 2).unwrap();
        let ring = vec![0u8; cfg.ring_cells * layout.cell_bytes];
        let mut scratch = vec![0u8; cfg.rows * layout.cell_bytes];
        let mut positions = vec![0i32; 17];
        let mut masks = vec![0u32; 17];

        // row0=루트(pos 0), row1..15=pos 1, row16=pos 2(미래 후보).
        positions[0] = 0;
        for j in 1..16 {
            positions[j] = 1;
        }
        positions[16] = 2;

        for j in 0..17usize {
            let cell = make_cell(
                &layout,
                0,
                0.5,
                0.5,
                &[(j as i8 % 7) - 3, 2 - (j as i8 % 5)],
                &[j as i8 - 8, 10 - j as i8],
            );
            scratch[j * layout.cell_bytes..(j + 1) * layout.cell_bytes].copy_from_slice(&cell);
        }
        // row1: 루트(0)+자기(1)+미래 후보(16, causal로 제외되어야 함)
        masks[1] = (1u32 << 0) | (1u32 << 1) | (1u32 << 16);
        // row16: 자기만
        masks[16] = 1u32 << 16;

        let q: Vec<f32> = (0..17usize)
            .flat_map(|r| [0.25 + r as f32 * 0.01, -0.5 + r as f32 * 0.02])
            .collect();
        let out = attn_swa_decode_i8_ref(
            &q,
            &ring,
            &scratch,
            &positions,
            &masks,
            cfg,
        )
        .unwrap();

        let cell0 = &scratch[0..layout.cell_bytes];
        let cell1 = &scratch[layout.cell_bytes..2 * layout.cell_bytes];
        let cell16 = &scratch[16 * layout.cell_bytes..17 * layout.cell_bytes];
        // row1은 [cell0, cell1]만, row16은 [cell16]만 반영.
        let q_row1 = &q[cfg.head_dim..2 * cfg.head_dim];
        let q_row16 = &q[16 * cfg.head_dim..17 * cfg.head_dim];
        let expected1 = naive_attention(q_row1, &[cell0, cell1], &layout, 0);
        let expected16 = naive_attention(q_row16, &[cell16], &layout, 0);
        let row1_out = &out[cfg.head_dim..2 * cfg.head_dim];
        let row16_out = &out[16 * cfg.head_dim..17 * cfg.head_dim];
        assert_close(row1_out, &expected1, 1e-5);
        assert_close(row16_out, &expected16, 1e-5);
    }

    #[test]
    fn swa_gqa_maps_query_heads_to_kv_heads() {
        let cfg = SwaDecodeConfig {
            rows: 1,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 2,
            ring_cells: 4,
            swa_window: 4,
            committed_len: 0,
        };
        let layout = I8KvCellLayout::new(2, 2).unwrap();
        let ring = vec![0u8; cfg.ring_cells * layout.cell_bytes];
        let mut scratch = vec![0u8; layout.cell_bytes];
        write_i8_kv_cell(&mut scratch, &layout, 0, 1.0, 0.5, &[1, 2], &[10, -10]).unwrap();
        write_i8_kv_cell(&mut scratch, &layout, 1, 1.0, 0.1, &[3, 4], &[20, 20]).unwrap();

        let q = vec![0.1_f32; 4 * 2];
        let out = attn_swa_decode_i8_ref(
            &q,
            &ring,
            &scratch,
            &[0],
            &[1u32],
            cfg,
        )
        .unwrap();

        // 단일 키이므로 소프트맥스 가중치 1 → 각 KV 헤드의 V가 그대로 나온다.
        assert_close(&out[0..2], &[5.0, -5.0], 1e-6);
        assert_close(&out[2..4], &[5.0, -5.0], 1e-6);
        assert_close(&out[4..6], &[2.0, 2.0], 1e-6);
        assert_close(&out[6..8], &[2.0, 2.0], 1e-6);
    }

    #[test]
    fn global_nope_scans_near_and_far_staged_with_causal_scratch() {
        let cfg = GlobalNopeConfig {
            rows: 1,
            num_q_heads: 1,
            num_kv_heads: 1,
            head_dim: 2,
            near_cells: 3,
            far_stage_cells: 4,
            committed_len: 6,
        };
        let layout = I8KvCellLayout::new(1, 2).unwrap();
        let mut near = vec![0u8; cfg.near_cells * layout.cell_bytes];
        let mut far = vec![0u8; cfg.far_stage_cells * layout.cell_bytes];
        for p in 0..3usize {
            let cell = make_cell(
                &layout,
                0,
                0.3,
                0.2,
                &[1, p as i8 + 1],
                &[p as i8 + 1, -2],
            );
            near[p * layout.cell_bytes..(p + 1) * layout.cell_bytes].copy_from_slice(&cell);
        }
        for f in 0..3usize {
            let cell = make_cell(
                &layout,
                0,
                0.4,
                0.1,
                &[-1, f as i8 + 2],
                &[4, f as i8],
            );
            far[f * layout.cell_bytes..(f + 1) * layout.cell_bytes].copy_from_slice(&cell);
        }
        let scratch_cell = make_cell(&layout, 0, 0.5, 0.5, &[2, 1], &[1, 5]);
        let q = [0.2_f32, -0.3];

        // pos=6: 커밋 0..5(near 0..2 + far 0..2) + 스크래치 pos6.
        let out = attn_global_nope_i8_ref(
            &q,
            &near,
            &far,
            &scratch_cell,
            &[6],
            &[1u32],
            cfg,
        )
        .unwrap();
        let mut cells: Vec<&[u8]> = Vec::new();
        for p in 0..3 {
            cells.push(&near[p * layout.cell_bytes..(p + 1) * layout.cell_bytes]);
        }
        for f in 0..3 {
            cells.push(&far[f * layout.cell_bytes..(f + 1) * layout.cell_bytes]);
        }
        cells.push(&scratch_cell);
        let expected = naive_attention(&q, &cells, &layout, 0);
        assert_close(&out, &expected, 1e-5);

        // pos=4: 커밋 0..4(near 0..2 + far 0..1)만 인과 적용,
        // p=5(far 2)는 제외되고 현재 토큰 스크래치(pos4)는 포함된다.
        let out_causal = attn_global_nope_i8_ref(
            &q,
            &near,
            &far,
            &scratch_cell,
            &[4],
            &[1u32],
            cfg,
        )
        .unwrap();
        let expected_causal = naive_attention(
            &q,
            &[cells[0], cells[1], cells[2], cells[3], cells[4], scratch_cell.as_slice()],
            &layout,
            0,
        );
        assert_close(&out_causal, &expected_causal, 1e-5);
    }

    #[test]
    fn global_nope_tree_mask_filters_siblings_and_far_indexes_once() {
        let cfg = GlobalNopeConfig {
            rows: 2,
            num_q_heads: 1,
            num_kv_heads: 1,
            head_dim: 2,
            near_cells: 2,
            far_stage_cells: 3,
            committed_len: 5,
        };
        let layout = I8KvCellLayout::new(1, 2).unwrap();
        let mut near = vec![0u8; cfg.near_cells * layout.cell_bytes];
        let mut far = vec![0u8; cfg.far_stage_cells * layout.cell_bytes];
        let mut scratch = vec![0u8; cfg.rows * layout.cell_bytes];

        near[0..layout.cell_bytes].copy_from_slice(&make_cell(
            &layout, 0, 0.5, 0.5, &[1, 0], &[1, 1],
        ));
        near[layout.cell_bytes..2 * layout.cell_bytes].copy_from_slice(&make_cell(
            &layout, 0, 0.5, 0.5, &[0, 1], &[2, -1],
        ));
        for f in 0..3usize {
            far[f * layout.cell_bytes..(f + 1) * layout.cell_bytes].copy_from_slice(&make_cell(
                &layout,
                0,
                0.5,
                0.25,
                &[f as i8 - 1, 1],
                &[3, f as i8 - 1],
            ));
        }
        scratch[0..layout.cell_bytes].copy_from_slice(&make_cell(
            &layout, 0, 1.0, 1.0, &[2, 2], &[10, 0],
        ));
        scratch[layout.cell_bytes..2 * layout.cell_bytes].copy_from_slice(&make_cell(
            &layout, 0, 1.0, 1.0, &[3, 1], &[0, 10],
        ));

        // row0(pos3): 커밋 0..3 + 자기(스크래치0). row1(pos4): 커밋 0..4 + 스크래치0,1(비트).
        let q = vec![0.1_f32, 0.2, -0.1, 0.3];
        let out = attn_global_nope_i8_ref(
            &q,
            &near,
            &far,
            &scratch,
            &[3, 4],
            &[1u32, 0b11u32],
            cfg,
        )
        .unwrap();

        let mut cells_for_row0: Vec<&[u8]> = vec![
            &near[0..layout.cell_bytes],
            &near[layout.cell_bytes..2 * layout.cell_bytes],
            &far[0..layout.cell_bytes],
            &far[layout.cell_bytes..2 * layout.cell_bytes],
            &scratch[0..layout.cell_bytes],
        ];
        let expected0 = naive_attention(&q[0..2], &cells_for_row0, &layout, 0);
        assert_close(&out[0..2], &expected0, 1e-5);

        // row1 질의 벡터는 두 번째 헤드가 아니라 row1의 q(두 번째 2원소).
        let q_row1 = &q[2..4];
        cells_for_row0.push(&far[2 * layout.cell_bytes..3 * layout.cell_bytes]);
        cells_for_row0.push(&scratch[layout.cell_bytes..2 * layout.cell_bytes]);
        // far[2]는 위치 4이므로 포함, near/far 중복 없음.
        let expected1 = naive_attention(q_row1, &cells_for_row0, &layout, 0);
        assert_close(&out[2..4], &expected1, 1e-5);
    }

    #[test]
    fn reference_and_launch_reject_invalid_configs_and_lengths() {
        let swa = SwaDecodeConfig {
            rows: 1,
            num_q_heads: 2,
            num_kv_heads: 1,
            head_dim: 4,
            ring_cells: 8,
            swa_window: 8,
            committed_len: 0,
        };
        let layout = I8KvCellLayout::new(1, 4).unwrap();
        let q = vec![0.0; 2 * 4];
        let ring = vec![0u8; 8 * layout.cell_bytes];
        let scratch = vec![0u8; layout.cell_bytes];

        let mut bad = swa;
        bad.rows = 0;
        assert!(attn_swa_decode_i8_launch(&bad).is_err());
        let mut bad = swa;
        bad.rows = ATTN_MAX_ROWS + 1;
        assert!(attn_swa_decode_i8_launch(&bad).is_err());
        let mut bad = swa;
        bad.num_q_heads = 3;
        bad.num_kv_heads = 2;
        assert!(attn_swa_decode_i8_launch(&bad).is_err());
        let mut bad = swa;
        bad.head_dim = 0;
        assert!(attn_swa_decode_i8_launch(&bad).is_err());
        let mut bad = swa;
        bad.head_dim = ATTN_MAX_HEAD_DIM + 1;
        assert!(attn_swa_decode_i8_launch(&bad).is_err());
        let mut bad = swa;
        bad.ring_cells = 0;
        assert!(attn_swa_decode_i8_launch(&bad).is_err());
        let mut bad = swa;
        bad.swa_window = 0;
        assert!(attn_swa_decode_i8_launch(&bad).is_err());

        assert!(attn_swa_decode_i8_ref(&q, &ring, &scratch, &[0], &[1], swa).is_ok());
        // 길이/음수 위치 검증
        assert!(attn_swa_decode_i8_ref(&q[..7], &ring, &scratch, &[0], &[1], swa).is_err());
        assert!(attn_swa_decode_i8_ref(&q, &ring[..1], &scratch, &[0], &[1], swa).is_err());
        assert!(attn_swa_decode_i8_ref(&q, &ring, &scratch[..1], &[0], &[1], swa).is_err());
        assert!(attn_swa_decode_i8_ref(&q, &ring, &scratch, &[-1], &[1], swa).is_err());
        assert!(attn_swa_decode_i8_ref(&q, &ring, &scratch, &[0, 1], &[1], swa).is_err());
        assert!(attn_swa_decode_i8_ref(&q, &ring, &scratch, &[0], &[1, 0], swa).is_err());

        let global = GlobalNopeConfig {
            rows: 1,
            num_q_heads: 2,
            num_kv_heads: 1,
            head_dim: 4,
            near_cells: 2,
            far_stage_cells: 3,
            committed_len: 4,
        };
        assert_eq!(
            attn_global_nope_i8_launch(&global).unwrap(),
            AttnLaunch {
                grid_x: 1,
                grid_y: 2,
                block_x: 32,
                shared_mem_bytes: ATTN_SHARED_BYTES,
            }
        );
        let near = vec![0u8; 2 * layout.cell_bytes];
        let far = vec![0u8; 3 * layout.cell_bytes];
        let scratch_g = vec![0u8; layout.cell_bytes];
        let qg = vec![0.0; 2 * 4];
        assert!(attn_global_nope_i8_ref(&qg, &near, &far, &scratch_g, &[0], &[1], global).is_ok());
        assert!(
            attn_global_nope_i8_ref(&qg, &near[..1], &far, &scratch_g, &[0], &[1], global).is_err()
        );
        assert!(
            attn_global_nope_i8_ref(&qg, &near, &far[..1], &scratch_g, &[0], &[1], global).is_err()
        );
        let mut bad_g = global;
        bad_g.near_cells = usize::MAX;
        assert!(attn_global_nope_i8_launch(&bad_g).is_err());
    }

    #[test]
    fn launch_block_x_rounds_up_to_warp_multiple() {
        let cfg = SwaDecodeConfig {
            rows: 17,
            num_q_heads: 52,
            num_kv_heads: 2,
            head_dim: 128,
            ring_cells: MUSE_SWA_WINDOW,
            swa_window: MUSE_SWA_WINDOW,
            committed_len: 0,
        };
        let launch = attn_swa_decode_i8_launch(&cfg).unwrap();
        assert_eq!(launch.grid_x, 17);
        assert_eq!(launch.grid_y, 52);
        assert_eq!(launch.block_x, 128);
        assert_eq!(launch.shared_mem_bytes, 128);

        let mut odd = cfg;
        odd.head_dim = 100;
        odd.num_q_heads = 2;
        odd.num_kv_heads = 1;
        let launch = attn_swa_decode_i8_launch(&odd).unwrap();
        assert_eq!(launch.block_x, 128);
    }

    #[test]
    fn cuda_kernel_source_contract_present() {
        let src = include_str!("../../../kernels/sm86/attn_sm86.cu");
        assert!(src.contains("extern \"C\" __global__ void attn_swa_decode_i8_kernel"));
        assert!(src.contains("extern \"C\" __global__ void attn_global_nope_i8_kernel"));
        assert!(src.contains("__shared__ float red[ATTN_MAX_WARPS]"));
        assert!(src.contains("__shfl_xor_sync"));
        assert!(src.contains("expf(score - new_m)"));
        assert!(src.contains("kv_ring"));
        assert!(src.contains("kv_far_staged"));
        assert!(src.contains("kv_scratch"));
        assert!(src.contains("committed_len"));
    }
}
