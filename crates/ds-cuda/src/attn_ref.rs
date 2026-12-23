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

use crate::ops_ref::{f16_to_f32, f32_to_bf16_rne, KernelError};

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

/// Split-KV(FlashDecoding) 검증/디코드 지원 최대 행 수.
pub const ATTN_SPLITKV_MAX_ROWS: usize = 32;
/// Split-KV 분할 수(고정 그리드, CUDA Graph 호환).
pub const ATTN_SPLITKV_SPLITS: usize = 16;
/// Split-KV 병렬 분할을 시작하는 최소 KV 길이.
pub const ATTN_SPLITKV_MIN_KV_LEN: usize = 512;
/// Split-KV가 지원하는 최대 Q 헤드 수(Muse 32헤드).
pub const ATTN_SPLITKV_MAX_Q_HEADS: usize = 32;
/// Split-KV가 지원하는 최대 GQA 그룹 크기(블록 스레드 상한 1024).
pub const ATTN_SPLITKV_MAX_GROUP: usize = 32;
/// Split-KV 헤드 차원(고정 128).
pub const ATTN_SPLITKV_HEAD_DIM: usize = 128;
/// 부분 출력 `o_i` 플로트 수(최대 형상 기준 고정 레이아웃).
pub const ATTN_SPLITKV_O_FLOATS: usize = ATTN_SPLITKV_MAX_ROWS
    * ATTN_SPLITKV_MAX_Q_HEADS
    * ATTN_SPLITKV_SPLITS
    * ATTN_SPLITKV_HEAD_DIM;
/// 부분 통계 `m_i` 또는 `l_i` 플로트 수.
pub const ATTN_SPLITKV_STATS_FLOATS: usize =
    ATTN_SPLITKV_MAX_ROWS * ATTN_SPLITKV_MAX_Q_HEADS * ATTN_SPLITKV_SPLITS;
/// Split-KV 선할당 스크래치 바이트(부분 O + m + l, 256B 정렬).
pub const ATTN_SPLITKV_SCRATCH_BYTES: u64 =
    ((ATTN_SPLITKV_O_FLOATS + 2 * ATTN_SPLITKV_STATS_FLOATS) * 4) as u64;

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

/// Split-KV 분할 1개가 담당하는 논리 키 인덱스 범위 `[start, end)`.
///
/// `kv_len < ATTN_SPLITKV_MIN_KV_LEN`이면 split 0이 전체를 처리하고 나머지는
/// 빈 범위를 받는다. CUDA 커널과 동일한 규칙을 CPU 검증에도 사용한다.
pub fn attn_splitkv_split_range(kv_len: usize, split: usize) -> (usize, usize) {
    if split >= ATTN_SPLITKV_SPLITS {
        return (0, 0);
    }
    if kv_len < ATTN_SPLITKV_MIN_KV_LEN {
        return if split == 0 { (0, kv_len) } else { (0, 0) };
    }
    let per = kv_len.div_ceil(ATTN_SPLITKV_SPLITS);
    let start = (split * per).min(kv_len);
    let end = (start + per).min(kv_len);
    (start, end)
}

/// Split-KV 부분 결과를 온라인 소프트맥스 병합 규칙으로 합산한다.
fn reduce_splitkv_partials(partials: &[(f32, f32, Vec<f32>)], head_dim: usize) -> Vec<f32> {
    let mut peak = f32::NEG_INFINITY;
    for (m, l, _) in partials {
        if *l > 0.0 {
            peak = peak.max(*m);
        }
    }
    if peak == f32::NEG_INFINITY {
        return vec![0.0; head_dim];
    }
    let mut denom = 0.0_f32;
    let mut acc = vec![0.0_f32; head_dim];
    for (m, l, o) in partials {
        if *l <= 0.0 {
            continue;
        }
        let w = (*m - peak).exp();
        denom += *l * w;
        for d in 0..head_dim {
            acc[d] += o[d] * w;
        }
    }
    let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
    for v in &mut acc {
        *v *= inv;
    }
    acc
}

/// Split-KV SWA CPU 참조 구현(분할 스캔 + 리덕션).
///
/// 기존 [`attn_swa_decode_i8_ref`]와 동일한 셀/마스크 규칙을 사용하되,
/// 키 범위를 `ATTN_SPLITKV_SPLITS`개로 나눠 부분 `(m, l, o)`를 만든 뒤
/// 하나의 리덕션으로 합산한다. `kv_len < ATTN_SPLITKV_MIN_KV_LEN`이면
/// split 0이 전체를 처리한다.
pub fn attn_swa_decode_i8_splitkv_ref(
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
        let ring_lo = (committed_i64 - ring_cells_i64).max(0);
        let lo = (pos - swa_window_i64 + 1).max(0).max(ring_lo);
        let hi = (committed_i64 - 1).min(pos);
        let ring_count = if hi >= lo { (hi - lo + 1) as usize } else { 0 };
        let scratch_lo = pos - swa_window_i64 + 1;
        let mask = ancestor_mask[row];
        let mut scratch_rows = Vec::new();
        for j in 0..cfg.rows {
            if (mask >> j) & 1 == 0 {
                continue;
            }
            let pj = i64::from(positions[j]);
            if pj < 0 || pj > pos || pj < scratch_lo {
                continue;
            }
            scratch_rows.push(j);
        }
        let kv_len = ring_count + scratch_rows.len();
        for q_head in 0..cfg.num_q_heads {
            let kv_head = q_head / group;
            let q_base = (row * cfg.num_q_heads + q_head) * cfg.head_dim;
            let q_slice = &q[q_base..q_base + cfg.head_dim];
            let mut partials = Vec::with_capacity(ATTN_SPLITKV_SPLITS);
            for split in 0..ATTN_SPLITKV_SPLITS {
                let (rs, re) = attn_splitkv_split_range(kv_len, split);
                let mut soft = OnlineSoftmax::new(cfg.head_dim);
                for k in rs..re {
                    let cell = if k < ring_count {
                        let p = lo + k as i64;
                        let slot = (p as usize) % cfg.ring_cells;
                        &kv_ring[slot * layout.cell_bytes..(slot + 1) * layout.cell_bytes]
                    } else {
                        let idx = scratch_rows[k - ring_count];
                        &kv_scratch
                            [idx * layout.cell_bytes..(idx + 1) * layout.cell_bytes]
                    };
                    soft.consume(cell, &layout, kv_head, q_slice);
                }
                partials.push((soft.m, soft.l, soft.acc));
            }
            let reduced = reduce_splitkv_partials(&partials, cfg.head_dim);
            out[q_base..q_base + cfg.head_dim].copy_from_slice(&reduced);
        }
    }
    Ok(out)
}

/// Split-KV Global NoPE CPU 참조 구현(분할 스캔 + 리덕션).
pub fn attn_global_nope_i8_splitkv_ref(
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
        let committed_count = valid_end as usize;
        let mask = ancestor_mask[row];
        let mut scratch_rows = Vec::new();
        for j in 0..cfg.rows {
            if (mask >> j) & 1 == 0 {
                continue;
            }
            let pj = i64::from(positions[j]);
            if pj < 0 || pj > pos {
                continue;
            }
            scratch_rows.push(j);
        }
        let kv_len = committed_count + scratch_rows.len();
        for q_head in 0..cfg.num_q_heads {
            let kv_head = q_head / group;
            let q_base = (row * cfg.num_q_heads + q_head) * cfg.head_dim;
            let q_slice = &q[q_base..q_base + cfg.head_dim];
            let mut partials = Vec::with_capacity(ATTN_SPLITKV_SPLITS);
            for split in 0..ATTN_SPLITKV_SPLITS {
                let (rs, re) = attn_splitkv_split_range(kv_len, split);
                let mut soft = OnlineSoftmax::new(cfg.head_dim);
                for k in rs..re {
                    let cell = if k < committed_count {
                        let j = k as i64;
                        if j < near_cells_i64 {
                            let idx = j as usize;
                            &kv_near
                                [idx * layout.cell_bytes..(idx + 1) * layout.cell_bytes]
                        } else {
                            let idx = (j - near_cells_i64) as usize;
                            &kv_far_staged
                                [idx * layout.cell_bytes..(idx + 1) * layout.cell_bytes]
                        }
                    } else {
                        let idx = scratch_rows[k - committed_count];
                        &kv_scratch
                            [idx * layout.cell_bytes..(idx + 1) * layout.cell_bytes]
                    };
                    soft.consume(cell, &layout, kv_head, q_slice);
                }
                partials.push((soft.m, soft.l, soft.acc));
            }
            let reduced = reduce_splitkv_partials(&partials, cfg.head_dim);
            out[q_base..q_base + cfg.head_dim].copy_from_slice(&reduced);
        }
    }
    Ok(out)
}

/// Split-KV 커널 2종(분할 + 리덕션)의 런치 파라미터.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitKvLaunch {
    pub split_grid: [u32; 3],
    pub reduce_grid: [u32; 3],
    pub block: [u32; 3],
}

/// Split-KV 형상 적격성 및 런치 파라미터 계산.
///
/// `rows=1..=32`, `head_dim=128`, GQA 그룹 크기 `1..=32`(블록 ≤1024스레드)만
/// 지원한다. 그리드는 `(splits, num_kv_heads, rows)`이며 각 워프가 GQA 그룹의
/// Q 헤드 1개를 담당해 같은 KV 셀을 블록 내에서 공유한다.
pub fn attn_splitkv_launch(
    rows: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Result<SplitKvLaunch, KernelError> {
    if rows == 0 || rows > ATTN_SPLITKV_MAX_ROWS {
        return Err(err(format!(
            "Split-KV rows({rows})는 1..={ATTN_SPLITKV_MAX_ROWS} 범위여야 합니다"
        )));
    }
    if head_dim != ATTN_SPLITKV_HEAD_DIM {
        return Err(err(format!(
            "Split-KV head_dim({head_dim})은 {ATTN_SPLITKV_HEAD_DIM}이어야 합니다"
        )));
    }
    if num_q_heads == 0 || num_q_heads > ATTN_SPLITKV_MAX_Q_HEADS {
        return Err(err(format!(
            "Split-KV num_q_heads({num_q_heads})는 1..={ATTN_SPLITKV_MAX_Q_HEADS} 범위여야 합니다"
        )));
    }
    if num_kv_heads == 0 || num_q_heads % num_kv_heads != 0 {
        return Err(err("Split-KV num_q_heads가 num_kv_heads의 배수가 아닙니다"));
    }
    let group = num_q_heads / num_kv_heads;
    if group == 0 || group > ATTN_SPLITKV_MAX_GROUP {
        return Err(err(format!(
            "Split-KV GQA 그룹({group})이 1..={ATTN_SPLITKV_MAX_GROUP} 범위를 벗어났습니다"
        )));
    }
    let block_x = (group * 32) as u32;
    if block_x == 0 || block_x > ATTN_MAX_BLOCK_THREADS {
        return Err(err("Split-KV 블록 스레드 수 범위 오류"));
    }
    Ok(SplitKvLaunch {
        split_grid: [
            ATTN_SPLITKV_SPLITS as u32,
            num_kv_heads as u32,
            rows as u32,
        ],
        reduce_grid: [num_q_heads as u32, rows as u32, 1],
        block: [block_x, 1, 1],
    })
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

// ===== Phase 6-2: FlashAttention-2 BF16 프리필 커널 참조/런치 =====

/// FlashAttention-2 프리필 커널의 헤드 차원.
pub const FLASH_ATTN2_HEAD_DIM: usize = 128;
/// 워프당 쿼리 타일 행 수.
pub const FLASH_ATTN2_BR: usize = 16;
/// 키 타일 열 수(온라인 소프트맥스 단위).
pub const FLASH_ATTN2_BC: usize = 32;
/// 블록 내 워프 수(GQA 그룹 내 Q 헤드 4개 공유).
pub const FLASH_ATTN2_WARPS: usize = 4;
/// 커널 블록 스레드 수.
pub const FLASH_ATTN2_BLOCK_THREADS: u32 = 128;
/// 커널이 `__shared__`로 **정적으로** 선언한 공유메모리 크기(패딩 포함 Q/K/V/P 타일).
///
/// 이 크기는 cubin의 정적 smem에 이미 반영되므로 `cuLaunchKernel`의 동적
/// `sharedMemBytes` 인자로 다시 전달하면(`!= 0`) static+dynamic 합산이
/// 48KB 기본 한도를 넘어 `CUDA_ERROR_INVALID_VALUE(1)`로 실패한다.
pub const FLASH_ATTN2_SHARED_BYTES: u32 = 39_168;
/// FlashAttention-2 커널 런치 시 전달할 동적 공유메모리 크기(정적 선언만 사용).
pub const FLASH_ATTN2_DYNAMIC_SHARED_BYTES: u32 = 0;

/// FlashAttention-2 프리필 커널 설정.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlashAttn2PrefillConfig {
    pub rows: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub start_pos: usize,
    pub committed: usize,
    pub ring_cells: usize,
    pub near_cells: usize,
    pub is_swa: bool,
    pub swa_window: usize,
    pub cell_bytes: usize,
}

/// FlashAttention-2 프리필 커널 런치 파라미터.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlashAttn2Launch {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared_mem_bytes: u32,
}

fn fa2_err(message: impl Into<String>) -> KernelError {
    KernelError {
        message: message.into(),
    }
}

fn fa2_i32(value: usize, name: &str) -> Result<i32, KernelError> {
    i32::try_from(value)
        .map_err(|_| fa2_err(format!("{name}가 int32 범위를 초과했습니다")))
}

fn validate_flash_attn2(cfg: &FlashAttn2PrefillConfig) -> Result<(), KernelError> {
    if cfg.rows == 0 {
        return Err(fa2_err("rows는 1 이상이어야 합니다"));
    }
    if cfg.num_q_heads == 0 || cfg.num_kv_heads == 0 {
        return Err(fa2_err("Q/KV 헤드 수는 1 이상이어야 합니다"));
    }
    if cfg.num_q_heads % cfg.num_kv_heads != 0 {
        return Err(fa2_err("num_q_heads가 num_kv_heads의 배수가 아닙니다"));
    }
    if cfg.head_dim != FLASH_ATTN2_HEAD_DIM {
        return Err(fa2_err(format!(
            "head_dim({})은 {FLASH_ATTN2_HEAD_DIM}이어야 합니다",
            cfg.head_dim
        )));
    }
    if cfg.cell_bytes == 0 || cfg.cell_bytes % 4 != 0 {
        return Err(fa2_err("cell_bytes는 4의 양수 배수여야 합니다"));
    }
    let min_cell = 8 * cfg.num_kv_heads + 2 * cfg.num_kv_heads * cfg.head_dim;
    if cfg.cell_bytes < min_cell {
        return Err(fa2_err(format!(
            "cell_bytes({})가 최소 KV 레이아웃({min_cell})보다 작습니다",
            cfg.cell_bytes
        )));
    }
    if cfg.is_swa {
        if cfg.swa_window == 0 {
            return Err(fa2_err("SWA swa_window는 1 이상이어야 합니다"));
        }
        if cfg.ring_cells == 0 {
            return Err(fa2_err("SWA ring_cells는 1 이상이어야 합니다"));
        }
    }
    fa2_i32(cfg.rows, "rows")?;
    fa2_i32(cfg.num_q_heads, "num_q_heads")?;
    fa2_i32(cfg.num_kv_heads, "num_kv_heads")?;
    fa2_i32(cfg.start_pos, "start_pos")?;
    fa2_i32(cfg.committed, "committed")?;
    fa2_i32(cfg.ring_cells, "ring_cells")?;
    fa2_i32(cfg.near_cells, "near_cells")?;
    fa2_i32(cfg.swa_window, "swa_window")?;
    fa2_i32(cfg.cell_bytes, "cell_bytes")?;
    Ok(())
}

/// FlashAttention-2 프리필 커널 런치 파라미터를 계산한다.
pub fn flash_attn2_prefill_bf16_launch(
    cfg: &FlashAttn2PrefillConfig,
) -> Result<FlashAttn2Launch, KernelError> {
    validate_flash_attn2(cfg)?;
    let grid_x = u32::try_from((cfg.rows + FLASH_ATTN2_BR - 1) / FLASH_ATTN2_BR)
        .map_err(|_| fa2_err("grid.x 오버플로"))?;
    let grid_y = u32::try_from(cfg.num_kv_heads).map_err(|_| fa2_err("grid.y 오버플로"))?;
    let group = cfg.num_q_heads / cfg.num_kv_heads;
    let grid_z = u32::try_from((group + FLASH_ATTN2_WARPS - 1) / FLASH_ATTN2_WARPS)
        .map_err(|_| fa2_err("grid.z 오버플로"))?;
    Ok(FlashAttn2Launch {
        grid: [grid_x, grid_y, grid_z],
        block: [FLASH_ATTN2_BLOCK_THREADS, 1, 1],
        // 커널이 정적 `__shared__`만 사용하므로 동적 smem은 0이어야 한다.
        shared_mem_bytes: FLASH_ATTN2_DYNAMIC_SHARED_BYTES,
    })
}

/// 쿼리 타일 `row_base`가 실제로 로드할 키 타일 범위(포함 구간).
///
/// SWA에서는 창 `[min_pos + 1 - window, max_pos]`와 겹치지 않는 타일을
/// 아예 순회하지 않는다(조기 스킵).
pub fn flash_attn2_key_tile_range(
    cfg: &FlashAttn2PrefillConfig,
    row_base: usize,
) -> Option<(i32, i32)> {
    if row_base >= cfg.rows {
        return None;
    }
    let last_row = (row_base + FLASH_ATTN2_BR - 1).min(cfg.rows - 1);
    let min_qpos = cfg.start_pos as i64 + row_base as i64;
    let max_qpos = cfg.start_pos as i64 + last_row as i64;
    let avail_end = cfg.committed as i64 + cfg.rows as i64;
    let key_hi = max_qpos.min(avail_end - 1);
    let key_lo = if cfg.is_swa {
        (min_qpos + 1 - cfg.swa_window as i64).max(0)
    } else {
        0
    };
    if key_hi < 0 || key_lo > key_hi {
        return None;
    }
    Some((
        (key_lo / FLASH_ATTN2_BC as i64) as i32,
        (key_hi / FLASH_ATTN2_BC as i64) as i32,
    ))
}

fn fa2_bf16_round(value: f32) -> f32 {
    f32::from_bits((f32_to_bf16_rne(value) as u32) << 16)
}

fn fa2_read_half_f32(buf: &[u8], offset: usize) -> f32 {
    let bits = u16::from_le_bytes([buf[offset], buf[offset + 1]]);
    f16_to_f32(bits)
}

fn fa2_read_i8(buf: &[u8], offset: usize) -> i8 {
    buf[offset] as i8
}

fn fa2_cell_slice<'a>(
    cfg: &FlashAttn2PrefillConfig,
    hist: &'a [u8],
    _far: &'a [u8],
    scratch: &'a [u8],
    abs_k: i64,
) -> Result<Option<&'a [u8]>, KernelError> {
    if abs_k < 0 {
        return Ok(None);
    }
    let cell_bytes = cfg.cell_bytes;
    if abs_k >= cfg.committed as i64 {
        let rel = (abs_k - cfg.committed as i64) as usize;
        if rel >= cfg.rows {
            return Ok(None);
        }
        let start = rel.checked_mul(cell_bytes).ok_or_else(|| fa2_err("scratch 오프셋 오버플로"))?;
        let end = start + cell_bytes;
        if end > scratch.len() {
            return Err(fa2_err(format!(
                "scratch 셀 범위 초과: end={end} len={}",
                scratch.len()
            )));
        }
        return Ok(Some(&scratch[start..end]));
    }
    let cell_index = if cfg.is_swa {
        (abs_k as usize) % cfg.ring_cells
    } else if (abs_k as usize) < cfg.near_cells {
        abs_k as usize
    } else {
        return Err(fa2_err("내부 오류: far 셀은 fa2_locate_cell에서 처리해야 합니다"));
    };
    let start = cell_index
        .checked_mul(cell_bytes)
        .ok_or_else(|| fa2_err("hist 오프셋 오버플로"))?;
    let end = start + cell_bytes;
    if end > hist.len() {
        return Err(fa2_err(format!(
            "hist 셀 범위 초과: end={end} len={}",
            hist.len()
        )));
    }
    Ok(Some(&hist[start..end]))
}

fn fa2_locate_cell<'a>(
    cfg: &FlashAttn2PrefillConfig,
    hist: &'a [u8],
    far: &'a [u8],
    scratch: &'a [u8],
    abs_k: i64,
) -> Result<Option<&'a [u8]>, KernelError> {
    if abs_k < 0 {
        return Ok(None);
    }
    if abs_k >= cfg.committed as i64 {
        return fa2_cell_slice(cfg, hist, far, scratch, abs_k);
    }
    if cfg.is_swa {
        return fa2_cell_slice(cfg, hist, far, scratch, abs_k);
    }
    if (abs_k as usize) < cfg.near_cells {
        return fa2_cell_slice(cfg, hist, far, scratch, abs_k);
    }
    let rel = (abs_k as usize) - cfg.near_cells;
    let start = rel
        .checked_mul(cfg.cell_bytes)
        .ok_or_else(|| fa2_err("far 오프셋 오버플로"))?;
    let end = start + cfg.cell_bytes;
    if end > far.len() {
        return Err(fa2_err(format!(
            "far 셀 범위 초과: end={end} len={}",
            far.len()
        )));
    }
    Ok(Some(&far[start..end]))
}

fn fa2_decode_cell_kv(
    cell: &[u8],
    cfg: &FlashAttn2PrefillConfig,
    kv_head: usize,
    d: usize,
) -> (f32, f32) {
    let group = d >> 6;
    let ks = fa2_read_half_f32(cell, (kv_head * 2 + group) * 2);
    let vs = fa2_read_half_f32(cell, (2 * cfg.num_kv_heads + kv_head * 2 + group) * 2);
    let base = 8 * cfg.num_kv_heads;
    let kd = base + kv_head * FLASH_ATTN2_HEAD_DIM + d;
    let vd = base + cfg.num_kv_heads * FLASH_ATTN2_HEAD_DIM + kv_head * FLASH_ATTN2_HEAD_DIM + d;
    (
        fa2_bf16_round(fa2_read_i8(cell, kd) as f32 * ks),
        fa2_bf16_round(fa2_read_i8(cell, vd) as f32 * vs),
    )
}

/// FlashAttention-2 프리필 커널의 CPU 참조 구현(타일 순회·온라인 소프트맥스·마스크 동일).
///
/// `q`는 `[rows, num_q_heads, 128]` FP32, KV 셀은 GPU 커널과 같은 half 스케일
/// + INT8 코드 레이아웃이다. BF16 반올림(Q/K/V/P)과 온라인 소프트맥스 갱신 순서를
/// 커널과 맞춘다.
pub fn flash_attn2_prefill_bf16_ref(
    q: &[f32],
    hist: &[u8],
    far: &[u8],
    scratch: &[u8],
    cfg: &FlashAttn2PrefillConfig,
) -> Result<Vec<f32>, KernelError> {
    validate_flash_attn2(cfg)?;
    let q_len = cfg
        .rows
        .checked_mul(cfg.num_q_heads)
        .and_then(|v| v.checked_mul(cfg.head_dim))
        .ok_or_else(|| fa2_err("q 길이 오버플로"))?;
    if q.len() != q_len {
        return Err(fa2_err(format!(
            "q 길이({})가 기대값({q_len})과 다릅니다",
            q.len()
        )));
    }
    let scratch_len = cfg
        .rows
        .checked_mul(cfg.cell_bytes)
        .ok_or_else(|| fa2_err("scratch 길이 오버플로"))?;
    if scratch.len() < scratch_len {
        return Err(fa2_err(format!(
            "scratch 길이({})가 필요 크기({scratch_len})보다 작습니다",
            scratch.len()
        )));
    }
    let group = cfg.num_q_heads / cfg.num_kv_heads;
    let avail_end = (cfg.committed + cfg.rows) as i64;
    let mut out = vec![0.0f32; q_len];

    for row_base in (0..cfg.rows).step_by(FLASH_ATTN2_BR) {
        let nr = (cfg.rows - row_base).min(FLASH_ATTN2_BR);
        let tile_range = flash_attn2_key_tile_range(cfg, row_base);
        for q_head in 0..cfg.num_q_heads {
            let kv_head = q_head / group;
            let mut m = vec![f32::NEG_INFINITY; nr];
            let mut l = vec![0.0f32; nr];
            let mut acc = vec![[0.0f32; FLASH_ATTN2_HEAD_DIM]; nr];
            let mut q_bf16 = vec![[0.0f32; FLASH_ATTN2_HEAD_DIM]; nr];
            for r in 0..nr {
                let qrow = row_base + r;
                for d in 0..FLASH_ATTN2_HEAD_DIM {
                    let idx = (qrow * cfg.num_q_heads + q_head) * FLASH_ATTN2_HEAD_DIM + d;
                    q_bf16[r][d] = fa2_bf16_round(q[idx]);
                }
            }
            if let Some((first_tile, last_tile)) = tile_range {
                for tile in first_tile..=last_tile {
                    let tile_start = tile as i64 * FLASH_ATTN2_BC as i64;
                    let mut k_tile = [[0.0f32; FLASH_ATTN2_HEAD_DIM]; FLASH_ATTN2_BC];
                    let mut v_tile = [[0.0f32; FLASH_ATTN2_HEAD_DIM]; FLASH_ATTN2_BC];
                    for n in 0..FLASH_ATTN2_BC {
                        let abs_k = tile_start + n as i64;
                        if let Some(cell) = fa2_locate_cell(cfg, hist, far, scratch, abs_k)? {
                            for d in 0..FLASH_ATTN2_HEAD_DIM {
                                let (kv, vv) = fa2_decode_cell_kv(cell, cfg, kv_head, d);
                                k_tile[n][d] = kv;
                                v_tile[n][d] = vv;
                            }
                        }
                    }
                    for r in 0..nr {
                        let qrow = row_base + r;
                        let qpos = cfg.start_pos as i64 + qrow as i64;
                        let mut scores = [f32::NEG_INFINITY; FLASH_ATTN2_BC];
                        for n in 0..FLASH_ATTN2_BC {
                            let abs_k = tile_start + n as i64;
                            let valid = abs_k >= 0
                                && abs_k < avail_end
                                && abs_k <= qpos
                                && (!cfg.is_swa
                                    || abs_k >= qpos + 1 - cfg.swa_window as i64);
                            if !valid {
                                continue;
                            }
                            let mut score = 0.0f32;
                            for d in 0..FLASH_ATTN2_HEAD_DIM {
                                score = q_bf16[r][d].mul_add(k_tile[n][d], score);
                            }
                            scores[n] = score;
                        }
                        let local_max = scores
                            .iter()
                            .copied()
                            .fold(f32::NEG_INFINITY, f32::max);
                        let new_m = m[r].max(local_max);
                        let alpha = if m[r] == f32::NEG_INFINITY {
                            0.0
                        } else {
                            (m[r] - new_m).exp()
                        };
                        for d in 0..FLASH_ATTN2_HEAD_DIM {
                            acc[r][d] *= alpha;
                        }
                        let mut sum = 0.0f32;
                        for n in 0..FLASH_ATTN2_BC {
                            let p = if scores[n] == f32::NEG_INFINITY {
                                0.0
                            } else {
                                (scores[n] - new_m).exp()
                            };
                            sum += p;
                            if p != 0.0 {
                                let pb = fa2_bf16_round(p);
                                for d in 0..FLASH_ATTN2_HEAD_DIM {
                                    acc[r][d] = pb.mul_add(v_tile[n][d], acc[r][d]);
                                }
                            }
                        }
                        l[r] = l[r] * alpha + sum;
                        m[r] = new_m;
                    }
                }
            }
            for r in 0..nr {
                let qrow = row_base + r;
                let inv = if l[r] > 0.0 { 1.0 / l[r] } else { 0.0 };
                let base = (qrow * cfg.num_q_heads + q_head) * FLASH_ATTN2_HEAD_DIM;
                for d in 0..FLASH_ATTN2_HEAD_DIM {
                    out[base + d] = acc[r][d] * inv;
                }
            }
        }
    }
    Ok(out)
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

    // ===== Phase 6-2 FlashAttention-2 프리필 검증 =====

    fn test_cell_bytes(num_kv_heads: usize) -> usize {
        let raw = 8 * num_kv_heads + 2 * num_kv_heads * FLASH_ATTN2_HEAD_DIM;
        (raw + 15) & !15
    }

    fn write_test_cell(
        cell: &mut [u8],
        num_kv_heads: usize,
        kv_head: usize,
        k_scale: f32,
        v_scale: f32,
        k_codes: &[i8],
        v_codes: &[i8],
    ) {
        for buf in cell.iter_mut() {
            *buf = 0;
        }
        let ks = crate::ops_ref::f32_to_f16_rne(k_scale).to_le_bytes();
        let vs = crate::ops_ref::f32_to_f16_rne(v_scale).to_le_bytes();
        for group in 0..2usize {
            let ko = (kv_head * 2 + group) * 2;
            cell[ko..ko + 2].copy_from_slice(&ks);
            let vo = (2 * num_kv_heads + kv_head * 2 + group) * 2;
            cell[vo..vo + 2].copy_from_slice(&vs);
        }
        let base = 8 * num_kv_heads;
        let k_off = base + kv_head * FLASH_ATTN2_HEAD_DIM;
        let v_off = base
            + num_kv_heads * FLASH_ATTN2_HEAD_DIM
            + kv_head * FLASH_ATTN2_HEAD_DIM;
        for d in 0..FLASH_ATTN2_HEAD_DIM {
            cell[k_off + d] = k_codes[d] as u8;
            cell[v_off + d] = v_codes[d] as u8;
        }
    }

    fn deterministic_codes(seed: i32, head: usize, len: usize) -> Vec<i8> {
        (0..len)
            .map(|d| {
                let v = (seed * 13 + head as i32 * 29 + d as i32 * 7) % 15 - 7;
                v as i8
            })
            .collect()
    }

    fn fill_test_cell(
        buf: &mut [u8],
        cell_slot: usize,
        num_kv_heads: usize,
        cell_bytes: usize,
        kv_head: usize,
        seed: i32,
    ) {
        let kc = deterministic_codes(seed, kv_head, FLASH_ATTN2_HEAD_DIM);
        let vc = deterministic_codes(seed + 101, kv_head, FLASH_ATTN2_HEAD_DIM);
        let start = cell_slot * cell_bytes;
        write_test_cell(
            &mut buf[start..start + cell_bytes],
            num_kv_heads,
            kv_head,
            0.25,
            0.5,
            &kc,
            &vc,
        );
    }

    fn deterministic_q(len: usize, seed: i32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let v = (i as i32 * 37 + seed * 11) % 101;
                (v as f32 - 50.0) / 100.0
            })
            .collect()
    }

    fn naive_flash_golden(
        q: &[f32],
        hist: &[u8],
        far: &[u8],
        scratch: &[u8],
        cfg: &FlashAttn2PrefillConfig,
    ) -> Vec<f32> {
        let group = cfg.num_q_heads / cfg.num_kv_heads;
        let avail_end = (cfg.committed + cfg.rows) as i64;
        let mut out = vec![0.0f32; q.len()];
        for row in 0..cfg.rows {
            let qpos = cfg.start_pos as i64 + row as i64;
            for q_head in 0..cfg.num_q_heads {
                let kv_head = q_head / group;
                let q_base = (row * cfg.num_q_heads + q_head) * FLASH_ATTN2_HEAD_DIM;
                let q_b: Vec<f32> = (0..FLASH_ATTN2_HEAD_DIM)
                    .map(|d| fa2_bf16_round(q[q_base + d]))
                    .collect();
                let mut scores = Vec::new();
                let mut values = Vec::new();
                for abs_k in 0..avail_end {
                    if abs_k > qpos {
                        continue;
                    }
                    if cfg.is_swa && abs_k < qpos + 1 - cfg.swa_window as i64 {
                        continue;
                    }
                    let cell = fa2_locate_cell(cfg, hist, far, scratch, abs_k)
                        .unwrap()
                        .expect("키 셀 존재");
                    let mut kvec = [0.0f32; FLASH_ATTN2_HEAD_DIM];
                    let mut vvec = [0.0f32; FLASH_ATTN2_HEAD_DIM];
                    for d in 0..FLASH_ATTN2_HEAD_DIM {
                        let (kv, vv) = fa2_decode_cell_kv(cell, cfg, kv_head, d);
                        kvec[d] = kv;
                        vvec[d] = vv;
                    }
                    let mut score = 0.0f32;
                    for d in 0..FLASH_ATTN2_HEAD_DIM {
                        score += q_b[d] * kvec[d];
                    }
                    scores.push(score);
                    values.push(vvec);
                }
                if scores.is_empty() {
                    continue;
                }
                let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|s| (s - max_s).exp()).collect();
                let denom: f32 = exps.iter().sum();
                let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                for (e, v) in exps.iter().zip(values.iter()) {
                    let pb = fa2_bf16_round(*e);
                    for d in 0..FLASH_ATTN2_HEAD_DIM {
                        out[q_base + d] += pb * v[d] * inv;
                    }
                }
            }
        }
        out
    }

    fn assert_vec_close(actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len());
        let mut max_abs = 0.0f32;
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            let diff = (a - e).abs();
            if diff > max_abs {
                max_abs = diff;
            }
            assert!(
                diff <= tol,
                "index {i}: actual={a} expected={e} diff={diff} tol={tol}"
            );
        }
    }

    #[test]
    fn flash_attn2_launch_and_tile_range_early_skip() {
        let cfg = FlashAttn2PrefillConfig {
            rows: 2048,
            num_q_heads: 32,
            num_kv_heads: 2,
            head_dim: 128,
            start_pos: 6144,
            committed: 6144,
            ring_cells: 2048,
            near_cells: 32768,
            is_swa: true,
            swa_window: 2048,
            cell_bytes: 544,
        };
        let launch = flash_attn2_prefill_bf16_launch(&cfg).unwrap();
        assert_eq!(launch.grid, [128, 2, 4]);
        assert_eq!(launch.block, [128, 1, 1]);
        assert_eq!(launch.shared_mem_bytes, 0);
        assert_eq!(launch.shared_mem_bytes, FLASH_ATTN2_DYNAMIC_SHARED_BYTES);

        // 첫 쿼리 타일(pos 6144..6159)의 유효 창은 4097..6159.
        let (first, last) = flash_attn2_key_tile_range(&cfg, 0).unwrap();
        assert_eq!(first, 4097 / 32);
        assert_eq!(last, 6159 / 32);
        assert!(first > 0, "창 앞 타일은 조기 스킵되어야 함");
        // 창 밖(타일 0..127)은 어느 타일도 로드하지 않는다.
        let window_tiles = (last - first + 1) as usize;
        assert_eq!(window_tiles, 65);
        assert_eq!((first * 32) as usize, 4096);
        assert_eq!((first, last), (128, 192));
        assert!((((first - 1) * 32 + 31) as usize) < 4097);

        // Global은 창 제한 없이 0번 타일부터 인과 상한까지.
        let mut global = cfg;
        global.is_swa = false;
        let (g_first, g_last) = flash_attn2_key_tile_range(&global, 0).unwrap();
        assert_eq!(g_first, 0);
        assert_eq!(g_last, 6159 / 32);

        // 윈도우 2,048의 마지막 청크(16,384 컨텍스트)에서도 동일하게 65타일만.
        let mut tail = cfg;
        tail.start_pos = 14336;
        tail.committed = 14336;
        let (t_first, t_last) = flash_attn2_key_tile_range(&tail, 0).unwrap();
        assert_eq!(t_first, (14336 + 1 - 2048) / 32);
        assert_eq!(t_last, 14351 / 32);
        assert_eq!(t_last - t_first + 1, 65);
    }

    #[test]
    fn flash_attn2_ref_small_causal_matches_golden() {
        let cfg = FlashAttn2PrefillConfig {
            rows: 3,
            num_q_heads: 4,
            num_kv_heads: 1,
            head_dim: 128,
            start_pos: 0,
            committed: 0,
            ring_cells: 64,
            near_cells: 64,
            is_swa: false,
            swa_window: 0,
            cell_bytes: test_cell_bytes(1),
        };
        let mut scratch = vec![0u8; cfg.rows * cfg.cell_bytes];
        for r in 0..cfg.rows {
            fill_test_cell(&mut scratch, r, 1, cfg.cell_bytes, 0, r as i32 + 1);
        }
        let q = deterministic_q(
            cfg.rows * cfg.num_q_heads * cfg.head_dim,
            3,
        );
        let got = flash_attn2_prefill_bf16_ref(&q, &[], &[], &scratch, &cfg).unwrap();
        let want = naive_flash_golden(&q, &[], &[], &scratch, &cfg);
        assert_vec_close(&got, &want, 2e-2);
    }

    #[test]
    fn flash_attn2_ref_swa_window_wrap_and_ring() {
        // 창 16, 링 16, committed 100, start_pos 100(위치 84..99가 링 슬롯).
        // 1) 쿼리 pos 100..103, 2) 창 경계 밖 키는 무시된다.
        let cfg = FlashAttn2PrefillConfig {
            rows: 4,
            num_q_heads: 2,
            num_kv_heads: 1,
            head_dim: 128,
            start_pos: 100,
            committed: 100,
            ring_cells: 16,
            near_cells: 0,
            is_swa: true,
            swa_window: 16,
            cell_bytes: test_cell_bytes(1),
        };
        let mut hist = vec![0u8; cfg.ring_cells * cfg.cell_bytes];
        for pos in 0..cfg.committed {
            let slot = pos % cfg.ring_cells;
            fill_test_cell(&mut hist, slot, 1, cfg.cell_bytes, 0, pos as i32);
        }
        let mut scratch = vec![0u8; cfg.rows * cfg.cell_bytes];
        for r in 0..cfg.rows {
            fill_test_cell(&mut scratch, r, 1, cfg.cell_bytes, 0, 400 + r as i32);
        }
        let q = deterministic_q(cfg.rows * cfg.num_q_heads * cfg.head_dim, 7);
        let got = flash_attn2_prefill_bf16_ref(&q, &hist, &[], &scratch, &cfg).unwrap();
        let want = naive_flash_golden(&q, &hist, &[], &scratch, &cfg);
        assert_vec_close(&got, &want, 2e-2);

        // 창보다 오래된 타일은 로드 대상에서 제외된다.
        let (first, _) = flash_attn2_key_tile_range(&cfg, 0).unwrap();
        let min_key = cfg.start_pos as i64 + 1 - cfg.swa_window as i64;
        assert!(first as i64 == min_key / 32);
        assert!(first > 0);
    }

    #[test]
    fn flash_attn2_ref_swa_2048_boundary_tiles() {
        // 실제 2,048 창/링 경계에서 타일 0..가 조기 스킵되는지 확인한다.
        let cfg = FlashAttn2PrefillConfig {
            rows: 16,
            num_q_heads: 2,
            num_kv_heads: 1,
            head_dim: 128,
            start_pos: 4096,
            committed: 4096,
            ring_cells: 2048,
            near_cells: 0,
            is_swa: true,
            swa_window: 2048,
            cell_bytes: test_cell_bytes(1),
        };
        let (first, last) = flash_attn2_key_tile_range(&cfg, 0).unwrap();
        assert_eq!(first, 2049 / 32);
        assert_eq!(last, 4111 / 32);
        let loads = (last - first + 1) as usize;
        assert_eq!(loads, 65);
        assert!(loads * 32 < 4096 + 16);
        // 경계 타일은 창 시작을 포함하고 그 이전 타일은 0회.
        assert!(first * 32 <= 2049 && first * 32 + 31 >= 2049);
        assert!((first - 1) * 32 + 31 < 2049);
    }

    #[test]
    fn flash_attn2_ref_global_near_far_and_online_rescale() {
        // near 8셀 + far 16셀 + scratch 2셀(총 26키). 타일 0(키0..31) 하나뿐이라
        // 타일 경계를 넘기는 경우를 만들기 위해 near 32 + far 8 = 40키.
        let cfg = FlashAttn2PrefillConfig {
            rows: 2,
            num_q_heads: 2,
            num_kv_heads: 1,
            head_dim: 128,
            start_pos: 40,
            committed: 40,
            ring_cells: 0,
            near_cells: 32,
            is_swa: false,
            swa_window: 0,
            cell_bytes: test_cell_bytes(1),
        };
        let mut near = vec![0u8; cfg.near_cells * cfg.cell_bytes];
        for pos in 0..cfg.near_cells {
            fill_test_cell(&mut near, pos, 1, cfg.cell_bytes, 0, pos as i32);
        }
        let mut far = vec![0u8; (cfg.committed - cfg.near_cells) * cfg.cell_bytes];
        for rel in 0..(cfg.committed - cfg.near_cells) {
            // 뒤쪽 타일(키32..39)에 큰 가중치가 몰리도록 코드/스케일을 크게.
            let kc: Vec<i8> = (0..FLASH_ATTN2_HEAD_DIM)
                .map(|d| if d % 2 == 0 { 7 } else { -7 })
                .collect();
            let vc: Vec<i8> = (0..FLASH_ATTN2_HEAD_DIM)
                .map(|d| (((rel * 5 + d) % 11) as i32 - 5) as i8)
                .collect();
            write_test_cell(
                &mut far[rel * cfg.cell_bytes..(rel + 1) * cfg.cell_bytes],
                1,
                0,
                0.5,
                0.5,
                &kc,
                &vc,
            );
        }
        let mut scratch = vec![0u8; cfg.rows * cfg.cell_bytes];
        for r in 0..cfg.rows {
            fill_test_cell(&mut scratch, r, 1, cfg.cell_bytes, 0, 900 + r as i32);
        }
        let q = deterministic_q(cfg.rows * cfg.num_q_heads * cfg.head_dim, 11);
        let got = flash_attn2_prefill_bf16_ref(&q, &near, &far, &scratch, &cfg).unwrap();
        let want = naive_flash_golden(&q, &near, &far, &scratch, &cfg);
        assert_vec_close(&got, &want, 2e-2);
        let (first, last) = flash_attn2_key_tile_range(&cfg, 0).unwrap();
        assert_eq!((first, last), (0, 1));
    }

    #[test]
    fn flash_attn2_source_contract_present() {
        let src = include_str!("../../../kernels/sm86/flash_attn2_sm86.cu");
        assert!(src.contains("extern \"C\" __global__"));
        assert!(src.contains("flash_attn2_prefill_bf16_kernel"));
        assert!(src.contains("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"));
        assert!(src.contains("__shfl_xor_sync"));
        assert!(src.contains("__expf(m0 - new_m0)"));
        assert!(src.contains("fa2_key_lo") || src.contains("key_lo"));
        assert!(src.contains("first_tile") && src.contains("last_tile"));
        assert!(src.contains("kv_scratch") || src.contains("scratch"));
        assert!(src.contains("FLASH_ATTN2") || src.contains("flash_attn2"));
        // 정적 __shared__만 사용해야 한다(동적 smem 중복 전달 금지).
        assert!(src.contains("__shared__ __nv_bfloat16 sQ"));
        assert!(!src.contains("extern __shared__"));
    }

    #[test]
    fn flash_attn2_static_shared_matches_declared_buffers() {
        // FA2_Q/K/V/P_STRIDE와 FA2_WARPS/BR/BC/HEAD_DIM 기준 바이트 합산.
        let static_bytes = (4 * 16 * 136 + 32 * 136 + 128 * 34 + 4 * 16 * 34) * 2;
        assert_eq!(static_bytes as u32, FLASH_ATTN2_SHARED_BYTES);
        assert!(FLASH_ATTN2_SHARED_BYTES <= 48 * 1024);
        // 정적 smem은 컴파일 산출물에 포함되므로 런치는 0이어야 한다.
        assert_eq!(FLASH_ATTN2_DYNAMIC_SHARED_BYTES, 0);
    }

    // ===== Split-KV(FlashDecoding) 검증 =====

    fn fill_splitkv_cell(
        cell: &mut [u8],
        layout: &I8KvCellLayout,
        kv_head: usize,
        seed: usize,
    ) {
        let k_q: Vec<i8> = (0..layout.head_dim)
            .map(|d| (((seed * 13 + d * 7 + kv_head * 5) % 19) as i32 - 9) as i8)
            .collect();
        let v_q: Vec<i8> = (0..layout.head_dim)
            .map(|d| (((seed * 11 + d * 5 + kv_head * 3) % 17) as i32 - 8) as i8)
            .collect();
        write_i8_kv_cell(
            cell,
            layout,
            kv_head,
            0.125 + (seed % 5) as f32 * 0.03,
            0.2 + (seed % 7) as f32 * 0.02,
            &k_q,
            &v_q,
        )
        .unwrap();
    }

    #[test]
    fn splitkv_swa_matches_reference_with_window_wrap_and_causal_boundary() {
        // GQA 16:1, 행 4(검증 체인), 창/링 512 경계에서 kv_len>=512 분할을 검증.
        let cfg = SwaDecodeConfig {
            rows: 4,
            num_q_heads: 16,
            num_kv_heads: 1,
            head_dim: 8,
            ring_cells: 512,
            swa_window: 512,
            committed_len: 700,
        };
        let layout = I8KvCellLayout::new(cfg.num_kv_heads, cfg.head_dim).unwrap();
        let mut ring = vec![0u8; cfg.ring_cells * layout.cell_bytes];
        for pos in 0..cfg.committed_len {
            let slot = pos % cfg.ring_cells;
            fill_splitkv_cell(
                &mut ring[slot * layout.cell_bytes..(slot + 1) * layout.cell_bytes],
                &layout,
                0,
                pos,
            );
        }
        let mut scratch = vec![0u8; cfg.rows * layout.cell_bytes];
        for r in 0..cfg.rows {
            fill_splitkv_cell(
                &mut scratch[r * layout.cell_bytes..(r + 1) * layout.cell_bytes],
                &layout,
                0,
                700 + r,
            );
        }
        let positions = [700i32, 701, 702, 703];
        let masks = [0b1u32, 0b11, 0b111, 0b1111];
        let q: Vec<f32> = (0..cfg.rows * cfg.num_q_heads * cfg.head_dim)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) / 100.0)
            .collect();

        let want = attn_swa_decode_i8_ref(
            &q,
            &ring,
            &scratch,
            &positions,
            &masks,
            cfg,
        )
        .unwrap();
        let got = attn_swa_decode_i8_splitkv_ref(
            &q,
            &ring,
            &scratch,
            &positions,
            &masks,
            cfg,
        )
        .unwrap();
        assert_vec_close(&got, &want, 1e-3);

        // 짧은 KV(<512)는 split 0이 전체를 처리해도 동일해야 한다.
        let short = SwaDecodeConfig {
            committed_len: 2,
            ..cfg
        };
        let short_positions = [2i32, 3, 4, 5];
        let short_masks = [0b1u32, 0b11, 0b111, 0b1111];
        let mut short_ring = vec![0u8; cfg.ring_cells * layout.cell_bytes];
        for pos in 0..2usize {
            fill_splitkv_cell(
                &mut short_ring[pos * layout.cell_bytes..(pos + 1) * layout.cell_bytes],
                &layout,
                0,
                pos,
            );
        }
        let mut short_scratch = vec![0u8; cfg.rows * layout.cell_bytes];
        for r in 0..cfg.rows {
            fill_splitkv_cell(
                &mut short_scratch[r * layout.cell_bytes..(r + 1) * layout.cell_bytes],
                &layout,
                0,
                2 + r,
            );
        }
        let want_short = attn_swa_decode_i8_ref(
            &q,
            &short_ring,
            &short_scratch,
            &short_positions,
            &short_masks,
            short,
        )
        .unwrap();
        let got_short = attn_swa_decode_i8_splitkv_ref(
            &q,
            &short_ring,
            &short_scratch,
            &short_positions,
            &short_masks,
            short,
        )
        .unwrap();
        assert_vec_close(&got_short, &want_short, 1e-3);
    }

    #[test]
    fn splitkv_global_matches_reference_with_near_far_and_scratch() {
        // near 256 + far 384 + scratch 4, GQA 16:1, kv_len>=512 분할 검증.
        let cfg = GlobalNopeConfig {
            rows: 4,
            num_q_heads: 16,
            num_kv_heads: 1,
            head_dim: 8,
            near_cells: 256,
            far_stage_cells: 384,
            committed_len: 600,
        };
        let layout = I8KvCellLayout::new(cfg.num_kv_heads, cfg.head_dim).unwrap();
        let mut near = vec![0u8; cfg.near_cells * layout.cell_bytes];
        for pos in 0..cfg.near_cells {
            fill_splitkv_cell(
                &mut near[pos * layout.cell_bytes..(pos + 1) * layout.cell_bytes],
                &layout,
                0,
                pos,
            );
        }
        let mut far = vec![0u8; cfg.far_stage_cells * layout.cell_bytes];
        for rel in 0..(cfg.committed_len - cfg.near_cells) {
            fill_splitkv_cell(
                &mut far[rel * layout.cell_bytes..(rel + 1) * layout.cell_bytes],
                &layout,
                0,
                cfg.near_cells + rel,
            );
        }
        let mut scratch = vec![0u8; cfg.rows * layout.cell_bytes];
        for r in 0..cfg.rows {
            fill_splitkv_cell(
                &mut scratch[r * layout.cell_bytes..(r + 1) * layout.cell_bytes],
                &layout,
                0,
                600 + r,
            );
        }
        let positions = [600i32, 601, 602, 603];
        let masks = [0b1u32, 0b11, 0b111, 0b1111];
        let q: Vec<f32> = (0..cfg.rows * cfg.num_q_heads * cfg.head_dim)
            .map(|i| (((i * 29 + 7) % 97) as f32 - 48.0) / 100.0)
            .collect();

        let want = attn_global_nope_i8_ref(
            &q,
            &near,
            &far,
            &scratch,
            &positions,
            &masks,
            cfg,
        )
        .unwrap();
        let got = attn_global_nope_i8_splitkv_ref(
            &q,
            &near,
            &far,
            &scratch,
            &positions,
            &masks,
            cfg,
        )
        .unwrap();
        assert_vec_close(&got, &want, 1e-3);

        // 단일 행 디코드(scratch 미사용, committed=pos+1)도 동일.
        let single = GlobalNopeConfig {
            rows: 1,
            num_q_heads: 16,
            num_kv_heads: 1,
            head_dim: 8,
            near_cells: 512,
            far_stage_cells: 0,
            committed_len: 512,
        };
        let mut near1 = vec![0u8; single.near_cells * layout.cell_bytes];
        for pos in 0..single.near_cells {
            fill_splitkv_cell(
                &mut near1[pos * layout.cell_bytes..(pos + 1) * layout.cell_bytes],
                &layout,
                0,
                pos,
            );
        }
        let scratch1 = vec![0u8; layout.cell_bytes];
        let q1: Vec<f32> = (0..single.num_q_heads * single.head_dim)
            .map(|i| (((i * 17) % 53) as f32 - 26.0) / 50.0)
            .collect();
        let want1 = attn_global_nope_i8_ref(
            &q1,
            &near1,
            &[],
            &scratch1,
            &[511],
            &[0],
            single,
        )
        .unwrap();
        let got1 = attn_global_nope_i8_splitkv_ref(
            &q1,
            &near1,
            &[],
            &scratch1,
            &[511],
            &[0],
            single,
        )
        .unwrap();
        assert_vec_close(&got1, &want1, 1e-3);
    }

    #[test]
    fn splitkv_launch_contract_and_range_coverage() {
        let launch = attn_splitkv_launch(16, 32, 2, 128).unwrap();
        assert_eq!(launch.split_grid, [16, 2, 16]);
        assert_eq!(launch.reduce_grid, [32, 16, 1]);
        assert_eq!(launch.block, [512, 1, 1]);
        assert_eq!(ATTN_SPLITKV_SCRATCH_BYTES, 8_519_680);
        assert_eq!(ATTN_SPLITKV_SCRATCH_BYTES % 256, 0);
        assert!(attn_splitkv_launch(17, 32, 2, 128).is_ok());
        assert!(attn_splitkv_launch(32, 32, 2, 128).is_ok());
        assert!(attn_splitkv_launch(33, 32, 2, 128).is_err());
        assert!(attn_splitkv_launch(16, 32, 2, 64).is_err());
        assert!(attn_splitkv_launch(16, 33, 1, 128).is_err());
        assert!(attn_splitkv_launch(16, 32, 3, 128).is_err());

        // 짧은 KV는 split 0만, 512 이상은 16분할 전체 커버리지.
        assert_eq!(attn_splitkv_split_range(100, 0), (0, 100));
        assert_eq!(attn_splitkv_split_range(100, 1), (0, 0));
        let mut covered = vec![0usize; 2048];
        for split in 0..ATTN_SPLITKV_SPLITS {
            let (s, e) = attn_splitkv_split_range(2048, split);
            assert!(s <= e);
            for slot in &mut covered[s..e] {
                *slot += 1;
            }
        }
        assert!(covered.iter().all(|&c| c == 1));
    }

    #[test]
    fn splitkv_cuda_source_contract_present() {
        let src = include_str!("../../../kernels/sm86/attn_sm86.cu");
        for sym in [
            "attn_swa_splitkv_i8_kernel",
            "attn_global_splitkv_i8_kernel",
            "attn_splitkv_reduce_kernel",
        ] {
            assert!(src.contains(sym), "누락 심볼: {sym}");
        }
        assert!(src.contains("ATTN_SPLITKV_SPLITS"));
        assert!(src.contains("ATTN_SPLITKV_MIN_KV_LEN"));
        assert!(src.contains("ATTN_SPLITKV_O_FLOATS"));
        assert!(src.contains("(rows > 1) ? positions[0] : pos + 1"));
        assert!(src.contains("attn_splitkv_reduce_kernel"));
    }
    #[test]
    fn swa_tree_masks_isolate_siblings_on_noncontiguous_path() {
        let cfg = SwaDecodeConfig {
            rows: 32,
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
        let mut positions = vec![0i32; 32];
        let mut masks = vec![0u32; 32];
        // 비연속 수락 경로 [0, 2, 7]: 루트(깊이0), 노드2(깊이1), 노드7(깊이2).
        // 노드1은 노드2의 형제(깊이1)로 노드2/7의 마스크에서 제외되어야 한다.
        positions[0] = 100;
        positions[1] = 101;
        positions[2] = 101;
        positions[7] = 102;
        masks[0] = 1u32;
        masks[1] = (1u32 << 0) | (1u32 << 1);
        masks[2] = (1u32 << 0) | (1u32 << 2);
        masks[7] = (1u32 << 0) | (1u32 << 2) | (1u32 << 7);
        for j in 0..32usize {
            let cell = make_cell(
                &layout,
                0,
                0.5,
                0.5,
                &[((j as i8) % 7) - 3, 2 - ((j as i8) % 5)],
                &[(j as i8) - 8, 10 - (j as i8)],
            );
            scratch[j * layout.cell_bytes..(j + 1) * layout.cell_bytes].copy_from_slice(&cell);
        }
        let q: Vec<f32> = (0..32usize)
            .flat_map(|r| [0.25 + r as f32 * 0.01, -0.5 + r as f32 * 0.02])
            .collect();
        let out = attn_swa_decode_i8_ref(&q, &ring, &scratch, &positions, &masks, cfg)
            .unwrap();
        let cell = |j: usize| &scratch[j * layout.cell_bytes..(j + 1) * layout.cell_bytes];
        let row_out = |r: usize| &out[r * cfg.head_dim..(r + 1) * cfg.head_dim];
        let q_row = |r: usize| &q[r * cfg.head_dim..(r + 1) * cfg.head_dim];
        let exp1 = naive_attention(q_row(1), &[cell(0), cell(1)], &layout, 0);
        let exp2 = naive_attention(q_row(2), &[cell(0), cell(2)], &layout, 0);
        let exp7 = naive_attention(q_row(7), &[cell(0), cell(2), cell(7)], &layout, 0);
        assert_close(row_out(1), &exp1, 1e-5);
        assert_close(row_out(2), &exp2, 1e-5);
        assert_close(row_out(7), &exp7, 1e-5);
        // 형제 cell(1)이 포함됐다면 결과가 달라져야 한다(오염 민감도 확인).
        let contaminated = naive_attention(q_row(7), &[cell(0), cell(1), cell(2), cell(7)], &layout, 0);
        assert!(row_out(7).iter().zip(contaminated.iter()).any(|(a, b)| (a - b).abs() > 1e-4));
    }
}
