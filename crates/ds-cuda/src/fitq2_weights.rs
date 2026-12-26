//! 엔진 공용 FITQ 2.0 GPU 가중치 아레나 · 호스트 테이블 · MoE `ExpertSoA` 로더.
//!
//! Qwen4 · Muse · DFlash2 · Vision이 공유하는 단일 FITQ 2.0 적재 계층이다.
//! 기존 FITQ 1.0(`fitq_weights.rs`, `qwen4_weights.rs`)과 완전히 격리되어 있으며,
//! SM86 CUDA 커널(`kernels/sm86/fitq2_sm86.{cuh,cu}`)과 아래 공유 ABI 계약을 정확히 맞춘다:
//!
//! - 코드 ID(`u32`): `0=fq0p5 .. 14=fq6`, `15=plain8`.
//! - 타일 레이아웃(`input_major`): `packed`는 `[K/16, N/16, W]` `u32`, `plain8`은 `[N, K]` `u8`.
//! - `s_row`: 무조건 FP32 (`[N]`, `4*N` B).
//! - Signed-`i8` & `centre_s8`: `0..=11`은 `centre`, `12..=14`는 `centre - 128.0`, `15`는 `0.0`.
//! - MoE `ExpertSoA` 테이블(`40 * E` B, little-endian):
//!   - `[0 .. 8*E)`: `streams: [u64; E]`
//!   - `[8*E .. 16*E)`: `s_row: [u64; E]`
//!   - `[16*E .. 24*E)`: `out_signs: [u64; E]`
//!   - `[24*E .. 32*E)`: `sign_in: [u64; E]`
//!   - `[32*E .. 36*E)`: `code_id: [u32; E]`
//!   - `[36*E .. 40*E)`: `unit: [f32; E]`

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use ds_core::fitq2_pack::{
    Fitq2Pack, Fitq2Storage, Fitq2TensorMeta, FqCode, FQ2_CODE_PLAIN8,
};

use crate::driver::{
    CUcontext, CudaDriver, CudaStream, DeviceBuf, CU_STREAM_NON_BLOCKING,
};
use crate::ops_ref::{bf16_to_f32, f16_to_f32};

/// GPU 슬랩 내 파트 정렬 단위(256바이트, FITQ 2.0 규범 정렬과 일치).
pub const FITQ2_GPU_ALIGN: u64 = 256;
/// 2중 Pinned 스테이징 버퍼 1개당 최대 크기(64 MiB × 2 = 128 MiB).
const STAGING_CHUNK_BYTES: usize = 64 << 20;

fn align_up_u64(v: u64, align: u64) -> Result<u64, String> {
    if align == 0 || !align.is_power_of_two() {
        return Err(format!("FITQ2 정렬 단위 오류: {align}"));
    }
    Ok(v.checked_add(align - 1)
        .ok_or_else(|| "FITQ2 정렬 오버플로".to_string())?
        & !(align - 1))
}

/// `FORMAT.md §4` 규칙으로 텐서별 실효 `a8_block_size`를 결정한다.
///
/// - `rot_in <= 1`(비회전)이면 `0`(A16 실행).
/// - `manifest_a8 == None`(whole-token A8)이면 `0`.
/// - 그 외 `min(manifest_a8, largest_pow2_divisor(k))`.
pub fn resolve_a8_block_size(manifest_a8: Option<u64>, rot_in: u32, k: u32) -> u32 {
    if rot_in <= 1 || k == 0 {
        return 0;
    }
    match manifest_a8 {
        None => 0,
        Some(b) => {
            let max_pow2_div = 1u32 << k.trailing_zeros();
            (b.min(u32::MAX as u64) as u32).min(max_pow2_div)
        }
    }
}

// ---------------------------------------------------------------------------
// 선형 투영 바인딩 & MoE ExpertSoA
// ---------------------------------------------------------------------------

/// FITQ 2.0 선형 투영(`packed` 또는 `plain8`) 1건의 GPU 바인딩.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fitq2ProjBinding {
    /// `packed`: `[K/16, N/16, W]` `u32` 주소, `plain8`: `[N, K]` `u8` 주소.
    pub streams: u64,
    /// FP32 `[N]` 행 스케일 주소.
    pub s_row: u64,
    /// `rot_out > 1`일 때 `[ceil(N/32)]` `u32` 주소, 아니면 `0`.
    pub out_signs: u64,
    /// `rot_in > 1`일 때 `[ceil(K/32)]` `u32` 주소, 아니면 `0`.
    pub sign_in: u64,
    pub n: u32,
    pub k: u32,
    /// 공유 ABI 코드 ID (`0..=14` = `fq0p5..fq6`, `15` = `plain8`).
    pub code_id: u32,
    /// `packed`: manifest 저장 FP32 `unit`, `plain8`: `1.0`.
    pub unit: f32,
    /// signed-`i8` factored-centre 실효 중심값 (`0..=11`: `centre`, `12..=14`: `centre - 128`, `15`: `0.0`).
    pub centre_s8: f32,
    pub rot_in: u32,
    pub rot_out: u32,
    /// 동적 `A8` 블록 크기(`0`이면 비회전 A16 또는 whole-token A8).
    pub a8_block_size: u32,
}

/// MoE 라우티드 전문가 집합(`E`개)의 GPU 포인터 및 코드 메타.
#[derive(Debug, Clone, PartialEq)]
pub struct Fitq2ExpertSet {
    pub n: u32,
    pub k: u32,
    pub rot_in: u32,
    pub rot_out: u32,
    pub a8_block_size: u32,
    pub num_experts: usize,
    pub streams: Vec<u64>,
    pub s_row: Vec<u64>,
    pub out_signs: Vec<u64>,
    pub sign_in: Vec<u64>,
    pub code_id: Vec<u32>,
    pub unit: Vec<f32>,
}

impl Fitq2ExpertSet {
    /// `ExpertSoA` 테이블 바이트 크기(`40 * num_experts`).
    pub fn soa_table_bytes(&self) -> usize {
        40 * self.num_experts
    }

    /// 모든 전문가가 동일한 `sign_in` 주소를 공유하는지 여부.
    pub fn sign_in_shared(&self) -> bool {
        self.sign_in
            .first()
            .map(|&first| self.sign_in.iter().all(|&p| p == first))
            .unwrap_or(true)
    }

    /// 단일 전문가 `expert`의 [`Fitq2ProjBinding`]을 반환한다.
    pub fn binding(&self, expert: usize) -> Option<Fitq2ProjBinding> {
        if expert >= self.num_experts {
            return None;
        }
        let cid = self.code_id[expert];
        let centre_s8 = if cid == FQ2_CODE_PLAIN8 {
            0.0
        } else {
            FqCode::from_code_id(cid)?.centre_s8()
        };
        Some(Fitq2ProjBinding {
            streams: self.streams[expert],
            s_row: self.s_row[expert],
            out_signs: self.out_signs[expert],
            sign_in: self.sign_in[expert],
            n: self.n,
            k: self.k,
            code_id: cid,
            unit: self.unit[expert],
            centre_s8,
            rot_in: self.rot_in,
            rot_out: self.rot_out,
            a8_block_size: self.a8_block_size,
        })
    }

    /// 공유 ABI 규격(`40 * E` B, little-endian)으로 `ExpertSoA` 테이블을 직렬화한다.
    ///
    /// - `[0 .. 8*E)`: `streams: [u64; E]`
    /// - `[8*E .. 16*E)`: `s_row: [u64; E]`
    /// - `[16*E .. 24*E)`: `out_signs: [u64; E]`
    /// - `[24*E .. 32*E)`: `sign_in: [u64; E]`
    /// - `[32*E .. 36*E)`: `code_id: [u32; E]`
    /// - `[36*E .. 40*E)`: `unit: [f32; E]`
    pub fn pack_soa_table(&self) -> Vec<u8> {
        let e = self.num_experts;
        debug_assert_eq!(self.streams.len(), e);
        debug_assert_eq!(self.s_row.len(), e);
        debug_assert_eq!(self.out_signs.len(), e);
        debug_assert_eq!(self.sign_in.len(), e);
        debug_assert_eq!(self.code_id.len(), e);
        debug_assert_eq!(self.unit.len(), e);

        let mut buf = vec![0u8; 40 * e];
        let off_streams = 0;
        let off_s_row = 8 * e;
        let off_out_signs = 16 * e;
        let off_sign_in = 24 * e;
        let off_code_id = 32 * e;
        let off_unit = 36 * e;

        for i in 0..e {
            buf[off_streams + 8 * i..off_streams + 8 * (i + 1)]
                .copy_from_slice(&self.streams[i].to_le_bytes());
            buf[off_s_row + 8 * i..off_s_row + 8 * (i + 1)]
                .copy_from_slice(&self.s_row[i].to_le_bytes());
            buf[off_out_signs + 8 * i..off_out_signs + 8 * (i + 1)]
                .copy_from_slice(&self.out_signs[i].to_le_bytes());
            buf[off_sign_in + 8 * i..off_sign_in + 8 * (i + 1)]
                .copy_from_slice(&self.sign_in[i].to_le_bytes());
            buf[off_code_id + 4 * i..off_code_id + 4 * (i + 1)]
                .copy_from_slice(&self.code_id[i].to_le_bytes());
            buf[off_unit + 4 * i..off_unit + 4 * (i + 1)]
                .copy_from_slice(&self.unit[i].to_le_bytes());
        }
        buf
    }

    /// `ExpertSoA` 테이블을 GPU 버퍼에 업로드한다.
    pub fn upload_soa_table<'d>(
        &self,
        driver: &'d CudaDriver,
        stream: &CudaStream<'_>,
    ) -> Result<DeviceBuf<'d>, String> {
        let bytes = self.pack_soa_table();
        if bytes.is_empty() {
            return Err("FITQ2 ExpertSoA 테이블이 비어 있음(num_experts == 0)".into());
        }
        let dev = driver
            .mem_alloc(bytes.len())
            .map_err(|e| format!("FITQ2 ExpertSoA VRAM 할당 실패: {e}"))?;
        driver
            .memcpy_h2d_async(&dev, &bytes, stream)
            .map_err(|e| format!("FITQ2 ExpertSoA H2D 실패: {e}"))?;
        Ok(dev)
    }
}

// ---------------------------------------------------------------------------
// 호스트 상주 테이블 (제로카피 mmap → 0-alloc f32 행 역양자화)
// ---------------------------------------------------------------------------

/// 호스트 상주 테이블의 원소 인코딩 형식.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fitq2HostEncoding {
    ExactBf16,
    ExactF16,
    ExactF32,
    Int8Row,
}

/// 호스트 상주 테이블 1건의 메타데이터(PLE 128샤드, `embed_tokens` 등).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fitq2HostTable {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub encoding: Fitq2HostEncoding,
    pub bytes: u64,
}

impl Fitq2HostTable {
    fn from_meta(name: &str, meta: &Fitq2TensorMeta) -> Result<Self, String> {
        let (rows, cols) = match meta.shape.as_slice() {
            [r, c] => (
                usize::try_from(*r).map_err(|_| format!("{name}: rows 범위 초과"))?,
                usize::try_from(*c).map_err(|_| format!("{name}: cols 범위 초과"))?,
            ),
            [c] => (
                1usize,
                usize::try_from(*c).map_err(|_| format!("{name}: cols 범위 초과"))?,
            ),
            other => {
                return Err(format!(
                    "{name}: 호스트 테이블은 1D/2D shape만 지원(실제 {other:?})"
                ));
            }
        };
        let (encoding, bytes) = match &meta.storage {
            Fitq2Storage::Exact { dtype } => match dtype.as_str() {
                "BF16" => (Fitq2HostEncoding::ExactBf16, (rows * cols * 2) as u64),
                "F16" => (Fitq2HostEncoding::ExactF16, (rows * cols * 2) as u64),
                "F32" => (Fitq2HostEncoding::ExactF32, (rows * cols * 4) as u64),
                other => {
                    return Err(format!(
                        "{name}: 호스트 테이블 exact 미지원 dtype {other}"
                    ));
                }
            },
            Fitq2Storage::Int8Row => (
                Fitq2HostEncoding::Int8Row,
                (rows * 2 + rows * cols) as u64,
            ),
            other => {
                return Err(format!(
                    "{name}: 호스트 테이블은 exact(BF16/F16/F32) 또는 int8row만 지원(실제 {other:?})"
                ));
            }
        };
        Ok(Self {
            name: name.to_string(),
            rows,
            cols,
            encoding,
            bytes,
        })
    }
}

/// `Fitq2Pack`의 제로카피 `mmap` 슬라이스에서 0-alloc으로 행을 읽는 호스트 테이블 집합.
pub struct Fitq2HostTables {
    pack: Arc<Fitq2Pack>,
    tables: HashMap<String, Fitq2HostTable>,
}

impl Fitq2HostTables {
    /// `predicate(name, meta)`가 참인 `exact`/`int8row` 텐서를 호스트 테이블로 등록한다.
    pub fn from_pack(
        pack: Arc<Fitq2Pack>,
        predicate: impl Fn(&str, &Fitq2TensorMeta) -> bool,
    ) -> Result<Self, String> {
        let mut tables = HashMap::new();
        for (name, meta) in &pack.manifest().tensors {
            if !predicate(name.as_str(), meta) {
                continue;
            }
            let tbl = Fitq2HostTable::from_meta(name, meta)?;
            // 열기 시 파트 존재 여부 선검증
            match tbl.encoding {
                Fitq2HostEncoding::ExactBf16
                | Fitq2HostEncoding::ExactF16
                | Fitq2HostEncoding::ExactF32 => {
                    let data = pack
                        .part_bytes(name, "data")
                        .map_err(|e| format!("{name}.data 조회 실패: {e}"))?;
                    if data.len() as u64 != tbl.bytes {
                        return Err(format!(
                            "{name}.data 크기 불일치: {} != {}",
                            data.len(),
                            tbl.bytes
                        ));
                    }
                }
                Fitq2HostEncoding::Int8Row => {
                    let scale = pack
                        .part_bytes(name, "scale")
                        .map_err(|e| format!("{name}.scale 조회 실패: {e}"))?;
                    let u8s = pack
                        .part_bytes(name, "u8")
                        .map_err(|e| format!("{name}.u8 조회 실패: {e}"))?;
                    if scale.len() != tbl.rows * 2 || u8s.len() != tbl.rows * tbl.cols {
                        return Err(format!(
                            "{name}: int8row 파트 크기 불일치(scale={}, u8={})",
                            scale.len(),
                            u8s.len()
                        ));
                    }
                }
            }
            tables.insert(name.clone(), tbl);
        }
        Ok(Self { pack, tables })
    }

    /// 등록된 테이블 수.
    pub fn len(&self) -> usize {
        self.tables.len()
    }

    /// 등록된 테이블이 없는지 여부.
    pub fn is_empty(&self) -> bool {
        self.tables.is_empty()
    }

    /// 등록된 모든 호스트 테이블의 총 바이트.
    pub fn total_bytes(&self) -> u64 {
        self.tables.values().map(|t| t.bytes).sum()
    }

    /// 이름으로 테이블 메타 조회.
    pub fn table(&self, name: &str) -> Option<&Fitq2HostTable> {
        self.tables.get(name)
    }

    /// 내부 `Fitq2Pack` 참조.
    pub fn pack(&self) -> &Arc<Fitq2Pack> {
        &self.pack
    }

    /// 테이블 `name`의 단일 행 `row`를 제로카피 `mmap` 슬라이스에서 **0-alloc**으로 `dst`에 `f32` 역양자화한다.
    #[inline]
    pub fn read_row_f32(&self, name: &str, row: usize, dst: &mut [f32]) -> Result<(), String> {
        let tbl = self
            .tables
            .get(name)
            .ok_or_else(|| format!("FITQ2 호스트 테이블 누락: {name}"))?;
        self.read_table_row_f32(tbl, row, dst)
    }

    /// 이미 조회한 [`Fitq2HostTable`] 핸들로 단일 행 `row`를 **0-alloc**으로 `dst`에 역양자화한다.
    #[inline]
    pub fn read_table_row_f32(
        &self,
        tbl: &Fitq2HostTable,
        row: usize,
        dst: &mut [f32],
    ) -> Result<(), String> {
        if row >= tbl.rows {
            return Err(format!(
                "FITQ2 호스트 테이블 {} 행 범위 초과: {} >= {}",
                tbl.name, row, tbl.rows
            ));
        }
        if dst.len() < tbl.cols {
            return Err(format!(
                "FITQ2 호스트 테이블 {} 출력 버퍼 부족: {} < {}",
                tbl.name,
                dst.len(),
                tbl.cols
            ));
        }
        let out = &mut dst[..tbl.cols];
        match tbl.encoding {
            Fitq2HostEncoding::ExactBf16 => {
                let data = self
                    .pack
                    .part_bytes(&tbl.name, "data")
                    .map_err(|e| format!("{}.data 조회 실패: {e}", tbl.name))?;
                let off = row * tbl.cols * 2;
                let slice = &data[off..off + tbl.cols * 2];
                for (d, ch) in out.iter_mut().zip(slice.chunks_exact(2)) {
                    *d = bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
                }
            }
            Fitq2HostEncoding::ExactF16 => {
                let data = self
                    .pack
                    .part_bytes(&tbl.name, "data")
                    .map_err(|e| format!("{}.data 조회 실패: {e}", tbl.name))?;
                let off = row * tbl.cols * 2;
                let slice = &data[off..off + tbl.cols * 2];
                for (d, ch) in out.iter_mut().zip(slice.chunks_exact(2)) {
                    *d = f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
                }
            }
            Fitq2HostEncoding::ExactF32 => {
                let data = self
                    .pack
                    .part_bytes(&tbl.name, "data")
                    .map_err(|e| format!("{}.data 조회 실패: {e}", tbl.name))?;
                let off = row * tbl.cols * 4;
                let slice = &data[off..off + tbl.cols * 4];
                for (d, ch) in out.iter_mut().zip(slice.chunks_exact(4)) {
                    *d = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                }
            }
            Fitq2HostEncoding::Int8Row => {
                let scale_bytes = self
                    .pack
                    .part_bytes(&tbl.name, "scale")
                    .map_err(|e| format!("{}.scale 조회 실패: {e}", tbl.name))?;
                let u8_bytes = self
                    .pack
                    .part_bytes(&tbl.name, "u8")
                    .map_err(|e| format!("{}.u8 조회 실패: {e}", tbl.name))?;
                let s_off = row * 2;
                let scale = f16_to_f32(u16::from_le_bytes([
                    scale_bytes[s_off],
                    scale_bytes[s_off + 1],
                ]));
                let u_off = row * tbl.cols;
                let row_u8 = &u8_bytes[u_off..u_off + tbl.cols];
                for (d, &u) in out.iter_mut().zip(row_u8.iter()) {
                    *d = scale * ((u as i32 - 128) as f32);
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 그룹별 256B 정렬 슬랩 플래너 & 공용 GPU 아레나
// ---------------------------------------------------------------------------

/// 슬랩 내 단일 텐서 파트 배치 항목.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fitq2PartPlacement {
    pub tensor: String,
    pub part: String,
    pub offset: u64,
    pub nbytes: u64,
}

/// 그룹별 GPU 슬랩 배치 계획.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fitq2SlabPlan {
    pub group: String,
    pub total_bytes: u64,
    pub parts: Vec<Fitq2PartPlacement>,
}

/// 업로드 완료 후 슬랩 요약.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fitq2SlabSummary {
    pub group: String,
    pub base_ptr: u64,
    pub bytes: u64,
    pub part_count: usize,
}

/// `Fitq2Pack`에서 `predicate`를 통과한 텐서 파트들을 그룹별 256B 정렬 슬랩으로 계획한다.
///
/// 그룹 키는 샤드 메타의 `group`이 있으면 그것을 사용하고, 없으면 텐서의 `role`을 사용한다.
pub fn plan_gpu_slabs(
    pack: &Fitq2Pack,
    predicate: impl Fn(&str, &Fitq2TensorMeta) -> bool,
) -> Result<Vec<Fitq2SlabPlan>, String> {
    let manifest = pack.manifest();
    let mut grouped: BTreeMap<String, Vec<(&str, &str, u64)>> = BTreeMap::new();
    for (tname, meta) in &manifest.tensors {
        if !predicate(tname.as_str(), meta) {
            continue;
        }
        let group = manifest
            .shards
            .get(meta.shard)
            .and_then(|s| s.group.as_deref())
            .unwrap_or(meta.role.as_str())
            .to_string();
        let entry = grouped.entry(group).or_default();
        for pname in meta.parts.keys() {
            let bytes = pack
                .part_bytes(tname, pname)
                .map_err(|e| format!("FITQ2 파트 조회 실패 {tname}.{pname}: {e}"))?;
            entry.push((tname.as_str(), pname.as_str(), bytes.len() as u64));
        }
    }

    let mut plans = Vec::with_capacity(grouped.len());
    for (group, items) in grouped {
        let mut cursor = 0u64;
        let mut parts = Vec::with_capacity(items.len());
        for (tname, pname, nbytes) in items {
            let offset = align_up_u64(cursor, FITQ2_GPU_ALIGN)?;
            cursor = offset
                .checked_add(nbytes)
                .ok_or_else(|| format!("FITQ2 슬랩({group}) 오프셋 오버플로"))?;
            parts.push(Fitq2PartPlacement {
                tensor: tname.to_string(),
                part: pname.to_string(),
                offset,
                nbytes,
            });
        }
        let total_bytes = align_up_u64(cursor, FITQ2_GPU_ALIGN)?;
        if total_bytes > 0 {
            plans.push(Fitq2SlabPlan {
                group,
                total_bytes,
                parts,
            });
        }
    }
    Ok(plans)
}

/// GPU 포인터 맵과 메타데이터를 바탕으로 바인딩을 생성하는 순수 인덱스(CPU 단위 테스트 공용).
#[derive(Debug, Clone)]
pub struct Fitq2ArenaIndex {
    a8_block_size: Option<u64>,
    tensors: HashMap<String, Fitq2TensorMeta>,
    part_ptrs: HashMap<(String, String), u64>,
    slabs: Vec<Fitq2SlabSummary>,
    total_vram_bytes: u64,
}

impl Fitq2ArenaIndex {
    /// 슬랩 계획과 각 슬랩의 디바이스 기준 주소로 인덱스를 구축한다.
    pub fn build(
        pack: &Fitq2Pack,
        plans: &[Fitq2SlabPlan],
        slab_bases: &[u64],
    ) -> Result<Self, String> {
        if plans.len() != slab_bases.len() {
            return Err("FITQ2 슬랩 계획과 기준 주소 개수 불일치".into());
        }
        let mut part_ptrs = HashMap::new();
        let mut tensors = HashMap::new();
        let mut slabs = Vec::with_capacity(plans.len());
        let mut total_vram_bytes = 0u64;

        for (plan, &base) in plans.iter().zip(slab_bases.iter()) {
            if base == 0 || base % FITQ2_GPU_ALIGN != 0 {
                return Err(format!(
                    "FITQ2 슬랩({}) 기준 주소 0x{base:x}가 256B 정렬이 아님",
                    plan.group
                ));
            }
            for p in &plan.parts {
                let addr = base
                    .checked_add(p.offset)
                    .ok_or_else(|| "FITQ2 디바이스 주소 오버플로".to_string())?;
                part_ptrs.insert((p.tensor.clone(), p.part.clone()), addr);
                if !tensors.contains_key(&p.tensor) {
                    let meta = pack
                        .tensor(&p.tensor)
                        .ok_or_else(|| format!("FITQ2 텐서 메타 누락: {}", p.tensor))?;
                    tensors.insert(p.tensor.clone(), meta.clone());
                }
            }
            total_vram_bytes = total_vram_bytes
                .checked_add(plan.total_bytes)
                .ok_or_else(|| "FITQ2 총 VRAM 바이트 오버플로".to_string())?;
            slabs.push(Fitq2SlabSummary {
                group: plan.group.clone(),
                base_ptr: base,
                bytes: plan.total_bytes,
                part_count: plan.parts.len(),
            });
        }

        Ok(Self {
            a8_block_size: pack.manifest().a8_block_size,
            tensors,
            part_ptrs,
            slabs,
            total_vram_bytes,
        })
    }

    /// `(tensor, part)`의 GPU 디바이스 주소 조회.
    pub fn tensor_part_ptr(&self, name: &str, part: &str) -> Option<u64> {
        self.part_ptrs
            .get(&(name.to_string(), part.to_string()))
            .copied()
    }

    /// `packed` 또는 `plain8` 선형 텐서의 [`Fitq2ProjBinding`] 조회.
    pub fn proj_binding(&self, name: &str) -> Result<Fitq2ProjBinding, String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("FITQ2 GPU 아레나에 텐서 누락: {name}"))?;
        if meta.shape.len() != 2 {
            return Err(format!(
                "FITQ2 선형 텐서 shape 랭크 오류({name}): {:?}",
                meta.shape
            ));
        }
        let n = u32::try_from(meta.shape[0]).map_err(|_| format!("{name}: N u32 초과"))?;
        let k = u32::try_from(meta.shape[1]).map_err(|_| format!("{name}: K u32 초과"))?;

        let (code_id, unit, centre_s8, rot_in, rot_out, sign_in_name, primary_part) =
            match &meta.storage {
                Fitq2Storage::Packed {
                    code,
                    rot_in,
                    rot_out,
                    sign_in,
                    unit,
                    ..
                } => (
                    code.code_id(),
                    *unit,
                    code.centre_s8(),
                    u32::try_from(*rot_in).map_err(|_| format!("{name}: rot_in 초과"))?,
                    u32::try_from(*rot_out).map_err(|_| format!("{name}: rot_out 초과"))?,
                    sign_in.as_deref(),
                    "streams",
                ),
                Fitq2Storage::Plain8 {
                    rot_in,
                    rot_out,
                    sign_in,
                } => (
                    FQ2_CODE_PLAIN8,
                    1.0f32,
                    0.0f32,
                    u32::try_from(*rot_in).map_err(|_| format!("{name}: rot_in 초과"))?,
                    u32::try_from(*rot_out).map_err(|_| format!("{name}: rot_out 초과"))?,
                    sign_in.as_deref(),
                    "u8",
                ),
                other => {
                    return Err(format!(
                        "FITQ2 {name}: 선형(packed/plain8) 텐서가 아님({other:?})"
                    ));
                }
            };

        let streams = self
            .tensor_part_ptr(name, primary_part)
            .ok_or_else(|| format!("FITQ2 {name}.{primary_part} 디바이스 주소 누락"))?;
        let s_row = self
            .tensor_part_ptr(name, "s_row")
            .ok_or_else(|| format!("FITQ2 {name}.s_row 디바이스 주소 누락"))?;
        let out_signs = if rot_out > 1 {
            self.tensor_part_ptr(name, "out_signs")
                .ok_or_else(|| format!("FITQ2 {name}.out_signs 디바이스 주소 누락"))?
        } else {
            0
        };
        let sign_in = if rot_in > 1 {
            let sname = sign_in_name
                .ok_or_else(|| format!("FITQ2 {name}: rot_in>1인데 sign_in 누락"))?;
            self.tensor_part_ptr(sname, "bits")
                .ok_or_else(|| format!("FITQ2 {name}의 입력 부호 {sname}.bits 주소 누락"))?
        } else {
            0
        };
        let a8_block_size = resolve_a8_block_size(self.a8_block_size, rot_in, k);

        Ok(Fitq2ProjBinding {
            streams,
            s_row,
            out_signs,
            sign_in,
            n,
            k,
            code_id,
            unit,
            centre_s8,
            rot_in,
            rot_out,
            a8_block_size,
        })
    }

    /// `exact` 텐서 `data` 파트의 디바이스 주소 조회.
    pub fn exact_ptr(&self, name: &str) -> Result<u64, String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("FITQ2 GPU 아레나에 exact 텐서 누락: {name}"))?;
        if !matches!(meta.storage, Fitq2Storage::Exact { .. }) {
            return Err(format!("FITQ2 {name}: exact 텐서가 아님"));
        }
        self.tensor_part_ptr(name, "data")
            .ok_or_else(|| format!("FITQ2 {name}.data 디바이스 주소 누락"))
    }

    /// `format!("{prefix}{e}{suffix}")` (`e in 0..num_experts`) 전문가 집합을 [`Fitq2ExpertSet`]으로 수집한다.
    pub fn expert_set(
        &self,
        prefix: &str,
        num_experts: usize,
        suffix: &str,
    ) -> Result<Fitq2ExpertSet, String> {
        if num_experts == 0 {
            return Err("FITQ2 expert_set: num_experts는 1 이상이어야 함".into());
        }
        let mut streams = Vec::with_capacity(num_experts);
        let mut s_row = Vec::with_capacity(num_experts);
        let mut out_signs = Vec::with_capacity(num_experts);
        let mut sign_in = Vec::with_capacity(num_experts);
        let mut code_id = Vec::with_capacity(num_experts);
        let mut unit = Vec::with_capacity(num_experts);
        let (mut n, mut k, mut rot_in, mut rot_out, mut a8_block_size) = (0, 0, 0, 0, 0);

        for e in 0..num_experts {
            let name = format!("{prefix}{e}{suffix}");
            let b = self.proj_binding(&name)?;
            if e == 0 {
                n = b.n;
                k = b.k;
                rot_in = b.rot_in;
                rot_out = b.rot_out;
                a8_block_size = b.a8_block_size;
            } else if (b.n, b.k, b.rot_in, b.rot_out, b.a8_block_size)
                != (n, k, rot_in, rot_out, a8_block_size)
            {
                return Err(format!(
                    "FITQ2 expert_set({name}): shape/회전/a8_block_size가 전문가 0과 불일치"
                ));
            }
            streams.push(b.streams);
            s_row.push(b.s_row);
            out_signs.push(b.out_signs);
            sign_in.push(b.sign_in);
            code_id.push(b.code_id);
            unit.push(b.unit);
        }

        Ok(Fitq2ExpertSet {
            n,
            k,
            rot_in,
            rot_out,
            a8_block_size,
            num_experts,
            streams,
            s_row,
            out_signs,
            sign_in,
            code_id,
            unit,
        })
    }

    pub fn total_vram_bytes(&self) -> u64 {
        self.total_vram_bytes
    }

    pub fn slab_summaries(&self) -> &[Fitq2SlabSummary] {
        &self.slabs
    }

    pub fn part_count(&self) -> usize {
        self.part_ptrs.len()
    }
}

/// 엔진 공용 FITQ 2.0 GPU 가중치 아레나(그룹별 256B 정렬 슬랩 소유).
pub struct Fitq2GpuArena<'d> {
    _slabs: Vec<DeviceBuf<'d>>,
    index: Fitq2ArenaIndex,
}

impl<'d> Fitq2GpuArena<'d> {
    /// 지정한 CUDA 컨텍스트에서 `predicate`를 통과한 텐서 파트들을 그룹별 GPU 슬랩으로 고속 H2D 적재한다.
    pub fn load(
        driver: &'d CudaDriver,
        context: CUcontext,
        pack: &Fitq2Pack,
        predicate: impl Fn(&str, &Fitq2TensorMeta) -> bool,
    ) -> Result<Self, String> {
        if context.is_null() {
            return Err("FITQ2 GPU 적재 CUDA 컨텍스트 null".into());
        }
        driver
            .ctx_set_current(context)
            .map_err(|e| format!("FITQ2 컨텍스트 설정 실패: {e}"))?;
        Self::load_on_current_ctx(driver, pack, predicate)
    }

    /// 현재 스레드 CUDA 컨텍스트에 `predicate`를 통과한 텐서 파트들을 2중 Pinned 스테이징으로 고속 H2D 적재한다.
    pub fn load_on_current_ctx(
        driver: &'d CudaDriver,
        pack: &Fitq2Pack,
        predicate: impl Fn(&str, &Fitq2TensorMeta) -> bool,
    ) -> Result<Self, String> {
        let plans = plan_gpu_slabs(pack, predicate)?;
        if plans.is_empty() {
            return Err("FITQ2 GPU 아레나에 적재할 텐서 파트가 없음".into());
        }

        let max_slab = plans.iter().map(|p| p.total_bytes).max().unwrap_or(0) as usize;
        let staging_cap = max_slab.min(STAGING_CHUNK_BYTES).max(FITQ2_GPU_ALIGN as usize);

        let stream = driver
            .stream_create(CU_STREAM_NON_BLOCKING)
            .map_err(|e| format!("FITQ2 H2D 스트림 생성 실패: {e}"))?;
        let mut staging = [
            driver
                .mem_host_alloc(staging_cap)
                .map_err(|e| format!("FITQ2 Pinned 스테이징[0] 할당 실패: {e}"))?,
            driver
                .mem_host_alloc(staging_cap)
                .map_err(|e| format!("FITQ2 Pinned 스테이징[1] 할당 실패: {e}"))?,
        ];
        let events = [
            driver
                .event_create(0)
                .map_err(|e| format!("FITQ2 이벤트[0] 생성 실패: {e}"))?,
            driver
                .event_create(0)
                .map_err(|e| format!("FITQ2 이벤트[1] 생성 실패: {e}"))?,
        ];

        let mut bufs = Vec::with_capacity(plans.len());
        let mut bases = Vec::with_capacity(plans.len());
        let mut submit_idx = 0usize;

        for plan in &plans {
            let slab_size = usize::try_from(plan.total_bytes)
                .map_err(|_| format!("FITQ2 슬랩({}) 크기 usize 초과", plan.group))?;
            let dev_buf = driver.mem_alloc(slab_size).map_err(|e| {
                format!(
                    "FITQ2 슬랩({}) {} B VRAM 할당 실패: {e}",
                    plan.group, slab_size
                )
            })?;
            let base = dev_buf.as_raw();

            // 2중 Pinned 스테이징 버퍼에 256B 정렬 패딩을 포함해 연속 배칭 후 비동기 H2D 전송.
            let mut batch_start_off: Option<u64> = None;
            let mut batch_len: usize = 0;

            let flush_batch = |buf_slot: usize,
                               start_off: u64,
                               len: usize,
                               staging_arr: &[crate::driver::PinnedBuf<'d>; 2],
                               submit: &mut usize|
             -> Result<(), String> {
                if len == 0 {
                    return Ok(());
                }
                driver
                    .memcpy_h2d_async_at(
                        base + start_off,
                        &staging_arr[buf_slot].as_slice()[..len],
                        &stream,
                    )
                    .map_err(|e| format!("FITQ2 슬랩({}) H2D 실패: {e}", plan.group))?;
                events[buf_slot]
                    .record(&stream)
                    .map_err(|e| format!("FITQ2 이벤트 기록 실패: {e}"))?;
                *submit += 1;
                Ok(())
            };

            let prepare_slot = |submit: usize| -> Result<usize, String> {
                let slot = submit % 2;
                if submit >= 2 {
                    events[slot]
                        .synchronize()
                        .map_err(|e| format!("FITQ2 스테이징 동기화 실패: {e}"))?;
                }
                Ok(slot)
            };

            let mut cur_slot = prepare_slot(submit_idx)?;

            for p in &plan.parts {
                let src = pack
                    .part_bytes(&p.tensor, &p.part)
                    .map_err(|e| format!("FITQ2 파트 조회 실패 {}.{}: {e}", p.tensor, p.part))?;
                if src.len() as u64 != p.nbytes {
                    return Err(format!(
                        "FITQ2 파트 길이 불일치 {}.{}: {} != {}",
                        p.tensor,
                        p.part,
                        src.len(),
                        p.nbytes
                    ));
                }
                if src.is_empty() {
                    continue;
                }

                // 현재 배치에 붙일 수 있는지 확인(패딩 포함)
                let can_append = if let Some(bstart) = batch_start_off {
                    let end_off = p.offset + p.nbytes;
                    end_off >= bstart && (end_off - bstart) as usize <= staging_cap
                } else {
                    src.len() <= staging_cap
                };

                if can_append {
                    let bstart = match batch_start_off {
                        Some(s) => s,
                        None => {
                            batch_start_off = Some(p.offset);
                            batch_len = 0;
                            p.offset
                        }
                    };
                    let rel = (p.offset - bstart) as usize;
                    let dst_slice = staging[cur_slot].as_mut_slice();
                    if rel > batch_len {
                        dst_slice[batch_len..rel].fill(0);
                    }
                    dst_slice[rel..rel + src.len()].copy_from_slice(src);
                    batch_len = rel + src.len();
                    continue;
                }

                // 기존 배치가 있으면 먼저 전송
                if let Some(bstart) = batch_start_off.take() {
                    flush_batch(cur_slot, bstart, batch_len, &staging, &mut submit_idx)?;
                    batch_len = 0;
                    cur_slot = prepare_slot(submit_idx)?;
                }

                if src.len() <= staging_cap {
                    staging[cur_slot].as_mut_slice()[..src.len()].copy_from_slice(src);
                    batch_start_off = Some(p.offset);
                    batch_len = src.len();
                } else {
                    // 단일 파트가 스테이징 버퍼보다 큰 경우 청크 스트리밍 전송
                    let mut done = 0usize;
                    while done < src.len() {
                        let chunk = staging_cap.min(src.len() - done);
                        staging[cur_slot].as_mut_slice()[..chunk]
                            .copy_from_slice(&src[done..done + chunk]);
                        flush_batch(
                            cur_slot,
                            p.offset + done as u64,
                            chunk,
                            &staging,
                            &mut submit_idx,
                        )?;
                        done += chunk;
                        if done < src.len() {
                            cur_slot = prepare_slot(submit_idx)?;
                        }
                    }
                    cur_slot = prepare_slot(submit_idx)?;
                }
            }

            if let Some(bstart) = batch_start_off.take() {
                flush_batch(cur_slot, bstart, batch_len, &staging, &mut submit_idx)?;
            }

            bases.push(base);
            bufs.push(dev_buf);
        }

        stream
            .synchronize()
            .map_err(|e| format!("FITQ2 H2D 최종 동기화 실패: {e}"))?;
        drop(staging);

        let index = Fitq2ArenaIndex::build(pack, &plans, &bases)?;
        Ok(Self {
            _slabs: bufs,
            index,
        })
    }

    /// `(name, part)`의 GPU 디바이스 주소 조회.
    pub fn tensor_part_ptr(&self, name: &str, part: &str) -> Option<u64> {
        self.index.tensor_part_ptr(name, part)
    }

    /// 선형 투영(`packed` / `plain8`) 바인딩 조회.
    pub fn proj_binding(&self, name: &str) -> Result<Fitq2ProjBinding, String> {
        self.index.proj_binding(name)
    }

    /// `exact` 텐서의 디바이스 주소 조회.
    pub fn exact_ptr(&self, name: &str) -> Result<u64, String> {
        self.index.exact_ptr(name)
    }

    /// MoE 전문가 집합(`format!("{prefix}{e}{suffix}")`, `e in 0..num_experts`) 조회.
    pub fn expert_set(
        &self,
        prefix: &str,
        num_experts: usize,
        suffix: &str,
    ) -> Result<Fitq2ExpertSet, String> {
        self.index.expert_set(prefix, num_experts, suffix)
    }

    /// 적재된 총 GPU VRAM 바이트(256B 정렬 슬랩 합).
    pub fn total_vram_bytes(&self) -> u64 {
        self.index.total_vram_bytes()
    }

    /// 할당된 GPU 슬랩 개수.
    pub fn slab_count(&self) -> usize {
        self._slabs.len()
    }

    /// 적재된 텐서 파트 총 개수.
    pub fn part_count(&self) -> usize {
        self.index.part_count()
    }

    /// 슬랩별 요약 정보.
    pub fn slab_summaries(&self) -> &[Fitq2SlabSummary] {
        self.index.slab_summaries()
    }
}

// ---------------------------------------------------------------------------
// 단위 테스트 (GPU 없이 전 경로 검증)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use ds_core::fitq2_pack::{
        compute_weights_sha256, FQ2_CODE_FQ0P5, FQ2_CODE_FQ4, FQ2_CODE_FQ5, FQ2_CODE_FQ6,
    };
    use serde_json::{json, Map, Value};
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use crate::ops_ref::{f32_to_bf16_rne, f32_to_f16_rne};

    fn temp_dir(tag: &str) -> PathBuf {
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "ds86_fitq2_weights_test_{}_{}_{tag}",
            std::process::id(),
            ns
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn build_safetensors_bytes(tensors: &[(&str, &str, Vec<u64>, Vec<u8>)]) -> (Vec<u8>, u64) {
        let mut header = Map::new();
        header.insert(
            "__metadata__".to_string(),
            json!({
                "format": "fitq",
                "version": "2.0",
                "tile_order": "input_major",
                "manifest": "fitq_manifest.json"
            }),
        );
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = data.len() as u64;
            data.extend_from_slice(bytes);
            let end = data.len() as u64;
            header.insert(
                (*name).to_string(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end]
                }),
            );
        }
        let base = serde_json::to_vec(&Value::Object(header)).unwrap();
        let pad = (256 - ((8 + base.len()) % 256)) % 256;
        let mut header_bytes = base;
        header_bytes.extend(std::iter::repeat(b' ').take(pad));
        let header_len = header_bytes.len() as u64;
        let data_offset = 8 + header_len;
        let mut file = Vec::new();
        file.extend_from_slice(&header_len.to_le_bytes());
        file.extend_from_slice(&header_bytes);
        file.extend_from_slice(&data);
        (file, data_offset)
    }

    fn build_test_fitq2_pack() -> Arc<Fitq2Pack> {
        let dir = temp_dir("pack");

        // Shard 0 (group: "core"): attention q_proj (fq4, rot_in=128, rot_out=16), lm_head (plain8), norm (exact BF16), sign_in
        let q_streams = vec![0u8; 8 * 1 * 32 * 4]; // [K/16=8, N/16=1, W=32] -> N=16, K=128
        let q_srow = vec![0u8; 16 * 4];
        let q_out_signs = vec![0u8; 4];
        let sign_in_bits = vec![0u8; 4 * 4]; // 128 bits = 4 u32
        let p8_u8 = vec![128u8; 16 * 128];
        let p8_srow = vec![0u8; 16 * 4];
        let norm_bf16 = vec![0u8; 16 * 2];

        let (sh0, off0) = build_safetensors_bytes(&[
            ("q.streams", "U32", vec![8, 1, 32], q_streams),
            ("q.s_row", "F32", vec![16], q_srow),
            ("q.out_signs", "U32", vec![1], q_out_signs),
            ("L0.in.signs", "U32", vec![4], sign_in_bits),
            ("head.q", "U8", vec![16, 128], p8_u8),
            ("head.s_row", "F32", vec![16], p8_srow),
            ("L0.norm", "BF16", vec![16], norm_bf16),
        ]);

        // Shard 1 (group: "experts"): 3 experts with mixed codes (fq0p5, fq5, fq6)
        let e0_streams = vec![0u8; 8 * 1 * 4 * 4]; // fq0p5: W=4
        let e1_streams = vec![0u8; 8 * 1 * 40 * 4]; // fq5: W=40
        let e2_streams = vec![0u8; 8 * 1 * 48 * 4]; // fq6: W=48
        let (sh1, off1) = build_safetensors_bytes(&[
            ("e0.streams", "U32", vec![8, 1, 4], e0_streams),
            ("e0.s_row", "F32", vec![16], vec![0u8; 64]),
            ("e1.streams", "U32", vec![8, 1, 40], e1_streams),
            ("e1.s_row", "F32", vec![16], vec![0u8; 64]),
            ("e2.streams", "U32", vec![8, 1, 48], e2_streams),
            ("e2.s_row", "F32", vec![16], vec![0u8; 64]),
        ]);

        // Shard 2 (group: "tables"): host tables (BF16 exact embed, F16 exact, F32 exact, int8row PLE)
        let bf16_vals = [1.5f32, -2.0, 0.25, 3.0, -0.5, 4.0]; // 2 rows x 3 cols
        let mut bf16_bytes = Vec::new();
        for &v in &bf16_vals {
            bf16_bytes.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
        }
        let f16_vals = [0.5f32, -1.25, 2.0, -3.5]; // 2 rows x 2 cols
        let mut f16_bytes = Vec::new();
        for &v in &f16_vals {
            f16_bytes.extend_from_slice(&f32_to_f16_rne(v).to_le_bytes());
        }
        let f32_vals = [1.25f32, -0.75, 42.0, -10.5]; // 2 rows x 2 cols
        let mut f32_bytes = Vec::new();
        for &v in &f32_vals {
            f32_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut i8_scales = Vec::new();
        i8_scales.extend_from_slice(&f32_to_f16_rne(0.25).to_le_bytes());
        i8_scales.extend_from_slice(&f32_to_f16_rne(0.5).to_le_bytes());
        let i8_q = vec![128u8, 132, 124, 130, 126, 128]; // 2 rows x 3 cols

        let (sh2, off2) = build_safetensors_bytes(&[
            ("embed", "BF16", vec![2, 3], bf16_bytes),
            ("tbl_f16", "F16", vec![2, 2], f16_bytes),
            ("tbl_f32", "F32", vec![2, 2], f32_bytes),
            ("ple.scales", "F16", vec![2], i8_scales),
            ("ple.q", "U8", vec![2, 3], i8_q),
        ]);

        std::fs::write(dir.join("sh0.safetensors"), &sh0).unwrap();
        std::fs::write(dir.join("sh1.safetensors"), &sh1).unwrap();
        std::fs::write(dir.join("sh2.safetensors"), &sh2).unwrap();

        let mut tensors = Map::new();
        tensors.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            json!({
                "kind": "packed", "layer": 0, "role": "attn", "shape": [16, 128], "shard": 0,
                "parts": {"streams": "q.streams", "s_row": "q.s_row", "out_signs": "q.out_signs"},
                "code": "fq4", "effort": "1x", "rot_in": 128, "rot_out": 16,
                "sign_in": "L0.in", "tile_order": "input_major", "unit": 0.12019884f64
            }),
        );
        tensors.insert(
            "L0.in".to_string(),
            json!({
                "kind": "signs", "layer": 0, "role": "signs", "shape": [128], "shard": 0,
                "parts": {"bits": "L0.in.signs"}, "block": 128, "n": 128
            }),
        );
        tensors.insert(
            "lm_head.weight".to_string(),
            json!({
                "kind": "plain8", "layer": -1, "role": "head", "shape": [16, 128], "shard": 0,
                "parts": {"u8": "head.q", "s_row": "head.s_row"},
                "rot_in": 1, "rot_out": 1, "sign_in": null
            }),
        );
        tensors.insert(
            "model.layers.0.input_layernorm.weight".to_string(),
            json!({
                "kind": "exact", "layer": 0, "role": "norm", "shape": [16], "shard": 0,
                "parts": {"data": "L0.norm"}, "dtype": "BF16"
            }),
        );

        let exp_specs = [
            (0, "fq0p5", 0.75292885f64, "e0.streams", "e0.s_row"),
            (1, "fq5", 0.03301749f64, "e1.streams", "e1.s_row"),
            (2, "fq6", 0.03549775f64, "e2.streams", "e2.s_row"),
        ];
        for (idx, code, unit, st, sr) in exp_specs {
            tensors.insert(
                format!("model.layers.0.mlp.experts.{idx}.gate_up_proj.weight"),
                json!({
                    "kind": "packed", "layer": 0, "role": "experts", "shape": [16, 128], "shard": 1,
                    "parts": {"streams": st, "s_row": sr},
                    "code": code, "effort": "1x", "rot_in": 128, "rot_out": 1,
                    "sign_in": "L0.in", "tile_order": "input_major", "unit": unit
                }),
            );
        }

        tensors.insert(
            "model.embed_tokens.weight".to_string(),
            json!({
                "kind": "exact", "layer": -1, "role": "table", "shape": [2, 3], "shard": 2,
                "parts": {"data": "embed"}, "dtype": "BF16"
            }),
        );
        tensors.insert(
            "tbl_f16".to_string(),
            json!({
                "kind": "exact", "layer": -1, "role": "table", "shape": [2, 2], "shard": 2,
                "parts": {"data": "tbl_f16"}, "dtype": "F16"
            }),
        );
        tensors.insert(
            "tbl_f32".to_string(),
            json!({
                "kind": "exact", "layer": -1, "role": "table", "shape": [2, 2], "shard": 2,
                "parts": {"data": "tbl_f32"}, "dtype": "F32"
            }),
        );
        tensors.insert(
            "ple.shard_0.weight".to_string(),
            json!({
                "kind": "int8row", "layer": 1, "role": "table", "shape": [2, 3], "shard": 2,
                "parts": {"scale": "ple.scales", "u8": "ple.q"}
            }),
        );

        let mut tensor_sha = BTreeMap::new();
        for name in tensors.keys() {
            tensor_sha.insert(name.clone(), "0".repeat(64));
        }
        let weights_sha = compute_weights_sha256(&tensors, &tensor_sha).unwrap();
        let manifest = json!({
            "format": "FITQ",
            "version": 2,
            "tile_order": "input_major",
            "meta": {
                "snapshot": "2.0",
                "names": {
                    "embedding": "model.embed_tokens",
                    "experts": "model.layers",
                    "head": "lm_head",
                    "layers": "model.layers"
                },
                "partial": null,
                "a8_block_size": 128,
                "shards": [
                    {"file": "sh0.safetensors", "bytes": sh0.len() as u64, "data_offset": off0, "sha256": "0".repeat(64), "group": "core"},
                    {"file": "sh1.safetensors", "bytes": sh1.len() as u64, "data_offset": off1, "sha256": "0".repeat(64), "group": "experts"},
                    {"file": "sh2.safetensors", "bytes": sh2.len() as u64, "data_offset": off2, "sha256": "0".repeat(64), "group": "tables"}
                ],
                "tensor_sha256": Value::Object(tensor_sha.into_iter().map(|(k, v)| (k, Value::String(v))).collect()),
                "weights_sha256": weights_sha,
                "signature": "0".repeat(64)
            },
            "tensors": Value::Object(tensors)
        });
        std::fs::write(
            dir.join("fitq_manifest.json"),
            serde_json::to_string(&manifest).unwrap(),
        )
        .unwrap();
        Arc::new(Fitq2Pack::open(&dir).unwrap())
    }

    #[test]
    fn pack_soa_table_matches_shared_abi_layout() {
        let set = Fitq2ExpertSet {
            n: 1024,
            k: 2048,
            rot_in: 128,
            rot_out: 1,
            a8_block_size: 128,
            num_experts: 3,
            streams: vec![0x1000, 0x2000, 0x3000],
            s_row: vec![0x4000, 0x5000, 0x6000],
            out_signs: vec![0, 0x7000, 0],
            sign_in: vec![0x8000, 0x8000, 0x8000],
            code_id: vec![FQ2_CODE_FQ0P5, FQ2_CODE_FQ5, FQ2_CODE_PLAIN8],
            unit: vec![0.75292885, 0.03301749, 1.0],
        };
        let bytes = set.pack_soa_table();
        assert_eq!(bytes.len(), 40 * 3);
        assert!(set.sign_in_shared());

        let rd_u64 = |off: usize| u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
        let rd_u32 = |off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        let rd_f32 = |off: usize| f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());

        for e in 0..3 {
            assert_eq!(rd_u64(8 * e), set.streams[e]);
            assert_eq!(rd_u64(24 + 8 * e), set.s_row[e]);
            assert_eq!(rd_u64(48 + 8 * e), set.out_signs[e]);
            assert_eq!(rd_u64(72 + 8 * e), set.sign_in[e]);
            assert_eq!(rd_u32(96 + 4 * e), set.code_id[e]);
            assert_eq!(rd_f32(108 + 4 * e).to_bits(), set.unit[e].to_bits());
        }

        // 단일 binding 조회 시 centre_s8 검증
        assert_eq!(set.binding(0).unwrap().centre_s8, 1.5);
        assert_eq!(set.binding(1).unwrap().centre_s8, 114.5 - 128.0);
        assert_eq!(set.binding(2).unwrap().centre_s8, 0.0);
        assert!(set.binding(3).is_none());
    }

    #[test]
    fn slab_plan_alignment_arena_index_bindings_and_experts() {
        let pack = build_test_fitq2_pack();
        let plans = plan_gpu_slabs(&pack, |_, m| m.role != "table" && m.role != "vision").unwrap();
        assert_eq!(plans.len(), 2);
        assert_eq!(plans[0].group, "core");
        assert_eq!(plans[1].group, "experts");
        for plan in &plans {
            assert_eq!(plan.total_bytes % FITQ2_GPU_ALIGN, 0);
            for p in &plan.parts {
                assert_eq!(p.offset % FITQ2_GPU_ALIGN, 0);
            }
        }

        let bases = [0x1_0000_0000u64, 0x2_0000_0000u64];
        let index = Fitq2ArenaIndex::build(&pack, &plans, &bases).unwrap();

        // packed q_proj 검증
        let q = index
            .proj_binding("model.layers.0.self_attn.q_proj.weight")
            .unwrap();
        assert_eq!(q.code_id, FQ2_CODE_FQ4);
        assert_eq!(q.n, 16);
        assert_eq!(q.k, 128);
        assert_eq!(q.rot_in, 128);
        assert_eq!(q.rot_out, 16);
        assert_eq!(q.centre_s8, 28.5);
        assert_eq!(q.a8_block_size, 128);
        assert_eq!(q.streams % FITQ2_GPU_ALIGN, 0);
        assert_eq!(q.s_row % FITQ2_GPU_ALIGN, 0);
        assert_ne!(q.out_signs, 0);
        assert_eq!(q.sign_in, index.tensor_part_ptr("L0.in", "bits").unwrap());

        // plain8 lm_head 검증 (rot_in=1 → a8_block_size=0, centre_s8=0.0, unit=1.0)
        let head = index.proj_binding("lm_head.weight").unwrap();
        assert_eq!(head.code_id, FQ2_CODE_PLAIN8);
        assert_eq!(head.unit, 1.0);
        assert_eq!(head.centre_s8, 0.0);
        assert_eq!(head.a8_block_size, 0);
        assert_eq!(head.sign_in, 0);
        assert_eq!(head.out_signs, 0);

        // exact norm 검증
        let norm_ptr = index
            .exact_ptr("model.layers.0.input_layernorm.weight")
            .unwrap();
        assert_eq!(norm_ptr % FITQ2_GPU_ALIGN, 0);
        assert!(index.exact_ptr("lm_head.weight").is_err());

        // table 텐서는 필터 제외됨
        assert!(index.tensor_part_ptr("model.embed_tokens.weight", "data").is_none());

        // MoE expert_set 검증
        let eset = index
            .expert_set("model.layers.0.mlp.experts.", 3, ".gate_up_proj.weight")
            .unwrap();
        assert_eq!(eset.num_experts, 3);
        assert_eq!(eset.code_id, vec![FQ2_CODE_FQ0P5, FQ2_CODE_FQ5, FQ2_CODE_FQ6]);
        assert!(eset.sign_in_shared());
        assert_eq!(eset.pack_soa_table().len(), 120);
    }

    #[test]
    fn host_tables_zero_alloc_read_row_f32() {
        let pack = build_test_fitq2_pack();
        let host = Fitq2HostTables::from_pack(pack, |_, m| m.role == "table").unwrap();
        assert_eq!(host.len(), 4);

        let mut buf3 = [0.0f32; 3];
        host.read_row_f32("model.embed_tokens.weight", 0, &mut buf3)
            .unwrap();
        assert_eq!(buf3, [1.5, -2.0, 0.25]);
        host.read_row_f32("model.embed_tokens.weight", 1, &mut buf3)
            .unwrap();
        assert_eq!(buf3, [3.0, -0.5, 4.0]);

        let mut buf2 = [0.0f32; 2];
        host.read_row_f32("tbl_f16", 1, &mut buf2).unwrap();
        assert_eq!(buf2, [2.0, -3.5]);

        host.read_row_f32("tbl_f32", 0, &mut buf2).unwrap();
        assert_eq!(buf2, [1.25, -0.75]);

        // int8row: row 0 scale=0.25, u=[128,132,124] -> [0.0, 1.0, -1.0]
        //          row 1 scale=0.5,  u=[130,126,128] -> [1.0, -1.0, 0.0]
        host.read_row_f32("ple.shard_0.weight", 0, &mut buf3)
            .unwrap();
        assert_eq!(buf3, [0.0, 1.0, -1.0]);
        host.read_row_f32("ple.shard_0.weight", 1, &mut buf3)
            .unwrap();
        assert_eq!(buf3, [1.0, -1.0, 0.0]);

        // 경계 검증
        assert!(host.read_row_f32("ple.shard_0.weight", 2, &mut buf3).is_err());
        assert!(host.read_row_f32("ple.shard_0.weight", 0, &mut buf2).is_err());
    }
}
