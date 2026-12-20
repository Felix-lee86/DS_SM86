//! Phase 1-13: Nano 95B Pageable RAM 오프로드 전문가용 CPU MXFP4 GEMV.
//!
//! - MXFP4 가중치: 32원소 E2M1(4bit) + 그룹당 1바이트 E8M0 지수.
//! - x86_64에서는 런타임에 AVX2+FMA를 감지해 벡터 경로를 사용하고,
//!   미지원 CPU에서는 안전한 스칼라 경로로 폴백한다.
//! - [`CpuMoeExecutor`]는 MTP 검증처럼 여러 토큰이 같은 전문가를 호출할 때
//!   전문가 ID별로 묶어 가중치 행렬을 1회만 읽는 배치 GEMV를 실행한다.

use std::collections::BTreeMap;

use crate::error::{EngineError, Result};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub const MXFP4_GROUP_SIZE: usize = 32;
pub const CPU_MOE_DEFAULT_MAX_THREADS: usize = 8;

/// E2M1 4bit 코드 → f32 표(상위 비트가 부호, 하위 3비트가 크기).
pub const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

#[cfg(target_arch = "x86_64")]
const E2M1_MAG_LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// E8M0 지수 바이트(바이어스 127)를 f32 스케일로 변환한다. `0xFF`는 NaN.
pub fn e8m0_to_f32(exp: u8) -> f32 {
    if exp == 0xFF {
        return f32::NAN;
    }
    if exp == 0 {
        // 2^-127은 f32 최소 정규수(2^-126)보다 작은 서브노말이다.
        return f32::from_bits(0x0040_0000);
    }
    f32::from_bits(u32::from(exp) << 23)
}

fn assert_mxfp4_row_layout(packed: &[u8], scales: &[u8], k: usize) {
    assert!(
        k > 0 && k % MXFP4_GROUP_SIZE == 0,
        "MXFP4 행 길이는 32의 양의 배수여야 한다: k={k}"
    );
    assert_eq!(packed.len(), k / 2, "MXFP4 packed 길이 불일치");
    assert_eq!(
        scales.len(),
        k / MXFP4_GROUP_SIZE,
        "MXFP4 scales 길이 불일치"
    );
}

/// 현재 CPU에서 AVX2+FMA 경로를 사용할 수 있는지 반환한다.
pub fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// 단일 MXFP4 행(32원소 그룹 단위)과 FP32 활성 벡터의 내적.
pub fn mxfp4_dot_row(packed: &[u8], scales: &[u8], x: &[f32]) -> f32 {
    assert_mxfp4_row_layout(packed, scales, x.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: 런타임에 AVX2+FMA 지원을 확인했다.
        return unsafe { dot_row_avx2_inner(packed, scales, x) };
    }
    mxfp4_dot_row_scalar(packed, scales, x)
}

/// `mxfp4_dot_row`의 스칼라 참조 구현.
pub fn mxfp4_dot_row_scalar(packed: &[u8], scales: &[u8], x: &[f32]) -> f32 {
    assert_mxfp4_row_layout(packed, scales, x.len());
    let groups = x.len() / MXFP4_GROUP_SIZE;
    let mut acc = 0.0_f32;
    for g in 0..groups {
        let scale = e8m0_to_f32(scales[g]);
        let p = &packed[g * 16..g * 16 + 16];
        let xg = &x[g * 32..g * 32 + 32];
        for i in 0..16 {
            let byte = p[i];
            let low = E2M1_LUT[usize::from(byte & 0x0f)];
            let high = E2M1_LUT[usize::from(byte >> 4)];
            acc = (low * scale).mul_add(xg[2 * i], acc);
            acc = (high * scale).mul_add(xg[2 * i + 1], acc);
        }
    }
    acc
}

/// `mxfp4_dot_row`의 AVX2+FMA 구현(호출 전 기능 지원 확인 필요).
#[cfg(target_arch = "x86_64")]
pub fn mxfp4_dot_row_avx2(packed: &[u8], scales: &[u8], x: &[f32]) -> f32 {
    assert!(has_avx2_fma(), "AVX2+FMA를 지원하지 않는 CPU");
    assert_mxfp4_row_layout(packed, scales, x.len());
    // SAFETY: 호출자가 AVX2+FMA 지원을 확인했고 레이아웃도 검증했다.
    unsafe { dot_row_avx2_inner(packed, scales, x) }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn decode_e2m1_8(codes: __m256i, lut: __m256) -> __m256 {
    let mag = _mm256_and_si256(codes, _mm256_set1_epi32(7));
    let vals = _mm256_permutevar8x32_ps(lut, mag);
    let sign = _mm256_slli_epi32::<28>(_mm256_and_si256(codes, _mm256_set1_epi32(8)));
    _mm256_xor_ps(vals, _mm256_castsi256_ps(sign))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let sum128 = _mm_add_ps(lo, hi);
    let hi64 = _mm_movehl_ps(sum128, sum128);
    let sum64 = _mm_add_ps(sum128, hi64);
    let shuf = _mm_shuffle_ps::<0x01>(sum64, sum64);
    _mm_cvtss_f32(_mm_add_ss(sum64, shuf))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_row_avx2_inner(packed: &[u8], scales: &[u8], x: &[f32]) -> f32 {
    let groups = x.len() / MXFP4_GROUP_SIZE;
    let lut = _mm256_loadu_ps(E2M1_MAG_LUT.as_ptr());
    let mask0f = _mm_set1_epi8(0x0f);
    let mut acc = _mm256_setzero_ps();

    for g in 0..groups {
        let v = _mm_loadu_si128(packed.as_ptr().add(g * 16) as *const __m128i);
        let lo = _mm_and_si128(v, mask0f);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(v), mask0f);
        let c_lo = _mm_unpacklo_epi8(lo, hi);
        let c_hi = _mm_unpackhi_epi8(lo, hi);
        let scale = _mm256_set1_ps(e8m0_to_f32(*scales.get_unchecked(g)));
        let xp = x.as_ptr().add(g * 32);
        let chunks = [
            _mm256_cvtepu8_epi32(c_lo),
            _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(c_lo)),
            _mm256_cvtepu8_epi32(c_hi),
            _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(c_hi)),
        ];
        for (chunk_idx, codes) in chunks.into_iter().enumerate() {
            let w = _mm256_mul_ps(decode_e2m1_8(codes, lut), scale);
            let xv = _mm256_loadu_ps(xp.add(chunk_idx * 8));
            acc = _mm256_fmadd_ps(w, xv, acc);
        }
    }
    hsum256_ps(acc)
}

/// MXFP4 행렬 뷰(행 우선: `packed [rows, cols/2]`, `scales [rows, cols/32]`).
#[derive(Debug, Clone, Copy)]
pub struct Mxfp4Matrix<'a> {
    pub rows: usize,
    pub cols: usize,
    pub packed: &'a [u8],
    pub scales: &'a [u8],
}

impl<'a> Mxfp4Matrix<'a> {
    /// 레이아웃을 검증하며 행렬 뷰를 만든다.
    pub fn new(rows: usize, cols: usize, packed: &'a [u8], scales: &'a [u8]) -> Self {
        let m = Self {
            rows,
            cols,
            packed,
            scales,
        };
        m.validate();
        m
    }

    /// 레이아웃 불변식을 검증한다.
    pub fn validate(&self) {
        assert!(
            self.cols > 0 && self.cols % MXFP4_GROUP_SIZE == 0,
            "MXFP4 행렬 cols는 32의 양의 배수여야 한다: cols={}",
            self.cols
        );
        let packed_len = self
            .rows
            .checked_mul(self.cols / 2)
            .expect("MXFP4 packed 길이 오버플로");
        let scales_len = self
            .rows
            .checked_mul(self.cols / MXFP4_GROUP_SIZE)
            .expect("MXFP4 scales 길이 오버플로");
        assert_eq!(
            self.packed.len(),
            packed_len,
            "MXFP4 packed 길이는 rows * cols/2 여야 한다"
        );
        assert_eq!(
            self.scales.len(),
            scales_len,
            "MXFP4 scales 길이는 rows * cols/32 여야 한다"
        );
    }

    /// 행 1개의 내적.
    pub fn dot_row(&self, row: usize, x: &[f32]) -> f32 {
        self.validate();
        assert!(row < self.rows, "행 인덱스 범위 초과: row={row} rows={}", self.rows);
        let packed_row = self.cols / 2;
        let scale_row = self.cols / MXFP4_GROUP_SIZE;
        let p = &self.packed[row * packed_row..(row + 1) * packed_row];
        let s = &self.scales[row * scale_row..(row + 1) * scale_row];
        mxfp4_dot_row(p, s, x)
    }

    /// 여러 토큰에 대한 배치 GEMV(반환 형상 `[tokens.len(), rows]`).
    /// 각 행 가중치는 토큰 수와 무관하게 1회만 읽는다.
    pub fn gemv_batch(&self, tokens: &[&[f32]]) -> Vec<f32> {
        self.validate();
        for token in tokens {
            assert_eq!(
                token.len(),
                self.cols,
                "토큰 활성 길이는 cols와 같아야 한다: {} != {}",
                token.len(),
                self.cols
            );
        }
        if tokens.is_empty() || self.rows == 0 {
            return vec![0.0_f32; tokens.len() * self.rows];
        }
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            // SAFETY: 런타임에 AVX2+FMA 지원을 확인했고 레이아웃을 검증했다.
            return unsafe { gemv_batch_avx2_inner(self, tokens) };
        }
        self.gemv_batch_scalar(tokens)
    }

    /// `gemv_batch`의 스칼라 참조 구현.
    pub fn gemv_batch_scalar(&self, tokens: &[&[f32]]) -> Vec<f32> {
        self.validate();
        let m = tokens.len();
        for token in tokens {
            assert_eq!(
                token.len(),
                self.cols,
                "토큰 활성 길이는 cols와 같아야 한다: {} != {}",
                token.len(),
                self.cols
            );
        }
        let rows = self.rows;
        let cols = self.cols;
        let groups = cols / MXFP4_GROUP_SIZE;
        let packed_row = cols / 2;
        let mut out = vec![0.0_f32; m * rows];
        let mut accs = vec![0.0_f32; m];
        for row in 0..rows {
            accs.fill(0.0);
            let p_row = &self.packed[row * packed_row..(row + 1) * packed_row];
            let s_row = &self.scales[row * groups..(row + 1) * groups];
            for g in 0..groups {
                let scale = e8m0_to_f32(s_row[g]);
                let p = &p_row[g * 16..g * 16 + 16];
                for i in 0..16 {
                    let byte = p[i];
                    let w0 = E2M1_LUT[usize::from(byte & 0x0f)] * scale;
                    let w1 = E2M1_LUT[usize::from(byte >> 4)] * scale;
                    let off = g * 32 + 2 * i;
                    for (t, token) in tokens.iter().enumerate() {
                        accs[t] = w0.mul_add(token[off], accs[t]);
                        accs[t] = w1.mul_add(token[off + 1], accs[t]);
                    }
                }
            }
            for (t, acc) in accs.iter().enumerate() {
                out[t * rows + row] = *acc;
            }
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_batch_avx2_inner(matrix: &Mxfp4Matrix<'_>, tokens: &[&[f32]]) -> Vec<f32> {
    let m = tokens.len();
    let rows = matrix.rows;
    let cols = matrix.cols;
    let groups = cols / MXFP4_GROUP_SIZE;
    let packed_row = cols / 2;
    let mut out = vec![0.0_f32; m * rows];
    let mut accs: Vec<__m256> = vec![_mm256_setzero_ps(); m];
    let lut = _mm256_loadu_ps(E2M1_MAG_LUT.as_ptr());
    let mask0f = _mm_set1_epi8(0x0f);
    let x_ptrs: Vec<*const f32> = tokens.iter().map(|t| t.as_ptr()).collect();

    for row in 0..rows {
        for acc in accs.iter_mut() {
            *acc = _mm256_setzero_ps();
        }
        let p_row = matrix.packed.as_ptr().add(row * packed_row);
        let s_row = matrix.scales.as_ptr().add(row * groups);
        for g in 0..groups {
            let v = _mm_loadu_si128(p_row.add(g * 16) as *const __m128i);
            let lo = _mm_and_si128(v, mask0f);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(v), mask0f);
            let c_lo = _mm_unpacklo_epi8(lo, hi);
            let c_hi = _mm_unpackhi_epi8(lo, hi);
            let scale = _mm256_set1_ps(e8m0_to_f32(*s_row.add(g)));
            let chunks = [
                _mm256_cvtepu8_epi32(c_lo),
                _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(c_lo)),
                _mm256_cvtepu8_epi32(c_hi),
                _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(c_hi)),
            ];
            for (chunk_idx, codes) in chunks.into_iter().enumerate() {
                let w = _mm256_mul_ps(decode_e2m1_8(codes, lut), scale);
                let x_off = g * 32 + chunk_idx * 8;
                for (t, xp) in x_ptrs.iter().enumerate() {
                    let xv = _mm256_loadu_ps(xp.add(x_off));
                    accs[t] = _mm256_fmadd_ps(w, xv, accs[t]);
                }
            }
        }
        for (t, acc) in accs.iter().enumerate() {
            out[t * rows + row] = hsum256_ps(*acc);
        }
    }
    out
}

/// 토큰 1개가 전문가 1명을 호출한 라우팅 요청.
#[derive(Debug, Clone, Copy)]
pub struct MoeExpertRequest<'a> {
    pub token_index: usize,
    pub expert_id: u32,
    pub x: &'a [f32],
}

/// 요청 1건에 대응하는 배치 GEMV 출력.
#[derive(Debug, Clone, PartialEq)]
pub struct MoeBatchOutput {
    pub token_index: usize,
    pub expert_id: u32,
    pub values: Vec<f32>,
}

/// 배치 실행 결과. `expert_batches`는 실제로 실행한 고유 전문가 묶음 수다.
#[derive(Debug, Clone, PartialEq)]
pub struct MoeBatchResult {
    pub outputs: Vec<MoeBatchOutput>,
    pub expert_batches: usize,
}

/// 전문가별 배치 병렬 CPU MXFP4 GEMV 실행기.
#[derive(Debug, Clone)]
pub struct CpuMoeExecutor {
    max_threads: usize,
}

impl Default for CpuMoeExecutor {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuMoeExecutor {
    pub fn new() -> Self {
        Self::with_max_threads(CPU_MOE_DEFAULT_MAX_THREADS)
    }

    pub fn with_max_threads(max_threads: usize) -> Self {
        Self {
            max_threads: max_threads.max(1),
        }
    }

    pub fn max_threads(&self) -> usize {
        self.max_threads
    }

    /// 요청을 전문가 ID별로 묶어 가중치를 1회만 읽는 배치 GEMV를 실행한다.
    pub fn execute(
        &self,
        experts: &[Mxfp4Matrix<'_>],
        requests: &[MoeExpertRequest<'_>],
    ) -> Result<MoeBatchResult> {
        if requests.is_empty() {
            return Ok(MoeBatchResult {
                outputs: Vec::new(),
                expert_batches: 0,
            });
        }

        let mut by_expert: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (i, req) in requests.iter().enumerate() {
            let matrix = experts.get(req.expert_id as usize).ok_or_else(|| {
                EngineError::InvalidConfig(format!(
                    "CPU MoE 전문가 ID {} 범위 초과(전문가 {}명)",
                    req.expert_id,
                    experts.len()
                ))
            })?;
            matrix.validate();
            if req.x.len() != matrix.cols {
                return Err(EngineError::InvalidConfig(format!(
                    "CPU MoE 활성 길이 불일치: 토큰 {} 전문가 {} x={} cols={}",
                    req.token_index,
                    req.expert_id,
                    req.x.len(),
                    matrix.cols
                )));
            }
            by_expert.entry(req.expert_id).or_default().push(i);
        }

        let groups: Vec<ExpertGroup<'_, '_>> = by_expert
            .into_iter()
            .map(|(expert_id, indices)| {
                let matrix = experts[expert_id as usize];
                let requests = indices
                    .into_iter()
                    .map(|ri| (ri, requests[ri].x))
                    .collect();
                ExpertGroup { matrix, requests }
            })
            .collect();
        let expert_batches = groups.len();
        let workers = self.max_threads.min(expert_batches).max(1);
        let mut collected: Vec<(usize, Vec<f32>)> = Vec::with_capacity(requests.len());

        if workers == 1 {
            for group in &groups {
                collected.extend(run_expert_group(group));
            }
        } else {
            let chunk_size = expert_batches.div_ceil(workers);
            let parts: Vec<Vec<(usize, Vec<f32>)>> = std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for chunk in groups.chunks(chunk_size) {
                    handles.push(scope.spawn(move || {
                        let mut local = Vec::new();
                        for group in chunk {
                            local.extend(run_expert_group(group));
                        }
                        local
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("CPU MoE 워커 스레드 패닉"))
                    .collect()
            });
            for part in parts {
                collected.extend(part);
            }
        }

        let mut slots: Vec<Option<Vec<f32>>> = (0..requests.len()).map(|_| None).collect();
        for (request_index, values) in collected {
            slots[request_index] = Some(values);
        }
        let outputs = requests
            .iter()
            .enumerate()
            .map(|(i, req)| MoeBatchOutput {
                token_index: req.token_index,
                expert_id: req.expert_id,
                values: slots[i].take().expect("CPU MoE 출력 누락"),
            })
            .collect();
        Ok(MoeBatchResult {
            outputs,
            expert_batches,
        })
    }
}

struct ExpertGroup<'w, 'x> {
    matrix: Mxfp4Matrix<'w>,
    requests: Vec<(usize, &'x [f32])>,
}

fn run_expert_group(group: &ExpertGroup<'_, '_>) -> Vec<(usize, Vec<f32>)> {
    let tokens: Vec<&[f32]> = group.requests.iter().map(|(_, x)| *x).collect();
    let flat = group.matrix.gemv_batch(&tokens);
    let rows = group.matrix.rows;
    group
        .requests
        .iter()
        .enumerate()
        .map(|(i, (request_index, _))| {
            let start = i * rows;
            (*request_index, flat[start..start + rows].to_vec())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const E2M1_MAG_SPEC: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

    struct Lcg(u64);

    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) as u32
        }

        fn next_f32(&mut self) -> f32 {
            (self.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0
        }

        fn bytes(&mut self, n: usize) -> Vec<u8> {
            (0..n).map(|_| self.next_u32() as u8).collect()
        }

        fn f32s(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| self.next_f32()).collect()
        }

        fn scales(&mut self, n: usize) -> Vec<u8> {
            (0..n).map(|_| 124 + (self.next_u32() % 7) as u8).collect()
        }
    }

    /// 테스트 전용 독립 E2M1 디코더(프로덕션 LUT와 분리).
    fn decode_nibble_ref(code: u8) -> f32 {
        let mag = E2M1_MAG_SPEC[(code & 0x7) as usize];
        if code & 0x8 != 0 {
            -mag
        } else {
            mag
        }
    }

    fn naive_dot_f64(packed: &[u8], scales: &[u8], x: &[f32]) -> f64 {
        let groups = x.len() / MXFP4_GROUP_SIZE;
        let mut acc = 0.0_f64;
        for g in 0..groups {
            let scale = f64::powi(2.0, i32::from(scales[g]) - 127);
            for i in 0..16 {
                let byte = packed[g * 16 + i];
                let low = byte & 0x0f;
                let high = byte >> 4;
                acc += f64::from(decode_nibble_ref(low))
                    * scale
                    * f64::from(x[g * 32 + 2 * i]);
                acc += f64::from(decode_nibble_ref(high))
                    * scale
                    * f64::from(x[g * 32 + 2 * i + 1]);
            }
        }
        acc
    }

    fn rel_err(got: &[f32], want: &[f32]) -> f32 {
        assert_eq!(got.len(), want.len());
        let mut worst = 0.0_f32;
        for (&g, &w) in got.iter().zip(want) {
            let denom = w.abs().max(1e-3);
            worst = worst.max((g - w).abs() / denom);
        }
        worst
    }

    fn rel_err_scalar(got: f32, want: f32) -> f32 {
        (got - want).abs() / want.abs().max(1e-3)
    }

    fn make_matrix<'a>(
        rows: usize,
        cols: usize,
        packed: &'a mut Vec<u8>,
        scales: &'a mut Vec<u8>,
        rng: &mut Lcg,
    ) -> Mxfp4Matrix<'a> {
        *packed = rng.bytes(rows * (cols / 2));
        *scales = rng.scales(rows * (cols / MXFP4_GROUP_SIZE));
        Mxfp4Matrix::new(rows, cols, packed, scales)
    }

    #[test]
    fn e2m1_lut_and_e8m0_scales_are_exact() {
        for code in 0..16u8 {
            let want = decode_nibble_ref(code);
            let got = E2M1_LUT[usize::from(code)];
            assert_eq!(got.to_bits(), want.to_bits(), "E2M1 code {code:#x}");
        }
        assert_eq!(e8m0_to_f32(127).to_bits(), 1.0_f32.to_bits());
        assert_eq!(e8m0_to_f32(128).to_bits(), 2.0_f32.to_bits());
        assert_eq!(e8m0_to_f32(126).to_bits(), 0.5_f32.to_bits());
        assert_eq!(e8m0_to_f32(0).to_bits(), f32::from_bits(0x0040_0000).to_bits());
        assert!(e8m0_to_f32(255).is_nan());
    }

    #[test]
    fn avx2_dot_row_matches_scalar_reference() {
        let mut rng = Lcg::new(0xA11CE);
        let k = 256;
        let packed = rng.bytes(k / 2);
        let scales = rng.scales(k / MXFP4_GROUP_SIZE);
        let x = rng.f32s(k);

        let scalar = mxfp4_dot_row_scalar(&packed, &scales, &x);
        let naive = naive_dot_f64(&packed, &scales, &x) as f32;
        assert!(
            rel_err_scalar(scalar, naive) < 1e-5,
            "스칼라 vs FP64 참조 오차 초과: scalar={scalar} naive={naive}"
        );

        let auto = mxfp4_dot_row(&packed, &scales, &x);
        assert!(
            rel_err_scalar(auto, scalar) < 1e-5,
            "자동 분기 vs 스칼라 오차 초과: auto={auto} scalar={scalar}"
        );

        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2_fma() {
                let avx2 = mxfp4_dot_row_avx2(&packed, &scales, &x);
                assert!(
                    rel_err_scalar(avx2, scalar) < 1e-5,
                    "AVX2 vs 스칼라 오차 초과: avx2={avx2} scalar={scalar}"
                );
            }
        }
    }

    #[test]
    fn gemv_batch_matches_scalar_and_reads_rows_once() {
        let mut rng = Lcg::new(0xBEEF);
        let (rows, cols, tokens_n) = (3, 128, 4);
        let mut packed = Vec::new();
        let mut scales = Vec::new();
        let matrix = make_matrix(rows, cols, &mut packed, &mut scales, &mut rng);
        let token_data: Vec<Vec<f32>> = (0..tokens_n).map(|_| rng.f32s(cols)).collect();
        let token_refs: Vec<&[f32]> = token_data.iter().map(Vec::as_slice).collect();

        let got = matrix.gemv_batch(&token_refs);
        let want = matrix.gemv_batch_scalar(&token_refs);
        assert_eq!(got.len(), tokens_n * rows);
        assert!(
            rel_err(&got, &want) < 1e-5,
            "배치 GEMV vs 스칼라 오차 초과: {}",
            rel_err(&got, &want)
        );

        for (t, token) in token_data.iter().enumerate() {
            for row in 0..rows {
                let p = &matrix.packed[row * (cols / 2)..(row + 1) * (cols / 2)];
                let s = &matrix.scales
                    [row * (cols / MXFP4_GROUP_SIZE)..(row + 1) * (cols / MXFP4_GROUP_SIZE)];
                let want_row = mxfp4_dot_row_scalar(p, s, token);
                let got_row = got[t * rows + row];
                assert!(
                    rel_err_scalar(got_row, want_row) < 1e-5,
                    "토큰 {t} 행 {row}: got={got_row} want={want_row}"
                );
            }
        }
    }

    #[test]
    fn executor_merges_duplicate_expert_requests_by_id() {
        let mut rng = Lcg::new(0xC0FFEE);
        let (rows, cols) = (2, 64);

        let mut packed0 = Vec::new();
        let mut scales0 = Vec::new();
        let mut packed1 = Vec::new();
        let mut scales1 = Vec::new();
        let matrix0 = make_matrix(rows, cols, &mut packed0, &mut scales0, &mut rng);
        let matrix1 = make_matrix(rows, cols, &mut packed1, &mut scales1, &mut rng);
        let experts = [matrix0, matrix1];

        let token_data: Vec<Vec<f32>> = (0..4).map(|_| rng.f32s(cols)).collect();
        // 같은 전문가(1)를 3개 토큰이 호출하고, 전문가 1명을 전문가(0)가 호출한다.
        let requests = [
            MoeExpertRequest {
                token_index: 0,
                expert_id: 1,
                x: &token_data[0],
            },
            MoeExpertRequest {
                token_index: 1,
                expert_id: 1,
                x: &token_data[1],
            },
            MoeExpertRequest {
                token_index: 2,
                expert_id: 0,
                x: &token_data[2],
            },
            MoeExpertRequest {
                token_index: 3,
                expert_id: 1,
                x: &token_data[3],
            },
        ];

        let executor = CpuMoeExecutor::with_max_threads(4);
        let result = executor.execute(&experts, &requests).unwrap();
        assert_eq!(
            result.expert_batches, 2,
            "중복 전문가 요청 4건이 고유 전문가 2묶음으로 병합되어야 함"
        );
        assert_eq!(result.outputs.len(), requests.len());

        for (req, out) in requests.iter().zip(&result.outputs) {
            assert_eq!(out.token_index, req.token_index);
            assert_eq!(out.expert_id, req.expert_id);
            let matrix = &experts[req.expert_id as usize];
            let mut expected = Vec::with_capacity(rows);
            for row in 0..rows {
                let p = &matrix.packed[row * (cols / 2)..(row + 1) * (cols / 2)];
                let s = &matrix.scales
                    [row * (cols / MXFP4_GROUP_SIZE)..(row + 1) * (cols / MXFP4_GROUP_SIZE)];
                expected.push(mxfp4_dot_row_scalar(p, s, req.x));
            }
            assert!(
                rel_err(&out.values, &expected) < 1e-5,
                "요청 토큰 {} 전문가 {} 오차 초과",
                req.token_index,
                req.expert_id
            );
        }

        let seq = CpuMoeExecutor::with_max_threads(1)
            .execute(&experts, &requests)
            .unwrap();
        assert_eq!(seq.expert_batches, 2);
        assert_eq!(seq.outputs, result.outputs);
    }

    #[test]
    fn executor_rejects_missing_expert_or_bad_activation() {
        let mut rng = Lcg::new(7);
        let mut packed = Vec::new();
        let mut scales = Vec::new();
        let matrix = make_matrix(1, 32, &mut packed, &mut scales, &mut rng);
        let experts = [matrix];
        let x = vec![0.0_f32; 32];
        let executor = CpuMoeExecutor::new();

        let missing = executor.execute(
            &experts,
            &[MoeExpertRequest {
                token_index: 0,
                expert_id: 9,
                x: &x,
            }],
        );
        assert!(missing.is_err());

        let bad_len = executor.execute(
            &experts,
            &[MoeExpertRequest {
                token_index: 0,
                expert_id: 0,
                x: &x[..16],
            }],
        );
        assert!(bad_len.is_err());
    }
}
