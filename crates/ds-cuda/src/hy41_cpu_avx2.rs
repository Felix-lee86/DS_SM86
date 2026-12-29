//! Hy4.1-flash 물리 코어 CPU AVX2/FMA 전문가 엔진 — Rust FFI 래퍼 + Lock-Free 스레드풀.
//!
//! 설계: `docs/DESIGN_HY41.md` Phase 2 (Zero-Copy FITQ 2.0 + Pinned Doorbell).
//!
//! - [`Hy41Avx2Tensor`]: `crates/ds-cuda/csrc/hy41_avx2.c`의 C ABI 구조체(제로카피 스트림/스케일/부호).
//! - [`Hy41CpuExpertPool`]: 물리 코어 수(`DS_HY41_CPU_THREADS`, 기본 물리 코어 수(`hy41_hw_profile`)) 만큼의
//!   전용 워커 스레드가 **전문가 단위(barrier 0회)** 로 Cold 전문가를 처리하는 Lock-Free 풀.
//!   세대 카운터(`AtomicU32` doorbell) + `fetch_add(1)` 작업 분배 + 전문가 인덱스 순 합산.
//! - [`Hy41DoorbellSlot`]: GPU Pinned Doorbell 연동용 공유 슬롯 레이아웃(`seq`/`done_seq` 플래그).
//!
//! C 오브젝트는 `crates/ds-cuda/csrc/hy41_avx2.c`를 `-O3 -mavx2 -mfma -mf16c`로 컴파일해 링크한다.

use crate::driver::{CudaDriver, PinnedBuf};
use std::collections::BTreeSet;
use std::ffi::c_void;
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// 은닉 차원.
pub const HY41_HIDDEN: usize = 3072;
/// LatentMoE 중간 차원.
pub const HY41_INTER: usize = 1536;
/// A8 block-128 블록 수(`1536 / 128`).
pub const HY41_A8_BLOCKS: usize = 12;
/// 배치 최대 토큰 수(AR=1 + DFly Spec `M<=16`).
pub const HY41_MAX_M: usize = 16;
/// 스레드 상한(명시 env·자동 모두). 기본값은 HT를 제외한 물리 코어 수다(Phase 0 실측: HT 24 < 물리 12).
pub const HY41_MAX_THREADS: usize = 64;

/// CPU 고속 포맷 Q6_0 g32(6.5 bpw, 회전 도메인 재패킹; `streams`가 고속 행 버퍼를 가리킨다).
pub const HY41_CODE_Q6G32: u32 = 16;
/// CPU 고속 포맷 Q5_0 g32(5.5 bpw).
pub const HY41_CODE_Q5G32: u32 = 17;
/// CPU 초고속 포맷 Q4_0 g32(4.5 bpw, `[f16 d][16B nibbles]`; 3.05bpw 원본 2.5/3.0 bpw 전용).
pub const HY41_CODE_Q4G32: u32 = 18;

/// C ABI `Hy41Avx2Tensor`와 동일 레이아웃.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Hy41Avx2Tensor {
    /// FITQ 2.0 code id `0..=15` (`15 = plain8`).
    pub code_id: u32,
    /// 출력 행 `N` (gate_up=3072, down=1536).
    pub n: u32,
    /// 입력 열 `K` (128 배수; 1536).
    pub k: u32,
    /// 코드별 역양자화 `unit`(FP32).
    pub unit: f32,
    /// packed: `[K/16, N/16, W]` u32 타일 스트림(mmap 제로카피) / plain8: `[N,K]` u8.
    pub streams: *const c_void,
    /// 행별 스케일 `s_row[N]` (FP32, mmap 제로카피).
    pub s_row: *const f32,
    /// 출력 회전이 없으면 null, 그 외에는 출력 부호 `out_signs` (`ceil(N/32)` u32, 비트 1 = -1).
    pub out_signs: *const u32,
    /// `down` 입력 부호 `sign_in` (`ceil(K/32)` u32); gate_up에서는 미사용(`null` 가능).
    pub sign_in: *const u32,
}

// 호출자가 유효 수명/포인터를 보장하는 C ABI 설명자(제로카피 mmap/핀 메모리)라 스레드 간 공유를 허용한다.
unsafe impl Send for Hy41Avx2Tensor {}
unsafe impl Sync for Hy41Avx2Tensor {}

impl Hy41Avx2Tensor {
    /// FITQ 2.0 packed(`0..=14`) 또는 `plain8`(`15`) 텐서 설명자 생성.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        code_id: u32,
        n: u32,
        k: u32,
        unit: f32,
        streams: *const c_void,
        s_row: *const f32,
        out_signs: *const u32,
        sign_in: *const u32,
    ) -> Self {
        Self {
            code_id,
            n,
            k,
            unit,
            streams,
            s_row,
            out_signs,
            sign_in,
        }
    }

    /// Hy4.1 전문가 투영 계약(`N/K` 배수, code 범위, 필수 포인터)을 검증한다.
    pub fn validate(&self, label: &str) -> Result<(), String> {
        if self.code_id > HY41_CODE_Q4G32 {
            return Err(format!(
                "{label}: code_id {} 범위 초과(0..=18)",
                self.code_id
            ));
        }
        if self.code_id >= HY41_CODE_Q6G32 && fast_row_bytes(self.code_id, self.k as usize) == 0 {
            return Err(format!("{label}: 고속 포맷 k={} 미지원(<=1536, 128 배수)", self.k));
        }
        if self.n == 0 || self.n % 16 != 0 {
            return Err(format!("{label}: n={}가 16의 양의 배수가 아님", self.n));
        }
        if self.k == 0 || self.k % 128 != 0 {
            return Err(format!("{label}: k={}가 128의 양의 배수가 아님", self.k));
        }
        if self.streams.is_null() {
            return Err(format!("{label}: streams 포인터가 null"));
        }
        if self.s_row.is_null() {
            return Err(format!("{label}: s_row 포인터가 null"));
        }
        Ok(())
    }
}

extern "C" {
    /// `m`(1..=16) 토큰 배치에 필요한 스크래치 바이트 수.
    pub fn hy41_avx2_scratch_bytes(m: i32) -> usize;
    /// FITQ 2.0 타일 1개(256 q)를 `fitq2_sm86.cuh` `tile_row<C>`/`load_row_t` 바이트 그대로 디코드한다.
    pub fn hy41_avx2_decode_tile(code_id: u32, words: *const u32, out: *mut u8);
    /// 단일 전문가 전체 파이프라인(gate_up → mid → down → router weight 기록).
    pub fn hy41_avx2_run_expert_batch(
        gate_up: *const Hy41Avx2Tensor,
        down: *const Hy41Avx2Tensor,
        x_i8: *const i8,
        scale_a: *const f32,
        sum_a: *const i32,
        m_tokens: i32,
        router_w: *const f32,
        y_exp: *mut f32,
        scratch: *mut c_void,
    );
    /// `miss < num_threads` 행-분할 Stage 1: 128-블록(`blk=0..11`) 단위 `gate_up → SwiGLU → A8`.
    pub fn hy41_avx2_run_expert_stage1_blk(
        gate_up: *const Hy41Avx2Tensor,
        down: *const Hy41Avx2Tensor,
        x_i8: *const i8,
        scale_a: *const f32,
        sum_a: *const i32,
        m_tokens: i32,
        blk: i32,
        a_dn: *mut i8,
        sc_dn: *mut f32,
        sum_dn: *mut i32,
    );
    /// `miss < num_threads` 행-분할 Stage 2: 128-블록(`blk=0..11`) 단위 `down → 역-FWHT128 → 가중 출력`.
    pub fn hy41_avx2_run_expert_stage2_blk(
        down: *const Hy41Avx2Tensor,
        a_dn: *const i8,
        sc_dn: *const f32,
        sum_dn: *const i32,
        m_tokens: i32,
        router_w: *const f32,
        blk: i32,
        y_exp: *mut f32,
    );
}

extern "C" {
    /// 고속 포맷(code 16/17) 행 1개 바이트 수(미지원이면 0).
    fn hy41_fast_row_bytes(code: u32, k: u32) -> usize;
    /// FITQ2 텐서(code 0..=14) → Q6_0/Q5_0 g32 변환. 반환: 손실(폴백) 그룹 수, 오류 -1.
    fn hy41_avx2_fast_convert(src: *const Hy41Avx2Tensor, code: u32, dst: *mut u8) -> i64;
}

/// 고속 포맷 행 바이트 수(`k=1536`: Q6 1248 B, Q5 1056 B). 미지원 조합은 0.
pub fn fast_row_bytes(code: u32, k: usize) -> usize {
    match u32::try_from(k) {
        Ok(k) => unsafe { hy41_fast_row_bytes(code, k) },
        Err(_) => 0,
    }
}

/// 전문가 1개(gate_up `[3072,1536]` + down `[1536,1536]`)의 고속 포맷 바이트 수.
pub fn fast_expert_bytes(code: u32) -> usize {
    fast_row_bytes(code, HY41_INTER) * (HY41_HIDDEN + HY41_INTER)
}

/// FITQ2 텐서를 고속 포맷으로 1회 변환한다(FITQ2 디코드·centre를 그룹 스케일에 흡수).
/// 반환: 손실 폴백 그룹 수(0이면 원본과 동일 격자 = 무손실).
/// # Safety
/// `src`의 스트림 포인터는 FITQ2 레이아웃으로 끝까지 읽을 수 있어야 한다.
pub unsafe fn fast_convert(src: &Hy41Avx2Tensor, code: u32, dst: &mut [u8]) -> Result<u64, String> {
    let need = fast_row_bytes(code, src.k as usize) * src.n as usize;
    if need == 0 || dst.len() < need || src.code_id > 14 {
        return Err(format!(
            "fast_convert: code {}→{code} 또는 버퍼 {} < {need} 오류",
            src.code_id,
            dst.len()
        ));
    }
    let r = unsafe { hy41_avx2_fast_convert(src, code, dst.as_mut_ptr()) };
    u64::try_from(r).map_err(|_| "fast_convert: C 변환 실패".to_string())
}

/// FITQ2 텐서 설명자를 고속 행 버퍼를 가리키는 설명자로 바꾼다(s_row/unit/부호는 공유).
pub fn fast_tensor(src: &Hy41Avx2Tensor, code: u32, rows: *const u8) -> Hy41Avx2Tensor {
    Hy41Avx2Tensor {
        code_id: code,
        streams: rows.cast(),
        ..*src
    }
}

/// CPU 스크래치 바이트 수(안전 래퍼).
pub fn scratch_bytes(m: usize) -> usize {
    let mm = m.clamp(1, HY41_MAX_M) as i32;
    unsafe { hy41_avx2_scratch_bytes(mm) }
}

/// Fitq2 2.0 타일 디코드 안전 래퍼(참조: `kernels/sm86/fitq2_sm86.cuh`).
pub fn decode_tile(code_id: u32, words: &[u32]) -> Result<[u8; 256], String> {
    if code_id > 15 {
        return Err(format!("decode_tile: code_id {code_id} 범위 초과"));
    }
    if words.len()
        != [4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48, 64][code_id as usize]
        || !avx2_available()
    {
        return Err("decode_tile: 타일 길이 또는 CPU 명령어 오류".into());
    }
    let mut out = [0u8; 256];
    unsafe {
        hy41_avx2_decode_tile(code_id, words.as_ptr(), out.as_mut_ptr());
    }
    Ok(out)
}

/// 단일 전문가 배치를 동기 실행한다.
/// # Safety
/// 두 투영의 포인터는 호출 종료까지 명시한 크기와 정렬로 읽을 수 있어야 한다.
#[allow(clippy::too_many_arguments)]
pub unsafe fn run_expert_batch(
    gate_up: &Hy41Avx2Tensor,
    down: &Hy41Avx2Tensor,
    x_i8: &[i8],
    scale_a: &[f32],
    sum_a: &[i32],
    m_tokens: usize,
    router_w: &[f32],
    y_exp: &mut [f32],
    scratch: &mut [u8],
) -> Result<(), String> {
    if !(1..=HY41_MAX_M).contains(&m_tokens) {
        return Err(format!(
            "run_expert_batch: m_tokens {m_tokens} 범위 초과(1..=16)"
        ));
    }
    if !avx2_available() {
        return Err("AVX2/FMA/F16C 미지원".into());
    }
    gate_up.validate("gate_up")?;
    down.validate("down")?;
    if gate_up.n as usize != HY41_HIDDEN || gate_up.k as usize != HY41_INTER {
        return Err(format!(
            "run_expert_batch: gate_up shape [{},{}] != [{HY41_HIDDEN},{HY41_INTER}]",
            gate_up.n, gate_up.k
        ));
    }
    if down.n as usize != HY41_INTER || down.k as usize != HY41_INTER {
        return Err(format!(
            "run_expert_batch: down shape [{},{}] != [{HY41_INTER},{HY41_INTER}]",
            down.n, down.k
        ));
    }
    if x_i8.len() != m_tokens * HY41_INTER {
        return Err(format!(
            "run_expert_batch: x_i8 길이 {} != {}",
            x_i8.len(),
            m_tokens * HY41_INTER
        ));
    }
    if scale_a.len() != m_tokens * HY41_A8_BLOCKS || sum_a.len() != m_tokens * HY41_A8_BLOCKS {
        return Err("run_expert_batch: scale_a/sum_a 길이 불일치".into());
    }
    if router_w.len() < m_tokens {
        return Err(format!(
            "run_expert_batch: router_w 길이 {} < {m_tokens}",
            router_w.len()
        ));
    }
    if y_exp.len() != m_tokens * HY41_INTER {
        return Err(format!(
            "run_expert_batch: y_exp 길이 {} != {}",
            y_exp.len(),
            m_tokens * HY41_INTER
        ));
    }
    let need = scratch_bytes(m_tokens);
    if scratch.len() < need {
        return Err(format!(
            "run_expert_batch: scratch {}B < 필요 {need}B",
            scratch.len()
        ));
    }
    unsafe {
        hy41_avx2_run_expert_batch(
            gate_up,
            down,
            x_i8.as_ptr(),
            scale_a.as_ptr(),
            sum_a.as_ptr(),
            m_tokens as i32,
            router_w.as_ptr(),
            y_exp.as_mut_ptr(),
            scratch.as_mut_ptr() as *mut c_void,
        );
    }
    Ok(())
}

/// 전문가 1개 = `gate_up` + `down` 가중치 + 토큰별 라우터 가중치(공유배치).
#[derive(Clone, Copy, Debug)]
pub struct ColdExpertJob {
    /// `gate_up[3072,1536]` (shared `sign_in`은 GPU가 입력 회전 시 적용).
    pub gate_up: Hy41Avx2Tensor,
    /// `down[1536,1536]` (`sign_in`/`out_signs`는 전문가별).
    pub down: Hy41Avx2Tensor,
    /// 토큰별 라우터 가중치(비활성 토큰은 0.0).
    pub router_w: [f32; HY41_MAX_M],
}

unsafe impl Send for ColdExpertJob {}
unsafe impl Sync for ColdExpertJob {}

impl ColdExpertJob {
    /// 라우터 가중치 0으로 초기화된 전문가 잡 생성.
    pub fn new(gate_up: Hy41Avx2Tensor, down: Hy41Avx2Tensor) -> Self {
        Self {
            gate_up,
            down,
            router_w: [0.0f32; HY41_MAX_M],
        }
    }

    /// 토큰별 라우터 가중치 설정.
    pub fn with_weights(mut self, weights: &[f32]) -> Self {
        self.router_w[..weights.len().min(HY41_MAX_M)]
            .copy_from_slice(&weights[..weights.len().min(HY41_MAX_M)]);
        self
    }
}

/// 1개 층의 Cold 미스 전문가 배치 요청(배치 내 모든 전문가가 동일 `M` 토큰 공유).
pub struct ColdBatchRequest<'a> {
    /// 토큰 수 `1..=16`.
    pub m_tokens: usize,
    /// Cold 전문가 목록(호출자가 소유, 완료까지 유지).
    pub experts: &'a [ColdExpertJob],
    /// 공용 A8 입력 `[M, 1536]` int8 (GPU가 1회 회전·양자화).
    pub x_i8: &'a [i8],
    /// A8 블록 스케일 `[M, 12]` FP32.
    pub scale_a: &'a [f32],
    /// A8 블록 합 `[M, 12]` int32.
    pub sum_a: &'a [i32],
    /// 합산 출력 `[M, 1536]` FP32 (전문가 기여 합).
    pub y_out: &'a mut [f32],
}

/// 풀 워커가 계산보다 먼저 처리하는 호스트 복사 조각(mmap → Pinned 스테이징).
///
/// PCIe Scratch 스트리밍·승격 업로드용. `group`별 남은 조각 수가 0이 되면
/// 메인 스레드가 해당 그룹의 H2D를 즉시 발행한다(전문가 단위 파이프라인).
#[derive(Clone, Copy, Debug)]
pub struct CopyTask {
    pub src: *const u8,
    pub dst: *mut u8,
    pub len: usize,
    pub group: usize,
}
unsafe impl Send for CopyTask {}
unsafe impl Sync for CopyTask {}

/// 복사 그룹 최대 수(Scratch 슬롯 + 승격 업로드 1).
pub const HY41_MAX_COPY_GROUPS: usize = 33;

/// 풀 실행 1회 통계.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hy41PoolStats {
    /// 배치 제출~완료까지 wall time(ns).
    pub wall_ns: u64,
    /// Doorbell 세대 증가~첫 워커 깨어남 지연(ns).
    pub wakeup_ns: u64,
    /// 워커 스레드 수.
    pub n_threads: usize,
    /// 처리한 전문가 수.
    pub n_experts: usize,
    /// 워커 스레드 실작업(깨어남~완료) 누적 ns(합/wall = 평균 활성 스레드 수).
    pub busy_ns: u64,
    /// 행-분할 Stage1→2 배리어 스핀 누적 ns(전 스레드 합).
    pub barrier_ns: u64,
}

/// GPU Pinned Doorbell 공유 슬롯 레이아웃(64B 정렬, 128B).
///
/// GPU(또는 다른 디바이스)가 슬롯을 채우고 `seq`를 Release로 올리면 CPU가 관찰 후
/// `cold_ids`/`cold_weights`로 Cold 전문가 배치를 실행하고 `done_seq`로 응답한다.
/// 포인터 필드는 Pinned Host 주소를 `u64`로 표현한다.
#[repr(C, align(64))]
pub struct Hy41DoorbellSlot {
    /// 요청 세대 번호(monotonic; GPU가 마지막에 Release 증가).
    pub seq: AtomicU32,
    /// 층 인덱스 `0..41`.
    pub layer_id: AtomicU32,
    /// 토큰 수 `1..=16`.
    pub m_tokens: AtomicU32,
    /// Cold 전문가 수.
    pub n_cold: AtomicU32,
    /// `x_i8[M,1536]` Pinned 주소.
    pub x_i8: AtomicU64,
    /// `scale_a[M,12]` Pinned 주소.
    pub scale_a: AtomicU64,
    /// `sum_a[M,12]` Pinned 주소.
    pub sum_a: AtomicU64,
    /// `cold_ids[n_cold]`(u32) 주소.
    pub cold_ids: AtomicU64,
    /// `cold_weights[n_cold][M]`(f32) 주소.
    pub cold_weights: AtomicU64,
    /// CPU 완료 세대 번호(처리 후 Release 기록).
    pub done_seq: AtomicU32,
    reserved0: u32,
    /// `y_out[M,1536]` 합산 출력 Pinned 주소.
    pub y_out: AtomicU64,
    _reserved: [u8; 48],
}

impl Hy41DoorbellSlot {
    /// 0으로 초기화된 슬롯 생성(64B 정렬).
    pub fn new() -> Self {
        Self {
            seq: AtomicU32::new(0),
            layer_id: AtomicU32::new(0),
            m_tokens: AtomicU32::new(0),
            n_cold: AtomicU32::new(0),
            x_i8: AtomicU64::new(0),
            scale_a: AtomicU64::new(0),
            sum_a: AtomicU64::new(0),
            cold_ids: AtomicU64::new(0),
            cold_weights: AtomicU64::new(0),
            done_seq: AtomicU32::new(0),
            reserved0: 0,
            y_out: AtomicU64::new(0),
            _reserved: [0u8; 48],
        }
    }

    /// 슬롯 메타데이터를 기록하고 `seq`를 Release로 올려 Doorbell을 울린다.
    #[allow(clippy::too_many_arguments)]
    pub fn publish(
        &self,
        seq: u32,
        layer_id: u32,
        m_tokens: u32,
        n_cold: u32,
        x_i8: u64,
        scale_a: u64,
        sum_a: u64,
        cold_ids: u64,
        cold_weights: u64,
        y_out: u64,
    ) {
        self.layer_id.store(layer_id, Ordering::Relaxed);
        self.m_tokens.store(m_tokens, Ordering::Relaxed);
        self.n_cold.store(n_cold, Ordering::Relaxed);
        self.x_i8.store(x_i8, Ordering::Relaxed);
        self.scale_a.store(scale_a, Ordering::Relaxed);
        self.sum_a.store(sum_a, Ordering::Relaxed);
        self.cold_ids.store(cold_ids, Ordering::Relaxed);
        self.cold_weights.store(cold_weights, Ordering::Relaxed);
        self.y_out.store(y_out, Ordering::Relaxed);
        self.seq.store(seq, Ordering::SeqCst);
    }

    /// 특정 세대 완료까지 스핀 대기(성공 시 `true`).
    pub fn wait_done(&self, seq: u32) -> bool {
        let mut spins = 0u32;
        loop {
            if self.done_seq.load(Ordering::Acquire) == seq {
                return true;
            }
            spins = spins.wrapping_add(1);
            if spins < 1_000_000 {
                std::hint::spin_loop();
            } else {
                thread::yield_now();
            }
        }
    }
}

impl Default for Hy41DoorbellSlot {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Lock-Free 전문가-단위 스레드풀
// ---------------------------------------------------------------------------

fn avx2_available() -> bool {
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
}

// Linux에서는 프로세스에 허용된 CPU 중 같은 물리 코어의 첫 논리 CPU만 고른다.
fn physical_cpus() -> Vec<usize> {
    extern "C" {
        fn sched_getaffinity(pid: i32, size: usize, mask: *mut u64) -> i32;
    }
    let mut mask = [0u64; 16];
    if unsafe { sched_getaffinity(0, 128, mask.as_mut_ptr()) } != 0 {
        return vec![];
    }
    let mut seen = BTreeSet::new();
    (0..1024)
        .filter(|&i| mask[i / 64] & (1u64 << (i % 64)) != 0)
        .filter(|i| {
            std::fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list"
            ))
            .is_ok_and(|s| seen.insert(s))
        })
        .collect()
}

struct JobDesc {
    m: usize,
    len: usize,
    n_experts: usize,
    split_mode: bool,
    x_i8: *const i8,
    scale_a: *const f32,
    sum_a: *const i32,
    experts: *const ColdExpertJob,
    partial: *mut f32,
    a_dn: *mut i8,
    sc_dn: *mut f32,
    sum_dn: *mut i32,
    copies: *const CopyTask,
    n_copies: usize,
    submit_instant: Instant,
    first_wake: AtomicU32,
    wake_ns: AtomicU64,
}

unsafe impl Send for JobDesc {}
unsafe impl Sync for JobDesc {}

struct Shared {
    n_threads: usize,
    bell: *const Hy41DoorbellSlot,
    job: AtomicPtr<JobDesc>,
    next_expert: AtomicUsize,
    stage1_next: AtomicUsize,
    stage1_done: AtomicUsize,
    stage2_next: AtomicUsize,
    threads_done: AtomicUsize,
    copy_next: AtomicUsize,
    group_left: [AtomicUsize; HY41_MAX_COPY_GROUPS],
    busy_ns: AtomicU64,
    barrier_ns: AtomicU64,
    parked: AtomicUsize,
    wake_lock: Mutex<()>,
    wake_cv: Condvar,
    shutdown: AtomicU32,
}

fn row_split_enabled() -> bool {
    std::env::var("DS_HY41_CPU_ROW_SPLIT").ok().as_deref() != Some("0")
}

unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Shared {
    fn bell(&self) -> &Hy41DoorbellSlot {
        // 풀 소멸자가 모든 워커를 join한 뒤 슬롯을 해제한다.
        unsafe { &*self.bell }
    }
}

/// 워커 유휴 스핀 시간 기본값(µs, 0=스핀 횟수 2만 회 후 park). 실측(4bpw r=16 δ=0.02 4프롬프트):
/// 0→3000 µs에서 pool 30.5→27.3 ms/tok, 첫 기상 0.37→0.02 ms, 50.76→48.27 ms/tok.
const HY41_POOL_SPIN_US_DEFAULT: u64 = 3000;

/// affinity 안 물리 코어 수(HT 형제 1개로 계산, 조회 실패 시 0).
pub fn physical_core_count() -> usize {
    physical_cpus().len()
}

/// 기본 스레드 수: `DS_HY41_CPU_THREADS` 우선, 없으면 물리 코어 수(하드코딩 12 상한 제거).
pub fn default_thread_count() -> usize {
    if let Ok(raw) = std::env::var("DS_HY41_CPU_THREADS") {
        if let Ok(n) = raw.trim().parse::<usize>() {
            if n >= 1 {
                return n.min(HY41_MAX_THREADS);
            }
        }
    }
    let phys = Some(physical_core_count())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| {
            thread::available_parallelism()
                .map(|n| (n.get() / 2).max(1))
                .unwrap_or(1)
        });
    phys.min(HY41_MAX_THREADS)
}

/// 물리 코어 Lock-Free 전문가-단위 스레드풀 (`miss < n_threads` 시 128-블록 행-분할 자동 활성).
pub struct Hy41CpuExpertPool<'d> {
    _pin: Option<PinnedBuf<'d>>,
    _heap: Option<Box<Hy41DoorbellSlot>>,
    partial: Vec<f32>,
    stage_a_dn: Vec<i8>,
    stage_sc_dn: Vec<f32>,
    stage_sum_dn: Vec<i32>,
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl<'d> Hy41CpuExpertPool<'d> {
    /// 기본 스레드 수(`DS_HY41_CPU_THREADS` 또는 물리 코어 수)로 풀 생성.
    pub fn new() -> Result<Self, String> {
        Self::with_threads(default_thread_count())
    }

    /// 지정한 스레드 수로 풀 생성.
    pub fn with_threads(n_threads: usize) -> Result<Self, String> {
        Self::create(n_threads, None)
    }

    pub fn pinned(driver: &'d CudaDriver) -> Result<Self, String> {
        let pin = driver
            .mem_host_alloc(std::mem::size_of::<Hy41DoorbellSlot>())
            .map_err(|e| e.to_string())?;
        Self::create(default_thread_count(), Some(pin))
    }

    fn create(n_threads: usize, pin: Option<PinnedBuf<'d>>) -> Result<Self, String> {
        if n_threads == 0 || n_threads > 64 {
            return Err(format!("Hy41CpuExpertPool: thread 수 {n_threads} 부적합"));
        }
        if !avx2_available() {
            return Err("Hy41CpuExpertPool: CPU가 AVX2/FMA/F16C를 지원하지 않음".into());
        }
        let mut heap = None;
        let bell = if let Some(p) = &pin {
            let ptr = p.as_mut_ptr().cast::<Hy41DoorbellSlot>();
            if !ptr.is_aligned() {
                return Err("도어벨 정렬 오류".into());
            }
            unsafe { ptr.write(Hy41DoorbellSlot::new()) };
            ptr as *const _
        } else {
            let slot = Box::new(Hy41DoorbellSlot::new());
            let ptr = &*slot as *const _;
            heap = Some(slot);
            ptr
        };
        let shared = Arc::new(Shared {
            n_threads,
            bell,
            job: AtomicPtr::new(std::ptr::null_mut()),
            next_expert: AtomicUsize::new(0),
            stage1_next: AtomicUsize::new(0),
            stage1_done: AtomicUsize::new(0),
            stage2_next: AtomicUsize::new(0),
            threads_done: AtomicUsize::new(0),
            copy_next: AtomicUsize::new(0),
            group_left: std::array::from_fn(|_| AtomicUsize::new(0)),
            busy_ns: AtomicU64::new(0),
            barrier_ns: AtomicU64::new(0),
            parked: AtomicUsize::new(0),
            wake_lock: Mutex::new(()),
            wake_cv: Condvar::new(),
            shutdown: AtomicU32::new(0),
        });
        let spin_limit: u32 = 20_000;
        // 층 사이 GPU 구간(~0.5 ms) 동안 워커가 park되면 condvar 순차 기상으로 층마다 수백 µs가 샌다.
        // `HY41_POOL_SPIN_US`>0이면 마지막 작업 후 해당 시간 동안 park 없이 스핀 대기한다.
        let spin_us = std::env::var("HY41_POOL_SPIN_US")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(HY41_POOL_SPIN_US_DEFAULT);
        let mut pool = Self {
            shared,
            _pin: pin,
            _heap: heap,
            partial: Vec::new(),
            stage_a_dn: Vec::new(),
            stage_sc_dn: Vec::new(),
            stage_sum_dn: Vec::new(),
            workers: Vec::with_capacity(n_threads),
        };
        let cpus = physical_cpus();
        for tid in 0..n_threads {
            let sh = Arc::clone(&pool.shared);
            let cpu = cpus.get(tid).copied();
            let handle = thread::Builder::new()
                .name(format!("hy41-cpu-{tid}"))
                .spawn(move || worker_main(sh, cpu, spin_limit, spin_us))
                .map_err(|e| format!("Hy41CpuExpertPool: 워커 {tid} 생성 실패: {e}"))?;
            pool.workers.push(handle);
        }
        Ok(pool)
    }

    /// 실제 생성된 워커 스레드 수.
    pub fn num_threads(&self) -> usize {
        self.shared.n_threads
    }

    /// 1개 층의 Cold 전문가 배치를 제출하고 완료까지 대기한다.
    /// # Safety
    /// 각 전문가의 포인터는 배치가 끝날 때까지 올바른 크기·정렬로 읽을 수 있어야 한다.
    pub unsafe fn run_batch(
        &mut self,
        req: &mut ColdBatchRequest<'_>,
    ) -> Result<Hy41PoolStats, String> {
        self.run_layer(0, req)
    }

    pub(crate) unsafe fn run_layer(
        &mut self,
        layer: u32,
        req: &mut ColdBatchRequest<'_>,
    ) -> Result<Hy41PoolStats, String> {
        self.run_layer_with(layer, req, &[], |_| {})
    }

    /// `run_layer` + 복사 태스크. 워커는 `copies`를 계산보다 먼저 처리하고, 메인 스레드는
    /// 완료 대기 스핀 중 `poll(group_done)`을 반복 호출한다(`group_done(g)` = 그룹 g 복사 완료).
    /// 풀 반환 전 `poll`을 마지막으로 한 번 더 호출하므로 모든 그룹 완료가 관측된다.
    /// # Safety
    /// 전문가 포인터와 복사 `src/dst`는 반환까지 유효해야 하고 `dst` 구간은 서로 겹치지 않아야 한다.
    pub(crate) unsafe fn run_layer_with(
        &mut self,
        layer: u32,
        req: &mut ColdBatchRequest<'_>,
        copies: &[CopyTask],
        mut poll: impl FnMut(&dyn Fn(usize) -> bool),
    ) -> Result<Hy41PoolStats, String> {
        let m = req.m_tokens;
        if copies.iter().any(|c| c.group >= HY41_MAX_COPY_GROUPS) {
            return Err("run_layer_with: 복사 그룹 범위 초과".into());
        }
        if !(1..=HY41_MAX_M).contains(&m) {
            return Err(format!("run_batch: m_tokens {m} 범위 초과(1..=16)"));
        }
        if req.x_i8.len() != m * HY41_INTER {
            return Err(format!(
                "run_batch: x_i8 길이 {} != {}",
                req.x_i8.len(),
                m * HY41_INTER
            ));
        }
        if req.scale_a.len() != m * HY41_A8_BLOCKS || req.sum_a.len() != m * HY41_A8_BLOCKS {
            return Err("run_batch: scale_a/sum_a 길이 불일치".into());
        }
        if req.y_out.len() != m * HY41_INTER {
            return Err(format!(
                "run_batch: y_out 길이 {} != {}",
                req.y_out.len(),
                m * HY41_INTER
            ));
        }
        for (i, ex) in req.experts.iter().enumerate() {
            ex.gate_up.validate(&format!("experts[{i}].gate_up"))?;
            ex.down.validate(&format!("experts[{i}].down"))?;
            if ex.gate_up.n as usize != HY41_HIDDEN || ex.gate_up.k as usize != HY41_INTER {
                return Err(format!(
                    "run_batch: experts[{i}].gate_up shape [{},{}] 오류",
                    ex.gate_up.n, ex.gate_up.k
                ));
            }
            if ex.down.n as usize != HY41_INTER || ex.down.k as usize != HY41_INTER {
                return Err(format!(
                    "run_batch: experts[{i}].down shape [{},{}] 오류",
                    ex.down.n, ex.down.k
                ));
            }
        }
        if req.experts.is_empty() && copies.is_empty() {
            req.y_out.fill(0.0);
            return Ok(Hy41PoolStats {
                wall_ns: 0,
                wakeup_ns: 0,
                n_threads: self.shared.n_threads,
                n_experts: 0,
                busy_ns: 0,
                barrier_ns: 0,
            });
        }

        // 이전 세대 완료 상태에서 카운터 초기화(워커는 generation 변경 전까지 작업 상태를 읽지 않음).
        self.shared.next_expert.store(0, Ordering::SeqCst);
        self.shared.stage1_next.store(0, Ordering::SeqCst);
        self.shared.stage1_done.store(0, Ordering::SeqCst);
        self.shared.stage2_next.store(0, Ordering::SeqCst);
        self.shared.threads_done.store(0, Ordering::SeqCst);
        self.shared.busy_ns.store(0, Ordering::SeqCst);
        self.shared.barrier_ns.store(0, Ordering::SeqCst);
        self.shared.copy_next.store(0, Ordering::SeqCst);
        for g in &self.shared.group_left {
            g.store(0, Ordering::Relaxed);
        }
        for c in copies {
            self.shared.group_left[c.group].fetch_add(1, Ordering::Relaxed);
        }

        let len = m * HY41_INTER;
        let n_exp = req.experts.len();
        let split_mode = row_split_enabled() && self.shared.n_threads > 1 && n_exp < self.shared.n_threads;
        self.partial.resize((len * n_exp).max(1), 0.0);
        if split_mode {
            let need_a = len * n_exp;
            let need_b = m * HY41_A8_BLOCKS * n_exp;
            if self.stage_a_dn.len() < need_a {
                self.stage_a_dn.resize(need_a, 0);
            }
            if self.stage_sc_dn.len() < need_b {
                self.stage_sc_dn.resize(need_b, 0.0);
            }
            if self.stage_sum_dn.len() < need_b {
                self.stage_sum_dn.resize(need_b, 0);
            }
        }
        let job = JobDesc {
            m,
            len,
            n_experts: n_exp,
            split_mode,
            x_i8: req.x_i8.as_ptr(),
            scale_a: req.scale_a.as_ptr(),
            sum_a: req.sum_a.as_ptr(),
            experts: req.experts.as_ptr(),
            partial: self.partial.as_mut_ptr(),
            a_dn: self.stage_a_dn.as_mut_ptr(),
            sc_dn: self.stage_sc_dn.as_mut_ptr(),
            sum_dn: self.stage_sum_dn.as_mut_ptr(),
            copies: copies.as_ptr(),
            n_copies: copies.len(),
            submit_instant: Instant::now(),
            first_wake: AtomicU32::new(0),
            wake_ns: AtomicU64::new(0),
        };
        let job_ptr = &job as *const JobDesc as *mut JobDesc;
        self.shared.job.store(job_ptr, Ordering::Release);
        let t0 = Instant::now();
        let bell = self.shared.bell();
        let gen = bell.seq.load(Ordering::Relaxed).wrapping_add(1);
        bell.publish(
            gen,
            layer,
            m as u32,
            job.n_experts as u32,
            job.x_i8 as u64,
            job.scale_a as u64,
            job.sum_a as u64,
            0,
            0,
            req.y_out.as_mut_ptr() as u64,
        );

        if self.shared.parked.load(Ordering::SeqCst) > 0 {
            let _guard = self.shared.wake_lock.lock().unwrap();
            self.shared.wake_cv.notify_all();
        }

        let shared = Arc::clone(&self.shared);
        let group_done = |g: usize| shared.group_left[g].load(Ordering::Acquire) == 0;
        let mut spins: u64 = 0;
        while self.shared.threads_done.load(Ordering::Acquire) != self.shared.n_threads {
            poll(&group_done);
            if spins < 2_000_000 {
                spins += 1;
                std::hint::spin_loop();
            } else {
                thread::yield_now();
            }
        }
        poll(&group_done);
        // fetch_add로 고른 워커 번호와 무관하게 항상 동일한 순서로 더한다.
        req.y_out.fill(0.);
        for (ex, part) in req.experts.iter().zip(self.partial.chunks_exact(len)) {
            for t in 0..m {
                if ex.router_w[t] == 0. {
                    continue;
                }
                let start = t * HY41_INTER;
                for (dst, src) in req.y_out[start..start + HY41_INTER]
                    .iter_mut()
                    .zip(&part[start..])
                {
                    *dst += src;
                }
            }
        }
        bell.done_seq.store(gen, Ordering::Release);
        let wall_ns = t0.elapsed().as_nanos() as u64;
        let wakeup_ns = job.wake_ns.load(Ordering::Relaxed);
        Ok(Hy41PoolStats {
            wall_ns,
            wakeup_ns,
            n_threads: self.shared.n_threads,
            n_experts: req.experts.len(),
            busy_ns: self.shared.busy_ns.load(Ordering::Relaxed),
            barrier_ns: self.shared.barrier_ns.load(Ordering::Relaxed),
        })
    }
}

impl Drop for Hy41CpuExpertPool<'_> {
    fn drop(&mut self) {
        self.shared.shutdown.store(1, Ordering::SeqCst);
        self.shared.bell().seq.fetch_add(1, Ordering::SeqCst);
        {
            let _guard = self.shared.wake_lock.lock().unwrap();
            self.shared.wake_cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn worker_main(shared: Arc<Shared>, cpu: Option<usize>, spin_limit: u32, spin_us: u64) {
    let spin_dur = Duration::from_micros(spin_us);
    if let Some(i) = cpu {
        extern "C" {
            fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
        }
        let mut mask = [0u64; 16];
        mask[i / 64] = 1u64 << (i % 64);
        unsafe {
            sched_setaffinity(0, 128, mask.as_ptr());
        }
    }
    let mut scratch = vec![0u8; scratch_bytes(HY41_MAX_M)];
    let mut x_act = vec![0i8; HY41_MAX_M * HY41_INTER];
    let mut sc_act = vec![0.0f32; HY41_MAX_M * HY41_A8_BLOCKS];
    let mut su_act = vec![0i32; HY41_MAX_M * HY41_A8_BLOCKS];
    let mut y_act = vec![0.0f32; HY41_MAX_M * HY41_INTER];
    let mut last_gen: u32 = 0;
    loop {
        let mut spin: u32 = 0;
        let t_spin = Instant::now();
        let gen = loop {
            if shared.shutdown.load(Ordering::Acquire) != 0 {
                return;
            }
            let cur = shared.bell().seq.load(Ordering::Acquire);
            if cur != last_gen {
                break cur;
            }
            if spin < spin_limit {
                spin += 1;
                std::hint::spin_loop();
                continue;
            }
            if spin_us > 0 && t_spin.elapsed() < spin_dur {
                std::hint::spin_loop();
                continue;
            }
            // 유휴 시 condvar park(<10ms wait_timeout으로 shutdown 안전 확보).
            shared.parked.fetch_add(1, Ordering::SeqCst);
            let guard = shared.wake_lock.lock().unwrap();
            let cur2 = shared.bell().seq.load(Ordering::Acquire);
            if cur2 == last_gen {
                let _ = shared
                    .wake_cv
                    .wait_timeout(guard, Duration::from_millis(10))
                    .unwrap();
            }
            shared.parked.fetch_sub(1, Ordering::SeqCst);
            spin = 0;
        };
        if shared.shutdown.load(Ordering::Acquire) != 0 {
            return;
        }
        last_gen = gen;
        let job_ptr = shared.job.load(Ordering::Acquire);
        if job_ptr.is_null() {
            continue;
        }
        let job = unsafe { &*job_ptr };
        let t_busy = Instant::now();
        if job
            .first_wake
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            let ns = job.submit_instant.elapsed().as_nanos() as u64;
            job.wake_ns.store(ns, Ordering::Relaxed);
        }
        // PCIe Scratch/승격 스테이징 복사를 계산보다 먼저 처리해 H2D가 일찍 시작되게 한다.
        loop {
            let t = shared.copy_next.fetch_add(1, Ordering::AcqRel);
            if t >= job.n_copies {
                break;
            }
            let c = unsafe { *job.copies.add(t) };
            unsafe { std::ptr::copy_nonoverlapping(c.src, c.dst, c.len) };
            shared.group_left[c.group].fetch_sub(1, Ordering::Release);
        }

        if job.split_mode {
            let total_blks = job.n_experts * HY41_A8_BLOCKS;
            let b_stride = job.m * HY41_A8_BLOCKS;
            loop {
                let t = shared.stage1_next.fetch_add(1, Ordering::AcqRel);
                if t >= total_blks {
                    break;
                }
                let ex_idx = t / HY41_A8_BLOCKS;
                let blk = (t % HY41_A8_BLOCKS) as i32;
                let ex = unsafe { &*job.experts.add(ex_idx) };
                let mut act_map = [0usize; HY41_MAX_M];
                let mut m_act = 0usize;
                for row in 0..job.m {
                    if ex.router_w[row] != 0.0 {
                        act_map[m_act] = row;
                        m_act += 1;
                    }
                }
                if m_act == 0 {
                    continue;
                }
                unsafe {
                    if m_act == job.m {
                        hy41_avx2_run_expert_stage1_blk(
                            &ex.gate_up,
                            &ex.down,
                            job.x_i8,
                            job.scale_a,
                            job.sum_a,
                            job.m as i32,
                            blk,
                            job.a_dn.add(ex_idx * job.len),
                            job.sc_dn.add(ex_idx * b_stride),
                            job.sum_dn.add(ex_idx * b_stride),
                        );
                    } else {
                        for (ai, &row) in act_map[..m_act].iter().enumerate() {
                            std::ptr::copy_nonoverlapping(
                                job.x_i8.add(row * HY41_INTER),
                                x_act.as_mut_ptr().add(ai * HY41_INTER),
                                HY41_INTER,
                            );
                            std::ptr::copy_nonoverlapping(
                                job.scale_a.add(row * HY41_A8_BLOCKS),
                                sc_act.as_mut_ptr().add(ai * HY41_A8_BLOCKS),
                                HY41_A8_BLOCKS,
                            );
                            std::ptr::copy_nonoverlapping(
                                job.sum_a.add(row * HY41_A8_BLOCKS),
                                su_act.as_mut_ptr().add(ai * HY41_A8_BLOCKS),
                                HY41_A8_BLOCKS,
                            );
                        }
                        hy41_avx2_run_expert_stage1_blk(
                            &ex.gate_up,
                            &ex.down,
                            x_act.as_ptr(),
                            sc_act.as_ptr(),
                            su_act.as_ptr(),
                            m_act as i32,
                            blk,
                            job.a_dn.add(ex_idx * job.len),
                            job.sc_dn.add(ex_idx * b_stride),
                            job.sum_dn.add(ex_idx * b_stride),
                        );
                    }
                }
            }
            shared.stage1_done.fetch_add(1, Ordering::AcqRel);
            let t_bar = Instant::now();
            while shared.stage1_done.load(Ordering::Acquire) != shared.n_threads {
                std::hint::spin_loop();
            }
            shared
                .barrier_ns
                .fetch_add(t_bar.elapsed().as_nanos() as u64, Ordering::Relaxed);
            loop {
                let t = shared.stage2_next.fetch_add(1, Ordering::AcqRel);
                if t >= total_blks {
                    break;
                }
                let ex_idx = t / HY41_A8_BLOCKS;
                let blk = (t % HY41_A8_BLOCKS) as i32;
                let ex = unsafe { &*job.experts.add(ex_idx) };
                let mut act_map = [0usize; HY41_MAX_M];
                let mut rw_act = [0.0f32; HY41_MAX_M];
                let mut m_act = 0usize;
                for row in 0..job.m {
                    if ex.router_w[row] != 0.0 {
                        act_map[m_act] = row;
                        rw_act[m_act] = ex.router_w[row];
                        m_act += 1;
                    }
                }
                if m_act == 0 {
                    continue;
                }
                unsafe {
                    if m_act == job.m {
                        hy41_avx2_run_expert_stage2_blk(
                            &ex.down,
                            job.a_dn.add(ex_idx * job.len),
                            job.sc_dn.add(ex_idx * b_stride),
                            job.sum_dn.add(ex_idx * b_stride),
                            job.m as i32,
                            ex.router_w.as_ptr(),
                            blk,
                            job.partial.add(ex_idx * job.len),
                        );
                    } else {
                        hy41_avx2_run_expert_stage2_blk(
                            &ex.down,
                            job.a_dn.add(ex_idx * job.len),
                            job.sc_dn.add(ex_idx * b_stride),
                            job.sum_dn.add(ex_idx * b_stride),
                            m_act as i32,
                            rw_act.as_ptr(),
                            blk,
                            y_act.as_mut_ptr(),
                        );
                        let blk_off = (blk as usize) * 128;
                        let dst_base = job.partial.add(ex_idx * job.len);
                        for (ai, &row) in act_map[..m_act].iter().enumerate() {
                            std::ptr::copy_nonoverlapping(
                                y_act.as_ptr().add(ai * HY41_INTER + blk_off),
                                dst_base.add(row * HY41_INTER + blk_off),
                                128,
                            );
                        }
                    }
                }
            }
        } else {
            loop {
                let idx = shared.next_expert.fetch_add(1, Ordering::AcqRel);
                if idx >= job.n_experts {
                    break;
                }
                let ex = unsafe { &*job.experts.add(idx) };
                let mut act_map = [0usize; HY41_MAX_M];
                let mut rw_act = [0.0f32; HY41_MAX_M];
                let mut m_act = 0usize;
                for row in 0..job.m {
                    if ex.router_w[row] != 0.0 {
                        act_map[m_act] = row;
                        rw_act[m_act] = ex.router_w[row];
                        m_act += 1;
                    }
                }
                if m_act == 0 {
                    continue;
                }
                unsafe {
                    if m_act == job.m {
                        hy41_avx2_run_expert_batch(
                            &ex.gate_up,
                            &ex.down,
                            job.x_i8,
                            job.scale_a,
                            job.sum_a,
                            job.m as i32,
                            ex.router_w.as_ptr(),
                            job.partial.add(idx * job.len),
                            scratch.as_mut_ptr() as *mut c_void,
                        );
                    } else {
                        // 희소 활성 토큰 압축 실행(M=5/8 검증창에서 비활성 토큰 연산 2.5~4x 제거, 0-bit 동일).
                        for (ai, &row) in act_map[..m_act].iter().enumerate() {
                            std::ptr::copy_nonoverlapping(
                                job.x_i8.add(row * HY41_INTER),
                                x_act.as_mut_ptr().add(ai * HY41_INTER),
                                HY41_INTER,
                            );
                            std::ptr::copy_nonoverlapping(
                                job.scale_a.add(row * HY41_A8_BLOCKS),
                                sc_act.as_mut_ptr().add(ai * HY41_A8_BLOCKS),
                                HY41_A8_BLOCKS,
                            );
                            std::ptr::copy_nonoverlapping(
                                job.sum_a.add(row * HY41_A8_BLOCKS),
                                su_act.as_mut_ptr().add(ai * HY41_A8_BLOCKS),
                                HY41_A8_BLOCKS,
                            );
                        }
                        hy41_avx2_run_expert_batch(
                            &ex.gate_up,
                            &ex.down,
                            x_act.as_ptr(),
                            sc_act.as_ptr(),
                            su_act.as_ptr(),
                            m_act as i32,
                            rw_act.as_ptr(),
                            y_act.as_mut_ptr(),
                            scratch.as_mut_ptr() as *mut c_void,
                        );
                        let dst_base = job.partial.add(idx * job.len);
                        for (ai, &row) in act_map[..m_act].iter().enumerate() {
                            std::ptr::copy_nonoverlapping(
                                y_act.as_ptr().add(ai * HY41_INTER),
                                dst_base.add(row * HY41_INTER),
                                HY41_INTER,
                            );
                        }
                    }
                }
            }
        }
        shared
            .busy_ns
            .fetch_add(t_busy.elapsed().as_nanos() as u64, Ordering::Relaxed);
        shared.threads_done.fetch_add(1, Ordering::AcqRel);
    }
}

/// 대배치 프리필 희소 토큰 전문가 잡: 관여 토큰 행(전역 인덱스)과 행별 라우터 가중치.
pub struct SparseExpertJob {
    pub gate_up: Hy41Avx2Tensor,
    pub down: Hy41Avx2Tensor,
    pub rows: Vec<u32>,
    pub w: Vec<f32>,
}

/// 토큰 1행의 A8 입력 포인터(`x[1536]` i8, `scale[12]` f32, `sum[12]` i32).
#[derive(Clone, Copy)]
pub struct A8Row {
    pub x: *const i8,
    pub sc: *const f32,
    pub su: *const i32,
}
unsafe impl Send for A8Row {}
unsafe impl Sync for A8Row {}

#[derive(Clone, Copy)]
struct SendPtr<T>(*mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    /// # Safety
    /// 호출자가 구간 비중첩·유효성을 보장한다.
    unsafe fn at(self, i: usize) -> *mut T {
        unsafe { self.0.add(i) }
    }
}

/// 희소 러너 재사용 스크래치(층마다 재할당 방지).
#[derive(Default)]
pub struct SparseScratch {
    xg: Vec<i8>,
    scg: Vec<f32>,
    sug: Vec<i32>,
    a_dn: Vec<i8>,
    sc_dn: Vec<f32>,
    su_dn: Vec<i32>,
    part: Vec<f32>,
    csr_off: Vec<u32>,
    csr: Vec<u32>,
}

fn grow<T: Copy + Default>(v: &mut Vec<T>, n: usize) {
    if v.len() < n {
        v.resize(n, T::default());
    }
}

/// 전문가 가중치 1회 로드 희소 실행: 작업 단위 = (전문가, 128-블록). 블록 가중치 슬라이스
/// (gate/up 2×128행, down 128행)를 캐시에 둔 채 전문가의 관여 토큰 전체를 16행 타일로 연속 처리한다.
/// 단계: ⓪ A8 행 압축 → ① gate_up·SwiGLU·A8 → ② down·가중 → ③ 토큰별 합산(전문가 순서 고정, 결정론).
/// `y`는 `[rows.len(), 1536]` FP32로 전부 덮어쓴다(관여 없는 토큰은 0).
/// # Safety
/// `rows`의 포인터(잡이 참조하는 행)와 텐서 포인터는 반환까지 유효해야 한다.
pub unsafe fn run_sparse_tokens(
    scr: &mut SparseScratch,
    threads: usize,
    jobs: &[SparseExpertJob],
    rows: &[A8Row],
    y: &mut [f32],
) -> Result<(), String> {
    const K: usize = HY41_INTER;
    const B: usize = HY41_A8_BLOCKS;
    let nt = rows.len();
    if y.len() != nt * K {
        return Err(format!("run_sparse_tokens: y 길이 {} != {}", y.len(), nt * K));
    }
    let mut off = Vec::with_capacity(jobs.len() + 1);
    off.push(0usize);
    for (i, j) in jobs.iter().enumerate() {
        j.gate_up.validate(&format!("sparse[{i}].gate_up"))?;
        j.down.validate(&format!("sparse[{i}].down"))?;
        if j.gate_up.n as usize != HY41_HIDDEN || j.gate_up.k as usize != K || j.down.n as usize != K || j.down.k as usize != K {
            return Err(format!("run_sparse_tokens: sparse[{i}] shape 오류"));
        }
        if j.rows.len() != j.w.len() || j.rows.iter().any(|&r| r as usize >= nt) {
            return Err(format!("run_sparse_tokens: sparse[{i}] 행 범위 오류"));
        }
        off.push(off[i] + j.rows.len());
    }
    let total = off[jobs.len()];
    if total == 0 {
        y.fill(0.0);
        return Ok(());
    }
    grow(&mut scr.xg, total * K);
    grow(&mut scr.scg, total * B);
    grow(&mut scr.sug, total * B);
    grow(&mut scr.a_dn, total * K);
    grow(&mut scr.sc_dn, total * B);
    grow(&mut scr.su_dn, total * B);
    grow(&mut scr.part, total * K);
    // 토큰 → 압축 행 목록(CSR, 전문가 순서 = 합산 순서).
    scr.csr_off.clear();
    scr.csr_off.resize(nt + 1, 0);
    for j in jobs {
        for &r in &j.rows {
            scr.csr_off[r as usize + 1] += 1;
        }
    }
    for t in 0..nt {
        scr.csr_off[t + 1] += scr.csr_off[t];
    }
    scr.csr.clear();
    scr.csr.resize(total, 0);
    let mut fill: Vec<u32> = scr.csr_off[..nt].to_vec();
    for (ji, j) in jobs.iter().enumerate() {
        for (i, &r) in j.rows.iter().enumerate() {
            scr.csr[fill[r as usize] as usize] = (off[ji] + i) as u32;
            fill[r as usize] += 1;
        }
    }
    let (xg, scg, sug) = (SendPtr(scr.xg.as_mut_ptr()), SendPtr(scr.scg.as_mut_ptr()), SendPtr(scr.sug.as_mut_ptr()));
    let (a_dn, sc_dn, su_dn) = (SendPtr(scr.a_dn.as_mut_ptr()), SendPtr(scr.sc_dn.as_mut_ptr()), SendPtr(scr.su_dn.as_mut_ptr()));
    let part = SendPtr(scr.part.as_mut_ptr());
    let yp = SendPtr(y.as_mut_ptr());
    let (csr_off, csr) = (&scr.csr_off, &scr.csr);
    let off = &off;
    let n = threads.clamp(1, 64);
    let next = [AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0)];
    let bar = std::sync::Barrier::new(n);
    let tasks12 = jobs.len() * B;
    std::thread::scope(|s| {
        for _ in 0..n {
            let (next, bar) = (&next, &bar);
            s.spawn(move || unsafe {
                // ⓪ A8 행 압축(전문가 단위).
                loop {
                    let ji = next[0].fetch_add(1, Ordering::Relaxed);
                    if ji >= jobs.len() {
                        break;
                    }
                    for (i, &r) in jobs[ji].rows.iter().enumerate() {
                        let (src, d) = (rows[r as usize], off[ji] + i);
                        std::ptr::copy_nonoverlapping(src.x, xg.at(d * K), K);
                        std::ptr::copy_nonoverlapping(src.sc, scg.at(d * B), B);
                        std::ptr::copy_nonoverlapping(src.su, sug.at(d * B), B);
                    }
                }
                bar.wait();
                // ① gate_up → SwiGLU → A8 (전문가×블록, 토큰 16행 타일 연속).
                loop {
                    let t = next[1].fetch_add(1, Ordering::Relaxed);
                    if t >= tasks12 {
                        break;
                    }
                    let (ji, blk) = (t / B, (t % B) as i32);
                    let j = &jobs[ji];
                    let mut s0 = 0usize;
                    while s0 < j.rows.len() {
                        let mt = (j.rows.len() - s0).min(HY41_MAX_M);
                        let d = off[ji] + s0;
                        hy41_avx2_run_expert_stage1_blk(
                            &j.gate_up, &j.down, xg.at(d * K), scg.at(d * B), sug.at(d * B),
                            mt as i32, blk, a_dn.at(d * K), sc_dn.at(d * B), su_dn.at(d * B),
                        );
                        s0 += mt;
                    }
                }
                bar.wait();
                // ② down → 가중 출력.
                loop {
                    let t = next[2].fetch_add(1, Ordering::Relaxed);
                    if t >= tasks12 {
                        break;
                    }
                    let (ji, blk) = (t / B, (t % B) as i32);
                    let j = &jobs[ji];
                    let mut s0 = 0usize;
                    while s0 < j.rows.len() {
                        let mt = (j.rows.len() - s0).min(HY41_MAX_M);
                        let d = off[ji] + s0;
                        hy41_avx2_run_expert_stage2_blk(
                            &j.down, a_dn.at(d * K), sc_dn.at(d * B), su_dn.at(d * B),
                            mt as i32, j.w.as_ptr().add(s0), blk, part.at(d * K),
                        );
                        s0 += mt;
                    }
                }
                bar.wait();
                // ③ 토큰별 합산(8토큰 단위).
                loop {
                    let t0 = next[3].fetch_add(8, Ordering::Relaxed);
                    if t0 >= nt {
                        break;
                    }
                    for t in t0..(t0 + 8).min(nt) {
                        let dst = std::slice::from_raw_parts_mut(yp.at(t * K), K);
                        dst.fill(0.0);
                        for &r in &csr[csr_off[t] as usize..csr_off[t + 1] as usize] {
                            let src = std::slice::from_raw_parts(part.at(r as usize * K).cast_const(), K);
                            for (a, b) in dst.iter_mut().zip(src) {
                                *a += b;
                            }
                        }
                    }
                }
            });
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    extern "C" {
        fn hy41_avx2_gemm(
            t: *const Hy41Avx2Tensor,
            a: *const i8,
            scales: *const f32,
            sums: *const i32,
            m_tokens: i32,
            y: *mut f32,
        );
    }

    /// 게이트: V=4 무부호 코덱(fq1p75/fq2/fq2p5/fq3/fq3p5/fq4/fq4p5 = C5..11) AVX2 GEMM
    /// == 스칼라 참조(ds-core `decode_fq_tile` + 정수 내적 + 동일 부동소수 순서) 비트 일치, M=1/3/5.
    #[test]
    fn fq_gemm_matches_scalar_reference_m135() {
        if !avx2_available() {
            return;
        }
        use ds_core::fitq2_pack::{decode_fq_tile, FqCode};
        const CENTRE: [f32; 16] = [
            1.5, 1.0, 7.5, 15.0, 15.0, 15.0, 22.5, 22.5, 19.0, 21.0, 28.5, 28.5, -13.5, -30.5,
            -8.0, 0.0,
        ];
        let mut rng: u64 = 0x1234_5678_9abc_def1;
        let mut next_u32 = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng as u32
        };
        let (n, k) = (256usize, 384usize);
        let (rows16, ktiles, nb) = (n / 16, k / 16, k / 128);
        for cid in 5u32..=11 {
            let code = FqCode::from_code_id(cid).unwrap();
            let wpt = code.words_per_tile();
            let streams: Vec<u32> = (0..rows16 * ktiles * wpt).map(|_| next_u32()).collect();
            let s_row: Vec<f32> = (0..n).map(|i| 0.01 + (i % 13) as f32 * 0.003).collect();
            let t = Hy41Avx2Tensor::new(
                cid,
                n as u32,
                k as u32,
                0.125,
                streams.as_ptr().cast(),
                s_row.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
            );
            let mut q = vec![0u8; n * k];
            for ct in 0..ktiles {
                for tr in 0..rows16 {
                    let off = (ct * rows16 + tr) * wpt;
                    let tile = decode_fq_tile(code, &streams[off..off + wpt]).unwrap();
                    for r in 0..16 {
                        let dst = (tr * 16 + r) * k + ct * 16;
                        q[dst..dst + 16].copy_from_slice(&tile[r * 16..r * 16 + 16]);
                    }
                }
            }
            for m in [1usize, 3, 5] {
                let x: Vec<i8> = (0..m * k).map(|_| ((next_u32() % 255) as i32 - 127) as i8).collect();
                let sc: Vec<f32> = (0..m * nb).map(|i| 0.01 + 0.001 * i as f32).collect();
                let sm: Vec<i32> = (0..m * nb)
                    .map(|i| {
                        let base = (i / nb) * k + (i % nb) * 128;
                        x[base..base + 128].iter().map(|&v| v as i32).sum()
                    })
                    .collect();
                let mut y = vec![0.0f32; m * n];
                unsafe {
                    hy41_avx2_gemm(&t, x.as_ptr(), sc.as_ptr(), sm.as_ptr(), m as i32, y.as_mut_ptr())
                };
                for tk in 0..m {
                    for r in 0..n {
                        let mut acc = 0.0f32;
                        for b in 0..nb {
                            let qa = &q[r * k + b * 128..r * k + b * 128 + 128];
                            let xa = &x[tk * k + b * 128..tk * k + b * 128 + 128];
                            let dot: i32 = qa.iter().zip(xa).map(|(&a, &b)| a as i32 * b as i32).sum();
                            let bias = CENTRE[cid as usize] * sm[tk * nb + b] as f32;
                            acc = sc[tk * nb + b].mul_add(dot as f32 - bias, acc);
                        }
                        acc *= s_row[r] * 0.125;
                        assert_eq!(acc.to_bits(), y[tk * n + r].to_bits(), "C={cid} M={m} t={tk} r={r}");
                    }
                }
            }
        }
    }

    /// 게이트: 3.05bpw 원본 코덱(C7 fq2p5 / C8 fq3 / C9 fq3p5) → Q4_0 g32 변환 GEMM이 원본
    /// FITQ2 GEMM과 가깝다(M=1/3/5 출력 cos, 가중치 단위 cos·손실 그룹 비율 출력).
    #[test]
    fn q4g32_gemm_close_to_fitq2_m135() {
        if !avx2_available() {
            return;
        }
        let mut rng: u64 = 0x5151_a0a0_1234_9876;
        let mut next_u32 = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng as u32
        };
        let (n, k) = (256usize, HY41_INTER);
        let nb = k / 128;
        let wpt = [4usize, 6, 8, 10, 12, 14, 16, 20, 24, 28];
        let cos = |a: &[f32], b: &[f32]| {
            let d: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
            let na: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum();
            let nb: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum();
            d / (na.sqrt() * nb.sqrt()).max(1e-30)
        };
        for cid in [7u32, 8, 9] {
            let streams: Vec<u32> = (0..(n / 16) * (k / 16) * wpt[cid as usize]).map(|_| next_u32()).collect();
            let s_row: Vec<f32> = (0..n).map(|i| 0.01 + (i % 13) as f32 * 0.003).collect();
            let t = Hy41Avx2Tensor::new(
                cid, n as u32, k as u32, 0.125, streams.as_ptr().cast(), s_row.as_ptr(),
                std::ptr::null(), std::ptr::null(),
            );
            let mut buf = vec![0u8; fast_row_bytes(HY41_CODE_Q4G32, k) * n];
            let lossy = unsafe { fast_convert(&t, HY41_CODE_Q4G32, &mut buf) }.unwrap();
            let tq = fast_tensor(&t, HY41_CODE_Q4G32, buf.as_ptr());
            tq.validate("q4").unwrap();
            for m in [1usize, 3, 5] {
                let x: Vec<i8> = (0..m * k).map(|_| ((next_u32() % 255) as i32 - 127) as i8).collect();
                let sc: Vec<f32> = (0..m * nb).map(|i| 0.01 + 0.001 * (i % 7) as f32).collect();
                let sm: Vec<i32> = (0..m * nb)
                    .map(|i| {
                        let base = (i / nb) * k + (i % nb) * 128;
                        x[base..base + 128].iter().map(|&v| v as i32).sum()
                    })
                    .collect();
                let (mut y0, mut y1) = (vec![0.0f32; m * n], vec![0.0f32; m * n]);
                unsafe {
                    hy41_avx2_gemm(&t, x.as_ptr(), sc.as_ptr(), sm.as_ptr(), m as i32, y0.as_mut_ptr());
                    hy41_avx2_gemm(&tq, x.as_ptr(), sc.as_ptr(), sm.as_ptr(), m as i32, y1.as_mut_ptr());
                }
                let c = cos(&y0, &y1);
                eprintln!(
                    "Q4G32_COS code={cid} M={m} cos={c:.6} lossy_groups={lossy}/{}",
                    n * k / 32
                );
                assert!(c > 0.98, "code={cid} M={m}: Q4 cos {c}");
            }
        }
    }

    #[test]
    fn scratch_bytes_grows_with_m() {
        let a = scratch_bytes(1);
        let b = scratch_bytes(8);
        assert!(a > 0);
        assert!(b > a);
    }

    #[test]
    fn decode_plain8_xors_0x80() {
        if !avx2_available() {
            return;
        }
        let mut raw = [0u8; 256];
        for (i, v) in raw.iter_mut().enumerate() {
            *v = (i as u8).wrapping_mul(3).wrapping_add(7);
        }
        let mut words = [0u32; 64];
        for i in 0..64 {
            words[i] =
                u32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]]);
        }
        let out = decode_tile(15, &words).unwrap();
        for i in 0..256 {
            assert_eq!(out[i], raw[i] ^ 0x80);
        }
    }

    #[test]
    fn doorbell_publish_and_wait() {
        let slot = Arc::new(Hy41DoorbellSlot::new());
        let s2 = Arc::clone(&slot);
        let h = thread::spawn(move || {
            while s2.seq.load(Ordering::Acquire) != 7 {
                std::hint::spin_loop();
            }
            assert_eq!(s2.layer_id.load(Ordering::Relaxed), 3);
            assert_eq!(s2.n_cold.load(Ordering::Relaxed), 4);
            s2.done_seq.store(7, Ordering::Release);
        });
        slot.publish(7, 3, 8, 4, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000);
        assert!(slot.wait_done(7));
        h.join().unwrap();
    }

    #[test]
    fn pool_empty_batch_zeroes_output() {
        let mut pool = match Hy41CpuExpertPool::with_threads(2) {
            Ok(p) => p,
            Err(_) => return, // AVX2 없는 환경 스킵
        };
        let x = [0i8; HY41_INTER];
        let sc = [0.0f32; HY41_A8_BLOCKS];
        let sm = [0i32; HY41_A8_BLOCKS];
        let mut y = [1.0f32; HY41_INTER];
        let mut req = ColdBatchRequest {
            m_tokens: 1,
            experts: &[],
            x_i8: &x,
            scale_a: &sc,
            sum_a: &sm,
            y_out: &mut y,
        };
        let st = unsafe { pool.run_batch(&mut req) }.unwrap();
        assert_eq!(st.n_experts, 0);
        assert!(y.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn row_split_matches_single_thread_bit_exact() {
        check_row_split(true);
    }

    #[test]
    fn rot_out_one_row_split_matches_single_thread() {
        check_row_split(false);
    }

    fn check_row_split(rotate: bool) {
        if !avx2_available() {
            return;
        }
        let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_u32 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng as u32
        };
        let wpt = [4usize, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48, 64];
        let m = 2usize;
        let mut x = vec![0i8; m * HY41_INTER];
        for v in &mut x {
            *v = ((next_u32() % 251) as i32 - 125) as i8;
        }
        let mut sc = vec![0.02f32; m * HY41_A8_BLOCKS];
        let mut sm = vec![0i32; m * HY41_A8_BLOCKS];
        for t in 0..m {
            for b in 0..HY41_A8_BLOCKS {
                sc[t * HY41_A8_BLOCKS + b] = 0.015 + 0.002 * b as f32;
                let base = t * HY41_INTER + b * 128;
                sm[t * HY41_A8_BLOCKS + b] = x[base..base + 128].iter().map(|&v| v as i32).sum();
            }
        }
        // 혼합 코덱 3개(fq2, fq3, plain8) < 4스레드 → split_mode 자동 진입 검증.
        let cids = if rotate { [6u32, 8u32, 15u32] } else { [7, 8, 9] };
        let mut bufs = Vec::new();
        let mut jobs = Vec::new();
        for (ei, &cid) in cids.iter().enumerate() {
            let gu_w = (HY41_INTER / 16) * (HY41_HIDDEN / 16) * wpt[cid as usize];
            let dn_w = (HY41_INTER / 16) * (HY41_INTER / 16) * wpt[cid as usize];
            let gu_s: Vec<u32> = (0..gu_w).map(|_| next_u32()).collect();
            let dn_s: Vec<u32> = (0..dn_w).map(|_| next_u32()).collect();
            let gu_r = vec![0.02f32; HY41_HIDDEN];
            let dn_r = vec![0.03f32; HY41_INTER];
            let gu_os: Vec<u32> = (0..HY41_HIDDEN / 32).map(|_| next_u32()).collect();
            let dn_os: Vec<u32> = (0..HY41_INTER / 32).map(|_| next_u32()).collect();
            let dn_is: Vec<u32> = (0..HY41_INTER / 32).map(|_| next_u32()).collect();
            bufs.push((gu_s, dn_s, gu_r, dn_r, gu_os, dn_os, dn_is, ei));
        }
        for (gu_s, dn_s, gu_r, dn_r, gu_os, dn_os, dn_is, ei) in &bufs {
            let cid = cids[*ei];
            let gu = Hy41Avx2Tensor::new(
                cid,
                HY41_HIDDEN as u32,
                HY41_INTER as u32,
                0.125,
                gu_s.as_ptr().cast(),
                gu_r.as_ptr(),
                if rotate { gu_os.as_ptr() } else { std::ptr::null() },
                std::ptr::null(),
            );
            let dn = Hy41Avx2Tensor::new(
                cid,
                HY41_INTER as u32,
                HY41_INTER as u32,
                0.125,
                dn_s.as_ptr().cast(),
                dn_r.as_ptr(),
                if rotate { dn_os.as_ptr() } else { std::ptr::null() },
                dn_is.as_ptr(),
            );
            jobs.push(ColdExpertJob::new(gu, dn).with_weights(&[0.25 + 0.1 * *ei as f32, 0.35]));
        }
        let mut y_ref = vec![0.0f32; m * HY41_INTER];
        let mut y_one = vec![0.0f32; m * HY41_INTER];
        let mut scratch = vec![0u8; scratch_bytes(m)];
        for job in &jobs {
            unsafe {
                run_expert_batch(
                    &job.gate_up,
                    &job.down,
                    &x,
                    &sc,
                    &sm,
                    m,
                    &job.router_w,
                    &mut y_one,
                    &mut scratch,
                )
            }
            .unwrap();
            for (d, s) in y_ref.iter_mut().zip(&y_one) {
                *d += *s;
            }
        }
        let mut y_pool = vec![0.0f32; m * HY41_INTER];
        let mut pool = Hy41CpuExpertPool::with_threads(4).unwrap();
        let mut req = ColdBatchRequest {
            m_tokens: m,
            experts: &jobs,
            x_i8: &x,
            scale_a: &sc,
            sum_a: &sm,
            y_out: &mut y_pool,
        };
        unsafe { pool.run_batch(&mut req) }.unwrap();
        for (i, (a, b)) in y_ref.iter().zip(&y_pool).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "bit mismatch at {i}: {a} vs {b}");
        }
    }

    /// 랜덤 혼합 코덱 전문가 n개(소유 버퍼 + 잡) 생성.
    #[allow(clippy::type_complexity)]
    fn make_jobs(
        n: usize,
        m: usize,
        next_u32: &mut dyn FnMut() -> u32,
    ) -> (Vec<(Vec<u32>, Vec<u32>, Vec<f32>, Vec<f32>, Vec<u32>, Vec<u32>, Vec<u32>)>, Vec<ColdExpertJob>) {
        let wpt = [4usize, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48, 64];
        let codes = [5u32, 6, 7, 8, 9, 10, 11, 12, 13];
        let mut bufs = Vec::new();
        for _ in 0..n {
            let cid = codes[(next_u32() as usize) % codes.len()];
            let gu_w = (HY41_INTER / 16) * (HY41_HIDDEN / 16) * wpt[cid as usize];
            let dn_w = (HY41_INTER / 16) * (HY41_INTER / 16) * wpt[cid as usize];
            bufs.push((
                (0..gu_w).map(|_| next_u32()).collect::<Vec<u32>>(),
                (0..dn_w).map(|_| next_u32()).collect::<Vec<u32>>(),
                (0..HY41_HIDDEN).map(|i| 0.01 + (i % 7) as f32 * 0.002).collect::<Vec<f32>>(),
                (0..HY41_INTER).map(|i| 0.02 + (i % 5) as f32 * 0.003).collect::<Vec<f32>>(),
                (0..HY41_HIDDEN / 32).map(|_| next_u32()).collect::<Vec<u32>>(),
                (0..HY41_INTER / 32).map(|_| next_u32()).collect::<Vec<u32>>(),
                (0..HY41_INTER / 32).map(|_| next_u32()).collect::<Vec<u32>>(),
            ));
            let _ = cid;
        }
        let mut jobs = Vec::new();
        for (ei, (gu_s, dn_s, gu_r, dn_r, gu_os, dn_os, dn_is)) in bufs.iter().enumerate() {
            let cid = [5u32, 6, 7, 8, 9, 10, 11, 12, 13]
                .into_iter()
                .find(|&c| gu_s.len() == (HY41_INTER / 16) * (HY41_HIDDEN / 16) * wpt[c as usize])
                .unwrap();
            let gu = Hy41Avx2Tensor::new(
                cid,
                HY41_HIDDEN as u32,
                HY41_INTER as u32,
                0.125,
                gu_s.as_ptr().cast(),
                gu_r.as_ptr(),
                gu_os.as_ptr(),
                std::ptr::null(),
            );
            let dn = Hy41Avx2Tensor::new(
                cid,
                HY41_INTER as u32,
                HY41_INTER as u32,
                0.125,
                dn_s.as_ptr().cast(),
                dn_r.as_ptr(),
                dn_os.as_ptr(),
                dn_is.as_ptr(),
            );
            // 토큰 일부 비활성(희소 압축 경로)과 전체 활성을 섞는다.
            let w: Vec<f32> = (0..m)
                .map(|t| if m > 1 && (t + ei) % 3 == 1 { 0.0 } else { 0.05 + 0.01 * (t + ei) as f32 })
                .collect();
            jobs.push(ColdExpertJob::new(gu, dn).with_weights(&w));
        }
        (bufs, jobs)
    }

    /// 게이트: 희소 토큰 러너(전문가×블록, 16행 타일, 토큰 40개) == 토큰별 단일 실행 합산(전문가 순) 비트 일치.
    #[test]
    fn sparse_tokens_match_per_token_bit_exact() {
        if !avx2_available() {
            return;
        }
        let mut rng: u64 = 0x5eed_0bad_cafe_f00d;
        let mut next_u32 = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng as u32
        };
        let nt = 40usize;
        let mut x = vec![0i8; nt * HY41_INTER];
        for v in &mut x {
            *v = ((next_u32() % 251) as i32 - 125) as i8;
        }
        let mut sc = vec![0f32; nt * HY41_A8_BLOCKS];
        let mut sm = vec![0i32; nt * HY41_A8_BLOCKS];
        for t in 0..nt {
            for b in 0..HY41_A8_BLOCKS {
                sc[t * HY41_A8_BLOCKS + b] = 0.01 + 0.001 * ((t + b) % 9) as f32;
                let base = t * HY41_INTER + b * 128;
                sm[t * HY41_A8_BLOCKS + b] = x[base..base + 128].iter().map(|&v| v as i32).sum();
            }
        }
        let (_bufs, cold) = make_jobs(5, 1, &mut next_u32);
        let jobs: Vec<SparseExpertJob> = cold
            .iter()
            .enumerate()
            .map(|(e, c)| {
                let rows: Vec<u32> = (0..nt as u32).filter(|&t| (t as usize * 7 + e) % 3 != 0).collect();
                let w = rows.iter().map(|&t| 0.05 + 0.001 * t as f32).collect();
                SparseExpertJob { gate_up: c.gate_up, down: c.down, rows, w }
            })
            .collect();
        let mut y_ref = vec![0f32; nt * HY41_INTER];
        let mut y_one = vec![0f32; HY41_INTER];
        let mut scratch = vec![0u8; scratch_bytes(1)];
        for j in &jobs {
            for (&t, &w) in j.rows.iter().zip(&j.w) {
                let t = t as usize;
                let (xr, br) = (t * HY41_INTER..(t + 1) * HY41_INTER, t * HY41_A8_BLOCKS..(t + 1) * HY41_A8_BLOCKS);
                unsafe {
                    run_expert_batch(
                        &j.gate_up, &j.down, &x[xr.clone()], &sc[br.clone()], &sm[br], 1, &[w], &mut y_one,
                        &mut scratch,
                    )
                }
                .unwrap();
                for (d, s) in y_ref[xr].iter_mut().zip(&y_one) {
                    *d += *s;
                }
            }
        }
        let rows: Vec<A8Row> = (0..nt)
            .map(|t| A8Row {
                x: x[t * HY41_INTER..].as_ptr(),
                sc: sc[t * HY41_A8_BLOCKS..].as_ptr(),
                su: sm[t * HY41_A8_BLOCKS..].as_ptr(),
            })
            .collect();
        let mut scr = SparseScratch::default();
        for threads in [1usize, 7] {
            let mut y = vec![1f32; nt * HY41_INTER];
            unsafe { run_sparse_tokens(&mut scr, threads, &jobs, &rows, &mut y) }.unwrap();
            let bad = y_ref.iter().zip(&y).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(bad, 0, "threads={threads}: 비트 불일치 {bad}개");
        }
    }

    /// 게이트: 단일 스레드 기준 vs 12스레드 풀(행 분할 n<12 / 전문가 단위) 비트 일치.
    /// Miss 1, 2, 4, 6, 11 × M 1, 4, 8.
    #[test]
    fn row_split_matrix_bit_exact() {
        if !avx2_available() {
            return;
        }
        let mut rng: u64 = 0x1234_5678_9abc_def1;
        let mut next_u32 = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng as u32
        };
        let mut pool = Hy41CpuExpertPool::with_threads(12).unwrap();
        for &m in &[1usize, 4, 8] {
            let mut x = vec![0i8; m * HY41_INTER];
            for v in &mut x {
                *v = ((next_u32() % 251) as i32 - 125) as i8;
            }
            let mut sc = vec![0f32; m * HY41_A8_BLOCKS];
            let mut sm = vec![0i32; m * HY41_A8_BLOCKS];
            for t in 0..m {
                for b in 0..HY41_A8_BLOCKS {
                    sc[t * HY41_A8_BLOCKS + b] = 0.01 + 0.001 * ((t + b) % 9) as f32;
                    let base = t * HY41_INTER + b * 128;
                    sm[t * HY41_A8_BLOCKS + b] = x[base..base + 128].iter().map(|&v| v as i32).sum();
                }
            }
            for &n in &[1usize, 2, 4, 6, 11] {
                let (_bufs, jobs) = make_jobs(n, m, &mut next_u32);
                let mut y_ref = vec![0f32; m * HY41_INTER];
                let mut y_one = vec![0f32; m * HY41_INTER];
                let mut scratch = vec![0u8; scratch_bytes(m)];
                for job in &jobs {
                    unsafe {
                        run_expert_batch(
                            &job.gate_up, &job.down, &x, &sc, &sm, m, &job.router_w, &mut y_one,
                            &mut scratch,
                        )
                    }
                    .unwrap();
                    for t in 0..m {
                        if job.router_w[t] == 0.0 {
                            continue;
                        }
                        let r = t * HY41_INTER..(t + 1) * HY41_INTER;
                        for (d, s) in y_ref[r.clone()].iter_mut().zip(&y_one[r]) {
                            *d += *s;
                        }
                    }
                }
                let mut y_pool = vec![0f32; m * HY41_INTER];
                let mut req = ColdBatchRequest {
                    m_tokens: m,
                    experts: &jobs,
                    x_i8: &x,
                    scale_a: &sc,
                    sum_a: &sm,
                    y_out: &mut y_pool,
                };
                unsafe { pool.run_batch(&mut req) }.unwrap();
                let bad = y_ref
                    .iter()
                    .zip(&y_pool)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(bad, 0, "n={n} m={m}: 비트 불일치 {bad}개");
            }
        }
    }

    /// 게이트: 고속 포맷(Q6/Q5) 단일 스레드 == 12스레드 풀(행 분할·전문가 단위) 비트 일치
    /// + 원본 FITQ2 대비 cos(합성 무작위 코드: 고비트 코덱 12/13이 섞여 실모델보다 가혹).
    #[test]
    fn fast_format_row_split_bit_exact_and_close() {
        if !avx2_available() {
            return;
        }
        let mut rng: u64 = 0x0bad_cafe_f00d_1234;
        let mut next_u32 = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng as u32
        };
        let mut pool = Hy41CpuExpertPool::with_threads(12).unwrap();
        for &code in &[HY41_CODE_Q6G32, HY41_CODE_Q5G32, HY41_CODE_Q4G32] {
            for &m in &[1usize, 3, 4, 5, 8] {
                let mut x = vec![0i8; m * HY41_INTER];
                for v in &mut x {
                    *v = ((next_u32() % 251) as i32 - 125) as i8;
                }
                let mut sc = vec![0f32; m * HY41_A8_BLOCKS];
                let mut sm = vec![0i32; m * HY41_A8_BLOCKS];
                for t in 0..m {
                    for b in 0..HY41_A8_BLOCKS {
                        sc[t * HY41_A8_BLOCKS + b] = 0.01 + 0.001 * ((t + b) % 9) as f32;
                        let base = t * HY41_INTER + b * 128;
                        sm[t * HY41_A8_BLOCKS + b] = x[base..base + 128].iter().map(|&v| v as i32).sum();
                    }
                }
                for &n in &[1usize, 4, 11, 13] {
                    let (_bufs, jobs) = make_jobs(n, m, &mut next_u32);
                    let mut fast_bufs: Vec<Vec<u8>> = Vec::new();
                    let mut fast_jobs = Vec::new();
                    for j in &jobs {
                        let mut buf = vec![0u8; fast_expert_bytes(code)];
                        let gb = fast_row_bytes(code, HY41_INTER) * HY41_HIDDEN;
                        unsafe {
                            fast_convert(&j.gate_up, code, &mut buf[..gb]).unwrap();
                            fast_convert(&j.down, code, &mut buf[gb..]).unwrap();
                        }
                        let mut fj = *j;
                        fj.gate_up = fast_tensor(&j.gate_up, code, buf.as_ptr());
                        fj.down = fast_tensor(&j.down, code, unsafe { buf.as_ptr().add(gb) });
                        fj.gate_up.validate("fast.gate_up").unwrap();
                        fast_jobs.push(fj);
                        fast_bufs.push(buf);
                    }
                    let single = |js: &[ColdExpertJob]| {
                        let mut y_ref = vec![0f32; m * HY41_INTER];
                        let mut y_one = vec![0f32; m * HY41_INTER];
                        let mut scratch = vec![0u8; scratch_bytes(m)];
                        for job in js {
                            unsafe {
                                run_expert_batch(
                                    &job.gate_up, &job.down, &x, &sc, &sm, m, &job.router_w,
                                    &mut y_one, &mut scratch,
                                )
                            }
                            .unwrap();
                            for t in 0..m {
                                if job.router_w[t] == 0.0 {
                                    continue;
                                }
                                let r = t * HY41_INTER..(t + 1) * HY41_INTER;
                                for (d, s) in y_ref[r.clone()].iter_mut().zip(&y_one[r]) {
                                    *d += *s;
                                }
                            }
                        }
                        y_ref
                    };
                    let y_fast1 = single(&fast_jobs);
                    let y_orig = single(&jobs);
                    let mut y_pool = vec![0f32; m * HY41_INTER];
                    let mut req = ColdBatchRequest {
                        m_tokens: m,
                        experts: &fast_jobs,
                        x_i8: &x,
                        scale_a: &sc,
                        sum_a: &sm,
                        y_out: &mut y_pool,
                    };
                    unsafe { pool.run_batch(&mut req) }.unwrap();
                    let bad = y_fast1
                        .iter()
                        .zip(&y_pool)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    assert_eq!(bad, 0, "code={code} n={n} m={m}: 비트 불일치 {bad}개");
                    let dot: f64 = y_fast1.iter().zip(&y_orig).map(|(a, b)| *a as f64 * *b as f64).sum();
                    let na: f64 = y_fast1.iter().map(|a| (*a as f64).powi(2)).sum();
                    let nb: f64 = y_orig.iter().map(|a| (*a as f64).powi(2)).sum();
                    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
                    // Q4는 합성 고비트 코덱(12/13)까지 섞인 가혹 조건이라 하한을 낮춘다(실모델 cos는 별도 게이트).
                    let floor = if code == HY41_CODE_Q4G32 { 0.95 } else { 0.99 };
                    eprintln!("FAST_SPLIT code={code} n={n} m={m} cos={cos:.6}");
                    assert!(cos > floor, "code={code} n={n} m={m}: cos {cos}");
                }
            }
        }
    }

    /// 무손실 격자: 정수 centre 코덱(5=fq1p75, 8=fq3, 9=fq3p5)은 `2(q-c)/2`가 Q6 6비트에
    /// 전부 들어가 손실 그룹 0개, fq1p75는 Q5에서도 0개여야 한다. 반정수 centre 코덱은 통계만 출력.
    #[test]
    fn fast_convert_lossless_grid() {
        if !avx2_available() {
            return;
        }
        let wpt = [4usize, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48];
        let mut rng: u64 = 77;
        for code in 5u32..=13 {
            let words: Vec<u32> = (0..(HY41_INTER / 16) * (HY41_INTER / 16) * wpt[code as usize])
                .map(|_| {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    rng as u32
                })
                .collect();
            let rows = vec![0.01f32; HY41_INTER];
            let signs = vec![0u32; HY41_INTER / 32];
            let t = Hy41Avx2Tensor::new(
                code, HY41_INTER as u32, HY41_INTER as u32, 1.0, words.as_ptr().cast(),
                rows.as_ptr(), signs.as_ptr(), signs.as_ptr(),
            );
            let groups = (HY41_INTER * HY41_INTER / 32) as u64;
            for fmt in [HY41_CODE_Q6G32, HY41_CODE_Q5G32, HY41_CODE_Q4G32] {
                let mut buf = vec![0u8; fast_row_bytes(fmt, HY41_INTER) * HY41_INTER];
                let lossy = unsafe { fast_convert(&t, fmt, &mut buf) }.unwrap();
                eprintln!("FAST_LOSSLESS code={code} fmt={fmt} lossy_groups={lossy}/{groups}");
                let must = (fmt == HY41_CODE_Q6G32 && matches!(code, 5 | 8 | 9))
                    || (fmt == HY41_CODE_Q5G32 && code == 5);
                if must {
                    assert_eq!(lossy, 0, "code {code} fmt {fmt}: 손실 그룹 {lossy}");
                }
                assert!(lossy <= groups);
            }
        }
    }

    /// 복사 태스크는 계산 전 처리되고, 그룹 완료가 poll로 관측되며, 결과 계산과 공존한다.
    #[test]
    fn copy_tasks_complete_and_poll() {
        let mut pool = match Hy41CpuExpertPool::with_threads(4) {
            Ok(p) => p,
            Err(_) => return,
        };
        let src: Vec<u8> = (0..3_000_000u32).map(|i| (i * 7 + 3) as u8).collect();
        let mut dst = vec![0u8; src.len()];
        let mut copies = Vec::new();
        let chunk = 256 * 1024;
        let mut off = 0;
        while off < src.len() {
            let n = (src.len() - off).min(chunk);
            copies.push(CopyTask {
                src: unsafe { src.as_ptr().add(off) },
                dst: unsafe { dst.as_mut_ptr().add(off) },
                len: n,
                group: (off / chunk) % 3,
            });
            off += n;
        }
        let x = [0i8; HY41_INTER];
        let sc = [0.0f32; HY41_A8_BLOCKS];
        let sm = [0i32; HY41_A8_BLOCKS];
        let mut y = [1.0f32; HY41_INTER];
        let mut req = ColdBatchRequest {
            m_tokens: 1,
            experts: &[],
            x_i8: &x,
            scale_a: &sc,
            sum_a: &sm,
            y_out: &mut y,
        };
        let mut seen = [false; 3];
        unsafe {
            pool.run_layer_with(0, &mut req, &copies, |done| {
                for (g, s) in seen.iter_mut().enumerate() {
                    *s |= done(g);
                }
            })
        }
        .unwrap();
        assert!(seen.iter().all(|&s| s), "그룹 완료 미관측");
        assert_eq!(src, dst);
        assert!(y.iter().all(|v| *v == 0.0));
    }
}
