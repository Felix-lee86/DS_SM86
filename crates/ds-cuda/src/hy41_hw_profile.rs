//! Hy4.1 하드웨어 자동 탐지·권장값(기동 1회, 목표 50 ms 미만).
//!
//! - 탐지: CPU 물리 코어, RAM 총량/가용량, 단일 스레드 RAM 읽기 대역폭(48 MiB, 20 ms 상한 프로브),
//!   GPU 이름·VRAM·SM 수(`CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT`), 모델 식별
//!   (`config.json`의 `dfly_logit_correction_rank == 128` → Hy4.1-flash, 전용 `hy41_heatmap.json` 매칭).
//! - 권장값은 [`recommend`] 순수 함수 하나에서 정한다. 명시 env가 항상 우선한다
//!   (`DS_HY41_CPU_THREADS`, `HY41_SPLITK_CTAS`, `HY41_VRAM_BUDGET_GIB`, `HY41_VRAM_SAFETY_MIB`,
//!   `HY41_CTX`, `HY41_PREFILL_CHUNK`, `HY41_PF_WIDE`, `HY41_BUS_SHARE`, `HY41_ENGRAM_MMAP`,
//!   `HY41_HOT_PRELOAD`). 적용 결과는 기동 시 `[hy41-hw]` 1줄 배너로 남긴다(env 지정 값은 `*`).
//! - 컨텍스트 상한은 [`HY41_MAX_CTX`] 하나로 엔진(`Hy41Exec`)·런타임·서버가 같이 쓴다.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;
/// 컨텍스트 상한 최대값(DSA INT8 KV 기준 256K ≈ 1.83 GiB). 엔진·런타임·서버 공통 단일 상한.
pub const HY41_MAX_CTX: usize = 262_144;
/// 컨텍스트 상한 최소값.
pub const HY41_MIN_CTX: usize = 128;
/// Hy4.1-flash 식별 키(`config.json` `dfly_logit_correction_rank`).
const HY41_FLASH_DFLY_RANK: u64 = 128;
/// 모델 디렉터리 전용 히트맵 파일명.
pub const HY41_HEATMAP_FILE: &str = "hy41_heatmap.json";
/// 저-RAM 판정 여유(`hy41_fast_cache::RAM_RESERVE`와 같은 16 GiB 규칙).
const LOW_RAM_RESERVE: u64 = 16 * GIB;

/// 탐지한 하드웨어 사양.
#[derive(Clone, Debug, PartialEq)]
pub struct HwInfo {
    pub phys_cores: usize,
    pub logical_cpus: usize,
    pub ram_total: u64,
    pub ram_avail: u64,
    /// 단일 스레드 순차 읽기 GB/s(프로브 실패 시 0).
    pub ram_bw_gbs: f64,
    pub gpu_name: String,
    pub vram_total: u64,
    pub sm_count: u32,
}

/// 모델 식별 결과.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelId {
    /// `dfly_logit_correction_rank == 128`이면 Hy4.1-flash.
    pub hy41_flash: bool,
    /// Hy4.1-flash로 식별되고 `<model_dir>/hy41_heatmap.json`이 있을 때만 Some.
    pub heatmap: Option<PathBuf>,
    /// 모델 디렉터리 `*.safetensors` 합계 바이트(저-RAM 판정용).
    pub weight_bytes: u64,
}

/// 하드웨어 기반 권장값(env 적용 전).
#[derive(Clone, Debug, PartialEq)]
pub struct Tuning {
    pub cpu_threads: usize,
    pub splitk_ctas: u32,
    pub vram_budget_gib: f64,
    pub vram_safety_mib: usize,
    pub ctx: usize,
    pub prefill_chunk: usize,
    pub pf_wide: usize,
    /// Engram 테이블 읽기: `true`=O_DIRECT(기본), `false`=mmap.
    pub engram_direct: bool,
    /// MemAvailable < 가중치 + 16 GiB → Tier 2(대배치 프리필 꺼짐) 경고.
    pub low_ram: bool,
}

/// split-K 목표 CTA = ⌊SM × 5/3⌋. 융합 m16/GEMV는 S = ⌈목표/T⌉(T = N/128)로 올림하므로
/// 2-CTA/SM 1-웨이브(2×SM) 안에 T≤24 올림 여유를 남긴다. 3090(82 SM) = 136(기존 실측값과 동일),
/// 2×SM=164는 o_proj(T=24)에서 168 CTA로 1-웨이브를 넘긴다.
pub fn splitk_for_sms(sm: u32) -> u32 {
    (sm.saturating_mul(5) / 3).max(1)
}

/// 공칭 VRAM(GiB 반올림): CUDA가 보고하는 총량은 드라이버 예약만큼 작다(3090: 24576 MiB → 23.6 GiB).
pub fn nominal_vram_gib(vram_total: u64) -> u64 {
    (vram_total + GIB / 2) / GIB
}

/// VRAM 기반 지연 할당 여유: 공칭 VRAM × 3/128(24 GiB → 576 MiB), 512..=1024 MiB.
pub fn safety_mib_for_vram(vram_total: u64) -> usize {
    (nominal_vram_gib(vram_total) * 1024 * 3 / 128).clamp(512, 1024) as usize
}

/// VRAM 기반 컨텍스트 상한(공칭): 20 GiB 미만 32K, 32 GiB 미만 128K, 이상 256K.
pub fn ctx_for_vram(vram_total: u64) -> usize {
    match nominal_vram_gib(vram_total) {
        0..=19 => 32_768,
        20..=31 => 131_072,
        _ => HY41_MAX_CTX,
    }
}

/// 하드웨어 → 권장값(순수 함수). `weight_bytes`는 저-RAM 판정에만 쓴다(0이면 판정 생략).
pub fn recommend(hw: &HwInfo, weight_bytes: u64) -> Tuning {
    let nominal = nominal_vram_gib(hw.vram_total);
    Tuning {
        cpu_threads: hw.phys_cores.clamp(1, 64),
        splitk_ctas: splitk_for_sms(hw.sm_count),
        // 실제 예산은 실행기에서 `free - reserve`로 다시 클램프된다.
        vram_budget_gib: nominal as f64,
        vram_safety_mib: safety_mib_for_vram(hw.vram_total),
        ctx: ctx_for_vram(hw.vram_total),
        // 8K 청크 프리필 스크래치(~0.6 GiB)는 20 GiB 이상에서만 기본, 그 아래는 4K.
        prefill_chunk: if nominal >= 20 { 8192 } else { 4096 },
        // SWA 링 512행이 물리 상한(타일 내 링 슬롯 충돌 방지).
        pf_wide: 512,
        engram_direct: true,
        low_ram: weight_bytes > 0 && hw.ram_avail < weight_bytes.saturating_add(LOW_RAM_RESERVE),
    }
}

/// `config.json` 텍스트로 Hy4.1-flash 여부를 판정한다.
pub fn is_hy41_flash_config(config_json: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(config_json)
        .ok()
        .and_then(|v| v.get("dfly_logit_correction_rank").and_then(|r| r.as_u64()))
        == Some(HY41_FLASH_DFLY_RANK)
}

/// 모델 디렉터리 식별(config.json·히트맵·가중치 바이트).
pub fn identify(model_dir: &Path) -> ModelId {
    let hy41_flash = std::fs::read_to_string(model_dir.join("config.json"))
        .map(|s| is_hy41_flash_config(&s))
        .unwrap_or(false);
    let heatmap = Some(model_dir.join(HY41_HEATMAP_FILE)).filter(|p| hy41_flash && p.is_file());
    let weight_bytes = std::fs::read_dir(model_dir)
        .map(|it| {
            it.flatten()
                .filter(|e| e.file_name().to_string_lossy().ends_with(".safetensors"))
                .filter_map(|e| e.metadata().ok().map(|m| m.len()))
                .sum()
        })
        .unwrap_or(0);
    ModelId { hy41_flash, heatmap, weight_bytes }
}

fn env_str(name: &str) -> Option<String> {
    std::env::var(name).ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
}

fn env_parse<T: std::str::FromStr>(name: &str) -> Option<T> {
    env_str(name).and_then(|v| v.parse::<T>().ok())
}

/// 명시 env(`HY41_CTX`, 범위 클램프) 또는 권장 컨텍스트 상한.
pub fn resolve_ctx(recommended: usize) -> usize {
    env_parse::<usize>("HY41_CTX")
        .map(|v| v.clamp(HY41_MIN_CTX, HY41_MAX_CTX))
        .unwrap_or_else(|| recommended.clamp(HY41_MIN_CTX, HY41_MAX_CTX))
}

/// 명시 env(`HY41_VRAM_BUDGET_GIB`, 양수) 또는 권장 VRAM 예산(GiB).
pub fn resolve_budget_gib(recommended: f64) -> f64 {
    env_parse::<f64>("HY41_VRAM_BUDGET_GIB")
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(recommended)
}

/// 명시 env(`HY41_VRAM_SAFETY_MIB`) 또는 VRAM 기반 여유.
pub fn resolve_safety_mib(vram_total: u64) -> usize {
    env_parse::<usize>("HY41_VRAM_SAFETY_MIB").unwrap_or_else(|| safety_mib_for_vram(vram_total))
}

/// 명시 env(`HY41_SPLITK_CTAS`, `0`=split-K 끔) 또는 SM 비례 목표.
pub fn resolve_splitk(sm: u32) -> u32 {
    env_parse::<u32>("HY41_SPLITK_CTAS").unwrap_or_else(|| splitk_for_sms(sm))
}

/// Hot 선적재 히트맵: `HY41_HOT_PRELOAD`가 있으면 그 값(빈 값 = 끔), 없으면 Hy4.1-flash 식별 시
/// `<model_dir>/hy41_heatmap.json`(파일이 있을 때만).
pub fn resolve_heatmap(model_dir: &Path) -> Option<PathBuf> {
    match std::env::var("HY41_HOT_PRELOAD") {
        Ok(v) => Some(PathBuf::from(v.trim())).filter(|p| !p.as_os_str().is_empty()),
        Err(_) => identify(model_dir).heatmap,
    }
}

/// 기동 시 확정된 프로필(탐지 + 권장 + env 적용 결과).
#[derive(Clone, Debug)]
pub struct Hy41HwProfile {
    pub hw: HwInfo,
    pub model: ModelId,
    pub recommended: Tuning,
    /// env 적용 후 실제 값.
    pub effective: Tuning,
    pub detect_ms: f64,
    pub banner: String,
}

static PROFILE: OnceLock<Hy41HwProfile> = OnceLock::new();

/// 초기화된 프로필(미초기화면 None: 단위 시험 등).
pub fn get() -> Option<&'static Hy41HwProfile> {
    PROFILE.get()
}

/// 프리필 청크 기본값: 프로필이 있으면 권장값, 없으면 기존 512.
pub fn default_prefill_chunk() -> usize {
    get().map_or(512, |p| p.recommended.prefill_chunk)
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn ram_read_gbs() -> f64 {
    // 48 MiB(L3 초과) 익명 매핑에 THP를 권고해 폴트를 줄이고, 채운 뒤 1회 순차 읽기 시간을 잰다.
    extern "C" {
        fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
        fn munmap(addr: *mut u8, len: usize) -> i32;
        fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
    }
    const LEN: usize = 48 << 20;
    const PROT_RW: i32 = 0x1 | 0x2;
    const MAP_PRIVATE_ANON: i32 = 0x02 | 0x20;
    const MADV_HUGEPAGE: i32 = 14;
    // SAFETY: 익명 매핑을 이 함수 안에서만 읽고 쓰고 해제한다.
    unsafe {
        let p = mmap(std::ptr::null_mut(), LEN, PROT_RW, MAP_PRIVATE_ANON, -1, 0);
        if p.is_null() || p as isize == -1 {
            return 0.0;
        }
        madvise(p, LEN, MADV_HUGEPAGE);
        let words = std::slice::from_raw_parts_mut(p.cast::<u64>(), LEN / 8);
        for (i, w) in words.iter_mut().enumerate() {
            *w = i as u64;
        }
        let t = Instant::now();
        let mut acc = [0u64; 8];
        for chunk in words.chunks_exact(8) {
            for (a, &v) in acc.iter_mut().zip(chunk) {
                *a = a.wrapping_add(v);
            }
        }
        let s = t.elapsed().as_secs_f64();
        std::hint::black_box(acc);
        munmap(p, LEN);
        if s > 0.0 { LEN as f64 / s / 1e9 } else { 0.0 }
    }
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn ram_read_gbs() -> f64 {
    0.0
}

fn cpu_counts() -> (usize, usize) {
    let logical = std::thread::available_parallelism().map_or(1, |n| n.get());
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let phys = crate::hy41_cpu_avx2::physical_core_count();
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let phys = 0;
    (if phys > 0 { phys } else { (logical / 2).max(1) }, logical)
}

/// 탐지(<50 ms). VRAM은 물리 총량, SM은 장치 속성으로 읽는다.
pub fn detect(driver: &crate::driver::CudaDriver) -> HwInfo {
    let (phys_cores, logical_cpus) = cpu_counts();
    let mem = |k: &str| ds_core::fitq2_pack::meminfo_bytes(k).unwrap_or(0);
    let dev = driver.device(0).ok();
    let gpu_name = dev.and_then(|d| driver.device_name(d).ok()).unwrap_or_default();
    let sm_count = dev.and_then(|d| driver.device_sm_count(d).ok()).unwrap_or(0);
    // `cuDeviceTotalMem`(3090 = 23.6 GiB, 드라이버 예약 제외). 권장값은 공칭(GiB 반올림)으로 정한다.
    let vram_total = dev
        .and_then(|d| driver.device_total_mem_mib(d).ok())
        .map(|m| m as u64 * MIB)
        .filter(|&t| t > 0)
        .or_else(|| driver.mem_get_info().ok().map(|(_, total)| total))
        .unwrap_or(0);
    HwInfo {
        phys_cores,
        logical_cpus,
        ram_total: mem("MemTotal"),
        ram_avail: mem("MemAvailable"),
        ram_bw_gbs: ram_read_gbs(),
        gpu_name,
        vram_total,
        sm_count,
    }
}

fn effective_tuning(hw: &HwInfo, rec: &Tuning) -> (Tuning, Vec<&'static str>) {
    let mut set = Vec::new();
    let mut mark = |name: &'static str| {
        if env_str(name).is_some() {
            set.push(name);
        }
    };
    for name in [
        "DS_HY41_CPU_THREADS", "HY41_SPLITK_CTAS", "HY41_VRAM_BUDGET_GIB", "HY41_VRAM_SAFETY_MIB",
        "HY41_CTX", "HY41_PREFILL_CHUNK", "HY41_PF_WIDE", "HY41_BUS_SHARE", "HY41_ENGRAM_MMAP",
        "HY41_HOT_PRELOAD",
    ] {
        mark(name);
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let cpu_threads = crate::hy41_cpu_avx2::default_thread_count();
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let cpu_threads = rec.cpu_threads;
    let eff = Tuning {
        cpu_threads,
        splitk_ctas: resolve_splitk(hw.sm_count),
        vram_budget_gib: resolve_budget_gib(rec.vram_budget_gib),
        vram_safety_mib: resolve_safety_mib(hw.vram_total),
        ctx: resolve_ctx(rec.ctx),
        prefill_chunk: crate::hy41_exec::hy41_prefill_chunk_with(rec.prefill_chunk),
        pf_wide: crate::hy41_exec::hy41_pf_wide(),
        engram_direct: std::env::var("HY41_ENGRAM_MMAP").as_deref() != Ok("1"),
        low_ram: rec.low_ram,
    };
    (eff, set)
}

fn banner(hw: &HwInfo, model: &ModelId, eff: &Tuning, env_set: &[&str], ms: f64) -> String {
    let star = |name: &str| if env_set.contains(&name) { "*" } else { "" };
    let heat = std::env::var("HY41_HOT_PRELOAD")
        .ok()
        .map(|v| if v.trim().is_empty() { "off".to_string() } else { v.trim().to_string() })
        .or_else(|| model.heatmap.as_ref().map(|p| p.display().to_string()))
        .unwrap_or_else(|| "none".into());
    format!(
        "[hy41-hw] CPU {}C/{}T RAM {:.1}/{:.1}GiB bw {:.1}GB/s | GPU {} {}GiB({:.1}) {}SM | threads={}{} splitk={}{} \
         budget={:.1}GiB{} safety={}MiB{} ctx={}{} chunk={}{} wide={}{} bus={}{} engram={}{} | model={} heatmap={}{}{} | {:.1}ms",
        hw.phys_cores,
        hw.logical_cpus,
        hw.ram_avail as f64 / GIB as f64,
        hw.ram_total as f64 / GIB as f64,
        hw.ram_bw_gbs,
        if hw.gpu_name.is_empty() { "-" } else { &hw.gpu_name },
        nominal_vram_gib(hw.vram_total),
        hw.vram_total as f64 / GIB as f64,
        hw.sm_count,
        eff.cpu_threads,
        star("DS_HY41_CPU_THREADS"),
        eff.splitk_ctas,
        star("HY41_SPLITK_CTAS"),
        eff.vram_budget_gib,
        star("HY41_VRAM_BUDGET_GIB"),
        eff.vram_safety_mib,
        star("HY41_VRAM_SAFETY_MIB"),
        eff.ctx,
        star("HY41_CTX"),
        eff.prefill_chunk,
        star("HY41_PREFILL_CHUNK"),
        eff.pf_wide,
        star("HY41_PF_WIDE"),
        env_str("HY41_BUS_SHARE").unwrap_or_else(|| "auto".into()),
        star("HY41_BUS_SHARE"),
        if eff.engram_direct { "O_DIRECT" } else { "mmap" },
        star("HY41_ENGRAM_MMAP"),
        if model.hy41_flash { "Hy4.1-flash(rank128)" } else { "미식별" },
        heat,
        star("HY41_HOT_PRELOAD"),
        if eff.low_ram { " | 경고: 저RAM → Tier2 O_DIRECT, 대배치 프리필 꺼짐" } else { "" },
        ms,
    )
}

/// 프로필을 1회 확정하고(탐지·권장·env 적용) 배너를 출력한다. 이후 호출은 같은 값을 돌려준다.
pub fn init(driver: &crate::driver::CudaDriver, model_dir: &Path) -> &'static Hy41HwProfile {
    PROFILE.get_or_init(|| {
        let t = Instant::now();
        let hw = detect(driver);
        let model = identify(model_dir);
        let recommended = recommend(&hw, model.weight_bytes);
        let detect_ms = t.elapsed().as_secs_f64() * 1e3;
        let (effective, env_set) = effective_tuning(&hw, &recommended);
        let banner = banner(&hw, &model, &effective, &env_set, detect_ms);
        eprintln!("{banner}");
        Hy41HwProfile { hw, model, recommended, effective, detect_ms, banner }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hw(vram_gib: u64, sm: u32, cores: usize, ram_avail_gib: u64) -> HwInfo {
        HwInfo {
            phys_cores: cores,
            logical_cpus: cores * 2,
            ram_total: 128 * GIB,
            ram_avail: ram_avail_gib * GIB,
            ram_bw_gbs: 10.0,
            gpu_name: "sim".into(),
            vram_total: vram_gib * GIB,
            sm_count: sm,
        }
    }

    /// 우리 서버(E5 12C/24T, 125.6 GiB, 3090 24 GiB 82 SM): 기존 최고 설정과 같아야 한다.
    #[test]
    fn hw_profile_24g_matches_tuned_server() {
        let mut real = hw(24, 82, 12, 105);
        real.vram_total = 24_165 * MIB; // CUDA 보고값(23.6 GiB) → 공칭 24 GiB
        assert_eq!(recommend(&real, 84 * GIB), recommend(&hw(24, 82, 12, 105), 84 * GIB));
        let t = recommend(&hw(24, 82, 12, 105), 84 * GIB);
        assert_eq!(t.cpu_threads, 12);
        assert_eq!(t.splitk_ctas, 136, "3090 82SM → 기존 실측 136");
        assert_eq!(t.vram_budget_gib, 24.0);
        assert_eq!(t.vram_safety_mib, 576);
        assert_eq!(t.ctx, 131_072);
        assert_eq!(t.prefill_chunk, 8192);
        assert_eq!(t.pf_wide, 512);
        assert!(t.engram_direct);
        assert!(!t.low_ram);
    }

    #[test]
    fn hw_profile_16g_and_32g() {
        let t16 = recommend(&hw(16, 46, 8, 60), 0);
        assert_eq!((t16.ctx, t16.prefill_chunk, t16.vram_safety_mib, t16.splitk_ctas), (32_768, 4096, 512, 76));
        assert_eq!(t16.vram_budget_gib, 16.0);
        let t32 = recommend(&hw(32, 170, 32, 200), 84 * GIB);
        assert_eq!((t32.ctx, t32.prefill_chunk, t32.vram_safety_mib, t32.cpu_threads), (HY41_MAX_CTX, 8192, 768, 32));
        assert_eq!(t32.splitk_ctas, 283);
        // 48 GiB 이상은 여유 상한 1024 MiB.
        assert_eq!(recommend(&hw(48, 142, 16, 200), 0).vram_safety_mib, 1024);
    }

    /// 저RAM: MemAvailable < 가중치 + 16 GiB면 경고(Engram은 O_DIRECT 유지).
    #[test]
    fn hw_profile_low_ram_flags_tier2() {
        let t = recommend(&hw(24, 82, 12, 64), 84 * GIB);
        assert!(t.low_ram && t.engram_direct);
        assert_eq!(t.ctx, 131_072, "컨텍스트는 VRAM 기준");
        assert!(!recommend(&hw(24, 82, 12, 64), 0).low_ram, "가중치 미상이면 판정 생략");
    }

    #[test]
    fn hw_profile_identifies_hy41_flash_by_dfly_rank() {
        assert!(is_hy41_flash_config(r#"{"model_type":"hy_v4_flash","dfly_logit_correction_rank":128}"#));
        assert!(!is_hy41_flash_config(r#"{"dfly_logit_correction_rank":64}"#));
        assert!(!is_hy41_flash_config(r#"{"model_type":"qwen4"}"#));
        assert!(!is_hy41_flash_config("not json"));
        let dir = std::env::temp_dir().join(format!("hy41-hw-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"dfly_logit_correction_rank":128}"#).unwrap();
        assert_eq!(identify(&dir).heatmap, None, "히트맵 파일 없음");
        std::fs::write(dir.join(HY41_HEATMAP_FILE), "{}").unwrap();
        std::fs::write(dir.join("model-00001.safetensors"), [0u8; 10]).unwrap();
        let id = identify(&dir);
        assert!(id.hy41_flash);
        assert_eq!(id.heatmap.as_deref(), Some(dir.join(HY41_HEATMAP_FILE).as_path()));
        assert_eq!(id.weight_bytes, 10);
        std::fs::write(dir.join("config.json"), r#"{"dfly_logit_correction_rank":64}"#).unwrap();
        assert_eq!(identify(&dir).heatmap, None, "미식별 모델은 히트맵 자동 매칭 안 함");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn hw_profile_splitk_wave_rule() {
        // S=⌈목표/24⌉, grid=24S가 2×SM(1-웨이브) 안에 들어가야 한다(o_proj N=3072).
        for sm in [28u32, 68, 82, 84, 108, 128] {
            let s = splitk_for_sms(sm).div_ceil(24);
            assert!(24 * s <= 2 * sm, "SM {sm}: grid {} > {}", 24 * s, 2 * sm);
        }
        assert!(24 * 164u32.div_ceil(24) > 164, "2×SM 목표는 1-웨이브 초과");
    }
}
