//! GPU 자동 감지 → VRAM 등급별 기본 프로파일(환경변수 미지정 항목만 채운다).
//!
//! 순수 로직(`resolve`/`resolve_with_free`)과 부수효과(`apply_from_env`)를 분리한다. 사용자가
//! 명시한 환경변수는 항상 최우선이며, 24GB+ 카드는 가용 VRAM에 따라 Near KV를 자동 주입한다
//! (>=23 GiB: 512K, 그 미만: 256K). 예산(`DS_VRAM_BUDGET_MIB`)을 명시하면 기존 저-VRAM 경로를 탄다.

use crate::low_vram::{
    parse_low_vram_budget, G12_AUTO_MIN_VRAM_MIB, G12_NEAR_CANDIDATES, G12_ROWS_CANDIDATES,
    LOW_VRAM_12G_MAX_MIB, LOW_VRAM_12G_NEAR_CELLS, LOW_VRAM_12G_ROWS,
    LOW_VRAM_16G_NEAR_CELLS, LOW_VRAM_16G_ROWS,
};

/// 12GB 등급 상한(전체 VRAM MiB). 12GB 카드는 ~12,288 MiB로 보고된다.
pub const TIER_12G_MAX_MIB: u32 = 13_312;
/// 16GB 등급 상한(전체 VRAM MiB).
pub const TIER_16G_MAX_MIB: u32 = 18_432;
/// 저-SM(RTX 3060 28 SM 등) 판정 상한.
pub const LOW_SM_MAX: u32 = 36;
/// 총 VRAM에서 예산으로 남겨 두는 여유(MiB) — 16GB 등급.
const BUDGET_MARGIN_MIB: u32 = 1024;
/// 12GB 등급 기본 컨텍스트(256K): 16~32GB RAM PC에서 Pinned KV·Host Embed·비전 합산 OOM 방지.
pub const G12_DEFAULT_MAX_CONTEXT: u32 = 262_144;
/// 12GB 등급 여유(MiB). RTX 3060 실측: 11,909-512=11,397 ≥ 실점유 11,053.
const BUDGET_MARGIN_12G_MIB: u32 = 512;
/// 24GB+ 등급 고속 자동 Near KV(512K): 가용 VRAM이 넉넉한 Linux 헤드리스(예: RTX 3090).
pub const G24_DEFAULT_NEAR_CELLS_HIGH: u32 = 524_288;
/// 24GB+ 등급 안전 자동 Near KV(256K): Windows WDDM/모니터 연결 등으로 가용 VRAM이 줄어든 경우.
pub const G24_DEFAULT_NEAR_CELLS_SAFE: u32 = 262_144;
/// 24GB+ 등급에서 512K 자동 선택 기준 가용 VRAM(MiB).
pub const G24_FREE_HIGH_THRESHOLD_MIB: u32 = 23_000;

/// VRAM 등급.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuTier {
    G12,
    G16,
    G24,
}

impl GpuTier {
    pub fn label(self) -> &'static str {
        match self {
            Self::G12 => "12G",
            Self::G16 => "16G",
            Self::G24 => "24G",
        }
    }
}

/// 감지된 `(total_vram_mib, sm_count)`로 정해지는 등급 분류.
pub fn tier_for(total_vram_mib: u32) -> GpuTier {
    if total_vram_mib <= TIER_12G_MAX_MIB {
        GpuTier::G12
    } else if total_vram_mib <= TIER_16G_MAX_MIB {
        GpuTier::G16
    } else {
        GpuTier::G24
    }
}

/// 해석된 프로파일(표시·검증용).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuProfile {
    pub vram_mib: u32,
    pub sm_count: u32,
    pub tier: GpuTier,
    /// 유효 VRAM 예산(MiB). 24G 등급이며 미지정이면 None(기존 동작).
    pub budget_mib: Option<u32>,
    pub host_embed: bool,
    pub ddtree: bool,
    pub m_cap: u32,
    pub near_cells: u32,
    pub low_sm: bool,
    /// 12GB 자동 산정 활성(가중치 적재 후 실가용 VRAM으로 행·Near를 확정). 이때 `m_cap`/`near_cells`는 상한 목표.
    pub auto_fit: bool,
}

/// 환경변수 조회 추상화(테스트 주입용).
pub type EnvGet<'a> = &'a dyn Fn(&str) -> Option<String>;

fn env_u32(get: EnvGet<'_>, key: &str) -> Option<u32> {
    get(key)?.trim().parse::<u32>().ok()
}

/// 프로파일을 계산하고, 미지정 환경변수에 넣을 `(키, 값)` 목록을 돌려준다.
///
/// 우선순위: 사용자 환경변수 > 예산(수동 `DS_VRAM_BUDGET_MIB` 또는 자동) 기본값.
pub fn resolve(vram_mib: u32, sm_count: u32, get: EnvGet<'_>) -> (GpuProfile, Vec<(&'static str, String)>) {
    resolve_with_free(vram_mib, Some(vram_mib), sm_count, get)
}

/// 가용 VRAM(`free_vram_mib`)까지 반영해 프로파일을 계산한다.
///
/// 24GB+ 등급(`DS_VRAM_BUDGET_MIB`·`DS_KV_RESIDENT` 모두 미지정)은 가용 VRAM이
/// `G24_FREE_HIGH_THRESHOLD_MIB` 이상이면 512K, 미만이면 256K를 `DS_KV_RESIDENT`에 주입한다.
/// `DS_MAX_CONTEXT`가 지정돼 있으면 그 값으로 상한을 둔다. 그 외 등급은 `resolve`와 동일하다.
pub fn resolve_with_free(
    vram_mib: u32,
    free_vram_mib: Option<u32>,
    sm_count: u32,
    get: EnvGet<'_>,
) -> (GpuProfile, Vec<(&'static str, String)>) {
    let tier = tier_for(vram_mib);
    let user_budget = parse_low_vram_budget(get("DS_VRAM_BUDGET_MIB").as_deref());
    let auto_budget = match tier {
        GpuTier::G24 => None,
        GpuTier::G12 => Some(vram_mib.saturating_sub(BUDGET_MARGIN_12G_MIB).max(1)),
        GpuTier::G16 => Some(vram_mib.saturating_sub(BUDGET_MARGIN_MIB).max(1)),
    };
    let budget = user_budget.or(auto_budget);
    let mut set: Vec<(&'static str, String)> = Vec::new();
    let mut put = |key: &'static str, val: String| {
        if get(key).is_none() {
            set.push((key, val));
        }
    };
    if user_budget.is_none() {
        if let Some(b) = auto_budget {
            put("DS_VRAM_BUDGET_MIB", b.to_string());
        }
    }
    let low = budget.map_or(false, |b| b <= LOW_VRAM_12G_MAX_MIB);
    // 24G+ 자동 Near: 예산·KV 모두 사용자 미지정일 때만.
    let g24_auto_near =
        tier == GpuTier::G24 && get("DS_VRAM_BUDGET_MIB").is_none() && get("DS_KV_RESIDENT").is_none();
    let g24_high_free = free_vram_mib.map_or(false, |f| f >= G24_FREE_HIGH_THRESHOLD_MIB);
    let (rows_def, near_def) = if low {
        (LOW_VRAM_12G_ROWS, LOW_VRAM_12G_NEAR_CELLS)
    } else if g24_auto_near {
        (
            LOW_VRAM_16G_ROWS,
            if g24_high_free { G24_DEFAULT_NEAR_CELLS_HIGH } else { G24_DEFAULT_NEAR_CELLS_SAFE },
        )
    } else {
        (LOW_VRAM_16G_ROWS, LOW_VRAM_16G_NEAR_CELLS)
    };
    // 12GB급 자동 산정: 자동 감지 12GB 등급(8GB급 제외), 예산 사용자 미지정일 때.
    // 사용자가 지정한 차원(DS_FITQ_PREFILL_ROWS / DS_KV_RESIDENT)은 자동 대상에서 뺀다.
    let auto_rows = get("DS_FITQ_PREFILL_ROWS").is_none();
    let auto_near = get("DS_KV_RESIDENT").is_none();
    let g12_auto = tier == GpuTier::G12
        && user_budget.is_none()
        && vram_mib > G12_AUTO_MIN_VRAM_MIB
        && (auto_rows || auto_near);
    let g12_auto_val = match (auto_rows, auto_near) {
        (true, true) => "rows,near",
        (true, false) => "rows",
        _ => "near",
    };
    let auto_fit = g12_auto
        && crate::low_vram::parse_g12_auto_fit(get("DS_G12_AUTO_FIT").as_deref().or(Some(g12_auto_val)))
            != (false, false);
    let m_cap = env_u32(get, "DS_FITQ_PREFILL_ROWS").unwrap_or(rows_def);
    let near_cells = env_u32(get, "DS_KV_RESIDENT").unwrap_or(near_def);
    let ddtree = match get("DS_DDTREE") {
        Some(v) => !matches!(v.trim(), "0" | "false" | "FALSE" | "off" | "OFF"),
        None => !low,
    };
    let mut g24_near_set: Option<u32> = None;
    if budget.is_some() {
        if g12_auto {
            // 행은 엔진이 가중치 적재 후 정한다(미확정 시 예산 등급 기본 512행).
            put("DS_G12_AUTO_FIT", g12_auto_val.to_string());
        } else {
            put("DS_FITQ_PREFILL_ROWS", rows_def.to_string());
        }
        // kv_resident가 max_context를 넘으면 설정 검증이 실패하므로 max_context로 상한을 둔다.
        // 12G 등급은 사용자가 미지정이면 256K를 기본으로 채운다(사용자 값 최우선).
        if tier == GpuTier::G12 {
            put("DS_MAX_CONTEXT", G12_DEFAULT_MAX_CONTEXT.to_string());
        }
        let eff_ctx = env_u32(get, "DS_MAX_CONTEXT").or((tier == GpuTier::G12).then_some(G12_DEFAULT_MAX_CONTEXT));
        let near_set = eff_ctx.map_or(near_def, |m| near_def.min(m.max(1)));
        put("DS_KV_RESIDENT", near_set.to_string());
        if low {
            put("DS_DDTREE", "0".to_string());
        }
        put("DS_EMBED_ON_HOST", "1".to_string());
    } else if g24_auto_near {
        let eff_ctx = env_u32(get, "DS_MAX_CONTEXT");
        let near_set = eff_ctx.map_or(near_def, |m| near_def.min(m.max(1)));
        put("DS_KV_RESIDENT", near_set.to_string());
        g24_near_set = Some(near_set);
    }
    let low_sm = sm_count > 0 && sm_count <= LOW_SM_MAX;
    if low_sm {
        put("DS_LOW_SM", "1".to_string());
    }
    let profile = GpuProfile {
        vram_mib,
        sm_count,
        tier,
        budget_mib: budget,
        host_embed: budget.is_some(),
        ddtree,
        m_cap: if auto_fit && auto_rows {
            G12_ROWS_CANDIDATES[0]
        } else if budget.is_some() {
            m_cap
        } else {
            crate::muse_gpu_exec::MUSE_PREFILL_BATCH_ROWS
        },
        near_cells: if auto_fit && auto_near {
            let ctx = env_u32(get, "DS_MAX_CONTEXT").unwrap_or(G12_DEFAULT_MAX_CONTEXT);
            G12_NEAR_CANDIDATES[0].min(ctx.max(1))
        } else if budget.is_some() {
            near_cells
        } else if let Some(v) = g24_near_set {
            v
        } else if tier == GpuTier::G24 {
            near_cells
        } else {
            32_768
        },
        low_sm,
        auto_fit,
    };
    (profile, set)
}

/// 기동 로그 1줄.
pub fn log_line(p: &GpuProfile) -> String {
    format!(
        "[gpu-profile] vram={} MiB, sm={}, tier={}, budget={}, host_embed={}, ddtree={}, m_cap={}, near={}, low_sm={}, auto_fit={}",
        p.vram_mib,
        p.sm_count,
        p.tier.label(),
        p.budget_mib.map_or("none".to_string(), |b| format!("{b} MiB")),
        p.host_embed,
        p.ddtree,
        p.m_cap,
        p.near_cells,
        p.low_sm,
        p.auto_fit
    )
}

/// CUDA 디바이스 0을 조회해 프로파일을 적용한다(미설정 환경변수만 채움).
///
/// `DS_GPU_PROFILE_VRAM_MIB` / `DS_GPU_PROFILE_SM`은 감지값을 덮어쓰는 시험용 오버라이드다.
/// CUDA가 없으면 아무것도 하지 않는다. 스레드가 늘기 전(기동 초기)에 한 번만 호출한다.
pub fn apply_from_env() -> Option<GpuProfile> {
    let detected = (|| {
        let driver = crate::driver::CudaDriver::load().ok()?;
        driver.init().ok()?;
        let dev = driver.device(0).ok()?;
        let total = driver.device_total_mem_mib(dev).ok()?;
        let sm = driver.device_sm_count(dev).ok()?;
        // sm_89 디바이스면 sm_89 cubin을 우선 로드하도록 활성 아키텍처를 고정한다.
        if let Ok((major, minor)) = driver.device_compute_capability(dev) {
            crate::cubin_registry::set_active_arch(
                crate::cubin_registry::arch_for_compute_capability(major, minor),
            );
        }
        // cuMemGetInfo_v2는 현재 컨텍스트가 필요하므로 Primary Context를 잠시 빌려 조회한다.
        let free_mib = driver
            .primary_ctx_retain(dev)
            .ok()
            .and_then(|ctx| {
                let info = driver.ctx_set_current(ctx).and_then(|_| driver.mem_get_info());
                let _ = driver.ctx_set_current(std::ptr::null_mut());
                let _ = driver.primary_ctx_release(dev);
                info.ok()
            })
            .map(|(free, _total)| (free / (1024 * 1024)) as u32);
        Some((total, sm, free_mib))
    })();
    let get = |k: &str| std::env::var(k).ok();
    let ovr_vram = env_u32(&get, "DS_GPU_PROFILE_VRAM_MIB");
    let vram = ovr_vram.or(detected.map(|d| d.0))?;
    let free = if ovr_vram.is_some() { Some(vram) } else { detected.and_then(|d| d.2) };
    let sm = env_u32(&get, "DS_GPU_PROFILE_SM").or(detected.map(|d| d.1)).unwrap_or(0);
    let (profile, set) = resolve_with_free(vram, free, sm, &get);
    for (k, v) in &set {
        std::env::set_var(k, v);
    }
    eprintln!("{}", log_line(&profile));
    Some(profile)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn run(vram: u32, sm: u32, env: &[(&str, &str)]) -> (GpuProfile, HashMap<&'static str, String>) {
        run_with_free(vram, Some(vram), sm, env)
    }

    fn run_with_free(
        vram: u32,
        free: Option<u32>,
        sm: u32,
        env: &[(&str, &str)],
    ) -> (GpuProfile, HashMap<&'static str, String>) {
        let m: HashMap<String, String> =
            env.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        let get = move |k: &str| m.get(k).cloned();
        let (p, set) = resolve_with_free(vram, free, sm, &get);
        (p, set.into_iter().collect())
    }

    #[test]
    fn tier_12g_rtx3060() {
        let (p, set) = run(12_288, 28, &[]);
        assert_eq!(p.tier, GpuTier::G12);
        assert_eq!(p.budget_mib, Some(11_776));
        assert!(p.host_embed && !p.ddtree && p.low_sm && p.auto_fit);
        // 자동 산정 상한 목표(2048행·32K). 실제 값은 가중치 적재 후 엔진이 확정한다.
        assert_eq!((p.m_cap, p.near_cells), (2048, 32_768));
        assert_eq!(set["DS_VRAM_BUDGET_MIB"], "11776");
        assert_eq!(set["DS_DDTREE"], "0");
        assert_eq!(set["DS_G12_AUTO_FIT"], "rows,near");
        assert!(!set.contains_key("DS_FITQ_PREFILL_ROWS"));
        // 자동 산정 미적용 경로(DS_MAX_RUNNING>1 등)의 안전 기본값.
        assert_eq!(set["DS_KV_RESIDENT"], "16384");
        assert_eq!(set["DS_LOW_SM"], "1");
    }

    #[test]
    fn tier_12g_auto_fit_respects_user_dims_and_opt_out() {
        let (p, set) = run(12_288, 28, &[("DS_FITQ_PREFILL_ROWS", "1024")]);
        assert_eq!(set["DS_G12_AUTO_FIT"], "near");
        assert_eq!((p.m_cap, p.near_cells), (1024, 32_768));
        let (p, set) = run(12_288, 28, &[("DS_KV_RESIDENT", "8192")]);
        assert_eq!(set["DS_G12_AUTO_FIT"], "rows");
        assert_eq!((p.m_cap, p.near_cells), (2048, 8192));
        let (_, set) = run(12_288, 28, &[("DS_FITQ_PREFILL_ROWS", "512"), ("DS_KV_RESIDENT", "16384")]);
        assert!(!set.contains_key("DS_G12_AUTO_FIT"));
        // DS_G12_AUTO_FIT=0: 기존 고정값으로 복귀(행 512는 예산 등급 기본값).
        let (p, set) = run(12_288, 28, &[("DS_G12_AUTO_FIT", "0")]);
        assert!(!p.auto_fit);
        assert_eq!((p.m_cap, p.near_cells), (512, 16_384));
        assert!(!set.contains_key("DS_G12_AUTO_FIT"));
    }

    #[test]
    fn tier_8g_keeps_legacy_fixed_defaults() {
        let (p, set) = run(8_192, 20, &[]);
        assert_eq!(p.tier, GpuTier::G12);
        assert!(!p.auto_fit);
        assert_eq!((p.m_cap, p.near_cells), (512, 16_384));
        assert_eq!(set["DS_FITQ_PREFILL_ROWS"], "512");
        assert!(!set.contains_key("DS_G12_AUTO_FIT"));
    }

    #[test]
    fn tier_12g_default_max_context_256k() {
        let (_, set) = run(12_288, 28, &[]);
        assert_eq!(set["DS_MAX_CONTEXT"], "262144");
        assert_eq!(set["DS_KV_RESIDENT"], "16384");
    }

    #[test]
    fn tier_12g_user_max_context_wins() {
        let (_, set) = run(12_288, 28, &[("DS_MAX_CONTEXT", "524288")]);
        assert!(!set.contains_key("DS_MAX_CONTEXT"));
        assert_eq!(set["DS_KV_RESIDENT"], "16384");
    }

    #[test]
    fn tier_16g_24g_do_not_inject_max_context() {
        let (_, s16) = run(16_384, 60, &[]);
        let (_, s24) = run(24_576, 82, &[]);
        assert!(!s16.contains_key("DS_MAX_CONTEXT"));
        assert!(!s24.contains_key("DS_MAX_CONTEXT"));
    }

    #[test]
    fn tier_12g_real_rtx3060_budget_covers_footprint() {
        let (p, set) = run(11_909, 28, &[]);
        assert_eq!(p.tier, GpuTier::G12);
        assert_eq!(p.budget_mib, Some(11_397));
        assert!(p.budget_mib.unwrap() >= 11_053);
        assert_eq!(set["DS_VRAM_BUDGET_MIB"], "11397");
    }

    #[test]
    fn tier_16g_rtx4060ti() {
        let (p, set) = run(16_384, 60, &[]);
        assert_eq!(p.tier, GpuTier::G16);
        assert_eq!(p.budget_mib, Some(15_360));
        assert!(p.host_embed && p.ddtree && !p.low_sm);
        assert_eq!((p.m_cap, p.near_cells), (2048, 65_536));
        assert_eq!(set["DS_FITQ_PREFILL_ROWS"], "2048");
        assert_eq!(set["DS_KV_RESIDENT"], "65536");
        assert!(!set.contains_key("DS_DDTREE"));
        assert!(!set.contains_key("DS_LOW_SM"));
    }

    #[test]
    fn tier_24g_auto_injects_near_512k_when_free_high() {
        // Linux 헤드리스 RTX 3090: 가용 VRAM 24,000 MiB → 512K 자동.
        let (p, set) = run_with_free(24_574, Some(24_000), 82, &[]);
        assert_eq!(p.tier, GpuTier::G24);
        assert_eq!(p.budget_mib, None);
        assert_eq!(set.len(), 1, "24G 자동은 DS_KV_RESIDENT만 주입해야 한다: {set:?}");
        assert_eq!(set["DS_KV_RESIDENT"], "524288");
        assert_eq!(p.near_cells, 524_288);
        assert!(p.ddtree && !p.low_sm);
    }

    #[test]
    fn tier_24g_auto_near_256k_when_free_low() {
        // Windows WDDM / 모니터 연결: 가용 VRAM 21,500 MiB → 256K 안전 자동.
        let (p, set) = run_with_free(24_574, Some(21_500), 82, &[]);
        assert_eq!(p.tier, GpuTier::G24);
        assert_eq!(set["DS_KV_RESIDENT"], "262144");
        assert_eq!(p.near_cells, 262_144);
    }

    #[test]
    fn tier_24g_auto_near_clamped_by_max_context() {
        let (p, set) = run_with_free(
            24_574,
            Some(24_000),
            82,
            &[("DS_MAX_CONTEXT", "131072")],
        );
        assert_eq!(set["DS_KV_RESIDENT"], "131072");
        assert_eq!(p.near_cells, 131_072);
    }

    #[test]
    fn tier_24g_user_kv_resident_wins() {
        let (p, set) = run_with_free(
            24_574,
            Some(24_000),
            82,
            &[("DS_KV_RESIDENT", "65536")],
        );
        assert!(!set.contains_key("DS_KV_RESIDENT"));
        assert_eq!(p.near_cells, 65_536);
    }

    #[test]
    fn manual_budget_on_24g_card_applies_low_defaults() {
        let (p, set) = run(24_576, 82, &[("DS_VRAM_BUDGET_MIB", "11264")]);
        assert_eq!(p.budget_mib, Some(11_264));
        assert!(!set.contains_key("DS_VRAM_BUDGET_MIB"));
        assert_eq!(set["DS_DDTREE"], "0");
        assert_eq!(set["DS_FITQ_PREFILL_ROWS"], "512");
        assert_eq!(set["DS_KV_RESIDENT"], "16384");
        assert!(!p.ddtree && p.m_cap == 512);
    }

    #[test]
    fn user_env_always_wins() {
        let (p, set) = run(
            12_288,
            28,
            &[
                ("DS_VRAM_BUDGET_MIB", "12288"),
                ("DS_DDTREE", "1"),
                ("DS_FITQ_PREFILL_ROWS", "1024"),
                ("DS_KV_RESIDENT", "32768"),
            ],
        );
        assert_eq!(p.budget_mib, Some(12_288));
        assert!(p.ddtree);
        assert_eq!((p.m_cap, p.near_cells), (1024, 32_768));
        assert!(!set.contains_key("DS_DDTREE"));
        assert!(!set.contains_key("DS_FITQ_PREFILL_ROWS"));
        assert!(!set.contains_key("DS_KV_RESIDENT"));
    }

    #[test]
    fn kv_resident_capped_by_max_context() {
        let (_, set) = run(12_288, 28, &[("DS_MAX_CONTEXT", "8192")]);
        assert_eq!(set["DS_KV_RESIDENT"], "8192");
    }

    #[test]
    fn log_line_has_fields() {
        let (p, _) = run(12_288, 28, &[]);
        let l = log_line(&p);
        for k in ["vram=12288", "sm=28", "tier=12G", "host_embed=true", "ddtree=false", "m_cap=2048", "near=32768", "auto_fit=true"] {
            assert!(l.contains(k), "{k} 누락: {l}");
        }
    }
}
