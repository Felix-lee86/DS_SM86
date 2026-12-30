//! 12GB 저-VRAM 모드(`DS_VRAM_BUDGET_MIB <= 12288`) 설정·예산 계산.
//!
//! 미설정이면 모든 함수가 기존 24GB 동작과 동일한 값을 돌려준다.

use std::sync::atomic::{AtomicU32, Ordering};

use crate::muse_gpu_exec::MUSE_PREFILL_BATCH_ROWS;

/// 저-VRAM 모드로 간주하는 예산 상한(MiB, 16GB 카드 포함).
pub const LOW_VRAM_MAX_BUDGET_MIB: u32 = 18_432;
/// 12GB급 예산(<=)의 기본값 경계: 이 이하면 DDTree off·행 512·Near 16K.
pub const LOW_VRAM_12G_MAX_MIB: u32 = 12_288;
/// 12GB급 기본 프리필 스크래치 행 수 / Near KV 셀 수.
pub const LOW_VRAM_12G_ROWS: u32 = 512;
pub const LOW_VRAM_12G_NEAR_CELLS: u32 = 16_384;
/// 16GB급 기본 프리필 스크래치 행 수 / Near KV 셀 수.
pub const LOW_VRAM_16G_ROWS: u32 = 2048;
pub const LOW_VRAM_16G_NEAR_CELLS: u32 = 65_536;
const MIB: u64 = 1024 * 1024;
/// DFlash2 5탭 누적 버퍼를 `w8a8_out2_i32` 안에 두는 기본 오프셋(24GB 모드, 4096행 기준).
const NORMAL_DFLASH_CONCAT_OFFSET: u64 = 182 * MIB;

/// 환경변수 문자열에서 저-VRAM 예산을 해석한다(`<= 12288`이고 0이 아니면 Some).
pub fn parse_low_vram_budget(v: Option<&str>) -> Option<u32> {
    let b = v?.trim().parse::<u32>().ok()?;
    (b > 0 && b <= LOW_VRAM_MAX_BUDGET_MIB).then_some(b)
}

/// `DS_VRAM_BUDGET_MIB`가 저-VRAM 모드이면 예산(MiB).
pub fn low_vram_budget_mib() -> Option<u32> {
    parse_low_vram_budget(std::env::var("DS_VRAM_BUDGET_MIB").ok().as_deref())
}

/// 프리필 스크래치 행 용량. 24GB 모드 기본은 `MUSE_PREFILL_BATCH_ROWS`(4096)이며,
/// 대형 가중치(FITQ2 6bit 등)로 VRAM이 빠듯하면 `DS_FITQ_PREFILL_ROWS`로 줄일 수 있다.
pub fn scratch_rows_for(budget: Option<u32>, prefill_rows_env: Option<&str>) -> u32 {
    let default_rows = match budget {
        None => MUSE_PREFILL_BATCH_ROWS,
        Some(b) if b <= LOW_VRAM_12G_MAX_MIB => LOW_VRAM_12G_ROWS,
        Some(_) => LOW_VRAM_16G_ROWS,
    };
    prefill_rows_env
        .and_then(|v| v.trim().parse::<u32>().ok())
        .map(|v| v.clamp(32, MUSE_PREFILL_BATCH_ROWS))
        .unwrap_or(default_rows)
}

/// 저-VRAM 12GB급(`예산 <= 12288`)에서는 DDTree 기본 off(드래프터 selector 코드북 201 MiB 미적재).
/// `DS_DDTREE`를 명시하면 항상 그 값을 따른다.
pub fn ddtree_default_off() -> bool {
    low_vram_budget_mib().map_or(false, |b| b <= LOW_VRAM_12G_MAX_MIB)
}

/// 12GB 자동 산정(`set_auto_scratch_rows`)이 정한 프리필 행(0 = 미설정).
static AUTO_SCRATCH_ROWS: AtomicU32 = AtomicU32::new(0);

/// 12GB 자동 산정 결과 프리필 행을 기록한다. `DS_FITQ_PREFILL_ROWS`(사용자 지정)가 있으면 그쪽이 우선한다.
pub fn set_auto_scratch_rows(rows: u32) {
    AUTO_SCRATCH_ROWS.store(rows, Ordering::Relaxed);
}

/// 현재 프로세스 환경 기준 프리필 스크래치 행 용량.
/// 우선순위: `DS_FITQ_PREFILL_ROWS` > 12GB 자동 산정 > 예산 등급 기본값.
pub fn muse_scratch_rows() -> u32 {
    let env = std::env::var("DS_FITQ_PREFILL_ROWS").ok();
    let auto = AUTO_SCRATCH_ROWS.load(Ordering::Relaxed);
    let auto_s = (auto > 0).then(|| auto.to_string());
    scratch_rows_for(low_vram_budget_mib(), env.as_deref().or(auto_s.as_deref()))
}

/// 12GB 자동 산정 후보: Near 우선(32K → 16K → 8K), 같은 Near 안에서 프리필 행(2048 → 1024 → 512).
pub const G12_NEAR_CANDIDATES: [u32; 3] = [32_768, 16_384, 8_192];
pub const G12_ROWS_CANDIDATES: [u32; 3] = [2048, 1024, 512];
/// 아레나(KV 풀·스크래치) 밖에서 기동 후 추가로 잡히는 VRAM 안전 여유(MiB):
/// 로짓(25 MiB)·FITQ2 프리필 wbuf(127 MiB)·LM-head/드래프터 상태·CUDA Graph·WDDM 변동 흡수용 추정치.
pub const G12_FIT_RESERVE_MIB: u64 = 768;
/// 12GB 자동 산정 대상 최소 총 VRAM(MiB). 이 미만(8GB급)은 기존 고정값(512행·16K)을 유지한다.
pub const G12_AUTO_MIN_VRAM_MIB: u32 = 10_240;

/// `DS_G12_AUTO_FIT` 값 해석: 자동 산정할 차원 `(rows, near)`. 미설정·`0`이면 둘 다 false.
pub fn parse_g12_auto_fit(v: Option<&str>) -> (bool, bool) {
    let Some(v) = v.map(str::trim).filter(|v| !v.is_empty() && *v != "0") else {
        return (false, false);
    };
    if v == "1" {
        return (true, true);
    }
    let has = |k: &str| v.split(',').any(|t| t.trim() == k);
    (has("rows"), has("near"))
}

/// 가중치 적재 후 아레나에 쓸 수 있는 바이트 = min(실가용, 예산 − 현재 사용) − 안전 여유.
pub fn g12_fit_avail_bytes(free: u64, total: u64, budget_mib: u32) -> u64 {
    let used = total.saturating_sub(free);
    let by_budget = (u64::from(budget_mib) * MIB).saturating_sub(used);
    free.min(by_budget).saturating_sub(G12_FIT_RESERVE_MIB * MIB)
}

/// 12GB 자동 산정(순수 함수): `cost(rows, near)`(아레나 바이트)가 `avail` 안에 드는 첫 조합.
///
/// `user_rows`/`user_near`가 Some이면 그 차원은 고정(사용자 최우선). Near 후보는 `max_context`로 상한.
/// 어떤 조합도 맞지 않으면 최소 조합을 돌려주고 기동 후 하드 가드(`check_vram_budget`)가 판정한다.
pub fn g12_auto_fit(
    avail: u64,
    max_context: u32,
    user_rows: Option<u32>,
    user_near: Option<u32>,
    cost: impl Fn(u32, u32) -> u64,
) -> (u32, u32) {
    let cap = |n: u32| n.min(max_context.max(1));
    let nears: Vec<u32> = match user_near {
        Some(n) => vec![n],
        None => G12_NEAR_CANDIDATES.iter().map(|&n| cap(n)).collect(),
    };
    let rows: Vec<u32> = match user_rows {
        Some(r) => vec![r],
        None => G12_ROWS_CANDIDATES.to_vec(),
    };
    for &n in &nears {
        for &r in &rows {
            if cost(r, n) <= avail {
                return (r, n);
            }
        }
    }
    (*rows.last().unwrap_or(&LOW_VRAM_12G_ROWS), *nears.last().unwrap_or(&8_192))
}

/// `w8a8_out2_i32` 영역의 `(총 바이트, DFlash 5탭 누적 오프셋)`.
///
/// 24GB 모드(m_cap=4096)는 기존 `m_cap*max_n*4` / 182 MiB와 비트 동일.
/// 저-VRAM 모드는 Up c_i32(m_cap*intermediate*4)를 MiB 올림한 뒤 5탭(m_cap*5*hidden*2)을 뒤에 둔다.
pub fn out2_layout(m_cap: u64, max_n: u64, intermediate: u64, hidden: u64) -> (u64, u64) {
    let base = m_cap * max_n * 4;
    if m_cap >= u64::from(MUSE_PREFILL_BATCH_ROWS) {
        return (base, NORMAL_DFLASH_CONCAT_OFFSET);
    }
    let concat_off = (m_cap * intermediate * 4).div_ceil(MIB) * MIB;
    let total = (concat_off + m_cap * 5 * hidden * 2).max(base);
    (total, concat_off)
}

/// 저-VRAM 모드에서 거대 FFN 가중치(`N*K` 원소)를 INT8로 디코드해 둘 N-분할 수.
/// 24GB 모드는 항상 1(기존 동작). 저-VRAM은 Gate/Up/Down(132.9M 원소)을 2분할해 버퍼를 절반으로 줄인다.
pub fn weight_i8_n_split_for(low_vram: bool, n: u64, k: u64) -> u64 {
    if low_vram && n * k > WEIGHT_SPLIT_THRESHOLD_ELEMS && n % 32 == 0 {
        2
    } else {
        1
    }
}

/// 이 원소 수를 넘는 가중치만 분할한다(QKV 융합 58.0M·O 27.3M는 분할하지 않음).
pub const WEIGHT_SPLIT_THRESHOLD_ELEMS: u64 = 64 * 1024 * 1024;

/// 현재 환경 기준 분할 수.
pub fn weight_i8_n_split(n: u64, k: u64) -> u64 {
    weight_i8_n_split_for(low_vram_budget_mib().is_some(), n, k)
}

/// 하드 가드: 디바이스 사용량(바이트)이 예산(MiB)을 넘으면 에러.
pub fn check_vram_budget(used_bytes: u64, budget_mib: u32) -> Result<(), String> {
    let limit = u64::from(budget_mib) * MIB;
    if used_bytes > limit {
        return Err(format!(
            "DS_VRAM_BUDGET_MIB={budget_mib} 초과: 사용 {:.1} MiB > 예산 {budget_mib} MiB",
            used_bytes as f64 / MIB as f64
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_parse() {
        assert_eq!(parse_low_vram_budget(None), None);
        assert_eq!(parse_low_vram_budget(Some("11264")), Some(11264));
        assert_eq!(parse_low_vram_budget(Some("12288")), Some(12288));
        assert_eq!(parse_low_vram_budget(Some("15360")), Some(15360));
        assert_eq!(parse_low_vram_budget(Some("22500")), None);
        assert_eq!(parse_low_vram_budget(Some("0")), None);
        assert_eq!(parse_low_vram_budget(Some("abc")), None);
    }

    #[test]
    fn scratch_rows_default_unchanged() {
        assert_eq!(scratch_rows_for(None, None), 4096);
        assert_eq!(scratch_rows_for(None, Some("2048")), 2048);
        assert_eq!(scratch_rows_for(None, Some("99999")), 4096);
        assert_eq!(scratch_rows_for(Some(11264), None), 512);
        assert_eq!(scratch_rows_for(Some(15360), None), 2048);
        assert_eq!(scratch_rows_for(Some(11264), Some("2048")), 2048);
        assert_eq!(scratch_rows_for(Some(11264), Some("8")), 32);
        assert_eq!(scratch_rows_for(Some(11264), Some("99999")), 4096);
    }

    #[test]
    fn out2_layout_normal_is_bit_identical() {
        let (total, off) = out2_layout(4096, 19968, 19968, 6656);
        assert_eq!(total, 4096 * 19968 * 4);
        assert_eq!(off, 182 * MIB);
    }

    #[test]
    fn out2_layout_low_vram_saves_and_fits_concat() {
        let (total, off) = out2_layout(1024, 19968, 19968, 6656);
        let up = 1024 * 19968 * 4;
        assert!(off >= up && off % MIB == 0);
        assert!(total >= off + 1024 * 5 * 6656 * 2);
        // out_i32(78 MiB) + out2 합계가 기존 624 MiB보다 크게 작다(>= 400 MiB 절감).
        let low = up + total;
        let normal = 2 * 4096 * 19968 * 4u64;
        assert!(normal - low >= 400 * MIB, "절감 {} MiB", (normal - low) / MIB);
    }

    #[test]
    fn weight_split_only_for_big_ffn_in_low_vram() {
        let (inter, hidden) = (19968u64, 6656u64);
        assert_eq!(weight_i8_n_split_for(false, inter, hidden), 1);
        assert_eq!(weight_i8_n_split_for(true, inter, hidden), 2);
        assert_eq!(weight_i8_n_split_for(true, hidden, inter), 2);
        assert_eq!(weight_i8_n_split_for(true, hidden, 4096), 1);
        assert_eq!(weight_i8_n_split_for(true, 8704, hidden), 1);
    }

    #[test]
    fn g12_auto_fit_flag_parse() {
        assert_eq!(parse_g12_auto_fit(None), (false, false));
        assert_eq!(parse_g12_auto_fit(Some("0")), (false, false));
        assert_eq!(parse_g12_auto_fit(Some("1")), (true, true));
        assert_eq!(parse_g12_auto_fit(Some("rows,near")), (true, true));
        assert_eq!(parse_g12_auto_fit(Some("rows")), (true, false));
        assert_eq!(parse_g12_auto_fit(Some(" near ")), (false, true));
    }

    #[test]
    fn g12_avail_takes_min_of_free_and_budget_minus_reserve() {
        let (total, budget) = (12_288 * MIB, 11_776u32);
        // 사용 9,000 MiB → 실가용 3,288, 예산 여유 2,776 → min 2,776 − 768 = 2,008 MiB
        assert_eq!(g12_fit_avail_bytes(total - 9_000 * MIB, total, budget), 2_008 * MIB);
        // 예산을 이미 넘긴 경우 0
        assert_eq!(g12_fit_avail_bytes(total - 12_000 * MIB, total, budget), 0);
    }

    /// 선형 비용 모형: 행당 1 MiB, Near 셀당 32 KiB, 고정 100 MiB.
    fn lin(r: u32, n: u32) -> u64 {
        100 * MIB + u64::from(r) * MIB + u64::from(n) * 32 * 1024
    }

    #[test]
    fn g12_auto_fit_prefers_near_32k_then_shrinks_rows_then_near() {
        // 32K Near = 1,024 MiB. 여유 3,200 → (2048, 32K)
        assert_eq!(g12_auto_fit(3_200 * MIB, 262_144, None, None, lin), (2048, 32_768));
        // 여유 2,200 → 2048행 불가(3,172), 1024행(2,148) → (1024, 32K)
        assert_eq!(g12_auto_fit(2_200 * MIB, 262_144, None, None, lin), (1024, 32_768));
        // 여유 1,700 → 32K는 512행(1,636)까지 → (512, 32K)
        assert_eq!(g12_auto_fit(1_700 * MIB, 262_144, None, None, lin), (512, 32_768));
        // 여유 1,200 → 32K 불가, 16K(512 MiB)+1024행 = 1,636 불가, 512행 1,124 → (512, 16K)
        assert_eq!(g12_auto_fit(1_200 * MIB, 262_144, None, None, lin), (512, 16_384));
        // 여유 900 → 8K(256 MiB)+512행 = 868 → (512, 8K)
        assert_eq!(g12_auto_fit(900 * MIB, 262_144, None, None, lin), (512, 8_192));
        // 아무것도 안 맞으면 최소 조합
        assert_eq!(g12_auto_fit(100 * MIB, 262_144, None, None, lin), (512, 8_192));
    }

    #[test]
    fn g12_auto_fit_user_values_win_and_max_context_caps() {
        assert_eq!(g12_auto_fit(3_200 * MIB, 262_144, Some(256), None, lin), (256, 32_768));
        assert_eq!(g12_auto_fit(100 * MIB, 262_144, None, Some(65_536), lin), (512, 65_536));
        assert_eq!(g12_auto_fit(3_200 * MIB, 8_000, None, None, lin), (2048, 8_000));
    }

    #[test]
    fn guard_rejects_over_budget() {
        assert!(check_vram_budget(11264 * MIB, 11264).is_ok());
        assert!(check_vram_budget(11264 * MIB + 1, 11264).is_err());
    }
}
