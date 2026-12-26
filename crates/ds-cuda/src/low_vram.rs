//! 12GB 저-VRAM 모드(`DS_VRAM_BUDGET_MIB <= 12288`) 설정·예산 계산.
//!
//! 미설정이면 모든 함수가 기존 24GB 동작과 동일한 값을 돌려준다.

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

/// 현재 프로세스 환경 기준 프리필 스크래치 행 용량.
pub fn muse_scratch_rows() -> u32 {
    scratch_rows_for(
        low_vram_budget_mib(),
        std::env::var("DS_FITQ_PREFILL_ROWS").ok().as_deref(),
    )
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
    fn guard_rejects_over_budget() {
        assert!(check_vram_budget(11264 * MIB, 11264).is_ok());
        assert!(check_vram_budget(11264 * MIB + 1, 11264).is_err());
    }
}
