//! C4-P26-1: Ampere `discard.global.L2` dead scratch 헬퍼(전 모델 공용).
//!
//! 대형 프리필 임시 스크래치(≥ 8 MiB)를 다 쓴 직후 같은 스트림에 `ds_l2_discard_128b`
//! (`kernels/sm86/common_sm86.cu`)를 넣어 L2의 dirty 라인을 write-back 없이 버린다.
//! 활성 버퍼·KV·상태 버퍼에는 절대 쓰지 않는다(호출자가 dead scratch만 넘긴다).
//!
//! - `DS_L2_DISCARD`: 기본 비활성(옵트인), `1`/`true`/`on`이면 활성. 로드 시 1회 판정.
//!   (C4-P26-2B: GPU0 8K 프리필 A/B — Muse 2,873/2,872 tok/s, Qwen4 6,407(on)/6,424(off) tok/s로 이득 없음 → 옵트인)
//! - `bytes < 8 MiB`면 no-op. 범위는 128B 경계로 **안쪽**만(시작 올림·끝 내림) → 버퍼 밖 1바이트도 건드리지 않는다.

use std::ffi::c_void;

use crate::cubin_registry::embedded_cubin;
use crate::driver::{CudaDriver, CudaModule, CudaStream};

/// discard 최소 크기(이보다 작으면 no-op).
pub const L2_DISCARD_MIN_BYTES: usize = 8 << 20;
/// L2 라인(discard 단위) 바이트.
pub const L2_LINE_BYTES: u64 = 128;
const STEM: &str = "common_sm86";
const SYM: &str = "ds_l2_discard_128b";
const BLOCK: u32 = 256;
const MAX_GRID: u64 = 1024;

/// `DS_L2_DISCARD` 값 해석: `1`/`true`/`on` → 활성, 미지정·그 외 → 비활성(옵트인).
pub fn parse_l2_discard_env(raw: Option<&str>) -> bool {
    matches!(raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("1" | "true" | "on"))
}

/// `[ptr, ptr+bytes)` 안쪽 128B 정렬 범위 `(시작 주소, 라인 수)`. 한 라인도 온전히 들어가지 않으면 `None`.
pub fn align_inner_128b(ptr: u64, bytes: usize) -> Option<(u64, u64)> {
    let end = ptr.checked_add(bytes as u64)?;
    let start = ptr.checked_add(L2_LINE_BYTES - 1)? & !(L2_LINE_BYTES - 1);
    let end = end & !(L2_LINE_BYTES - 1);
    (end > start).then(|| (start, (end - start) / L2_LINE_BYTES))
}

/// `common_sm86.cubin` 모듈 보유 래퍼.
pub struct L2Discard<'d> {
    module: CudaModule<'d>,
}

impl<'d> L2Discard<'d> {
    /// `DS_L2_DISCARD=0`·내장 cubin 없음(mock 빌드)·로드 실패면 `None`(호출부는 no-op).
    pub fn load(driver: &'d CudaDriver) -> Option<Self> {
        if !parse_l2_discard_env(std::env::var("DS_L2_DISCARD").ok().as_deref()) {
            return None;
        }
        let module = driver.module_load_data(embedded_cubin(STEM)?).ok()?;
        module.function(SYM).ok()?;
        Some(Self { module })
    }

    /// dead scratch `[ptr, ptr+bytes)`의 L2 라인을 `stream` 순서로 버린다(`bytes < 8 MiB`면 no-op).
    pub fn discard(&self, stream: &CudaStream<'_>, ptr: u64, bytes: usize) -> Result<(), String> {
        if bytes < L2_DISCARD_MIN_BYTES {
            return Ok(());
        }
        let Some((mut base, mut lines)) = align_inner_128b(ptr, bytes) else {
            return Ok(());
        };
        let grid = lines.div_ceil(u64::from(BLOCK)).clamp(1, MAX_GRID) as u32;
        let f = self.module.function(SYM).map_err(|e| format!("{SYM} 조회 실패: {e}"))?;
        let mut params = [(&mut base as *mut u64).cast::<c_void>(), (&mut lines as *mut u64).cast::<c_void>()];
        // SAFETY: 인자 2개(u64, u64)는 커널 시그니처와 일치하고 launch 동안 스택에 살아 있다.
        unsafe { f.launch_raw([grid, 1, 1], [BLOCK, 1, 1], 0, stream, params.as_mut_ptr(), std::ptr::null_mut()) }
            .map_err(|e| format!("{SYM} launch 실패: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inner_range_never_leaves_buffer() {
        assert_eq!(align_inner_128b(0x1000, 8 << 20), Some((0x1000, (8 << 20) / 128)));
        // 비정렬 시작·끝: 안쪽으로만 줄어든다.
        let (ptr, bytes) = (0x1001u64, 1000usize);
        let (s, n) = align_inner_128b(ptr, bytes).unwrap();
        assert_eq!((s, n), (0x1080, 6), "끝 0x13e9 → 0x1380 내림");
        assert!(s >= ptr && s + n * 128 <= ptr + bytes as u64);
        for ptr in [0u64, 1, 127, 128, 129, 0x7fff_ff81] {
            for bytes in [0usize, 1, 127, 128, 255, 256, 257, 4096 + 3] {
                if let Some((s, n)) = align_inner_128b(ptr, bytes) {
                    assert_eq!(s % 128, 0);
                    assert!(n >= 1 && s >= ptr && s + n * 128 <= ptr + bytes as u64, "ptr={ptr} bytes={bytes}");
                }
            }
        }
        assert_eq!(align_inner_128b(0x1001, 128), None, "온전한 라인 없음");
        assert_eq!(align_inner_128b(0, 0), None);
        assert_eq!(align_inner_128b(u64::MAX - 10, 100), None, "오버플로 안전");
    }

    #[test]
    fn env_toggle_parsing() {
        assert!(!parse_l2_discard_env(None), "기본 비활성(옵트인)");
        assert!(parse_l2_discard_env(Some("on")));
        assert!(parse_l2_discard_env(Some("1")));
        assert!(parse_l2_discard_env(Some(" 1 ")));
        assert!(!parse_l2_discard_env(Some("0")));
        assert!(!parse_l2_discard_env(Some(" 0 ")));
        assert!(!parse_l2_discard_env(Some("off")));
        assert!(!parse_l2_discard_env(Some("FALSE")));
    }
}
