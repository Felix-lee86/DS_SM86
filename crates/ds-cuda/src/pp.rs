//! 공용 2장 멀티 GPU Pipeline Parallel(PP) 인프라 — 모델 비의존.
//!
//! - [`PpPlan`]: `DS_PP_DEVICES`/`DS_PP_SPLIT` 해석과 층 분할(`[0..split)` → 스테이지 0,
//!   `[split..n)` → 스테이지 1). `auto`는 두 GPU 가용 VRAM 비율로 나누고 블록 경계
//!   배수(`align`)로 반올림한다. 미지정이면 `None`(기존 단일 GPU 경로 그대로).
//! - [`PpBridge`]: 스테이지 경계 활성(`f32`/`u8` 바이트열) 단방향 전송기.
//!   P2P 가능하면 `cuMemcpyPeerAsync`(`Peer`), 불가(이기종·PHB 토폴로지 등)하면
//!   고정 4 MiB `PORTABLE` Pinned 버퍼 1개를 청크 루프로 경유한다(`Pinned`).
//!   청크 루프라 버퍼 크기와 무관하게 임의 길이를 전송한다(추가 Pinned 0 B).
//!
//! Muse·Qwen4·향단이·미스트랄 등 어떤 레이어 스택도 `stage_range`/`PpBridge::copy`만으로
//! 2장 분할을 구성할 수 있게 모델 상수·바인딩을 일절 참조하지 않는다.

use std::fmt;
use std::ops::Range;

use crate::driver::{
    CUcontext, CUdeviceptr, CudaDriver, CudaError, CudaResult, CudaStream, PinnedBuf,
    CU_MEMHOSTALLOC_PORTABLE,
};

/// 스테이지 경계 Pinned 경유 버퍼 크기(고정, 청크 루프로 임의 길이 전송).
pub const PP_STAGING_BYTES: usize = 4 * 1024 * 1024;

/// `DS_PP_DEVICES` 해석: 미지정/빈 값/1개 → `Ok(None)`(단일 GPU), 2개 → `Ok(Some([d0, d1]))`.
///
/// 중복·음수·비숫자·3개 이상은 명확한 오류로 거부한다.
pub fn parse_pp_devices(raw: Option<&str>) -> Result<Option<[i32; 2]>, String> {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
    if parts.iter().any(|p| p.is_empty()) {
        return Err(format!("DS_PP_DEVICES 빈 항목: {raw:?} (예: \"0,1\")"));
    }
    let mut devices = Vec::with_capacity(parts.len());
    for p in &parts {
        let d: i32 = p
            .parse()
            .map_err(|_| format!("DS_PP_DEVICES 비숫자 항목 {p:?}: {raw:?} (예: \"0,1\")"))?;
        if d < 0 {
            return Err(format!("DS_PP_DEVICES 음수 디바이스 {d}: {raw:?}"));
        }
        devices.push(d);
    }
    match devices.as_slice() {
        [_] => Ok(None),
        [a, b] if a == b => Err(format!("DS_PP_DEVICES 중복 디바이스 {a}: {raw:?}")),
        [a, b] => Ok(Some([*a, *b])),
        _ => Err(format!(
            "DS_PP_DEVICES는 최대 2장만 지원(입력 {}개): {raw:?}",
            devices.len()
        )),
    }
}

/// `DS_PP_SPLIT` 해석 결과.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PpSplitSpec {
    /// 두 GPU 가용 VRAM 비율 자동 분할.
    Auto,
    /// 스테이지 0이 `[0..n)` 층을 맡는 명시 분할점.
    Layer(usize),
}

/// `DS_PP_SPLIT` 해석: 미지정/빈 값/`auto` → [`PpSplitSpec::Auto`], 양의 정수 → [`PpSplitSpec::Layer`].
pub fn parse_pp_split(raw: Option<&str>) -> Result<PpSplitSpec, String> {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(PpSplitSpec::Auto);
    };
    if raw.eq_ignore_ascii_case("auto") {
        return Ok(PpSplitSpec::Auto);
    }
    raw.parse::<usize>()
        .map(PpSplitSpec::Layer)
        .map_err(|_| format!("DS_PP_SPLIT는 auto 또는 양의 정수여야 함: {raw:?}"))
}

/// 가용 VRAM 비율 `vram0 : vram1`로 `n_layers`를 나누고 `align` 배수로 반올림한다.
///
/// 결과는 항상 `1 <= split < n_layers`이며, 가능한 한 `align <= split <= n_layers - align`
/// 블록 경계에 둔다(예: 52층·align 4 → 24G+12G = 36, 24G+24G = 28).
pub fn auto_split(n_layers: usize, vram0: u64, vram1: u64, align: usize) -> Result<usize, String> {
    if n_layers < 2 {
        return Err(format!("PP 분할에는 2층 이상 필요(입력 {n_layers}층)"));
    }
    let total = u128::from(vram0) + u128::from(vram1);
    if total == 0 {
        return Err("PP 자동 분할: 두 GPU 가용 VRAM이 모두 0".into());
    }
    let align = align.max(1);
    // 반올림(half-up) 정수 연산: round(n·v0/(v0+v1)/align)·align.
    let units = (2 * n_layers as u128 * u128::from(vram0) + align as u128 * total)
        / (2 * align as u128 * total);
    let mut split = units as usize * align;
    if align < n_layers && 2 * align <= n_layers {
        split = split.clamp(align, n_layers - align);
    }
    Ok(split.clamp(1, n_layers - 1))
}

/// 분할 사양을 최종 분할점으로 확정한다(명시 정수가 최우선, `1 <= split < n_layers` 검증).
pub fn resolve_split(
    spec: PpSplitSpec,
    n_layers: usize,
    vram0: u64,
    vram1: u64,
    align: usize,
) -> Result<usize, String> {
    match spec {
        PpSplitSpec::Auto => auto_split(n_layers, vram0, vram1, align),
        PpSplitSpec::Layer(split) if split >= 1 && split < n_layers => Ok(split),
        PpSplitSpec::Layer(split) => Err(format!(
            "DS_PP_SPLIT={split} 범위 오류: 1 <= split < {n_layers} 이어야 함"
        )),
    }
}

/// 2장 PP 층 분할 계획.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PpPlan {
    /// `[스테이지 0 디바이스, 스테이지 1 디바이스]` CUDA 순번.
    pub devices: [i32; 2],
    /// 스테이지 0이 `[0..split)`, 스테이지 1이 `[split..n_layers)`를 맡는다.
    pub split: usize,
    pub n_layers: usize,
}

impl PpPlan {
    /// 환경 문자열로 계획을 만든다. `devices`가 `None`이면 `Ok(None)`(단일 GPU).
    ///
    /// `vram_of`는 두 디바이스의 가용 VRAM 바이트를 돌려주며 `auto`일 때만 호출된다.
    pub fn from_raw(
        devices_raw: Option<&str>,
        split_raw: Option<&str>,
        n_layers: usize,
        align: usize,
        vram_of: impl FnOnce([i32; 2]) -> Result<(u64, u64), String>,
    ) -> Result<Option<Self>, String> {
        let Some(devices) = parse_pp_devices(devices_raw)? else {
            return Ok(None);
        };
        let spec = parse_pp_split(split_raw)?;
        let (vram0, vram1) = match spec {
            PpSplitSpec::Auto => vram_of(devices)?,
            PpSplitSpec::Layer(_) => (0, 0),
        };
        let split = resolve_split(spec, n_layers, vram0, vram1, align)?;
        Ok(Some(Self { devices, split, n_layers }))
    }

    /// `DS_PP_DEVICES`/`DS_PP_SPLIT` 환경변수로 계획을 만든다.
    pub fn from_env(
        n_layers: usize,
        align: usize,
        vram_of: impl FnOnce([i32; 2]) -> Result<(u64, u64), String>,
    ) -> Result<Option<Self>, String> {
        Self::from_raw(
            std::env::var("DS_PP_DEVICES").ok().as_deref(),
            std::env::var("DS_PP_SPLIT").ok().as_deref(),
            n_layers,
            align,
            vram_of,
        )
    }

    /// 스테이지(0/1)가 맡는 전역 층 범위.
    pub fn stage_range(&self, stage: usize) -> Range<usize> {
        if stage == 0 {
            0..self.split
        } else {
            self.split..self.n_layers
        }
    }

    /// 전역 층 → `(스테이지, 스테이지 로컬 인덱스)`.
    pub fn stage_of(&self, layer: usize) -> Option<(usize, usize)> {
        if layer >= self.n_layers {
            None
        } else if layer < self.split {
            Some((0, layer))
        } else {
            Some((1, layer - self.split))
        }
    }
}

/// 스테이지 경계 전송 방식.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PpTransport {
    /// `cuMemcpyPeerAsync` 직접 P2P.
    Peer,
    /// `PORTABLE` Pinned 4 MiB 버퍼 경유(DtoH → HtoD 청크 루프).
    Pinned,
}

impl PpTransport {
    /// `/health` 표기 문자열.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Peer => "peer",
            Self::Pinned => "pinned",
        }
    }
}

impl fmt::Display for PpTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// P2P 조회·활성 결과로 전송 방식을 결정한다(어떤 실패도 오류가 아니라 Pinned 폴백).
///
/// - `can_access`: 양방향 `cuDeviceCanAccessPeer` 결과(심볼 부재/호출 실패면 `Err`).
/// - `enable`: 양방향 `cuCtxEnablePeerAccess` 결과(`PEER_ACCESS_UNSUPPORTED` 포함 실패면 `Err`).
pub fn select_transport(
    can_access: CudaResult<bool>,
    enable: impl FnOnce() -> CudaResult<()>,
) -> PpTransport {
    match can_access {
        Ok(true) if enable().is_ok() => PpTransport::Peer,
        _ => PpTransport::Pinned,
    }
}

/// `bytes`를 `chunk` 단위 `(offset, len)` 구간으로 나눈다(`chunk == 0`이면 빈 목록).
pub fn chunk_spans(bytes: usize, chunk: usize) -> impl Iterator<Item = (usize, usize)> {
    let chunk = chunk.max(1);
    let n = if bytes == 0 { 0 } else { bytes.div_ceil(chunk) };
    (0..n).map(move |i| {
        let off = i * chunk;
        (off, chunk.min(bytes - off))
    })
}

/// 전송 통계.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PpStats {
    pub transfers: u64,
    pub bytes: u64,
    pub transport: PpTransport,
}

/// 스테이지 엔드포인트(디바이스 순번 + Primary Context).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PpEndpoint {
    pub device: i32,
    /// 스레드 간 이동을 위해 정수 주소로 보관한다.
    pub context: usize,
}

impl PpEndpoint {
    pub fn new(device: i32, context: CUcontext) -> Self {
        Self { device, context: context as usize }
    }

    fn ctx(&self) -> CUcontext {
        self.context as CUcontext
    }
}

/// 한쪽 스테이지의 드라이버·스트림 참조(각 실행기가 별도 [`CudaDriver`]를 소유하므로 쌍으로 전달).
pub struct PpSide<'s, 'd> {
    pub driver: &'d CudaDriver,
    pub stream: &'s CudaStream<'d>,
}

/// 스테이지 0 → 스테이지 1 단방향 활성 전송기.
pub struct PpBridge<'d> {
    src: PpEndpoint,
    dst: PpEndpoint,
    transport: PpTransport,
    staging: Option<PinnedBuf<'d>>,
    transfers: u64,
    bytes: u64,
}

// SAFETY: 컨텍스트는 정수 주소, Pinned 버퍼는 단일 소유자다. 모든 드라이버 호출은
// 실행 스레드에서 `&mut self`로 직렬 수행된다(실행기 소유 이동 전제와 동일).
unsafe impl Send for PpBridge<'_> {}

impl<'d> PpBridge<'d> {
    /// P2P 가능 여부를 조회해 `Peer`/`Pinned`를 고른다.
    ///
    /// `src_driver`/`dst_driver`는 각 스테이지 실행기의 드라이버다. Pinned 버퍼는
    /// 수신 측 `dst_driver`로 `PORTABLE` 할당해(두 컨텍스트 모두 DMA 가능) 전송기 수명이
    /// 수신 스테이지 실행기에만 묶인다. 반환 시 `src` 컨텍스트가 current다.
    pub fn new(
        src_driver: &CudaDriver,
        src: PpEndpoint,
        dst_driver: &'d CudaDriver,
        dst: PpEndpoint,
    ) -> CudaResult<Self> {
        if src.device == dst.device {
            return Err(CudaError::InvalidArgument(format!(
                "PpBridge 동일 디바이스 {} 연결 불가",
                src.device
            )));
        }
        let can_access = src_driver
            .device(src.device)
            .and_then(|s| {
                let d = src_driver.device(dst.device)?;
                Ok(src_driver.device_can_access_peer(s, d)?
                    && src_driver.device_can_access_peer(d, s)?)
            });
        let transport = select_transport(can_access, || {
            src_driver.ctx_set_current(src.ctx())?;
            src_driver.ctx_enable_peer_access(dst.ctx())?;
            dst_driver.ctx_set_current(dst.ctx())?;
            dst_driver.ctx_enable_peer_access(src.ctx())
        });
        let staging = match transport {
            PpTransport::Peer => None,
            PpTransport::Pinned => {
                dst_driver.ctx_set_current(dst.ctx())?;
                Some(dst_driver.mem_host_alloc_with_flags(PP_STAGING_BYTES, CU_MEMHOSTALLOC_PORTABLE)?)
            }
        };
        src_driver.ctx_set_current(src.ctx())?;
        Ok(Self { src, dst, transport, staging, transfers: 0, bytes: 0 })
    }

    pub fn transport(&self) -> PpTransport {
        self.transport
    }

    pub fn stats(&self) -> PpStats {
        PpStats { transfers: self.transfers, bytes: self.bytes, transport: self.transport }
    }

    /// 스테이지 0 `src_ptr`의 `bytes`를 스테이지 1 `dst_ptr`로 복사한다.
    ///
    /// `src.stream`에 이미 큐잉된 작업 뒤에 순서대로 실행되며, 반환 시 데이터가
    /// 대상 디바이스에 도착해 있고 `dst` 컨텍스트가 current다(호스트 동기 — KISS).
    pub fn copy(
        &mut self,
        src: PpSide<'_, '_>,
        src_ptr: CUdeviceptr,
        dst: PpSide<'_, '_>,
        dst_ptr: CUdeviceptr,
        bytes: usize,
    ) -> CudaResult<()> {
        if bytes == 0 {
            return Ok(());
        }
        match self.transport {
            PpTransport::Peer => {
                src.driver.ctx_set_current(self.src.ctx())?;
                src.driver.memcpy_peer_async(
                    dst_ptr,
                    self.dst.ctx(),
                    src_ptr,
                    self.src.ctx(),
                    bytes,
                    src.stream,
                )?;
                src.stream.synchronize()?;
            }
            PpTransport::Pinned => {
                let staging = self.staging.as_mut().ok_or_else(|| {
                    CudaError::InvalidArgument("PpBridge Pinned 버퍼 누락".into())
                })?;
                for (off, len) in chunk_spans(bytes, staging.len()) {
                    src.driver.ctx_set_current(self.src.ctx())?;
                    src.driver.memcpy_d2h_async_at(
                        &mut staging.as_mut_slice()[..len],
                        src_ptr + off as u64,
                        src.stream,
                    )?;
                    src.stream.synchronize()?;
                    dst.driver.ctx_set_current(self.dst.ctx())?;
                    dst.driver.memcpy_h2d_async_at(
                        dst_ptr + off as u64,
                        &staging.as_slice()[..len],
                        dst.stream,
                    )?;
                    // 다음 청크가 같은 Pinned 버퍼를 덮어쓰기 전에 HtoD 완료를 보장한다.
                    dst.stream.synchronize()?;
                }
            }
        }
        dst.driver.ctx_set_current(self.dst.ctx())?;
        self.transfers += 1;
        self.bytes += bytes as u64;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    #[test]
    fn devices_unset_empty_or_single_is_single_gpu() {
        assert_eq!(parse_pp_devices(None), Ok(None));
        assert_eq!(parse_pp_devices(Some("")), Ok(None));
        assert_eq!(parse_pp_devices(Some("  ")), Ok(None));
        assert_eq!(parse_pp_devices(Some("0")), Ok(None));
        assert_eq!(parse_pp_devices(Some("1")), Ok(None));
    }

    #[test]
    fn devices_two_entries_parse_in_order() {
        assert_eq!(parse_pp_devices(Some("0,1")), Ok(Some([0, 1])));
        assert_eq!(parse_pp_devices(Some(" 1 , 0 ")), Ok(Some([1, 0])));
    }

    #[test]
    fn devices_reject_duplicates_non_numeric_negative_and_three() {
        for bad in ["0,0", "a,1", "0,x", "-1,0", "0,1,2", "0,", ",1", "0,,1"] {
            assert!(parse_pp_devices(Some(bad)).is_err(), "거부해야 함: {bad:?}");
        }
        assert!(parse_pp_devices(Some("0,0")).unwrap_err().contains("중복"));
        assert!(parse_pp_devices(Some("0,1,2")).unwrap_err().contains("최대 2장"));
    }

    #[test]
    fn split_spec_parsing() {
        assert_eq!(parse_pp_split(None), Ok(PpSplitSpec::Auto));
        assert_eq!(parse_pp_split(Some("")), Ok(PpSplitSpec::Auto));
        assert_eq!(parse_pp_split(Some("AUTO")), Ok(PpSplitSpec::Auto));
        assert_eq!(parse_pp_split(Some("30")), Ok(PpSplitSpec::Layer(30)));
        assert!(parse_pp_split(Some("-3")).is_err());
        assert!(parse_pp_split(Some("half")).is_err());
    }

    #[test]
    fn auto_split_heterogeneous_24_plus_12_is_36_of_52() {
        let split = auto_split(52, 24 * GIB, 12 * GIB, 4).unwrap();
        assert_eq!(split, 36);
        assert_eq!(split % 4, 0);
    }

    #[test]
    fn auto_split_homogeneous_is_block_aligned_half() {
        // 52·(1/2)=26 → 4배수 반올림 28(블록 경계), 16G+16G도 비율만 보므로 동일.
        assert_eq!(auto_split(52, 24 * GIB, 24 * GIB, 4).unwrap(), 28);
        assert_eq!(auto_split(52, 16 * GIB, 16 * GIB, 4).unwrap(), 28);
        assert_eq!(auto_split(48, 24 * GIB, 24 * GIB, 4).unwrap(), 24);
    }

    #[test]
    fn auto_split_is_clamped_inside_layer_range_and_aligned() {
        // 한쪽이 거의 0이어도 각 스테이지 최소 1블록(4층)을 유지한다.
        assert_eq!(auto_split(52, 24 * GIB, 0, 4).unwrap(), 48);
        assert_eq!(auto_split(52, 0, 24 * GIB, 4).unwrap(), 4);
        assert_eq!(auto_split(52, 24 * GIB, GIB / 2, 4).unwrap(), 48);
        // 블록보다 작은 모델도 1 <= split < n 보장.
        assert_eq!(auto_split(2, 10, 1, 4).unwrap(), 1);
        assert_eq!(auto_split(3, 1, 10, 4).unwrap(), 1);
        for (a, b) in [(1u64, 1u64), (3, 1), (1, 3), (7, 5), (1000, 1)] {
            let s = auto_split(52, a * GIB, b * GIB, 4).unwrap();
            assert!((4..=48).contains(&s) && s % 4 == 0, "{a}:{b} → {s}");
        }
        assert!(auto_split(1, GIB, GIB, 4).is_err());
        assert!(auto_split(52, 0, 0, 4).is_err());
    }

    #[test]
    fn explicit_split_has_priority_and_is_validated() {
        let s = resolve_split(PpSplitSpec::Layer(30), 52, 24 * GIB, 12 * GIB, 4).unwrap();
        assert_eq!(s, 30, "명시 정수는 정렬·비율보다 우선");
        assert_eq!(resolve_split(PpSplitSpec::Layer(1), 52, 0, 0, 4), Ok(1));
        assert_eq!(resolve_split(PpSplitSpec::Layer(51), 52, 0, 0, 4), Ok(51));
        assert!(resolve_split(PpSplitSpec::Layer(0), 52, 0, 0, 4).is_err());
        assert!(resolve_split(PpSplitSpec::Layer(52), 52, 0, 0, 4).is_err());
    }

    #[test]
    fn plan_from_raw_single_gpu_never_queries_vram() {
        let plan = PpPlan::from_raw(None, Some("auto"), 52, 4, |_| panic!("VRAM 조회 금지")).unwrap();
        assert_eq!(plan, None);
        let plan = PpPlan::from_raw(Some("0"), None, 52, 4, |_| panic!("VRAM 조회 금지")).unwrap();
        assert_eq!(plan, None);
    }

    #[test]
    fn plan_from_raw_auto_and_explicit() {
        let plan = PpPlan::from_raw(Some("0,1"), None, 52, 4, |d| {
            assert_eq!(d, [0, 1]);
            Ok((24 * GIB, 12 * GIB))
        })
        .unwrap()
        .unwrap();
        assert_eq!(plan, PpPlan { devices: [0, 1], split: 36, n_layers: 52 });
        assert_eq!(plan.stage_range(0), 0..36);
        assert_eq!(plan.stage_range(1), 36..52);
        assert_eq!(plan.stage_of(0), Some((0, 0)));
        assert_eq!(plan.stage_of(35), Some((0, 35)));
        assert_eq!(plan.stage_of(36), Some((1, 0)));
        assert_eq!(plan.stage_of(51), Some((1, 15)));
        assert_eq!(plan.stage_of(52), None);

        let plan = PpPlan::from_raw(Some("1,0"), Some("20"), 52, 4, |_| panic!("명시 split"))
            .unwrap()
            .unwrap();
        assert_eq!(plan.devices, [1, 0]);
        assert_eq!(plan.split, 20);
        assert!(PpPlan::from_raw(Some("0,1"), Some("99"), 52, 4, |_| Ok((1, 1))).is_err());
        assert!(PpPlan::from_raw(Some("0,1"), None, 52, 4, |_| Err("조회 실패".into())).is_err());
    }

    #[test]
    fn transport_falls_back_to_pinned_on_any_peer_failure() {
        assert_eq!(select_transport(Ok(true), || Ok(())), PpTransport::Peer);
        assert_eq!(select_transport(Ok(false), || panic!("미지원이면 활성 시도 금지")), PpTransport::Pinned);
        assert_eq!(
            select_transport(Err(CudaError::MissingSymbol("cuDeviceCanAccessPeer".into())), || Ok(())),
            PpTransport::Pinned
        );
        assert_eq!(
            select_transport(Ok(true), || Err(CudaError::Driver {
                function: "cuCtxEnablePeerAccess",
                code: crate::driver::CUDA_ERROR_PEER_ACCESS_UNSUPPORTED,
            })),
            PpTransport::Pinned
        );
        assert_eq!(PpTransport::Peer.as_str(), "peer");
        assert_eq!(PpTransport::Pinned.to_string(), "pinned");
    }

    #[test]
    fn chunk_spans_cover_any_length_with_fixed_staging() {
        assert_eq!(chunk_spans(0, PP_STAGING_BYTES).count(), 0);
        // AR M=1: 6656×4 = 26,624 B → 1청크.
        let decode: Vec<_> = chunk_spans(6656 * 4, PP_STAGING_BYTES).collect();
        assert_eq!(decode, vec![(0, 26_624)]);
        // 프리필 M=2048: 2048×6656×4 = 54,525,952 B → 4 MiB 13청크 + 꼬리.
        let bytes = 2048 * 6656 * 4;
        let spans: Vec<_> = chunk_spans(bytes, PP_STAGING_BYTES).collect();
        assert_eq!(spans.len(), bytes.div_ceil(PP_STAGING_BYTES));
        assert_eq!(spans.iter().map(|s| s.1).sum::<usize>(), bytes);
        assert!(spans.iter().all(|&(_, l)| l > 0 && l <= PP_STAGING_BYTES));
        for w in spans.windows(2) {
            assert_eq!(w[0].0 + w[0].1, w[1].0, "구간 연속");
        }
    }
}
