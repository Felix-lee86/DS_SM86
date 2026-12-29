//! Hy4.1-flash (`hy_v4_flash`) GPU 서빙 런타임.
//!
//! `Hy41CoreWeights`(shard 00~01 코어) + `Hy41E2eExecutor`(42층 + 내장 DFly2.1 + 선택 Engram)를
//! 하나의 요청 오케스트레이터로 묶는다. 기존 Muse/Qwen4 경로와 완전히 분리된 Hy41 전용 모듈이다.
//!
//! - Linux x86_64: 실제 CUDA 드라이버·실행기 구현.
//! - 그 외 플랫폼(Windows 크로스 컴파일 등): 동일 공개 API를 가진 스텁 구현.
//!
//! CUDA 자원은 프로세스 수명 동안 유지하도록 `Box::leak`으로 `'static` 참조를 만든다.
//! 모든 GPU 진입점에서 호출 스레드에 Primary Context를 바인딩하므로 `spawn_blocking`
//! 스레드 풀에서 안전하게 호출된다.

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod linux_impl {
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    use ds_core::Sampler as CoreSampler;
    use ds_cuda::driver::{CudaDriver, CUcontext};
    use ds_cuda::hy41_exec::Hy41E2eExecutor;
    use ds_cuda::hy41_vision::{preprocess_rgb, Hy41VisionEncoder};
    use ds_cuda::hy41_weights::{Hy41CoreWeights, HY41_HIDDEN_SIZE};

    // 컨텍스트 상한·VRAM 예산은 `ds_cuda::hy41_hw_profile` 단일 출처(명시 env 우선, 없으면 VRAM 기반).
    /// 기본 투기 드래프트 토큰 수.
    pub const HY41_DEFAULT_DFLY_K: usize = 4;
    /// DFly2.1 최대 드래프트 토큰 수.
    const HY41_MAX_DFLY_K: usize = 7;
    /// 승격 최소 관측 횟수.
    const HY41_PROMOTE_THRESHOLD: u32 = 2;
    const VOCAB: usize = 120_832;
    const D: usize = HY41_HIDDEN_SIZE as usize;

    fn normalize_model_dir(path: &Path) -> Result<PathBuf, String> {
        if path.is_file() {
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if name.eq_ignore_ascii_case("fitq_manifest.json") {
                return path
                    .parent()
                    .map(Path::to_path_buf)
                    .ok_or_else(|| format!("Hy41 모델 경로 상위 디렉토리 없음: {}", path.display()));
            }
            return Err(format!(
                "Hy41 모델 경로는 fitq_manifest.json 또는 디렉토리여야 합니다: {}",
                path.display()
            ));
        }
        if path.is_dir() {
            return Ok(path.to_path_buf());
        }
        Err(format!("Hy41 모델 경로가 없습니다: {}", path.display()))
    }

    fn env_usize_clamped(name: &str, default: usize, min: usize, max: usize) -> usize {
        std::env::var(name)
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|v| v.clamp(min, max))
            .unwrap_or(default)
    }

    fn argmax_row(logits: &[f32], row: usize) -> Result<u32, String> {
        let start = row
            .checked_mul(VOCAB)
            .ok_or_else(|| "Hy41 로짓 행 오프셋 오버플로".to_string())?;
        let end = start
            .checked_add(VOCAB)
            .ok_or_else(|| "Hy41 로짓 행 길이 오버플로".to_string())?;
        let row_logits = logits
            .get(start..end)
            .ok_or_else(|| format!("Hy41 로짓 길이 부족: row={row} len={}", logits.len()))?;
        let mut best_idx = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &raw) in row_logits.iter().enumerate() {
            let val = if raw.is_nan() { f32::NEG_INFINITY } else { raw };
            if val > best_val {
                best_val = val;
                best_idx = idx as u32;
            }
        }
        Ok(best_idx)
    }

    /// Hy4.1-flash GPU 실행기·코어 가중치·내장 DFly2.1을 소유하는 서빙 런타임.
    pub struct Hy41GpuRuntime {
        drv: &'static CudaDriver,
        cx: usize,
        weights: &'static Hy41CoreWeights<'static>,
        exec: Hy41E2eExecutor<'static, 'static>,
        ctx: usize,
        spec_decode: bool,
        dfly_k: usize,
        /// 동적 K confidence floor(`HY41_DFLY_FLOOR`, 0.0=고정 K).
        dfly_floor: f32,
        vision: Option<Hy41VisionEncoder>,
    }

    // SAFETY: 런타임은 `InferenceEngine`의 단식 소유자이며 서버에서는 뮤텍스로 직렬화된다.
    // 각 GPU 호출 전에 Primary Context를 현재 스레드에 바인딩한다.
    unsafe impl Send for Hy41GpuRuntime {}

    impl Hy41GpuRuntime {
        /// 모델 디렉토리(`fitq_manifest.json`)를 열어 코어·실행기·내장 DFly2.1을 적재한다.
        pub fn open(model_dir: &Path, spec_decode: bool) -> Result<Self, String> {
            let dir = normalize_model_dir(model_dir)?;
            let drv0 = CudaDriver::load().map_err(|e| format!("CUDA 드라이버 로드 실패: {e}"))?;
            drv0.init().map_err(|e| format!("CUDA 초기화 실패: {e}"))?;
            let dev = drv0
                .device(0)
                .map_err(|e| format!("CUDA 디바이스 조회 실패: {e}"))?;
            let cx = drv0
                .primary_ctx_retain(dev)
                .map_err(|e| format!("CUDA Primary Context 획득 실패: {e}"))?;
            drv0.ctx_set_current(cx)
                .map_err(|e| format!("CUDA 컨텍스트 설정 실패: {e}"))?;
            let drv: &'static CudaDriver = Box::leak(Box::new(drv0));
            let cx_addr = cx as usize;
            // 하드웨어 프로필(1회 탐지·배너): ctx·VRAM 예산의 단일 진실원천.
            let hw = ds_cuda::hy41_hw_profile::init(drv, &dir);
            let t0 = Instant::now();
            let weights: &'static Hy41CoreWeights<'static> = Box::leak(Box::new(
                Hy41CoreWeights::load_core_only(&dir, drv, cx)
                    .map_err(|e| format!("Hy41 코어 가중치 적재 실패: {e}"))?,
            ));
            let ctx = hw.effective.ctx;
            let budget = (hw.effective.vram_budget_gib * 1024.0 * 1024.0 * 1024.0) as usize;
            let dfly_floor = ds_cuda::hy41_dfly::dfly_floor_from_env();
            let dfly_k = if dfly_floor > 0.0 {
                ds_cuda::hy41_dfly::dfly_max_k_from_env()
            } else {
                env_usize_clamped("HY41_DFLY_K", HY41_DEFAULT_DFLY_K, 1, HY41_MAX_DFLY_K)
            };
            let exec = Hy41E2eExecutor::new(
                drv,
                weights,
                &dir,
                ctx,
                budget,
                HY41_PROMOTE_THRESHOLD,
            )
            .map_err(|e| format!("Hy41 E2E 실행기 초기화 실패: {e}"))?;
            let vision = match Hy41VisionEncoder::index_only(&dir) {
                Ok(v) => Some(v),
                Err(e) => {
                    eprintln!("[hy41] 비전 인덱스 비활성: {e}");
                    None
                }
            };
            let engram = exec.engram_enabled();
            let vram_weights = weights
                .total_vram_bytes()
                .saturating_add(exec.dfly_arena_bytes() as u64);
            eprintln!(
                "[hy41] 적재 완료 {:.1}s dir={} ctx={} spec={} dfly_k={} dfly_floor={:.2} engram={} vram_weights={:.1} MiB budget={:.2} GiB cache_bias={} kv={}",
                t0.elapsed().as_secs_f64(),
                dir.display(),
                ctx,
                spec_decode,
                dfly_k,
                dfly_floor,
                engram,
                vram_weights as f64 / 1_048_576.0,
                budget as f64 / 1_073_741_824.0,
                exec.cache_bias(),
                exec.kv_dtype_name(),
            );
            Ok(Self {
                drv,
                cx: cx_addr,
                weights,
                exec,
                ctx,
                spec_decode,
                dfly_k,
                dfly_floor,
                vision,
            })
        }

        fn bind_ctx(&self) -> Result<(), String> {
            self.drv
                .ctx_set_current(self.cx as CUcontext)
                .map_err(|e| format!("CUDA 컨텍스트 바인딩 실패: {e}"))
        }

        /// 업로드된 코어+내장 DFly 가중치 VRAM 바이트 수.
        pub fn vram_weights_bytes(&self) -> u64 {
            self.weights
                .total_vram_bytes()
                .saturating_add(self.exec.dfly_arena_bytes() as u64)
        }

        /// 현재 GPU VRAM 사용량 `(used, total)` 바이트(조회 실패 시 `(0, 0)`).
        pub fn vram_usage(&self) -> (u64, u64) {
            if self.bind_ctx().is_err() {
                return (0, 0);
            }
            self.drv
                .mem_get_info()
                .map(|(free, total)| (total.saturating_sub(free), total))
                .unwrap_or((0, 0))
        }

        /// 확정된 컨텍스트 상한 토큰 수.
        pub fn context_cap(&self) -> usize {
            self.ctx
        }

        /// 투기 디코드(내장 DFly2.1) 활성 여부.
        pub fn spec_decode_enabled(&self) -> bool {
            self.spec_decode
        }

        /// Engram 4층 런타임 활성 여부(`shard 23..26` 존재 시 자동).
        pub fn engram_enabled(&self) -> bool {
            self.exec.engram_enabled()
        }

        /// 라운드당 DFly2.1 (최대) 드래프트 토큰 수(`HY41_DFLY_K` 기본 4, 동적 K면 `HY41_DFLY_MAX_K` 기본 5).
        pub fn dfly_k(&self) -> usize {
            self.dfly_k
        }

        /// cuBLAS 실제 상태: Hy41은 FP32 GEMV/GEMM·프리필 BF16 TC GEMM이 1핸들을 공유하며 핸들 없이는
        /// 기동하지 않는다. BF16 TC GEMM(`HY41_PF_CUBLAS`, 기본 켬)이 활성이면 true.
        pub fn cublas_available(&self) -> bool {
            self.exec.cublas_available()
        }

        /// 멀티턴 프리픽스 KV 재사용 활성 여부(`/health`용).
        pub fn prefix_reuse_enabled(&self) -> bool {
            self.exec.prefix_reuse_enabled()
        }

        /// KV/토큰 히스토리·멀티턴 재사용 체크포인트 전체 초기화(GPU Hot-LRU 전문가 캐시는 유지).
        pub fn reset_session(&mut self) {
            let _ = self.bind_ctx();
            self.exec.reset_session();
        }

        /// 요청 종료: 스트림만 비우고 KV·히스토리·재사용 체크포인트는 다음 요청을 위해 유지한다.
        /// 다음 `begin_request`가 공통 접두를 판정해 재사용하거나 초기화한다.
        pub fn end_request(&mut self) {
            if self.bind_ctx().is_ok() && self.exec.stream().synchronize().is_err() {
                self.exec.invalidate_reuse();
            }
        }

        /// 비전 인코더 인덱스 적재 여부(VRAM 0 B).
        pub fn vision_loaded(&self) -> bool {
            self.vision.is_some()
        }

        /// 프롬프트를 프리필하고 마지막 토큰의 `(logits[VOCAB], hidden[D], reused_tokens)`를 반환한다. 직전 요청의
        /// 재사용 체크포인트까지 접두가 같으면 그 KV를 VRAM에서 그대로 쓰고 나머지만 프리필한다.
        pub fn begin_request(&mut self, prompt_ids: &[u32]) -> Result<(Vec<f32>, Vec<f32>, usize), String> {
            self.begin_request_cancellable(prompt_ids, None)
        }

        /// 취소 플래그(`cancel`)를 지원하며 프롬프트를 프리필한다.
        pub fn begin_request_cancellable(
            &mut self,
            prompt_ids: &[u32],
            cancel: Option<&std::sync::atomic::AtomicBool>,
        ) -> Result<(Vec<f32>, Vec<f32>, usize), String> {
            self.bind_ctx()?;
            if prompt_ids.is_empty() {
                return Err("Hy41 빈 프롬프트는 프리필 불가".into());
            }
            if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
                return Err(ds_cuda::CANCELLED_ERR.into());
            }
            match self.exec.prefill_reuse_cancellable(prompt_ids, cancel) {
                Ok((logits, hidden, reused)) => {
                    if reused > 0 {
                        eprintln!("[hy41] 프리픽스 재사용 {reused}/{} 토큰(재프리필 {})", prompt_ids.len(), prompt_ids.len() - reused);
                    }
                    Ok((logits, hidden, reused))
                }
                Err(e) => {
                    self.exec.reset_session();
                    if ds_cuda::is_cancelled_err(&e) {
                        Err(e)
                    } else {
                        Err(format!("Hy41 프리필 실패: {e}"))
                    }
                }
            }
        }

        /// 이미지 포함 요청을 처리한다. `rgb_images`가 비어 있으면 `begin_request`와 동일하다.
        /// 반환값: `(이미지 자리 확장 프롬프트 토큰, logits[VOCAB], hidden[D], reused_tokens)`.
        pub fn begin_request_with_images(
            &mut self,
            prompt_ids: &[u32],
            rgb_images: &[(Vec<u8>, usize, usize)],
        ) -> Result<(Vec<u32>, Vec<f32>, Vec<f32>, usize), String> {
            self.begin_request_with_images_cancellable(prompt_ids, rgb_images, None)
        }

        /// 취소 플래그(`cancel`)를 지원하며 이미지 포함 요청을 프리필한다.
        pub fn begin_request_with_images_cancellable(
            &mut self,
            prompt_ids: &[u32],
            rgb_images: &[(Vec<u8>, usize, usize)],
            cancel: Option<&std::sync::atomic::AtomicBool>,
        ) -> Result<(Vec<u32>, Vec<f32>, Vec<f32>, usize), String> {
            if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
                return Err(ds_cuda::CANCELLED_ERR.into());
            }
            if rgb_images.is_empty() {
                let (logits, hidden, reused) = self.begin_request_cancellable(prompt_ids, cancel)?;
                return Ok((prompt_ids.to_vec(), logits, hidden, reused));
            }
            self.bind_ctx()?;
            if prompt_ids.is_empty() {
                return Err("Hy41 빈 프롬프트는 프리필 불가".into());
            }
            const IMAGE_TOKEN_ID: u32 = 120_120;
            let vis = self
                .vision
                .as_ref()
                .ok_or_else(|| "Hy41 비전 인코더가 비활성 상태입니다".to_string())?;
            let mut encoded = Vec::with_capacity(rgb_images.len());
            for (rgb, w, h) in rgb_images {
                if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
                    return Err(ds_cuda::CANCELLED_ERR.into());
                }
                let grid = preprocess_rgb(rgb, *w, *h)?;
                let out = vis.encode_image(self.drv, self.exec.stream(), &grid)?;
                encoded.push(out);
            }
            let mut expanded: Vec<u32> = Vec::with_capacity(prompt_ids.len() + encoded.len() * 64);
            let mut vision_spans: Vec<(usize, &[f32])> = Vec::new();
            let mut img_idx = 0usize;
            for &tok in prompt_ids {
                if tok == IMAGE_TOKEN_ID {
                    let out = encoded.get(img_idx).ok_or_else(|| {
                        format!(
                            "프롬프트의 이미지 토큰 수가 이미지 수({})를 초과",
                            encoded.len()
                        )
                    })?;
                    let base = expanded.len();
                    expanded.extend(std::iter::repeat(IMAGE_TOKEN_ID).take(out.num_tokens));
                    vision_spans.push((base, out.embeddings.as_slice()));
                    img_idx += 1;
                } else {
                    expanded.push(tok);
                }
            }
            if img_idx != encoded.len() {
                return Err(format!(
                    "프롬프트 내 이미지 자리 수({img_idx}) != 이미지 수({})",
                    encoded.len()
                ));
            }
            if expanded.len() > self.ctx {
                return Err(format!(
                    "확장 프롬프트 {} 토큰 > ctx {}",
                    expanded.len(),
                    self.ctx
                ));
            }
            self.exec.reset_session();
            let (logits, hidden) = self
                .exec
                .forward_prefill_with_vision_cancellable(&expanded, &vision_spans, cancel)
                .map_err(|e| {
                    self.exec.reset_session();
                    if ds_cuda::is_cancelled_err(&e) {
                        e
                    } else {
                        format!("Hy41 비전 프리필 실패: {e}")
                    }
                })?;
            Ok((expanded, logits, hidden, 0))
        }

        /// AR 1토큰 전파 후 `logits[VOCAB]`를 반환한다.
        pub fn step_ar(&mut self, token: u32) -> Result<Vec<f32>, String> {
            self.bind_ctx()?;
            let r = self.exec.forward_tokens(&[token]);
            if r.is_err() {
                self.exec.invalidate_reuse();
            }
            r.map_err(|e| format!("Hy41 AR 스텝 실패: {e}"))
        }

        /// 탐욕+Spec이면 DFly2.1 드래프트·검증·커밋을 수행하고,
        /// 그 외에는 AR 1스텝으로 안전하게 폴백한다. 실패하면 재사용 체크포인트를 버린다.
        pub fn step_dfly_spec(
            &mut self,
            anchor: u32,
            hidden: &[f32],
            k: usize,
            sampler: &mut CoreSampler,
        ) -> Result<(Vec<u32>, Vec<f32>), String> {
            let r = self.step_dfly_spec_inner(anchor, hidden, k, sampler);
            if r.is_err() {
                self.exec.invalidate_reuse();
            }
            r
        }

        fn step_dfly_spec_inner(
            &mut self,
            anchor: u32,
            hidden: &[f32],
            k: usize,
            sampler: &mut CoreSampler,
        ) -> Result<(Vec<u32>, Vec<f32>), String> {
            if !sampler.config.is_greedy() || !self.spec_decode {
                let mut logits = self.step_ar(anchor)?;
                let token = sampler.sample(&mut logits);
                return Ok((vec![token], hidden.to_vec()));
            }
            self.bind_ctx()?;
            let start = self.exec.position();
            // 검증창 `1 + k`행이 컨텍스트 끝을 넘지 않도록 클램프하고, 여유가 없으면 AR로 폴백한다.
            let k = k.min(self.exec.capacity().saturating_sub(start + 1));
            if k == 0 {
                let mut logits = self.step_ar(anchor)?;
                let token = sampler.sample(&mut logits);
                return Ok((vec![token], hidden.to_vec()));
            }
            let draft = self
                .exec
                .draft_dfly_dynamic(anchor, hidden, k, self.dfly_floor)
                .map_err(|e| format!("Hy41 DFly 드래프트 실패: {e}"))?;
            let n = draft.drafts.len();
            let mut vtok = Vec::with_capacity(n + 1);
            vtok.push(anchor);
            vtok.extend_from_slice(&draft.drafts);
            let (vlog, vh) = self
                .exec
                .forward_tokens_verify(&vtok)
                .map_err(|e| format!("Hy41 검증 전파 실패: {e}"))?;
            if vlog.len() < (n + 1).saturating_mul(VOCAB) {
                return Err(format!(
                    "Hy41 검증 로짓 길이 부족: {} < {}",
                    vlog.len(),
                    (n + 1).saturating_mul(VOCAB)
                ));
            }
            if vh.len() < (n + 1).saturating_mul(D) {
                return Err(format!(
                    "Hy41 검증 은닉 길이 부족: {} < {}",
                    vh.len(),
                    (n + 1).saturating_mul(D)
                ));
            }
            let mut acc = 0usize;
            for (i, &draft_tok) in draft.drafts.iter().enumerate() {
                let got = argmax_row(&vlog, i)?;
                if got == draft_tok {
                    acc += 1;
                } else {
                    break;
                }
            }
            let bonus = argmax_row(&vlog, acc)?;
            let new_hidden = vh[acc * D..(acc + 1) * D].to_vec();
            self.exec
                .commit_verify(start, 1 + acc)
                .map_err(|e| format!("Hy41 검증 커밋 실패: {e}"))?;
            let mut tokens = Vec::with_capacity(acc + 1);
            tokens.extend_from_slice(&draft.drafts[..acc]);
            tokens.push(bonus);
            Ok((tokens, new_hidden))
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub use linux_impl::Hy41GpuRuntime;

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
mod stub_impl {
    use std::path::Path;

    use ds_core::Sampler as CoreSampler;

    /// 비-Linux 크로스 컴파일용 스텁(GPU 기능은 Linux x86_64에서만 지원).
    pub struct Hy41GpuRuntime;

    impl Hy41GpuRuntime {
        pub fn open(_model_dir: &Path, _spec_decode: bool) -> Result<Self, String> {
            Err("Hy41 GPU 런타임은 Linux x86_64에서만 지원됩니다".into())
        }

        pub fn vram_weights_bytes(&self) -> u64 {
            0
        }

        pub fn vram_usage(&self) -> (u64, u64) {
            (0, 0)
        }

        pub fn context_cap(&self) -> usize {
            0
        }

        pub fn spec_decode_enabled(&self) -> bool {
            false
        }

        pub fn engram_enabled(&self) -> bool {
            false
        }

        pub fn dfly_k(&self) -> usize {
            4
        }

        pub fn cublas_available(&self) -> bool {
            false
        }

        pub fn prefix_reuse_enabled(&self) -> bool {
            false
        }

        pub fn reset_session(&mut self) {}

        pub fn end_request(&mut self) {}

        pub fn vision_loaded(&self) -> bool {
            false
        }

        pub fn begin_request(&mut self, _prompt_ids: &[u32]) -> Result<(Vec<f32>, Vec<f32>, usize), String> {
            Err("Hy41 GPU 런타임은 Linux x86_64에서만 지원됩니다".into())
        }

        pub fn begin_request_cancellable(
            &mut self,
            _prompt_ids: &[u32],
            _cancel: Option<&std::sync::atomic::AtomicBool>,
        ) -> Result<(Vec<f32>, Vec<f32>, usize), String> {
            Err("Hy41 GPU 런타임은 Linux x86_64에서만 지원됩니다".into())
        }

        pub fn begin_request_with_images(
            &mut self,
            _prompt_ids: &[u32],
            _rgb_images: &[(Vec<u8>, usize, usize)],
        ) -> Result<(Vec<u32>, Vec<f32>, Vec<f32>, usize), String> {
            Err("Hy41 GPU 런타임은 Linux x86_64에서만 지원됩니다".into())
        }

        pub fn begin_request_with_images_cancellable(
            &mut self,
            _prompt_ids: &[u32],
            _rgb_images: &[(Vec<u8>, usize, usize)],
            _cancel: Option<&std::sync::atomic::AtomicBool>,
        ) -> Result<(Vec<u32>, Vec<f32>, Vec<f32>, usize), String> {
            Err("Hy41 GPU 런타임은 Linux x86_64에서만 지원됩니다".into())
        }

        pub fn step_ar(&mut self, _token: u32) -> Result<Vec<f32>, String> {
            Err("Hy41 GPU 런타임은 Linux x86_64에서만 지원됩니다".into())
        }

        pub fn step_dfly_spec(
            &mut self,
            _anchor: u32,
            _hidden: &[f32],
            _k: usize,
            _sampler: &mut CoreSampler,
        ) -> Result<(Vec<u32>, Vec<f32>), String> {
            Err("Hy41 GPU 런타임은 Linux x86_64에서만 지원됩니다".into())
        }
    }
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
pub use stub_impl::Hy41GpuRuntime;
