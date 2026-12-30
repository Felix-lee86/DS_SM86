//! 배치 Spec의 타깃·초안 공용 후보 추출. CUDA 행 간격과 실제 어휘 수를 구분한다.
use crate::cubin_registry::embedded_cubin;
use crate::driver::{CudaDriver, CudaModule, CudaStream, DeviceBuf, PinnedBuf};
use ds_core::{sample_gumbel_max_top_k, SamplerConfig};

const K: usize = 128;
const ROW_BYTES: usize = K * 8 + 8;
pub(crate) const MAX_ROWS: usize = 16;
const SYMBOL: &str = "ds_row_topk_f32";

fn grid(rows: usize, stride: usize, vocab: usize) -> Result<[u32; 3], String> {
    if !(1..=MAX_ROWS).contains(&rows) || vocab == 0 || vocab > stride || stride > i32::MAX as usize
    {
        return Err(format!("Top-K 형상 오류 {rows}×{stride}, 어휘 {vocab}"));
    }
    Ok([rows as u32, 1, 1])
}

fn err(e: impl ToString) -> String {
    e.to_string()
}

/// 행별 온도와 결과 버퍼는 그래프 밖에서 초안과 검증이 순서대로 재사용한다.
pub(crate) struct TopK<'d> {
    driver: &'d CudaDriver,
    module: CudaModule<'d>,
    buf: DeviceBuf<'d>,
    host: PinnedBuf<'d>,
}

impl<'d> TopK<'d> {
    pub fn new(driver: &'d CudaDriver) -> Result<Self, String> {
        let bytes = MAX_ROWS * (ROW_BYTES + 4);
        let image = embedded_cubin("common_sm86").ok_or("공용 cubin 없음")?;
        let module = driver.module_load_data(image).map_err(err)?;
        module.function(SYMBOL).map_err(err)?;
        Ok(Self {
            driver,
            module,
            buf: driver.mem_alloc(bytes).map_err(err)?,
            host: driver.mem_host_alloc(bytes).map_err(err)?,
        })
    }

    /// 행 순서대로 (설정, 예측할 절대 위치)를 받는다. greedy 행은 기존 GPU 결과를 보존한다.
    pub(crate) fn sample_at(
        &mut self,
        stream: &CudaStream<'_>,
        ptr: u64,
        stride: usize,
        vocab: usize,
        rows: &[(SamplerConfig, usize)],
        tokens: &mut [u32],
    ) -> Result<(), String> {
        let grid = grid(rows.len(), stride, vocab)?;
        if tokens.len() != rows.len() {
            return Err("Top-K 결과 행 수 불일치".into());
        }
        let active = |cfg: &SamplerConfig| cfg.temperature.is_finite() && cfg.temperature > 0.01;
        if !rows.iter().any(|(c, _)| active(c)) {
            return Ok(());
        }
        let out = self.buf.as_raw();
        let temps = out + (MAX_ROWS * ROW_BYTES) as u64;
        let (dst, src) = self.host.as_mut_slice().split_at_mut(MAX_ROWS * ROW_BYTES);
        for ((cfg, _), slot) in rows.iter().zip(src.chunks_exact_mut(4)) {
            let t = if active(cfg) { cfg.temperature } else { 0.0 };
            slot.copy_from_slice(&t.to_le_bytes());
        }
        let (pitch, width) = (stride as u32, vocab as u32);
        let mut args = crate::qwen4_gpu_exec::kargs![ptr, pitch, width, temps, out];
        let f = self.module.function(SYMBOL).map_err(err)?;
        self.driver
            .memcpy_h2d_async_at(temps, &src[..rows.len() * 4], stream)
            .map_err(err)?;
        // SAFETY: (u64,u32,u32,u64,u64), 한 블록이 1032바이트 한 행만 쓴다.
        unsafe {
            f.launch_raw(
                grid,
                [256, 1, 1],
                0,
                stream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        }
        .map_err(err)?;
        self.driver
            .memcpy_d2h_async_at(&mut dst[..rows.len() * ROW_BYTES], out, stream)
            .map_err(err)?;
        stream.synchronize().map_err(err)?;
        for (i, &(cfg, pos)) in rows.iter().enumerate() {
            if !active(&cfg) {
                continue;
            }
            let data = &dst[i * ROW_BYTES..(i + 1) * ROW_BYTES];
            let word = |off: usize| u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
            let mut c: Vec<_> = (0..K)
                .map(|j| (word(8 * j), f32::from_bits(word(8 * j + 4))))
                .take_while(|x| x.0 != u32::MAX)
                .collect();
            let z = f32::from_bits(word(K * 8 + 4));
            let tp = if let Some(p) = nucleus(&mut c, cfg, z, vocab) {
                p
            } else {
                // 높은 온도, 큰 top_k, 질량 경계의 반올림 불확실성은 해당 행만 원본으로 계산.
                let mut raw = vec![0u8; vocab * 4];
                self.driver
                    .memcpy_d2h_async_at(&mut raw, ptr + (i * stride * 4) as u64, stream)
                    .map_err(err)?;
                stream.synchronize().map_err(err)?;
                c = raw
                    .chunks_exact(4)
                    .enumerate()
                    .map(|(id, b)| (id as u32, f32::from_le_bytes(b.try_into().unwrap())))
                    .filter(|x| x.1.is_finite())
                    .collect();
                if cfg.top_k > 0 && c.len() > cfg.top_k as usize {
                    c.select_nth_unstable_by(cfg.top_k as usize - 1, |a, b| {
                        b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0))
                    });
                    c.truncate(cfg.top_k as usize);
                }
                cfg.top_p
            };
            tokens[i] = sample_gumbel_max_top_k(&mut c, cfg.temperature, tp, cfg.seed, pos);
        }
        Ok(())
    }
}

// top_k가 먼저 적용되면 그 집합에서 정규화한다. 그 외에는 p'=p·Z_all/Z_top을
// f32로 재반올림하지 않고 동치인 누적합 >= p·Z_all 위치에서 직접 자른다.
fn nucleus(c: &mut Vec<(u32, f32)>, cfg: SamplerConfig, z: f32, vocab: usize) -> Option<f32> {
    if c.len() < K || vocab <= K || (1..=K as u32).contains(&cfg.top_k) {
        if cfg.top_k > 0 {
            c.truncate(cfg.top_k as usize);
        }
        return Some(cfg.top_p);
    }
    if cfg.top_k != 0 || !(cfg.top_p > 0. && cfg.top_p < 1.) || !z.is_finite() || z < 1. {
        return None;
    }
    let threshold = f64::from(z) * f64::from(cfg.top_p);
    // expf 입력·출력과 Z의 f32 반올림이 경계 토큰을 바꿀 수 있는 경우 보수적으로 폴백.
    let margin = threshold * 1e-5;
    let inv = 1. / f64::from(cfg.temperature);
    let max = f64::from(c[0].1) * inv;
    let mut sum = 0.;
    for i in 0..c.len() {
        sum += (f64::from(c[i].1) * inv - max).exp();
        if (sum - threshold).abs() <= margin {
            return None;
        }
        if sum > threshold {
            c.truncate(i + 1);
            return Some(1.);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_and_grid() {
        assert_eq!(grid(16, 202240, 202048).unwrap(), [16, 1, 1]);
        assert_eq!(ROW_BYTES * 16, 16512);
        for (m, s, v) in [(0, 1, 1), (17, 1, 1), (1, 3, 4), (1, 0, 0)] {
            assert!(grid(m, s, v).is_err());
        }
        let cu = include_str!("../../../kernels/sm86/common_sm86.cu");
        assert!(cu.contains(
            "ds_row_topk_f32(const float* __restrict__ logits, unsigned stride, unsigned vocab,"
        ));
        assert!(cu.contains("const float* __restrict__ temps, DsTopRow* __restrict__ out)"));
        assert!(cu.contains("sizeof(DsTopRow) == 1032"));
    }

    #[test]
    fn coupled_matches_full_and_rejects_uncertain_tail() {
        let mut cfg = SamplerConfig {
            temperature: 0.7,
            top_p: 0.95,
            ..Default::default()
        };
        let full: Vec<_> = (0..512).map(|i| (i, -(i as f32) / 30.)).collect();
        let z = full
            .iter()
            .map(|x| (x.1 as f64 / cfg.temperature as f64).exp())
            .sum::<f64>() as f32;
        let mut c = full[..K].to_vec();
        let p = nucleus(&mut c, cfg, z, full.len()).unwrap();
        for pos in 1..65 {
            assert_eq!(
                sample_gumbel_max_top_k(&mut c, cfg.temperature, p, 91, pos),
                sample_gumbel_max_top_k(&mut full.clone(), cfg.temperature, cfg.top_p, 91, pos)
            );
        }
        let mut flat: Vec<_> = (0..K as u32).map(|i| (i, 0.)).collect();
        assert_eq!(nucleus(&mut flat, cfg, 512., 512), None);
        cfg.top_p = 0.5;
        assert_eq!(nucleus(&mut flat, cfg, 200., 200), None);
        cfg.top_k = 129;
        assert_eq!(nucleus(&mut flat, cfg, 200., 200), None);
        cfg.top_k = 7;
        assert_eq!(nucleus(&mut flat, cfg, 200., 200), Some(0.5));
        assert_eq!(flat.len(), 7);
    }
}
