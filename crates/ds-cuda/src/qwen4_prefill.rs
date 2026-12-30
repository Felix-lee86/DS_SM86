//! Qwen4 프리필(Phase 2B): 검증창(M ≤ 8) 커널을 재사용한 **창 프리필**.
//!
//! 프롬프트를 8토큰 창으로 잘라 `verify_graph_nohead`(lm_head·argmax 생략 그래프)를 반복하고 창마다 `commit_window_all`로
//! GDN 상태를 전진시킨다. 마지막 창만 `head`를 포함해 첫 토큰(argmax)과 로짓을 낸다. 검증창은 AR M=1과 비트 일치하므로
//! (HANDOFF Phase 2A-3) 창 프리필 = AR 프리필이다. 창 안에서 가중치를 8토큰이 공유하므로 처리량이 AR의 수 배다.
//! 드래프터가 주어지면 프리필 끝의 마지막 ≤2048+8 위치 구간만 창마다 탭 8행을 드래프터 컨텍스트에 적재한다.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::qwen4_dflash::Qwen4Drafter;
use crate::qwen4_gpu_exec::{Qwen4Exec, VOCAB};
use crate::qwen4_verify::MM;

/// 드래프터가 보는 컨텍스트 길이(슬라이딩 윈도).
const DRAFTER_WINDOW: usize = 2048;

/// 프리필 결과.
#[derive(Debug, Default)]
pub struct PrefillOut {
    /// 프롬프트 마지막 위치의 argmax(첫 생성 토큰).
    pub next: u32,
    /// 마지막 위치 로짓(요청 시).
    pub last_logits: Vec<f32>,
    /// 벽시계 초(호스트 입력 준비·그래프·최종 D2H 포함).
    pub seconds: f64,
    pub windows: usize,
}

impl<'d> Qwen4Exec<'d> {
    /// 창 프리필. `reset()` 후 `tokens` 전체를 처리하고 마지막 토큰의 출력을 돌려준다. 이후 `step_graph(tokens+[next], tokens.len())`로
    /// AR 디코드를 이어가거나 `spec_continue`로 투기적 디코드를 이어갈 수 있다. `dr`가 있으면 호출 전 `set_taps(true)` 필요.
    pub fn prefill_windows(
        &self,
        tokens: &[u32],
        dr: Option<&Qwen4Drafter<'_, '_>>,
        want_logits: bool,
    ) -> Result<PrefillOut, String> {
        self.prefill_windows_from(tokens, 0, dr, want_logits)
    }

    /// `start_pos == 0`이면 `reset()` 후 전체, `> 0`이면 기존 상태(Prefix 캐시 복원 직후)에서 `start_pos..`만 이어 창 프리필한다.
    pub fn prefill_windows_from(
        &self,
        tokens: &[u32],
        start_pos: usize,
        dr: Option<&Qwen4Drafter<'_, '_>>,
        want_logits: bool,
    ) -> Result<PrefillOut, String> {
        self.prefill_windows_from_cancellable(tokens, start_pos, dr, want_logits, None)
    }

    /// 취소 플래그(`cancel`)를 창 경계마다 검사하며 창 프리필을 수행한다.
    pub fn prefill_windows_from_cancellable(
        &self,
        tokens: &[u32],
        start_pos: usize,
        dr: Option<&Qwen4Drafter<'_, '_>>,
        want_logits: bool,
        cancel: Option<&AtomicBool>,
    ) -> Result<PrefillOut, String> {
        let p = tokens.len();
        if p == 0 || start_pos >= p || p > self.cfg.max_ctx {
            return Err(format!("프롬프트 범위 오류: start_pos {start_pos}, len {p}, max_ctx {}", self.cfg.max_ctx));
        }
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(crate::CANCELLED_ERR.into());
        }
        if start_pos == 0 {
            self.reset()?;
        }
        let t0 = Instant::now();
        let rem = p - start_pos;
        let nwin = rem.div_ceil(MM);
        let drafter_from = p.saturating_sub(DRAFTER_WINDOW + MM);
        for w in 0..nwin {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                let _ = self.synchronize();
                return Err(crate::CANCELLED_ERR.into());
            }
            let pos = start_pos + w * MM;
            let m = (p - pos).min(MM);
            if w + 1 == nwin {
                self.verify_graph(tokens, pos, m)?;
            } else {
                self.verify_graph_nohead(tokens, pos, m)?;
            }
            if let Some(dr) = dr {
                if pos + m > drafter_from {
                    dr.stage_taps_from_exec()?;
                    dr.ctx_prefill(pos, m, true)?;
                }
            }
            self.commit_window_all()?;
        }
        let m_last = p - (start_pos + (nwin - 1) * MM);
        let next = *self.read_verify_tokens(m_last)?.last().ok_or("빈 검증 토큰")?;
        let last_logits = if want_logits {
            let all = self.read_verify_logits(m_last)?;
            all[(m_last - 1) * VOCAB..m_last * VOCAB].to_vec()
        } else {
            Vec::new()
        };
        Ok(PrefillOut { next, last_logits, seconds: t0.elapsed().as_secs_f64(), windows: nwin })
    }
}
