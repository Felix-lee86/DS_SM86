//! 전용 GPU 실행 OS 스레드(`gpu_worker`) 스텁.
//!
//! 후속 Phase에서 RTX 3090 Primary Context를 이 단일 스레드가 독점 보유하고,
//! Tokio 호스트 계층과는 유한 채널로만 통신한다.

use std::sync::mpsc::{self, Sender};
use std::thread::{self, JoinHandle};

use ds_core::{CommittedWindow, EngineError, Result};

/// GPU 스레드로 전달되는 명령.
#[derive(Debug)]
pub enum GpuCommand {
    /// 헬스체크/상태 조회 스텁.
    Health {
        reply: Sender<Result<String>>,
    },
    /// 디코드 1창 요청 스텁.
    DecodeWindow {
        tokens: Vec<u32>,
        reply: Sender<Result<CommittedWindow>>,
    },
    /// 스레드 종료.
    Shutdown,
}

/// `gpu_worker` 핸들.
pub struct GpuWorkerHandle {
    tx: Sender<GpuCommand>,
    join: Option<JoinHandle<()>>,
}

impl GpuWorkerHandle {
    /// 전용 OS 스레드를 1개 생성한다.
    pub fn spawn() -> Self {
        let (tx, rx) = mpsc::channel::<GpuCommand>();
        let join = thread::Builder::new()
            .name("ds-gpu-worker".to_string())
            .spawn(move || {
                while let Ok(cmd) = rx.recv() {
                    match cmd {
                        GpuCommand::Health { reply } => {
                            let _ = reply.send(Ok("gpu_worker stub: ready".to_string()));
                        }
                        GpuCommand::DecodeWindow { tokens, reply } => {
                            if tokens.is_empty() {
                                let _ = reply.send(Err(EngineError::InvalidConfig(
                                    "빈 토큰 입력".into(),
                                )));
                            } else {
                                let _ = reply.send(Ok(CommittedWindow {
                                    tokens: vec![*tokens.last().unwrap()],
                                    accepted_draft_tokens: 0,
                                    proposed_draft_tokens: 0,
                                }));
                            }
                        }
                        GpuCommand::Shutdown => break,
                    }
                }
            })
            .expect("gpu_worker 스레드 생성 실패");
        Self {
            tx,
            join: Some(join),
        }
    }

    /// 상태 조회 스텁 호출.
    pub fn health(&self) -> Result<String> {
        let (reply, rx) = mpsc::channel();
        self.tx
            .send(GpuCommand::Health { reply })
            .map_err(|_| EngineError::Gpu("gpu_worker 종료됨".into()))?;
        rx.recv()
            .map_err(|_| EngineError::Gpu("응답 채널 종료됨".into()))?
    }

    /// 디코드 1창 스텁 호출.
    pub fn decode_window(&self, tokens: Vec<u32>) -> Result<CommittedWindow> {
        let (reply, rx) = mpsc::channel();
        self.tx
            .send(GpuCommand::DecodeWindow { tokens, reply })
            .map_err(|_| EngineError::Gpu("gpu_worker 종료됨".into()))?;
        rx.recv()
            .map_err(|_| EngineError::Gpu("응답 채널 종료됨".into()))?
    }

    /// 스레드 종료 및 조인.
    pub fn shutdown(mut self) {
        let _ = self.tx.send(GpuCommand::Shutdown);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

impl Drop for GpuWorkerHandle {
    fn drop(&mut self) {
        let _ = self.tx.send(GpuCommand::Shutdown);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_worker_stub_roundtrip() {
        let worker = GpuWorkerHandle::spawn();
        assert!(worker.health().is_ok());
        let out = worker.decode_window(vec![1, 2, 3]).unwrap();
        assert_eq!(out.tokens, vec![3]);
        worker.shutdown();
    }
}
