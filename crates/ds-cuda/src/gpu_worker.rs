//! 전용 GPU 실행 OS 스레드(`gpu_worker`)와 CUDA Graph 상태 머신.
//!
//! 단일 OS 스레드가 RTX 3090 Primary Context를 독점 보유하고,
//! 호스트 계층은 유한 채널 명령 큐로만 통신한다. CUDA 드라이버 호출은
//! 아직 mock 모드이며, 고정 디바이스 메타(`StepMeta`)와 그래프 캡처/재생
//! 상태 전이는 실제 드라이버 래퍼가 그대로 사용할 수 있게 고정한다.

use std::sync::mpsc::{self, Sender, SyncSender};
use std::thread::{self, JoinHandle};

use ds_core::{CommittedWindow, EngineError, Result, StepParams};

/// 검증 창 최대 행 수(동적 DDTree 최대 32노드, 루트 포함).
pub const MAX_STEP_ROWS: usize = 32;
const _: () = assert!(MAX_STEP_ROWS == 32);
/// 기존 M=16 직선 체인(루트 1 + 초안 16 = 17행) 상한.
pub const LEGACY_CHAIN_MAX_ROWS: usize = 17;

/// CUDA Graph 캡처 대상 고정 버킷.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GraphBucket {
    M1,
    M4,
    M17,
    M32,
}

impl GraphBucket {
    /// 버킷의 최대 행 수.
    pub const fn rows(self) -> u32 {
        match self {
            Self::M1 => 1,
            Self::M4 => 4,
            Self::M17 => 17,
            Self::M32 => 32,
        }
    }

    /// 등록 가능한 전체 버킷 목록.
    pub const ALL: [Self; 4] = [Self::M1, Self::M4, Self::M17, Self::M32];
}

/// 고정 디바이스 메타데이터(`d_step_meta`).
///
/// CUDA 커널 ABI와 1:1 대응하는 `#[repr(C)]` 고정 크기(272 B, 16 B 정렬) 구조체.
/// 호스트는 매 창마다 고정 Pinned 버퍼에 이 값을 기록해 H2D(<4 KiB) 후
/// 동일한 `CUgraphExec`를 주소 변경 없이 재생한다.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepMeta {
    pub pos: [u32; MAX_STEP_ROWS],
    pub valid_rows: u32,
    pub max_pos: u32,
    pub tree_mask: [u32; MAX_STEP_ROWS],
}

impl Default for StepMeta {
    fn default() -> Self {
        Self {
            pos: [0; MAX_STEP_ROWS],
            valid_rows: 0,
            max_pos: 0,
            tree_mask: [0; MAX_STEP_ROWS],
        }
    }
}

impl StepMeta {
    /// 직렬화 바이트 크기(커널 ABI 고정).
    pub const SIZE: usize = std::mem::size_of::<Self>();

    /// 단일 루트 행(비투기 `M=1`) 메타 생성.
    pub fn single(position: u32) -> Self {
        let mut meta = Self::default();
        meta.valid_rows = 1;
        meta.max_pos = position;
        meta.pos[0] = position;
        meta.tree_mask[0] = 1;
        meta
    }

    /// 순차 프리필 배치(`rows`개 연속 토큰)용 메타 생성.
    ///
    /// 각 행은 자기 위치 `start_pos + i`를 가지며, 조상 마스크는 인과 순서
    /// `[0..=i]`만 허용한다(`(1 << (i + 1)) - 1`). 루트 비트 0을 포함하므로
    /// 기존 트리 검증 계약(`StepMeta::validate`)도 그대로 통과한다.
    pub fn sequential(start_pos: u32, rows: u32) -> Self {
        let mut meta = Self::default();
        let clamped = rows.min(MAX_STEP_ROWS as u32);
        meta.valid_rows = clamped;
        meta.max_pos = start_pos.saturating_add(clamped.saturating_sub(1));
        for i in 0..clamped as usize {
            meta.pos[i] = start_pos.saturating_add(i as u32);
            meta.tree_mask[i] = (1u32 << (i + 1)) - 1;
        }
        meta
    }

    /// 투기적 검증 체인(`루트 1 + 초안 draft_count`, 최대 16)용 메타 생성.
    ///
    /// 행 0은 현재 위치의 루트 토큰이고, 행 `i+1`은 위치 `root_pos+1+i`의
    /// 초안 토큰이다. 각 행의 조상 마스크는 체인 접두 `[0..=i]`를 허용한다.
    /// `draft_count`가 16을 넘으면 안전하게 16으로 제한한다.
    pub fn tree_verify(root_pos: u32, draft_count: u32) -> Self {
        let clamped = draft_count.min((LEGACY_CHAIN_MAX_ROWS - 1) as u32);
        Self::sequential(root_pos, clamped + 1)
    }

    /// `tree_verify`의 엄격 검증 버전(초안이 16개를 넘으면 오류).
    pub fn try_tree_verify(root_pos: u32, draft_count: u32) -> Result<Self> {
        if draft_count > (LEGACY_CHAIN_MAX_ROWS - 1) as u32 {
            return Err(EngineError::InvalidConfig(format!(
                "투기적 초안 수 {} > 최대 {}",
                draft_count,
                LEGACY_CHAIN_MAX_ROWS - 1
            )));
        }
        let meta = Self::tree_verify(root_pos, draft_count);
        meta.validate()?;
        Ok(meta)
    }

    /// 동적 DDTree 노드 메타 생성(깊이별 RoPE 위치 `root_pos + depth`,
    /// 조상 비트마스크, 최대 32노드). `depth[0]`은 0이어야 한다.
    pub fn tree_nodes(root_pos: u32, depths: &[u32], masks: &[u32]) -> Result<Self> {
        let rows = depths.len();
        if rows == 0 || rows > MAX_STEP_ROWS || masks.len() != rows {
            return Err(EngineError::InvalidConfig(format!(
                "DDTree 메타 행 수 오류: {} / {}",
                depths.len(),
                masks.len()
            )));
        }
        let mut meta = Self::default();
        meta.valid_rows = rows as u32;
        let mut max_pos = root_pos;
        for i in 0..rows {
            if depths[i] > 16 {
                return Err(EngineError::InvalidConfig(format!(
                    "DDTree 깊이 {} > 최대 16",
                    depths[i]
                )));
            }
            let pos = root_pos.saturating_add(depths[i]);
            meta.pos[i] = pos;
            meta.tree_mask[i] = masks[i];
            if pos > max_pos {
                max_pos = pos;
            }
        }
        meta.max_pos = max_pos;
        meta.validate()?;
        Ok(meta)
    }

    /// 조상 마스크가 연속 인과 접두(`[0..=i]`)인지(기존 직선 체인/순차 배치) 판정.
    pub fn is_linear_chain(&self) -> bool {
        let rows = self.valid_rows as usize;
        if rows == 0 || rows > MAX_STEP_ROWS {
            return false;
        }
        for i in 0..rows {
            let expected = if i == 31 {
                u32::MAX
            } else {
                (1u32 << (i + 1)) - 1
            };
            if self.tree_mask[i] != expected {
                return false;
            }
        }
        true
    }

    /// `StepParams`(ds-core ABI)에서 변환.
    pub fn from_step_params(p: StepParams) -> Self {
        Self {
            pos: p.pos,
            valid_rows: p.valid_rows,
            max_pos: p.max_pos,
            tree_mask: p.tree_mask,
        }
    }

    /// `StepParams`로 변환.
    pub fn to_step_params(self) -> StepParams {
        StepParams {
            pos: self.pos,
            valid_rows: self.valid_rows,
            max_pos: self.max_pos,
            tree_mask: self.tree_mask,
        }
    }

    /// 메타 불변식 검증.
    ///
    /// - `valid_rows`는 `1..=17`
    /// - 유효 행의 `pos <= max_pos`
    /// - 각 유효 행의 조상 마스크는 자기 비트 포함, 루트(0) 포함,
    ///   자기보다 뒤 인덱스 비트 없음(위상 정렬 트리), 유효 행 범위 밖 비트 없음.
    pub fn validate(&self) -> Result<()> {
        let rows = self.valid_rows as usize;
        if rows == 0 || rows > MAX_STEP_ROWS {
            return Err(EngineError::InvalidConfig(format!(
                "StepMeta valid_rows 범위 위반: {} (1..={MAX_STEP_ROWS})",
                self.valid_rows
            )));
        }
        let valid_bits: u32 = if rows == 32 {
            u32::MAX
        } else {
            (1u32 << rows) - 1
        };
        for i in 0..rows {
            let mask = self.tree_mask[i];
            let self_bit = 1u32 << i;
            if mask & self_bit == 0 {
                return Err(EngineError::InvalidConfig(format!(
                    "StepMeta row {i} 조상 마스크에 자기 비트 누락"
                )));
            }
            if mask & 1 == 0 {
                return Err(EngineError::InvalidConfig(format!(
                    "StepMeta row {i} 조상 마스크에 루트 비트 누락"
                )));
            }
            if mask & !valid_bits != 0 {
                return Err(EngineError::InvalidConfig(format!(
                    "StepMeta row {i} 조상 마스크에 유효 범위 밖 비트"
                )));
            }
            let allowed = if i == 31 {
                u32::MAX
            } else {
                (1u32 << (i + 1)) - 1
            };
            if mask & !allowed != 0 {
                return Err(EngineError::InvalidConfig(format!(
                    "StepMeta row {i} 조상 마스크가 위상 순서 위반"
                )));
            }
            if self.pos[i] > self.max_pos {
                return Err(EngineError::InvalidConfig(format!(
                    "StepMeta row {i} pos {} > max_pos {}",
                    self.pos[i], self.max_pos
                )));
            }
        }
        Ok(())
    }

    /// 고정 Pinned 호스트 버퍼에 리틀엔디언으로 기록한다.
    pub fn write_le(&self, dst: &mut [u8]) -> Result<()> {
        if dst.len() < Self::SIZE {
            return Err(EngineError::InvalidConfig(format!(
                "StepMeta 버퍼 부족: {} < {}",
                dst.len(),
                Self::SIZE
            )));
        }
        let mut off = 0usize;
        for v in self.pos.iter().copied() {
            dst[off..off + 4].copy_from_slice(&v.to_le_bytes());
            off += 4;
        }
        dst[off..off + 4].copy_from_slice(&self.valid_rows.to_le_bytes());
        off += 4;
        dst[off..off + 4].copy_from_slice(&self.max_pos.to_le_bytes());
        off += 4;
        for v in self.tree_mask.iter().copied() {
            dst[off..off + 4].copy_from_slice(&v.to_le_bytes());
            off += 4;
        }
        debug_assert!(off <= Self::SIZE);
        Ok(())
    }
}

const _: () = assert!(std::mem::size_of::<StepMeta>() == 272);
const _: () = assert!(std::mem::size_of::<StepMeta>() % 16 == 0);
const _: () = assert!(std::mem::align_of::<StepMeta>() == 16);

/// CUDA Graph 캡처/재생 상태.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphState {
    /// 아직 캡처되지 않음.
    Uncaptured,
    /// 캡처 완료, 재생 대기.
    Captured {
        arena_generation: u32,
        bucket: GraphBucket,
    },
    /// 재생 진행 중(동기 mock에서는 begin/finish 사이).
    Replaying {
        arena_generation: u32,
        bucket: GraphBucket,
    },
    /// 문맥 오염 격리 상태. 재생 즉시 거부.
    Poisoned { reason: String },
}

/// 그래프 상태 머신 관측 스냅샷.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphStatus {
    pub state: GraphState,
    pub capture_count: u64,
    pub replay_count: u64,
}

/// CUDA Graph 캡처/재생 상태 머신.
///
/// 1회 캡처된 그래프는 동일 아레나 세대에서 주소 변경 없이
/// `Uncaptured -> Captured -> Replaying -> Captured`를 반복한다.
#[derive(Debug, Clone)]
pub struct GraphStateMachine {
    state: GraphState,
    capture_count: u64,
    replay_count: u64,
}

impl Default for GraphStateMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl GraphStateMachine {
    /// 초기 `Uncaptured` 상태.
    pub fn new() -> Self {
        Self {
            state: GraphState::Uncaptured,
            capture_count: 0,
            replay_count: 0,
        }
    }

    /// 현재 상태.
    pub fn state(&self) -> &GraphState {
        &self.state
    }

    /// 관측 스냅샷.
    pub fn status(&self) -> GraphStatus {
        GraphStatus {
            state: self.state.clone(),
            capture_count: self.capture_count,
            replay_count: self.replay_count,
        }
    }

    /// 문맥 오염 여부.
    pub fn is_poisoned(&self) -> bool {
        matches!(self.state, GraphState::Poisoned { .. })
    }

    /// 그래프를 1회 캡처한다(버킷·아레나 세대 고정).
    pub fn capture(&mut self, bucket: GraphBucket, arena_generation: u32) -> Result<()> {
        match &self.state {
            GraphState::Poisoned { reason } => Err(EngineError::Gpu(format!(
                "그래프 문맥이 Poisoned 상태입니다: {reason}"
            ))),
            GraphState::Uncaptured => {
                self.state = GraphState::Captured {
                    arena_generation,
                    bucket,
                };
                self.capture_count += 1;
                Ok(())
            }
            GraphState::Captured { .. } | GraphState::Replaying { .. } => {
                Err(EngineError::InvalidConfig(
                    "이미 캡처된 그래프는 재캡처하지 않고 재생해야 합니다".into(),
                ))
            }
        }
    }

    /// 재생 시작(입력 메타 검증 포함). 세대 불일치 시 문맥을 오염시킨다.
    pub fn begin_replay(
        &mut self,
        bucket: GraphBucket,
        arena_generation: u32,
        meta: &StepMeta,
    ) -> Result<()> {
        match &self.state {
            GraphState::Poisoned { reason } => Err(EngineError::Gpu(format!(
                "그래프 문맥이 Poisoned 상태입니다: {reason}"
            ))),
            GraphState::Captured {
                arena_generation: cap_gen,
                bucket: cap_bucket,
            } => {
                if *cap_gen != arena_generation {
                    let reason = format!(
                        "아레나 세대 불일치: 캡처 {cap_gen} != 현재 {arena_generation}"
                    );
                    self.state = GraphState::Poisoned {
                        reason: reason.clone(),
                    };
                    return Err(EngineError::Gpu(reason));
                }
                if *cap_bucket != bucket {
                    return Err(EngineError::InvalidConfig(format!(
                        "그래프 버킷 불일치: 캡처 {:?} != 요청 {:?}",
                        cap_bucket, bucket
                    )));
                }
                meta.validate()?;
                if meta.valid_rows > bucket.rows() {
                    return Err(EngineError::InvalidConfig(format!(
                        "StepMeta valid_rows {} > 버킷 {:?} 행 수 {}",
                        meta.valid_rows,
                        bucket,
                        bucket.rows()
                    )));
                }
                self.state = GraphState::Replaying {
                    arena_generation,
                    bucket,
                };
                Ok(())
            }
            GraphState::Uncaptured => Err(EngineError::InvalidConfig(
                "캡처되지 않은 그래프는 재생할 수 없습니다".into(),
            )),
            GraphState::Replaying { .. } => Err(EngineError::InvalidConfig(
                "이미 재생 중인 그래프입니다".into(),
            )),
        }
    }

    /// 재생 완료. `Replaying -> Captured`.
    pub fn finish_replay(&mut self, arena_generation: u32, bucket: GraphBucket) -> Result<()> {
        match &self.state {
            GraphState::Replaying {
                arena_generation: cur_gen,
                bucket: cur_bucket,
            } if *cur_gen == arena_generation && *cur_bucket == bucket => {
                self.state = GraphState::Captured {
                    arena_generation,
                    bucket,
                };
                self.replay_count += 1;
                Ok(())
            }
            _ => Err(EngineError::InvalidConfig(
                "재생 중 상태가 아니어서 종료할 수 없습니다".into(),
            )),
        }
    }

    /// 검증 후 즉시 재생 완료까지 수행한다.
    pub fn replay(
        &mut self,
        bucket: GraphBucket,
        arena_generation: u32,
        meta: &StepMeta,
    ) -> Result<()> {
        self.begin_replay(bucket, arena_generation, meta)?;
        self.finish_replay(arena_generation, bucket)
    }

    /// GPU 오류로 문맥을 오염 격리한다.
    pub fn poison(&mut self, reason: impl Into<String>) {
        self.state = GraphState::Poisoned {
            reason: reason.into(),
        };
    }

    /// 새 아레나 세대에서 상태 머신을 초기화한다(재캡처 필요).
    pub fn reset(&mut self, _new_arena_generation: u32) {
        self.state = GraphState::Uncaptured;
    }
}

/// GPU 스레드로 전달되는 명령.
#[derive(Debug)]
pub enum GpuCommand {
    /// 헬스체크/상태 조회.
    Health { reply: Sender<Result<String>> },
    /// 디코드 1창 요청(mock 실행).
    DecodeWindow {
        tokens: Vec<u32>,
        meta: StepMeta,
        reply: Sender<Result<CommittedWindow>>,
    },
    /// 고정 버킷 Graph 캡처.
    CaptureGraph {
        bucket: GraphBucket,
        reply: Sender<Result<()>>,
    },
    /// 고정 버킷 Graph 재생.
    ReplayGraph {
        bucket: GraphBucket,
        meta: StepMeta,
        reply: Sender<Result<StepMeta>>,
    },
    /// 그래프 상태 스냅샷 조회.
    GraphStatus { reply: Sender<Result<GraphStatus>> },
    /// 아레나 세션 초기화(주소·세대 유지).
    ResetSession { reply: Sender<Result<()>> },
    /// 스레드 종료.
    Shutdown,
}

const COMMAND_QUEUE_CAPACITY: usize = 32;

struct WorkerCore {
    arena_generation: u32,
    device_meta: StepMeta,
    graph: GraphStateMachine,
    session_epoch: u64,
}

impl WorkerCore {
    fn new() -> Self {
        Self {
            arena_generation: 1,
            device_meta: StepMeta::default(),
            graph: GraphStateMachine::new(),
            session_epoch: 0,
        }
    }

    fn handle(&mut self, cmd: GpuCommand) {
        match cmd {
            GpuCommand::Health { reply } => {
                let status = self.graph.status();
                let _ = reply.send(Ok(format!(
                    "gpu_worker mock: ready (graph_captures={}, replays={}, epoch={})",
                    status.capture_count, status.replay_count, self.session_epoch
                )));
            }
            GpuCommand::DecodeWindow {
                tokens,
                meta,
                reply,
            } => {
                let result = self.decode_window(&tokens, &meta);
                let _ = reply.send(result);
            }
            GpuCommand::CaptureGraph { bucket, reply } => {
                let result = self.graph.capture(bucket, self.arena_generation);
                let _ = reply.send(result);
            }
            GpuCommand::ReplayGraph {
                bucket,
                meta,
                reply,
            } => {
                let result = self.replay_graph(bucket, &meta);
                let _ = reply.send(result);
            }
            GpuCommand::GraphStatus { reply } => {
                let _ = reply.send(Ok(self.graph.status()));
            }
            GpuCommand::ResetSession { reply } => {
                if self.graph.is_poisoned() {
                    let _ = reply.send(Err(EngineError::Gpu(
                        "Poisoned 문맥은 세션 초기화로 복구할 수 없습니다".into(),
                    )));
                } else {
                    self.session_epoch = self.session_epoch.saturating_add(1);
                    self.device_meta = StepMeta::default();
                    let _ = reply.send(Ok(()));
                }
            }
            GpuCommand::Shutdown => {}
        }
    }

    fn decode_window(&mut self, tokens: &[u32], meta: &StepMeta) -> Result<CommittedWindow> {
        if tokens.is_empty() {
            return Err(EngineError::InvalidConfig("빈 토큰 입력".into()));
        }
        meta.validate()?;
        if self.graph.is_poisoned() {
            return Err(EngineError::Gpu(
                "Poisoned 문맥에서는 디코드를 실행할 수 없습니다".into(),
            ));
        }
        self.device_meta = *meta;
        Ok(CommittedWindow {
            tokens: vec![*tokens.last().unwrap()],
            accepted_draft_tokens: 0,
            proposed_draft_tokens: 0,
        })
    }

    fn replay_graph(&mut self, bucket: GraphBucket, meta: &StepMeta) -> Result<StepMeta> {
        self.graph.begin_replay(bucket, self.arena_generation, meta)?;
        // 실제 드라이버에서는 여기서 cuGraphLaunch(non-blocking stream) 후
        // 완료 CUevent를 기다린다. mock은 고정 디바이스 메타 갱신만 모사한다.
        self.device_meta = *meta;
        self.graph.finish_replay(self.arena_generation, bucket)?;
        Ok(self.device_meta)
    }
}

/// `gpu_worker` 핸들.
pub struct GpuWorkerHandle {
    tx: SyncSender<GpuCommand>,
    join: Option<JoinHandle<()>>,
}

impl GpuWorkerHandle {
    /// 전용 OS 스레드를 1개 생성한다(유한 채널 명령 큐).
    pub fn spawn() -> Self {
        let (tx, rx) = mpsc::sync_channel::<GpuCommand>(COMMAND_QUEUE_CAPACITY);
        let join = thread::Builder::new()
            .name("ds-gpu-worker".to_string())
            .spawn(move || {
                let mut core = WorkerCore::new();
                while let Ok(cmd) = rx.recv() {
                    let is_shutdown = matches!(cmd, GpuCommand::Shutdown);
                    core.handle(cmd);
                    if is_shutdown {
                        break;
                    }
                }
            })
            .expect("gpu_worker 스레드 생성 실패");
        Self {
            tx,
            join: Some(join),
        }
    }

    fn request<T>(&self, build: impl FnOnce(Sender<Result<T>>) -> GpuCommand) -> Result<T> {
        let (reply, rx) = mpsc::channel();
        self.tx
            .send(build(reply))
            .map_err(|_| EngineError::Gpu("gpu_worker 종료됨".into()))?;
        rx.recv()
            .map_err(|_| EngineError::Gpu("응답 채널 종료됨".into()))?
    }

    /// 상태 조회.
    pub fn health(&self) -> Result<String> {
        self.request(|reply| GpuCommand::Health { reply })
    }

    /// 디코드 1창(mock). 기본 `M=1` 메타를 사용한다.
    pub fn decode_window(&self, tokens: Vec<u32>) -> Result<CommittedWindow> {
        self.decode_window_with_meta(tokens, StepMeta::single(0))
    }

    /// 지정 메타로 디코드 1창(mock).
    pub fn decode_window_with_meta(
        &self,
        tokens: Vec<u32>,
        meta: StepMeta,
    ) -> Result<CommittedWindow> {
        self.request(|reply| GpuCommand::DecodeWindow {
            tokens,
            meta,
            reply,
        })
    }

    /// 고정 버킷 Graph를 1회 캡처한다.
    pub fn capture_graph(&self, bucket: GraphBucket) -> Result<()> {
        self.request(|reply| GpuCommand::CaptureGraph { bucket, reply })
    }

    /// 캡처된 Graph를 다른 메타로 재생한다.
    pub fn replay_graph(&self, bucket: GraphBucket, meta: StepMeta) -> Result<StepMeta> {
        self.request(|reply| GpuCommand::ReplayGraph { bucket, meta, reply })
    }

    /// 그래프 상태 스냅샷.
    pub fn graph_status(&self) -> Result<GraphStatus> {
        self.request(|reply| GpuCommand::GraphStatus { reply })
    }

    /// 아레나 세션 상태만 초기화한다(주소·세대 유지).
    pub fn reset_session(&self) -> Result<()> {
        self.request(|reply| GpuCommand::ResetSession { reply })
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
    fn step_meta_layout_and_validation() {
        assert_eq!(StepMeta::SIZE, 272);
        assert_eq!(std::mem::align_of::<StepMeta>(), 16);
        assert_eq!(std::mem::offset_of!(StepMeta, pos), 0);
        assert_eq!(std::mem::offset_of!(StepMeta, valid_rows), 128);
        assert_eq!(std::mem::offset_of!(StepMeta, max_pos), 132);
        assert_eq!(std::mem::offset_of!(StepMeta, tree_mask), 136);

        let single = StepMeta::single(7);
        single.validate().unwrap();

        // 빈 메타/0행 거부
        assert!(StepMeta::default().validate().is_err());

        // 위상 순서 위반(자식이 뒤 인덱스 비트 참조)
        let mut bad = StepMeta::single(0);
        bad.valid_rows = 2;
        bad.max_pos = 1;
        bad.pos[1] = 1;
        bad.tree_mask[1] = 0b11;
        bad.validate().unwrap();
        bad.tree_mask[0] = 1;
        bad.tree_mask[1] = 0b111; // 비트2는 유효 범위 밖 + 뒤 인덱스
        assert!(bad.validate().is_err());

        // pos > max_pos 거부
        let mut bad_pos = StepMeta::single(5);
        bad_pos.valid_rows = 2;
        bad_pos.pos[1] = 9;
        bad_pos.tree_mask[1] = 0b11;
        assert!(bad_pos.validate().is_err());

        // 자기 비트/루트 비트 누락 거부
        let mut bad_mask = StepMeta::single(0);
        bad_mask.valid_rows = 2;
        bad_mask.pos[1] = 1;
        bad_mask.tree_mask[1] = 0b10;
        assert!(bad_mask.validate().is_err());
    }

    #[test]
    fn tree_verify_meta_covers_full_spec16_chain_and_rejects_overflow() {
        for k in 0..=16u32 {
            let meta = StepMeta::try_tree_verify(100, k).unwrap();
            meta.validate().unwrap();
            assert_eq!(meta.valid_rows, k + 1);
            assert_eq!(meta.pos[0], 100);
            assert_eq!(meta.max_pos, 100 + k);
            assert_eq!(meta.pos[k as usize], 100 + k);
            for i in 0..=k as usize {
                assert_eq!(meta.tree_mask[i], (1u32 << (i + 1)) - 1);
            }
        }
        assert!(StepMeta::try_tree_verify(0, 17).is_err());
        // tree_verify는 16으로 안전하게 클램프한다.
        let clamped = StepMeta::tree_verify(50, 99);
        assert_eq!(clamped.valid_rows, LEGACY_CHAIN_MAX_ROWS as u32);
        clamped.validate().unwrap();
    }

    #[test]
    fn step_meta_tree_nodes_supports_32_nodes_and_depth_16() {
        // 32노드 이진 트리: parent=(i-1)/2, depth<=5, 조상 비트마스크 위상 정렬.
        let mut depths = vec![0u32; 32];
        let mut masks = vec![0u32; 32];
        masks[0] = 1;
        for i in 1..32usize {
            let parent = (i - 1) / 2;
            depths[i] = depths[parent] + 1;
            masks[i] = masks[parent] | (1u32 << i);
        }
        let meta = StepMeta::tree_nodes(1000, &depths, &masks).expect("32노드 트리 메타");
        meta.validate().unwrap();
        assert_eq!(meta.valid_rows, 32);
        assert_eq!(meta.max_pos, 1000 + *depths.iter().max().unwrap());
        for i in 0..32usize {
            assert_eq!(meta.pos[i], 1000 + depths[i]);
            assert_eq!(meta.tree_mask[i], masks[i]);
        }
        assert!(!meta.is_linear_chain());

        // 깊이 16 체인은 허용하고 깊이 17은 거부한다.
        let depths16: Vec<u32> = (0..17).collect();
        let masks16: Vec<u32> = (0..17)
            .map(|i| if i == 31 { u32::MAX } else { (1u32 << (i + 1)) - 1 })
            .collect();
        let chain16 = StepMeta::tree_nodes(50, &depths16, &masks16).expect("깊이 16 체인");
        assert_eq!(chain16.max_pos, 66);
        assert!(chain16.is_linear_chain());
        let mut depths17 = depths16.clone();
        depths17.push(17);
        let mut masks17 = masks16.clone();
        masks17.push((1u32 << 18) - 1);
        assert!(StepMeta::tree_nodes(50, &depths17, &masks17).is_err());
    }

    #[test]
    fn step_meta_write_le_matches_layout() {
        let meta = StepMeta::single(0x1122_3344);
        let mut buf = vec![0xAAu8; StepMeta::SIZE];
        meta.write_le(&mut buf).unwrap();
        assert_eq!(&buf[0..4], &0x1122_3344u32.to_le_bytes());
        // valid_rows = 1 at offset 128
        assert_eq!(&buf[128..132], &1u32.to_le_bytes());
        // max_pos at offset 132
        assert_eq!(&buf[132..136], &0x1122_3344u32.to_le_bytes());
        // tree_mask[0] = 1 at offset 136
        assert_eq!(&buf[136..140], &1u32.to_le_bytes());
        // tree_mask[1] = 0 at offset 140
        assert_eq!(&buf[140..144], &0u32.to_le_bytes());

        let mut tiny = [0u8; 8];
        assert!(meta.write_le(&mut tiny).is_err());
    }

    #[test]
    fn step_params_roundtrip() {
        let meta = StepMeta::single(42);
        let params = meta.to_step_params();
        assert_eq!(params.valid_rows, 1);
        assert_eq!(params.pos[0], 42);
        assert_eq!(StepMeta::from_step_params(params), meta);
    }

    #[test]
    fn graph_state_machine_capture_replay_and_poison() {
        let mut sm = GraphStateMachine::new();
        assert_eq!(*sm.state(), GraphState::Uncaptured);

        let meta_a = StepMeta::single(3);
        assert!(sm.replay(GraphBucket::M1, 1, &meta_a).is_err());

        sm.capture(GraphBucket::M1, 1).unwrap();
        assert_eq!(
            *sm.state(),
            GraphState::Captured {
                arena_generation: 1,
                bucket: GraphBucket::M1
            }
        );
        // 재캡처 금지
        assert!(sm.capture(GraphBucket::M1, 1).is_err());

        // A -> B -> A 서로 다른 위치 재생이 상태를 바꾸지 않고 통과
        let meta_b = StepMeta::single(99);
        sm.replay(GraphBucket::M1, 1, &meta_a).unwrap();
        sm.replay(GraphBucket::M1, 1, &meta_b).unwrap();
        sm.replay(GraphBucket::M1, 1, &meta_a).unwrap();
        assert_eq!(
            *sm.state(),
            GraphState::Captured {
                arena_generation: 1,
                bucket: GraphBucket::M1
            }
        );
        let st = sm.status();
        assert_eq!(st.capture_count, 1);
        assert_eq!(st.replay_count, 3);

        // 버킷 불일치와 행 수 초과는 오류(오염 아님)
        assert!(sm.replay(GraphBucket::M4, 1, &meta_a).is_err());

        // 잘못된 메타 거부
        let mut bad = meta_a;
        bad.pos[0] = 100; // max_pos=3 위반
        assert!(sm.replay(GraphBucket::M1, 1, &bad).is_err());

        // 세대 불일치 -> Poisoned
        let err = sm.replay(GraphBucket::M1, 2, &meta_a).unwrap_err();
        assert!(matches!(err, EngineError::Gpu(_)));
        assert!(sm.is_poisoned());
        assert!(sm.replay(GraphBucket::M1, 1, &meta_a).is_err());
        assert!(sm.capture(GraphBucket::M1, 2).is_err());

        // reset 후 새 세대 캡처 가능
        sm.reset(2);
        assert_eq!(*sm.state(), GraphState::Uncaptured);
        sm.capture(GraphBucket::M17, 2).unwrap();
        let st = sm.status();
        assert_eq!(st.capture_count, 2);
        assert_eq!(st.replay_count, 3);
    }

    #[test]
    fn graph_state_machine_begin_finish_and_bucket_rows() {
        let mut sm = GraphStateMachine::new();
        sm.capture(GraphBucket::M4, 7).unwrap();
        let meta = StepMeta::single(0);
        sm.begin_replay(GraphBucket::M4, 7, &meta).unwrap();
        assert!(matches!(sm.state(), GraphState::Replaying { .. }));
        // 중복 시작 금지
        assert!(sm.begin_replay(GraphBucket::M4, 7, &meta).is_err());
        sm.finish_replay(7, GraphBucket::M4).unwrap();
        assert!(matches!(sm.state(), GraphState::Captured { .. }));
        assert_eq!(sm.status().replay_count, 1);

        assert_eq!(GraphBucket::M1.rows(), 1);
        assert_eq!(GraphBucket::M4.rows(), 4);
        assert_eq!(GraphBucket::M17.rows(), 17);
        assert_eq!(GraphBucket::M32.rows(), 32);
        assert_eq!(GraphBucket::ALL.len(), 4);
    }

    #[test]
    fn gpu_worker_mock_roundtrip() {
        let worker = GpuWorkerHandle::spawn();
        assert!(worker.health().is_ok());
        let out = worker.decode_window(vec![1, 2, 3]).unwrap();
        assert_eq!(out.tokens, vec![3]);
        assert!(worker.decode_window(Vec::new()).is_err());
        worker.reset_session().unwrap();
        worker.shutdown();
    }

    #[test]
    fn gpu_worker_graph_capture_and_replay_ab_a() {
        let worker = GpuWorkerHandle::spawn();
        worker.capture_graph(GraphBucket::M4).unwrap();
        // 이미 캡처된 버킷 재캡처 거부
        assert!(worker.capture_graph(GraphBucket::M4).is_err());

        let make = |pos: u32| {
            let mut meta = StepMeta::single(pos);
            meta.valid_rows = 2;
            meta.max_pos = pos;
            meta.pos[0] = pos.saturating_sub(1);
            meta.pos[1] = pos;
            meta.tree_mask[0] = 0b01;
            meta.tree_mask[1] = 0b11;
            meta
        };
        let meta_a = make(10);
        let meta_b = make(20);

        let echoed_a = worker.replay_graph(GraphBucket::M4, meta_a).unwrap();
        assert_eq!(echoed_a.pos[1], 10);
        let echoed_b = worker.replay_graph(GraphBucket::M4, meta_b).unwrap();
        assert_eq!(echoed_b.pos[1], 20);
        let echoed_again = worker.replay_graph(GraphBucket::M4, meta_a).unwrap();
        assert_eq!(echoed_again.pos[1], 10);

        let status = worker.graph_status().unwrap();
        assert_eq!(status.capture_count, 1);
        assert_eq!(status.replay_count, 3);

        // 잘못된 메타(행 수 > 버킷 행 수) 거부
        let mut too_many = StepMeta::single(0);
        too_many.valid_rows = 5;
        assert!(worker.replay_graph(GraphBucket::M4, too_many).is_err());

        worker.shutdown();
    }
}
