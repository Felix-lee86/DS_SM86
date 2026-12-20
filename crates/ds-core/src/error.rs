use std::fmt;

/// 엔진 전역 에러 타입.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineError {
    /// 잘못된 입력·설정.
    InvalidConfig(String),
    /// 손상되었거나 지원하지 않는 모델 팩.
    InvalidPack(String),
    /// 할당 전 메모리 예산 초과.
    BudgetExceeded(String),
    /// 아직 구현되지 않은 기능.
    NotImplemented(&'static str),
    /// GPU/드라이버 오류.
    Gpu(String),
    /// 요청 취소.
    Cancelled,
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(m) => write!(f, "invalid config: {m}"),
            Self::InvalidPack(m) => write!(f, "invalid pack: {m}"),
            Self::BudgetExceeded(m) => write!(f, "budget exceeded: {m}"),
            Self::NotImplemented(m) => write!(f, "not implemented: {m}"),
            Self::Gpu(m) => write!(f, "gpu error: {m}"),
            Self::Cancelled => write!(f, "cancelled"),
        }
    }
}

impl std::error::Error for EngineError {}

pub type Result<T> = std::result::Result<T, EngineError>;
