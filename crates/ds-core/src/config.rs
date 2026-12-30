//! 런타임 엔진 설정: TOML 파일 + 환경변수 오버레이 + 내장 기본값.
//!
//! 하드웨어 제약(설계서 ADR): 추론은 RTX 3090 24 GiB 단독, 보조 GPU
//! RTX 3060은 기본 0 B 격리(`allow_gpu1`은 항상 `false` 강제).

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, Result};

/// 3090 24 GiB의 여유(드라이버/OS 점유)를 뺀 기본 VRAM 상한(MiB).
pub const DEFAULT_VRAM_LIMIT_MIB: u32 = 22_500;
/// 3090 24 GiB 물리 상한(MiB) — 이보다 큰 한도는 거부한다.
pub const MAX_VRAM_LIMIT_MIB: u32 = 23_500;

/// 엔진 런타임 설정.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineConfig {
    /// 모델 팩 경로. TOML/환경변수(`DS_MODEL_PATH`)에서만 지정한다.
    #[serde(default)]
    pub model_path: Option<String>,
    /// API 바인딩 주소.
    #[serde(default = "default_bind_addr")]
    pub bind_addr: String,
    /// 최대 컨텍스트 길이(토큰).
    #[serde(default = "default_max_context")]
    pub max_context: usize,
    /// 서버 프롬프트 상한. 미지정 시 적재한 모델의 컨텍스트를 사용한다.
    #[serde(default)]
    pub max_prompt_tokens: Option<usize>,
    /// VRAM 상주 KV 길이(토큰).
    #[serde(default = "default_kv_resident")]
    pub kv_resident: usize,
    /// LEGO-KV exact 모드.
    #[serde(default = "default_true")]
    pub lego_kv_exact: bool,
    /// LEGO-KV approx 모드.
    #[serde(default)]
    pub lego_kv_approx: bool,
    /// 스펙추레이티브 검증 윈도우 크기.
    #[serde(default = "default_spec_window")]
    pub spec_window: usize,
    /// 3090 고정 UUID. 지정 시 해당 GPU만 사용한다.
    #[serde(default)]
    pub gpu_uuid: Option<String>,
    /// VRAM 사용 상한(MiB).
    #[serde(default = "default_vram_limit_mib")]
    pub vram_limit_mib: u32,
    /// 보조 GPU(3060) 사용 허용. 항상 `false`여야 한다.
    #[serde(default)]
    pub allow_gpu1: bool,
}

fn default_bind_addr() -> String {
    "0.0.0.0:8096".to_string()
}
fn default_max_context() -> usize {
    1_048_576
}
fn default_kv_resident() -> usize {
    32_768
}
fn default_true() -> bool {
    true
}
fn default_spec_window() -> usize {
    16
}
fn default_vram_limit_mib() -> u32 {
    DEFAULT_VRAM_LIMIT_MIB
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            model_path: None,
            bind_addr: default_bind_addr(),
            max_context: default_max_context(),
            max_prompt_tokens: None,
            kv_resident: default_kv_resident(),
            lego_kv_exact: true,
            lego_kv_approx: false,
            spec_window: default_spec_window(),
            gpu_uuid: None,
            vram_limit_mib: DEFAULT_VRAM_LIMIT_MIB,
            allow_gpu1: false,
        }
    }
}

impl EngineConfig {
    /// TOML 문자열을 파싱하고, 환경변수로 오버레이한 설정을 반환한다.
    ///
    /// 검증(`validate()`)은 호출자가 명시적으로 수행한다.
    pub fn from_toml_str(s: &str) -> Result<Self> {
        let mut cfg: Self = toml::from_str(s)
            .map_err(|e| EngineError::InvalidConfig(format!("TOML 파싱 실패: {e}")))?;
        cfg.apply_env()?;
        Ok(cfg)
    }

    /// 하드웨어 제약 위반을 검사한다.
    pub fn validate(&self) -> Result<()> {
        if self.allow_gpu1 {
            return Err(EngineError::InvalidConfig(
                "allow_gpu1=true 거부: 보조 GPU(3060)는 0 B 격리".to_string(),
            ));
        }
        if self.max_prompt_tokens == Some(0) {
            return Err(EngineError::InvalidConfig("max_prompt_tokens는 양수여야 합니다".into()));
        }
        if self.kv_resident > self.max_context {
            return Err(EngineError::InvalidConfig(format!(
                "kv_resident({}) > max_context({})",
                self.kv_resident, self.max_context
            )));
        }
        if self.vram_limit_mib > MAX_VRAM_LIMIT_MIB {
            return Err(EngineError::InvalidConfig(format!(
                "vram_limit_mib({}) > 3090 물리 상한({MAX_VRAM_LIMIT_MIB} MiB)",
                self.vram_limit_mib
            )));
        }
        Ok(())
    }

    /// `DS_*` 환경변수 중 설정된 것만 TOML 값 위에 덮는다.
    fn apply_env(&mut self) -> Result<()> {
        if let Some(v) = env("DS_MODEL_PATH") {
            self.model_path = Some(v);
        }
        if let Some(v) = env("DS_BIND_ADDR") {
            self.bind_addr = v;
        }
        if let Some(v) = env("DS_MAX_CONTEXT") {
            self.max_context = parse_env("DS_MAX_CONTEXT", &v)?;
        }
        if let Some(v) = env("DS_KV_RESIDENT") {
            self.kv_resident = parse_env("DS_KV_RESIDENT", &v)?;
        }
        if let Some(v) = env("DS_LEGO_KV_EXACT") {
            self.lego_kv_exact = parse_env("DS_LEGO_KV_EXACT", &v)?;
        }
        if let Some(v) = env("DS_LEGO_KV_APPROX") {
            self.lego_kv_approx = parse_env("DS_LEGO_KV_APPROX", &v)?;
        }
        if let Some(v) = env("DS_SPEC_WINDOW") {
            self.spec_window = parse_env("DS_SPEC_WINDOW", &v)?;
        }
        if let Some(v) = env("DS_GPU_UUID") {
            self.gpu_uuid = Some(v);
        }
        if let Some(v) = env("DS_VRAM_LIMIT_MIB") {
            self.vram_limit_mib = parse_env("DS_VRAM_LIMIT_MIB", &v)?;
        }
        if let Some(v) = env("DS_ALLOW_GPU1") {
            self.allow_gpu1 = parse_env("DS_ALLOW_GPU1", &v)?;
        }
        Ok(())
    }
}

fn env(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|v| !v.is_empty())
}

fn parse_env<T: std::str::FromStr>(key: &str, v: &str) -> Result<T> {
    v.parse().map_err(|_| EngineError::InvalidConfig(format!("환경변수 {key}={v:?} 파싱 실패")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults() {
        let cfg = EngineConfig::from_toml_str("").unwrap();
        assert_eq!(cfg.bind_addr, "0.0.0.0:8096");
        assert_eq!(cfg.max_context, 1_048_576);
        assert_eq!(cfg.kv_resident, 32_768);
        assert!(cfg.lego_kv_exact);
        assert!(!cfg.lego_kv_approx);
        assert_eq!(cfg.spec_window, 16);
        assert_eq!(cfg.gpu_uuid, None);
        assert_eq!(cfg.vram_limit_mib, 22_500);
        assert!(!cfg.allow_gpu1);
        assert_eq!(cfg, EngineConfig::default());
        cfg.validate().unwrap();
    }

    #[test]
    fn toml_overrides() {
        let cfg = EngineConfig::from_toml_str(
            r#"
            model_path = "models/muse.ds86"
            bind_addr = "127.0.0.1:9000"
            max_context = 65536
            kv_resident = 8192
            lego_kv_exact = false
            lego_kv_approx = true
            spec_window = 8
            gpu_uuid = "GPU-1234"
            vram_limit_mib = 20000
            "#,
        )
        .unwrap();
        assert_eq!(cfg.model_path.as_deref(), Some("models/muse.ds86"));
        assert_eq!(cfg.bind_addr, "127.0.0.1:9000");
        assert_eq!(cfg.max_context, 65_536);
        assert_eq!(cfg.kv_resident, 8_192);
        assert!(!cfg.lego_kv_exact);
        assert!(cfg.lego_kv_approx);
        assert_eq!(cfg.spec_window, 8);
        assert_eq!(cfg.gpu_uuid.as_deref(), Some("GPU-1234"));
        assert_eq!(cfg.vram_limit_mib, 20_000);
        cfg.validate().unwrap();
    }

    #[test]
    fn invalid_toml_rejected() {
        assert!(EngineConfig::from_toml_str("max_context = \"x\"").is_err());
        assert!(EngineConfig::from_toml_str("[[[").is_err());
    }

    #[test]
    fn validate_rejects_allow_gpu1() {
        let mut cfg = EngineConfig::default();
        cfg.allow_gpu1 = true;
        assert!(matches!(
            cfg.validate(),
            Err(EngineError::InvalidConfig(_))
        ));
    }

    #[test]
    fn validate_rejects_kv_resident_over_max_context() {
        let mut cfg = EngineConfig::default();
        cfg.kv_resident = cfg.max_context + 1;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn validate_rejects_vram_over_physical_limit() {
        let mut cfg = EngineConfig::default();
        cfg.vram_limit_mib = MAX_VRAM_LIMIT_MIB + 1;
        assert!(cfg.validate().is_err());
        cfg.vram_limit_mib = MAX_VRAM_LIMIT_MIB;
        cfg.validate().unwrap();
    }
}
