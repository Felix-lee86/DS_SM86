//! Qwen4 Far 접근 정책 + KO-Gate rank-1 바이너리 로더(`DSKG0001`).
//!
//! ## KO-Gate rank-1 레이아웃(little-endian)
//! `magic[8]="DSKG0001"` + `u32 rank` + `u32 vocab` + `u32 hidden`
//! + `f32 alpha_default` + `f32 V[rank*hidden]` + `f32 U[rank*vocab]`.
//!
//! 로짓 보정식: `logits[i] += alpha * sum_r U[r,i] * dot(V[r], h_final)`.
//! 손상·비유한 입력은 모두 [`EngineError::InvalidPack`]으로 거부한다.

use std::path::Path;

use ds_core::{EngineError, Result};

use super::Qwen4Meta;

/// KO-Gate 바이너리 매직.
pub const KO_GATE_MAGIC: &[u8; 8] = b"DSKG0001";
/// 고정 헤더 길이(매직 8 + u32*3 + f32).
pub const KO_GATE_HEADER_LEN: usize = 8 + 4 + 4 + 4 + 4;
/// 허용 alpha 상한.
pub const KO_GATE_ALPHA_MAX: f32 = 2.0;

/// Qwen4 Far 접근 정책.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4FarAccessPolicy {
    /// QSA 2,048블록 예산 + Near/Far KV 분리 매핑.
    SparseMapped,
}

impl Qwen4FarAccessPolicy {
    pub fn to_core(self) -> ds_core::FarAccessPolicy {
        match self {
            Self::SparseMapped => ds_core::FarAccessPolicy::SparseMapped,
        }
    }
}

pub const QWEN4_FAR_ACCESS_POLICY: Qwen4FarAccessPolicy = Qwen4FarAccessPolicy::SparseMapped;

pub fn far_access_policy(meta: &Qwen4Meta) -> Result<Qwen4FarAccessPolicy> {
    match meta.far_access_policy.as_str() {
        "SparseMapped" | "sparse_mapped" => Ok(Qwen4FarAccessPolicy::SparseMapped),
        other => Err(EngineError::InvalidConfig(format!(
            "지원하지 않는 Qwen4 FarAccessPolicy: {other}"
        ))),
    }
}

/// KO-Gate lm_head 저랭크 가산기(rank >= 1).
#[derive(Debug, Clone, PartialEq)]
pub struct KoGateRank1 {
    rank: u32,
    vocab: u32,
    hidden: u32,
    alpha_default: f32,
    /// `V[rank * hidden]`.
    v: Vec<f32>,
    /// `U[rank * vocab]`.
    u: Vec<f32>,
}

impl KoGateRank1 {
    /// 파일 경로에서 로드한다(전체 검증 포함).
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|e| {
            EngineError::InvalidPack(format!(
                "KO-Gate 파일 읽기 실패({}): {e}",
                path.display()
            ))
        })?;
        Self::from_bytes(&bytes)
    }

    /// 바이트 슬라이스에서 파싱·검증한다.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < KO_GATE_HEADER_LEN {
            return Err(EngineError::InvalidPack(format!(
                "KO-Gate 헤더 부족: {} < {}",
                bytes.len(),
                KO_GATE_HEADER_LEN
            )));
        }
        if &bytes[0..8] != KO_GATE_MAGIC {
            return Err(EngineError::InvalidPack(
                "KO-Gate magic 불일치(DSKG0001)".into(),
            ));
        }
        let rank = read_u32_le(bytes, 8);
        let vocab = read_u32_le(bytes, 12);
        let hidden = read_u32_le(bytes, 16);
        let alpha_default = f32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        if rank == 0 || vocab == 0 || hidden == 0 {
            return Err(EngineError::InvalidPack(format!(
                "KO-Gate 차원 오류: rank={rank}, vocab={vocab}, hidden={hidden}"
            )));
        }
        if !alpha_default.is_finite() || !(0.0..=KO_GATE_ALPHA_MAX).contains(&alpha_default) {
            return Err(EngineError::InvalidPack(format!(
                "KO-Gate alpha_default 범위 오류: {alpha_default}"
            )));
        }
        let v_len = (rank as usize)
            .checked_mul(hidden as usize)
            .ok_or_else(|| EngineError::InvalidPack("KO-Gate V 크기 오버플로".into()))?;
        let u_len = (rank as usize)
            .checked_mul(vocab as usize)
            .ok_or_else(|| EngineError::InvalidPack("KO-Gate U 크기 오버플로".into()))?;
        let expected = KO_GATE_HEADER_LEN
            .checked_add(
                v_len
                    .checked_mul(4)
                    .ok_or_else(|| EngineError::InvalidPack("KO-Gate V 바이트 오버플로".into()))?,
            )
            .and_then(|n| {
                u_len
                    .checked_mul(4)
                    .and_then(|u| n.checked_add(u))
            })
            .ok_or_else(|| EngineError::InvalidPack("KO-Gate 파일 크기 오버플로".into()))?;
        if bytes.len() != expected {
            return Err(EngineError::InvalidPack(format!(
                "KO-Gate 파일 길이 불일치: {} != 기대 {expected}",
                bytes.len()
            )));
        }
        let mut cursor = KO_GATE_HEADER_LEN;
        let v = read_f32_vec(bytes, &mut cursor, v_len)?;
        let u = read_f32_vec(bytes, &mut cursor, u_len)?;
        Ok(Self {
            rank,
            vocab,
            hidden,
            alpha_default,
            v,
            u,
        })
    }

    pub fn rank(&self) -> u32 {
        self.rank
    }

    pub fn vocab(&self) -> u32 {
        self.vocab
    }

    pub fn hidden(&self) -> u32 {
        self.hidden
    }

    pub fn alpha_default(&self) -> f32 {
        self.alpha_default
    }

    pub fn v(&self) -> &[f32] {
        &self.v
    }

    pub fn u(&self) -> &[f32] {
        &self.u
    }

    /// `logits[i] += alpha * sum_r U[r,i] * dot(V[r], h_final)`.
    ///
    /// `alpha_override=None`이면 파일의 `alpha_default`를 사용한다.
    pub fn apply_logits(
        &self,
        logits: &mut [f32],
        h_final: &[f32],
        alpha_override: Option<f32>,
    ) -> Result<()> {
        if logits.len() < self.vocab as usize {
            return Err(EngineError::InvalidConfig(format!(
                "KO-Gate 로짓 길이 {} < vocab {}",
                logits.len(),
                self.vocab
            )));
        }
        if h_final.len() != self.hidden as usize {
            return Err(EngineError::InvalidConfig(format!(
                "KO-Gate hidden 길이 {} != {}",
                h_final.len(),
                self.hidden
            )));
        }
        let alpha = alpha_override.unwrap_or(self.alpha_default);
        if !alpha.is_finite() || !(0.0..=KO_GATE_ALPHA_MAX).contains(&alpha) {
            return Err(EngineError::InvalidConfig(format!(
                "KO-Gate alpha 범위 오류: {alpha}"
            )));
        }
        if alpha == 0.0 {
            return Ok(());
        }
        let rank = self.rank as usize;
        let hidden = self.hidden as usize;
        let vocab = self.vocab as usize;
        for r in 0..rank {
            let v_row = &self.v[r * hidden..(r + 1) * hidden];
            let dot: f32 = v_row
                .iter()
                .zip(h_final.iter())
                .map(|(&a, &b)| a * b)
                .sum();
            let coeff = alpha * dot;
            if coeff == 0.0 {
                continue;
            }
            let u_row = &self.u[r * vocab..(r + 1) * vocab];
            for (out, &u_val) in logits[..vocab].iter_mut().zip(u_row.iter()) {
                *out += coeff * u_val;
            }
        }
        Ok(())
    }
}

fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn read_f32_vec(bytes: &[u8], cursor: &mut usize, len: usize) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let off = *cursor + i * 4;
        let val = f32::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ]);
        if !val.is_finite() {
            return Err(EngineError::InvalidPack(format!(
                "KO-Gate 비유한 값(인덱스 {i}): {val}"
            )));
        }
        out.push(val);
    }
    *cursor += len * 4;
    Ok(out)
}

/// `DS_KO_GATE_ALPHA` 해석.
///
/// 미설정/빈 값은 `None`(→ 파일 `alpha_default`), 값이 있으면 `0.0..=2.0` 범위·유한 검증.
pub fn ko_gate_alpha_from(raw: Option<&str>) -> Result<Option<f32>> {
    let Some(text) = raw else {
        return Ok(None);
    };
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let value = trimmed.parse::<f32>().map_err(|_| {
        EngineError::InvalidConfig(format!("DS_KO_GATE_ALPHA 파싱 실패: {trimmed}"))
    })?;
    if !value.is_finite() || !(0.0..=KO_GATE_ALPHA_MAX).contains(&value) {
        return Err(EngineError::InvalidConfig(format!(
            "DS_KO_GATE_ALPHA 범위 오류(0.0..={KO_GATE_ALPHA_MAX}): {value}"
        )));
    }
    Ok(Some(value))
}
