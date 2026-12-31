//! 오프라인 `sm_86.cubin` 레지스트리.
//!
//! `kernels/sm86/*.cu`를 `nvcc -O3 -arch=sm_86 -cubin`으로 미리 컴파일한
//! cubin 바이트를 [`KernelId`] → 커널 심볼명으로 고정 매핑한다.
//! 런타임에는 `cuModuleLoadData`에 바이트를 그대로 넘기기 전에
//! [`validate_cubin`]으로 ELF64/EM_CUDA 헤더를 검증한다.
//!
//! 빌드 산출물 경로는 `crates/ds-cuda/build.rs`가
//! `DS_SM86_CUBIN_MANIFEST`(`stem=path;stem=path`) 환경 변수로 전달한다.
//! 로컬에 `nvcc`가 없는 mock 모드에서는 매니페스트가 비어 있으며,
//! [`CubinRegistry::load_build_manifest`]는 빈 레지스트리를 반환한다.

use std::fmt;

/// ELF 파일 매직(0x7f 'E' 'L' 'F').
pub const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
/// ELF64 헤더 최소 길이.
pub const ELF_HEADER_MIN_LEN: usize = 64;
/// ELF `e_machine` 값: NVIDIA CUDA (`EM_CUDA`).
pub const EM_CUDA: u16 = 190;
/// ELF64 `EI_CLASS` 값.
pub const ELFCLASS64: u8 = 2;
/// ELF `EI_DATA` 값: little-endian.
pub const ELFDATA2LSB: u8 = 1;
/// `DS_SM86_CUBIN_MANIFEST` 빌드 매니페스트(로컬 mock 빌드에서는 빈 문자열).
pub const BUILD_MANIFEST: &str = env!("DS_SM86_CUBIN_MANIFEST");

// `build.rs`가 생성한 내장 cubin 테이블(`EMBEDDED_CUBINS`, mock 빌드는 빈 배열).
include!(concat!(env!("OUT_DIR"), "/embedded_cubins.rs"));

/// 컴퓨트 능력 (major, minor)에 대응하는 cubin 아키텍처 태그.
/// sm_89(8.9) 디바이스에서만 sm_89 전용 cubin을 쓰고, 그 외에는 sm_86으로 폴백한다.
pub fn arch_for_compute_capability(major: i32, minor: i32) -> &'static str {
    if (major, minor) == (8, 9) {
        "sm_89"
    } else {
        "sm_86"
    }
}

/// 기동 시 감지된 디바이스의 아키텍처 태그(미설정 시 `sm_86`).
static ACTIVE_ARCH: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();

/// 감지된 디바이스 아키텍처를 고정한다(기동 초기 1회). 이후 `embedded_cubin`이 우선 조회한다.
pub fn set_active_arch(arch: &'static str) {
    let _ = ACTIVE_ARCH.set(arch);
}

/// 현재 활성 아키텍처 태그(미설정 시 `sm_86`).
pub fn active_arch() -> &'static str {
    ACTIVE_ARCH.get().copied().unwrap_or("sm_86")
}

/// 아키텍처 태그 + stem으로 내장 cubin 바이트를 조회한다(키 형식 `"<arch>:<stem>"`).
pub fn embedded_cubin_for(arch: &str, stem: &str) -> Option<&'static [u8]> {
    let key = format!("{arch}:{stem}");
    EMBEDDED_CUBINS
        .iter()
        .find(|(k, _)| *k == key)
        .map(|(_, bytes)| *bytes)
}

/// 빌드 시 바이너리에 내장된 cubin 바이트(stem 기준). 외부 경로 없이 로드 가능하다.
/// 활성 아키텍처(sm_89 등)를 먼저 조회하고, 없으면 sm_86으로 폴백한다.
pub fn embedded_cubin(stem: &str) -> Option<&'static [u8]> {
    embedded_cubin_for(active_arch(), stem).or_else(|| embedded_cubin_for("sm_86", stem))
}

/// 레지스트리에 등록되는 sm_86 커널 식별자.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum KernelId {
    RmsNormBf16 = 0,
    RmsNormToI8 = 1,
    NeoXRoPeF16 = 2,
    SwiGluBf16 = 3,
    KvStageFar2d = 4,
    KvAppendInt8 = 5,
    LegoSwaTailRerope = 6,
    TokenEmbdLookupBf16 = 7,
    LmHeadGemvBf16 = 8,
    ArgmaxF32 = 9,
    FlashAttn2PrefillBf16 = 10,
    LmHeadSampleTopkpF32 = 11,
    LmHeadTopkpFinalize = 12,
    Hy41IhcPre = 13,
    Hy41IhcPost = 14,
    Hy41IhcHeadCollapse = 15,
    Hy41RmsnormF32 = 16,
    Hy41GptjRopeF32 = 17,
    Hy41MlaKvAppendI8 = 18,
    Hy41GatedMlaDecode = 19,
    Hy41SwigluClamped = 20,
    Hy41RouterTopk16 = 21,
    Hy41IdxPoolKey = 22,
    Hy41IdxScoreSelect = 23,
    Hy41MoeProject = 24,
    Hy41MoeMid = 25,
    Hy41MoeReduce = 26,
    Hy41MoeFinish = 27,
    Hy41EngramApply = 28,
    Hy41PfMoeGatherA8 = 29,
    Hy41PfMoeGemmGrouped = 30,
    Hy41PfMoeMidGrouped = 31,
    Hy41PfMoeFinishBatch = 32,
}

/// 레지스트리에 등록된 커널 수.
pub const KERNEL_COUNT: usize = 33;
const _: () = assert!(KERNEL_COUNT == KernelId::ALL.len());

/// 커널 1건의 정적 메타데이터(소스 파일·산출물 stem·심볼명).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelSpec {
    pub id: KernelId,
    /// `kernels/sm86/` 아래 소스 파일명.
    pub source_file: &'static str,
    /// cubin 산출물 stem(`<stem>.cubin`).
    pub artifact_stem: &'static str,
    /// cubin 내 `extern "C"` 디바이스 심볼명.
    pub symbol: &'static str,
}

/// `KernelId` → 소스/산출물/심볼 고정 매핑 테이블.
pub const KERNEL_SPECS: [KernelSpec; KERNEL_COUNT] = [
    KernelSpec {
        id: KernelId::RmsNormBf16,
        source_file: "rmsnorm_rope.cu",
        artifact_stem: "rmsnorm_rope",
        symbol: "rmsnorm_bf16_kernel",
    },
    KernelSpec {
        id: KernelId::RmsNormToI8,
        source_file: "rmsnorm_rope.cu",
        artifact_stem: "rmsnorm_rope",
        symbol: "rmsnorm_to_i8_kernel",
    },
    KernelSpec {
        id: KernelId::NeoXRoPeF16,
        source_file: "rmsnorm_rope.cu",
        artifact_stem: "rmsnorm_rope",
        symbol: "neox_rope_f16_kernel",
    },
    KernelSpec {
        id: KernelId::SwiGluBf16,
        source_file: "fitq_sm86.cu",
        artifact_stem: "fitq_sm86",
        symbol: "swiglu_bf16_kernel",
    },
    KernelSpec {
        id: KernelId::KvStageFar2d,
        source_file: "kv_stage.cu",
        artifact_stem: "kv_stage",
        symbol: "kv_stage_far2d_kernel",
    },
    KernelSpec {
        id: KernelId::KvAppendInt8,
        source_file: "kv_stage.cu",
        artifact_stem: "kv_stage",
        symbol: "kv_append_int8_kernel",
    },
    KernelSpec {
        id: KernelId::LegoSwaTailRerope,
        source_file: "kv_stage.cu",
        artifact_stem: "kv_stage",
        symbol: "lego_swa_tail_rerope_kernel",
    },
    KernelSpec {
        id: KernelId::TokenEmbdLookupBf16,
        source_file: "embed_lmhead.cu",
        artifact_stem: "embed_lmhead",
        symbol: "token_embd_lookup_bf16_kernel",
    },
    KernelSpec {
        id: KernelId::LmHeadGemvBf16,
        source_file: "embed_lmhead.cu",
        artifact_stem: "embed_lmhead",
        symbol: "lm_head_gemv_bf16_kernel",
    },
    KernelSpec {
        id: KernelId::ArgmaxF32,
        source_file: "embed_lmhead.cu",
        artifact_stem: "embed_lmhead",
        symbol: "argmax_f32_kernel",
    },
    KernelSpec {
        id: KernelId::FlashAttn2PrefillBf16,
        source_file: "flash_attn2_sm86.cu",
        artifact_stem: "flash_attn2_sm86",
        symbol: "flash_attn2_prefill_bf16_kernel",
    },
    KernelSpec {
        id: KernelId::LmHeadSampleTopkpF32,
        source_file: "embed_lmhead.cu",
        artifact_stem: "embed_lmhead",
        symbol: "lm_head_sample_topkp_f32_kernel",
    },
    KernelSpec {
        id: KernelId::LmHeadTopkpFinalize,
        source_file: "embed_lmhead.cu",
        artifact_stem: "embed_lmhead",
        symbol: "lm_head_topkp_finalize_kernel",
    },
    KernelSpec {
        id: KernelId::Hy41IhcPre,
        source_file: "hy41_mla_sm86.cu",
        artifact_stem: "hy41_mla_sm86",
        symbol: "hy41_ihc_pre_kernel",
    },
    KernelSpec {
        id: KernelId::Hy41IhcPost,
        source_file: "hy41_mla_sm86.cu",
        artifact_stem: "hy41_mla_sm86",
        symbol: "hy41_ihc_post_kernel",
    },
    KernelSpec {
        id: KernelId::Hy41IhcHeadCollapse,
        source_file: "hy41_mla_sm86.cu",
        artifact_stem: "hy41_mla_sm86",
        symbol: "hy41_ihc_head_collapse_kernel",
    },
    KernelSpec {
        id: KernelId::Hy41RmsnormF32,
        source_file: "hy41_mla_sm86.cu",
        artifact_stem: "hy41_mla_sm86",
        symbol: "hy41_rmsnorm_f32_kernel",
    },
    KernelSpec {
        id: KernelId::Hy41GptjRopeF32,
        source_file: "hy41_mla_sm86.cu",
        artifact_stem: "hy41_mla_sm86",
        symbol: "hy41_gptj_rope_f32_kernel",
    },
    KernelSpec {
        id: KernelId::Hy41MlaKvAppendI8,
        source_file: "hy41_mla_sm86.cu",
        artifact_stem: "hy41_mla_sm86",
        symbol: "hy41_mla_kv_append_i8_kernel",
    },
    KernelSpec {
        id: KernelId::Hy41GatedMlaDecode,
        source_file: "hy41_mla_sm86.cu",
        artifact_stem: "hy41_mla_sm86",
        symbol: "hy41_gated_mla_decode_kernel",
    },
    KernelSpec {
        id: KernelId::Hy41SwigluClamped,
        source_file: "hy41_mla_sm86.cu",
        artifact_stem: "hy41_mla_sm86",
        symbol: "hy41_swiglu_clamped_kernel",
    },
    KernelSpec {
        id: KernelId::Hy41RouterTopk16,
        source_file: "hy41_mla_sm86.cu",
        artifact_stem: "hy41_mla_sm86",
        symbol: "hy41_router_topk16_kernel",
    },
    KernelSpec {
        id: KernelId::Hy41IdxPoolKey,
        source_file: "hy41_indexer_sm86.cu",
        artifact_stem: "hy41_indexer_sm86",
        symbol: "hy41_idx_pool_key_kernel",
    },
    KernelSpec {
        id: KernelId::Hy41IdxScoreSelect,
        source_file: "hy41_indexer_sm86.cu",
        artifact_stem: "hy41_indexer_sm86",
        symbol: "hy41_idx_score_select_kernel",
    },
    KernelSpec {
        id: KernelId::Hy41MoeProject,
        source_file: "hy41_moe_sm86.cu",
        artifact_stem: "hy41_moe_sm86",
        symbol: "hy41_moe_project_kernel",
    },
    KernelSpec {
        id: KernelId::Hy41MoeMid,
        source_file: "hy41_moe_sm86.cu",
        artifact_stem: "hy41_moe_sm86",
        symbol: "hy41_moe_mid_kernel",
    },
    KernelSpec {
        id: KernelId::Hy41MoeReduce,
        source_file: "hy41_moe_sm86.cu",
        artifact_stem: "hy41_moe_sm86",
        symbol: "hy41_moe_reduce_kernel",
    },
    KernelSpec {
        id: KernelId::Hy41MoeFinish,
        source_file: "hy41_moe_sm86.cu",
        artifact_stem: "hy41_moe_sm86",
        symbol: "hy41_moe_finish_kernel",
    },
    KernelSpec {
        id: KernelId::Hy41EngramApply,
        source_file: "hy41_mla_sm86.cu",
        artifact_stem: "hy41_mla_sm86",
        symbol: "hy41_engram_apply_kernel",
    },
    KernelSpec {
        id: KernelId::Hy41PfMoeGatherA8,
        source_file: "hy41_moe_sm86.cu",
        artifact_stem: "hy41_moe_sm86",
        symbol: "hy41_pf_moe_gather_a8",
    },
    KernelSpec {
        id: KernelId::Hy41PfMoeGemmGrouped,
        source_file: "hy41_moe_sm86.cu",
        artifact_stem: "hy41_moe_sm86",
        symbol: "hy41_pf_moe_gemm_grouped",
    },
    KernelSpec {
        id: KernelId::Hy41PfMoeMidGrouped,
        source_file: "hy41_moe_sm86.cu",
        artifact_stem: "hy41_moe_sm86",
        symbol: "hy41_pf_moe_mid_grouped",
    },
    KernelSpec {
        id: KernelId::Hy41PfMoeFinishBatch,
        source_file: "hy41_moe_sm86.cu",
        artifact_stem: "hy41_moe_sm86",
        symbol: "hy41_pf_moe_finish_batch",
    },
];

impl KernelId {
    /// 전체 커널 목록(디스크립터 순서 고정).
    pub const ALL: [KernelId; KERNEL_COUNT] = [
        KernelId::RmsNormBf16,
        KernelId::RmsNormToI8,
        KernelId::NeoXRoPeF16,
        KernelId::SwiGluBf16,
        KernelId::KvStageFar2d,
        KernelId::KvAppendInt8,
        KernelId::LegoSwaTailRerope,
        KernelId::TokenEmbdLookupBf16,
        KernelId::LmHeadGemvBf16,
        KernelId::ArgmaxF32,
        KernelId::FlashAttn2PrefillBf16,
        KernelId::LmHeadSampleTopkpF32,
        KernelId::LmHeadTopkpFinalize,
        KernelId::Hy41IhcPre,
        KernelId::Hy41IhcPost,
        KernelId::Hy41IhcHeadCollapse,
        KernelId::Hy41RmsnormF32,
        KernelId::Hy41GptjRopeF32,
        KernelId::Hy41MlaKvAppendI8,
        KernelId::Hy41GatedMlaDecode,
        KernelId::Hy41SwigluClamped,
        KernelId::Hy41RouterTopk16,
        KernelId::Hy41IdxPoolKey,
        KernelId::Hy41IdxScoreSelect,
        KernelId::Hy41MoeProject,
        KernelId::Hy41MoeMid,
        KernelId::Hy41MoeReduce,
        KernelId::Hy41MoeFinish,
        KernelId::Hy41EngramApply,
        KernelId::Hy41PfMoeGatherA8,
        KernelId::Hy41PfMoeGemmGrouped,
        KernelId::Hy41PfMoeMidGrouped,
        KernelId::Hy41PfMoeFinishBatch,
    ];

    /// 레지스트리 배열 인덱스(0..KERNEL_COUNT).
    pub const fn index(self) -> usize {
        self as usize
    }

    /// 정적 메타데이터 조회.
    pub const fn spec(self) -> &'static KernelSpec {
        &KERNEL_SPECS[self.index()]
    }

    /// cubin 내 디바이스 심볼명.
    pub const fn symbol(self) -> &'static str {
        self.spec().symbol
    }

    /// cubin 산출물 stem.
    pub const fn artifact_stem(self) -> &'static str {
        self.spec().artifact_stem
    }

    /// 커널 소스 파일명.
    pub const fn source_file(self) -> &'static str {
        self.spec().source_file
    }
}

/// cubin ELF 검증 오류.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CubinError {
    /// 바이트가 비어 있음.
    Empty,
    /// ELF64 헤더보다 짧음.
    TooShort { len: usize },
    /// ELF 매직(`\x7fELF`) 불일치.
    BadMagic { found: [u8; 4] },
    /// ELF64가 아닌 클래스.
    UnsupportedClass { found: u8 },
    /// 리틀 엔디언이 아닌 데이터 인코딩.
    UnsupportedEndianness { found: u8 },
    /// `e_machine`이 `EM_CUDA`(190)가 아님.
    MachineMismatch { found: u16 },
    /// 레지스트리에 해당 커널의 cubin 바이트가 없음.
    MissingArtifact { id: KernelId, stem: &'static str },
}

impl fmt::Display for CubinError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "cubin 바이트가 비어 있음"),
            Self::TooShort { len } => {
                write!(f, "cubin ELF 헤더보다 짧음: {len} < {ELF_HEADER_MIN_LEN}")
            }
            Self::BadMagic { found } => write!(f, "ELF 매직 불일치: {found:02x?}"),
            Self::UnsupportedClass { found } => write!(f, "ELF64가 아님: EI_CLASS={found}"),
            Self::UnsupportedEndianness { found } => {
                write!(f, "리틀 엔디언이 아님: EI_DATA={found}")
            }
            Self::MachineMismatch { found } => {
                write!(f, "EM_CUDA({EM_CUDA})가 아님: e_machine={found}")
            }
            Self::MissingArtifact { id, stem } => {
                write!(f, "cubin 없음: {id:?} ({stem}.cubin)")
            }
        }
    }
}

impl std::error::Error for CubinError {}

/// 바이트가 오프라인 `sm_86` cubin(ELF64/LE/EM_CUDA) 형식인지 검증한다.
pub fn validate_cubin(bytes: &[u8]) -> Result<(), CubinError> {
    if bytes.is_empty() {
        return Err(CubinError::Empty);
    }
    if bytes.len() < ELF_HEADER_MIN_LEN {
        return Err(CubinError::TooShort { len: bytes.len() });
    }
    if bytes[0..4] != ELF_MAGIC {
        return Err(CubinError::BadMagic {
            found: [bytes[0], bytes[1], bytes[2], bytes[3]],
        });
    }
    if bytes[4] != ELFCLASS64 {
        return Err(CubinError::UnsupportedClass { found: bytes[4] });
    }
    if bytes[5] != ELFDATA2LSB {
        return Err(CubinError::UnsupportedEndianness { found: bytes[5] });
    }
    let machine = u16::from_le_bytes([bytes[18], bytes[19]]);
    if machine != EM_CUDA {
        return Err(CubinError::MachineMismatch { found: machine });
    }
    Ok(())
}

/// `stem=path;stem=path` 빌드 매니페스트에서 `(stem, path)` 목록을 파싱한다.
pub fn parse_build_manifest(manifest: &str) -> Vec<(&str, &str)> {
    manifest
        .split(';')
        .filter_map(|entry| {
            let entry = entry.trim();
            if entry.is_empty() {
                return None;
            }
            let (stem, path) = entry.split_once('=')?;
            let stem = stem.trim();
            let path = path.trim();
            if stem.is_empty() || path.is_empty() {
                return None;
            }
            Some((stem, path))
        })
        .collect()
}

/// 커널별 cubin 바이트를 보관하는 오프라인 레지스트리.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CubinRegistry {
    images: [Option<Vec<u8>>; KERNEL_COUNT],
}

impl Default for CubinRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl CubinRegistry {
    /// 빈 레지스트리를 만든다.
    pub fn new() -> Self {
        Self {
            images: std::array::from_fn(|_| None),
        }
    }

    /// 커널 바이트를 등록한다(검증은 [`Self::validate_all`]에서 수행).
    pub fn insert(&mut self, id: KernelId, bytes: impl Into<Vec<u8>>) {
        self.images[id.index()] = Some(bytes.into());
    }

    /// 커널 바이트 조회.
    pub fn bytes(&self, id: KernelId) -> Option<&[u8]> {
        self.images[id.index()].as_deref()
    }

    /// 등록된 이미지 수.
    pub fn len(&self) -> usize {
        self.images.iter().filter(|slot| slot.is_some()).count()
    }

    /// 등록된 이미지가 없으면 `true`.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// 단일 커널의 존재 여부와 ELF 형식을 검증한다.
    pub fn validate(&self, id: KernelId) -> Result<(), CubinError> {
        let bytes = self.images[id.index()].as_deref().ok_or(CubinError::MissingArtifact {
            id,
            stem: id.artifact_stem(),
        })?;
        validate_cubin(bytes).map_err(|err| match err {
            CubinError::Empty => CubinError::MissingArtifact {
                id,
                stem: id.artifact_stem(),
            },
            other => other,
        })
    }

    /// 모든 커널을 검증하고 실패 목록을 반환한다.
    pub fn validate_all(&self) -> Result<(), Vec<(KernelId, CubinError)>> {
        let failures: Vec<(KernelId, CubinError)> = KernelId::ALL
            .iter()
            .filter_map(|&id| self.validate(id).err().map(|err| (id, err)))
            .collect();
        if failures.is_empty() {
            Ok(())
        } else {
            Err(failures)
        }
    }

    /// 빌드 매니페스트(`stem=path;...`)에서 cubin 파일을 읽어 레지스트리를 구성한다.
    ///
    /// 같은 `artifact_stem`을 공유하는 커널들은 동일한 바이트를 복제해 등록한다.
    /// mock 빌드처럼 매니페스트가 비어 있으면 빈 레지스트리를 반환한다.
    pub fn load_from_manifest(
        manifest: &str,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let mut registry = Self::new();
        let entries = parse_build_manifest(manifest);
        for &id in &KernelId::ALL {
            let Some((_, path)) = entries
                .iter()
                .find(|&&(stem, _)| stem == id.artifact_stem())
            else {
                continue;
            };
            let bytes = std::fs::read(path)?;
            registry.insert(id, bytes);
        }
        Ok(registry)
    }

    /// 현재 빌드의 cubin으로 레지스트리를 로드한다(내장 바이트 우선, 없으면 매니페스트 파일).
    pub fn load_build_manifest(
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let mut registry = Self::new();
        let entries = parse_build_manifest(BUILD_MANIFEST);
        for &id in &KernelId::ALL {
            let stem = id.artifact_stem();
            if let Some(bytes) = embedded_cubin(stem) {
                registry.insert(id, bytes);
            } else if let Some((_, path)) = entries.iter().find(|&&(s, _)| s == stem) {
                registry.insert(id, std::fs::read(path)?);
            }
        }
        Ok(registry)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 최소 유효 ELF64/EM_CUDA 헤더를 가진 합성 cubin.
    fn synthetic_cubin() -> Vec<u8> {
        let mut bytes = vec![0u8; ELF_HEADER_MIN_LEN];
        bytes[0..4].copy_from_slice(&ELF_MAGIC);
        bytes[4] = ELFCLASS64;
        bytes[5] = ELFDATA2LSB;
        bytes[18..20].copy_from_slice(&EM_CUDA.to_le_bytes());
        bytes
    }

    #[test]
    fn kernel_table_is_self_consistent() {
        assert_eq!(KernelId::ALL.len(), KERNEL_COUNT);
        for (index, spec) in KERNEL_SPECS.iter().enumerate() {
            assert_eq!(spec.id.index(), index);
            assert_eq!(KernelId::ALL[index], spec.id);
            assert_eq!(spec.id.symbol(), spec.symbol);
            assert_eq!(spec.id.artifact_stem(), spec.artifact_stem);
            assert_eq!(spec.id.source_file(), spec.source_file);
            assert!(!spec.symbol.is_empty());
            assert!(spec.source_file.ends_with(".cu"));
        }
        // 심볼명은 유일해야 한다.
        for (i, a) in KERNEL_SPECS.iter().enumerate() {
            for b in &KERNEL_SPECS[i + 1..] {
                assert_ne!(a.symbol, b.symbol, "중복 심볼명: {}", a.symbol);
            }
        }
    }

    #[test]
    fn validates_synthetic_sm86_cubin() {
        assert_eq!(validate_cubin(&synthetic_cubin()), Ok(()));
    }

    #[test]
    fn rejects_invalid_cubin_headers() {
        assert_eq!(validate_cubin(&[]), Err(CubinError::Empty));
        assert_eq!(
            validate_cubin(&[0u8; 8]),
            Err(CubinError::TooShort { len: 8 })
        );

        let mut bad_magic = synthetic_cubin();
        bad_magic[0] = 0x00;
        assert_eq!(
            validate_cubin(&bad_magic),
            Err(CubinError::BadMagic {
                found: [0x00, b'E', b'L', b'F']
            })
        );

        let mut bad_class = synthetic_cubin();
        bad_class[4] = 1;
        assert_eq!(
            validate_cubin(&bad_class),
            Err(CubinError::UnsupportedClass { found: 1 })
        );

        let mut bad_endian = synthetic_cubin();
        bad_endian[5] = 2;
        assert_eq!(
            validate_cubin(&bad_endian),
            Err(CubinError::UnsupportedEndianness { found: 2 })
        );

        let mut bad_machine = synthetic_cubin();
        bad_machine[18..20].copy_from_slice(&0x00b7u16.to_le_bytes());
        assert_eq!(
            validate_cubin(&bad_machine),
            Err(CubinError::MachineMismatch { found: 0x00b7 })
        );
    }

    #[test]
    fn parses_build_manifest() {
        let entries = parse_build_manifest(
            "fitq_sm86=/out/fitq_sm86.cubin; rmsnorm_rope=/out/rmsnorm_rope.cubin ;",
        );
        assert_eq!(
            entries,
            vec![
                ("fitq_sm86", "/out/fitq_sm86.cubin"),
                ("rmsnorm_rope", "/out/rmsnorm_rope.cubin"),
            ]
        );
        assert!(parse_build_manifest("").is_empty());
        assert!(parse_build_manifest("badentry;=path;stem=").is_empty());
    }

    #[test]
    fn registry_tracks_and_validates_kernels() {
        let mut registry = CubinRegistry::new();
        assert!(registry.is_empty());
        assert_eq!(
            registry.validate(KernelId::RmsNormBf16),
            Err(CubinError::MissingArtifact {
                id: KernelId::RmsNormBf16,
                stem: "rmsnorm_rope",
            })
        );

        registry.insert(KernelId::RmsNormBf16, synthetic_cubin());
        assert_eq!(registry.len(), 1);
        assert!(!registry.is_empty());
        assert!(registry.bytes(KernelId::RmsNormBf16).is_some());
        assert_eq!(registry.validate(KernelId::RmsNormBf16), Ok(()));

        let failures = registry.validate_all().unwrap_err();
        assert_eq!(failures.len(), KERNEL_COUNT - 1);
        assert!(failures
            .iter()
            .all(|(id, err)| *id != KernelId::RmsNormBf16
                && matches!(err, CubinError::MissingArtifact { .. })));

        registry.insert(KernelId::RmsNormBf16, vec![0u8; 4]);
        assert_eq!(
            registry.validate(KernelId::RmsNormBf16),
            Err(CubinError::TooShort { len: 4 })
        );
    }

    #[test]
    fn build_manifest_parses_and_mock_loads_empty() {
        let entries = parse_build_manifest(BUILD_MANIFEST);
        assert!(entries
            .iter()
            .all(|(stem, path)| !stem.is_empty() && !path.is_empty()));
        let registry = CubinRegistry::load_build_manifest().expect("빌드 매니페스트 로드");
        if entries.is_empty() {
            assert!(registry.is_empty(), "mock 빌드는 빈 레지스트리여야 함");
        } else {
            registry.validate_all().expect("컴파일된 cubin 전체 검증");
        }
    }
}
