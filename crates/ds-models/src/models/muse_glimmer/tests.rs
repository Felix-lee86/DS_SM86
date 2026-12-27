//! Muse Glimmer 1.5 플러그인 단위 테스트.
//!
//! ① 메타 파싱/불변식, ② 3090 24GiB·Pinned·3060 0B 메모리 예산,
//! ③ `registry!` 정적 enum 디스패치 단형화 경로를 검증한다.

use ds_core::{CacheRestoreMode, EngineError, PackHeader};

use super::loader::FarAccessPolicy;
use super::plan::{
    plan_muse, validate_secondary_gpu_budget, DEVICE_3090_BYTES, DEVICE_3090_GATE_BYTES,
    PINNED_HOST_GATE_BYTES, SECONDARY_GPU_BUDGET_BYTES,
};
use super::*;
use crate::contract::{ModelArch, RuntimeConfig, Sampler};
use crate::models::{LoadedModel, ModelKind};

fn pack_header(arch: &str) -> PackHeader {
    PackHeader {
        magic: *b"BASALTMF",
        format_version: 1,
        arch: arch.to_string(),
        sha256: [0xAB; 32],
    }
}

fn cfg_1m() -> RuntimeConfig {
    RuntimeConfig {
        max_context: 1 << 20,
        kv_resident: 32_768,
    }
}

#[test]
fn parse_muse_meta_contract() {
    let meta = MuseMeta::from_static().expect("내장 meta.toml 파싱 성공");
    assert_eq!(meta.arch, "Muse");
    assert_eq!(meta.hidden_size, 6656);
    assert_eq!(meta.intermediate_size, 19968);
    assert_eq!(meta.num_layers, 52);
    assert_eq!(meta.num_swa_layers, 39);
    assert_eq!(meta.num_global_layers, 13);
    assert_eq!(meta.swa_window, 2048);
    assert_eq!(meta.weight_dtype, "nvfp4");
    assert_eq!(meta.spec_draft_tokens, 16);
    assert_eq!(meta.spec_verify_rows, 17);
    assert_eq!(meta.drafter_layers, 5);
    assert_eq!(meta.global_rope, "nope");
    assert_eq!(meta.swa_rope, "rope");
    assert_eq!(meta.kv_cell_bytes(), 2 * (2 * 128) + 32);
    assert_eq!(meta.kv_cell_bytes(), 544);

    let global = (0..meta.num_layers as usize)
        .filter(|&i| meta.layer_kind(i) == LayerKind::GlobalNoPe)
        .count();
    let swa = (0..meta.num_layers as usize)
        .filter(|&i| meta.layer_kind(i) == LayerKind::Swa)
        .count();
    assert_eq!(global, 13);
    assert_eq!(swa, 39);
    // 3:1 패턴: 3,7,...,51 레이어가 Global NoPE
    assert_eq!(meta.layer_kind(3), LayerKind::GlobalNoPe);
    assert_eq!(meta.layer_kind(51), LayerKind::GlobalNoPe);
    assert_eq!(meta.layer_kind(0), LayerKind::Swa);
}

#[test]
fn reject_invalid_meta_contract() {
    let base = META_TOML.replace("\r\n", "\n");
    let missing_arch = base.replace("arch = \"Muse\"\n", "");
    assert!(matches!(
        MuseMeta::parse(&missing_arch),
        Err(EngineError::InvalidConfig(_))
    ));

    let bad_layers = base.replace("num_layers = 52", "num_layers = 53");
    assert!(matches!(
        MuseMeta::parse(&bad_layers),
        Err(EngineError::InvalidConfig(_))
    ));

    let bad_spec = base.replace("spec_draft_tokens = 16", "spec_draft_tokens = 15");
    assert!(matches!(
        MuseMeta::parse(&bad_spec),
        Err(EngineError::InvalidConfig(_))
    ));

    let unknown = format!("{base}\nbogus_key = 1\n");
    assert!(matches!(
        MuseMeta::parse(&unknown),
        Err(EngineError::InvalidConfig(_))
    ));
}
#[test]
fn memory_plan_1m_32768_fits_3090_and_pinned_gate() {
    let meta = MuseMeta::from_static().unwrap();
    let cfg = cfg_1m();
    let plan = plan_muse(&meta, &cfg).expect("1M 예산 산출");
    assert_eq!(plan.near_cells, 32_768);
    assert_eq!(plan.far_cells, 1_048_576 - 32_768);
    assert_eq!(plan.kv_cell_bytes, 544);

    // 24GiB 이내 + Phase 1 Go 게이트(22,500 MiB) 이내
    assert!(
        plan.budget.vram_bytes <= DEVICE_3090_BYTES,
        "VRAM {} > 24GiB",
        plan.budget.vram_bytes
    );
    assert!(
        plan.budget.vram_bytes <= DEVICE_3090_GATE_BYTES,
        "VRAM {} > 22,500 MiB",
        plan.budget.vram_bytes
    );
    assert!(plan.budget.pinned_bytes <= PINNED_HOST_GATE_BYTES);
    plan.validate_gates().expect("게이트 통과");
    plan.validate_against_vram(DEVICE_3090_BYTES).unwrap();
    assert!(plan
        .validate_against_vram(12 * plan::GIB)
        .is_err(), "3060 12GiB 상한은 거부되어야 함");

    // 1M Far KV = 6.69 GiB (문서 계약)
    assert_eq!(plan.pinned_far_kv_bytes, 7_183_794_176);
    let far_gib_tenths = plan.pinned_far_kv_bytes * 100 / plan::GIB;
    assert_eq!(far_gib_tenths, 669);

    // WindowKvScratch = 52층 × 프리필 최대 배치(4096행) × 544B
    assert_eq!(plan.window_scratch_bytes, 52 * u64::from(ds_cuda::MUSE_PREFILL_BATCH_ROWS) * 544);

    // RTX 3060 예산 0 B 완전 격리
    assert_eq!(plan.secondary_gpu_bytes, SECONDARY_GPU_BUDGET_BYTES);
    assert_eq!(plan.secondary_gpu_bytes, 0);
    validate_secondary_gpu_budget(0).expect("3060 0B 허용");
    assert!(matches!(
        validate_secondary_gpu_budget(1),
        Err(EngineError::BudgetExceeded(_))
    ));
}

#[test]
fn memory_plan_512k_full_resident_fits_3090_gate() {
    let meta = MuseMeta::from_static().unwrap();
    let cfg = RuntimeConfig {
        max_context: 524_288,
        kv_resident: 524_288,
    };
    let plan = plan_muse(&meta, &cfg).expect("512K 전량 VRAM 상주 예산 산출");
    assert_eq!(plan.near_cells, 524_288);
    assert_eq!(plan.far_cells, 0);
    assert_eq!(plan.far_stage_bytes, 0);
    assert_eq!(plan.pinned_far_kv_bytes, 0);
    assert_eq!(plan.near_kv_bytes, 524_288u64 * 13 * 544);
    assert!(
        plan.budget.vram_bytes <= DEVICE_3090_GATE_BYTES,
        "512K VRAM {} B > {} MiB",
        plan.budget.vram_bytes,
        DEVICE_3090_GATE_BYTES / plan::MIB
    );
    plan.validate_gates().expect("512K 게이트 통과");
}

#[test]
fn memory_plan_1m_512k_resident_zerocopy_fits_3090_and_pinned_gate() {
    let meta = MuseMeta::from_static().unwrap();
    let cfg = RuntimeConfig {
        max_context: 1_048_576,
        kv_resident: 524_288,
    };
    let plan = plan_muse(&meta, &cfg).expect("1M(512K VRAM + 512K Zero-Copy Pinned) 예산 산출");
    assert_eq!(plan.near_cells, 524_288);
    assert_eq!(plan.far_cells, 524_288);
    assert_eq!(plan.far_stage_bytes, 0);
    assert!(plan.budget.vram_bytes <= DEVICE_3090_GATE_BYTES);
    assert!(plan.budget.pinned_bytes <= plan::PINNED_HOST_GATE_BYTES);
    plan.validate_gates().expect("1M Zero-Copy 게이트 통과");
}

#[test]
fn memory_plan_rejects_invalid_config() {
    let meta = MuseMeta::from_static().unwrap();
    let too_big = RuntimeConfig {
        max_context: meta.max_context + 1,
        kv_resident: 32_768,
    };
    assert!(plan_muse(&meta, &too_big).is_err());

    let zero_resident = RuntimeConfig {
        max_context: 1 << 20,
        kv_resident: 0,
    };
    assert!(plan_muse(&meta, &zero_resident).is_err());

    let zero_context = RuntimeConfig {
        max_context: 0,
        kv_resident: 1,
    };
    assert!(plan_muse(&meta, &zero_context).is_err());
}

#[test]
fn registry_static_dispatch_monomorphization() {
    assert_eq!(ModelKind::from_arch_id("Muse"), Some(ModelKind::Muse));
    assert_eq!(ModelKind::from_arch_id("Unknown"), None);
    assert_eq!(ModelKind::Muse.arch_id(), "Muse");
    assert_eq!(ModelKind::PLUGIN_MODULES, &["muse_glimmer", "qwen4", "hy41"]);
    assert_eq!(MuseGlimmer::ARCH_ID, "Muse");

    let pack = pack_header("Muse");
    let cfg = cfg_1m();
    let via_enum = ModelKind::Muse.plan_memory(&pack, &cfg).unwrap();
    let direct = <MuseGlimmer as ModelArch>::plan_memory(&pack, &cfg).unwrap();
    assert_eq!(via_enum, direct);

    let loaded = ModelKind::Muse.load(&pack, &cfg).expect("정적 enum 로드");
    match loaded {
        LoadedModel::Muse(weights) => {
            assert_eq!(weights.far_access_policy, FarAccessPolicy::MuseStageH2D);
        }
        LoadedModel::Qwen4(_) => panic!("Muse 로드가 Qwen4를 반환"),
        LoadedModel::Hy41(_) => panic!("Muse 로드가 Hy41을 반환"),
    }

    let wrong_pack = pack_header("Mistral5");
    assert!(matches!(
        ModelKind::Muse.plan_memory(&wrong_pack, &cfg),
        Err(EngineError::InvalidPack(_))
    ));
}

#[test]
fn model_arch_prefill_decode_reset_flow() {
    let pack = pack_header("Muse");
    let cfg = RuntimeConfig {
        max_context: 128,
        kv_resident: 64,
    };
    let (_weights, plan, mut state) =
        <MuseGlimmer as ModelArch>::load(&pack, &cfg).expect("로드 성공");
    assert_eq!(state.committed_kv_len, 0);
    assert_eq!(plan.memory.near_cells, 64);
    assert_eq!(plan.memory.far_cells, 64);

    assert_eq!(
        MuseGlimmer::try_restore_cache(&[1, 2, 3], CacheRestoreMode::Exact, &mut state).unwrap(),
        0
    );
    MuseGlimmer::forward_prefill_chunk(&plan, &mut state, &[10, 11, 12, 13], 0).unwrap();
    assert_eq!(state.committed_kv_len, 4);

    let mut sampler = Sampler::default();
    let window = MuseGlimmer::step_decode_window(&plan, &mut state, &mut sampler).unwrap();
    assert_eq!(window.tokens.len(), 1);
    assert_eq!(state.committed_kv_len, 5);

    // 컨텍스트 초과 프리필 거부
    assert!(MuseGlimmer::forward_prefill_chunk(&plan, &mut state, &[1], 128).is_err());

    MuseGlimmer::reset_session(&mut state).unwrap();
    assert_eq!(state.committed_kv_len, 0);
}

#[test]
fn workspace_bytes_for_rows_keeps_24g_and_shrinks_low_vram() {
    use super::plan::{workspace_bytes_for_rows, GRAPH_WORKSPACE_BYTES, MIB};
    let meta = MuseMeta::from_static().unwrap();
    // 24GB 모드(4096행)는 기존 상수 그대로.
    assert_eq!(workspace_bytes_for_rows(&meta, 4096), GRAPH_WORKSPACE_BYTES);
    // 저-VRAM(1024행)은 큰 폭으로 작아지되 0이 아니다.
    let low = workspace_bytes_for_rows(&meta, 1024);
    assert!(low > 100 * MIB && low < 600 * MIB, "low={} MiB", low / MIB);
}
