//! Hy4.1-flash (`hy_v4_flash`) 플러그인 단위 테스트.
//!
//! ① 메타 파싱/불변식 + 42층 스케줄(DSA 12 / SWA 30 / Engram 4층),
//! ② 3090 24GiB 예산 통과·12GiB 거부, ③ `registry!` 정적 enum 단형화 경로.

use ds_core::{CacheRestoreMode, EngineError, PackHeader};

use super::loader::Hy41FarAccessPolicy;
use super::plan::{
    plan_hy41, DEVICE_3090_BYTES, ENGRAM_TABLE_HOST_BYTES, HOT_EXPERT_POOL_BYTES,
    SNAPSHOT_ACTIVATION_BYTES, WEIGHTS_DRAFTER_BYTES, WEIGHTS_MAIN_BYTES,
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

fn cfg_256k() -> RuntimeConfig {
    RuntimeConfig {
        max_context: 262_144,
        kv_resident: 262_144,
    }
}

#[test]
fn parse_hy41_meta_contract() {
    let meta = Hy41Meta::from_static().expect("내장 meta.toml 파싱 성공");
    assert_eq!(meta.arch, "Hy41");
    assert_eq!(meta.model_id, "hy41-flash");
    assert_eq!(meta.model_type, "hy_v4_flash");
    assert_eq!(meta.chat_template, "hy41");
    assert_eq!(meta.num_layers, 42);
    assert_eq!(meta.dsa_layers, 12);
    assert_eq!(meta.swa_layers, 30);
    assert_eq!(meta.hidden_size, 3072);
    assert_eq!(meta.vocab_size, 120_832);
    assert_eq!(meta.max_context, 1_048_576);
    assert_eq!(meta.bos_token_id, 120_000);
    assert_eq!(meta.eos_token_id, 120_025);
    assert_eq!(meta.pad_token_id, 120_002);
    assert_eq!(meta.num_attention_heads, 32);
    assert_eq!(meta.swa_num_attention_heads, 64);
    assert_eq!(meta.num_kv_heads, 32);
    assert_eq!(meta.qk_head_dim, 256);
    assert_eq!(meta.qk_nope_head_dim, 192);
    assert_eq!(meta.qk_rope_head_dim, 64);
    assert_eq!(meta.v_head_dim, 256);
    assert_eq!(meta.kv_lora_rank, 512);
    assert_eq!(meta.q_lora_rank, 1024);
    assert_eq!(meta.sliding_window, 512);
    assert_eq!(meta.num_experts, 512);
    assert_eq!(meta.num_experts_per_tok, 16);
    assert_eq!(meta.routed_expert_hidden_size, 1536);
    assert_eq!(meta.moe_intermediate_size, 1536);
    assert_eq!(meta.intermediate_size, 13824);
    assert_eq!(meta.hc_mult, 4);
    assert_eq!(meta.engram_layers, 4);
    assert_eq!(meta.dfly_layers, 5);
    assert_eq!(meta.far_access_policy, "SparseMapped");
    assert_eq!(meta.kv_cell_bytes(), 512 + 64 + 32);
    assert_eq!(meta.kv_cell_bytes(), 608);

    // config.json layer_types와 일치: 0,1,5,9,...,41 DSA(12), 나머지 SWA(30).
    let dsa: Vec<usize> = (0..meta.num_layers as usize)
        .filter(|&i| meta.layer_kind(i) == LayerKind::Dsa)
        .collect();
    assert_eq!(dsa, vec![0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41]);
    assert_eq!(meta.dsa_layers(), 12);
    assert_eq!(meta.swa_layers(), 30);
    assert_eq!(meta.layer_kind(0), LayerKind::Dsa);
    assert_eq!(meta.layer_kind(2), LayerKind::Swa);
    assert_eq!(meta.layer_kind(4), LayerKind::Swa);
    assert_eq!(meta.layer_kind(5), LayerKind::Dsa);
    assert_eq!(meta.layer_kind(40), LayerKind::Swa);
    assert_eq!(meta.layer_kind(41), LayerKind::Dsa);

    // Engram은 L1, L11, L21, L31(0-기반) 4층.
    let engram: Vec<usize> = (0..meta.num_layers as usize)
        .filter(|&i| meta.has_engram(i))
        .collect();
    assert_eq!(engram, vec![1, 11, 21, 31]);
}

#[test]
fn reject_invalid_hy41_meta_contract() {
    let base = META_TOML.replace("\r\n", "\n");
    let missing_arch = base.replace("arch = \"Hy41\"\n", "");
    assert!(matches!(
        Hy41Meta::parse(&missing_arch),
        Err(EngineError::InvalidConfig(_))
    ));

    let bad_type = base.replace("model_type = \"hy_v4_flash\"", "model_type = \"qwen4\"");
    assert!(matches!(
        Hy41Meta::parse(&bad_type),
        Err(EngineError::InvalidConfig(_))
    ));

    let bad_layers = base.replace("dsa_layers = 12", "dsa_layers = 11");
    assert!(matches!(
        Hy41Meta::parse(&bad_layers),
        Err(EngineError::InvalidConfig(_))
    ));

    let bad_eos = base.replace("eos_token_id = 120025", "eos_token_id = 120024");
    assert!(matches!(
        Hy41Meta::parse(&bad_eos),
        Err(EngineError::InvalidConfig(_))
    ));

    let bad_policy = base.replace(
        "far_access_policy = \"SparseMapped\"",
        "far_access_policy = \"Dense\"",
    );
    assert!(matches!(
        Hy41Meta::parse(&bad_policy),
        Err(EngineError::InvalidConfig(_))
    ));

    let unknown = format!("{base}\nbogus_key = 1\n");
    assert!(matches!(
        Hy41Meta::parse(&unknown),
        Err(EngineError::InvalidConfig(_))
    ));
}

#[test]
fn memory_plan_256k_fits_3090_and_rejects_12gb() {
    let meta = Hy41Meta::from_static().unwrap();
    let plan = plan_hy41(&meta, &cfg_256k()).expect("256K 예산 산출");
    assert_eq!(plan.max_context, 262_144);
    assert_eq!(plan.near_cells, 262_144);
    assert_eq!(plan.far_cells, 0);
    assert_eq!(plan.dsa_layers, 12);
    assert_eq!(plan.swa_layers, 30);
    assert_eq!(plan.kv_cell_bytes, 608);
    assert_eq!(plan.near_kv_bytes, 262_144u64 * 12 * 608);
    assert_eq!(plan.weights_main_bytes, WEIGHTS_MAIN_BYTES);
    assert_eq!(plan.weights_drafter_bytes, WEIGHTS_DRAFTER_BYTES);
    assert_eq!(plan.hot_expert_pool_bytes, HOT_EXPERT_POOL_BYTES);
    assert_eq!(plan.snapshot_activation_bytes, SNAPSHOT_ACTIVATION_BYTES);

    assert!(plan.budget.vram_bytes <= DEVICE_3090_BYTES);
    plan.validate_gates().expect("3090 24GiB 게이트 통과");
    plan.validate_against_vram(DEVICE_3090_BYTES).unwrap();
    assert!(
        plan.validate_against_vram(12 * plan::GIB).is_err(),
        "12GiB 장치 상한은 거부되어야 함"
    );

    // Engram 테이블은 VRAM이 아니라 host/NVMe mmap 예산으로 계산된다.
    assert_eq!(plan.engram_table_host_bytes, ENGRAM_TABLE_HOST_BYTES);
    assert!(plan.budget.pageable_bytes >= ENGRAM_TABLE_HOST_BYTES);
    assert!(plan.weights_main_bytes > plan.weights_drafter_bytes);

    // 1M 전량 상주는 24GiB 초과로 할당 전 거부.
    let cfg_1m = RuntimeConfig {
        max_context: 1_048_576,
        kv_resident: 1_048_576,
    };
    assert!(matches!(
        plan_hy41(&meta, &cfg_1m),
        Err(EngineError::BudgetExceeded(_))
    ));
}

#[test]
fn memory_plan_rejects_invalid_config() {
    let meta = Hy41Meta::from_static().unwrap();
    let too_big = RuntimeConfig {
        max_context: meta.max_context + 1,
        kv_resident: 64,
    };
    assert!(plan_hy41(&meta, &too_big).is_err());

    let zero_resident = RuntimeConfig {
        max_context: 1 << 20,
        kv_resident: 0,
    };
    assert!(plan_hy41(&meta, &zero_resident).is_err());

    let zero_context = RuntimeConfig {
        max_context: 0,
        kv_resident: 1,
    };
    assert!(plan_hy41(&meta, &zero_context).is_err());
}

#[test]
fn registry_static_dispatch_monomorphization() {
    assert_eq!(ModelKind::from_arch_id("Hy41"), Some(ModelKind::Hy41));
    assert_eq!(ModelKind::from_arch_id("Unknown"), None);
    assert_eq!(ModelKind::Hy41.arch_id(), "Hy41");
    assert_eq!(
        ModelKind::PLUGIN_MODULES,
        &["muse_glimmer", "qwen4", "hy41"]
    );
    assert_eq!(Hy41Flash::ARCH_ID, "Hy41");

    let pack = pack_header("Hy41");
    let cfg = cfg_256k();
    let via_enum = ModelKind::Hy41.plan_memory(&pack, &cfg).unwrap();
    let direct = <Hy41Flash as ModelArch>::plan_memory(&pack, &cfg).unwrap();
    assert_eq!(via_enum, direct);

    let loaded = ModelKind::Hy41.load(&pack, &cfg).expect("정적 enum 로드");
    match loaded {
        LoadedModel::Hy41(weights) => {
            assert_eq!(weights.far_access_policy, Hy41FarAccessPolicy::SparseMapped);
        }
        other => panic!("Hy41 변형 기대: {other:?}"),
    }

    let wrong_pack = pack_header("Qwen4");
    assert!(matches!(
        ModelKind::Hy41.plan_memory(&wrong_pack, &cfg),
        Err(EngineError::InvalidPack(_))
    ));
}

#[test]
fn model_type_detection_maps_hy41_first() {
    assert_eq!(
        crate::models::model_kind_from_model_type("hy_v4_flash"),
        Some(ModelKind::Hy41)
    );
    assert_eq!(
        crate::models::model_kind_from_model_type("HY41-flash"),
        Some(ModelKind::Hy41)
    );
    assert_eq!(
        crate::models::model_kind_from_model_type("qwen4_moe"),
        Some(ModelKind::Qwen4)
    );
    assert_eq!(
        crate::models::model_kind_from_model_type("muse_glimmer"),
        Some(ModelKind::Muse)
    );
}

#[test]
fn model_arch_prefill_decode_reset_flow() {
    let pack = pack_header("Hy41");
    let cfg = RuntimeConfig {
        max_context: 128,
        kv_resident: 64,
    };
    let (_weights, plan, mut state) =
        <Hy41Flash as ModelArch>::load(&pack, &cfg).expect("로드 성공");
    assert_eq!(state.committed_kv_len, 0);
    assert_eq!(plan.memory.near_cells, 64);
    assert_eq!(plan.memory.far_cells, 64);

    assert_eq!(
        Hy41Flash::try_restore_cache(&[1, 2, 3], CacheRestoreMode::Exact, &mut state).unwrap(),
        0
    );
    Hy41Flash::forward_prefill_chunk(&plan, &mut state, &[10, 11, 12, 13], 0).unwrap();
    assert_eq!(state.committed_kv_len, 4);

    let mut sampler = Sampler::default();
    let window = Hy41Flash::step_decode_window(&plan, &mut state, &mut sampler).unwrap();
    assert_eq!(window.tokens.len(), 1);
    assert_eq!(state.committed_kv_len, 5);

    assert!(Hy41Flash::forward_prefill_chunk(&plan, &mut state, &[1], 128).is_err());

    Hy41Flash::reset_session(&mut state).unwrap();
    assert_eq!(state.committed_kv_len, 0);
}
