//! Mistral-5-Nano 95B-A7B 플러그인 단위 테스트.
//!
//! ① 메타 파싱/불변식, ② 3090 24GiB·Pinned·Pageable·3060 0B 메모리 예산,
//! ③ `registry!` 정적 enum 디스패치 단형화 경로를 검증한다.

use ds_core::{CacheRestoreMode, EngineError, PackHeader};

use super::loader::{
    cpu_offload_policy, far_access_policy, indexer_key_vram_bytes, FarAccessPolicy,
    NANO_FAR_ACCESS_POLICY,
};
use super::plan::{
    dense_layer_count, plan_nano, validate_secondary_gpu_budget, DEVICE_3090_BYTES,
    DEVICE_3090_GATE_BYTES, GIB, MIB, PINNED_HOST_GATE_BYTES, SECONDARY_GPU_BUDGET_BYTES,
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
fn parse_nano_meta_contract() {
    let meta = NanoMeta::from_static().expect("내장 meta.toml 파싱 성공");
    assert_eq!(meta.arch, "Mistral5Nano");
    assert_eq!(meta.model_id, "Mistral-5-Nano-95B-A7B-MXFP4");
    assert_eq!(meta.hidden_size, 4096);
    assert_eq!(meta.expert_intermediate_size, 528);
    assert_eq!(meta.num_layers, 40);
    assert_eq!(meta.num_gdp_layers, 32);
    assert_eq!(meta.num_sdsa_layers, 8);
    assert_eq!(meta.num_moe_layers, 28);
    assert_eq!(meta.num_dense_mlp_layers, 12);
    assert_eq!(meta.num_experts, 512);
    assert_eq!(meta.num_shared_experts, 1);
    assert_eq!(meta.weight_dtype, "mxfp4");
    assert_eq!(meta.dense_weight_dtype, "mxfp8");
    assert_eq!(meta.far_access_policy, "NanoZeroCopy");
    assert_eq!(meta.offload_policy, "cpu_pageable_avx2_fma");
    assert_eq!(meta.spec_draft_tokens, 3);
    assert_eq!(meta.spec_verify_rows, 4);
    assert_eq!(meta.kv_resident_default, 32_768);
    assert_eq!(meta.max_context, 1 << 20);

    let gdp = (0..meta.num_layers as usize)
        .filter(|&i| meta.layer_kind(i) == LayerKind::Gdp)
        .count();
    let sdsa = (0..meta.num_layers as usize)
        .filter(|&i| meta.layer_kind(i) == LayerKind::Sdsa)
        .count();
    assert_eq!(gdp, 32);
    assert_eq!(sdsa, 8);
    assert_eq!(meta.layer_kind(4), LayerKind::Sdsa);
    assert_eq!(meta.layer_kind(39), LayerKind::Sdsa);
    assert_eq!(meta.layer_kind(0), LayerKind::Gdp);

    let moe = (0..meta.num_layers as usize)
        .filter(|&i| meta.ffn_kind(i) == FfnKind::Moe)
        .count();
    assert_eq!(moe, 28);
    assert_eq!(dense_layer_count(&meta), 12);

    assert_eq!(meta.kv_cell_bytes(), 2 * 256 + 32);
    assert_eq!(meta.kv_cell_bytes(), 544);
    // 인덱서 키 VRAM 상주: 1M에서 정확히 1,296 MiB.
    let idx = indexer_key_vram_bytes(&meta, 1 << 20).unwrap();
    assert_eq!(idx, 1_358_954_496);
    assert_eq!(idx, 1296 * MIB);
}

#[test]
fn reject_invalid_nano_meta_contract() {
    let base = META_TOML.replace("\r\n", "\n");
    let missing_arch = base.replace("arch = \"Mistral5Nano\"\n", "");
    assert!(matches!(
        NanoMeta::parse(&missing_arch),
        Err(EngineError::InvalidConfig(_))
    ));

    let bad_layers = base.replace("num_layers = 40", "num_layers = 41");
    assert!(matches!(
        NanoMeta::parse(&bad_layers),
        Err(EngineError::InvalidConfig(_))
    ));

    let bad_spec = base.replace("spec_verify_rows = 4", "spec_verify_rows = 5");
    assert!(matches!(
        NanoMeta::parse(&bad_spec),
        Err(EngineError::InvalidConfig(_))
    ));

    let bad_experts = base.replace("num_experts = 512", "num_experts = 256");
    assert!(matches!(
        NanoMeta::parse(&bad_experts),
        Err(EngineError::InvalidConfig(_))
    ));

    let bad_indexer = base.replace("indexer_key_cell_bytes = 162", "indexer_key_cell_bytes = 160");
    assert!(matches!(
        NanoMeta::parse(&bad_indexer),
        Err(EngineError::InvalidConfig(_))
    ));

    let unknown = format!("{base}\nbogus_key = 1\n");
    assert!(matches!(
        NanoMeta::parse(&unknown),
        Err(EngineError::InvalidConfig(_))
    ));
}

#[test]
fn loader_tensor_table_and_policies() {
    let meta = NanoMeta::from_static().unwrap();
    let table = build_tensor_table(&meta).expect("텐서 테이블 생성");
    // 2 + 8 SDSA*10 + 4 GDP dense*9 + 28 GDP MoE*13 + MTP 8 = 490
    assert_eq!(table.len(), 2 + 8 * 10 + 4 * 9 + 28 * 13 + 8);
    let mut names = std::collections::HashSet::new();
    for t in &table {
        assert!(names.insert(t.name.clone()), "중복 텐서 이름: {}", t.name);
        assert!(t.expected_bytes > 0);
    }
    let sdsa_tensors = table
        .iter()
        .filter(|t| t.far_access == Some(FarAccessPolicy::NanoZeroCopy))
        .count();
    assert_eq!(sdsa_tensors, 8 * 10, "SDSA 8층에만 NanoZeroCopy 정책");
    assert_eq!(far_access_policy(&meta).unwrap(), FarAccessPolicy::NanoZeroCopy);
    assert_eq!(NANO_FAR_ACCESS_POLICY, FarAccessPolicy::NanoZeroCopy);
    assert_eq!(
        NANO_FAR_ACCESS_POLICY.to_core(),
        ds_core::FarAccessPolicy::SparseMapped
    );

    let offload = cpu_offload_policy(&meta).unwrap();
    assert!(offload.pageable_experts);
    assert_eq!(offload.max_threads, 8);
    assert!(offload.requires_avx2_fma);
    assert!(offload.fused_relu2_q8_1);
}

#[test]
fn memory_plan_1m_32768_fits_3090_pinned_pageable() {
    let meta = NanoMeta::from_static().unwrap();
    let cfg = cfg_1m();
    let plan = plan_nano(&meta, &cfg).expect("1M 예산 산출");
    assert_eq!(plan.near_cells, 32_768);
    assert_eq!(plan.far_cells, 1_048_576 - 32_768);
    assert_eq!(plan.kv_cell_bytes, 544);
    assert_eq!(plan.indexer_keys_bytes, 1296 * MIB);

    // 24GiB 이내 + Phase 2 Go 게이트(22,500 MiB) 이내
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
    assert!(
        plan.validate_against_vram(12 * GIB).is_err(),
        "3060 12GiB 상한은 거부되어야 함"
    );

    // 3090 전문가 핫 슬롯 ~163/층
    assert!(
        (160..=166).contains(&plan.resident_experts_per_layer),
        "전문가 슬롯 {} != ~163",
        plan.resident_experts_per_layer
    );
    assert_eq!(plan.resident_experts_per_layer, 163);
    assert_eq!(plan.resident_experts_total, 163 * 28);
    assert!(plan.total_routed_experts > 0);
    assert_eq!(plan.total_routed_experts, 28 * 512);

    // Pageable 전문가 마스터 ~46.2 GiB
    let pageable_experts_tenths = plan.pageable_experts_bytes * 10 / GIB;
    assert_eq!(pageable_experts_tenths, 462, "Pageable 전문가 ~46.2 GiB");
    assert!(plan.budget.pageable_bytes >= plan.pageable_experts_bytes);
    assert_eq!(plan.lego_cache_bytes, 8 * 283_115_520);

    // Pinned: SDSA 8층 Far KV + 링
    assert_eq!(plan.pinned_far_kv_bytes, (1_048_576 - 32_768) * 8 * 544);
    assert!(plan.pinned_far_kv_bytes * 100 / GIB == 411);
    assert_eq!(
        plan.budget.pinned_bytes,
        plan.pinned_far_kv_bytes + plan.pinned_ring_bytes + plan.pinned_moe_ring_bytes
    );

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
fn memory_plan_rejects_invalid_config() {
    let meta = NanoMeta::from_static().unwrap();
    let too_big = RuntimeConfig {
        max_context: meta.max_context + 1,
        kv_resident: 32_768,
    };
    assert!(plan_nano(&meta, &too_big).is_err());

    let zero_resident = RuntimeConfig {
        max_context: 1 << 20,
        kv_resident: 0,
    };
    assert!(plan_nano(&meta, &zero_resident).is_err());

    let zero_context = RuntimeConfig {
        max_context: 0,
        kv_resident: 1,
    };
    assert!(plan_nano(&meta, &zero_context).is_err());
}

#[test]
fn registry_static_dispatch_monomorphization() {
    assert_eq!(
        ModelKind::from_arch_id("Mistral5Nano"),
        Some(ModelKind::Mistral5Nano)
    );
    assert_eq!(ModelKind::from_arch_id("Unknown"), None);
    assert_eq!(ModelKind::Mistral5Nano.arch_id(), "Mistral5Nano");
    assert_eq!(ModelKind::PLUGIN_MODULES, &["muse_glimmer", "mistral5_nano"]);
    assert_eq!(Mistral5Nano::ARCH_ID, "Mistral5Nano");

    let pack = pack_header("Mistral5Nano");
    let cfg = cfg_1m();
    let via_enum = ModelKind::Mistral5Nano.plan_memory(&pack, &cfg).unwrap();
    let direct = <Mistral5Nano as ModelArch>::plan_memory(&pack, &cfg).unwrap();
    assert_eq!(via_enum, direct);

    let loaded = ModelKind::Mistral5Nano
        .load(&pack, &cfg)
        .expect("정적 enum 로드");
    match loaded {
        LoadedModel::Mistral5Nano(weights) => {
            assert_eq!(weights.far_access_policy, FarAccessPolicy::NanoZeroCopy);
            assert_eq!(weights.offload_policy.max_threads, 8);
            assert!(!weights.tensors.is_empty());
        }
        other => panic!("예상치 못한 모델 로드: {other:?}"),
    }

    let wrong_pack = pack_header("Muse");
    assert!(matches!(
        ModelKind::Mistral5Nano.plan_memory(&wrong_pack, &cfg),
        Err(EngineError::InvalidPack(_))
    ));
}

#[test]
fn model_arch_prefill_decode_reset_flow() {
    let pack = pack_header("Mistral5Nano");
    let cfg = RuntimeConfig {
        max_context: 128,
        kv_resident: 64,
    };
    let (_weights, plan, mut state) =
        <Mistral5Nano as ModelArch>::load(&pack, &cfg).expect("로드 성공");
    assert_eq!(state.committed_kv_len, 0);
    assert_eq!(plan.memory.near_cells, 64);
    assert_eq!(plan.memory.far_cells, 64);

    assert_eq!(
        Mistral5Nano::try_restore_cache(&[1, 2, 3], CacheRestoreMode::Exact, &mut state).unwrap(),
        0
    );
    Mistral5Nano::forward_prefill_chunk(&plan, &mut state, &[10, 11, 12, 13], 0).unwrap();
    assert_eq!(state.committed_kv_len, 4);

    let mut sampler = Sampler::default();
    let window = Mistral5Nano::step_decode_window(&plan, &mut state, &mut sampler).unwrap();
    assert_eq!(window.tokens.len(), 1);
    assert_eq!(window.proposed_draft_tokens, 3);
    assert_eq!(state.committed_kv_len, 5);

    // 컨텍스트 초과 프리필 거부
    assert!(Mistral5Nano::forward_prefill_chunk(&plan, &mut state, &[1], 128).is_err());

    Mistral5Nano::reset_session(&mut state).unwrap();
    assert_eq!(state.committed_kv_len, 0);
}
