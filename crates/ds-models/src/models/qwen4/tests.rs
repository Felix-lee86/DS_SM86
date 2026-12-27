//! Qwen4-35B-A3B 플러그인 단위 테스트.
//!
//! ① 메타 파싱/불변식 + 40층 스케줄(GDN 30 / FullAttn 10 / PLE 층 인덱스 1),
//! ② 3090 24GiB 예산 통과·12GiB 거부, ③ `KoGateRank1` 바이너리/로짓/환경변수,
//! ④ `registry!` 정적 enum 단형화 경로.

use ds_core::{CacheRestoreMode, EngineError, PackHeader};

use super::loader::{
    ko_gate_alpha_from, KoGateRank1, Qwen4FarAccessPolicy, KO_GATE_MAGIC,
};
use super::plan::{
    plan_qwen4, DEVICE_3090_BYTES, PLE_TABLE_HOST_BYTES, SNAPSHOT_ACTIVATION_BYTES,
    WEIGHTS_DRAFTER_BYTES, WEIGHTS_MAIN_BYTES,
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

fn build_ko_gate_bytes(
    rank: u32,
    vocab: u32,
    hidden: u32,
    alpha: f32,
    v: &[f32],
    u: &[f32],
) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(KO_GATE_MAGIC);
    bytes.extend_from_slice(&rank.to_le_bytes());
    bytes.extend_from_slice(&vocab.to_le_bytes());
    bytes.extend_from_slice(&hidden.to_le_bytes());
    bytes.extend_from_slice(&alpha.to_le_bytes());
    for &x in v {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    for &x in u {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    bytes
}

#[test]
fn parse_qwen4_meta_contract() {
    let meta = Qwen4Meta::from_static().expect("내장 meta.toml 파싱 성공");
    assert_eq!(meta.arch, "Qwen4");
    assert_eq!(meta.model_id, "qwen4-35b-a3b");
    assert_eq!(meta.num_layers, 40);
    assert_eq!(meta.full_attention_interval, 4);
    assert_eq!(meta.hidden_size, 2048);
    assert_eq!(meta.vocab_size, 248_320);
    assert_eq!(meta.max_context, 1_048_576);
    assert_eq!(meta.num_attention_heads, 16);
    assert_eq!(meta.num_kv_heads, 2);
    assert_eq!(meta.head_dim, 256);
    assert_eq!(meta.partial_rotary_factor, 0.25);
    assert_eq!(meta.rope_theta, 10_000_000.0);
    assert_eq!(meta.qsa_budget, 2048);
    assert_eq!(meta.qsa_compress_ratio, 4);
    assert_eq!(meta.gdn_k_heads, 16);
    assert_eq!(meta.gdn_v_heads, 32);
    assert_eq!(meta.gdn_head_dim, 128);
    assert_eq!(meta.gdn_conv_kernel, 4);
    assert_eq!(meta.num_experts, 256);
    assert_eq!(meta.num_experts_per_tok, 8);
    assert_eq!(meta.moe_intermediate_size, 512);
    assert_eq!(meta.shared_expert_intermediate_size, 512);
    assert_eq!(meta.hc_count, 4);
    assert_eq!(meta.hc_lowrank, 256);
    assert_eq!(meta.ple_layer_id, 2);
    assert_eq!(meta.ple_ngram, 3);
    assert_eq!(meta.ple_heads, 16);
    assert_eq!(meta.ple_conv_kernel, 4);
    assert_eq!(meta.drafter_layers, 5);
    assert_eq!(meta.far_access_policy, "SparseMapped");
    assert_eq!(meta.kv_cell_bytes(), 2 * (2 * 256) + 32);
    assert_eq!(meta.kv_cell_bytes(), 1056);

    // 실제 config.json layer_types와 일치: 3,7,...,39가 full_attention.
    let full = (0..meta.num_layers as usize)
        .filter(|&i| meta.layer_kind(i) == LayerKind::FullAttn)
        .count();
    let gdn = (0..meta.num_layers as usize)
        .filter(|&i| meta.layer_kind(i) == LayerKind::Gdn)
        .count();
    assert_eq!(full, 10);
    assert_eq!(gdn, 30);
    assert_eq!(meta.full_layers(), 10);
    assert_eq!(meta.gdn_layers(), 30);
    assert_eq!(meta.layer_kind(0), LayerKind::Gdn);
    assert_eq!(meta.layer_kind(2), LayerKind::Gdn);
    assert_eq!(meta.layer_kind(3), LayerKind::FullAttn);
    assert_eq!(meta.layer_kind(7), LayerKind::FullAttn);
    assert_eq!(meta.layer_kind(38), LayerKind::Gdn);
    assert_eq!(meta.layer_kind(39), LayerKind::FullAttn);

    // PLE는 HF ple_layer_ids=[2](1-기반) = 0-기반 인덱스 1(`layers.1.ple.*`)만 true.
    assert!(meta.has_ple(1));
    assert!(!meta.has_ple(0));
    assert!(!meta.has_ple(2));
    assert!(!meta.has_ple(3));
}

#[test]
fn reject_invalid_qwen4_meta_contract() {
    let base = META_TOML.replace("\r\n", "\n");
    let missing_arch = base.replace("arch = \"Qwen4\"\n", "");
    assert!(matches!(
        Qwen4Meta::parse(&missing_arch),
        Err(EngineError::InvalidConfig(_))
    ));

    let bad_interval = base.replace("full_attention_interval = 4", "full_attention_interval = 5");
    assert!(matches!(
        Qwen4Meta::parse(&bad_interval),
        Err(EngineError::InvalidConfig(_))
    ));

    let bad_ple = base.replace("ple_layer_id = 2", "ple_layer_id = 41");
    assert!(matches!(
        Qwen4Meta::parse(&bad_ple),
        Err(EngineError::InvalidConfig(_))
    ));

    let bad_policy = base.replace("far_access_policy = \"SparseMapped\"", "far_access_policy = \"Dense\"");
    assert!(matches!(
        Qwen4Meta::parse(&bad_policy),
        Err(EngineError::InvalidConfig(_))
    ));

    let unknown = format!("{base}\nbogus_key = 1\n");
    assert!(matches!(
        Qwen4Meta::parse(&unknown),
        Err(EngineError::InvalidConfig(_))
    ));
}

#[test]
fn memory_plan_256k_fits_3090_and_rejects_12gb() {
    let meta = Qwen4Meta::from_static().unwrap();
    let plan = plan_qwen4(&meta, &cfg_256k()).expect("256K 예산 산출");
    assert_eq!(plan.max_context, 262_144);
    assert_eq!(plan.near_cells, 262_144);
    assert_eq!(plan.far_cells, 0);
    assert_eq!(plan.full_layers, 10);
    assert_eq!(plan.gdn_layers, 30);
    assert_eq!(plan.kv_cell_bytes, 1056);
    assert_eq!(plan.near_kv_bytes, 262_144u64 * 10 * 1056);
    assert_eq!(plan.weights_main_bytes, WEIGHTS_MAIN_BYTES);
    assert_eq!(plan.weights_drafter_bytes, WEIGHTS_DRAFTER_BYTES);
    assert_eq!(plan.weights_main_bytes, (1393 * plan::GIB) / 100);
    assert_eq!(plan.snapshot_activation_bytes, SNAPSHOT_ACTIVATION_BYTES);

    // 계산식: 13.93 + 0.49 + 2.58 + 3.00 + 0.50 GiB ≈ 20.50 GiB ≤ 24 GiB.
    assert!(plan.budget.vram_bytes <= DEVICE_3090_BYTES);
    plan.validate_gates().expect("3090 24GiB 게이트 통과");
    plan.validate_against_vram(DEVICE_3090_BYTES).unwrap();
    assert!(
        plan.validate_against_vram(12 * plan::GIB).is_err(),
        "12GiB 장치 상한은 거부되어야 함"
    );

    // PLE n-gram 표는 VRAM이 아니라 host pageable로 계산된다.
    assert_eq!(plan.ple_table_host_bytes, PLE_TABLE_HOST_BYTES);
    assert!(plan.budget.pageable_bytes >= PLE_TABLE_HOST_BYTES);
    assert!(plan.weights_main_bytes > plan.weights_drafter_bytes);

    // 1M 전량 상주는 24GiB 초과로 할당 전 거부.
    let cfg_1m = RuntimeConfig {
        max_context: 1_048_576,
        kv_resident: 1_048_576,
    };
    assert!(matches!(
        plan_qwen4(&meta, &cfg_1m),
        Err(EngineError::BudgetExceeded(_))
    ));
}

#[test]
fn memory_plan_rejects_invalid_config() {
    let meta = Qwen4Meta::from_static().unwrap();
    let too_big = RuntimeConfig {
        max_context: meta.max_context + 1,
        kv_resident: 64,
    };
    assert!(plan_qwen4(&meta, &too_big).is_err());

    let zero_resident = RuntimeConfig {
        max_context: 1 << 20,
        kv_resident: 0,
    };
    assert!(plan_qwen4(&meta, &zero_resident).is_err());

    let zero_context = RuntimeConfig {
        max_context: 0,
        kv_resident: 1,
    };
    assert!(plan_qwen4(&meta, &zero_context).is_err());
}

#[test]
fn ko_gate_rank1_roundtrip_and_apply_logits() {
    let v = [1.0f32, 2.0, 3.0];
    let u = [0.5f32, -1.0, 2.0, 0.0];
    let bytes = build_ko_gate_bytes(1, 4, 3, 1.0, &v, &u);
    let gate = KoGateRank1::from_bytes(&bytes).expect("정상 바이너리 파싱");
    assert_eq!(gate.rank(), 1);
    assert_eq!(gate.vocab(), 4);
    assert_eq!(gate.hidden(), 3);
    assert_eq!(gate.alpha_default(), 1.0);
    assert_eq!(gate.v(), &v);
    assert_eq!(gate.u(), &u);

    // 파일 경로 로드 라운드트립
    let tmp = std::env::temp_dir().join(format!(
        "ds-qwen4-kogate-{}-{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::write(&tmp, &bytes).unwrap();
    let loaded = KoGateRank1::load(&tmp).expect("파일 라운드트립");
    let _ = std::fs::remove_file(&tmp);
    assert_eq!(loaded, gate);

    let h = [2.0f32, 0.0, 1.0]; // dot(V,h)=2+3=5
    let mut logits = [10.0f32, 20.0, 30.0, 40.0];
    gate.apply_logits(&mut logits, &h, Some(0.0)).unwrap();
    assert_eq!(logits, [10.0, 20.0, 30.0, 40.0], "alpha=0은 무변경");

    let mut logits = [10.0f32, 20.0, 30.0, 40.0];
    gate.apply_logits(&mut logits, &h, Some(1.0)).unwrap();
    let expected = [12.5f32, 15.0, 40.0, 40.0];
    for (got, want) in logits.iter().zip(expected) {
        assert!((got - want).abs() < 1e-5, "got={got}, want={want}");
    }

    // alpha_override=None이면 파일 alpha_default 사용.
    let mut logits = [0.0f32; 4];
    gate.apply_logits(&mut logits, &h, None).unwrap();
    assert!((logits[0] - 2.5).abs() < 1e-5);

    // 범위 밖 alpha는 거부.
    let mut logits = [0.0f32; 4];
    assert!(gate.apply_logits(&mut logits, &h, Some(-0.1)).is_err());
    assert!(gate.apply_logits(&mut logits, &h, Some(2.1)).is_err());
}

#[test]
fn ko_gate_rank1_rejects_corrupt_binary() {
    let v = [1.0f32, 2.0, 3.0];
    let u = [0.5f32, -1.0, 2.0, 0.0];
    let good = build_ko_gate_bytes(1, 4, 3, 1.0, &v, &u);

    // magic 불일치
    let mut bad = good.clone();
    bad[0] = b'X';
    assert!(matches!(
        KoGateRank1::from_bytes(&bad),
        Err(EngineError::InvalidPack(_))
    ));

    // 길이 부족
    assert!(matches!(
        KoGateRank1::from_bytes(&good[..good.len() - 1]),
        Err(EngineError::InvalidPack(_))
    ));

    // rank=0
    let zero_rank = build_ko_gate_bytes(0, 4, 3, 1.0, &[], &[]);
    assert!(matches!(
        KoGateRank1::from_bytes(&zero_rank),
        Err(EngineError::InvalidPack(_))
    ));

    // 비유한 값(NaN)
    let bad_val = build_ko_gate_bytes(1, 4, 3, 1.0, &[f32::NAN, 2.0, 3.0], &u);
    assert!(matches!(
        KoGateRank1::from_bytes(&bad_val),
        Err(EngineError::InvalidPack(_))
    ));

    // alpha_default 범위 밖
    let bad_alpha = build_ko_gate_bytes(1, 4, 3, 3.0, &v, &u);
    assert!(matches!(
        KoGateRank1::from_bytes(&bad_alpha),
        Err(EngineError::InvalidPack(_))
    ));
}

#[test]
fn ko_gate_alpha_env_parser() {
    assert_eq!(ko_gate_alpha_from(None).unwrap(), None);
    assert_eq!(ko_gate_alpha_from(Some("")).unwrap(), None);
    assert_eq!(ko_gate_alpha_from(Some("  ")).unwrap(), None);
    assert_eq!(ko_gate_alpha_from(Some("0")).unwrap(), Some(0.0));
    assert_eq!(ko_gate_alpha_from(Some("1.25")).unwrap(), Some(1.25));
    assert_eq!(ko_gate_alpha_from(Some("2.0")).unwrap(), Some(2.0));
    assert!(ko_gate_alpha_from(Some("-0.01")).is_err());
    assert!(ko_gate_alpha_from(Some("2.01")).is_err());
    assert!(ko_gate_alpha_from(Some("abc")).is_err());
    assert!(ko_gate_alpha_from(Some("NaN")).is_err());
    assert!(ko_gate_alpha_from(Some("inf")).is_err());
}

#[test]
fn registry_static_dispatch_monomorphization() {
    assert_eq!(ModelKind::from_arch_id("Qwen4"), Some(ModelKind::Qwen4));
    assert_eq!(ModelKind::from_arch_id("Unknown"), None);
    assert_eq!(ModelKind::Qwen4.arch_id(), "Qwen4");
    assert_eq!(
        ModelKind::PLUGIN_MODULES,
        &["muse_glimmer", "qwen4", "hy41"]
    );
    assert_eq!(Qwen4Moe::ARCH_ID, "Qwen4");

    let pack = pack_header("Qwen4");
    let cfg = cfg_256k();
    let via_enum = ModelKind::Qwen4.plan_memory(&pack, &cfg).unwrap();
    let direct = <Qwen4Moe as ModelArch>::plan_memory(&pack, &cfg).unwrap();
    assert_eq!(via_enum, direct);

    let loaded = ModelKind::Qwen4.load(&pack, &cfg).expect("정적 enum 로드");
    match loaded {
        LoadedModel::Qwen4(weights) => {
            assert_eq!(weights.far_access_policy, Qwen4FarAccessPolicy::SparseMapped);
        }
        other => panic!("Qwen4 변형 기대: {other:?}"),
    }

    let wrong_pack = pack_header("Muse");
    assert!(matches!(
        ModelKind::Qwen4.plan_memory(&wrong_pack, &cfg),
        Err(EngineError::InvalidPack(_))
    ));
}

#[test]
fn model_arch_prefill_decode_reset_flow() {
    let pack = pack_header("Qwen4");
    let cfg = RuntimeConfig {
        max_context: 128,
        kv_resident: 64,
    };
    let (_weights, plan, mut state) =
        <Qwen4Moe as ModelArch>::load(&pack, &cfg).expect("로드 성공");
    assert_eq!(state.committed_kv_len, 0);
    assert_eq!(plan.memory.near_cells, 64);
    assert_eq!(plan.memory.far_cells, 64);

    assert_eq!(
        Qwen4Moe::try_restore_cache(&[1, 2, 3], CacheRestoreMode::Exact, &mut state).unwrap(),
        0
    );
    Qwen4Moe::forward_prefill_chunk(&plan, &mut state, &[10, 11, 12, 13], 0).unwrap();
    assert_eq!(state.committed_kv_len, 4);

    let mut sampler = Sampler::default();
    let window = Qwen4Moe::step_decode_window(&plan, &mut state, &mut sampler).unwrap();
    assert_eq!(window.tokens.len(), 1);
    assert_eq!(state.committed_kv_len, 5);

    assert!(Qwen4Moe::forward_prefill_chunk(&plan, &mut state, &[1], 128).is_err());

    Qwen4Moe::reset_session(&mut state).unwrap();
    assert_eq!(state.committed_kv_len, 0);
}
