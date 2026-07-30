//! End-to-end pipeline integration test.
//!
//! Validates that all pipeline stages connect correctly:
//! 1. IR construction (ingest)
//! 2. Algorithm selection
//! 3. CPU codegen
//! 4. GPU codegen
//! 5. Archive serialization

use smid_algorithms::{default_catalog, op_kind_of};
use smid_codegen_cpu::emitter::emit as emit_cpu;
use smid_codegen_cuda::{emitter::emit_and_compile as emit_gpu, fusion::fuse_module};
use smid_ingest::ir_builder::{build_model_ir, Architecture, ModelConfig};
use smid_ir::archive::{serialize, IrArchive};
use smid_ir::ops::{ElementwiseExpr, Op, RopeScaling};
use smid_selection::optimizer::select;

#[test]
fn e2e_pipeline_smoke() {
    // 1. Build a simplified Llama IR module.
    let config = ModelConfig {
        architecture: Architecture::Llama,
        vocab_size: 128,
        hidden_size: 32,
        num_layers: 2,
        num_heads: 4,
        num_kv_heads: 4,
        head_dim: 8,
        intermediate_size: 64,
        max_position_embeddings: 128,
        rms_norm_eps: 1e-5,
        sliding_window: 0,
        full_attention_interval: 2,
        attention_score_scale: 8.0f32.sqrt().recip(),
        attention_score_softcap: 0.0,
        final_logit_softcap: 0.0,
        attention_bias: false,
        attention_qk_norm: false,
        rope_theta: 10000.0,
        rope_scaling: RopeScaling::None,
        full_attention_rope_theta: None,
        full_attention_rope_scaling: RopeScaling::None,
        tie_word_embeddings: false,
    };
    let module = build_model_ir(&config, &[]).unwrap();
    module.validate_ssa().expect("IR must be valid SSA");
    let groups = fuse_module(&module);
    let fused_qkv_projections = groups
        .iter()
        .filter(|group| {
            if group.nodes.len() != 3 || group.inputs.len() != 1 || group.outputs.len() != 3 {
                return false;
            }
            let names = group
                .nodes
                .iter()
                .filter_map(|node_id| match &module.nodes[node_id.0 as usize].op {
                    Op::MatMul(matmul) => matmul.weight_name.as_deref(),
                    _ => None,
                })
                .collect::<Vec<_>>();
            names.len() == 3
                && names[0].ends_with("self_attn.q_proj.weight")
                && names[1].ends_with("self_attn.k_proj.weight")
                && names[2].ends_with("self_attn.v_proj.weight")
        })
        .count();
    assert_eq!(
        fused_qkv_projections, config.num_layers as usize,
        "every unbiased real Llama layer must expose one shared Q/K/V projection group"
    );
    let fused_rope_attention = groups
        .iter()
        .filter(|group| {
            group.nodes.len() == 3
                && matches!(
                    module.nodes[group.nodes[0].0 as usize].op,
                    Op::RotaryPositionEmbedding(_)
                )
                && matches!(
                    module.nodes[group.nodes[1].0 as usize].op,
                    Op::RotaryPositionEmbedding(_)
                )
                && matches!(module.nodes[group.nodes[2].0 as usize].op, Op::Attention(_))
        })
        .count();
    assert_eq!(
        fused_rope_attention, config.num_layers as usize,
        "every standard-RoPE Llama layer must expose one Q/K RoPE+attention group"
    );
    let mut qwen_config = config.clone();
    qwen_config.architecture = Architecture::Qwen;
    qwen_config.attention_bias = true;
    let qwen_module = build_model_ir(&qwen_config, &[]).unwrap();
    let qwen_groups = fuse_module(&qwen_module);
    let fused_biased_qkv = qwen_groups
        .iter()
        .filter(|group| {
            if group.nodes.len() != 6 || group.inputs.len() != 1 || group.outputs.len() != 3 {
                return false;
            }
            let names = group
                .nodes
                .iter()
                .filter_map(|node_id| match &qwen_module.nodes[node_id.0 as usize].op {
                    Op::MatMul(matmul) => matmul.weight_name.as_deref(),
                    _ => None,
                })
                .collect::<Vec<_>>();
            names.len() == 3
                && names[0].ends_with("self_attn.q_proj.weight")
                && names[1].ends_with("self_attn.k_proj.weight")
                && names[2].ends_with("self_attn.v_proj.weight")
                && group.nodes.iter().skip(1).step_by(2).all(|node_id| {
                    matches!(qwen_module.nodes[node_id.0 as usize].op, Op::BiasAdd(_))
                })
        })
        .count();
    assert_eq!(
        fused_biased_qkv, qwen_config.num_layers as usize,
        "every biased real Qwen layer must expose one shared Q/K/V+Bias group"
    );
    let qwen_rope_attention = qwen_groups
        .iter()
        .filter(|group| {
            group.nodes.len() == 3
                && matches!(
                    qwen_module.nodes[group.nodes[0].0 as usize].op,
                    Op::RotaryPositionEmbedding(_)
                )
                && matches!(
                    qwen_module.nodes[group.nodes[1].0 as usize].op,
                    Op::RotaryPositionEmbedding(_)
                )
                && matches!(
                    qwen_module.nodes[group.nodes[2].0 as usize].op,
                    Op::Attention(_)
                )
        })
        .count();
    assert_eq!(
        qwen_rope_attention, qwen_config.num_layers as usize,
        "every standard-RoPE Qwen layer must expose one Q/K RoPE+attention group"
    );
    let fused_gate_activations = groups
        .iter()
        .filter(|group| {
            if group.nodes.len() != 2 {
                return false;
            }
            let head = &module.nodes[group.nodes[0].0 as usize];
            let tail = &module.nodes[group.nodes[1].0 as usize];
            matches!(
                (&head.op, &tail.op),
                (Op::MatMul(matmul), Op::Elementwise(_))
                    if matmul
                        .weight_name
                        .as_deref()
                        .is_some_and(|name| name.ends_with("mlp.gate_proj.weight"))
            )
        })
        .count();
    assert_eq!(
        fused_gate_activations, config.num_layers as usize,
        "every real Llama layer must expose an executable gate-projection epilogue"
    );
    let fused_up_multiplications = groups
        .iter()
        .filter(|group| {
            if group.nodes.len() != 2 || group.inputs.len() != 2 {
                return false;
            }
            let head = &module.nodes[group.nodes[0].0 as usize];
            let tail = &module.nodes[group.nodes[1].0 as usize];
            matches!(
                (&head.op, &tail.op),
                (Op::MatMul(matmul), Op::Elementwise(elementwise))
                    if matmul
                        .weight_name
                        .as_deref()
                        .is_some_and(|name| name.ends_with("mlp.up_proj.weight"))
                        && matches!(elementwise.expr, ElementwiseExpr::Mul)
            )
        })
        .count();
    assert_eq!(
        fused_up_multiplications, config.num_layers as usize,
        "every real Llama layer must expose an executable up-projection Mul epilogue"
    );
    let fused_projection_residuals = groups
        .iter()
        .filter(|group| {
            if group.nodes.len() != 2 || group.inputs.len() != 2 {
                return false;
            }
            let head = &module.nodes[group.nodes[0].0 as usize];
            let tail = &module.nodes[group.nodes[1].0 as usize];
            matches!(
                (&head.op, &tail.op),
                (Op::MatMul(matmul), Op::Elementwise(elementwise))
                    if matmul.weight_name.as_deref().is_some_and(|name| {
                        name.ends_with("self_attn.o_proj.weight")
                            || name.ends_with("mlp.down_proj.weight")
                    }) && matches!(elementwise.expr, ElementwiseExpr::Add)
            )
        })
        .count();
    assert_eq!(
        fused_projection_residuals,
        2 * config.num_layers as usize,
        "every real Llama layer must expose attention and MLP projection/residual epilogues"
    );

    // 2. Select exact-only algorithms.
    let catalog = default_catalog();
    let bundle = smid_analysis::bundle::AnalysisBundle::new(module.nodes.len() as u32);
    let target = smid_algorithms::algorithm::Target {
        id: "test".into(),
        hbm_bandwidth_gb_s: 3350,
    };
    let selection = select(&module, &bundle, &catalog, &target).expect("selection must succeed");
    assert!(!selection.choices.is_empty());
    assert_eq!(selection.choices.len(), module.nodes.len());

    // Verify every node has a matching algorithm.
    for choice in &selection.choices {
        let expected_kind = op_kind_of(&module.nodes[choice.node_id.0 as usize].op);
        assert_eq!(choice.op_kind, expected_kind);
    }

    // 3. CPU codegen emits a file.
    let cpu_tmp = tempfile::tempdir().unwrap();
    let cpu_files = emit_cpu(&module, cpu_tmp.path()).expect("CPU codegen must succeed");
    assert!(!cpu_files.is_empty());
    for path in &cpu_files {
        assert!(
            path.exists(),
            "CPU output file must exist: {}",
            path.display()
        );
    }

    // 4. GPU codegen emits a file.
    let gpu_tmp = tempfile::tempdir().unwrap();
    let gpu_files = emit_gpu(&module, gpu_tmp.path()).expect("GPU codegen must succeed");
    assert!(!gpu_files.is_empty());
    if let Ok(path) = std::env::var("SMID_TEST_CU_OUT") {
        std::fs::copy(&gpu_files[0], path).expect("copy generated e2e CUDA source");
    }
    for path in &gpu_files {
        assert!(
            path.exists(),
            "GPU output file must exist: {}",
            path.display()
        );
    }

    // 5. Archive round-trip.
    let archive_bytes = serialize(&module).expect("serialization must succeed");
    let archive = IrArchive::parse(&archive_bytes).expect("deserialization must succeed");
    assert_eq!(archive.module().inputs.len(), module.inputs.len());
    assert_eq!(archive.module().outputs.len(), module.outputs.len());
    assert_eq!(archive.module().nodes.len(), module.nodes.len());
}
