//! Build Smid IR for decoder-only transformer checkpoints.

use smid_ir::{
    ir::{IrModule, Node, NodeId},
    ops::{DType, Elementwise, ElementwiseExpr, Gather, MatMul, Norm, Op, Reduce, ReduceOp, RotaryPositionEmbedding, Softmax},
    TensorId,
};

use crate::checkpoint::TensorMeta;

/// Detected model architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Architecture {
    /// Llama-family (Llama, Llama 2, Llama 3, CodeLlama).
    Llama,
    /// Mistral-family (Mistral 7B, Mixtral).
    Mistral,
    /// Qwen-family (Qwen 2, Qwen 2.5).
    Qwen,
    /// Phi-family (Phi 3).
    Phi,
    /// Gemma-family (Gemma 2).
    Gemma,
    /// DeepSeek dense path (MoE is out of scope).
    DeepSeek,
}

/// Unified model configuration.
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub architecture: Architecture,
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub num_layers: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub intermediate_size: u32,
    pub max_position_embeddings: u32,
    pub rms_norm_eps: f32,
    /// Mistral: sliding window attention size (0 = full attention).
    pub sliding_window: u32,
    /// Qwen: RoPE theta base.
    pub rope_theta: f32,
}

impl ModelConfig {
    /// Infer config from checkpoint metadata and optional config.json.
    pub fn from_meta(metas: &[TensorMeta], config_json: Option<&serde_json::Value>) -> Option<Self> {
        let embed = metas
            .iter()
            .find(|m| m.name.contains("embed_tokens.weight"))?;
        let hidden_size = embed.shape.last().copied()?;
        let vocab_size = embed.shape.first().copied()?;

        let lm_head = metas.iter().find(|m| m.name.contains("lm_head.weight"))?;
        let intermediate_size = lm_head.shape.first().copied().unwrap_or(hidden_size);

        let num_layers = metas
            .iter()
            .filter(|m| m.name.starts_with("model.layers."))
            .map(|m| {
                let parts: Vec<&str> = m.name.split('.').collect();
                if parts.len() >= 3 {
                    parts[2].parse::<u32>().unwrap_or(0)
                } else {
                    0
                }
            })
            .max()
            .unwrap_or(0)
            + 1;

        let q_proj = metas
            .iter()
            .find(|m| m.name.contains("self_attn.q_proj.weight"))?;
        let num_heads = if q_proj.shape.len() >= 2 {
            q_proj.shape[0] / hidden_size
        } else {
            32
        };

        // Detect architecture from config.json if available.
        let architecture = config_json
            .and_then(|c| c.get("model_type"))
            .and_then(|v| v.as_str())
            .and_then(|s| match s {
                "mistral" | "mixtral" => Some(Architecture::Mistral),
                "qwen2" | "qwen2_5" => Some(Architecture::Qwen),
                "llama" => Some(Architecture::Llama),
                "phi3" | "phi" => Some(Architecture::Phi),
                "gemma2" | "gemma" => Some(Architecture::Gemma),
                "deepseek" => Some(Architecture::DeepSeek),
                _ => None,
            })
            .unwrap_or(Architecture::Llama);

        let num_kv_heads = config_json
            .and_then(|c| c.get("num_key_value_heads"))
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
            .unwrap_or(num_heads);

        let sliding_window = config_json
            .and_then(|c| c.get("sliding_window"))
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
            .unwrap_or(0);

        let rope_theta = config_json
            .and_then(|c| c.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(10000.0);

        let max_position_embeddings = config_json
            .and_then(|c| c.get("max_position_embeddings"))
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
            .unwrap_or(8192);

        let rms_norm_eps = config_json
            .and_then(|c| c.get("rms_norm_eps"))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(1e-5);

        Some(ModelConfig {
            architecture,
            vocab_size,
            hidden_size,
            num_layers,
            num_heads,
            num_kv_heads,
            intermediate_size,
            max_position_embeddings,
            rms_norm_eps,
            sliding_window,
            rope_theta,
        })
    }
}

/// Legacy alias for LlamaConfig.
#[deprecated(note = "use ModelConfig instead")]
pub type LlamaConfig = ModelConfig;

/// Build a simplified decoder-only IR module.
pub fn build_model_ir(config: &ModelConfig, metas: &[TensorMeta]) -> IrModule {
    // Phase 2: DeepSeek MoE check.
    if config.architecture == Architecture::DeepSeek {
        let has_moe = metas.iter().any(|m| m.name.contains("mlp.experts"));
        if has_moe {
            panic!(
                "DeepSeek MoE checkpoints are not supported in Phase 2. \
                 Use the dense-path variant or wait for Phase 6+."
            );
        }
    }

    let mut nodes = Vec::new();
    let mut next_id = 0u32;
    let mut next_tensor = 0u32;

    let mut make_tensor = || {
        let id = TensorId(next_tensor);
        next_tensor += 1;
        id
    };

    let mut make_node = |op: Op, inputs: Vec<TensorId>, outputs: Vec<TensorId>| {
        let id = NodeId(next_id);
        next_id += 1;
        nodes.push(Node {
            id,
            op,
            inputs,
            outputs,
        });
    };

    // Module input: token IDs
    let input_tokens = make_tensor();
    let inputs = vec![input_tokens];

    // Embedding lookup
    let embed_out = make_tensor();
    make_node(
        Op::Gather(Gather {
            vocab_size: config.vocab_size,
            embedding_dim: config.hidden_size,
        }),
        vec![input_tokens],
        vec![embed_out],
    );

    let mut current = embed_out;

    // Transformer blocks
    for layer in 0..config.num_layers {
        let block_out =
            build_transformer_block(config, layer, &mut make_tensor, &mut make_node, current);
        current = block_out;
    }

    // Final RMSNorm
    let norm_out = make_tensor();
    make_node(
        Op::Norm(Norm {
            normalized_shape: vec![config.hidden_size],
            has_gamma: true,
            has_beta: false,
        }),
        vec![current],
        vec![norm_out],
    );

    // LM head
    let logits = make_tensor();
    make_node(
        Op::MatMul(MatMul {
            m: 1,
            n: config.vocab_size,
            k: config.hidden_size,
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            c_dtype: DType::F16,
            b_is_weight: true,
            weight_name: Some("lm_head.weight".into()),
        }),
        vec![norm_out],
        vec![logits],
    );

    // Argmax for greedy sampling
    let sample_out = make_tensor();
    make_node(
        Op::Reduce(Reduce {
            dim: 1,
            op: ReduceOp::Argmax,
        }),
        vec![logits],
        vec![sample_out],
    );

    let outputs = vec![sample_out];

    IrModule {
        nodes,
        inputs,
        outputs,
    }
}

fn build_transformer_block(
    config: &ModelConfig,
    layer: u32,
    make_tensor: &mut dyn FnMut() -> TensorId,
    make_node: &mut dyn FnMut(Op, Vec<TensorId>, Vec<TensorId>),
    input: TensorId,
) -> TensorId {
    let head_dim = config.hidden_size / config.num_heads;

    // Pre-attention RMSNorm
    let norm1_out = make_tensor();
    make_node(
        Op::Norm(Norm {
            normalized_shape: vec![config.hidden_size],
            has_gamma: true,
            has_beta: false,
        }),
        vec![input],
        vec![norm1_out],
    );

    // Q projection
    let q_out = make_tensor();
    make_node(
        Op::MatMul(MatMul {
            m: 1,
            n: config.hidden_size,
            k: config.hidden_size,
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            c_dtype: DType::F16,
            b_is_weight: true,
            weight_name: Some(format!("model.layers.{}.self_attn.q_proj.weight", layer)),
        }),
        vec![norm1_out],
        vec![q_out],
    );

    // K projection
    let k_out = make_tensor();
    make_node(
        Op::MatMul(MatMul {
            m: 1,
            n: config.num_kv_heads * head_dim,
            k: config.hidden_size,
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            c_dtype: DType::F16,
            b_is_weight: true,
            weight_name: Some(format!("model.layers.{}.self_attn.k_proj.weight", layer)),
        }),
        vec![norm1_out],
        vec![k_out],
    );

    // V projection
    let v_out = make_tensor();
    make_node(
        Op::MatMul(MatMul {
            m: 1,
            n: config.num_kv_heads * head_dim,
            k: config.hidden_size,
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            c_dtype: DType::F16,
            b_is_weight: true,
            weight_name: Some(format!("model.layers.{}.self_attn.v_proj.weight", layer)),
        }),
        vec![norm1_out],
        vec![v_out],
    );

    // RoPE on Q
    let q_rope = make_tensor();
    make_node(
        Op::RotaryPositionEmbedding(RotaryPositionEmbedding {
            num_heads: config.num_heads,
            head_dim,
            rope_theta: config.rope_theta,
            max_position_embeddings: config.max_position_embeddings,
        }),
        vec![q_out],
        vec![q_rope],
    );

    // RoPE on K
    let k_rope = make_tensor();
    make_node(
        Op::RotaryPositionEmbedding(RotaryPositionEmbedding {
            num_heads: config.num_kv_heads,
            head_dim,
            rope_theta: config.rope_theta,
            max_position_embeddings: config.max_position_embeddings,
        }),
        vec![k_out],
        vec![k_rope],
    );

    // Attention scores: Q_rope @ K_rope^T
    let scores = make_tensor();
    make_node(
        Op::MatMul(MatMul {
            m: config.num_heads,
            n: config.num_kv_heads,
            k: head_dim,
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            c_dtype: DType::F16,
            b_is_weight: false,
            weight_name: None,
        }),
        vec![q_rope, k_rope],
        vec![scores],
    );

    // Softmax
    let attn_weights = make_tensor();
    make_node(
        Op::Softmax(Softmax { dim: 1 }),
        vec![scores],
        vec![attn_weights],
    );

    // Attention output: weights @ V
    let attn_out = make_tensor();
    make_node(
        Op::MatMul(MatMul {
            m: config.num_heads,
            n: head_dim,
            k: config.num_kv_heads,
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            c_dtype: DType::F16,
            b_is_weight: false,
            weight_name: None,
        }),
        vec![attn_weights, v_out],
        vec![attn_out],
    );

    // O projection
    let o_out = make_tensor();
    make_node(
        Op::MatMul(MatMul {
            m: 1,
            n: config.hidden_size,
            k: config.hidden_size,
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            c_dtype: DType::F16,
            b_is_weight: true,
            weight_name: Some(format!("model.layers.{}.self_attn.o_proj.weight", layer)),
        }),
        vec![attn_out],
        vec![o_out],
    );

    // Residual 1
    let res1 = make_tensor();
    make_node(
        Op::Elementwise(Elementwise {
            expr: ElementwiseExpr::Add,
        }),
        vec![input, o_out],
        vec![res1],
    );

    // Pre-MLP RMSNorm
    let norm2_out = make_tensor();
    make_node(
        Op::Norm(Norm {
            normalized_shape: vec![config.hidden_size],
            has_gamma: true,
            has_beta: false,
        }),
        vec![res1],
        vec![norm2_out],
    );

    // MLP block: architecture-specific.
    let down = build_mlp_block(
        config, layer, make_tensor, make_node, norm2_out,
    );

    // Residual 2
    let res2 = make_tensor();
    make_node(
        Op::Elementwise(Elementwise {
            expr: ElementwiseExpr::Add,
        }),
        vec![res1, down],
        vec![res2],
    );

    res2
}

fn build_mlp_block(
    config: &ModelConfig,
    layer: u32,
    make_tensor: &mut dyn FnMut() -> TensorId,
    make_node: &mut dyn FnMut(Op, Vec<TensorId>, Vec<TensorId>),
    input: TensorId,
) -> TensorId {
    match config.architecture {
        Architecture::Phi => {
            // Phi uses a simple fc1 / fc2 MLP (no gated activation).
            let fc1_out = make_tensor();
            make_node(
                Op::MatMul(MatMul {
                    m: 1,
                    n: config.intermediate_size,
                    k: config.hidden_size,
                    a_dtype: DType::F16,
                    b_dtype: DType::F16,
                    c_dtype: DType::F16,
                    b_is_weight: true,
                    weight_name: Some(format!("model.layers.{}.mlp.fc1.weight", layer)),
                }),
                vec![input],
                vec![fc1_out],
            );

            let gelu_out = make_tensor();
            make_node(
                Op::Elementwise(Elementwise {
                    expr: ElementwiseExpr::Gelu,
                }),
                vec![fc1_out],
                vec![gelu_out],
            );

            let fc2_out = make_tensor();
            make_node(
                Op::MatMul(MatMul {
                    m: 1,
                    n: config.hidden_size,
                    k: config.intermediate_size,
                    a_dtype: DType::F16,
                    b_dtype: DType::F16,
                    c_dtype: DType::F16,
                    b_is_weight: true,
                    weight_name: Some(format!("model.layers.{}.mlp.fc2.weight", layer)),
                }),
                vec![gelu_out],
                vec![fc2_out],
            );

            fc2_out
        }
        _ => {
            // Gated MLP (Llama / Mistral / Qwen / Gemma / DeepSeek dense).
            // gate_proj expands, up_proj expands, SiLU(gate) * up, down_proj projects back.
            let gate_out = make_tensor();
            make_node(
                Op::MatMul(MatMul {
                    m: 1,
                    n: config.intermediate_size,
                    k: config.hidden_size,
                    a_dtype: DType::F16,
                    b_dtype: DType::F16,
                    c_dtype: DType::F16,
                    b_is_weight: true,
                    weight_name: Some(format!("model.layers.{}.mlp.gate_proj.weight", layer)),
                }),
                vec![input],
                vec![gate_out],
            );

            let up_out = make_tensor();
            make_node(
                Op::MatMul(MatMul {
                    m: 1,
                    n: config.intermediate_size,
                    k: config.hidden_size,
                    a_dtype: DType::F16,
                    b_dtype: DType::F16,
                    c_dtype: DType::F16,
                    b_is_weight: true,
                    weight_name: Some(format!("model.layers.{}.mlp.up_proj.weight", layer)),
                }),
                vec![input],
                vec![up_out],
            );

            let silu_out = make_tensor();
            make_node(
                Op::Elementwise(Elementwise {
                    expr: ElementwiseExpr::Silu,
                }),
                vec![gate_out],
                vec![silu_out],
            );

            let mul_out = make_tensor();
            make_node(
                Op::Elementwise(Elementwise {
                    expr: ElementwiseExpr::Mul,
                }),
                vec![silu_out, up_out],
                vec![mul_out],
            );

            let down_out = make_tensor();
            make_node(
                Op::MatMul(MatMul {
                    m: 1,
                    n: config.hidden_size,
                    k: config.intermediate_size,
                    a_dtype: DType::F16,
                    b_dtype: DType::F16,
                    c_dtype: DType::F16,
                    b_is_weight: true,
                    weight_name: Some(format!("model.layers.{}.mlp.down_proj.weight", layer)),
                }),
                vec![mul_out],
                vec![down_out],
            );

            down_out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::TensorMeta;

    fn mock_meta(name: &str, shape: Vec<u32>) -> TensorMeta {
        TensorMeta {
            name: name.into(),
            shape,
            dtype: safetensors::Dtype::F16,
            file: std::path::PathBuf::from("model.safetensors"),
        }
    }

    #[test]
    fn infer_config_from_meta() {
        let metas = vec![
            mock_meta("model.embed_tokens.weight", vec![32000, 4096]),
            mock_meta("model.layers.0.self_attn.q_proj.weight", vec![4096, 4096]),
            mock_meta("model.layers.1.self_attn.q_proj.weight", vec![4096, 4096]),
            mock_meta("lm_head.weight", vec![32000, 4096]),
        ];
        let config = ModelConfig::from_meta(&metas, None).unwrap();
        assert_eq!(config.vocab_size, 32000);
        assert_eq!(config.hidden_size, 4096);
        assert_eq!(config.num_layers, 2);
        assert_eq!(config.num_heads, 1); // 4096 / 4096 = 1
    }

    #[test]
    fn build_llama_ir_validates() {
        let config = ModelConfig {
            architecture: Architecture::Llama,
            vocab_size: 100,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 4,
            intermediate_size: 64,
            max_position_embeddings: 128,
            rms_norm_eps: 1e-5,
            sliding_window: 0,
            rope_theta: 10000.0,
        };
        let module = build_model_ir(&config, &[]);
        module.validate_ssa().unwrap();
        assert!(!module.nodes.is_empty());
    }

    #[test]
    fn layer_count_matches_config() {
        let config = ModelConfig {
            architecture: Architecture::Llama,
            vocab_size: 100,
            hidden_size: 32,
            num_layers: 3,
            num_heads: 4,
            num_kv_heads: 4,
            intermediate_size: 64,
            max_position_embeddings: 128,
            rms_norm_eps: 1e-5,
            sliding_window: 0,
            rope_theta: 10000.0,
        };
        let module = build_model_ir(&config, &[]);
        let matmul_count = module
            .nodes
            .iter()
            .filter(|n| matches!(n.op, Op::MatMul(_)))
            .count();
        // Each layer: Q, K, V, scores, attn_out, O, gate, up, down = 9 matmuls
        // Plus: lm_head = 1
        // Total = 3 * 9 + 1 = 28
        assert_eq!(matmul_count, 28);
    }
}
