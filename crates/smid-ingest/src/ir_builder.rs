//! Build Smid IR for a Llama-style transformer from checkpoint metadata.

use std::collections::HashMap;

use smid_ir::{
    ir::{IrModule, Node, NodeId},
    ops::{
        DType, Elementwise, ElementwiseExpr, Gather, MatMul, Norm, Op, Reduce, ReduceOp, Sample,
        Softmax,
    },
    types::TensorType,
    weights::WeightRef,
    TensorId,
};

use crate::checkpoint::TensorMeta;

/// Configuration for a Llama-style model.
#[derive(Debug, Clone)]
pub struct LlamaConfig {
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub num_layers: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub intermediate_size: u32,
    pub max_position_embeddings: u32,
    pub rms_norm_eps: f32,
}

impl LlamaConfig {
    /// Infer config from checkpoint metadata.
    pub fn from_meta(metas: &[TensorMeta]) -> Option<Self> {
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

        // Infer num_heads from q_proj shape: [num_heads * head_dim, hidden_size]
        let q_proj = metas
            .iter()
            .find(|m| m.name.contains("self_attn.q_proj.weight"))?;
        let num_heads = if q_proj.shape.len() >= 2 {
            q_proj.shape[0] / hidden_size
        } else {
            32
        };

        Some(LlamaConfig {
            vocab_size,
            hidden_size,
            num_layers,
            num_heads,
            num_kv_heads: num_heads, // assume GQA not used for simplicity
            intermediate_size,
            max_position_embeddings: 8192,
            rms_norm_eps: 1e-5,
        })
    }
}

/// Build a simplified Llama IR module.
pub fn build_llama_ir(config: &LlamaConfig, _metas: &[TensorMeta]) -> IrModule {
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
    config: &LlamaConfig,
    _layer: u32,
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
        }),
        vec![norm1_out],
        vec![v_out],
    );

    // Attention scores: Q @ K^T (simplified as a single matmul)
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
        }),
        vec![q_out, k_out],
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

    // Gate projection
    let gate = make_tensor();
    make_node(
        Op::MatMul(MatMul {
            m: 1,
            n: config.intermediate_size,
            k: config.hidden_size,
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            c_dtype: DType::F16,
            b_is_weight: true,
        }),
        vec![norm2_out],
        vec![gate],
    );

    // SiLU activation
    let gate_act = make_tensor();
    make_node(
        Op::Elementwise(Elementwise {
            expr: ElementwiseExpr::Silu,
        }),
        vec![gate],
        vec![gate_act],
    );

    // Up projection
    let up = make_tensor();
    make_node(
        Op::MatMul(MatMul {
            m: 1,
            n: config.intermediate_size,
            k: config.hidden_size,
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            c_dtype: DType::F16,
            b_is_weight: true,
        }),
        vec![norm2_out],
        vec![up],
    );

    // Elementwise multiply: gate_act * up
    let mlp_mid = make_tensor();
    make_node(
        Op::Elementwise(Elementwise {
            expr: ElementwiseExpr::Mul,
        }),
        vec![gate_act, up],
        vec![mlp_mid],
    );

    // Down projection
    let down = make_tensor();
    make_node(
        Op::MatMul(MatMul {
            m: 1,
            n: config.hidden_size,
            k: config.intermediate_size,
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            c_dtype: DType::F16,
            b_is_weight: true,
        }),
        vec![mlp_mid],
        vec![down],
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
        let config = LlamaConfig::from_meta(&metas).unwrap();
        assert_eq!(config.vocab_size, 32000);
        assert_eq!(config.hidden_size, 4096);
        assert_eq!(config.num_layers, 2);
        assert_eq!(config.num_heads, 1); // 4096 / 4096 = 1
    }

    #[test]
    fn build_llama_ir_validates() {
        let config = LlamaConfig {
            vocab_size: 100,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 4,
            intermediate_size: 64,
            max_position_embeddings: 128,
            rms_norm_eps: 1e-5,
        };
        let module = build_llama_ir(&config, &[]);
        module.validate_ssa().unwrap();
        assert!(!module.nodes.is_empty());
    }

    #[test]
    fn layer_count_matches_config() {
        let config = LlamaConfig {
            vocab_size: 100,
            hidden_size: 32,
            num_layers: 3,
            num_heads: 4,
            num_kv_heads: 4,
            intermediate_size: 64,
            max_position_embeddings: 128,
            rms_norm_eps: 1e-5,
        };
        let module = build_llama_ir(&config, &[]);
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
