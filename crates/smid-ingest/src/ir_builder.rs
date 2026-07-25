//! Build Smid IR for decoder-only transformer checkpoints.

use smid_ir::{
    ir::{IrModule, Node, NodeId},
    ops::{
        Attention, DType, Elementwise, ElementwiseExpr, Gather, MatMul, Norm, Op, Reduce, ReduceOp,
        RotaryPositionEmbedding,
    },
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
    /// Decoder architecture family.
    pub architecture: Architecture,
    /// Number of tokenizer vocabulary entries.
    pub vocab_size: u32,
    /// Width of the model residual stream.
    pub hidden_size: u32,
    /// Number of decoder transformer layers.
    pub num_layers: u32,
    /// Number of query attention heads.
    pub num_heads: u32,
    /// Number of key/value attention heads.
    pub num_kv_heads: u32,
    /// Width of the gated MLP projection.
    pub intermediate_size: u32,
    /// Maximum sequence length declared by the checkpoint.
    pub max_position_embeddings: u32,
    /// Epsilon used by RMS normalization.
    pub rms_norm_eps: f32,
    /// Mistral: sliding window attention size (0 = full attention).
    pub sliding_window: u32,
    /// Qwen: RoPE theta base.
    pub rope_theta: f32,
    /// When true, the LM head shares weights with the token embedding
    /// table (Llama-3 doesn't, SmolLM2/Phi/Gemma do). At weight-load
    /// time the IR builder rewrites the LM-head MatMul to point at
    /// `model.embed_tokens.weight` rather than the absent
    /// `lm_head.weight`.
    pub tie_word_embeddings: bool,
}

impl ModelConfig {
    /// Infer config from checkpoint metadata and optional config.json.
    pub fn from_meta(
        metas: &[TensorMeta],
        config_json: Option<&serde_json::Value>,
    ) -> Option<Self> {
        let embed = metas
            .iter()
            .find(|m| m.name.contains("embed_tokens.weight"))?;
        let hidden_size = embed.shape.last().copied()?;
        let vocab_size = embed.shape.first().copied()?;

        // `intermediate_size` is the MLP expansion dim — not anything you
        // can read off `lm_head` (whose shape is `(vocab_size,
        // hidden_size)`). Prefer config.json's `intermediate_size`; if
        // absent, infer from any `mlp.gate_proj.weight` (rows). Final
        // fallback is `hidden_size`, which keeps backward compat for the
        // most degenerate cases.
        let intermediate_size = if let Some(n) = config_json
            .and_then(|c| c.get("intermediate_size"))
            .and_then(|v| v.as_u64())
        {
            n as u32
        } else if let Some(gate) = metas
            .iter()
            .find(|m| m.name.contains("mlp.gate_proj.weight"))
        {
            gate.shape.first().copied().unwrap_or(hidden_size)
        } else {
            hidden_size
        };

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
        // Prefer config.json's num_attention_heads when present — it's
        // authoritative. Falls back to shape-division for legacy
        // checkpoints that ship without a config.json.
        let num_heads = if let Some(n) = config_json
            .and_then(|c| c.get("num_attention_heads"))
            .and_then(|v| v.as_u64())
        {
            n as u32
        } else if q_proj.shape.len() >= 2 {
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

        // If config.json doesn't declare `tie_word_embeddings`, fall back
        // to "does `lm_head.weight` exist as a distinct tensor in the
        // checkpoint?". Models that ship without a config.json but with
        // an explicit lm_head tensor (older Llama checkpoints) take the
        // untied path.
        let tie_word_embeddings = config_json
            .and_then(|c| c.get("tie_word_embeddings"))
            .and_then(|v| v.as_bool())
            .unwrap_or_else(|| !metas.iter().any(|m| m.name.contains("lm_head.weight")));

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
            tie_word_embeddings,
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
            gamma_name: Some("model.norm.weight".into()),
        }),
        vec![current],
        vec![norm_out],
    );

    // LM head. When the checkpoint ties input/output embeddings, the
    // lm_head matmul reads `model.embed_tokens.weight` — there is no
    // distinct `lm_head.weight` tensor to load.
    let lm_head_weight = if config.tie_word_embeddings {
        "model.embed_tokens.weight"
    } else {
        "lm_head.weight"
    };
    let logits = make_tensor();
    make_node(
        Op::MatMul(MatMul {
            m: 1,
            n: config.vocab_size,
            k: config.hidden_size,
            a_dtype: DType::F32,
            b_dtype: DType::F32,
            c_dtype: DType::F32,
            b_is_weight: true,
            weight_name: Some(lm_head_weight.into()),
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
            gamma_name: Some(format!("model.layers.{}.input_layernorm.weight", layer)),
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
            a_dtype: DType::F32,
            b_dtype: DType::F32,
            c_dtype: DType::F32,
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
            a_dtype: DType::F32,
            b_dtype: DType::F32,
            c_dtype: DType::F32,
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
            a_dtype: DType::F32,
            b_dtype: DType::F32,
            c_dtype: DType::F32,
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

    // Multi-head attention with the per-request KV cache. This single
    // op replaces the previous (MatMul scores, Softmax, MatMul attn)
    // triple — that triple was computing head-to-head similarity, not
    // real attention, because it treated Q as `(num_heads, head_dim)`
    // and K as `(num_kv_heads, head_dim)` and produced a
    // `(num_heads, num_kv_heads)` score matrix. The runtime now handles
    // attention internally: appends the current step's K,V to the
    // layer cache, computes per-head Q · K_history^T / sqrt(head_dim),
    // softmaxes over the sequence axis, and multiplies by V_history.
    let attn_out = make_tensor();
    make_node(
        Op::Attention(Attention {
            num_heads: config.num_heads,
            num_kv_heads: config.num_kv_heads,
            head_dim,
            cache_id: layer,
            // Mistral applies the configured local window uniformly. Other
            // families either use full attention or need a richer per-layer
            // policy (for example Gemma 2 alternates local/global layers).
            window_size: if config.architecture == Architecture::Mistral {
                config.sliding_window
            } else {
                0
            },
        }),
        vec![q_rope, k_rope, v_out],
        vec![attn_out],
    );

    // O projection
    let o_out = make_tensor();
    make_node(
        Op::MatMul(MatMul {
            m: 1,
            n: config.hidden_size,
            k: config.hidden_size,
            a_dtype: DType::F32,
            b_dtype: DType::F32,
            c_dtype: DType::F32,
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
            gamma_name: Some(format!(
                "model.layers.{}.post_attention_layernorm.weight",
                layer
            )),
        }),
        vec![res1],
        vec![norm2_out],
    );

    // MLP block: architecture-specific.
    let down = build_mlp_block(config, layer, make_tensor, make_node, norm2_out);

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
                    a_dtype: DType::F32,
                    b_dtype: DType::F32,
                    c_dtype: DType::F32,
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
                    a_dtype: DType::F32,
                    b_dtype: DType::F32,
                    c_dtype: DType::F32,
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
                    a_dtype: DType::F32,
                    b_dtype: DType::F32,
                    c_dtype: DType::F32,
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
                    a_dtype: DType::F32,
                    b_dtype: DType::F32,
                    c_dtype: DType::F32,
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
                    a_dtype: DType::F32,
                    b_dtype: DType::F32,
                    c_dtype: DType::F32,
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
            tie_word_embeddings: false,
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
            tie_word_embeddings: false,
        };
        let module = build_model_ir(&config, &[]);
        let matmul_count = module
            .nodes
            .iter()
            .filter(|n| matches!(n.op, Op::MatMul(_)))
            .count();
        // Each layer: Q, K, V, O, gate, up, down = 7 matmuls (the
        // scores/attn_out triple collapsed into a single
        // `Op::Attention` op when the KV cache landed).
        // Plus: lm_head = 1.
        // Total = 3 * 7 + 1 = 22.
        assert_eq!(matmul_count, 22);
        let attn_count = module
            .nodes
            .iter()
            .filter(|n| matches!(n.op, Op::Attention(_)))
            .count();
        assert_eq!(attn_count, 3);
    }

    fn minimal_metas() -> Vec<TensorMeta> {
        vec![
            mock_meta("model.embed_tokens.weight", vec![1000, 64]),
            mock_meta("model.layers.0.self_attn.q_proj.weight", vec![64, 64]),
            mock_meta("model.layers.0.mlp.gate_proj.weight", vec![128, 64]),
            mock_meta("lm_head.weight", vec![1000, 64]),
        ]
    }

    /// `model_type` strings in config.json must route to the right
    /// `Architecture` enum variant. Smoke-tests every supported family so
    /// a future rename can't silently drop one.
    #[test]
    fn architecture_routes_from_model_type() {
        let metas = minimal_metas();
        for (model_type, want) in [
            ("llama", Architecture::Llama),
            ("mistral", Architecture::Mistral),
            ("mixtral", Architecture::Mistral),
            ("qwen2", Architecture::Qwen),
            ("qwen2_5", Architecture::Qwen),
            ("phi", Architecture::Phi),
            ("phi3", Architecture::Phi),
            ("gemma", Architecture::Gemma),
            ("gemma2", Architecture::Gemma),
            ("deepseek", Architecture::DeepSeek),
        ] {
            let cfg_json = serde_json::json!({
                "model_type": model_type,
                "intermediate_size": 128,
                "num_attention_heads": 4,
            });
            let config = ModelConfig::from_meta(&metas, Some(&cfg_json))
                .unwrap_or_else(|| panic!("from_meta failed for {model_type}"));
            assert_eq!(
                config.architecture, want,
                "model_type={model_type} got {:?}",
                config.architecture
            );
        }
    }

    /// Unknown `model_type` (or no config.json) falls back to Llama.
    #[test]
    fn architecture_falls_back_to_llama() {
        let metas = minimal_metas();
        let config = ModelConfig::from_meta(&metas, None).unwrap();
        assert_eq!(config.architecture, Architecture::Llama);

        let cfg_json = serde_json::json!({"model_type": "nonsense"});
        let config = ModelConfig::from_meta(&metas, Some(&cfg_json)).unwrap();
        assert_eq!(config.architecture, Architecture::Llama);
    }

    /// `intermediate_size` must come from config.json when present, not
    /// from `lm_head.shape[0]` (which is actually `vocab_size`). Regression
    /// for the bug where vocab_size=256 and intermediate_size=128 produced
    /// a "data length 8192 does not match shape 64×256" at compile time.
    #[test]
    fn intermediate_size_prefers_config_over_lm_head() {
        let metas = minimal_metas();
        let cfg_json = serde_json::json!({
            "intermediate_size": 128,
            "num_attention_heads": 4,
        });
        let config = ModelConfig::from_meta(&metas, Some(&cfg_json)).unwrap();
        assert_eq!(config.intermediate_size, 128);
        assert_eq!(config.vocab_size, 1000);
    }

    /// When config.json is silent, fall back to the `gate_proj` weight
    /// shape (rows = intermediate_size). Covers checkpoints that ship
    /// without a config.json.
    #[test]
    fn intermediate_size_infers_from_gate_proj() {
        let metas = minimal_metas();
        let config = ModelConfig::from_meta(&metas, None).unwrap();
        assert_eq!(config.intermediate_size, 128);
    }

    /// Phi's MLP block diverges (fc1/fc2 instead of gate/up/down). Make
    /// sure `build_model_ir` actually emits the Phi variant when the
    /// architecture says so.
    #[test]
    fn phi_emits_fc1_fc2_mlp() {
        let config = ModelConfig {
            architecture: Architecture::Phi,
            vocab_size: 100,
            hidden_size: 32,
            num_layers: 1,
            num_heads: 4,
            num_kv_heads: 4,
            intermediate_size: 64,
            max_position_embeddings: 128,
            rms_norm_eps: 1e-5,
            sliding_window: 0,
            rope_theta: 10000.0,
            tie_word_embeddings: false,
        };
        let module = build_model_ir(&config, &[]);
        module.validate_ssa().unwrap();
        let names: Vec<String> = module
            .nodes
            .iter()
            .filter_map(|n| match &n.op {
                Op::MatMul(m) => m.weight_name.clone(),
                _ => None,
            })
            .collect();
        assert!(
            names.iter().any(|n| n.ends_with("mlp.fc1.weight")),
            "expected fc1 in phi IR, got {:?}",
            names
        );
        assert!(
            names.iter().any(|n| n.ends_with("mlp.fc2.weight")),
            "expected fc2 in phi IR, got {:?}",
            names
        );
        assert!(
            !names.iter().any(|n| n.ends_with("mlp.gate_proj.weight")),
            "phi IR must not emit gate_proj, got {:?}",
            names
        );
    }

    /// Llama / Mistral / Qwen / Gemma share the gated MLP path. Verify
    /// each emits gate_proj + up_proj + down_proj.
    #[test]
    fn gated_archs_emit_gate_up_down() {
        for arch in [
            Architecture::Llama,
            Architecture::Mistral,
            Architecture::Qwen,
            Architecture::Gemma,
        ] {
            let config = ModelConfig {
                architecture: arch,
                vocab_size: 100,
                hidden_size: 32,
                num_layers: 1,
                num_heads: 4,
                num_kv_heads: 4,
                intermediate_size: 64,
                max_position_embeddings: 128,
                rms_norm_eps: 1e-5,
                sliding_window: 0,
                rope_theta: 10000.0,
                tie_word_embeddings: false,
            };
            let module = build_model_ir(&config, &[]);
            module.validate_ssa().unwrap();
            let names: Vec<String> = module
                .nodes
                .iter()
                .filter_map(|n| match &n.op {
                    Op::MatMul(m) => m.weight_name.clone(),
                    _ => None,
                })
                .collect();
            for needle in [
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
            ] {
                assert!(
                    names.iter().any(|n| n.ends_with(needle)),
                    "{:?}: expected {} in IR, got {:?}",
                    arch,
                    needle,
                    names
                );
            }
        }
    }

    /// SmolLM2/Phi/Gemma checkpoints tie the LM head to the embedding
    /// table — there is no `lm_head.weight` tensor. The IR's LM-head
    /// matmul must then read `model.embed_tokens.weight`.
    #[test]
    fn tied_lm_head_reads_embed_tokens() {
        let cfg_tied = ModelConfig {
            architecture: Architecture::Llama,
            vocab_size: 100,
            hidden_size: 32,
            num_layers: 1,
            num_heads: 4,
            num_kv_heads: 4,
            intermediate_size: 64,
            max_position_embeddings: 128,
            rms_norm_eps: 1e-5,
            sliding_window: 0,
            rope_theta: 10000.0,
            tie_word_embeddings: true,
        };
        let module = build_model_ir(&cfg_tied, &[]);
        let lm_head_weight = module
            .nodes
            .iter()
            .rev()
            .find_map(|n| match &n.op {
                Op::MatMul(m) if m.n == cfg_tied.vocab_size => m.weight_name.clone(),
                _ => None,
            })
            .expect("expected an LM-head MatMul");
        assert_eq!(lm_head_weight, "model.embed_tokens.weight");

        let mut cfg_untied = cfg_tied.clone();
        cfg_untied.tie_word_embeddings = false;
        let module = build_model_ir(&cfg_untied, &[]);
        let lm_head_weight = module
            .nodes
            .iter()
            .rev()
            .find_map(|n| match &n.op {
                Op::MatMul(m) if m.n == cfg_untied.vocab_size => m.weight_name.clone(),
                _ => None,
            })
            .expect("expected an LM-head MatMul");
        assert_eq!(lm_head_weight, "lm_head.weight");
    }

    /// `tie_word_embeddings` defaults to "missing lm_head.weight" when
    /// config.json doesn't say. Belt-and-braces for older checkpoints.
    #[test]
    fn tie_default_inferred_from_metas() {
        let metas_untied = vec![
            mock_meta("model.embed_tokens.weight", vec![100, 32]),
            mock_meta("model.layers.0.self_attn.q_proj.weight", vec![32, 32]),
            mock_meta("model.layers.0.mlp.gate_proj.weight", vec![64, 32]),
            mock_meta("lm_head.weight", vec![100, 32]),
        ];
        let cfg = ModelConfig::from_meta(&metas_untied, None).unwrap();
        assert!(!cfg.tie_word_embeddings);

        let metas_tied = vec![
            mock_meta("model.embed_tokens.weight", vec![100, 32]),
            mock_meta("model.layers.0.self_attn.q_proj.weight", vec![32, 32]),
            mock_meta("model.layers.0.mlp.gate_proj.weight", vec![64, 32]),
        ];
        let cfg = ModelConfig::from_meta(&metas_tied, None).unwrap();
        assert!(cfg.tie_word_embeddings);
    }

    /// GQA (`num_kv_heads < num_heads`, as in Mistral / Llama-3 / Qwen2)
    /// should produce K/V projections sized to `num_kv_heads * head_dim`,
    /// not `num_heads * head_dim`. The compile path relies on this for
    /// the K/V weight shape match.
    #[test]
    fn gqa_kv_projection_uses_kv_heads() {
        let config = ModelConfig {
            architecture: Architecture::Mistral,
            vocab_size: 100,
            hidden_size: 64,
            num_layers: 1,
            num_heads: 8,
            num_kv_heads: 2,
            intermediate_size: 128,
            max_position_embeddings: 128,
            rms_norm_eps: 1e-5,
            sliding_window: 4096,
            rope_theta: 10000.0,
            tie_word_embeddings: false,
        };
        let head_dim = config.hidden_size / config.num_heads;
        let kv_dim = config.num_kv_heads * head_dim;
        let module = build_model_ir(&config, &[]);
        let kv: Vec<&MatMul> = module
            .nodes
            .iter()
            .filter_map(|n| match &n.op {
                Op::MatMul(m) => m
                    .weight_name
                    .as_deref()
                    .filter(|s| s.contains("k_proj.weight") || s.contains("v_proj.weight"))
                    .map(|_| m),
                _ => None,
            })
            .collect();
        assert!(!kv.is_empty(), "no K/V projections found");
        for m in &kv {
            assert_eq!(
                m.n, kv_dim,
                "K/V projection should be sized to kv_dim={}, got {}",
                kv_dim, m.n
            );
        }
        let attention = module
            .nodes
            .iter()
            .find_map(|node| match &node.op {
                Op::Attention(attention) => Some(attention),
                _ => None,
            })
            .expect("attention op");
        assert_eq!(
            attention.window_size, 4096,
            "Mistral must carry its local-attention window into executable IR"
        );
    }

    #[test]
    fn llama_does_not_inherit_sliding_window_config() {
        let config = ModelConfig {
            architecture: Architecture::Llama,
            vocab_size: 100,
            hidden_size: 64,
            num_layers: 1,
            num_heads: 8,
            num_kv_heads: 2,
            intermediate_size: 128,
            max_position_embeddings: 128,
            rms_norm_eps: 1e-5,
            sliding_window: 4096,
            rope_theta: 10000.0,
            tie_word_embeddings: false,
        };
        let module = build_model_ir(&config, &[]);
        let attention = module
            .nodes
            .iter()
            .find_map(|node| match &node.op {
                Op::Attention(attention) => Some(attention),
                _ => None,
            })
            .expect("attention op");
        assert_eq!(attention.window_size, 0);
    }
}
