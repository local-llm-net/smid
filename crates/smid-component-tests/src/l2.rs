//! L2 per-op fingerprint: run an engine through `run_module_with_observer`,
//! capture every intermediate, build a [`smid_eval::ModuleFingerprint`].
//!
//! The triage flow:
//!
//! 1. Capture an exact-fp16 reference fingerprint once and stash it in the
//!    `.smid` binary (or in object storage keyed by `module_hash`).
//! 2. After a code change, recapture on the same inputs.
//! 3. `first_divergence` returns the first node whose output disagrees,
//!    pinpointing the broken component without re-running L3/L4.

use std::collections::{HashMap, HashSet};

use anyhow::Result;
use smid_codegen_cuda::fusion::fuse_module;
use smid_eval::fingerprint::{ModuleFingerprint, NodeFingerprint};
use smid_ir::{
    ir::{Node, NodeId},
    ops::{
        Attention, BiasAdd, DType, Elementwise, ElementwiseExpr, Gather, Llama3RopeScaling, MatMul,
        Norm, Op, Reduce, ReduceOp, RopeScaling, RotaryPositionEmbedding, Softmax,
    },
    IrModule, TensorId,
};
use smid_runtime::engine::{Engine, ExecutionTarget, RequestKvCache};

/// Run the engine and produce a per-node fingerprint.
///
/// `module_hash` should be the canonical hash of the module shape — pass
/// `blake3::hash(serialized_ir_bytes)` from the caller. Mismatched
/// module hashes guarantee the diff reports `ModuleShapeMismatch`.
pub fn capture(
    engine: &Engine,
    inputs: &HashMap<TensorId, Vec<f32>>,
    module_hash: impl Into<String>,
) -> Result<ModuleFingerprint> {
    capture_at_position(engine, inputs, module_hash, 0)
}

fn capture_at_position(
    engine: &Engine,
    inputs: &HashMap<TensorId, Vec<f32>>,
    module_hash: impl Into<String>,
    position: u32,
) -> Result<ModuleFingerprint> {
    let dev = engine.cuda_dev();
    capture_with_at_position(engine, inputs, module_hash, position, |out| {
        out.host_vec(dev.as_ref())
    })
}

#[cfg(test)]
fn capture_with<F>(
    engine: &Engine,
    inputs: &HashMap<TensorId, Vec<f32>>,
    module_hash: impl Into<String>,
    read_output: F,
) -> Result<ModuleFingerprint>
where
    F: FnMut(&smid_runtime::engine::Activation) -> Result<Vec<f32>>,
{
    capture_with_at_position(engine, inputs, module_hash, 0, read_output)
}

fn capture_with_at_position<F>(
    engine: &Engine,
    inputs: &HashMap<TensorId, Vec<f32>>,
    module_hash: impl Into<String>,
    position: u32,
    mut read_output: F,
) -> Result<ModuleFingerprint>
where
    F: FnMut(&smid_runtime::engine::Activation) -> Result<Vec<f32>>,
{
    let mut fp = ModuleFingerprint::new(module_hash);
    // The observer receives `&Activation` (host or device). The flag-off
    // L2 path keeps every activation host-resident, so `host_vec` is a
    // cheap clone with no device touch; on a GPU box with
    // `SMID_DEVICE_ACTIVATIONS=1` it dtohs once per node for hashing.
    let mut capture_error = None;
    let mut cache = RequestKvCache::new();
    engine.run_module_with_observer_and_kv_cache(
        inputs,
        &engine.weights.clone(),
        position,
        &mut cache,
        |node_id, op_kind, out| {
            if capture_error.is_some() {
                return;
            }
            match read_output(out) {
                Ok(bytes) => fp.push(NodeFingerprint::from_output(node_id.0, op_kind, &bytes)),
                Err(error) => {
                    capture_error = Some(
                        error.context(format!("capture output for {op_kind} node {}", node_id.0)),
                    );
                }
            }
        },
    )?;
    if let Some(error) = capture_error {
        return Err(error);
    }
    Ok(fp)
}

/// Convenience: blake3 a module's serialized bytes for the module-hash field.
pub fn module_hash(module: &IrModule) -> String {
    match smid_ir::archive::serialize(module) {
        Ok(bytes) => blake3::hash(&bytes).to_hex().to_string(),
        Err(_) => "unknown".into(),
    }
}

/// One L2 case: a small module + its weights + the inputs to feed it.
/// The verifier captures fingerprints under the CPU reference engine
/// and the real (auto-detected) engine, then asks for `first_divergence`.
#[derive(Debug, Clone)]
pub struct ModuleCase {
    /// Logical case name for tracing.
    pub name: String,
    /// IR module to execute.
    pub module: IrModule,
    /// Weight tensors keyed by `weight_name`.
    pub weights: HashMap<String, Vec<f32>>,
    /// Input tensors keyed by `TensorId`.
    pub inputs: HashMap<TensorId, Vec<f32>>,
    /// Autoregressive position used by RoPE and attention for this case.
    pub position: u32,
}

impl ModuleCase {
    /// Deterministic Softmax case: input → Softmax(dim=0) → output.
    /// Vector shape `n`. Common in attention scoring; exercises the
    /// softmax emitter (`emit_softmax_kernel`).
    pub fn softmax_f32(n: usize, seed: u64) -> Self {
        let mut rng = fastrand::Rng::with_seed(seed);
        let a: Vec<f32> = (0..n).map(|_| (rng.f32() - 0.5) * 4.0).collect();
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1)],
            nodes: vec![Node {
                id: NodeId(0),
                // `Softmax::dim` is the normalized row width, not an axis
                // index. This single-row case therefore normalizes all `n`
                // elements. A zero width happens to take the CPU fallback's
                // whole-tensor branch but launches no CUDA softmax work.
                op: Op::Softmax(Softmax { dim: n as u32 }),
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
            }],
        };
        let mut inputs = HashMap::new();
        inputs.insert(TensorId(0), a);
        Self {
            name: format!("softmax-f32-{n}-seed{seed}"),
            module,
            weights: HashMap::new(),
            inputs,
            position: 0,
        }
    }

    /// Deterministic RMSNorm-style case: input → Norm([n], no gamma, no
    /// beta) → output. Vector shape `n`. Exercises `emit_norm_kernel`.
    pub fn rms_norm_f32(n: usize, seed: u64) -> Self {
        let mut rng = fastrand::Rng::with_seed(seed);
        let a: Vec<f32> = (0..n).map(|_| (rng.f32() - 0.5) * 2.0).collect();
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::Norm(Norm {
                    normalized_shape: vec![n as u32],
                    has_gamma: false,
                    has_beta: false,
                    gamma_name: None,
                    epsilon: 1e-5,
                    gamma_offset: 0.0,
                }),
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
            }],
        };
        let mut inputs = HashMap::new();
        inputs.insert(TensorId(0), a);
        Self {
            name: format!("rmsnorm-f32-{n}-seed{seed}"),
            module,
            weights: HashMap::new(),
            inputs,
            position: 0,
        }
    }

    /// Deterministic Elementwise case: input → Silu → output. Vector
    /// shape `n`. Exercises `emit_elementwise_kernel`.
    pub fn silu_f32(n: usize, seed: u64) -> Self {
        let mut rng = fastrand::Rng::with_seed(seed);
        let a: Vec<f32> = (0..n).map(|_| (rng.f32() - 0.5) * 4.0).collect();
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::Elementwise(Elementwise {
                    expr: ElementwiseExpr::Silu,
                }),
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
            }],
        };
        let mut inputs = HashMap::new();
        inputs.insert(TensorId(0), a);
        Self {
            name: format!("silu-f32-{n}-seed{seed}"),
            module,
            weights: HashMap::new(),
            inputs,
            position: 0,
        }
    }

    /// Deterministic Reduce case: input vector → Reduce(Sum, dim=0) → output.
    /// Exercises `emit_reduce_kernel`.
    pub fn reduce_sum_f32(n: usize, seed: u64) -> Self {
        let mut rng = fastrand::Rng::with_seed(seed);
        let a: Vec<f32> = (0..n).map(|_| (rng.f32() - 0.5) * 2.0).collect();
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::Reduce(Reduce {
                    dim: 0,
                    op: ReduceOp::Sum,
                }),
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
            }],
        };
        let mut inputs = HashMap::new();
        inputs.insert(TensorId(0), a);
        Self {
            name: format!("reduce-sum-f32-{n}-seed{seed}"),
            module,
            weights: HashMap::new(),
            inputs,
            position: 0,
        }
    }

    /// Deterministic Gather case: indices into a tiny embedding table.
    /// Exercises `emit_gather_kernel`. Vocab=32, embedding_dim=8.
    pub fn gather_f32(n_lookup: usize, seed: u64) -> Self {
        let vocab_size = 32u32;
        let embedding_dim = 8u32;
        let mut rng = fastrand::Rng::with_seed(seed);
        // Inputs: vocab_size × embedding_dim "table" (TensorId 0) and
        // n_lookup indices (TensorId 1). The gather op signature in
        // smid_ir takes inputs[0]=indices, inputs[1]=table.
        let table: Vec<f32> = (0..(vocab_size as usize * embedding_dim as usize))
            .map(|_| (rng.f32() - 0.5) * 2.0)
            .collect();
        let indices: Vec<f32> = (0..n_lookup)
            .map(|_| (rng.u32(0..vocab_size)) as f32)
            .collect();
        let module = IrModule {
            inputs: vec![TensorId(0), TensorId(1)],
            outputs: vec![TensorId(2)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::Gather(Gather {
                    vocab_size,
                    embedding_dim,
                }),
                inputs: vec![TensorId(0), TensorId(1)],
                outputs: vec![TensorId(2)],
            }],
        };
        let mut inputs = HashMap::new();
        inputs.insert(TensorId(0), indices);
        inputs.insert(TensorId(1), table);
        Self {
            name: format!("gather-f32-{n_lookup}-seed{seed}"),
            module,
            weights: HashMap::new(),
            inputs,
            position: 0,
        }
    }

    /// Deterministic RoPE case: one head, head_dim=8, applied to a
    /// length-`seq_len` input. Exercises `emit_rope_kernel`.
    pub fn rope_f32(seq_len: usize, seed: u64) -> Self {
        let num_heads = 1u32;
        let head_dim = 8u32;
        let mut rng = fastrand::Rng::with_seed(seed);
        let a: Vec<f32> = (0..seq_len * head_dim as usize)
            .map(|_| (rng.f32() - 0.5) * 2.0)
            .collect();
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::RotaryPositionEmbedding(RotaryPositionEmbedding {
                    num_heads,
                    head_dim,
                    rope_theta: 10000.0,
                    max_position_embeddings: 4096,
                    scaling: smid_ir::ops::RopeScaling::None,
                }),
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
            }],
        };
        let mut inputs = HashMap::new();
        inputs.insert(TensorId(0), a);
        Self {
            name: format!("rope-f32-{seq_len}-seed{seed}"),
            module,
            weights: HashMap::new(),
            inputs,
            position: 0,
        }
    }

    /// Gemma 3 global-attention Q/K preparation:
    /// `(Q, K) → per-head RMSNorm(gamma) → factor-8 linear RoPE`.
    ///
    /// This four-node graph exercises device-resident weighted Norm→RoPE
    /// composition for asymmetric GQA heads, rather than validating either
    /// kernel in isolation. Shapes mirror Gemma 3's two-Q-head/one-KV-head
    /// relationship at a compact head dimension.
    pub fn gemma3_qk_norm_linear_rope_f32(seq_len: usize, seed: u64) -> Self {
        let num_q_heads = 2u32;
        let num_kv_heads = 1u32;
        let head_dim = 8u32;
        let mut rng = fastrand::Rng::with_seed(seed);
        let q: Vec<f32> = (0..seq_len * (num_q_heads * head_dim) as usize)
            .map(|_| (rng.f32() - 0.5) * 2.0)
            .collect();
        let k: Vec<f32> = (0..seq_len * (num_kv_heads * head_dim) as usize)
            .map(|_| (rng.f32() - 0.5) * 2.0)
            .collect();
        let q_gamma: Vec<f32> = (0..head_dim).map(|_| 0.75 + rng.f32() * 0.5).collect();
        let k_gamma: Vec<f32> = (0..head_dim).map(|_| 0.75 + rng.f32() * 0.5).collect();
        let norm = |id, input, output, gamma_name: &str| Node {
            id: NodeId(id),
            op: Op::Norm(Norm {
                normalized_shape: vec![head_dim],
                has_gamma: true,
                has_beta: false,
                gamma_name: Some(gamma_name.into()),
                epsilon: 1e-6,
                gamma_offset: 0.0,
            }),
            inputs: vec![TensorId(input)],
            outputs: vec![TensorId(output)],
        };
        let rope = |id, input, output, num_heads| Node {
            id: NodeId(id),
            op: Op::RotaryPositionEmbedding(RotaryPositionEmbedding {
                num_heads,
                head_dim,
                rope_theta: 1_000_000.0,
                max_position_embeddings: 131_072,
                scaling: smid_ir::ops::RopeScaling::Linear(smid_ir::ops::LinearRopeScaling {
                    factor: 8.0,
                }),
            }),
            inputs: vec![TensorId(input)],
            outputs: vec![TensorId(output)],
        };
        let module = IrModule {
            inputs: vec![TensorId(0), TensorId(1)],
            outputs: vec![TensorId(4), TensorId(5)],
            nodes: vec![
                norm(0, 0, 2, "q_norm.weight"),
                norm(1, 1, 3, "k_norm.weight"),
                rope(2, 2, 4, num_q_heads),
                rope(3, 3, 5, num_kv_heads),
            ],
        };
        let weights = HashMap::from([
            ("q_norm.weight".to_owned(), q_gamma),
            ("k_norm.weight".to_owned(), k_gamma),
        ]);
        let inputs = HashMap::from([(TensorId(0), q), (TensorId(1), k)]);
        Self {
            name: format!("gemma3-qk-norm-linear-rope-f32-seq{seq_len}-seed{seed}"),
            module,
            weights,
            inputs,
            position: 0,
        }
    }

    fn compact_gqa_rope_attention_f32(
        family: &str,
        rope_theta: f32,
        max_position_embeddings: u32,
        scaling: RopeScaling,
        window_size: u32,
        position: u32,
        seed: u64,
    ) -> Self {
        let num_heads = 4u32;
        let num_kv_heads = 2u32;
        let head_dim = 8u32;
        let mut rng = fastrand::Rng::with_seed(seed);
        let q: Vec<f32> = (0..(num_heads * head_dim))
            .map(|_| (rng.f32() - 0.5) * 0.5)
            .collect();
        let k: Vec<f32> = (0..(num_kv_heads * head_dim))
            .map(|_| (rng.f32() - 0.5) * 0.5)
            .collect();
        let v: Vec<f32> = (0..(num_kv_heads * head_dim))
            .map(|_| (rng.f32() - 0.5) * 0.5)
            .collect();
        let rope = |id: u32, input: u32, output: u32, heads: u32| Node {
            id: NodeId(id),
            op: Op::RotaryPositionEmbedding(RotaryPositionEmbedding {
                num_heads: heads,
                head_dim,
                rope_theta,
                max_position_embeddings,
                scaling: scaling.clone(),
            }),
            inputs: vec![TensorId(input)],
            outputs: vec![TensorId(output)],
        };
        let module = IrModule {
            // Tensor 0 is a one-row sentinel: runtime batch inference uses the
            // first module input's length, while Q/K/V carry flattened heads.
            inputs: vec![TensorId(0), TensorId(1), TensorId(2), TensorId(3)],
            outputs: vec![TensorId(6)],
            nodes: vec![
                rope(0, 1, 4, num_heads),
                rope(1, 2, 5, num_kv_heads),
                Node {
                    id: NodeId(2),
                    op: Op::Attention(Attention {
                        num_heads,
                        num_kv_heads,
                        head_dim,
                        cache_id: 0,
                        window_size,
                        score_scale: (head_dim as f32).sqrt().recip(),
                        score_softcap: 0.0,
                    }),
                    inputs: vec![TensorId(4), TensorId(5), TensorId(3)],
                    outputs: vec![TensorId(6)],
                },
            ],
        };
        Self {
            name: format!("{family}-gqa-rope-attention-pos{position}-seed{seed}"),
            module,
            weights: HashMap::new(),
            inputs: HashMap::from([
                (TensorId(0), vec![0.0]),
                (TensorId(1), q),
                (TensorId(2), k),
                (TensorId(3), v),
            ]),
            position,
        }
    }

    /// Llama/Mistral-compatible standard split-half RoPE feeding GQA.
    ///
    /// A non-zero Mistral window keeps the topology representative while the
    /// one-step fingerprint remains deterministic.
    pub fn llama_mistral_standard_rope_gqa_f32(position: u32, seed: u64) -> Self {
        Self::compact_gqa_rope_attention_f32(
            "llama-mistral-standard",
            10_000.0,
            32_768,
            RopeScaling::None,
            4096,
            position,
            seed,
        )
    }

    /// Llama 3.1/3.3 scaled-RoPE GQA. The non-zero position makes the
    /// per-frequency scaling observable inside the fused RoPE-attention tail.
    pub fn llama3_scaled_rope_gqa_f32(position: u32, seed: u64) -> Self {
        Self::compact_gqa_rope_attention_f32(
            "llama3-scaled",
            500_000.0,
            131_072,
            RopeScaling::Llama3(Llama3RopeScaling {
                factors: vec![1.0, 1.5, 4.0, 8.0],
            }),
            0,
            position,
            seed,
        )
    }

    /// Qwen2.5-style learned-bias Q/K/V projections feeding standard RoPE
    /// and GQA attention. Compact dimensions preserve the real nine-node
    /// topology while keeping paid L2 JIT and fingerprint cost small.
    pub fn qwen2_biased_qkv_rope_gqa_f32(position: u32, seed: u64) -> Self {
        let num_heads = 4u32;
        let num_kv_heads = 2u32;
        let head_dim = 8u32;
        let hidden_size = 32u32;
        let q_width = num_heads * head_dim;
        let kv_width = num_kv_heads * head_dim;
        let mut rng = fastrand::Rng::with_seed(seed);
        let hidden: Vec<f32> = (0..hidden_size).map(|_| (rng.f32() - 0.5) * 0.5).collect();
        let random_weight = |rng: &mut fastrand::Rng, n: u32, k: u32| {
            (0..n * k)
                .map(|_| (rng.f32() - 0.5) * 0.125)
                .collect::<Vec<_>>()
        };
        let random_bias = |rng: &mut fastrand::Rng, n: u32| {
            (0..n)
                .map(|_| (rng.f32() - 0.5) * 0.0625)
                .collect::<Vec<_>>()
        };
        let projection = |id: u32, output: u32, width: u32, name: &str| Node {
            id: NodeId(id),
            op: Op::MatMul(MatMul {
                m: 1,
                n: width,
                k: hidden_size,
                a_dtype: DType::F32,
                b_dtype: DType::F32,
                c_dtype: DType::F32,
                b_is_weight: true,
                weight_name: Some(name.into()),
            }),
            inputs: vec![TensorId(7)],
            outputs: vec![TensorId(output)],
        };
        let bias = |id: u32, input: u32, output: u32, width: u32, name: &str| Node {
            id: NodeId(id),
            op: Op::BiasAdd(BiasAdd {
                dim: width,
                bias_name: name.into(),
            }),
            inputs: vec![TensorId(input)],
            outputs: vec![TensorId(output)],
        };
        let rope = |id: u32, input: u32, output: u32, heads: u32| Node {
            id: NodeId(id),
            op: Op::RotaryPositionEmbedding(RotaryPositionEmbedding {
                num_heads: heads,
                head_dim,
                rope_theta: 1_000_000.0,
                max_position_embeddings: 32_768,
                scaling: RopeScaling::None,
            }),
            inputs: vec![TensorId(input)],
            outputs: vec![TensorId(output)],
        };
        let module = IrModule {
            inputs: vec![TensorId(0), TensorId(7)],
            outputs: vec![TensorId(10)],
            nodes: vec![
                projection(0, 1, q_width, "model.layers.0.self_attn.q_proj.weight"),
                bias(1, 1, 4, q_width, "model.layers.0.self_attn.q_proj.bias"),
                projection(2, 2, kv_width, "model.layers.0.self_attn.k_proj.weight"),
                bias(3, 2, 5, kv_width, "model.layers.0.self_attn.k_proj.bias"),
                projection(4, 3, kv_width, "model.layers.0.self_attn.v_proj.weight"),
                bias(5, 3, 6, kv_width, "model.layers.0.self_attn.v_proj.bias"),
                rope(6, 4, 8, num_heads),
                rope(7, 5, 9, num_kv_heads),
                Node {
                    id: NodeId(8),
                    op: Op::Attention(Attention {
                        num_heads,
                        num_kv_heads,
                        head_dim,
                        cache_id: 0,
                        window_size: 0,
                        score_scale: (head_dim as f32).sqrt().recip(),
                        score_softcap: 0.0,
                    }),
                    inputs: vec![TensorId(8), TensorId(9), TensorId(6)],
                    outputs: vec![TensorId(10)],
                },
            ],
        };
        let weights = HashMap::from([
            (
                "model.layers.0.self_attn.q_proj.weight".into(),
                random_weight(&mut rng, q_width, hidden_size),
            ),
            (
                "model.layers.0.self_attn.k_proj.weight".into(),
                random_weight(&mut rng, kv_width, hidden_size),
            ),
            (
                "model.layers.0.self_attn.v_proj.weight".into(),
                random_weight(&mut rng, kv_width, hidden_size),
            ),
            (
                "model.layers.0.self_attn.q_proj.bias".into(),
                random_bias(&mut rng, q_width),
            ),
            (
                "model.layers.0.self_attn.k_proj.bias".into(),
                random_bias(&mut rng, kv_width),
            ),
            (
                "model.layers.0.self_attn.v_proj.bias".into(),
                random_bias(&mut rng, kv_width),
            ),
        ]);
        Self {
            name: format!("qwen2-biased-qkv-rope-gqa-pos{position}-seed{seed}"),
            module,
            weights,
            inputs: HashMap::from([(TensorId(0), vec![0.0]), (TensorId(7), hidden)]),
            position,
        }
    }

    /// Deterministic MatMul → Silu epilogue case: tests the
    /// `(MatMul, Elementwise) => true` fusion rule. Two nodes; fusion
    /// emits ONE `smid_fused_<first>` kernel — so the engine's
    /// per-node `smid_kernel_<id>` lookup would silently fall back
    /// unless either fusion-naming is fixed engine-side or this rule
    /// is also disabled.
    pub fn matmul_silu_f32(n: usize, seed: u64) -> Self {
        let mut rng = fastrand::Rng::with_seed(seed);
        let w: Vec<f32> = (0..n * n).map(|_| (rng.f32() - 0.5) * 2.0).collect();
        let a: Vec<f32> = (0..n).map(|_| (rng.f32() - 0.5) * 2.0).collect();
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2)],
            nodes: vec![
                Node {
                    id: NodeId(0),
                    op: Op::MatMul(MatMul {
                        m: 1,
                        n: n as u32,
                        k: n as u32,
                        a_dtype: DType::F32,
                        b_dtype: DType::F32,
                        c_dtype: DType::F32,
                        b_is_weight: true,
                        weight_name: Some("W".into()),
                    }),
                    inputs: vec![TensorId(0)],
                    outputs: vec![TensorId(1)],
                },
                Node {
                    id: NodeId(1),
                    op: Op::Elementwise(Elementwise {
                        expr: ElementwiseExpr::Silu,
                    }),
                    inputs: vec![TensorId(1)],
                    outputs: vec![TensorId(2)],
                },
            ],
        };
        let mut weights = HashMap::new();
        weights.insert("W".to_string(), w);
        let mut inputs = HashMap::new();
        inputs.insert(TensorId(0), a);
        Self {
            name: format!("matmul-silu-f32-1x{n}x{n}-seed{seed}"),
            module,
            weights,
            inputs,
            position: 0,
        }
    }

    /// Deterministic 2-layer MatMul case: A → MatMul(W0) → MatMul(W1) → C.
    /// All shapes `1 × n × n`. Weights and inputs are seeded for repro.
    pub fn two_layer_matmul_f32(n: usize, seed: u64) -> Self {
        let mut rng = fastrand::Rng::with_seed(seed);
        let w0: Vec<f32> = (0..n * n).map(|_| (rng.f32() - 0.5) * 2.0).collect();
        let w1: Vec<f32> = (0..n * n).map(|_| (rng.f32() - 0.5) * 2.0).collect();
        let a: Vec<f32> = (0..n).map(|_| (rng.f32() - 0.5) * 2.0).collect();
        let mk_matmul = |id: u32, in_id: u32, out_id: u32, wname: &str| Node {
            id: NodeId(id),
            op: Op::MatMul(MatMul {
                m: 1,
                n: n as u32,
                k: n as u32,
                a_dtype: DType::F32,
                b_dtype: DType::F32,
                c_dtype: DType::F32,
                b_is_weight: true,
                weight_name: Some(wname.into()),
            }),
            inputs: vec![TensorId(in_id)],
            outputs: vec![TensorId(out_id)],
        };
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2)],
            nodes: vec![mk_matmul(0, 0, 1, "W0"), mk_matmul(1, 1, 2, "W1")],
        };
        let mut weights = HashMap::new();
        weights.insert("W0".to_string(), w0);
        weights.insert("W1".to_string(), w1);
        let mut inputs = HashMap::new();
        inputs.insert(TensorId(0), a);
        Self {
            name: format!("matmul2-f32-1x{n}x{n}-seed{seed}"),
            module,
            weights,
            inputs,
            position: 0,
        }
    }
}

/// One per-case L2 outcome.
#[derive(Debug, Clone)]
pub struct ModuleDivergence {
    /// Case name (`matmul2-f32-1x4x4-seed0` etc.).
    pub case_name: String,
    /// Topological index of the first diverging node, if any.
    pub node_index: usize,
    /// Why it diverged (`OutputHashMismatch`, `NodeCountMismatch`, …).
    pub reason: String,
    /// JSON of the CPU reference fingerprint at this case.
    pub reference_fp_json: Vec<u8>,
    /// JSON of the real-engine fingerprint at this case.
    pub real_fp_json: Vec<u8>,
}

/// Aggregate L2 result.
#[derive(Debug, Clone)]
pub struct ModuleVerifierReport {
    /// Stable run id (matches storage keys).
    pub run_id: String,
    /// Total cases.
    pub total: usize,
    /// Cases whose CPU reference and real-engine fingerprints matched.
    pub passed: usize,
    /// Cases that diverged or errored.
    pub failed: usize,
    /// Per-failure detail (one entry per failing case).
    pub divergences: Vec<ModuleDivergence>,
}

/// Run a list of module cases through both the CPU reference engine and
/// the auto-detected real engine (CUDA on a vast.ai GPU box, CPU stub
/// elsewhere). Returns a report; on a real GPU box any non-`None`
/// `first_divergence` is the smoking gun.
pub fn run_self_consistency_suite(
    run_id: &str,
    cases: Vec<ModuleCase>,
) -> Result<ModuleVerifierReport> {
    let mut divergences = Vec::new();
    let mut passed = 0usize;
    let mut failed = 0usize;
    let total = cases.len();

    for case in cases {
        match run_one_module_case(&case) {
            Ok((ref_fp, real_fp)) => {
                let comparable_ref =
                    reference_at_materialized_boundaries(&ref_fp, &real_fp, &case.module);
                match comparable_ref.first_divergence(&real_fp) {
                    None => passed += 1,
                    Some(div) => {
                        failed += 1;
                        divergences.push(ModuleDivergence {
                            case_name: case.name.clone(),
                            node_index: div.node_index,
                            reason: format!("{:?}", div.reason),
                            reference_fp_json: ref_fp.to_json().unwrap_or_default(),
                            real_fp_json: real_fp.to_json().unwrap_or_default(),
                        });
                    }
                }
            }
            Err(e) => {
                failed += 1;
                divergences.push(ModuleDivergence {
                    case_name: case.name.clone(),
                    node_index: 0,
                    reason: format!("engine error: {e}"),
                    reference_fp_json: vec![],
                    real_fp_json: vec![],
                });
            }
        }
    }

    Ok(ModuleVerifierReport {
        run_id: run_id.to_string(),
        total,
        passed,
        failed,
        divergences,
    })
}

/// Project the unfused reference fingerprint onto boundaries that the real
/// engine actually materialized. A fused launch cannot expose an eliminated
/// intermediate, but it must expose every external output producer in the
/// fusion group. Missing singleton or external-output nodes remain in the
/// reference so the normal comparator fails closed.
fn reference_at_materialized_boundaries(
    reference: &ModuleFingerprint,
    real: &ModuleFingerprint,
    module: &IrModule,
) -> ModuleFingerprint {
    let observed: HashSet<NodeId> = real.nodes.iter().map(|node| NodeId(node.node_id)).collect();
    let mut folded = HashSet::new();

    for group in fuse_module(module)
        .into_iter()
        .filter(|group| group.nodes.len() > 1)
    {
        let output_producers: HashSet<NodeId> = group
            .outputs
            .iter()
            .filter_map(|output| {
                module
                    .nodes
                    .iter()
                    .find(|node| group.nodes.contains(&node.id) && node.outputs.contains(output))
                    .map(|node| node.id)
            })
            .collect();
        let physically_observed = !output_producers.is_empty()
            && output_producers
                .iter()
                .all(|node_id| observed.contains(node_id));
        if physically_observed {
            folded.extend(
                group
                    .nodes
                    .into_iter()
                    .filter(|node_id| !output_producers.contains(node_id))
                    .filter(|node_id| !observed.contains(node_id)),
            );
        }
    }

    let mut projected = reference.clone();
    projected
        .nodes
        .retain(|node| !folded.contains(&NodeId(node.node_id)));
    projected
}

fn run_one_module_case(case: &ModuleCase) -> Result<(ModuleFingerprint, ModuleFingerprint)> {
    let h = module_hash(&case.module);
    let mut ref_engine = Engine::compile_cpu_fallback(&case.module)?;
    ref_engine.weights = case.weights.clone();
    let ref_fp = capture_at_position(&ref_engine, &case.inputs, h.clone(), case.position)?;

    let strict = std::env::var("SMID_STRICT_KERNELS").as_deref() == Ok("1");
    let mut real_engine = match Engine::compile_cuda_with_weights(&case.module, &case.weights) {
        Ok(engine) => engine,
        Err(error) if strict => {
            return Err(error.context(format!(
                "L2 strict mode could not compile {} with device-resident weights",
                case.name
            )));
        }
        Err(error) => {
            tracing::info!(
                "L2 case {}: CUDA unavailable ({error:#}); using local CPU comparison",
                case.name
            );
            Engine::compile_cpu_fallback(&case.module)?
        }
    };
    real_engine.weights = case.weights.clone();

    // Strict paid L2 must actually dispatch CUDA. Aggregate kernel counts
    // are insufficient: compiling without weights can load symbols while
    // leaving weighted MatMuls on their CPU fallback.
    let expected_kernel_ids: Vec<_> = case
        .module
        .nodes
        .iter()
        .filter(|node| match &node.op {
            Op::MatMul(matmul) => matmul.b_is_weight,
            Op::Softmax(_)
            | Op::Norm(_)
            | Op::Elementwise(_)
            | Op::BiasAdd(_)
            | Op::LastDimSlice(_)
            | Op::RotaryPositionEmbedding(_)
            | Op::Reduce(Reduce {
                op: ReduceOp::Argmax,
                ..
            })
            | Op::Attention(_) => true,
            Op::Gather(_)
            | Op::Reduce(_)
            | Op::Contract(_)
            | Op::KvRead(_)
            | Op::KvWrite(_)
            | Op::Sample(_) => false,
        })
        .map(|node| node.id)
        .collect();
    if strict {
        anyhow::ensure!(
            real_engine.target() == ExecutionTarget::Cuda,
            "L2 strict mode requires a CUDA engine, got {:?}",
            real_engine.target()
        );
        anyhow::ensure!(
            std::env::var("SMID_DEVICE_ACTIVATIONS").as_deref() == Ok("1"),
            "L2 strict mode requires SMID_DEVICE_ACTIVATIONS=1"
        );
        let missing: Vec<_> = expected_kernel_ids
            .iter()
            .copied()
            .filter(|node_id| !real_engine.has_compiled_kernel(*node_id))
            .collect();
        anyhow::ensure!(
            missing.is_empty(),
            "L2 strict mode: missing compiled CUDA kernels for node IDs {missing:?}"
        );
    }

    let real_fp = capture_at_position(&real_engine, &case.inputs, h, case.position)?;
    if strict
        && case
            .module
            .nodes
            .iter()
            .any(|node| matches!(node.op, Op::Attention(_)))
    {
        anyhow::ensure!(
            real_engine.attention_kv_append_launch_count() > 0,
            "L2 strict mode: {} compiled Attention but did not launch the CUDA K/V-persisting path",
            case.name
        );
    }

    tracing::info!(
        "L2 case {}: ref_nodes={} real_nodes={} real_target={:?} real_kernels={} expected_kernels={}",
        case.name,
        ref_fp.nodes.len(),
        real_fp.nodes.len(),
        real_engine.target(),
        real_engine.kernel_count(),
        expected_kernel_ids.len(),
    );
    Ok((ref_fp, real_fp))
}

#[cfg(test)]
mod tests {
    use super::*;
    use smid_ir::{
        ir::{Node, NodeId},
        ops::{DType, MatMul, Op},
    };

    fn two_layer() -> IrModule {
        IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2)],
            nodes: vec![
                Node {
                    id: NodeId(0),
                    op: Op::MatMul(MatMul {
                        m: 1,
                        n: 4,
                        k: 4,
                        a_dtype: DType::F32,
                        b_dtype: DType::F32,
                        c_dtype: DType::F32,
                        b_is_weight: true,
                        weight_name: Some("W0".into()),
                    }),
                    inputs: vec![TensorId(0)],
                    outputs: vec![TensorId(1)],
                },
                Node {
                    id: NodeId(1),
                    op: Op::MatMul(MatMul {
                        m: 1,
                        n: 4,
                        k: 4,
                        a_dtype: DType::F32,
                        b_dtype: DType::F32,
                        c_dtype: DType::F32,
                        b_is_weight: true,
                        weight_name: Some("W1".into()),
                    }),
                    inputs: vec![TensorId(1)],
                    outputs: vec![TensorId(2)],
                },
            ],
        }
    }

    fn identity(n: usize) -> Vec<f32> {
        let mut w = vec![0.0f32; n * n];
        for i in 0..n {
            w[i * n + i] = 1.0;
        }
        w
    }

    #[test]
    fn capture_records_every_node() {
        let m = two_layer();
        let mut engine = Engine::compile_cpu_fallback(&m).unwrap();
        engine.weights.insert("W0".into(), identity(4));
        engine.weights.insert("W1".into(), identity(4));

        let mut inputs = HashMap::new();
        inputs.insert(TensorId(0), vec![1.0, 2.0, 3.0, 4.0]);

        let fp = capture(&engine, &inputs, module_hash(&m)).unwrap();
        assert_eq!(fp.nodes.len(), 2);
        assert_eq!(fp.nodes[0].op_kind, "MatMul");
        assert_eq!(fp.nodes[1].op_kind, "MatMul");
        // Identity × identity × input = input → all rows have head[0]=1.
        assert!((fp.nodes[1].head[0] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn softmax_case_encodes_the_normalized_row_width() {
        let case = ModuleCase::softmax_f32(64, 11);
        let Op::Softmax(softmax) = &case.module.nodes[0].op else {
            panic!("softmax constructor emitted a different op");
        };
        assert_eq!(softmax.dim, 64);
    }

    #[test]
    fn fused_fingerprint_compares_the_materialized_tail_boundary() {
        let case = ModuleCase::matmul_silu_f32(8, 70);
        let hash = module_hash(&case.module);
        let mut reference = ModuleFingerprint::new(hash.clone());
        reference.push(NodeFingerprint::from_output(0, "MatMul", &[2.0]));
        reference.push(NodeFingerprint::from_output(1, "Elementwise", &[1.0]));
        let mut real = ModuleFingerprint::new(hash);
        real.push(NodeFingerprint::from_output(1, "Elementwise", &[1.0]));

        let comparable = reference_at_materialized_boundaries(&reference, &real, &case.module);
        assert_eq!(
            comparable
                .nodes
                .iter()
                .map(|node| node.node_id)
                .collect::<Vec<_>>(),
            vec![1]
        );
        assert!(comparable.first_divergence(&real).is_none());

        // The old observer contract attributed the tail value to the fusion
        // head. That must still fail closed rather than hiding the identity
        // error behind an equal output hash.
        let mut misattributed = ModuleFingerprint::new(module_hash(&case.module));
        misattributed.push(NodeFingerprint::from_output(0, "MatMul", &[1.0]));
        let comparable =
            reference_at_materialized_boundaries(&reference, &misattributed, &case.module);
        assert!(comparable.first_divergence(&misattributed).is_some());
    }

    #[test]
    fn capture_propagates_observer_read_failures() {
        let m = two_layer();
        let mut engine = Engine::compile_cpu_fallback(&m).unwrap();
        engine.weights.insert("W0".into(), identity(4));
        engine.weights.insert("W1".into(), identity(4));
        let inputs = HashMap::from([(TensorId(0), vec![1.0, 2.0, 3.0, 4.0])]);

        let error = capture_with(&engine, &inputs, module_hash(&m), |_| {
            anyhow::bail!("simulated dtoh failure")
        })
        .unwrap_err();
        let error = format!("{error:#}");
        assert!(error.contains("capture output for MatMul node 0"));
        assert!(error.contains("simulated dtoh failure"));
    }

    #[test]
    fn perturbed_weight_diverges_at_specific_node() {
        let m = two_layer();
        let mut a = Engine::compile_cpu_fallback(&m).unwrap();
        a.weights.insert("W0".into(), identity(4));
        a.weights.insert("W1".into(), identity(4));

        let mut b = Engine::compile_cpu_fallback(&m).unwrap();
        b.weights.insert("W0".into(), identity(4));
        // Perturb the SECOND layer in `b`. The fingerprint should match
        // at node 0 and diverge at node 1.
        let mut w1 = identity(4);
        w1[0] = 2.0;
        b.weights.insert("W1".into(), w1);

        let inputs = {
            let mut m = HashMap::new();
            m.insert(TensorId(0), vec![1.0, 2.0, 3.0, 4.0]);
            m
        };
        let fpa = capture(&a, &inputs, module_hash(&m)).unwrap();
        let fpb = capture(&b, &inputs, module_hash(&m)).unwrap();
        let d = fpa.first_divergence(&fpb).unwrap();
        assert_eq!(
            d.node_index, 1,
            "divergence must land on the perturbed node"
        );
    }

    #[test]
    fn gemma3_qk_norm_linear_rope_is_a_four_node_exact_fp16_graph() {
        let case = ModuleCase::gemma3_qk_norm_linear_rope_f32(4, 61);
        case.module.validate_ssa().unwrap();
        assert_eq!(case.module.nodes.len(), 4);
        assert_eq!(case.weights["q_norm.weight"].len(), 8);
        assert_eq!(case.weights["k_norm.weight"].len(), 8);
        assert!(case.module.nodes[..2]
            .iter()
            .all(|node| matches!(&node.op, Op::Norm(_))));
        assert!(case.module.nodes[2..].iter().all(|node| matches!(
            &node.op,
            Op::RotaryPositionEmbedding(RotaryPositionEmbedding {
                rope_theta: 1_000_000.0,
                scaling: smid_ir::ops::RopeScaling::Linear(smid_ir::ops::LinearRopeScaling {
                    factor: 8.0
                }),
                ..
            })
        )));

        let report = run_self_consistency_suite("gemma3-local-l2", vec![case]).unwrap();
        assert_eq!(report.total, 1);
        assert_eq!(report.passed, 1);
        assert_eq!(report.failed, 0);
    }

    #[test]
    fn real_family_attention_graphs_cover_standard_scaled_and_biased_topologies() {
        let standard = ModuleCase::llama_mistral_standard_rope_gqa_f32(17, 62);
        let scaled = ModuleCase::llama3_scaled_rope_gqa_f32(8192, 62);
        let qwen = ModuleCase::qwen2_biased_qkv_rope_gqa_f32(29, 64);

        for case in [&standard, &scaled, &qwen] {
            case.module.validate_ssa().unwrap();
            assert!(case.position > 0, "RoPE scaling must be observable");
            assert!(case
                .module
                .nodes
                .iter()
                .any(|node| matches!(node.op, Op::Attention(_))));
        }

        let standard_plan = Engine::compile_cpu_fallback(&standard.module)
            .unwrap()
            .fusion_plan_stats();
        assert_eq!(standard_plan.rope_attention_groups, 1);

        let scaled_plan = Engine::compile_cpu_fallback(&scaled.module)
            .unwrap()
            .fusion_plan_stats();
        assert_eq!(
            scaled_plan.rope_attention_groups, 1,
            "matching static Llama 3 factors must fuse with attention"
        );
        assert_eq!(scaled_plan.decode_qkv_rope_attention_groups, 0);
        let standard_fp = capture_at_position(
            &Engine::compile_cpu_fallback(&standard.module).unwrap(),
            &standard.inputs,
            module_hash(&standard.module),
            standard.position,
        )
        .unwrap();
        let scaled_fp = capture_at_position(
            &Engine::compile_cpu_fallback(&scaled.module).unwrap(),
            &scaled.inputs,
            module_hash(&scaled.module),
            scaled.position,
        )
        .unwrap();
        assert_ne!(
            standard_fp.nodes[0].output_hash, scaled_fp.nodes[0].output_hash,
            "the non-zero scaled-RoPE case must observe a different rotation"
        );

        assert_eq!(qwen.module.nodes.len(), 9);
        assert_eq!(
            qwen.module
                .nodes
                .iter()
                .filter(|node| matches!(node.op, Op::BiasAdd(_)))
                .count(),
            3
        );
        let qwen_plan = Engine::compile_cpu_fallback(&qwen.module)
            .unwrap()
            .fusion_plan_stats();
        assert_eq!(qwen_plan.decode_qkv_rope_attention_groups, 1);

        let report =
            run_self_consistency_suite("real-family-local-l2", vec![standard, scaled, qwen])
                .unwrap();
        assert_eq!(report.total, 3);
        assert_eq!(report.passed, 3);
        assert_eq!(report.failed, 0);
    }

    #[test]
    #[ignore = "diagnostic: emit real-family L2 CUDA sources into SMID_L2_CUDA_DIR"]
    fn dump_real_family_l2_cuda_sources() {
        let output_dir = std::env::var_os("SMID_L2_CUDA_DIR")
            .map(std::path::PathBuf::from)
            .expect("SMID_L2_CUDA_DIR must name an output directory");
        std::fs::create_dir_all(&output_dir).unwrap();
        for case in [
            ModuleCase::llama_mistral_standard_rope_gqa_f32(17, 62),
            ModuleCase::llama3_scaled_rope_gqa_f32(8192, 63),
            ModuleCase::qwen2_biased_qkv_rope_gqa_f32(29, 64),
        ] {
            let artifacts = smid_codegen_cuda::emitter::emit_artifacts(
                &case.module,
                &smid_codegen_cuda::emitter::WeightMap::new(),
                "sm_90",
            );
            let path = output_dir.join(format!("{}.cu", case.name));
            std::fs::write(&path, artifacts.cu_source).unwrap();
            println!("{}", path.display());
        }
    }
}
