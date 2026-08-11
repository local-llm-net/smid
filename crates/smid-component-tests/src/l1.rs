//! L1 per-kernel verifier: enumerate a fixed set of (op, shape, dtype)
//! cases, exercise each through the engine, compare against the pure-Rust
//! reference, write a `KernelDiffReport` if any mismatch.
//!
//! The orchestrator drives this on the vast.ai instance with the real
//! engine compiled against cudarc. When run locally without a GPU the
//! engine falls back to CPU reference inside the runtime — which is
//! *the same code* the verifier uses as reference, so on CPU the
//! verifier will always pass. The signal value of this verifier is GPU
//! divergence detection.

use anyhow::{Context, Result};
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use smid_ir::{
    ir::{Node, NodeId},
    ops::{
        Attention, BiasAdd, DType, Elementwise, ElementwiseExpr, Gather, MatMul, Norm, Op, Reduce,
        ReduceOp, RopeScaling, RotaryPositionEmbedding, Softmax,
    },
    IrModule, TensorId,
};
use smid_runtime::engine::{Engine, RequestKvCache};
use smid_storage::{KernelDiffReport, KernelMismatch, Reproducer};
use std::collections::HashMap;
use std::ffi::OsString;
use std::sync::Mutex;

use crate::reference;

/// L1's bf16 feature flags are process-global environment variables. Serialize
/// cases so parallel Rust tests cannot compile one case under another case's
/// precision mode.
static L1_ENV_LOCK: Mutex<()> = Mutex::new(());

const FUSED_DECODE_QKV_ROPE_ATTENTION: &str = "FusedDecodeQkvRopeAttention";
const FUSED_DECODE_QKV_BIAS_ROPE_ATTENTION: &str = "FusedDecodeQkvBiasRopeAttention";
const FUSED_DECODE_QKV_LLAMA3_ROPE_ATTENTION: &str = "FusedDecodeQkvLlama3RopeAttention";
const FUSED_DECODE_QKV_QK_NORM_ROPE_ATTENTION: &str = "FusedDecodeQkvQkNormRopeAttention";
const FUSED_DECODE_QKV_QK_NORM_LINEAR_ROPE_ATTENTION: &str =
    "FusedDecodeQkvQkNormLinearRopeAttention";
const FUSED_MATMUL_ADD_BF16AB_SPLIT_K2: &str = "FusedMatmulAddBf16ABSplitK2";
const FUSED_MATMUL_ADD_BF16AB_SPLIT_K4: &str = "FusedMatmulAddBf16ABSplitK4";
const FUSED_MATMUL_ADD_BF16AB_SPLIT_K8: &str = "FusedMatmulAddBf16ABSplitK8";

fn bf16ab_split_k_factor(op_kind: &str) -> Option<&'static str> {
    match op_kind {
        FUSED_MATMUL_ADD_BF16AB_SPLIT_K2 => Some("2"),
        FUSED_MATMUL_ADD_BF16AB_SPLIT_K4 => Some("4"),
        FUSED_MATMUL_ADD_BF16AB_SPLIT_K8 => Some("8"),
        _ => None,
    }
}

fn is_fused_decode_case(op_kind: &str) -> bool {
    matches!(
        op_kind,
        FUSED_DECODE_QKV_ROPE_ATTENTION
            | FUSED_DECODE_QKV_BIAS_ROPE_ATTENTION
            | FUSED_DECODE_QKV_LLAMA3_ROPE_ATTENTION
            | FUSED_DECODE_QKV_QK_NORM_ROPE_ATTENTION
            | FUSED_DECODE_QKV_QK_NORM_LINEAR_ROPE_ATTENTION
    )
}

fn is_bias_decode_case(op_kind: &str) -> bool {
    op_kind == FUSED_DECODE_QKV_BIAS_ROPE_ATTENTION
}

fn is_qk_norm_decode_case(op_kind: &str) -> bool {
    matches!(
        op_kind,
        FUSED_DECODE_QKV_QK_NORM_ROPE_ATTENTION | FUSED_DECODE_QKV_QK_NORM_LINEAR_ROPE_ATTENTION
    )
}

struct EnvOverride {
    key: &'static str,
    original: Option<OsString>,
}

impl EnvOverride {
    fn set(key: &'static str, value: &str) -> Self {
        let original = std::env::var_os(key);
        std::env::set_var(key, value);
        Self { key, original }
    }

    fn unset(key: &'static str) -> Self {
        let original = std::env::var_os(key);
        std::env::remove_var(key);
        Self { key, original }
    }
}

impl Drop for EnvOverride {
    fn drop(&mut self) {
        if let Some(value) = self.original.take() {
            std::env::set_var(self.key, value);
        } else {
            std::env::remove_var(self.key);
        }
    }
}

/// A single (op, shape, dtype) test case.
#[derive(Debug, Clone)]
pub struct KernelCase {
    /// Logical case name for tracing.
    pub name: String,
    /// Op variant label, e.g. `MatMul`.
    pub op_kind: String,
    /// Component tag identifying which kernel template.
    pub tag: String,
    /// Shape: for MatMul `[m, n, k]`.
    pub shape: Vec<u32>,
    /// Op dtype labels, `[a, b, c]`.
    pub dtypes: [String; 3],
    /// Single-node IR for this case.
    pub module: IrModule,
    /// Input bytes for `module.inputs[0]`, packed f32 little-endian.
    pub input_bytes: Vec<u8>,
    /// Weight bytes for the MatMul (`b_is_weight=true`), packed f32 LE.
    /// Also reused as the gamma bytes for RMSNorm cases (keyed by
    /// `weight_name`).
    pub weight_bytes: Vec<u8>,
    /// Reference weight bytes. `None` ⇒ use `weight_bytes` (the common
    /// case). Production code uses this when smid's loaded weights have
    /// been quantised but the reference is computed in fp32, so the byte
    /// representations differ legitimately.
    pub reference_weight_bytes: Option<Vec<u8>>,
    /// Tolerance: absolute.
    pub atol: f64,
    /// Tolerance: relative.
    pub rtol: f64,
    // --- Fields added for the per-op L1 expansion (RMSNorm, RoPE,
    //     Elementwise, Softmax, Attention, bf16/tensor-core matmul) ---
    /// Checkpoint-name under which `weight_bytes` is inserted into the
    /// engine's weight map. MatMul cases use `"W"` (the historical
    /// default); RMSNorm gamma cases use `"gamma"` (matching the IR's
    /// `Norm.gamma_name`). Cases with no weight set this to `"W"` and
    /// leave `weight_bytes` empty.
    pub weight_name: String,
    /// Input bytes for `module.inputs[1..]`, packed f32 LE, one entry
    /// per extra input. Binary Elementwise (Add/Mul) carries `b` here;
    /// Attention carries `[K, V]` here. Empty for single-input ops.
    pub extra_input_bytes: Vec<Vec<u8>>,
    /// Absolute token position threaded into `run_module_at_position`
    /// for RoPE cases. Ignored for ops that don't read position.
    pub position: u32,
    /// Number of KV-cache-building steps for Attention cases. The
    /// verifier runs the module this many times through
    /// `run_module_with_kv_cache` (feeding the same Q/K/V each step),
    /// then compares the final step's output against the reference
    /// `attention_step` which accumulates the same history. `0` ⇒ use
    /// the plain `run_module` path (no cache).
    pub num_kv_steps: u32,
}

impl KernelCase {
    /// Generate a deterministic MatMul case with random inputs.
    pub fn matmul_f32(m: usize, n: usize, k: usize, seed: u64) -> Self {
        let mut rng = fastrand::Rng::with_seed(seed);
        let a: Vec<f32> = (0..m * k).map(|_| (rng.f32() - 0.5) * 2.0).collect();
        let w: Vec<f32> = (0..k * n).map(|_| (rng.f32() - 0.5) * 2.0).collect();
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::MatMul(MatMul {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    a_dtype: DType::F32,
                    b_dtype: DType::F32,
                    c_dtype: DType::F32,
                    b_is_weight: true,
                    weight_name: Some("W".into()),
                }),
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
            }],
        };
        let input_bytes = f32_slice_to_bytes(&a);
        let weight_bytes = f32_slice_to_bytes(&w);
        Self {
            name: format!("matmul-f32-{m}x{n}x{k}-seed{seed}"),
            op_kind: "MatMul".into(),
            tag: smid_orchestrate::tag::KERNEL_MATMUL_CONST_FOLDED.into(),
            shape: vec![m as u32, n as u32, k as u32],
            dtypes: ["f32".into(), "f32".into(), "f32".into()],
            module,
            input_bytes,
            weight_bytes,
            reference_weight_bytes: None,
            atol: 1e-4,
            rtol: 1e-3,
            weight_name: "W".into(),
            extra_input_bytes: Vec::new(),
            position: 0,
            num_kv_steps: 0,
        }
    }

    // -------------------------------------------------------------------
    // bf16 + tensor-core MatMul cases. These mirror the engine's CPU
    // bf16 simulations (`run_matmul_xwt_bf16w_cpu` / `_bf16ab_cpu`) so
    // the L1 verifier can localise a bf16-weight or WMMA regression at
    // L1 without a paid L3 run. Tolerances are looser than the f32 path
    // because bf16 rounding moves every element by up to ~1e-2 rel.
    // -------------------------------------------------------------------

    /// bf16-weight × f32-activation matmul. The engine rounds the
    /// weight to bf16 (round-to-nearest-even) then accumulates in f32
    /// — the CPU simulation of the bf16-weight GPU kernel. Tolerance
    /// `atol=1e-3, rtol=1e-2` reflects bf16-weight rounding error.
    pub fn matmul_bf16weight(m: usize, n: usize, k: usize, seed: u64) -> Self {
        let mut rng = fastrand::Rng::with_seed(seed);
        let a: Vec<f32> = (0..m * k).map(|_| (rng.f32() - 0.5) * 2.0).collect();
        let w: Vec<f32> = (0..k * n).map(|_| (rng.f32() - 0.5) * 2.0).collect();
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::MatMul(MatMul {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    a_dtype: DType::F32,
                    b_dtype: DType::Bf16,
                    c_dtype: DType::F32,
                    b_is_weight: true,
                    weight_name: Some("W".into()),
                }),
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
            }],
        };
        Self {
            name: format!("matmul-bf16w-{m}x{n}x{k}-seed{seed}"),
            op_kind: "MatMulBf16W".into(),
            tag: smid_orchestrate::tag::KERNEL_MATMUL_NAIVE.into(),
            shape: vec![m as u32, n as u32, k as u32],
            dtypes: ["f32".into(), "bf16".into(), "f32".into()],
            module,
            input_bytes: f32_slice_to_bytes(&a),
            weight_bytes: f32_slice_to_bytes(&w),
            reference_weight_bytes: None,
            // bf16 weight rounding: per-element rel error up to ~2^-8
            // ≈ 4e-3; rtol=1e-2 leaves headroom, atol=1e-3 covers the
            // small-magnitude rows.
            atol: 1e-3,
            rtol: 1e-2,
            weight_name: "W".into(),
            extra_input_bytes: Vec::new(),
            position: 0,
            num_kv_steps: 0,
        }
    }

    /// bf16 × bf16 tensor-core (WMMA) matmul. Activations enter the kernel as
    /// f32, matching production, and are converted to bf16 in shared-memory
    /// tiles; weights are stored as bf16 and accumulation is f32. Tolerance
    /// `atol=1e-3, rtol=1e-2` reflects bf16 rounding on both inputs.
    pub fn matmul_bf16ab_tensorcore(m: usize, n: usize, k: usize, seed: u64) -> Self {
        let mut rng = fastrand::Rng::with_seed(seed);
        let a: Vec<f32> = (0..m * k).map(|_| (rng.f32() - 0.5) * 2.0).collect();
        let w: Vec<f32> = (0..k * n).map(|_| (rng.f32() - 0.5) * 2.0).collect();
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::MatMul(MatMul {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    // Production keeps activations as f32 between kernels;
                    // the WMMA companion converts each A tile to bf16 in
                    // shared memory before mma_sync.
                    a_dtype: DType::F32,
                    b_dtype: DType::Bf16,
                    c_dtype: DType::F32,
                    b_is_weight: true,
                    weight_name: Some("W".into()),
                }),
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
            }],
        };
        Self {
            name: format!("matmul-bf16ab-tc-{m}x{n}x{k}-seed{seed}"),
            op_kind: "MatMulBf16AB".into(),
            tag: smid_orchestrate::tag::KERNEL_MATMUL_TENSORCORE.into(),
            shape: vec![m as u32, n as u32, k as u32],
            dtypes: ["bf16".into(), "bf16".into(), "f32".into()],
            module,
            input_bytes: f32_slice_to_bytes(&a),
            weight_bytes: f32_slice_to_bytes(&w),
            reference_weight_bytes: None,
            // bf16 on both inputs: error compounds to ~2^-7 rel;
            // rtol=1e-2 is the established L3 bar for the WMMA path.
            atol: 1e-3,
            rtol: 1e-2,
            weight_name: "W".into(),
            extra_input_bytes: Vec::new(),
            position: 0,
            num_kv_steps: 0,
        }
    }

    // -------------------------------------------------------------------
    // RMSNorm. Standalone `Op::Norm` module. The engine's CPU path is
    // `run_rms_norm_cpu`; the verifier reference is
    // `reference::rms_norm_f32` (independent re-implementation). When
    // `with_gamma` is true the case ships a gamma vector and the IR's
    // `gamma_name` is `"gamma"`; the engine multiplies the post-RMS
    // output by it. Tolerance `atol=1e-5, rtol=1e-5` — RMSNorm is a
    // pure divide + scale, no transcendentals beyond the sqrt, so f32
    // CPU paths agree to round-off.
    // -------------------------------------------------------------------

    /// RMSNorm case. `rows` rows of width `norm_size`. If `with_gamma`
    /// is true, a per-feature gamma scale is shipped under the name
    /// `"gamma"` and the IR's `Norm.gamma_name` points at it.
    pub fn rms_norm(rows: usize, norm_size: usize, with_gamma: bool, seed: u64) -> Self {
        let mut rng = fastrand::Rng::with_seed(seed);
        let x: Vec<f32> = (0..rows * norm_size)
            .map(|_| (rng.f32() - 0.5) * 2.0)
            .collect();
        let gamma: Vec<f32> = (0..norm_size)
            .map(|_| (rng.f32() - 0.5) * 2.0 + 1.5)
            .collect();
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::Norm(Norm {
                    normalized_shape: vec![norm_size as u32],
                    has_gamma: with_gamma,
                    has_beta: false,
                    gamma_name: if with_gamma {
                        Some("gamma".into())
                    } else {
                        None
                    },
                    epsilon: 1e-5,
                    gamma_offset: 0.0,
                }),
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
            }],
        };
        Self {
            name: format!(
                "rmsnorm-{}-{rows}x{norm_size}-seed{seed}",
                if with_gamma { "gamma" } else { "nogamma" }
            ),
            op_kind: "RMSNorm".into(),
            tag: smid_orchestrate::tag::KERNEL_NORM.into(),
            shape: vec![rows as u32, norm_size as u32],
            dtypes: ["f32".into(), "f32".into(), "f32".into()],
            module,
            input_bytes: f32_slice_to_bytes(&x),
            weight_bytes: if with_gamma {
                f32_slice_to_bytes(&gamma)
            } else {
                Vec::new()
            },
            reference_weight_bytes: None,
            atol: 1e-5,
            rtol: 1e-5,
            weight_name: "gamma".into(),
            extra_input_bytes: Vec::new(),
            position: 0,
            num_kv_steps: 0,
        }
    }

    // -------------------------------------------------------------------
    // RoPE (Llama split-half). Standalone `Op::RotaryPositionEmbedding`
    // module. The engine threads `position` via
    // `run_module_at_position`; the verifier reference is
    // `reference::rope_f32`. Tolerance `atol=1e-5, rtol=1e-5` — RoPE is
    // a sin/cos rotation; the f32 CPU paths agree to round-off.
    // -------------------------------------------------------------------

    /// RoPE case. `num_heads` heads of `head_dim` each, rotated at
    /// absolute `position` with base frequency `rope_theta`.
    ///
    /// Module layout: `inputs[0]` is a 1-element "position token" dummy
    /// so the engine computes `actual_m = 1` and takes the single-token
    /// RoPE path (`run_rope_cpu`). The real RoPE input (`num_heads *
    /// head_dim` elements) is `inputs[1]`, carried in
    /// `extra_input_bytes[0]`. The RoPE node reads only `inputs[1]`.
    pub fn rope(
        num_heads: usize,
        head_dim: usize,
        position: u32,
        rope_theta: f32,
        seed: u64,
    ) -> Self {
        let mut rng = fastrand::Rng::with_seed(seed);
        let n = num_heads * head_dim;
        let x: Vec<f32> = (0..n).map(|_| (rng.f32() - 0.5) * 2.0).collect();
        let module = IrModule {
            inputs: vec![TensorId(0), TensorId(1)],
            outputs: vec![TensorId(2)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::RotaryPositionEmbedding(RotaryPositionEmbedding {
                    num_heads: num_heads as u32,
                    head_dim: head_dim as u32,
                    rope_theta,
                    max_position_embeddings: 2048,
                    scaling: smid_ir::ops::RopeScaling::None,
                }),
                inputs: vec![TensorId(1)],
                outputs: vec![TensorId(2)],
            }],
        };
        Self {
            name: format!(
                "rope-{num_heads}h{head_dim}d-pos{position}-theta{rope_theta}-seed{seed}"
            ),
            op_kind: "RoPE".into(),
            tag: smid_orchestrate::tag::KERNEL_ROPE.into(),
            shape: vec![num_heads as u32, head_dim as u32, position],
            dtypes: ["f32".into(), "f32".into(), "f32".into()],
            module,
            // inputs[0] = 1-element dummy so the engine's `actual_m`
            // (computed from `module.inputs[0].len()`) is 1, selecting
            // the single-token RoPE path. The real input is in
            // `extra_input_bytes[0]` → inputs[1].
            input_bytes: f32_slice_to_bytes(&[0.0f32]),
            weight_bytes: Vec::new(),
            reference_weight_bytes: None,
            atol: 1e-5,
            rtol: 1e-5,
            weight_name: "W".into(),
            extra_input_bytes: vec![f32_slice_to_bytes(&x)],
            position,
            num_kv_steps: 0,
        }
    }

    /// Uniformly linearly-scaled RoPE, used by Gemma 3 full-attention layers.
    pub fn rope_linear(
        num_heads: usize,
        head_dim: usize,
        position: u32,
        rope_theta: f32,
        factor: f32,
        seed: u64,
    ) -> Self {
        let mut case = Self::rope(num_heads, head_dim, position, rope_theta, seed);
        let Op::RotaryPositionEmbedding(rope) = &mut case.module.nodes[0].op else {
            unreachable!("rope constructor must emit a RoPE node");
        };
        rope.scaling =
            smid_ir::ops::RopeScaling::Linear(smid_ir::ops::LinearRopeScaling { factor });
        case.name = format!(
            "rope-linear-{num_heads}h{head_dim}d-pos{position}-theta{rope_theta}-factor{factor}-seed{seed}"
        );
        case
    }

    /// Row-packed RoPE for independently aged continuous-batch requests.
    pub fn rope_batched_irregular(
        num_heads: usize,
        head_dim: usize,
        positions: &[u32],
        rope_theta: f32,
        seed: u64,
    ) -> Self {
        assert!(positions.len() > 1, "batched RoPE needs multiple rows");
        let mut rng = fastrand::Rng::with_seed(seed);
        let row_size = num_heads * head_dim;
        let x = (0..positions.len() * row_size)
            .map(|_| (rng.f32() - 0.5) * 2.0)
            .collect::<Vec<_>>();
        let module = IrModule {
            inputs: vec![TensorId(0), TensorId(1)],
            outputs: vec![TensorId(2)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::RotaryPositionEmbedding(RotaryPositionEmbedding {
                    num_heads: num_heads as u32,
                    head_dim: head_dim as u32,
                    rope_theta,
                    max_position_embeddings: 2048,
                    scaling: smid_ir::ops::RopeScaling::None,
                }),
                inputs: vec![TensorId(1)],
                outputs: vec![TensorId(2)],
            }],
        };
        let mut shape = vec![positions.len() as u32, num_heads as u32, head_dim as u32];
        shape.extend_from_slice(positions);
        Self {
            name: format!(
                "rope-batched-irregular-{}x{}h{}d-seed{seed}",
                positions.len(),
                num_heads,
                head_dim
            ),
            op_kind: "BatchedRoPE".into(),
            tag: smid_orchestrate::tag::KERNEL_ROPE.into(),
            shape,
            dtypes: ["f32".into(), "f32".into(), "f32".into()],
            module,
            input_bytes: f32_slice_to_bytes(&vec![0.0; positions.len()]),
            weight_bytes: Vec::new(),
            reference_weight_bytes: None,
            atol: 1e-5,
            rtol: 1e-5,
            weight_name: "W".into(),
            extra_input_bytes: vec![f32_slice_to_bytes(&x)],
            position: 0,
            num_kv_steps: 0,
        }
    }

    // -------------------------------------------------------------------
    // Elementwise. Unary (SiLU, GELU, ReLU) uses a single-input
    // `Op::Elementwise` node; binary (Add, Mul) carries a second input
    // in `extra_input_bytes`. The engine's CPU path is
    // `run_elementwise_unary_cpu` / `run_elementwise_cpu`; the verifier
    // references are `reference::elementwise_unary_f32` /
    // `reference::elementwise_binary_f32`. Tolerance `atol=1e-5,
    // rtol=1e-5` — Add/Mul/ReLU are exact; SiLU/GELU use libm `exp`/
    // `tanh` which agree across the two call sites to round-off.
    // -------------------------------------------------------------------

    fn elementwise_unary(n: usize, expr: ElementwiseExpr, seed: u64) -> Self {
        let mut rng = fastrand::Rng::with_seed(seed);
        // Keep inputs in [-3, 3] so SiLU/GELU are non-saturated and
        // gradients of the comparison don't vanish.
        let a: Vec<f32> = (0..n).map(|_| (rng.f32() - 0.5) * 6.0).collect();
        let expr_label = match expr {
            ElementwiseExpr::Silu => "silu",
            ElementwiseExpr::Gelu => "gelu",
            ElementwiseExpr::Relu => "relu",
            _ => "unary",
        };
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::Elementwise(Elementwise { expr: expr.clone() }),
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
            }],
        };
        Self {
            name: format!("elementwise-{expr_label}-n{n}-seed{seed}"),
            op_kind: "Elementwise".into(),
            tag: smid_orchestrate::tag::KERNEL_ELEMENTWISE.into(),
            shape: vec![n as u32],
            dtypes: ["f32".into(), "f32".into(), "f32".into()],
            module,
            input_bytes: f32_slice_to_bytes(&a),
            weight_bytes: Vec::new(),
            reference_weight_bytes: None,
            atol: 1e-5,
            rtol: 1e-5,
            weight_name: "W".into(),
            extra_input_bytes: Vec::new(),
            position: 0,
            num_kv_steps: 0,
        }
    }

    fn elementwise_binary(n: usize, expr: ElementwiseExpr, seed: u64) -> Self {
        let mut rng = fastrand::Rng::with_seed(seed);
        let a: Vec<f32> = (0..n).map(|_| (rng.f32() - 0.5) * 2.0).collect();
        let b: Vec<f32> = (0..n).map(|_| (rng.f32() - 0.5) * 2.0).collect();
        let expr_label = match expr {
            ElementwiseExpr::Add => "add",
            ElementwiseExpr::Mul => "mul",
            _ => "binary",
        };
        let module = IrModule {
            inputs: vec![TensorId(0), TensorId(1)],
            outputs: vec![TensorId(2)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::Elementwise(Elementwise { expr: expr.clone() }),
                inputs: vec![TensorId(0), TensorId(1)],
                outputs: vec![TensorId(2)],
            }],
        };
        Self {
            name: format!("elementwise-{expr_label}-n{n}-seed{seed}"),
            op_kind: "Elementwise".into(),
            tag: smid_orchestrate::tag::KERNEL_ELEMENTWISE.into(),
            shape: vec![n as u32],
            dtypes: ["f32".into(), "f32".into(), "f32".into()],
            module,
            input_bytes: f32_slice_to_bytes(&a),
            weight_bytes: Vec::new(),
            reference_weight_bytes: None,
            atol: 1e-5,
            rtol: 1e-5,
            weight_name: "W".into(),
            extra_input_bytes: vec![f32_slice_to_bytes(&b)],
            position: 0,
            num_kv_steps: 0,
        }
    }

    /// SiLU elementwise: `x / (1 + e^-x)`.
    pub fn elementwise_silu(n: usize, seed: u64) -> Self {
        Self::elementwise_unary(n, ElementwiseExpr::Silu, seed)
    }
    /// GELU elementwise (tanh approximation).
    pub fn elementwise_gelu(n: usize, seed: u64) -> Self {
        Self::elementwise_unary(n, ElementwiseExpr::Gelu, seed)
    }
    /// ReLU elementwise: `max(0, x)`.
    pub fn elementwise_relu(n: usize, seed: u64) -> Self {
        Self::elementwise_unary(n, ElementwiseExpr::Relu, seed)
    }
    /// Add elementwise: `a + b` (binary).
    pub fn elementwise_add(n: usize, seed: u64) -> Self {
        Self::elementwise_binary(n, ElementwiseExpr::Add, seed)
    }
    /// Mul elementwise: `a * b` (binary).
    pub fn elementwise_mul(n: usize, seed: u64) -> Self {
        Self::elementwise_binary(n, ElementwiseExpr::Mul, seed)
    }

    // -------------------------------------------------------------------
    // Fused MatMul → Elementwise. A 2-node module (weighted MatMul feeding
    // a unary elementwise epilogue) that the re-enabled (MatMul, Elementwise)
    // fusion rule folds into one `smid_fused_<head>` kernel. With
    // SMID_FUSED_MATMUL=1 + SMID_DEVICE_ACTIVATIONS=1 the engine launches
    // the fused kernel on GPU; with the flags off it runs the two ops
    // per-node (matmul + elementwise), still correct — so this case
    // validates both the per-node 2-node device chain and the fused
    // kernel. Reference: `silu(x @ W^T)`.
    // -------------------------------------------------------------------

    /// Fused MatMul→SiLU: weighted matmul followed by a SiLU epilogue.
    pub fn fused_matmul_silu(m: usize, n: usize, k: usize, seed: u64) -> Self {
        let mut rng = fastrand::Rng::with_seed(seed);
        let a: Vec<f32> = (0..m * k).map(|_| (rng.f32() - 0.5) * 2.0).collect();
        let w: Vec<f32> = (0..k * n).map(|_| (rng.f32() - 0.5) * 2.0).collect();
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2)],
            nodes: vec![
                Node {
                    id: NodeId(0),
                    op: Op::MatMul(MatMul {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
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
        Self {
            name: format!("fused-matmul-silu-{m}x{n}x{k}-seed{seed}"),
            op_kind: "FusedMatmulSilu".into(),
            tag: smid_orchestrate::tag::KERNEL_MATMUL_CONST_FOLDED.into(),
            shape: vec![m as u32, n as u32, k as u32],
            dtypes: ["f32".into(), "f32".into(), "f32".into()],
            module,
            input_bytes: f32_slice_to_bytes(&a),
            weight_bytes: f32_slice_to_bytes(&w),
            reference_weight_bytes: None,
            atol: 1e-4,
            rtol: 1e-3,
            weight_name: "W".into(),
            extra_input_bytes: Vec::new(),
            position: 0,
            num_kv_steps: 0,
        }
    }

    /// Production bf16/WMMA variant of [`Self::fused_matmul_silu`].
    ///
    /// The input remains f32; compilation packs W as bf16 and emits the
    /// aligned fused WMMA symbol whose accumulator fragment receives SiLU
    /// before its sole global-memory store.
    pub fn fused_matmul_silu_bf16ab(m: usize, n: usize, k: usize, seed: u64) -> Self {
        let mut case = Self::fused_matmul_silu(m, n, k, seed);
        let Op::MatMul(matmul) = &mut case.module.nodes[0].op else {
            unreachable!("fused MatMul+SiLU constructor changed shape");
        };
        matmul.b_dtype = DType::Bf16;
        case.name = format!("fused-matmul-silu-bf16ab-{m}x{n}x{k}-seed{seed}");
        case.op_kind = "FusedMatmulSiluBf16AB".into();
        case.tag = smid_orchestrate::tag::KERNEL_MATMUL_TENSORCORE.into();
        case.dtypes = ["bf16".into(), "bf16".into(), "f32".into()];
        case.atol = 1e-3;
        case.rtol = 1e-2;
        case
    }

    /// Exact-quality weight-only BF16 MatMul→SiLU. F32 activations select the
    /// fused warp-GEMV for decode and the fused tiled SIMT kernel for M>8.
    pub fn fused_matmul_silu_bf16w(m: usize, n: usize, k: usize, seed: u64) -> Self {
        let mut case = Self::fused_matmul_silu_bf16ab(m, n, k, seed);
        case.name = format!("fused-matmul-silu-bf16w-{m}x{n}x{k}-seed{seed}");
        case.op_kind = "FusedMatmulSiluBf16W".into();
        case.tag = smid_orchestrate::tag::KERNEL_MATMUL_NAIVE.into();
        case.dtypes = ["f32".into(), "bf16".into(), "f32".into()];
        case
    }

    /// Exact-quality weight-only BF16 MatMul→Mul used by the second half
    /// of a gated MLP. The second module input represents the already
    /// activated gate and is consumed only at the MatMul's output store.
    pub fn fused_matmul_mul_bf16w(m: usize, n: usize, k: usize, seed: u64) -> Self {
        let mut case = Self::fused_matmul_silu_bf16w(m, n, k, seed);
        let mut rng = fastrand::Rng::with_seed(seed ^ 0x5A17_6A7E);
        let gate: Vec<f32> = (0..m * n).map(|_| (rng.f32() - 0.5) * 2.0).collect();
        case.module.inputs = vec![TensorId(0), TensorId(2)];
        case.module.outputs = vec![TensorId(3)];
        case.module.nodes[1] = Node {
            id: NodeId(1),
            op: Op::Elementwise(Elementwise {
                expr: ElementwiseExpr::Mul,
            }),
            inputs: vec![TensorId(2), TensorId(1)],
            outputs: vec![TensorId(3)],
        };
        case.name = format!("fused-matmul-mul-bf16w-{m}x{n}x{k}-seed{seed}");
        case.op_kind = "FusedMatmulMulBf16W".into();
        case.extra_input_bytes = vec![f32_slice_to_bytes(&gate)];
        case
    }

    /// Exact-quality weight-only BF16 MatMul→Add used by attention and MLP
    /// residual boundaries. The second module input is the residual stream
    /// added at the projection's sole output store.
    pub fn fused_matmul_add_bf16w(m: usize, n: usize, k: usize, seed: u64) -> Self {
        let mut case = Self::fused_matmul_silu_bf16w(m, n, k, seed);
        let mut rng = fastrand::Rng::with_seed(seed ^ 0xADD0_5151);
        let residual: Vec<f32> = (0..m * n).map(|_| (rng.f32() - 0.5) * 2.0).collect();
        case.module.inputs = vec![TensorId(0), TensorId(2)];
        case.module.outputs = vec![TensorId(3)];
        case.module.nodes[1] = Node {
            id: NodeId(1),
            op: Op::Elementwise(Elementwise {
                expr: ElementwiseExpr::Add,
            }),
            inputs: vec![TensorId(2), TensorId(1)],
            outputs: vec![TensorId(3)],
        };
        case.name = format!("fused-matmul-add-bf16w-{m}x{n}x{k}-seed{seed}");
        case.op_kind = "FusedMatmulAddBf16W".into();
        case.extra_input_bytes = vec![f32_slice_to_bytes(&residual)];
        case
    }

    /// Tensor-core MatMul→Add discriminator for the long-K, low-M decode
    /// projection. Strict L1 scopes split-K on for this case and requires a
    /// physical partial-plus-reduction launch, rather than accepting the
    /// numerically equivalent single-pass WMMA fallback.
    pub fn fused_matmul_add_bf16ab_splitk(
        m: usize,
        n: usize,
        k: usize,
        split_k: usize,
        seed: u64,
    ) -> Self {
        let mut case = Self::fused_matmul_add_bf16w(m, n, k, seed);
        case.name = format!("fused-matmul-add-bf16ab-splitk{split_k}-{m}x{n}x{k}-seed{seed}");
        case.op_kind = match split_k {
            2 => FUSED_MATMUL_ADD_BF16AB_SPLIT_K2,
            4 => FUSED_MATMUL_ADD_BF16AB_SPLIT_K4,
            8 => FUSED_MATMUL_ADD_BF16AB_SPLIT_K8,
            _ => panic!("split-K L1 factor must be 2, 4, or 8"),
        }
        .into();
        case.tag = smid_orchestrate::tag::KERNEL_MATMUL_TENSORCORE.into();
        case.dtypes = ["bf16".into(), "bf16".into(), "f32".into()];
        case
    }

    /// Exact-quality shared-activation Q/K/V projections. The three equal-width
    /// BF16 weight matrices are packed consecutively and their outputs are
    /// summed by separate elementwise nodes, making every projection
    /// numerically observable while preserving the executable three-output
    /// fusion group.
    pub fn fused_qkv_bf16w(m: usize, n: usize, k: usize, seed: u64) -> Self {
        let mut rng = fastrand::Rng::with_seed(seed);
        let a: Vec<f32> = (0..m * k).map(|_| (rng.f32() - 0.5) * 2.0).collect();
        let packed_weights: Vec<f32> = (0..3 * n * k).map(|_| (rng.f32() - 0.5) * 2.0).collect();
        let projection = |id: u32, output: u32, name: &str| Node {
            id: NodeId(id),
            op: Op::MatMul(MatMul {
                m: m as u32,
                n: n as u32,
                k: k as u32,
                a_dtype: DType::F32,
                b_dtype: DType::Bf16,
                c_dtype: DType::F32,
                b_is_weight: true,
                weight_name: Some(name.into()),
            }),
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(output)],
        };
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(5)],
            nodes: vec![
                projection(0, 1, "WQ"),
                projection(1, 2, "WK"),
                projection(2, 3, "WV"),
                Node {
                    id: NodeId(3),
                    op: Op::Elementwise(Elementwise {
                        expr: ElementwiseExpr::Add,
                    }),
                    inputs: vec![TensorId(1), TensorId(2)],
                    outputs: vec![TensorId(4)],
                },
                Node {
                    id: NodeId(4),
                    op: Op::Elementwise(Elementwise {
                        expr: ElementwiseExpr::Add,
                    }),
                    inputs: vec![TensorId(4), TensorId(3)],
                    outputs: vec![TensorId(5)],
                },
            ],
        };
        Self {
            name: format!("fused-qkv-bf16w-{m}x{n}x{k}-seed{seed}"),
            op_kind: "FusedQkvBf16W".into(),
            tag: smid_orchestrate::tag::KERNEL_MATMUL_NAIVE.into(),
            shape: vec![m as u32, n as u32, k as u32],
            dtypes: ["f32".into(), "bf16".into(), "f32".into()],
            module,
            input_bytes: f32_slice_to_bytes(&a),
            weight_bytes: f32_slice_to_bytes(&packed_weights),
            reference_weight_bytes: None,
            atol: 1e-3,
            rtol: 1e-2,
            weight_name: "WQ".into(),
            extra_input_bytes: Vec::new(),
            position: 0,
            num_kv_steps: 0,
        }
    }

    /// Learned-bias Q/K/V variant used by Qwen-family attention. Packed
    /// resources are `[WQ, WK, WV, BQ, BK, BV]`; all three biased projections
    /// feed the observable downstream sum.
    pub fn fused_qkv_bias_bf16w(m: usize, n: usize, k: usize, seed: u64) -> Self {
        let mut case = Self::fused_qkv_bf16w(m, n, k, seed);
        let mut rng = fastrand::Rng::with_seed(seed ^ 0xB1A5_0A7A);
        let biases: Vec<f32> = (0..3 * n).map(|_| (rng.f32() - 0.5) * 0.25).collect();
        let weights = bytes_to_f32_vec(&case.weight_bytes);
        let mut packed = weights;
        packed.extend_from_slice(&biases);
        let projection = |id: u32, input: u32, output: u32, name: &str| Node {
            id: NodeId(id),
            op: Op::MatMul(MatMul {
                m: m as u32,
                n: n as u32,
                k: k as u32,
                a_dtype: DType::F32,
                b_dtype: DType::Bf16,
                c_dtype: DType::F32,
                b_is_weight: true,
                weight_name: Some(name.into()),
            }),
            inputs: vec![TensorId(input)],
            outputs: vec![TensorId(output)],
        };
        let bias = |id: u32, input: u32, output: u32, name: &str| Node {
            id: NodeId(id),
            op: Op::BiasAdd(BiasAdd {
                dim: n as u32,
                bias_name: name.into(),
            }),
            inputs: vec![TensorId(input)],
            outputs: vec![TensorId(output)],
        };
        case.module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(9)],
            nodes: vec![
                projection(0, 0, 1, "WQ"),
                bias(1, 1, 2, "BQ"),
                projection(2, 0, 3, "WK"),
                bias(3, 3, 4, "BK"),
                projection(4, 0, 5, "WV"),
                bias(5, 5, 6, "BV"),
                Node {
                    id: NodeId(6),
                    op: Op::Elementwise(Elementwise {
                        expr: ElementwiseExpr::Add,
                    }),
                    inputs: vec![TensorId(2), TensorId(4)],
                    outputs: vec![TensorId(7)],
                },
                Node {
                    id: NodeId(7),
                    op: Op::Elementwise(Elementwise {
                        expr: ElementwiseExpr::Add,
                    }),
                    inputs: vec![TensorId(7), TensorId(6)],
                    outputs: vec![TensorId(9)],
                },
            ],
        };
        case.name = format!("fused-qkv-bias-bf16w-{m}x{n}x{k}-seed{seed}");
        case.op_kind = "FusedQkvBiasBf16W".into();
        case.weight_bytes = f32_slice_to_bytes(&packed);
        case
    }

    /// Production BF16-WMMA MatMul→Bias epilogue used by Qwen Q/K/V
    /// projections. `weight_bytes` packs W followed by B; the L1 runner splits
    /// those deterministic resources into the module's `"W"` and `"B"`
    /// checkpoint names before compilation.
    pub fn fused_matmul_bias_bf16ab(m: usize, n: usize, k: usize, seed: u64) -> Self {
        let mut rng = fastrand::Rng::with_seed(seed);
        let a: Vec<f32> = (0..m * k).map(|_| (rng.f32() - 0.5) * 2.0).collect();
        let w: Vec<f32> = (0..n * k).map(|_| (rng.f32() - 0.5) * 2.0).collect();
        let bias: Vec<f32> = (0..n).map(|_| (rng.f32() - 0.5) * 0.25).collect();
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2)],
            nodes: vec![
                Node {
                    id: NodeId(0),
                    op: Op::MatMul(MatMul {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        a_dtype: DType::F32,
                        b_dtype: DType::Bf16,
                        c_dtype: DType::F32,
                        b_is_weight: true,
                        weight_name: Some("W".into()),
                    }),
                    inputs: vec![TensorId(0)],
                    outputs: vec![TensorId(1)],
                },
                Node {
                    id: NodeId(1),
                    op: Op::BiasAdd(BiasAdd {
                        dim: n as u32,
                        bias_name: "B".into(),
                    }),
                    inputs: vec![TensorId(1)],
                    outputs: vec![TensorId(2)],
                },
            ],
        };
        let mut packed_weights = f32_slice_to_bytes(&w);
        packed_weights.extend(f32_slice_to_bytes(&bias));
        Self {
            name: format!("fused-matmul-bias-bf16ab-{m}x{n}x{k}-seed{seed}"),
            op_kind: "FusedMatmulBiasBf16AB".into(),
            tag: smid_orchestrate::tag::KERNEL_MATMUL_TENSORCORE.into(),
            shape: vec![m as u32, n as u32, k as u32],
            dtypes: ["bf16".into(), "bf16".into(), "f32".into()],
            module,
            input_bytes: f32_slice_to_bytes(&a),
            weight_bytes: packed_weights,
            reference_weight_bytes: None,
            atol: 1e-3,
            rtol: 1e-2,
            weight_name: "W".into(),
            extra_input_bytes: Vec::new(),
            position: 0,
            num_kv_steps: 0,
        }
    }

    /// Exact-quality weight-only BF16 MatMul→Bias companion.
    pub fn fused_matmul_bias_bf16w(m: usize, n: usize, k: usize, seed: u64) -> Self {
        let mut case = Self::fused_matmul_bias_bf16ab(m, n, k, seed);
        case.name = format!("fused-matmul-bias-bf16w-{m}x{n}x{k}-seed{seed}");
        case.op_kind = "FusedMatmulBiasBf16W".into();
        case.tag = smid_orchestrate::tag::KERNEL_MATMUL_NAIVE.into();
        case.dtypes = ["f32".into(), "bf16".into(), "f32".into()];
        case
    }

    // -------------------------------------------------------------------
    // Softmax. Standalone `Op::Softmax` module, row-wise over `dim`.
    // The engine's CPU path is `run_softmax_cpu`; the verifier
    // reference is `reference::softmax_f32`. Tolerance `atol=1e-4,
    // rtol=1e-3` — softmax uses `exp` per element and normalises; the
    // f32 CPU paths agree closely but the max-subtract + exp + sum
    // chain accumulates a few ulps, so we keep the historical L1 bar
    // rather than the tight norm/rope bar.
    // -------------------------------------------------------------------

    /// Softmax case: `rows` rows of width `dim`, row-wise softmax.
    pub fn softmax(rows: usize, dim: usize, seed: u64) -> Self {
        let mut rng = fastrand::Rng::with_seed(seed);
        let x: Vec<f32> = (0..rows * dim).map(|_| (rng.f32() - 0.5) * 4.0).collect();
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::Softmax(Softmax { dim: dim as u32 }),
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
            }],
        };
        Self {
            name: format!("softmax-{rows}x{dim}-seed{seed}"),
            op_kind: "Softmax".into(),
            tag: smid_orchestrate::tag::KERNEL_SOFTMAX.into(),
            shape: vec![rows as u32, dim as u32],
            dtypes: ["f32".into(), "f32".into(), "f32".into()],
            module,
            input_bytes: f32_slice_to_bytes(&x),
            weight_bytes: Vec::new(),
            reference_weight_bytes: None,
            atol: 1e-4,
            rtol: 1e-3,
            weight_name: "W".into(),
            extra_input_bytes: Vec::new(),
            position: 0,
            num_kv_steps: 0,
        }
    }

    /// Softmax stress case with more rows than the normalized width and every
    /// input negative. This catches CUDA code that mistakes `dim` for the row
    /// count or bit-casts negative floats through integer `atomicMax`.
    pub fn softmax_all_negative(rows: usize, dim: usize, seed: u64) -> Self {
        let mut case = Self::softmax(rows, dim, seed);
        let mut rng = fastrand::Rng::with_seed(seed);
        let x = (0..rows * dim)
            .map(|_| -1.0 - rng.f32() * 8.0)
            .collect::<Vec<_>>();
        case.name = format!("softmax-negative-{rows}x{dim}-seed{seed}");
        case.input_bytes = f32_slice_to_bytes(&x);
        case
    }

    /// Row-wise greedy argmax over a `(rows, dim)` logits tensor. A dummy
    /// first module input carries the runtime row count while the real logits
    /// are the second input, matching model execution where token IDs define
    /// `actual_m` before Gather expands them.
    pub fn argmax(rows: usize, dim: usize, seed: u64) -> Self {
        let mut rng = fastrand::Rng::with_seed(seed);
        let mut logits = (0..rows * dim)
            .map(|_| (rng.f32() - 0.5) * 8.0)
            .collect::<Vec<_>>();
        // Give each row a unique, known maximum and avoid accidental ties.
        for row in 0..rows {
            logits[row * dim + ((row * 97 + 13) % dim)] = 100.0 + row as f32;
        }
        let module = IrModule {
            inputs: vec![TensorId(0), TensorId(1)],
            outputs: vec![TensorId(2)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::Reduce(Reduce {
                    dim: 1,
                    op: ReduceOp::Argmax,
                }),
                inputs: vec![TensorId(1)],
                outputs: vec![TensorId(2)],
            }],
        };
        Self {
            name: format!("argmax-{rows}x{dim}-seed{seed}"),
            op_kind: "Argmax".into(),
            tag: smid_orchestrate::tag::KERNEL_REDUCE.into(),
            shape: vec![rows as u32, dim as u32],
            dtypes: ["f32".into(), "f32".into(), "f32".into()],
            module,
            input_bytes: f32_slice_to_bytes(&vec![0.0; rows]),
            weight_bytes: Vec::new(),
            reference_weight_bytes: None,
            atol: 0.0,
            rtol: 0.0,
            weight_name: "W".into(),
            extra_input_bytes: vec![f32_slice_to_bytes(&logits)],
            position: 0,
            num_kv_steps: 0,
        }
    }

    /// Adversarial row-wise ArgMax parity case. Equal maxima cross warp and
    /// block-stride boundaries, while non-finite-only rows pin the established
    /// CPU fallback semantics to token zero.
    pub fn argmax_adversarial() -> Self {
        let rows = 4;
        let dim = 513;
        let mut case = Self::argmax(rows, dim, 55);
        let mut logits = vec![f32::NEG_INFINITY; rows * dim];

        // Equal finite maxima in different warps/strides: first index wins.
        logits[3] = 42.0;
        logits[259] = 42.0;
        logits[511] = f32::NAN;

        // All NaN and all -inf match the serial reference's index-zero
        // fallback because neither value is strictly greater than -inf.
        logits[dim..2 * dim].fill(f32::NAN);

        // Mix ignored NaNs with equal negative maxima at distant indices.
        let row = 3 * dim;
        logits[row + 7] = f32::NAN;
        logits[row + 31] = -2.0;
        logits[row + 512] = -2.0;

        case.name = "argmax-adversarial-4x513".into();
        case.extra_input_bytes = vec![f32_slice_to_bytes(&logits)];
        case
    }

    // -------------------------------------------------------------------
    // Attention (MHA + GQA, with KV cache, causal via the cache's
    // append-then-attend semantics). Standalone `Op::Attention` module
    // with three inputs (Q, K, V). The verifier runs the module
    // `num_steps` times through `run_module_with_kv_cache`, varying K/V
    // deterministically each step to make cache-history loss observable,
    // then compares the
    // final step's output against `reference::attention_step` which
    // accumulates the same history. Tolerance `atol=1e-3, rtol=1e-3` —
    // attention chains softmax (exp/sum) with a weighted sum over
    // `seq_len` V rows; ulp error compounds with seq_len, so we use the
    // same bar as the matmul projection path.
    // -------------------------------------------------------------------

    fn attention(
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        num_steps: u32,
        seed: u64,
    ) -> Self {
        let mut rng = fastrand::Rng::with_seed(seed);
        let q = (0..num_heads * head_dim)
            .map(|_| (rng.f32() - 0.5) * 2.0)
            .collect::<Vec<_>>();
        let k = (0..num_kv_heads * head_dim)
            .map(|_| (rng.f32() - 0.5) * 2.0)
            .collect::<Vec<_>>();
        let v = (0..num_kv_heads * head_dim)
            .map(|_| (rng.f32() - 0.5) * 2.0)
            .collect::<Vec<_>>();
        // Module layout: `inputs[0]` is a 1-element dummy so the engine
        // computes `actual_m = 1` and takes the single-token attention
        // path (`run_attention_with_cache`). Q/K/V are `inputs[1..3]`,
        // carried in `extra_input_bytes[0..2]`. The Attention node
        // reads `inputs[1..3]`.
        let module = IrModule {
            inputs: vec![TensorId(0), TensorId(1), TensorId(2), TensorId(3)],
            outputs: vec![TensorId(4)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::Attention(Attention {
                    num_heads: num_heads as u32,
                    num_kv_heads: num_kv_heads as u32,
                    head_dim: head_dim as u32,
                    cache_id: 0,
                    window_size: 0,
                    score_scale: (head_dim as f32).sqrt().recip(),
                    score_softcap: 0.0,
                }),
                inputs: vec![TensorId(1), TensorId(2), TensorId(3)],
                outputs: vec![TensorId(4)],
            }],
        };
        let gqa = num_heads != num_kv_heads;
        Self {
            name: format!(
                "attention-{}-{}h{}kvh{}d-steps{num_steps}-seed{seed}",
                if gqa { "gqa" } else { "mha" },
                num_heads,
                num_kv_heads,
                head_dim
            ),
            op_kind: "Attention".into(),
            tag: smid_orchestrate::tag::KERNEL_ATTENTION.into(),
            shape: vec![
                num_heads as u32,
                num_kv_heads as u32,
                head_dim as u32,
                num_steps,
            ],
            dtypes: ["f32".into(), "f32".into(), "f32".into()],
            module,
            // inputs[0] = 1-element dummy so `actual_m = 1` →
            // single-token attention path. Q/K/V are in
            // `extra_input_bytes[0..2]` → inputs[1..3].
            input_bytes: f32_slice_to_bytes(&[0.0f32]),
            weight_bytes: Vec::new(),
            reference_weight_bytes: None,
            atol: 1e-3,
            rtol: 1e-3,
            weight_name: "W".into(),
            extra_input_bytes: vec![
                f32_slice_to_bytes(&q),
                f32_slice_to_bytes(&k),
                f32_slice_to_bytes(&v),
            ],
            position: 0,
            num_kv_steps: num_steps,
        }
    }

    /// MHA attention: `num_heads` Q heads, `num_kv_heads == num_heads`,
    /// KV cache built over `num_steps` steps.
    pub fn attention_mha(num_heads: usize, head_dim: usize, num_steps: u32, seed: u64) -> Self {
        Self::attention(num_heads, num_heads, head_dim, num_steps, seed)
    }

    /// GQA attention: `num_heads` Q heads share `num_kv_heads` KV heads
    /// (`group = num_heads / num_kv_heads`), KV cache built over
    /// `num_steps` steps.
    pub fn attention_gqa(
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        num_steps: u32,
        seed: u64,
    ) -> Self {
        Self::attention(num_heads, num_kv_heads, head_dim, num_steps, seed)
    }

    /// Standard split-half Q/K RoPE folded into GQA attention.
    ///
    /// The GPU fused path rotates Q/K while loading attention tiles and
    /// persists rotated K in the same launch. CPU fallback executes the
    /// explicit three-node graph, giving the case an independent reference
    /// path before paid silicon validation.
    pub fn fused_rope_attention_gqa(
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        num_steps: u32,
        seed: u64,
    ) -> Self {
        let mut case = Self::attention(num_heads, num_kv_heads, head_dim, num_steps, seed);
        case.name = format!(
            "fused-rope-attention-gqa-{num_heads}h{num_kv_heads}kvh{head_dim}d-steps{num_steps}-seed{seed}"
        );
        case.op_kind = "FusedRopeAttention".into();
        case.module = IrModule {
            inputs: vec![TensorId(0), TensorId(1), TensorId(2), TensorId(3)],
            outputs: vec![TensorId(6)],
            nodes: vec![
                Node {
                    id: NodeId(0),
                    op: Op::RotaryPositionEmbedding(RotaryPositionEmbedding {
                        num_heads: num_heads as u32,
                        head_dim: head_dim as u32,
                        rope_theta: 10_000.0,
                        max_position_embeddings: 4096,
                        scaling: RopeScaling::None,
                    }),
                    inputs: vec![TensorId(1)],
                    outputs: vec![TensorId(4)],
                },
                Node {
                    id: NodeId(1),
                    op: Op::RotaryPositionEmbedding(RotaryPositionEmbedding {
                        num_heads: num_kv_heads as u32,
                        head_dim: head_dim as u32,
                        rope_theta: 10_000.0,
                        max_position_embeddings: 4096,
                        scaling: RopeScaling::None,
                    }),
                    inputs: vec![TensorId(2)],
                    outputs: vec![TensorId(5)],
                },
                Node {
                    id: NodeId(2),
                    op: Op::Attention(Attention {
                        num_heads: num_heads as u32,
                        num_kv_heads: num_kv_heads as u32,
                        head_dim: head_dim as u32,
                        cache_id: 0,
                        window_size: 0,
                        score_scale: (head_dim as f32).sqrt().recip(),
                        score_softcap: 0.0,
                    }),
                    inputs: vec![TensorId(4), TensorId(5), TensorId(3)],
                    outputs: vec![TensorId(6)],
                },
            ],
        };
        case
    }

    /// Single-token BF16 Q/K/V projection, standard RoPE, KV persistence, and
    /// GQA attention executed as one megakernel.
    pub fn fused_decode_qkv_rope_attention(
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        hidden_size: usize,
        num_steps: u32,
        seed: u64,
    ) -> Self {
        assert_eq!(num_heads % num_kv_heads, 0, "GQA heads must divide");
        assert!(
            head_dim * (num_heads / num_kv_heads) <= 1024,
            "decode megakernel block exceeds CUDA thread limit"
        );
        let mut rng = fastrand::Rng::with_seed(seed);
        let input = (0..hidden_size)
            .map(|_| (rng.f32() - 0.5) * 0.5)
            .collect::<Vec<_>>();
        let q_width = num_heads * head_dim;
        let kv_width = num_kv_heads * head_dim;
        let mut packed_weights = Vec::with_capacity((q_width + 2 * kv_width) * hidden_size);
        packed_weights.extend((0..q_width * hidden_size).map(|_| (rng.f32() - 0.5) * 0.125));
        packed_weights.extend((0..kv_width * hidden_size).map(|_| (rng.f32() - 0.5) * 0.125));
        packed_weights.extend((0..kv_width * hidden_size).map(|_| (rng.f32() - 0.5) * 0.125));
        let projection = |id: u32, output: u32, width: usize, name: &str| Node {
            id: NodeId(id),
            op: Op::MatMul(MatMul {
                m: 1,
                n: width as u32,
                k: hidden_size as u32,
                a_dtype: DType::F32,
                b_dtype: DType::Bf16,
                c_dtype: DType::F32,
                b_is_weight: true,
                weight_name: Some(name.into()),
            }),
            inputs: vec![TensorId(7)],
            outputs: vec![TensorId(output)],
        };
        let rope = |id: u32, input: u32, output: u32, heads: usize| Node {
            id: NodeId(id),
            op: Op::RotaryPositionEmbedding(RotaryPositionEmbedding {
                num_heads: heads as u32,
                head_dim: head_dim as u32,
                rope_theta: 10_000.0,
                max_position_embeddings: 4096,
                scaling: RopeScaling::None,
            }),
            inputs: vec![TensorId(input)],
            outputs: vec![TensorId(output)],
        };
        let module = IrModule {
            inputs: vec![TensorId(0), TensorId(7)],
            outputs: vec![TensorId(6)],
            nodes: vec![
                projection(0, 1, q_width, "WQ"),
                projection(1, 2, kv_width, "WK"),
                projection(2, 3, kv_width, "WV"),
                rope(3, 1, 4, num_heads),
                rope(4, 2, 5, num_kv_heads),
                Node {
                    id: NodeId(5),
                    op: Op::Attention(Attention {
                        num_heads: num_heads as u32,
                        num_kv_heads: num_kv_heads as u32,
                        head_dim: head_dim as u32,
                        cache_id: 0,
                        window_size: 0,
                        score_scale: (head_dim as f32).sqrt().recip(),
                        score_softcap: 0.0,
                    }),
                    inputs: vec![TensorId(4), TensorId(5), TensorId(3)],
                    outputs: vec![TensorId(6)],
                },
            ],
        };
        Self {
            name: format!(
                "fused-decode-qkv-rope-attention-{num_heads}h{num_kv_heads}kvh{head_dim}d-hidden{hidden_size}-steps{num_steps}-seed{seed}"
            ),
            op_kind: "FusedDecodeQkvRopeAttention".into(),
            tag: smid_orchestrate::tag::KERNEL_ATTENTION.into(),
            shape: vec![
                num_heads as u32,
                num_kv_heads as u32,
                head_dim as u32,
                hidden_size as u32,
                num_steps,
            ],
            dtypes: ["f32".into(), "bf16".into(), "f32".into()],
            module,
            input_bytes: f32_slice_to_bytes(&[0.0]),
            weight_bytes: f32_slice_to_bytes(&packed_weights),
            reference_weight_bytes: None,
            atol: 2e-3,
            rtol: 2e-2,
            weight_name: "WQ".into(),
            extra_input_bytes: vec![f32_slice_to_bytes(&input)],
            position: 0,
            num_kv_steps: num_steps,
        }
    }

    /// Qwen 2/2.5 decode boundary with learned Q/K/V projection biases.
    pub fn fused_decode_qkv_bias_rope_attention(
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        hidden_size: usize,
        num_steps: u32,
        seed: u64,
    ) -> Self {
        let mut case = Self::fused_decode_qkv_rope_attention(
            num_heads,
            num_kv_heads,
            head_dim,
            hidden_size,
            num_steps,
            seed,
        );
        let mut rng = fastrand::Rng::with_seed(seed ^ 0x5157_454e_4249_4153);
        let q_width = num_heads * head_dim;
        let kv_width = num_kv_heads * head_dim;
        let q_bias = (0..q_width)
            .map(|_| (rng.f32() - 0.5) * 0.5)
            .collect::<Vec<_>>();
        let k_bias = (0..kv_width)
            .map(|_| (rng.f32() - 0.5) * 0.5)
            .collect::<Vec<_>>();
        let v_bias = (0..kv_width)
            .map(|_| (rng.f32() - 0.5) * 0.5)
            .collect::<Vec<_>>();
        case.weight_bytes.extend(f32_slice_to_bytes(&q_bias));
        case.weight_bytes.extend(f32_slice_to_bytes(&k_bias));
        case.weight_bytes.extend(f32_slice_to_bytes(&v_bias));

        let projection_ops = case.module.nodes[..3]
            .iter()
            .map(|node| node.op.clone())
            .collect::<Vec<_>>();
        let rope_ops = case.module.nodes[3..5]
            .iter()
            .map(|node| node.op.clone())
            .collect::<Vec<_>>();
        let attention_op = case.module.nodes[5].op.clone();
        let projection = |id, output, op| Node {
            id: NodeId(id),
            op,
            inputs: vec![TensorId(7)],
            outputs: vec![TensorId(output)],
        };
        let bias = |id, input, output, dim, name: &str| Node {
            id: NodeId(id),
            op: Op::BiasAdd(BiasAdd {
                dim: dim as u32,
                bias_name: name.into(),
            }),
            inputs: vec![TensorId(input)],
            outputs: vec![TensorId(output)],
        };
        case.module.nodes = vec![
            projection(0, 1, projection_ops[0].clone()),
            bias(1, 1, 8, q_width, "BQ"),
            projection(2, 2, projection_ops[1].clone()),
            bias(3, 2, 9, kv_width, "BK"),
            projection(4, 3, projection_ops[2].clone()),
            bias(5, 3, 10, kv_width, "BV"),
            Node {
                id: NodeId(6),
                op: rope_ops[0].clone(),
                inputs: vec![TensorId(8)],
                outputs: vec![TensorId(4)],
            },
            Node {
                id: NodeId(7),
                op: rope_ops[1].clone(),
                inputs: vec![TensorId(9)],
                outputs: vec![TensorId(5)],
            },
            Node {
                id: NodeId(8),
                op: attention_op,
                inputs: vec![TensorId(4), TensorId(5), TensorId(10)],
                outputs: vec![TensorId(6)],
            },
        ];
        case.name = format!(
            "fused-decode-qkv-bias-rope-attention-{num_heads}h{num_kv_heads}kvh{head_dim}d-hidden{hidden_size}-steps{num_steps}-seed{seed}"
        );
        case.op_kind = FUSED_DECODE_QKV_BIAS_ROPE_ATTENTION.into();
        case
    }

    /// Gemma 2-style decode boundary with production-width 256-element heads
    /// and the checkpoint's attention-logit tanh softcap. Q/K projections are
    /// deliberately amplified so the cap is numerically discriminating in a
    /// short L1 history instead of being an effectively identity transform.
    pub fn fused_decode_qkv_gemma2_softcap_attention(
        num_heads: usize,
        num_kv_heads: usize,
        hidden_size: usize,
        num_steps: u32,
        seed: u64,
    ) -> Self {
        const HEAD_DIM: usize = 256;
        const QK_STRESS_SCALE: f32 = 64.0;
        const SCORE_SOFTCAP: f32 = 50.0;

        let mut case = Self::fused_decode_qkv_rope_attention(
            num_heads,
            num_kv_heads,
            HEAD_DIM,
            hidden_size,
            num_steps,
            seed,
        );
        let qk_values = (num_heads + num_kv_heads) * HEAD_DIM * hidden_size;
        let mut weights = bytes_to_f32_vec(&case.weight_bytes);
        for weight in &mut weights[..qk_values] {
            *weight *= QK_STRESS_SCALE;
        }
        case.weight_bytes = f32_slice_to_bytes(&weights);
        for node in &mut case.module.nodes {
            if let Op::Attention(attention) = &mut node.op {
                attention.score_softcap = SCORE_SOFTCAP;
            }
        }
        case.name = format!(
            "fused-decode-qkv-gemma2-softcap-attention-{num_heads}h{num_kv_heads}kvh{HEAD_DIM}d-hidden{hidden_size}-cap{SCORE_SOFTCAP}-steps{num_steps}-seed{seed}"
        );
        case
    }

    /// Llama 3 single-token decode boundary with the canonical 8×
    /// piecewise-wavelength RoPE schedule lowered to one static factor per
    /// split-half pair.
    pub fn fused_decode_qkv_llama3_rope_attention(
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        hidden_size: usize,
        num_steps: u32,
        seed: u64,
    ) -> Self {
        assert!(
            head_dim % 2 == 0,
            "Llama 3 RoPE requires an even head dimension"
        );
        let mut case = Self::fused_decode_qkv_rope_attention(
            num_heads,
            num_kv_heads,
            head_dim,
            hidden_size,
            num_steps,
            seed,
        );
        let rope_theta = 500_000.0f64;
        let original_context = 8_192.0f64;
        let low_freq_wavelength = original_context;
        let high_freq_wavelength = original_context / 4.0;
        let factors = (0..head_dim / 2)
            .map(|pair| {
                let base_frequency = 1.0 / rope_theta.powf(2.0 * pair as f64 / head_dim as f64);
                let wavelength = std::f64::consts::TAU / base_frequency;
                let divisor = if wavelength < high_freq_wavelength {
                    1.0
                } else if wavelength > low_freq_wavelength {
                    8.0
                } else {
                    let smooth = (original_context / wavelength - 1.0) / 3.0;
                    1.0 / ((1.0 - smooth) / 8.0 + smooth)
                };
                divisor as f32
            })
            .collect::<Vec<_>>();
        for node in &mut case.module.nodes {
            if let Op::RotaryPositionEmbedding(rope) = &mut node.op {
                rope.rope_theta = rope_theta as f32;
                rope.max_position_embeddings = 131_072;
                rope.scaling = RopeScaling::Llama3(smid_ir::ops::Llama3RopeScaling {
                    factors: factors.clone(),
                });
            }
        }
        case.name = format!(
            "fused-decode-qkv-llama3-rope-attention-{num_heads}h{num_kv_heads}kvh{head_dim}d-hidden{hidden_size}-steps{num_steps}-seed{seed}"
        );
        case.op_kind = FUSED_DECODE_QKV_LLAMA3_ROPE_ATTENTION.into();
        case
    }

    /// Qwen 3 single-token decode boundary: BF16 Q/K/V projection, per-head
    /// Q/K RMSNorm, standard RoPE, KV persistence, and GQA attention.
    pub fn fused_decode_qkv_qk_norm_rope_attention(
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        hidden_size: usize,
        num_steps: u32,
        seed: u64,
    ) -> Self {
        assert!(
            (32..=256).contains(&head_dim) && head_dim % 32 == 0,
            "Q/K norm megakernel requires a warp-aligned head dimension up to 256"
        );
        let mut case = Self::fused_decode_qkv_rope_attention(
            num_heads,
            num_kv_heads,
            head_dim,
            hidden_size,
            num_steps,
            seed,
        );
        let mut rng = fastrand::Rng::with_seed(seed ^ 0x514b_4e4f_524d);
        let q_gamma = (0..head_dim)
            .map(|_| 0.875 + rng.f32() * 0.25)
            .collect::<Vec<_>>();
        let k_gamma = (0..head_dim)
            .map(|_| 0.875 + rng.f32() * 0.25)
            .collect::<Vec<_>>();
        case.weight_bytes.extend(f32_slice_to_bytes(&q_gamma));
        case.weight_bytes.extend(f32_slice_to_bytes(&k_gamma));

        let norm = |id: u32, input: u32, output: u32, name: &str| Node {
            id: NodeId(id),
            op: Op::Norm(Norm {
                normalized_shape: vec![head_dim as u32],
                has_gamma: true,
                has_beta: false,
                gamma_name: Some(name.into()),
                epsilon: 1e-6,
                gamma_offset: 0.0,
            }),
            inputs: vec![TensorId(input)],
            outputs: vec![TensorId(output)],
        };
        let rope = |id: u32, input: u32, output: u32, heads: usize| Node {
            id: NodeId(id),
            op: Op::RotaryPositionEmbedding(RotaryPositionEmbedding {
                num_heads: heads as u32,
                head_dim: head_dim as u32,
                rope_theta: 1_000_000.0,
                max_position_embeddings: 40_960,
                scaling: RopeScaling::None,
            }),
            inputs: vec![TensorId(input)],
            outputs: vec![TensorId(output)],
        };
        case.module.nodes.truncate(3);
        case.module.nodes.extend([
            norm(3, 1, 8, "QNorm"),
            norm(4, 2, 9, "KNorm"),
            rope(5, 8, 4, num_heads),
            rope(6, 9, 5, num_kv_heads),
            Node {
                id: NodeId(7),
                op: Op::Attention(Attention {
                    num_heads: num_heads as u32,
                    num_kv_heads: num_kv_heads as u32,
                    head_dim: head_dim as u32,
                    cache_id: 0,
                    window_size: 0,
                    score_scale: (head_dim as f32).sqrt().recip(),
                    score_softcap: 0.0,
                }),
                inputs: vec![TensorId(4), TensorId(5), TensorId(3)],
                outputs: vec![TensorId(6)],
            },
        ]);
        case.name = format!(
            "fused-decode-qkv-qk-norm-rope-attention-{num_heads}h{num_kv_heads}kvh{head_dim}d-hidden{hidden_size}-steps{num_steps}-seed{seed}"
        );
        case.op_kind = FUSED_DECODE_QKV_QK_NORM_ROPE_ATTENTION.into();
        case
    }

    /// Gemma 3 full-attention decode boundary with factor-scaled RoPE.
    pub fn fused_decode_qkv_qk_norm_linear_rope_attention(
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        hidden_size: usize,
        num_steps: u32,
        linear_factor: f32,
        seed: u64,
    ) -> Self {
        assert!(
            linear_factor.is_finite() && linear_factor >= 1.0,
            "linear RoPE factor must be finite and at least one"
        );
        let mut case = Self::fused_decode_qkv_qk_norm_rope_attention(
            num_heads,
            num_kv_heads,
            head_dim,
            hidden_size,
            num_steps,
            seed,
        );
        for node in &mut case.module.nodes {
            if let Op::RotaryPositionEmbedding(rope) = &mut node.op {
                rope.max_position_embeddings = 131_072;
                rope.scaling = RopeScaling::Linear(smid_ir::ops::LinearRopeScaling {
                    factor: linear_factor,
                });
            }
        }
        case.name = format!(
            "fused-decode-qkv-qk-norm-linear-rope-attention-{num_heads}h{num_kv_heads}kvh{head_dim}d-hidden{hidden_size}-factor{linear_factor}-steps{num_steps}-seed{seed}"
        );
        case.op_kind = FUSED_DECODE_QKV_QK_NORM_LINEAR_ROPE_ATTENTION.into();
        case
    }

    /// Batched GQA decode with one independent KV cache per request.
    ///
    /// Distinct Q/K/V rows make pointer aliasing, incorrect request strides,
    /// and shared-history bugs visible in the reference comparison.
    pub fn attention_batched_gqa(
        batch_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        num_steps: u32,
        seed: u64,
    ) -> Self {
        assert!(batch_size > 1, "batched attention needs at least two rows");
        assert_eq!(num_heads % num_kv_heads, 0, "GQA heads must divide evenly");
        let mut rng = fastrand::Rng::with_seed(seed);
        let q = (0..batch_size * num_heads * head_dim)
            .map(|_| (rng.f32() - 0.5) * 2.0)
            .collect::<Vec<_>>();
        let k = (0..batch_size * num_kv_heads * head_dim)
            .map(|_| (rng.f32() - 0.5) * 2.0)
            .collect::<Vec<_>>();
        let v = (0..batch_size * num_kv_heads * head_dim)
            .map(|_| (rng.f32() - 0.5) * 2.0)
            .collect::<Vec<_>>();
        let module = IrModule {
            inputs: vec![TensorId(0), TensorId(1), TensorId(2), TensorId(3)],
            outputs: vec![TensorId(4)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::Attention(Attention {
                    num_heads: num_heads as u32,
                    num_kv_heads: num_kv_heads as u32,
                    head_dim: head_dim as u32,
                    cache_id: 0,
                    window_size: 0,
                    score_scale: (head_dim as f32).sqrt().recip(),
                    score_softcap: 0.0,
                }),
                inputs: vec![TensorId(1), TensorId(2), TensorId(3)],
                outputs: vec![TensorId(4)],
            }],
        };
        Self {
            name: format!(
                "attention-batched-gqa-{}x{}h{}kvh{}d-steps{num_steps}-seed{seed}",
                batch_size, num_heads, num_kv_heads, head_dim
            ),
            op_kind: "BatchedAttention".into(),
            tag: smid_orchestrate::tag::KERNEL_ATTENTION.into(),
            shape: vec![
                batch_size as u32,
                num_heads as u32,
                num_kv_heads as u32,
                head_dim as u32,
                num_steps,
            ],
            dtypes: ["f32".into(), "f32".into(), "f32".into()],
            module,
            input_bytes: f32_slice_to_bytes(&vec![0.0; batch_size]),
            weight_bytes: Vec::new(),
            reference_weight_bytes: None,
            atol: 1e-3,
            rtol: 1e-3,
            weight_name: "W".into(),
            extra_input_bytes: vec![
                f32_slice_to_bytes(&q),
                f32_slice_to_bytes(&k),
                f32_slice_to_bytes(&v),
            ],
            position: 0,
            num_kv_steps: num_steps,
        }
    }

    /// Ragged multi-request GQA prefill in one model pass.
    ///
    /// Rows are request-major and `row_counts` deliberately differ so a
    /// flattened shared-history implementation cannot pass the reference.
    pub fn attention_ragged_prefill_gqa(
        row_counts: &[usize],
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        seed: u64,
    ) -> Self {
        assert!(
            row_counts.len() > 1,
            "ragged prefill needs multiple requests"
        );
        assert!(row_counts.iter().all(|&rows| rows > 0));
        assert_eq!(num_heads % num_kv_heads, 0, "GQA heads must divide evenly");
        let total_rows: usize = row_counts.iter().sum();
        let mut rng = fastrand::Rng::with_seed(seed);
        let q = (0..total_rows * num_heads * head_dim)
            .map(|_| (rng.f32() - 0.5) * 2.0)
            .collect::<Vec<_>>();
        let k = (0..total_rows * num_kv_heads * head_dim)
            .map(|_| (rng.f32() - 0.5) * 2.0)
            .collect::<Vec<_>>();
        let v = (0..total_rows * num_kv_heads * head_dim)
            .map(|_| (rng.f32() - 0.5) * 2.0)
            .collect::<Vec<_>>();
        let module = IrModule {
            inputs: vec![TensorId(0), TensorId(1), TensorId(2), TensorId(3)],
            outputs: vec![TensorId(4)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::Attention(Attention {
                    num_heads: num_heads as u32,
                    num_kv_heads: num_kv_heads as u32,
                    head_dim: head_dim as u32,
                    cache_id: 0,
                    window_size: 0,
                    score_scale: (head_dim as f32).sqrt().recip(),
                    score_softcap: 0.0,
                }),
                inputs: vec![TensorId(1), TensorId(2), TensorId(3)],
                outputs: vec![TensorId(4)],
            }],
        };
        let row_label = row_counts
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join("-");
        let mut shape = vec![
            row_counts.len() as u32,
            num_heads as u32,
            num_kv_heads as u32,
            head_dim as u32,
        ];
        shape.extend(row_counts.iter().map(|&rows| rows as u32));
        Self {
            name: format!(
                "attention-ragged-prefill-{row_label}-{}h{}kvh{}d-seed{seed}",
                num_heads, num_kv_heads, head_dim
            ),
            op_kind: "RaggedPrefillAttention".into(),
            tag: smid_orchestrate::tag::KERNEL_ATTENTION.into(),
            shape,
            dtypes: ["f32".into(), "f32".into(), "f32".into()],
            module,
            input_bytes: f32_slice_to_bytes(&vec![0.0; total_rows]),
            weight_bytes: Vec::new(),
            reference_weight_bytes: None,
            atol: 1e-3,
            rtol: 1e-3,
            weight_name: "W".into(),
            extra_input_bytes: vec![
                f32_slice_to_bytes(&q),
                f32_slice_to_bytes(&k),
                f32_slice_to_bytes(&v),
            ],
            position: 0,
            num_kv_steps: row_counts.iter().copied().max().unwrap_or(1) as u32,
        }
    }
}

fn f32_slice_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn bytes_to_f32_vec(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Deterministically vary an attention K/V input for one cache-building step.
///
/// Distinct history rows are important here: if every K/V row were identical,
/// a broken device-cache growth copy could still produce a plausible final
/// output. Keeping the derivation from a single captured base tensor also makes
/// reproducers compact and deterministic.
fn attention_history_row(base: &[f32], step: u32, slope: f32) -> Vec<f32> {
    let step = step as f32;
    base.iter()
        .enumerate()
        .map(|(i, &x)| x + step * (slope + (i % 7) as f32 * 0.001))
        .collect()
}

/// Result of one verifier run.
#[derive(Debug, Clone)]
pub struct VerifierReport {
    /// Total cases attempted.
    pub total: usize,
    /// Cases that matched reference within tolerance.
    pub passed: usize,
    /// Cases that mismatched. Always written to `KernelDiffReport`.
    pub failed: usize,
    /// Per-failure reproducers (one per failed case).
    pub reproducers: Vec<Reproducer>,
    /// The full kernel-diff report. Empty mismatches when all passed.
    pub diff_report: KernelDiffReport,
}

/// Runtime launch deltas observed during one side of a paired decode
/// megakernel experiment.
#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub struct MegakernelLaunchCounts {
    /// Total fused kernel launches.
    pub fused: u64,
    /// Fused Q/K/V projection launches.
    pub parallel_qkv: u64,
    /// Fused RoPE-attention launches.
    pub rope_attention: u64,
    /// Attention launches that append current K/V.
    pub kv_append: u64,
    /// Full projection-to-attention megakernel launches.
    pub full_decode: u64,
    /// Physical request-grid attention launches.
    pub batched_attention: u64,
}

impl MegakernelLaunchCounts {
    fn read(engine: &Engine) -> Self {
        Self {
            fused: engine.fused_launch_count(),
            parallel_qkv: engine.fused_parallel_matmul_launch_count(),
            rope_attention: engine.fused_rope_attention_launch_count(),
            kv_append: engine.attention_kv_append_launch_count(),
            full_decode: engine.fused_decode_qkv_rope_attention_launch_count(),
            batched_attention: engine.batched_attention_launch_count(),
        }
    }

    fn delta(self, before: Self) -> Self {
        Self {
            fused: self.fused - before.fused,
            parallel_qkv: self.parallel_qkv - before.parallel_qkv,
            rope_attention: self.rope_attention - before.rope_attention,
            kv_append: self.kv_append - before.kv_append,
            full_decode: self.full_decode - before.full_decode,
            batched_attention: self.batched_attention - before.batched_attention,
        }
    }

    fn add_assign(&mut self, other: Self) {
        self.fused += other.fused;
        self.parallel_qkv += other.parallel_qkv;
        self.rope_attention += other.rope_attention;
        self.kv_append += other.kv_append;
        self.full_decode += other.full_decode;
        self.batched_attention += other.batched_attention;
    }
}

fn valid_batched_split_launches(launches: MegakernelLaunchCounts, expected_steps: u64) -> bool {
    // The split continuous-batch path deliberately uses ordinary per-node
    // Q/K/V projections followed by one request-grid attention+KV-append
    // launch. It does not traverse either nested single-request fusion
    // boundary, so those counters must remain zero.
    launches.full_decode == 0
        && launches.fused == 0
        && launches.parallel_qkv == 0
        && launches.rope_attention == 0
        && launches.kv_append == expected_steps
        && launches.batched_attention == expected_steps
}

fn valid_batched_megakernel_launches(
    launches: MegakernelLaunchCounts,
    expected_steps: u64,
) -> bool {
    launches.full_decode == expected_steps
        && launches.fused == expected_steps
        && launches.parallel_qkv == expected_steps
        && launches.rope_attention == expected_steps
        && launches.kv_append == expected_steps
        && launches.batched_attention == expected_steps
}

/// Timing and launch telemetry for one side of a paired decode experiment.
#[derive(Debug, Clone, serde::Serialize)]
pub struct MegakernelArmReport {
    /// Whether the full one-launch megakernel was enabled.
    pub enabled: bool,
    /// One elapsed nanosecond value per timed trial.
    pub elapsed_ns: Vec<u64>,
    /// Median elapsed time for a trial.
    pub median_ns: u64,
    /// Decode tokens per second derived from the median trial.
    pub tokens_per_second: f64,
    /// Launch-counter deltas across all timed trials.
    pub launches: MegakernelLaunchCounts,
}

/// Structured paired result for the full decode megakernel hypothesis.
#[derive(Debug, Clone, serde::Serialize)]
pub struct MegakernelAbReport {
    /// Stable schema identifier for uploaded results.
    pub schema: &'static str,
    /// Model-family graph exercised by both arms.
    pub topology: &'static str,
    /// Marketplace SKU reported by the campaign environment.
    pub gpu_sku: String,
    /// CUDA architecture selected by the engine.
    pub cuda_arch: String,
    /// Number of warmup pairs excluded from telemetry.
    pub warmup_pairs: u32,
    /// Number of timed pairs.
    pub measured_pairs: u32,
    /// Decode steps in each timed trial.
    pub steps_per_trial: u32,
    /// Split QKV, per-head Q/K norm, and RoPE-attention baseline.
    pub baseline: MegakernelArmReport,
    /// One-launch projection-to-attention megakernel.
    pub megakernel: MegakernelArmReport,
    /// `megakernel.tokens_per_second / baseline.tokens_per_second`.
    pub speedup: f64,
    /// Maximum absolute difference between the paired final outputs.
    pub max_abs_error: f64,
    /// Maximum relative difference between the paired final outputs.
    pub max_rel_error: f64,
}

/// Cross-family paired evidence for the full decode megakernel.
///
/// A global enablement decision must not be inferred from one graph: projection
/// bias, Q/K normalization, score soft-capping, and the supported RoPE schedules
/// all alter the generated launch.  The confidence batch therefore records one
/// complete A/B report per production-family topology.
#[derive(Debug, Clone, serde::Serialize)]
pub struct MegakernelMatrixReport {
    /// Stable schema identifier for the matrix wrapper.
    pub schema: &'static str,
    /// Marketplace SKU shared by every case.
    pub gpu_sku: String,
    /// Number of warmup pairs per topology.
    pub warmup_pairs: u32,
    /// Number of measured pairs per topology.
    pub measured_pairs: u32,
    /// Decode steps in every timed trial.
    pub steps_per_trial: u32,
    /// Independently compiled and alternated topology reports.
    pub cases: Vec<MegakernelAbReport>,
    /// Cells that failed compilation, execution, parity, or launch validation.
    pub failures: Vec<ConfidenceExperimentFailure>,
}

/// Structured failure retained when an independent confidence cell cannot
/// produce a valid timing report.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ConfidenceExperimentFailure {
    /// Stable experiment family label.
    pub experiment: &'static str,
    /// Model-family topology when the experiment is topology-specific.
    pub topology: Option<&'static str>,
    /// Request count when the experiment is batch-specific.
    pub batch_size: Option<u32>,
    /// Full error chain rendered at the cell boundary.
    pub error: String,
}

/// One paired continuous-batch decode experiment.
#[derive(Debug, Clone, serde::Serialize)]
pub struct BatchedMegakernelAbReport {
    /// Stable schema identifier for uploaded results.
    pub schema: &'static str,
    /// Model-family graph exercised by both arms.
    pub topology: &'static str,
    /// Marketplace SKU reported by the campaign environment.
    pub gpu_sku: String,
    /// CUDA architecture selected by the engine.
    pub cuda_arch: String,
    /// Independently cached requests decoded in each launch.
    pub batch_size: u32,
    /// Number of warmup pairs excluded from telemetry.
    pub warmup_pairs: u32,
    /// Number of timed pairs.
    pub measured_pairs: u32,
    /// Decode steps in each timed trial.
    pub steps_per_trial: u32,
    /// Batched split QKV and RoPE-attention baseline.
    pub baseline: MegakernelArmReport,
    /// One-launch batched projection-to-attention megakernel.
    pub megakernel: MegakernelArmReport,
    /// `megakernel.tokens_per_second / baseline.tokens_per_second`.
    pub speedup: f64,
    /// Maximum absolute difference between the paired final outputs.
    pub max_abs_error: f64,
    /// Maximum relative difference between the paired final outputs.
    pub max_rel_error: f64,
}

/// Cross-family, cross-batch evidence for continuous-batch decode fusion.
#[derive(Debug, Clone, serde::Serialize)]
pub struct BatchedMegakernelMatrixReport {
    /// Stable schema identifier for the matrix wrapper.
    pub schema: &'static str,
    /// Marketplace SKU shared by every case.
    pub gpu_sku: String,
    /// Request counts measured for every topology.
    pub batch_sizes: Vec<u32>,
    /// Number of warmup pairs per topology and batch size.
    pub warmup_pairs: u32,
    /// Number of measured pairs per topology and batch size.
    pub measured_pairs: u32,
    /// Decode steps in every timed trial.
    pub steps_per_trial: u32,
    /// One independently paired report per topology and batch size.
    pub cases: Vec<BatchedMegakernelAbReport>,
    /// Cells that failed compilation, execution, parity, or launch validation.
    pub failures: Vec<ConfidenceExperimentFailure>,
}

/// GPU A/B telemetry for the greedy ragged-prefill output boundary.
#[derive(Debug, Clone, serde::Serialize)]
pub struct GreedyPrefillBoundaryReport {
    /// Stable result schema.
    pub schema: &'static str,
    /// Alternating warmup pairs excluded from telemetry.
    pub warmup_pairs: u32,
    /// Alternating measured pairs.
    pub measured_pairs: u32,
    /// Packed prompt rows processed by the LM head.
    pub prompt_rows: usize,
    /// Terminal rows actually reduced by indexed ArgMax.
    pub selected_rows: usize,
    /// Vocabulary width.
    pub vocab_size: usize,
    /// Full-logits baseline timings.
    pub logits_elapsed_ns: Vec<u64>,
    /// Indexed-ArgMax timings.
    pub indexed_elapsed_ns: Vec<u64>,
    /// Median full-logits timing.
    pub logits_median_ns: u64,
    /// Median indexed-ArgMax timing.
    pub indexed_median_ns: u64,
    /// `logits median / indexed median`.
    pub speedup: f64,
    /// Device-to-host bytes materialized by the baseline.
    pub baseline_dtoh_bytes: usize,
    /// Device-to-host bytes materialized by indexed ArgMax.
    pub indexed_dtoh_bytes: usize,
}

/// One representative exact-quality prefill MatMul shape.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ExactPrefillTilingCaseReport {
    /// Runtime row count.
    pub m: usize,
    /// Output width.
    pub n: usize,
    /// Reduction width.
    pub k: usize,
    /// Timings for the established K=16 tile.
    pub k16_elapsed_ns: Vec<u64>,
    /// Timings for the wider K=32 tile.
    pub k32_elapsed_ns: Vec<u64>,
    /// Median K=16 timing.
    pub k16_median_ns: u64,
    /// Median K=32 timing.
    pub k32_median_ns: u64,
    /// `k16 median / k32 median`.
    pub speedup: f64,
    /// Maximum absolute output difference across the last paired run.
    pub max_abs_error: f64,
    /// Maximum relative output difference across the last paired run.
    pub max_rel_error: f64,
}

/// Cross-shape A/B telemetry for the exact BF16-weight prefill fallback.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ExactPrefillTilingReport {
    /// Stable result schema.
    pub schema: &'static str,
    /// Marketplace SKU reported by the campaign environment.
    pub gpu_sku: String,
    /// CUDA architecture selected by the engine.
    pub cuda_arch: String,
    /// Alternating warmup pairs excluded from telemetry.
    pub warmup_pairs: u32,
    /// Alternating measured pairs per shape.
    pub measured_pairs: u32,
    /// Square attention-style and expansion MLP-style shapes.
    pub cases: Vec<ExactPrefillTilingCaseReport>,
    /// Shapes that failed compilation, execution, or exact parity.
    pub failures: Vec<ConfidenceExperimentFailure>,
    /// Geometric mean of the per-shape median speedups.
    pub geometric_mean_speedup: f64,
}

/// One representative single-row BF16 projection shape.
#[derive(Debug, Clone, serde::Serialize)]
pub struct PackedBf16GemvCaseReport {
    /// Runtime topology exercised by both arms.
    pub topology: &'static str,
    /// Output width.
    pub n: usize,
    /// Reduction width.
    pub k: usize,
    /// Timings for the established scalar BF16-load kernel.
    pub scalar_elapsed_ns: Vec<u64>,
    /// Timings for the pair-loaded BF16 companion.
    pub packed_elapsed_ns: Vec<u64>,
    /// Scalar physical launches observed while timing the scalar engine.
    pub scalar_arm_scalar_launches: u64,
    /// Packed physical launches observed while timing the scalar engine.
    pub scalar_arm_packed_launches: u64,
    /// Scalar physical launches observed while timing the packed engine.
    pub packed_arm_scalar_launches: u64,
    /// Packed physical launches observed while timing the packed engine.
    pub packed_arm_packed_launches: u64,
    /// Median scalar-kernel timing.
    pub scalar_median_ns: u64,
    /// Median packed-kernel timing.
    pub packed_median_ns: u64,
    /// `scalar median / packed median`.
    pub speedup: f64,
    /// Maximum absolute difference across the last paired outputs.
    pub max_abs_error: f64,
    /// Maximum relative difference across the last paired outputs.
    pub max_rel_error: f64,
}

/// Cross-shape A/B telemetry for pair-loaded BF16 decode GEMV.
#[derive(Debug, Clone, serde::Serialize)]
pub struct PackedBf16GemvReport {
    /// Stable result schema.
    pub schema: &'static str,
    /// Marketplace SKU reported by the campaign environment.
    pub gpu_sku: String,
    /// CUDA architecture selected by the engine.
    pub cuda_arch: String,
    /// Alternating warmup pairs excluded from telemetry.
    pub warmup_pairs: u32,
    /// Alternating measured pairs per shape.
    pub measured_pairs: u32,
    /// Standalone and fused attention/MLP projection topologies.
    pub cases: Vec<PackedBf16GemvCaseReport>,
    /// Topologies that failed compilation, execution, or numerical parity.
    pub failures: Vec<ConfidenceExperimentFailure>,
    /// Geometric mean of the per-shape median speedups.
    pub geometric_mean_speedup: f64,
}

fn median_u64(values: &[u64]) -> u64 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let middle = sorted.len() / 2;
    if sorted.len() % 2 == 0 {
        sorted[middle - 1] / 2
            + sorted[middle] / 2
            + (sorted[middle - 1] % 2 + sorted[middle] % 2) / 2
    } else {
        sorted[middle]
    }
}

fn run_packed_bf16_gemv_arm(
    engine: &Engine,
    inputs: &HashMap<TensorId, Vec<f32>>,
) -> Result<(Vec<f32>, u64)> {
    let started = std::time::Instant::now();
    let output = engine.run_module(inputs)?;
    let elapsed_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    Ok((output, elapsed_ns))
}

/// Compare scalar and pair-loaded BF16 decode GEMV on attention and MLP
/// projection shapes. Each arm owns an independently compiled engine so the
/// compile-time symbol selection cannot change during the alternating trials.
pub fn run_packed_bf16_gemv_ab(
    measured_pairs: u32,
    warmup_pairs: u32,
) -> Result<PackedBf16GemvReport> {
    anyhow::ensure!(measured_pairs > 0, "measured_pairs must be positive");
    let _env_lock = L1_ENV_LOCK
        .lock()
        .map_err(|_| anyhow::anyhow!("L1 precision environment lock poisoned"))?;
    let _bf16 = EnvOverride::set("SMID_BF16_MATMUL", "1");
    let _bf16_activations = EnvOverride::unset("SMID_BF16_MATMUL_ACTIVATIONS");
    let _device = EnvOverride::set("SMID_DEVICE_ACTIVATIONS", "1");
    let _fused = EnvOverride::set("SMID_FUSED_MATMUL", "1");

    struct Case {
        topology: &'static str,
        widths: &'static [usize],
        silu: bool,
    }
    const CASES: [Case; 4] = [
        Case {
            topology: "standalone-attention",
            widths: &[4_096],
            silu: false,
        },
        Case {
            topology: "standalone-mlp",
            widths: &[11_008],
            silu: false,
        },
        Case {
            topology: "fused-silu-mlp",
            widths: &[11_008],
            silu: true,
        },
        Case {
            topology: "fused-qkv-gqa",
            widths: &[4_096, 1_024, 1_024],
            silu: false,
        },
    ];
    const K: usize = 4_096;
    let mut reports = Vec::with_capacity(CASES.len());
    let mut failures = Vec::new();
    let mut cuda_arch = None;
    for (case_index, case) in CASES.iter().enumerate() {
        let result = (|| -> Result<PackedBf16GemvCaseReport> {
            let projection = |id: u32, output: u32, n: usize, weight_name: String| Node {
                id: NodeId(id),
                op: Op::MatMul(MatMul {
                    m: 1,
                    n: n as u32,
                    k: K as u32,
                    a_dtype: DType::F32,
                    b_dtype: DType::F32,
                    c_dtype: DType::F32,
                    b_is_weight: true,
                    weight_name: Some(weight_name),
                }),
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(output)],
            };
            let (nodes, outputs) = if case.silu {
                (
                    vec![
                        projection(0, 1, case.widths[0], "projection.0.weight".into()),
                        Node {
                            id: NodeId(1),
                            op: Op::Elementwise(Elementwise {
                                expr: ElementwiseExpr::Silu,
                            }),
                            inputs: vec![TensorId(1)],
                            outputs: vec![TensorId(2)],
                        },
                    ],
                    vec![TensorId(2)],
                )
            } else {
                let nodes = case
                    .widths
                    .iter()
                    .enumerate()
                    .map(|(index, &width)| {
                        projection(
                            index as u32,
                            index as u32 + 1,
                            width,
                            format!("projection.{index}.weight"),
                        )
                    })
                    .collect::<Vec<_>>();
                let outputs = (1..=case.widths.len() as u32).map(TensorId).collect();
                (nodes, outputs)
            };
            let module = IrModule {
                inputs: vec![TensorId(0)],
                outputs,
                nodes,
            };
            let weights = case
                .widths
                .iter()
                .enumerate()
                .map(|(projection_index, &width)| {
                    let weight = (0..width * K)
                        .map(|i| {
                            let mixed = i
                                .wrapping_mul(1_103_515_245)
                                .wrapping_add(case_index * 97 + projection_index * 17);
                            ((mixed % 257) as f32 - 128.0) / 512.0
                        })
                        .collect::<Vec<_>>();
                    (format!("projection.{projection_index}.weight"), weight)
                })
                .collect::<HashMap<_, _>>();
            let input = (0..K)
                .map(|i| {
                    let mixed = i.wrapping_mul(16_807).wrapping_add(case_index * 31);
                    ((mixed % 193) as f32 - 96.0) / 256.0
                })
                .collect::<Vec<_>>();
            let scalar_engine = {
                let _packed = EnvOverride::unset("SMID_PACKED_BF16_GEMV");
                Engine::compile_cuda_with_weights(&module, &weights)?
            };
            let packed_engine = {
                let _packed = EnvOverride::set("SMID_PACKED_BF16_GEMV", "1");
                Engine::compile_cuda_with_weights(&module, &weights)?
            };
            anyhow::ensure!(
                scalar_engine.cuda_dev().is_some() && packed_engine.cuda_dev().is_some(),
                "packed BF16 GEMV A/B requires CUDA"
            );
            anyhow::ensure!(
                (0..case.widths.len() as u32).all(|node_id| {
                    scalar_engine.has_bf16_device_weight(NodeId(node_id))
                        && scalar_engine.has_gemv_kernel(NodeId(node_id))
                        && packed_engine.has_bf16_device_weight(NodeId(node_id))
                        && packed_engine.has_gemv_kernel(NodeId(node_id))
                }),
                "packed BF16 GEMV A/B did not register both BF16 decode engines"
            );
            cuda_arch
                .get_or_insert_with(|| packed_engine.cuda_arch().unwrap_or("unknown").to_owned());
            let inputs = HashMap::from([(TensorId(0), input)]);
            let n = case.widths.iter().sum::<usize>();
            let k = K;

            for pair in 0..warmup_pairs {
                let order = if pair % 2 == 0 {
                    [&scalar_engine, &packed_engine]
                } else {
                    [&packed_engine, &scalar_engine]
                };
                for engine in order {
                    let _ = run_packed_bf16_gemv_arm(engine, &inputs)?;
                }
            }

            let mut scalar_elapsed_ns = Vec::with_capacity(measured_pairs as usize);
            let mut packed_elapsed_ns = Vec::with_capacity(measured_pairs as usize);
            let mut scalar_output = Vec::new();
            let mut packed_output = Vec::new();
            let mut scalar_arm_scalar_launches = 0u64;
            let mut scalar_arm_packed_launches = 0u64;
            let mut packed_arm_scalar_launches = 0u64;
            let mut packed_arm_packed_launches = 0u64;
            for pair in 0..measured_pairs {
                let order = if pair % 2 == 0 {
                    [(false, &scalar_engine), (true, &packed_engine)]
                } else {
                    [(true, &packed_engine), (false, &scalar_engine)]
                };
                for (packed, engine) in order {
                    // Prime the same arm immediately before its timed sample.
                    // Without this, AB/BA alternation makes the first arm of
                    // every pair inherit its own hot L2 weight allocation from
                    // the preceding pair while the second arm reads a cold,
                    // independently allocated copy. On L4 that produced an
                    // artificial 3x sawtooth whose winner was determined only
                    // by order. Production decode repeatedly uses one engine,
                    // so arm-local conditioning is the representative state.
                    let _ = run_packed_bf16_gemv_arm(engine, &inputs)?;
                    let launches_before = (
                        engine.scalar_bf16_gemv_launch_count(),
                        engine.packed_bf16_gemv_launch_count(),
                    );
                    let (output, elapsed_ns) = run_packed_bf16_gemv_arm(engine, &inputs)?;
                    let launches_after = (
                        engine.scalar_bf16_gemv_launch_count(),
                        engine.packed_bf16_gemv_launch_count(),
                    );
                    let scalar_delta = launches_after.0.saturating_sub(launches_before.0);
                    let packed_delta = launches_after.1.saturating_sub(launches_before.1);
                    if packed {
                        packed_elapsed_ns.push(elapsed_ns);
                        packed_output = output;
                        packed_arm_scalar_launches += scalar_delta;
                        packed_arm_packed_launches += packed_delta;
                    } else {
                        scalar_elapsed_ns.push(elapsed_ns);
                        scalar_output = output;
                        scalar_arm_scalar_launches += scalar_delta;
                        scalar_arm_packed_launches += packed_delta;
                    }
                }
            }
            let compare = reference::compare(&packed_output, &scalar_output, 2e-5, 2e-4);
            anyhow::ensure!(
                compare.mismatched_samples.is_empty(),
                "packed BF16 GEMV output mismatch for n={n} k={k}: max_abs={:.3e} max_rel={:.3e}",
                compare.max_abs_error,
                compare.max_rel_error
            );
            let scalar_median_ns = median_u64(&scalar_elapsed_ns);
            let packed_median_ns = median_u64(&packed_elapsed_ns);
            Ok(PackedBf16GemvCaseReport {
                topology: case.topology,
                n,
                k,
                scalar_elapsed_ns,
                packed_elapsed_ns,
                scalar_arm_scalar_launches,
                scalar_arm_packed_launches,
                packed_arm_scalar_launches,
                packed_arm_packed_launches,
                scalar_median_ns,
                packed_median_ns,
                speedup: scalar_median_ns as f64 / packed_median_ns.max(1) as f64,
                max_abs_error: compare.max_abs_error,
                max_rel_error: compare.max_rel_error,
            })
        })();
        match result {
            Ok(report) => reports.push(report),
            Err(error) => failures.push(ConfidenceExperimentFailure {
                experiment: "packed-bf16-gemv",
                topology: Some(case.topology),
                batch_size: None,
                error: format!("{error:#}"),
            }),
        }
    }
    let geometric_mean_speedup = if reports.is_empty() {
        0.0
    } else {
        (reports.iter().map(|case| case.speedup.ln()).sum::<f64>() / reports.len() as f64).exp()
    };
    Ok(PackedBf16GemvReport {
        schema: "smid.packed-bf16-gemv-ab.v2",
        gpu_sku: std::env::var("SMID_GPU_SKU")
            .or_else(|_| std::env::var("SMID_TARGET"))
            .unwrap_or_else(|_| "unknown".into()),
        cuda_arch: cuda_arch.unwrap_or_else(|| "unknown".into()),
        warmup_pairs,
        measured_pairs,
        cases: reports,
        failures,
        geometric_mean_speedup,
    })
}

fn run_exact_prefill_tiling_arm(
    engine: &Engine,
    inputs: &HashMap<TensorId, Vec<f32>>,
    k_tile: u32,
) -> Result<(Vec<f32>, u64)> {
    let tile = k_tile.to_string();
    let _tile = EnvOverride::set("SMID_BF16_GEMM_K_TILE", &tile);
    let started = std::time::Instant::now();
    let output = engine.run_module(inputs)?;
    let elapsed_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    Ok((output, elapsed_ns))
}

/// Compare two exact SIMT prefill tiles on representative attention and MLP
/// projection shapes. Both arms reuse one compiled engine per shape and run in
/// alternating order to reduce clock and thermal drift.
pub fn run_exact_prefill_tiling_ab(
    measured_pairs: u32,
    warmup_pairs: u32,
) -> Result<ExactPrefillTilingReport> {
    anyhow::ensure!(measured_pairs > 0, "measured_pairs must be positive");
    let _env_lock = L1_ENV_LOCK
        .lock()
        .map_err(|_| anyhow::anyhow!("L1 precision environment lock poisoned"))?;
    let _bf16 = EnvOverride::set("SMID_BF16_MATMUL", "1");
    let _bf16_activations = EnvOverride::unset("SMID_BF16_MATMUL_ACTIVATIONS");
    let _device = EnvOverride::set("SMID_DEVICE_ACTIVATIONS", "1");
    let _fused = EnvOverride::unset("SMID_FUSED_MATMUL");

    const SHAPES: [(&str, usize, usize, usize); 2] = [
        ("attention-projection", 257, 2_048, 1_024),
        ("mlp-projection", 129, 4_096, 1_024),
    ];
    let mut reports = Vec::with_capacity(SHAPES.len());
    let mut failures = Vec::new();
    let mut cuda_arch = None;
    for (case_index, (topology, m, n, k)) in SHAPES.into_iter().enumerate() {
        let result = (|| -> Result<ExactPrefillTilingCaseReport> {
            let module = IrModule {
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
                nodes: vec![Node {
                    id: NodeId(0),
                    op: Op::MatMul(MatMul {
                        m: 1,
                        n: n as u32,
                        k: k as u32,
                        a_dtype: DType::F32,
                        b_dtype: DType::F32,
                        c_dtype: DType::F32,
                        b_is_weight: true,
                        weight_name: Some("projection.weight".into()),
                    }),
                    inputs: vec![TensorId(0)],
                    outputs: vec![TensorId(1)],
                }],
            };
            let weight = (0..n * k)
                .map(|i| {
                    let mixed = i.wrapping_mul(1_103_515_245).wrapping_add(case_index * 97);
                    ((mixed % 257) as f32 - 128.0) / 512.0
                })
                .collect::<Vec<_>>();
            let input = (0..m * k)
                .map(|i| {
                    let mixed = i.wrapping_mul(16_807).wrapping_add(case_index * 31);
                    ((mixed % 193) as f32 - 96.0) / 256.0
                })
                .collect::<Vec<_>>();
            let weights = HashMap::from([("projection.weight".into(), weight)]);
            let engine = Engine::compile_cuda_with_weights(&module, &weights)?;
            anyhow::ensure!(
                engine.cuda_dev().is_some(),
                "exact prefill tiling A/B requires CUDA"
            );
            anyhow::ensure!(
                engine.has_bf16_device_weight(NodeId(0)) && engine.has_exact_k32_kernel(NodeId(0)),
                "exact prefill tiling A/B did not register both BF16 variants"
            );
            cuda_arch.get_or_insert_with(|| engine.cuda_arch().unwrap_or("unknown").to_owned());
            let inputs = HashMap::from([(TensorId(0), input)]);

            for pair in 0..warmup_pairs {
                let order = if pair % 2 == 0 { [16, 32] } else { [32, 16] };
                for k_tile in order {
                    let _ = run_exact_prefill_tiling_arm(&engine, &inputs, k_tile)?;
                }
            }

            let mut k16_elapsed_ns = Vec::with_capacity(measured_pairs as usize);
            let mut k32_elapsed_ns = Vec::with_capacity(measured_pairs as usize);
            let mut k16_output = Vec::new();
            let mut k32_output = Vec::new();
            for pair in 0..measured_pairs {
                let order = if pair % 2 == 0 { [16, 32] } else { [32, 16] };
                for k_tile in order {
                    let (output, elapsed_ns) =
                        run_exact_prefill_tiling_arm(&engine, &inputs, k_tile)?;
                    if k_tile == 32 {
                        k32_elapsed_ns.push(elapsed_ns);
                        k32_output = output;
                    } else {
                        k16_elapsed_ns.push(elapsed_ns);
                        k16_output = output;
                    }
                }
            }
            let compare = reference::compare(&k32_output, &k16_output, 0.0, 0.0);
            anyhow::ensure!(
            compare.passed,
            "exact prefill K=32 output mismatch for m={m} n={n} k={k}: max_abs={:.3e} max_rel={:.3e}",
            compare.max_abs_error,
            compare.max_rel_error
        );
            let k16_median_ns = median_u64(&k16_elapsed_ns);
            let k32_median_ns = median_u64(&k32_elapsed_ns);
            Ok(ExactPrefillTilingCaseReport {
                m,
                n,
                k,
                k16_elapsed_ns,
                k32_elapsed_ns,
                k16_median_ns,
                k32_median_ns,
                speedup: k16_median_ns as f64 / k32_median_ns.max(1) as f64,
                max_abs_error: compare.max_abs_error,
                max_rel_error: compare.max_rel_error,
            })
        })();
        match result {
            Ok(report) => reports.push(report),
            Err(error) => failures.push(ConfidenceExperimentFailure {
                experiment: "exact-prefill",
                topology: Some(topology),
                batch_size: None,
                error: format!("{error:#}"),
            }),
        }
    }
    let geometric_mean_speedup = if reports.is_empty() {
        0.0
    } else {
        (reports.iter().map(|case| case.speedup.ln()).sum::<f64>() / reports.len() as f64).exp()
    };
    Ok(ExactPrefillTilingReport {
        schema: "smid.exact-prefill-tiling-ab.v1",
        gpu_sku: std::env::var("SMID_GPU_SKU")
            .or_else(|_| std::env::var("SMID_TARGET"))
            .unwrap_or_else(|_| "unknown".into()),
        cuda_arch: cuda_arch.unwrap_or_else(|| "unknown".into()),
        warmup_pairs,
        measured_pairs,
        cases: reports,
        failures,
        geometric_mean_speedup,
    })
}

fn run_greedy_prefill_boundary_arm(
    engine: &Engine,
    refs: &[&[u32]],
    positions: &[u32],
    indexed: bool,
) -> Result<(Vec<u32>, u64)> {
    let mut caches = vec![RequestKvCache::new(); refs.len()];
    let started = std::time::Instant::now();
    if indexed {
        let tokens = engine.run_batched_prefill_tokens(refs, positions, &mut caches)?;
        let elapsed_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        Ok((tokens, elapsed_ns))
    } else {
        let logits = engine.run_batched_prefill_logits(refs, positions, &mut caches)?;
        let elapsed_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let tokens = logits
            .iter()
            .map(|row| smid_runtime::sampling::greedy_argmax(row))
            .collect();
        Ok((tokens, elapsed_ns))
    }
}

/// Compare the historical full-logits prefill boundary with terminal-row
/// indexed ArgMax on the same engine and deterministic ragged batch.
pub fn run_greedy_prefill_boundary_ab(
    measured_pairs: u32,
    warmup_pairs: u32,
) -> Result<GreedyPrefillBoundaryReport> {
    anyhow::ensure!(measured_pairs > 0, "measured_pairs must be positive");
    let _env_lock = L1_ENV_LOCK
        .lock()
        .map_err(|_| anyhow::anyhow!("L1 precision environment lock poisoned"))?;
    let _bf16 = EnvOverride::set("SMID_BF16_MATMUL", "1");
    let _bf16_activations = EnvOverride::unset("SMID_BF16_MATMUL_ACTIVATIONS");
    let _device = EnvOverride::set("SMID_DEVICE_ACTIVATIONS", "1");

    const INPUT_VOCAB: usize = 16;
    const HIDDEN: usize = 320;
    const VOCAB: usize = 513;
    let module = IrModule {
        inputs: vec![TensorId(0)],
        outputs: vec![TensorId(3)],
        nodes: vec![
            Node {
                id: NodeId(0),
                op: Op::Gather(Gather {
                    vocab_size: INPUT_VOCAB as u32,
                    embedding_dim: HIDDEN as u32,
                }),
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
            },
            Node {
                id: NodeId(1),
                op: Op::MatMul(MatMul {
                    m: 1,
                    n: VOCAB as u32,
                    k: HIDDEN as u32,
                    a_dtype: DType::F32,
                    b_dtype: DType::F32,
                    c_dtype: DType::F32,
                    b_is_weight: true,
                    weight_name: Some("lm_head.weight".into()),
                }),
                inputs: vec![TensorId(1)],
                outputs: vec![TensorId(2)],
            },
            Node {
                id: NodeId(2),
                op: Op::Reduce(Reduce {
                    dim: 1,
                    op: ReduceOp::Argmax,
                }),
                inputs: vec![TensorId(2)],
                outputs: vec![TensorId(3)],
            },
        ],
    };
    let embedding = (0..INPUT_VOCAB * HIDDEN)
        .map(|i| ((i * 17 % 101) as f32 - 50.0) / 64.0)
        .collect();
    let lm_head = (0..VOCAB * HIDDEN)
        .map(|i| ((i * 29 % 127) as f32 - 63.0) / 128.0)
        .collect();
    let weights = HashMap::from([
        ("model.embed_tokens.weight".into(), embedding),
        ("lm_head.weight".into(), lm_head),
    ]);
    let engine = Engine::compile_cuda_with_weights(&module, &weights)?;
    anyhow::ensure!(
        engine.cuda_dev().is_some(),
        "greedy prefill boundary A/B requires CUDA"
    );
    let prompts = [
        (0..257)
            .map(|i| (i % INPUT_VOCAB) as u32)
            .collect::<Vec<_>>(),
        (0..129).map(|i| ((i + 3) % INPUT_VOCAB) as u32).collect(),
        (0..65).map(|i| ((i + 7) % INPUT_VOCAB) as u32).collect(),
    ];
    let refs = prompts.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let positions = [0, 11, 29];
    for pair in 0..warmup_pairs {
        let order = if pair % 2 == 0 {
            [false, true]
        } else {
            [true, false]
        };
        let mut baseline = Vec::new();
        let mut indexed = Vec::new();
        for enabled in order {
            let (tokens, _) = run_greedy_prefill_boundary_arm(&engine, &refs, &positions, enabled)?;
            if enabled {
                indexed = tokens;
            } else {
                baseline = tokens;
            }
        }
        anyhow::ensure!(
            indexed == baseline,
            "indexed greedy prefill differs from full-logits baseline during warmup"
        );
    }
    let mut logits_ns = Vec::with_capacity(measured_pairs as usize);
    let mut indexed_ns = Vec::with_capacity(measured_pairs as usize);
    for pair in 0..measured_pairs {
        let order = if pair % 2 == 0 {
            [false, true]
        } else {
            [true, false]
        };
        let mut baseline = Vec::new();
        let mut indexed = Vec::new();
        for enabled in order {
            let (tokens, elapsed_ns) =
                run_greedy_prefill_boundary_arm(&engine, &refs, &positions, enabled)?;
            if enabled {
                indexed_ns.push(elapsed_ns);
                indexed = tokens;
            } else {
                logits_ns.push(elapsed_ns);
                baseline = tokens;
            }
        }
        anyhow::ensure!(
            indexed == baseline,
            "indexed greedy prefill differs from full-logits baseline"
        );
    }
    let prompt_rows = prompts.iter().map(Vec::len).sum::<usize>();
    let logits_median = median_u64(&logits_ns);
    let indexed_median = median_u64(&indexed_ns);
    Ok(GreedyPrefillBoundaryReport {
        schema: "smid.greedy-prefill-ab.v1",
        warmup_pairs,
        measured_pairs,
        prompt_rows,
        selected_rows: refs.len(),
        vocab_size: VOCAB,
        logits_elapsed_ns: logits_ns,
        indexed_elapsed_ns: indexed_ns,
        logits_median_ns: logits_median,
        indexed_median_ns: indexed_median,
        speedup: logits_median as f64 / indexed_median.max(1) as f64,
        baseline_dtoh_bytes: prompt_rows * VOCAB * std::mem::size_of::<f32>(),
        indexed_dtoh_bytes: refs.len() * std::mem::size_of::<f32>(),
    })
}

fn run_decode_megakernel_arm(
    engine: &mut Engine,
    case: &KernelCase,
    enabled: bool,
    steps: u32,
) -> Result<(Vec<f32>, u64, MegakernelLaunchCounts)> {
    let _mode = EnvOverride::set(
        "SMID_FUSED_DECODE_MEGAKERNEL",
        if enabled { "1" } else { "0" },
    );
    let base_input = bytes_to_f32_vec(
        case.extra_input_bytes
            .first()
            .context("decode megakernel case has no activation input")?,
    );
    let mut inputs = HashMap::from([(case.module.inputs[0], bytes_to_f32_vec(&case.input_bytes))]);
    let mut cache = RequestKvCache::new();
    let before = MegakernelLaunchCounts::read(engine);
    let started = std::time::Instant::now();
    let mut output = Vec::new();
    for step in 0..steps {
        inputs.insert(
            case.module.inputs[1],
            attention_history_row(&base_input, step, 0.01),
        );
        output = engine.run_module_with_kv_cache(&inputs, step, &mut cache)?;
    }
    let elapsed_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let launches = MegakernelLaunchCounts::read(engine).delta(before);
    Ok((output, elapsed_ns, launches))
}

fn run_batched_decode_megakernel_arm(
    engine: &mut Engine,
    case: &KernelCase,
    enabled: bool,
    batch_size: u32,
    steps: u32,
) -> Result<(Vec<f32>, u64, MegakernelLaunchCounts)> {
    let _mode = EnvOverride::set(
        "SMID_FUSED_DECODE_MEGAKERNEL",
        if enabled { "1" } else { "0" },
    );
    let batch_size = usize::try_from(batch_size).context("batch size exceeds usize")?;
    anyhow::ensure!(batch_size > 1, "batched megakernel requires batch size > 1");
    let base_input = bytes_to_f32_vec(
        case.extra_input_bytes
            .first()
            .context("decode megakernel case has no activation input")?,
    );
    let mut inputs = HashMap::from([(case.module.inputs[0], vec![0.0; batch_size])]);
    let mut caches = vec![RequestKvCache::new(); batch_size];
    let before = MegakernelLaunchCounts::read(engine);
    let started = std::time::Instant::now();
    let mut output = Vec::new();
    for step in 0..steps {
        let mut packed_input = Vec::with_capacity(batch_size * base_input.len());
        for request in 0..batch_size {
            packed_input.extend(attention_history_row(
                &base_input,
                step,
                0.01 + request as f32 * 0.002,
            ));
        }
        inputs.insert(case.module.inputs[1], packed_input);
        output = engine.run_module_with_batched_kv_caches(&inputs, step, &mut caches)?;
    }
    let elapsed_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let launches = MegakernelLaunchCounts::read(engine).delta(before);
    Ok((output, elapsed_ns, launches))
}

fn decode_megakernel_weights(case: &KernelCase) -> Result<HashMap<String, Vec<f32>>> {
    anyhow::ensure!(
        is_fused_decode_case(&case.op_kind) && case.shape.len() >= 4,
        "{} is not a supported decode megakernel case",
        case.name
    );
    let packed = bytes_to_f32_vec(&case.weight_bytes);
    let num_heads = case.shape[0] as usize;
    let num_kv_heads = case.shape[1] as usize;
    let head_dim = case.shape[2] as usize;
    let hidden_size = case.shape[3] as usize;
    let q_width = num_heads * head_dim;
    let kv_width = num_kv_heads * head_dim;
    let q_values = q_width * hidden_size;
    let kv_values = kv_width * hidden_size;
    let projection_end = q_values + 2 * kv_values;
    let trailing_values = if is_bias_decode_case(&case.op_kind) {
        q_width + 2 * kv_width
    } else if is_qk_norm_decode_case(&case.op_kind) {
        2 * head_dim
    } else {
        0
    };
    anyhow::ensure!(
        packed.len() == projection_end + trailing_values,
        "{} packed {} values, expected {} projection + {} auxiliary values",
        case.name,
        packed.len(),
        projection_end,
        trailing_values
    );
    let mut weights = HashMap::from([
        ("WQ".into(), packed[..q_values].to_vec()),
        ("WK".into(), packed[q_values..q_values + kv_values].to_vec()),
        (
            "WV".into(),
            packed[q_values + kv_values..projection_end].to_vec(),
        ),
    ]);
    if is_bias_decode_case(&case.op_kind) {
        weights.insert(
            "BQ".into(),
            packed[projection_end..projection_end + q_width].to_vec(),
        );
        weights.insert(
            "BK".into(),
            packed[projection_end + q_width..projection_end + q_width + kv_width].to_vec(),
        );
        weights.insert(
            "BV".into(),
            packed[projection_end + q_width + kv_width..].to_vec(),
        );
    } else if is_qk_norm_decode_case(&case.op_kind) {
        weights.insert(
            "QNorm".into(),
            packed[projection_end..projection_end + head_dim].to_vec(),
        );
        weights.insert("KNorm".into(), packed[projection_end + head_dim..].to_vec());
    }
    Ok(weights)
}

/// Run one alternating, same-engine comparison of a split decode path and the
/// full one-launch megakernel.
///
/// Every trial starts with a fresh request cache and executes the same
/// deterministic token sequence. Alternating arm order limits thermal and
/// clock drift, while compiling only once holds code generation, weights, and
/// device selection constant.
fn run_decode_megakernel_case_ab(
    topology: &'static str,
    case: KernelCase,
    measured_pairs: u32,
    warmup_pairs: u32,
    steps_per_trial: u32,
) -> Result<MegakernelAbReport> {
    let weights = decode_megakernel_weights(&case)?;
    let mut engine = Engine::compile_cuda_with_weights(&case.module, &weights)?;
    run_decode_megakernel_case_ab_with_engine(
        &mut engine,
        topology,
        &case,
        measured_pairs,
        warmup_pairs,
        steps_per_trial,
    )
}

fn run_decode_megakernel_case_ab_with_engine(
    engine: &mut Engine,
    topology: &'static str,
    case: &KernelCase,
    measured_pairs: u32,
    warmup_pairs: u32,
    steps_per_trial: u32,
) -> Result<MegakernelAbReport> {
    anyhow::ensure!(measured_pairs > 0, "measured_pairs must be positive");
    anyhow::ensure!(steps_per_trial > 0, "steps_per_trial must be positive");
    let strict = std::env::var("SMID_STRICT_KERNELS").as_deref() == Ok("1");
    anyhow::ensure!(
        engine.cuda_dev().is_some() || !strict,
        "strict megakernel A/B requires an initialized CUDA device"
    );
    anyhow::ensure!(
        engine.cuda_dev().is_some(),
        "decode megakernel A/B requires CUDA; run it in an L1/L2 GPU confidence job"
    );
    let cuda_arch = engine.cuda_arch().unwrap_or("unknown").to_owned();

    for pair in 0..warmup_pairs {
        let order = if pair % 2 == 0 {
            [false, true]
        } else {
            [true, false]
        };
        for enabled in order {
            let _ = run_decode_megakernel_arm(engine, case, enabled, steps_per_trial)?;
        }
    }

    let mut baseline_ns = Vec::with_capacity(measured_pairs as usize);
    let mut megakernel_ns = Vec::with_capacity(measured_pairs as usize);
    let mut baseline_launches = MegakernelLaunchCounts::default();
    let mut megakernel_launches = MegakernelLaunchCounts::default();
    let mut paired_baseline = Vec::new();
    let mut paired_megakernel = Vec::new();
    for pair in 0..measured_pairs {
        let order = if pair % 2 == 0 {
            [false, true]
        } else {
            [true, false]
        };
        for enabled in order {
            let (output, elapsed_ns, launches) =
                run_decode_megakernel_arm(engine, case, enabled, steps_per_trial)?;
            if enabled {
                megakernel_ns.push(elapsed_ns);
                megakernel_launches.add_assign(launches);
                paired_megakernel = output;
            } else {
                baseline_ns.push(elapsed_ns);
                baseline_launches.add_assign(launches);
                paired_baseline = output;
            }
        }
    }

    let compare = reference::compare(&paired_megakernel, &paired_baseline, case.rtol, case.atol);
    anyhow::ensure!(
        compare.passed,
        "decode megakernel A/B output mismatch: max_abs={:.3e} max_rel={:.3e}",
        compare.max_abs_error,
        compare.max_rel_error
    );
    let expected_steps = u64::from(measured_pairs) * u64::from(steps_per_trial);
    anyhow::ensure!(
        baseline_launches.full_decode == 0
            && baseline_launches.fused == 2 * expected_steps
            && baseline_launches.parallel_qkv == expected_steps
            && baseline_launches.rope_attention == expected_steps
            && baseline_launches.kv_append == expected_steps,
        "invalid split {topology} baseline telemetry: {baseline_launches:?}"
    );
    anyhow::ensure!(
        megakernel_launches.full_decode == expected_steps
            && megakernel_launches.fused == expected_steps
            && megakernel_launches.parallel_qkv == expected_steps
            && megakernel_launches.rope_attention == expected_steps
            && megakernel_launches.kv_append == expected_steps,
        "invalid one-launch megakernel telemetry: {megakernel_launches:?}"
    );

    let baseline_median = median_u64(&baseline_ns);
    let megakernel_median = median_u64(&megakernel_ns);
    let throughput =
        |median_ns: u64| f64::from(steps_per_trial) * 1_000_000_000.0 / median_ns.max(1) as f64;
    let baseline = MegakernelArmReport {
        enabled: false,
        elapsed_ns: baseline_ns,
        median_ns: baseline_median,
        tokens_per_second: throughput(baseline_median),
        launches: baseline_launches,
    };
    let megakernel = MegakernelArmReport {
        enabled: true,
        elapsed_ns: megakernel_ns,
        median_ns: megakernel_median,
        tokens_per_second: throughput(megakernel_median),
        launches: megakernel_launches,
    };
    Ok(MegakernelAbReport {
        schema: "smid.megakernel-ab.v1",
        topology,
        gpu_sku: std::env::var("SMID_GPU_SKU")
            .or_else(|_| std::env::var("SMID_TARGET"))
            .unwrap_or_else(|_| "unknown".into()),
        cuda_arch,
        warmup_pairs,
        measured_pairs,
        steps_per_trial,
        speedup: megakernel.tokens_per_second / baseline.tokens_per_second,
        baseline,
        megakernel,
        max_abs_error: compare.max_abs_error,
        max_rel_error: compare.max_rel_error,
    })
}

fn run_batched_decode_megakernel_case_ab_with_engine(
    engine: &mut Engine,
    topology: &'static str,
    case: &KernelCase,
    batch_size: u32,
    measured_pairs: u32,
    warmup_pairs: u32,
    steps_per_trial: u32,
) -> Result<BatchedMegakernelAbReport> {
    anyhow::ensure!(batch_size > 1, "batch_size must exceed one");
    anyhow::ensure!(measured_pairs > 0, "measured_pairs must be positive");
    anyhow::ensure!(steps_per_trial > 0, "steps_per_trial must be positive");
    anyhow::ensure!(
        engine.cuda_dev().is_some(),
        "batched decode megakernel A/B requires CUDA; run it in a GPU confidence job"
    );
    let cuda_arch = engine.cuda_arch().unwrap_or("unknown").to_owned();

    for pair in 0..warmup_pairs {
        let order = if pair % 2 == 0 {
            [false, true]
        } else {
            [true, false]
        };
        for enabled in order {
            let _ = run_batched_decode_megakernel_arm(
                engine,
                case,
                enabled,
                batch_size,
                steps_per_trial,
            )?;
        }
    }

    let mut baseline_ns = Vec::with_capacity(measured_pairs as usize);
    let mut megakernel_ns = Vec::with_capacity(measured_pairs as usize);
    let mut baseline_launches = MegakernelLaunchCounts::default();
    let mut megakernel_launches = MegakernelLaunchCounts::default();
    let mut paired_baseline = Vec::new();
    let mut paired_megakernel = Vec::new();
    for pair in 0..measured_pairs {
        let order = if pair % 2 == 0 {
            [false, true]
        } else {
            [true, false]
        };
        for enabled in order {
            let (output, elapsed_ns, launches) = run_batched_decode_megakernel_arm(
                engine,
                case,
                enabled,
                batch_size,
                steps_per_trial,
            )?;
            if enabled {
                megakernel_ns.push(elapsed_ns);
                megakernel_launches.add_assign(launches);
                paired_megakernel = output;
            } else {
                baseline_ns.push(elapsed_ns);
                baseline_launches.add_assign(launches);
                paired_baseline = output;
            }
        }
    }

    let compare = reference::compare(&paired_megakernel, &paired_baseline, case.rtol, case.atol);
    anyhow::ensure!(
        compare.passed,
        "batched decode megakernel A/B output mismatch at batch {batch_size}: max_abs={:.3e} max_rel={:.3e}",
        compare.max_abs_error,
        compare.max_rel_error
    );
    let expected_steps = u64::from(measured_pairs) * u64::from(steps_per_trial);
    anyhow::ensure!(
        valid_batched_split_launches(baseline_launches, expected_steps),
        "invalid split {topology} batch-{batch_size} telemetry: {baseline_launches:?}"
    );
    anyhow::ensure!(
        valid_batched_megakernel_launches(megakernel_launches, expected_steps),
        "invalid one-launch {topology} batch-{batch_size} telemetry: {megakernel_launches:?}"
    );

    let baseline_median = median_u64(&baseline_ns);
    let megakernel_median = median_u64(&megakernel_ns);
    let tokens_per_trial = f64::from(batch_size) * f64::from(steps_per_trial);
    let throughput = |median_ns: u64| tokens_per_trial * 1_000_000_000.0 / median_ns.max(1) as f64;
    let baseline = MegakernelArmReport {
        enabled: false,
        elapsed_ns: baseline_ns,
        median_ns: baseline_median,
        tokens_per_second: throughput(baseline_median),
        launches: baseline_launches,
    };
    let megakernel = MegakernelArmReport {
        enabled: true,
        elapsed_ns: megakernel_ns,
        median_ns: megakernel_median,
        tokens_per_second: throughput(megakernel_median),
        launches: megakernel_launches,
    };
    Ok(BatchedMegakernelAbReport {
        schema: "smid.batched-megakernel-ab.v1",
        topology,
        gpu_sku: std::env::var("SMID_GPU_SKU")
            .or_else(|_| std::env::var("SMID_TARGET"))
            .unwrap_or_else(|_| "unknown".into()),
        cuda_arch,
        batch_size,
        warmup_pairs,
        measured_pairs,
        steps_per_trial,
        speedup: megakernel.tokens_per_second / baseline.tokens_per_second,
        baseline,
        megakernel,
        max_abs_error: compare.max_abs_error,
        max_rel_error: compare.max_rel_error,
    })
}

const MEGAKERNEL_MATRIX_TOPOLOGIES: [&str; 6] = [
    "llama-mistral-standard-rope-attention",
    "qwen2-qkv-bias-rope-attention",
    "llama3-qkv-scaled-rope-attention",
    "qwen3-qkv-qk-rmsnorm-rope-attention",
    "gemma2-qkv-softcap-rope-attention",
    "gemma3-qkv-qk-rmsnorm-linear-rope-attention",
];

fn record_megakernel_topology_failure(
    single_failures: &mut Vec<ConfidenceExperimentFailure>,
    batched_failures: &mut Vec<ConfidenceExperimentFailure>,
    topology: &'static str,
    batch_sizes: &[u32],
    error: &anyhow::Error,
) {
    let error = format!("{error:#}");
    single_failures.push(ConfidenceExperimentFailure {
        experiment: "decode-megakernel",
        topology: Some(topology),
        batch_size: Some(1),
        error: error.clone(),
    });
    batched_failures.extend(
        batch_sizes
            .iter()
            .map(|&batch_size| ConfidenceExperimentFailure {
                experiment: "batched-decode-megakernel",
                topology: Some(topology),
                batch_size: Some(batch_size),
                error: error.clone(),
            }),
    );
}

fn production_megakernel_case(topology: &str, steps: u32) -> KernelCase {
    match topology {
        "llama-mistral-standard-rope-attention" => {
            KernelCase::fused_decode_qkv_rope_attention(32, 8, 128, 4096, steps, 0x5A20)
        }
        "qwen2-qkv-bias-rope-attention" => {
            KernelCase::fused_decode_qkv_bias_rope_attention(28, 4, 128, 3584, steps, 0x5A21)
        }
        "llama3-qkv-scaled-rope-attention" => {
            KernelCase::fused_decode_qkv_llama3_rope_attention(32, 8, 128, 4096, steps, 0x5A22)
        }
        "qwen3-qkv-qk-rmsnorm-rope-attention" => {
            KernelCase::fused_decode_qkv_qk_norm_rope_attention(32, 8, 128, 4096, steps, 0x5A23)
        }
        "gemma2-qkv-softcap-rope-attention" => {
            KernelCase::fused_decode_qkv_gemma2_softcap_attention(16, 8, 3584, steps, 0x5A24)
        }
        "gemma3-qkv-qk-rmsnorm-linear-rope-attention" => {
            KernelCase::fused_decode_qkv_qk_norm_linear_rope_attention(
                8, 4, 256, 2560, steps, 8.0, 0x5A25,
            )
        }
        _ => unreachable!("unknown built-in megakernel topology {topology}"),
    }
}

/// Run the legacy Qwen 3-only paired comparison.
///
/// New confidence batches should use [`run_decode_megakernel_matrix_ab`]; this
/// entry point remains stable for focused diagnostics and older callers.
pub fn run_decode_megakernel_ab(
    measured_pairs: u32,
    warmup_pairs: u32,
    steps_per_trial: u32,
) -> Result<MegakernelAbReport> {
    let _env_lock = L1_ENV_LOCK
        .lock()
        .map_err(|_| anyhow::anyhow!("L1 precision environment lock poisoned"))?;
    let _bf16 = EnvOverride::set("SMID_BF16_MATMUL", "1");
    let _bf16_activations = EnvOverride::unset("SMID_BF16_MATMUL_ACTIVATIONS");
    let _device = EnvOverride::set("SMID_DEVICE_ACTIVATIONS", "1");
    let _fused = EnvOverride::set("SMID_FUSED_MATMUL", "1");
    let topology = "qwen3-qkv-qk-rmsnorm-rope-attention";
    run_decode_megakernel_case_ab(
        topology,
        KernelCase::fused_decode_qkv_qk_norm_rope_attention(
            16,
            8,
            128,
            1024,
            steps_per_trial,
            0x5A17,
        ),
        measured_pairs,
        warmup_pairs,
        steps_per_trial,
    )
}

/// Run one paired decode-megakernel experiment for every supported major
/// model-family graph.
///
/// Cases are constructed, compiled, measured, and dropped sequentially to
/// keep host and device weight residency bounded by the largest single model
/// projection rather than the whole matrix.
pub fn run_decode_megakernel_matrix_ab(
    measured_pairs: u32,
    warmup_pairs: u32,
    steps_per_trial: u32,
) -> Result<MegakernelMatrixReport> {
    Ok(run_decode_megakernel_matrices_ab(measured_pairs, warmup_pairs, steps_per_trial, &[])?.0)
}

/// Run the batch-one family matrix and requested continuous-batch matrix while
/// compiling each family only once.
///
/// Batch sizes must be unique request counts in `2..=16`. The upper bound
/// matches the production scheduler's current admission limit.
pub fn run_decode_megakernel_matrices_ab(
    measured_pairs: u32,
    warmup_pairs: u32,
    steps_per_trial: u32,
    batch_sizes: &[u32],
) -> Result<(MegakernelMatrixReport, BatchedMegakernelMatrixReport)> {
    anyhow::ensure!(measured_pairs > 0, "measured_pairs must be positive");
    anyhow::ensure!(steps_per_trial > 0, "steps_per_trial must be positive");
    anyhow::ensure!(
        batch_sizes
            .iter()
            .all(|&batch_size| (2..=32).contains(&batch_size)),
        "continuous-batch sizes must be in 2..=32"
    );
    let unique_batch_sizes = batch_sizes
        .iter()
        .copied()
        .collect::<std::collections::BTreeSet<_>>();
    anyhow::ensure!(
        unique_batch_sizes.len() == batch_sizes.len(),
        "continuous-batch sizes must be unique"
    );
    let _env_lock = L1_ENV_LOCK
        .lock()
        .map_err(|_| anyhow::anyhow!("L1 precision environment lock poisoned"))?;
    let _bf16 = EnvOverride::set("SMID_BF16_MATMUL", "1");
    let _bf16_activations = EnvOverride::unset("SMID_BF16_MATMUL_ACTIVATIONS");
    let _device = EnvOverride::set("SMID_DEVICE_ACTIVATIONS", "1");
    let _fused = EnvOverride::set("SMID_FUSED_MATMUL", "1");
    let mut cases = Vec::with_capacity(MEGAKERNEL_MATRIX_TOPOLOGIES.len());
    let mut batched_cases =
        Vec::with_capacity(MEGAKERNEL_MATRIX_TOPOLOGIES.len() * batch_sizes.len());
    let mut failures = Vec::new();
    let mut batched_failures = Vec::new();
    for topology in MEGAKERNEL_MATRIX_TOPOLOGIES {
        let case = production_megakernel_case(topology, steps_per_trial);
        let engine = decode_megakernel_weights(&case)
            .and_then(|weights| Engine::compile_cuda_with_weights(&case.module, &weights));
        let mut engine = match engine {
            Ok(engine) => engine,
            Err(error) => {
                record_megakernel_topology_failure(
                    &mut failures,
                    &mut batched_failures,
                    topology,
                    batch_sizes,
                    &error,
                );
                continue;
            }
        };
        match run_decode_megakernel_case_ab_with_engine(
            &mut engine,
            topology,
            &case,
            measured_pairs,
            warmup_pairs,
            steps_per_trial,
        ) {
            Ok(report) => cases.push(report),
            Err(error) => failures.push(ConfidenceExperimentFailure {
                experiment: "decode-megakernel",
                topology: Some(topology),
                batch_size: Some(1),
                error: format!("{error:#}"),
            }),
        }
        for &batch_size in batch_sizes {
            match run_batched_decode_megakernel_case_ab_with_engine(
                &mut engine,
                topology,
                &case,
                batch_size,
                measured_pairs,
                warmup_pairs,
                steps_per_trial,
            ) {
                Ok(report) => batched_cases.push(report),
                Err(error) => batched_failures.push(ConfidenceExperimentFailure {
                    experiment: "batched-decode-megakernel",
                    topology: Some(topology),
                    batch_size: Some(batch_size),
                    error: format!("{error:#}"),
                }),
            }
        }
    }
    let gpu_sku = cases
        .first()
        .map(|case| case.gpu_sku.clone())
        .or_else(|| batched_cases.first().map(|case| case.gpu_sku.clone()))
        .or_else(|| std::env::var("SMID_GPU_SKU").ok())
        .or_else(|| std::env::var("SMID_TARGET").ok())
        .unwrap_or_else(|| "unknown".into());
    Ok((
        MegakernelMatrixReport {
            schema: "smid.megakernel-matrix-ab.v1",
            gpu_sku: gpu_sku.clone(),
            warmup_pairs,
            measured_pairs,
            steps_per_trial,
            cases,
            failures,
        },
        BatchedMegakernelMatrixReport {
            schema: "smid.batched-megakernel-matrix-ab.v2",
            gpu_sku,
            batch_sizes: batch_sizes.to_vec(),
            warmup_pairs,
            measured_pairs,
            steps_per_trial,
            cases: batched_cases,
            failures: batched_failures,
        },
    ))
}

/// Run a list of kernel cases, return a verifier report.
///
/// `run_id` ties the report to a storage location; the caller is
/// responsible for uploading the report + reproducers.
pub fn run_kernel_verifier(run_id: &str, cases: Vec<KernelCase>) -> Result<VerifierReport> {
    let mut mismatches = Vec::new();
    let mut reproducers = Vec::new();
    let mut passed = 0usize;
    let mut failed = 0usize;
    let total = cases.len();

    for case in cases {
        // Concatenation of all input byte buffers (input_bytes followed
        // by each extra_input_bytes entry) — used for the reproducer's
        // input hash / b64 so multi-input cases (RoPE, Attention,
        // binary Elementwise) capture their full input state, not just
        // `inputs[0]`. For single-input MatMul cases this is identical
        // to the historical `case.input_bytes` content.
        let mut all_input_bytes = case.input_bytes.clone();
        for extra in &case.extra_input_bytes {
            all_input_bytes.extend_from_slice(extra);
        }
        match run_one_case(&case) {
            Ok((smid_out, ref_out, compare)) => {
                if compare.passed {
                    passed += 1;
                } else {
                    failed += 1;
                    mismatches.push(KernelMismatch {
                        case_name: case.name.clone(),
                        node_id: 0,
                        kernel_name: "smid_kernel_0".into(),
                        tag: case.tag.clone(),
                        dtypes: case.dtypes.clone(),
                        shape: case.shape.clone(),
                        samples: compare.mismatched_samples.clone(),
                        max_abs_error: compare.max_abs_error,
                        max_rel_error: compare.max_rel_error,
                        error: None,
                    });
                    reproducers.push(Reproducer {
                        op_kind: case.op_kind.clone(),
                        dtypes: case.dtypes.clone(),
                        shape: case.shape.clone(),
                        weight_hash: Some(blake3::hash(&case.weight_bytes).to_hex().to_string()),
                        input_bytes_b64: Some(B64.encode(&all_input_bytes)),
                        input_object_keys: vec![],
                        input_hash: blake3::hash(&all_input_bytes).to_hex().to_string(),
                        expected_output_hash: Some(
                            blake3::hash(&f32_slice_to_bytes(&ref_out))
                                .to_hex()
                                .to_string(),
                        ),
                        smid_output_hash: Some(
                            blake3::hash(&f32_slice_to_bytes(&smid_out))
                                .to_hex()
                                .to_string(),
                        ),
                        notes: Some(format!(
                            "{}: max_abs={:.3e} max_rel={:.3e}",
                            case.name, compare.max_abs_error, compare.max_rel_error
                        )),
                    });
                }
            }
            Err(e) => {
                failed += 1;
                let error = e.to_string();
                mismatches.push(KernelMismatch {
                    case_name: case.name.clone(),
                    node_id: 0,
                    kernel_name: "smid_kernel_0".into(),
                    tag: case.tag.clone(),
                    dtypes: case.dtypes.clone(),
                    shape: case.shape.clone(),
                    samples: vec![],
                    max_abs_error: f64::INFINITY,
                    max_rel_error: f64::INFINITY,
                    error: Some(error.clone()),
                });
                reproducers.push(Reproducer {
                    op_kind: case.op_kind.clone(),
                    dtypes: case.dtypes.clone(),
                    shape: case.shape.clone(),
                    weight_hash: Some(blake3::hash(&case.weight_bytes).to_hex().to_string()),
                    input_bytes_b64: Some(B64.encode(&all_input_bytes)),
                    input_object_keys: vec![],
                    input_hash: blake3::hash(&all_input_bytes).to_hex().to_string(),
                    expected_output_hash: None,
                    smid_output_hash: None,
                    notes: Some(format!("{}: engine error: {error}", case.name)),
                });
            }
        }
    }

    Ok(VerifierReport {
        total,
        passed,
        failed,
        reproducers,
        diff_report: KernelDiffReport {
            run_id: run_id.to_string(),
            mismatches,
        },
    })
}

fn is_bf16_weight_case(op_kind: &str) -> bool {
    bf16ab_split_k_factor(op_kind).is_some()
        || matches!(
            op_kind,
            "MatMulBf16W"
                | "FusedMatmulSiluBf16W"
                | "FusedMatmulMulBf16W"
                | "FusedMatmulAddBf16W"
                | "FusedMatmulBiasBf16W"
                | "FusedQkvBf16W"
                | "FusedQkvBiasBf16W"
                | FUSED_DECODE_QKV_ROPE_ATTENTION
                | FUSED_DECODE_QKV_BIAS_ROPE_ATTENTION
                | FUSED_DECODE_QKV_LLAMA3_ROPE_ATTENTION
                | FUSED_DECODE_QKV_QK_NORM_ROPE_ATTENTION
                | FUSED_DECODE_QKV_QK_NORM_LINEAR_ROPE_ATTENTION
        )
}

/// Run a single case through the engine, return `(smid_output, reference_output, compare)`.
fn run_one_case(case: &KernelCase) -> Result<(Vec<f32>, Vec<f32>, reference::CompareResult)> {
    let _env_lock = L1_ENV_LOCK
        .lock()
        .map_err(|_| anyhow::anyhow!("L1 precision environment lock poisoned"))?;
    let is_bf16_weight = is_bf16_weight_case(&case.op_kind);
    let is_bf16_tensorcore = bf16ab_split_k_factor(&case.op_kind).is_some()
        || matches!(
            case.op_kind.as_str(),
            "MatMulBf16AB" | "FusedMatmulSiluBf16AB" | "FusedMatmulBiasBf16AB"
        );
    let is_fused_case = bf16ab_split_k_factor(&case.op_kind).is_some()
        || matches!(
            case.op_kind.as_str(),
            "FusedMatmulSilu"
                | "FusedMatmulSiluBf16AB"
                | "FusedMatmulBiasBf16AB"
                | "FusedMatmulSiluBf16W"
                | "FusedMatmulMulBf16W"
                | "FusedMatmulAddBf16W"
                | "FusedMatmulBiasBf16W"
                | "FusedQkvBf16W"
                | "FusedQkvBiasBf16W"
                | FUSED_DECODE_QKV_ROPE_ATTENTION
                | FUSED_DECODE_QKV_BIAS_ROPE_ATTENTION
                | FUSED_DECODE_QKV_LLAMA3_ROPE_ATTENTION
                | FUSED_DECODE_QKV_QK_NORM_ROPE_ATTENTION
                | FUSED_DECODE_QKV_QK_NORM_LINEAR_ROPE_ATTENTION
        );
    let is_bf16_case = is_bf16_weight || is_bf16_tensorcore;
    // Compilation decides whether to emit/upload bf16 resources, while
    // dispatch decides whether to use the WMMA companion. Set both before
    // either phase and restore the caller's environment on every return path.
    let _bf16_weight = if is_bf16_case {
        Some(EnvOverride::set("SMID_BF16_MATMUL", "1"))
    } else {
        None
    };
    let _bf16_activations = if is_bf16_tensorcore {
        Some(EnvOverride::set("SMID_BF16_MATMUL_ACTIVATIONS", "1"))
    } else if is_bf16_weight {
        Some(EnvOverride::unset("SMID_BF16_MATMUL_ACTIVATIONS"))
    } else {
        None
    };
    let _split_k = if let Some(split_k) = bf16ab_split_k_factor(&case.op_kind) {
        EnvOverride::set("SMID_BF16_WMMA_SPLIT_K", split_k)
    } else {
        EnvOverride::unset("SMID_BF16_WMMA_SPLIT_K")
    };
    let _decode_megakernel = is_fused_decode_case(&case.op_kind)
        .then(|| EnvOverride::set("SMID_FUSED_DECODE_MEGAKERNEL", "1"));
    let packed_weights = bytes_to_f32_vec(&case.weight_bytes);
    let (weights, bias_weights) = if matches!(
        case.op_kind.as_str(),
        "FusedMatmulBiasBf16AB" | "FusedMatmulBiasBf16W"
    ) {
        let weight_len = (case.shape[1] as usize)
            .checked_mul(case.shape[2] as usize)
            .context("fused MatMul+Bias L1 weight size overflow")?;
        anyhow::ensure!(
            packed_weights.len() == weight_len + case.shape[1] as usize,
            "{} packed {} values, expected {} weight + {} bias values",
            case.name,
            packed_weights.len(),
            weight_len,
            case.shape[1]
        );
        (
            packed_weights[..weight_len].to_vec(),
            Some(packed_weights[weight_len..].to_vec()),
        )
    } else {
        (packed_weights.clone(), None)
    };
    let mut case_weights = HashMap::from([(case.weight_name.clone(), weights.clone())]);
    if matches!(case.op_kind.as_str(), "FusedQkvBf16W" | "FusedQkvBiasBf16W") {
        let weight_len = (case.shape[1] as usize)
            .checked_mul(case.shape[2] as usize)
            .context("fused Q/K/V L1 weight size overflow")?;
        let projection_values = 3usize
            .checked_mul(weight_len)
            .context("fused Q/K/V packed projection size overflow")?;
        let bias_values = if case.op_kind == "FusedQkvBiasBf16W" {
            3usize
                .checked_mul(case.shape[1] as usize)
                .context("fused Q/K/V packed bias size overflow")?
        } else {
            0
        };
        anyhow::ensure!(
            packed_weights.len() == projection_values + bias_values,
            "{} packed {} values, expected {} projection + {} bias values",
            case.name,
            packed_weights.len(),
            projection_values,
            bias_values
        );
        case_weights.insert("WQ".into(), packed_weights[..weight_len].to_vec());
        case_weights.insert(
            "WK".into(),
            packed_weights[weight_len..2 * weight_len].to_vec(),
        );
        case_weights.insert(
            "WV".into(),
            packed_weights[2 * weight_len..projection_values].to_vec(),
        );
        if bias_values != 0 {
            let bias_len = case.shape[1] as usize;
            case_weights.insert(
                "BQ".into(),
                packed_weights[projection_values..projection_values + bias_len].to_vec(),
            );
            case_weights.insert(
                "BK".into(),
                packed_weights[projection_values + bias_len..projection_values + 2 * bias_len]
                    .to_vec(),
            );
            case_weights.insert(
                "BV".into(),
                packed_weights[projection_values + 2 * bias_len..].to_vec(),
            );
        }
    }
    if is_fused_decode_case(&case.op_kind) {
        let num_heads = case.shape[0] as usize;
        let num_kv_heads = case.shape[1] as usize;
        let head_dim = case.shape[2] as usize;
        let hidden_size = case.shape[3] as usize;
        let q_values = num_heads * head_dim * hidden_size;
        let kv_values = num_kv_heads * head_dim * hidden_size;
        let q_width = num_heads * head_dim;
        let kv_width = num_kv_heads * head_dim;
        let bias_values = if is_bias_decode_case(&case.op_kind) {
            q_width + 2 * kv_width
        } else {
            0
        };
        anyhow::ensure!(
            packed_weights.len()
                == q_values
                    + 2 * kv_values
                    + bias_values
                    + if is_qk_norm_decode_case(&case.op_kind) {
                        2 * head_dim
                    } else {
                        0
                    },
            "{} packed {} values have an invalid decode projection/norm layout",
            case.name,
            packed_weights.len(),
        );
        case_weights.insert("WQ".into(), packed_weights[..q_values].to_vec());
        case_weights.insert(
            "WK".into(),
            packed_weights[q_values..q_values + kv_values].to_vec(),
        );
        let projection_end = q_values + 2 * kv_values;
        case_weights.insert(
            "WV".into(),
            packed_weights[q_values + kv_values..projection_end].to_vec(),
        );
        if is_bias_decode_case(&case.op_kind) {
            case_weights.insert(
                "BQ".into(),
                packed_weights[projection_end..projection_end + q_width].to_vec(),
            );
            case_weights.insert(
                "BK".into(),
                packed_weights[projection_end + q_width..projection_end + q_width + kv_width]
                    .to_vec(),
            );
            case_weights.insert(
                "BV".into(),
                packed_weights[projection_end + q_width + kv_width..].to_vec(),
            );
        }
        if is_qk_norm_decode_case(&case.op_kind) {
            case_weights.insert(
                "QNorm".into(),
                packed_weights[projection_end..projection_end + head_dim].to_vec(),
            );
            case_weights.insert(
                "KNorm".into(),
                packed_weights[projection_end + head_dim..].to_vec(),
            );
        }
    }
    if let Some(bias) = &bias_weights {
        case_weights.insert("B".into(), bias.clone());
    }
    let dev_act = std::env::var("SMID_DEVICE_ACTIVATIONS")
        .map(|v| v == "1")
        .unwrap_or(false);
    let strict = std::env::var("SMID_STRICT_KERNELS").as_deref() == Ok("1");

    // CUDA-first auto-detect: on a vast.ai GPU box this links cudarc +
    // nvcc-compiled PTX; on a dev/CPU box the engine returns stub
    // kernels and the runtime uses the pure-Rust reference. The signal
    // value of L1 is the GPU path — but the CPU path must still pass
    // so dev-machine iteration isn't blocked.
    let mut engine = if is_bf16_case && dev_act {
        match Engine::compile_cuda_with_weights(&case.module, &case_weights) {
            Ok(engine) => engine,
            Err(error) if strict => {
                return Err(error.context(format!(
                    "L1 strict mode could not compile {} with bf16 device weights",
                    case.name
                )));
            }
            Err(error) => {
                tracing::info!(
                    "L1 case {}: bf16 CUDA unavailable ({error:#}); using local CPU comparison",
                    case.name
                );
                Engine::compile_cpu_fallback(&case.module)?
            }
        }
    } else {
        Engine::compile(&case.module)?
    };
    tracing::info!(
        "L1 case {}: engine target={:?} kernels_loaded={}",
        case.name,
        engine.target(),
        engine.kernel_count()
    );
    // Insert under the case's weight name (MatMul ⇒ "W", RMSNorm ⇒
    // "gamma"). Cases with no weight ship an empty `weight_bytes` and
    // a placeholder name, so the insert is a harmless empty vec.
    for (name, values) in &case_weights {
        engine.weights.insert(name.clone(), values.clone());
    }

    // Workstream B follow-up: when device-resident activations are
    // requested and we actually have a CUDA device, upload the
    // device-side resources (weights, Norm gamma, KV-cache capacity)
    // that the auto-detect `Engine::compile` path defers. Without this,
    // weighted matmul / Norm / Attention silently fall back to CPU and
    // a paid GPU run validates nothing new. Bf16 cases use
    // `compile_cuda_with_weights` above, which uploads the typed bf16 weight
    // and registers the WMMA companion during compilation, so they must not
    // pass through this f32-only late upload path.
    if strict {
        anyhow::ensure!(dev_act, "L1 strict mode requires SMID_DEVICE_ACTIVATIONS=1");
        anyhow::ensure!(
            engine.cuda_dev().is_some(),
            "L1 strict mode: {} did not initialize a CUDA device",
            case.name
        );
        let missing = case
            .module
            .nodes
            .iter()
            .filter(|node| !engine.has_compiled_kernel(node.id))
            .map(|node| node.id.0)
            .collect::<Vec<_>>();
        anyhow::ensure!(
            missing.is_empty(),
            "L1 strict mode: {} is missing CUDA kernels for node IDs {:?}",
            case.name,
            missing
        );
        if is_bf16_case {
            let bf16_node_ids = if matches!(
                case.op_kind.as_str(),
                "FusedQkvBf16W"
                    | "FusedQkvBiasBf16W"
                    | FUSED_DECODE_QKV_ROPE_ATTENTION
                    | FUSED_DECODE_QKV_BIAS_ROPE_ATTENTION
                    | FUSED_DECODE_QKV_LLAMA3_ROPE_ATTENTION
                    | FUSED_DECODE_QKV_QK_NORM_ROPE_ATTENTION
                    | FUSED_DECODE_QKV_QK_NORM_LINEAR_ROPE_ATTENTION
            ) {
                case.module
                    .nodes
                    .iter()
                    .filter(|node| matches!(node.op, Op::MatMul(_)))
                    .take(3)
                    .map(|node| node.id)
                    .collect::<Vec<_>>()
            } else {
                vec![case.module.nodes[0].id]
            };
            for node_id in bf16_node_ids {
                anyhow::ensure!(
                    engine.has_bf16_device_weight(node_id),
                    "L1 strict mode: {} has no bf16 device weight for node {:?}",
                    case.name,
                    node_id
                );
                anyhow::ensure!(
                    engine.has_gemv_kernel(node_id),
                    "L1 strict mode: {} has no BF16 warp-GEMV kernel for node {:?}",
                    case.name,
                    node_id
                );
            }
            if is_bf16_tensorcore {
                let node_id = case.module.nodes[0].id;
                anyhow::ensure!(
                    engine.has_tensorcore_kernel(node_id),
                    "L1 strict mode: {} has no WMMA tensor-core kernel",
                    case.name
                );
            }
        }
    }
    if dev_act && engine.cuda_dev().is_some() && !is_bf16_case {
        engine.upload_device_resources(&case.module, Some(case.num_kv_steps.max(1)))?;
    }

    let inputs = {
        let mut m = HashMap::new();
        m.insert(case.module.inputs[0], bytes_to_f32_vec(&case.input_bytes));
        // Feed any extra inputs (binary Elementwise `b`, Attention K/V).
        for (i, extra) in case.extra_input_bytes.iter().enumerate() {
            m.insert(case.module.inputs[i + 1], bytes_to_f32_vec(extra));
        }
        m
    };

    // The scoped flags above select the matching CPU simulation locally and
    // the matching bf16/WMMA device path in strict CUDA runs.
    let mut batched_metadata_allocations = None;
    let smid_out = match case.op_kind.as_str() {
        "MatMulBf16W" | "MatMulBf16AB" => engine.run_module(&inputs)?,
        FUSED_DECODE_QKV_ROPE_ATTENTION
        | FUSED_DECODE_QKV_BIAS_ROPE_ATTENTION
        | FUSED_DECODE_QKV_LLAMA3_ROPE_ATTENTION
        | FUSED_DECODE_QKV_QK_NORM_ROPE_ATTENTION
        | FUSED_DECODE_QKV_QK_NORM_LINEAR_ROPE_ATTENTION => {
            let steps = case.num_kv_steps.max(1);
            let mut cache = RequestKvCache::new();
            let mut last = Vec::new();
            let base_input = inputs
                .get(&case.module.inputs[1])
                .expect("decode megakernel input");
            for step in 0..steps {
                let mut step_inputs = inputs.clone();
                step_inputs.insert(
                    case.module.inputs[1],
                    attention_history_row(base_input, step, 0.01),
                );
                last = engine.run_module_with_kv_cache(&step_inputs, step, &mut cache)?;
            }
            last
        }
        // Attention builds a KV cache over `num_kv_steps` steps. The
        // engine appends K/V each call and attends over the full
        // history; the final step's output is what we compare.
        "Attention" | "FusedRopeAttention" => {
            let steps = case.num_kv_steps.max(1);
            let mut cache = RequestKvCache::new();
            let mut last = Vec::new();
            let base_k = inputs
                .get(&case.module.inputs[2])
                .expect("attention K input");
            let base_v = inputs
                .get(&case.module.inputs[3])
                .expect("attention V input");
            for step in 0..steps {
                let mut step_inputs = inputs.clone();
                step_inputs.insert(
                    case.module.inputs[2],
                    attention_history_row(base_k, step, 0.015),
                );
                step_inputs.insert(
                    case.module.inputs[3],
                    attention_history_row(base_v, step, -0.010),
                );
                let position = if case.op_kind == "FusedRopeAttention" {
                    case.position + step
                } else {
                    case.position
                };
                last = engine.run_module_with_kv_cache(&step_inputs, position, &mut cache)?;
            }
            last
        }
        "BatchedAttention" => {
            let batch_size = case.shape[0] as usize;
            let steps = case.num_kv_steps.max(1);
            let mut caches = vec![RequestKvCache::new(); batch_size];
            let mut last = Vec::new();
            let base_k = inputs
                .get(&case.module.inputs[2])
                .expect("batched attention K input");
            let base_v = inputs
                .get(&case.module.inputs[3])
                .expect("batched attention V input");
            for step in 0..steps {
                let mut step_inputs = inputs.clone();
                step_inputs.insert(
                    case.module.inputs[2],
                    attention_history_row(base_k, step, 0.015),
                );
                step_inputs.insert(
                    case.module.inputs[3],
                    attention_history_row(base_v, step, -0.010),
                );
                last = engine.run_module_with_batched_kv_caches(
                    &step_inputs,
                    case.position,
                    &mut caches,
                )?;
            }
            batched_metadata_allocations = caches
                .first()
                .and_then(|cache| cache.device.as_ref())
                .map(|cache| cache.batched_metadata_allocations);
            last
        }
        "RaggedPrefillAttention" => {
            let batch_size = case.shape[0] as usize;
            let row_counts: Vec<usize> =
                case.shape[4..].iter().map(|&rows| rows as usize).collect();
            anyhow::ensure!(
                row_counts.len() == batch_size,
                "ragged prefill case has {} spans for batch {}",
                row_counts.len(),
                batch_size
            );
            let positions: Vec<u32> = row_counts
                .iter()
                .flat_map(|&rows| (0..rows).map(|row| row as u32))
                .collect();
            let mut caches = vec![RequestKvCache::new(); batch_size];
            let output = engine.run_module_with_ragged_kv_caches(
                &inputs,
                &positions,
                &row_counts,
                &mut caches,
            )?;
            batched_metadata_allocations = caches
                .first()
                .and_then(|cache| cache.device.as_ref())
                .map(|cache| cache.batched_metadata_allocations);
            output
        }
        // RoPE reads the absolute token position; thread it via the
        // position-aware entry point. All other ops ignore position.
        "RoPE" => engine.run_module_at_position(&inputs, case.position)?,
        "BatchedRoPE" => engine.run_module_at_positions(&inputs, &case.shape[3..])?,
        _ => engine.run_module(&inputs)?,
    };
    if strict && is_bf16_tensorcore {
        anyhow::ensure!(
            engine.tensorcore_launch_count() > 0,
            "L1 strict mode: {} registered a WMMA kernel but never launched it",
            case.name
        );
    }
    if strict && bf16ab_split_k_factor(&case.op_kind).is_some() {
        anyhow::ensure!(
            engine.split_k_wmma_launch_count() > 0,
            "L1 strict mode: {} registered split-K WMMA but never launched it",
            case.name
        );
    }
    if strict && is_fused_case {
        anyhow::ensure!(
            std::env::var("SMID_FUSED_MATMUL").as_deref() == Ok("1"),
            "L1 strict mode: {} requires SMID_FUSED_MATMUL=1",
            case.name
        );
        anyhow::ensure!(
            engine.fused_launch_count() > 0,
            "L1 strict mode: {} registered a fused kernel but never launched it",
            case.name
        );
    }
    if strict
        && matches!(
            case.op_kind.as_str(),
            "FusedQkvBf16W"
                | "FusedQkvBiasBf16W"
                | FUSED_DECODE_QKV_ROPE_ATTENTION
                | FUSED_DECODE_QKV_BIAS_ROPE_ATTENTION
                | FUSED_DECODE_QKV_LLAMA3_ROPE_ATTENTION
                | FUSED_DECODE_QKV_QK_NORM_ROPE_ATTENTION
                | FUSED_DECODE_QKV_QK_NORM_LINEAR_ROPE_ATTENTION
        )
    {
        anyhow::ensure!(
            engine.fused_parallel_matmul_launch_count() > 0,
            "L1 strict mode: {} registered shared Q/K/V but never launched it",
            case.name
        );
    }
    if strict
        && matches!(
            case.op_kind.as_str(),
            "FusedMatmulBiasBf16AB"
                | "FusedMatmulBiasBf16W"
                | "FusedQkvBiasBf16W"
                | FUSED_DECODE_QKV_BIAS_ROPE_ATTENTION
        )
    {
        anyhow::ensure!(
            engine.fused_bias_launch_count() > 0,
            "L1 strict mode: {} registered a fused MatMul+Bias kernel but never launched it",
            case.name
        );
    }
    if strict
        && (matches!(
            case.op_kind.as_str(),
            "FusedMatmulSilu"
                | "FusedMatmulSiluBf16AB"
                | "FusedMatmulSiluBf16W"
                | "FusedMatmulMulBf16W"
                | "FusedMatmulAddBf16W"
        ) || bf16ab_split_k_factor(&case.op_kind).is_some())
    {
        anyhow::ensure!(
            engine.fused_elementwise_launch_count() > 0,
            "L1 strict mode: {} registered a fused MatMul+Elementwise kernel but never launched it",
            case.name
        );
    }
    if strict && case.op_kind == "BatchedAttention" {
        let expected_launches = u64::from(case.num_kv_steps.max(1));
        anyhow::ensure!(
            engine.batched_kvwrite_launch_count() == 0,
            "L1 strict mode: {} launched {} standalone batched K/V writers; attention must own the append",
            case.name,
            engine.batched_kvwrite_launch_count()
        );
        anyhow::ensure!(
            engine.batched_attention_launch_count() == expected_launches,
            "L1 strict mode: {} launched batched attention {} times, expected {}",
            case.name,
            engine.batched_attention_launch_count(),
            expected_launches
        );
        anyhow::ensure!(
            engine.attention_kv_append_launch_count() == expected_launches,
            "L1 strict mode: {} fused K/V persistence into attention {} times, expected {}",
            case.name,
            engine.attention_kv_append_launch_count(),
            expected_launches
        );
        anyhow::ensure!(
            batched_metadata_allocations == Some(1),
            "L1 strict mode: {} allocated packed metadata {:?} times, expected one reusable buffer",
            case.name,
            batched_metadata_allocations
        );
    }
    if strict && case.op_kind == "RaggedPrefillAttention" {
        anyhow::ensure!(
            engine.batched_kvwrite_launch_count() == 0,
            "L1 strict mode: {} launched {} standalone ragged K/V writers; attention must own the append",
            case.name,
            engine.batched_kvwrite_launch_count()
        );
        anyhow::ensure!(
            engine.batched_attention_launch_count() == 1,
            "L1 strict mode: {} launched ragged attention {} times, expected one",
            case.name,
            engine.batched_attention_launch_count()
        );
        anyhow::ensure!(
            engine.attention_kv_append_launch_count() == 1,
            "L1 strict mode: {} fused K/V persistence into ragged attention {} times, expected one",
            case.name,
            engine.attention_kv_append_launch_count()
        );
        anyhow::ensure!(
            batched_metadata_allocations == Some(1),
            "L1 strict mode: {} allocated ragged metadata {:?} times, expected one",
            case.name,
            batched_metadata_allocations
        );
    }
    if strict
        && matches!(
            case.op_kind.as_str(),
            "Attention"
                | "FusedRopeAttention"
                | FUSED_DECODE_QKV_ROPE_ATTENTION
                | FUSED_DECODE_QKV_BIAS_ROPE_ATTENTION
                | FUSED_DECODE_QKV_LLAMA3_ROPE_ATTENTION
                | FUSED_DECODE_QKV_QK_NORM_ROPE_ATTENTION
                | FUSED_DECODE_QKV_QK_NORM_LINEAR_ROPE_ATTENTION
        )
    {
        let expected_launches = u64::from(case.num_kv_steps.max(1));
        anyhow::ensure!(
            engine.attention_kv_append_launch_count() == expected_launches,
            "L1 strict mode: {} fused K/V persistence into attention {} times, expected {}",
            case.name,
            engine.attention_kv_append_launch_count(),
            expected_launches
        );
    }
    if strict
        && matches!(
            case.op_kind.as_str(),
            "FusedRopeAttention"
                | FUSED_DECODE_QKV_ROPE_ATTENTION
                | FUSED_DECODE_QKV_BIAS_ROPE_ATTENTION
                | FUSED_DECODE_QKV_LLAMA3_ROPE_ATTENTION
                | FUSED_DECODE_QKV_QK_NORM_ROPE_ATTENTION
                | FUSED_DECODE_QKV_QK_NORM_LINEAR_ROPE_ATTENTION
        )
    {
        let expected_launches = u64::from(case.num_kv_steps.max(1));
        anyhow::ensure!(
            engine.fused_rope_attention_launch_count() == expected_launches,
            "L1 strict mode: {} launched fused RoPE+attention {} times, expected {}",
            case.name,
            engine.fused_rope_attention_launch_count(),
            expected_launches
        );
    }
    if strict && is_fused_decode_case(&case.op_kind) {
        let expected_launches = u64::from(case.num_kv_steps.max(1));
        anyhow::ensure!(
            engine.fused_decode_qkv_rope_attention_launch_count() == expected_launches,
            "L1 strict mode: {} launched decode QKV→RoPE→attention {} times, expected {}",
            case.name,
            engine.fused_decode_qkv_rope_attention_launch_count(),
            expected_launches
        );
    }

    let ref_out = match case.op_kind.as_str() {
        "MatMul" | "MatMulBf16W" | "MatMulBf16AB" => {
            let m = case.shape[0] as usize;
            let n = case.shape[1] as usize;
            let k = case.shape[2] as usize;
            let a = bytes_to_f32_vec(&case.input_bytes);
            let ref_w = match &case.reference_weight_bytes {
                Some(b) => bytes_to_f32_vec(b),
                None => weights.clone(),
            };
            // The engine applies `x @ W^T` for `b_is_weight` MatMuls —
            // matches HF projection layout. Mirror that in the
            // reference; otherwise the synthetic L1 case disagrees
            // with the engine purely on a transpose convention, hiding
            // any real kernel divergence. The bf16 variants round the
            // weight (and, for the tensor-core case, the activation)
            // to bf16 before the fma, matching the engine's CPU bf16
            // simulation bit-for-bit.
            match case.op_kind.as_str() {
                "MatMulBf16W" => reference::matmul_xwt_bf16w_f32(&a, &ref_w, m, n, k),
                "MatMulBf16AB" => reference::matmul_xwt_bf16ab_f32(&a, &ref_w, m, n, k),
                _ => reference::matmul_xwt_f32(&a, &ref_w, m, n, k),
            }
        }
        "FusedMatmulSilu" | "FusedMatmulSiluBf16AB" | "FusedMatmulSiluBf16W" => {
            // silu(x @ W^T): the matmul reference then the unary SiLU
            // reference applied to its (m, n) output.
            let m = case.shape[0] as usize;
            let n = case.shape[1] as usize;
            let k = case.shape[2] as usize;
            let a = bytes_to_f32_vec(&case.input_bytes);
            let ref_w = match &case.reference_weight_bytes {
                Some(b) => bytes_to_f32_vec(b),
                None => weights.clone(),
            };
            let mm = match case.op_kind.as_str() {
                "FusedMatmulSiluBf16AB" => reference::matmul_xwt_bf16ab_f32(&a, &ref_w, m, n, k),
                "FusedMatmulSiluBf16W" => reference::matmul_xwt_bf16w_f32(&a, &ref_w, m, n, k),
                _ => reference::matmul_xwt_f32(&a, &ref_w, m, n, k),
            };
            reference::elementwise_unary_f32(&mm, &ElementwiseExpr::Silu)
        }
        "FusedMatmulMulBf16W" => {
            let m = case.shape[0] as usize;
            let n = case.shape[1] as usize;
            let k = case.shape[2] as usize;
            let a = bytes_to_f32_vec(&case.input_bytes);
            let gate = bytes_to_f32_vec(&case.extra_input_bytes[0]);
            let mm = reference::matmul_xwt_bf16w_f32(&a, &weights, m, n, k);
            mm.iter()
                .zip(gate)
                .map(|(value, gate)| value * gate)
                .collect()
        }
        kind if kind == "FusedMatmulAddBf16W" || bf16ab_split_k_factor(kind).is_some() => {
            let m = case.shape[0] as usize;
            let n = case.shape[1] as usize;
            let k = case.shape[2] as usize;
            let a = bytes_to_f32_vec(&case.input_bytes);
            let residual = bytes_to_f32_vec(&case.extra_input_bytes[0]);
            let mm = if bf16ab_split_k_factor(&case.op_kind).is_some() {
                reference::matmul_xwt_bf16ab_f32(&a, &weights, m, n, k)
            } else {
                reference::matmul_xwt_bf16w_f32(&a, &weights, m, n, k)
            };
            mm.iter()
                .zip(residual)
                .map(|(value, residual)| value + residual)
                .collect()
        }
        "FusedQkvBf16W" | "FusedQkvBiasBf16W" => {
            let m = case.shape[0] as usize;
            let n = case.shape[1] as usize;
            let k = case.shape[2] as usize;
            let weight_len = n * k;
            let projection_values = 3 * weight_len;
            let a = bytes_to_f32_vec(&case.input_bytes);
            let mut output = vec![0.0f32; m * n];
            for (index, projection) in packed_weights[..projection_values]
                .chunks_exact(weight_len)
                .enumerate()
            {
                let mut projected = reference::matmul_xwt_bf16w_f32(&a, projection, m, n, k);
                if case.op_kind == "FusedQkvBiasBf16W" {
                    let bias_start = projection_values + index * n;
                    let bias = &packed_weights[bias_start..bias_start + n];
                    for row in projected.chunks_exact_mut(n) {
                        for (value, bias) in row.iter_mut().zip(bias) {
                            *value += bias;
                        }
                    }
                }
                for (sum, value) in output.iter_mut().zip(projected) {
                    *sum += value;
                }
            }
            output
        }
        "FusedMatmulBiasBf16AB" | "FusedMatmulBiasBf16W" => {
            let m = case.shape[0] as usize;
            let n = case.shape[1] as usize;
            let k = case.shape[2] as usize;
            let a = bytes_to_f32_vec(&case.input_bytes);
            let mut output = if case.op_kind == "FusedMatmulBiasBf16AB" {
                reference::matmul_xwt_bf16ab_f32(&a, &weights, m, n, k)
            } else {
                reference::matmul_xwt_bf16w_f32(&a, &weights, m, n, k)
            };
            let bias = bias_weights
                .as_ref()
                .expect("fused MatMul+Bias case split its bias resource");
            for row in output.chunks_exact_mut(n) {
                for (value, bias) in row.iter_mut().zip(bias) {
                    *value += bias;
                }
            }
            output
        }
        "RMSNorm" => {
            let rows = case.shape[0] as usize;
            let norm_size = case.shape[1] as usize;
            let x = bytes_to_f32_vec(&case.input_bytes);
            let gamma = if case.weight_bytes.is_empty() {
                None
            } else {
                Some(weights.as_slice())
            };
            let _ = rows;
            reference::rms_norm_f32(&x, norm_size, gamma)
        }
        "RoPE" => {
            // shape = [num_heads, head_dim, position]
            let num_heads = case.shape[0] as usize;
            let head_dim = case.shape[1] as usize;
            let _ = num_heads;
            // The real RoPE input is in extra_input_bytes[0]
            // (inputs[1]); input_bytes is the 1-element dummy.
            let x = bytes_to_f32_vec(&case.extra_input_bytes[0]);
            // Recover rope_theta from the IR (the case ctor wrote it
            // there); default to the Llama 10000.0 if the node isn't a
            // RoPE (defensive — should not happen for a RoPE case).
            let rope = case
                .module
                .nodes
                .iter()
                .find_map(|n| match &n.op {
                    Op::RotaryPositionEmbedding(r) => Some(r),
                    _ => None,
                })
                .expect("RoPE case must contain a RoPE node");
            let factor = match &rope.scaling {
                smid_ir::ops::RopeScaling::Linear(linear) => linear.factor,
                _ => 1.0,
            };
            reference::rope_linear_f32(&x, head_dim, case.position, rope.rope_theta, factor)
        }
        "BatchedRoPE" => {
            let batch_size = case.shape[0] as usize;
            let head_dim = case.shape[2] as usize;
            let positions = &case.shape[3..];
            let x = bytes_to_f32_vec(&case.extra_input_bytes[0]);
            let row_size = x.len() / batch_size;
            let theta = case
                .module
                .nodes
                .iter()
                .find_map(|n| match &n.op {
                    Op::RotaryPositionEmbedding(r) => Some(r.rope_theta),
                    _ => None,
                })
                .unwrap_or(10000.0);
            let mut output = Vec::with_capacity(x.len());
            for (row, &position) in positions.iter().enumerate() {
                output.extend(reference::rope_f32(
                    &x[row * row_size..(row + 1) * row_size],
                    head_dim,
                    position,
                    theta,
                ));
            }
            output
        }
        "Elementwise" => {
            let expr = case
                .module
                .nodes
                .iter()
                .find_map(|n| match &n.op {
                    Op::Elementwise(ew) => Some(ew.expr.clone()),
                    _ => None,
                })
                .ok_or_else(|| anyhow::anyhow!("Elementwise case has no Elementwise op"))?;
            let a = bytes_to_f32_vec(&case.input_bytes);
            if matches!(expr, ElementwiseExpr::Add | ElementwiseExpr::Mul) {
                let b = bytes_to_f32_vec(&case.extra_input_bytes[0]);
                reference::elementwise_binary_f32(&a, &b, &expr)
            } else {
                reference::elementwise_unary_f32(&a, &expr)
            }
        }
        "Softmax" => {
            // shape = [rows, dim]
            let dim = case.shape[1] as usize;
            let x = bytes_to_f32_vec(&case.input_bytes);
            let nelem = x.len();
            reference::softmax_f32(&x, dim, nelem)
        }
        "Argmax" => {
            let rows = case.shape[0] as usize;
            let dim = case.shape[1] as usize;
            let logits = bytes_to_f32_vec(&case.extra_input_bytes[0]);
            let mut output = Vec::with_capacity(rows);
            for row in 0..rows {
                let values = &logits[row * dim..(row + 1) * dim];
                let mut best = f32::NEG_INFINITY;
                let mut best_index = 0usize;
                for (index, &value) in values.iter().enumerate() {
                    if value > best {
                        best = value;
                        best_index = index;
                    }
                }
                output.push(best_index as f32);
            }
            output
        }
        FUSED_DECODE_QKV_ROPE_ATTENTION
        | FUSED_DECODE_QKV_BIAS_ROPE_ATTENTION
        | FUSED_DECODE_QKV_LLAMA3_ROPE_ATTENTION
        | FUSED_DECODE_QKV_QK_NORM_ROPE_ATTENTION
        | FUSED_DECODE_QKV_QK_NORM_LINEAR_ROPE_ATTENTION => {
            let num_heads = case.shape[0] as usize;
            let num_kv_heads = case.shape[1] as usize;
            let head_dim = case.shape[2] as usize;
            let hidden_size = case.shape[3] as usize;
            let steps = case.shape[4] as usize;
            let q_width = num_heads * head_dim;
            let kv_width = num_kv_heads * head_dim;
            let q_values = q_width * hidden_size;
            let kv_values = kv_width * hidden_size;
            let projection_end = q_values + 2 * kv_values;
            let q_weight = &packed_weights[..q_values];
            let k_weight = &packed_weights[q_values..q_values + kv_values];
            let v_weight = &packed_weights[q_values + kv_values..projection_end];
            let projection_biases = is_bias_decode_case(&case.op_kind).then(|| {
                (
                    &packed_weights[projection_end..projection_end + q_width],
                    &packed_weights[projection_end + q_width..projection_end + q_width + kv_width],
                    &packed_weights[projection_end + q_width + kv_width..],
                )
            });
            let qk_gammas = is_qk_norm_decode_case(&case.op_kind).then(|| {
                (
                    &packed_weights[projection_end..projection_end + head_dim],
                    &packed_weights[projection_end + head_dim..],
                )
            });
            let (score_scale, score_softcap) = case
                .module
                .nodes
                .iter()
                .find_map(|node| match &node.op {
                    Op::Attention(attention) => {
                        Some((attention.score_scale, attention.score_softcap))
                    }
                    _ => None,
                })
                .context("decode reference has no attention node")?;
            let (rope_theta, rope_scaling) = case
                .module
                .nodes
                .iter()
                .find_map(|node| match &node.op {
                    Op::RotaryPositionEmbedding(rope) => match &rope.scaling {
                        RopeScaling::None | RopeScaling::Linear(_) | RopeScaling::Llama3(_) => {
                            Some((rope.rope_theta, rope.scaling.clone()))
                        }
                        RopeScaling::LongRope(_) => None,
                    },
                    _ => None,
                })
                .context("decode reference has no supported RoPE node")?;
            let base_input = bytes_to_f32_vec(&case.extra_input_bytes[0]);
            let mut layer = reference::RefKvLayer::default();
            let mut last = Vec::new();
            for step in 0..steps.max(1) {
                let step_input = attention_history_row(&base_input, step as u32, 0.01);
                let mut q =
                    reference::matmul_xwt_bf16w_f32(&step_input, q_weight, 1, q_width, hidden_size);
                let mut k = reference::matmul_xwt_bf16w_f32(
                    &step_input,
                    k_weight,
                    1,
                    kv_width,
                    hidden_size,
                );
                let mut v = reference::matmul_xwt_bf16w_f32(
                    &step_input,
                    v_weight,
                    1,
                    kv_width,
                    hidden_size,
                );
                if let Some((q_bias, k_bias, v_bias)) = projection_biases {
                    for (value, bias) in q.iter_mut().zip(q_bias) {
                        *value += bias;
                    }
                    for (value, bias) in k.iter_mut().zip(k_bias) {
                        *value += bias;
                    }
                    for (value, bias) in v.iter_mut().zip(v_bias) {
                        *value += bias;
                    }
                }
                if let Some((q_gamma, k_gamma)) = qk_gammas {
                    q = reference::rms_norm_f32_with_epsilon(&q, head_dim, Some(q_gamma), 1e-6);
                    k = reference::rms_norm_f32_with_epsilon(&k, head_dim, Some(k_gamma), 1e-6);
                }
                let apply_rope = |values: &[f32]| match &rope_scaling {
                    RopeScaling::None => {
                        reference::rope_f32(values, head_dim, step as u32, rope_theta)
                    }
                    RopeScaling::Linear(scaling) => reference::rope_linear_f32(
                        values,
                        head_dim,
                        step as u32,
                        rope_theta,
                        scaling.factor,
                    ),
                    RopeScaling::Llama3(scaling) => reference::rope_pair_factors_f32(
                        values,
                        head_dim,
                        step as u32,
                        rope_theta,
                        &scaling.factors,
                    ),
                    RopeScaling::LongRope(_) => unreachable!("filtered above"),
                };
                let q = apply_rope(&q);
                let k = apply_rope(&k);
                last = reference::attention_step_with_policy(
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    &q,
                    &k,
                    &v,
                    &mut layer,
                    reference::RefAttentionPolicy {
                        score_scale,
                        score_softcap,
                    },
                );
            }
            last
        }
        "Attention" | "FusedRopeAttention" => {
            // shape = [num_heads, num_kv_heads, head_dim, num_steps]
            let num_heads = case.shape[0] as usize;
            let num_kv_heads = case.shape[1] as usize;
            let head_dim = case.shape[2] as usize;
            let steps = case.shape[3] as usize;
            // Q/K/V are in extra_input_bytes[0..2] (inputs[1..3]);
            // input_bytes is the 1-element dummy.
            let q = bytes_to_f32_vec(&case.extra_input_bytes[0]);
            let k = bytes_to_f32_vec(&case.extra_input_bytes[1]);
            let v = bytes_to_f32_vec(&case.extra_input_bytes[2]);
            // Mirror the engine: append the same deterministic sequence of
            // distinct K/V rows and attend over the accumulated history. The
            // final step's output is the compared tensor.
            let mut layer = reference::RefKvLayer::default();
            let mut last = Vec::new();
            for step in 0..steps.max(1) {
                let step_k = attention_history_row(&k, step as u32, 0.015);
                let step_v = attention_history_row(&v, step as u32, -0.010);
                let (step_q, step_k) = if case.op_kind == "FusedRopeAttention" {
                    (
                        reference::rope_f32(&q, head_dim, step as u32, 10_000.0),
                        reference::rope_f32(&step_k, head_dim, step as u32, 10_000.0),
                    )
                } else {
                    (q.clone(), step_k)
                };
                last = reference::attention_step(
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    &step_q,
                    &step_k,
                    &step_v,
                    &mut layer,
                );
            }
            last
        }
        "BatchedAttention" => {
            // shape = [batch, num_heads, num_kv_heads, head_dim, num_steps]
            let batch_size = case.shape[0] as usize;
            let num_heads = case.shape[1] as usize;
            let num_kv_heads = case.shape[2] as usize;
            let head_dim = case.shape[3] as usize;
            let steps = case.shape[4] as usize;
            let q = bytes_to_f32_vec(&case.extra_input_bytes[0]);
            let k = bytes_to_f32_vec(&case.extra_input_bytes[1]);
            let v = bytes_to_f32_vec(&case.extra_input_bytes[2]);
            let q_row = num_heads * head_dim;
            let kv_row = num_kv_heads * head_dim;
            let mut layers = vec![reference::RefKvLayer::default(); batch_size];
            let mut last = Vec::new();
            for step in 0..steps.max(1) {
                let step_k = attention_history_row(&k, step as u32, 0.015);
                let step_v = attention_history_row(&v, step as u32, -0.010);
                last.clear();
                for request in 0..batch_size {
                    last.extend(reference::attention_step(
                        num_heads,
                        num_kv_heads,
                        head_dim,
                        &q[request * q_row..(request + 1) * q_row],
                        &step_k[request * kv_row..(request + 1) * kv_row],
                        &step_v[request * kv_row..(request + 1) * kv_row],
                        &mut layers[request],
                    ));
                }
            }
            last
        }
        "RaggedPrefillAttention" => {
            let batch_size = case.shape[0] as usize;
            let num_heads = case.shape[1] as usize;
            let num_kv_heads = case.shape[2] as usize;
            let head_dim = case.shape[3] as usize;
            let row_counts: Vec<usize> =
                case.shape[4..].iter().map(|&rows| rows as usize).collect();
            anyhow::ensure!(row_counts.len() == batch_size, "invalid ragged spans");
            let q = bytes_to_f32_vec(&case.extra_input_bytes[0]);
            let k = bytes_to_f32_vec(&case.extra_input_bytes[1]);
            let v = bytes_to_f32_vec(&case.extra_input_bytes[2]);
            let q_row = num_heads * head_dim;
            let kv_row = num_kv_heads * head_dim;
            let mut output = Vec::with_capacity(row_counts.iter().sum::<usize>() * q_row);
            let mut global_row = 0usize;
            for row_count in row_counts {
                let mut layer = reference::RefKvLayer::default();
                for _ in 0..row_count {
                    output.extend(reference::attention_step(
                        num_heads,
                        num_kv_heads,
                        head_dim,
                        &q[global_row * q_row..(global_row + 1) * q_row],
                        &k[global_row * kv_row..(global_row + 1) * kv_row],
                        &v[global_row * kv_row..(global_row + 1) * kv_row],
                        &mut layer,
                    ));
                    global_row += 1;
                }
            }
            output
        }
        other => anyhow::bail!("L1 verifier: unknown op kind {other}"),
    };

    let compare = reference::compare(&smid_out, &ref_out, case.rtol, case.atol);
    Ok((smid_out, ref_out, compare))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_rope_attention_is_not_misclassified_as_bf16_weighted() {
        assert!(!is_bf16_weight_case("FusedRopeAttention"));
        assert!(is_bf16_weight_case(FUSED_DECODE_QKV_ROPE_ATTENTION));
        assert!(is_bf16_weight_case("FusedMatmulSiluBf16W"));
    }

    #[test]
    fn megakernel_median_handles_odd_even_and_large_samples() {
        assert_eq!(median_u64(&[9, 1, 5]), 5);
        assert_eq!(median_u64(&[10, 4, 8, 2]), 6);
        assert_eq!(median_u64(&[u64::MAX, u64::MAX]), u64::MAX);
    }

    #[test]
    fn batched_megakernel_matrix_rejects_invalid_campaign_sizes_before_cuda() {
        let range_error = run_decode_megakernel_matrices_ab(1, 0, 1, &[1]).unwrap_err();
        assert!(range_error.to_string().contains("2..=32"));
        let duplicate_error = run_decode_megakernel_matrices_ab(1, 0, 1, &[2, 2]).unwrap_err();
        assert!(duplicate_error.to_string().contains("unique"));
    }

    #[test]
    fn batched_megakernel_launch_contract_matches_physical_runtime_paths() {
        let expected = 640;
        let split = MegakernelLaunchCounts {
            kv_append: expected,
            batched_attention: expected,
            ..Default::default()
        };
        assert!(valid_batched_split_launches(split, expected));
        assert!(!valid_batched_megakernel_launches(split, expected));

        let one_launch = MegakernelLaunchCounts {
            fused: expected,
            parallel_qkv: expected,
            rope_attention: expected,
            kv_append: expected,
            full_decode: expected,
            batched_attention: expected,
        };
        assert!(valid_batched_megakernel_launches(one_launch, expected));
        assert!(!valid_batched_split_launches(one_launch, expected));
    }

    #[test]
    fn compile_failure_expands_to_every_independent_megakernel_cell() {
        let mut single = Vec::new();
        let mut batched = Vec::new();
        record_megakernel_topology_failure(
            &mut single,
            &mut batched,
            "qwen2-qkv-bias-rope-attention",
            &[2, 4, 8, 16, 32],
            &anyhow::anyhow!("nvcc failed"),
        );
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].batch_size, Some(1));
        assert_eq!(batched.len(), 5);
        assert_eq!(
            batched
                .iter()
                .map(|failure| failure.batch_size.unwrap())
                .collect::<Vec<_>>(),
            [2, 4, 8, 16, 32]
        );
        assert!(batched.iter().all(|failure| failure.error == "nvcc failed"));
    }

    #[test]
    #[ignore = "diagnostic: print emitted .cu for the L1 suite — run with `--ignored --nocapture`"]
    fn dump_l1_suite_cu_source() {
        for case in [
            KernelCase::matmul_f32(1, 4, 4, 0),
            KernelCase::matmul_f32(8, 8, 8, 1),
            KernelCase::matmul_f32(16, 32, 16, 2),
            KernelCase::matmul_f32(64, 64, 64, 3),
        ] {
            let tmp = tempfile::tempdir().unwrap();
            let paths = smid_codegen_cuda::emit_and_compile(&case.module, tmp.path()).unwrap();
            for p in &paths {
                println!("======== {} (case: {}) ========", p.display(), case.name);
                println!("{}", std::fs::read_to_string(p).unwrap());
            }
        }
    }

    #[test]
    #[ignore = "diagnostic: emit the paired decode CUDA source into SMID_MEGAKERNEL_CUDA_DIR"]
    fn dump_decode_megakernel_cuda_source() {
        let output_dir = std::env::var_os("SMID_MEGAKERNEL_CUDA_DIR")
            .map(std::path::PathBuf::from)
            .expect("SMID_MEGAKERNEL_CUDA_DIR must name an output directory");
        std::fs::create_dir_all(&output_dir).unwrap();
        for topology in MEGAKERNEL_MATRIX_TOPOLOGIES {
            let case = production_megakernel_case(topology, 4);
            let artifacts = smid_codegen_cuda::emitter::emit_artifacts(
                &case.module,
                &smid_codegen_cuda::emitter::WeightMap::new(),
                "sm_90",
            );
            let path = output_dir.join(format!("decode-megakernel-{topology}.cu"));
            std::fs::write(&path, artifacts.cu_source).unwrap();
            println!("{}", path.display());
        }
    }

    #[test]
    #[ignore = "diagnostic: emit ArgMax CUDA source into SMID_ARGMAX_CUDA_DIR"]
    fn dump_argmax_cuda_source() {
        let output_dir = std::env::var_os("SMID_ARGMAX_CUDA_DIR")
            .map(std::path::PathBuf::from)
            .expect("SMID_ARGMAX_CUDA_DIR must name an output directory");
        std::fs::create_dir_all(&output_dir).unwrap();
        let case = KernelCase::argmax_adversarial();
        let artifacts = smid_codegen_cuda::emitter::emit_artifacts(
            &case.module,
            &smid_codegen_cuda::emitter::WeightMap::new(),
            "sm_90",
        );
        let path = output_dir.join("argmax-warp-reduce.cu");
        std::fs::write(&path, artifacts.cu_source).unwrap();
        println!("{}", path.display());
    }

    #[test]
    fn matmul_case_runs_and_passes_on_cpu_path() {
        let case = KernelCase::matmul_f32(2, 4, 3, 7);
        let report = run_kernel_verifier("rtest", vec![case]).unwrap();
        // On the CPU fallback the runtime *is* the reference, so this
        // must pass. The first GPU divergence will surface as `failed`.
        assert_eq!(report.total, 1);
        assert_eq!(report.passed, 1);
        assert_eq!(report.failed, 0);
        assert!(report.diff_report.mismatches.is_empty());
        assert!(report.reproducers.is_empty());
    }

    #[test]
    fn injected_mismatch_writes_reproducer() {
        // Engine gets one set of weights; the verifier reference is
        // computed with a different set. The verifier must flag the
        // mismatch and emit a reproducer.
        let mut case = KernelCase::matmul_f32(2, 3, 2, 11);
        let mut ref_w = case.weight_bytes.clone();
        // Bump the first reference weight away from the engine's value.
        let mut b0 = f32::from_le_bytes([ref_w[0], ref_w[1], ref_w[2], ref_w[3]]);
        b0 += 1.0;
        ref_w[..4].copy_from_slice(&b0.to_le_bytes());
        case.reference_weight_bytes = Some(ref_w);

        let report = run_kernel_verifier("rtest", vec![case]).unwrap();
        assert_eq!(report.failed, 1);
        assert_eq!(report.reproducers.len(), 1);
        assert!(!report.diff_report.mismatches.is_empty());
        assert!(report.diff_report.mismatches[0].max_abs_error > 0.0);
        let repro = &report.reproducers[0];
        assert_eq!(repro.op_kind, "MatMul");
        assert!(repro.expected_output_hash.is_some());
        assert!(repro.smid_output_hash.is_some());
    }

    // --- Per-op L1 cases. On the CPU fallback the runtime *is* the
    //     reference, so each of these must pass; the signal value is
    //     GPU divergence, which a future vast.ai L1 run will surface as
    //     `failed`. ---

    #[test]
    fn rms_norm_cases_pass_on_cpu_path() {
        let cases = vec![
            KernelCase::rms_norm(2, 16, false, 21),
            KernelCase::rms_norm(4, 32, true, 22),
            KernelCase::rms_norm(1, 64, true, 23),
        ];
        let report = run_kernel_verifier("rtest", cases).unwrap();
        assert_eq!(report.total, 3);
        assert_eq!(report.passed, 3);
        assert_eq!(report.failed, 0);
        assert!(report.diff_report.mismatches.is_empty());
    }

    #[test]
    fn rope_cases_pass_on_cpu_path() {
        let cases = vec![
            KernelCase::rope(4, 64, 0, 10000.0, 31),
            KernelCase::rope(8, 128, 5, 10000.0, 32),
            // SmolLM2 uses rope_theta = 1000000.0.
            KernelCase::rope(4, 64, 7, 1_000_000.0, 33),
            KernelCase::rope_linear(4, 64, 37, 1_000_000.0, 8.0, 35),
            KernelCase::rope_batched_irregular(4, 64, &[3, 11, 7], 1_000_000.0, 34),
        ];
        let report = run_kernel_verifier("rtest", cases).unwrap();
        assert_eq!(report.total, 5);
        assert_eq!(report.passed, 5);
        assert_eq!(report.failed, 0);
        assert!(report.diff_report.mismatches.is_empty());
    }

    #[test]
    fn elementwise_cases_pass_on_cpu_path() {
        let cases = vec![
            KernelCase::elementwise_silu(64, 41),
            KernelCase::elementwise_gelu(64, 42),
            KernelCase::elementwise_relu(64, 43),
            KernelCase::elementwise_add(64, 44),
            KernelCase::elementwise_mul(64, 45),
        ];
        let report = run_kernel_verifier("rtest", cases).unwrap();
        assert_eq!(report.total, 5);
        assert_eq!(report.passed, 5);
        assert_eq!(report.failed, 0);
        assert!(report.diff_report.mismatches.is_empty());
    }

    #[test]
    fn softmax_cases_pass_on_cpu_path() {
        let cases = vec![
            KernelCase::softmax(2, 32, 51),
            KernelCase::softmax(4, 64, 52),
            KernelCase::softmax_all_negative(33, 16, 53),
        ];
        let report = run_kernel_verifier("rtest", cases).unwrap();
        assert_eq!(report.total, 3);
        assert_eq!(report.passed, 3);
        assert_eq!(report.failed, 0);
        assert!(report.diff_report.mismatches.is_empty());
    }

    #[test]
    fn argmax_cases_pass_on_cpu_path() {
        let cases = vec![
            KernelCase::argmax(1, 257, 53),
            KernelCase::argmax(4, 257, 54),
            KernelCase::argmax_adversarial(),
        ];
        let report = run_kernel_verifier("rtest", cases).unwrap();
        assert_eq!(report.total, 3);
        assert_eq!(report.passed, 3);
        assert_eq!(report.failed, 0);
        assert!(report.diff_report.mismatches.is_empty());
    }

    #[test]
    fn attention_cases_pass_on_cpu_path() {
        // MHA: 4 heads, head_dim 32, 3 cache steps.
        // GQA: 8 Q heads share 2 KV heads (group=4), head_dim 32, 4 steps.
        // Growth: 20 steps crosses the device cache's 16-row initial
        // allocation and verifies that distinct historical rows survive.
        let cases = vec![
            KernelCase::attention_mha(4, 32, 3, 61),
            KernelCase::attention_gqa(8, 2, 32, 4, 62),
            KernelCase::attention_gqa(4, 2, 8, 20, 63),
            KernelCase::fused_rope_attention_gqa(4, 2, 8, 4, 66),
            KernelCase::fused_decode_qkv_rope_attention(20, 10, 32, 320, 4, 67),
            KernelCase::fused_decode_qkv_bias_rope_attention(8, 2, 128, 1024, 4, 72),
            KernelCase::fused_decode_qkv_gemma2_softcap_attention(4, 2, 1024, 4, 71),
            KernelCase::fused_decode_qkv_llama3_rope_attention(8, 2, 32, 320, 4, 70),
            KernelCase::fused_decode_qkv_qk_norm_rope_attention(16, 8, 128, 1024, 4, 68),
            KernelCase::fused_decode_qkv_qk_norm_linear_rope_attention(4, 1, 256, 1152, 4, 8.0, 69),
            KernelCase::attention_batched_gqa(3, 4, 2, 8, 3, 64),
            KernelCase::attention_ragged_prefill_gqa(&[2, 4, 3], 4, 2, 8, 65),
        ];
        let report = run_kernel_verifier("rtest", cases).unwrap();
        assert_eq!(report.total, 12);
        assert_eq!(
            report.passed, 12,
            "attention failures: {:?}",
            report.reproducers
        );
        assert_eq!(report.failed, 0);
        assert!(report.diff_report.mismatches.is_empty());
    }

    #[test]
    fn gemma2_softcap_case_is_numerically_discriminating() {
        let capped = KernelCase::fused_decode_qkv_gemma2_softcap_attention(4, 2, 1024, 4, 71);
        let (capped_output, _, capped_compare) = run_one_case(&capped).unwrap();
        assert!(capped_compare.passed);

        let mut uncapped = capped.clone();
        for node in &mut uncapped.module.nodes {
            if let Op::Attention(attention) = &mut node.op {
                attention.score_softcap = 0.0;
            }
        }
        let (uncapped_output, _, uncapped_compare) = run_one_case(&uncapped).unwrap();
        assert!(uncapped_compare.passed);
        let max_delta = capped_output
            .iter()
            .zip(&uncapped_output)
            .map(|(capped, uncapped)| (capped - uncapped).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_delta > 1e-3,
            "softcap stress case must change output, max delta was {max_delta}"
        );
    }

    #[test]
    fn qwen2_bias_decode_case_is_numerically_discriminating() {
        let biased = KernelCase::fused_decode_qkv_bias_rope_attention(8, 2, 128, 1024, 4, 72);
        let (biased_output, _, biased_compare) = run_one_case(&biased).unwrap();
        assert!(biased_compare.passed);

        let mut unbiased = biased.clone();
        let q_values = 8 * 128 * 1024;
        let kv_values = 2 * 128 * 1024;
        let mut packed = bytes_to_f32_vec(&unbiased.weight_bytes);
        packed[q_values + 2 * kv_values..].fill(0.0);
        unbiased.weight_bytes = f32_slice_to_bytes(&packed);
        let (unbiased_output, _, unbiased_compare) = run_one_case(&unbiased).unwrap();
        assert!(unbiased_compare.passed);
        let max_delta = biased_output
            .iter()
            .zip(&unbiased_output)
            .map(|(biased, unbiased)| (biased - unbiased).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_delta > 1e-3,
            "Qwen projection biases must change output, max delta was {max_delta}"
        );
    }

    #[test]
    fn kernel_cases_use_specific_component_tags() {
        assert_eq!(
            KernelCase::attention_mha(2, 8, 1, 1).tag,
            smid_orchestrate::tag::KERNEL_ATTENTION
        );
        assert_eq!(
            KernelCase::elementwise_silu(8, 2).tag,
            smid_orchestrate::tag::KERNEL_ELEMENTWISE
        );
        assert_eq!(
            KernelCase::rms_norm(1, 8, false, 3).tag,
            smid_orchestrate::tag::KERNEL_NORM
        );
    }

    #[test]
    fn bf16_matmul_cases_pass_on_cpu_path() {
        // n*k must clear the engine's 100_000-element bf16-sim gate.
        // 4x320x320 ⇒ n*k = 102_400; 2x400x320 ⇒ n*k = 128_000.
        let cases = vec![
            KernelCase::matmul_bf16weight(4, 320, 320, 71),
            KernelCase::matmul_bf16ab_tensorcore(2, 400, 320, 72),
        ];
        let report = run_kernel_verifier("rtest", cases).unwrap();
        assert_eq!(report.total, 2);
        assert_eq!(report.passed, 2);
        assert_eq!(report.failed, 0);
        assert!(report.diff_report.mismatches.is_empty());
    }

    #[test]
    fn tensorcore_case_matches_production_activation_abi() {
        let case = KernelCase::matmul_bf16ab_tensorcore(2, 400, 320, 72);
        let Op::MatMul(matmul) = &case.module.nodes[0].op else {
            panic!("tensor-core case must contain MatMul");
        };
        assert_eq!(matmul.a_dtype, DType::F32);
        assert_eq!(matmul.b_dtype, DType::Bf16);
        assert_eq!(matmul.c_dtype, DType::F32);
        assert_eq!(matmul.n % 16, 0);
        assert_eq!(matmul.k % 16, 0);
        assert!((matmul.n as usize) * (matmul.k as usize) >= 100_000);
    }

    #[test]
    fn full_l1_suite_passes_on_cpu_path() {
        // One case per op family + the existing f32 matmul shapes, to
        // guard against a regression in any single op's wiring.
        let cases = vec![
            KernelCase::matmul_f32(8, 8, 8, 1),
            KernelCase::matmul_bf16weight(4, 320, 320, 71),
            KernelCase::matmul_bf16ab_tensorcore(2, 400, 320, 72),
            KernelCase::rms_norm(2, 16, true, 21),
            KernelCase::rope(4, 64, 3, 10000.0, 31),
            KernelCase::rope_batched_irregular(4, 64, &[3, 11, 7], 1_000_000.0, 34),
            KernelCase::elementwise_silu(32, 41),
            KernelCase::elementwise_gelu(32, 42),
            KernelCase::elementwise_relu(32, 43),
            KernelCase::elementwise_add(32, 44),
            KernelCase::elementwise_mul(32, 45),
            KernelCase::softmax(2, 32, 51),
            KernelCase::softmax_all_negative(33, 16, 52),
            KernelCase::argmax(4, 257, 53),
            KernelCase::argmax_adversarial(),
            KernelCase::attention_mha(4, 32, 3, 61),
            KernelCase::attention_gqa(8, 2, 32, 4, 62),
            KernelCase::attention_gqa(4, 2, 8, 20, 63),
            KernelCase::attention_batched_gqa(3, 4, 2, 8, 3, 64),
            KernelCase::attention_ragged_prefill_gqa(&[2, 4, 3], 4, 2, 8, 65),
            KernelCase::fused_rope_attention_gqa(4, 2, 8, 4, 66),
            KernelCase::fused_decode_qkv_rope_attention(20, 10, 32, 320, 4, 67),
            KernelCase::fused_decode_qkv_bias_rope_attention(8, 2, 128, 1024, 4, 72),
            KernelCase::fused_decode_qkv_gemma2_softcap_attention(4, 2, 1024, 4, 71),
            KernelCase::fused_decode_qkv_llama3_rope_attention(8, 2, 32, 320, 4, 70),
            KernelCase::fused_decode_qkv_qk_norm_rope_attention(16, 8, 128, 1024, 4, 68),
            KernelCase::fused_decode_qkv_qk_norm_linear_rope_attention(4, 1, 256, 1152, 4, 8.0, 69),
            KernelCase::fused_matmul_silu_bf16ab(2, 320, 320, 73),
            KernelCase::fused_matmul_bias_bf16ab(2, 320, 320, 74),
            KernelCase::fused_matmul_add_bf16ab_splitk(2, 160, 640, 2, 87),
            KernelCase::fused_matmul_add_bf16ab_splitk(2, 160, 640, 4, 88),
            KernelCase::fused_matmul_add_bf16ab_splitk(2, 160, 640, 8, 89),
            KernelCase::fused_matmul_silu_bf16w(1, 320, 320, 75),
            KernelCase::fused_matmul_silu_bf16w(16, 320, 320, 76),
            KernelCase::fused_matmul_bias_bf16w(1, 320, 320, 77),
            KernelCase::fused_matmul_bias_bf16w(16, 320, 320, 78),
            KernelCase::fused_matmul_mul_bf16w(1, 320, 320, 79),
            KernelCase::fused_matmul_mul_bf16w(16, 320, 320, 80),
            KernelCase::fused_matmul_add_bf16w(1, 320, 320, 81),
            KernelCase::fused_matmul_add_bf16w(16, 320, 320, 82),
            KernelCase::fused_qkv_bf16w(1, 320, 320, 83),
            KernelCase::fused_qkv_bf16w(16, 320, 320, 84),
            KernelCase::fused_qkv_bias_bf16w(1, 320, 320, 85),
            KernelCase::fused_qkv_bias_bf16w(16, 320, 320, 86),
        ];
        let report = run_kernel_verifier("rtest", cases).unwrap();
        assert_eq!(report.total, 44);
        assert_eq!(
            report.failed, 0,
            "L1 mismatches: {:#?}",
            report.diff_report.mismatches
        );
        assert_eq!(report.passed, 44);
        assert!(report.diff_report.mismatches.is_empty());
    }
}
