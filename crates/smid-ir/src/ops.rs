//! IR operation set (v0).
//!
//! Small, orthogonal op set. Higher-level ops (attention block, MLP) are patterns
//! of these, not opaque primitives.

use rkyv::{Archive, Deserialize, Serialize};

/// Supported data types in the IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub enum DType {
    F32,
    F16,
    Bf16,
    F8e4m3,
    F8e5m2,
    I32,
    I8,
    U8,
}

/// A single operation in the Smid IR.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub enum Op {
    MatMul(MatMul),
    Contract(Contract),
    Softmax(Softmax),
    Norm(Norm),
    Elementwise(Elementwise),
    Gather(Gather),
    Reduce(Reduce),
    KvRead(KvRead),
    KvWrite(KvWrite),
    Sample(Sample),
    RotaryPositionEmbedding(RotaryPositionEmbedding),
    /// Multi-head attention with an external KV cache. Inputs are
    /// `(Q, K, V)` projections of the current step's token; the op
    /// appends K and V to the layer's cache (keyed by `cache_id`) and
    /// computes `softmax(Q · K_history^T / sqrt(head_dim)) · V_history`,
    /// outputting a flat `(num_heads * head_dim)` tensor that feeds
    /// the o_proj MatMul.
    ///
    /// Replaces the previous `(MatMul scores, Softmax, MatMul attn)`
    /// triple in the IR builder — that triple was actually computing
    /// head-to-head similarity, not real attention, and worked only
    /// because the model still produced *some* logits for argmax to
    /// pick.
    Attention(Attention),
}

/// Matrix multiplication: `C = A @ B`.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct MatMul {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub a_dtype: DType,
    pub b_dtype: DType,
    pub c_dtype: DType,
    pub b_is_weight: bool,
    /// Checkpoint tensor name for the B weight (if `b_is_weight`).
    pub weight_name: Option<String>,
}

/// Generalized tensor contraction (einsum-equivalent).
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct Contract {
    pub a_shape: Vec<u32>,
    pub b_shape: Vec<u32>,
    pub contract_dims: Vec<(usize, usize)>,
}

/// Softmax over the last dimension.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct Softmax {
    pub dim: u32,
}

/// RMSNorm or LayerNorm.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct Norm {
    pub normalized_shape: Vec<u32>,
    pub has_gamma: bool,
    pub has_beta: bool,
    /// Checkpoint name of the per-feature gamma scale (e.g.
    /// `model.layers.3.input_layernorm.weight`). Set by the IR builder
    /// so the engine can multiply the post-RMS output by gamma. `None`
    /// for synthetic IR built without a checkpoint, in which case the
    /// engine treats gamma as 1 (the historical behaviour).
    pub gamma_name: Option<String>,
}

/// Elementwise operation parameterized by a small DSL.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct Elementwise {
    pub expr: ElementwiseExpr,
}

/// Elementwise expression DSL.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub enum ElementwiseExpr {
    Silu,
    Gelu,
    Relu,
    Add,
    Mul,
    Rsqrt,
}

/// Embedding / gather lookup.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct Gather {
    pub vocab_size: u32,
    pub embedding_dim: u32,
}

/// Reduction (sum / max / argmax).
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct Reduce {
    pub dim: u32,
    pub op: ReduceOp,
}

/// Reduction operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub enum ReduceOp {
    Sum,
    Max,
    Argmax,
}

/// Multi-head attention parameters.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct Attention {
    /// Number of Q heads.
    pub num_heads: u32,
    /// Number of K/V heads (≤ num_heads under GQA). Each K/V head is
    /// shared across `num_heads / num_kv_heads` Q heads.
    pub num_kv_heads: u32,
    /// Dimension of each head.
    pub head_dim: u32,
    /// Identifier the runtime uses to look up the per-request KV
    /// cache buffer. Unique per (layer, request); the IR builder
    /// numbers them sequentially across layers.
    pub cache_id: u32,
}

/// KV cache read.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct KvRead {
    pub cache_id: u32,
    pub position: u32,
}

/// KV cache write.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct KvWrite {
    pub cache_id: u32,
    pub position: u32,
}

/// Token sampling.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct Sample {
    pub vocab_size: u32,
}

/// Rotary position embedding (RoPE).
///
/// Applies a rotation to pairs of elements in the last dimension.
/// Used after Q and K projections in transformer attention.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct RotaryPositionEmbedding {
    /// Number of attention heads.
    pub num_heads: u32,
    /// Dimension per head.
    pub head_dim: u32,
    /// RoPE theta base frequency (default 10000.0).
    pub rope_theta: f32,
    /// Maximum sequence length for precomputed frequency table.
    pub max_position_embeddings: u32,
}
