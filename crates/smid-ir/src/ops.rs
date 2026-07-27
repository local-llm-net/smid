//! IR operation set (v0).
//!
//! Small, orthogonal op set. Higher-level ops (attention block, MLP) are patterns
//! of these, not opaque primitives.

use rkyv::{Archive, Deserialize, Serialize};

/// Supported data types in the IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub enum DType {
    /// IEEE 754 single-precision floating point.
    F32,
    /// IEEE 754 half-precision floating point.
    F16,
    /// Brain floating point with an 8-bit exponent.
    Bf16,
    /// FP8 with four exponent bits and three mantissa bits.
    F8e4m3,
    /// FP8 with five exponent bits and two mantissa bits.
    F8e5m2,
    /// Signed 32-bit integer.
    I32,
    /// Signed 8-bit integer.
    I8,
    /// Unsigned 8-bit integer.
    U8,
}

/// A single operation in the Smid IR.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub enum Op {
    /// Dense matrix multiplication.
    MatMul(MatMul),
    /// Generalized tensor contraction.
    Contract(Contract),
    /// Softmax normalization.
    Softmax(Softmax),
    /// RMSNorm or LayerNorm.
    Norm(Norm),
    /// Elementwise expression.
    Elementwise(Elementwise),
    /// Add a learned checkpoint bias across the last tensor dimension.
    BiasAdd(BiasAdd),
    /// Slice a contiguous range from the final tensor dimension.
    LastDimSlice(LastDimSlice),
    /// Embedding-table gather.
    Gather(Gather),
    /// Tensor reduction.
    Reduce(Reduce),
    /// Explicit KV-cache read.
    KvRead(KvRead),
    /// Explicit KV-cache write.
    KvWrite(KvWrite),
    /// Token sampling.
    Sample(Sample),
    /// Rotary positional embedding.
    RotaryPositionEmbedding(RotaryPositionEmbedding),
    /// Multi-head attention with an external KV cache. Inputs are
    /// `(Q, K, V)` projections of the current step's token; the op
    /// appends K and V to the layer's cache (keyed by `cache_id`) and
    /// computes `softmax(softcap((Q · K_history^T) * score_scale)) · V_history`,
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
    /// Number of rows in the left operand and output.
    pub m: u32,
    /// Number of columns in the right operand and output.
    pub n: u32,
    /// Contracted inner dimension.
    pub k: u32,
    /// Element type of the left operand.
    pub a_dtype: DType,
    /// Element type of the right operand.
    pub b_dtype: DType,
    /// Element type of the output.
    pub c_dtype: DType,
    /// Whether the right operand is an immutable checkpoint weight.
    pub b_is_weight: bool,
    /// Checkpoint tensor name for the B weight (if `b_is_weight`).
    pub weight_name: Option<String>,
}

/// Generalized tensor contraction (einsum-equivalent).
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct Contract {
    /// Shape of the left operand.
    pub a_shape: Vec<u32>,
    /// Shape of the right operand.
    pub b_shape: Vec<u32>,
    /// Pairs of `(a_dimension, b_dimension)` to contract.
    pub contract_dims: Vec<(usize, usize)>,
}

/// Softmax over the last dimension.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct Softmax {
    /// Dimension over which probabilities are normalized.
    pub dim: u32,
}

/// RMSNorm or LayerNorm.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct Norm {
    /// Trailing dimensions covered by normalization.
    pub normalized_shape: Vec<u32>,
    /// Whether a learned multiplicative scale is present.
    pub has_gamma: bool,
    /// Whether a learned additive bias is present.
    pub has_beta: bool,
    /// Checkpoint name of the per-feature gamma scale (e.g.
    /// `model.layers.3.input_layernorm.weight`). Set by the IR builder
    /// so the engine can multiply the post-RMS output by gamma. `None`
    /// for synthetic IR built without a checkpoint, in which case the
    /// engine treats gamma as 1 (the historical behaviour).
    pub gamma_name: Option<String>,
    /// Epsilon added to the per-row mean square before reciprocal square
    /// root. This is checkpoint-defined (`1e-5` for many Llama-family
    /// models, `1e-6` for Gemma 2) and therefore must not be hard-coded by
    /// a backend.
    pub epsilon: f32,
    /// Constant added to each learned gamma element before multiplication.
    ///
    /// Most RMSNorm checkpoints use `0.0`. Gemma 2 initializes its stored
    /// weights around zero and evaluates with `(1 + weight)`, so it uses
    /// `1.0`.
    pub gamma_offset: f32,
}

/// Elementwise operation parameterized by a small DSL.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct Elementwise {
    /// Scalar expression applied by the operation.
    pub expr: ElementwiseExpr,
}

/// Broadcast addition of a learned one-dimensional checkpoint bias.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct BiasAdd {
    /// Width of the last dimension and bias vector.
    pub dim: u32,
    /// Exact checkpoint tensor name of the learned bias.
    pub bias_name: String,
}

/// Contiguous slice of the final dimension, preserving all leading rows.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct LastDimSlice {
    /// Width of the unsliced final input dimension.
    pub input_dim: u32,
    /// First column included in the output.
    pub offset: u32,
    /// Number of columns included in the output.
    pub len: u32,
}

/// Elementwise expression DSL.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub enum ElementwiseExpr {
    /// Sigmoid linear unit activation.
    Silu,
    /// Gaussian error linear unit activation.
    Gelu,
    /// Rectified linear unit activation.
    Relu,
    /// Elementwise addition.
    Add,
    /// Elementwise multiplication.
    Mul,
    /// Reciprocal square root.
    Rsqrt,
    /// Multiply every element by a compile-time scalar.
    Scale(f32),
    /// Symmetric tanh soft-cap: `cap * tanh(x / cap)`.
    SoftCap(f32),
}

/// Embedding / gather lookup.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct Gather {
    /// Number of rows in the embedding table.
    pub vocab_size: u32,
    /// Width of each embedding vector.
    pub embedding_dim: u32,
}

/// Reduction (sum / max / argmax).
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct Reduce {
    /// Dimension over which values are reduced.
    pub dim: u32,
    /// Reduction to perform.
    pub op: ReduceOp,
}

/// Reduction operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub enum ReduceOp {
    /// Sum all values along the selected dimension.
    Sum,
    /// Return the maximum value along the selected dimension.
    Max,
    /// Return the index of the maximum value.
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
    /// Maximum number of most-recent keys visible to each query.
    ///
    /// `0` means full causal attention. A non-zero value implements local
    /// sliding-window attention as used by Mistral: query position `p`
    /// attends to `[max(0, p + 1 - window_size), p]`.
    pub window_size: u32,
    /// Multiplicative scale applied to each Q·K score before softmax.
    /// Standard attention uses `head_dim^-0.5`; Gemma 2 uses
    /// `query_pre_attn_scalar^-0.5`.
    pub score_scale: f32,
    /// Symmetric tanh soft-cap applied after score scaling and before
    /// softmax. `0.0` disables soft-capping.
    pub score_softcap: f32,
}

/// KV cache read.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct KvRead {
    /// Identifier of the logical per-layer cache.
    pub cache_id: u32,
    /// Sequence position to read.
    pub position: u32,
}

/// KV cache write.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct KvWrite {
    /// Identifier of the logical per-layer cache.
    pub cache_id: u32,
    /// Sequence position to write.
    pub position: u32,
}

/// Token sampling.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct Sample {
    /// Number of logits in the model vocabulary.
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
    /// Optional checkpoint-defined rotary frequency scaling.
    pub scaling: RopeScaling,
}

/// Checkpoint-defined RoPE frequency scaling.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub enum RopeScaling {
    /// Standard RoPE with one geometric frequency schedule.
    None,
    /// Phi-3 LongRoPE. One factor per rotary pair is selected for the entire
    /// forward from the invocation's maximum sequence length.
    LongRope(LongRopeScaling),
    /// Llama 3.1/3.3 piecewise wavelength scaling.
    Llama3(Llama3RopeScaling),
    /// Uniform position interpolation used by Hugging Face's `linear` policy.
    Linear(LinearRopeScaling),
}

/// Phi-3 LongRoPE parameters.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct LongRopeScaling {
    /// Original context length used during pretraining.
    pub original_max_position_embeddings: u32,
    /// Per-pair divisors used within the original context length.
    pub short_factors: Vec<f32>,
    /// Per-pair divisors used beyond the original context length.
    pub long_factors: Vec<f32>,
    /// Multiplicative scale applied to both cosine and sine.
    pub attention_factor: f32,
}

/// Llama 3.1/3.3 piecewise RoPE parameters lowered to per-pair divisors.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct Llama3RopeScaling {
    /// One inverse-frequency divisor per rotary pair.
    pub factors: Vec<f32>,
}

/// Uniform linear RoPE interpolation.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct LinearRopeScaling {
    /// Divisor applied to every inverse frequency.
    pub factor: f32,
}
