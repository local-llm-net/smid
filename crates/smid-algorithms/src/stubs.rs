//! Exact-only algorithm stubs for every IR operation.
//!
//! These serve as the Phase 0 baseline: they claim full accuracy
//! and provide a conservative cost estimate so the greedy selector
//! always has at least one valid candidate per op.

use smid_ir::{ops::Op, weights::WeightRef};

use crate::{
    algorithm::{Algorithm, OpKind, Target},
    cost_model::CostEstimate,
    error_model::ErrorEstimate,
};

/// Exact dense matmul via cuBLAS / MKL / reference.
pub struct ExactMatMul;

/// Exact tensor contraction (einsum) via reference loops.
pub struct ExactContract;

/// Exact softmax (online algorithm).
pub struct ExactSoftmax;

/// Exact RMSNorm / LayerNorm.
pub struct ExactNorm;

/// Exact elementwise (SILU, GELU, etc.).
pub struct ExactElementwise;

/// Exact learned broadcast bias addition.
pub struct ExactBiasAdd;

/// Exact contiguous final-dimension slice.
pub struct ExactLastDimSlice;

/// Exact embedding gather.
pub struct ExactGather;

/// Exact reduction (sum, max, argmax).
pub struct ExactReduce;

/// Exact KV cache read.
pub struct ExactKvRead;

/// Exact KV cache write.
pub struct ExactKvWrite;

/// Exact token sampling (argmax / top-k / top-p).
pub struct ExactSample;

/// Exact rotary position embedding (RoPE).
pub struct ExactRotaryPositionEmbedding;

/// Exact multi-head attention (with KV cache, runtime-managed).
pub struct ExactAttention;

macro_rules! exact_stub {
    ($name:ident, $kind:expr, $label:expr) => {
        impl Algorithm for $name {
            fn op_kind(&self) -> OpKind {
                $kind
            }
            fn name(&self) -> &str {
                $label
            }
            fn cost_model(&self, op: &Op, target: &Target) -> CostEstimate {
                CostEstimate {
                    relative_cost: crate::cost_model::op_cost(op, target),
                }
            }
            fn error_model(&self, _op: &Op, _weights: &WeightRef) -> ErrorEstimate {
                ErrorEstimate {
                    max_abs_error: 0.0,
                    max_rel_error: 0.0,
                }
            }
            fn declared_error(&self) -> ErrorEstimate {
                ErrorEstimate {
                    max_abs_error: 0.0,
                    max_rel_error: 0.0,
                }
            }
        }
    };
}

exact_stub!(ExactMatMul, OpKind::MatMul, "exact-matmul");
exact_stub!(ExactContract, OpKind::Contract, "exact-contract");
exact_stub!(ExactSoftmax, OpKind::Softmax, "exact-softmax");
exact_stub!(ExactNorm, OpKind::Norm, "exact-norm");
exact_stub!(ExactElementwise, OpKind::Elementwise, "exact-elementwise");
exact_stub!(ExactBiasAdd, OpKind::BiasAdd, "exact-bias-add");
exact_stub!(
    ExactLastDimSlice,
    OpKind::LastDimSlice,
    "exact-last-dim-slice"
);
exact_stub!(ExactGather, OpKind::Gather, "exact-gather");
exact_stub!(ExactReduce, OpKind::Reduce, "exact-reduce");
exact_stub!(ExactKvRead, OpKind::KvRead, "exact-kv-read");
exact_stub!(ExactKvWrite, OpKind::KvWrite, "exact-kv-write");
exact_stub!(ExactSample, OpKind::Sample, "exact-sample");
exact_stub!(
    ExactRotaryPositionEmbedding,
    OpKind::RotaryPositionEmbedding,
    "exact-rotary-position-embedding"
);
exact_stub!(ExactAttention, OpKind::Attention, "exact-attention");
