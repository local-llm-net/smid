//! Exact-only algorithm stubs for every IR operation.
//!
//! These serve as the Phase 0 baseline: they claim full accuracy
//! and provide a conservative cost estimate so the greedy selector
//! always has at least one valid candidate per op.

use smid_ir::{ops::Op, weights::WeightRef};

use crate::{
    algorithm::{Algorithm, Applicability, Context, OpKind, Target},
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

macro_rules! exact_stub {
    ($name:ident, $kind:expr, $cost:expr) => {
        impl Algorithm for $name {
            fn op_kind(&self) -> OpKind {
                $kind
            }
            fn cost_model(&self, _op: &Op, _target: &Target) -> CostEstimate {
                CostEstimate {
                    relative_cost: $cost,
                }
            }
            fn error_model(&self, _op: &Op, _weights: &WeightRef) -> ErrorEstimate {
                ErrorEstimate {
                    max_abs_error: 0.0,
                    max_rel_error: 0.0,
                }
            }
        }
    };
}

exact_stub!(ExactMatMul, OpKind::MatMul, 1.0);
exact_stub!(ExactContract, OpKind::Contract, 1.2);
exact_stub!(ExactSoftmax, OpKind::Softmax, 0.3);
exact_stub!(ExactNorm, OpKind::Norm, 0.2);
exact_stub!(ExactElementwise, OpKind::Elementwise, 0.1);
exact_stub!(ExactGather, OpKind::Gather, 0.1);
exact_stub!(ExactReduce, OpKind::Reduce, 0.15);
exact_stub!(ExactKvRead, OpKind::KvRead, 0.05);
exact_stub!(ExactKvWrite, OpKind::KvWrite, 0.05);
exact_stub!(ExactSample, OpKind::Sample, 0.01);
