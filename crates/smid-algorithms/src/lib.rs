//! Algorithm library: trait, catalog, and exact-only v0 implementations.
//!
//! Every operation in the IR has multiple implementations registered against it.
//! The compiler's selection stage picks the cheapest one whose error model fits
//! the per-tile budget.

#![warn(missing_docs)]

pub mod algorithm;
pub mod approx;
pub mod catalog;
pub mod cost_model;
pub mod cpu;
pub mod cublaslt;
pub mod error_model;
pub mod op_kind;
pub mod stubs;

pub use algorithm::*;
pub use approx::*;
pub use catalog::*;
pub use cost_model::*;
pub use cpu::*;
pub use cublaslt::*;
pub use error_model::*;
pub use op_kind::*;
pub use stubs::*;

use std::sync::Arc;

/// Build a catalog containing exact stubs + Phase 2 approximate algorithms.
///
/// Approximate algorithms with `can_apply: false` are registered but
/// gated behind experimental flags. The selector only considers them
/// when explicitly enabled.
pub fn default_catalog() -> Catalog {
    let mut catalog = Catalog::new();
    // Exact baselines (always available).
    catalog.register(Arc::new(ExactMatMul));
    catalog.register(Arc::new(ExactContract));
    catalog.register(Arc::new(ExactSoftmax));
    catalog.register(Arc::new(ExactNorm));
    catalog.register(Arc::new(ExactElementwise));
    catalog.register(Arc::new(ExactBiasAdd));
    catalog.register(Arc::new(ExactLastDimSlice));
    catalog.register(Arc::new(ExactGather));
    catalog.register(Arc::new(ExactReduce));
    catalog.register(Arc::new(ExactKvRead));
    catalog.register(Arc::new(ExactKvWrite));
    catalog.register(Arc::new(ExactSample));
    catalog.register(Arc::new(ExactRotaryPositionEmbedding));
    catalog.register(Arc::new(ExactAttention));

    // Phase 2 approximate algorithms (risk-flagged).
    catalog.register(Arc::new(ApproxMaddnessMatmul));
    catalog.register(Arc::new(ApproxPqMatmul));
    catalog.register(Arc::new(ApproxPerformerAttention));
    catalog.register(Arc::new(ApproxPolynomialAttention));
    catalog.register(Arc::new(ApproxTopkMisraGries));
    catalog.register(Arc::new(ApproxInverseSqrt));

    // Phase 2 cuBLASLt profiling wrapper.
    catalog.register(Arc::new(CuBlasLtMatMul));

    // Phase 3 CPU-specific algorithms.
    catalog.register(Arc::new(CpuMaddnessMatmul));
    catalog.register(Arc::new(CpuInt8VnniMatmul));
    catalog.register(Arc::new(CpuAmxAttention));
    catalog.register(Arc::new(CpuSve2FlashAttention));

    catalog
}
