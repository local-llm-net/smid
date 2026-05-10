//! Algorithm library: trait, catalog, and exact-only v0 implementations.
//!
//! Every operation in the IR has multiple implementations registered against it.
//! The compiler's selection stage picks the cheapest one whose error model fits
//! the per-tile budget.

#![warn(missing_docs)]

pub mod algorithm;
pub mod catalog;
pub mod cost_model;
pub mod error_model;
pub mod op_kind;
pub mod stubs;

pub use algorithm::*;
pub use catalog::*;
pub use cost_model::*;
pub use error_model::*;
pub use op_kind::*;
pub use stubs::*;

use std::sync::Arc;

/// Build a catalog containing only the exact-only Phase 0 stubs.
///
/// This is the baseline every selector falls back to when no approximation
/// passes the quality budget.
pub fn default_catalog() -> Catalog {
    let mut catalog = Catalog::new();
    catalog.register(Arc::new(ExactMatMul));
    catalog.register(Arc::new(ExactContract));
    catalog.register(Arc::new(ExactSoftmax));
    catalog.register(Arc::new(ExactNorm));
    catalog.register(Arc::new(ExactElementwise));
    catalog.register(Arc::new(ExactGather));
    catalog.register(Arc::new(ExactReduce));
    catalog.register(Arc::new(ExactKvRead));
    catalog.register(Arc::new(ExactKvWrite));
    catalog.register(Arc::new(ExactSample));
    catalog
}
