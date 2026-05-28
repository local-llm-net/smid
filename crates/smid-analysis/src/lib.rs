//! Weight-structure and sensitivity analysis.
//!
//! Produces the analysis bundle that drives every selection decision downstream.
//! Two halves run independently:
//!   1. Weight-structure analysis (per-tensor, target-independent)
//!   2. Sensitivity analysis (per-op, calibration-set-driven)

#![warn(missing_docs)]

pub mod bundle;
pub mod calibration;
pub mod error_budget;
pub mod sensitivity;
pub mod weight_structure;

pub use bundle::*;
pub use calibration::*;
pub use error_budget::*;
pub use sensitivity::*;
pub use weight_structure::*;
