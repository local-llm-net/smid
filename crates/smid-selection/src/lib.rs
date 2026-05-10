//! Constrained algorithm selection: greedy optimizer with backtracking.
//!
//! Given the analysis bundle (per-tile error budgets) and the algorithm library
//! (cost / error / applicability per algorithm per op), selection picks one
//! algorithm per op to minimize total cost while satisfying every constraint.

#![warn(missing_docs)]

pub mod optimizer;
pub mod result;

pub use optimizer::*;
pub use result::*;
