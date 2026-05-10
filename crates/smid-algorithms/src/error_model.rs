//! Error models for algorithm selection.

/// Estimated approximation error vs. exact computation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErrorEstimate {
    /// Maximum per-element absolute error.
    pub max_abs_error: f64,
    /// Maximum per-element relative error.
    pub max_rel_error: f64,
}
