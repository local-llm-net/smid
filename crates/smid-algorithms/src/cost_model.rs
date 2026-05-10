//! Cost estimates for algorithm selection.

/// Estimated execution cost on a specific target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CostEstimate {
    /// Predicted cycles or relative cost (lower is better).
    pub relative_cost: f64,
}
