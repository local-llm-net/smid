//! Per-tile error budgets.
//!
//! Error budgets are derived from sensitivity analysis and constrain
//! the maximum approximation error allowed for each tile.
//! The selection optimizer uses these budgets to decide which
//! approximate algorithms are safe to apply.

/// Maximum acceptable error for a single tile.
#[derive(Debug, Clone, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[rkyv(derive(Debug))]
pub struct ErrorBudget {
    /// IR node id.
    pub node_id: u32,
    /// Tile index within the op.
    pub tile_index: u32,
    /// Maximum relative error (e.g. 0.01 = 1%).
    pub max_relative_error: f32,
    /// Maximum absolute error.
    pub max_absolute_error: f32,
}

impl ErrorBudget {
    /// Check if an algorithm's declared error fits within this budget.
    pub fn accepts(
        &self,
        relative_error: f32,
        absolute_error: f32,
    ) -> bool {
        relative_error <= self.max_relative_error
            && absolute_error <= self.max_absolute_error
    }
}
