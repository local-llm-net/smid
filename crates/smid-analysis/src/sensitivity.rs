//! Sensitivity analysis: how much perturbing each tile moves output quality.

use anyhow::Result;
use smid_ir::IrModule;

/// Sensitivity method.
pub enum SensitivityMethod {
    Gradient,
    Hessian,
    Empirical,
}

/// Run sensitivity analysis on an IR module.
pub fn analyze(_module: &IrModule, _method: SensitivityMethod) -> Result<SensitivityMap> {
    // TODO: Phase 2 — gradient/Hessian/empirical passes.
    todo!("sensitivity analysis")
}

/// Per-tile sensitivity scores.
pub struct SensitivityMap {
    // TODO: Map from (op_id, tile_index) to score.
}
