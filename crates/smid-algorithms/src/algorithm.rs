//! The `Algorithm` trait: every implementation registered in the catalog.

use smid_ir::{ops::Op, weights::WeightRef};

use crate::{cost_model::CostEstimate, error_model::ErrorEstimate};

/// Which IR operation this algorithm targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OpKind {
    MatMul,
    Contract,
    Softmax,
    Norm,
    Elementwise,
    Gather,
    Reduce,
    KvRead,
    KvWrite,
    Sample,
}

/// Hard constraints for algorithm applicability.
#[derive(Debug, Clone)]
pub struct Applicability {
    pub can_apply: bool,
    pub reason: Option<String>,
}

/// Context passed to applicability checks.
pub struct Context {
    // TODO: shapes, dtypes, target capabilities.
}

/// A single algorithm implementation.
pub trait Algorithm: Send + Sync {
    /// Which IR op this algorithm implements.
    fn op_kind(&self) -> OpKind;

    /// Hard constraints on whether this algorithm can be considered.
    fn applicability(&self, _op: &Op, _ctx: &Context) -> Applicability {
        Applicability {
            can_apply: true,
            reason: None,
        }
    }

    /// Target-specific cost estimate.
    fn cost_model(&self, _op: &Op, _target: &Target) -> CostEstimate;

    /// Worst-case or distribution-dependent error.
    fn error_model(&self, _op: &Op, _weights: &WeightRef) -> ErrorEstimate;
}

/// Target descriptor (placeholder).
pub struct Target {
    pub id: String,
}
