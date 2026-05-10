//! Selection result: annotated IR.

use smid_algorithms::algorithm::OpKind;
use smid_ir::ir::NodeId;
use std::sync::Arc;

/// Output of the selection stage.
///
/// Maps every IR node to the chosen algorithm and its parameters.
#[derive(Debug, Clone)]
pub struct SelectionResult {
    /// Chosen algorithm per node.
    pub choices: Vec<AlgorithmChoice>,
}

/// A single selected algorithm for a node.
pub struct AlgorithmChoice {
    /// The IR node this choice applies to.
    pub node_id: NodeId,
    /// The operation kind.
    pub op_kind: OpKind,
    /// The selected algorithm.
    pub algorithm: Arc<dyn smid_algorithms::algorithm::Algorithm>,
    /// Estimated cost of this choice on the target.
    pub estimated_cost: f64,
}

impl std::fmt::Debug for AlgorithmChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AlgorithmChoice")
            .field("node_id", &self.node_id)
            .field("op_kind", &self.op_kind)
            .field("estimated_cost", &self.estimated_cost)
            .finish_non_exhaustive()
    }
}

impl Clone for AlgorithmChoice {
    fn clone(&self) -> Self {
        Self {
            node_id: self.node_id,
            op_kind: self.op_kind,
            algorithm: Arc::clone(&self.algorithm),
            estimated_cost: self.estimated_cost,
        }
    }
}

impl SelectionResult {
    /// Total estimated cost across all chosen algorithms.
    pub fn total_cost(&self) -> f64 {
        self.choices.iter().map(|c| c.estimated_cost).sum()
    }

    /// Look up the choice for a specific node.
    pub fn for_node(&self, node_id: NodeId) -> Option<&AlgorithmChoice> {
        self.choices.iter().find(|c| c.node_id == node_id)
    }
}
