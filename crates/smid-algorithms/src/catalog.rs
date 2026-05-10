//! Algorithm catalog: registration and lookup.

use std::sync::Arc;

use crate::algorithm::{Algorithm, OpKind};

/// Registry of all algorithms.
pub struct Catalog {
    algorithms: Vec<Arc<dyn Algorithm>>,
}

impl Catalog {
    /// Create an empty catalog.
    pub fn new() -> Self {
        Self {
            algorithms: Vec::new(),
        }
    }

    /// Register an algorithm.
    pub fn register(&mut self, algo: Arc<dyn Algorithm>) {
        self.algorithms.push(algo);
    }

    /// Find all algorithms for a given op kind.
    pub fn for_op(&self, kind: OpKind) -> impl Iterator<Item = &Arc<dyn Algorithm>> {
        self.algorithms.iter().filter(move |a| a.op_kind() == kind)
    }
}

impl Default for Catalog {
    fn default() -> Self {
        Self::new()
    }
}
