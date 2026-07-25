//! IR module and graph structures.

use crate::ops::Op;
use rkyv::{Archive, Deserialize, Serialize};

/// A Smid IR module: typed SSA dataflow graph.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct IrModule {
    /// Graph nodes (ops in topological order where possible).
    pub nodes: Vec<Node>,
    /// Input tensors to the module.
    pub inputs: Vec<TensorId>,
    /// Output tensors from the module.
    pub outputs: Vec<TensorId>,
}

/// A node in the dataflow graph.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct Node {
    /// Unique identifier for this node.
    pub id: NodeId,
    /// The operation this node performs.
    pub op: Op,
    /// Input tensor edges.
    pub inputs: Vec<TensorId>,
    /// Output tensor edges.
    pub outputs: Vec<TensorId>,
}

/// Unique identifier for a node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct NodeId(pub u32);

/// Unique identifier for a tensor (SSA value).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct TensorId(pub u32);

impl IrModule {
    /// Validate SSA form:
    /// 1. Every node's output TensorId is unique (no redefinition).
    /// 2. Every input TensorId is either a module input or produced by a previous node.
    pub fn validate_ssa(&self) -> Result<(), SsaError> {
        let mut defined = std::collections::HashSet::new();
        for &input in &self.inputs {
            if !defined.insert(input) {
                return Err(SsaError::DuplicateInput(input));
            }
        }
        for node in &self.nodes {
            for &input in &node.inputs {
                if !defined.contains(&input) {
                    return Err(SsaError::UndefinedTensor {
                        tensor: input,
                        node: node.id,
                    });
                }
            }
            for &output in &node.outputs {
                if !defined.insert(output) {
                    return Err(SsaError::DuplicateOutput(output));
                }
            }
        }
        for &output in &self.outputs {
            if !defined.contains(&output) {
                return Err(SsaError::UndefinedOutput(output));
            }
        }
        Ok(())
    }
}

/// Errors that can occur during SSA validation.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SsaError {
    /// A tensor is declared more than once in the module input list.
    #[error("duplicate module input: {0:?}")]
    DuplicateInput(TensorId),
    /// A node consumes a tensor that is neither a module input nor a
    /// value produced by an earlier node.
    #[error("undefined tensor {tensor:?} used in node {node:?}")]
    UndefinedTensor {
        /// The undefined tensor identifier.
        tensor: TensorId,
        /// The node that attempted to consume the tensor.
        node: NodeId,
    },
    /// More than one node defines the same SSA tensor identifier.
    #[error("duplicate tensor definition: {0:?}")]
    DuplicateOutput(TensorId),
    /// A declared module output is not defined by the graph.
    #[error("module output references undefined tensor: {0:?}")]
    UndefinedOutput(TensorId),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::*;

    fn matmul_node(id: u32, input: u32, output: u32) -> Node {
        Node {
            id: NodeId(id),
            op: Op::MatMul(MatMul {
                m: 32,
                n: 64,
                k: 128,
                a_dtype: DType::F16,
                b_dtype: DType::F16,
                c_dtype: DType::F16,
                b_is_weight: true,
                weight_name: None,
            }),
            inputs: vec![TensorId(input)],
            outputs: vec![TensorId(output)],
        }
    }

    fn softmax_node(id: u32, input: u32, output: u32) -> Node {
        Node {
            id: NodeId(id),
            op: Op::Softmax(Softmax { dim: 1 }),
            inputs: vec![TensorId(input)],
            outputs: vec![TensorId(output)],
        }
    }

    #[test]
    fn valid_ssa() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2)],
            nodes: vec![matmul_node(0, 0, 1), softmax_node(1, 1, 2)],
        };
        assert!(module.validate_ssa().is_ok());
    }

    #[test]
    fn ssa_duplicate_input() {
        let module = IrModule {
            inputs: vec![TensorId(0), TensorId(0)],
            outputs: vec![],
            nodes: vec![],
        };
        assert_eq!(
            module.validate_ssa(),
            Err(SsaError::DuplicateInput(TensorId(0)))
        );
    }

    #[test]
    fn ssa_undefined_tensor() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::Softmax(Softmax { dim: 1 }),
                inputs: vec![TensorId(99)],
                outputs: vec![TensorId(1)],
            }],
        };
        assert_eq!(
            module.validate_ssa(),
            Err(SsaError::UndefinedTensor {
                tensor: TensorId(99),
                node: NodeId(0),
            })
        );
    }

    #[test]
    fn ssa_duplicate_output() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![],
            nodes: vec![matmul_node(0, 0, 1), softmax_node(1, 0, 1)],
        };
        assert_eq!(
            module.validate_ssa(),
            Err(SsaError::DuplicateOutput(TensorId(1)))
        );
    }

    #[test]
    fn ssa_undefined_output() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(99)],
            nodes: vec![],
        };
        assert_eq!(
            module.validate_ssa(),
            Err(SsaError::UndefinedOutput(TensorId(99)))
        );
    }
}
