//! Tensor type system.

use crate::ops::DType;
use rkyv::{Archive, Deserialize, Serialize};

/// A concrete tensor shape and dtype.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct TensorType {
    /// Tensor dimensions in row-major logical order.
    pub shape: Vec<u32>,
    /// Scalar element type.
    pub dtype: DType,
}

impl TensorType {
    /// Total number of elements.
    pub fn num_elements(&self) -> u64 {
        self.shape.iter().map(|&d| d as u64).product()
    }

    /// Size in bytes (naive; does not account for packing).
    pub fn size_bytes(&self) -> u64 {
        let elem_size = match self.dtype {
            DType::F32 | DType::I32 => 4,
            DType::F16 | DType::Bf16 => 2,
            DType::F8e4m3 | DType::F8e5m2 | DType::I8 | DType::U8 => 1,
        };
        self.num_elements() * elem_size
    }
}
