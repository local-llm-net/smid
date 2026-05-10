//! Weight references in the IR.

use rkyv::{Archive, Deserialize, Serialize};

/// A reference to a weight tensor in the content-addressed store.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Archive, Serialize, Deserialize)]
#[rkyv(derive(Debug))]
pub struct WeightRef {
    /// blake3 hash of the tensor bytes.
    pub hash: [u8; 32],
    /// Shape of the tensor.
    pub shape: Vec<u32>,
    /// Data type.
    pub dtype: crate::ops::DType,
    /// Local path, if already materialized.
    pub on_disk: Option<String>,
}
