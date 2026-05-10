//! Analysis bundle format.

use anyhow::Result;

/// The output of the analysis stage.
pub struct AnalysisBundle {
    // TODO: weight_analyses, sensitivity_map, error_budgets.
}

impl AnalysisBundle {
    /// Serialize to bytes (rkyv).
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        todo!("rkyv serialization")
    }

    /// Deserialize from bytes.
    pub fn from_bytes(_bytes: &[u8]) -> Result<Self> {
        todo!("rkyv deserialization")
    }
}
