//! Weight-structure analysis: low-rank, sparse, codebook, outlier detection.

use anyhow::Result;
use smid_ir::weights::WeightRef;

/// Analyze a single weight tensor.
pub fn analyze_tensor(_weight: &WeightRef) -> Result<WeightAnalysis> {
    // TODO: Phase 1 — SVD, k-means, sparse decomposition.
    todo!("weight-structure analysis")
}

/// Per-tensor analysis result.
pub struct WeightAnalysis {
    // TODO: singular values, codebook candidates, sparse masks, outliers.
}
