//! Quality fingerprint embedded in every `.smid` binary.

use anyhow::Result;

/// Embedded calibration set + expected outputs.
pub struct QualityFingerprint {
    // TODO: calibration_set_hash, expected_output_hashes, threshold.
}

impl QualityFingerprint {
    /// Validate runtime outputs against the fingerprint.
    pub fn validate(&self, _outputs: &[Vec<u32>]) -> Result<ValidationResult> {
        todo!("fingerprint validation")
    }
}

/// Result of fingerprint validation.
pub struct ValidationResult {
    pub passed: bool,
    pub max_divergence: f64,
}
