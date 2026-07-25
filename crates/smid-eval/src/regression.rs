//! Quality regression detector (runtime side of fingerprint validation).
//!
//! The detector re-runs the calibration set through the model and compares
//! outputs against the embedded fingerprint.  Divergence above the threshold
//! raises an alert.

use anyhow::Result;

use crate::fingerprint::QualityFingerprint;

/// Detects quality regression by comparing runtime outputs to a fingerprint.
#[derive(Debug, Clone)]
pub struct RegressionDetector {
    fingerprint: QualityFingerprint,
}

impl RegressionDetector {
    /// Create a detector from an embedded fingerprint.
    pub fn new(fingerprint: QualityFingerprint) -> Self {
        Self { fingerprint }
    }

    /// Run the detector against a set of runtime outputs.
    ///
    /// Returns a `RegressionReport` with detailed per-sample results.
    pub fn check(&self, outputs: &[(String, String)]) -> Result<RegressionReport> {
        let validation = self.fingerprint.validate(outputs)?;

        let mut per_sample = Vec::with_capacity(outputs.len());
        for (sample_id, output_text) in outputs {
            let expected = self.fingerprint.expected_output_hashes.get(sample_id);
            let actual_hash = blake3::hash(output_text.as_bytes()).to_hex().to_string();
            let diverged = expected.map(|h| h != &actual_hash).unwrap_or(true);
            per_sample.push(SampleResult {
                sample_id: sample_id.clone(),
                diverged,
                actual_hash,
                expected_hash: expected.cloned(),
            });
        }

        Ok(RegressionReport {
            passed: validation.passed,
            max_divergence: validation.max_divergence,
            missing_samples: validation.missing_samples,
            mismatched_samples: validation.mismatched_samples,
            per_sample,
        })
    }

    /// Convenience: run calibration through the model, then check.
    ///
    /// Phase 2: `run_calibration` is a scaffold.  In production this invokes
    /// the GPU runtime and collects real outputs.
    pub fn run_and_check(
        &self,
        calibration_outputs: &[(String, String)],
    ) -> Result<RegressionReport> {
        self.check(calibration_outputs)
    }
}

/// Result of a regression-detection run.
#[derive(Debug, Clone, PartialEq)]
pub struct RegressionReport {
    /// Whether the run passed (no divergence above threshold).
    pub passed: bool,
    /// Maximum divergence observed [0, 1].
    pub max_divergence: f64,
    /// Number of samples missing from the fingerprint.
    pub missing_samples: usize,
    /// Number of samples that diverged.
    pub mismatched_samples: usize,
    /// Per-sample details.
    pub per_sample: Vec<SampleResult>,
}

/// Result for a single sample.
#[derive(Debug, Clone, PartialEq)]
pub struct SampleResult {
    /// Stable calibration sample identifier.
    pub sample_id: String,
    /// Whether the output differs from the expected fingerprint.
    pub diverged: bool,
    /// BLAKE3 hash of the runtime output.
    pub actual_hash: String,
    /// Expected BLAKE3 hash, if the sample exists in the fingerprint.
    pub expected_hash: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detector_passes_on_exact_match() {
        let mut fp = QualityFingerprint::new("abc", 0.05);
        fp.add_expected("s1", "hello");

        let detector = RegressionDetector::new(fp);
        let report = detector.check(&[("s1".into(), "hello".into())]).unwrap();
        assert!(report.passed);
        assert!(!report.per_sample[0].diverged);
    }

    #[test]
    fn detector_fails_on_divergence() {
        let mut fp = QualityFingerprint::new("abc", 0.05);
        fp.add_expected("s1", "hello");

        let detector = RegressionDetector::new(fp);
        let report = detector.check(&[("s1".into(), "world".into())]).unwrap();
        assert!(!report.passed);
        assert!(report.per_sample[0].diverged);
    }

    #[test]
    fn detector_reports_missing_sample() {
        let mut fp = QualityFingerprint::new("abc", 0.05);
        fp.add_expected("s1", "hello");

        let detector = RegressionDetector::new(fp);
        let report = detector.check(&[("s2".into(), "hello".into())]).unwrap();
        assert!(!report.passed);
        assert_eq!(report.missing_samples, 1);
    }
}
