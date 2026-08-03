//! Quality fingerprint embedded in every `.smid` binary.
//!
//! The fingerprint captures the expected behavior of the model on the
//! calibration set at compile time. At runtime, the quality regression
//! detector re-runs the calibration set and compares outputs against
//! the fingerprint. Divergence above the threshold raises an alert.

use std::collections::BTreeMap;

use anyhow::Result;
use half::f16;
use serde::{Deserialize, Serialize};

/// Current on-disk format for per-node module fingerprints.
///
/// Version 2 hashes outputs after IEEE binary16 canonicalization. Version 1
/// hashed raw binary32 bytes and is intentionally not comparable: mixing the
/// two would report every non-exactly-representable output as a regression.
pub const MODULE_FINGERPRINT_VERSION: u32 = 2;

/// Embedded calibration set + expected outputs.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct QualityFingerprint {
    /// blake3 hash of the calibration set JSON.
    pub calibration_set_hash: String,
    /// Per-sample expected output hashes.
    /// Key: sample_id, Value: blake3 hex hash of the output text.
    pub expected_output_hashes: BTreeMap<String, String>,
    /// Maximum allowed divergence (0.0 = exact match, 1.0 = any).
    /// Divergence is computed as 1.0 - token overlap ratio.
    pub divergence_threshold: f64,
    /// Version of the fingerprint format.
    pub version: u32,
}

impl QualityFingerprint {
    /// Create a new fingerprint from calibration results.
    pub fn new(calibration_set_hash: impl Into<String>, divergence_threshold: f64) -> Self {
        Self {
            calibration_set_hash: calibration_set_hash.into(),
            expected_output_hashes: BTreeMap::new(),
            divergence_threshold,
            version: 1,
        }
    }

    /// Add an expected output hash for a sample.
    pub fn add_expected(&mut self, sample_id: impl Into<String>, output_text: &str) {
        let hash = blake3::hash(output_text.as_bytes()).to_hex().to_string();
        self.expected_output_hashes.insert(sample_id.into(), hash);
    }

    /// Validate runtime outputs against the fingerprint.
    ///
    /// Returns a `ValidationResult` with whether the divergence is within
    /// the threshold and the maximum divergence observed.
    pub fn validate(&self, outputs: &[(String, String)]) -> Result<ValidationResult> {
        let mut max_divergence = 0.0f64;
        let mut missing = 0usize;
        let mut mismatch = 0usize;

        for (sample_id, output_text) in outputs {
            let expected = match self.expected_output_hashes.get(sample_id) {
                Some(h) => h,
                None => {
                    missing += 1;
                    continue;
                }
            };

            let actual_hash = blake3::hash(output_text.as_bytes()).to_hex().to_string();
            if &actual_hash != expected {
                mismatch += 1;
            }

            // Divergence = 1.0 if hash mismatch, 0.0 if exact match.
            // Phase 2: could use token-level Jaccard for softer divergence.
            let divergence = if actual_hash == *expected { 0.0 } else { 1.0 };
            max_divergence = max_divergence.max(divergence);
        }

        let passed = max_divergence <= self.divergence_threshold && missing == 0 && mismatch == 0;

        Ok(ValidationResult {
            passed,
            max_divergence,
            missing_samples: missing,
            mismatched_samples: mismatch,
        })
    }

    /// Serialize to JSON bytes.
    pub fn to_json(&self) -> Result<Vec<u8>> {
        Ok(serde_json::to_vec_pretty(self)?)
    }

    /// Deserialize from JSON bytes.
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        Ok(serde_json::from_slice(bytes)?)
    }
}

/// Result of fingerprint validation.
#[derive(Debug, Clone, PartialEq)]
pub struct ValidationResult {
    /// Whether the validation passed (all outputs within threshold).
    pub passed: bool,
    /// Maximum divergence observed across all samples [0, 1].
    pub max_divergence: f64,
    /// Number of samples missing from the fingerprint.
    pub missing_samples: usize,
    /// Number of samples whose output diverged from expected.
    pub mismatched_samples: usize,
}

/// Per-node fingerprint captured at one layer boundary.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NodeFingerprint {
    /// IR node id (matches the engine's `NodeId.0`).
    pub node_id: u32,
    /// Op kind label.
    pub op_kind: String,
    /// Hex blake3 of the output tensor after canonical IEEE binary16
    /// conversion, serialized as little-endian `u16` words.
    ///
    /// L2 is an exact-FP16 boundary: differences invisible after FP16
    /// rounding are accepted, while any FP16-visible change diverges.
    pub output_hash: String,
    /// Length of the output vector.
    pub output_len: usize,
    /// First 8 elements of the output, for visual diagnosis.
    pub head: Vec<f32>,
}

impl NodeFingerprint {
    /// Build a fingerprint from one captured output vector.
    pub fn from_output(node_id: u32, op_kind: impl Into<String>, output: &[f32]) -> Self {
        let mut bytes = Vec::with_capacity(output.len() * 2);
        for v in output {
            bytes.extend_from_slice(&f16::from_f32(*v).to_bits().to_le_bytes());
        }
        let output_hash = blake3::hash(&bytes).to_hex().to_string();
        let head: Vec<f32> = output.iter().copied().take(8).collect();
        Self {
            node_id,
            op_kind: op_kind.into(),
            output_hash,
            output_len: output.len(),
            head,
        }
    }
}

/// Full L2 fingerprint: one entry per node, in topological order.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModuleFingerprint {
    /// Fingerprint serialization and output-canonicalization format.
    #[serde(default = "legacy_module_fingerprint_version")]
    pub version: u32,
    /// Hex blake3 of the IR module bytes — guards against fingerprints
    /// captured against different module shapes being compared.
    pub module_hash: String,
    /// Per-node fingerprints, in topological order.
    pub nodes: Vec<NodeFingerprint>,
}

impl ModuleFingerprint {
    /// Empty fingerprint for a given module-shape hash.
    pub fn new(module_hash: impl Into<String>) -> Self {
        Self {
            version: MODULE_FINGERPRINT_VERSION,
            module_hash: module_hash.into(),
            nodes: Vec::new(),
        }
    }

    /// Append a node fingerprint.
    pub fn push(&mut self, fp: NodeFingerprint) {
        self.nodes.push(fp);
    }

    /// Find the first node at which `self` and `other` diverge.
    /// Returns `None` when the fingerprints match (or have no overlap).
    pub fn first_divergence<'a>(
        &'a self,
        other: &'a ModuleFingerprint,
    ) -> Option<NodeDivergence<'a>> {
        if self.version != other.version {
            return Some(NodeDivergence {
                node_index: 0,
                self_fp: self.nodes.first(),
                other_fp: other.nodes.first(),
                reason: DivergenceReason::FingerprintFormatMismatch,
            });
        }
        if self.module_hash != other.module_hash {
            return Some(NodeDivergence {
                node_index: 0,
                self_fp: self.nodes.first(),
                other_fp: other.nodes.first(),
                reason: DivergenceReason::ModuleShapeMismatch,
            });
        }
        let common = self.nodes.len().min(other.nodes.len());
        for i in 0..common {
            if self.nodes[i].node_id != other.nodes[i].node_id
                || self.nodes[i].op_kind != other.nodes[i].op_kind
            {
                return Some(NodeDivergence {
                    node_index: i,
                    self_fp: Some(&self.nodes[i]),
                    other_fp: Some(&other.nodes[i]),
                    reason: DivergenceReason::NodeIdentityMismatch,
                });
            }
            if self.nodes[i].output_hash != other.nodes[i].output_hash {
                return Some(NodeDivergence {
                    node_index: i,
                    self_fp: Some(&self.nodes[i]),
                    other_fp: Some(&other.nodes[i]),
                    reason: DivergenceReason::OutputHashMismatch,
                });
            }
        }
        if self.nodes.len() != other.nodes.len() {
            return Some(NodeDivergence {
                node_index: common,
                self_fp: self.nodes.get(common),
                other_fp: other.nodes.get(common),
                reason: DivergenceReason::NodeCountMismatch,
            });
        }
        None
    }

    /// JSON serialisation (pretty).
    pub fn to_json(&self) -> Result<Vec<u8>> {
        Ok(serde_json::to_vec_pretty(self)?)
    }

    /// JSON deserialisation.
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        Ok(serde_json::from_slice(bytes)?)
    }
}

/// Why two fingerprints diverged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DivergenceReason {
    /// Fingerprints use different output-canonicalization formats.
    FingerprintFormatMismatch,
    /// `module_hash` differs — the two fingerprints describe different
    /// modules, not comparable.
    ModuleShapeMismatch,
    /// One module has more nodes than the other.
    NodeCountMismatch,
    /// Nodes at the same topological position have different IDs or op kinds.
    NodeIdentityMismatch,
    /// Two fingerprints with matching module shape disagree on output.
    OutputHashMismatch,
}

const fn legacy_module_fingerprint_version() -> u32 {
    1
}

/// The first node at which two fingerprints diverge.
#[derive(Debug, Clone, PartialEq)]
pub struct NodeDivergence<'a> {
    /// Topological position of the diverging node.
    pub node_index: usize,
    /// The "self" fingerprint at that position.
    pub self_fp: Option<&'a NodeFingerprint>,
    /// The "other" fingerprint at that position.
    pub other_fp: Option<&'a NodeFingerprint>,
    /// Why they diverged.
    pub reason: DivergenceReason,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fingerprint_add_expected() {
        let mut fp = QualityFingerprint::new("abc123", 0.01);
        fp.add_expected("sample-1", "hello world");
        assert_eq!(fp.expected_output_hashes.len(), 1);
        assert!(fp.expected_output_hashes.contains_key("sample-1"));
    }

    #[test]
    fn validate_exact_match_passes() {
        let mut fp = QualityFingerprint::new("abc123", 0.01);
        fp.add_expected("sample-1", "hello world");

        let outputs = vec![("sample-1".into(), "hello world".into())];
        let result = fp.validate(&outputs).unwrap();
        assert!(result.passed);
        assert_eq!(result.max_divergence, 0.0);
        assert_eq!(result.mismatched_samples, 0);
    }

    #[test]
    fn validate_mismatch_fails() {
        let mut fp = QualityFingerprint::new("abc123", 0.01);
        fp.add_expected("sample-1", "hello world");

        let outputs = vec![("sample-1".into(), "goodbye world".into())];
        let result = fp.validate(&outputs).unwrap();
        assert!(!result.passed);
        assert_eq!(result.max_divergence, 1.0);
        assert_eq!(result.mismatched_samples, 1);
    }

    #[test]
    fn validate_missing_sample_fails() {
        let mut fp = QualityFingerprint::new("abc123", 0.01);
        fp.add_expected("sample-1", "hello world");

        let outputs = vec![("sample-2".into(), "hello world".into())];
        let result = fp.validate(&outputs).unwrap();
        assert!(!result.passed);
        assert_eq!(result.missing_samples, 1);
    }

    #[test]
    fn json_roundtrip() {
        let mut fp = QualityFingerprint::new("abc123", 0.05);
        fp.add_expected("s1", "output one");
        fp.add_expected("s2", "output two");

        let json = fp.to_json().unwrap();
        let fp2 = QualityFingerprint::from_json(&json).unwrap();
        assert_eq!(fp, fp2);
    }

    #[test]
    fn quality_fingerprint_json_is_independent_of_insertion_order() {
        let mut forward = QualityFingerprint::new("abc123", 0.05);
        forward.add_expected("a", "first");
        forward.add_expected("z", "last");

        let mut reverse = QualityFingerprint::new("abc123", 0.05);
        reverse.add_expected("z", "last");
        reverse.add_expected("a", "first");

        assert_eq!(forward.to_json().unwrap(), reverse.to_json().unwrap());
    }

    #[test]
    fn node_fingerprint_is_deterministic_per_output() {
        let a = NodeFingerprint::from_output(0, "MatMul", &[1.0, 2.0, 3.0]);
        let b = NodeFingerprint::from_output(0, "MatMul", &[1.0, 2.0, 3.0]);
        assert_eq!(a, b);
        assert_eq!(a.head, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn node_fingerprint_differs_on_output_change() {
        let a = NodeFingerprint::from_output(0, "MatMul", &[1.0, 2.0, 3.0]);
        let b = NodeFingerprint::from_output(0, "MatMul", &[1.0, 2.0, 4.0]);
        assert_ne!(a.output_hash, b.output_hash);
    }

    #[test]
    fn node_fingerprint_accepts_sub_fp16_noise_but_rejects_fp16_visible_change() {
        let baseline = NodeFingerprint::from_output(0, "RoPE", &[1.0]);
        let sub_fp16 = NodeFingerprint::from_output(0, "RoPE", &[1.0001]);
        let visible = NodeFingerprint::from_output(0, "RoPE", &[1.001]);

        assert_eq!(baseline.output_hash, sub_fp16.output_hash);
        assert_ne!(baseline.output_hash, visible.output_hash);
    }

    #[test]
    fn module_fingerprint_first_divergence_finds_index() {
        let mut self_ = ModuleFingerprint::new("M");
        self_.push(NodeFingerprint::from_output(0, "MatMul", &[1.0]));
        self_.push(NodeFingerprint::from_output(1, "Norm", &[2.0]));
        self_.push(NodeFingerprint::from_output(2, "Softmax", &[3.0]));

        let mut other = self_.clone();
        // Mutate node 1.
        other.nodes[1] = NodeFingerprint::from_output(1, "Norm", &[2.5]);

        let d = self_.first_divergence(&other).unwrap();
        assert_eq!(d.node_index, 1);
        assert_eq!(d.reason, DivergenceReason::OutputHashMismatch);
    }

    #[test]
    fn module_fingerprint_module_shape_mismatch() {
        let a = ModuleFingerprint::new("A");
        let b = ModuleFingerprint::new("B");
        let d = a.first_divergence(&b).unwrap();
        assert_eq!(d.reason, DivergenceReason::ModuleShapeMismatch);
    }

    #[test]
    fn module_fingerprint_format_mismatch_fails_closed() {
        let a = ModuleFingerprint::new("M");
        let mut b = a.clone();
        b.version = 1;
        let d = a.first_divergence(&b).unwrap();
        assert_eq!(d.reason, DivergenceReason::FingerprintFormatMismatch);
    }

    #[test]
    fn legacy_module_fingerprint_json_deserializes_as_version_one() {
        let json = br#"{"module_hash":"M","nodes":[]}"#;
        let fp = ModuleFingerprint::from_json(json).unwrap();
        assert_eq!(fp.version, 1);
        assert_eq!(
            fp.first_divergence(&ModuleFingerprint::new("M"))
                .unwrap()
                .reason,
            DivergenceReason::FingerprintFormatMismatch
        );
    }

    #[test]
    fn module_fingerprint_node_count_mismatch() {
        let mut a = ModuleFingerprint::new("M");
        a.push(NodeFingerprint::from_output(0, "MatMul", &[1.0]));
        let mut b = a.clone();
        b.push(NodeFingerprint::from_output(1, "Norm", &[2.0]));
        let d = a.first_divergence(&b).unwrap();
        assert_eq!(d.reason, DivergenceReason::NodeCountMismatch);
        assert_eq!(d.node_index, 1);
    }

    #[test]
    fn module_fingerprint_node_identity_mismatch_fails_even_when_output_matches() {
        let mut a = ModuleFingerprint::new("M");
        a.push(NodeFingerprint::from_output(0, "MatMul", &[1.0]));
        let mut b = ModuleFingerprint::new("M");
        b.push(NodeFingerprint::from_output(1, "Elementwise", &[1.0]));

        let d = a.first_divergence(&b).unwrap();
        assert_eq!(d.reason, DivergenceReason::NodeIdentityMismatch);
        assert_eq!(d.node_index, 0);
    }

    #[test]
    fn module_fingerprint_no_divergence() {
        let mut a = ModuleFingerprint::new("M");
        a.push(NodeFingerprint::from_output(0, "MatMul", &[1.0]));
        a.push(NodeFingerprint::from_output(1, "Softmax", &[0.5]));
        let b = a.clone();
        assert!(a.first_divergence(&b).is_none());
    }
}
