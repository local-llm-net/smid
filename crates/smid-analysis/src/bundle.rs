//! Analysis bundle format.
//!
//! A content-addressed archive containing weight-structure analyses
//! and (in Phase 2) sensitivity maps and error budgets.
//!
//! Uses rkyv for zero-copy deserialization: the bundle is mmap'd and
//! accessed directly without copying data into Rust structs.

use std::collections::HashMap;

use anyhow::Result;
use smid_ir::archive::{ArchiveError, HEADER_SIZE, MAGIC, RKYV_MAJOR};

use crate::sensitivity::SensitivityMap;
use crate::weight_structure::WeightAnalysis;

/// Analysis bundle schema version.
///
/// Bumps when the `AnalysisBundle` or `WeightAnalysis` rkyv layout changes.
/// Phase 1 starts at v1 (v0 was the pre-schema scaffold).
/// Phase 2 bumps to v2 (adds sensitivity map and error budgets).
pub const BUNDLE_SCHEMA_VERSION: u32 = 2;

/// The output of the analysis stage.
#[derive(Debug, Clone, rkyv::Archive, rkyv::Serialize)]
#[rkyv(derive(Debug))]
pub struct AnalysisBundle {
    /// Schema version of this bundle.
    pub schema_version: u32,
    /// Per-weight analyses, keyed by blake3 hash.
    pub weight_analyses: Vec<([u8; 32], WeightAnalysis)>,
    /// Number of operations in the IR this bundle corresponds to.
    pub op_count: u32,
    /// Phase 2: sensitivity map from calibration-driven analysis.
    /// Empty if Phase 1 bundle or sensitivity not yet run.
    pub sensitivity_map: Option<SensitivityMap>,
    /// Phase 2: per-tile error budgets derived from sensitivity.
    /// Empty vec if not yet computed.
    pub error_budgets: Vec<crate::error_budget::ErrorBudget>,
}

impl AnalysisBundle {
    /// Create a new empty bundle with the current schema version.
    pub fn new(op_count: u32) -> Self {
        Self {
            schema_version: BUNDLE_SCHEMA_VERSION,
            weight_analyses: Vec::new(),
            op_count,
            sensitivity_map: None,
            error_budgets: Vec::new(),
        }
    }

    /// Attach a sensitivity map (Phase 2).
    pub fn set_sensitivity_map(&mut self, map: SensitivityMap) {
        self.sensitivity_map = Some(map);
    }

    /// Attach per-tile error budgets (Phase 2).
    pub fn set_error_budgets(&mut self, budgets: Vec<crate::error_budget::ErrorBudget>) {
        self.error_budgets = budgets;
    }

    /// Insert a weight analysis keyed by its content hash.
    pub fn insert_weight(&mut self, hash: [u8; 32], analysis: WeightAnalysis) {
        self.weight_analyses.push((hash, analysis));
    }

    /// Serialize to bytes (rkyv + header).
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let payload = rkyv::to_bytes::<rkyv::rancor::Error>(self)
            .map_err(|e| ArchiveError::Serialize(format!("{e:?}")))?;
        let mut out = Vec::with_capacity(HEADER_SIZE + payload.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&RKYV_MAJOR.to_le_bytes());
        out.extend_from_slice(&self.schema_version.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes()); // reserved
        out.extend_from_slice(&[0u8; 11]); // padding to 32 bytes
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Build a HashMap view from the archived bundle for convenient lookup.
    pub fn to_hashmap(&self) -> HashMap<[u8; 32], &WeightAnalysis> {
        self.weight_analyses.iter().map(|(h, a)| (*h, a)).collect()
    }
}

/// An owned analysis bundle archive with guaranteed alignment for zero-copy access.
#[derive(Debug)]
pub struct AnalysisBundleArchive {
    data: rkyv::util::AlignedVec,
}

impl AnalysisBundleArchive {
    /// Parse raw archive bytes into an aligned, validated archive.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < HEADER_SIZE {
            anyhow::bail!("analysis bundle too short");
        }
        let magic = &bytes[0..5];
        if magic != MAGIC {
            anyhow::bail!("bad magic: expected SMID\\0, got {:?}", magic);
        }
        let rkyv_major = u32::from_le_bytes([bytes[5], bytes[6], bytes[7], bytes[8]]);
        if rkyv_major != RKYV_MAJOR {
            anyhow::bail!(
                "rkyv version mismatch: expected {}, found {}",
                RKYV_MAJOR,
                rkyv_major
            );
        }
        let schema_ver = u32::from_le_bytes([bytes[9], bytes[10], bytes[11], bytes[12]]);
        if schema_ver != BUNDLE_SCHEMA_VERSION {
            anyhow::bail!(
                "analysis bundle schema version mismatch: expected {}, found {}. \
                 Migration from older bundles is not yet implemented.",
                BUNDLE_SCHEMA_VERSION,
                schema_ver
            );
        }
        let payload = &bytes[HEADER_SIZE..];
        let mut data: rkyv::util::AlignedVec = rkyv::util::AlignedVec::with_capacity(payload.len());
        data.extend_from_slice(payload);
        // Validate.
        let _: &rkyv::Archived<AnalysisBundle> = rkyv::access::<_, rkyv::rancor::Error>(&data)
            .map_err(|e| anyhow::anyhow!("deserialization failed: {e:?}"))?;
        Ok(Self { data })
    }

    /// Zero-copy access to the archived bundle.
    pub fn bundle(&self) -> &rkyv::Archived<AnalysisBundle> {
        rkyv::access::<_, rkyv::rancor::Error>(&self.data).unwrap()
    }

    /// Convert back to flat bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER_SIZE + self.data.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&RKYV_MAJOR.to_le_bytes());
        out.extend_from_slice(&BUNDLE_SCHEMA_VERSION.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&[0u8; 11]);
        out.extend_from_slice(&self.data);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weight_structure::{OutlierInfo, TensorStats};

    #[test]
    fn roundtrip() {
        let mut bundle = AnalysisBundle::new(10);
        bundle.insert_weight(
            [0u8; 32],
            WeightAnalysis {
                shape: vec![32, 64],
                stats: TensorStats {
                    mean: 0.0,
                    variance: 1.0,
                    min: -3.0,
                    max: 3.0,
                },
                sparsity_ratio: 0.1,
                sparsity_threshold: 0.01,
                low_rank: None,
                block_sparsity: None,
                sparse_mask: vec![false; 32 * 64],
                outliers: OutlierInfo {
                    count: 5,
                    threshold: 3.0,
                    max_abs: 3.0,
                },
            },
        );
        let bytes = bundle.to_bytes().unwrap();
        let archive = AnalysisBundleArchive::parse(&bytes).unwrap();
        let archived = archive.bundle();
        assert_eq!(archived.op_count, 10);
        assert_eq!(archived.weight_analyses.len(), 1);
        let entry = &archived.weight_analyses[0];
        assert_eq!(entry.0.as_slice(), &[0u8; 32]);
        assert_eq!(entry.1.shape.as_slice(), &[32, 64]);
    }

    #[test]
    fn schema_version_mismatch_fails() {
        let mut bundle = AnalysisBundle::new(10);
        bundle.schema_version = 99; // wrong version
        let bytes = bundle.to_bytes().unwrap();
        let result = AnalysisBundleArchive::parse(&bytes);
        assert!(
            result.is_err(),
            "parsing bundle with wrong schema version should fail"
        );
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("schema version mismatch"),
            "error should mention schema version: {}",
            err
        );
    }

    #[test]
    fn bundle_schema_version_is_current() {
        let bundle = AnalysisBundle::new(5);
        assert_eq!(bundle.schema_version, BUNDLE_SCHEMA_VERSION);
        assert_eq!(BUNDLE_SCHEMA_VERSION, 2);
    }

    #[test]
    fn bundle_with_sensitivity_roundtrip() {
        use crate::sensitivity::TileSensitivity;

        let mut bundle = AnalysisBundle::new(2);
        let mut map = crate::sensitivity::SensitivityMap::new(
            crate::sensitivity::SensitivityMethod::Gradient,
        );
        map.add_op(
            0,
            "MatMul",
            vec![
                TileSensitivity {
                    tile_index: 0,
                    score: 0.9,
                    raw_gradient: 0.9,
                },
                TileSensitivity {
                    tile_index: 1,
                    score: 0.3,
                    raw_gradient: 0.3,
                },
            ],
        );
        map.normalize();
        bundle.set_sensitivity_map(map);
        bundle.set_error_budgets(vec![crate::error_budget::ErrorBudget {
            node_id: 0,
            tile_index: 0,
            max_relative_error: 0.001,
            max_absolute_error: 0.002,
        }]);

        let bytes = bundle.to_bytes().unwrap();
        let archive = AnalysisBundleArchive::parse(&bytes).unwrap();
        let archived = archive.bundle();
        assert_eq!(archived.schema_version.to_native(), 2);
        assert!(archived.sensitivity_map.is_some());
        assert_eq!(archived.error_budgets.len(), 1);
    }
}
