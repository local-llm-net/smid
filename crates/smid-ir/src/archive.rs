//! IR archive format: magic header + rkyv payload.
//!
//! Layout:
//! ```text
//!  0..5   MAGIC   [u8; 5]   b"SMID\\0"
//!  5..9   RKYV_MAJOR u32    rkyv crate major version
//!  9..13  SCHEMA_VER u32    IR schema version
//!  13..21 RESERVED   u64     Future feature flags
//!  21..32 PADDING    [u8; 11] Alignment padding
//!  32..   PAYLOAD    [u8]    rkyv serialized IrModule
//! ```

use crate::IrModule;

/// Archive magic bytes.
pub const MAGIC: &[u8] = b"SMID\0";

/// Current rkyv major version stored in header.
pub const RKYV_MAJOR: u32 = 0;

/// Current IR schema version. Bumps so far:
///
/// - v2: `Op::Norm.gamma_name` (RMSNorm per-feature gamma).
/// - v3: `Op::Attention` (replaces the per-layer attention triple
///   with a single op that owns the per-request KV cache).
/// - v4: `Attention.window_size` for architecture-correct local attention.
/// - v5: `Op::BiasAdd` for learned linear biases used by Qwen-family models.
/// - v6: `Op::LastDimSlice` for Phi-3 fused checkpoint projections.
/// - v7: normalization offsets and attention/logit scaling metadata.
/// - v8: `RotaryPositionEmbedding.scaling` for Phi-3 LongRoPE.
/// - v9: Llama 3.1/3.3 piecewise wavelength scaling.
/// - v10: uniform linear RoPE scaling for Gemma 3 and compatible families.
///
/// Old `.smid` binaries below the current version won't parse;
/// recompile from the checkpoint.
pub const SCHEMA_VERSION: u32 = 10;

/// Size of the fixed header in bytes.
/// Padded to 32 so the rkyv payload starts at a 32-byte aligned boundary.
pub const HEADER_SIZE: usize = 32;

/// Serialize an `IrModule` into the archive format.
///
/// Returns a `Vec<u8>` containing the full archive.
pub fn serialize(module: &IrModule) -> Result<Vec<u8>, ArchiveError> {
    let payload = rkyv::to_bytes::<rkyv::rancor::Error>(module)
        .map_err(|e| ArchiveError::Serialize(format!("{e:?}")))?;
    let mut out = Vec::with_capacity(HEADER_SIZE + payload.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&RKYV_MAJOR.to_le_bytes());
    out.extend_from_slice(&SCHEMA_VERSION.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes()); // reserved
    out.extend_from_slice(&[0u8; 11]); // padding to 32 bytes
    out.extend_from_slice(&payload);
    Ok(out)
}

/// An owned IR archive with guaranteed alignment for zero-copy access.
#[derive(Debug)]
pub struct IrArchive {
    data: rkyv::util::AlignedVec,
}

impl IrArchive {
    /// Parse raw archive bytes into an aligned, validated archive.
    pub fn parse(bytes: &[u8]) -> Result<Self, ArchiveError> {
        if bytes.len() < HEADER_SIZE {
            return Err(ArchiveError::TooShort);
        }
        let magic = &bytes[0..5];
        if magic != MAGIC {
            return Err(ArchiveError::BadMagic(magic.to_vec()));
        }
        let rkyv_major = u32::from_le_bytes([bytes[5], bytes[6], bytes[7], bytes[8]]);
        if rkyv_major != RKYV_MAJOR {
            return Err(ArchiveError::RkyvVersionMismatch {
                expected: RKYV_MAJOR,
                found: rkyv_major,
            });
        }
        let schema_ver = u32::from_le_bytes([bytes[9], bytes[10], bytes[11], bytes[12]]);
        if schema_ver != SCHEMA_VERSION {
            return Err(ArchiveError::SchemaVersionMismatch {
                expected: SCHEMA_VERSION,
                found: schema_ver,
            });
        }
        let payload = &bytes[HEADER_SIZE..];
        let mut data: rkyv::util::AlignedVec = rkyv::util::AlignedVec::with_capacity(payload.len());
        data.extend_from_slice(payload);
        // Validate that the payload is a valid archived module.
        let _: &rkyv::Archived<IrModule> =
            rkyv::access::<rkyv::Archived<IrModule>, rkyv::rancor::Error>(&data)
                .map_err(|e| ArchiveError::Deserialize(format!("{e:?}")))?;
        Ok(Self { data })
    }

    /// Zero-copy access to the archived IR module.
    pub fn module(&self) -> &rkyv::Archived<IrModule> {
        // Safe: we validated this in `parse` and the buffer is immutable.
        rkyv::access::<rkyv::Archived<IrModule>, rkyv::rancor::Error>(&self.data).unwrap()
    }

    /// Convert the archive back into a flat `Vec<u8>` for storage.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER_SIZE + self.data.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&RKYV_MAJOR.to_le_bytes());
        out.extend_from_slice(&SCHEMA_VERSION.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&[0u8; 11]);
        out.extend_from_slice(&self.data);
        out
    }
}

/// Errors that can occur during archive (de)serialization.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ArchiveError {
    /// The input ends before the fixed-size archive header.
    #[error("archive too short")]
    TooShort,
    /// The archive does not start with [`MAGIC`].
    #[error("bad magic: expected SMID\\0, got {0:?}")]
    BadMagic(Vec<u8>),
    /// The archive was serialized by an incompatible rkyv major version.
    #[error("rkyv version mismatch: expected {expected}, found {found}")]
    RkyvVersionMismatch {
        /// The rkyv major version supported by this reader.
        expected: u32,
        /// The rkyv major version recorded in the archive.
        found: u32,
    },
    /// The archive uses an incompatible Smid IR schema.
    #[error("schema version mismatch: expected {expected}, found {found}")]
    SchemaVersionMismatch {
        /// The Smid IR schema version supported by this reader.
        expected: u32,
        /// The Smid IR schema version recorded in the archive.
        found: u32,
    },
    /// rkyv failed while serializing the in-memory module.
    #[error("serialization failed: {0}")]
    Serialize(String),
    /// Validation or deserialization of the archived module failed.
    #[error("deserialization failed: {0}")]
    Deserialize(String),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::*;
    use crate::types::TensorType;
    use crate::weights::WeightRef;
    use crate::{Node, NodeId, TensorId};

    fn make_test_module() -> IrModule {
        IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(2)],
            nodes: vec![
                Node {
                    id: NodeId(0),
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
                    inputs: vec![TensorId(0)],
                    outputs: vec![TensorId(1)],
                },
                Node {
                    id: NodeId(1),
                    op: Op::Softmax(Softmax { dim: 1 }),
                    inputs: vec![TensorId(1)],
                    outputs: vec![TensorId(2)],
                },
            ],
        }
    }

    #[test]
    fn roundtrip() {
        let module = make_test_module();
        module.validate_ssa().unwrap();
        let bytes = serialize(&module).unwrap();
        assert_eq!(&bytes[0..5], MAGIC);
        assert_eq!(
            u32::from_le_bytes([bytes[5], bytes[6], bytes[7], bytes[8]]),
            RKYV_MAJOR
        );
        assert_eq!(
            u32::from_le_bytes([bytes[9], bytes[10], bytes[11], bytes[12]]),
            SCHEMA_VERSION
        );
        assert_eq!(&bytes[13..21], &[0u8; 8]); // reserved
        assert_eq!(&bytes[21..32], &[0u8; 11]); // padding
        let archive = IrArchive::parse(&bytes).unwrap();
        let archived = archive.module();
        assert_eq!(archived.inputs.len(), 1);
        assert_eq!(archived.outputs.len(), 1);
        assert_eq!(archived.nodes.len(), 2);
    }

    #[test]
    fn bad_magic() {
        let mut bytes = vec![0u8; HEADER_SIZE + 10];
        bytes[0..5].copy_from_slice(b"BAD\0\0");
        let result = IrArchive::parse(&bytes);
        assert!(result.is_err());
        assert_eq!(
            result.unwrap_err(),
            ArchiveError::BadMagic(vec![b'B', b'A', b'D', 0, 0])
        );
    }

    #[test]
    fn too_short() {
        let result = IrArchive::parse(b"SMID");
        assert!(result.is_err());
        assert_eq!(result.unwrap_err(), ArchiveError::TooShort);
    }

    #[test]
    fn rkyv_version_mismatch() {
        let mut bytes = vec![0u8; HEADER_SIZE + 10];
        bytes[0..5].copy_from_slice(MAGIC);
        bytes[5..9].copy_from_slice(&1u32.to_le_bytes());
        let result = IrArchive::parse(&bytes);
        assert!(result.is_err());
        assert_eq!(
            result.unwrap_err(),
            ArchiveError::RkyvVersionMismatch {
                expected: RKYV_MAJOR,
                found: 1,
            }
        );
    }

    #[test]
    fn schema_version_mismatch() {
        let mut bytes = vec![0u8; HEADER_SIZE + 10];
        bytes[0..5].copy_from_slice(MAGIC);
        // Use a sentinel that's guaranteed not to match whatever
        // `SCHEMA_VERSION` is — bumping the const breaks this test
        // otherwise (saw that on the v1 → v2 bump for Op::Norm.gamma_name).
        let other = SCHEMA_VERSION.wrapping_add(99);
        bytes[9..13].copy_from_slice(&other.to_le_bytes());
        let result = IrArchive::parse(&bytes);
        assert!(result.is_err());
        assert_eq!(
            result.unwrap_err(),
            ArchiveError::SchemaVersionMismatch {
                expected: SCHEMA_VERSION,
                found: other,
            }
        );
    }

    #[test]
    fn archive_to_bytes_roundtrip() {
        let module = make_test_module();
        let bytes = serialize(&module).unwrap();
        let archive = IrArchive::parse(&bytes).unwrap();
        let rebuilt = archive.to_bytes();
        let archive2 = IrArchive::parse(&rebuilt).unwrap();
        assert_eq!(archive2.module().inputs.len(), 1);
    }

    #[test]
    fn longrope_schema_roundtrip_preserves_factor_schedules() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::RotaryPositionEmbedding(RotaryPositionEmbedding {
                    num_heads: 1,
                    head_dim: 4,
                    rope_theta: 10_000.0,
                    max_position_embeddings: 16,
                    scaling: RopeScaling::LongRope(LongRopeScaling {
                        original_max_position_embeddings: 8,
                        short_factors: vec![1.0, 2.0],
                        long_factors: vec![4.0, 8.0],
                        attention_factor: 1.25,
                    }),
                }),
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
            }],
        };
        let bytes = serialize(&module).unwrap();
        let archive = IrArchive::parse(&bytes).unwrap();
        let decoded = rkyv::deserialize::<IrModule, rkyv::rancor::Error>(archive.module()).unwrap();
        let Op::RotaryPositionEmbedding(rope) = &decoded.nodes[0].op else {
            panic!("expected RoPE node");
        };
        let RopeScaling::LongRope(LongRopeScaling {
            original_max_position_embeddings,
            short_factors,
            long_factors,
            attention_factor,
        }) = &rope.scaling
        else {
            panic!("expected LongRoPE scaling");
        };
        assert_eq!(*original_max_position_embeddings, 8);
        assert_eq!(short_factors, &[1.0, 2.0]);
        assert_eq!(long_factors, &[4.0, 8.0]);
        assert_eq!(*attention_factor, 1.25);
    }

    #[test]
    fn llama3_rope_schema_roundtrip_preserves_piecewise_factors() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::RotaryPositionEmbedding(RotaryPositionEmbedding {
                    num_heads: 1,
                    head_dim: 4,
                    rope_theta: 500_000.0,
                    max_position_embeddings: 131_072,
                    scaling: RopeScaling::Llama3(Llama3RopeScaling {
                        factors: vec![1.0, 8.0],
                    }),
                }),
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
            }],
        };
        let bytes = serialize(&module).unwrap();
        let archive = IrArchive::parse(&bytes).unwrap();
        let decoded = rkyv::deserialize::<IrModule, rkyv::rancor::Error>(archive.module()).unwrap();
        let Op::RotaryPositionEmbedding(rope) = &decoded.nodes[0].op else {
            panic!("expected RoPE node");
        };
        let RopeScaling::Llama3(llama3) = &rope.scaling else {
            panic!("expected Llama3 RoPE scaling");
        };
        assert_eq!(llama3.factors, [1.0, 8.0]);
    }

    #[test]
    fn linear_rope_schema_roundtrip_preserves_factor() {
        let module = IrModule {
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(1)],
            nodes: vec![Node {
                id: NodeId(0),
                op: Op::RotaryPositionEmbedding(RotaryPositionEmbedding {
                    num_heads: 1,
                    head_dim: 4,
                    rope_theta: 1_000_000.0,
                    max_position_embeddings: 131_072,
                    scaling: RopeScaling::Linear(crate::ops::LinearRopeScaling { factor: 8.0 }),
                }),
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
            }],
        };
        let bytes = serialize(&module).unwrap();
        let archive = IrArchive::parse(&bytes).unwrap();
        let decoded = rkyv::deserialize::<IrModule, rkyv::rancor::Error>(archive.module()).unwrap();
        let Op::RotaryPositionEmbedding(rope) = &decoded.nodes[0].op else {
            panic!("expected RoPE node");
        };
        let RopeScaling::Linear(linear) = &rope.scaling else {
            panic!("expected linear RoPE scaling");
        };
        assert_eq!(linear.factor, 8.0);
    }

    #[test]
    fn weight_ref_roundtrip() {
        let w = WeightRef {
            hash: [0u8; 32],
            shape: vec![4096, 4096],
            dtype: DType::F16,
            on_disk: Some("/tmp/weight.safetensors".to_string()),
        };
        let payload = rkyv::to_bytes::<rkyv::rancor::Error>(&w).unwrap();
        let archived: &rkyv::Archived<WeightRef> =
            rkyv::access::<rkyv::Archived<WeightRef>, rkyv::rancor::Error>(&payload).unwrap();
        assert_eq!(archived.hash.as_slice(), &[0u8; 32]);
        assert_eq!(archived.shape.as_slice(), &[4096, 4096]);
    }

    #[test]
    fn tensor_type_size() {
        let t = TensorType {
            shape: vec![2, 4],
            dtype: DType::F16,
        };
        assert_eq!(t.num_elements(), 8);
        assert_eq!(t.size_bytes(), 16);
    }
}
