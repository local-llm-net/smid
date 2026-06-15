//! `.smid` binary format: deployable inference artifact.
//!
//! Layout:
//! ```text
//!  0..32    HEADER     [u8; 32]  magic + version + archive kind
//!  32..N    METADATA   rkyv      SmidBinary struct (kernel table, weight table, ir offsets)
//!  N..M     RAW DATA   [u8]      cubin blobs, serialized IR, packed weights
//! ```
//!
//! Offsets in the metadata are absolute (from the start of the file).

use std::collections::HashMap;

use crate::archive::{ArchiveError, HEADER_SIZE, MAGIC, RKYV_MAJOR, SCHEMA_VERSION};
use crate::ir::IrModule;
use crate::ops::DType;

/// Archive kind for `.smid` binaries.
pub const ARCHIVE_KIND_BINARY: u32 = 2;

/// A compiled `.smid` binary metadata.
#[derive(Debug, Clone, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[rkyv(derive(Debug))]
pub struct SmidBinary {
    /// Schema version.
    pub schema_version: u32,
    /// Model name / identifier.
    pub model_name: String,
    /// Compiled kernel entries.
    pub kernel_entries: Vec<KernelEntry>,
    /// Packed weight entries.
    pub weight_entries: Vec<WeightEntry>,
    /// Quality fingerprint (calibration output hashes).
    pub fingerprint: Vec<u8>,
    /// Serialized IR module (rkyv bytes, stored in raw data section).
    pub ir_offset: u64,
    /// Byte length of the serialized IR module.
    pub ir_size: u64,
    /// Offset of the packed weight data blob in raw data.
    pub weight_data_offset: u64,
    /// Byte length of the packed weight data blob.
    pub weight_data_size: u64,
    /// Embedded `tokenizer.json` bytes (HuggingFace `tokenizers` crate
    /// format). Empty when no tokenizer was bundled at compile time —
    /// in that case the server uses raw token-id stringification, which
    /// is fine for L2/L3 plumbing tests but useless for real models.
    /// Loaded via `tokenizers::Tokenizer::from_bytes(...)`.
    #[rkyv()]
    pub tokenizer: Vec<u8>,
    /// Embedded `tokenizer_config.json` bytes. Contains the Jinja2
    /// `chat_template`, `bos_token`, `eos_token`, and the special-token
    /// table. Without it, the server falls back to concatenating
    /// messages with newlines — fine for plumbing, but every real
    /// instruct model expects its template rendered (ChatML, Llama-3,
    /// Mistral, etc.).
    #[rkyv()]
    pub tokenizer_config: Vec<u8>,
}

/// One compiled kernel in the binary.
#[derive(Debug, Clone, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[rkyv(derive(Debug))]
pub struct KernelEntry {
    /// Human-readable kernel name (e.g. "smid_kernel_0").
    pub name: String,
    /// Offset in bytes from the start of the file.
    pub offset: u64,
    /// Size in bytes.
    pub size: u64,
    /// Target architecture (e.g. "sm_90").
    pub arch: String,
}

/// One packed weight tensor in the binary.
#[derive(Debug, Clone, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[rkyv(derive(Debug))]
pub struct WeightEntry {
    /// Tensor name.
    pub name: String,
    /// Content hash (blake3).
    pub hash: [u8; 32],
    /// Shape.
    pub shape: Vec<u32>,
    /// Data type.
    pub dtype: DType,
    /// Offset in bytes from the start of the file.
    pub offset: u64,
    /// Size in bytes.
    pub size: u64,
}

impl SmidBinary {
    /// Create a new empty binary.
    pub fn new(model_name: impl Into<String>) -> Self {
        Self {
            schema_version: 0,
            model_name: model_name.into(),
            kernel_entries: Vec::new(),
            weight_entries: Vec::new(),
            fingerprint: Vec::new(),
            ir_offset: 0,
            ir_size: 0,
            weight_data_offset: 0,
            weight_data_size: 0,
            tokenizer: Vec::new(),
            tokenizer_config: Vec::new(),
        }
    }

    /// Serialize metadata + raw data into a single `.smid` byte vector.
    pub fn to_bytes(&self, raw_data: &[u8]) -> Result<Vec<u8>, ArchiveError> {
        let payload = rkyv::to_bytes::<rkyv::rancor::Error>(self)
            .map_err(|e| ArchiveError::Serialize(format!("{e:?}")))?;
        let payload_len = payload.len() as u64;
        let mut out = Vec::with_capacity(HEADER_SIZE + payload.len() + raw_data.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&RKYV_MAJOR.to_le_bytes());
        out.extend_from_slice(&SCHEMA_VERSION.to_le_bytes());
        out.extend_from_slice(&ARCHIVE_KIND_BINARY.to_le_bytes());
        out.extend_from_slice(&payload_len.to_le_bytes()); // bytes 17-24
        out.extend_from_slice(&[0u8; 7]); // padding to 32 bytes
        out.extend_from_slice(&payload);
        out.extend_from_slice(raw_data);
        Ok(out)
    }

    /// Rkyv-encode this metadata struct as a `Vec<u8>` payload. The
    /// caller writes it into the `.smid` file right after the
    /// 32-byte header. Exposed so the compile path can pre-compute
    /// payload size in a no-I/O first pass.
    pub fn to_payload_bytes(&self) -> Result<Vec<u8>, ArchiveError> {
        let payload = rkyv::to_bytes::<rkyv::rancor::Error>(self)
            .map_err(|e| ArchiveError::Serialize(format!("{e:?}")))?;
        Ok(payload.to_vec())
    }

    /// Stream the `.smid` binary directly into a writer. The metadata
    /// header + rkyv payload land first, then `raw_data_reader` is
    /// `std::io::copy`'d into the output — so a 29 GB weight blob is
    /// streamed in 8 KiB chunks instead of materialised as a single
    /// `Vec<u8>`. This is what `cmd_compile` calls on multi-GB models
    /// where `to_bytes` would OOM-kill the process on a 16 GB Mac
    /// before the file ever reaches disk.
    pub fn write_to<W: std::io::Write, R: std::io::Read>(
        &self,
        mut writer: W,
        mut raw_data_reader: R,
    ) -> Result<u64, ArchiveError> {
        let payload = rkyv::to_bytes::<rkyv::rancor::Error>(self)
            .map_err(|e| ArchiveError::Serialize(format!("{e:?}")))?;
        let payload_len = payload.len() as u64;
        writer
            .write_all(MAGIC)
            .map_err(|e| ArchiveError::Serialize(format!("write magic: {e}")))?;
        writer
            .write_all(&RKYV_MAJOR.to_le_bytes())
            .map_err(|e| ArchiveError::Serialize(format!("write rkyv major: {e}")))?;
        writer
            .write_all(&SCHEMA_VERSION.to_le_bytes())
            .map_err(|e| ArchiveError::Serialize(format!("write schema: {e}")))?;
        writer
            .write_all(&ARCHIVE_KIND_BINARY.to_le_bytes())
            .map_err(|e| ArchiveError::Serialize(format!("write kind: {e}")))?;
        writer
            .write_all(&payload_len.to_le_bytes())
            .map_err(|e| ArchiveError::Serialize(format!("write payload_len: {e}")))?;
        writer
            .write_all(&[0u8; 7])
            .map_err(|e| ArchiveError::Serialize(format!("write padding: {e}")))?;
        writer
            .write_all(&payload)
            .map_err(|e| ArchiveError::Serialize(format!("write payload: {e}")))?;
        let copied = std::io::copy(&mut raw_data_reader, &mut writer)
            .map_err(|e| ArchiveError::Serialize(format!("copy raw_data: {e}")))?;
        Ok(HEADER_SIZE as u64 + payload_len + copied)
    }

    /// Compute absolute offsets for new entries appended after the metadata.
    pub fn compute_offsets(&self, metadata_len: usize) -> u64 {
        (HEADER_SIZE + metadata_len) as u64
    }
}

/// Parsed `.smid` binary with zero-copy metadata access plus raw data.
#[derive(Debug)]
pub struct SmidBinaryArchive {
    data: rkyv::util::AlignedVec,
    raw_data: Vec<u8>,
}

impl SmidBinaryArchive {
    /// Create an empty archive for stub mode.
    pub fn empty() -> Self {
        let empty = SmidBinary::new("smid-stub");
        let payload = rkyv::to_bytes::<rkyv::rancor::Error>(&empty)
            .map_err(|e| ArchiveError::Serialize(format!("{e:?}")))
            .unwrap();
        let mut data = rkyv::util::AlignedVec::with_capacity(payload.len());
        data.extend_from_slice(&payload);
        Self {
            data,
            raw_data: Vec::new(),
        }
    }

    /// Parse a `.smid` binary from bytes. Returns the archive (owning both metadata and raw data).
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
        let archive_kind = u32::from_le_bytes([bytes[13], bytes[14], bytes[15], bytes[16]]);
        if archive_kind != ARCHIVE_KIND_BINARY {
            return Err(ArchiveError::Deserialize(format!(
                "expected binary archive kind {}, got {}",
                ARCHIVE_KIND_BINARY, archive_kind
            )));
        }
        let payload_len = u64::from_le_bytes([
            bytes[17], bytes[18], bytes[19], bytes[20],
            bytes[21], bytes[22], bytes[23], bytes[24],
        ]) as usize;
        let payload = &bytes[HEADER_SIZE..HEADER_SIZE + payload_len];
        let raw_data = bytes[HEADER_SIZE + payload_len..].to_vec();
        let mut data: rkyv::util::AlignedVec = rkyv::util::AlignedVec::with_capacity(payload.len());
        data.extend_from_slice(payload);
        let _: &rkyv::Archived<SmidBinary> =
            rkyv::access::<_, rkyv::rancor::Error>(&data)
                .map_err(|e| ArchiveError::Deserialize(format!("{e:?}")))?;
        Ok(Self { data, raw_data })
    }

    /// Zero-copy access to the binary metadata.
    pub fn metadata(&self) -> &rkyv::Archived<SmidBinary> {
        rkyv::access::<_, rkyv::rancor::Error>(&self.data).unwrap()
    }

    /// Extract the IR module from the embedded serialized data.
    pub fn ir_module(&self) -> Result<IrModule, ArchiveError> {
        let meta = self.metadata();
        let ir_start = meta.ir_offset.to_native() as usize;
        let ir_len = meta.ir_size.to_native() as usize;
        if ir_len == 0 {
            return Err(ArchiveError::Deserialize(
                "no IR module embedded in binary".into(),
            ));
        }
        if ir_start + ir_len > self.raw_data.len() {
            return Err(ArchiveError::Deserialize(format!(
                "IR data out of bounds: offset={ir_start} size={ir_len} raw_data_len={}",
                self.raw_data.len()
            )));
        }
        let ir_bytes = &self.raw_data[ir_start..ir_start + ir_len];
        // Re-parse through the standard IrArchive path.
        let archive = crate::archive::IrArchive::parse(ir_bytes)?;
        // Deserialize archived IR to owned module.
        rkyv::deserialize::<IrModule, rkyv::rancor::Error>(archive.module())
            .map_err(|e| ArchiveError::Deserialize(format!("ir deserialization failed: {e:?}")))
    }

    /// Extract weight data as a map from name to raw bytes.
    pub fn weight_map(&self) -> Result<HashMap<String, Vec<u8>>, ArchiveError> {
        let meta = self.metadata();
        let _data_start = meta.weight_data_offset.to_native() as usize;
        let mut map = HashMap::new();
        for entry in meta.weight_entries.iter() {
            let name = entry.name.to_string();
            let off = entry.offset.to_native() as usize;
            let size = entry.size.to_native() as usize;
            if off + size <= self.raw_data.len() {
                map.insert(name, self.raw_data[off..off + size].to_vec());
            }
        }
        Ok(map)
    }

    /// Like `weight_map`, but also returns each tensor's stored dtype
    /// so the engine knows whether to read f32 or unpack bf16 bytes.
    /// The engine eventually expands everything to f32 in its host
    /// `weights` map; this method just hands back the raw bytes plus
    /// the dtype tag the compile path wrote alongside them.
    pub fn weight_map_with_dtype(
        &self,
    ) -> Result<HashMap<String, (crate::ops::DType, Vec<u8>)>, ArchiveError> {
        let meta = self.metadata();
        let mut map = HashMap::new();
        for entry in meta.weight_entries.iter() {
            let name = entry.name.to_string();
            let off = entry.offset.to_native() as usize;
            let size = entry.size.to_native() as usize;
            let dtype: crate::ops::DType = rkyv::deserialize::<
                crate::ops::DType,
                rkyv::rancor::Error,
            >(&entry.dtype)
            .map_err(|e| ArchiveError::Deserialize(format!("{e:?}")))?;
            if off + size <= self.raw_data.len() {
                map.insert(name, (dtype, self.raw_data[off..off + size].to_vec()));
            }
        }
        Ok(map)
    }

    /// Access the raw data section.
    pub fn raw_data(&self) -> &[u8] {
        &self.raw_data
    }
}

/// Serialize a `.smid` binary with embedded payload length.
pub fn serialize_binary(binary: &SmidBinary, raw_data: &[u8]) -> Result<Vec<u8>, ArchiveError> {
    binary.to_bytes(raw_data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let mut binary = SmidBinary::new("llama-3-8b");
        binary.kernel_entries.push(KernelEntry {
            name: "smid_kernel_0".into(),
            offset: 100,
            size: 4096,
            arch: "sm_90".into(),
        });
        binary.weight_entries.push(WeightEntry {
            name: "embed_tokens.weight".into(),
            hash: [0u8; 32],
            shape: vec![32000, 4096],
            dtype: DType::F16,
            offset: 100 + 4096,
            size: 32000 * 4096 * 2,
        });

        let raw = vec![0xDEu8, 0xAD, 0xBE, 0xEF];
        let bytes = serialize_binary(&binary, &raw).unwrap();

        let archive = SmidBinaryArchive::parse(&bytes).unwrap();
        let meta = archive.metadata();
        assert_eq!(meta.model_name.as_str(), "llama-3-8b");
        assert_eq!(meta.kernel_entries.len(), 1);
        assert_eq!(meta.kernel_entries[0].name.as_str(), "smid_kernel_0");
        assert_eq!(meta.weight_entries.len(), 1);
        assert_eq!(archive.raw_data(), &[0xDE, 0xAD, 0xBE, 0xEF]);
    }
}
