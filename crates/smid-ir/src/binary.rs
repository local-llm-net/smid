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

/// Current `.smid` metadata schema. v1 adds capability / target / selection /
/// runtime-policy sections required by the dual-adapter bundle contract.
pub const BINARY_SCHEMA_VERSION: u32 = 1;

/// Capability manifest schema identifier.
pub const CAPABILITIES_SCHEMA: &str = "smid.capabilities.v1";

/// Adapter id for the native OpenAI-compatible server.
pub const ADAPTER_NATIVE_OPENAI: &str = "native-openai";

/// Adapter id for the planned vLLM consumer of the same `.smid` bundle.
///
/// Declared here so capability checks and `smid adapter validate` share one
/// spelling. Bundles do not list this adapter until a real consumer exists.
pub const ADAPTER_VLLM: &str = "vllm";

/// Versioned adapter capability declaration embedded in every deployable
/// `.smid` (ADR 0014). Stored as JSON bytes in [`SmidBinary::capabilities_json`].
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CapabilityManifest {
    /// Serialization contract identifier.
    pub schema: String,
    /// Adapters that may consume this bundle.
    pub adapters: Vec<String>,
    /// Named features the adapters may rely on.
    pub features: Vec<String>,
}

impl CapabilityManifest {
    /// Manifest for a native-only exact deployment (vLLM adapter not yet shipped).
    pub fn native_exact() -> Self {
        Self {
            schema: CAPABILITIES_SCHEMA.into(),
            adapters: vec![ADAPTER_NATIVE_OPENAI.into()],
            features: vec![
                "exact-inference".into(),
                "tokenizer".into(),
                "chat-template".into(),
            ],
        }
    }

    /// Serialize to canonical JSON bytes.
    pub fn to_json_bytes(&self) -> Result<Vec<u8>, ArchiveError> {
        serde_json::to_vec(self).map_err(|e| ArchiveError::Serialize(format!("capabilities: {e}")))
    }

    /// Parse and validate a capability document.
    pub fn parse(bytes: &[u8]) -> Result<Self, ArchiveError> {
        if bytes.is_empty() {
            return Err(ArchiveError::Serialize(
                "capability manifest is empty".into(),
            ));
        }
        let manifest: Self = serde_json::from_slice(bytes).map_err(|e| {
            ArchiveError::Serialize(format!("capability manifest parse failed: {e}"))
        })?;
        if manifest.schema != CAPABILITIES_SCHEMA {
            return Err(ArchiveError::Serialize(format!(
                "unsupported capability schema '{}'; expected '{CAPABILITIES_SCHEMA}'",
                manifest.schema
            )));
        }
        if manifest.adapters.is_empty() {
            return Err(ArchiveError::Serialize(
                "capability manifest declares no adapters".into(),
            ));
        }
        Ok(manifest)
    }

    /// Fail closed unless `adapter` is listed.
    pub fn require_adapter(&self, adapter: &str) -> Result<(), ArchiveError> {
        if self.adapters.iter().any(|a| a == adapter) {
            Ok(())
        } else {
            Err(ArchiveError::Serialize(format!(
                "bundle does not declare adapter '{adapter}'; has {:?}",
                self.adapters
            )))
        }
    }
}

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
    /// Canonical compile target SKU (e.g. `l4-24gb`).
    pub target_sku: String,
    /// CUDA SM for [`Self::target_sku`].
    pub target_sm: u32,
    /// JSON summary of per-node algorithm selection (histogram + cost).
    #[rkyv()]
    pub selection_summary_json: Vec<u8>,
    /// Embedded `RuntimePolicy` JSON bytes, or empty when policy is external.
    #[rkyv()]
    pub runtime_policy_json: Vec<u8>,
    /// BLAKE3 of [`Self::runtime_policy_json`] when non-empty; otherwise zeros.
    pub runtime_policy_hash: [u8; 32],
    /// JSON [`CapabilityManifest`] bytes. Required for schema v1+.
    #[rkyv()]
    pub capabilities_json: Vec<u8>,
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

/// A zero-copy view of one packed weight tensor.
#[derive(Debug)]
pub struct BorrowedWeight<'a> {
    /// Tensor name.
    pub name: String,
    /// Stored element type.
    pub dtype: DType,
    /// Tensor bytes borrowed from the binary's raw-data section.
    pub bytes: &'a [u8],
}

impl SmidBinary {
    /// Create a new empty binary with the current schema and a native-exact
    /// capability manifest.
    pub fn new(model_name: impl Into<String>) -> Self {
        let capabilities_json = CapabilityManifest::native_exact()
            .to_json_bytes()
            .expect("native capability manifest serializes");
        Self {
            schema_version: BINARY_SCHEMA_VERSION,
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
            target_sku: String::new(),
            target_sm: 0,
            selection_summary_json: Vec::new(),
            runtime_policy_json: Vec::new(),
            runtime_policy_hash: [0u8; 32],
            capabilities_json,
        }
    }

    /// Validate schema v1+ adapter capability contract. Legacy schema 0
    /// archives are rejected — rebuild from the checkpoint.
    pub fn validate_capabilities(&self) -> Result<CapabilityManifest, ArchiveError> {
        if self.schema_version != BINARY_SCHEMA_VERSION {
            return Err(ArchiveError::Serialize(format!(
                "unsupported .smid binary schema {}; expected {BINARY_SCHEMA_VERSION} \
                 (rebuild the artifact)",
                self.schema_version
            )));
        }
        let manifest = CapabilityManifest::parse(&self.capabilities_json)?;
        manifest.require_adapter(ADAPTER_NATIVE_OPENAI)?;
        Ok(manifest)
    }

    /// Fail closed when a deployment artifact is missing its compile target.
    pub fn require_target_identity(&self) -> Result<(), ArchiveError> {
        if self.target_sku.is_empty() || self.target_sm == 0 {
            return Err(ArchiveError::Serialize(
                "bundle is missing target_sku/target_sm identity".into(),
            ));
        }
        Ok(())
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

/// Backing for the archive's raw_data section. Either owns a
/// `Vec<u8>` (legacy `parse` path; entire body sits in RAM) or
/// borrows a slice from an mmap that the archive keeps alive
/// (`open` path; pages load on demand).
enum RawData {
    Owned(Vec<u8>),
    Mmap { mmap: memmap2::Mmap, offset: usize },
}

impl RawData {
    fn as_slice(&self) -> &[u8] {
        match self {
            RawData::Owned(v) => v.as_slice(),
            RawData::Mmap { mmap, offset } => &mmap[*offset..],
        }
    }

    fn len(&self) -> usize {
        match self {
            RawData::Owned(v) => v.len(),
            RawData::Mmap { mmap, offset } => mmap.len() - *offset,
        }
    }
}

impl std::fmt::Debug for RawData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RawData({} bytes)", self.len())
    }
}

/// Parsed `.smid` binary with zero-copy metadata access plus raw data.
#[derive(Debug)]
pub struct SmidBinaryArchive {
    data: rkyv::util::AlignedVec,
    raw_data: RawData,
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
            raw_data: RawData::Owned(Vec::new()),
        }
    }

    /// Open a `.smid` binary by mmapping the file. The archive holds
    /// the mmap so the file stays mapped for its lifetime; raw_data
    /// is sliced out of the mapped region without copying. For 7B+
    /// models this avoids loading the 14 GB+ file into a `Vec<u8>`
    /// before parsing — RSS stays at metadata size + the working set
    /// of pages the engine actually touches.
    pub fn open(path: &std::path::Path) -> Result<Self, ArchiveError> {
        let file = std::fs::File::open(path)
            .map_err(|e| ArchiveError::Deserialize(format!("open {}: {e}", path.display())))?;
        let mmap = unsafe { memmap2::Mmap::map(&file) }
            .map_err(|e| ArchiveError::Deserialize(format!("mmap {}: {e}", path.display())))?;
        Self::parse_from_mmap(mmap)
    }

    fn parse_header_and_payload(bytes: &[u8]) -> Result<(&[u8], usize), ArchiveError> {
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
        let payload_len_u64 = u64::from_le_bytes([
            bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23], bytes[24],
        ]);
        let payload_len = usize::try_from(payload_len_u64).map_err(|_| ArchiveError::TooShort)?;
        let raw_data_offset = HEADER_SIZE
            .checked_add(payload_len)
            .ok_or(ArchiveError::TooShort)?;
        if raw_data_offset > bytes.len() {
            return Err(ArchiveError::TooShort);
        }
        Ok((&bytes[HEADER_SIZE..raw_data_offset], raw_data_offset))
    }

    fn parse_from_mmap(mmap: memmap2::Mmap) -> Result<Self, ArchiveError> {
        let (payload, raw_data_offset) = Self::parse_header_and_payload(&mmap[..])?;
        let mut data: rkyv::util::AlignedVec = rkyv::util::AlignedVec::with_capacity(payload.len());
        data.extend_from_slice(payload);
        let _: &rkyv::Archived<SmidBinary> = rkyv::access::<_, rkyv::rancor::Error>(&data)
            .map_err(|e| ArchiveError::Deserialize(format!("{e:?}")))?;
        Ok(Self {
            data,
            raw_data: RawData::Mmap {
                mmap,
                offset: raw_data_offset,
            },
        })
    }

    /// Parse a `.smid` binary from bytes. Returns the archive (owning both metadata and raw data).
    pub fn parse(bytes: &[u8]) -> Result<Self, ArchiveError> {
        let (payload, raw_data_offset) = Self::parse_header_and_payload(bytes)?;
        let raw_data = bytes[raw_data_offset..].to_vec();
        let mut data: rkyv::util::AlignedVec = rkyv::util::AlignedVec::with_capacity(payload.len());
        data.extend_from_slice(payload);
        let _: &rkyv::Archived<SmidBinary> = rkyv::access::<_, rkyv::rancor::Error>(&data)
            .map_err(|e| ArchiveError::Deserialize(format!("{e:?}")))?;
        Ok(Self {
            data,
            raw_data: RawData::Owned(raw_data),
        })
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
        let raw = self.raw_data.as_slice();
        let ir_end = ir_start.checked_add(ir_len).ok_or_else(|| {
            ArchiveError::Deserialize(format!(
                "IR byte range overflows: offset={ir_start} size={ir_len}"
            ))
        })?;
        if ir_end > raw.len() {
            return Err(ArchiveError::Deserialize(format!(
                "IR data out of bounds: offset={ir_start} size={ir_len} raw_data_len={}",
                raw.len()
            )));
        }
        let ir_bytes = &raw[ir_start..ir_end];
        // Re-parse through the standard IrArchive path.
        let archive = crate::archive::IrArchive::parse(ir_bytes)?;
        // Deserialize archived IR to owned module.
        rkyv::deserialize::<IrModule, rkyv::rancor::Error>(archive.module())
            .map_err(|e| ArchiveError::Deserialize(format!("ir deserialization failed: {e:?}")))
    }

    /// Extract weight data as a map from name to raw bytes. Each
    /// tensor's bytes are cloned out of raw_data (mmap or owned),
    /// so the caller holds the only RAM copy.
    pub fn weight_map(&self) -> Result<HashMap<String, Vec<u8>>, ArchiveError> {
        let meta = self.metadata();
        let raw = self.raw_data.as_slice();
        let mut map = HashMap::new();
        for entry in meta.weight_entries.iter() {
            let name = entry.name.to_string();
            let off = entry.offset.to_native() as usize;
            let size = entry.size.to_native() as usize;
            let end = off.checked_add(size).ok_or_else(|| {
                ArchiveError::Deserialize(format!(
                    "weight '{name}' byte range overflows: offset={off} size={size}"
                ))
            })?;
            if end > raw.len() {
                return Err(ArchiveError::Deserialize(format!(
                    "weight '{name}' is out of bounds: offset={off} size={size} raw_data_len={}",
                    raw.len()
                )));
            }
            if map.insert(name.clone(), raw[off..end].to_vec()).is_some() {
                return Err(ArchiveError::Deserialize(format!(
                    "duplicate weight entry '{name}'"
                )));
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
        let raw = self.raw_data.as_slice();
        let mut map = HashMap::new();
        for entry in meta.weight_entries.iter() {
            let name = entry.name.to_string();
            let off = entry.offset.to_native() as usize;
            let size = entry.size.to_native() as usize;
            let dtype: crate::ops::DType =
                rkyv::deserialize::<crate::ops::DType, rkyv::rancor::Error>(&entry.dtype)
                    .map_err(|e| ArchiveError::Deserialize(format!("{e:?}")))?;
            let end = off.checked_add(size).ok_or_else(|| {
                ArchiveError::Deserialize(format!(
                    "weight '{name}' byte range overflows: offset={off} size={size}"
                ))
            })?;
            if end > raw.len() {
                return Err(ArchiveError::Deserialize(format!(
                    "weight '{name}' is out of bounds: offset={off} size={size} raw_data_len={}",
                    raw.len()
                )));
            }
            if map
                .insert(name.clone(), (dtype, raw[off..end].to_vec()))
                .is_some()
            {
                return Err(ArchiveError::Deserialize(format!(
                    "duplicate weight entry '{name}'"
                )));
            }
        }
        Ok(map)
    }

    /// Borrow each weight directly from the mmap/owned raw-data section,
    /// retaining its stored dtype without cloning tensor bytes.
    ///
    /// Runtime initialization uses this view to avoid a full raw-weight copy
    /// while expanding or uploading large checkpoints.
    pub fn weight_slices_with_dtype(&self) -> Result<Vec<BorrowedWeight<'_>>, ArchiveError> {
        let meta = self.metadata();
        let raw = self.raw_data.as_slice();
        let mut weights = Vec::with_capacity(meta.weight_entries.len());
        let mut names = std::collections::HashSet::new();
        for entry in meta.weight_entries.iter() {
            let name = entry.name.to_string();
            if !names.insert(name.clone()) {
                return Err(ArchiveError::Deserialize(format!(
                    "duplicate weight entry '{name}'"
                )));
            }
            let off = entry.offset.to_native() as usize;
            let size = entry.size.to_native() as usize;
            let end = off.checked_add(size).ok_or_else(|| {
                ArchiveError::Deserialize(format!(
                    "weight '{name}' byte range overflows: offset={off} size={size}"
                ))
            })?;
            if end > raw.len() {
                return Err(ArchiveError::Deserialize(format!(
                    "weight '{name}' is out of bounds: offset={off} size={size} raw_data_len={}",
                    raw.len()
                )));
            }
            let dtype = rkyv::deserialize::<crate::ops::DType, rkyv::rancor::Error>(&entry.dtype)
                .map_err(|e| ArchiveError::Deserialize(format!("{e:?}")))?;
            weights.push(BorrowedWeight {
                name,
                dtype,
                bytes: &raw[off..end],
            });
        }
        Ok(weights)
    }

    /// Access the raw data section.
    pub fn raw_data(&self) -> &[u8] {
        self.raw_data.as_slice()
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

    #[test]
    fn weight_slice_view_borrows_raw_data_without_cloning() {
        let mut binary = SmidBinary::new("borrowed-weights");
        binary.weight_entries.push(WeightEntry {
            name: "weight".into(),
            hash: [0u8; 32],
            shape: vec![2],
            dtype: DType::Bf16,
            offset: 0,
            size: 4,
        });
        let bytes = serialize_binary(&binary, &[0x80, 0x3f, 0x00, 0x40]).unwrap();
        let archive = SmidBinaryArchive::parse(&bytes).unwrap();
        let weights = archive.weight_slices_with_dtype().unwrap();
        assert_eq!(weights.len(), 1);
        assert_eq!(weights[0].name, "weight");
        assert_eq!(weights[0].dtype, DType::Bf16);
        assert_eq!(weights[0].bytes, archive.raw_data());
        assert_eq!(weights[0].bytes.as_ptr(), archive.raw_data().as_ptr());
    }

    #[test]
    fn weight_map_rejects_out_of_bounds_and_duplicate_entries() {
        let raw = vec![0u8; 4];
        let mut out_of_bounds = SmidBinary::new("invalid");
        out_of_bounds.weight_entries.push(WeightEntry {
            name: "w".into(),
            hash: [0; 32],
            shape: vec![2],
            dtype: DType::Bf16,
            offset: 0,
            size: 8,
        });
        let bytes = serialize_binary(&out_of_bounds, &raw).unwrap();
        let archive = SmidBinaryArchive::parse(&bytes).unwrap();
        let error = archive.weight_map_with_dtype().unwrap_err().to_string();
        assert!(error.contains("weight 'w' is out of bounds"));

        let entry = WeightEntry {
            name: "w".into(),
            hash: [0; 32],
            shape: vec![2],
            dtype: DType::Bf16,
            offset: 0,
            size: 4,
        };
        let mut duplicate = SmidBinary::new("invalid");
        duplicate.weight_entries = vec![entry.clone(), entry];
        let bytes = serialize_binary(&duplicate, &raw).unwrap();
        let archive = SmidBinaryArchive::parse(&bytes).unwrap();
        let error = archive.weight_map().unwrap_err().to_string();
        assert!(error.contains("duplicate weight entry 'w'"));
    }

    #[test]
    fn ir_module_rejects_overflowing_offset() {
        let mut binary = SmidBinary::new("overflowing-ir");
        binary.ir_offset = u64::MAX;
        binary.ir_size = 2;
        let bytes = serialize_binary(&binary, &[0u8; 4]).unwrap();
        let archive = SmidBinaryArchive::parse(&bytes).unwrap();
        let error = archive.ir_module().unwrap_err().to_string();
        assert!(error.contains("IR byte range overflows"));
    }

    fn archive_with_payload_len(payload_len: u64) -> Vec<u8> {
        let mut bytes = serialize_binary(&SmidBinary::new("corrupt"), &[0u8; 4]).unwrap();
        bytes[17..25].copy_from_slice(&payload_len.to_le_bytes());
        bytes
    }

    fn write_temp_archive(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("smid-ir-{name}-{}.smid", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn parse_rejects_payload_len_past_end() {
        let mut bytes = archive_with_payload_len(0);
        let past_end = (bytes.len() as u64) * 2;
        bytes[17..25].copy_from_slice(&past_end.to_le_bytes());
        assert!(matches!(
            SmidBinaryArchive::parse(&bytes),
            Err(ArchiveError::TooShort)
        ));
    }

    #[test]
    fn parse_rejects_payload_len_overflow() {
        let bytes = archive_with_payload_len(u64::MAX);
        assert!(matches!(
            SmidBinaryArchive::parse(&bytes),
            Err(ArchiveError::TooShort)
        ));
    }

    #[test]
    fn open_rejects_payload_len_past_end() {
        let mut bytes = archive_with_payload_len(0);
        let past_end = (bytes.len() as u64) * 2;
        bytes[17..25].copy_from_slice(&past_end.to_le_bytes());
        let path = write_temp_archive("open-past-end", &bytes);
        let result = SmidBinaryArchive::open(&path);
        let _ = std::fs::remove_file(&path);
        assert!(matches!(result, Err(ArchiveError::TooShort)));
    }

    #[test]
    fn open_rejects_payload_len_overflow() {
        let bytes = archive_with_payload_len(u64::MAX);
        let path = write_temp_archive("open-overflow", &bytes);
        let result = SmidBinaryArchive::open(&path);
        let _ = std::fs::remove_file(&path);
        assert!(matches!(result, Err(ArchiveError::TooShort)));
    }
}
