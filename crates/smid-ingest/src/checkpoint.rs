//! Checkpoint format parsers.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use safetensors::SafeTensors;

/// Supported checkpoint formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointFormat {
    /// HuggingFace safetensors format.
    Safetensors,
    /// PyTorch native format.
    Pytorch,
    /// GGUF quantized format.
    Gguf,
}

/// Metadata for a single tensor in a checkpoint.
#[derive(Debug, Clone)]
pub struct TensorMeta {
    /// Checkpoint-qualified tensor name.
    pub name: String,
    /// Tensor dimensions in checkpoint order.
    pub shape: Vec<u32>,
    /// Scalar type stored in the safetensors file.
    pub dtype: safetensors::Dtype,
    /// Shard containing the tensor.
    pub file: PathBuf,
}

impl TensorMeta {
    /// Whether this source dtype can be packed into the bf16 representation
    /// used for weights in a `.smid` artifact.
    pub fn supports_bf16_packing(&self) -> bool {
        matches!(
            self.dtype,
            safetensors::Dtype::BF16 | safetensors::Dtype::F16 | safetensors::Dtype::F32
        )
    }
}

/// Inspect a checkpoint directory and determine its format.
pub fn inspect_checkpoint(path: &Path) -> Result<CheckpointFormat> {
    // safetensors detection: sharded (index.json) or single-file
    // (`model.safetensors` directly in the dir, or a *.safetensors
    // file path passed in).
    if path.join("model.safetensors.index.json").exists()
        || path.join("model.safetensors").exists()
        || path.extension().and_then(|s| s.to_str()) == Some("safetensors")
    {
        Ok(CheckpointFormat::Safetensors)
    } else if path.join("pytorch_model.bin").exists()
        || path.extension().and_then(|s| s.to_str()) == Some("bin")
    {
        Ok(CheckpointFormat::Pytorch)
    } else if path.extension().and_then(|s| s.to_str()) == Some("gguf") {
        Ok(CheckpointFormat::Gguf)
    } else {
        anyhow::bail!("unable to detect checkpoint format for {}", path.display())
    }
}

/// Load tensor metadata from a safetensors checkpoint (directory or single file).
pub fn load_safetensors_meta(path: &Path) -> Result<Vec<TensorMeta>> {
    let mut metas = Vec::new();

    if path.is_file() {
        let file_metas = read_safetensors_file(path)?;
        metas.extend(file_metas);
    } else {
        let index_path = path.join("model.safetensors.index.json");
        let files: Vec<PathBuf> = if index_path.exists() {
            let index: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&index_path)?)?;
            let weight_map = index
                .get("weight_map")
                .and_then(|v| v.as_object())
                .context("missing weight_map in index.json")?;
            let mut unique_files: Vec<PathBuf> = weight_map
                .values()
                .filter_map(|v| v.as_str().map(|s| path.join(s)))
                .collect();
            unique_files.sort();
            unique_files.dedup();
            unique_files
        } else {
            std::fs::read_dir(path)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
                .collect()
        };

        for file in files {
            let file_metas = read_safetensors_file(&file)?;
            metas.extend(file_metas);
        }
    }

    Ok(metas)
}

fn read_safetensors_file(path: &Path) -> Result<Vec<TensorMeta>> {
    // Metadata inspection must not allocate a full copy of a multi-GB shard.
    // mmap keeps peak RSS proportional to the header/pages actually touched.
    let file = std::fs::File::open(path)
        .with_context(|| format!("open safetensors shard {}", path.display()))?;
    let data = unsafe { memmap2::Mmap::map(&file) }
        .with_context(|| format!("mmap safetensors shard {}", path.display()))?;
    let tensors = SafeTensors::deserialize(&data)
        .with_context(|| format!("failed to parse {}", path.display()))?;
    let mut metas = Vec::with_capacity(tensors.names().len());
    for name in tensors.names() {
        let view = tensors.tensor(name)?;
        metas.push(TensorMeta {
            name: name.clone(),
            shape: view.shape().iter().map(|&d| d as u32).collect(),
            dtype: view.dtype(),
            file: path.to_path_buf(),
        });
    }
    Ok(metas)
}

/// Compute a content-addressed hash for a file.
pub fn hash_file(path: &Path) -> Result<[u8; 32]> {
    let data = std::fs::read(path)?;
    Ok(blake3::hash(&data).into())
}

/// Load a single tensor by name and convert it to `Vec<f32>`.
///
/// Supports F32, F16, and BF16. Other dtypes fall back to an error.
pub fn load_tensor_f32(checkpoint_path: &Path, name: &str) -> Result<Vec<f32>> {
    let format = inspect_checkpoint(checkpoint_path)?;
    if format != CheckpointFormat::Safetensors {
        anyhow::bail!("load_tensor_f32 only supports safetensors checkpoints");
    }

    // Find the file containing this tensor.
    let metas = load_safetensors_meta(checkpoint_path)?;
    let meta = metas
        .iter()
        .find(|m| m.name == name)
        .with_context(|| format!("tensor '{}' not found in checkpoint", name))?;

    let file = std::fs::File::open(&meta.file)
        .with_context(|| format!("open safetensors shard {}", meta.file.display()))?;
    let data = unsafe { memmap2::Mmap::map(&file) }
        .with_context(|| format!("mmap safetensors shard {}", meta.file.display()))?;
    let tensors = SafeTensors::deserialize(&data)?;
    let view = tensors.tensor(name)?;
    convert_view_to_f32(&view)
}

/// Convert a safetensors tensor view into a `Vec<f32>` regardless of
/// the source dtype. Factored out so the cached-loader path can reuse
/// the conversion arms without copying them inline.
fn convert_view_to_f32(view: &safetensors::tensor::TensorView) -> Result<Vec<f32>> {
    match view.dtype() {
        safetensors::Dtype::F32 => {
            let bytes = view.data();
            let count = bytes.len() / 4;
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                let b = &bytes[i * 4..i * 4 + 4];
                out.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
            }
            Ok(out)
        }
        safetensors::Dtype::F16 => {
            let bytes = view.data();
            let count = bytes.len() / 2;
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                let b = &bytes[i * 2..i * 2 + 2];
                let bits = u16::from_le_bytes([b[0], b[1]]);
                out.push(half::f16::from_bits(bits).to_f32());
            }
            Ok(out)
        }
        safetensors::Dtype::BF16 => {
            let bytes = view.data();
            let count = bytes.len() / 2;
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                let b = &bytes[i * 2..i * 2 + 2];
                let bits = u16::from_le_bytes([b[0], b[1]]);
                out.push(half::bf16::from_bits(bits).to_f32());
            }
            Ok(out)
        }
        other => anyhow::bail!("unsupported dtype for analysis: {:?}", other),
    }
}

/// mmap-backed view of every shard in a safetensors checkpoint.
///
/// Each shard is mapped (not loaded) into the process, so RSS stays
/// at the working-set size rather than the full checkpoint size —
/// critical for 7B+ models on a 16 GB Mac, where eagerly reading the
/// shards (`Vec<u8>` cache) would OOM-kill the compile before the
/// first weight was packed. The OS page cache shares pages across
/// repeated tensor lookups, so cold compile of Mistral-7B drops
/// from "wedged for an hour" to a handful of minutes.
///
/// Holds `memmap2::Mmap` handles, which keep the file descriptors
/// alive; safe to use across the entire pack loop.
pub struct CheckpointCache {
    metas: Vec<TensorMeta>,
    shards: HashMap<PathBuf, memmap2::Mmap>,
}

impl CheckpointCache {
    /// Map every shard referenced by the checkpoint's metas. Map
    /// failures bubble up; once successful, all subsequent
    /// `load_tensor_f32` calls are zero-copy bytes-to-bytes plus the
    /// dtype conversion arm.
    pub fn open(checkpoint_path: &Path) -> Result<Self> {
        let format = inspect_checkpoint(checkpoint_path)?;
        if format != CheckpointFormat::Safetensors {
            anyhow::bail!("CheckpointCache only supports safetensors checkpoints");
        }
        let metas = load_safetensors_meta(checkpoint_path)?;
        let mut shards: HashMap<PathBuf, memmap2::Mmap> = HashMap::new();
        for meta in &metas {
            if shards.contains_key(&meta.file) {
                continue;
            }
            let file = std::fs::File::open(&meta.file)
                .with_context(|| format!("open shard {}", meta.file.display()))?;
            let mmap = unsafe { memmap2::Mmap::map(&file) }
                .with_context(|| format!("mmap shard {}", meta.file.display()))?;
            shards.insert(meta.file.clone(), mmap);
        }
        Ok(Self { metas, shards })
    }

    /// Look up a tensor by its checkpoint name and convert to a
    /// `Vec<f32>`. No disk I/O after `open`; the mmap region is
    /// shared with the OS page cache.
    pub fn load_tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        let meta = self
            .metas
            .iter()
            .find(|m| m.name == name)
            .with_context(|| format!("tensor '{}' not found in checkpoint", name))?;
        let bytes = self
            .shards
            .get(&meta.file)
            .with_context(|| format!("shard {} not mapped", meta.file.display()))?;
        let tensors = SafeTensors::deserialize(bytes)?;
        let view = tensors.tensor(name)?;
        convert_view_to_f32(&view)
    }

    /// Same lookup as `load_tensor_f32`, but returns the tensor as a
    /// `Vec<u8>` of packed bf16 (`u16` LE bits) instead of f32. Saves
    /// 50% over the f32 path for the same precision band — what the
    /// engine's bf16 matmul kernels consume anyway. Fast path: source
    /// already bf16 → just copy the safetensors view bytes. Slow
    /// path: source is f32 or f16 → element-wise round-to-bf16 via
    /// the same RTNE bit-twiddle the runtime's `dtype` module uses.
    pub fn load_tensor_bf16_bytes(&self, name: &str) -> Result<Vec<u8>> {
        let meta = self
            .metas
            .iter()
            .find(|m| m.name == name)
            .with_context(|| format!("tensor '{}' not found in checkpoint", name))?;
        let bytes = self
            .shards
            .get(&meta.file)
            .with_context(|| format!("shard {} not mapped", meta.file.display()))?;
        let tensors = SafeTensors::deserialize(bytes)?;
        let view = tensors.tensor(name)?;
        match view.dtype() {
            safetensors::Dtype::BF16 => {
                // Zero-copy: the source bytes are already bf16 LE.
                Ok(view.data().to_vec())
            }
            safetensors::Dtype::F32 => {
                let src = view.data();
                let count = src.len() / 4;
                let mut out = Vec::with_capacity(count * 2);
                for i in 0..count {
                    let b = &src[i * 4..i * 4 + 4];
                    let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    let bits = v.to_bits();
                    // Round-to-nearest-even on the bottom 16 mantissa
                    // bits before truncation. Inlined here so the
                    // smid-ingest crate doesn't depend on smid-runtime
                    // for the bit-twiddle.
                    let packed: u16 = if (bits & 0x7fff_ffff) > 0x7f80_0000 {
                        ((bits >> 16) as u16) | 0x0040
                    } else {
                        let rounding_bias = 0x7fff + ((bits >> 16) & 1);
                        ((bits + rounding_bias) >> 16) as u16
                    };
                    out.extend_from_slice(&packed.to_le_bytes());
                }
                Ok(out)
            }
            safetensors::Dtype::F16 => {
                let src = view.data();
                let count = src.len() / 2;
                let mut out = Vec::with_capacity(count * 2);
                for i in 0..count {
                    let b = &src[i * 2..i * 2 + 2];
                    let bits = u16::from_le_bytes([b[0], b[1]]);
                    let v = half::f16::from_bits(bits).to_f32();
                    let bits = v.to_bits();
                    let packed: u16 = if (bits & 0x7fff_ffff) > 0x7f80_0000 {
                        ((bits >> 16) as u16) | 0x0040
                    } else {
                        let rounding_bias = 0x7fff + ((bits >> 16) & 1);
                        ((bits + rounding_bias) >> 16) as u16
                    };
                    out.extend_from_slice(&packed.to_le_bytes());
                }
                Ok(out)
            }
            other => anyhow::bail!(
                "load_tensor_bf16_bytes: unsupported source dtype {:?}",
                other
            ),
        }
    }

    /// Borrow the loaded metas list — handy when the caller wants
    /// to walk every tensor without re-parsing the directory.
    pub fn metas(&self) -> &[TensorMeta] {
        &self.metas
    }
}

/// Group tensor metadata by logical layer.
pub fn group_by_layer(metas: &[TensorMeta]) -> HashMap<String, Vec<&TensorMeta>> {
    let mut groups: HashMap<String, Vec<&TensorMeta>> = HashMap::new();
    for meta in metas {
        let layer = extract_layer_name(&meta.name);
        groups.entry(layer).or_default().push(meta);
    }
    groups
}

fn extract_layer_name(name: &str) -> String {
    // e.g. "model.layers.3.self_attn.q_proj.weight" -> "layer_3"
    // e.g. "model.embed_tokens.weight" -> "embedding"
    // e.g. "lm_head.weight" -> "lm_head"
    if name.starts_with("model.layers.") {
        let parts: Vec<&str> = name.split('.').collect();
        if parts.len() >= 3 {
            return format!("layer_{}", parts[2]);
        }
    }
    if name.contains("embed_tokens") {
        return "embedding".into();
    }
    if name.contains("lm_head") {
        return "lm_head".into();
    }
    if name.contains("norm") {
        return "norm".into();
    }
    "other".into()
}
