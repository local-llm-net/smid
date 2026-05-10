//! Ingestion pipeline: checkpoint → IR + CAS.

use std::path::Path;

use anyhow::Result;
use smid_ir::IrModule;

use crate::checkpoint::{inspect_checkpoint, load_safetensors_meta, CheckpointFormat};
use crate::ir_builder::{build_llama_ir, LlamaConfig};

/// Ingest a checkpoint into Smid IR.
///
/// Phase 0 supports safetensors only. Returns a simplified IR module
/// representing the model architecture.
pub fn ingest(checkpoint_path: &Path) -> Result<IrModule> {
    let format = inspect_checkpoint(checkpoint_path)?;
    match format {
        CheckpointFormat::Safetensors => {
            let metas = load_safetensors_meta(checkpoint_path)?;
            let config = LlamaConfig::from_meta(&metas)
                .ok_or_else(|| anyhow::anyhow!("unable to infer model config from metadata"))?;
            let module = build_llama_ir(&config, &metas);
            module
                .validate_ssa()
                .map_err(|e| anyhow::anyhow!("IR validation failed: {}", e))?;
            Ok(module)
        }
        CheckpointFormat::Pytorch => {
            anyhow::bail!("PyTorch checkpoint ingestion not yet implemented")
        }
        CheckpointFormat::Gguf => {
            anyhow::bail!("GGUF checkpoint ingestion not yet implemented")
        }
    }
}
