//! Ingestion pipeline: checkpoint → IR + CAS.

use std::path::Path;

use anyhow::Result;
use smid_ir::IrModule;

use crate::checkpoint::{inspect_checkpoint, load_safetensors_meta, CheckpointFormat};
use crate::ir_builder::{build_model_ir, ModelConfig};

/// Ingest a checkpoint into Smid IR.
///
/// Phase 0 supports safetensors only. Returns a simplified IR module
/// representing the model architecture.
pub fn ingest(checkpoint_path: &Path) -> Result<IrModule> {
    let format = inspect_checkpoint(checkpoint_path)?;
    match format {
        CheckpointFormat::Safetensors => {
            let metas = load_safetensors_meta(checkpoint_path)?;
            let config_json = read_config_json(checkpoint_path);
            let config = ModelConfig::from_meta(&metas, config_json.as_ref())
                .ok_or_else(|| anyhow::anyhow!("unable to infer model config from metadata"))?;
            let module = build_model_ir(&config, &metas);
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

fn read_config_json(checkpoint_path: &Path) -> Option<serde_json::Value> {
    let config_path = if checkpoint_path.is_dir() {
        checkpoint_path.join("config.json")
    } else {
        checkpoint_path.with_file_name("config.json")
    };
    let data = std::fs::read_to_string(&config_path).ok()?;
    serde_json::from_str(&data).ok()
}
