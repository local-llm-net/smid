//! Workload specifications.

use serde::{Deserialize, Serialize};

/// A benchmark workload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Workload {
    /// Human-readable name.
    pub name: String,
    /// Prompts to use for the benchmark.
    pub prompts: Vec<String>,
    /// Max tokens to generate per prompt.
    pub max_tokens: u32,
    /// Expected output tokens per prompt (for throughput calculation).
    pub expected_tokens: u32,
}

impl Workload {
    /// Hash of the workload spec (for reproducibility).
    pub fn hash(&self) -> String {
        let json = serde_json::to_string(self).unwrap_or_default();
        blake3::hash(json.as_bytes()).to_hex().to_string()
    }

    /// Default Llama-3-8B workload for Phase 0.
    pub fn llama_3_8b() -> Self {
        Self {
            name: "llama-3-8b-chat".into(),
            prompts: vec![
                "What is the capital of France?".into(),
                "Explain quantum computing in simple terms.".into(),
            ],
            max_tokens: 128,
            expected_tokens: 64,
        }
    }
}
