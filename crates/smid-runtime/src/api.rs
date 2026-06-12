//! OpenAI-compatible API types.

use serde::{Deserialize, Serialize};

/// `GET /v1/models` response.
#[derive(Debug, Serialize)]
pub struct ModelsResponse {
    pub object: String,
    pub data: Vec<ModelInfo>,
}

/// Single model entry.
#[derive(Debug, Serialize)]
pub struct ModelInfo {
    pub id: String,
    pub object: String,
}

/// `POST /v1/chat/completions` request.
#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<Message>,
    #[serde(default)]
    pub stream: bool,
    /// Max tokens to generate. Defers to the scheduler's
    /// `default_max_tokens` when absent.
    #[serde(default)]
    pub max_tokens: Option<u32>,
    /// Sampling temperature. `0.0` (the default) selects greedy
    /// argmax — the historical behaviour. Larger values flatten the
    /// post-softmax distribution. OpenAI clients pass 0.7–1.0 here
    /// for chat.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Nucleus sampling cutoff. Keep the smallest set of tokens
    /// whose cumulative probability ≥ `top_p` before sampling.
    /// `None` disables top-p.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Keep only the `top_k` highest-logit tokens before sampling.
    /// `None` disables top-k.
    #[serde(default)]
    pub top_k: Option<u32>,
    /// PRNG seed. Same seed + same prompt + same params → same
    /// output, useful for reproducible regression tests.
    #[serde(default)]
    pub seed: Option<u64>,
}

/// Chat message.
#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct Message {
    pub role: String,
    pub content: String,
}

/// `POST /v1/chat/completions` response.
#[derive(Debug, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub model: String,
    pub choices: Vec<Choice>,
}

/// A single completion choice.
#[derive(Debug, Serialize)]
pub struct Choice {
    pub index: u32,
    pub message: Message,
    pub finish_reason: Option<String>,
}

/// SSE chunk for streaming chat completions.
#[derive(Debug, Serialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: String,
    pub model: String,
    pub choices: Vec<ChunkChoice>,
}

/// A single choice inside a streaming chunk.
#[derive(Debug, Serialize)]
pub struct ChunkChoice {
    pub index: u32,
    pub delta: DeltaMessage,
    pub finish_reason: Option<String>,
}

/// Delta message for streaming.
#[derive(Debug, Serialize)]
pub struct DeltaMessage {
    pub role: Option<String>,
    pub content: Option<String>,
}

/// `POST /smid/validate-fingerprint` request.
#[derive(Debug, Deserialize)]
pub struct ValidateFingerprintRequest {
    /// Expected output hashes: sample_id -> blake3 hex hash.
    pub expected_hashes: std::collections::HashMap<String, String>,
    /// Runtime outputs to validate.
    pub outputs: Vec<SampleOutput>,
    /// Maximum allowed divergence.
    pub divergence_threshold: f64,
}

/// Single output for validation.
#[derive(Debug, Deserialize)]
pub struct SampleOutput {
    pub sample_id: String,
    pub output_text: String,
}

/// `POST /smid/validate-fingerprint` response.
#[derive(Debug, Serialize)]
pub struct ValidateFingerprintResponse {
    pub passed: bool,
    pub max_divergence: f64,
    pub missing_samples: usize,
    pub mismatched_samples: usize,
}
