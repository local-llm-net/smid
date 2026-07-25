//! OpenAI-compatible API types.

use serde::{Deserialize, Serialize};

/// `GET /v1/models` response.
#[derive(Debug, Serialize)]
pub struct ModelsResponse {
    /// OpenAI object type (`"list"`).
    pub object: String,
    /// Models available from this server.
    pub data: Vec<ModelInfo>,
}

/// Single model entry.
#[derive(Debug, Serialize)]
pub struct ModelInfo {
    /// Client-visible model identifier.
    pub id: String,
    /// OpenAI object type (`"model"`).
    pub object: String,
}

/// `POST /v1/chat/completions` request.
#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    /// Model identifier requested by the client.
    pub model: String,
    /// Ordered conversation messages.
    pub messages: Vec<Message>,
    /// Whether to return server-sent event chunks.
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
    /// Message role such as `system`, `user`, or `assistant`.
    pub role: String,
    /// Message text.
    pub content: String,
}

/// `POST /v1/chat/completions` response.
#[derive(Debug, Serialize)]
pub struct ChatCompletionResponse {
    /// Unique completion identifier.
    pub id: String,
    /// OpenAI object type (`"chat.completion"`).
    pub object: String,
    /// Model that produced the completion.
    pub model: String,
    /// Generated choices.
    pub choices: Vec<Choice>,
}

/// A single completion choice.
#[derive(Debug, Serialize)]
pub struct Choice {
    /// Zero-based choice index.
    pub index: u32,
    /// Generated assistant message.
    pub message: Message,
    /// Why generation stopped.
    pub finish_reason: Option<String>,
}

/// SSE chunk for streaming chat completions.
#[derive(Debug, Serialize)]
pub struct ChatCompletionChunk {
    /// Unique completion identifier shared by all chunks.
    pub id: String,
    /// OpenAI object type (`"chat.completion.chunk"`).
    pub object: String,
    /// Model producing the stream.
    pub model: String,
    /// Incremental choices.
    pub choices: Vec<ChunkChoice>,
}

/// A single choice inside a streaming chunk.
#[derive(Debug, Serialize)]
pub struct ChunkChoice {
    /// Zero-based choice index.
    pub index: u32,
    /// Incremental message content.
    pub delta: DeltaMessage,
    /// Why generation stopped, present on the terminal chunk.
    pub finish_reason: Option<String>,
}

/// Delta message for streaming.
#[derive(Debug, Serialize)]
pub struct DeltaMessage {
    /// Assistant role, normally present only in the first chunk.
    pub role: Option<String>,
    /// Newly generated text fragment.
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
    /// Stable identifier for the evaluated sample.
    pub sample_id: String,
    /// Text produced by the runtime.
    pub output_text: String,
}

/// `POST /smid/validate-fingerprint` response.
#[derive(Debug, Serialize)]
pub struct ValidateFingerprintResponse {
    /// Whether all outputs satisfied the requested threshold.
    pub passed: bool,
    /// Largest observed output divergence.
    pub max_divergence: f64,
    /// Number of expected samples missing from the request.
    pub missing_samples: usize,
    /// Number of samples whose fingerprints differed.
    pub mismatched_samples: usize,
}
