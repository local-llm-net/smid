//! Workload specifications.

use serde::{Deserialize, Serialize};

const APPROX_CHARS_PER_TOKEN: usize = 4;

/// Build a deterministic, model-independent approximation of a target token
/// length.  Benchmark workloads are tokenized by the server under test, so
/// this layer cannot know the exact model token count.  Four English
/// characters per token is the conventional sizing approximation; keeping
/// the generated prompt within one seed paragraph of that target is far more
/// honest than labeling a short literal paragraph as a 4K/8K workload.
fn repeat_to_approx_tokens(seed: &str, target_tokens: usize) -> String {
    let target_chars = target_tokens.saturating_mul(APPROX_CHARS_PER_TOKEN);
    let mut prompt = String::with_capacity(target_chars.saturating_add(seed.len() + 1));
    while prompt.len() < target_chars {
        if !prompt.is_empty() {
            prompt.push(' ');
        }
        prompt.push_str(seed);
    }
    prompt
}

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
    /// Batch size for this workload.
    pub batch_size: u32,
}

impl Workload {
    /// Hash of the workload spec (for reproducibility).
    pub fn hash(&self) -> String {
        let json = serde_json::to_string(self).unwrap_or_default();
        blake3::hash(json.as_bytes()).to_hex().to_string()
    }

    /// Chat-mixed workload: short prompts + medium responses.
    ///
    /// Phase 1 default. Mix of approximately 128-token and 512-token
    /// prompts, 64-token expected responses, batch size 1
    /// (latency-sensitive).
    pub fn chat_mixed() -> Self {
        let short_context = repeat_to_approx_tokens(
            "A small coastal city is replacing diesel buses with electric vehicles. \
             Officials are comparing charging time, route length, maintenance cost, and \
             electricity demand while residents care about cleaner air and reliable service.",
            128,
        );
        let medium_context = repeat_to_approx_tokens(
            "Quantum computers represent information with qubits and use interference to \
             amplify useful outcomes. They are not universally faster than classical \
             computers, but may help with selected simulation, optimization, and cryptography \
             problems. Noise and error correction remain major engineering constraints.",
            512,
        );
        Self {
            name: "chat-mixed".into(),
            prompts: vec![
                format!("Read this context and give one recommendation: {short_context}"),
                format!("Summarize this context in plain language: {short_context}"),
                format!("Explain the central tradeoffs in this context: {medium_context}"),
                format!("Write a concise executive summary of this context: {medium_context}"),
            ],
            max_tokens: 128,
            expected_tokens: 64,
            batch_size: 1,
        }
    }

    /// Long-context decode workload: long prompt + long response.
    ///
    /// Phase 1 target for megakernel fusion validation. The prompt is sized
    /// to approximately 4K model tokens (the exact count is tokenizer
    /// dependent), with a 256-token response and batch size 1.
    pub fn long_context_decode() -> Self {
        let context = repeat_to_approx_tokens(
            "Machine learning is a subset of artificial intelligence that learns from data. \
             Supervised learning uses labeled examples, while unsupervised learning finds \
             structure in unlabeled observations. Reinforcement learning trains agents from \
             rewards. Modern deep learning systems use transformers and self-attention to \
             process text, images, audio, and other sequential data.",
            4096,
        );
        Self {
            name: "long-context-decode".into(),
            prompts: vec![format!(
                "Given the following background, answer the question at the end. {context} \
                 Question: What is the main difference between supervised and unsupervised learning?"
            )],
            max_tokens: 256,
            expected_tokens: 128,
            batch_size: 1,
        }
    }

    /// Prefill-heavy workload: very long prompt, short response.
    ///
    /// Phase 1 target for prefill throughput. The prompt is sized to
    /// approximately 8K model tokens, with a 16-token expected response.
    pub fn long_prefill() -> Self {
        let article = repeat_to_approx_tokens(
            "The history of artificial intelligence includes symbolic reasoning, expert \
             systems, machine learning, neural networks, and modern transformers. Research \
             has moved through cycles of optimism and reduced funding as hardware, datasets, \
             and algorithms changed. In recent decades practical systems have improved image \
             recognition, language processing, scientific discovery, and software tools.",
            8192,
        );
        Self {
            name: "long-prefill".into(),
            prompts: vec![format!(
                "Summarize the following article in one sentence. {article}"
            )],
            max_tokens: 32,
            expected_tokens: 16,
            batch_size: 1,
        }
    }

    fn throughput_batch(batch_size: u32) -> Self {
        const PROMPTS: [&str; 8] = [
            "What is 2+2?",
            "Explain photosynthesis.",
            "Who wrote Romeo and Juliet?",
            "What is the speed of light?",
            "Define entropy.",
            "What is DNA?",
            "Who was Ada Lovelace?",
            "What is blockchain?",
        ];
        let prompt_count = usize::try_from(batch_size)
            .unwrap_or(usize::MAX)
            .min(PROMPTS.len());
        Self {
            name: format!("throughput-batch-{batch_size}"),
            prompts: PROMPTS[..prompt_count]
                .iter()
                .map(|prompt| (*prompt).to_owned())
                .collect(),
            max_tokens: 128,
            expected_tokens: 64,
            batch_size,
        }
    }

    /// Throughput workload: two concurrent short prompts.
    pub fn throughput_batch_2() -> Self {
        Self::throughput_batch(2)
    }

    /// Throughput workload: four concurrent short prompts.
    pub fn throughput_batch_4() -> Self {
        Self::throughput_batch(4)
    }

    /// Throughput workload: eight concurrent short prompts.
    ///
    /// Phase 1 target for continuous batching validation.
    pub fn throughput_batch_8() -> Self {
        Self::throughput_batch(8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn declared_long_workloads_have_their_approximate_context_sizes() {
        let long_decode = Workload::long_context_decode();
        let long_prefill = Workload::long_prefill();

        let decode_chars = long_decode.prompts[0].len();
        let prefill_chars = long_prefill.prompts[0].len();
        assert!(decode_chars >= 4096 * APPROX_CHARS_PER_TOKEN);
        assert!(
            decode_chars < 18_000,
            "unexpected 4K prompt size: {decode_chars}"
        );
        assert!(prefill_chars >= 8192 * APPROX_CHARS_PER_TOKEN);
        assert!(
            prefill_chars < 35_000,
            "unexpected 8K prompt size: {prefill_chars}"
        );
    }

    #[test]
    fn chat_mixed_contains_two_short_and_two_medium_prompts() {
        let workload = Workload::chat_mixed();
        let lengths: Vec<usize> = workload.prompts.iter().map(String::len).collect();
        assert_eq!(lengths.len(), 4);
        assert!(lengths[0] >= 128 * APPROX_CHARS_PER_TOKEN);
        assert!(lengths[1] >= 128 * APPROX_CHARS_PER_TOKEN);
        assert!(lengths[2] >= 512 * APPROX_CHARS_PER_TOKEN);
        assert!(lengths[3] >= 512 * APPROX_CHARS_PER_TOKEN);
        assert!(lengths[0] < 900);
        assert!(lengths[1] < 900);
        assert!(lengths[2] < 2_600);
        assert!(lengths[3] < 2_600);
    }

    #[test]
    fn long_workload_hashes_are_deterministic_and_distinct() {
        assert_eq!(
            Workload::long_context_decode().hash(),
            Workload::long_context_decode().hash()
        );
        assert_ne!(
            Workload::long_context_decode().hash(),
            Workload::long_prefill().hash()
        );
    }

    #[test]
    fn throughput_matrix_preserves_names_prompt_counts_and_batch_sizes() {
        for (expected, workload) in [
            (2, Workload::throughput_batch_2()),
            (4, Workload::throughput_batch_4()),
            (8, Workload::throughput_batch_8()),
        ] {
            assert_eq!(workload.name, format!("throughput-batch-{expected}"));
            assert_eq!(workload.batch_size, expected);
            assert_eq!(workload.prompts.len(), expected as usize);
        }
    }
}
