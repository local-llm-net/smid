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
    /// Phase 1 default. Mix of 128-token and 512-token prompts,
    /// 64-token expected responses, batch size 1 (latency-sensitive).
    pub fn chat_mixed() -> Self {
        Self {
            name: "chat-mixed".into(),
            prompts: vec![
                "What is the capital of France?".into(),
                "Explain quantum computing in simple terms.".into(),
                "Write a short poem about spring.".into(),
                "Summarize the theory of relativity in one paragraph.".into(),
            ],
            max_tokens: 128,
            expected_tokens: 64,
            batch_size: 1,
        }
    }

    /// Long-context decode workload: long prompt + long response.
    ///
    /// Phase 1 target for megakernel fusion validation.
    /// 4K context window, 256-token response, batch size 1.
    pub fn long_context_decode() -> Self {
        Self {
            name: "long-context-decode".into(),
            prompts: vec![
                "Given the following text about machine learning, answer the questions at the end. \
Machine learning is a subset of artificial intelligence that focuses on building systems that learn from data. \
It encompasses supervised learning, unsupervised learning, and reinforcement learning. \
Supervised learning uses labeled data to train models. Unsupervised learning finds patterns in unlabeled data. \
Reinforcement learning trains agents through rewards and penalties. \
Deep learning, a branch of machine learning, uses neural networks with many layers. \
These networks can process images, text, audio, and other complex data types. \
Convolutional neural networks are commonly used for image processing. \
Recurrent neural networks and transformers are used for sequential data. \
The transformer architecture, introduced in 2017, revolutionized natural language processing. \
It uses self-attention mechanisms to process entire sequences in parallel. \
Large language models like GPT and Llama are based on the transformer architecture. \
They are trained on vast amounts of text data using unsupervised pre-training. \
After pre-training, they can be fine-tuned for specific tasks. \
Question: What is the main difference between supervised and unsupervised learning?"
                    .into(),
            ],
            max_tokens: 256,
            expected_tokens: 128,
            batch_size: 1,
        }
    }

    /// Prefill-heavy workload: very long prompt, short response.
    ///
    /// Phase 1 target for prefill throughput. 8K context, 16-token response.
    pub fn long_prefill() -> Self {
        Self {
            name: "long-prefill".into(),
            prompts: vec![
                "Summarize the following article in one sentence. \
The history of artificial intelligence began in antiquity, with myths, stories and rumors of artificial beings endowed with intelligence or consciousness by master craftsmen. \
The seeds of modern AI were planted by classical philosophers who attempted to describe human thinking as a symbolic system. \
The field of AI research was founded at a workshop held on the campus of Dartmouth College during the summer of 1956. \
Those who attended would become the leaders of AI research for decades. \
Many of them predicted that a machine as intelligent as a human being would exist in no more than a generation. \
They were given millions of dollars to make this vision come true. \
Eventually, it became obvious that they had grossly underestimated the difficulty of the project. \
In 1973, the U.S. and British Governments stopped funding undirected research into artificial intelligence. \
Seven years later, a visionary initiative by the Japanese Government inspired governments and industry to provide AI with billions of dollars. \
But by the late 1980s, investors' interest in AI had declined. \
Investment and interest in AI boomed in the first decades of the 21st century, when machine learning capabilities achieved practical success in a wide range of tasks."
                    .into(),
            ],
            max_tokens: 32,
            expected_tokens: 16,
            batch_size: 1,
        }
    }

    /// Throughput workload: batch size 8, mixed prompts.
    ///
    /// Phase 1 target for continuous batching validation.
    pub fn throughput_batch_8() -> Self {
        Self {
            name: "throughput-batch-8".into(),
            prompts: vec![
                "What is 2+2?".into(),
                "Explain photosynthesis.".into(),
                "Who wrote Romeo and Juliet?".into(),
                "What is the speed of light?".into(),
                "Define entropy.".into(),
                "What is DNA?".into(),
                "Who was Ada Lovelace?".into(),
                "What is blockchain?".into(),
            ],
            max_tokens: 128,
            expected_tokens: 64,
            batch_size: 8,
        }
    }
}
