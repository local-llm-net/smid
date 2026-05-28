//! Calibration runner: forward-pass execution on a calibration set.
//!
//! Phase 2: the calibration set is a small curated set of prompts that
//! exercise the model's typical inference path. Running the model on
//! these prompts produces baseline activations and outputs that feed
//! sensitivity analysis and quality fingerprinting.

use anyhow::Result;

/// A single calibration sample.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CalibrationSample {
    /// Human-readable identifier.
    pub id: String,
    /// Input prompt tokens (or text).
    pub prompt: String,
    /// Expected output tokens (or text), if known.
    pub expected_output: Option<String>,
    /// Category tag (e.g. "factual", "creative", "code").
    pub category: String,
}

/// A curated set of calibration samples.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CalibrationSet {
    /// Human-readable name.
    pub name: String,
    /// Samples.
    pub samples: Vec<CalibrationSample>,
    /// Model this calibration set targets.
    pub model_name: String,
    /// Hash of the set contents (for reproducibility).
    pub hash: String,
}

impl CalibrationSet {
    /// Build a calibration set from samples.
    pub fn new(name: impl Into<String>, model_name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            samples: Vec::new(),
            model_name: model_name.into(),
            hash: String::new(),
        }
    }

    /// Add a sample.
    pub fn add(&mut self,
        id: impl Into<String>,
        prompt: impl Into<String>,
        category: impl Into<String>,
    ) {
        self.samples.push(CalibrationSample {
            id: id.into(),
            prompt: prompt.into(),
            expected_output: None,
            category: category.into(),
        });
    }

    /// Compute the blake3 hash of this set.
    pub fn compute_hash(&mut self) {
        let json = serde_json::to_string(self).unwrap_or_default();
        self.hash = blake3::hash(json.as_bytes()).to_hex().to_string();
    }

    /// Save to a JSON file.
    pub fn save(&self, path: &std::path::Path) -> Result<()> {
        let json = serde_json::to_string_pretty(self)?;
        std::fs::write(path, json)?;
        Ok(())
    }

    /// Load from a JSON file.
    pub fn load(path: &std::path::Path) -> Result<Self> {
        let json = std::fs::read_to_string(path)?;
        let set: CalibrationSet = serde_json::from_str(&json)?;
        Ok(set)
    }
}

/// Phase 2 default calibration set for Llama-family models.
///
/// Covers factual recall, reasoning, code, and creative generation.
pub fn default_llama_calibration() -> CalibrationSet {
    let mut set = CalibrationSet::new("llama-default-v1", "meta-llama/Llama-3.1-8B-Instruct");

    set.add(
        "fact-1",
        "What is the capital of France?",
        "factual",
    );
    set.add(
        "fact-2",
        "Who wrote 'Pride and Prejudice'?",
        "factual",
    );
    set.add(
        "reason-1",
        "If a train travels 60 km/h for 2 hours, how far does it go? Explain your reasoning.",
        "reasoning",
    );
    set.add(
        "code-1",
        "Write a Python function that reverses a string without using built-in reverse methods.",
        "code",
    );
    set.add(
        "code-2",
        "Explain the difference between a list and a tuple in Python.",
        "code",
    );
    set.add(
        "creative-1",
        "Write a haiku about autumn.",
        "creative",
    );
    set.add(
        "math-1",
        "What is the derivative of x^3 + 2x with respect to x?",
        "math",
    );
    set.add(
        "long-1",
        "Summarize the theory of relativity in one paragraph.",
        "long-form",
    );

    set.compute_hash();
    set
}

/// Result of running a calibration set through the model.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CalibrationResult {
    /// The calibration set that was run.
    pub set_name: String,
    /// Per-sample outputs.
    pub outputs: Vec<SampleOutput>,
    /// Total wall-clock time.
    pub duration_sec: f64,
    /// Average per-token latency.
    pub avg_latency_ms: f64,
}

/// Output for a single calibration sample.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SampleOutput {
    /// Sample id.
    pub sample_id: String,
    /// Generated output text.
    pub output_text: String,
    /// Number of tokens generated.
    pub tokens_generated: u32,
    /// Time to first token (ms).
    pub ttft_ms: f64,
    /// Total generation time (ms).
    pub total_time_ms: f64,
}

/// Run a calibration set through the model.
///
/// If `model_fn` is provided, runs real forward passes by calling it with
/// tokenized prompts. The function receives an input tensor (token IDs as f32)
/// and returns output logits. Tokenization uses a trivial char→u32 mapping
/// until a real tokenizer is integrated.
///
/// If `model_fn` is None, falls back to synthetic placeholder outputs.
pub fn run_calibration(
    set: &CalibrationSet,
    model_fn: Option<&dyn Fn(&[f32]) -> Vec<f32>>,
) -> Result<CalibrationResult> {
    tracing::info!(
        "running calibration set '{}' ({} samples) for model {}",
        set.name,
        set.samples.len(),
        set.model_name
    );

    let start = std::time::Instant::now();
    let mut outputs = Vec::with_capacity(set.samples.len());

    for sample in &set.samples {
        match model_fn {
            Some(ref forward) => {
                // Trivial tokenization: each char → u32 token id.
                let token_ids: Vec<f32> = sample
                    .prompt
                    .chars()
                    .map(|c| c as u32 as f32)
                    .collect();
                if token_ids.is_empty() {
                    outputs.push(SampleOutput {
                        sample_id: sample.id.clone(),
                        output_text: String::new(),
                        tokens_generated: 0,
                        ttft_ms: 0.0,
                        total_time_ms: 0.0,
                    });
                    continue;
                }
                let t0 = std::time::Instant::now();
                let logits = forward(&token_ids);
                let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;

                // Argmax to get predicted token.
                let next_token = logits
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(i, _)| i as u32)
                    .unwrap_or(0);

                outputs.push(SampleOutput {
                    sample_id: sample.id.clone(),
                    output_text: format!("{}", next_token),
                    tokens_generated: 1,
                    ttft_ms,
                    total_time_ms: ttft_ms,
                });
            }
            None => {
                let synthetic_output =
                    format!("[synthetic output for prompt: {}]", sample.prompt);
                outputs.push(SampleOutput {
                    sample_id: sample.id.clone(),
                    output_text: synthetic_output,
                    tokens_generated: 64,
                    ttft_ms: 50.0,
                    total_time_ms: 500.0,
                });
            }
        }
    }

    let duration_sec = start.elapsed().as_secs_f64();
    let avg_latency_ms = if !outputs.is_empty() {
        outputs.iter().map(|o| o.total_time_ms).sum::<f64>() / outputs.len() as f64
    } else {
        0.0
    };

    Ok(CalibrationResult {
        set_name: set.name.clone(),
        outputs,
        duration_sec,
        avg_latency_ms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_calibration_has_samples() {
        let set = default_llama_calibration();
        assert!(!set.samples.is_empty());
        assert!(!set.hash.is_empty());
    }

    #[test]
    fn calibration_hash_stable() {
        let mut set1 = default_llama_calibration();
        let mut set2 = default_llama_calibration();
        set1.compute_hash();
        set2.compute_hash();
        assert_eq!(set1.hash, set2.hash);
    }

    #[test]
    fn run_calibration_produces_outputs() {
        let set = default_llama_calibration();
        let result = run_calibration(&set, None).unwrap();
        assert_eq!(result.outputs.len(), set.samples.len());
        assert!(result.duration_sec > 0.0);
    }

    #[test]
    fn calibration_save_load_roundtrip() {
        let set = default_llama_calibration();
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("calibration.json");
        set.save(&path).unwrap();
        let loaded = CalibrationSet::load(&path).unwrap();
        assert_eq!(loaded.samples.len(), set.samples.len());
        assert_eq!(loaded.hash, set.hash);
    }

    #[test]
    fn run_calibration_with_real_model_fn() {
        let set = default_llama_calibration();
        // A model that always returns the same logits — token 42 is highest.
        let model_fn = |input: &[f32]| -> Vec<f32> {
            let mut logits = vec![0.0f32; 100];
            logits[42] = 10.0;
            // First input token influences output slightly.
            if let Some(&first) = input.first() {
                logits[first as usize] += 5.0;
            }
            logits
        };
        let result = run_calibration(&set, Some(&model_fn)).unwrap();
        assert_eq!(result.outputs.len(), set.samples.len());
        // Real outputs should be token IDs (numeric strings), not synthetic text.
        for out in &result.outputs {
            assert!(
                !out.output_text.contains("[synthetic"),
                "real calibration should not produce synthetic outputs: {}",
                out.output_text
            );
            assert!(out.tokens_generated == 1);
            assert!(out.ttft_ms >= 0.0);
        }
        assert!(result.duration_sec >= 0.0);
    }
}
