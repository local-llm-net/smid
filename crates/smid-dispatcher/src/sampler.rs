//! Production-traffic sampling tool with PII filter.
//!
//! Phase 2: samples a fraction of incoming requests, strips PII,
//! and stores them for calibration-set augmentation.

use std::collections::HashSet;

/// Sampling configuration.
#[derive(Debug, Clone)]
pub struct SamplerConfig {
    /// Fraction of requests to sample (0.0 = none, 1.0 = all).
    pub sample_rate: f64,
    /// Max samples to retain in memory before flushing.
    pub max_buffer_size: usize,
    /// PII patterns to redact.
    pub pii_patterns: Vec<PiiPattern>,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            sample_rate: 0.01, // 1% default
            max_buffer_size: 1000,
            pii_patterns: default_pii_patterns(),
        }
    }
}

/// A single PII redaction pattern.
#[derive(Debug, Clone)]
pub struct PiiPattern {
    /// Human-readable pattern name.
    pub name: String,
    /// Regular expression used to identify sensitive text.
    pub regex: regex::Regex,
    /// Replacement inserted for each match.
    pub replacement: String,
}

fn default_pii_patterns() -> Vec<PiiPattern> {
    vec![
        // Email addresses
        PiiPattern {
            name: "email".into(),
            regex: regex::Regex::new(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}").unwrap(),
            replacement: "[EMAIL_REDACTED]".into(),
        },
        // Phone numbers (simple)
        PiiPattern {
            name: "phone".into(),
            regex: regex::Regex::new(r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b").unwrap(),
            replacement: "[PHONE_REDACTED]".into(),
        },
        // Credit card (simple Luhn-like 13-19 digits)
        PiiPattern {
            name: "cc".into(),
            regex: regex::Regex::new(r"\b(?:\d{4}[-\s]?){3,4}\d{1,4}\b").unwrap(),
            replacement: "[CC_REDACTED]".into(),
        },
        // SSN
        PiiPattern {
            name: "ssn".into(),
            regex: regex::Regex::new(r"\b\d{3}-\d{2}-\d{4}\b").unwrap(),
            replacement: "[SSN_REDACTED]".into(),
        },
    ]
}

/// A sampled and redacted request.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SampledRequest {
    /// Request timestamp in Unix epoch milliseconds.
    pub timestamp_ms: u64,
    /// Prompt after PII redaction.
    pub prompt: String,
    /// Caller-defined request category.
    pub category: String,
}

/// In-memory sampler with PII redaction.
pub struct TrafficSampler {
    config: SamplerConfig,
    buffer: Vec<SampledRequest>,
    seen: HashSet<String>, // dedup by prompt hash
}

impl TrafficSampler {
    /// Create a sampler with the supplied configuration.
    pub fn new(config: SamplerConfig) -> Self {
        Self {
            config,
            buffer: Vec::new(),
            seen: HashSet::new(),
        }
    }

    /// Decide whether to sample this request and, if so, redact and store it.
    pub fn maybe_sample(
        &mut self,
        timestamp_ms: u64,
        prompt: &str,
        category: &str,
    ) -> Option<&SampledRequest> {
        if self.config.sample_rate <= 0.0 {
            return None;
        }
        // Deterministic sampling using prompt hash.
        let hash = blake3::hash(prompt.as_bytes()).to_hex().to_string();
        if self.seen.contains(&hash) {
            return None;
        }
        let sample_val = u64::from_str_radix(&hash[..16], 16).unwrap_or(0) as f64 / u64::MAX as f64;
        if sample_val > self.config.sample_rate {
            return None;
        }

        let redacted = self.redact(prompt);
        let req = SampledRequest {
            timestamp_ms,
            prompt: redacted,
            category: category.into(),
        };
        self.buffer.push(req);
        self.seen.insert(hash);

        // Flush if buffer is full.
        if self.buffer.len() >= self.config.max_buffer_size {
            self.flush();
        }

        self.buffer.last()
    }

    /// Apply all PII patterns to a prompt.
    fn redact(&self, prompt: &str) -> String {
        let mut out = prompt.to_string();
        for pattern in &self.config.pii_patterns {
            out = pattern
                .regex
                .replace_all(&out, &pattern.replacement)
                .to_string();
        }
        out
    }

    /// Clear the buffer and return all samples.
    pub fn flush(&mut self) -> Vec<SampledRequest> {
        std::mem::take(&mut self.buffer)
    }

    /// Current number of buffered samples.
    pub fn len(&self) -> usize {
        self.buffer.len()
    }

    /// Return whether the sample buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.buffer.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampler_redacts_email() {
        let config = SamplerConfig {
            sample_rate: 1.0, // sample everything
            max_buffer_size: 100,
            pii_patterns: default_pii_patterns(),
        };
        let mut sampler = TrafficSampler::new(config);
        sampler.maybe_sample(0, "contact me at alice@example.com please", "chat");
        let req = sampler.buffer.last().unwrap();
        assert!(!req.prompt.contains("alice@example.com"));
        assert!(req.prompt.contains("[EMAIL_REDACTED]"));
    }

    #[test]
    fn sampler_redacts_phone() {
        let config = SamplerConfig {
            sample_rate: 1.0,
            max_buffer_size: 100,
            pii_patterns: default_pii_patterns(),
        };
        let mut sampler = TrafficSampler::new(config);
        sampler.maybe_sample(0, "call 555-123-4567 now", "chat");
        let req = sampler.buffer.last().unwrap();
        assert!(req.prompt.contains("[PHONE_REDACTED]"));
    }

    #[test]
    fn sampler_respects_rate_zero() {
        let config = SamplerConfig {
            sample_rate: 0.0,
            max_buffer_size: 100,
            pii_patterns: default_pii_patterns(),
        };
        let mut sampler = TrafficSampler::new(config);
        assert!(sampler.maybe_sample(0, "hello", "chat").is_none());
        assert!(sampler.is_empty());
    }

    #[test]
    fn sampler_dedups_identical_prompts() {
        let config = SamplerConfig {
            sample_rate: 1.0,
            max_buffer_size: 100,
            pii_patterns: default_pii_patterns(),
        };
        let mut sampler = TrafficSampler::new(config);
        sampler.maybe_sample(0, "hello world", "chat");
        sampler.maybe_sample(1, "hello world", "chat");
        assert_eq!(sampler.len(), 1);
    }
}
