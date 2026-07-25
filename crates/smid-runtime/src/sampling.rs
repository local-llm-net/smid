//! Token sampling from LM-head logits.
//!
//! Greedy argmax (the historical behaviour) stays the default — same
//! input → same output. With temperature ≠ 0 the scheduler asks for a
//! sample. We apply the standard OpenAI-style pipeline:
//!
//! 1. Temperature scaling: `logits / temperature`.
//! 2. Top-k filter: drop everything below the k-th highest scaled
//!    logit.
//! 3. Top-p (nucleus) filter: after softmax, drop the tail until the
//!    cumulative probability of the kept set first reaches `top_p`.
//! 4. Renormalise + categorical sample with a per-request RNG.

use fastrand::Rng;

/// All sampling controls passed in via `ChatCompletionRequest`.
#[derive(Debug, Clone, Default)]
pub struct SamplingConfig {
    /// `0.0` (the default) → greedy argmax, ignore the rest.
    pub temperature: f32,
    /// Maximum number of highest-logit candidates to retain.
    pub top_k: Option<u32>,
    /// Nucleus probability mass to retain.
    pub top_p: Option<f32>,
    /// Optional deterministic random seed.
    pub seed: Option<u64>,
}

impl SamplingConfig {
    /// True when the caller wants real sampling (vs deterministic
    /// argmax). Anything with temperature > 0 trips this; top-k /
    /// top-p alone (with temp = 0) also implies sampling.
    pub fn is_sampling(&self) -> bool {
        self.temperature > 0.0 || self.top_k.is_some() || self.top_p.is_some()
    }
}

/// Greedy argmax over a logits vector. Returns the index with the
/// highest value; ties broken by smaller index.
pub fn greedy_argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best {
            best = v;
            best_idx = i;
        }
    }
    best_idx as u32
}

/// Sample a token id from `logits` under `cfg`. The caller is
/// expected to gate this behind `cfg.is_sampling()` — when false,
/// `greedy_argmax` is cheaper and matches the historical behaviour
/// exactly.
pub fn sample(logits: &[f32], cfg: &SamplingConfig, rng: &mut Rng) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    let temp = cfg.temperature.max(1e-6);

    // 1. Temperature-scaled logits.
    let mut scaled: Vec<f32> = logits.iter().map(|&v| v / temp).collect();

    // 2. Top-k filter: keep the k highest; everything else gets
    // `-inf` so softmax pushes it to zero probability.
    if let Some(k) = cfg.top_k {
        let k = (k as usize).min(scaled.len());
        if k > 0 && k < scaled.len() {
            let mut idx: Vec<usize> = (0..scaled.len()).collect();
            idx.sort_unstable_by(|&a, &b| {
                scaled[b]
                    .partial_cmp(&scaled[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let cutoff = scaled[idx[k - 1]];
            for v in scaled.iter_mut() {
                if *v < cutoff {
                    *v = f32::NEG_INFINITY;
                }
            }
        }
    }

    // 3. Numerically stable softmax over the (possibly top-k masked)
    // scaled logits.
    let max_v = scaled.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = scaled.iter().map(|&v| (v - max_v).exp()).collect();
    let sum: f32 = probs.iter().sum();
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for p in probs.iter_mut() {
            *p *= inv;
        }
    }

    // 4. Top-p (nucleus): keep the smallest set whose cumulative
    // probability first reaches `top_p`. Everything below the cut
    // line goes to zero, then renormalise.
    if let Some(p) = cfg.top_p {
        if p < 1.0 && p > 0.0 {
            let mut idx: Vec<usize> = (0..probs.len()).collect();
            idx.sort_unstable_by(|&a, &b| {
                probs[b]
                    .partial_cmp(&probs[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut cum = 0.0f32;
            let mut keep = std::collections::HashSet::new();
            for &i in &idx {
                keep.insert(i);
                cum += probs[i];
                if cum >= p {
                    break;
                }
            }
            for (i, pr) in probs.iter_mut().enumerate() {
                if !keep.contains(&i) {
                    *pr = 0.0;
                }
            }
            let s: f32 = probs.iter().sum();
            if s > 0.0 {
                let inv = 1.0 / s;
                for pr in probs.iter_mut() {
                    *pr *= inv;
                }
            }
        }
    }

    // 5. Categorical sample.
    let r = rng.f32();
    let mut cum = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        cum += p;
        if r <= cum {
            return i as u32;
        }
    }
    (probs.len() - 1) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_picks_highest() {
        let logits = vec![0.1, 0.5, 0.3, 0.7, 0.2];
        assert_eq!(greedy_argmax(&logits), 3);
    }

    #[test]
    fn sampling_with_zero_temp_falls_back_to_greedy_when_caller_gates() {
        // The sample() function itself clamps temp to a tiny eps so
        // the call doesn't NaN; correctness relies on the caller
        // choosing greedy_argmax when `is_sampling()` is false.
        let cfg = SamplingConfig::default();
        assert!(!cfg.is_sampling());
    }

    /// Deterministic: same seed + same logits → same token, every
    /// time. Underpins reproducible regression tests across releases.
    #[test]
    fn same_seed_same_token() {
        let logits = vec![0.5, 1.0, 0.5, 0.2, 0.8];
        let cfg = SamplingConfig {
            temperature: 1.0,
            top_k: None,
            top_p: None,
            seed: Some(42),
        };
        let mut rng_a = Rng::with_seed(42);
        let mut rng_b = Rng::with_seed(42);
        assert_eq!(
            sample(&logits, &cfg, &mut rng_a),
            sample(&logits, &cfg, &mut rng_b)
        );
    }

    /// `top_k = 1` is equivalent to greedy regardless of temperature
    /// — there's only one token left to sample. Cheap sanity check.
    #[test]
    fn top_k_one_is_greedy() {
        let logits = vec![0.5, 1.0, 0.5, 0.2, 0.8];
        let cfg = SamplingConfig {
            temperature: 0.7,
            top_k: Some(1),
            top_p: None,
            seed: Some(0),
        };
        let mut rng = Rng::with_seed(0);
        assert_eq!(sample(&logits, &cfg, &mut rng), greedy_argmax(&logits));
    }

    /// Low temperature concentrates mass on the argmax; with seed
    /// pinned the sample should equal the greedy choice for almost
    /// any RNG draw. Smoke test that the temperature lever does what
    /// we think it does.
    #[test]
    fn low_temperature_almost_certainly_picks_argmax() {
        let logits = vec![1.0, 5.0, 1.0];
        let cfg = SamplingConfig {
            temperature: 0.01,
            top_k: None,
            top_p: None,
            seed: Some(7),
        };
        let mut rng = Rng::with_seed(7);
        assert_eq!(sample(&logits, &cfg, &mut rng), 1);
    }
}
