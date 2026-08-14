//! Evidence-derived runtime dispatch policy.
//!
//! Confidence telemetry compiles this artifact after applying correctness,
//! launch-contract, sample-stability, and speedup gates. The runtime consumes
//! only explicit `enable` decisions and otherwise keeps the validated baseline.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Current serialized runtime-policy schema.
pub const RUNTIME_POLICY_SCHEMA: &str = "smid.runtime-policy.v1";

/// One evidence-derived candidate-path decision.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PolicyCandidate {
    /// Promotion result after all acceptance gates.
    pub decision: PolicyDecision,
    /// Median of paired baseline/candidate timing ratios.
    pub paired_median_speedup: f64,
    /// Median absolute deviation of paired speedups, divided by their median.
    pub relative_mad: f64,
    /// Human-readable acceptance or rejection reason.
    pub reason: String,
}

/// Fail-closed candidate-path decision.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum PolicyDecision {
    /// Candidate cleared every gate and may be dispatched.
    Enable,
    /// Candidate was valid but did not clear the configured speedup gate.
    KeepBaseline,
    /// Candidate needs more or more stable paired samples.
    CollectMore,
    /// Candidate failed correctness, launch, schema, or completeness checks.
    Reject,
}

/// Immutable source confidence document selected for one GPU SKU.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PolicySource {
    /// GPU product label used by the campaign and runtime.
    pub gpu_sku: String,
    /// Orchestrator run identifier containing the source confidence document.
    pub run_id: String,
    /// UTC RFC 3339 capture timestamp.
    pub captured_at: String,
    /// Exact source revision exercised by the uploaded binary.
    pub git_sha: String,
}

/// Candidate decisions for one GPU SKU.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GpuRuntimePolicy {
    /// Decode topology → live request batch size → megakernel decision.
    pub decode_megakernel: BTreeMap<String, BTreeMap<u32, PolicyCandidate>>,
    /// Exact BF16 prefill K=32 versus the K=16 baseline.
    pub exact_prefill_k32: PolicyCandidate,
    /// Pair-loaded versus scalar BF16 decode GEMV.
    pub packed_bf16_gemv: PolicyCandidate,
    /// Indexed terminal-row greedy prefill versus full-logits transfer.
    pub indexed_greedy_prefill: PolicyCandidate,
    /// Maximum live request batch tier → evidence-selected long-K WMMA split.
    ///
    /// A tier applies to eligible non-singleton batches up to its key. This
    /// preserves the selected path while a scheduler batch drains below its
    /// initial size.
    ///
    /// This field is optional in schema v1 so policies published before the
    /// split-K kernel was introduced continue to deserialize fail-closed.
    #[serde(default)]
    pub split_k_wmma: BTreeMap<u32, SplitKPolicyCandidate>,
}

/// Evidence and launch factor for one split-K WMMA batch-size cell.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SplitKPolicyCandidate {
    /// Number of deterministic K partitions. The runtime accepts 2, 4, or 8.
    pub factor: u32,
    /// Promotion result for this exact batch/factor pair.
    pub candidate: PolicyCandidate,
}

/// Versioned, evidence-derived runtime dispatch policy.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RuntimePolicy {
    /// Serialization contract identifier.
    pub schema: String,
    /// Confidence campaign whose evidence produced the policy.
    pub campaign: String,
    /// UTC RFC 3339 generation timestamp.
    pub generated_at: String,
    /// Required paired speedup for an `enable` decision.
    pub min_speedup: f64,
    /// Latest immutable confidence input selected per GPU SKU.
    pub sources: Vec<PolicySource>,
    /// GPU SKU → independently gated runtime candidates.
    pub skus: BTreeMap<String, GpuRuntimePolicy>,
}

impl RuntimePolicy {
    /// Validate the version and structural invariants needed for fail-closed
    /// runtime dispatch.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema != RUNTIME_POLICY_SCHEMA {
            return Err(format!("unsupported runtime policy schema {}", self.schema));
        }
        if self.campaign.trim().is_empty() {
            return Err("runtime policy campaign is empty".into());
        }
        if !self.min_speedup.is_finite() || self.min_speedup <= 0.0 {
            return Err("runtime policy min_speedup must be finite and positive".into());
        }
        if self.sources.is_empty() || self.skus.is_empty() {
            return Err("runtime policy has no GPU evidence".into());
        }
        for source in &self.sources {
            if source.gpu_sku.trim().is_empty()
                || source.run_id.trim().is_empty()
                || source.captured_at.trim().is_empty()
                || source.git_sha.trim().is_empty()
            {
                return Err("runtime policy source metadata is incomplete".into());
            }
            if !self.skus.contains_key(&source.gpu_sku) {
                return Err(format!(
                    "runtime policy source GPU {} has no policy",
                    source.gpu_sku
                ));
            }
        }
        for (sku, policy) in &self.skus {
            if sku.trim().is_empty() || policy.decode_megakernel.is_empty() {
                return Err(format!("runtime policy GPU {sku:?} has no decode cells"));
            }
            for (topology, batches) in &policy.decode_megakernel {
                if topology.trim().is_empty() || batches.is_empty() || batches.contains_key(&0) {
                    return Err(format!(
                        "runtime policy GPU {sku} has invalid decode topology {topology:?}"
                    ));
                }
                for candidate in batches.values() {
                    validate_candidate(candidate)?;
                }
            }
            for candidate in [
                &policy.exact_prefill_k32,
                &policy.packed_bf16_gemv,
                &policy.indexed_greedy_prefill,
            ] {
                validate_candidate(candidate)?;
            }
            for (&batch_size, split_k) in &policy.split_k_wmma {
                if batch_size == 0 || !matches!(split_k.factor, 2 | 4 | 8) {
                    return Err(format!(
                        "runtime policy GPU {sku} has invalid split-K cell batch-{batch_size}/factor-{}",
                        split_k.factor
                    ));
                }
                validate_candidate(&split_k.candidate)?;
            }
        }
        Ok(())
    }
}

fn validate_candidate(candidate: &PolicyCandidate) -> Result<(), String> {
    if !candidate.paired_median_speedup.is_finite()
        || !candidate.relative_mad.is_finite()
        || candidate.paired_median_speedup < 0.0
        || candidate.relative_mad < 0.0
        || candidate.reason.trim().is_empty()
    {
        return Err("runtime policy candidate metrics are invalid".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(decision: PolicyDecision) -> PolicyCandidate {
        PolicyCandidate {
            decision,
            paired_median_speedup: 1.05,
            relative_mad: 0.01,
            reason: "stable".into(),
        }
    }

    fn sample_policy() -> RuntimePolicy {
        RuntimePolicy {
            schema: RUNTIME_POLICY_SCHEMA.into(),
            campaign: "megakernel-confidence".into(),
            generated_at: "2026-08-02T12:00:00Z".into(),
            min_speedup: 1.03,
            sources: vec![PolicySource {
                gpu_sku: "l4-24gb".into(),
                run_id: "run-l4".into(),
                captured_at: "2026-08-02T11:00:00Z".into(),
                git_sha: "abc123".into(),
            }],
            skus: BTreeMap::from([(
                "l4-24gb".into(),
                GpuRuntimePolicy {
                    decode_megakernel: BTreeMap::from([(
                        "llama-mistral-standard-rope-attention".into(),
                        BTreeMap::from([(1, candidate(PolicyDecision::Enable))]),
                    )]),
                    exact_prefill_k32: candidate(PolicyDecision::KeepBaseline),
                    packed_bf16_gemv: candidate(PolicyDecision::Enable),
                    indexed_greedy_prefill: candidate(PolicyDecision::Enable),
                    split_k_wmma: BTreeMap::from([(
                        8,
                        SplitKPolicyCandidate {
                            factor: 8,
                            candidate: candidate(PolicyDecision::Enable),
                        },
                    )]),
                },
            )]),
        }
    }

    #[test]
    fn policy_round_trips_and_validates() {
        let encoded = serde_json::to_vec(&sample_policy()).unwrap();
        let decoded: RuntimePolicy = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(decoded, sample_policy());
        assert_eq!(decoded.validate(), Ok(()));
    }

    #[test]
    fn policy_rejects_unknown_schema_and_non_finite_metrics() {
        let mut policy = sample_policy();
        policy.schema = "smid.runtime-policy.v2".into();
        assert!(policy.validate().unwrap_err().contains("schema"));

        let mut policy = sample_policy();
        policy
            .skus
            .get_mut("l4-24gb")
            .unwrap()
            .packed_bf16_gemv
            .relative_mad = f64::INFINITY;
        assert!(policy.validate().unwrap_err().contains("metrics"));
    }

    #[test]
    fn policy_accepts_legacy_documents_without_split_k() {
        let mut value = serde_json::to_value(sample_policy()).unwrap();
        value["skus"]["l4-24gb"]
            .as_object_mut()
            .unwrap()
            .remove("split_k_wmma");
        let decoded: RuntimePolicy = serde_json::from_value(value).unwrap();
        assert!(decoded.skus["l4-24gb"].split_k_wmma.is_empty());
        assert_eq!(decoded.validate(), Ok(()));
    }

    #[test]
    fn policy_rejects_invalid_split_k_factor() {
        let mut policy = sample_policy();
        policy
            .skus
            .get_mut("l4-24gb")
            .unwrap()
            .split_k_wmma
            .get_mut(&8)
            .unwrap()
            .factor = 3;
        assert!(policy.validate().unwrap_err().contains("split-K"));
    }
}
