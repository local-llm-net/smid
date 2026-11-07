//! Campaign YAML schema.
//!
//! A campaign is a matrix of (model × gpu × workload) cells, plus
//! per-campaign cost ceilings and cleanup policy.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::layer::TestLayer;

/// Release criteria applied to one workload's measured benchmark result.
///
/// Every configured field must pass. Minimums are inclusive; maximums are
/// inclusive ceilings. Metrics not listed here are recorded but do not affect
/// the job outcome.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BenchmarkAcceptance {
    /// Minimum measured Smid throughput, in tokens/second.
    pub min_throughput_tok_s: Option<f64>,
    /// Maximum p50 time-to-first-token, in milliseconds.
    pub max_ttft_p50_ms: Option<f64>,
    /// Minimum measured MMLU accuracy on the 0–100 scale.
    pub min_mmlu: Option<f64>,
    /// Maximum MMLU percentage-point drop versus the exact baseline.
    pub max_mmlu_drop_from_exact: Option<f64>,
    /// Minimum throughput ratio versus the primary baseline.
    pub min_speedup_vs_baseline: Option<f64>,
}

impl BenchmarkAcceptance {
    fn is_empty(&self) -> bool {
        self.min_throughput_tok_s.is_none()
            && self.max_ttft_p50_ms.is_none()
            && self.min_mmlu.is_none()
            && self.max_mmlu_drop_from_exact.is_none()
            && self.min_speedup_vs_baseline.is_none()
    }

    fn validate_config(&self, workload: &str) -> Result<()> {
        anyhow::ensure!(
            !self.is_empty(),
            "quality_gates.{workload} must configure at least one threshold"
        );
        validate_non_negative(workload, "min_throughput_tok_s", self.min_throughput_tok_s)?;
        validate_non_negative(workload, "max_ttft_p50_ms", self.max_ttft_p50_ms)?;
        validate_percentage(workload, "min_mmlu", self.min_mmlu)?;
        validate_percentage(
            workload,
            "max_mmlu_drop_from_exact",
            self.max_mmlu_drop_from_exact,
        )?;
        validate_non_negative(
            workload,
            "min_speedup_vs_baseline",
            self.min_speedup_vs_baseline,
        )
    }
}

fn validate_non_negative(workload: &str, field: &str, value: Option<f64>) -> Result<()> {
    if let Some(value) = value {
        anyhow::ensure!(
            value.is_finite() && value >= 0.0,
            "quality_gates.{workload}.{field} must be finite and non-negative"
        );
    }
    Ok(())
}

fn validate_percentage(workload: &str, field: &str, value: Option<f64>) -> Result<()> {
    if let Some(value) = value {
        anyhow::ensure!(
            value.is_finite() && (0.0..=100.0).contains(&value),
            "quality_gates.{workload}.{field} must be finite and in 0..=100"
        );
    }
    Ok(())
}

/// One execution plan. Loaded from `campaign.yaml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Campaign {
    /// Human-readable tag, e.g. `nightly-2026-05-21`.
    pub name: String,

    /// Models to test. Each is a HuggingFace repo or a local path.
    pub models: Vec<String>,
    /// GPU SKUs to test (`h100-sxm-80gb`, `h200-sxm-141gb`, `a100-sxm-80gb`).
    pub gpus: Vec<String>,
    /// Workloads to test (`chat-mixed`, `long-context-decode`, …).
    pub workloads: Vec<String>,
    /// Independent samples to execute for every matrix cell.
    ///
    /// Samples receive distinct dedup identities so a passing first sample
    /// cannot collapse a confidence batch into cached results.
    #[serde(default = "default_repetitions")]
    pub repetitions: u32,
    /// Optional per-workload release criteria.
    ///
    /// A measured run that misses any configured threshold is persisted as a
    /// failure with its real metrics and is not entered into the dedup index.
    #[serde(default)]
    pub quality_gates: BTreeMap<String, BenchmarkAcceptance>,

    /// Maximum spend per job, in USD. Per-job ceiling, overrideable per cell.
    #[serde(default = "default_max_cost_per_job_usd")]
    pub max_cost_per_job_usd: f64,
    /// Maximum spend for the whole campaign, in USD.
    #[serde(default = "default_max_cost_per_session_usd")]
    pub max_cost_per_session_usd: f64,
    /// Idle-timeout for the watchdog, in seconds.
    #[serde(default = "default_idle_timeout_s")]
    pub idle_timeout_s: u64,
    /// Wall-clock cap per job, in seconds. Defaults to 30 min.
    #[serde(default = "default_max_wall_s")]
    pub max_wall_s: u64,

    /// Select on-demand offers instead of interruptible bid offers.
    ///
    /// The historical field name says “allow,” but the provider does not
    /// silently retry across markets: `true` means on-demand and `false`
    /// means bid/spot.
    #[serde(default)]
    pub allow_on_demand: bool,
    /// Vast marketplace offers known to be unsuitable for this campaign.
    /// Persisting these IDs in the campaign keeps preflight and live
    /// provisioning aligned across autonomous retries and fresh sessions.
    #[serde(default)]
    pub excluded_offer_ids: Vec<i64>,
    /// Object-store region tag (e.g. `fsn1`). Reported in telemetry.
    #[serde(default = "default_region")]
    pub region: String,
    /// Optional S3-compatible bucket for campaign inputs and outputs.
    ///
    /// The live orchestrator selects this bucket instead of `SMID_STORAGE_BUCKET` and
    /// verifies the binary/model inputs exist before calling the provider.
    #[serde(default)]
    pub bucket: Option<String>,
    /// Existing Vast.ai persistent volume to attach at `/workspace`.
    ///
    /// Volumes are never created or deleted by the orchestrator. The provider
    /// resolves the volume's physical machine and restricts offer search to
    /// that machine before provisioning.
    #[serde(default)]
    pub volume_id: Option<String>,

    /// Layers to run for every cell. Defaults to L4 for backward compat.
    /// Order is preserved in the expanded job list.
    #[serde(default = "default_layers")]
    pub layers: Vec<TestLayer>,
    /// Component tags carried on every job in this campaign. Empty = no
    /// filter. The orchestrator can additionally narrow with
    /// `--only-tags`.
    #[serde(default)]
    pub component_tags: Vec<String>,
    /// Object-store key for the smid binary the onstart should curl.
    /// Produced by `smid storage upload-binary`. `None` is allowed only
    /// for the legacy object store-roundtrip onstart used during wire-up.
    #[serde(default)]
    pub smid_binary_key: Option<String>,
    /// Git commit that produced `smid_binary_key`.
    ///
    /// Live campaigns should pin this alongside the content-addressed binary
    /// so control-plane commits made after artifact publication cannot be
    /// misreported as the code that ran on the GPU.
    #[serde(default)]
    pub smid_git_sha: Option<String>,
    /// Optional object-store key for a compiled `.smid` model binary.
    /// Single-model L3+ campaigns may use this backward-compatible field;
    /// multi-model campaigns must use `smid_model_keys`.
    #[serde(default)]
    pub smid_model_key: Option<String>,
    /// Per-model object-store keys for compiled `.smid` model binaries.
    ///
    /// Every model in a multi-model L3/L4 campaign must have an exact entry,
    /// preventing a matrix from running distinct model labels against one
    /// shared artifact. L0-L2 campaigns may omit model artifacts entirely.
    #[serde(default)]
    pub smid_model_keys: BTreeMap<String, String>,
    /// Per-GPU immutable runtime-policy artifacts.
    ///
    /// Policies are architecture evidence: a policy compiled from L4 results
    /// must never be applied to H100 by accident. The onstart resolves only
    /// the exact entry matching the concrete job's `gpu_sku`.
    #[serde(default)]
    pub runtime_policy_keys: BTreeMap<String, String>,
    /// Docker image the onstart runs inside. Defaults to
    /// `python:3.11-slim` (fine for L0); L1+ campaigns set it to
    /// `nvidia/cuda:12.6.0-devel-ubuntu22.04` (or similar).
    #[serde(default)]
    pub container_image: Option<String>,

    /// Extra `KEY=VALUE` env vars to export before the smid
    /// command runs. Used for runtime opt-in flags like
    /// `SMID_BF16_MATMUL=1`. Values are passed through verbatim;
    /// the orchestrator does no shell-quoting beyond what bash's
    /// `export` does, so don't put unescaped spaces or quotes in
    /// the value.
    #[serde(default)]
    pub runtime_env: Vec<String>,
}

fn default_layers() -> Vec<TestLayer> {
    vec![TestLayer::L4]
}

fn default_max_cost_per_job_usd() -> f64 {
    1.0
}
fn default_repetitions() -> u32 {
    1
}
fn default_max_cost_per_session_usd() -> f64 {
    20.0
}
fn default_idle_timeout_s() -> u64 {
    300
}
fn default_max_wall_s() -> u64 {
    1800
}
fn default_region() -> String {
    "fsn1".into()
}

impl Campaign {
    /// Parse a YAML document.
    pub fn from_yaml(yaml: &str) -> Result<Self> {
        let campaign: Self = serde_yaml::from_str(yaml)?;
        if let Some(sha) = campaign.smid_git_sha.as_deref() {
            anyhow::ensure!(
                (7..=40).contains(&sha.len()) && sha.bytes().all(|byte| byte.is_ascii_hexdigit()),
                "smid_git_sha must be a 7-40 character hexadecimal git commit"
            );
        }
        anyhow::ensure!(
            campaign.excluded_offer_ids.iter().all(|id| *id > 0),
            "excluded_offer_ids must contain only positive Vast offer IDs"
        );
        anyhow::ensure!(
            (1..=32).contains(&campaign.repetitions),
            "repetitions must be in 1..=32"
        );
        let unique_excluded = campaign
            .excluded_offer_ids
            .iter()
            .copied()
            .collect::<std::collections::HashSet<_>>();
        anyhow::ensure!(
            unique_excluded.len() == campaign.excluded_offer_ids.len(),
            "excluded_offer_ids must not contain duplicates"
        );
        for (workload, gate) in &campaign.quality_gates {
            anyhow::ensure!(
                campaign
                    .workloads
                    .iter()
                    .any(|candidate| candidate == workload),
                "quality_gates contains unknown workload '{workload}'"
            );
            gate.validate_config(workload)?;
        }
        for model in campaign.smid_model_keys.keys() {
            anyhow::ensure!(
                campaign.models.iter().any(|candidate| candidate == model),
                "smid_model_keys contains unknown model '{model}'"
            );
        }
        for gpu in campaign.runtime_policy_keys.keys() {
            anyhow::ensure!(
                campaign.gpus.iter().any(|candidate| candidate == gpu),
                "runtime_policy_keys contains unknown GPU '{gpu}'"
            );
        }
        let model_artifacts_required = campaign
            .layers
            .iter()
            .any(|layer| matches!(layer, TestLayer::L3 | TestLayer::L4));
        if model_artifacts_required && campaign.models.len() > 1 {
            anyhow::ensure!(
                campaign.smid_model_key.is_none(),
                "multi-model L3/L4 campaigns must use smid_model_keys; the singular smid_model_key is ambiguous"
            );
            for model in &campaign.models {
                anyhow::ensure!(
                    campaign.smid_model_keys.contains_key(model),
                    "multi-model L3/L4 campaign is missing smid_model_keys entry for '{model}'"
                );
            }
        }
        Ok(campaign)
    }

    /// Resolve the immutable compiled artifact for a model matrix cell.
    ///
    /// The singular legacy key is deliberately available only when the
    /// campaign contains one model. Multi-model callers must resolve through
    /// the exact per-model map.
    pub fn model_key_for(&self, model: &str) -> Option<&str> {
        self.smid_model_keys
            .get(model)
            .map(String::as_str)
            .or_else(|| {
                (self.models.len() == 1)
                    .then_some(self.smid_model_key.as_deref())
                    .flatten()
            })
    }

    /// Resolve the immutable evidence policy for one exact GPU SKU.
    pub fn runtime_policy_key_for(&self, gpu_sku: &str) -> Option<&str> {
        self.runtime_policy_keys.get(gpu_sku).map(String::as_str)
    }

    /// Expand the matrix into individual jobs. One job per
    /// `(model × gpu × workload × layer × repetition)` cell.
    pub fn jobs(&self) -> Vec<CampaignJob> {
        let mut out = Vec::new();
        for model in &self.models {
            for gpu in &self.gpus {
                for workload in &self.workloads {
                    for layer in &self.layers {
                        for sample_index in 0..self.repetitions {
                            // Cheaper layers get the smaller per-layer budget.
                            let max_cost = self.max_cost_per_job_usd.min(layer.budget_usd());
                            let max_wall = self.max_wall_s.min(layer.wall_s());
                            out.push(CampaignJob {
                                campaign: self.name.clone(),
                                model: model.clone(),
                                gpu_sku: gpu.clone(),
                                workload: workload.clone(),
                                layer: *layer,
                                sample_index,
                                tags: self.component_tags.clone(),
                                acceptance: self.quality_gates.get(workload).cloned(),
                                max_cost_usd: max_cost,
                                max_wall_s: max_wall,
                                idle_timeout_s: self.idle_timeout_s,
                                allow_on_demand: self.allow_on_demand,
                            });
                        }
                    }
                }
            }
        }
        out
    }

    /// Default ceilings for this campaign.
    pub fn ceilings(&self) -> crate::CostCeilings {
        crate::CostCeilings {
            per_job_usd: self.max_cost_per_job_usd,
            per_session_usd: self.max_cost_per_session_usd,
        }
    }
}

/// One concrete job: a single (model, gpu, workload, layer) cell.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CampaignJob {
    /// Owning campaign tag.
    pub campaign: String,
    /// Model identifier.
    pub model: String,
    /// GPU SKU.
    pub gpu_sku: String,
    /// Workload name.
    pub workload: String,
    /// Test layer (L0–L4).
    pub layer: TestLayer,
    /// Zero-based independent sample number within the matrix cell.
    #[serde(default)]
    pub sample_index: u32,
    /// Component tags this job exercises. Used by `--only-tags`
    /// filtering and by the triage dashboard.
    #[serde(default)]
    pub tags: Vec<String>,
    /// Optional benchmark thresholds that this concrete workload must meet.
    #[serde(default)]
    pub acceptance: Option<BenchmarkAcceptance>,
    /// Per-job cost ceiling, USD.
    pub max_cost_usd: f64,
    /// Wall-clock cap, seconds.
    pub max_wall_s: u64,
    /// Idle-timeout, seconds.
    pub idle_timeout_s: u64,
    /// Select on-demand instead of bid/spot capacity.
    pub allow_on_demand: bool,
}

impl CampaignJob {
    /// True iff this job carries at least one of `wanted` (or `wanted` is empty).
    pub fn matches_tags(&self, wanted: &[String]) -> bool {
        crate::layer::matches_any(&self.tags, wanted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_minimal_yaml() {
        let yaml = r#"
name: smoke
models: ["llama-3.1-8b"]
gpus: ["h100-sxm-80gb"]
workloads: ["chat-mixed"]
"#;
        let c = Campaign::from_yaml(yaml).unwrap();
        assert_eq!(c.name, "smoke");
        assert_eq!(c.max_cost_per_job_usd, 1.0);
        assert_eq!(c.max_cost_per_session_usd, 20.0);
        assert_eq!(c.idle_timeout_s, 300);
        assert_eq!(c.repetitions, 1);
        assert_eq!(c.region, "fsn1");
        assert!(!c.allow_on_demand);
        assert!(c.excluded_offer_ids.is_empty());
        assert!(c.smid_git_sha.is_none());
        assert!(c.quality_gates.is_empty());
    }

    #[test]
    fn validates_persisted_vast_offer_exclusions() {
        let yaml = r#"
name: quarantined-offers
models: ["m"]
gpus: ["l4-24gb"]
workloads: ["w"]
excluded_offer_ids: [46906142, 45699395]
"#;
        let campaign = Campaign::from_yaml(yaml).unwrap();
        assert_eq!(campaign.excluded_offer_ids, vec![46906142, 45699395]);

        for invalid in [
            yaml.replace("46906142, 45699395", "0"),
            yaml.replace("46906142, 45699395", "-1"),
        ] {
            let error = Campaign::from_yaml(&invalid).unwrap_err().to_string();
            assert!(error.contains("only positive Vast offer IDs"), "{error}");
        }

        let duplicate = yaml.replace("46906142, 45699395", "46906142, 46906142");
        let error = Campaign::from_yaml(&duplicate).unwrap_err().to_string();
        assert!(error.contains("must not contain duplicates"), "{error}");
    }

    #[test]
    fn validates_pinned_binary_git_sha() {
        let valid = r#"
name: pinned
models: ["m"]
gpus: ["g"]
workloads: ["w"]
smid_git_sha: "b63be5d"
"#;
        assert_eq!(
            Campaign::from_yaml(valid).unwrap().smid_git_sha.as_deref(),
            Some("b63be5d")
        );

        let invalid = valid.replace("b63be5d", "not-a-commit");
        let err = Campaign::from_yaml(&invalid).unwrap_err().to_string();
        assert!(err.contains("smid_git_sha must be"));
    }

    #[test]
    fn matrix_expands() {
        let yaml = r#"
name: x
models: ["a", "b"]
gpus: ["h100", "h200"]
workloads: ["chat", "long"]
layers: ["L2"]
"#;
        let c = Campaign::from_yaml(yaml).unwrap();
        let jobs = c.jobs();
        // 2 models × 2 gpus × 2 workloads × 1 layer = 8
        assert_eq!(jobs.len(), 2 * 2 * 2);
        assert!(jobs
            .iter()
            .any(|j| j.model == "a" && j.gpu_sku == "h100" && j.workload == "chat"));
        assert!(jobs
            .iter()
            .any(|j| j.model == "b" && j.gpu_sku == "h200" && j.workload == "long"));
        assert!(jobs.iter().all(|j| j.layer == TestLayer::L2));
        assert!(jobs.iter().all(|j| j.acceptance.is_none()));
    }

    #[test]
    fn runtime_policies_resolve_only_for_declared_gpu_skus() {
        let yaml = r#"
name: policy
models: ["n/a"]
gpus: ["l4-24gb", "h100-sxm-80gb"]
workloads: ["confidence"]
layers: ["L2"]
runtime_policy_keys:
  l4-24gb: "artifacts/runtime-policy/aa/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
"#;
        let campaign = Campaign::from_yaml(yaml).unwrap();
        assert_eq!(
            campaign.runtime_policy_key_for("l4-24gb"),
            Some(
                "artifacts/runtime-policy/aa/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
            )
        );
        assert_eq!(campaign.runtime_policy_key_for("h100-sxm-80gb"), None);

        let invalid = yaml.replace("  l4-24gb:", "  a100-unknown:");
        let error = Campaign::from_yaml(&invalid).unwrap_err().to_string();
        assert!(error.contains("runtime_policy_keys contains unknown GPU"));
    }

    #[test]
    fn multi_model_release_campaign_requires_exact_artifact_map() {
        let yaml = r#"
name: families
models: ["meta/llama", "qwen/qwen"]
gpus: ["h100"]
workloads: ["chat-mixed"]
layers: ["L4"]
smid_model_keys:
  meta/llama: "artifacts/model-weights/aa/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
  qwen/qwen: "artifacts/model-weights/bb/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
"#;
        let campaign = Campaign::from_yaml(yaml).unwrap();
        assert!(campaign.smid_model_key.is_none());
        assert_eq!(
            campaign.model_key_for("meta/llama"),
            Some(
                "artifacts/model-weights/aa/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
            )
        );
        assert_eq!(
            campaign.model_key_for("qwen/qwen"),
            Some(
                "artifacts/model-weights/bb/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
            )
        );

        let missing = yaml.replace(
            "  qwen/qwen: \"artifacts/model-weights/bb/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\"\n",
            "",
        );
        let error = Campaign::from_yaml(&missing).unwrap_err().to_string();
        assert!(error.contains("missing smid_model_keys entry for 'qwen/qwen'"));

        let ambiguous = yaml.replace(
            "smid_model_keys:",
            "smid_model_key: \"artifacts/model-weights/cc/cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc\"\nsmid_model_keys:",
        );
        let error = Campaign::from_yaml(&ambiguous).unwrap_err().to_string();
        assert!(error.contains("singular smid_model_key is ambiguous"));
    }

    #[test]
    fn singular_model_artifact_remains_backward_compatible() {
        let yaml = r#"
name: one
models: ["qwen/qwen"]
gpus: ["h100"]
workloads: ["chat-mixed"]
layers: ["L4"]
smid_model_key: "artifacts/model-weights/aa/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
"#;
        let campaign = Campaign::from_yaml(yaml).unwrap();
        assert_eq!(
            campaign.model_key_for("qwen/qwen"),
            campaign.smid_model_key.as_deref()
        );
    }

    #[test]
    fn layers_multiply_jobs() {
        let yaml = r#"
name: x
models: ["a"]
gpus: ["h100"]
workloads: ["chat"]
layers: ["L0", "L1", "L2"]
component_tags: ["kernel:matmul-naive", "engine:run_module"]
"#;
        let c = Campaign::from_yaml(yaml).unwrap();
        let jobs = c.jobs();
        assert_eq!(jobs.len(), 3);
        let layers: Vec<TestLayer> = jobs.iter().map(|j| j.layer).collect();
        assert_eq!(layers, vec![TestLayer::L0, TestLayer::L1, TestLayer::L2]);
        // Tags carried verbatim.
        assert!(jobs[0].tags.iter().any(|t| t == "kernel:matmul-naive"));
    }

    #[test]
    fn per_layer_budget_caps_job_ceiling() {
        let yaml = r#"
name: x
models: ["a"]
gpus: ["h100"]
workloads: ["chat"]
layers: ["L0", "L4"]
max_cost_per_job_usd: 50.0
"#;
        let c = Campaign::from_yaml(yaml).unwrap();
        let jobs = c.jobs();
        // L0 budget < 50, so the L0 job clamps to L0's budget.
        let l0 = jobs.iter().find(|j| j.layer == TestLayer::L0).unwrap();
        assert!(l0.max_cost_usd <= TestLayer::L0.budget_usd() + f64::EPSILON);
        // L4 budget (10) < 50, so the L4 job clamps to L4's budget.
        let l4 = jobs.iter().find(|j| j.layer == TestLayer::L4).unwrap();
        assert!(l4.max_cost_usd <= TestLayer::L4.budget_usd() + f64::EPSILON);
    }

    #[test]
    fn repetitions_expand_each_cell_with_stable_sample_indices() {
        let yaml = r#"
name: confidence
models: ["a"]
gpus: ["l4"]
workloads: ["decode"]
layers: ["L4"]
repetitions: 3
"#;
        let campaign = Campaign::from_yaml(yaml).unwrap();
        let jobs = campaign.jobs();
        assert_eq!(jobs.len(), 3);
        assert_eq!(
            jobs.iter().map(|job| job.sample_index).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
    }

    #[test]
    fn rejects_zero_or_unbounded_repetitions() {
        for repetitions in [0, 33] {
            let yaml = format!(
                "name: bad\nmodels: [m]\ngpus: [g]\nworkloads: [w]\nrepetitions: {repetitions}\n"
            );
            assert!(Campaign::from_yaml(&yaml)
                .unwrap_err()
                .to_string()
                .contains("repetitions"));
        }
    }

    #[test]
    fn matches_tags_filter() {
        let job = CampaignJob {
            campaign: "c".into(),
            model: "m".into(),
            gpu_sku: "g".into(),
            workload: "w".into(),
            layer: TestLayer::L1,
            sample_index: 0,
            tags: vec!["kernel:matmul-naive".into(), "engine:run_module".into()],
            acceptance: None,
            max_cost_usd: 0.5,
            max_wall_s: 60,
            idle_timeout_s: 30,
            allow_on_demand: false,
        };
        assert!(job.matches_tags(&[]));
        assert!(job.matches_tags(&["kernel:matmul-naive".into()]));
        assert!(!job.matches_tags(&["kernel:rope".into()]));
    }

    #[test]
    fn ceiling_override_round_trip() {
        let yaml = r#"
name: tight
models: ["m"]
gpus: ["g"]
workloads: ["w"]
max_cost_per_job_usd: 0.25
max_cost_per_session_usd: 5.0
idle_timeout_s: 120
max_wall_s: 900
allow_on_demand: true
region: hel1
volume_id: "12345"
"#;
        let c = Campaign::from_yaml(yaml).unwrap();
        assert_eq!(c.max_cost_per_job_usd, 0.25);
        assert_eq!(c.max_cost_per_session_usd, 5.0);
        assert_eq!(c.idle_timeout_s, 120);
        assert_eq!(c.max_wall_s, 900);
        assert!(c.allow_on_demand);
        assert_eq!(c.region, "hel1");
        assert_eq!(c.volume_id.as_deref(), Some("12345"));
        let job = &c.jobs()[0];
        assert_eq!(job.max_cost_usd, 0.25);
        assert!(job.allow_on_demand);
    }

    #[test]
    fn quality_gates_follow_the_matching_workload() {
        let yaml = r#"
name: gated
models: ["m"]
gpus: ["h100"]
workloads: ["chat-mixed", "long-context-decode"]
quality_gates:
  chat-mixed:
    min_speedup_vs_baseline: 1.7
    max_mmlu_drop_from_exact: 0.1
  long-context-decode:
    min_speedup_vs_baseline: 2.0
"#;
        let campaign = Campaign::from_yaml(yaml).unwrap();
        let jobs = campaign.jobs();
        let chat = jobs
            .iter()
            .find(|job| job.workload == "chat-mixed")
            .unwrap();
        let long = jobs
            .iter()
            .find(|job| job.workload == "long-context-decode")
            .unwrap();

        let chat_gate = chat.acceptance.as_ref().unwrap();
        assert_eq!(chat_gate.min_speedup_vs_baseline, Some(1.7));
        assert_eq!(chat_gate.max_mmlu_drop_from_exact, Some(0.1));
        assert_eq!(
            long.acceptance.as_ref().unwrap().min_speedup_vs_baseline,
            Some(2.0)
        );
    }

    #[test]
    fn quality_gate_rejects_typos_unknown_workloads_and_invalid_values() {
        let base = r#"
name: gated
models: ["m"]
gpus: ["h100"]
workloads: ["chat-mixed"]
quality_gates:
  chat-mixed:
    min_speedup_vs_baseline: 1.7
"#;

        let typo = base.replace("min_speedup_vs_baseline", "minimum_speedup_vs_baseline");
        assert!(Campaign::from_yaml(&typo)
            .unwrap_err()
            .to_string()
            .contains("unknown field"));

        let unknown = base.replace("  chat-mixed:\n", "  long-context-decode:\n");
        assert!(Campaign::from_yaml(&unknown)
            .unwrap_err()
            .to_string()
            .contains("unknown workload"));

        let invalid = base.replace("1.7", "-1.0");
        assert!(Campaign::from_yaml(&invalid)
            .unwrap_err()
            .to_string()
            .contains("finite and non-negative"));

        let empty = base.replace("    min_speedup_vs_baseline: 1.7\n", "");
        assert!(Campaign::from_yaml(&empty)
            .unwrap_err()
            .to_string()
            .contains("at least one threshold"));
    }
}
