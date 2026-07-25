//! Campaign YAML schema.
//!
//! A campaign is a matrix of (model × gpu × workload) cells, plus
//! per-campaign cost ceilings and cleanup policy.

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::layer::TestLayer;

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
    /// Object-store region tag (e.g. `fsn1`). Reported in telemetry.
    #[serde(default = "default_region")]
    pub region: String,
    /// Optional S3-compatible bucket for campaign inputs and outputs.
    ///
    /// The live orchestrator selects this bucket instead of `S3_BUCKET` and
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
    /// for the legacy B2-roundtrip onstart used during wire-up.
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
    /// L3+ campaigns (serve / bench) need it; L0–L2 ignore it.
    #[serde(default)]
    pub smid_model_key: Option<String>,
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
        Ok(campaign)
    }

    /// Expand the matrix into individual jobs. One job per
    /// `(model × gpu × workload × layer)` cell.
    pub fn jobs(&self) -> Vec<CampaignJob> {
        let mut out = Vec::new();
        for model in &self.models {
            for gpu in &self.gpus {
                for workload in &self.workloads {
                    for layer in &self.layers {
                        // Cheaper layers get the smaller per-layer budget.
                        let max_cost = self.max_cost_per_job_usd.min(layer.budget_usd());
                        let max_wall = self.max_wall_s.min(layer.wall_s());
                        out.push(CampaignJob {
                            campaign: self.name.clone(),
                            model: model.clone(),
                            gpu_sku: gpu.clone(),
                            workload: workload.clone(),
                            layer: *layer,
                            tags: self.component_tags.clone(),
                            max_cost_usd: max_cost,
                            max_wall_s: max_wall,
                            idle_timeout_s: self.idle_timeout_s,
                            allow_on_demand: self.allow_on_demand,
                        });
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
    /// Component tags this job exercises. Used by `--only-tags`
    /// filtering and by the triage dashboard.
    #[serde(default)]
    pub tags: Vec<String>,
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
        assert_eq!(c.region, "fsn1");
        assert!(!c.allow_on_demand);
        assert!(c.smid_git_sha.is_none());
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
"#;
        let c = Campaign::from_yaml(yaml).unwrap();
        let jobs = c.jobs();
        // 2 models × 2 gpus × 2 workloads × default 1 layer (L4) = 8
        assert_eq!(jobs.len(), 2 * 2 * 2);
        assert!(jobs
            .iter()
            .any(|j| j.model == "a" && j.gpu_sku == "h100" && j.workload == "chat"));
        assert!(jobs
            .iter()
            .any(|j| j.model == "b" && j.gpu_sku == "h200" && j.workload == "long"));
        // Default layer is L4.
        assert!(jobs.iter().all(|j| j.layer == TestLayer::L4));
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
    fn matches_tags_filter() {
        let job = CampaignJob {
            campaign: "c".into(),
            model: "m".into(),
            gpu_sku: "g".into(),
            workload: "w".into(),
            layer: TestLayer::L1,
            tags: vec!["kernel:matmul-naive".into(), "engine:run_module".into()],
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
}
