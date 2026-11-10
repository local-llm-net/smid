//! Outcome shapes for a single job. The orchestrator returns one
//! `JobReport` per `CampaignJob`; the campaign report aggregates them.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

/// Coarse-grained outcome label. Mirrors [`smid_storage::telemetry::RunOutcome`]
/// so the orchestrator can convert in one direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobOutcome {
    /// Completed successfully.
    Success,
    /// Skipped because a cached result was found in object storage.
    DedupHit,
    /// vast.ai preempted before we finished.
    Preempted,
    /// Failed for a reason other than preemption.
    Failed,
    /// Per-job ceiling tripped — we aborted the run.
    CostCeilingTripped,
    /// Idle-timeout fired — we aborted the run.
    IdleTimeout,
}

/// One job's headline report. The orchestrator persists the full
/// `TelemetryRecord` separately; this is the smaller summary it returns
/// from `run_job` for in-process logic and tests.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobReport {
    /// Stable run id.
    pub run_id: String,
    /// Campaign tag.
    pub campaign: String,
    /// Job's GPU SKU.
    pub gpu_sku: String,
    /// Model.
    pub model: String,
    /// Workload.
    pub workload: String,
    /// Test layer (L0–L4).
    pub layer: crate::TestLayer,
    /// Component tags exercised.
    #[serde(default)]
    pub tags: Vec<String>,
    /// Outcome label.
    pub outcome: JobOutcome,
    /// Final spend in USD (estimated if invoice is not yet available).
    pub spend_usd: f64,
    /// Started timestamp.
    pub started_at: DateTime<Utc>,
    /// Finished timestamp.
    pub finished_at: DateTime<Utc>,
    /// vast.ai instance id, if one was provisioned.
    pub instance_id: Option<String>,
    /// Provider marketplace offer/contract selected for the instance.
    #[serde(default)]
    pub provider_offer_id: Option<String>,
    /// Optional failure-reason text.
    pub failure_reason: Option<String>,
}
