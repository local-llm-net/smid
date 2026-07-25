//! Per-run telemetry records.
//!
//! Designed so an aggregator can read the JSON, slice by GPU SKU, model,
//! or git sha, and compute the dashboard. Field names are stable: changes
//! must be additive so old records remain parseable.

use anyhow::Result;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::backend::ObjectStore;
use crate::paths;

fn default_layer() -> String {
    "L4".into()
}

/// One end-to-end run on one instance.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetryRecord {
    /// Stable run identifier (`uuid::Uuid::new_v4()`).
    pub run_id: String,
    /// Human-readable campaign tag.
    pub campaign: String,

    /// vast.ai instance id (string so non-numeric ids survive).
    pub instance_id: String,
    /// GPU SKU, e.g. `h100-sxm-80gb`.
    pub gpu_sku: String,
    /// Model identifier, e.g. `meta-llama/Llama-3.1-8B-Instruct`.
    pub model: String,
    /// Workload name (`chat-mixed`, `long-context-decode`, …).
    pub workload: String,
    /// Test layer label (`L0`–`L4`).
    #[serde(default = "default_layer")]
    pub layer: String,
    /// Component tags exercised. Empty for legacy records.
    #[serde(default)]
    pub tags: Vec<String>,
    /// Hex blake3 of (smid_binary, gpu_sku, workload, git_sha) — the dedup key.
    pub job_hash: String,
    /// smid commit sha at the time of the run.
    pub smid_git_sha: String,

    /// Wall-clock timestamps.
    pub started_at: DateTime<Utc>,
    /// `None` if the run is still in progress.
    pub finished_at: Option<DateTime<Utc>>,

    /// Time spent waiting for vast.ai to provision the instance.
    pub provision_wait_s: f64,
    /// Time pulling the container image.
    pub image_pull_s: f64,
    /// Time fetching model weights to `/persistent/hf_cache` (0 on cache hit).
    pub hf_download_s: f64,
    /// Time spent compiling kernels.
    pub compile_s: f64,
    /// Time on warm-up forward passes.
    pub warmup_s: f64,
    /// Time spent on the measured benchmark.
    pub bench_s: f64,
    /// Time the instance was up but doing nothing chargeable.
    pub idle_s: f64,

    /// p50 GPU SM utilisation across the measured window.
    pub gpu_util_p50: f32,
    /// p99 GPU SM utilisation.
    pub gpu_util_p99: f32,
    /// p50 HBM bandwidth utilisation.
    pub hbm_util_p50: f32,
    /// p99 HBM bandwidth utilisation.
    pub hbm_util_p99: f32,

    /// Throughput in tokens/sec (smid-side).
    pub throughput_tok_s: f64,
    /// Time-to-first-token p50, milliseconds.
    pub ttft_p50_ms: f64,
    /// MMLU accuracy 0–100.
    pub mmlu: f64,
    /// MMLU drop versus the exact-fp16 reference (positive = degradation).
    pub mmlu_drop_from_exact: f64,
    /// Throughput ratio versus the primary baseline.
    pub speedup_vs_baseline: f64,

    /// Total instance cost in USD for this run.
    pub total_cost_usd: f64,
    /// Cost per successful test (cost / number of passing checks).
    pub cost_per_successful_test_usd: f64,

    /// True if vast.ai preempted this instance mid-run.
    pub preempted: bool,
    /// Final outcome.
    pub outcome: RunOutcome,
    /// Optional human-readable failure note.
    pub failure_reason: Option<String>,
}

/// How the run ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunOutcome {
    /// Completed successfully.
    Success,
    /// Skipped because of a dedup cache hit (no instance provisioned).
    DedupHit,
    /// vast.ai preempted before finish.
    Preempted,
    /// Failed for a reason other than preemption.
    Failed,
    /// Cost ceiling tripped — run was aborted.
    CostCeilingTripped,
    /// Idle-timeout watchdog terminated the instance.
    IdleTimeout,
}

impl TelemetryRecord {
    /// Total wall-clock time the instance was alive (provision + image +
    /// download + compile + warm-up + bench + idle).
    pub fn alive_s(&self) -> f64 {
        self.provision_wait_s
            + self.image_pull_s
            + self.hf_download_s
            + self.compile_s
            + self.warmup_s
            + self.bench_s
            + self.idle_s
    }

    /// Effective $/hour for this run (cost divided by wall-clock hours).
    pub fn effective_dollars_per_hour(&self) -> f64 {
        let h = self.alive_s() / 3600.0;
        if h > 0.0 {
            self.total_cost_usd / h
        } else {
            0.0
        }
    }
}

/// Helper that writes telemetry JSON to the object store.
pub struct TelemetryStore<S: ObjectStore> {
    store: S,
}

impl<S: ObjectStore> TelemetryStore<S> {
    /// Wrap an object-store backend.
    pub fn new(store: S) -> Self {
        Self { store }
    }

    /// Write a telemetry record at `runs/{run_id}/telemetry.json`.
    pub async fn put(&self, record: &TelemetryRecord) -> Result<()> {
        let bytes = serde_json::to_vec_pretty(record)?;
        self.store
            .put(&paths::telemetry_key(&record.run_id), bytes)
            .await
    }

    /// Read back a record by run id.
    pub async fn get(&self, run_id: &str) -> Result<Option<TelemetryRecord>> {
        match self.store.get(&paths::telemetry_key(run_id)).await? {
            Some(bytes) => Ok(Some(serde_json::from_slice(&bytes)?)),
            None => Ok(None),
        }
    }

    /// List run ids by scanning the `runs/` prefix.
    pub async fn list_run_ids(&self) -> Result<Vec<String>> {
        let keys = self.store.list("runs/").await?;
        let mut ids: Vec<String> = keys
            .into_iter()
            .filter_map(|k| {
                k.strip_prefix("runs/")
                    .and_then(|s| s.split_once('/'))
                    .map(|(id, _rest)| id.to_string())
            })
            .collect();
        ids.sort();
        ids.dedup();
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::InMemoryObjectStore;

    fn sample() -> TelemetryRecord {
        TelemetryRecord {
            run_id: "r1".into(),
            campaign: "nightly".into(),
            instance_id: "vast-7".into(),
            gpu_sku: "h100-sxm-80gb".into(),
            model: "llama-3.1-8b".into(),
            workload: "chat-mixed".into(),
            layer: "L4".into(),
            tags: vec!["bench:harness".into()],
            job_hash: "abc".into(),
            smid_git_sha: "deadbeef".into(),
            started_at: Utc::now(),
            finished_at: Some(Utc::now()),
            provision_wait_s: 60.0,
            image_pull_s: 30.0,
            hf_download_s: 0.0,
            compile_s: 12.0,
            warmup_s: 5.0,
            bench_s: 90.0,
            idle_s: 3.0,
            gpu_util_p50: 0.62,
            gpu_util_p99: 0.91,
            hbm_util_p50: 0.74,
            hbm_util_p99: 0.95,
            throughput_tok_s: 1840.0,
            ttft_p50_ms: 18.0,
            mmlu: 68.4,
            mmlu_drop_from_exact: 0.0,
            speedup_vs_baseline: 1.8,
            total_cost_usd: 0.42,
            cost_per_successful_test_usd: 0.042,
            preempted: false,
            outcome: RunOutcome::Success,
            failure_reason: None,
        }
    }

    #[test]
    fn alive_and_effective_rate() {
        let r = sample();
        assert!((r.alive_s() - 200.0).abs() < 1e-6);
        let rate = r.effective_dollars_per_hour();
        assert!(rate > 7.0 && rate < 9.0, "rate={rate}");
    }

    #[tokio::test]
    async fn telemetry_store_roundtrip() {
        let store = TelemetryStore::new(InMemoryObjectStore::new());
        let r = sample();
        store.put(&r).await.unwrap();
        let back = store.get("r1").await.unwrap().unwrap();
        assert_eq!(back.run_id, "r1");
        assert_eq!(back.outcome, RunOutcome::Success);

        let ids = store.list_run_ids().await.unwrap();
        assert_eq!(ids, vec!["r1".to_string()]);
    }
}
