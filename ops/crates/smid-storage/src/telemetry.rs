//! Per-run telemetry records.
//!
//! Designed so an aggregator can read the JSON, slice by GPU SKU, model,
//! or git sha, and compute the dashboard. Field names are stable: changes
//! must be additive so old records remain parseable.

use std::collections::BTreeMap;

use anyhow::Result;
use chrono::{DateTime, Utc};
use futures::{stream, StreamExt, TryStreamExt};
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
    /// Provider marketplace offer/contract selected for this instance.
    /// Absent on legacy records and providers without an offer concept.
    #[serde(default)]
    pub provider_offer_id: Option<String>,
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

    /// p50 GPU-busy fraction across the measured window.
    pub gpu_util_p50: f32,
    /// p99 GPU-busy fraction.
    pub gpu_util_p99: f32,
    /// p50 memory-controller active fraction. The field name is retained for
    /// backward-compatible telemetry JSON; it is not achieved HBM bandwidth.
    pub hbm_util_p50: f32,
    /// p99 memory-controller active fraction.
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
    /// Whether this run was evaluated against an explicit benchmark
    /// acceptance policy. Defaults false for legacy records so old
    /// infrastructure-only L4 successes cannot masquerade as release evidence.
    #[serde(default)]
    pub acceptance_evaluated: bool,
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

/// Dimension used to group campaign economics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EconomicsGroupBy {
    /// Aggregate every selected record into one window.
    All,
    /// Aggregate by GPU SKU.
    Gpu,
    /// Aggregate by model identifier.
    Model,
    /// Aggregate by workload name.
    Workload,
    /// Aggregate by campaign name.
    Campaign,
}

/// Cost target verdict for one aggregation window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EconomicsVerdict {
    /// At least one qualified success and cost per success meets the target.
    Pass,
    /// At least one qualified success, but cost per success misses the target.
    Fail,
    /// No completed, quality-qualified success exists in the window.
    NoEvidence,
}

/// Aggregated economics for a set of campaign telemetry records.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EconomicsWindow {
    /// Value of the selected grouping dimension.
    pub group: String,
    /// Completed runs that passed all configured acceptance gates.
    pub qualified_successes: u64,
    /// Successful L4 harness runs that had no explicit acceptance policy.
    pub unqualified_successes: u64,
    /// Completed runs that failed a benchmark or acceptance gate.
    pub failed_runs: u64,
    /// Completed runs preempted by the provider.
    pub preempted_runs: u64,
    /// Completed runs stopped by their cost ceiling.
    pub cost_ceiling_runs: u64,
    /// Completed runs stopped by the idle watchdog.
    pub idle_timeout_runs: u64,
    /// Successful dedup lookups that spent no new compute.
    pub dedup_hits: u64,
    /// Records that have not reached a terminal timestamp.
    pub unfinished_runs: u64,
    /// Completed non-deduplicated attempts.
    pub attempted_runs: u64,
    /// Sum of recorded spend, including unsuccessful and unfinished runs.
    pub total_cost_usd: f64,
    /// Total spend divided by quality-qualified successes.
    pub cost_per_qualified_success_usd: Option<f64>,
    /// Qualified successes divided by completed non-deduplicated attempts.
    pub qualified_success_rate: f64,
    /// Cost target used to compute `verdict`.
    pub target_cost_per_success_usd: f64,
    /// Whether this window has sufficient evidence and meets the cost target.
    pub verdict: EconomicsVerdict,
}

impl EconomicsWindow {
    fn new(group: String, target_cost_per_success_usd: f64) -> Self {
        Self {
            group,
            qualified_successes: 0,
            unqualified_successes: 0,
            failed_runs: 0,
            preempted_runs: 0,
            cost_ceiling_runs: 0,
            idle_timeout_runs: 0,
            dedup_hits: 0,
            unfinished_runs: 0,
            attempted_runs: 0,
            total_cost_usd: 0.0,
            cost_per_qualified_success_usd: None,
            qualified_success_rate: 0.0,
            target_cost_per_success_usd,
            verdict: EconomicsVerdict::NoEvidence,
        }
    }

    fn finish(&mut self) {
        if self.qualified_successes == 0 {
            return;
        }
        let cost = self.total_cost_usd / self.qualified_successes as f64;
        self.cost_per_qualified_success_usd = Some(cost);
        self.qualified_success_rate = self.qualified_successes as f64 / self.attempted_runs as f64;
        self.verdict = if cost <= self.target_cost_per_success_usd {
            EconomicsVerdict::Pass
        } else {
            EconomicsVerdict::Fail
        };
    }
}

/// Aggregate persisted telemetry into deterministic campaign-economics windows.
///
/// A success only qualifies when it has a terminal timestamp. Dedup hits never
/// inflate either the success count or paid-attempt denominator. All recorded
/// spend is retained, including failed and unfinished runs, so failures cannot
/// make the cost metric look artificially cheap.
pub fn aggregate_economics(
    records: &[TelemetryRecord],
    group_by: EconomicsGroupBy,
    target_cost_per_success_usd: f64,
) -> Result<Vec<EconomicsWindow>> {
    anyhow::ensure!(
        target_cost_per_success_usd.is_finite() && target_cost_per_success_usd >= 0.0,
        "cost-per-success target must be finite and non-negative"
    );

    let mut windows = BTreeMap::<String, EconomicsWindow>::new();
    for record in records {
        anyhow::ensure!(
            record.total_cost_usd.is_finite() && record.total_cost_usd >= 0.0,
            "run '{}' has invalid total_cost_usd {}",
            record.run_id,
            record.total_cost_usd
        );
        let group = match group_by {
            EconomicsGroupBy::All => "all".to_string(),
            EconomicsGroupBy::Gpu => record.gpu_sku.clone(),
            EconomicsGroupBy::Model => record.model.clone(),
            EconomicsGroupBy::Workload => record.workload.clone(),
            EconomicsGroupBy::Campaign => record.campaign.clone(),
        };
        anyhow::ensure!(
            !group.trim().is_empty(),
            "run '{}' has an empty economics grouping value",
            record.run_id
        );
        let window = windows
            .entry(group.clone())
            .or_insert_with(|| EconomicsWindow::new(group, target_cost_per_success_usd));
        window.total_cost_usd += record.total_cost_usd;

        if record.finished_at.is_none() {
            window.unfinished_runs += 1;
            continue;
        }
        match record.outcome {
            RunOutcome::Success => {
                window.attempted_runs += 1;
                if record.layer.eq_ignore_ascii_case("L4") && !record.acceptance_evaluated {
                    window.unqualified_successes += 1;
                } else {
                    window.qualified_successes += 1;
                }
            }
            RunOutcome::DedupHit => window.dedup_hits += 1,
            RunOutcome::Preempted => {
                window.preempted_runs += 1;
                window.attempted_runs += 1;
            }
            RunOutcome::Failed => {
                window.failed_runs += 1;
                window.attempted_runs += 1;
            }
            RunOutcome::CostCeilingTripped => {
                window.cost_ceiling_runs += 1;
                window.attempted_runs += 1;
            }
            RunOutcome::IdleTimeout => {
                window.idle_timeout_runs += 1;
                window.attempted_runs += 1;
            }
        }
    }

    let mut windows: Vec<_> = windows.into_values().collect();
    for window in &mut windows {
        window.finish();
    }
    Ok(windows)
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

    /// Read many records concurrently while preserving the input ordering.
    ///
    /// Object stores impose a network round trip per telemetry document. A
    /// bounded fan-out keeps dashboards responsive without issuing an
    /// unbounded request burst against the configured bucket.
    pub async fn get_many(
        &self,
        run_ids: &[String],
        concurrency: usize,
    ) -> Result<Vec<TelemetryRecord>> {
        let mut indexed: Vec<(usize, Option<TelemetryRecord>)> = stream::iter(
            run_ids
                .iter()
                .enumerate()
                .map(|(index, run_id)| async move {
                    Ok::<_, anyhow::Error>((index, self.get(run_id).await?))
                }),
        )
        .buffer_unordered(concurrency.max(1))
        .try_collect()
        .await?;
        indexed.sort_by_key(|(index, _)| *index);
        Ok(indexed
            .into_iter()
            .filter_map(|(_, record)| record)
            .collect())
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
            provider_offer_id: Some("offer-9".into()),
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
            acceptance_evaluated: true,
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
        assert_eq!(back.provider_offer_id.as_deref(), Some("offer-9"));
        assert_eq!(back.outcome, RunOutcome::Success);

        let ids = store.list_run_ids().await.unwrap();
        assert_eq!(ids, vec!["r1".to_string()]);
    }

    #[tokio::test]
    async fn telemetry_get_many_preserves_requested_order_and_skips_missing() {
        let store = TelemetryStore::new(InMemoryObjectStore::new());
        let mut first = sample();
        first.run_id = "first".into();
        let mut second = sample();
        second.run_id = "second".into();
        store.put(&first).await.unwrap();
        store.put(&second).await.unwrap();

        let records = store
            .get_many(&["second".into(), "missing".into(), "first".into()], 0)
            .await
            .unwrap();
        let ids: Vec<_> = records.into_iter().map(|record| record.run_id).collect();
        assert_eq!(ids, ["second", "first"]);
    }

    #[test]
    fn economics_counts_only_terminal_qualified_successes() {
        let mut success = sample();
        success.total_cost_usd = 0.03;

        let mut failed = sample();
        failed.run_id = "r2".into();
        failed.outcome = RunOutcome::Failed;
        failed.total_cost_usd = 0.04;

        let mut dedup = sample();
        dedup.run_id = "r3".into();
        dedup.outcome = RunOutcome::DedupHit;
        dedup.total_cost_usd = 0.0;

        let mut unfinished = sample();
        unfinished.run_id = "r4".into();
        unfinished.finished_at = None;
        unfinished.total_cost_usd = 0.01;

        let windows = aggregate_economics(
            &[success, failed, dedup, unfinished],
            EconomicsGroupBy::Gpu,
            0.10,
        )
        .unwrap();
        assert_eq!(windows.len(), 1);
        let window = &windows[0];
        assert_eq!(window.qualified_successes, 1);
        assert_eq!(window.failed_runs, 1);
        assert_eq!(window.dedup_hits, 1);
        assert_eq!(window.unfinished_runs, 1);
        assert_eq!(window.attempted_runs, 2);
        assert!((window.total_cost_usd - 0.08).abs() < 1e-9);
        assert_eq!(window.cost_per_qualified_success_usd, Some(0.08));
        assert!((window.qualified_success_rate - 0.5).abs() < 1e-9);
        assert_eq!(window.verdict, EconomicsVerdict::Pass);
    }

    #[test]
    fn economics_without_success_is_no_evidence_not_zero_cost_pass() {
        let mut failed = sample();
        failed.outcome = RunOutcome::Preempted;
        failed.total_cost_usd = 0.12;

        let windows = aggregate_economics(&[failed], EconomicsGroupBy::All, 0.05).unwrap();
        let window = &windows[0];
        assert_eq!(window.qualified_successes, 0);
        assert_eq!(window.cost_per_qualified_success_usd, None);
        assert_eq!(window.verdict, EconomicsVerdict::NoEvidence);
    }

    #[test]
    fn legacy_l4_success_without_acceptance_is_not_release_evidence() {
        let mut legacy = sample();
        legacy.acceptance_evaluated = false;
        legacy.total_cost_usd = 0.35;

        let windows = aggregate_economics(&[legacy], EconomicsGroupBy::All, 0.05).unwrap();
        let window = &windows[0];
        assert_eq!(window.qualified_successes, 0);
        assert_eq!(window.unqualified_successes, 1);
        assert_eq!(window.attempted_runs, 1);
        assert_eq!(window.cost_per_qualified_success_usd, None);
        assert_eq!(window.verdict, EconomicsVerdict::NoEvidence);

        let mut component = sample();
        component.layer = "L2".into();
        component.acceptance_evaluated = false;
        let component_window =
            aggregate_economics(&[component], EconomicsGroupBy::All, 1.0).unwrap();
        assert_eq!(component_window[0].qualified_successes, 1);
        assert_eq!(component_window[0].unqualified_successes, 0);
    }

    #[test]
    fn economics_groups_deterministically_and_rejects_invalid_cost() {
        let mut z_gpu = sample();
        z_gpu.gpu_sku = "z-gpu".into();
        let mut a_gpu = sample();
        a_gpu.run_id = "r2".into();
        a_gpu.gpu_sku = "a-gpu".into();
        let windows =
            aggregate_economics(&[z_gpu, a_gpu.clone()], EconomicsGroupBy::Gpu, 0.05).unwrap();
        assert_eq!(windows[0].group, "a-gpu");
        assert_eq!(windows[1].group, "z-gpu");

        a_gpu.total_cost_usd = -0.01;
        let error = aggregate_economics(&[a_gpu], EconomicsGroupBy::Gpu, 0.05)
            .unwrap_err()
            .to_string();
        assert!(error.contains("invalid total_cost_usd"), "{error}");
    }
}
