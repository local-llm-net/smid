//! Triage dashboard.
//!
//! Reads a stream of `TelemetryRecord`s from the object store and
//! produces a ranked, markdown-formatted report:
//!
//! 1. Aggregates each tag's failure rate, total spend, and most
//!    recent failure.
//! 2. Ranks by `failure_rate × jobs_blocked × cost_signal` so the most
//!    expensive recurring failures bubble to the top.
//! 3. Emits a markdown document the orchestrator can upload under
//!    `reports/{date}/triage.md`.

use std::collections::BTreeMap;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use smid_storage::telemetry::RunOutcome;
use smid_storage::TelemetryRecord;

/// One row in the triage dashboard, keyed by component tag.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TriageRow {
    /// The component tag (e.g. `kernel:matmul-tensorcore`).
    pub tag: String,
    /// Total runs that exercised this tag.
    pub total_runs: u32,
    /// Runs that failed (any non-success outcome).
    pub failed_runs: u32,
    /// Runs that were preempted.
    pub preempted_runs: u32,
    /// Failure rate ∈ [0, 1].
    pub failure_rate: f64,
    /// Cumulative cost spent on jobs exercising this tag.
    pub cost_usd: f64,
    /// Most recent failure timestamp, if any.
    pub last_failure: Option<DateTime<Utc>>,
    /// Triage score = `failure_rate × total_runs × (1 + cost_usd)`.
    /// Bigger = more in-need-of-attention.
    pub score: f64,
}

/// Complete triage report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TriageReport {
    /// When the report was generated.
    pub generated_at: DateTime<Utc>,
    /// Total runs considered.
    pub total_runs: u32,
    /// Total spend across those runs.
    pub total_spend_usd: f64,
    /// Per-tag rows, sorted by `score` descending.
    pub rows: Vec<TriageRow>,
}

impl TriageReport {
    /// Aggregate a slice of telemetry records into a triage report.
    pub fn from_records(records: &[TelemetryRecord]) -> Self {
        let mut by_tag: BTreeMap<String, TriageRow> = BTreeMap::new();
        let mut total_spend = 0.0f64;
        let mut total = 0u32;

        for r in records {
            total += 1;
            total_spend += r.total_cost_usd;
            let tags: Vec<&str> = if r.tags.is_empty() {
                vec!["(untagged)"]
            } else {
                r.tags.iter().map(|s| s.as_str()).collect()
            };
            for tag in tags {
                let row = by_tag.entry(tag.to_string()).or_insert_with(|| TriageRow {
                    tag: tag.to_string(),
                    total_runs: 0,
                    failed_runs: 0,
                    preempted_runs: 0,
                    failure_rate: 0.0,
                    cost_usd: 0.0,
                    last_failure: None,
                    score: 0.0,
                });
                row.total_runs += 1;
                row.cost_usd += r.total_cost_usd;
                let is_failure = matches!(
                    r.outcome,
                    RunOutcome::Failed
                        | RunOutcome::Preempted
                        | RunOutcome::CostCeilingTripped
                        | RunOutcome::IdleTimeout
                );
                if is_failure {
                    row.failed_runs += 1;
                    if let Some(ts) = r.finished_at {
                        row.last_failure = Some(match row.last_failure {
                            Some(prev) if prev > ts => prev,
                            _ => ts,
                        });
                    }
                }
                if matches!(r.outcome, RunOutcome::Preempted) {
                    row.preempted_runs += 1;
                }
            }
        }

        for row in by_tag.values_mut() {
            row.failure_rate = if row.total_runs == 0 {
                0.0
            } else {
                row.failed_runs as f64 / row.total_runs as f64
            };
            row.score = row.failure_rate * row.total_runs as f64 * (1.0 + row.cost_usd);
        }

        let mut rows: Vec<TriageRow> = by_tag.into_values().collect();
        rows.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        Self {
            generated_at: Utc::now(),
            total_runs: total,
            total_spend_usd: total_spend,
            rows,
        }
    }

    /// Render a markdown table.
    pub fn to_markdown(&self) -> String {
        use std::fmt::Write;
        let mut s = String::new();
        let _ = writeln!(s, "# Triage report");
        let _ = writeln!(s);
        let _ = writeln!(
            s,
            "- generated_at: {}",
            self.generated_at.format("%Y-%m-%dT%H:%M:%SZ")
        );
        let _ = writeln!(s, "- total runs: {}", self.total_runs);
        let _ = writeln!(s, "- total spend: ${:.2}", self.total_spend_usd);
        let _ = writeln!(s);
        let _ = writeln!(
            s,
            "| tag | runs | failed | preempted | rate | spend | score | last failure |"
        );
        let _ = writeln!(s, "|---|---:|---:|---:|---:|---:|---:|---|");
        for row in &self.rows {
            let last = match row.last_failure {
                Some(ts) => ts.format("%Y-%m-%dT%H:%MZ").to_string(),
                None => "—".to_string(),
            };
            let _ = writeln!(
                s,
                "| `{}` | {} | {} | {} | {:.0}% | ${:.2} | {:.2} | {} |",
                row.tag,
                row.total_runs,
                row.failed_runs,
                row.preempted_runs,
                row.failure_rate * 100.0,
                row.cost_usd,
                row.score,
                last
            );
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use smid_storage::telemetry::RunOutcome;

    fn record(run_id: &str, outcome: RunOutcome, tags: &[&str], cost: f64) -> TelemetryRecord {
        TelemetryRecord {
            run_id: run_id.into(),
            campaign: "c".into(),
            instance_id: "i".into(),
            provider_offer_id: None,
            gpu_sku: "h100".into(),
            model: "m".into(),
            workload: "w".into(),
            layer: "L1".into(),
            tags: tags.iter().map(|s| s.to_string()).collect(),
            job_hash: "h".into(),
            smid_git_sha: "s".into(),
            started_at: Utc::now(),
            finished_at: Some(Utc::now()),
            provision_wait_s: 0.0,
            image_pull_s: 0.0,
            hf_download_s: 0.0,
            compile_s: 0.0,
            warmup_s: 0.0,
            bench_s: 0.0,
            idle_s: 0.0,
            gpu_util_p50: 0.0,
            gpu_util_p99: 0.0,
            hbm_util_p50: 0.0,
            hbm_util_p99: 0.0,
            throughput_tok_s: 0.0,
            ttft_p50_ms: 0.0,
            mmlu: 0.0,
            mmlu_drop_from_exact: 0.0,
            speedup_vs_baseline: 0.0,
            total_cost_usd: cost,
            cost_per_successful_test_usd: 0.0,
            preempted: matches!(outcome, RunOutcome::Preempted),
            outcome,
            acceptance_evaluated: false,
            failure_reason: None,
        }
    }

    #[test]
    fn empty_records_produce_empty_report() {
        let rep = TriageReport::from_records(&[]);
        assert_eq!(rep.total_runs, 0);
        assert_eq!(rep.total_spend_usd, 0.0);
        assert!(rep.rows.is_empty());
    }

    #[test]
    fn failed_jobs_outrank_clean_jobs() {
        let records = vec![
            record("r1", RunOutcome::Success, &["kernel:rope"], 0.5),
            record("r2", RunOutcome::Failed, &["kernel:matmul-tensorcore"], 0.8),
            record("r3", RunOutcome::Failed, &["kernel:matmul-tensorcore"], 0.4),
            record(
                "r4",
                RunOutcome::Success,
                &["kernel:matmul-tensorcore"],
                0.6,
            ),
        ];
        let rep = TriageReport::from_records(&records);
        assert_eq!(rep.total_runs, 4);
        assert_eq!(rep.rows[0].tag, "kernel:matmul-tensorcore");
        assert_eq!(rep.rows[0].total_runs, 3);
        assert_eq!(rep.rows[0].failed_runs, 2);
        assert!((rep.rows[0].failure_rate - 2.0 / 3.0).abs() < 1e-9);
        // rope has 1/1 success, score 0.
        let rope = rep.rows.iter().find(|r| r.tag == "kernel:rope").unwrap();
        assert_eq!(rope.failed_runs, 0);
        assert!(rep.rows[0].score > rope.score);
    }

    #[test]
    fn preempted_counted_as_failure_with_subscore() {
        let records = vec![record("r1", RunOutcome::Preempted, &["kernel:gather"], 0.3)];
        let rep = TriageReport::from_records(&records);
        assert_eq!(rep.rows[0].failed_runs, 1);
        assert_eq!(rep.rows[0].preempted_runs, 1);
    }

    #[test]
    fn untagged_records_grouped() {
        let records = vec![record("r1", RunOutcome::Failed, &[], 0.1)];
        let rep = TriageReport::from_records(&records);
        assert_eq!(rep.rows[0].tag, "(untagged)");
    }

    #[test]
    fn markdown_contains_header_and_rows() {
        let records = vec![record("r1", RunOutcome::Failed, &["kernel:rope"], 0.2)];
        let rep = TriageReport::from_records(&records);
        let md = rep.to_markdown();
        assert!(md.contains("# Triage report"));
        assert!(md.contains("kernel:rope"));
    }
}
