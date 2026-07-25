//! Cost telemetry: `$ / successful-test` dashboard.
//!
//! Tracks per-test costs across GPU spot instances and aggregates
//! the metric the Phase 1 exit criteria cares about:
//! `$/successful-test` stable below $0.05 on A100 spot.

use std::collections::HashMap;

use anyhow::Result;
use serde::{Deserialize, Serialize};

/// Outcome of a single test run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TestOutcome {
    /// All assertions passed.
    Pass,
    /// One or more assertions failed.
    Fail,
    /// Infrastructure error (spot pre-emption, network timeout, etc.).
    Infra,
}

/// A single test execution record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TestRun {
    /// Unique run identifier.
    pub id: String,
    /// Git SHA that was tested.
    pub sha: String,
    /// Target SKU (e.g. "a100-sxm-80gb-spot").
    pub sku: String,
    /// Provider that supplied the instance.
    pub provider: String,
    /// Outcome of the run.
    pub outcome: TestOutcome,
    /// Wall-clock duration of the run in seconds.
    pub duration_sec: f64,
    /// Price per hour for the instance ($/h).
    pub price_per_hour: f64,
    /// Spot discount factor (e.g. 0.3 for 70% off on-demand).
    pub spot_discount: f64,
    /// Timestamp when the run started (ISO 8601).
    pub started_at: String,
}

impl TestRun {
    /// Compute the effective cost of this run in dollars.
    pub fn cost_usd(&self) -> f64 {
        let effective_rate = self.price_per_hour * (1.0 - self.spot_discount);
        effective_rate * (self.duration_sec / 3600.0)
    }
}

/// Aggregated cost metrics for a time window.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CostWindow {
    /// SKU these metrics apply to.
    pub sku: String,
    /// Number of successful tests.
    pub successful_tests: u32,
    /// Number of failed tests.
    pub failed_tests: u32,
    /// Number of infra failures.
    pub infra_failures: u32,
    /// Total cost of all runs in this window ($).
    pub total_cost_usd: f64,
    /// Cost per successful test ($).
    pub cost_per_successful_test_usd: f64,
    /// Average run duration (seconds).
    pub avg_duration_sec: f64,
    /// Window start (ISO 8601).
    pub window_start: String,
    /// Window end (ISO 8601).
    pub window_end: String,
}

impl CostWindow {
    /// Compute cost per successful test.
    pub fn compute(&mut self) {
        self.cost_per_successful_test_usd = if self.successful_tests > 0 {
            self.total_cost_usd / self.successful_tests as f64
        } else {
            0.0
        };
    }
}

/// In-memory cost telemetry store.
///
/// Phase 1: sled-backed persistence is a future enhancement.
/// For now, the dashboard is rebuilt from `TestRun` logs.
#[derive(Debug, Clone, Default)]
pub struct CostStore {
    runs: Vec<TestRun>,
}

impl CostStore {
    /// Create an empty store.
    pub fn new() -> Self {
        Self { runs: Vec::new() }
    }

    /// Record a test run.
    pub fn record(&mut self, run: TestRun) {
        self.runs.push(run);
    }

    /// Aggregate metrics by SKU over all recorded runs.
    pub fn aggregate_by_sku(&self, sku_filter: Option<&str>) -> HashMap<String, CostWindow> {
        let mut windows: HashMap<String, CostWindow> = HashMap::new();

        for run in &self.runs {
            if let Some(filter) = sku_filter {
                if run.sku != filter {
                    continue;
                }
            }

            let entry = windows
                .entry(run.sku.clone())
                .or_insert_with(|| CostWindow {
                    sku: run.sku.clone(),
                    ..Default::default()
                });

            entry.total_cost_usd += run.cost_usd();
            match run.outcome {
                TestOutcome::Pass => entry.successful_tests += 1,
                TestOutcome::Fail => entry.failed_tests += 1,
                TestOutcome::Infra => entry.infra_failures += 1,
            }
        }

        for window in windows.values_mut() {
            let total = window.successful_tests + window.failed_tests + window.infra_failures;
            window.avg_duration_sec = if total > 0 {
                self.runs
                    .iter()
                    .filter(|r| r.sku == window.sku)
                    .map(|r| r.duration_sec)
                    .sum::<f64>()
                    / total as f64
            } else {
                0.0
            };
            window.compute();
        }

        windows
    }

    /// Generate a markdown dashboard report.
    pub fn dashboard(&self, sku_filter: Option<&str>) -> String {
        let windows = self.aggregate_by_sku(sku_filter);
        let mut md = String::new();
        md.push_str("# $/successful-test Dashboard\n\n");
        md.push_str(
            "| SKU | Successful | Failed | Infra | Total Cost | $/Success | Avg Duration |\n",
        );
        md.push_str(
            "|-----|------------|--------|-------|------------|-----------|-------------|\n",
        );

        let mut skus: Vec<&String> = windows.keys().collect();
        skus.sort();

        for sku in skus {
            let w = &windows[sku];
            md.push_str(&format!(
                "| {} | {} | {} | {} | ${:.4} | ${:.4} | {:.1}s |\n",
                w.sku,
                w.successful_tests,
                w.failed_tests,
                w.infra_failures,
                w.total_cost_usd,
                w.cost_per_successful_test_usd,
                w.avg_duration_sec
            ));
        }

        // Phase 1 exit-criteria callout.
        if let Some(filter) = sku_filter {
            if let Some(w) = windows.get(filter) {
                md.push('\n');
                if w.cost_per_successful_test_usd <= 0.05 {
                    md.push_str(&format!(
                        "**PASS**: `{}` cost per successful test is ${:.4} (target ≤ $0.05).\n",
                        filter, w.cost_per_successful_test_usd
                    ));
                } else {
                    md.push_str(&format!(
                        "**FAIL**: `{}` cost per successful test is ${:.4} (target ≤ $0.05).\n",
                        filter, w.cost_per_successful_test_usd
                    ));
                }
            }
        }

        md
    }

    /// Export all runs as JSON.
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(&self.runs)?)
    }
}

/// Phase 1 default spot pricing (vast.ai, approximate, subject to change).
pub fn default_spot_price_per_hour(sku: &str) -> f64 {
    match sku.to_lowercase().as_str() {
        "a100-sxm-40gb-spot" | "a100-sxm-40gb" => 1.20,
        "a100-sxm-80gb-spot" | "a100-sxm-80gb" => 1.80,
        "h100-sxm-80gb-spot" | "h100-sxm-80gb" => 3.50,
        "h200-sxm-141gb-spot" | "h200-sxm-141gb" => 5.00,
        "l40s-spot" | "l40s" => 0.80,
        _ => 2.00,
    }
}

/// Default spot discount per provider.
pub fn default_spot_discount(provider: &str) -> f64 {
    match provider.to_lowercase().as_str() {
        "vast.ai" | "vastai" => 0.70,
        "aws" => 0.60,
        "latitude" => 0.50,
        _ => 0.50,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_run_cost_usd() {
        let run = TestRun {
            id: "run-1".into(),
            sha: "abc123".into(),
            sku: "a100-sxm-80gb-spot".into(),
            provider: "vastai".into(),
            outcome: TestOutcome::Pass,
            duration_sec: 600.0,
            price_per_hour: 1.80,
            spot_discount: 0.70,
            started_at: "2026-05-10T00:00:00Z".into(),
        };
        // effective rate = 1.80 * 0.30 = 0.54 $/h
        // cost = 0.54 * (600/3600) = 0.09
        assert!((run.cost_usd() - 0.09).abs() < 0.001);
    }

    #[test]
    fn aggregate_by_sku_computes_cost_per_success() {
        let mut store = CostStore::new();

        // 2 passing runs, 1 infra failure.
        for _ in 0..2 {
            store.record(TestRun {
                id: uuid::Uuid::new_v4().to_string(),
                sha: "abc".into(),
                sku: "a100-sxm-80gb-spot".into(),
                provider: "vastai".into(),
                outcome: TestOutcome::Pass,
                duration_sec: 600.0,
                price_per_hour: 1.80,
                spot_discount: 0.70,
                started_at: "2026-05-10T00:00:00Z".into(),
            });
        }
        store.record(TestRun {
            id: uuid::Uuid::new_v4().to_string(),
            sha: "abc".into(),
            sku: "a100-sxm-80gb-spot".into(),
            provider: "vastai".into(),
            outcome: TestOutcome::Infra,
            duration_sec: 120.0,
            price_per_hour: 1.80,
            spot_discount: 0.70,
            started_at: "2026-05-10T00:00:00Z".into(),
        });

        let windows = store.aggregate_by_sku(None);
        let w = windows.get("a100-sxm-80gb-spot").unwrap();
        assert_eq!(w.successful_tests, 2);
        assert_eq!(w.infra_failures, 1);
        // total cost = 2*0.09 + 0.018 = 0.198
        // cost/success = 0.198 / 2 = 0.099
        assert!((w.cost_per_successful_test_usd - 0.099).abs() < 0.001);
    }

    #[test]
    fn dashboard_includes_pass_fail_callout() {
        let mut store = CostStore::new();
        store.record(TestRun {
            id: "r1".into(),
            sha: "abc".into(),
            sku: "a100-sxm-80gb-spot".into(),
            provider: "vastai".into(),
            outcome: TestOutcome::Pass,
            duration_sec: 60.0,
            price_per_hour: 1.80,
            spot_discount: 0.70,
            started_at: "2026-05-10T00:00:00Z".into(),
        });

        let md = store.dashboard(Some("a100-sxm-80gb-spot"));
        assert!(md.contains("PASS") || md.contains("FAIL"));
        assert!(md.contains("a100-sxm-80gb-spot"));
    }

    #[test]
    fn default_spot_pricing() {
        assert_eq!(default_spot_price_per_hour("a100-sxm-80gb"), 1.80);
        assert_eq!(default_spot_price_per_hour("h100-sxm-80gb"), 3.50);
        assert_eq!(default_spot_price_per_hour("l40s"), 0.80);
        assert_eq!(default_spot_price_per_hour("l40s-spot"), 0.80);
        assert_eq!(default_spot_price_per_hour("unknown"), 2.00);
    }

    #[test]
    fn default_discounts() {
        assert!(default_spot_discount("vastai") > 0.6);
        assert!(default_spot_discount("aws") > 0.5);
    }
}
