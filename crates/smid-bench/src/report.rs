//! Report generation.

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::saturation::GpuSaturation;

const NORTH_STAR_SPEEDUP: f64 = 1.7;

/// A single row in the report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Row {
    /// Stack name.
    pub stack: String,
    /// TTFT p50 (ms).
    pub ttft_p50_ms: f64,
    /// Throughput (tok/s).
    pub throughput_tok_s: f64,
    /// MMLU score (0-100).
    pub mmlu_score: f64,
    /// Error budget used for this run (0.0 = exact).
    pub error_budget: f64,
    /// Speedup vs the first baseline (1.0 = same, 1.7 = historical research target).
    pub speedup_vs_baseline: f64,
    /// Coarse GPU-busy and memory-controller telemetry for measured passes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saturation: Option<GpuSaturation>,
}

/// Benchmark report.
#[derive(Debug, Clone, Serialize)]
pub struct Report {
    /// Markdown comparison table.
    pub markdown: String,
    /// JSON representation.
    pub json: String,
    /// Workload hash.
    pub workload_hash: String,
}

/// Generate a report from benchmark rows.
pub fn generate(rows: &[Row], workload_hash: &str) -> Result<Report> {
    let json = serde_json::to_string_pretty(rows)?;
    let mut md = String::new();
    md.push_str(&format!(
        "# Benchmark Report (workload: {})\n\n",
        workload_hash
    ));

    // Quality-aware comparison section.
    md.push_str("## Quality-Aware Comparison\n\n");
    md.push_str("| Stack | TTFT p50 (ms) | Throughput (tok/s) | MMLU | Error Budget | Speedup |\n");
    md.push_str(
        "|-------|---------------|---------------------|------|--------------|---------|\n",
    );
    let baseline_quality = rows.first().map(|row| row.mmlu_score);
    for row in rows {
        let quality_matched = baseline_quality
            .map(|baseline| (baseline - row.mmlu_score).max(0.0) <= 0.1)
            .unwrap_or(false);
        let claim = if row.stack == "smid"
            && row.speedup_vs_baseline >= NORTH_STAR_SPEEDUP
            && quality_matched
        {
            "✅ **research target met**"
        } else if row.stack == "smid" && row.speedup_vs_baseline >= NORTH_STAR_SPEEDUP {
            "⚠️ speed met; quality unmatched"
        } else {
            ""
        };
        md.push_str(&format!(
            "| {} | {:.2} | {:.2} | {:.2} | {:.4} | {:.2}x {} |\n",
            row.stack,
            row.ttft_p50_ms,
            row.throughput_tok_s,
            row.mmlu_score,
            row.error_budget,
            row.speedup_vs_baseline,
            claim
        ));
    }
    md.push('\n');

    if rows.iter().any(|row| row.saturation.is_some()) {
        md.push_str("## Measured-Window GPU Saturation\n\n");
        md.push_str("`GPU busy` is kernel-active time from `nvidia-smi`; it is not achieved SM occupancy. `Memory active` is memory-controller activity, not achieved HBM bandwidth.\n\n");
        md.push_str(
            "| Stack | Samples | GPU busy p50/p99 | Memory active p50/p99 | Power p50/p99 (W) |\n",
        );
        md.push_str("|-------|---------|------------------|-----------------------|---------------------|\n");
        for row in rows {
            let Some(saturation) = row.saturation.as_ref() else {
                continue;
            };
            let power = match (saturation.power_draw_w_p50, saturation.power_draw_w_p99) {
                (Some(p50), Some(p99)) => format!("{p50:.1}/{p99:.1}"),
                _ => "n/a".into(),
            };
            md.push_str(&format!(
                "| {} | {} | {:.0}%/{:.0}% | {:.0}%/{:.0}% | {} |\n",
                row.stack,
                saturation.sample_count,
                saturation.gpu_busy_p50 * 100.0,
                saturation.gpu_busy_p99 * 100.0,
                saturation.memory_controller_active_p50 * 100.0,
                saturation.memory_controller_active_p99 * 100.0,
                power,
            ));
        }
        md.push('\n');
    }

    // Dose–response curve section.
    md.push_str("## Dose–Response Curve\n\n");
    md.push_str(
        "Error budget vs. speedup (higher budget = faster, potentially lower quality):\n\n",
    );
    md.push_str("| Error Budget | Speedup | MMLU |\n");
    md.push_str("|--------------|---------|------|\n");
    for row in rows {
        let is_smid_row = matches!(row.stack.as_str(), "smid" | "smid-cpu" | "smid-estimate");
        if is_smid_row && row.error_budget > 0.0 {
            md.push_str(&format!(
                "| {:.4} | {:.2}x | {:.2} |\n",
                row.error_budget, row.speedup_vs_baseline, row.mmlu_score
            ));
        }
    }
    md.push('\n');

    // Claim summary. Only fires for a real measured Smid row with matched
    // quality against the first baseline.
    if let Some(smid) = rows.iter().find(|r| r.stack == "smid") {
        let quality_matched = baseline_quality
            .map(|baseline| (baseline - smid.mmlu_score).max(0.0) <= 0.1)
            .unwrap_or(false);
        if smid.speedup_vs_baseline >= NORTH_STAR_SPEEDUP && quality_matched {
            md.push_str(&format!(
                "**Gate result:** Smid reaches **{:.2}×** the primary baseline at matched \
                 benchmark-sentinel quality (**{:.2} MMLU**).\n",
                smid.speedup_vs_baseline, smid.mmlu_score
            ));
        }
    }

    Ok(Report {
        markdown: md,
        json,
        workload_hash: workload_hash.into(),
    })
}
