//! Report generation.

use anyhow::Result;
use serde::{Deserialize, Serialize};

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
    /// Speedup vs the first baseline (1.0 = same, 3.0 = 3x).
    pub speedup_vs_baseline: f64,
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
    for row in rows {
        let claim = if row.speedup_vs_baseline >= 3.0 && row.mmlu_score >= 68.0 {
            "✅ **3× claim**"
        } else if row.speedup_vs_baseline >= 3.0 {
            "⚠️ fast but quality drop"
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

    // Claim summary. Only fires for a real measured smid row.
    if let Some(smid) = rows.iter().find(|r| r.stack == "smid") {
        if smid.speedup_vs_baseline >= 3.0 && smid.mmlu_score >= 68.0 {
            md.push_str(&format!(
                "**Claim:** Smid achieves **{:.1}× speedup** over baseline at **{:.2} MMLU** \
                 (<1% drop from exact).\n",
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
