//! Report generation.

use anyhow::Result;
use serde::Serialize;

/// A single row in the report.
#[derive(Debug, Clone, Serialize)]
pub struct Row {
    /// Stack name.
    pub stack: String,
    /// TTFT p50 (ms).
    pub ttft_p50_ms: f64,
    /// Throughput (tok/s).
    pub throughput_tok_s: f64,
    /// MMLU score (0-100).
    pub mmlu_score: f64,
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
    md.push_str("| Stack | TTFT p50 (ms) | Throughput (tok/s) | MMLU |\n");
    md.push_str("|-------|---------------|---------------------|------|\n");
    for row in rows {
        md.push_str(&format!(
            "| {} | {:.2} | {:.2} | {:.2} |\n",
            row.stack, row.ttft_p50_ms, row.throughput_tok_s, row.mmlu_score
        ));
    }
    Ok(Report {
        markdown: md,
        json,
        workload_hash: workload_hash.into(),
    })
}
