//! Benchmark harness: orchestrate comparison runs.

use std::time::{Duration, Instant};

use anyhow::Result;

use crate::report::{Report, Row};
use crate::workload::Workload;

/// A pinned baseline configuration.
#[derive(Debug, Clone)]
pub struct Baseline {
    /// Name of the baseline stack (e.g. "vLLM", "llama.cpp").
    pub name: String,
    /// Docker image or binary path.
    pub binary: String,
}

/// Result of a single benchmark run.
#[derive(Debug, Clone)]
pub struct RunResult {
    /// Baseline name.
    pub baseline: String,
    /// Workload name.
    pub workload: String,
    /// Time to first token (ms).
    pub ttft_ms: f64,
    /// Throughput (tokens/s).
    pub throughput_tok_s: f64,
    /// Wall-clock duration of the run.
    pub duration: Duration,
}

/// Run a benchmark comparison between Smid and baseline stacks.
///
/// Phase 0: returns a scaffold report with zeroed metrics.
/// Real benchmark execution requires a compiled `.smid` binary and
/// baseline containers, which are not available in Phase 0.
pub fn run(_baselines: &[Baseline], workload: &Workload) -> Result<Report> {
    let rows = vec![
        Row {
            stack: "smid".into(),
            ttft_p50_ms: 0.0,
            throughput_tok_s: 0.0,
            mmlu_score: 0.0,
        },
        Row {
            stack: "baseline".into(),
            ttft_p50_ms: 0.0,
            throughput_tok_s: 0.0,
            mmlu_score: 0.0,
        },
    ];
    crate::report::generate(&rows, &workload.hash())
}

/// Measure the latency of a closure.
pub fn timed<T>(f: impl FnOnce() -> T) -> (T, Duration) {
    let start = Instant::now();
    let result = f();
    (result, start.elapsed())
}
