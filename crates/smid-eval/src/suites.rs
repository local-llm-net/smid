//! Standard evaluation suites.

use anyhow::Result;

/// Run the MMLU suite.
pub fn run_mmlu(_subset_size: usize) -> Result<f64> {
    // TODO: Phase 0 — 256-prompt subset for smoke tests.
    todo!("MMLU eval")
}

/// Run HellaSwag.
pub fn run_hellaswag() -> Result<f64> {
    todo!("HellaSwag eval")
}

/// Run GSM8K.
pub fn run_gsm8k() -> Result<f64> {
    todo!("GSM8K eval")
}
