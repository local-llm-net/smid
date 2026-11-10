//! Exactness evidence types shared by verifiers and optional lab tooling.
//!
//! These structs are intentionally storage-agnostic so library consumers can
//! capture mismatches without depending on object-store clients.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

/// Top-level failure capture index. One per failed run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FailureCapture {
    /// Stable run id.
    pub run_id: String,
    /// Owning campaign.
    pub campaign: String,
    /// Layer that was running when the failure happened.
    pub layer: String,
    /// Component tags exercised at the point of failure.
    #[serde(default)]
    pub component_tags: Vec<String>,
    /// Human-readable failure summary.
    pub summary: String,
    /// When the failure was captured.
    pub captured_at: DateTime<Utc>,
    /// Storage keys for log files.
    pub log_keys: Vec<String>,
    /// Storage key for the kernel-diff report, if any.
    pub kernel_diff_key: Option<String>,
    /// Storage key for the compile log, if any.
    pub compile_log_key: Option<String>,
    /// Storage key for the reproducer, if any.
    pub reproducer_key: Option<String>,
    /// Storage keys for every per-case reproducer in suite order.
    #[serde(default)]
    pub reproducer_keys: Vec<String>,
    /// Storage key for the emitted `.cu` source captured at failure time.
    #[serde(default)]
    pub cu_source_key: Option<String>,
    /// Storage key for the PTX text nvcc produced.
    #[serde(default)]
    pub ptx_key: Option<String>,
    /// smid commit sha.
    pub smid_git_sha: String,
}

impl FailureCapture {
    /// Object-storage key under which this capture is recorded.
    pub fn storage_key(&self) -> String {
        format!("runs/{}/capture.json", self.run_id)
    }

    /// Recommended key for a log file inside the run directory.
    pub fn log_key(run_id: &str, name: &str) -> String {
        format!("runs/{run_id}/logs/{name}")
    }

    /// Recommended key for the kernel-diff report.
    pub fn kernel_diff_key_for(run_id: &str) -> String {
        format!("runs/{run_id}/kernel-diff.json")
    }

    /// Recommended key for the compile log.
    pub fn compile_log_key_for(run_id: &str) -> String {
        format!("runs/{run_id}/compile.log")
    }

    /// Recommended key for the emitted `.cu` source.
    pub fn cu_source_key_for(run_id: &str) -> String {
        format!("runs/{run_id}/kernel_emit.cu")
    }

    /// Recommended key for the emitted `.ptx` text.
    pub fn ptx_key_for(run_id: &str) -> String {
        format!("runs/{run_id}/kernel_emit.ptx")
    }

    /// Recommended key for the reproducer.
    pub fn reproducer_key_for(run_id: &str) -> String {
        format!("runs/{run_id}/reproducer.json")
    }
}

/// Per-kernel diff entry: a Smid output that did not match the reference.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KernelMismatch {
    /// Stable human-readable verifier case name.
    #[serde(default)]
    pub case_name: String,
    /// IR node id whose kernel produced the wrong output.
    pub node_id: u32,
    /// Kernel name as emitted (`smid_kernel_{node_id}`).
    pub kernel_name: String,
    /// Component tag identifying which kernel template.
    pub tag: String,
    /// Op dtype labels (a, b, c) for diagnosis.
    pub dtypes: [String; 3],
    /// Op shape: `[m, n, k]` for MatMul, or other op-defined dims.
    pub shape: Vec<u32>,
    /// First N mismatched output elements.
    pub samples: Vec<MismatchSample>,
    /// Max absolute error across the whole output.
    pub max_abs_error: f64,
    /// Max relative error across the whole output.
    pub max_rel_error: f64,
    /// Execution or strict-contract error when no output comparison exists.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// One mismatched output element.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MismatchSample {
    /// Flat index into the output tensor.
    pub index: usize,
    /// Smid output value.
    pub smid: f64,
    /// Reference value.
    pub reference: f64,
    /// `|smid - reference|`.
    pub abs_diff: f64,
    /// `|smid - reference| / max(|reference|, eps)`.
    pub rel_diff: f64,
}

/// All kernel mismatches collected during one run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KernelDiffReport {
    /// Owning run.
    pub run_id: String,
    /// Mismatches by kernel.
    pub mismatches: Vec<KernelMismatch>,
}

/// A self-contained replayable failing test case.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Reproducer {
    /// Op kind label (matches the emitter's `Op` variant name, e.g. "MatMul").
    pub op_kind: String,
    /// Op dtype labels: `[a, b, c]`.
    pub dtypes: [String; 3],
    /// Op shape.
    pub shape: Vec<u32>,
    /// Hex blake3 of the weight bytes, when known.
    pub weight_hash: Option<String>,
    /// Inlined input bytes, base64-encoded, when small enough.
    pub input_bytes_b64: Option<String>,
    /// Object-storage keys for inputs that were too large to inline.
    #[serde(default)]
    pub input_object_keys: Vec<String>,
    /// Hex blake3 of the input bytes.
    pub input_hash: String,
    /// Expected output hash, if the failure was a mismatch.
    pub expected_output_hash: Option<String>,
    /// Actual Smid output hash.
    pub smid_output_hash: Option<String>,
    /// Free-form notes from the runner.
    pub notes: Option<String>,
}

impl Reproducer {
    /// Storage key for a reproducer scoped to a run.
    pub fn key_for(run_id: &str) -> String {
        FailureCapture::reproducer_key_for(run_id)
    }

    /// Storage key for one member of a multi-failure suite.
    pub fn indexed_key_for(run_id: &str, index: usize) -> String {
        format!("runs/{run_id}/reproducers/{index:03}.json")
    }
}
