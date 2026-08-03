//! Failure capture & reproducer schema.
//!
//! When a run fails on the vast.ai instance, the runner writes structured
//! artefacts to scratch and uploads them under `runs/{run_id}/`:
//!
//! ```text
//! runs/{run_id}/logs/stdout.txt
//! runs/{run_id}/logs/stderr.txt
//! runs/{run_id}/kernel-diff.json    KernelDiffReport (per-kernel mismatches)
//! runs/{run_id}/compile.log         nvcc / clang output
//! runs/{run_id}/reproducer.json     Reproducer (replayable offline)
//! runs/{run_id}/capture.json        FailureCapture (the index — points at the
//!                                   above keys plus component tags)
//! ```
//!
//! The orchestrator-side reader can fetch `capture.json` alone and decide
//! whether to pull the larger artefacts. The replay tool in `smid-cli`
//! consumes `reproducer.json` to drive an offline diff against the CPU
//! reference.

use anyhow::Result;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::backend::ObjectStore;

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
    /// Storage keys for every per-case reproducer in suite order. The legacy
    /// singular key remains the canonical first failure for old consumers.
    #[serde(default)]
    pub reproducer_keys: Vec<String>,
    /// Storage key for the emitted `.cu` source captured at failure
    /// time. `None` for failures that didn't go through the codegen
    /// path (e.g. an L2 fingerprint mismatch in a non-kernel layer).
    #[serde(default)]
    pub cu_source_key: Option<String>,
    /// Storage key for the PTX text nvcc produced. `None` when nvcc
    /// was unavailable or rejected the source — `compile_log_key`
    /// then carries the diagnostic.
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

/// Per-kernel diff entry: a smid output that didn't match the reference.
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
    /// First N mismatched output elements: `(flat_idx, smid, ref, abs_diff, rel_diff)`.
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
    /// smid output value.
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
///
/// "Self-contained" means a developer can pull the reproducer JSON, run
/// `smid replay --reproducer foo.json`, and reproduce the failure
/// against the CPU reference without ever touching a GPU.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Reproducer {
    /// Op kind label (matches the emitter's `Op` variant name, e.g. "MatMul").
    pub op_kind: String,
    /// Op dtype labels: `[a, b, c]`.
    pub dtypes: [String; 3],
    /// Op shape: for MatMul `[m, n, k]`; for other ops, the canonical
    /// flat shape vector defined by the op.
    pub shape: Vec<u32>,
    /// Hex blake3 of the weight bytes (so consumers can fetch from
    /// `artifacts/model-weights/{prefix}/{hash}` if they need the real data).
    pub weight_hash: Option<String>,
    /// Inlined input bytes, base64-encoded, when small enough (< 64 KiB).
    /// Larger inputs are uploaded as separate objects and referenced via
    /// `input_object_keys`.
    pub input_bytes_b64: Option<String>,
    /// Object-storage keys for inputs that were too large to inline.
    #[serde(default)]
    pub input_object_keys: Vec<String>,
    /// Hex blake3 of the input bytes — lets the replayer verify integrity.
    pub input_hash: String,
    /// Expected output, if the failure was a mismatch (otherwise None).
    pub expected_output_hash: Option<String>,
    /// Actual smid output hash.
    pub smid_output_hash: Option<String>,
    /// Free-form notes from the runner ("kernel not found", "nvcc rejected", etc).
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

/// Helper that writes the full capture bundle to object storage.
pub struct FailureStore<S: ObjectStore> {
    store: S,
}

impl<S: ObjectStore> FailureStore<S> {
    /// Wrap a backend.
    pub fn new(store: S) -> Self {
        Self { store }
    }

    /// Write the capture index. Logs / diffs / reproducer should be
    /// uploaded separately via `put_log`, `put_kernel_diff`, etc.
    pub async fn put_capture(&self, capture: &FailureCapture) -> Result<()> {
        let bytes = serde_json::to_vec_pretty(capture)?;
        self.store.put(&capture.storage_key(), bytes).await
    }

    /// Upload a log file (e.g. `"stdout.txt"`).
    pub async fn put_log(&self, run_id: &str, name: &str, contents: Vec<u8>) -> Result<String> {
        let key = FailureCapture::log_key(run_id, name);
        self.store.put(&key, contents).await?;
        Ok(key)
    }

    /// Upload the kernel-diff report.
    pub async fn put_kernel_diff(&self, report: &KernelDiffReport) -> Result<String> {
        let key = FailureCapture::kernel_diff_key_for(&report.run_id);
        let bytes = serde_json::to_vec_pretty(report)?;
        self.store.put(&key, bytes).await?;
        Ok(key)
    }

    /// Upload the compile log.
    pub async fn put_compile_log(&self, run_id: &str, contents: Vec<u8>) -> Result<String> {
        let key = FailureCapture::compile_log_key_for(run_id);
        self.store.put(&key, contents).await?;
        Ok(key)
    }

    /// Upload the emitted `.cu` source.
    pub async fn put_cu_source(&self, run_id: &str, contents: Vec<u8>) -> Result<String> {
        let key = FailureCapture::cu_source_key_for(run_id);
        self.store.put(&key, contents).await?;
        Ok(key)
    }

    /// Upload the PTX text.
    pub async fn put_ptx(&self, run_id: &str, contents: Vec<u8>) -> Result<String> {
        let key = FailureCapture::ptx_key_for(run_id);
        self.store.put(&key, contents).await?;
        Ok(key)
    }

    /// Upload the reproducer.
    pub async fn put_reproducer(&self, run_id: &str, repro: &Reproducer) -> Result<String> {
        let key = Reproducer::key_for(run_id);
        let bytes = serde_json::to_vec_pretty(repro)?;
        self.store.put(&key, bytes).await?;
        Ok(key)
    }

    /// Upload one reproducer without overwriting another failure from the
    /// same verifier run.
    pub async fn put_indexed_reproducer(
        &self,
        run_id: &str,
        index: usize,
        repro: &Reproducer,
    ) -> Result<String> {
        let key = Reproducer::indexed_key_for(run_id, index);
        let bytes = serde_json::to_vec_pretty(repro)?;
        self.store.put(&key, bytes).await?;
        Ok(key)
    }

    /// Read back a capture index.
    pub async fn get_capture(&self, run_id: &str) -> Result<Option<FailureCapture>> {
        let key = format!("runs/{run_id}/capture.json");
        match self.store.get(&key).await? {
            Some(bytes) => Ok(Some(serde_json::from_slice(&bytes)?)),
            None => Ok(None),
        }
    }

    /// Read back the reproducer.
    pub async fn get_reproducer(&self, run_id: &str) -> Result<Option<Reproducer>> {
        match self.store.get(&Reproducer::key_for(run_id)).await? {
            Some(bytes) => Ok(Some(serde_json::from_slice(&bytes)?)),
            None => Ok(None),
        }
    }

    /// Read back the kernel-diff report.
    pub async fn get_kernel_diff(&self, run_id: &str) -> Result<Option<KernelDiffReport>> {
        let key = FailureCapture::kernel_diff_key_for(run_id);
        match self.store.get(&key).await? {
            Some(bytes) => Ok(Some(serde_json::from_slice(&bytes)?)),
            None => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::InMemoryObjectStore;

    fn capture() -> FailureCapture {
        FailureCapture {
            run_id: "r1".into(),
            campaign: "nightly".into(),
            layer: "L1".into(),
            component_tags: vec!["kernel:matmul-tensorcore".into()],
            summary: "matmul output mismatch (max abs 0.12)".into(),
            captured_at: Utc::now(),
            log_keys: vec!["runs/r1/logs/stdout.txt".into()],
            kernel_diff_key: Some("runs/r1/kernel-diff.json".into()),
            compile_log_key: Some("runs/r1/compile.log".into()),
            reproducer_key: Some("runs/r1/reproducer.json".into()),
            reproducer_keys: vec!["runs/r1/reproducers/000.json".into()],
            cu_source_key: None,
            ptx_key: None,
            smid_git_sha: "abc".into(),
        }
    }

    #[tokio::test]
    async fn capture_roundtrip() {
        let store = FailureStore::new(InMemoryObjectStore::new());
        let c = capture();
        store.put_capture(&c).await.unwrap();
        let back = store.get_capture("r1").await.unwrap().unwrap();
        assert_eq!(back.run_id, "r1");
        assert_eq!(back.layer, "L1");
        assert_eq!(back.component_tags, vec!["kernel:matmul-tensorcore"]);
    }

    #[tokio::test]
    async fn kernel_diff_roundtrip() {
        let store = FailureStore::new(InMemoryObjectStore::new());
        let report = KernelDiffReport {
            run_id: "r1".into(),
            mismatches: vec![KernelMismatch {
                case_name: "matmul-16x16x16".into(),
                node_id: 3,
                kernel_name: "smid_kernel_3".into(),
                tag: "kernel:matmul-tensorcore".into(),
                dtypes: ["f16".into(), "f16".into(), "f16".into()],
                shape: vec![16, 16, 16],
                samples: vec![MismatchSample {
                    index: 0,
                    smid: 1.5,
                    reference: 1.4,
                    abs_diff: 0.1,
                    rel_diff: 0.0714,
                }],
                max_abs_error: 0.1,
                max_rel_error: 0.0714,
                error: None,
            }],
        };
        store.put_kernel_diff(&report).await.unwrap();
        let back = store.get_kernel_diff("r1").await.unwrap().unwrap();
        assert_eq!(back.mismatches.len(), 1);
        assert_eq!(back.mismatches[0].node_id, 3);
        assert_eq!(back.mismatches[0].case_name, "matmul-16x16x16");
    }

    #[tokio::test]
    async fn reproducer_roundtrip() {
        let store = FailureStore::new(InMemoryObjectStore::new());
        let repro = Reproducer {
            op_kind: "MatMul".into(),
            dtypes: ["f16".into(), "f16".into(), "f16".into()],
            shape: vec![16, 16, 16],
            weight_hash: Some("deadbeef".into()),
            input_bytes_b64: Some("AAAA".into()),
            input_object_keys: vec![],
            input_hash: "cafef00d".into(),
            expected_output_hash: Some("11111111".into()),
            smid_output_hash: Some("22222222".into()),
            notes: Some("first row off by 0.1".into()),
        };
        store.put_reproducer("r1", &repro).await.unwrap();
        let back = store.get_reproducer("r1").await.unwrap().unwrap();
        assert_eq!(back.op_kind, "MatMul");
        assert_eq!(back.shape, vec![16, 16, 16]);
        assert_eq!(back.notes.as_deref(), Some("first row off by 0.1"));
    }

    #[tokio::test]
    async fn indexed_reproducers_do_not_overwrite_each_other() {
        let backend = InMemoryObjectStore::new();
        let store = FailureStore::new(backend.clone());
        let mut first = Reproducer {
            op_kind: "Attention".into(),
            dtypes: ["f32".into(), "f32".into(), "f32".into()],
            shape: vec![4, 2, 8, 4],
            weight_hash: None,
            input_bytes_b64: Some("AAAA".into()),
            input_object_keys: vec![],
            input_hash: "first".into(),
            expected_output_hash: None,
            smid_output_hash: None,
            notes: Some("first failure".into()),
        };
        let first_key = store.put_indexed_reproducer("r1", 0, &first).await.unwrap();
        first.op_kind = "MatMul".into();
        first.input_hash = "second".into();
        let second_key = store.put_indexed_reproducer("r1", 1, &first).await.unwrap();

        assert_ne!(first_key, second_key);
        let first: Reproducer = serde_json::from_slice(
            &backend
                .get(&first_key)
                .await
                .unwrap()
                .expect("first exists"),
        )
        .unwrap();
        let second: Reproducer = serde_json::from_slice(
            &backend
                .get(&second_key)
                .await
                .unwrap()
                .expect("second exists"),
        )
        .unwrap();
        assert_eq!(first.op_kind, "Attention");
        assert_eq!(second.op_kind, "MatMul");
    }

    #[test]
    fn storage_key_layout() {
        assert_eq!(capture().storage_key(), "runs/r1/capture.json");
        assert_eq!(
            FailureCapture::log_key("r1", "stderr.txt"),
            "runs/r1/logs/stderr.txt"
        );
        assert_eq!(Reproducer::key_for("r1"), "runs/r1/reproducer.json");
        assert_eq!(
            Reproducer::indexed_key_for("r1", 7),
            "runs/r1/reproducers/007.json"
        );
        assert_eq!(
            FailureCapture::cu_source_key_for("r1"),
            "runs/r1/kernel_emit.cu"
        );
        assert_eq!(FailureCapture::ptx_key_for("r1"), "runs/r1/kernel_emit.ptx");
    }

    /// `.cu` / `.ptx` / `compile.log` round-trip through the store and
    /// the capture index records the keys when the L1 path opts in.
    #[tokio::test]
    async fn cu_ptx_log_roundtrip_and_capture_keys() {
        let store = FailureStore::new(InMemoryObjectStore::new());
        let cu_key = store
            .put_cu_source("r1", b"// .cu\n".to_vec())
            .await
            .unwrap();
        let ptx_key = store.put_ptx("r1", b".ptx body\n".to_vec()).await.unwrap();
        let log_key = store
            .put_compile_log("r1", b"nvcc ok\n".to_vec())
            .await
            .unwrap();
        assert_eq!(cu_key, "runs/r1/kernel_emit.cu");
        assert_eq!(ptx_key, "runs/r1/kernel_emit.ptx");
        assert_eq!(log_key, "runs/r1/compile.log");

        let mut c = capture();
        c.cu_source_key = Some(cu_key.clone());
        c.ptx_key = Some(ptx_key.clone());
        c.compile_log_key = Some(log_key.clone());
        store.put_capture(&c).await.unwrap();

        let back = store.get_capture("r1").await.unwrap().unwrap();
        assert_eq!(back.cu_source_key.as_deref(), Some(cu_key.as_str()));
        assert_eq!(back.ptx_key.as_deref(), Some(ptx_key.as_str()));
        assert_eq!(back.compile_log_key.as_deref(), Some(log_key.as_str()));
    }

    /// Captures written before the `cu_source_key` / `ptx_key` fields
    /// existed must still parse — they're declared `#[serde(default)]`.
    /// Belt-and-braces for the on-disk archive format.
    #[test]
    fn legacy_capture_json_parses() {
        let legacy = serde_json::json!({
            "run_id": "old",
            "campaign": "n/a",
            "layer": "L1",
            "summary": "legacy",
            "captured_at": "2025-01-01T00:00:00Z",
            "log_keys": [],
            "smid_git_sha": "abc",
        });
        let parsed: FailureCapture = serde_json::from_value(legacy).unwrap();
        assert_eq!(parsed.run_id, "old");
        assert!(parsed.cu_source_key.is_none());
        assert!(parsed.ptx_key.is_none());
    }
}
