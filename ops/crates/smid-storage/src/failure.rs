//! Failure capture uploads for optional lab tooling.
//!
//! Evidence schema types live in `smid_eval` so the research workspace does
//! not depend on object storage. This module only adds store helpers.

use anyhow::Result;

use crate::backend::ObjectStore;

pub use smid_eval::{FailureCapture, KernelDiffReport, KernelMismatch, MismatchSample, Reproducer};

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
    use chrono::Utc;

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
