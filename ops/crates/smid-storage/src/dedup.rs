//! Dedup index: did we already run this job? If yes, skip the instance.

use anyhow::Result;
use blake3::Hash;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::backend::ObjectStore;
use crate::paths;

/// A dedup marker. Stored at `dedup/{job_hash}`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DedupEntry {
    /// The run that produced the cached result.
    pub run_id: String,
    /// When the run that produced this result finished.
    pub completed_at: DateTime<Utc>,
    /// smid commit sha that produced the result. Lets a CI gate
    /// invalidate the cache when smid itself changes meaningfully.
    pub smid_git_sha: String,
    /// Bonus: the resulting throughput, so quick listings can show
    /// what was cached without fetching the full telemetry.
    pub throughput_tok_s: f64,
}

/// Compute the canonical job hash from the four identity inputs.
///
/// Order is fixed (do not reshuffle — that would silently invalidate
/// every existing v2 dedup entry). `execution_spec_hash` must include the
/// model artifact, workload, layer, container image, and runtime environment.
pub fn job_hash(
    smid_binary_hash: &Hash,
    gpu_sku: &str,
    execution_spec_hash: &Hash,
    smid_git_sha: &str,
) -> Hash {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"smid-job-hash-v2\0");
    hasher.update(smid_binary_hash.as_bytes());
    hasher.update(b"\0");
    hasher.update(gpu_sku.as_bytes());
    hasher.update(b"\0");
    hasher.update(execution_spec_hash.as_bytes());
    hasher.update(b"\0");
    hasher.update(smid_git_sha.as_bytes());
    hasher.finalize()
}

/// Convenience wrapper for reading and writing dedup markers.
pub struct DedupIndex<S: ObjectStore> {
    store: S,
}

impl<S: ObjectStore> DedupIndex<S> {
    /// Construct an index over the given object-store backend.
    pub fn new(store: S) -> Self {
        Self { store }
    }

    /// Returns `Some(entry)` if we already have a cached result.
    pub async fn lookup(&self, job: &Hash) -> Result<Option<DedupEntry>> {
        match self.store.get(&paths::dedup_key(job)).await? {
            Some(bytes) => Ok(Some(serde_json::from_slice(&bytes)?)),
            None => Ok(None),
        }
    }

    /// Record a dedup hit for the given job hash.
    pub async fn record(&self, job: &Hash, entry: &DedupEntry) -> Result<()> {
        let bytes = serde_json::to_vec_pretty(entry)?;
        self.store.put(&paths::dedup_key(job), bytes).await
    }

    /// Drop a dedup marker. Used by `smid storage gc-remote --invalidate`.
    pub async fn invalidate(&self, job: &Hash) -> Result<()> {
        self.store.delete(&paths::dedup_key(job)).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::InMemoryObjectStore;

    #[test]
    fn job_hash_is_deterministic() {
        let a = job_hash(&blake3::hash(b"bin"), "h100", &blake3::hash(b"wl"), "sha1");
        let b = job_hash(&blake3::hash(b"bin"), "h100", &blake3::hash(b"wl"), "sha1");
        assert_eq!(a, b);
    }

    #[test]
    fn job_hash_differs_per_input() {
        let base = job_hash(&blake3::hash(b"bin"), "h100", &blake3::hash(b"wl"), "sha");
        assert_ne!(
            base,
            job_hash(&blake3::hash(b"bin2"), "h100", &blake3::hash(b"wl"), "sha")
        );
        assert_ne!(
            base,
            job_hash(&blake3::hash(b"bin"), "h200", &blake3::hash(b"wl"), "sha")
        );
        assert_ne!(
            base,
            job_hash(&blake3::hash(b"bin"), "h100", &blake3::hash(b"wl2"), "sha")
        );
        assert_ne!(
            base,
            job_hash(&blake3::hash(b"bin"), "h100", &blake3::hash(b"wl"), "sha2")
        );
    }

    #[tokio::test]
    async fn dedup_lookup_miss_then_hit_then_invalidate() {
        let idx = DedupIndex::new(InMemoryObjectStore::new());
        let job = blake3::hash(b"some-job");
        assert!(idx.lookup(&job).await.unwrap().is_none());

        idx.record(
            &job,
            &DedupEntry {
                run_id: "r1".into(),
                completed_at: Utc::now(),
                smid_git_sha: "abc".into(),
                throughput_tok_s: 1234.0,
            },
        )
        .await
        .unwrap();
        let hit = idx.lookup(&job).await.unwrap().unwrap();
        assert_eq!(hit.run_id, "r1");

        idx.invalidate(&job).await.unwrap();
        assert!(idx.lookup(&job).await.unwrap().is_none());
    }
}
