//! Key layout helpers — keep all path formatting in one place so the
//! orchestrator, dispatcher, and CLI never disagree about where a record
//! should live.

use blake3::Hash;

/// Kinds of content-addressed artifact stored under `artifacts/{kind}/`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArtifactKind {
    /// A compiled `.smid` binary.
    SmidBinary,
    /// An analysis bundle (`AnalysisBundle::to_bytes()` output).
    AnalysisBundle,
    /// A compiled GPU cubin or PTX, content-addressed by source hash.
    KernelCubin,
    /// Cached model weights (e.g. HF safetensors) when we want to avoid
    /// redownloading on a fresh instance.
    ModelWeights,
    /// Evidence-derived fail-closed runtime dispatch policy.
    RuntimePolicy,
}

impl ArtifactKind {
    fn as_str(self) -> &'static str {
        match self {
            ArtifactKind::SmidBinary => "smid-binary",
            ArtifactKind::AnalysisBundle => "analysis-bundle",
            ArtifactKind::KernelCubin => "kernel-cubin",
            ArtifactKind::ModelWeights => "model-weights",
            ArtifactKind::RuntimePolicy => "runtime-policy",
        }
    }
}

/// Content-addressed artifact path: `artifacts/{kind}/{hex_prefix}/{hex}`.
///
/// Splitting on the first two hex chars keeps directory listings sane
/// (no million-entry top-level directories on the bucket).
pub fn artifact_key(kind: ArtifactKind, hash: &Hash) -> String {
    let hex = hash.to_hex();
    let hex_str = hex.as_str();
    format!("artifacts/{}/{}/{}", kind.as_str(), &hex_str[..2], hex_str)
}

/// Dedup marker key. The job hash captures everything that should make
/// two runs equivalent: smid binary hash, GPU SKU, stable execution-spec
/// hash, and smid git sha.
pub fn dedup_key(job_hash: &Hash) -> String {
    format!("dedup/{}", job_hash.to_hex())
}

/// Per-run telemetry record key.
pub fn telemetry_key(run_id: &str) -> String {
    format!("runs/{run_id}/telemetry.json")
}

/// Per-run human-readable report key.
pub fn run_report_key(run_id: &str) -> String {
    format!("runs/{run_id}/report.md")
}

/// Per-run onstart log key — written by the onstart script
/// (`/var/log/smid-onstart.log` → `runs/{run_id}/logs/onstart.log`) and
/// mirrored into `report.md` by [`mirror_report`] so the per-case
/// `engine target=Cuda kernels_loaded=1` dispatch evidence survives the
/// object store-side cleanup that removes the standalone marker/log keys.
pub fn onstart_log_key(run_id: &str) -> String {
    format!("runs/{run_id}/logs/onstart.log")
}

/// Campaign-level dashboard key.
pub fn campaign_report_key(date: &str, campaign: &str) -> String {
    format!("reports/{date}/{campaign}.md")
}

/// Heartbeat record key for a given vast.ai instance id.
pub fn heartbeat_key(instance_id: &str) -> String {
    format!("heartbeats/{instance_id}.json")
}

/// Prefix used to list all heartbeats (orphan-detector scan).
pub const HEARTBEAT_PREFIX: &str = "heartbeats/";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn artifact_paths_split_by_hex_prefix() {
        let h = blake3::hash(b"abc");
        let key = artifact_key(ArtifactKind::SmidBinary, &h);
        assert!(key.starts_with("artifacts/smid-binary/"));
        assert!(
            artifact_key(ArtifactKind::RuntimePolicy, &h).starts_with("artifacts/runtime-policy/")
        );
        let hex = h.to_hex().to_string();
        assert!(key.ends_with(&hex));
        assert!(key.contains(&format!("/{}/", &hex[..2])));
    }

    #[test]
    fn dedup_key_uses_full_hex() {
        let h = blake3::hash(b"job");
        let key = dedup_key(&h);
        assert_eq!(key, format!("dedup/{}", h.to_hex()));
    }

    #[test]
    fn heartbeat_prefix_matches_keys() {
        let key = heartbeat_key("vast-123");
        assert!(key.starts_with(HEARTBEAT_PREFIX));
    }
}
