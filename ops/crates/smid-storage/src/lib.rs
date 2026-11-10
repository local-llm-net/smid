//! S3-compatible object-storage client for smid.
//!
//! The production deployment uses Hetzner Object Storage through the
//! canonical `SMID_STORAGE_*` environment contract. The implementation
//! remains S3-compatible so tests and explicit callers can supply another
//! endpoint with `S3ObjectStore::from_env`.
//!
//! # Key layout
//!
//! ```text
//! artifacts/{kind}/{blake3}            — content-addressed blobs
//!                                        kind ∈ {smid-binary, analysis-bundle,
//!                                                kernel-cubin, model-weights,
//!                                                runtime-policy}
//! dedup/{job_hash}                     — JSON marker pointing at a run_id whose
//!                                        result can be reused
//! runs/{run_id}/telemetry.json         — per-run TelemetryRecord
//! runs/{run_id}/report.md              — human-readable run report
//! reports/{date}/{campaign}.md         — aggregated dashboard per campaign
//! heartbeats/{instance_id}.json        — InstanceHeartbeat written every 30 s
//! ```
//!
//! There is no automatic TTL. Remote deletion is deliberately kept out of
//! unattended workflows; operators inventory first and delete explicitly.

#![warn(missing_docs)]

pub mod backend;
pub mod dedup;
pub mod failure;
pub mod heartbeat;
pub mod paths;
pub mod telemetry;

pub use backend::{hetzner_endpoint, ObjectStore, S3ObjectStore};
pub use dedup::{DedupEntry, DedupIndex};
pub use failure::{
    FailureCapture, FailureStore, KernelDiffReport, KernelMismatch, MismatchSample, Reproducer,
};
pub use heartbeat::{HeartbeatStore, InstanceHeartbeat};
pub use telemetry::{
    aggregate_economics, EconomicsGroupBy, EconomicsVerdict, EconomicsWindow, TelemetryRecord,
    TelemetryStore,
};
