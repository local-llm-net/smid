//! S3-compatible object-storage client for smid.
//!
//! The default deployment uses Backblaze B2 (region `us-west-000`,
//! bucket `smid-test` for the smoke phase). The crate is provider-
//! agnostic — any S3-compatible endpoint works via
//! `S3ObjectStore::from_env(endpoint, bucket, region)`. Hetzner is
//! still supported via `from_hetzner_env()` for backward compatibility.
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
//! All deletions go through `delete_object`. There is no automatic TTL —
//! cleanup is explicit via the CLI (`smid storage gc-remote`).

#![warn(missing_docs)]

pub mod backend;
pub mod dedup;
pub mod failure;
pub mod heartbeat;
pub mod paths;
pub mod telemetry;

pub use backend::{b2_endpoint, hetzner_endpoint, ObjectStore, S3ObjectStore};
pub use dedup::{DedupEntry, DedupIndex};
pub use failure::{
    FailureCapture, FailureStore, KernelDiffReport, KernelMismatch, MismatchSample, Reproducer,
};
pub use heartbeat::{HeartbeatStore, InstanceHeartbeat};
pub use telemetry::{
    aggregate_economics, EconomicsGroupBy, EconomicsVerdict, EconomicsWindow, TelemetryRecord,
    TelemetryStore,
};
