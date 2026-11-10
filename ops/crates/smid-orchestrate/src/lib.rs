//! Autonomous campaign orchestrator.
//!
//! Drives a matrix of (model × GPU SKU × workload) jobs through the
//! following state machine, with hard cost ceilings and storage-safety
//! guarantees:
//!
//! ```text
//!   queued ─► dedup check ─► [hit]   ─► cached
//!                   │
//!                   └► [miss] ─► reserve
//!                                  │
//!                                  ▼
//!                              provision ─► install ─► compile
//!                                                         │
//!                                                         ▼
//!                                                       bench
//!                                                         │
//!                              ┌──────────────────────────┤
//!                              ▼                          ▼
//!                          uploading                    aborted
//!                              │                  (ceiling | idle | preempt)
//!                              ▼
//!                            done
//! ```
//!
//! The `provider::Provider` trait abstracts vast.ai so:
//!   * orchestrator tests can use `provider::stub::StubProvider`
//!   * production wires `provider::vastai::VastAiProvider` when the API
//!     surface lands.
//!
//! Storage safety:
//!
//!   * The orchestrator only ever calls `Provider::terminate_instance`,
//!     never `delete_volume`. Volumes stay attached to the user's vast.ai
//!     account between runs.
//!   * Pre-flight dedup against the object store prevents needlessly
//!     spinning up an instance.
//!   * A persistent heartbeat lets a future orchestrator detect and reap
//!     instances left behind by a crashed run.

#![warn(missing_docs)]

pub mod campaign;
pub mod ceiling;
pub mod inventory;
pub mod job;
pub mod layer;
pub mod orchestrator;
pub mod progress;
pub mod provider;
pub mod triage;
pub mod volume;
pub mod watchdog;

pub use campaign::{BenchmarkAcceptance, Campaign, CampaignJob};
pub use ceiling::{CeilingDecision, CostCeilings, SpendTracker};
pub use inventory::{FileEntry, VolumeInventory};
pub use job::{JobOutcome, JobReport};
pub use layer::{matches_any, tag, TestLayer};
pub use provider::{Provider, ProvisionRequest, ProvisionedInstance};
pub use triage::{TriageReport, TriageRow};
pub use volume::{ScratchDir, VolumeLayout};
pub use watchdog::IdleWatchdog;
