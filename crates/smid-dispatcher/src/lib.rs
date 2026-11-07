//! Legacy CI dispatcher substrate (provider trait, cost store, hot-SKU).
//!
//! **Deprecated for the paid L4 path.** Live campaigns use
//! `smid-orchestrate` plus the Vast provider in `smid-cli`. Do not add new
//! call sites here; prefer retiring this crate or turning it into a thin
//! facade over orchestrate.
//!
//! Historically this crate orchestrated temporary GPU instances for CI.
//! Keeping the modules compiles for now so dependent experiments can migrate.

#![warn(missing_docs)]
#![deprecated(
    since = "0.1.0",
    note = "smid-dispatcher is orphaned on the paid L4 path; use smid-orchestrate + smid-cli"
)]

pub mod aws_spot;
pub mod cost;
pub mod hot_sku;
pub mod latitude;
pub mod provider;
pub mod queue;
pub mod sampler;
pub mod storage;
pub mod vastai_provider;

pub use aws_spot::*;
pub use cost::*;
pub use hot_sku::*;
pub use latitude::*;
pub use provider::*;
pub use queue::*;
pub use sampler::*;
pub use storage::*;
pub use vastai_provider::*;
