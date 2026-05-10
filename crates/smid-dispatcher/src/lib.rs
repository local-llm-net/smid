//! CI dispatcher: job queue, provider trait, cost telemetry.
//!
//! The dispatcher orchestrates test and benchmark runs by provisioning
//! temporary instances from cloud providers (vast.ai, AWS spot, Latitude.sh).

#![warn(missing_docs)]

pub mod provider;
pub mod queue;

pub use provider::*;
pub use queue::*;
