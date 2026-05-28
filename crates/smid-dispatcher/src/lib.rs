//! CI dispatcher: job queue, provider trait, cost telemetry.
//!
//! The dispatcher orchestrates test and benchmark runs by provisioning
//! temporary instances from cloud providers (vast.ai, AWS spot, Latitude.sh).

#![warn(missing_docs)]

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
