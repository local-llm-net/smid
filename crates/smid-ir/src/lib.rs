//! Smid intermediate representation: typed SSA dataflow graph.
//!
//! This crate defines the IR contract that all other lanes depend on.
//! It is frozen at the end of Phase 0 week 4; changes require Lane A review.

#![warn(missing_docs)]

pub mod archive;
pub mod binary;
pub mod ir;
pub mod ops;
pub mod types;
pub mod weights;

pub use archive::*;
pub use ir::*;
pub use ops::*;
pub use types::*;
pub use weights::*;
