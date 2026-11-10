//! Quality evaluation, exactness tags, and storage-agnostic evidence types.
//!
//! This crate is part of the public research surface: paired quality checks,
//! component tags, and replayable mismatch artifacts without object-store
//! dependencies.

#![warn(missing_docs)]

pub mod evidence;
pub mod fingerprint;
pub mod regression;
pub mod suites;
pub mod tags;

pub use evidence::*;
pub use fingerprint::*;
pub use regression::*;
pub use suites::*;
