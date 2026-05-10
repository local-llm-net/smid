//! Content-addressed cache: sled-backed index behind the `BlobStore` trait.
//!
//! The `BlobStore` abstraction allows migrating from sled to redb (or any other
//! embedded store) without touching downstream crates.

#![warn(missing_docs)]

pub mod refs;
pub mod sled_store;
pub mod store;

pub use refs::*;
pub use sled_store::*;
pub use store::*;
