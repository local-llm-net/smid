//! vast.ai API client.
//!
//! Either progenitor-generated from the Swagger spec, or hand-rolled for the
//! six endpoints we actually use (search, create, list, stop, destroy, logs).

#![warn(missing_docs)]

pub mod client;

pub use client::*;
