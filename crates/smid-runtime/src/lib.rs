//! OpenAI-compatible inference runtime.
//!
//! Thin Rust process that loads a `.smid` binary, exposes an HTTP API,
//! manages a paged KV cache, handles continuous batching, and streams tokens.

#![warn(missing_docs)]

pub mod api;
pub mod cache;
pub mod chat_template;
pub mod dtype;
pub mod engine;
pub mod policy;
pub mod sampling;
pub mod scheduler;
pub mod server;

pub use api::*;
pub use cache::*;
pub use scheduler::*;
pub use server::*;
