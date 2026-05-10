//! Checkpoint ingestion: safetensors / GGUF / .pt → Smid IR + content-addressed weight store.

#![warn(missing_docs)]

pub mod checkpoint;
pub mod ir_builder;
pub mod pipeline;

pub use checkpoint::*;
pub use ir_builder::*;
pub use pipeline::*;
