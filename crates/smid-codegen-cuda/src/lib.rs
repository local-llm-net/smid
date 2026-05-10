//! GPU code generation: CUDA kernels via CUTLASS + nvcc.
//!
//! Emits `.cu` source files, compiles them to cubin with `nvcc`, and produces
//! the code sections that are linked into the final `.smid` binary.

#![warn(missing_docs)]

pub mod emitter;
pub mod target;

pub use emitter::*;
pub use target::*;
