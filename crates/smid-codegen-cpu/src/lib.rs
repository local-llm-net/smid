//! CPU code generation: Cranelift + clang intrinsics.
//!
//! Cranelift for the bulk of CPU codegen. `cc-rs` + `clang` for AVX-512 / AMX / SVE2
//! hot kernels.

#![warn(missing_docs)]

pub mod emitter;
pub mod target;

pub use emitter::*;
pub use target::*;
