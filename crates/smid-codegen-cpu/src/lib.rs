//! CPU code generation: Cranelift + clang intrinsics.
//!
//! Cranelift for the bulk of CPU codegen. `cc-rs` + `clang` for AVX-512 / AMX / SVE2
//! hot kernels.

#![warn(missing_docs)]

pub mod apple;
pub mod emitter;
pub mod kernels;
pub mod layout;
pub mod target;

pub use apple::*;
pub use emitter::*;
pub use kernels::*;
pub use layout::*;
pub use target::*;
