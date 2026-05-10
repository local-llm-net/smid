//! CUDA target descriptor.

/// GPU target configuration.
pub struct CudaTarget {
    pub sm: u32, // e.g., 90 for H100
}
