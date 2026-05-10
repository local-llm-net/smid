//! CPU target descriptor.

/// CPU target configuration.
pub struct CpuTarget {
    pub arch: CpuArch,
}

/// Supported CPU architectures.
pub enum CpuArch {
    X86Amx,
    X86Avx512,
    ArmSve2,
}
