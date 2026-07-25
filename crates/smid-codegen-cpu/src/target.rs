//! CPU target descriptor.

/// CPU target configuration with ISA-specific capabilities.
#[derive(Debug, Clone, PartialEq)]
pub struct CpuTarget {
    /// Target vendor (intel, amd, arm, apple).
    pub vendor: CpuVendor,
    /// Target architecture.
    pub arch: CpuArch,
    /// Micro-architecture name (e.g. "granite-rapids", "turin", "graviton4").
    pub uarch: String,
    /// DDR / HBM channels.
    pub memory_channels: u32,
    /// DDR speed in MT/s.
    pub ddr_speed_mts: u32,
    /// Number of sockets.
    pub sockets: u32,
    /// Cores per socket.
    pub cores_per_socket: u32,
    /// ISA capabilities.
    pub capabilities: CpuCapabilities,
}

/// CPU vendor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuVendor {
    /// Intel x86 processors.
    Intel,
    /// AMD x86 processors.
    Amd,
    /// ARM server processors.
    Arm,
    /// Apple Silicon processors.
    Apple,
}

/// Supported CPU architectures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuArch {
    /// x86 with Intel Advanced Matrix Extensions.
    X86Amx,
    /// x86 with AVX-512 vector extensions.
    X86Avx512,
    /// ARM with Scalable Vector Extension 2.
    ArmSve2,
}

/// Per-ISA capabilities.
#[derive(Debug, Clone, PartialEq)]
pub struct CpuCapabilities {
    /// Intel AMX capabilities (ignored on non-Intel).
    pub amx: Option<AmxCapabilities>,
    /// AMD AVX-512 capabilities (ignored on non-AMD).
    pub avx512: Option<Avx512Capabilities>,
    /// ARM SVE2 capabilities (ignored on non-ARM).
    pub sve2: Option<Sve2Capabilities>,
    /// Apple AMX / Accelerate (ignored on non-Apple).
    pub accelerate: bool,
}

/// Intel AMX tile capabilities.
#[derive(Debug, Clone, PartialEq)]
pub struct AmxCapabilities {
    /// BF16 tile support.
    pub bf16: bool,
    /// INT8 tile support.
    pub int8: bool,
    /// FP16 tile support (Granite Rapids+).
    pub fp16: bool,
    /// Tile register size (rows x cols) — 16x64 for AMX.
    pub tile_rows: u32,
    /// Number of scalar columns held by one AMX tile register.
    pub tile_cols: u32,
}

/// AMD AVX-512 capabilities.
#[derive(Debug, Clone, PartialEq)]
pub struct Avx512Capabilities {
    /// Full 512-bit AVX-512 or double-pumped 256-bit.
    pub mode: Avx512Mode,
    /// VNNI for INT8 GEMM.
    pub vnni: bool,
    /// Vector width in bits.
    pub vector_width_bits: u32,
}

/// AVX-512 execution mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Avx512Mode {
    /// Native 512-bit execution.
    Full,
    /// 256-bit execution double-pumped (Zen 4/5).
    DoublePumped,
}

/// ARM SVE2 capabilities.
#[derive(Debug, Clone, PartialEq)]
pub struct Sve2Capabilities {
    /// Number of SVE2 vector pipes.
    pub pipes: u8,
    /// SVE vector width in bits (e.g. 256, 512).
    pub width_bits: u32,
    /// BFloat16 support.
    pub bf16: bool,
    /// INT8 dot-product support.
    pub int8_dot: bool,
}

impl CpuTarget {
    /// Parse a target SKU string into a `CpuTarget`.
    ///
    /// Supported SKUs:
    /// - `granite-rapids` (Intel, AMX, 8-channel DDR5-6400)
    /// - `sapphire-rapids` (Intel, AMX, 8-channel DDR5-4800)
    /// - `emerald-rapids` (Intel, AMX, 8-channel DDR5-5600)
    /// - `turin` (AMD, AVX-512 Full, 12-channel DDR5-6000)
    /// - `genoa` (AMD, AVX-512 DoublePumped, 12-channel DDR5-4800)
    /// - `bergamo` (AMD, AVX-512 DoublePumped, 12-channel DDR5-4800)
    /// - `graviton4` (ARM, SVE2 4-pipe, 12-channel DDR5-5600)
    /// - `graviton3` (ARM, SVE2 1-pipe, 8-channel DDR5-4800)
    /// - `apple-m3` (Apple, Accelerate)
    /// - `apple-m4` (Apple, Accelerate)
    pub fn from_sku(sku: &str) -> Option<Self> {
        match sku.to_lowercase().as_str() {
            "granite-rapids" => Some(Self::granite_rapids()),
            "sapphire-rapids" => Some(Self::sapphire_rapids()),
            "emerald-rapids" => Some(Self::emerald_rapids()),
            "turin" => Some(Self::turin()),
            "genoa" => Some(Self::genoa()),
            "bergamo" => Some(Self::bergamo()),
            "graviton4" | "graviton-4" => Some(Self::graviton4()),
            "graviton3" | "graviton-3" => Some(Self::graviton3()),
            "apple-m3" | "apple_m3" => Some(Self::apple_m3()),
            "apple-m4" | "apple_m4" => Some(Self::apple_m4()),
            _ => None,
        }
    }

    /// Intel Granite Rapids (Xeon 6, AMX, BF16/INT8/FP16).
    pub fn granite_rapids() -> Self {
        Self {
            vendor: CpuVendor::Intel,
            arch: CpuArch::X86Amx,
            uarch: "granite-rapids".into(),
            memory_channels: 8,
            ddr_speed_mts: 6400,
            sockets: 1,
            cores_per_socket: 64,
            capabilities: CpuCapabilities {
                amx: Some(AmxCapabilities {
                    bf16: true,
                    int8: true,
                    fp16: true,
                    tile_rows: 16,
                    tile_cols: 64,
                }),
                avx512: None,
                sve2: None,
                accelerate: false,
            },
        }
    }

    /// Intel Sapphire Rapids (Xeon 4, AMX, BF16/INT8).
    pub fn sapphire_rapids() -> Self {
        Self {
            vendor: CpuVendor::Intel,
            arch: CpuArch::X86Amx,
            uarch: "sapphire-rapids".into(),
            memory_channels: 8,
            ddr_speed_mts: 4800,
            sockets: 1,
            cores_per_socket: 56,
            capabilities: CpuCapabilities {
                amx: Some(AmxCapabilities {
                    bf16: true,
                    int8: true,
                    fp16: false,
                    tile_rows: 16,
                    tile_cols: 64,
                }),
                avx512: None,
                sve2: None,
                accelerate: false,
            },
        }
    }

    /// Intel Emerald Rapids (Xeon 5, AMX, BF16/INT8).
    pub fn emerald_rapids() -> Self {
        Self {
            vendor: CpuVendor::Intel,
            arch: CpuArch::X86Amx,
            uarch: "emerald-rapids".into(),
            memory_channels: 8,
            ddr_speed_mts: 5600,
            sockets: 1,
            cores_per_socket: 64,
            capabilities: CpuCapabilities {
                amx: Some(AmxCapabilities {
                    bf16: true,
                    int8: true,
                    fp16: false,
                    tile_rows: 16,
                    tile_cols: 64,
                }),
                avx512: None,
                sve2: None,
                accelerate: false,
            },
        }
    }

    /// AMD Turin (Zen 5, AVX-512 Full, 12-channel DDR5).
    pub fn turin() -> Self {
        Self {
            vendor: CpuVendor::Amd,
            arch: CpuArch::X86Avx512,
            uarch: "turin".into(),
            memory_channels: 12,
            ddr_speed_mts: 6000,
            sockets: 1,
            cores_per_socket: 96,
            capabilities: CpuCapabilities {
                amx: None,
                avx512: Some(Avx512Capabilities {
                    mode: Avx512Mode::Full,
                    vnni: true,
                    vector_width_bits: 512,
                }),
                sve2: None,
                accelerate: false,
            },
        }
    }

    /// AMD Genoa (Zen 4, AVX-512 DoublePumped, 12-channel DDR5).
    pub fn genoa() -> Self {
        Self {
            vendor: CpuVendor::Amd,
            arch: CpuArch::X86Avx512,
            uarch: "genoa".into(),
            memory_channels: 12,
            ddr_speed_mts: 4800,
            sockets: 1,
            cores_per_socket: 96,
            capabilities: CpuCapabilities {
                amx: None,
                avx512: Some(Avx512Capabilities {
                    mode: Avx512Mode::DoublePumped,
                    vnni: true,
                    vector_width_bits: 256,
                }),
                sve2: None,
                accelerate: false,
            },
        }
    }

    /// AMD Bergamo (Zen 4c, AVX-512 DoublePumped, 12-channel DDR5).
    pub fn bergamo() -> Self {
        Self {
            vendor: CpuVendor::Amd,
            arch: CpuArch::X86Avx512,
            uarch: "bergamo".into(),
            memory_channels: 12,
            ddr_speed_mts: 4800,
            sockets: 1,
            cores_per_socket: 128,
            capabilities: CpuCapabilities {
                amx: None,
                avx512: Some(Avx512Capabilities {
                    mode: Avx512Mode::DoublePumped,
                    vnni: true,
                    vector_width_bits: 256,
                }),
                sve2: None,
                accelerate: false,
            },
        }
    }

    /// AWS Graviton 4 (Neoverse-V2, SVE2 4-pipe, 12-channel DDR5).
    pub fn graviton4() -> Self {
        Self {
            vendor: CpuVendor::Arm,
            arch: CpuArch::ArmSve2,
            uarch: "graviton4".into(),
            memory_channels: 12,
            ddr_speed_mts: 5600,
            sockets: 1,
            cores_per_socket: 96,
            capabilities: CpuCapabilities {
                amx: None,
                avx512: None,
                sve2: Some(Sve2Capabilities {
                    pipes: 4,
                    width_bits: 256,
                    bf16: true,
                    int8_dot: true,
                }),
                accelerate: false,
            },
        }
    }

    /// AWS Graviton 3 (Neoverse-V1, SVE2 1-pipe, 8-channel DDR5).
    pub fn graviton3() -> Self {
        Self {
            vendor: CpuVendor::Arm,
            arch: CpuArch::ArmSve2,
            uarch: "graviton3".into(),
            memory_channels: 8,
            ddr_speed_mts: 4800,
            sockets: 1,
            cores_per_socket: 64,
            capabilities: CpuCapabilities {
                amx: None,
                avx512: None,
                sve2: Some(Sve2Capabilities {
                    pipes: 1,
                    width_bits: 256,
                    bf16: true,
                    int8_dot: true,
                }),
                accelerate: false,
            },
        }
    }

    /// Apple M3 (dev-only, Accelerate framework).
    pub fn apple_m3() -> Self {
        Self {
            vendor: CpuVendor::Apple,
            arch: CpuArch::ArmSve2,
            uarch: "apple-m3".into(),
            memory_channels: 8,
            ddr_speed_mts: 6400,
            sockets: 1,
            cores_per_socket: 12,
            capabilities: CpuCapabilities {
                amx: None,
                avx512: None,
                sve2: Some(Sve2Capabilities {
                    pipes: 2,
                    width_bits: 128,
                    bf16: true,
                    int8_dot: true,
                }),
                accelerate: true,
            },
        }
    }

    /// Apple M4 (dev-only, Accelerate framework).
    pub fn apple_m4() -> Self {
        Self {
            vendor: CpuVendor::Apple,
            arch: CpuArch::ArmSve2,
            uarch: "apple-m4".into(),
            memory_channels: 8,
            ddr_speed_mts: 7500,
            sockets: 1,
            cores_per_socket: 14,
            capabilities: CpuCapabilities {
                amx: None,
                avx512: None,
                sve2: Some(Sve2Capabilities {
                    pipes: 2,
                    width_bits: 128,
                    bf16: true,
                    int8_dot: true,
                }),
                accelerate: true,
            },
        }
    }

    /// Theoretical peak memory bandwidth in GB/s.
    ///
    /// `channels * speed_mts * bytes_per_transfer / 1000`
    /// DDR5 is 64 bits per channel = 8 bytes per transfer.
    /// `speed_mts` is in MT/s (millions), so `channels * MT/s * 8 / 1000 = GB/s`.
    pub fn theoretical_bw_gb_s(&self) -> f64 {
        self.memory_channels as f64 * self.ddr_speed_mts as f64 * 8.0 / 1000.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_granite_rapids() {
        let t = CpuTarget::from_sku("granite-rapids").unwrap();
        assert_eq!(t.vendor, CpuVendor::Intel);
        assert_eq!(t.arch, CpuArch::X86Amx);
        assert_eq!(t.memory_channels, 8);
        let amx = t.capabilities.amx.as_ref().unwrap();
        assert!(amx.bf16);
        assert!(amx.int8);
        assert!(amx.fp16);
        assert_eq!(amx.tile_rows, 16);
        assert_eq!(amx.tile_cols, 64);
    }

    #[test]
    fn parse_turin() {
        let t = CpuTarget::from_sku("turin").unwrap();
        assert_eq!(t.vendor, CpuVendor::Amd);
        assert_eq!(t.arch, CpuArch::X86Avx512);
        assert_eq!(t.memory_channels, 12);
        let avx = t.capabilities.avx512.as_ref().unwrap();
        assert_eq!(avx.mode, Avx512Mode::Full);
        assert!(avx.vnni);
        assert_eq!(avx.vector_width_bits, 512);
    }

    #[test]
    fn parse_genoa() {
        let t = CpuTarget::from_sku("genoa").unwrap();
        assert_eq!(t.vendor, CpuVendor::Amd);
        assert_eq!(t.arch, CpuArch::X86Avx512);
        let avx = t.capabilities.avx512.as_ref().unwrap();
        assert_eq!(avx.mode, Avx512Mode::DoublePumped);
    }

    #[test]
    fn parse_graviton4() {
        let t = CpuTarget::from_sku("graviton4").unwrap();
        assert_eq!(t.vendor, CpuVendor::Arm);
        assert_eq!(t.arch, CpuArch::ArmSve2);
        assert_eq!(t.memory_channels, 12);
        let sve = t.capabilities.sve2.as_ref().unwrap();
        assert_eq!(sve.pipes, 4);
        assert_eq!(sve.width_bits, 256);
        assert!(sve.bf16);
    }

    #[test]
    fn parse_apple_m4() {
        let t = CpuTarget::from_sku("apple-m4").unwrap();
        assert_eq!(t.vendor, CpuVendor::Apple);
        assert!(t.capabilities.accelerate);
        assert!(t.capabilities.sve2.as_ref().unwrap().bf16);
    }

    #[test]
    fn theoretical_bw_sanity() {
        let t = CpuTarget::granite_rapids();
        // 8 channels * 6400 MT/s * 8 bytes = 409.6 GB/s
        assert!((t.theoretical_bw_gb_s() - 409.6).abs() < 1.0);
    }

    #[test]
    fn parse_unknown() {
        assert!(CpuTarget::from_sku("unknown-cpu").is_none());
    }
}
