//! CUDA target descriptor.

/// GPU target configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct CudaTarget {
    /// SM architecture (e.g. 80 for A100, 90 for H100/H200).
    pub sm: u32,
    /// Human-readable SKU name (e.g. "h100-sxm-80gb").
    pub name: String,
    /// HBM bandwidth in GB/s (e.g. 3350 for H100, 4800 for H200).
    pub hbm_bandwidth_gb_s: u32,
}

impl CudaTarget {
    /// Parse a target SKU string into a `CudaTarget`.
    ///
    /// Supported SKUs:
    /// - `h100-sxm-80gb`
    /// - `h200-sxm-141gb`
    /// - `a100-sxm-40gb`
    /// - `a100-sxm-80gb`
    /// - `l4-24gb` (launch target)
    /// - `l40s`
    ///
    /// Architecture aliases select a representative SKU for that SM when no
    /// product SKU is named: `sm_90` → H100, `sm_80` → A100.
    /// `sm_89` alone is ambiguous (L4 and L40S share Ada); prefer an explicit
    /// SKU. For backward compatibility `sm_89` still resolves to L40S.
    pub fn from_sku(sku: &str) -> Option<Self> {
        match sku.to_lowercase().as_str() {
            "h100-sxm-80gb" | "h100" | "sm_90" => Some(Self {
                sm: 90,
                name: "h100-sxm-80gb".into(),
                hbm_bandwidth_gb_s: 3350,
            }),
            "h200-sxm-141gb" | "h200" => Some(Self {
                sm: 90,
                name: "h200-sxm-141gb".into(),
                hbm_bandwidth_gb_s: 4800,
            }),
            "a100-sxm-40gb" | "a100-sxm-80gb" | "a100" | "sm_80" => Some(Self {
                sm: 80,
                name: "a100-sxm-80gb".into(),
                hbm_bandwidth_gb_s: 2039,
            }),
            // NVIDIA L4: Ada Lovelace sm_89, 24 GB GDDR6 at 300 GB/s.
            "l4-24gb" | "l4" => Some(Self {
                sm: 89,
                name: "l4-24gb".into(),
                hbm_bandwidth_gb_s: 300,
            }),
            "l40s" | "sm_89" => Some(Self {
                sm: 89,
                name: "l40s".into(),
                hbm_bandwidth_gb_s: 864,
            }),
            _ => None,
        }
    }

    /// PTX architecture string (e.g. "sm_90").
    pub fn arch(&self) -> String {
        format!("sm_{}", self.sm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_h100() {
        let t = CudaTarget::from_sku("h100-sxm-80gb").unwrap();
        assert_eq!(t.sm, 90);
        assert_eq!(t.arch(), "sm_90");
        assert_eq!(t.hbm_bandwidth_gb_s, 3350);
    }

    #[test]
    fn parse_h200() {
        let t = CudaTarget::from_sku("h200-sxm-141gb").unwrap();
        assert_eq!(t.sm, 90);
        assert_eq!(t.arch(), "sm_90");
        assert_eq!(t.hbm_bandwidth_gb_s, 4800);
    }

    #[test]
    fn parse_a100() {
        let t = CudaTarget::from_sku("a100-sxm-80gb").unwrap();
        assert_eq!(t.sm, 80);
        assert_eq!(t.arch(), "sm_80");
        assert_eq!(t.hbm_bandwidth_gb_s, 2039);
    }

    #[test]
    fn parse_l4_launch_sku() {
        let t = CudaTarget::from_sku("l4-24gb").unwrap();
        assert_eq!(t.sm, 89);
        assert_eq!(t.name, "l4-24gb");
        assert_eq!(t.hbm_bandwidth_gb_s, 300);
        assert_eq!(CudaTarget::from_sku("l4").unwrap().name, "l4-24gb");
    }

    #[test]
    fn l4_and_l40s_share_sm_but_not_bandwidth() {
        let l4 = CudaTarget::from_sku("l4-24gb").unwrap();
        let l40s = CudaTarget::from_sku("l40s").unwrap();
        assert_eq!(l4.sm, l40s.sm);
        assert_ne!(l4.hbm_bandwidth_gb_s, l40s.hbm_bandwidth_gb_s);
        assert_ne!(l4.name, l40s.name);
    }

    #[test]
    fn parse_unknown() {
        assert!(CudaTarget::from_sku("rtx-4090").is_none());
    }

    #[test]
    fn architecture_aliases_resolve_to_canonical_skus() {
        for (alias, name, arch) in [
            ("sm_90", "h100-sxm-80gb", "sm_90"),
            ("sm_80", "a100-sxm-80gb", "sm_80"),
            ("sm_89", "l40s", "sm_89"),
        ] {
            let target = CudaTarget::from_sku(alias).unwrap();
            assert_eq!(target.name, name);
            assert_eq!(target.arch(), arch);
        }
    }
}
