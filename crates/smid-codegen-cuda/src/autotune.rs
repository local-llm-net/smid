//! Tile-shape autotuner: hand-tuned lookup table for cuBLASLt configurations.
//!
//! Phase 1 uses a static database of known-good tile shapes per
//! `(M, N, K, dtype, arch)` configuration. Phase 2 will add
//! empirical autotuning (running micro-benchmarks to discover
/// the best shape).
use serde::{Deserialize, Serialize};
use smid_ir::ops::DType;
use std::collections::HashMap;

/// Unique key for a matmul configuration.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MatmulKey {
    /// M dimension.
    pub m: u32,
    /// N dimension.
    pub n: u32,
    /// K dimension.
    pub k: u32,
    /// Data type label ("f16", "bf16", "f32").
    pub dtype: String,
    /// Target architecture ("sm_80", "sm_90").
    pub arch: String,
    /// Target SKU (e.g. "h100-sxm-80gb", "h200-sxm-141gb").
    /// Empty string means "any SKU with this arch".
    pub sku: String,
}

impl MatmulKey {
    /// Build a key from raw matmul parameters.
    pub fn new(m: u32, n: u32, k: u32, dtype: DType, arch: &str) -> Self {
        Self::with_sku(m, n, k, dtype, arch, "")
    }

    /// Build a key with a specific target SKU.
    pub fn with_sku(m: u32, n: u32, k: u32, dtype: DType, arch: &str, sku: &str) -> Self {
        let dtype_label = match dtype {
            DType::F16 => "f16",
            DType::Bf16 => "bf16",
            DType::F32 => "f32",
            _ => "other",
        };
        Self {
            m,
            n,
            k,
            dtype: dtype_label.into(),
            arch: arch.into(),
            sku: sku.into(),
        }
    }
}

/// Tile configuration for a single matmul shape.
///
/// These values are passed to cuBLASLt or CUTLASS to select the
/// specific tile dimensions, warp layout, and pipeline depth.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TileConfig {
    /// Tile dimension in M (e.g. 128).
    pub tile_m: u32,
    /// Tile dimension in N (e.g. 256).
    pub tile_n: u32,
    /// Tile dimension in K (e.g. 32).
    pub tile_k: u32,
    /// Warps per tile in M.
    pub warp_m: u32,
    /// Warps per tile in N.
    pub warp_n: u32,
    /// Pipeline stages (e.g. 3 for H100).
    pub stages: u32,
    /// Estimated relative throughput (higher = faster).
    pub estimated_tflops: f32,
}

/// Database of preferred tile shapes.
///
/// Phase 1: seeded with hand-tuned defaults for Llama-family shapes
/// on H100 (`sm_90`) and A100 (`sm_80`).
#[derive(Debug, Clone, Default)]
pub struct TileShapeDatabase {
    entries: HashMap<MatmulKey, TileConfig>,
}

impl TileShapeDatabase {
    /// Create an empty database.
    pub fn new() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }

    /// Look up the best tile config for a matmul key.
    ///
    /// Tries an exact match (including SKU) first, then falls back to
    /// arch-only match (sku = "").
    pub fn lookup(&self, key: &MatmulKey) -> Option<&TileConfig> {
        if let Some(cfg) = self.entries.get(key) {
            return Some(cfg);
        }
        if !key.sku.is_empty() {
            let fallback = MatmulKey {
                sku: String::new(),
                ..key.clone()
            };
            if let Some(cfg) = self.entries.get(&fallback) {
                return Some(cfg);
            }
        }
        None
    }

    /// Insert or overwrite a tile config.
    pub fn insert(&mut self, key: MatmulKey, config: TileConfig) {
        self.entries.insert(key, config);
    }

    /// Load a database from JSON bytes.
    ///
    /// JSON format is a list of objects with `key` and `config` fields
    /// (serializing HashMap with struct keys directly is not supported
    /// by serde_json, so we use an intermediate Vec representation).
    pub fn from_json(bytes: &[u8]) -> Result<Self, serde_json::Error> {
        let flat: Vec<(MatmulKey, TileConfig)> = serde_json::from_slice(bytes)?;
        let mut db = Self::new();
        for (k, v) in flat {
            db.insert(k, v);
        }
        Ok(db)
    }

    /// Serialize to JSON bytes.
    pub fn to_json(&self) -> Result<Vec<u8>, serde_json::Error> {
        let flat: Vec<(&MatmulKey, &TileConfig)> = self.entries.iter().collect();
        serde_json::to_vec_pretty(&flat)
    }

    /// Returns the number of entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns true if the database has no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Build the Phase 1 default database with hand-tuned entries.
///
/// These values are conservative estimates based on publicly documented
/// CUTLASS/cuBLASLt performance for Ampere and Hopper.
pub fn default_tile_database() -> TileShapeDatabase {
    let mut db = TileShapeDatabase::new();

    // H100 (sm_90) — FP16/BF16 tensor-core defaults.
    // Square self-attention projections: 4096 x 4096 x 4096.
    db.insert(
        MatmulKey::new(4096, 4096, 4096, DType::F16, "sm_90"),
        TileConfig {
            tile_m: 128,
            tile_n: 256,
            tile_k: 64,
            warp_m: 2,
            warp_n: 4,
            stages: 3,
            estimated_tflops: 800.0,
        },
    );
    db.insert(
        MatmulKey::new(4096, 4096, 4096, DType::Bf16, "sm_90"),
        TileConfig {
            tile_m: 128,
            tile_n: 256,
            tile_k: 64,
            warp_m: 2,
            warp_n: 4,
            stages: 3,
            estimated_tflops: 800.0,
        },
    );

    // MLP gate/up projection: 4096 x 11008 x 4096.
    db.insert(
        MatmulKey::new(4096, 11008, 4096, DType::F16, "sm_90"),
        TileConfig {
            tile_m: 128,
            tile_n: 256,
            tile_k: 64,
            warp_m: 2,
            warp_n: 4,
            stages: 3,
            estimated_tflops: 780.0,
        },
    );
    db.insert(
        MatmulKey::new(4096, 11008, 4096, DType::Bf16, "sm_90"),
        TileConfig {
            tile_m: 128,
            tile_n: 256,
            tile_k: 64,
            warp_m: 2,
            warp_n: 4,
            stages: 3,
            estimated_tflops: 780.0,
        },
    );

    // MLP down projection: 11008 x 4096 x 4096.
    db.insert(
        MatmulKey::new(11008, 4096, 4096, DType::F16, "sm_90"),
        TileConfig {
            tile_m: 256,
            tile_n: 128,
            tile_k: 64,
            warp_m: 4,
            warp_n: 2,
            stages: 3,
            estimated_tflops: 780.0,
        },
    );

    // Single-token decode (batch=1): 1 x 4096 x 4096.
    db.insert(
        MatmulKey::new(1, 4096, 4096, DType::F16, "sm_90"),
        TileConfig {
            tile_m: 16,
            tile_n: 256,
            tile_k: 64,
            warp_m: 1,
            warp_n: 4,
            stages: 3,
            estimated_tflops: 120.0,
        },
    );

    // LM head: 1 x 32000 x 4096.
    db.insert(
        MatmulKey::new(1, 32000, 4096, DType::F16, "sm_90"),
        TileConfig {
            tile_m: 16,
            tile_n: 256,
            tile_k: 64,
            warp_m: 1,
            warp_n: 4,
            stages: 3,
            estimated_tflops: 100.0,
        },
    );

    // --- H200 (sm_90) fast-follow entries ---
    // Same compute die as H100; HBM bandwidth is ~1.43x higher.
    // Memory-bound shapes (decode, LM head) get proportionally higher
    // throughput estimates so the scheduler prefers them on H200.

    // H200: square self-attention projections (compute-bound, similar to H100).
    db.insert(
        MatmulKey::with_sku(4096, 4096, 4096, DType::F16, "sm_90", "h200-sxm-141gb"),
        TileConfig {
            tile_m: 128,
            tile_n: 256,
            tile_k: 64,
            warp_m: 2,
            warp_n: 4,
            stages: 3,
            estimated_tflops: 820.0,
        },
    );

    // H200: single-token decode (memory-bound, ~1.3x H100).
    db.insert(
        MatmulKey::with_sku(1, 4096, 4096, DType::F16, "sm_90", "h200-sxm-141gb"),
        TileConfig {
            tile_m: 16,
            tile_n: 256,
            tile_k: 64,
            warp_m: 1,
            warp_n: 4,
            stages: 3,
            estimated_tflops: 160.0,
        },
    );

    // H200: LM head (memory-bound, ~1.3x H100).
    db.insert(
        MatmulKey::with_sku(1, 32000, 4096, DType::F16, "sm_90", "h200-sxm-141gb"),
        TileConfig {
            tile_m: 16,
            tile_n: 256,
            tile_k: 64,
            warp_m: 1,
            warp_n: 4,
            stages: 3,
            estimated_tflops: 135.0,
        },
    );

    // A100 (sm_80) — similar shapes, slightly lower tile_k due to smaller L2.
    db.insert(
        MatmulKey::new(4096, 4096, 4096, DType::F16, "sm_80"),
        TileConfig {
            tile_m: 128,
            tile_n: 256,
            tile_k: 32,
            warp_m: 2,
            warp_n: 4,
            stages: 2,
            estimated_tflops: 312.0,
        },
    );
    db.insert(
        MatmulKey::new(4096, 4096, 4096, DType::Bf16, "sm_80"),
        TileConfig {
            tile_m: 128,
            tile_n: 256,
            tile_k: 32,
            warp_m: 2,
            warp_n: 4,
            stages: 2,
            estimated_tflops: 312.0,
        },
    );

    db.insert(
        MatmulKey::new(1, 4096, 4096, DType::F16, "sm_80"),
        TileConfig {
            tile_m: 16,
            tile_n: 256,
            tile_k: 32,
            warp_m: 1,
            warp_n: 4,
            stages: 2,
            estimated_tflops: 60.0,
        },
    );

    db
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_database_has_entries() {
        let db = default_tile_database();
        assert!(!db.is_empty());
    }

    #[test]
    fn lookup_square_matmul() {
        let db = default_tile_database();
        let key = MatmulKey::new(4096, 4096, 4096, DType::F16, "sm_90");
        let cfg = db
            .lookup(&key)
            .expect("4096x4096x4096 f16 sm_90 must exist");
        assert_eq!(cfg.tile_m, 128);
        assert_eq!(cfg.tile_n, 256);
    }

    #[test]
    fn lookup_missing_returns_none() {
        let db = default_tile_database();
        let key = MatmulKey::new(999, 999, 999, DType::F32, "sm_70");
        assert!(db.lookup(&key).is_none());
    }

    #[test]
    fn lookup_h200_decode_uses_sku_entry() {
        let db = default_tile_database();
        let key = MatmulKey::with_sku(1, 4096, 4096, DType::F16, "sm_90", "h200-sxm-141gb");
        let cfg = db.lookup(&key).expect("H200 decode entry must exist");
        assert_eq!(cfg.estimated_tflops, 160.0);
    }

    #[test]
    fn lookup_h200_square_uses_sku_entry() {
        let db = default_tile_database();
        let key = MatmulKey::with_sku(4096, 4096, 4096, DType::F16, "sm_90", "h200-sxm-141gb");
        let cfg = db.lookup(&key).expect("H200 square entry must exist");
        assert_eq!(cfg.estimated_tflops, 820.0);
    }

    #[test]
    fn lookup_h200_unknown_shape_falls_back_to_arch_entry() {
        let db = default_tile_database();
        // MLP gate/up: 4096 x 11008 x 4096 — has arch-only entry but no H200 SKU entry.
        let key = MatmulKey::with_sku(4096, 11008, 4096, DType::F16, "sm_90", "h200-sxm-141gb");
        let cfg = db
            .lookup(&key)
            .expect("fallback to arch-only entry must work");
        assert_eq!(cfg.estimated_tflops, 780.0);
    }

    #[test]
    fn json_roundtrip() {
        let mut db = TileShapeDatabase::new();
        db.insert(
            MatmulKey::new(32, 64, 128, DType::F16, "sm_90"),
            TileConfig {
                tile_m: 64,
                tile_n: 64,
                tile_k: 32,
                warp_m: 2,
                warp_n: 2,
                stages: 3,
                estimated_tflops: 50.0,
            },
        );
        let json = db.to_json().unwrap();
        let db2 = TileShapeDatabase::from_json(&json).unwrap();
        assert_eq!(db2.len(), 1);
        let key = MatmulKey::new(32, 64, 128, DType::F16, "sm_90");
        assert!(db2.lookup(&key).is_some());
    }
}
