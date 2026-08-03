//! cuBLASLt integration for fast GEMM at runtime.
//!
//! Planning helpers for a future selection-aware cuBLASLt lowering.
//!
//! The production runtime currently executes Smid's emitted CUDA kernels; it
//! does not consume [`MatmulBackend::CublasLt`]. Callers must therefore expose
//! cuBLASLt as an applicable algorithm only after they also provide that
//! executable lowering. Keeping the shape/target policy here makes that future
//! integration testable without pretending the planning decision is active.

use smid_ir::ops::{DType, MatMul};

use crate::autotune::{MatmulKey, TileConfig, TileShapeDatabase};

/// Compile-time decision for a matmul node.
#[derive(Debug, Clone, PartialEq)]
pub enum MatmulBackend {
    /// Emit a naive reference CUDA kernel ( Phase 1 default for small shapes).
    NaiveKernel,
    /// Use cuBLASLt at runtime with the given tile configuration.
    ///
    /// Reserved for a future `.smid` backend entry and runtime dispatch.
    CublasLt(TileConfig),
}

/// Select the best backend for a `MatMul` node.
///
/// Phase 1 heuristic:
/// - If the shape is in the tile database and estimated TFLOPS > 100,
///   use cuBLASLt.
/// - Otherwise, emit a naive kernel.
///
/// This is a conservative policy; Phase 2 will expand it with
/// empirical micro-benchmarks.
pub fn select_backend(
    matmul: &MatMul,
    tile_db: &TileShapeDatabase,
    arch: &str,
    sku: &str,
) -> MatmulBackend {
    let key = MatmulKey::with_sku(matmul.m, matmul.n, matmul.k, matmul.a_dtype, arch, sku);
    if let Some(cfg) = tile_db.lookup(&key) {
        if cfg.estimated_tflops >= 100.0 {
            return MatmulBackend::CublasLt(cfg.clone());
        }
    }
    MatmulBackend::NaiveKernel
}

/// Build a `cudarc::cublaslt::MatmulConfig` from a Smid `MatMul`.
///
/// This function is intended for the **runtime** (`smid-runtime`),
/// which has an active `CudaDevice` and `CudaBlasLT` handle.
///
/// Phase 1: returns the config struct; real execution is in the runtime.
#[cfg(feature = "runtime")]
pub fn build_cudarc_config(matmul: &MatMul, _tile: &TileConfig) -> cudarc::cublaslt::MatmulConfig {
    cudarc::cublaslt::MatmulConfig {
        transa: false,
        transb: false,
        m: matmul.m as u64,
        n: matmul.n as u64,
        k: matmul.k as u64,
        alpha: 1.0,
        lda: matmul.k as i64,
        ldb: matmul.n as i64,
        beta: 0.0,
        ldc: matmul.n as i64,
        stride_a: None,
        stride_b: None,
        stride_c: None,
        stride_bias: None,
        batch_size: None,
    }
}

/// Map a Smid `DType` to a cuBLASLt `cudaDataType`.
///
/// Runtime helper; compile-time only for metadata generation.
pub fn dtype_to_cuda_data_type(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "CUDA_R_32F",
        DType::F16 => "CUDA_R_16F",
        DType::Bf16 => "CUDA_R_16BF",
        DType::F8e4m3 => "CUDA_R_8F_E4M3",
        DType::F8e5m2 => "CUDA_R_8F_E5M2",
        DType::I32 => "CUDA_R_32I",
        DType::I8 => "CUDA_R_8I",
        DType::U8 => "CUDA_R_8U",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use smid_ir::ops::DType;

    #[test]
    fn select_backend_prefers_cublaslt_for_large_shapes() {
        let db = crate::autotune::default_tile_database();
        let matmul = MatMul {
            m: 4096,
            n: 4096,
            k: 4096,
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            c_dtype: DType::F16,
            b_is_weight: true,
            weight_name: None,
        };
        let backend = select_backend(&matmul, &db, "sm_90", "h100-sxm-80gb");
        assert!(
            matches!(backend, MatmulBackend::CublasLt(_)),
            "4096x4096x4096 f16 on sm_90 should use cuBLASLt"
        );
    }

    #[test]
    fn select_backend_falls_back_to_naive_for_unknown_shapes() {
        let db = crate::autotune::default_tile_database();
        let matmul = MatMul {
            m: 7,
            n: 13,
            k: 29,
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            c_dtype: DType::F16,
            b_is_weight: true,
            weight_name: None,
        };
        let backend = select_backend(&matmul, &db, "sm_90", "h100-sxm-80gb");
        assert_eq!(backend, MatmulBackend::NaiveKernel);
    }

    #[test]
    fn select_backend_falls_back_for_small_tflops() {
        // Single-token decode on A100 has ~60 TFlops, below threshold.
        let db = crate::autotune::default_tile_database();
        let matmul = MatMul {
            m: 1,
            n: 4096,
            k: 4096,
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            c_dtype: DType::F16,
            b_is_weight: true,
            weight_name: None,
        };
        let backend = select_backend(&matmul, &db, "sm_80", "");
        assert_eq!(backend, MatmulBackend::NaiveKernel);
    }

    #[test]
    fn select_backend_h200_decode_uses_sku_entry() {
        // H200 single-token decode has 160 TFlops in the SKU-specific entry.
        let db = crate::autotune::default_tile_database();
        let matmul = MatMul {
            m: 1,
            n: 4096,
            k: 4096,
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            c_dtype: DType::F16,
            b_is_weight: true,
            weight_name: None,
        };
        let backend = select_backend(&matmul, &db, "sm_90", "h200-sxm-141gb");
        assert!(
            matches!(backend, MatmulBackend::CublasLt(_)),
            "H200 decode should use cuBLASLt via SKU-specific entry"
        );
    }

    #[test]
    fn select_backend_h200_falls_back_to_h100_when_no_sku_entry() {
        // Square matmul on H200 falls back to H100 entry (same compute die).
        let db = crate::autotune::default_tile_database();
        let matmul = MatMul {
            m: 4096,
            n: 4096,
            k: 4096,
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            c_dtype: DType::F16,
            b_is_weight: true,
            weight_name: None,
        };
        let backend = select_backend(&matmul, &db, "sm_90", "h200-sxm-141gb");
        assert!(
            matches!(backend, MatmulBackend::CublasLt(_)),
            "H200 square matmul should fall back to arch-only H100 entry"
        );
    }
}
