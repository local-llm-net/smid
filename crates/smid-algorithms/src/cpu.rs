//! CPU-specific approximate algorithms.
//!
//! Phase 3: CPU is the primary home for LUT-style matmul (Maddness) because
//! gather+add is cheaper on CPU than GPU tensor cores.  INT8/VNNI paths
//! also favor CPU for decode-phase bandwidth wins.

use smid_ir::{ops::Op, weights::WeightRef};

use crate::{
    algorithm::{Algorithm, Applicability, Context, OpKind, Target},
    cost_model::CostEstimate,
    error_model::ErrorEstimate,
};

/// CPU-optimized Maddness-style LUT matmul.
///
/// On CPU the gather+add pattern is competitive with dense GEMM for
/// small-batch decode.  Registered with `can_apply: true` on CPU targets.
pub struct CpuMaddnessMatmul;

impl Algorithm for CpuMaddnessMatmul {
    fn op_kind(&self) -> OpKind {
        OpKind::MatMul
    }
    fn name(&self) -> &str {
        "cpu-maddness-matmul"
    }
    fn applicability(&self, _op: &Op, _ctx: &Context) -> Applicability {
        Applicability {
            can_apply: true,
            reason: None,
        }
    }
    fn cost_model(&self, _op: &Op, target: &Target) -> CostEstimate {
        let bw = target.hbm_bandwidth_gb_s as f64;
        if bw > 1000.0 {
            return CostEstimate {
                relative_cost: 9999.0,
            };
        }
        let reference_bw = 3350.0f64;
        let scale = reference_bw / bw.max(1.0);
        CostEstimate {
            relative_cost: 0.3 * scale,
        }
    }
    fn error_model(&self, _op: &Op, _weights: &WeightRef) -> ErrorEstimate {
        ErrorEstimate {
            max_abs_error: 0.02,
            max_rel_error: 0.05,
        }
    }
    fn declared_error(&self) -> ErrorEstimate {
        ErrorEstimate {
            max_abs_error: 0.02,
            max_rel_error: 0.05,
        }
    }
}

/// INT8 VNNI matmul for x86-64 CPUs with AVX-512 VNNI or AMX INT8.
///
/// Converts weights to INT8 and activations to INT8, accumulates in INT32,
/// then rescales to FP16.  Primarily a bandwidth win (INT8 weights are 2×
/// smaller than BF16) and a compute win on VNNI / AMX.
pub struct CpuInt8VnniMatmul;

impl Algorithm for CpuInt8VnniMatmul {
    fn op_kind(&self) -> OpKind {
        OpKind::MatMul
    }
    fn name(&self) -> &str {
        "cpu-int8-vnni-matmul"
    }
    fn applicability(&self, op: &Op, _ctx: &Context) -> Applicability {
        use smid_ir::ops::Op;
        if let Op::MatMul(m) = op {
            // INT8 is best for compute-bound shapes (large K) on CPU.
            if m.k >= 256 {
                return Applicability {
                    can_apply: true,
                    reason: None,
                };
            }
        }
        Applicability {
            can_apply: false,
            reason: Some("INT8 VNNI restricted to large K (compute-bound)".into()),
        }
    }
    fn cost_model(&self, _op: &Op, target: &Target) -> CostEstimate {
        let bw = target.hbm_bandwidth_gb_s as f64;
        if bw > 1000.0 {
            return CostEstimate {
                relative_cost: 9999.0,
            };
        }
        let reference_bw = 3350.0f64;
        let scale = reference_bw / bw.max(1.0);
        CostEstimate {
            relative_cost: 0.25 * scale,
        }
    }
    fn error_model(&self, _op: &Op, _weights: &WeightRef) -> ErrorEstimate {
        ErrorEstimate {
            max_abs_error: 0.01,
            max_rel_error: 0.03,
        }
    }
    fn declared_error(&self) -> ErrorEstimate {
        ErrorEstimate {
            max_abs_error: 0.01,
            max_rel_error: 0.03,
        }
    }
}

/// AMX-tile-friendly attention (softmax + matmul fused into AMX tiles).
///
/// On Granite Rapids, AMX BF16 tiles can compute attention scores and
/// weighted sums in a single tile program.  This is an exact algorithm
/// (no approximation) but requires AMX-capable hardware.
pub struct CpuAmxAttention;

impl Algorithm for CpuAmxAttention {
    fn op_kind(&self) -> OpKind {
        OpKind::Softmax
    }
    fn name(&self) -> &str {
        "cpu-amx-attention"
    }
    fn applicability(&self, _op: &Op, _ctx: &Context) -> Applicability {
        Applicability {
            can_apply: true,
            reason: None,
        }
    }
    fn cost_model(&self, _op: &Op, target: &Target) -> CostEstimate {
        let bw = target.hbm_bandwidth_gb_s as f64;
        if bw > 1000.0 {
            return CostEstimate {
                relative_cost: 9999.0,
            };
        }
        let reference_bw = 3350.0f64;
        let scale = reference_bw / bw.max(1.0);
        CostEstimate {
            relative_cost: 0.2 * scale,
        }
    }
    fn error_model(&self, _op: &Op, _weights: &WeightRef) -> ErrorEstimate {
        ErrorEstimate {
            max_abs_error: 0.0,
            max_rel_error: 0.0,
        }
    }
    fn declared_error(&self) -> ErrorEstimate {
        ErrorEstimate {
            max_abs_error: 0.0,
            max_rel_error: 0.0,
        }
    }
}

/// SVE2 FlashAttention-port for ARM CPUs.
///
/// Uses SVE2's predicated load/store and dot-product instructions to
/// implement online softmax attention with per-vector-length tiles.
pub struct CpuSve2FlashAttention;

impl Algorithm for CpuSve2FlashAttention {
    fn op_kind(&self) -> OpKind {
        OpKind::Softmax
    }
    fn name(&self) -> &str {
        "cpu-sve2-flash-attention"
    }
    fn applicability(&self, _op: &Op, _ctx: &Context) -> Applicability {
        Applicability {
            can_apply: true,
            reason: None,
        }
    }
    fn cost_model(&self, _op: &Op, target: &Target) -> CostEstimate {
        let bw = target.hbm_bandwidth_gb_s as f64;
        if bw > 1000.0 {
            return CostEstimate {
                relative_cost: 9999.0,
            };
        }
        let reference_bw = 3350.0f64;
        let scale = reference_bw / bw.max(1.0);
        CostEstimate {
            relative_cost: 0.25 * scale,
        }
    }
    fn error_model(&self, _op: &Op, _weights: &WeightRef) -> ErrorEstimate {
        ErrorEstimate {
            max_abs_error: 0.0,
            max_rel_error: 0.0,
        }
    }
    fn declared_error(&self) -> ErrorEstimate {
        ErrorEstimate {
            max_abs_error: 0.0,
            max_rel_error: 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use smid_ir::ops::{DType, MatMul, Op};

    #[test]
    fn cpu_maddness_applies() {
        let algo = CpuMaddnessMatmul;
        let op = Op::MatMul(MatMul {
            m: 1,
            n: 4096,
            k: 4096,
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            c_dtype: DType::F16,
            b_is_weight: true,
            weight_name: None,
        });
        let ctx = Context::default();
        assert!(algo.applicability(&op, &ctx).can_apply);
    }

    #[test]
    fn cpu_int8_applies_to_large_k() {
        let algo = CpuInt8VnniMatmul;
        let op = Op::MatMul(MatMul {
            m: 1,
            n: 4096,
            k: 512,
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            c_dtype: DType::F16,
            b_is_weight: true,
            weight_name: None,
        });
        let ctx = Context::default();
        assert!(algo.applicability(&op, &ctx).can_apply);

        let op_small = Op::MatMul(MatMul {
            m: 1,
            n: 4096,
            k: 128,
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            c_dtype: DType::F16,
            b_is_weight: true,
            weight_name: None,
        });
        assert!(!algo.applicability(&op_small, &ctx).can_apply);
    }

    #[test]
    fn cpu_amx_attention_zero_error() {
        let algo = CpuAmxAttention;
        let err = algo.declared_error();
        assert_eq!(err.max_rel_error, 0.0);
        assert_eq!(err.max_abs_error, 0.0);
    }

    #[test]
    fn cpu_sve2_attention_zero_error() {
        let algo = CpuSve2FlashAttention;
        let err = algo.declared_error();
        assert_eq!(err.max_rel_error, 0.0);
        assert_eq!(err.max_abs_error, 0.0);
    }

    #[test]
    fn cpu_cost_scales_with_bandwidth() {
        let algo = CpuMaddnessMatmul;
        // Use CPU targets (BW < 1000) to test cost scaling.
        let granite = Target {
            id: "granite-rapids".into(),
            hbm_bandwidth_gb_s: 410,
        };
        let graviton = Target {
            id: "graviton4".into(),
            hbm_bandwidth_gb_s: 205,
        };
        let cost_granite = algo
            .cost_model(
                &Op::MatMul(MatMul {
                    m: 1,
                    n: 4096,
                    k: 4096,
                    a_dtype: DType::F16,
                    b_dtype: DType::F16,
                    c_dtype: DType::F16,
                    b_is_weight: true,
                    weight_name: None,
                }),
                &granite,
            )
            .relative_cost;
        let cost_graviton = algo
            .cost_model(
                &Op::MatMul(MatMul {
                    m: 1,
                    n: 4096,
                    k: 4096,
                    a_dtype: DType::F16,
                    b_dtype: DType::F16,
                    c_dtype: DType::F16,
                    b_is_weight: true,
                    weight_name: None,
                }),
                &graviton,
            )
            .relative_cost;
        assert!(
            cost_graviton > cost_granite,
            "lower BW should have higher relative cost"
        );
    }

    #[test]
    fn cpu_algorithms_penalized_on_gpu() {
        let algo = CpuMaddnessMatmul;
        let h100 = Target {
            id: "h100".into(),
            hbm_bandwidth_gb_s: 3350,
        };
        let cost = algo
            .cost_model(
                &Op::MatMul(MatMul {
                    m: 1,
                    n: 4096,
                    k: 4096,
                    a_dtype: DType::F16,
                    b_dtype: DType::F16,
                    c_dtype: DType::F16,
                    b_is_weight: true,
                    weight_name: None,
                }),
                &h100,
            )
            .relative_cost;
        assert_eq!(
            cost, 9999.0,
            "CPU algorithms should be penalized on GPU targets"
        );
    }
}
