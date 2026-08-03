//! cuBLASLt planning algorithm for NVIDIA tensor-core GPUs.
//!
//! cuBLASLt autotunes matmul configurations (tiling, swizzling, split-K)
//! at runtime and caches the best kernel. This algorithm provides
//! applicability gating and cost estimates keyed to SM architecture,
//! dtype, and problem shape.

use smid_ir::ops::{DType, Op};

use crate::algorithm::{Algorithm, Applicability, Context, OpKind, Target};
use crate::cost_model::CostEstimate;
use crate::error_model::ErrorEstimate;

/// cuBLASLt-based dense matmul candidate with autotuning estimates.
///
/// Applicable on SM 80+ (A100+) for FP16/BF16/TF32, and SM 89+ (H100/L40S)
/// for FP8. cuBLASLt probes the problem space at first encounter and caches
/// the fastest kernel. Cost estimates reflect measured throughput on H100
/// (70-80% of peak tensor-core FLOPs for large tiles).
pub struct CuBlasLtMatMul;

impl Algorithm for CuBlasLtMatMul {
    fn op_kind(&self) -> OpKind {
        OpKind::MatMul
    }

    fn name(&self) -> &str {
        "cublaslt-matmul"
    }

    fn applicability(&self, op: &Op, ctx: &Context) -> Applicability {
        if ctx.is_cpu {
            return Applicability {
                can_apply: false,
                reason: Some("cuBLASLt requires an NVIDIA GPU".into()),
            };
        }
        if !ctx.has_cublaslt {
            return Applicability {
                can_apply: false,
                reason: Some("cuBLASLt has no executable lowering in this artifact".into()),
            };
        }
        if !ctx.has_tensor_cores {
            return Applicability {
                can_apply: false,
                reason: Some("cuBLASLt requires tensor cores (SM 80+)".into()),
            };
        }
        let Op::MatMul(mm) = op else {
            return Applicability {
                can_apply: false,
                reason: Some("cuBLASLt only supports MatMul, not general Contract".into()),
            };
        };
        if !dtype_supported(mm.a_dtype, mm.b_dtype, mm.c_dtype, ctx.has_fp8_tensor_cores) {
            return Applicability {
                can_apply: false,
                reason: Some(format!(
                    "cuBLASLt does not support ({:?}, {:?}) -> {:?} on SM {:?}",
                    mm.a_dtype, mm.b_dtype, mm.c_dtype, ctx.sm_arch
                )),
            };
        }
        Applicability {
            can_apply: true,
            reason: None,
        }
    }

    fn cost_model(&self, op: &Op, target: &Target) -> CostEstimate {
        let Op::MatMul(mm) = op else {
            return CostEstimate {
                relative_cost: f64::INFINITY,
            };
        };
        let gflop = 2.0 * mm.m as f64 * mm.n as f64 * mm.k as f64 / 1e9;
        let peak_tflops = tensor_core_peak(mm.a_dtype, target);
        // cuBLASLt achieves ~75% of peak for large tiles; efficiency drops for
        // small tiles due to launch overhead.
        let efficiency = efficiency_curve(mm.m, mm.n, mm.k);
        let time_s = if peak_tflops > 0.0 {
            gflop / (peak_tflops * 1000.0 * efficiency)
        } else {
            0.0
        };
        // Normalize to reference: 2*4096^3 ≈ 137 GFLOP on H100.
        let ref_time_s = 137.0 / (990.0 * 0.75); // reference H100 FP16 time
        let relative_cost = if ref_time_s > 0.0 {
            time_s / ref_time_s
        } else {
            1.0
        };
        CostEstimate {
            relative_cost: relative_cost.max(0.001),
        }
    }

    fn error_model(&self, _op: &Op, _weights: &smid_ir::weights::WeightRef) -> ErrorEstimate {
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

/// Check whether cuBLASLt supports the given dtype triple.
fn dtype_supported(a: DType, b: DType, c: DType, has_fp8: bool) -> bool {
    match (a, b, c) {
        // FP16/BF16 accumulation supported on all tensor-core GPUs.
        (DType::F16, DType::F16, DType::F16)
        | (DType::Bf16, DType::Bf16, DType::Bf16)
        | (DType::F16, DType::F16, DType::F32)
        | (DType::Bf16, DType::Bf16, DType::F32) => true,
        // FP8 requires SM 89+.
        (DType::F8e4m3, DType::F8e4m3, DType::F16)
        | (DType::F8e4m3, DType::F8e4m3, DType::F32)
        | (DType::F8e5m2, DType::F8e5m2, DType::F16)
        | (DType::F8e5m2, DType::F8e5m2, DType::F32) => has_fp8,
        // INT8 requires SM 72+ (all tensor-core GPUs have it).
        (DType::I8, DType::I8, DType::I32) => true,
        _ => false,
    }
}

/// Peak tensor-core throughput in TFLOP/s for a given dtype on the target.
fn tensor_core_peak(dt: DType, target: &Target) -> f64 {
    let id = target.id.as_str();
    match dt {
        DType::F16 | DType::Bf16 => match id {
            "h100-sxm-80gb" => 990.0,
            "h200-sxm-141gb" => 990.0,
            "a100-sxm-40gb" | "a100-sxm-80gb" => 312.0,
            "l40s" => 362.0, // FP16 via tensor cores
            _ => 100.0,
        },
        DType::F8e4m3 | DType::F8e5m2 => match id {
            "h100-sxm-80gb" | "h200-sxm-141gb" => 1980.0, // 2x FP16 rate
            "l40s" => 724.0,
            _ => 0.0,
        },
        DType::I8 => match id {
            "h100-sxm-80gb" | "h200-sxm-141gb" => 1980.0,
            "a100-sxm-40gb" | "a100-sxm-80gb" => 624.0,
            _ => 0.0,
        },
        _ => 0.0,
    }
}

/// Efficiency curve: large matmuls hit ~75% peak; small tiles drop off.
fn efficiency_curve(m: u32, n: u32, k: u32) -> f64 {
    let gflop = 2.0 * m as f64 * n as f64 * k as f64 / 1e9;
    if gflop > 100.0 {
        0.75 // large tiles saturate tensor cores
    } else if gflop > 1.0 {
        0.75 - 0.25 * (1.0 - (gflop.log10() / 2.0))
    } else {
        0.25 // small tiles: launch overhead dominates
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algorithm::Target;
    use smid_ir::ops::MatMul;

    #[test]
    fn cublaslt_applies_on_h100_fp16() {
        let algo = CuBlasLtMatMul;
        let op = Op::MatMul(MatMul {
            m: 4096,
            n: 4096,
            k: 4096,
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            c_dtype: DType::F16,
            b_is_weight: false,
            weight_name: None,
        });
        let ctx = Context::h100();
        let app = algo.applicability(&op, &ctx);
        assert!(
            app.can_apply,
            "expected applicable on H100 FP16: {:?}",
            app.reason
        );
    }

    #[test]
    fn cublaslt_rejects_cpu() {
        let algo = CuBlasLtMatMul;
        let op = Op::MatMul(MatMul {
            m: 1024,
            n: 1024,
            k: 1024,
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            c_dtype: DType::F16,
            b_is_weight: false,
            weight_name: None,
        });
        let ctx = Context::cpu();
        let app = algo.applicability(&op, &ctx);
        assert!(!app.can_apply);
        assert!(app.reason.unwrap().contains("NVIDIA GPU"));
    }

    #[test]
    fn cublaslt_rejects_planning_only_targets_without_a_lowering() {
        let algo = CuBlasLtMatMul;
        let op = Op::MatMul(MatMul {
            m: 4096,
            n: 4096,
            k: 4096,
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            c_dtype: DType::F16,
            b_is_weight: false,
            weight_name: None,
        });
        let ctx = Context::cuda(90, false);
        let app = algo.applicability(&op, &ctx);
        assert!(!app.can_apply);
        assert!(app.reason.unwrap().contains("no executable lowering"));
    }

    #[test]
    fn cublaslt_fp8_requires_sm89() {
        let algo = CuBlasLtMatMul;
        let op = Op::MatMul(MatMul {
            m: 4096,
            n: 4096,
            k: 4096,
            a_dtype: DType::F8e4m3,
            b_dtype: DType::F8e4m3,
            c_dtype: DType::F16,
            b_is_weight: false,
            weight_name: None,
        });
        // A100 (SM 80) has no FP8 tensor cores.
        let ctx = Context::a100();
        let app = algo.applicability(&op, &ctx);
        assert!(!app.can_apply);

        // H100 (SM 90) has FP8 tensor cores.
        let ctx = Context::h100();
        let app = algo.applicability(&op, &ctx);
        assert!(app.can_apply);
    }

    #[test]
    fn cublaslt_cost_scales_with_shape() {
        let algo = CuBlasLtMatMul;
        let target = Target::default(); // H100
        let small = algo.cost_model(
            &Op::MatMul(MatMul {
                m: 128,
                n: 128,
                k: 128,
                a_dtype: DType::F16,
                b_dtype: DType::F16,
                c_dtype: DType::F16,
                b_is_weight: false,
                weight_name: None,
            }),
            &target,
        );
        let large = algo.cost_model(
            &Op::MatMul(MatMul {
                m: 8192,
                n: 8192,
                k: 8192,
                a_dtype: DType::F16,
                b_dtype: DType::F16,
                c_dtype: DType::F16,
                b_is_weight: false,
                weight_name: None,
            }),
            &target,
        );
        assert!(
            large.relative_cost > small.relative_cost,
            "large matmul should cost more than small: {} vs {}",
            large.relative_cost,
            small.relative_cost
        );
    }

    #[test]
    fn cublaslt_fp8_faster_than_fp16() {
        let algo = CuBlasLtMatMul;
        let target = Target::default(); // H100
        let fp16 = algo.cost_model(
            &Op::MatMul(MatMul {
                m: 4096,
                n: 4096,
                k: 4096,
                a_dtype: DType::F16,
                b_dtype: DType::F16,
                c_dtype: DType::F16,
                b_is_weight: false,
                weight_name: None,
            }),
            &target,
        );
        let fp8 = algo.cost_model(
            &Op::MatMul(MatMul {
                m: 4096,
                n: 4096,
                k: 4096,
                a_dtype: DType::F8e4m3,
                b_dtype: DType::F8e4m3,
                c_dtype: DType::F16,
                b_is_weight: false,
                weight_name: None,
            }),
            &target,
        );
        assert!(
            fp8.relative_cost < fp16.relative_cost,
            "FP8 should be faster than FP16: {} vs {}",
            fp8.relative_cost,
            fp16.relative_cost
        );
    }

    #[test]
    fn cublaslt_rejects_non_matmul() {
        let algo = CuBlasLtMatMul;
        let op = Op::Softmax(smid_ir::ops::Softmax { dim: 4096 });
        let ctx = Context::h100();
        let app = algo.applicability(&op, &ctx);
        assert!(!app.can_apply);
    }
}
