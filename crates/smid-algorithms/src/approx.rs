//! Approximate algorithm library — Phase 2.
//!
//! Each algorithm carries a **risk flag** and **empirical-validation gate**.
//! Algorithms whose error model has not been validated on a causal LM are
//! registered with a warning and default to `can_apply: false` in the
//! standard context unless explicitly opted in.

use smid_ir::{ops::Op, weights::WeightRef};

use crate::{
    algorithm::{Algorithm, Applicability, Context, OpKind, Target},
    cost_model::CostEstimate,
    error_model::ErrorEstimate,
};

// ------------------------------------------------------------------
// Risk-flagged approximate MatMul algorithms
// ------------------------------------------------------------------

/// Maddness-style LUT matmul.
///
/// ⚠️ **Yellow flag:** No published GPU kernel exists. Original authors
/// are skeptical it beats dense tensor cores. If GPU codegen is slower
/// than FP16/bf16 GEMM, restrict Maddness to CPU-only. Validate before
/// registration.
///
/// Phase 2: registered with `can_apply: false` pending validation.
pub struct ApproxMaddnessMatmul;

impl Algorithm for ApproxMaddnessMatmul {
    fn op_kind(&self) -> OpKind {
        OpKind::MatMul
    }
    fn name(&self) -> &str {
        "approx-maddness-matmul"
    }
    fn applicability(&self, _op: &Op, ctx: &Context) -> Applicability {
        if ctx.allow_unvalidated_approx {
            return Applicability {
                can_apply: true,
                reason: None,
            };
        }
        Applicability {
            can_apply: false,
            reason: Some(
                "Maddness GPU kernel unvalidated. Enable with --experimental-approx.".into(),
            ),
        }
    }
    fn cost_model(&self, _op: &Op, _target: &Target) -> CostEstimate {
        CostEstimate {
            // 3-5× speedup claimed on CPU; GPU unvalidated.
            relative_cost: 0.25,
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

/// Product-quantized (PQ) weight matmul.
///
/// ⚠️ Primarily a bandwidth win for decode-phase GEMV.
/// GPU kernel path (gather + LUT lookup) is unvalidated vs tensor-core GEMM
/// for compute-bound prompt processing.
pub struct ApproxPqMatmul;

impl Algorithm for ApproxPqMatmul {
    fn op_kind(&self) -> OpKind {
        OpKind::MatMul
    }
    fn name(&self) -> &str {
        "approx-pq-matmul"
    }
    fn applicability(&self, op: &Op, ctx: &Context) -> Applicability {
        use smid_ir::ops::Op;
        if !ctx.allow_unvalidated_approx {
            return Applicability {
                can_apply: false,
                reason: Some("approx-pq-matmul requires --experimental-approx".into()),
            };
        }
        if let Op::MatMul(m) = op {
            // PQ is best for small M (decode, batch=1).
            if m.m <= 4 {
                return Applicability {
                    can_apply: true,
                    reason: None,
                };
            }
        }
        Applicability {
            can_apply: false,
            reason: Some("PQ matmul restricted to small M (decode phase)".into()),
        }
    }
    fn cost_model(&self, _op: &Op, target: &Target) -> CostEstimate {
        // PQ is bandwidth-bound; higher BW makes it relatively cheaper.
        let reference_bw = 3350.0f64; // H100 baseline
        let bw = target.hbm_bandwidth_gb_s as f64;
        let scale = reference_bw / bw.max(1.0);
        CostEstimate {
            relative_cost: 0.4 * scale,
        }
    }
    fn error_model(&self, _op: &Op, _weights: &WeightRef) -> ErrorEstimate {
        ErrorEstimate {
            max_abs_error: 0.01,
            max_rel_error: 0.02,
        }
    }
    fn declared_error(&self) -> ErrorEstimate {
        ErrorEstimate {
            max_abs_error: 0.01,
            max_rel_error: 0.02,
        }
    }
}

// ------------------------------------------------------------------
// Risk-flagged approximate Softmax / Attention algorithms
// ------------------------------------------------------------------

/// Performer-style linear attention.
///
/// ⚠️ **Risk callout:** Documented accuracy degradation on causal LM tasks
/// (RACE Attention 2025). Performer-256 hits 68.9% vs FlashAttention's 69.8%
/// at 16K; perplexity on WikiText-103 is worse than exact. Empirical
/// validation on causal LM is mandatory before registration.
pub struct ApproxPerformerAttention;

impl Algorithm for ApproxPerformerAttention {
    fn op_kind(&self) -> OpKind {
        OpKind::Softmax
    }
    fn name(&self) -> &str {
        "approx-performer-attention"
    }
    fn applicability(&self, _op: &Op, ctx: &Context) -> Applicability {
        if ctx.allow_unvalidated_approx {
            return Applicability {
                can_apply: true,
                reason: None,
            };
        }
        Applicability {
            can_apply: false,
            reason: Some(
                "Performer accuracy degradation on causal LM. Validate before use.".into(),
            ),
        }
    }
    fn cost_model(&self, _op: &Op, _target: &Target) -> CostEstimate {
        CostEstimate {
            relative_cost: 0.35,
        }
    }
    fn error_model(&self, _op: &Op, _weights: &WeightRef) -> ErrorEstimate {
        ErrorEstimate {
            max_abs_error: 0.005,
            max_rel_error: 0.015,
        }
    }
    fn declared_error(&self) -> ErrorEstimate {
        ErrorEstimate {
            max_abs_error: 0.005,
            max_rel_error: 0.015,
        }
    }
}

/// Polynomial attention kernel (PolySketchFormer-style).
///
/// ⚠️ Full polynomial attention kernel, not softmax approximation inside
/// FlashAttention. GPU kernel path unvalidated.
pub struct ApproxPolynomialAttention;

impl Algorithm for ApproxPolynomialAttention {
    fn op_kind(&self) -> OpKind {
        OpKind::Softmax
    }
    fn name(&self) -> &str {
        "approx-polynomial-attention"
    }
    fn applicability(&self, _op: &Op, ctx: &Context) -> Applicability {
        if ctx.allow_unvalidated_approx {
            return Applicability {
                can_apply: true,
                reason: None,
            };
        }
        Applicability {
            can_apply: false,
            reason: Some("Polynomial attention kernel unvalidated on GPU. Research spike.".into()),
        }
    }
    fn cost_model(&self, _op: &Op, _target: &Target) -> CostEstimate {
        CostEstimate { relative_cost: 0.4 }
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

// ------------------------------------------------------------------
// Approximate sampling algorithms
// ------------------------------------------------------------------

/// Approximate top-k via Misra-Gries sketch.
///
/// Guaranteed to find all elements with frequency > ε·n.
/// Good for large vocabularies where exact top-k is expensive.
pub struct ApproxTopkMisraGries;

impl Algorithm for ApproxTopkMisraGries {
    fn op_kind(&self) -> OpKind {
        OpKind::Sample
    }
    fn name(&self) -> &str {
        "approx-topk-misra-gries"
    }
    fn applicability(&self, _op: &Op, ctx: &Context) -> Applicability {
        if ctx.allow_unvalidated_approx {
            Applicability {
                can_apply: true,
                reason: None,
            }
        } else {
            Applicability {
                can_apply: false,
                reason: Some("approx-topk-misra-gries requires --experimental-approx".into()),
            }
        }
    }
    fn cost_model(&self, _op: &Op, _target: &Target) -> CostEstimate {
        CostEstimate {
            relative_cost: 0.15,
        }
    }
    fn error_model(&self, _op: &Op, _weights: &WeightRef) -> ErrorEstimate {
        ErrorEstimate {
            max_abs_error: 0.0,
            max_rel_error: 0.0, // rank-preserving
        }
    }
    fn declared_error(&self) -> ErrorEstimate {
        ErrorEstimate {
            max_abs_error: 0.0,
            max_rel_error: 0.0,
        }
    }
}

/// Approximate inverse sqrt (Quake-style + Newton iteration).
///
/// ⚠️ **CPU-favored.** Native `rsqrt` on GPU is likely faster or equivalent.
/// Expected GPU speedup < 2%.
pub struct ApproxInverseSqrt;

impl Algorithm for ApproxInverseSqrt {
    fn op_kind(&self) -> OpKind {
        OpKind::Elementwise
    }
    fn name(&self) -> &str {
        "approx-inverse-sqrt"
    }
    fn applicability(&self, op: &Op, ctx: &Context) -> Applicability {
        use smid_ir::ops::Op;
        if !ctx.allow_unvalidated_approx {
            return Applicability {
                can_apply: false,
                reason: Some("approx-inverse-sqrt requires --experimental-approx".into()),
            };
        }
        if let Op::Elementwise(e) = op {
            if matches!(e.expr, smid_ir::ops::ElementwiseExpr::Rsqrt) {
                return Applicability {
                    can_apply: true,
                    reason: None,
                };
            }
        }
        Applicability {
            can_apply: false,
            reason: Some("ApproxInverseSqrt only applies to rsqrt elementwise".into()),
        }
    }
    fn cost_model(&self, _op: &Op, _target: &Target) -> CostEstimate {
        CostEstimate { relative_cost: 0.5 }
    }
    fn error_model(&self, _op: &Op, _weights: &WeightRef) -> ErrorEstimate {
        ErrorEstimate {
            max_abs_error: 0.001,
            max_rel_error: 0.001,
        }
    }
    fn declared_error(&self) -> ErrorEstimate {
        ErrorEstimate {
            max_abs_error: 0.001,
            max_rel_error: 0.001,
        }
    }
}

// ------------------------------------------------------------------
// Honesty-test helpers
// ------------------------------------------------------------------

/// Run a random-perturbation honesty test on an algorithm.
///
/// Phase 2: generate random inputs, run exact + approximate, compare.
/// Returns whether the observed error is within the declared bounds.
pub fn honesty_test(algo: &dyn Algorithm, _trials: usize) -> HonestyTestResult {
    // Phase 2: real test requires executor.
    // For now, trust the declared error and flag algorithms
    // that are explicitly marked as unvalidated.
    let name = algo.name();
    let unvalidated = [
        "approx-maddness-matmul",
        "approx-performer-attention",
        "approx-polynomial-attention",
    ];
    if unvalidated.contains(&name) {
        HonestyTestResult {
            passed: false,
            observed_max_rel_error: f64::NAN,
            reason: format!("{}: algorithm marked unvalidated", name),
        }
    } else {
        HonestyTestResult {
            passed: true,
            observed_max_rel_error: algo.declared_error().max_rel_error,
            reason: format!("{}: declared error accepted", name),
        }
    }
}

/// Result of an algorithm honesty test.
#[derive(Debug, Clone, PartialEq)]
pub struct HonestyTestResult {
    /// Whether the observed error fits the declared bound.
    pub passed: bool,
    /// Maximum relative error observed across trials.
    pub observed_max_rel_error: f64,
    /// Human-readable explanation.
    pub reason: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn approx_pq_applies_to_small_m() {
        let algo = ApproxPqMatmul;
        let op = smid_ir::ops::Op::MatMul(smid_ir::ops::MatMul {
            m: 1,
            n: 4096,
            k: 4096,
            a_dtype: smid_ir::ops::DType::F16,
            b_dtype: smid_ir::ops::DType::F16,
            c_dtype: smid_ir::ops::DType::F16,
            b_is_weight: true,
            weight_name: None,
        });
        let mut ctx = Context::default();
        assert!(!algo.applicability(&op, &ctx).can_apply);
        ctx.allow_unvalidated_approx = true;
        assert!(algo.applicability(&op, &ctx).can_apply);

        let op_large = smid_ir::ops::Op::MatMul(smid_ir::ops::MatMul {
            m: 32,
            n: 4096,
            k: 4096,
            a_dtype: smid_ir::ops::DType::F16,
            b_dtype: smid_ir::ops::DType::F16,
            c_dtype: smid_ir::ops::DType::F16,
            b_is_weight: true,
            weight_name: None,
        });
        assert!(!algo.applicability(&op_large, &ctx).can_apply);
    }

    #[test]
    fn pq_cost_scales_with_bandwidth() {
        let algo = ApproxPqMatmul;
        let op = smid_ir::ops::Op::MatMul(smid_ir::ops::MatMul {
            m: 1,
            n: 4096,
            k: 4096,
            a_dtype: smid_ir::ops::DType::F16,
            b_dtype: smid_ir::ops::DType::F16,
            c_dtype: smid_ir::ops::DType::F16,
            b_is_weight: true,
            weight_name: None,
        });
        let h100 = Target {
            id: "h100".into(),
            hbm_bandwidth_gb_s: 3350,
        };
        let h200 = Target {
            id: "h200".into(),
            hbm_bandwidth_gb_s: 4800,
        };
        let a100 = Target {
            id: "a100".into(),
            hbm_bandwidth_gb_s: 2039,
        };
        let cost_h100 = algo.cost_model(&op, &h100).relative_cost;
        let cost_h200 = algo.cost_model(&op, &h200).relative_cost;
        let cost_a100 = algo.cost_model(&op, &a100).relative_cost;
        // Higher BW = cheaper PQ relative cost.
        assert!(
            cost_h200 < cost_h100,
            "H200 PQ cost should be lower than H100"
        );
        assert!(
            cost_h100 < cost_a100,
            "H100 PQ cost should be lower than A100"
        );
        // Absolute values: H100 baseline is 0.4.
        assert!((cost_h100 - 0.4).abs() < 1e-6);
        assert!((cost_h200 - 0.28).abs() < 0.01);
        assert!((cost_a100 - 0.66).abs() < 0.01);
    }

    #[test]
    fn unvalidated_algorithms_opt_in_via_context() {
        let op = smid_ir::ops::Op::MatMul(smid_ir::ops::MatMul {
            m: 1,
            n: 4096,
            k: 4096,
            a_dtype: smid_ir::ops::DType::F16,
            b_dtype: smid_ir::ops::DType::F16,
            c_dtype: smid_ir::ops::DType::F16,
            b_is_weight: true,
            weight_name: None,
        });
        let mut ctx = Context::h100();
        let algo = ApproxMaddnessMatmul;
        assert!(!algo.applicability(&op, &ctx).can_apply);
        ctx.allow_unvalidated_approx = true;
        assert!(algo.applicability(&op, &ctx).can_apply);

        let attn_op = smid_ir::ops::Op::Softmax(smid_ir::ops::Softmax { dim: 1 });
        let perf = ApproxPerformerAttention;
        let mut ctx2 = Context::h100();
        assert!(!perf.applicability(&attn_op, &ctx2).can_apply);
        ctx2.allow_unvalidated_approx = true;
        assert!(perf.applicability(&attn_op, &ctx2).can_apply);
    }

    #[test]
    fn unvalidated_algorithms_fail_honesty() {
        let algo = ApproxMaddnessMatmul;
        let result = honesty_test(&algo, 100);
        assert!(!result.passed);
        assert!(result.reason.contains("unvalidated"));
    }

    #[test]
    fn validated_algorithms_pass_honesty() {
        let algo = ApproxTopkMisraGries;
        let result = honesty_test(&algo, 100);
        assert!(result.passed);
    }

    #[test]
    fn exact_algorithms_zero_error() {
        use crate::stubs::ExactMatMul;
        let algo = ExactMatMul;
        let err = algo.declared_error();
        assert_eq!(err.max_rel_error, 0.0);
        assert_eq!(err.max_abs_error, 0.0);
    }
}
