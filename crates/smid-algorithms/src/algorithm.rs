//! The `Algorithm` trait: every implementation registered in the catalog.

use smid_ir::{ops::Op, weights::WeightRef};

use crate::{cost_model::CostEstimate, error_model::ErrorEstimate};

/// Which IR operation this algorithm targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OpKind {
    /// Dense matrix multiplication.
    MatMul,
    /// Generalized tensor contraction.
    Contract,
    /// Softmax normalization.
    Softmax,
    /// RMSNorm or LayerNorm.
    Norm,
    /// Elementwise scalar expression.
    Elementwise,
    /// Learned broadcast bias addition.
    BiasAdd,
    /// Contiguous slice of the final tensor dimension.
    LastDimSlice,
    /// Embedding-table gather.
    Gather,
    /// Tensor reduction.
    Reduce,
    /// Explicit KV-cache read.
    KvRead,
    /// Explicit KV-cache write.
    KvWrite,
    /// Token sampling.
    Sample,
    /// Rotary positional embedding.
    RotaryPositionEmbedding,
    /// Multi-head attention backed by a per-request KV cache.
    Attention,
}

/// Hard constraints for algorithm applicability.
#[derive(Debug, Clone)]
pub struct Applicability {
    /// Whether the algorithm satisfies all hard constraints.
    pub can_apply: bool,
    /// Human-readable rejection reason when the algorithm cannot apply.
    pub reason: Option<String>,
}

/// Context passed to applicability checks.
#[derive(Debug, Clone)]
pub struct Context {
    /// Target GPU SM architecture (e.g. 80 for A100, 90 for H100, None for CPU).
    pub sm_arch: Option<u32>,
    /// Whether tensor cores are available on the target.
    pub has_tensor_cores: bool,
    /// Whether FP8 tensor cores are available (SM 89+ / Ada Lovelace+).
    pub has_fp8_tensor_cores: bool,
    /// Whether cuBLASLt is available (requires CUDA 10.1+ with tensor cores).
    pub has_cublaslt: bool,
    /// Whether the target is a CPU.
    pub is_cpu: bool,
    /// Opt-in for algorithms whose error/perf claims have not been empirically
    /// validated on a causal LM. Defaults to false; the CLI exposes this via
    /// `--experimental-approx`. Selection still requires the algorithm to pass
    /// the error budget check, so even with this flag enabled an unvalidated
    /// algorithm will only be chosen if its declared error fits.
    pub allow_unvalidated_approx: bool,
}

impl Context {
    /// Context for an H100 SXM target with full CUDA capabilities.
    pub fn h100() -> Self {
        Self {
            sm_arch: Some(90),
            has_tensor_cores: true,
            has_fp8_tensor_cores: true,
            has_cublaslt: true,
            is_cpu: false,
            allow_unvalidated_approx: false,
        }
    }

    /// Context for an H200 SXM target.
    pub fn h200() -> Self {
        Self {
            sm_arch: Some(90),
            has_tensor_cores: true,
            has_fp8_tensor_cores: true,
            has_cublaslt: true,
            is_cpu: false,
            allow_unvalidated_approx: false,
        }
    }

    /// Context for an A100 SXM target (no FP8 tensor cores).
    pub fn a100() -> Self {
        Self {
            sm_arch: Some(80),
            has_tensor_cores: true,
            has_fp8_tensor_cores: false,
            has_cublaslt: true,
            is_cpu: false,
            allow_unvalidated_approx: false,
        }
    }

    /// Context for an L40S target.
    pub fn l40s() -> Self {
        Self {
            sm_arch: Some(89),
            has_tensor_cores: true,
            has_fp8_tensor_cores: true,
            has_cublaslt: true,
            is_cpu: false,
            allow_unvalidated_approx: false,
        }
    }

    /// Context for a CPU target (no GPU capabilities).
    pub fn cpu() -> Self {
        Self {
            sm_arch: None,
            has_tensor_cores: false,
            has_fp8_tensor_cores: false,
            has_cublaslt: false,
            is_cpu: true,
            allow_unvalidated_approx: false,
        }
    }
}

impl Default for Context {
    fn default() -> Self {
        Self::h100()
    }
}

/// A single algorithm implementation.
pub trait Algorithm: Send + Sync {
    /// Which IR op this algorithm implements.
    fn op_kind(&self) -> OpKind;

    /// Human-readable name (for logging and selection diagnostics).
    fn name(&self) -> &str;

    /// Hard constraints on whether this algorithm can be considered.
    fn applicability(&self, _op: &Op, _ctx: &Context) -> Applicability {
        Applicability {
            can_apply: true,
            reason: None,
        }
    }

    /// Target-specific cost estimate.
    fn cost_model(&self, _op: &Op, _target: &Target) -> CostEstimate;

    /// Worst-case or distribution-dependent error.
    fn error_model(&self, _op: &Op, _weights: &WeightRef) -> ErrorEstimate;

    /// Quick worst-case error bound for budget pre-filtering.
    /// This should match `error_model` at typical inputs.
    fn declared_error(&self) -> ErrorEstimate;
}

/// Target descriptor for algorithm selection.
pub struct Target {
    /// Human-readable target identifier.
    pub id: String,
    /// HBM bandwidth in GB/s (e.g. 3350 for H100, 4800 for H200).
    pub hbm_bandwidth_gb_s: u32,
}

impl Default for Target {
    fn default() -> Self {
        Self {
            id: "h100-sxm-80gb".into(),
            hbm_bandwidth_gb_s: 3350,
        }
    }
}
