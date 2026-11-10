//! Canonical component tags for exactness failures and selective re-runs.
//!
//! These strings are an ecosystem contract: verifiers, campaign YAML, and
//! failure captures should use the same spellings.

/// `kernel:matmul-naive`
pub const KERNEL_MATMUL_NAIVE: &str = "kernel:matmul-naive";
/// `kernel:matmul-tensorcore`
pub const KERNEL_MATMUL_TENSORCORE: &str = "kernel:matmul-tensorcore";
/// `kernel:matmul-const-folded`
pub const KERNEL_MATMUL_CONST_FOLDED: &str = "kernel:matmul-const-folded";
/// `kernel:contract-1d`
pub const KERNEL_CONTRACT_1D: &str = "kernel:contract-1d";
/// `kernel:contract-nd`
pub const KERNEL_CONTRACT_ND: &str = "kernel:contract-nd";
/// `kernel:softmax`
pub const KERNEL_SOFTMAX: &str = "kernel:softmax";
/// `kernel:attention`
pub const KERNEL_ATTENTION: &str = "kernel:attention";
/// `kernel:elementwise`
pub const KERNEL_ELEMENTWISE: &str = "kernel:elementwise";
/// `kernel:norm`
pub const KERNEL_NORM: &str = "kernel:norm";
/// `kernel:rope`
pub const KERNEL_ROPE: &str = "kernel:rope";
/// `kernel:gather`
pub const KERNEL_GATHER: &str = "kernel:gather";
/// `kernel:reduce`
pub const KERNEL_REDUCE: &str = "kernel:reduce";
/// `kernel:fused-block`
pub const KERNEL_FUSED_BLOCK: &str = "kernel:fused-block";

/// `engine:exec_matmul`
pub const ENGINE_EXEC_MATMUL: &str = "engine:exec_matmul";
/// `engine:exec_const_folded`
pub const ENGINE_EXEC_CONST_FOLDED: &str = "engine:exec_const_folded";
/// `engine:run_module`
pub const ENGINE_RUN_MODULE: &str = "engine:run_module";

/// `runtime:scheduler`
pub const RUNTIME_SCHEDULER: &str = "runtime:scheduler";
/// `runtime:continuous_batching`
pub const RUNTIME_CONTINUOUS_BATCHING: &str = "runtime:continuous_batching";
/// `runtime:server_http`
pub const RUNTIME_SERVER_HTTP: &str = "runtime:server_http";

/// `selection:cost_model`
pub const SELECTION_COST_MODEL: &str = "selection:cost_model";
/// `selection:applicability`
pub const SELECTION_APPLICABILITY: &str = "selection:applicability";

/// `analysis:weight_structure`
pub const ANALYSIS_WEIGHT_STRUCTURE: &str = "analysis:weight_structure";
/// `analysis:sensitivity`
pub const ANALYSIS_SENSITIVITY: &str = "analysis:sensitivity";

/// `bench:harness`
pub const BENCH_HARNESS: &str = "bench:harness";
/// `bench:mmlu`
pub const BENCH_MMLU: &str = "bench:mmlu";
/// `bench:docker_baselines`
pub const BENCH_DOCKER_BASELINES: &str = "bench:docker_baselines";

/// Full canonical list.
pub const ALL: &[&str] = &[
    KERNEL_MATMUL_NAIVE,
    KERNEL_MATMUL_TENSORCORE,
    KERNEL_MATMUL_CONST_FOLDED,
    KERNEL_CONTRACT_1D,
    KERNEL_CONTRACT_ND,
    KERNEL_SOFTMAX,
    KERNEL_ATTENTION,
    KERNEL_ELEMENTWISE,
    KERNEL_NORM,
    KERNEL_ROPE,
    KERNEL_GATHER,
    KERNEL_REDUCE,
    KERNEL_FUSED_BLOCK,
    ENGINE_EXEC_MATMUL,
    ENGINE_EXEC_CONST_FOLDED,
    ENGINE_RUN_MODULE,
    RUNTIME_SCHEDULER,
    RUNTIME_CONTINUOUS_BATCHING,
    RUNTIME_SERVER_HTTP,
    SELECTION_COST_MODEL,
    SELECTION_APPLICABILITY,
    ANALYSIS_WEIGHT_STRUCTURE,
    ANALYSIS_SENSITIVITY,
    BENCH_HARNESS,
    BENCH_MMLU,
    BENCH_DOCKER_BASELINES,
];

/// True if `job_tags` matches any of `wanted` (empty `wanted` matches all).
pub fn matches_any(job_tags: &[String], wanted: &[String]) -> bool {
    if wanted.is_empty() {
        return true;
    }
    job_tags.iter().any(|t| wanted.contains(t))
}
