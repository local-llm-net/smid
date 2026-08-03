//! Test layer cake.
//!
//! Layers run cheapest-first; a failure at one layer short-circuits the
//! more expensive layers above it. The orchestrator filters jobs by
//! layer (e.g. `--layer L1` after a kernel change) so we don't run L4
//! production benchmarks while iterating on a kernel bug.

use serde::{Deserialize, Serialize};

/// One layer of the test cake.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum TestLayer {
    /// L0 — smoke: connect, compile a 2-layer module, run one forward pass.
    L0,
    /// L1 — per-kernel: each emitted kernel matches the CPU reference for
    /// random inputs across shapes/dtypes.
    L1,
    /// L2 — per-op fingerprint: node-by-node logits match a reference run.
    L2,
    /// L3 — end-to-end inference: real model, real tokenizer, MMLU eval.
    L3,
    /// L4 — production benchmark: vs vLLM / TRT-LLM / SGLang on the full
    /// workload matrix.
    L4,
}

impl TestLayer {
    /// Indicative dollar budget per job, in USD. Used by the orchestrator
    /// to short-circuit a layer if the budget can't cover one job.
    pub fn budget_usd(self) -> f64 {
        match self {
            // CUDA images can spend several minutes in provider image-pull
            // and entrypoint setup before the first user command. A two-cent
            // cap prematurely killed startup canaries and mislabeled slow
            // boots as dead hosts; ten cents is still far below L1 while
            // leaving enough room for a diagnostic bootstrap.
            TestLayer::L0 => 0.10,
            TestLayer::L1 => 0.75,
            TestLayer::L2 => 1.50,
            TestLayer::L3 => 3.00,
            TestLayer::L4 => 10.0,
        }
    }

    /// Indicative wall-clock budget per job, in seconds.
    pub fn wall_s(self) -> u64 {
        match self {
            TestLayer::L0 => 300,
            TestLayer::L1 => 600,
            TestLayer::L2 => 1200,
            TestLayer::L3 => 1800,
            TestLayer::L4 => 7200,
        }
    }

    /// Layers ordered from cheapest to most expensive.
    pub const ALL: [TestLayer; 5] = [
        TestLayer::L0,
        TestLayer::L1,
        TestLayer::L2,
        TestLayer::L3,
        TestLayer::L4,
    ];

    /// Parse from the YAML string form (`"L0"`–`"L4"`).
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_uppercase().as_str() {
            "L0" => Some(TestLayer::L0),
            "L1" => Some(TestLayer::L1),
            "L2" => Some(TestLayer::L2),
            "L3" => Some(TestLayer::L3),
            "L4" => Some(TestLayer::L4),
            _ => None,
        }
    }
}

/// Canonical component-tag set.
///
/// Failures and jobs both carry zero or more tags. A code change that
/// only touches tagged components can re-run only the matching slice.
/// Strings rather than an enum because:
///   * tags accrete over time (CI shouldn't break when a new tag lands)
///   * we want to display them to the user verbatim
///
/// Helper constants below enforce the canonical spelling.
pub mod tag {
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
    /// `kernel:fused-block` — tag for the forthcoming fused-megakernel
    /// block (one megakernel per transformer layer). Defined here so
    /// the L1 verifier + campaign YAML can reference it before the
    /// kernel itself lands; not yet wired to any `KernelCase`.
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

    /// The full canonical list. Useful for triage dashboards.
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
}

/// True if `job_tags` matches any of `wanted` (empty `wanted` matches all).
pub fn matches_any(job_tags: &[String], wanted: &[String]) -> bool {
    if wanted.is_empty() {
        return true;
    }
    job_tags.iter().any(|t| wanted.contains(t))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_budget_strictly_increasing() {
        let bs: Vec<f64> = TestLayer::ALL.iter().map(|l| l.budget_usd()).collect();
        for w in bs.windows(2) {
            assert!(w[0] < w[1], "budgets must be strictly increasing: {bs:?}");
        }
    }

    #[test]
    fn layer_wall_strictly_increasing() {
        let ws: Vec<u64> = TestLayer::ALL.iter().map(|l| l.wall_s()).collect();
        for w in ws.windows(2) {
            assert!(
                w[0] < w[1],
                "wall budgets must be strictly increasing: {ws:?}"
            );
        }
    }

    #[test]
    fn layer_parse_round_trip() {
        for l in TestLayer::ALL {
            let s = serde_json::to_string(&l).unwrap();
            // serde format is "\"L0\"" etc.; parse() takes "L0".
            let unquoted = s.trim_matches('"').to_string();
            assert_eq!(TestLayer::parse(&unquoted), Some(l));
        }
        assert!(TestLayer::parse("L9").is_none());
    }

    #[test]
    fn tag_list_unique() {
        let mut sorted: Vec<&&str> = tag::ALL.iter().collect();
        sorted.sort();
        let len_before = sorted.len();
        sorted.dedup();
        assert_eq!(
            sorted.len(),
            len_before,
            "tag::ALL must have unique entries"
        );
    }

    #[test]
    fn matches_any_semantics() {
        let job = vec!["kernel:rope".to_string(), "engine:run_module".to_string()];
        assert!(matches_any(&job, &[]));
        assert!(matches_any(&job, &["kernel:rope".into()]));
        assert!(!matches_any(&job, &["kernel:gather".into()]));
        assert!(matches_any(
            &job,
            &["kernel:gather".into(), "engine:run_module".into()],
        ));
    }
}
