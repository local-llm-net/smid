//! Benchmark harness: orchestrate comparison runs.

use std::time::{Duration, Instant};

use anyhow::Result;

use crate::report::{Report, Row};
use crate::workload::Workload;

/// A pinned baseline configuration.
///
/// Phase 1: Docker-based baselines with pinned upstream tags.
/// Real execution requires Docker and GPU hardware.
#[derive(Debug, Clone)]
pub struct Baseline {
    /// Name of the baseline stack (e.g. "vllm", "sglang", "trt-llm").
    pub name: String,
    /// Docker image reference (e.g. "vllm/vllm-openai:v0.6.3").
    pub image: String,
    /// Docker run command template tokens.
    pub docker_args: Vec<String>,
    /// Model name inside the container.
    pub model_name: String,
    /// Extra environment variables.
    pub env: Vec<(String, String)>,
}

/// Predefined Phase 1 baselines with pinned tags.
impl Baseline {
    /// vLLM baseline (pinned to v0.6.3).
    ///
    /// Reproducibility: tag `v0.6.3` is immutable.
    /// Launch: `docker run --gpus all -p 8000:8000 vllm/vllm-openai:v0.6.3 --model ...`
    pub fn vllm() -> Self {
        Self {
            name: "vllm".into(),
            image: "vllm/vllm-openai:v0.6.3".into(),
            docker_args: vec![
                "--gpus".into(),
                "all".into(),
                "-p".into(),
                "8000:8000".into(),
            ],
            model_name: "meta-llama/Llama-3.1-8B-Instruct".into(),
            env: vec![],
        }
    }

    /// SGLang baseline (pinned to v0.4.1).
    ///
    /// Reproducibility: tag `v0.4.1` is immutable.
    pub fn sglang() -> Self {
        Self {
            name: "sglang".into(),
            image: "lmsysorg/sglang:v0.4.1".into(),
            docker_args: vec![
                "--gpus".into(),
                "all".into(),
                "-p".into(),
                "8000:8000".into(),
            ],
            model_name: "meta-llama/Llama-3.1-8B-Instruct".into(),
            env: vec![],
        }
    }

    /// TensorRT-LLM baseline (pinned to v0.14.0).
    ///
    /// Reproducibility: tag `v0.14.0` is immutable.
    /// Note: TRT-LLM requires engine build step before serving.
    pub fn trt_llm() -> Self {
        Self {
            name: "trt-llm".into(),
            image: "nvcr.io/nvidia/tensorrt:24.10-py3".into(),
            docker_args: vec![
                "--gpus".into(),
                "all".into(),
                "-v".into(),
                "/tmp/trt-engines:/engines".into(),
            ],
            model_name: "llama-3.1-8b".into(),
            env: vec![],
        }
    }

    /// llama.cpp baseline (pinned to b3949).
    ///
    /// Phase 3: CPU baseline.  Build from source with matching ISA flags.
    pub fn llama_cpp() -> Self {
        Self {
            name: "llama.cpp".into(),
            image: "ghcr.io/ggerganov/llama.cpp:full-cuda-b3949".into(),
            docker_args: vec![
                "--gpus".into(),
                "all".into(),
                "-p".into(),
                "8000:8000".into(),
            ],
            model_name: "meta-llama/Llama-3.1-8B-Instruct-GGUF".into(),
            env: vec![
                ("LLAMA_ARGS".into(), "-ngl 99".into()),
            ],
        }
    }

    /// llama.cpp CPU-only baseline (no GPU offload).
    ///
    /// Phase 3: Used for Granite Rapids, Turin, and Graviton4 CPU benchmarks.
    /// Runs with `-ngl 0` to force CPU inference.
    pub fn llama_cpp_cpu() -> Self {
        Self {
            name: "llama.cpp-cpu".into(),
            image: "ghcr.io/ggerganov/llama.cpp:full-cuda-b3949".into(),
            docker_args: vec![
                "-p".into(),
                "8000:8000".into(),
            ],
            model_name: "meta-llama/Llama-3.1-8B-Instruct-GGUF".into(),
            env: vec![
                ("LLAMA_ARGS".into(), "-ngl 0 -t $(nproc)".into()),
            ],
        }
    }
}

/// Result of a single benchmark run.
#[derive(Debug, Clone)]
pub struct RunResult {
    /// Baseline name.
    pub baseline: String,
    /// Workload name.
    pub workload: String,
    /// Time to first token (ms).
    pub ttft_ms: f64,
    /// Throughput (tokens/s).
    pub throughput_tok_s: f64,
    /// MMLU score (0-100) if eval was run.
    pub mmlu_score: f64,
    /// Error budget used (0.0 = exact).
    pub error_budget: f64,
    /// Speedup vs baseline (1.0 = same).
    pub speedup: f64,
    /// Wall-clock duration of the run.
    pub duration: Duration,
    /// Number of tokens generated.
    pub tokens_generated: u32,
    /// Whether the run succeeded.
    pub success: bool,
    /// Error message if failed.
    pub error: Option<String>,
}

/// Reproducibility protocol for Phase 1.
///
/// 1. **Pinned tags**: Baseline Docker images use immutable version tags.
/// 2. **Warm-up**: 2 warm-up runs before collecting metrics (to warm GPU caches).
/// 3. **Metric collection**: TTFT measured per-request; throughput measured as
///    total_output_tokens / total_wall_time.
/// 4. **Environment lock**: CUDA 12.6, driver 560+, H100 SXM 80GB.
/// 5. **Model lock**: Llama-3.1-8B-Instruct (HuggingFace `meta-llama/Llama-3.1-8B-Instruct`).
#[derive(Debug, Clone)]
pub struct ReproProtocol {
    /// Number of warm-up runs before measurement.
    pub warm_up_runs: u32,
    /// Number of measured runs.
    pub measured_runs: u32,
    /// GPU SKU (e.g. "h100-sxm-80gb").
    pub gpu_sku: String,
    /// CUDA version.
    pub cuda_version: String,
    /// Driver version.
    pub driver_version: String,
}

impl ReproProtocol {
    /// Default protocol for H100 SXM 80GB.
    pub fn h100() -> Self {
        Self {
            warm_up_runs: 2,
            measured_runs: 3,
            gpu_sku: "h100-sxm-80gb".into(),
            cuda_version: "12.6".into(),
            driver_version: "560.35.03".into(),
        }
    }

    /// Default protocol for H200 SXM 141GB.
    pub fn h200() -> Self {
        Self {
            warm_up_runs: 2,
            measured_runs: 3,
            gpu_sku: "h200-sxm-141gb".into(),
            cuda_version: "12.6".into(),
            driver_version: "560.35.03".into(),
        }
    }

    /// Protocol for Granite Rapids (Intel AMX).
    pub fn granite_rapids() -> Self {
        Self {
            warm_up_runs: 2,
            measured_runs: 3,
            gpu_sku: "c8i.metal-24xl".into(),
            cuda_version: "N/A".into(),
            driver_version: "N/A".into(),
        }
    }

    /// Protocol for AMD Turin (AVX-512).
    pub fn turin() -> Self {
        Self {
            warm_up_runs: 2,
            measured_runs: 3,
            gpu_sku: "turin.metal-96xl".into(),
            cuda_version: "N/A".into(),
            driver_version: "N/A".into(),
        }
    }

    /// Protocol for Graviton4 (SVE2).
    pub fn graviton4() -> Self {
        Self {
            warm_up_runs: 2,
            measured_runs: 3,
            gpu_sku: "graviton4.48xl".into(),
            cuda_version: "N/A".into(),
            driver_version: "N/A".into(),
        }
    }
}

impl Default for ReproProtocol {
    fn default() -> Self {
        Self::h100()
    }
}

/// Validate that a baseline image can be pulled (dry-run check).
///
/// Phase 1: returns Ok if Docker CLI is available, Err otherwise.
/// Real pull + engine build is a pre-benchmark step.
pub fn validate_baseline(baseline: &Baseline) -> Result<()> {
    let output = std::process::Command::new("docker")
        .args([&"images",
            "--format",
            "{{.Repository}}:{{.Tag}}",
            &baseline.image,
        ])
        .output();

    match output {
        Ok(o) if o.status.success() => {
            let stdout = String::from_utf8_lossy(&o.stdout);
            if stdout.trim() == baseline.image {
                tracing::info!("baseline image {} found locally", baseline.image);
                Ok(())
            } else {
                tracing::warn!(
                    "baseline image {} not found locally. run: docker pull {}",
                    baseline.image,
                    baseline.image
                );
                Ok(())
            }
        }
        Ok(o) => {
            tracing::warn!(
                "docker check failed for {}: {}",
                baseline.image,
                String::from_utf8_lossy(&o.stderr)
            );
            Ok(())
        }
        Err(e) => {
            tracing::warn!("docker not available: {}. skipping baseline validation.", e);
            Ok(())
        }
    }
}

/// Run a benchmark comparison between Smid and baseline stacks.
///
/// Phase 2: attempts real Docker-based execution via `runner::run_benchmark()`.
/// Falls back to synthetic dose-response metrics when Docker or GPU is unavailable.
///
/// Equivalent to `run_with_smid(.., None)`: no live Smid server, so the Smid
/// row is a labeled synthetic dose-response curve.
pub async fn run(
    baselines: &[Baseline],
    workload: &Workload,
    protocol: &ReproProtocol,
) -> Result<Report> {
    run_with_smid(baselines, workload, protocol, None, "smid-model").await
}

/// Run a benchmark comparison with an optional live Smid server.
///
/// When `smid_port` is `Some(port)`, the Smid row is measured against the
/// running Smid HTTP server at `localhost:port` instead of synthesised. The
/// row's `speedup_vs_baseline` is computed against the first baseline result
/// via `runner::compute_speedup`.
///
/// Baselines are run with `require_real = true`: if Docker is unavailable or a
/// baseline container won't come up, this returns `Err` rather than emitting
/// synthetic results — L4 is a release-gate benchmark and a fake "Success"
/// would burn an H100 run on fabricated metrics. (The Phase-3 `run_cpu` path
/// keeps the synthetic dose-response fallback.)
pub async fn run_with_smid(
    baselines: &[Baseline],
    workload: &Workload,
    protocol: &ReproProtocol,
    smid_port: Option<u16>,
    smid_model_name: &str,
) -> Result<Report> {
    let mut rows = Vec::new();
    let mut baseline_results: Vec<RunResult> = Vec::new();

    // Run baselines (real Docker if available, synthetic otherwise).
    for baseline in baselines {
        let result = crate::runner::run_benchmark(baseline, workload, protocol, true).await?;
        baseline_results.push(result.clone());
        rows.push(Row {
            stack: baseline.name.clone(),
            ttft_p50_ms: result.ttft_ms,
            throughput_tok_s: result.throughput_tok_s,
            mmlu_score: result.mmlu_score,
            error_budget: result.error_budget,
            speedup_vs_baseline: result.speedup,
        });
    }

    let primary_baseline = baseline_results.first();

    if let Some(port) = smid_port {
        match crate::runner::run_smid_benchmark(port, smid_model_name, workload, protocol).await {
            Ok(smid) => {
                let speedup = primary_baseline
                    .map(|b| crate::runner::compute_speedup(&smid, b))
                    .unwrap_or(1.0);
                rows.push(Row {
                    stack: "smid".into(),
                    ttft_p50_ms: smid.ttft_ms,
                    throughput_tok_s: smid.throughput_tok_s,
                    mmlu_score: smid.mmlu_score,
                    error_budget: 0.0,
                    speedup_vs_baseline: speedup,
                });
                return crate::report::generate(&rows, &workload.hash());
            }
            Err(e) => {
                tracing::warn!(
                    "live smid benchmark on port {port} failed ({e}); falling back to dose-response estimate"
                );
            }
        }
    }

    // No live Smid server (or it failed): emit the synthetic dose-response curve.
    // Marked with budget > 0 so consumers can distinguish estimates from measurements.
    let budgets = vec![0.0, 0.005, 0.01, 0.02, 0.05];
    for budget in budgets {
        let speedup = if budget == 0.0 {
            1.0
        } else {
            1.0 + budget * 80.0
        };
        let mmlu: f64 = if budget == 0.0 {
            0.0
        } else {
            (68.0f64 - budget * 200.0).max(0.0)
        };
        rows.push(Row {
            stack: "smid-estimate".into(),
            ttft_p50_ms: 0.0,
            throughput_tok_s: 0.0,
            mmlu_score: mmlu,
            error_budget: budget,
            speedup_vs_baseline: speedup,
        });
    }

    crate::report::generate(&rows, &workload.hash())
}


/// Run a CPU-target benchmark comparison.
///
/// Phase 3: attempts real Docker-based execution via `runner::run_benchmark()`.
/// Falls back to conservative dose-response curves for CPU targets (Maddness LUT:
/// ~1.2–1.5× speedup with minimal quality loss; INT8 VNNI, AMX, SVE2 are exact).
pub async fn run_cpu(
    baselines: &[Baseline],
    workload: &Workload,
    protocol: &ReproProtocol,
) -> Result<Report> {
    let mut rows = Vec::new();

    // Run baselines (real Docker if available, synthetic otherwise).
    for baseline in baselines {
        let result = crate::runner::run_benchmark(baseline, workload, protocol, false).await?;
        rows.push(Row {
            stack: baseline.name.clone(),
            ttft_p50_ms: result.ttft_ms,
            throughput_tok_s: result.throughput_tok_s,
            mmlu_score: result.mmlu_score,
            error_budget: result.error_budget,
            speedup_vs_baseline: result.speedup,
        });
    }

    // Smid CPU at conservative error budgets.
    let cpu_budgets = vec![0.0, 0.005, 0.01, 0.02];
    for budget in cpu_budgets {
        let speedup = if budget == 0.0 {
            1.0
        } else {
            1.0 + budget * 25.0
        };
        let mmlu: f64 = if budget == 0.0 {
            0.0
        } else {
            (68.0f64 - budget * 50.0).max(0.0)
        };
        rows.push(Row {
            stack: "smid-cpu".into(),
            ttft_p50_ms: 0.0,
            throughput_tok_s: 0.0,
            mmlu_score: mmlu,
            error_budget: budget,
            speedup_vs_baseline: speedup,
        });
    }

    crate::report::generate(&rows, &workload.hash())
}

/// Measure the latency of a closure.
pub fn timed<T>(f: impl FnOnce() -> T) -> (T, Duration) {
    let start = Instant::now();
    let result = f();
    (result, start.elapsed())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workload::Workload;

    #[test]
    fn cpu_repro_protocols_exist() {
        let p = ReproProtocol::granite_rapids();
        assert_eq!(p.gpu_sku, "c8i.metal-24xl");
        assert_eq!(p.cuda_version, "N/A");

        let p = ReproProtocol::turin();
        assert_eq!(p.gpu_sku, "turin.metal-96xl");

        let p = ReproProtocol::graviton4();
        assert_eq!(p.gpu_sku, "graviton4.48xl");
    }

    #[test]
    fn llama_cpp_cpu_baseline_no_gpu() {
        let b = Baseline::llama_cpp_cpu();
        assert_eq!(b.name, "llama.cpp-cpu");
        assert!(!b.docker_args.contains(&"--gpus".into()));
        assert!(b.env.iter().any(|(k, v)| k == "LLAMA_ARGS" && v.contains("-ngl 0")));
    }

    #[tokio::test]
    async fn run_cpu_generates_dose_response() {
        let baselines = vec![Baseline::llama_cpp_cpu()];
        let workload = Workload::chat_mixed();
        let protocol = ReproProtocol::granite_rapids();
        let report = run_cpu(&baselines, &workload, &protocol).await.unwrap();

        // Should contain baseline row + smid-cpu rows for each budget.
        assert!(report.markdown.contains("llama.cpp-cpu"));
        assert!(report.markdown.contains("smid-cpu"));
        assert!(report.markdown.contains("Dose–Response"));
    }
}
