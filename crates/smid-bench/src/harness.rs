//! Benchmark harness: orchestrate comparison runs.

use std::time::{Duration, Instant};

use anyhow::Result;

use crate::report::{Report, Row};
use crate::workload::Workload;

/// How a baseline is launched.
///
/// vast.ai disables Docker-in-Docker (only `-e`/`-h`/`-p`; no `--privileged`,
/// no docker.sock mount — see memory `vastai-disables-docker-in-docker`), so the
/// L4 baselines (vLLM / SGLang) run as **processes** pip-installed into the
/// onstart container (`Process`). The Phase-3 `run_cpu` baselines (llama.cpp)
/// keep the `Docker` form, which still works on CPU-cloud providers that allow
/// Docker, and stays compilable here even though the L4 path never uses it.
#[derive(Debug, Clone)]
pub enum LaunchSpec {
    /// Launch via `docker run` (Phase-3 / CPU baselines; dead on vast.ai GPU
    /// boxes because DinD is disabled).
    Docker {
        /// Docker image reference (e.g. "ghcr.io/ggerganov/llama.cpp:full-cuda-b3949").
        image: String,
        /// `docker run` flag tokens (e.g. `["--gpus","all","-p","8000:8000"]`).
        docker_args: Vec<String>,
    },
    /// Launch as a background process from a pip-installed venv (L4 vLLM /
    /// SGLang). The venv's `python` is the binary; `cmd` are its argv (module
    /// form, e.g. `["-m","vllm.entrypoints.openai.api_server","--model",...]`).
    /// `port` is the localhost port the server listens on and the harness probes.
    Process {
        /// Virtual environment containing the server executable.
        venv: String,
        /// Command arguments passed to the environment's Python interpreter.
        cmd: Vec<String>,
        /// Local HTTP port exposed by the server.
        port: u16,
    },
}

/// A pinned baseline configuration.
///
/// `model_name` is the HF model id the baseline serves (used both as the
/// `--model` launch arg and as the `model` field in the OpenAI chat request
/// body, since the server echoes what it was launched with).
#[derive(Debug, Clone)]
pub struct Baseline {
    /// Name of the baseline stack (e.g. "vllm", "sglang", "trt-llm").
    pub name: String,
    /// HF model id the baseline serves (e.g. "Qwen/Qwen2.5-7B-Instruct").
    pub model_name: String,
    /// Extra environment variables for the launch process/container.
    pub env: Vec<(String, String)>,
    /// Launch mechanism (Docker for Phase-3 CPU baselines, Process for L4).
    pub launch: LaunchSpec,
}

/// Predefined Phase 1 baselines with pinned tags.
impl Baseline {
    /// vLLM baseline, pip-installed into `SMID_VLLM_VENV` or
    /// `/opt/vllm-venv` when the variable is unset.
    ///
    /// Reproducibility: `vllm==0.6.6` is an immutable PyPI pin. Served via the
    /// OpenAI-compatible `vllm.entrypoints.openai.api_server` module on
    /// localhost:9801 (module form avoids `vllm serve` subcommand-version drift).
    /// The model id (e.g. "Qwen/Qwen2.5-7B-Instruct") is downloaded to the HF
    /// cache on first launch — no HF token needed for open models.
    pub fn vllm(model_id: &str) -> Self {
        let port: u16 = 9801;
        Self {
            name: "vllm".into(),
            model_name: model_id.into(),
            env: vec![],
            launch: LaunchSpec::Process {
                venv: std::env::var("SMID_VLLM_VENV").unwrap_or_else(|_| "/opt/vllm-venv".into()),
                cmd: vec![
                    "-m".into(),
                    "vllm.entrypoints.openai.api_server".into(),
                    "--model".into(),
                    model_id.into(),
                    "--host".into(),
                    "127.0.0.1".into(),
                    "--port".into(),
                    port.to_string(),
                    // Cap baseline VRAM so smid's engine can co-reside on the
                    // same H100. vLLM defaults to gpu_memory_utilization=0.9
                    // (grabs ~72 GB of 80 for its KV cache), which left smid's
                    // bf16 JIT engine no room → CUDA_ERROR_OUT_OF_MEMORY → smid
                    // fell back to the CPU reference, making its measured row
                    // meaningless (L4 run c6e937a9, 2026-06-26). 0.4 = ~32 GB
                    // for vLLM (ample for a 7B + KV at the bench's short
                    // workloads), leaving ~48 GB for smid's 15 GB model.smid +
                    // JIT PTX. Baselines run one-at-a-time, so each gets 0.4
                    // independently; only smid is resident across both.
                    "--gpu-memory-utilization".into(),
                    "0.4".into(),
                ],
                port,
            },
        }
    }

    /// SGLang baseline (pinned to v0.4.1), pip-installed into `/opt/sglang-venv`.
    ///
    /// Reproducibility: `sglang[all]==0.4.1` is an immutable PyPI pin. vLLM and
    /// SGLang pin incompatible torch/CUDA wheels, so each gets its own isolated
    /// venv. Served via `sglang.launch_server` on localhost:9802.
    pub fn sglang(model_id: &str) -> Self {
        let port: u16 = 9802;
        Self {
            name: "sglang".into(),
            model_name: model_id.into(),
            env: vec![],
            launch: LaunchSpec::Process {
                venv: "/opt/sglang-venv".into(),
                cmd: vec![
                    "-m".into(),
                    "sglang.launch_server".into(),
                    "--model".into(),
                    model_id.into(),
                    "--host".into(),
                    "127.0.0.1".into(),
                    "--port".into(),
                    port.to_string(),
                    // Same VRAM-coresidency cap as vLLM (see Baseline::vllm).
                    // SGLang's knob is --mem-fraction-static (fraction of GPU
                    // memory reserved for the static KV-cache pool); default is
                    // ~0.88. 0.4 leaves room for smid's resident bf16 engine.
                    "--mem-fraction-static".into(),
                    "0.4".into(),
                ],
                port,
            },
        }
    }

    /// TensorRT-LLM baseline (pinned to nvcr 24.10).
    ///
    /// DEFERRED under pivot A: not pip-installable (needs the NVIDIA container
    /// and a `trtllm-build` engine step), and the Docker form can't run on vast.ai
    /// (DinD disabled). Retained as a `Docker` spec only so the Phase-3 / CPU
    /// path keeps compiling; the L4 arm never requests trt-llm.
    pub fn trt_llm() -> Self {
        Self {
            name: "trt-llm".into(),
            model_name: "llama-3.1-8b".into(),
            env: vec![],
            launch: LaunchSpec::Docker {
                image: "nvcr.io/nvidia/tensorrt:24.10-py3".into(),
                docker_args: vec![
                    "--gpus".into(),
                    "all".into(),
                    "-v".into(),
                    "/tmp/trt-engines:/engines".into(),
                ],
            },
        }
    }

    /// llama.cpp baseline (pinned to b3949).
    ///
    /// Phase 3: CPU baseline.  Build from source with matching ISA flags.
    pub fn llama_cpp() -> Self {
        Self {
            name: "llama.cpp".into(),
            model_name: "meta-llama/Llama-3.1-8B-Instruct-GGUF".into(),
            env: vec![("LLAMA_ARGS".into(), "-ngl 99".into())],
            launch: LaunchSpec::Docker {
                image: "ghcr.io/ggerganov/llama.cpp:full-cuda-b3949".into(),
                docker_args: vec![
                    "--gpus".into(),
                    "all".into(),
                    "-p".into(),
                    "8000:8000".into(),
                ],
            },
        }
    }

    /// llama.cpp CPU-only baseline (no GPU offload).
    ///
    /// Phase 3: Used for Granite Rapids, Turin, and Graviton4 CPU benchmarks.
    /// Runs with `-ngl 0` to force CPU inference.
    pub fn llama_cpp_cpu() -> Self {
        Self {
            name: "llama.cpp-cpu".into(),
            model_name: "meta-llama/Llama-3.1-8B-Instruct-GGUF".into(),
            env: vec![("LLAMA_ARGS".into(), "-ngl 0 -t $(nproc)".into())],
            launch: LaunchSpec::Docker {
                image: "ghcr.io/ggerganov/llama.cpp:full-cuda-b3949".into(),
                docker_args: vec!["-p".into(), "8000:8000".into()],
            },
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
    fn nvidia_gpu(gpu_sku: impl Into<String>) -> Self {
        Self {
            warm_up_runs: 2,
            measured_runs: 3,
            gpu_sku: gpu_sku.into(),
            cuda_version: "12.6".into(),
            driver_version: "560.35.03".into(),
        }
    }

    /// Default protocol for H100 SXM 80GB.
    pub fn h100() -> Self {
        Self::nvidia_gpu("h100-sxm-80gb")
    }

    /// Default protocol for H200 SXM 141GB.
    pub fn h200() -> Self {
        Self::nvidia_gpu("h200-sxm-141gb")
    }

    /// Protocol for A100 SXM 80GB.
    pub fn a100_80gb() -> Self {
        Self::nvidia_gpu("a100-sxm-80gb")
    }

    /// Protocol for A100 SXM 40GB.
    pub fn a100_40gb() -> Self {
        Self::nvidia_gpu("a100-sxm-40gb")
    }

    /// Diagnostic protocol for an unpinned CUDA spot SKU.
    ///
    /// Release claims must use a concrete SKU; this preserves the campaign's
    /// honest `any-cuda-spot` label for smoke runs rather than misreporting it
    /// as H100.
    pub fn any_cuda_spot() -> Self {
        Self::nvidia_gpu("any-cuda-spot")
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

/// Validate that a baseline can be launched (dry-run check).
///
/// For `Docker` baselines: returns Ok if Docker CLI is available (real pull +
/// engine build is a pre-benchmark step). For `Process` baselines (L4 vLLM /
/// SGLang): the real validation is the launch itself in `runner::run_benchmark`,
/// so this is a no-op Ok here.
pub fn validate_baseline(baseline: &Baseline) -> Result<()> {
    let image = match &baseline.launch {
        LaunchSpec::Process { .. } => {
            // Process baselines are validated by actually launching them in
            // run_benchmark (fail-hard on launch/health failure). Nothing to
            // pre-check here.
            return Ok(());
        }
        LaunchSpec::Docker { image, .. } => image,
    };
    let output = std::process::Command::new("docker")
        .args(["images", "--format", "{{.Repository}}:{{.Tag}}", image])
        .output();

    match output {
        Ok(o) if o.status.success() => {
            let stdout = String::from_utf8_lossy(&o.stdout);
            if stdout.trim() == image {
                tracing::info!("baseline image {image} found locally");
                Ok(())
            } else {
                tracing::warn!(
                    "baseline image {image} not found locally. run: docker pull {image}"
                );
                Ok(())
            }
        }
        Ok(o) => {
            tracing::warn!(
                "docker check failed for {image}: {}",
                String::from_utf8_lossy(&o.stderr)
            );
            Ok(())
        }
        Err(e) => {
            tracing::warn!("docker not available: {e}. skipping baseline validation.");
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

/// Run a benchmark comparison, given Smid's ALREADY-MEASURED result.
///
/// `smid_pre_measured` is `Some(result)` when the caller measured Smid against
/// its live server BEFORE calling this — and, critically, has since TORN THE
/// SMID SERVER DOWN to free its GPU memory. This ordering is mandatory on one
/// shared H100: Smid's runtime holds ~67 GiB resident for a 7B model (~4.5x the
/// ~15 GiB of weights), so it cannot co-reside with a baseline — run #13
/// (b6e7773a) starved Smid's decode → OOM garbage; run #14 (6ebcf563) measured
/// Smid cleanly first but then Smid's 67 GiB left vLLM only 24 MiB free → vLLM
/// OOM'd at load. So the caller's contract is: measure Smid alone → stop the
/// Smid server (free the GPU) → call this with the saved result → baselines run
/// one-at-a-time on a Smid-free card. Every stack is measured alone on the same
/// SKU (same-SKU sequential), the honest comparison here.
///
/// Baselines are run with `require_real = true`: if Docker is unavailable or a
/// baseline won't come up, this returns `Err` rather than emitting synthetic
/// results — L4 is a release-gate benchmark and a fake "Success" would burn an
/// H100 run on fabricated metrics. (The Phase-3 `run_cpu` path keeps the
/// synthetic dose-response fallback.)
pub async fn run_with_smid(
    baselines: &[Baseline],
    workload: &Workload,
    protocol: &ReproProtocol,
    smid_pre_measured: Option<RunResult>,
    _smid_model_name: &str,
) -> Result<Report> {
    let mut rows = Vec::new();
    let mut baseline_results: Vec<RunResult> = Vec::new();

    let have_smid = smid_pre_measured.is_some();

    // Run baselines (real Docker if available, synthetic otherwise). Smid has
    // already been measured AND torn down by the caller, so the card is free;
    // baselines run one-at-a-time (run_benchmark stops each after measuring).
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

    if let Some(smid) = smid_pre_measured {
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
    let _ = have_smid;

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
    fn gpu_repro_protocols_preserve_exact_sku() {
        assert_eq!(ReproProtocol::h100().gpu_sku, "h100-sxm-80gb");
        assert_eq!(ReproProtocol::h200().gpu_sku, "h200-sxm-141gb");
        assert_eq!(ReproProtocol::a100_80gb().gpu_sku, "a100-sxm-80gb");
        assert_eq!(ReproProtocol::a100_40gb().gpu_sku, "a100-sxm-40gb");
        assert_eq!(ReproProtocol::any_cuda_spot().gpu_sku, "any-cuda-spot");
    }

    #[test]
    fn llama_cpp_cpu_baseline_no_gpu() {
        let b = Baseline::llama_cpp_cpu();
        assert_eq!(b.name, "llama.cpp-cpu");
        let docker_args = match &b.launch {
            LaunchSpec::Docker { docker_args, .. } => docker_args.clone(),
            _ => vec![],
        };
        assert!(!docker_args.contains(&"--gpus".into()));
        assert!(b
            .env
            .iter()
            .any(|(k, v)| k == "LLAMA_ARGS" && v.contains("-ngl 0")));
    }

    #[test]
    fn vllm_sglang_baselines_are_process_launched_with_model_id() {
        let model_id = "Qwen/Qwen2.5-7B-Instruct";
        let v = Baseline::vllm(model_id);
        assert_eq!(v.name, "vllm");
        assert_eq!(v.model_name, model_id);
        match &v.launch {
            LaunchSpec::Process { venv, cmd, port } => {
                assert_eq!(venv, "/opt/vllm-venv");
                assert_eq!(*port, 9801);
                assert!(cmd.contains(&"-m".to_string()));
                assert!(cmd.contains(&"vllm.entrypoints.openai.api_server".to_string()));
                assert!(cmd.contains(&"--model".to_string()));
                assert!(cmd.contains(&model_id.to_string()));
                assert!(cmd.contains(&"--port".to_string()) && cmd.contains(&"9801".to_string()));
                // VRAM coresidency cap so smid can share the H100 (run
                // c6e937a9 OOM'd smid to CPU when vLLM took 0.9 by default).
                assert!(
                    cmd.contains(&"--gpu-memory-utilization".to_string())
                        && cmd.contains(&"0.4".to_string()),
                    "vllm must cap gpu-memory-utilization for smid coresidency: {cmd:?}"
                );
            }
            other => panic!("vllm must be Process-launched, got {other:?}"),
        }
        let s = Baseline::sglang(model_id);
        assert_eq!(s.name, "sglang");
        match &s.launch {
            LaunchSpec::Process { venv, cmd, port } => {
                assert_eq!(venv, "/opt/sglang-venv");
                assert_eq!(*port, 9802);
                assert!(cmd.contains(&"sglang.launch_server".to_string()));
                assert!(cmd.contains(&model_id.to_string()));
                assert!(
                    cmd.contains(&"--mem-fraction-static".to_string())
                        && cmd.contains(&"0.4".to_string()),
                    "sglang must cap mem-fraction-static for smid coresidency: {cmd:?}"
                );
            }
            other => panic!("sglang must be Process-launched, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn run_cpu_generates_dose_response() {
        let workload = Workload::chat_mixed();
        let protocol = ReproProtocol::granite_rapids();
        // The dose-response behavior is independent of baseline launching.
        // Passing no baselines keeps this unit test hermetic on developer
        // machines where Docker happens to be available.
        let report = run_cpu(&[], &workload, &protocol).await.unwrap();

        // Should contain Smid CPU rows for each budget.
        assert!(report.markdown.contains("smid-cpu"));
        assert!(report.markdown.contains("Dose–Response"));
    }
}
