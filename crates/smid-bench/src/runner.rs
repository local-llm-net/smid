//! Docker container lifecycle and benchmark HTTP client.
//!
//! Phase 2: real container launch, health-check polling, and metric
//! collection via OpenAI-compatible chat completions endpoint.

use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use futures::stream::{FuturesUnordered, StreamExt};
use serde::Serialize;

use crate::harness::{Baseline, LaunchSpec, ReproProtocol, RunResult};
use crate::workload::Workload;

// ------------------------------------------------------------------
// Docker container manager
// ------------------------------------------------------------------

/// A running Docker container.
struct Container {
    id: String,
    _port: u16,
}

/// Check if Docker is available on this host.
pub fn docker_available() -> bool {
    std::process::Command::new("docker")
        .arg("info")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// Start a baseline container. Returns the container handle.
fn start_container(baseline: &Baseline, port: u16) -> Result<Container> {
    let (image, docker_args) = match &baseline.launch {
        LaunchSpec::Docker { image, docker_args } => (image.clone(), docker_args.clone()),
        LaunchSpec::Process { .. } => {
            anyhow::bail!(
                "start_container called for a Process baseline '{}' (should launch as a process)",
                baseline.name
            );
        }
    };
    let mut args = vec![
        "run".to_string(),
        "-d".to_string(),
        "--rm".to_string(),
        "-p".to_string(),
        format!("{port}:8000"),
    ];
    args.extend(docker_args);
    args.push(image);
    // Per-baseline server args.
    match baseline.name.as_str() {
        "llama.cpp" | "llama.cpp-cpu" => {
            args.push("-m".into());
            args.push(format!("/models/{}", baseline.model_name));
        }
        _ => {}
    }
    for (k, v) in &baseline.env {
        args.push("-e".into());
        args.push(format!("{k}={v}"));
    }

    let output = std::process::Command::new("docker")
        .args(&args)
        .output()
        .context("failed to start docker container")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        anyhow::bail!("docker run failed: {stderr}");
    }
    let id = String::from_utf8_lossy(&output.stdout).trim().to_string();
    tracing::info!("started container {id} for baseline {} on port {port}", baseline.name);
    Ok(Container { id, _port: port })
}

/// Start a `Process` baseline (L4 vLLM / SGLang) as a background process from
/// its pip-installed venv. Returns the child handle + the port it serves on.
/// stdout/stderr go to `/tmp/smid-bench-<name>.log` for post-run diagnosis.
fn start_baseline_process(baseline: &Baseline) -> Result<(std::process::Child, u16)> {
    let (venv, cmd, port) = match &baseline.launch {
        LaunchSpec::Process { venv, cmd, port } => (venv.as_str(), cmd.clone(), *port),
        LaunchSpec::Docker { .. } => {
            anyhow::bail!(
                "start_baseline_process called for a Docker baseline '{}' (should use docker run)",
                baseline.name
            );
        }
    };
    let python = format!("{venv}/bin/python");
    let log_path = format!("/tmp/smid-bench-{}.log", baseline.name);
    let log = std::fs::File::create(&log_path)
        .with_context(|| format!("failed to open baseline log {log_path}"))?;
    let stderr = log
        .try_clone()
        .with_context(|| format!("failed to dup baseline log {log_path}"))?;
    let mut command = std::process::Command::new(&python);
    command
        .args(&cmd)
        .stdout(std::process::Stdio::from(log))
        .stderr(std::process::Stdio::from(stderr));
    for (k, v) in &baseline.env {
        command.env(k, v);
    }
    let child = command
        .spawn()
        .with_context(|| format!("failed to spawn baseline '{}' via {python}", baseline.name))?;
    tracing::info!(
        "spawned baseline {} (pid={}) on port {port}; logs -> {log_path}",
        baseline.name,
        child.id()
    );
    Ok((child, port))
}

/// Health-check window for a freshly launched baseline server.
///
/// vLLM/SGLang on a *first* launch (cold HF cache) must download the model
/// from HuggingFace (~15 GB for Qwen2.5-7B) AND load it onto the GPU before
/// `/health` responds. On a spot box that's routinely 3-6 min; the previous
/// 120s cap failed every cold launch (2026-06-25 L4 run 4ee02db2: vLLM timed
/// out at 120s mid-HF-download). 600s (10 min) covers a slow HF egress +
/// GPU load with margin; a baseline that's merely slow passes, one that's
/// crashed still fails (the bench logs to /tmp/smid-bench-<name>.log).
/// The two venvs share ~/.cache/huggingface, so only the first baseline pays
/// the download — the second reuses the cache and is fast.
const BASELINE_HEALTH_TIMEOUT: Duration = Duration::from_secs(600);

/// Poll the container's `/health` endpoint until it responds 200.
async fn wait_for_health(port: u16, timeout: Duration) -> Result<()> {
    let client = reqwest::Client::new();
    let url = format!("http://localhost:{port}/health");
    let start = Instant::now();
    loop {
        if start.elapsed() > timeout {
            anyhow::bail!("health check timed out after {:?}", timeout);
        }
        match client.get(&url).timeout(Duration::from_secs(2)).send().await {
            Ok(r) if r.status().is_success() => {
                tracing::info!("container on port {port} is healthy");
                return Ok(());
            }
            _ => {
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
        }
    }
}

/// Stop a running container.
fn stop_container(container: &Container) {
    let _ = std::process::Command::new("docker")
        .args(["stop", &container.id])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status();
    tracing::info!("stopped container {}", container.id);
}

/// Stop a running `Process` baseline by killing the child and reaping it.
fn stop_baseline_process(mut child: std::process::Child) {
    let pid = child.id();
    let _ = child.kill();
    // Reap so the process doesn't linger as a zombie; ignore errors (it may
    // already be gone).
    let _ = child.wait();
    tracing::info!("stopped baseline process pid={pid}");
}

// ------------------------------------------------------------------
// Benchmark HTTP client
// ------------------------------------------------------------------

/// A single chat completion request.
#[derive(Debug, Serialize)]
struct ChatRequest {
    model: String,
    messages: Vec<ChatMessage>,
    max_tokens: u32,
    stream: bool,
}

#[derive(Debug, Serialize)]
struct ChatMessage {
    role: String,
    content: String,
}

/// Metrics collected from a streaming response.
#[derive(Debug, Clone)]
struct StreamMetrics {
    ttft_ms: f64,
    throughput_tok_s: f64,
    tokens_generated: u32,
    _total_time_ms: f64,
}

/// Send a streaming chat completion request and collect metrics.
async fn send_streaming_request(
    base_url: &str,
    model: &str,
    prompt: &str,
    max_tokens: u32,
) -> Result<StreamMetrics> {
    let client = reqwest::Client::new();
    let req = ChatRequest {
        model: model.to_string(),
        messages: vec![ChatMessage {
            role: "user".into(),
            content: prompt.to_string(),
        }],
        max_tokens,
        stream: true,
    };

    let start = Instant::now();
    let mut resp = client
        .post(format!("{base_url}/v1/chat/completions"))
        .json(&req)
        .send()
        .await
        .context("failed to send chat completion request")?;

    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        anyhow::bail!("chat completions returned {status}: {body}");
    }

    let mut ttft_ms = 0.0f64;
    let mut tokens_generated = 0u32;
    let mut first_token = true;

    while let Some(chunk) = resp.chunk().await.transpose() {
        let chunk = chunk.context("stream read error")?;
        if first_token {
            ttft_ms = start.elapsed().as_secs_f64() * 1000.0;
            first_token = false;
        }
        // Count SSE "data: " lines as token events.
        tokens_generated += chunk
            .windows(6)
            .filter(|w| w == b"data: ")
            .count() as u32;
    }

    let total_time_ms = start.elapsed().as_secs_f64() * 1000.0;
    let throughput_tok_s = if total_time_ms > 0.0 {
        tokens_generated as f64 / (total_time_ms / 1000.0)
    } else {
        0.0
    };

    Ok(StreamMetrics {
        ttft_ms,
        throughput_tok_s,
        tokens_generated,
        _total_time_ms: total_time_ms,
    })
}

/// Send a single (non-streaming) chat completion and return the assistant content.
async fn send_chat_completion(
    base_url: &str,
    model: &str,
    prompt: &str,
    max_tokens: u32,
) -> Result<String> {
    let client = reqwest::Client::new();
    let req = ChatRequest {
        model: model.to_string(),
        messages: vec![ChatMessage {
            role: "user".into(),
            content: prompt.to_string(),
        }],
        max_tokens,
        stream: false,
    };
    let resp = client
        .post(format!("{base_url}/v1/chat/completions"))
        .json(&req)
        .timeout(Duration::from_secs(60))
        .send()
        .await
        .context("failed to send chat completion request")?;
    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        anyhow::bail!("chat completions returned {status}: {body}");
    }
    let body: serde_json::Value = resp
        .json()
        .await
        .context("failed to parse chat completion response")?;
    let content = body
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|c| c.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .unwrap_or("")
        .to_string();
    Ok(content)
}

/// Run the built-in MMLU smoke test against an OpenAI-compatible chat endpoint.
///
/// Returns accuracy as a percentage (0–100). Individual request failures are
/// logged and counted as incorrect rather than aborting the whole eval — the
/// goal is to produce a baseline number even when the server is flaky.
pub async fn run_mmlu_over_http(
    base_url: &str,
    model: &str,
    num_questions: usize,
) -> Result<f64> {
    let questions = smid_eval::suites::builtin_questions();
    let n = num_questions.min(questions.len());
    let mut correct = 0usize;
    for q in questions.iter().take(n) {
        let prompt = smid_eval::suites::format_mmlu_prompt(q);
        let output = match send_chat_completion(base_url, model, &prompt, 16).await {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!("mmlu request failed: {e}");
                continue;
            }
        };
        let result = smid_eval::suites::score_mmlu(&output, q.answer);
        if result.correct {
            correct += 1;
        }
    }
    let accuracy = if n == 0 { 0.0 } else { correct as f64 / n as f64 };
    Ok(accuracy * 100.0)
}

// ------------------------------------------------------------------
// Statistics
// ------------------------------------------------------------------

/// Compute the p50 (median) of a slice of `f64` samples.
///
/// Sorts `samples` in place and returns the median: the middle value for an
/// odd count, or the average of the two middle values for an even count.
/// Returns `0.0` for an empty slice.
///
/// Used to aggregate per-run TTFT / throughput across `measured_runs` passes
/// so reported metrics are the p50 across N measured runs rather than a
/// single-shot value (Phase-1 reproducibility protocol).
fn p50(samples: &mut [f64]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = samples.len();
    if n % 2 == 1 {
        samples[n / 2]
    } else {
        (samples[n / 2 - 1] + samples[n / 2]) / 2.0
    }
}

// ------------------------------------------------------------------
// Orchestration
// ------------------------------------------------------------------

/// Run a real benchmark against a baseline server.
///
/// Launches the baseline per its `LaunchSpec` (Docker container for Phase-3
/// CPU baselines, pip-installed background process for L4 vLLM/SGLang), waits
/// for `/health`, warms up, collects metrics across the workload prompts, and
/// cleans up.
///
/// **Integrity contract.** When `require_real` is `true` (the L4 / Phase-1
/// result path via `harness::run_with_smid`), a missing Docker daemon, a
/// container/process that won't start, or a server that never becomes healthy
/// are all HARD errors — this function returns `Err` rather than emitting a
/// synthetic `RunResult`. Synthetic results report `success: true` with
/// zeroed metrics, which on the L4 path would masquerade as a real benchmark
/// number and burn an H100 run on a fake "Success". When `require_real` is
/// `false` (the Phase-3 `run_cpu` path, where real CPU baselines aren't
/// implemented yet), the synthetic dose-response fallback is preserved so that
/// path keeps working without Docker.
/// A running baseline server + how to tear it down.
enum Handle {
    Docker(Container),
    Process(std::process::Child),
}

impl Handle {
    /// Stop the baseline server (kill container / process) and reap it.
    fn stop(self) {
        match self {
            Handle::Docker(c) => stop_container(&c),
            Handle::Process(child) => stop_baseline_process(child),
        }
    }
}

pub async fn run_benchmark(
    baseline: &Baseline,
    workload: &Workload,
    protocol: &ReproProtocol,
    require_real: bool,
) -> Result<RunResult> {
    // Launch the baseline server. Dispatches on LaunchSpec; each arm applies
    // the require_real integrity gate on its own failure modes.
    let (base_url, port, handle) = match &baseline.launch {
        LaunchSpec::Docker { .. } => {
            if !docker_available() {
                if require_real {
                    anyhow::bail!(
                        "docker unavailable — cannot run Docker baseline '{}' for a real \
                         benchmark; refusing to emit synthetic results",
                        baseline.name
                    );
                }
                tracing::warn!("docker not available; using synthetic metrics for {}", baseline.name);
                return Ok(synthetic_result(baseline, workload, protocol));
            }
            let port: u16 = 9800;
            match start_container(baseline, port) {
                Ok(c) => (format!("http://localhost:{port}"), port, Handle::Docker(c)),
                Err(e) => {
                    if require_real {
                        anyhow::bail!(
                            "failed to start container for baseline '{}': {e} — refusing to \
                             emit synthetic results on the real-benchmark path",
                            baseline.name
                        );
                    }
                    tracing::warn!("failed to start container for {}: {e}; using synthetic metrics", baseline.name);
                    return Ok(synthetic_result(baseline, workload, protocol));
                }
            }
        }
        LaunchSpec::Process { port, .. } => {
            let port = *port;
            match start_baseline_process(baseline) {
                Ok((child, _)) => (format!("http://localhost:{port}"), port, Handle::Process(child)),
                Err(e) => {
                    if require_real {
                        anyhow::bail!(
                            "failed to spawn baseline '{}': {e} — refusing to emit synthetic \
                             results on the real-benchmark path",
                            baseline.name
                        );
                    }
                    tracing::warn!("failed to spawn baseline {}: {e}; using synthetic metrics", baseline.name);
                    return Ok(synthetic_result(baseline, workload, protocol));
                }
            }
        }
    };

    // Wait for server to be ready.
    if let Err(e) = wait_for_health(port, BASELINE_HEALTH_TIMEOUT).await {
        handle.stop();
        if require_real {
            anyhow::bail!(
                "baseline '{}' health check failed: {e} — refusing to emit synthetic \
                 results on the real-benchmark path",
                baseline.name
            );
        }
        tracing::warn!("baseline {} health check failed: {e}", baseline.name);
        return Ok(synthetic_result(baseline, workload, protocol));
    }

    // Warm-up + measured runs + MMLU (shared across launch kinds).
    let (ttft_ms, throughput_tok_s, total_tokens, duration, mmlu_score) =
        measure_workload(&base_url, &baseline.model_name, baseline.name.as_str(), workload, protocol).await;

    // Tear down the server.
    handle.stop();

    Ok(RunResult {
        baseline: baseline.name.clone(),
        workload: workload.name.clone(),
        ttft_ms,
        throughput_tok_s,
        mmlu_score,
        error_budget: 0.0,
        speedup: 1.0,
        duration,
        tokens_generated: total_tokens,
        success: true,
        error: None,
    })
}

/// Shared measurement loop: warm up, then `measured_runs` passes of per-prompt
/// streaming requests, reporting p50 TTFT / throughput across runs, plus the
/// MMLU score over HTTP. Returns `(ttft_ms, throughput_tok_s, total_tokens,
/// duration, mmlu_score)`.
async fn measure_workload(
    base_url: &str,
    model: &str,
    baseline_name: &str,
    workload: &Workload,
    protocol: &ReproProtocol,
) -> (f64, f64, u32, Duration, f64) {
    // Warm-up runs.
    for _ in 0..protocol.warm_up_runs {
        let warm_prompt = &workload.prompts[0];
        let _ = send_streaming_request(base_url, model, warm_prompt, 16).await;
    }
    tracing::info!("completed {} warm-up runs for {}", protocol.warm_up_runs, baseline_name);

    // Measured runs: collect per-run mean TTFT / throughput across
    // `protocol.measured_runs` passes, then report the p50 across runs.
    let measured = protocol.measured_runs.max(1) as usize;
    let mut run_ttfts: Vec<f64> = Vec::with_capacity(measured);
    let mut run_throughputs: Vec<f64> = Vec::with_capacity(measured);
    let mut total_tokens = 0u32;
    let run_start = Instant::now();

    for _ in 0..measured {
        // Fire ALL prompts concurrently — the server's continuous
        // batching scheduler can process them together (m=N matmul
        // instead of N×m=1). The throughput win comes from the
        // weight reads being shared across concurrent decode steps.
        // If the server doesn't batch (smid today), this still works
        // — the requests just queue server-side and are processed
        // one at a time, but the client doesn't block on each one
        // sequentially (TTFT is measured from the first byte, not
        // from request submission).
        let mut futures = FuturesUnordered::new();
        for prompt in &workload.prompts {
            futures.push(send_streaming_request(base_url, model, prompt, workload.max_tokens));
        }
        let mut pass_ttft = 0.0f64;
        let mut pass_throughput = 0.0f64;
        let mut pass_ok = 0u32;
        while let Some(result) = futures.next().await {
            match result {
                Ok(m) => {
                    pass_ttft += m.ttft_ms;
                    pass_throughput += m.throughput_tok_s;
                    total_tokens += m.tokens_generated;
                    pass_ok += 1;
                }
                Err(e) => {
                    tracing::warn!("request failed for {}: {e}", baseline_name);
                }
            }
        }
        if pass_ok > 0 {
            let n = pass_ok as f64;
            run_ttfts.push(pass_ttft / n);
            run_throughputs.push(pass_throughput / n);
        }
    }

    let ttft_ms = p50(&mut run_ttfts);
    let throughput_tok_s = p50(&mut run_throughputs);
    let duration = run_start.elapsed();

    let mmlu_score = match run_mmlu_over_http(base_url, model, 10).await {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!("mmlu eval failed for {}: {e}", baseline_name);
            0.0
        }
    };

    (ttft_ms, throughput_tok_s, total_tokens, duration, mmlu_score)
}

/// Synthetic fallback result when Docker is unavailable.
fn synthetic_result(baseline: &Baseline, workload: &Workload, _protocol: &ReproProtocol) -> RunResult {
    RunResult {
        baseline: baseline.name.clone(),
        workload: workload.name.clone(),
        ttft_ms: 0.0,
        throughput_tok_s: 0.0,
        mmlu_score: 0.0,
        error_budget: 0.0,
        speedup: 1.0,
        duration: Duration::ZERO,
        tokens_generated: workload.expected_tokens,
        success: true,
        error: Some("docker unavailable — synthetic result".into()),
    }
}

// ------------------------------------------------------------------
// Smid server benchmark
// ------------------------------------------------------------------

/// Run a benchmark against a Smid server (assumed already running).
pub async fn run_smid_benchmark(
    port: u16,
    model_name: &str,
    workload: &Workload,
    protocol: &ReproProtocol,
) -> Result<RunResult> {
    let base_url = format!("http://localhost:{port}");

    // Warm-up.
    for _ in 0..protocol.warm_up_runs {
        let warm_prompt = &workload.prompts[0];
        let _ = send_streaming_request(&base_url, model_name, warm_prompt, 16).await;
    }

    // Measured runs: collect per-run mean TTFT / throughput across
    // `protocol.measured_runs` passes, then report the p50 across runs.
    let measured = protocol.measured_runs.max(1) as usize;
    let mut run_ttfts: Vec<f64> = Vec::with_capacity(measured);
    let mut run_throughputs: Vec<f64> = Vec::with_capacity(measured);
    let mut total_tokens = 0u32;
    let run_start = Instant::now();

    for _ in 0..measured {
        let mut futures = FuturesUnordered::new();
        for prompt in &workload.prompts {
            futures.push(send_streaming_request(&base_url, model_name, prompt, workload.max_tokens));
        }
        let mut pass_ttft = 0.0f64;
        let mut pass_throughput = 0.0f64;
        let mut pass_ok = 0u32;
        while let Some(result) = futures.next().await {
            match result {
                Ok(m) => {
                    pass_ttft += m.ttft_ms;
                    pass_throughput += m.throughput_tok_s;
                    total_tokens += m.tokens_generated;
                    pass_ok += 1;
                }
                Err(e) => {
                    tracing::warn!("smid request failed: {e}");
                }
            }
        }
        if pass_ok > 0 {
            let n = pass_ok as f64;
            run_ttfts.push(pass_ttft / n);
            run_throughputs.push(pass_throughput / n);
        }
    }

    let ttft_ms = p50(&mut run_ttfts);
    let throughput_tok_s = p50(&mut run_throughputs);

    let mmlu_score = match run_mmlu_over_http(&base_url, model_name, 10).await {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!("smid mmlu eval failed: {e}");
            0.0
        }
    };

    Ok(RunResult {
        baseline: "smid".into(),
        workload: workload.name.clone(),
        ttft_ms,
        throughput_tok_s,
        mmlu_score,
        error_budget: 0.0,
        speedup: 0.0, // computed later against baseline
        duration: run_start.elapsed(),
        tokens_generated: total_tokens,
        success: true,
        error: None,
    })
}

/// Compute speedup of smid vs the first baseline.
pub fn compute_speedup(smid: &RunResult, baseline: &RunResult) -> f64 {
    if baseline.throughput_tok_s > 0.0 && smid.throughput_tok_s > 0.0 {
        smid.throughput_tok_s / baseline.throughput_tok_s
    } else if baseline.ttft_ms > 0.0 && smid.ttft_ms > 0.0 {
        baseline.ttft_ms / smid.ttft_ms
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::{Baseline, ReproProtocol};
    use crate::workload::Workload;

    #[test]
    fn docker_available_returns_bool() {
        // Should not panic regardless of Docker presence.
        let _ = docker_available();
    }

    #[tokio::test]
    async fn run_benchmark_process_arm_fails_hard_on_spawn_error() {
        // Deterministic Process-arm fail-hard: point at a venv that doesn't
        // exist so start_baseline_process's spawn fails. require_real=true must
        // return Err (not a synthetic Ok) — the integrity contract that keeps
        // L4 from reporting a fake "Success". No PATH/docker dependency.
        let baseline = Baseline {
            name: "bogus".into(),
            model_name: "x".into(),
            env: vec![],
            launch: crate::harness::LaunchSpec::Process {
                venv: "/nonexistent-smid-test-venv".into(),
                cmd: vec!["-m".into(), "no.such.module".into()],
                port: 9,
            },
        };
        let r = run_benchmark(&baseline, &Workload::chat_mixed(), &ReproProtocol::default(), true).await;
        let err = r.expect_err("require_real=true must Err when the baseline process can't spawn");
        assert!(
            err.to_string().contains("spawn"),
            "expected a spawn-failure error, got: {err}"
        );
    }

    #[tokio::test]
    async fn run_benchmark_docker_arm_fails_hard_when_docker_absent() {
        // Docker-arm fail-hard: clear PATH so `docker` can't be spawned, then
        // run a Docker baseline (llama.cpp-cpu) with require_real=true. Must
        // Err (not synthesize). PATH window is tiny — docker_available() is
        // sync and bails before any await; restore immediately after.
        let saved = std::env::var("PATH").ok();
        std::env::set_var("PATH", "");
        let r = run_benchmark(
            &Baseline::llama_cpp_cpu(),
            &Workload::chat_mixed(),
            &ReproProtocol::default(),
            true,
        )
        .await;
        match saved {
            Some(p) => std::env::set_var("PATH", p),
            None => std::env::remove_var("PATH"),
        }
        let err = r.expect_err("require_real=true must Err when docker is absent for a Docker baseline");
        assert!(
            err.to_string().contains("docker unavailable"),
            "expected docker-unavailable error, got: {err}"
        );
    }

    #[test]
    fn p50_odd_count_picks_middle() {
        let mut v = vec![30.0, 10.0, 20.0];
        assert_eq!(p50(&mut v), 20.0);
    }

    #[test]
    fn p50_even_count_averages_two_middle() {
        let mut v = vec![40.0, 10.0, 30.0, 20.0];
        assert_eq!(p50(&mut v), 25.0);
    }

    #[test]
    fn p50_single_sample() {
        let mut v = vec![7.0];
        assert_eq!(p50(&mut v), 7.0);
    }

    #[test]
    fn p50_empty_returns_zero() {
        let mut v: Vec<f64> = vec![];
        assert_eq!(p50(&mut v), 0.0);
    }

    #[test]
    fn synthetic_result_has_error_field() {
        let r = synthetic_result(
            &Baseline::vllm("Qwen/Qwen2.5-7B-Instruct"),
            &Workload::chat_mixed(),
            &ReproProtocol::default(),
        );
        assert!(r.error.is_some());
        assert!(r.error.as_ref().unwrap().contains("docker"));
    }

    #[test]
    fn compute_speedup_faster_smid() {
        let baseline = RunResult {
            baseline: "vllm".into(),
            workload: "test".into(),
            ttft_ms: 100.0,
            throughput_tok_s: 50.0,
            mmlu_score: 0.0,
            error_budget: 0.0,
            speedup: 1.0,
            duration: Duration::ZERO,
            tokens_generated: 100,
            success: true,
            error: None,
        };
        let smid = RunResult {
            baseline: "smid".into(),
            ttft_ms: 30.0,
            throughput_tok_s: 150.0,
            ..baseline.clone()
        };
        let speedup = compute_speedup(&smid, &baseline);
        assert!((speedup - 3.0).abs() < 0.01, "150/50 = 3.0x, got {speedup}");
    }

    #[test]
    fn compute_speedup_falls_back_to_ttft() {
        let baseline = RunResult {
            baseline: "vllm".into(),
            workload: "test".into(),
            ttft_ms: 100.0,
            throughput_tok_s: 0.0, // invalid
            mmlu_score: 0.0,
            error_budget: 0.0,
            speedup: 1.0,
            duration: Duration::ZERO,
            tokens_generated: 0,
            success: true,
            error: None,
        };
        let smid = RunResult {
            baseline: "smid".into(),
            ttft_ms: 50.0,
            throughput_tok_s: 0.0,
            ..baseline.clone()
        };
        let speedup = compute_speedup(&smid, &baseline);
        assert!((speedup - 2.0).abs() < 0.01, "100/50 = 2.0x via ttft, got {speedup}");
    }
}
