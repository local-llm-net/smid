//! Docker container lifecycle and benchmark HTTP client.
//!
//! Phase 2: real container launch, health-check polling, and metric
//! collection via OpenAI-compatible chat completions endpoint.

use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use futures::stream::{self, StreamExt};
use serde::Serialize;

use crate::harness::{Baseline, LaunchSpec, ReproProtocol, RunResult};
use crate::saturation::{GpuSaturation, SaturationSampler};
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
    tracing::info!(
        "started container {id} for baseline {} on port {port}",
        baseline.name
    );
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
async fn wait_for_health(port: u16, timeout: Duration, handle: &mut Handle) -> Result<()> {
    let client = reqwest::Client::new();
    let url = format!("http://localhost:{port}/health");
    let start = Instant::now();
    loop {
        if start.elapsed() > timeout {
            anyhow::bail!("health check timed out after {:?}", timeout);
        }
        if let Some(reason) = handle.early_exit()? {
            anyhow::bail!("baseline exited before health became ready: {reason}");
        }
        match client
            .get(&url)
            .timeout(Duration::from_secs(2))
            .send()
            .await
        {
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
    tokens_generated: u32,
}

#[derive(Debug, Default)]
struct SseTokenCounter {
    pending: Vec<u8>,
    content_events: u32,
    usage_tokens: Option<u32>,
    saw_done: bool,
}

impl SseTokenCounter {
    /// Feed an arbitrary HTTP body chunk. Returns `true` if it contained the
    /// first or a subsequent non-empty content event.
    fn push(&mut self, chunk: &[u8]) -> Result<bool> {
        self.pending.extend_from_slice(chunk);
        let before = self.content_events;

        while let Some(newline) = self.pending.iter().position(|&byte| byte == b'\n') {
            let line: Vec<u8> = self.pending.drain(..=newline).collect();
            self.process_line(&line)?;
        }

        Ok(self.content_events > before)
    }

    fn finish(&mut self) -> Result<()> {
        if !self.pending.is_empty() {
            let line = std::mem::take(&mut self.pending);
            self.process_line(&line)?;
        }
        Ok(())
    }

    fn process_line(&mut self, line: &[u8]) -> Result<()> {
        let line = line.strip_suffix(b"\n").unwrap_or(line);
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        let Some(mut payload) = line.strip_prefix(b"data:") else {
            return Ok(());
        };
        while payload.first() == Some(&b' ') {
            payload = &payload[1..];
        }
        if payload == b"[DONE]" {
            self.saw_done = true;
            return Ok(());
        }
        if payload.is_empty() {
            return Ok(());
        }

        let event: serde_json::Value =
            serde_json::from_slice(payload).context("invalid JSON in SSE data event")?;
        if let Some(message) = event
            .get("error")
            .and_then(|error| error.get("message"))
            .and_then(serde_json::Value::as_str)
        {
            anyhow::bail!("SSE server error: {message}");
        }
        if let Some(tokens) = event
            .get("usage")
            .and_then(|usage| usage.get("completion_tokens"))
            .and_then(serde_json::Value::as_u64)
        {
            self.usage_tokens =
                Some(u32::try_from(tokens).context("SSE completion token count exceeds u32")?);
        }

        let has_content = event
            .get("choices")
            .and_then(serde_json::Value::as_array)
            .into_iter()
            .flatten()
            .any(|choice| {
                choice
                    .get("delta")
                    .and_then(|delta| delta.get("content"))
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(|content| !content.is_empty())
                    || choice
                        .get("text")
                        .and_then(serde_json::Value::as_str)
                        .is_some_and(|text| !text.is_empty())
            });
        if has_content {
            self.content_events = self
                .content_events
                .checked_add(1)
                .context("SSE content event count overflow")?;
        }
        Ok(())
    }

    fn tokens_generated(&self) -> u32 {
        self.usage_tokens.unwrap_or(self.content_events)
    }
}

/// Hard bound for a single performance request, including its streamed body.
///
/// A server that cannot finish the repository's current longest response
/// (256 tokens) in ten minutes is not producing a useful release-gate
/// measurement. Bounding each request also leaves enough campaign wall time
/// for failure capture and teardown instead of letting a dead stream consume
/// the entire instance lease.
const PERFORMANCE_REQUEST_TIMEOUT: Duration = Duration::from_secs(600);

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
        .timeout(PERFORMANCE_REQUEST_TIMEOUT)
        .send()
        .await
        .context("failed to send chat completion request")?;

    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        anyhow::bail!("chat completions returned {status}: {body}");
    }

    let mut ttft_ms = None;
    let mut counter = SseTokenCounter::default();

    while let Some(chunk) = resp.chunk().await.transpose() {
        let chunk = chunk.context("stream read error")?;
        if counter.push(&chunk)? && ttft_ms.is_none() {
            ttft_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
        }
    }
    counter.finish()?;
    if !counter.saw_done {
        anyhow::bail!("stream ended before the [DONE] event");
    }
    let tokens_generated = counter.tokens_generated();
    if tokens_generated == 0 {
        anyhow::bail!("stream completed without a generated content token");
    }

    Ok(StreamMetrics {
        ttft_ms: ttft_ms.context("stream completed without a content TTFT event")?,
        tokens_generated,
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
    parse_chat_content(&body)
}

fn parse_chat_content(body: &serde_json::Value) -> Result<String> {
    let content = body
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|c| c.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .context("chat completion response has no assistant content")?;
    if content.is_empty() {
        anyhow::bail!("chat completion response has empty assistant content");
    }
    Ok(content.to_string())
}

/// Run the built-in MMLU smoke test against an OpenAI-compatible chat endpoint.
///
/// Returns accuracy as a percentage (0–100). Transport, HTTP, schema, and
/// inference failures invalidate the evaluation rather than being scored as
/// wrong model answers.
pub async fn run_mmlu_over_http(base_url: &str, model: &str, num_questions: usize) -> Result<f64> {
    let questions = smid_eval::suites::builtin_questions();
    let n = num_questions.min(questions.len());
    let mut correct = 0usize;
    for q in questions.iter().take(n) {
        let prompt = smid_eval::suites::format_mmlu_prompt(q);
        let output = send_chat_completion(base_url, model, &prompt, 16)
            .await
            .with_context(|| format!("MMLU request for `{}` failed", q.subject))?;
        let result = smid_eval::suites::score_mmlu(&output, q.answer);
        if result.correct {
            correct += 1;
        }
    }
    let accuracy = if n == 0 {
        0.0
    } else {
        correct as f64 / n as f64
    };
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
/// single-shot value in the paired reproducibility protocol.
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

#[derive(Debug)]
struct PassMetrics {
    ttft_p50_ms: f64,
    throughput_tok_s: f64,
    tokens_generated: u32,
}

/// Summarize one measured pass according to the reproducibility protocol:
/// p50 request TTFT and aggregate output tokens divided by pass wall time.
fn summarize_pass(metrics: &[StreamMetrics], elapsed: Duration) -> Result<PassMetrics> {
    if metrics.is_empty() {
        anyhow::bail!("benchmark pass completed without a successful request");
    }

    let mut ttfts: Vec<f64> = metrics.iter().map(|m| m.ttft_ms).collect();
    let tokens_generated = metrics
        .iter()
        .try_fold(0u32, |total, m| total.checked_add(m.tokens_generated))
        .context("benchmark token count overflow")?;
    let elapsed_s = elapsed.as_secs_f64();
    if elapsed_s <= 0.0 {
        anyhow::bail!("benchmark pass has zero wall-clock duration");
    }

    Ok(PassMetrics {
        ttft_p50_ms: p50(&mut ttfts),
        throughput_tok_s: f64::from(tokens_generated) / elapsed_s,
        tokens_generated,
    })
}

/// Run every prompt once with concurrency bounded by `batch_size`.
///
/// Performance runs fail hard if any request fails. Accepting a partial batch
/// would change the declared workload and can make an overloaded server look
/// artificially fast.
async fn measure_pass(
    base_url: &str,
    model: &str,
    workload: &Workload,
    max_tokens: u32,
) -> Result<PassMetrics> {
    if workload.prompts.is_empty() {
        anyhow::bail!("workload '{}' has no prompts", workload.name);
    }
    if workload.batch_size == 0 {
        anyhow::bail!("workload '{}' has batch_size=0", workload.name);
    }

    let concurrency = usize::try_from(workload.batch_size)
        .unwrap_or(usize::MAX)
        .min(workload.prompts.len());
    let started = Instant::now();
    let requests = stream::iter(workload.prompts.iter().enumerate().map(
        |(index, prompt)| async move {
            (
                index,
                send_streaming_request(base_url, model, prompt, max_tokens).await,
            )
        },
    ))
    .buffer_unordered(concurrency);
    futures::pin_mut!(requests);

    let mut metrics = Vec::with_capacity(workload.prompts.len());
    while let Some((index, result)) = requests.next().await {
        let metric = result.with_context(|| {
            format!(
                "workload '{}' request {index}/{} failed",
                workload.name,
                workload.prompts.len()
            )
        })?;
        metrics.push(metric);
    }

    summarize_pass(&metrics, started.elapsed())
}

/// Warm the declared concurrency path, then collect p50 metrics across passes.
async fn collect_performance(
    base_url: &str,
    model: &str,
    label: &str,
    workload: &Workload,
    protocol: &ReproProtocol,
) -> Result<(f64, f64, u32, Duration, Option<GpuSaturation>)> {
    for _ in 0..protocol.warm_up_runs {
        // A short response exercises the same scheduler/batch path without
        // spending a full measured response on warm-up.
        measure_pass(base_url, model, workload, 16)
            .await
            .with_context(|| format!("warm-up failed for {label}"))?;
    }
    tracing::info!(
        "completed {} warm-up runs for {} at batch_size={}",
        protocol.warm_up_runs,
        label,
        workload.batch_size
    );

    let measured = protocol.measured_runs.max(1) as usize;
    let mut run_ttfts = Vec::with_capacity(measured);
    let mut run_throughputs = Vec::with_capacity(measured);
    let mut total_tokens = 0u32;
    let saturation_sampler = SaturationSampler::start(label)?;
    let run_start = Instant::now();

    for pass in 0..measured {
        let metric = measure_pass(base_url, model, workload, workload.max_tokens)
            .await
            .with_context(|| {
                format!("measured pass {}/{} failed for {label}", pass + 1, measured)
            })?;
        run_ttfts.push(metric.ttft_p50_ms);
        run_throughputs.push(metric.throughput_tok_s);
        total_tokens = total_tokens
            .checked_add(metric.tokens_generated)
            .context("benchmark token count overflow across measured passes")?;
    }

    let duration = run_start.elapsed();
    let saturation = match saturation_sampler {
        Some(sampler) => sampler.finish()?,
        None => None,
    };
    Ok((
        p50(&mut run_ttfts),
        p50(&mut run_throughputs),
        total_tokens,
        duration,
        saturation,
    ))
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
/// **Integrity contract.** When `require_real` is `true` (the L4 release-gate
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
    /// Detect a process baseline that crashed during startup instead of
    /// spending the rest of the cold-load window polling an empty port.
    /// Docker health remains authoritative for container launch kinds.
    fn early_exit(&mut self) -> Result<Option<String>> {
        match self {
            Handle::Docker(_) => Ok(None),
            Handle::Process(child) => child
                .try_wait()
                .context("failed to inspect baseline process status")
                .map(|status| status.map(|status| status.to_string())),
        }
    }

    /// Stop the baseline server (kill container / process) and reap it.
    fn stop(self) {
        match self {
            Handle::Docker(c) => stop_container(&c),
            Handle::Process(child) => stop_baseline_process(child),
        }
    }
}

/// Launch a pinned baseline and execute a reproducible workload against it.
///
/// When `require_real` is true, missing launch dependencies and synthetic
/// fallbacks are treated as hard integrity failures.
pub async fn run_benchmark(
    baseline: &Baseline,
    workload: &Workload,
    protocol: &ReproProtocol,
    require_real: bool,
) -> Result<RunResult> {
    // Launch the baseline server. Dispatches on LaunchSpec; each arm applies
    // the require_real integrity gate on its own failure modes.
    let (base_url, port, mut handle) = match &baseline.launch {
        LaunchSpec::Docker { .. } => {
            if !docker_available() {
                if require_real {
                    anyhow::bail!(
                        "docker unavailable — cannot run Docker baseline '{}' for a real \
                         benchmark; refusing to emit synthetic results",
                        baseline.name
                    );
                }
                tracing::warn!(
                    "docker not available; using synthetic metrics for {}",
                    baseline.name
                );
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
                    tracing::warn!(
                        "failed to start container for {}: {e}; using synthetic metrics",
                        baseline.name
                    );
                    return Ok(synthetic_result(baseline, workload, protocol));
                }
            }
        }
        LaunchSpec::Process { port, .. } => {
            let port = *port;
            match start_baseline_process(baseline) {
                Ok((child, _)) => (
                    format!("http://localhost:{port}"),
                    port,
                    Handle::Process(child),
                ),
                Err(e) => {
                    if require_real {
                        anyhow::bail!(
                            "failed to spawn baseline '{}': {e} — refusing to emit synthetic \
                             results on the real-benchmark path",
                            baseline.name
                        );
                    }
                    tracing::warn!(
                        "failed to spawn baseline {}: {e}; using synthetic metrics",
                        baseline.name
                    );
                    return Ok(synthetic_result(baseline, workload, protocol));
                }
            }
        }
    };

    // Wait for server to be ready.
    if let Err(e) = wait_for_health(port, BASELINE_HEALTH_TIMEOUT, &mut handle).await {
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
    let measurement = measure_workload(
        &base_url,
        &baseline.model_name,
        baseline.name.as_str(),
        workload,
        protocol,
    )
    .await;

    // Always tear down the server, including failed/timeout measurements.
    handle.stop();
    let (ttft_ms, throughput_tok_s, total_tokens, duration, mmlu_score, saturation) = measurement?;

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
        saturation,
    })
}

/// Shared measurement loop: warm up, then `measured_runs` passes of per-prompt
/// streaming requests, reporting p50 TTFT / throughput across runs, plus the
/// MMLU score over HTTP. Returns `(ttft_ms, throughput_tok_s, total_tokens,
/// duration, mmlu_score, saturation)`.
async fn measure_workload(
    base_url: &str,
    model: &str,
    baseline_name: &str,
    workload: &Workload,
    protocol: &ReproProtocol,
) -> Result<(f64, f64, u32, Duration, f64, Option<GpuSaturation>)> {
    let (ttft_ms, throughput_tok_s, total_tokens, duration, saturation) =
        collect_performance(base_url, model, baseline_name, workload, protocol).await?;

    let mmlu_score = run_mmlu_over_http(base_url, model, 10)
        .await
        .with_context(|| format!("MMLU evaluation failed for {baseline_name}"))?;

    Ok((
        ttft_ms,
        throughput_tok_s,
        total_tokens,
        duration,
        mmlu_score,
        saturation,
    ))
}

/// Synthetic fallback result when Docker is unavailable.
fn synthetic_result(
    baseline: &Baseline,
    workload: &Workload,
    _protocol: &ReproProtocol,
) -> RunResult {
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
        saturation: None,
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

    let (ttft_ms, throughput_tok_s, total_tokens, duration, saturation) =
        collect_performance(&base_url, model_name, "smid", workload, protocol).await?;

    let mmlu_score = run_mmlu_over_http(&base_url, model_name, 10)
        .await
        .context("Smid MMLU evaluation failed")?;

    Ok(RunResult {
        baseline: "smid".into(),
        workload: workload.name.clone(),
        ttft_ms,
        throughput_tok_s,
        mmlu_score,
        error_budget: 0.0,
        speedup: 0.0, // computed later against baseline
        duration,
        tokens_generated: total_tokens,
        success: true,
        error: None,
        saturation,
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
        let r = run_benchmark(
            &baseline,
            &Workload::chat_mixed(),
            &ReproProtocol::default(),
            true,
        )
        .await;
        let err = r.expect_err("require_real=true must Err when the baseline process can't spawn");
        assert!(
            err.to_string().contains("spawn"),
            "expected a spawn-failure error, got: {err}"
        );
    }

    #[tokio::test]
    async fn run_benchmark_process_arm_fails_fast_when_child_exits() {
        use std::os::unix::fs::PermissionsExt;

        let root = tempfile::tempdir().unwrap();
        let bin = root.path().join("bin");
        std::fs::create_dir(&bin).unwrap();
        let python = bin.join("python");
        std::fs::write(&python, "#!/bin/sh\nexit 42\n").unwrap();
        std::fs::set_permissions(&python, std::fs::Permissions::from_mode(0o755)).unwrap();
        let baseline = Baseline {
            name: "crash".into(),
            model_name: "x".into(),
            env: vec![],
            launch: crate::harness::LaunchSpec::Process {
                venv: root.path().display().to_string(),
                cmd: vec![],
                port: 9,
            },
        };

        let start = Instant::now();
        let error = run_benchmark(
            &baseline,
            &Workload::chat_mixed(),
            &ReproProtocol::default(),
            true,
        )
        .await
        .expect_err("an exited baseline must fail the real benchmark");

        assert!(
            error.to_string().contains("exited before health"),
            "unexpected error: {error}"
        );
        assert!(start.elapsed() < Duration::from_secs(5));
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
        let err =
            r.expect_err("require_real=true must Err when docker is absent for a Docker baseline");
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
    fn summarize_pass_uses_aggregate_tokens_over_wall_time() {
        let metrics = vec![
            StreamMetrics {
                ttft_ms: 30.0,
                tokens_generated: 40,
            },
            StreamMetrics {
                ttft_ms: 10.0,
                tokens_generated: 60,
            },
            StreamMetrics {
                ttft_ms: 20.0,
                tokens_generated: 50,
            },
        ];

        let summary = summarize_pass(&metrics, Duration::from_secs(3)).unwrap();
        assert_eq!(summary.ttft_p50_ms, 20.0);
        assert_eq!(summary.tokens_generated, 150);
        assert!(
            (summary.throughput_tok_s - 50.0).abs() < f64::EPSILON,
            "150 aggregate tokens / 3 seconds = 50 tok/s, got {}",
            summary.throughput_tok_s
        );
    }

    #[test]
    fn summarize_pass_rejects_empty_pass() {
        let err = summarize_pass(&[], Duration::from_secs(1)).unwrap_err();
        assert!(err.to_string().contains("without a successful request"));
    }

    #[test]
    fn sse_counter_handles_chunk_boundaries_and_ignores_terminal_events() {
        let mut counter = SseTokenCounter::default();
        assert!(!counter
            .push(b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n")
            .unwrap());
        assert!(!counter
            .push(b"data: {\"choices\":[{\"delta\":{\"content\":\"hel")
            .unwrap());
        assert!(counter
            .push(b"lo\"}}]}\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"!\"}}]}\n\n")
            .unwrap());
        assert!(!counter
            .push(b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n")
            .unwrap());
        assert!(!counter.push(b"data: [DONE]\n\n").unwrap());
        counter.finish().unwrap();

        assert_eq!(counter.tokens_generated(), 2);
        assert!(counter.saw_done);
    }

    #[test]
    fn sse_counter_prefers_server_usage_when_available() {
        let mut counter = SseTokenCounter::default();
        counter
            .push(
                b"data: {\"choices\":[{\"delta\":{\"content\":\"multi-token chunk\"}}]}\n\n\
                  data: {\"choices\":[],\"usage\":{\"completion_tokens\":7}}\n\n\
                  data: [DONE]\n\n",
            )
            .unwrap();
        counter.finish().unwrap();

        assert_eq!(counter.content_events, 1);
        assert_eq!(counter.tokens_generated(), 7);
        assert!(counter.saw_done);
    }

    #[test]
    fn sse_counter_rejects_terminal_server_errors_after_content() {
        let mut counter = SseTokenCounter::default();
        counter
            .push(b"data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n")
            .unwrap();
        let error = counter
            .push(
                b"data: {\"error\":{\"message\":\"inference failed\"}}\n\n\
                  data: [DONE]\n\n",
            )
            .unwrap_err();
        assert!(error.to_string().contains("inference failed"));
    }

    #[test]
    fn chat_content_parser_requires_non_empty_assistant_text() {
        let valid = serde_json::json!({
            "choices": [{"message": {"content": "A"}}]
        });
        assert_eq!(parse_chat_content(&valid).unwrap(), "A");

        for invalid in [
            serde_json::json!({"error": {"message": "failed"}}),
            serde_json::json!({"choices": []}),
            serde_json::json!({"choices": [{"message": {"content": ""}}]}),
        ] {
            assert!(parse_chat_content(&invalid).is_err());
        }
    }

    #[tokio::test]
    async fn measure_pass_rejects_invalid_workloads_before_http() {
        let empty = Workload {
            name: "empty".into(),
            prompts: vec![],
            max_tokens: 1,
            expected_tokens: 1,
            batch_size: 1,
        };
        let err = measure_pass("http://127.0.0.1:9", "model", &empty, 1)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("no prompts"));

        let zero_batch = Workload {
            name: "zero-batch".into(),
            prompts: vec!["hello".into()],
            max_tokens: 1,
            expected_tokens: 1,
            batch_size: 0,
        };
        let err = measure_pass("http://127.0.0.1:9", "model", &zero_batch, 1)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("batch_size=0"));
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
            saturation: None,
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
            saturation: None,
        };
        let smid = RunResult {
            baseline: "smid".into(),
            ttft_ms: 50.0,
            throughput_tok_s: 0.0,
            ..baseline.clone()
        };
        let speedup = compute_speedup(&smid, &baseline);
        assert!(
            (speedup - 2.0).abs() < 0.01,
            "100/50 = 2.0x via ttft, got {speedup}"
        );
    }
}
