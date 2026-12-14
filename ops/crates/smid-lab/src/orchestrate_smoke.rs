//! One-shot Vast + Hetzner Object Storage smoke run through the orchestrator.
//!
//! Constructs a `VastAiProvider` (from `crate::vastai_provider`) with an
//! onstart factory that runs a single object round-trip via host-minted
//! presigned URLs (no long-lived storage credentials on the box), plus an
//! `OrchestrateRunner` that polls the same OK marker. The orchestrator
//! enforces ceilings, heartbeats, telemetry, and never-touches-volume.

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use smid_orchestrate::orchestrator::{
    JobIdentity, JobRunner, Orchestrator, OrchestratorConfig, Progress, RunOutput,
};
use smid_orchestrate::{CampaignJob, CostCeilings, Provider, ProvisionedInstance, TestLayer};
use smid_storage::backend::ObjectStore;
use smid_storage::S3ObjectStore;
use vastai_client::VastAiClient;

use crate::vastai_provider::{JobContext, RunCoordinator, VastAiProvider};

/// Minimal dyn-compatible view of a provider for the runner's
/// bail-early check. The full `Provider` trait returns `impl Future`
/// from its methods (RPITIT) which isn't object-safe; this trait
/// is the narrow surface the runner actually needs and is easy
/// to mock in tests. `VastAiProvider` implements it; the in-process
/// `StubProvider` from `smid-orchestrate` is wired in by wrapping
/// in a closure at the call site.
///
/// The `Pin<Box<dyn Future>>` return is the standard Rust pattern
/// for dyn-compatible async traits without pulling in the
/// `async_trait` macro. We only need one method, so the verbosity
/// is bounded.
pub trait DeadHostChecker: Send + Sync {
    /// Returns `true` if the instance is in a terminal state
    /// (`offline` / `exited` / `stopped` for vast.ai) — i.e. no
    /// further `.OK`/`.FAIL` will ever be written.
    fn is_dead<'a>(
        &'a self,
        instance_id: &'a str,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = bool> + Send + 'a>>;
}

impl DeadHostChecker for VastAiProvider {
    fn is_dead<'a>(
        &'a self,
        instance_id: &'a str,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = bool> + Send + 'a>> {
        Box::pin(async move {
            // The concrete `Provider` trait's `check_preempted` returns
            // `Result<bool>` (so a 5xx from vast.ai surfaces as Err).
            // For the bail-early check we collapse Err into "assume
            // alive" — we don't want a transient vast.ai outage to
            // cause the orchestrator to bail a healthy run.
            self.check_preempted(instance_id).await.unwrap_or(false)
        })
    }
}

/// Inputs the caller assembles before invoking the smoke.
pub struct SmokeInputs {
    /// vast.ai API key.
    pub vastai_api_key: String,
    /// Bucket-scoped access key (host-side only; mints presigned URLs).
    pub storage_access_key: String,
    /// Bucket-scoped secret key (host-side only; mints presigned URLs).
    pub storage_secret_key: String,
    /// Hetzner S3-compatible endpoint URL.
    pub s3_endpoint: String,
    /// Bucket name.
    pub s3_bucket: String,
    /// Hetzner region.
    pub s3_region: String,
    /// Container image. Needs `curl`; no long-lived storage credentials
    /// are exported into the rented box.
    pub image: String,
    /// Maximum dollars/hour we'll bid for a spot offer.
    pub max_dollars_per_hour: f64,
    /// Maximum wall-clock seconds for the runner to wait for the OK marker.
    pub max_wait_s: u64,
    /// Per-job ceiling (USD). Enforced by the orchestrator's SpendTracker.
    pub per_job_usd: f64,
    /// Per-session ceiling (USD).
    pub per_session_usd: f64,
}

/// Run a single smoke job end-to-end. Returns the JobReport.
pub async fn run_smoke(
    storage: S3ObjectStore,
    inputs: SmokeInputs,
) -> Result<smid_orchestrate::JobReport> {
    let _ = (
        &inputs.storage_access_key,
        &inputs.storage_secret_key,
        &inputs.s3_endpoint,
        &inputs.s3_bucket,
        &inputs.s3_region,
    );
    let coordinator = RunCoordinator::new();

    let factory = Arc::new(move |ctx: &JobContext| -> Result<String> {
        anyhow::ensure!(
            !ctx.ok_put_url.is_empty()
                && !ctx.model_url.is_empty()
                && !ctx.benchmark_put_url.is_empty(),
            "smoke JobContext missing presigned payload/OK URLs"
        );
        // Field reuse: benchmark_put_url = payload PUT, model_url = payload GET.
        Ok(smoke_onstart_script(
            &ctx.benchmark_put_url,
            &ctx.model_url,
            &ctx.ok_put_url,
        ))
    });

    let provider = Arc::new(VastAiProvider::new(
        VastAiClient::new(inputs.vastai_api_key.clone()),
        inputs.max_dollars_per_hour,
        factory,
        coordinator.clone(),
        Default::default(),
    ));

    let config = OrchestratorConfig {
        ceilings: CostCeilings {
            per_job_usd: inputs.per_job_usd,
            per_session_usd: inputs.per_session_usd,
        },
        container_image: inputs.image.clone(),
        max_dollars_per_hour: inputs.max_dollars_per_hour,
        volume_id: None,
    };

    let mut orchestrator = Orchestrator::new(storage.clone(), provider, config);

    let job = CampaignJob {
        campaign: "smoke".into(),
        model: "n/a".into(),
        gpu_sku: "smoke-any-spot".into(),
        workload: "object-storage-roundtrip".into(),
        layer: TestLayer::L0,
        sample_index: 0,
        tags: vec!["smoke".into()],
        acceptance: None,
        max_cost_usd: inputs.per_job_usd,
        max_wall_s: inputs.max_wait_s + 60,
        idle_timeout_s: 120,
        allow_on_demand: false,
    };

    // Force dedup miss: derive identity hashes from a fresh token.
    let token = uuid::Uuid::new_v4().to_string();
    let identity = JobIdentity {
        smid_binary_hash: blake3::hash(token.as_bytes()),
        execution_spec_hash: blake3::hash(b"object-storage-roundtrip-smoke"),
        smid_git_sha: token.clone(),
    };

    let runner = OrchestrateRunner {
        storage: storage.clone(),
        coordinator: coordinator.clone(),
        poll_interval: Duration::from_secs(5),
        max_wait: Duration::from_secs(inputs.max_wait_s),
        // Smoke has no provider-managed instance; the orchestrator
        // provisions a one-off box the smoke job tears down itself,
        // so the bail-early check would never fire here. `None`
        // disables the check.
        dead_host: None,
        dead_host_grace: Duration::from_secs(30),
        startup_grace: None,
    };

    let ok_key = format!("_smoke/orch-{token}.OK");
    let fail_key = format!("_smoke/orch-{token}.FAIL");
    let payload_key = format!("_smoke/payload-{token}");
    let payload_put_url = storage
        .presigned_put_url(&payload_key, Duration::from_secs(1800))
        .await
        .context("presign-put smoke payload")?;
    let payload_get_url = storage
        .presigned_url(&payload_key, Duration::from_secs(1800))
        .await
        .context("presign-get smoke payload")?;
    let ok_put_url = storage
        .presigned_put_url(&ok_key, Duration::from_secs(1800))
        .await
        .context("presign-put smoke .OK")?;

    coordinator.begin(JobContext {
        run_id: token.clone(),
        layer: TestLayer::L0,
        workload: "b2-roundtrip".into(),
        gpu_sku: "smoke".into(),
        model_id: "smoke/model".into(),
        min_smid_mmlu: None,
        binary_url: String::new(),
        started_put_url: String::new(),
        model_key: payload_key,
        model_url: payload_get_url,
        runtime_policy_key: String::new(),
        runtime_policy_url: String::new(),
        onstart_log_put_url: String::new(),
        serve_log_put_url: String::new(),
        benchmark_put_url: payload_put_url,
        ok_put_url,
        fail_put_url: String::new(),
        ok_key,
        fail_key,
        instance_id: None,
    });

    orchestrator
        .run_job(token.clone(), &job, &identity, &runner)
        .await
}

fn smoke_onstart_script(payload_put_url: &str, payload_get_url: &str, ok_put_url: &str) -> String {
    format!(
        r#"#!/bin/bash
exec > >(tee -a /var/log/smid-smoke.log) 2>&1
set -euo pipefail
echo "[$(date -u +%FT%TZ)] smid orchestrate-smoke starting on $(hostname)"
# Presigned fixed-object transfers only — no bucket credentials on the box.
PAYLOAD=/tmp/smoke-payload.txt
echo "smid-orch-smoke $(date -u +%FT%TZ) $(hostname)" > "$PAYLOAD"
curl -fsS --max-time 60 -X PUT --upload-file "$PAYLOAD" "{payload_put_url}"
curl -fsS --max-time 60 -o /tmp/got.txt "{payload_get_url}"
cmp -s "$PAYLOAD" /tmp/got.txt
echo "[$(date -u +%FT%TZ)] writing OK marker"
printf 'smoke-ok %s\n' "$(date -u +%FT%TZ)" | \
  curl -fsS --max-time 60 -X PUT --upload-file - "{ok_put_url}"
echo "[$(date -u +%FT%TZ)] done"
"#,
        payload_put_url = payload_put_url,
        payload_get_url = payload_get_url,
        ok_put_url = ok_put_url,
    )
}

/// JobRunner that reads the OK key from the `RunCoordinator` (which the
/// provider populated during `provision`) and polls object store for it.
/// `progress.tick()` runs every iteration so the orchestrator keeps the
/// heartbeat fresh and the idle watchdog satisfied.
///
/// Optionally takes a `provider` so it can also poll the vast.ai
/// instance's `cur_state`. If the host has been preempted / exited /
/// stopped for at least `dead_host_grace` (default 30s), the runner
/// bails early with a clear "host died" error instead of waiting
/// the full `max_wait` (65 min for L4) for an `.OK`/`.FAIL` that
/// will never come. L4 runs #16 (ccc9dc0e) and #17 (1be54141)
/// hit the same failure mode: the H100 went "exited" mid-bench,
/// the onstart never wrote `.OK`/`.FAIL`, and the runner polled
/// for 65 min wasting budget on a dead host. The `provider` is
/// `None` for the object store-only smoke path (no real instance to check).
///
/// `provider` is the concrete `VastAiProvider` (not the generic
/// `smid_orchestrate::Provider` trait) because the `Provider` trait
/// uses `impl Future` return types which aren't dyn-compatible. The
/// runner only needs the synchronous `check_preempted(&str) -> bool`
/// query, so an inherent method on the concrete type is enough —
/// and the runner is already smid-cli-internal.
pub struct OrchestrateRunner {
    pub storage: S3ObjectStore,
    pub coordinator: Arc<RunCoordinator>,
    pub poll_interval: Duration,
    pub max_wait: Duration,
    /// Concrete vast.ai provider used to query the instance's
    /// `cur_state`. `None` disables the bail-early check (smoke
    /// path has no provider-managed instance to monitor).
    pub dead_host: Option<Arc<dyn DeadHostChecker>>,
    /// Grace period between the first observation of a dead host
    /// and the bail. Vast.ai's `cur_state` can flicker
    /// ("running" → "stopping" → "stopped") during a clean
    /// instance teardown; we want to ignore those and only bail
    /// on a host that's been dead for `dead_host_grace`. The
    /// default 30s comfortably exceeds any normal teardown
    /// while still being far less than `max_wait` (which is up to
    /// 65 min for L4).
    pub dead_host_grace: Duration,
    /// Maximum time to wait for the pre-apt `.STARTED` beacon. `None` disables
    /// the guard for storage-only smoke tests that do not emit a beacon.
    pub startup_grace: Option<Duration>,
}

impl JobRunner for OrchestrateRunner {
    async fn run(
        &self,
        _job: &CampaignJob,
        instance: &ProvisionedInstance,
        progress: &mut dyn Progress,
    ) -> Result<RunOutput> {
        let ctx = self.coordinator.current().ok_or_else(|| {
            anyhow::anyhow!("runner: coordinator slot empty (caller must begin())")
        })?;
        let started = Instant::now();
        // Earliest monotonic time we observed the host as dead. None
        // = host is alive (or we haven't checked yet). The grace
        // window starts on the first dead observation, so a single
        // transient "stopping" between a clean teardown's lifecycle
        // states is forgiven.
        let mut first_dead_at: Option<Instant> = None;
        let mut startup_seen = false;
        let started_key = format!("runs/{}/.STARTED", ctx.run_id);
        // Treat transient `head` errors as "marker not present yet". A
        // object store-side `dispatch failure` (TLS handshake, DNS hiccup, server
        // 5xx) killed two paid runs that the box itself would have
        // finished — the box was destroyed on the host's network noise.
        // Real "broken" states surface through either the FAIL marker
        // or the wall-clock timeout, so we don't lose error visibility.
        loop {
            progress.tick();
            // Bail-early: if the vast.ai instance has been dead for
            // longer than `dead_host_grace`, no .OK / .FAIL is coming
            // and every additional poll wastes a object store round-trip +
            // 5s of sleep budget.
            if let Some(dead_host) = &self.dead_host {
                let is_dead = dead_host.is_dead(&instance.instance_id).await;
                if is_dead {
                    let now = Instant::now();
                    let first = *first_dead_at.get_or_insert(now);
                    if now.duration_since(first) >= self.dead_host_grace {
                        let summary = self.collect_failure_summary(&ctx).await;
                        bail!(
                            "instance {} (run {}) preempted/dead for >= {}s — \
                             the box died mid-bench and never wrote .OK/.FAIL. {}",
                            instance.instance_id,
                            ctx.run_id,
                            self.dead_host_grace.as_secs(),
                            summary,
                        );
                    }
                    tracing::warn!(
                        "instance {} reported dead; grace window started {:?} ago",
                        instance.instance_id,
                        now.duration_since(first)
                    );
                } else {
                    // Host alive: clear the grace timer in case it
                    // comes back. vast.ai's `cur_state` can flicker
                    // (running → stopping → stopped) during teardown,
                    // so we don't want a stale first_dead_at to
                    // immediately trip the grace check on a normal
                    // success path.
                    if first_dead_at.is_some() {
                        tracing::info!(
                            "instance {} reported alive again; clearing grace timer",
                            instance.instance_id
                        );
                        first_dead_at = None;
                    }
                }
            }
            if !startup_seen {
                match self.storage.head(&started_key).await {
                    Ok(true) => {
                        startup_seen = true;
                        tracing::info!(
                            "orchestrate runner: startup beacon observed at {started_key}"
                        );
                    }
                    Ok(false) => {
                        if self
                            .startup_grace
                            .is_some_and(|grace| started.elapsed() >= grace)
                        {
                            let summary = self.collect_failure_summary(&ctx).await;
                            bail!(
                                "instance {} on provider offer {} (run {}) produced no pre-apt startup beacon within {}s; \
                                 container/onstart did not begin. {}",
                                instance.instance_id,
                                instance.provider_offer_id.as_deref().unwrap_or("unknown"),
                                ctx.run_id,
                                self.startup_grace.expect("checked Some").as_secs(),
                                summary,
                            );
                        }
                    }
                    Err(e) => tracing::warn!(
                        "orchestrate runner: head({started_key}) transient err: {e}. retrying."
                    ),
                }
            }
            match self.storage.head(&ctx.ok_key).await {
                Ok(true) => {
                    tracing::info!("orchestrate runner: OK marker observed at {}", ctx.ok_key);
                    return self.collect_run_output(&ctx).await;
                }
                Ok(false) => {}
                Err(e) => {
                    tracing::warn!(
                        "orchestrate runner: head({}) transient err: {}. retrying.",
                        ctx.ok_key,
                        e
                    );
                }
            }
            match self.storage.head(&ctx.fail_key).await {
                Ok(true) => {
                    let summary = self.collect_failure_summary(&ctx).await;
                    bail!("FAIL marker present for run {}: {}", ctx.run_id, summary);
                }
                Ok(false) => {}
                Err(e) => {
                    tracing::warn!(
                        "orchestrate runner: head({}) transient err: {}. retrying.",
                        ctx.fail_key,
                        e
                    );
                }
            }
            if started.elapsed() > self.max_wait {
                let summary = self.collect_failure_summary(&ctx).await;
                bail!(
                    "OK marker {} did not appear within {}s (partial: {})",
                    ctx.ok_key,
                    self.max_wait.as_secs(),
                    summary,
                );
            }
            tokio::time::sleep(self.poll_interval).await;
        }
    }
}

impl OrchestrateRunner {
    async fn collect_run_output(&self, ctx: &JobContext) -> Result<RunOutput> {
        if ctx.layer != TestLayer::L4 {
            return Ok(success_marker_output());
        }
        let key = format!("runs/{}/benchmark.json", ctx.run_id);
        let bytes = self
            .storage
            .get(&key)
            .await?
            .with_context(|| format!("L4 success marker present but {key} is absent"))?;
        parse_benchmark_output(&bytes)
    }

    /// Try to pull the FailureCapture index and onstart log from object store.
    /// Returns a human-readable summary the orchestrator can include in
    /// `failure_reason`. Best-effort — partial captures are useful too.
    async fn collect_failure_summary(&self, ctx: &JobContext) -> String {
        let capture_key = format!("runs/{}/capture.json", ctx.run_id);
        let log_key = format!("runs/{}/logs/onstart.log", ctx.run_id);
        let capture = match self.storage.get(&capture_key).await {
            Ok(v) => Ok(v),
            Err(e) => Err(format!("{e:#}")),
        };
        let log = match self.storage.get(&log_key).await {
            Ok(v) => Ok(v),
            Err(e) => Err(format!("{e:#}")),
        };
        format_failure_summary(capture, log)
    }
}

fn success_marker_output() -> RunOutput {
    RunOutput {
        throughput_tok_s: 1.0,
        ttft_p50_ms: 0.0,
        mmlu: 0.0,
        mmlu_drop_from_exact: 0.0,
        speedup_vs_baseline: 1.0,
        gpu_util_p50: 0.0,
        gpu_util_p99: 0.0,
        hbm_util_p50: 0.0,
        hbm_util_p99: 0.0,
    }
}

fn parse_benchmark_output(bytes: &[u8]) -> Result<RunOutput> {
    let rows: Vec<smid_bench::Row> =
        serde_json::from_slice(bytes).context("parse L4 benchmark.json")?;
    let smid = rows
        .iter()
        .find(|row| row.stack == "smid")
        .context("benchmark.json has no measured smid row")?;
    let exact_mmlu = rows
        .iter()
        .find(|row| row.stack != "smid")
        .map(|row| row.mmlu_score)
        .unwrap_or(smid.mmlu_score);
    let (gpu_util_p50, gpu_util_p99, hbm_util_p50, hbm_util_p99) =
        if let Some(saturation) = smid.saturation.as_ref() {
            anyhow::ensure!(
                saturation.stack == smid.stack,
                "Smid row contains saturation telemetry for {:?}",
                saturation.stack
            );
            saturation
                .validate(1, 0.0)
                .context("validate Smid saturation telemetry")?;
            (
                saturation.gpu_busy_p50,
                saturation.gpu_busy_p99,
                saturation.memory_controller_active_p50,
                saturation.memory_controller_active_p99,
            )
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };
    Ok(RunOutput {
        throughput_tok_s: smid.throughput_tok_s,
        ttft_p50_ms: smid.ttft_p50_ms,
        mmlu: smid.mmlu_score,
        mmlu_drop_from_exact: (exact_mmlu - smid.mmlu_score).max(0.0),
        speedup_vs_baseline: smid.speedup_vs_baseline,
        gpu_util_p50,
        gpu_util_p99,
        hbm_util_p50,
        hbm_util_p99,
    })
}

/// Pure formatter for the failure summary. Takes the raw byte payloads
/// fetched from object store (or errors), produces the one-line summary that
/// surfaces in `JobReport::failure_reason`. Separated from IO so it
/// can be unit-tested without a real S3 client.
fn format_failure_summary(
    capture: Result<Option<Vec<u8>>, String>,
    log: Result<Option<Vec<u8>>, String>,
) -> String {
    let mut parts: Vec<String> = Vec::new();
    match capture {
        Ok(Some(bytes)) => match serde_json::from_slice::<smid_storage::FailureCapture>(&bytes) {
            Ok(cap) => parts.push(format!("capture: {}", cap.summary)),
            Err(_) => parts.push("capture: present but unparseable".into()),
        },
        Ok(None) => parts.push("capture: absent".into()),
        Err(e) => parts.push(format!("capture: read error: {e}")),
    }
    match log {
        Ok(Some(bytes)) => {
            let tail = tail_bytes_as_string(&bytes, 1024);
            parts.push(format!("onstart.log tail (last 1KB): {tail}"));
        }
        Ok(None) => parts.push("onstart.log: absent".into()),
        Err(e) => parts.push(format!("onstart.log: read error: {e}")),
    }
    parts.join(" | ")
}

fn tail_bytes_as_string(bytes: &[u8], max: usize) -> String {
    let start = bytes.len().saturating_sub(max);
    String::from_utf8_lossy(&bytes[start..])
        .replace(['\n', '\r'], " ")
        .trim()
        .to_string()
}

#[cfg(test)]
mod failure_summary_tests {
    use super::*;
    use chrono::Utc;
    use smid_storage::FailureCapture;

    fn sample_capture() -> FailureCapture {
        FailureCapture {
            run_id: "r-test".into(),
            campaign: "c".into(),
            layer: "L1".into(),
            component_tags: vec!["kernel:matmul".into()],
            summary: "L1 kernels: 1 of 4 cases failed".into(),
            captured_at: Utc::now(),
            log_keys: vec![],
            kernel_diff_key: Some("runs/r-test/kernel-diff.json".into()),
            compile_log_key: None,
            reproducer_key: Some("runs/r-test/reproducer.json".into()),
            reproducer_keys: vec!["runs/r-test/reproducers/000.json".into()],
            cu_source_key: None,
            ptx_key: None,
            smid_git_sha: "abc".into(),
        }
    }

    #[test]
    fn smoke_onstart_uses_presigned_curl_only() {
        let script = super::smoke_onstart_script(
            "https://example.test/put-payload",
            "https://example.test/get-payload",
            "https://example.test/put-ok",
        );
        assert!(
            script.contains("curl -fsS"),
            "expected curl transfers: {script}"
        );
        assert!(
            script.contains("https://example.test/put-payload")
                && script.contains("https://example.test/get-payload")
                && script.contains("https://example.test/put-ok"),
            "presigned URLs must appear verbatim: {script}"
        );
        assert!(
            !script.contains("AWS_ACCESS_KEY_ID")
                && !script.contains("AWS_SECRET_ACCESS_KEY")
                && !script.contains("awscli")
                && !script.contains("aws --endpoint-url"),
            "smoke must not export storage credentials or call awscli: {script}"
        );
    }

    #[test]
    fn structured_l4_result_populates_real_headline_metrics() {
        let json = br#"[
          {
            "stack": "vllm",
            "ttft_p50_ms": 24.56,
            "throughput_tok_s": 117.43,
            "mmlu_score": 100.0,
            "error_budget": 0.0,
            "speedup_vs_baseline": 1.0
          },
          {
            "stack": "smid",
            "ttft_p50_ms": 1397.40,
            "throughput_tok_s": 11.08,
            "mmlu_score": 0.0,
            "error_budget": 0.0,
            "speedup_vs_baseline": 0.09
          }
        ]"#;
        let output = parse_benchmark_output(json).unwrap();
        assert_eq!(output.throughput_tok_s, 11.08);
        assert_eq!(output.ttft_p50_ms, 1397.40);
        assert_eq!(output.mmlu, 0.0);
        assert_eq!(output.mmlu_drop_from_exact, 100.0);
        assert_eq!(output.speedup_vs_baseline, 0.09);
    }

    #[test]
    fn structured_l4_result_populates_measured_window_saturation() {
        let json = br#"[
          {
            "stack": "vllm",
            "ttft_p50_ms": 10.0,
            "throughput_tok_s": 100.0,
            "mmlu_score": 100.0,
            "error_budget": 0.0,
            "speedup_vs_baseline": 1.0
          },
          {
            "stack": "smid",
            "ttft_p50_ms": 20.0,
            "throughput_tok_s": 50.0,
            "mmlu_score": 100.0,
            "error_budget": 0.0,
            "speedup_vs_baseline": 0.5,
            "saturation": {
              "schema": "smid.gpu-saturation.v1",
              "source": "nvidia-smi",
              "stack": "smid",
              "gpu_uuid": "GPU-test",
              "measured_window_ms": 1200.0,
              "sample_interval_ms": 100,
              "sample_count": 12,
              "failed_sample_count": 0,
              "gpu_busy_p50": 0.78,
              "gpu_busy_p99": 0.99,
              "memory_controller_active_p50": 0.44,
              "memory_controller_active_p99": 0.81
            }
          }
        ]"#;
        let output = parse_benchmark_output(json).unwrap();
        assert_eq!(output.gpu_util_p50, 0.78);
        assert_eq!(output.gpu_util_p99, 0.99);
        assert_eq!(output.hbm_util_p50, 0.44);
        assert_eq!(output.hbm_util_p99, 0.81);
    }

    #[test]
    fn structured_l4_result_requires_measured_smid_row() {
        let json = br#"[{
          "stack": "vllm",
          "ttft_p50_ms": 10.0,
          "throughput_tok_s": 100.0,
          "mmlu_score": 75.0,
          "error_budget": 0.0,
          "speedup_vs_baseline": 1.0
        }]"#;
        let error = parse_benchmark_output(json).unwrap_err().to_string();
        assert!(error.contains("no measured smid row"), "{error}");
    }

    #[test]
    fn full_capture_and_log_render_in_summary() {
        let cap_bytes = serde_json::to_vec(&sample_capture()).unwrap();
        let log_bytes =
            b"[ts] smid orchestrate starting on host\n[ts] writing OK marker\n[ts] done\n".to_vec();
        let out = format_failure_summary(Ok(Some(cap_bytes)), Ok(Some(log_bytes)));
        assert!(
            out.contains("capture: L1 kernels: 1 of 4 cases failed"),
            "{out}"
        );
        assert!(out.contains("onstart.log tail"), "{out}");
        // newlines normalised
        assert!(!out.contains('\n'), "summary must be one line: {out}");
    }

    #[test]
    fn missing_artifacts_are_reported_explicitly() {
        let out = format_failure_summary(Ok(None), Ok(None));
        assert!(out.contains("capture: absent"), "{out}");
        assert!(out.contains("onstart.log: absent"), "{out}");
    }

    #[test]
    fn read_errors_surface_without_crashing() {
        let out = format_failure_summary(Err("403".into()), Err("timeout".into()));
        assert!(out.contains("capture: read error: 403"), "{out}");
        assert!(out.contains("onstart.log: read error: timeout"), "{out}");
    }

    #[test]
    fn unparseable_capture_does_not_panic() {
        let out = format_failure_summary(Ok(Some(b"not json".to_vec())), Ok(None));
        assert!(out.contains("capture: present but unparseable"), "{out}");
    }

    #[test]
    fn log_tail_truncates_to_last_1k_bytes() {
        // 2KB of A then "END" at the very end. tail must contain END.
        let mut payload = vec![b'A'; 2048];
        payload.extend_from_slice(b"END");
        let out = format_failure_summary(Ok(None), Ok(Some(payload)));
        assert!(
            out.contains("END"),
            "tail must include the trailing marker: {out}"
        );
        // tail capped at 1024 chars from the right edge.
        let tail_section = out
            .split("onstart.log tail (last 1KB):")
            .nth(1)
            .expect("tail section present");
        assert!(
            tail_section.trim_start().len() <= 1100,
            "tail is too long: {}",
            tail_section.len()
        );
    }

    /// Mock DeadHostChecker that returns a hard-coded answer. Used
    /// to drive the bail-early test without a real vast.ai instance.
    struct ScriptedDeadHost {
        always: bool,
    }
    impl super::DeadHostChecker for ScriptedDeadHost {
        fn is_dead<'a>(
            &'a self,
            _instance_id: &'a str,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = bool> + Send + 'a>> {
            Box::pin(async move { self.always })
        }
    }

    #[tokio::test]
    async fn runner_bails_within_grace_window_when_dead_host_reports_dead() {
        // Regression guard for the failure mode behind L4 runs #16
        // (ccc9dc0e) and #17 (1be54141): the orchestrator polled object store
        // for the full 65-min `max_wait` after the H100 went
        // `exited` mid-bench. With a dead-host checker reporting
        // `true` for the instance, the runner must bail within
        // `dead_host_grace` (500ms here) + a small polling slack,
        // NOT the full `max_wait` (60s here, also short so the
        // test is fast). If the bail-early logic regresses, this
        // test will block for 60s and fail with a timeout instead
        // of completing in <1s.
        use smid_orchestrate::orchestrator::Progress;
        use smid_storage::S3ObjectStore;

        // Construct a real S3ObjectStore. It won't be hit on a
        // healthy test path (the dead_host checker bails before
        // any storage calls go to object store), but the runner still
        // needs the field populated. If env vars are unset, skip
        // rather than fail — the test is about the bail-early
        // logic, not storage plumbing.
        let storage = match S3ObjectStore::from_smid_env().await {
            Ok(s) => s,
            Err(_) => {
                eprintln!(
                    "skipping runner_bails_within_grace_window_when_dead_host_reports_dead: \
                     S3 env vars not set (test environment)"
                );
                return;
            }
        };
        let coordinator = super::RunCoordinator::new();
        coordinator.begin(super::JobContext {
            run_id: "r-bail-test".into(),
            layer: smid_orchestrate::TestLayer::L4,
            workload: "chat-mixed".into(),
            gpu_sku: "h100-sxm-80gb".into(),
            model_id: "Qwen/Qwen2.5-7B-Instruct".into(),
            min_smid_mmlu: None,
            binary_url: String::new(),
            started_put_url: String::new(),
            model_key: String::new(),
            model_url: String::new(),
            runtime_policy_key: String::new(),
            runtime_policy_url: String::new(),
            onstart_log_put_url: String::new(),
            serve_log_put_url: String::new(),
            benchmark_put_url: String::new(),
            ok_put_url: String::new(),
            fail_put_url: String::new(),
            ok_key: "runs/r-bail-test/.OK".into(),
            fail_key: "runs/r-bail-test/.FAIL".into(),
            instance_id: Some(424242),
        });
        struct NoopProgress;
        impl Progress for NoopProgress {
            fn tick(&mut self) {}
        }
        let runner = super::OrchestrateRunner {
            storage,
            coordinator: coordinator.clone(),
            poll_interval: std::time::Duration::from_millis(100),
            // A LONG `max_wait` so the test FAILS if the bail-early
            // logic doesn't trigger — if the runner waited the full
            // `max_wait` instead, this test would block for 60s and
            // fail with a timeout rather than completing in <1s.
            max_wait: std::time::Duration::from_secs(60),
            dead_host: Some(Arc::new(ScriptedDeadHost { always: true })),
            dead_host_grace: std::time::Duration::from_millis(500),
            startup_grace: None,
        };
        let instance = smid_orchestrate::ProvisionedInstance {
            instance_id: "424242".into(),
            provider_offer_id: Some("offer-1".into()),
            dollars_per_hour: 2.0,
            ssh_host: "127.0.0.1".into(),
            ssh_port: 22,
            started_at: chrono::Utc::now(),
            is_spot: false,
            volume_id: None,
        };
        let job = smid_orchestrate::CampaignJob {
            campaign: "c".into(),
            model: "m".into(),
            gpu_sku: "h100-sxm-80gb".into(),
            workload: "chat-mixed".into(),
            layer: smid_orchestrate::TestLayer::L4,
            sample_index: 0,
            tags: vec![],
            acceptance: None,
            max_cost_usd: 5.0,
            max_wall_s: 60,
            idle_timeout_s: 120,
            allow_on_demand: true,
        };
        let started = std::time::Instant::now();
        let result = runner.run(&job, &instance, &mut NoopProgress).await;
        let elapsed = started.elapsed();
        assert!(
            result.is_err(),
            "runner must bail with Err on dead host, got {result:?}"
        );
        let msg = result.unwrap_err().to_string();
        assert!(
            msg.contains("preempted/dead") && msg.contains("424242"),
            "bail message should reference the dead host: {msg}"
        );
        // Must bail well within max_wait (60s); a working bail
        // is 500ms grace + ~100ms poll slack.
        assert!(
            elapsed < std::time::Duration::from_secs(10),
            "bail took too long ({elapsed:?}); bail-early logic broken?"
        );
    }
}
