//! One-shot vast.ai + B2 smoke run driven through the orchestrator.
//!
//! Constructs a `VastAiProvider` (from `crate::vastai_provider`) with an
//! onstart factory that runs a single B2 round-trip, plus an
//! `OrchestrateRunner` that polls the same OK marker. The orchestrator
//! enforces ceilings, heartbeats, telemetry, and never-touches-volume.

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use smid_orchestrate::orchestrator::{
    JobIdentity, JobRunner, Orchestrator, OrchestratorConfig, Progress, RunOutput,
};
use smid_orchestrate::{
    CampaignJob, CostCeilings, ProvisionedInstance, TestLayer,
};
use smid_storage::S3ObjectStore;
use smid_storage::backend::ObjectStore;
use vastai_client::VastAiClient;

use crate::vastai_provider::{JobContext, RunCoordinator, VastAiProvider};

/// Inputs the caller assembles before invoking the smoke.
pub struct SmokeInputs {
    /// vast.ai API key.
    pub vastai_api_key: String,
    /// Backblaze key id (also passed to the container as `AWS_ACCESS_KEY_ID`).
    pub b2_key_id: String,
    /// Backblaze application key (passed as `AWS_SECRET_ACCESS_KEY`).
    pub b2_application_key: String,
    /// S3-compatible endpoint URL for B2 (`https://s3.<region>.backblazeb2.com`).
    pub s3_endpoint: String,
    /// Bucket name (e.g. `smid-test`).
    pub s3_bucket: String,
    /// B2 region (e.g. `us-west-000`).
    pub s3_region: String,
    /// Container image. Must have python + pip; awscli is installed at start.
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
    let coordinator = RunCoordinator::new();

    let factory = {
        let b2_key_id = inputs.b2_key_id.clone();
        let b2_application_key = inputs.b2_application_key.clone();
        let s3_endpoint = inputs.s3_endpoint.clone();
        let s3_bucket = inputs.s3_bucket.clone();
        let s3_region = inputs.s3_region.clone();
        Arc::new(
            move |ctx: &JobContext| -> String {
                smoke_onstart_script(
                    &b2_key_id,
                    &b2_application_key,
                    &s3_endpoint,
                    &s3_bucket,
                    &s3_region,
                    &ctx.ok_key,
                )
            },
        )
    };

    let provider = Arc::new(VastAiProvider::new(
        VastAiClient::new(inputs.vastai_api_key.clone()),
        inputs.max_dollars_per_hour,
        factory,
        coordinator.clone(),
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
        workload: "b2-roundtrip".into(),
        layer: TestLayer::L0,
        tags: vec!["smoke".into()],
        max_cost_usd: inputs.per_job_usd,
        max_wall_s: inputs.max_wait_s + 60,
        idle_timeout_s: 120,
        allow_on_demand: false,
    };

    // Force dedup miss: derive identity hashes from a fresh token.
    let token = uuid::Uuid::new_v4().to_string();
    let identity = JobIdentity {
        smid_binary_hash: blake3::hash(token.as_bytes()),
        workload_hash: blake3::hash(b"b2-roundtrip-smoke"),
        smid_git_sha: token.clone(),
    };

    let runner = OrchestrateRunner {
        storage,
        coordinator: coordinator.clone(),
        poll_interval: Duration::from_secs(5),
        max_wait: Duration::from_secs(inputs.max_wait_s),
    };

    // Populate JobContext for this job. Smoke has no smid binary;
    // binary_url is empty and the factory ignores it.
    coordinator.begin(JobContext {
        run_id: token.clone(),
        layer: TestLayer::L0,
        workload: "b2-roundtrip".into(),
        gpu_sku: "smoke".into(),
        model_id: "smoke/model".into(),
        binary_url: String::new(),
        started_put_url: String::new(),
        model_key: String::new(),
        ok_key: format!("_smoke/orch-{token}.OK"),
        fail_key: format!("_smoke/orch-{token}.FAIL"),
        instance_id: None,
    });

    orchestrator.run_job(token.clone(), &job, &identity, &runner).await
}

fn smoke_onstart_script(
    b2_key_id: &str,
    b2_application_key: &str,
    s3_endpoint: &str,
    s3_bucket: &str,
    s3_region: &str,
    ok_key: &str,
) -> String {
    format!(
        r#"#!/bin/bash
exec > >(tee -a /var/log/smid-smoke.log) 2>&1
set -euo pipefail
echo "[$(date -u +%FT%TZ)] smid orchestrate-smoke starting on $(hostname)"
export AWS_ACCESS_KEY_ID="{b2_key_id}"
export AWS_SECRET_ACCESS_KEY="{b2_application_key}"
export AWS_DEFAULT_REGION="{s3_region}"
pip install --quiet --no-cache-dir awscli
PAYLOAD=/tmp/smoke-payload.txt
echo "smid-orch-smoke $(date -u +%FT%TZ) $(hostname)" > "$PAYLOAD"
aws --endpoint-url "{s3_endpoint}" s3 cp "$PAYLOAD" "s3://{s3_bucket}/_smoke/payload-$$"
aws --endpoint-url "{s3_endpoint}" s3 cp "s3://{s3_bucket}/_smoke/payload-$$" /tmp/got.txt
cmp -s "$PAYLOAD" /tmp/got.txt
aws --endpoint-url "{s3_endpoint}" s3 rm "s3://{s3_bucket}/_smoke/payload-$$"
echo "[$(date -u +%FT%TZ)] writing OK marker"
echo "smoke-ok $(date -u +%FT%TZ)" | aws --endpoint-url "{s3_endpoint}" s3 cp - "s3://{s3_bucket}/{ok_key}"
echo "[$(date -u +%FT%TZ)] done"
"#,
    )
}

/// JobRunner that reads the OK key from the `RunCoordinator` (which the
/// provider populated during `provision`) and polls B2 for it.
/// `progress.tick()` runs every iteration so the orchestrator keeps the
/// heartbeat fresh and the idle watchdog satisfied.
pub struct OrchestrateRunner {
    pub storage: S3ObjectStore,
    pub coordinator: Arc<RunCoordinator>,
    pub poll_interval: Duration,
    pub max_wait: Duration,
}

impl JobRunner for OrchestrateRunner {
    async fn run(
        &self,
        _job: &CampaignJob,
        _instance: &ProvisionedInstance,
        progress: &mut dyn Progress,
    ) -> Result<RunOutput> {
        let ctx = self
            .coordinator
            .current()
            .ok_or_else(|| anyhow::anyhow!("runner: coordinator slot empty (caller must begin())"))?;
        let started = Instant::now();
        // Treat transient `head` errors as "marker not present yet". A
        // B2-side `dispatch failure` (TLS handshake, DNS hiccup, server
        // 5xx) killed two paid runs that the box itself would have
        // finished — the box was destroyed on the host's network noise.
        // Real "broken" states surface through either the FAIL marker
        // or the wall-clock timeout, so we don't lose error visibility.
        loop {
            progress.tick();
            match self.storage.head(&ctx.ok_key).await {
                Ok(true) => {
                    tracing::info!("orchestrate runner: OK marker observed at {}", ctx.ok_key);
                    return Ok(RunOutput {
                        throughput_tok_s: 1.0,
                        ttft_p50_ms: 0.0,
                        mmlu: 0.0,
                        mmlu_drop_from_exact: 0.0,
                        speedup_vs_baseline: 1.0,
                        gpu_util_p50: 0.0,
                        gpu_util_p99: 0.0,
                        hbm_util_p50: 0.0,
                        hbm_util_p99: 0.0,
                    });
                }
                Ok(false) => {}
                Err(e) => {
                    tracing::warn!(
                        "orchestrate runner: head({}) transient err: {}. retrying.",
                        ctx.ok_key, e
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
                        ctx.fail_key, e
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
    /// Try to pull the FailureCapture index and onstart log from B2.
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

/// Pure formatter for the failure summary. Takes the raw byte payloads
/// fetched from B2 (or errors), produces the one-line summary that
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
            cu_source_key: None,
            ptx_key: None,
            smid_git_sha: "abc".into(),
        }
    }

    #[test]
    fn full_capture_and_log_render_in_summary() {
        let cap_bytes = serde_json::to_vec(&sample_capture()).unwrap();
        let log_bytes =
            b"[ts] smid orchestrate starting on host\n[ts] writing OK marker\n[ts] done\n".to_vec();
        let out = format_failure_summary(Ok(Some(cap_bytes)), Ok(Some(log_bytes)));
        assert!(out.contains("capture: L1 kernels: 1 of 4 cases failed"), "{out}");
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
        assert!(out.contains("END"), "tail must include the trailing marker: {out}");
        // tail capped at 1024 chars from the right edge.
        let tail_section = out
            .split("onstart.log tail (last 1KB):")
            .nth(1)
            .expect("tail section present");
        assert!(tail_section.trim_start().len() <= 1100, "tail is too long: {}", tail_section.len());
    }
}
