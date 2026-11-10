//! The orchestrator state machine.
//!
//! Owns dedup-lookup, provisioning, heartbeat-refresh, ceiling checks,
//! and clean teardown. Bench execution itself is delegated through the
//! `JobRunner` trait so this crate doesn't pull in the runtime/bench
//! crates (and so tests can plug in a fake runner).

use anyhow::Result;
use chrono::Utc;
use std::sync::Arc;

use smid_storage::backend::ObjectStore;
use smid_storage::dedup::{DedupEntry, DedupIndex};
use smid_storage::heartbeat::{HeartbeatStore, InstanceHeartbeat};
use smid_storage::telemetry::{RunOutcome, TelemetryRecord, TelemetryStore};

use crate::campaign::{BenchmarkAcceptance, CampaignJob};
use crate::ceiling::{CeilingDecision, CostCeilings, SpendTracker};
use crate::job::{JobOutcome, JobReport};
use crate::provider::{Provider, ProvisionRequest, ProvisionedInstance};

/// Inputs required to dedup a job: identity hashes for binary, workload,
/// plus the smid git sha. The orchestrator combines these via
/// `smid_storage::dedup::job_hash` and looks up the result.
#[derive(Debug, Clone)]
pub struct JobIdentity {
    /// blake3 of the compiled `.smid` binary.
    pub smid_binary_hash: blake3::Hash,
    /// blake3 of the stable execution spec: model artifact, workload, layer,
    /// container image, and runtime environment.
    pub execution_spec_hash: blake3::Hash,
    /// Current smid commit sha.
    pub smid_git_sha: String,
}

impl JobIdentity {
    /// Compute the canonical dedup hash for `(job, identity)`.
    pub fn job_hash(&self, job: &CampaignJob) -> blake3::Hash {
        smid_storage::dedup::job_hash(
            &self.smid_binary_hash,
            &job.gpu_sku,
            &self.execution_spec_hash,
            &self.smid_git_sha,
        )
    }
}

/// Bench-execution abstraction.
///
/// Implementations live in `smid-cli` / `smid-bench` and call the real
/// benchmark harness; the orchestrator stays free of those deps.
pub trait JobRunner: Send + Sync {
    /// Run the job on the provisioned instance. Should call
    /// `progress.tick()` periodically so the watchdog stays happy.
    fn run(
        &self,
        job: &CampaignJob,
        instance: &ProvisionedInstance,
        progress: &mut dyn Progress,
    ) -> impl std::future::Future<Output = Result<RunOutput>> + Send;
}

/// Progress reporter handed to the runner.
pub trait Progress: Send {
    /// Reset the idle watchdog and refresh the heartbeat in object storage.
    fn tick(&mut self);
}

/// Headline numbers returned by a bench run.
#[derive(Debug, Clone)]
pub struct RunOutput {
    /// Throughput in tokens/sec.
    pub throughput_tok_s: f64,
    /// p50 TTFT, milliseconds.
    pub ttft_p50_ms: f64,
    /// MMLU accuracy (0–100).
    pub mmlu: f64,
    /// MMLU drop versus exact-fp16 reference.
    pub mmlu_drop_from_exact: f64,
    /// Speedup versus the primary baseline.
    pub speedup_vs_baseline: f64,
    /// p50 GPU-busy fraction observed during measurement.
    pub gpu_util_p50: f32,
    /// p99 GPU-busy fraction.
    pub gpu_util_p99: f32,
    /// p50 memory-controller active fraction (legacy field name downstream).
    pub hbm_util_p50: f32,
    /// p99 memory-controller active fraction.
    pub hbm_util_p99: f32,
}

#[derive(Debug, Clone, Copy)]
struct BenchmarkMetrics {
    throughput_tok_s: f64,
    ttft_p50_ms: f64,
    mmlu: f64,
    mmlu_drop_from_exact: f64,
    speedup_vs_baseline: f64,
}

impl From<&RunOutput> for BenchmarkMetrics {
    fn from(output: &RunOutput) -> Self {
        Self {
            throughput_tok_s: output.throughput_tok_s,
            ttft_p50_ms: output.ttft_p50_ms,
            mmlu: output.mmlu,
            mmlu_drop_from_exact: output.mmlu_drop_from_exact,
            speedup_vs_baseline: output.speedup_vs_baseline,
        }
    }
}

impl From<&TelemetryRecord> for BenchmarkMetrics {
    fn from(record: &TelemetryRecord) -> Self {
        Self {
            throughput_tok_s: record.throughput_tok_s,
            ttft_p50_ms: record.ttft_p50_ms,
            mmlu: record.mmlu,
            mmlu_drop_from_exact: record.mmlu_drop_from_exact,
            speedup_vs_baseline: record.speedup_vs_baseline,
        }
    }
}

fn validate_acceptance(
    workload: &str,
    acceptance: Option<&BenchmarkAcceptance>,
    metrics: BenchmarkMetrics,
) -> Result<()> {
    let Some(acceptance) = acceptance else {
        return Ok(());
    };
    let mut failures = Vec::new();

    check_minimum(
        &mut failures,
        "throughput_tok_s",
        metrics.throughput_tok_s,
        acceptance.min_throughput_tok_s,
    );
    check_maximum(
        &mut failures,
        "ttft_p50_ms",
        metrics.ttft_p50_ms,
        acceptance.max_ttft_p50_ms,
    );
    check_minimum(&mut failures, "mmlu", metrics.mmlu, acceptance.min_mmlu);
    check_maximum(
        &mut failures,
        "mmlu_drop_from_exact",
        metrics.mmlu_drop_from_exact,
        acceptance.max_mmlu_drop_from_exact,
    );
    check_minimum(
        &mut failures,
        "speedup_vs_baseline",
        metrics.speedup_vs_baseline,
        acceptance.min_speedup_vs_baseline,
    );

    anyhow::ensure!(
        failures.is_empty(),
        "benchmark acceptance failed for workload '{workload}': {}",
        failures.join("; ")
    );
    Ok(())
}

fn check_minimum(failures: &mut Vec<String>, name: &str, actual: f64, required: Option<f64>) {
    if let Some(required) = required {
        if !actual.is_finite() {
            failures.push(format!("{name} is non-finite"));
        } else if actual < required {
            failures.push(format!("{name} {actual:.6} < required {required:.6}"));
        }
    }
}

fn check_maximum(failures: &mut Vec<String>, name: &str, actual: f64, allowed: Option<f64>) {
    if let Some(allowed) = allowed {
        if !actual.is_finite() {
            failures.push(format!("{name} is non-finite"));
        } else if actual > allowed {
            failures.push(format!("{name} {actual:.6} > allowed {allowed:.6}"));
        }
    }
}

/// Configuration for one orchestrator invocation.
#[derive(Debug, Clone)]
pub struct OrchestratorConfig {
    /// Ceilings applied across this session.
    pub ceilings: CostCeilings,
    /// Container image used by the provider.
    pub container_image: String,
    /// Maximum bid for spot offers, USD/hour. Per-job spend ceiling still applies.
    pub max_dollars_per_hour: f64,
    /// vast.ai volume id to attach (the user's paid persistent storage).
    pub volume_id: Option<String>,
}

/// The orchestrator. Construct one per session.
pub struct Orchestrator<S, P>
where
    S: ObjectStore + Clone,
    P: Provider,
{
    storage: S,
    provider: Arc<P>,
    config: OrchestratorConfig,
    tracker: SpendTracker,
    host: String,
}

impl<S, P> Orchestrator<S, P>
where
    S: ObjectStore + Clone + 'static,
    P: Provider + 'static,
{
    /// Build an orchestrator from its dependencies.
    pub fn new(storage: S, provider: Arc<P>, config: OrchestratorConfig) -> Self {
        Self {
            tracker: SpendTracker::new(config.ceilings),
            storage,
            provider,
            config,
            host: hostname(),
        }
    }

    /// Borrow the spend tracker (mostly for tests).
    pub fn tracker(&self) -> &SpendTracker {
        &self.tracker
    }

    /// Run one job to completion.
    ///
    /// Order of operations is critical for cost-safety:
    /// 1. **Dedup lookup** — if a matching result already exists,
    ///    return a `DedupHit` immediately with no instance provisioned.
    /// 2. **Session-ceiling check** — abort the whole session early.
    /// 3. **Provision** — request an instance from the provider.
    /// 4. **Heartbeat** — write our first heartbeat; subsequent ticks
    ///    are driven through the `Progress` handle.
    /// 5. **Run** the benchmark via the supplied `JobRunner`.
    /// 6. **Terminate** the instance (always, even on failure). Volume
    ///    is preserved — we only call `terminate_instance`.
    /// 7. **Clear** the heartbeat and record telemetry + dedup marker.
    pub async fn run_job<R: JobRunner>(
        &mut self,
        run_id: String,
        job: &CampaignJob,
        identity: &JobIdentity,
        runner: &R,
    ) -> Result<JobReport> {
        // `run_id` is supplied by the caller (cmd_orchestrate) so that the
        // single id used for `$SMID_RUN_ID` / `.OK` / `.FAIL` / `logs/` on
        // the box is the SAME id used here for telemetry / report /
        // onstort-fetch / dedup. A previous version minted a second uuid
        // here, which split the run's artifacts across two ids and made
        // the onstart.log success-path fetch 404 ("not captured") and the
        // telemetry `git_sha` a meaningless uuid.
        let started = Utc::now();
        let dedup = DedupIndex::new(self.storage.clone());
        let job_hash = identity.job_hash(job);

        // 1. dedup
        if let Some(cached) = dedup.lookup(&job_hash).await? {
            if job.acceptance.is_some() {
                let telemetry = TelemetryStore::new(self.storage.clone())
                    .get(&cached.run_id)
                    .await?;
                let Some(telemetry) = telemetry else {
                    return Ok(self.cached_acceptance_failure_report(
                        &run_id,
                        job,
                        started,
                        format!(
                            "cached run {} has no telemetry; refusing to accept or rerun it",
                            cached.run_id
                        ),
                    ));
                };
                if !matches!(telemetry.outcome, RunOutcome::Success) {
                    return Ok(self.cached_acceptance_failure_report(
                        &run_id,
                        job,
                        started,
                        format!(
                            "cached run {} has non-success telemetry outcome {:?}; refusing to accept or rerun it",
                            cached.run_id, telemetry.outcome
                        ),
                    ));
                }
                if let Err(error) = validate_acceptance(
                    &job.workload,
                    job.acceptance.as_ref(),
                    BenchmarkMetrics::from(&telemetry),
                ) {
                    return Ok(self.cached_acceptance_failure_report(
                        &run_id,
                        job,
                        started,
                        format!("cached run {}: {error}", cached.run_id),
                    ));
                }
            }
            tracing::info!(
                "dedup hit for job: cached run {} (smid_git_sha={})",
                cached.run_id,
                cached.smid_git_sha
            );
            return Ok(JobReport {
                run_id,
                campaign: job.campaign.clone(),
                gpu_sku: job.gpu_sku.clone(),
                model: job.model.clone(),
                workload: job.workload.clone(),
                layer: job.layer,
                tags: job.tags.clone(),
                outcome: JobOutcome::DedupHit,
                spend_usd: 0.0,
                started_at: started,
                finished_at: Utc::now(),
                instance_id: None,
                provider_offer_id: None,
                failure_reason: None,
            });
        }

        // 2. session ceiling
        if matches!(
            self.tracker.check(Utc::now()),
            CeilingDecision::AbortSession
        ) {
            return Ok(self.aborted_report(&run_id, job, started, JobOutcome::CostCeilingTripped));
        }

        // 3. provision
        let req = ProvisionRequest {
            gpu_sku: job.gpu_sku.clone(),
            image: self.config.container_image.clone(),
            max_dollars_per_hour: self.config.max_dollars_per_hour,
            allow_on_demand: job.allow_on_demand,
            volume_id: self.config.volume_id.clone(),
        };
        let instance = self.provider.provision(req).await?;
        self.tracker
            .start_job(instance.dollars_per_hour, instance.started_at);

        // 4. heartbeat — refreshed every 30 s by a background task while
        // the runner executes. The runner only resets the idle watchdog
        // via `Progress::tick`; storage I/O is decoupled.
        let hb_store = HeartbeatStore::new(self.storage.clone());
        let heartbeat = InstanceHeartbeat {
            instance_id: instance.instance_id.clone(),
            run_id: run_id.clone(),
            campaign: job.campaign.clone(),
            gpu_sku: job.gpu_sku.clone(),
            dollars_per_hour: instance.dollars_per_hour,
            started_at: instance.started_at,
            last_seen: Utc::now(),
            orchestrator_host: self.host.clone(),
        };
        hb_store.refresh(heartbeat.clone()).await?;

        let refresh_storage = self.storage.clone();
        let refresh_heartbeat = heartbeat.clone();
        let refresh_handle = tokio::spawn(async move {
            let store = HeartbeatStore::new(refresh_storage);
            let mut tick = tokio::time::interval(std::time::Duration::from_secs(30));
            tick.tick().await; // immediate first tick
            loop {
                tick.tick().await;
                if store.refresh(refresh_heartbeat.clone()).await.is_err() {
                    break;
                }
            }
        });

        // 5. run
        let mut progress = TickProgress::default();
        let outcome_for_telemetry: RunOutcome;
        enum ExecutionResult {
            Finished(Result<RunOutput>),
            CostCeiling,
        }
        let cost_deadline = self
            .tracker
            .remaining_budget_duration(Utc::now(), job.max_cost_usd);
        let execution = {
            let run_future = runner.run(job, &instance, &mut progress);
            tokio::pin!(run_future);
            if let Some(remaining) = cost_deadline {
                tokio::select! {
                    biased;
                    result = &mut run_future => ExecutionResult::Finished(result),
                    _ = tokio::time::sleep(remaining) => ExecutionResult::CostCeiling,
                }
            } else {
                ExecutionResult::Finished(run_future.await)
            }
        };
        refresh_handle.abort();

        // On Success, fetch the onstart log IMMEDIATELY — before
        // `terminate_instance` below — while it's still in object store. object store-side
        // lifecycle removes the marker/log keys (`runs/{id}/.OK`,
        // `logs/onstart.log`) within ~minutes of upload, so fetching at
        // mirror time (post-terminate) would find it absent (confirmed
        // across runs). The runner just saw `.OK` (seconds old at most),
        // so `onstart.log` (uploaded just before `.OK`) is still fresh
        // here. This is the durable channel for the per-case
        // `engine target=Cuda kernels_loaded=1` dispatch evidence: it
        // gets embedded into the host-uploaded `report.md`, which
        // persists. Best-effort — a miss appends a note, not a failure.
        let mut onstart_log: Option<Vec<u8>> = None;
        let (job_outcome, failure_reason, headline) = match execution {
            ExecutionResult::Finished(Ok(out)) => {
                let log_key = smid_storage::paths::onstart_log_key(&run_id);
                match self.storage.get(&log_key).await {
                    Ok(b) => onstart_log = b,
                    Err(e) => tracing::warn!("orchestrate: onstart.log fetch on success: {e:#}"),
                }
                match validate_acceptance(
                    &job.workload,
                    job.acceptance.as_ref(),
                    BenchmarkMetrics::from(&out),
                ) {
                    Ok(()) => {
                        outcome_for_telemetry = RunOutcome::Success;
                        (JobOutcome::Success, None, Some(out))
                    }
                    Err(error) => {
                        outcome_for_telemetry = RunOutcome::Failed;
                        (JobOutcome::Failed, Some(error.to_string()), Some(out))
                    }
                }
            }
            ExecutionResult::Finished(Err(e)) => {
                let preempted = self
                    .provider
                    .check_preempted(&instance.instance_id)
                    .await
                    .unwrap_or(false);
                if preempted {
                    outcome_for_telemetry = RunOutcome::Preempted;
                    (JobOutcome::Preempted, Some(format!("{e}")), None)
                } else {
                    outcome_for_telemetry = RunOutcome::Failed;
                    (JobOutcome::Failed, Some(format!("{e}")), None)
                }
            }
            ExecutionResult::CostCeiling => {
                outcome_for_telemetry = RunOutcome::CostCeilingTripped;
                (
                    JobOutcome::CostCeilingTripped,
                    Some(format!(
                        "active spend guard reached a job/session ceiling (job=${:.4}, session=${:.4}); terminating instance {}",
                        job.max_cost_usd,
                        self.config.ceilings.per_session_usd,
                        instance.instance_id
                    )),
                    None,
                )
            }
        };

        // 6. terminate + 7. clear heartbeat
        let _ = self
            .provider
            .terminate_instance(&instance.instance_id)
            .await;
        let _ = hb_store.clear(&instance.instance_id).await;
        let now = Utc::now();
        let spent = self.tracker.complete_job(None, now);

        // 7b. persist telemetry & dedup
        let throughput = headline.as_ref().map(|h| h.throughput_tok_s).unwrap_or(0.0);
        let record = build_record(RecordContext {
            run_id: &run_id,
            job,
            instance: &instance,
            identity,
            job_hash: &job_hash,
            started,
            finished: now,
            spent,
            outcome: outcome_for_telemetry,
            failure_reason: failure_reason.clone(),
            headline: headline.as_ref(),
        });
        let _ = TelemetryStore::new(self.storage.clone()).put(&record).await;
        // Mirror the full per-run report to `runs/{run_id}/report.md` —
        // the documented per-run report slot. Best-effort: a failed
        // mirror must not abort run completion (the telemetry record is
        // already durably written above).
        if let Err(e) =
            crate::progress::mirror_report(&self.storage, &record, onstart_log.as_deref()).await
        {
            tracing::warn!("progress: mirror_report failed: {e:#}");
        }

        if matches!(job_outcome, JobOutcome::Success) {
            let _ = dedup
                .record(
                    &job_hash,
                    &DedupEntry {
                        run_id: run_id.clone(),
                        completed_at: now,
                        smid_git_sha: identity.smid_git_sha.clone(),
                        throughput_tok_s: throughput,
                    },
                )
                .await;
        }

        Ok(JobReport {
            run_id,
            campaign: job.campaign.clone(),
            gpu_sku: job.gpu_sku.clone(),
            model: job.model.clone(),
            workload: job.workload.clone(),
            layer: job.layer,
            tags: job.tags.clone(),
            outcome: job_outcome,
            spend_usd: spent,
            started_at: started,
            finished_at: now,
            instance_id: Some(instance.instance_id),
            provider_offer_id: instance.provider_offer_id,
            failure_reason,
        })
    }

    fn aborted_report(
        &self,
        run_id: &str,
        job: &CampaignJob,
        started: chrono::DateTime<Utc>,
        outcome: JobOutcome,
    ) -> JobReport {
        JobReport {
            run_id: run_id.to_string(),
            campaign: job.campaign.clone(),
            gpu_sku: job.gpu_sku.clone(),
            model: job.model.clone(),
            workload: job.workload.clone(),
            layer: job.layer,
            tags: job.tags.clone(),
            outcome,
            spend_usd: 0.0,
            started_at: started,
            finished_at: Utc::now(),
            instance_id: None,
            provider_offer_id: None,
            failure_reason: Some(format!("orchestrator aborted at {outcome:?}")),
        }
    }

    fn cached_acceptance_failure_report(
        &self,
        run_id: &str,
        job: &CampaignJob,
        started: chrono::DateTime<Utc>,
        failure_reason: String,
    ) -> JobReport {
        JobReport {
            run_id: run_id.to_string(),
            campaign: job.campaign.clone(),
            gpu_sku: job.gpu_sku.clone(),
            model: job.model.clone(),
            workload: job.workload.clone(),
            layer: job.layer,
            tags: job.tags.clone(),
            outcome: JobOutcome::Failed,
            spend_usd: 0.0,
            started_at: started,
            finished_at: Utc::now(),
            instance_id: None,
            provider_offer_id: None,
            failure_reason: Some(failure_reason),
        }
    }
}

struct RecordContext<'a> {
    run_id: &'a str,
    job: &'a CampaignJob,
    instance: &'a ProvisionedInstance,
    identity: &'a JobIdentity,
    job_hash: &'a blake3::Hash,
    started: chrono::DateTime<Utc>,
    finished: chrono::DateTime<Utc>,
    spent: f64,
    outcome: RunOutcome,
    failure_reason: Option<String>,
    headline: Option<&'a RunOutput>,
}

fn build_record(context: RecordContext<'_>) -> TelemetryRecord {
    let RecordContext {
        run_id,
        job,
        instance,
        identity,
        job_hash,
        started,
        finished,
        spent,
        outcome,
        failure_reason,
        headline,
    } = context;
    let alive_s = (finished - started).num_milliseconds() as f64 / 1000.0;
    TelemetryRecord {
        run_id: run_id.to_string(),
        campaign: job.campaign.clone(),
        instance_id: instance.instance_id.clone(),
        provider_offer_id: instance.provider_offer_id.clone(),
        gpu_sku: job.gpu_sku.clone(),
        model: job.model.clone(),
        workload: job.workload.clone(),
        layer: serde_json::to_string(&job.layer)
            .map(|s| s.trim_matches('"').to_string())
            .unwrap_or_else(|_| "L4".into()),
        tags: job.tags.clone(),
        job_hash: job_hash.to_hex().to_string(),
        smid_git_sha: identity.smid_git_sha.clone(),
        started_at: started,
        finished_at: Some(finished),
        provision_wait_s: 0.0,
        image_pull_s: 0.0,
        hf_download_s: 0.0,
        compile_s: 0.0,
        warmup_s: 0.0,
        bench_s: alive_s,
        idle_s: 0.0,
        gpu_util_p50: headline.map(|h| h.gpu_util_p50).unwrap_or(0.0),
        gpu_util_p99: headline.map(|h| h.gpu_util_p99).unwrap_or(0.0),
        hbm_util_p50: headline.map(|h| h.hbm_util_p50).unwrap_or(0.0),
        hbm_util_p99: headline.map(|h| h.hbm_util_p99).unwrap_or(0.0),
        throughput_tok_s: headline.map(|h| h.throughput_tok_s).unwrap_or(0.0),
        ttft_p50_ms: headline.map(|h| h.ttft_p50_ms).unwrap_or(0.0),
        mmlu: headline.map(|h| h.mmlu).unwrap_or(0.0),
        mmlu_drop_from_exact: headline.map(|h| h.mmlu_drop_from_exact).unwrap_or(0.0),
        speedup_vs_baseline: headline.map(|h| h.speedup_vs_baseline).unwrap_or(0.0),
        total_cost_usd: spent,
        cost_per_successful_test_usd: if matches!(outcome, RunOutcome::Success) {
            spent
        } else {
            0.0
        },
        preempted: matches!(outcome, RunOutcome::Preempted),
        outcome,
        acceptance_evaluated: job.acceptance.is_some(),
        failure_reason,
    }
}

/// In-memory `Progress` impl: just counts ticks and tracks last-tick instant
/// for the idle watchdog. Heartbeat I/O is owned by a background task in
/// `Orchestrator::run_job`, not this struct.
#[derive(Debug, Default)]
struct TickProgress {
    last_tick: Option<std::time::Instant>,
    count: usize,
}

impl Progress for TickProgress {
    fn tick(&mut self) {
        self.last_tick = Some(std::time::Instant::now());
        self.count += 1;
    }
}

fn hostname() -> String {
    std::env::var("HOSTNAME").unwrap_or_else(|_| "orchestrator".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::stub::StubProvider;
    use smid_storage::backend::InMemoryObjectStore;

    #[derive(Default)]
    struct OkRunner {
        ticks: std::sync::atomic::AtomicUsize,
    }

    impl JobRunner for OkRunner {
        async fn run(
            &self,
            _job: &CampaignJob,
            _instance: &ProvisionedInstance,
            progress: &mut dyn Progress,
        ) -> Result<RunOutput> {
            progress.tick();
            self.ticks.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(RunOutput {
                throughput_tok_s: 1000.0,
                ttft_p50_ms: 20.0,
                mmlu: 68.0,
                mmlu_drop_from_exact: 0.05,
                speedup_vs_baseline: 1.7,
                gpu_util_p50: 0.6,
                gpu_util_p99: 0.9,
                hbm_util_p50: 0.7,
                hbm_util_p99: 0.95,
            })
        }
    }

    struct FailingRunner;
    impl JobRunner for FailingRunner {
        async fn run(
            &self,
            _job: &CampaignJob,
            _instance: &ProvisionedInstance,
            _progress: &mut dyn Progress,
        ) -> Result<RunOutput> {
            anyhow::bail!("smid binary crashed");
        }
    }

    struct SleepingRunner;
    impl JobRunner for SleepingRunner {
        async fn run(
            &self,
            _job: &CampaignJob,
            _instance: &ProvisionedInstance,
            _progress: &mut dyn Progress,
        ) -> Result<RunOutput> {
            tokio::time::sleep(std::time::Duration::from_secs(10)).await;
            anyhow::bail!("sleeping runner should have been cancelled by spend guard")
        }
    }

    fn sample_job() -> CampaignJob {
        CampaignJob {
            campaign: "test".into(),
            model: "llama-3.1-8b".into(),
            gpu_sku: "h100-sxm-80gb".into(),
            workload: "chat-mixed".into(),
            layer: crate::TestLayer::L1,
            sample_index: 0,
            tags: vec!["bench:harness".into()],
            acceptance: None,
            max_cost_usd: 1.0,
            max_wall_s: 600,
            idle_timeout_s: 60,
            allow_on_demand: false,
        }
    }

    fn sample_identity() -> JobIdentity {
        JobIdentity {
            smid_binary_hash: blake3::hash(b"bin"),
            execution_spec_hash: blake3::hash(b"chat-mixed-v1"),
            smid_git_sha: "deadbeef".into(),
        }
    }

    fn sample_config() -> OrchestratorConfig {
        OrchestratorConfig {
            ceilings: CostCeilings::default(),
            container_image: "smid:test".into(),
            max_dollars_per_hour: 3.0,
            volume_id: Some("vol-1".into()),
        }
    }

    #[tokio::test]
    async fn happy_path_succeeds_and_writes_telemetry() {
        let storage = InMemoryObjectStore::new();
        let provider = Arc::new(StubProvider::new());
        let mut orch = Orchestrator::new(storage.clone(), provider.clone(), sample_config());

        let report = orch
            .run_job(
                "test-run-1".to_string(),
                &sample_job(),
                &sample_identity(),
                &OkRunner::default(),
            )
            .await
            .unwrap();
        assert_eq!(report.outcome, JobOutcome::Success);
        assert!(report.instance_id.is_some());

        // telemetry & dedup persisted
        let tel = TelemetryStore::new(storage.clone());
        let stored = tel.get(&report.run_id).await.unwrap().unwrap();
        assert_eq!(stored.outcome, RunOutcome::Success);
        // The record's run_id and git_sha come from distinct sources:
        // run_id from the caller, git_sha from the identity. A previous
        // version minted a second uuid inside run_job and put the run_id
        // in the git_sha field — this locks both against that regression.
        assert_eq!(stored.run_id, "test-run-1");
        assert_eq!(stored.smid_git_sha, "deadbeef");

        let dedup = DedupIndex::new(storage.clone());
        let job_hash = sample_identity().job_hash(&sample_job());
        let entry = dedup.lookup(&job_hash).await.unwrap().unwrap();
        assert_eq!(entry.run_id, report.run_id);

        // instance was terminated
        assert!(!provider.terminated().is_empty());
        // heartbeat cleared
        let hb = HeartbeatStore::new(storage);
        assert!(hb.list().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn missed_acceptance_gate_fails_but_preserves_measured_metrics() {
        let storage = InMemoryObjectStore::new();
        let provider = Arc::new(StubProvider::new());
        let mut orch = Orchestrator::new(storage.clone(), provider.clone(), sample_config());
        let mut job = sample_job();
        job.acceptance = Some(crate::BenchmarkAcceptance {
            min_speedup_vs_baseline: Some(2.0),
            max_mmlu_drop_from_exact: Some(0.1),
            ..Default::default()
        });

        let report = orch
            .run_job(
                "test-gate-fail".to_string(),
                &job,
                &sample_identity(),
                &OkRunner::default(),
            )
            .await
            .unwrap();

        assert_eq!(report.outcome, JobOutcome::Failed);
        let reason = report.failure_reason.unwrap();
        assert!(reason.contains("speedup_vs_baseline 1.700000 < required 2.000000"));
        let stored = TelemetryStore::new(storage.clone())
            .get("test-gate-fail")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(stored.outcome, RunOutcome::Failed);
        assert!(stored.acceptance_evaluated);
        assert_eq!(stored.speedup_vs_baseline, 1.7);
        assert_eq!(stored.mmlu, 68.0);
        assert!(DedupIndex::new(storage)
            .lookup(&sample_identity().job_hash(&job))
            .await
            .unwrap()
            .is_none());
        assert_eq!(provider.terminated().len(), 1);
    }

    #[tokio::test]
    async fn passing_acceptance_gate_is_successful_and_deduplicated() {
        let storage = InMemoryObjectStore::new();
        let provider = Arc::new(StubProvider::new());
        let mut orch = Orchestrator::new(storage.clone(), provider, sample_config());
        let mut job = sample_job();
        job.acceptance = Some(crate::BenchmarkAcceptance {
            min_throughput_tok_s: Some(1000.0),
            max_ttft_p50_ms: Some(20.0),
            min_mmlu: Some(68.0),
            max_mmlu_drop_from_exact: Some(0.05),
            min_speedup_vs_baseline: Some(1.7),
        });

        let report = orch
            .run_job(
                "test-gate-pass".to_string(),
                &job,
                &sample_identity(),
                &OkRunner::default(),
            )
            .await
            .unwrap();

        assert_eq!(report.outcome, JobOutcome::Success);
        let stored = TelemetryStore::new(storage.clone())
            .get("test-gate-pass")
            .await
            .unwrap()
            .unwrap();
        assert!(stored.acceptance_evaluated);
        assert!(DedupIndex::new(storage)
            .lookup(&sample_identity().job_hash(&job))
            .await
            .unwrap()
            .is_some());
    }

    #[tokio::test]
    async fn dedup_hit_skips_provision() {
        let storage = InMemoryObjectStore::new();
        let dedup = DedupIndex::new(storage.clone());
        let identity = sample_identity();
        let job = sample_job();
        dedup
            .record(
                &identity.job_hash(&job),
                &DedupEntry {
                    run_id: "prev".into(),
                    completed_at: Utc::now(),
                    smid_git_sha: "deadbeef".into(),
                    throughput_tok_s: 1700.0,
                },
            )
            .await
            .unwrap();

        let provider = Arc::new(StubProvider::new());
        let mut orch = Orchestrator::new(storage, provider.clone(), sample_config());
        let report = orch
            .run_job(
                "test-dedup".to_string(),
                &job,
                &identity,
                &OkRunner::default(),
            )
            .await
            .unwrap();

        assert_eq!(report.outcome, JobOutcome::DedupHit);
        assert!(report.instance_id.is_none());
        assert_eq!(report.spend_usd, 0.0);
        assert!(provider.terminated().is_empty(), "no instance to terminate");
    }

    #[tokio::test]
    async fn cached_result_that_misses_new_gate_fails_without_paid_rerun() {
        let storage = InMemoryObjectStore::new();
        let provider = Arc::new(StubProvider::new());
        let identity = sample_identity();
        let job = sample_job();

        let mut first = Orchestrator::new(storage.clone(), provider.clone(), sample_config());
        let first_report = first
            .run_job(
                "cached-source".to_string(),
                &job,
                &identity,
                &OkRunner::default(),
            )
            .await
            .unwrap();
        assert_eq!(first_report.outcome, JobOutcome::Success);

        let mut gated_job = job;
        gated_job.acceptance = Some(crate::BenchmarkAcceptance {
            min_speedup_vs_baseline: Some(2.0),
            ..Default::default()
        });
        let mut second = Orchestrator::new(storage, provider.clone(), sample_config());
        let report = second
            .run_job(
                "cached-gate-check".to_string(),
                &gated_job,
                &identity,
                &OkRunner::default(),
            )
            .await
            .unwrap();

        assert_eq!(report.outcome, JobOutcome::Failed);
        assert_eq!(report.spend_usd, 0.0);
        assert!(report.instance_id.is_none());
        assert!(report
            .failure_reason
            .as_deref()
            .unwrap()
            .contains("cached run cached-source"));
        assert_eq!(
            provider.terminated().len(),
            1,
            "gate failure must not provision a second instance"
        );
    }

    #[tokio::test]
    async fn failing_runner_still_terminates_and_clears_heartbeat() {
        let storage = InMemoryObjectStore::new();
        let provider = Arc::new(StubProvider::new());
        let mut orch = Orchestrator::new(storage.clone(), provider.clone(), sample_config());

        let report = orch
            .run_job(
                "test-fail".to_string(),
                &sample_job(),
                &sample_identity(),
                &FailingRunner,
            )
            .await
            .unwrap();
        assert_eq!(report.outcome, JobOutcome::Failed);

        assert_eq!(
            provider.terminated().len(),
            1,
            "instance must be terminated even on failure"
        );
        let hb = HeartbeatStore::new(storage);
        assert!(hb.list().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn active_job_ceiling_cancels_runner_and_terminates_instance() {
        let storage = InMemoryObjectStore::new();
        let provider = Arc::new(StubProvider::new());
        let mut orch = Orchestrator::new(storage.clone(), provider.clone(), sample_config());
        let mut job = sample_job();
        // Stub rate is $3/hour, so this ceiling expires after ~60 ms.
        job.max_cost_usd = 0.00005;

        let report = orch
            .run_job(
                "test-cost-ceiling".to_string(),
                &job,
                &sample_identity(),
                &SleepingRunner,
            )
            .await
            .unwrap();

        assert_eq!(report.outcome, JobOutcome::CostCeilingTripped);
        assert!(report
            .failure_reason
            .as_deref()
            .unwrap()
            .contains("active spend guard"));
        assert_eq!(provider.terminated(), vec!["stub-1".to_string()]);
        let stored = TelemetryStore::new(storage)
            .get("test-cost-ceiling")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(stored.outcome, RunOutcome::CostCeilingTripped);
    }

    #[tokio::test]
    async fn preempted_runner_reports_preemption() {
        let storage = InMemoryObjectStore::new();
        let provider = Arc::new(StubProvider::new());
        // Mark every future stub instance preempted.
        provider.mark_preempted("stub-1");
        let mut orch = Orchestrator::new(storage, provider.clone(), sample_config());

        let report = orch
            .run_job(
                "test-fail".to_string(),
                &sample_job(),
                &sample_identity(),
                &FailingRunner,
            )
            .await
            .unwrap();
        assert_eq!(report.outcome, JobOutcome::Preempted);
    }
}
