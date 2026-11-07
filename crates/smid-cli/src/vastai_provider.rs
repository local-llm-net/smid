//! `smid_orchestrate::Provider` implementation backed by `vastai-client`,
//! generic over the onstart-script factory the caller provides.
//!
//! Used by both `smid smoke` (with a object store round-trip onstart) and
//! `smid orchestrate` (with a campaign-driven onstart). The provider
//! itself is workload-agnostic; the factory closure shapes the
//! per-job script.
//!
//! Cleanup contract: any error after `create_instance` succeeds calls
//! `destroy_instance` before returning — the upstream `Orchestrator`
//! only invokes `terminate_instance` after a *successful* provision.

use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use base64::Engine as _;
use chrono::Utc;
use flate2::{write::GzEncoder, Compression};
use smid_orchestrate::{Provider, ProvisionRequest, ProvisionedInstance, TestLayer};
use vastai_client::{BundleOffer, CreateParams, SearchQuery, VastAiClient, Volume, VolumeMount};

/// Vast's create-instance API limits inline onstart commands to 16 KiB.
pub(crate) const VAST_ONSTART_MAX_BYTES: usize = 16 * 1024;

/// Gzip+base64 every script using Vast's documented long-onstart workaround.
/// Keeping even today's ~12 KiB campaign script well below the 16 KiB ceiling
/// leaves headroom for presigned URLs and future test families. The returned
/// shell command itself must still fit the provider limit or provisioning
/// fails locally before any contract is created.
pub(crate) fn compact_onstart_script(
    script: &str,
    started_put_url: Option<&str>,
) -> Result<String> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::best());
    encoder
        .write_all(script.as_bytes())
        .context("compress Vast onstart script")?;
    let compressed = encoder.finish().context("finish Vast onstart gzip")?;
    let encoded = base64::engine::general_purpose::STANDARD.encode(compressed);
    let outer_beacon = started_put_url
        .filter(|url| !url.is_empty())
        .map(|url| {
            let quoted_url = format!("'{}'", url.replace('\'', "'\"'\"'"));
            format!(
                "if command -v curl >/dev/null 2>&1; then printf 'wrapper-started\\n' | curl -fsS --max-time 30 -X PUT --upload-file - {quoted_url} >/dev/null 2>&1 || true; fi; "
            )
        })
        .unwrap_or_default();
    let payload = format!(
        "{outer_beacon}printf '%s' '{encoded}' | base64 -d | gzip -d > /tmp/smid-onstart.sh && chmod 700 /tmp/smid-onstart.sh && /bin/bash /tmp/smid-onstart.sh"
    );
    anyhow::ensure!(
        payload.len() <= VAST_ONSTART_MAX_BYTES,
        "compressed Vast onstart payload is {} bytes, above the {}-byte provider limit",
        payload.len(),
        VAST_ONSTART_MAX_BYTES
    );
    Ok(payload)
}

/// Per-job coordination between the provider and the runner: the
/// caller (cmd_orchestrate / smoke driver) populates a `JobContext`
/// *before* invoking `orchestrator.run_job(...)`. The provider's
/// `provision` reads it to build the onstart; the runner's `run`
/// reads it to know which object store key to poll and which logs to pull on
/// failure.
#[derive(Debug, Default)]
pub struct RunCoordinator {
    current: Mutex<Option<JobContext>>,
}

/// Everything the onstart factory and the host-side runner need to
/// know about one job. Built once per cell, then handed to the
/// orchestrator.
#[derive(Debug, Clone)]
pub struct JobContext {
    /// Stable run id (matches `runs/<run_id>/...` keys + telemetry).
    pub run_id: String,
    /// Test layer (drives the onstart's per-layer command).
    pub layer: TestLayer,
    /// Workload tag — currently only echoed; future use for selecting
    /// L3/L4 input shapes.
    pub workload: String,
    /// GPU SKU the job was scheduled on (e.g. `h100-sxm-80gb`). Exported
    /// to the onstart as `SMID_TARGET` so the L4 `smid bench` arm picks
    /// the right repro-protocol / baseline target.
    pub gpu_sku: String,
    /// HF model id the job benchmarks (e.g. `Qwen/Qwen2.5-7B-Instruct`) —
    /// the campaign's `models:` entry. Exported to the onstart as
    /// `SMID_MODEL_ID` so the L4 `smid bench` arm passes it to the vLLM /
    /// SGLang baselines (they serve `--model <hf_id>` and download it from
    /// HF on first launch).
    pub model_id: String,
    /// Optional absolute MMLU floor evaluated after Smid is measured and
    /// before any L4 baseline process is launched.
    pub min_smid_mmlu: Option<f64>,
    /// Presigned GET URL for the smid binary artifact. Empty for the
    /// pure-object store smoke (which doesn't curl any binary).
    pub binary_url: String,
    /// Presigned PUT URL for the `runs/<run_id>/.STARTED` beacon. The
    /// onstart writes it via raw `curl -X PUT` BEFORE installing awscli,
    /// so a box that hangs in the apt prelude still leaves a object store trace
    /// (otherwise a dead apt mirror yields a 3600s zero-capture hang —
    /// run bcb3c84a, $2.42). Empty for the smoke (which has no prelude).
    pub started_put_url: String,
    /// Content-addressed object-store key for an optional `.smid` model.
    /// Used for persistent cache naming; fetch uses [`Self::model_url`].
    pub model_key: String,
    /// Presigned GET URL for the model artifact. Empty when unused.
    pub model_url: String,
    /// Raw object-store key for the optional per-SKU runtime policy.
    pub runtime_policy_key: String,
    /// Presigned GET URL for the runtime policy. Empty when unused.
    pub runtime_policy_url: String,
    /// Presigned PUT for `runs/<run_id>/logs/onstart.log`.
    pub onstart_log_put_url: String,
    /// Presigned PUT for `runs/<run_id>/logs/serve.log`.
    pub serve_log_put_url: String,
    /// Presigned PUT for `runs/<run_id>/benchmark.json`.
    pub benchmark_put_url: String,
    /// Presigned PUT for the success marker.
    pub ok_put_url: String,
    /// Presigned PUT for the failure marker.
    pub fail_put_url: String,
    /// object store key the onstart writes when the run succeeds.
    pub ok_key: String,
    /// object store key the onstart writes when the run fails (after fail_capture
    /// uploads logs to `runs/<run_id>/logs/...`).
    pub fail_key: String,
    /// vast.ai instance id (set by the provider after create_instance).
    pub instance_id: Option<i64>,
}

impl RunCoordinator {
    /// New, empty coordinator.
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Set the current job context. Caller invokes this once per job,
    /// before `orchestrator.run_job(...)`.
    pub fn begin(&self, ctx: JobContext) {
        *self.current.lock().unwrap() = Some(ctx);
    }

    fn record_instance(&self, id: i64) {
        if let Some(ctx) = self.current.lock().unwrap().as_mut() {
            ctx.instance_id = Some(id);
        }
    }

    /// Read the current context. Provider/runner call this after the
    /// caller has populated it.
    pub fn current(&self) -> Option<JobContext> {
        self.current.lock().unwrap().clone()
    }
}

/// `OnstartFactory` produces the container-side bash script. Reads
/// from `JobContext` (already populated in the `RunCoordinator` by
/// the caller); the factory itself is free of per-job state.
pub trait OnstartFactory: Send + Sync + 'static {
    /// Build the onstart bash content for one job.
    fn build(&self, ctx: &JobContext) -> Result<String>;
}

impl<F> OnstartFactory for F
where
    F: Fn(&JobContext) -> Result<String> + Send + Sync + 'static,
{
    fn build(&self, ctx: &JobContext) -> Result<String> {
        (self)(ctx)
    }
}

/// vast.ai `Provider` impl. Cheap-spot search, paid teardown, never
/// touches a persistent volume.
pub struct VastAiProvider {
    client: VastAiClient,
    bid_ceiling_dph: f64,
    onstart_factory: Arc<dyn OnstartFactory>,
    coordinator: Arc<RunCoordinator>,
    excluded_offer_ids: HashSet<i64>,
}

impl VastAiProvider {
    /// Build a provider with the given onstart factory.
    ///
    /// `bid_ceiling_dph` filters the offer search; the orchestrator
    /// also enforces a hard per-job ceiling via `SpendTracker`, so
    /// this is the soft marketplace filter rather than the spend
    /// boundary.
    pub fn new(
        client: VastAiClient,
        bid_ceiling_dph: f64,
        onstart_factory: Arc<dyn OnstartFactory>,
        coordinator: Arc<RunCoordinator>,
        excluded_offer_ids: HashSet<i64>,
    ) -> Self {
        Self {
            client,
            bid_ceiling_dph,
            onstart_factory,
            coordinator,
            excluded_offer_ids,
        }
    }

    async fn wait_for_running(
        &self,
        instance_id: i64,
        fallback_dph: f64,
        is_spot: bool,
        volume_id: Option<String>,
        billing_started_at: chrono::DateTime<Utc>,
    ) -> Result<ProvisionedInstance> {
        let inner_deadline = Instant::now() + Duration::from_secs(300);
        let mut current = loop {
            if let Some(inst) = self.client.get_instance(instance_id).await? {
                break inst;
            }
            if Instant::now() >= inner_deadline {
                bail!("vast.ai instance {} never materialised", instance_id);
            }
            tokio::time::sleep(Duration::from_secs(5)).await;
        };
        loop {
            if current.is_running() {
                return Ok(ProvisionedInstance {
                    instance_id: instance_id.to_string(),
                    provider_offer_id: None,
                    dollars_per_hour: if current.dph_total > 0.0 {
                        current.dph_total
                    } else {
                        fallback_dph
                    },
                    ssh_host: current.ssh_host.clone(),
                    ssh_port: current.ssh_port,
                    // Vast billing begins with the contract, not when its
                    // container finally reports running. Preserve that
                    // boundary so spend guards include provisioning/image
                    // pull time instead of undercounting slow boots.
                    started_at: billing_started_at,
                    is_spot,
                    volume_id,
                });
            }
            if matches!(current.state(), "offline" | "exited" | "unknown") {
                bail!(
                    "vast.ai instance {} entered terminal state {} ({})",
                    instance_id,
                    current.state(),
                    current.status_msg
                );
            }
            if Instant::now() >= inner_deadline {
                bail!(
                    "vast.ai instance {} did not become running within 5 min (state={}, cur_state={}, status_msg={})",
                    instance_id,
                    current.state(),
                    current.cur_state,
                    current.status_msg
                );
            }
            tokio::time::sleep(Duration::from_secs(5)).await;
            current = match self.client.get_instance(instance_id).await? {
                Some(inst) => inst,
                None => continue,
            };
        }
    }
}

pub(crate) fn resolve_volume_machine(volumes: &[Volume], raw_id: &str) -> Result<(i64, i64)> {
    let volume_id: i64 = raw_id
        .parse()
        .with_context(|| format!("invalid vast.ai volume id {raw_id:?}"))?;
    let metadata = volumes
        .iter()
        .find(|volume| volume.id == volume_id)
        .with_context(|| {
            format!(
                "vast.ai volume {volume_id} is not owned by this account; refusing to provision"
            )
        })?;
    Ok((volume_id, metadata.machine_id))
}

/// Mapping from an internal SKU label to vast.ai's marketplace shape.
/// `bid_ceiling_dph = None` means "fall back to the provider's
/// constructor-supplied default" — useful for the smoke / catch-all
/// SKUs where we want the operator's bid rather than a SKU-specific one.
#[derive(Debug, Clone, Copy)]
pub struct SkuMapping {
    /// Pattern fed to `SearchQuery::gpu_name`. `None` = no GPU filter
    /// (i.e. "any spot offer", used by the smoke).
    pub gpu_name: Option<&'static str>,
    /// Recommended bid ceiling for this SKU, in $/hr. ~1.3× typical
    /// spot floor so we win the auction without overpaying.
    pub bid_ceiling_dph: Option<f64>,
    /// Minimum host CUDA driver. Used to favour hosts with the
    /// matching nvidia/cuda image already in their Docker cache.
    pub min_cuda: Option<f64>,
    /// Minimum inbound bandwidth (Mbps). Helps when the image isn't
    /// pre-cached — pulls 3GB faster than a slow link.
    pub min_inet_down: Option<f64>,
}

/// Look up the vast.ai marketplace shape for an internal SKU label.
///
/// Unknown SKUs are passed through verbatim as the gpu_name filter
/// (no bid override). Add entries as the campaign matrix grows; the
/// table is intentionally small and explicit rather than scraped.
pub fn sku_to_vastai(sku: &str) -> SkuMapping {
    // Defaults used by all GPU SKUs unless overridden — CUDA 12.6+ host
    // driver and ≥500 Mbps inbound. Both are about minimising image-
    // pull latency on the spot box (per the plan's image-pull
    // mitigation section).
    let cuda_min = Some(12.6_f64);
    let inet_min = Some(500.0_f64);

    match sku {
        // Smoke / no-filter sentinels. No GPU filter, no driver/bandwidth
        // gating — the smoke runs on python:3.11-slim which doesn't
        // need a CUDA host.
        "smoke-any-spot" | "any" | "" => SkuMapping {
            gpu_name: None,
            bid_ceiling_dph: None,
            min_cuda: None,
            min_inet_down: None,
        },
        // "Any CUDA-capable spot box" — used for L1 + light CUDA work
        // where we don't care which model GPU we get, only that the
        // host has a recent driver + reasonable bandwidth so the
        // nvidia/cuda:12.6.0-devel image pulls fast.
        "any-cuda-spot" => SkuMapping {
            gpu_name: None,
            bid_ceiling_dph: Some(0.30),
            min_cuda: cuda_min,
            min_inet_down: inet_min,
        },
        // Phase 1 headliner SKUs. The ceiling must cover current verified
        // hosts; the independent per-job/session guards cap actual spend.
        "h100-sxm-80gb" => SkuMapping {
            gpu_name: Some("H100 SXM"),
            bid_ceiling_dph: Some(4.00),
            min_cuda: cuda_min,
            min_inet_down: inet_min,
        },
        "h100-pcie-80gb" => SkuMapping {
            gpu_name: Some("H100 PCIE"),
            bid_ceiling_dph: Some(2.00),
            min_cuda: cuda_min,
            min_inet_down: inet_min,
        },
        "h200-sxm-141gb" => SkuMapping {
            gpu_name: Some("H200 SXM"),
            bid_ceiling_dph: Some(4.00),
            min_cuda: cuda_min,
            min_inet_down: inet_min,
        },
        "a100-sxm-80gb" => SkuMapping {
            gpu_name: Some("A100 SXM4"),
            bid_ceiling_dph: Some(1.50),
            min_cuda: cuda_min,
            min_inet_down: inet_min,
        },
        "a100-pcie-80gb" => SkuMapping {
            gpu_name: Some("A100 PCIE"),
            bid_ceiling_dph: Some(1.30),
            min_cuda: cuda_min,
            min_inet_down: inet_min,
        },
        "a100-sxm-40gb" => SkuMapping {
            gpu_name: Some("A100 SXM4"),
            bid_ceiling_dph: Some(0.90),
            min_cuda: cuda_min,
            min_inet_down: inet_min,
        },
        // Ada Lovelace inference SKU. Keep this explicit rather than relying
        // on the raw-name fallback: the fallback derives its market-rate cap
        // from the per-job spend guard, which has different units and made
        // cheap L1/L2 campaigns filter every currently available L4 offer.
        "l4-24gb" => SkuMapping {
            gpu_name: Some("L4"),
            bid_ceiling_dph: Some(0.75),
            min_cuda: cuda_min,
            min_inet_down: inet_min,
        },
        // Unknown SKU: pass through as a raw vast.ai gpu_name filter.
        other => {
            let leaked: &'static str = Box::leak(other.to_string().into_boxed_str());
            SkuMapping {
                gpu_name: Some(leaked),
                bid_ceiling_dph: None,
                min_cuda: cuda_min,
                min_inet_down: inet_min,
            }
        }
    }
}

fn effective_market_ceiling(
    mapping: SkuMapping,
    requested_dollars_per_hour: f64,
    fallback_bid_dollars_per_hour: f64,
    on_demand: bool,
) -> f64 {
    if on_demand {
        // Per-SKU ceilings are spot-bid recommendations. Applying one to
        // on-demand makes a raised campaign guard inert and can filter out
        // every stable offer before provisioning.
        requested_dollars_per_hour
    } else {
        mapping
            .bid_ceiling_dph
            .unwrap_or(fallback_bid_dollars_per_hour)
    }
}

/// Build the exact marketplace query used by both read-only preflight and
/// live provisioning.
pub(crate) fn market_search_query(
    request: &ProvisionRequest,
    fallback_bid_dollars_per_hour: f64,
    machine_id: Option<i64>,
) -> SearchQuery {
    let mapping = sku_to_vastai(&request.gpu_sku);
    let effective_ceiling = effective_market_ceiling(
        mapping,
        request.max_dollars_per_hour,
        fallback_bid_dollars_per_hour,
        request.allow_on_demand,
    );
    SearchQuery {
        gpu_name: mapping.gpu_name.map(str::to_string),
        verified: Some(true),
        max_dph: Some(effective_ceiling),
        min_gpu_count: Some(1),
        min_cuda: mapping.min_cuda,
        min_inet_down: mapping.min_inet_down,
        machine_id,
        offer_type: Some(if request.allow_on_demand {
            "on-demand".into()
        } else {
            "bid".into()
        }),
        limit: Some(5),
        max_gpu_count: Some(1),
        order: Some("dph_total".into()),
        ..Default::default()
    }
}

pub(crate) fn select_unexcluded_offer<'a>(
    offers: &'a [BundleOffer],
    excluded_offer_ids: &HashSet<i64>,
) -> Option<&'a BundleOffer> {
    offers
        .iter()
        .filter(|offer| !excluded_offer_ids.contains(&offer.id))
        .min_by(|left, right| left.dph_total.total_cmp(&right.dph_total))
}

impl Provider for VastAiProvider {
    async fn provision(&self, request: ProvisionRequest) -> Result<ProvisionedInstance> {
        // Translate gpu_sku → vast.ai gpu_name filter and effective
        // bid ceiling. Campaign YAML uses our internal SKU labels
        // (e.g. "h100-sxm-80gb"); vast.ai's marketplace uses display
        // names like "H100 SXM". The bid ceilings are 1.3× the
        // typical spot floor for each SKU (room to win the auction
        // without overpaying); SpendTracker still enforces the hard
        // per-job dollar ceiling regardless of bid.
        let volume = if let Some(raw_id) = request.volume_id.as_deref() {
            let volumes = self.client.list_volumes().await?;
            Some(resolve_volume_machine(&volumes, raw_id)?)
        } else {
            None
        };

        let query = market_search_query(
            &request,
            self.bid_ceiling_dph,
            volume.map(|(_, machine_id)| machine_id),
        );
        let effective_ceiling = query
            .max_dph
            .expect("market search always carries a price ceiling");
        let resp = self.client.search_offers(&query).await?;
        let offer = select_unexcluded_offer(&resp.offers, &self.excluded_offer_ids)
            .cloned()
            .context("vast.ai: no unexcluded offer matched the search filters")?;

        tracing::info!(
            "vastai provider: selected offer {} ({}, ${:.4}/hr) for sku={}",
            offer.id,
            offer.gpu_name,
            offer.dph_total,
            request.gpu_sku,
        );

        // Caller (cmd_orchestrate / smoke driver) populated the
        // JobContext in the coordinator before calling run_job → us.
        // We read it for run_id (label suffix) and to build the onstart.
        let ctx = self.coordinator.current().context(
            "vastai provider: RunCoordinator empty — caller must begin() before run_job",
        )?;
        let raw_onstart = self.onstart_factory.build(&ctx)?;
        let onstart = compact_onstart_script(&raw_onstart, Some(&ctx.started_put_url))?;
        anyhow::ensure!(
            onstart.len() <= VAST_ONSTART_MAX_BYTES,
            "Vast onstart payload is {} bytes, above the {}-byte provider limit",
            onstart.len(),
            VAST_ONSTART_MAX_BYTES
        );

        let params = CreateParams {
            image: request.image.clone(),
            onstart,
            // L4 pip-installs two ~7 GB venvs (vLLM + SGLang) and lets the
            // baselines cache the ~15 GB HF model on disk alongside the
            // ~15 GB model.smid + JIT PTX — ~55 GB, so 16 (the L0–L2
            // default) won't fit the install chain. 80 GB gives margin
            // without exceeding typical H100-host disk caps: an earlier
            // attempt at 200 GB had vast.ai allocate the contract but
            // leave the instance `stopped` (the host couldn't provision
            // 200 GB), while 16 GB booted fine on the same SKU.
            disk_gb: if ctx.layer == TestLayer::L4 { 80 } else { 16 },
            price_bid: (!request.allow_on_demand).then_some(effective_ceiling),
            env: BTreeMap::new(),
            label: Some(format!("smid-{}", ctx.run_id)),
            // Vast's current API documentation recommends the direct SSH
            // runtype. This campaign is headless, so there is no reason to
            // add the legacy proxy path to container startup.
            runtype: Some("ssh_direct".into()),
            volume: volume.map(|(volume_id, _)| VolumeMount {
                volume_id,
                mount_path: "/workspace".into(),
            }),
        };

        let billing_started_at = Utc::now();
        let instance_id = self.client.create_instance(offer.id, &params).await?;
        self.coordinator.record_instance(instance_id);
        tracing::info!("vastai provider: instance {} provisioned", instance_id);

        // Any error past this point must destroy the instance — the
        // orchestrator only calls `terminate_instance` after a
        // *successful* provision returns.
        match self
            .wait_for_running(
                instance_id,
                offer.dph_total,
                !request.allow_on_demand,
                request.volume_id.clone(),
                billing_started_at,
            )
            .await
        {
            Ok(mut ready) => {
                ready.provider_offer_id = Some(offer.id.to_string());
                Ok(ready)
            }
            Err(e) => {
                tracing::warn!(
                    "vastai provider: wait_for_running failed for {instance_id}: {e}; tearing down"
                );
                if let Err(te) = self.client.destroy_instance(instance_id).await {
                    tracing::error!(
                        "vastai provider: destroy after failed provision also failed: {te}"
                    );
                }
                Err(e)
            }
        }
    }

    async fn terminate_instance(&self, instance_id: &str) -> Result<()> {
        let id: i64 = instance_id
            .parse()
            .context("vastai provider: instance id must parse as i64")?;
        // First destroy. Vast.ai's API returns success=true for
        // failed-boot contracts but leaves the row in cur_state=stopped
        // (storage stays allocated). Briefly poll the state; if it's
        // still "stopped" (or otherwise non-terminal), issue a second
        // DELETE. Capped at 2 attempts total to bound API latency.
        self.client.destroy_instance(id).await?;
        for attempt in 1..=4 {
            tokio::time::sleep(Duration::from_secs(3)).await;
            match self.client.get_instance(id).await {
                Ok(None) => return Ok(()),
                Ok(Some(inst)) => {
                    tracing::debug!(
                        "vastai provider: post-destroy state for {id} attempt={attempt}: {}",
                        inst.state()
                    );
                    if matches!(inst.state(), "stopped" | "exited" | "offline" | "unknown") {
                        tracing::warn!(
                            "vastai provider: instance {id} still {} after destroy; re-issuing DELETE",
                            inst.state()
                        );
                        // Best-effort second destroy; do not error if it fails.
                        if let Err(e) = self.client.destroy_instance(id).await {
                            tracing::warn!("vastai provider: second destroy for {id} failed: {e}");
                        }
                    }
                }
                Err(e) => {
                    tracing::debug!(
                        "vastai provider: get_instance after destroy ({id}) failed (probably gone): {e}"
                    );
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    async fn check_preempted(&self, instance_id: &str) -> Result<bool> {
        let id: i64 = instance_id
            .parse()
            .context("vastai provider: instance id must parse as i64")?;
        let inst = self.client.get_instance(id).await?;
        Ok(inst.is_some_and(|instance| {
            matches!(
                instance.state(),
                "offline" | "exited" | "stopped" | "unknown"
            )
        }))
    }
}

#[cfg(test)]
mod sku_tests {
    use super::*;
    use std::io::Read;

    fn offer(id: i64, dph_total: f64) -> BundleOffer {
        BundleOffer {
            id,
            gpu_name: "L4".into(),
            dph_total,
            gpu_count: 1,
            cpu_ram: 64_000,
            gpu_ram: 24_000,
            cpu_cores: 8,
            verified: true,
            geolocation: "US".into(),
            inet_down: 1_000.0,
            inet_up: 1_000.0,
        }
    }

    #[test]
    fn smoke_sentinel_yields_no_filter() {
        let m = sku_to_vastai("smoke-any-spot");
        assert!(m.gpu_name.is_none());
        assert!(m.bid_ceiling_dph.is_none());
    }

    #[test]
    fn h100_sxm_maps_to_marketplace_name() {
        let m = sku_to_vastai("h100-sxm-80gb");
        assert_eq!(m.gpu_name, Some("H100 SXM"));
        assert!(m.bid_ceiling_dph.unwrap() > 1.5);
    }

    #[test]
    fn a100_variants_map_to_distinct_ceilings() {
        let sxm80 = sku_to_vastai("a100-sxm-80gb").bid_ceiling_dph.unwrap();
        let sxm40 = sku_to_vastai("a100-sxm-40gb").bid_ceiling_dph.unwrap();
        assert!(sxm80 > sxm40, "80GB should cost more than 40GB");
    }

    #[test]
    fn l4_maps_to_marketplace_name_and_its_own_rate_ceiling() {
        let mapping = sku_to_vastai("l4-24gb");
        assert_eq!(mapping.gpu_name, Some("L4"));
        assert_eq!(mapping.bid_ceiling_dph, Some(0.75));
        assert_eq!(
            effective_market_ceiling(mapping, 0.20, 0.30, false),
            0.75,
            "a dollar-per-job guard must not become a dollar-per-hour filter"
        );
    }

    #[test]
    fn unknown_sku_passes_through_as_filter() {
        let m = sku_to_vastai("RTX 4090");
        assert_eq!(m.gpu_name, Some("RTX 4090"));
        assert!(m.bid_ceiling_dph.is_none());
    }

    #[test]
    fn raised_on_demand_guard_is_not_clamped_by_spot_recommendation() {
        let mapping = sku_to_vastai("h100-sxm-80gb");
        assert_eq!(mapping.bid_ceiling_dph, Some(4.00));
        assert_eq!(effective_market_ceiling(mapping, 10.0, 4.0, true), 10.0);
        assert_eq!(effective_market_ceiling(mapping, 10.0, 4.0, false), 4.00);
    }

    #[test]
    fn preflight_and_provision_share_the_same_market_query() {
        let request = ProvisionRequest {
            gpu_sku: "h100-sxm-80gb".into(),
            image: "image".into(),
            max_dollars_per_hour: 10.0,
            allow_on_demand: true,
            volume_id: Some("12345".into()),
        };
        let query = market_search_query(&request, 4.0, Some(987));
        assert_eq!(query.gpu_name.as_deref(), Some("H100 SXM"));
        assert_eq!(query.offer_type.as_deref(), Some("on-demand"));
        assert_eq!(query.max_dph, Some(10.0));
        assert_eq!(query.machine_id, Some(987));
        assert_eq!(query.max_gpu_count, Some(1));
    }

    #[test]
    fn unhealthy_offer_exclusion_selects_the_next_cheapest_host() {
        let offers = vec![offer(10, 0.10), offer(20, 0.15), offer(30, 0.20)];
        let excluded = HashSet::from([10, 30]);
        let selected = select_unexcluded_offer(&offers, &excluded).unwrap();
        assert_eq!(selected.id, 20);
        assert_eq!(selected.dph_total, 0.15);
        assert!(select_unexcluded_offer(&offers, &HashSet::from([10, 20, 30])).is_none());
    }

    #[test]
    fn oversized_onstart_round_trips_through_the_documented_compact_wrapper() {
        let raw = "#!/bin/bash\necho campaign-start\n".repeat(2_000);
        assert!(raw.len() > VAST_ONSTART_MAX_BYTES);
        let payload = compact_onstart_script(&raw, None).unwrap();
        assert!(payload.len() <= VAST_ONSTART_MAX_BYTES);

        let encoded = payload
            .strip_prefix("printf '%s' '")
            .and_then(|value| value.split_once("' | base64 -d | gzip -d"))
            .map(|(encoded, _)| encoded)
            .expect("compact wrapper carries a single-quoted base64 payload");
        let compressed = base64::engine::general_purpose::STANDARD
            .decode(encoded)
            .unwrap();
        let mut decoder = flate2::read::GzDecoder::new(compressed.as_slice());
        let mut decoded = String::new();
        decoder.read_to_string(&mut decoded).unwrap();
        assert_eq!(decoded, raw);
    }

    #[test]
    fn compact_wrapper_beacons_before_decode_and_shell_quotes_the_url() {
        let payload = compact_onstart_script(
            "echo ok\n",
            Some("https://example.test/upload?token=it's-safe"),
        )
        .unwrap();
        assert!(payload.starts_with("if command -v curl"));
        assert!(payload.contains("wrapper-started"));
        assert!(payload.contains("token=it'\"'\"'s-safe'"));
        assert!(payload.len() <= VAST_ONSTART_MAX_BYTES);
    }

    #[test]
    fn volume_resolution_preserves_machine_affinity() {
        let volumes = vec![Volume {
            id: 12345,
            machine_id: 987,
            status: "active".into(),
        }];
        assert_eq!(
            resolve_volume_machine(&volumes, "12345").unwrap(),
            (12345, 987)
        );
        assert!(resolve_volume_machine(&volumes, "999").is_err());
        assert!(resolve_volume_machine(&volumes, "not-a-number").is_err());
    }
}
