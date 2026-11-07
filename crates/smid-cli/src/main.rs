//! Smid command-line interface.
//!
//! ```bash
//! $ smid ingest --checkpoint ./model --out ./cache
//! $ smid analyze --ir ./cache/module.smid-ir --target h100-sxm-80gb
//! $ smid select --bundle ./analysis.bundle --target h100-sxm-80gb
//! $ smid compile --checkpoint ./model --target h100-sxm-80gb --out ./build
//! $ smid serve --binary ./build/model.smid
//! $ smid bench --binary ./build/model.smid --baselines vllm,sglang
//! ```

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};

mod orchestrate_smoke;
mod vastai_provider;

/// One bounded readiness window for model-specialized CUDA startup across
/// both deployment probes and acceptance benchmarks. Qwen2.5-7B takes
/// roughly 5-6 minutes to cold-compile on L4, so shorter benchmark-specific
/// limits create false failures before any measurement can run.
const COLD_MODEL_HEALTH_TIMEOUT_S: u64 = 600;

#[derive(Parser)]
#[command(name = "smid", version)]
#[command(about = "Smid AOT inference compiler", long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Ingest a checkpoint into Smid IR + CAS
    Ingest {
        /// Path to checkpoint directory or file
        #[arg(long)]
        checkpoint: PathBuf,
        /// Output directory for IR and cache
        #[arg(long)]
        out: PathBuf,
    },
    /// Run offline analysis (weight-structure + sensitivity)
    Analyze {
        /// Path to serialized IR archive
        #[arg(long)]
        ir: PathBuf,
        /// Path to checkpoint directory or file
        #[arg(long)]
        checkpoint: PathBuf,
        /// Target architecture
        #[arg(long)]
        target: String,
    },
    /// Run algorithm selection
    Select {
        /// Path to analysis bundle
        #[arg(long)]
        bundle: PathBuf,
        /// Target architecture
        #[arg(long)]
        target: String,
    },
    /// Compile the annotated graph to a target-specific binary
    Compile {
        /// Path to checkpoint directory or file
        #[arg(long)]
        checkpoint: PathBuf,
        /// Target architecture
        #[arg(long)]
        target: String,
        /// Output directory for the compiled binary
        #[arg(long)]
        out: PathBuf,
        /// Model identifier baked into the binary (returned by
        /// `/v1/models`). Defaults to the checkpoint dir's basename so
        /// clients can refer to a recognisable name.
        #[arg(long)]
        name: Option<String>,
        /// Opt-in for unvalidated approximate algorithms
        /// (Maddness, Performer, Polynomial attention)
        #[arg(long, default_value_t = false)]
        experimental_approx: bool,
        /// Optional evidence-derived runtime policy JSON to embed in the `.smid`.
        /// Prefer this over a campaign sidecar when the policy is stable.
        #[arg(long)]
        runtime_policy: Option<PathBuf>,
    },
    /// Inspect adapter capabilities declared by a `.smid` bundle
    Adapter {
        #[command(subcommand)]
        command: AdapterCommands,
    },
    /// Compile a bounded batch of model families and emit one artifact manifest
    CompileMatrix {
        /// Model checkpoint in `MODEL_ID=CHECKPOINT` form. Repeat per family.
        #[arg(long = "model", required = true, value_name = "MODEL_ID=CHECKPOINT")]
        models: Vec<String>,
        /// Target architecture shared by every model in the matrix.
        #[arg(long)]
        target: String,
        /// Root directory for stable per-model output directories.
        #[arg(long)]
        out: PathBuf,
        /// Maximum number of compiler processes running concurrently.
        #[arg(long, default_value_t = 1, value_parser = parse_compile_jobs)]
        jobs: usize,
        /// Rebuild an existing invalid or stale output instead of failing closed.
        #[arg(long, default_value_t = false)]
        force: bool,
        /// Print resolved cells and output paths without compiling.
        #[arg(long, default_value_t = false)]
        dry_run: bool,
        /// Opt-in for unvalidated approximate algorithms in every cell.
        #[arg(long, default_value_t = false)]
        experimental_approx: bool,
    },
    /// Serve a compiled .smid binary
    Serve {
        /// Path to .smid binary
        #[arg(long)]
        binary: PathBuf,
        /// Bind address
        #[arg(long, default_value = "127.0.0.1:3000")]
        addr: String,
        /// Maximum number of concurrent requests in the decode batch.
        #[arg(long)]
        max_batch_size: Option<usize>,
        /// Total logical KV-cache capacity in tokens. Defaults to at least
        /// one full model context window.
        #[arg(long)]
        kv_cache_tokens: Option<usize>,
        /// Completion limit used when a request omits max_tokens.
        #[arg(long)]
        default_max_tokens: Option<u32>,
        /// Maximum aggregate prompt tokens processed in one prefill pass.
        #[arg(long)]
        max_prefill_tokens_per_pass: Option<usize>,
        /// Maximum requests allowed to wait behind the active batch.
        #[arg(long)]
        max_queued_requests: Option<usize>,
    },
    /// Run benchmarks against pinned baselines
    Bench {
        /// Path to .smid binary
        #[arg(long)]
        binary: PathBuf,
        /// Comma-separated baseline names (vllm,sglang,trt-llm)
        #[arg(long, default_value = "vllm,sglang")]
        baselines: String,
        /// Workload name (chat-mixed, long-context-decode, long-prefill,
        /// throughput-batch-2, throughput-batch-4, throughput-batch-8)
        #[arg(long, default_value = "chat-mixed")]
        workload: String,
        /// Target GPU SKU for reproducibility protocol (h100-sxm-80gb,
        /// h200-sxm-141gb, a100-sxm-80gb, a100-sxm-40gb, l4-24gb,
        /// any-cuda-spot)
        #[arg(long, default_value = "h100-sxm-80gb")]
        target: String,
        /// HuggingFace model id the baselines serve (e.g.
        /// `Qwen/Qwen2.5-7B-Instruct`). vLLM/SGLang download it from HF on
        /// first launch. Defaults to the .smid's embedded model name.
        #[arg(long)]
        model_id: Option<String>,
        /// Optional path for the structured benchmark rows. Paid campaigns
        /// upload this artifact before writing their success marker so the
        /// orchestrator records measured values rather than placeholders.
        #[arg(long)]
        json_out: Option<PathBuf>,
        /// Optional absolute MMLU floor for Smid's pre-baseline measurement.
        /// If missed, abort before launching paid baseline processes.
        #[arg(long)]
        min_smid_mmlu: Option<f64>,
    },
    /// Run quality evaluation suites
    Eval {
        /// Path to .smid binary
        #[arg(long)]
        binary: PathBuf,
        /// Evaluation suite to run (mmlu, mmlu-smoke)
        #[arg(long, default_value = "mmlu-smoke")]
        suite: String,
        /// Number of questions to evaluate
        #[arg(long, default_value = "10")]
        count: usize,
        /// Spawn a live Smid HTTP server and run the eval through it
        /// (overrides the built-in deterministic-random model).
        #[arg(long, default_value_t = false)]
        via_server: bool,
    },
    /// Manage calibration sets
    Calibration {
        #[command(subcommand)]
        cmd: CalibrationCmd,
    },
    /// Apply or compile LoRA adapters
    Lora,
    /// Run a component-tests layer (L0 smoke or L1 kernels). Invoked
    /// inside the vast.ai container by the orchestrator's onstart script.
    ComponentTests {
        #[command(subcommand)]
        cmd: ComponentTestsCmd,
    },
    /// Run an autonomous benchmark campaign against vast.ai
    Orchestrate {
        /// Path to a campaign.yaml
        #[arg(long)]
        campaign: PathBuf,
        /// Parse + expand the matrix without provisioning any instances
        #[arg(long, default_value_t = false)]
        dry_run: bool,
        /// Validate credentials, campaign artifacts, existing resources,
        /// compatible offers, and projected cost without provisioning.
        #[arg(
            long,
            default_value_t = false,
            conflicts_with_all = ["dry_run", "confirm_spend"]
        )]
        preflight: bool,
        /// REQUIRED to actually provision GPU instances. Without it the
        /// orchestrator behaves as if --dry-run was set even if it
        /// wasn't — a hard guard against accidental spend.
        #[arg(long, default_value_t = false)]
        confirm_spend: bool,
        /// Override the campaign's `smid_binary_key`. Operator-friendly
        /// for build → upload → run loops where you don't want to edit
        /// the YAML each cycle.
        #[arg(long)]
        binary_key: Option<String>,
        /// Restrict to a single test layer (`L0`/`L1`/`L2`/`L3`/`L4`).
        /// Repeat to allow multiple.
        #[arg(long = "layer")]
        layers: Vec<String>,
        /// Restrict to jobs carrying any of these component tags.
        /// Repeat to allow multiple.
        #[arg(long = "only-tag")]
        only_tags: Vec<String>,
        /// Exclude a known-unhealthy Vast marketplace offer. Repeatable;
        /// applies identically to preflight and live provisioning.
        #[arg(long = "exclude-offer-id")]
        excluded_offer_ids: Vec<i64>,
    },
    /// Hetzner Object Storage operations through `SMID_STORAGE_*`.
    Storage {
        #[command(subcommand)]
        cmd: StorageCmd,
    },
    /// Read telemetry from object storage and print summaries
    Telemetry {
        #[command(subcommand)]
        cmd: TelemetryCmd,
    },
    /// One-shot Vast + Hetzner storage smoke run through the orchestrator. Spins
    /// up the cheapest spot box, the container round-trips a single
    /// object against the configured bucket, the orchestrator enforces the cost ceiling
    /// and heartbeat, then destroys the instance. Not a campaign run.
    Smoke {
        /// Per-job spend ceiling in USD. Defaults to $0.50.
        #[arg(long, default_value = "0.50")]
        max_cost_usd: f64,
        /// Maximum $/hr we'll bid in the offer search.
        #[arg(long, default_value = "0.30")]
        max_dollars_per_hour: f64,
        /// Maximum wall-clock seconds to wait for the OK marker.
        #[arg(long, default_value = "600")]
        max_wait_s: u64,
        /// Container image. Needs `curl` only; host mints presigned URLs
        /// so no storage credentials are exported into the box.
        #[arg(long, default_value = "curlimages/curl:8.10.1")]
        image: String,
    },
    /// Replay a failing reproducer.json offline against the CPU reference
    Replay {
        /// Path to a reproducer.json file produced by the L1 verifier
        #[arg(long)]
        reproducer: PathBuf,
        /// Optional path to a weight blob if the reproducer omits inputs
        #[arg(long)]
        weights: Option<PathBuf>,
        /// Absolute tolerance
        #[arg(long, default_value = "1e-4")]
        atol: f64,
        /// Relative tolerance
        #[arg(long, default_value = "1e-3")]
        rtol: f64,
    },
}

#[derive(Subcommand)]
enum AdapterCommands {
    /// Fail-closed check that a `.smid` declares the requested adapter.
    ///
    /// `native-openai` is required for serve today. `vllm` validates the
    /// dual-adapter contract once a bundle declares it; the consumer itself
    /// is still roadmap work (ADR 0014).
    Validate {
        /// Path to a compiled `.smid` binary.
        #[arg(long)]
        binary: PathBuf,
        /// Adapter id to require (`native-openai` or `vllm`).
        #[arg(long, default_value = "native-openai")]
        adapter: String,
    },
}

#[derive(Subcommand)]
enum StorageCmd {
    /// Round-trip put/get/delete against the configured bucket — exits 0
    /// on success. Use to validate credentials + reachability before any
    /// paid run.
    Ping {
        /// Key prefix to write under (cleaned up at the end).
        #[arg(long, default_value = "_ping/")]
        prefix: String,
    },
    /// Mint a presigned GET URL for `--key` and print it. Optionally
    /// curl it locally (`--fetch`) to confirm an unauthenticated client
    /// can read the bytes — the same shape an onstart script uses on a
    /// vast.ai box.
    Presign {
        /// Object key to sign for.
        #[arg(long)]
        key: String,
        /// TTL in seconds. Defaults to 15 minutes.
        #[arg(long, default_value = "900")]
        ttl_s: u64,
        /// After signing, fetch the URL with `curl` (no creds) and
        /// compare the body to a freshly-written payload at the key.
        /// Use this as the post-deploy smoke test.
        #[arg(long, default_value_t = false)]
        fetch: bool,
    },
    /// List object keys under a prefix
    List {
        /// Key prefix (e.g. `runs/`, `dedup/`)
        #[arg(long, default_value = "")]
        prefix: String,
    },
    /// Download one exact object key to a local file. Existing files are
    /// preserved unless `--overwrite` is explicit.
    Get {
        /// Exact object key, for example `runs/<run-id>/benchmark.json`.
        #[arg(long)]
        key: String,
        /// Local destination path.
        #[arg(long)]
        output: PathBuf,
        /// Replace an existing destination file.
        #[arg(long, default_value_t = false)]
        overwrite: bool,
    },
    /// List instance heartbeats, optionally only stale ones
    Heartbeats {
        /// Treat heartbeats older than this many seconds as orphans
        #[arg(long, default_value = "120")]
        orphan_after_s: i64,
        /// Only print orphans
        #[arg(long, default_value_t = false)]
        orphans_only: bool,
    },
    /// Show the protected vast.ai volume paths (the ones gc must never touch)
    VolumeLayout {
        /// Volume mount root on the instance
        #[arg(long, default_value = "/workspace")]
        root: PathBuf,
    },
    /// Upload a file to `artifacts/<kind>/<hex_prefix>/<blake3>` —
    /// content-addressed, so re-uploads of the same bytes are no-ops.
    /// Used to publish a freshly-built smid binary so campaign onstarts
    /// can pull it via presigned URL.
    UploadBinary {
        /// Path to the binary to upload.
        #[arg(long)]
        binary: PathBuf,
        /// Artifact kind. Defaults to `smid-binary`.
        #[arg(long, default_value = "smid-binary")]
        kind: String,
        /// Expected embedded serving/model ID. Required for model-weights.
        #[arg(long)]
        model_id: Option<String>,
    },
    /// Build a campaign-ready model-to-artifact manifest from local `.smid`
    /// files without uploading them
    ModelManifest {
        /// Model artifact in `MODEL_ID=PATH` form. Repeat for each family.
        #[arg(long = "model", required = true, value_name = "MODEL_ID=PATH")]
        models: Vec<String>,
        /// Check that every content-addressed key already exists remotely
        #[arg(long, default_value_t = false)]
        verify_remote: bool,
        /// Emit detailed machine-readable JSON instead of campaign YAML
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// List smid-labelled vast.ai instances in any non-destroyed state
    /// (running, loading, stopped). With `--destroy --confirm-destroy`,
    /// issue DELETE on each (only labels starting with `smid-` are
    /// eligible — your other tenants are never touched).
    VastaiOrphans {
        /// Destroy the listed instances after printing them.
        #[arg(long, default_value_t = false)]
        destroy: bool,
        /// Second guard required with `--destroy`.
        #[arg(long, default_value_t = false, requires = "destroy")]
        confirm_destroy: bool,
    },
    /// Walk /persistent, write an inventory record, upload to Hetzner.
    /// Run on the vast.ai instance after attach + after teardown.
    VolumeInventory {
        /// Volume mount root on the instance
        #[arg(long, default_value = "/workspace")]
        root: PathBuf,
        /// vast.ai volume id (used in the storage key)
        #[arg(long)]
        volume_id: String,
        /// vast.ai instance id at the moment of the scan
        #[arg(long)]
        instance_id: String,
        /// Skip the upload — just print the inventory locally
        #[arg(long, default_value_t = false)]
        no_upload: bool,
    },
}

#[derive(Subcommand)]
enum TelemetryCmd {
    /// Summarise the most recent N runs
    Summary {
        /// Number of runs to include
        #[arg(long, default_value = "20")]
        last: usize,
    },
    /// Aggregate spend per quality-qualified result across campaign runs
    Economics {
        /// Number of recent runs to consider
        #[arg(long, default_value = "200")]
        last: usize,
        /// Dimension used to split the report
        #[arg(long, value_enum, default_value_t = TelemetryEconomicsGroup::Gpu)]
        group_by: TelemetryEconomicsGroup,
        /// Phase-1 cost-per-qualified-success target in USD
        #[arg(long, default_value_t = 0.05)]
        target_usd: f64,
        /// Restrict the report to one exact GPU SKU
        #[arg(long)]
        gpu: Option<String>,
        /// Restrict the report to one exact model identifier
        #[arg(long)]
        model: Option<String>,
        /// Restrict the report to one exact workload
        #[arg(long)]
        workload: Option<String>,
        /// Restrict the report to one exact campaign
        #[arg(long)]
        campaign: Option<String>,
        /// Emit machine-readable JSON instead of Markdown
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Aggregate by component tag and rank by failure-rate × spend
    Triage {
        /// Number of runs to consider (most recent)
        #[arg(long, default_value = "200")]
        last: usize,
        /// Upload the markdown report to reports/{date}/triage.md
        #[arg(long, default_value_t = false)]
        upload: bool,
    },
    /// Read uploaded confidence batches, validate their numerical/launch/data
    /// movement contracts, and recommend each candidate path per GPU SKU.
    Confidence {
        /// Maximum number of recent valid confidence documents to assess.
        #[arg(long, default_value = "20")]
        last: usize,
        /// Restrict results to one campaign name.
        #[arg(long, default_value = "megakernel-confidence")]
        campaign: String,
        /// SKU that must have a valid result. Repeat for a cross-SKU gate.
        #[arg(long = "require-sku")]
        required_skus: Vec<String>,
        /// Minimum paired speedup required to recommend a candidate path.
        #[arg(long, default_value_t = 1.03)]
        min_speedup: f64,
        /// Exit non-zero unless every required SKU recommends every candidate.
        #[arg(long, default_value_t = false)]
        enforce: bool,
        /// Write a versioned fail-closed runtime policy compiled from the
        /// newest confidence document for each GPU SKU.
        #[arg(long)]
        policy_output: Option<PathBuf>,
    },
    /// Add a stable, physically verified split-K result to an existing
    /// runtime policy without discarding its other GPU decisions.
    PromoteSplitK {
        /// Existing validated runtime policy to extend.
        #[arg(long)]
        base_policy: PathBuf,
        /// Destination for the extended policy JSON.
        #[arg(long)]
        output: PathBuf,
        /// Exact GPU SKU owning this decision.
        #[arg(long)]
        gpu: String,
        /// Live request batch size measured by every report.
        #[arg(long)]
        batch_size: u32,
        /// Split factor selected by the tuning sweep (2, 4, or 8).
        #[arg(long)]
        factor: u32,
        /// Retained single-pass benchmark.json.
        #[arg(long)]
        baseline_report: PathBuf,
        /// Independent candidate benchmark.json; repeat at least three times.
        #[arg(long = "candidate-report", required = true)]
        candidate_reports: Vec<PathBuf>,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum TelemetryEconomicsGroup {
    All,
    Gpu,
    Model,
    Workload,
    Campaign,
}

impl From<TelemetryEconomicsGroup> for smid_storage::EconomicsGroupBy {
    fn from(value: TelemetryEconomicsGroup) -> Self {
        match value {
            TelemetryEconomicsGroup::All => Self::All,
            TelemetryEconomicsGroup::Gpu => Self::Gpu,
            TelemetryEconomicsGroup::Model => Self::Model,
            TelemetryEconomicsGroup::Workload => Self::Workload,
            TelemetryEconomicsGroup::Campaign => Self::Campaign,
        }
    }
}

struct TelemetryEconomicsOptions {
    last: usize,
    group_by: TelemetryEconomicsGroup,
    target_usd: f64,
    gpu: Option<String>,
    model: Option<String>,
    workload: Option<String>,
    campaign: Option<String>,
    json: bool,
}

const TELEMETRY_READ_CONCURRENCY: usize = 16;

#[derive(Subcommand)]
enum ComponentTestsCmd {
    /// L0: compile a tiny 2-MatMul module, run one forward, exit cleanly.
    /// CPU-fallback only — no GPU required. Cheapest "runtime loads" signal.
    Smoke,
    /// L1: enumerate a fixed set of (op, shape, dtype) cases, run each
    /// through the engine, compare against the pure-Rust reference. On
    /// a CPU box the verifier always passes (engine == reference); the
    /// real signal is GPU divergence on a vast.ai box.
    Kernels {
        /// On failure, upload FailureCapture + KernelDiffReport +
        /// Reproducer to `runs/<run_id>/...` via the configured S3 store.
        #[arg(long, default_value_t = false)]
        upload_on_failure: bool,
        /// Stable run id used in storage keys + capture metadata. The
        /// onstart script sets this to `$SMID_RUN_ID`.
        #[arg(long, default_value = "local")]
        run_id: String,
        /// Run only cases carrying one of these exact component tags.
        /// Repeat to select multiple tags.
        #[arg(long = "only-tag")]
        only_tags: Vec<String>,
    },
    /// L2: run a fixed set of multi-node modules through both the CPU
    /// reference engine and the auto-detected real engine, take
    /// per-node fingerprints, run `first_divergence` to flag any
    /// node where the two paths disagree. Catches inter-op data flow
    /// issues that L1 (per-kernel) doesn't see.
    Fingerprint {
        /// On failure, upload FailureCapture + the two ModuleFingerprints
        /// to `runs/<run_id>/...` via the configured S3 store.
        #[arg(long, default_value_t = false)]
        upload_on_failure: bool,
        /// Stable run id used in storage keys + capture metadata.
        #[arg(long, default_value = "local")]
        run_id: String,
    },
    /// Run the complete GPU confidence batch in one provisioned job: L1
    /// kernel correctness, L2 real-family fingerprints, then alternating
    /// batch-1 and batch-2/4/8/16/32 decode-megakernel, prefill-tile, packed-GEMV,
    /// and indexed-output A/Bs.
    Confidence {
        /// Stable run id used in storage keys and the result document.
        #[arg(long, default_value = "local")]
        run_id: String,
        /// Upload the successful structured result to
        /// `runs/<run_id>/confidence.json`.
        #[arg(long, default_value_t = false)]
        upload: bool,
        /// Local path for the structured result.
        #[arg(long, default_value = "/tmp/smid-confidence.json")]
        output: PathBuf,
        /// Number of alternating timed A/B pairs.
        #[arg(long, default_value_t = 20)]
        measured_pairs: u32,
        /// Number of alternating warmup pairs excluded from telemetry.
        #[arg(long, default_value_t = 4)]
        warmup_pairs: u32,
        /// Autoregressive decode steps in each timed trial.
        #[arg(long, default_value_t = 32)]
        steps_per_trial: u32,
    },
    /// Compare smid's per-step logits against a HuggingFace reference
    /// dumped by `scripts/dump_hf_reference.py`. Reports the
    /// first sequence position where the absolute / relative error
    /// exceeds tolerance — gives a quick "does smid produce
    /// numerically the same forward as transformers?" answer
    /// without paying for a paid run.
    CompareHf {
        /// Path to the compiled `.smid` binary.
        #[arg(long)]
        binary: PathBuf,
        /// Directory written by `scripts/dump_hf_reference.py`. Must
        /// contain `index.json` plus `logits.bin`.
        #[arg(long)]
        reference: PathBuf,
        /// Absolute tolerance.
        #[arg(long, default_value_t = 5e-3f32)]
        atol: f32,
        /// Relative tolerance.
        #[arg(long, default_value_t = 5e-3f32)]
        rtol: f32,
    },
}

#[derive(Subcommand)]
enum CalibrationCmd {
    /// List built-in calibration sets
    List,
    /// Build a calibration set from a directory of prompts
    Build {
        /// Input directory containing .txt prompt files
        #[arg(long)]
        input: PathBuf,
        /// Output path for the calibration set JSON
        #[arg(long)]
        out: PathBuf,
        /// Model name this calibration targets
        #[arg(long, default_value = "unknown")]
        model: String,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    // Install a tracing subscriber so every `tracing::info!` (engine
    // target, kernel counts, L2 fp stats, vastai provider polling, …)
    // surfaces in stderr. `RUST_LOG` env filters as expected; default
    // is `warn` to avoid drowning campaign output.
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .with_writer(std::io::stderr)
        .try_init();

    let cli = Cli::parse();

    match cli.command {
        Commands::Ingest { checkpoint, out } => cmd_ingest(checkpoint, out).await,
        Commands::Analyze {
            ir,
            checkpoint,
            target,
        } => cmd_analyze(ir, checkpoint, target).await,
        Commands::Select { bundle, target } => cmd_select(bundle, target).await,
        Commands::Compile {
            checkpoint,
            target,
            out,
            name,
            experimental_approx,
            runtime_policy,
        } => {
            cmd_compile(
                checkpoint,
                target,
                out,
                name,
                experimental_approx,
                runtime_policy,
            )
            .await
        }
        Commands::Adapter { command } => match command {
            AdapterCommands::Validate { binary, adapter } => {
                cmd_adapter_validate(binary, adapter).await
            }
        },
        Commands::CompileMatrix {
            models,
            target,
            out,
            jobs,
            force,
            dry_run,
            experimental_approx,
        } => {
            cmd_compile_matrix(
                models,
                target,
                out,
                jobs,
                force,
                dry_run,
                experimental_approx,
            )
            .await
        }
        Commands::Serve {
            binary,
            addr,
            max_batch_size,
            kv_cache_tokens,
            default_max_tokens,
            max_prefill_tokens_per_pass,
            max_queued_requests,
        } => {
            cmd_serve(
                binary,
                addr,
                max_batch_size,
                kv_cache_tokens,
                default_max_tokens,
                max_prefill_tokens_per_pass,
                max_queued_requests,
            )
            .await
        }
        Commands::Bench {
            binary,
            baselines,
            workload,
            target,
            model_id,
            json_out,
            min_smid_mmlu,
        } => {
            cmd_bench(
                binary,
                baselines,
                workload,
                target,
                model_id,
                json_out,
                min_smid_mmlu,
            )
            .await
        }
        Commands::Eval {
            binary,
            suite,
            count,
            via_server,
        } => cmd_eval(binary, suite, count, via_server).await,
        Commands::Calibration { cmd } => match cmd {
            CalibrationCmd::List => cmd_calibration_list().await,
            CalibrationCmd::Build { input, out, model } => {
                cmd_calibration_build(input, out, model).await
            }
        },
        Commands::Lora => cmd_lora().await,
        Commands::ComponentTests { cmd } => match cmd {
            ComponentTestsCmd::Smoke => cmd_component_tests_smoke().await,
            ComponentTestsCmd::Kernels {
                upload_on_failure,
                run_id,
                only_tags,
            } => cmd_component_tests_kernels(upload_on_failure, run_id, only_tags).await,
            ComponentTestsCmd::Fingerprint {
                upload_on_failure,
                run_id,
            } => cmd_component_tests_fingerprint(upload_on_failure, run_id).await,
            ComponentTestsCmd::Confidence {
                run_id,
                upload,
                output,
                measured_pairs,
                warmup_pairs,
                steps_per_trial,
            } => {
                cmd_component_tests_confidence(
                    run_id,
                    upload,
                    output,
                    measured_pairs,
                    warmup_pairs,
                    steps_per_trial,
                )
                .await
            }
            ComponentTestsCmd::CompareHf {
                binary,
                reference,
                atol,
                rtol,
            } => cmd_component_tests_compare_hf(binary, reference, atol, rtol).await,
        },
        Commands::Orchestrate {
            campaign,
            dry_run,
            preflight,
            confirm_spend,
            binary_key,
            layers,
            only_tags,
            excluded_offer_ids,
        } => {
            cmd_orchestrate(
                campaign,
                dry_run,
                preflight,
                confirm_spend,
                binary_key,
                OrchestrateFilters {
                    layers,
                    only_tags,
                    excluded_offer_ids,
                },
            )
            .await
        }
        Commands::Storage { cmd } => match cmd {
            StorageCmd::Ping { prefix } => cmd_storage_ping(prefix).await,
            StorageCmd::Presign { key, ttl_s, fetch } => {
                cmd_storage_presign(key, ttl_s, fetch).await
            }
            StorageCmd::List { prefix } => cmd_storage_list(prefix).await,
            StorageCmd::Get {
                key,
                output,
                overwrite,
            } => cmd_storage_get(key, output, overwrite).await,
            StorageCmd::Heartbeats {
                orphan_after_s,
                orphans_only,
            } => cmd_storage_heartbeats(orphan_after_s, orphans_only).await,
            StorageCmd::VolumeLayout { root } => cmd_storage_volume_layout(root).await,
            StorageCmd::UploadBinary {
                binary,
                kind,
                model_id,
            } => cmd_storage_upload_binary(binary, kind, model_id).await,
            StorageCmd::ModelManifest {
                models,
                verify_remote,
                json,
            } => cmd_storage_model_manifest(models, verify_remote, json).await,
            StorageCmd::VastaiOrphans {
                destroy,
                confirm_destroy,
            } => cmd_storage_vastai_orphans(destroy, confirm_destroy).await,
            StorageCmd::VolumeInventory {
                root,
                volume_id,
                instance_id,
                no_upload,
            } => cmd_storage_volume_inventory(root, volume_id, instance_id, no_upload).await,
        },
        Commands::Telemetry { cmd } => match cmd {
            TelemetryCmd::Summary { last } => cmd_telemetry_summary(last).await,
            TelemetryCmd::Economics {
                last,
                group_by,
                target_usd,
                gpu,
                model,
                workload,
                campaign,
                json,
            } => {
                cmd_telemetry_economics(TelemetryEconomicsOptions {
                    last,
                    group_by,
                    target_usd,
                    gpu,
                    model,
                    workload,
                    campaign,
                    json,
                })
                .await
            }
            TelemetryCmd::Triage { last, upload } => cmd_telemetry_triage(last, upload).await,
            TelemetryCmd::Confidence {
                last,
                campaign,
                required_skus,
                min_speedup,
                enforce,
                policy_output,
            } => {
                cmd_telemetry_confidence(
                    last,
                    campaign,
                    required_skus,
                    min_speedup,
                    enforce,
                    policy_output,
                )
                .await
            }
            TelemetryCmd::PromoteSplitK {
                base_policy,
                output,
                gpu,
                batch_size,
                factor,
                baseline_report,
                candidate_reports,
            } => cmd_promote_split_k_policy(
                base_policy,
                output,
                gpu,
                batch_size,
                factor,
                baseline_report,
                candidate_reports,
            ),
        },
        Commands::Replay {
            reproducer,
            weights,
            atol,
            rtol,
        } => cmd_replay(reproducer, weights, atol, rtol).await,
        Commands::Smoke {
            max_cost_usd,
            max_dollars_per_hour,
            max_wait_s,
            image,
        } => cmd_smoke(max_cost_usd, max_dollars_per_hour, max_wait_s, image).await,
    }
}

async fn cmd_smoke(
    max_cost_usd: f64,
    max_dollars_per_hour: f64,
    max_wait_s: u64,
    image: String,
) -> Result<()> {
    let storage = open_storage().await?;
    let inputs = orchestrate_smoke::SmokeInputs {
        vastai_api_key: std::env::var("VASTAI_API_KEY").context("VASTAI_API_KEY not set")?,
        storage_access_key: std::env::var("SMID_STORAGE_ACCESS_KEY")
            .context("SMID_STORAGE_ACCESS_KEY not set")?,
        storage_secret_key: std::env::var("SMID_STORAGE_SECRET_KEY")
            .context("SMID_STORAGE_SECRET_KEY not set")?,
        s3_endpoint: std::env::var("SMID_STORAGE_ENDPOINT")
            .context("SMID_STORAGE_ENDPOINT not set")?,
        s3_bucket: std::env::var("SMID_STORAGE_BUCKET").context("SMID_STORAGE_BUCKET not set")?,
        s3_region: std::env::var("SMID_STORAGE_REGION").context("SMID_STORAGE_REGION not set")?,
        image,
        max_dollars_per_hour,
        max_wait_s,
        per_job_usd: max_cost_usd,
        // Single-job smoke: session cap can equal job cap. We add a hair
        // of headroom so a rounding-induced trip doesn't abort early.
        per_session_usd: (max_cost_usd * 2.0).max(1.0),
    };

    let report = orchestrate_smoke::run_smoke(storage, inputs).await?;
    println!(
        "smoke {} run_id={} outcome={:?} spend_usd=${:.4} instance={}",
        report.campaign,
        report.run_id,
        report.outcome,
        report.spend_usd,
        report.instance_id.as_deref().unwrap_or("<none>")
    );
    if let Some(reason) = report.failure_reason.as_deref() {
        println!("failure_reason: {reason}");
    }
    if !matches!(report.outcome, smid_orchestrate::JobOutcome::Success) {
        anyhow::bail!("smoke did not succeed: outcome={:?}", report.outcome);
    }
    Ok(())
}

async fn cmd_telemetry_triage(last: usize, upload: bool) -> Result<()> {
    let s = open_storage().await?;
    let store = smid_storage::TelemetryStore::new(s.clone());
    let mut ids = store.list_run_ids().await?;
    ids.sort();
    ids.reverse();
    let ids: Vec<String> = ids.into_iter().take(last).collect();

    let records = store.get_many(&ids, TELEMETRY_READ_CONCURRENCY).await?;
    let report = smid_orchestrate::TriageReport::from_records(&records);
    let md = report.to_markdown();
    println!("{md}");

    if upload {
        use smid_storage::backend::ObjectStore;
        let date = chrono::Utc::now().format("%Y-%m-%d").to_string();
        let key = smid_storage::paths::campaign_report_key(&date, "triage");
        s.put(&key, md.into_bytes()).await?;
        println!("\nuploaded to {key}");
    }
    Ok(())
}

#[derive(Debug, serde::Deserialize)]
struct ConfidenceBatchDocument {
    schema: String,
    run_id: String,
    campaign: String,
    captured_at: chrono::DateTime<chrono::Utc>,
    #[serde(default)]
    git_sha: String,
    #[serde(default)]
    gpu_sku: Option<String>,
    l1: ConfidenceSuiteSummary,
    l2: ConfidenceSuiteSummary,
    #[serde(default)]
    megakernel_ab: Option<ConfidenceMegakernelDocument>,
    #[serde(default)]
    megakernel_matrix_ab: Option<ConfidenceMegakernelMatrixDocument>,
    #[serde(default)]
    batched_megakernel_matrix_ab: Option<ConfidenceBatchedMegakernelMatrixDocument>,
    #[serde(default)]
    exact_prefill_tiling_ab: Option<ConfidenceExactPrefillDocument>,
    #[serde(default)]
    packed_bf16_gemv_ab: Option<ConfidencePackedBf16GemvDocument>,
    #[serde(default)]
    greedy_prefill_ab: Option<ConfidenceGreedyPrefillDocument>,
    #[serde(default)]
    experiment_failures: Vec<ConfidenceExperimentFailureDocument>,
}

impl ConfidenceBatchDocument {
    fn gpu_sku(&self) -> Option<&str> {
        self.gpu_sku
            .as_deref()
            .or_else(|| {
                self.megakernel_ab
                    .as_ref()
                    .map(|case| case.gpu_sku.as_str())
            })
            .or_else(|| {
                self.megakernel_matrix_ab
                    .as_ref()
                    .map(|matrix| matrix.gpu_sku.as_str())
            })
    }
}

#[derive(Debug, Clone, serde::Deserialize)]
struct ConfidenceExperimentFailureDocument {
    experiment: String,
    #[serde(default)]
    topology: Option<String>,
    #[serde(default)]
    batch_size: Option<u64>,
    error: String,
}

#[derive(Debug, serde::Deserialize)]
struct ConfidenceSuiteSummary {
    total: u64,
    passed: u64,
    failed: u64,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct ConfidenceMegakernelDocument {
    schema: String,
    #[serde(default)]
    topology: Option<String>,
    gpu_sku: String,
    measured_pairs: u64,
    steps_per_trial: u64,
    baseline: ConfidenceArmDocument,
    megakernel: ConfidenceArmDocument,
    max_abs_error: f64,
    max_rel_error: f64,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct ConfidenceMegakernelMatrixDocument {
    schema: String,
    gpu_sku: String,
    measured_pairs: u64,
    steps_per_trial: u64,
    cases: Vec<ConfidenceMegakernelDocument>,
    #[serde(default)]
    failures: Vec<ConfidenceExperimentFailureDocument>,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct ConfidenceBatchedMegakernelDocument {
    schema: String,
    topology: String,
    gpu_sku: String,
    batch_size: u64,
    measured_pairs: u64,
    steps_per_trial: u64,
    baseline: ConfidenceArmDocument,
    megakernel: ConfidenceArmDocument,
    max_abs_error: f64,
    max_rel_error: f64,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct ConfidenceBatchedMegakernelMatrixDocument {
    schema: String,
    gpu_sku: String,
    batch_sizes: Vec<u64>,
    measured_pairs: u64,
    steps_per_trial: u64,
    cases: Vec<ConfidenceBatchedMegakernelDocument>,
    #[serde(default)]
    failures: Vec<ConfidenceExperimentFailureDocument>,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct ConfidenceArmDocument {
    enabled: bool,
    elapsed_ns: Vec<u64>,
    launches: ConfidenceLaunchDocument,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct ConfidenceLaunchDocument {
    fused: u64,
    parallel_qkv: u64,
    rope_attention: u64,
    kv_append: u64,
    full_decode: u64,
    #[serde(default)]
    batched_attention: u64,
}

#[derive(Debug, serde::Deserialize)]
struct ConfidenceExactPrefillDocument {
    schema: String,
    gpu_sku: String,
    measured_pairs: u64,
    cases: Vec<ConfidenceExactPrefillCaseDocument>,
    #[serde(default)]
    failures: Vec<ConfidenceExperimentFailureDocument>,
}

#[derive(Debug, serde::Deserialize)]
struct ConfidenceExactPrefillCaseDocument {
    m: u64,
    n: u64,
    k: u64,
    k16_elapsed_ns: Vec<u64>,
    k32_elapsed_ns: Vec<u64>,
    max_abs_error: f64,
    max_rel_error: f64,
}

#[derive(Debug, serde::Deserialize)]
struct ConfidencePackedBf16GemvDocument {
    schema: String,
    gpu_sku: String,
    measured_pairs: u64,
    cases: Vec<ConfidencePackedBf16GemvCaseDocument>,
    #[serde(default)]
    failures: Vec<ConfidenceExperimentFailureDocument>,
}

#[derive(Debug, serde::Deserialize)]
struct ConfidencePackedBf16GemvCaseDocument {
    #[serde(default)]
    topology: Option<String>,
    n: u64,
    k: u64,
    scalar_elapsed_ns: Vec<u64>,
    packed_elapsed_ns: Vec<u64>,
    #[serde(default)]
    scalar_arm_scalar_launches: u64,
    #[serde(default)]
    scalar_arm_packed_launches: u64,
    #[serde(default)]
    packed_arm_scalar_launches: u64,
    #[serde(default)]
    packed_arm_packed_launches: u64,
    max_abs_error: f64,
    max_rel_error: f64,
}

#[derive(Debug, serde::Deserialize)]
struct ConfidenceGreedyPrefillDocument {
    schema: String,
    measured_pairs: u64,
    prompt_rows: u64,
    selected_rows: u64,
    vocab_size: u64,
    logits_elapsed_ns: Vec<u64>,
    indexed_elapsed_ns: Vec<u64>,
    baseline_dtoh_bytes: u64,
    indexed_dtoh_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConfidenceDecision {
    Enable,
    KeepBaseline,
    CollectMore,
    Reject,
}

impl ConfidenceDecision {
    fn label(self) -> &'static str {
        match self {
            Self::Enable => "enable",
            Self::KeepBaseline => "keep-baseline",
            Self::CollectMore => "collect-more",
            Self::Reject => "reject",
        }
    }
}

impl From<ConfidenceDecision> for smid_runtime::policy::PolicyDecision {
    fn from(value: ConfidenceDecision) -> Self {
        match value {
            ConfidenceDecision::Enable => Self::Enable,
            ConfidenceDecision::KeepBaseline => Self::KeepBaseline,
            ConfidenceDecision::CollectMore => Self::CollectMore,
            ConfidenceDecision::Reject => Self::Reject,
        }
    }
}

#[derive(Debug)]
struct ConfidenceAssessment {
    decision: ConfidenceDecision,
    paired_median_speedup: f64,
    relative_mad: f64,
    reason: String,
}

impl ConfidenceAssessment {
    fn runtime_candidate(&self) -> smid_runtime::policy::PolicyCandidate {
        smid_runtime::policy::PolicyCandidate {
            decision: self.decision.into(),
            paired_median_speedup: if self.paired_median_speedup.is_finite() {
                self.paired_median_speedup.max(0.0)
            } else {
                0.0
            },
            relative_mad: if self.relative_mad.is_finite() {
                self.relative_mad.max(0.0)
            } else {
                0.0
            },
            reason: self.reason.clone(),
        }
    }
}

fn median_f64(values: &[f64]) -> Option<f64> {
    if values.is_empty() || values.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    Some(if sorted.len() % 2 == 0 {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    } else {
        sorted[middle]
    })
}

fn confidence_correctness_gate(document: &ConfidenceBatchDocument) -> bool {
    matches!(
        document.schema.as_str(),
        "smid.confidence-batch.v1" | "smid.confidence-batch.v2"
    ) && document.l1.total > 0
        && document.l1.passed == document.l1.total
        && document.l1.failed == 0
        && document.l2.total > 0
        && document.l2.passed == document.l2.total
        && document.l2.failed == 0
}

fn confidence_failure_summary(failure: &ConfidenceExperimentFailureDocument) -> String {
    let topology = failure
        .topology
        .as_deref()
        .map(|topology| format!("/{topology}"))
        .unwrap_or_default();
    let batch = failure
        .batch_size
        .map(|batch| format!("/batch-{batch}"))
        .unwrap_or_default();
    format!(
        "{}{}{}: {}",
        failure.experiment, topology, batch, failure.error
    )
}

fn confidence_experiment_failure<'a>(
    document: &'a ConfidenceBatchDocument,
    experiment: &str,
) -> Option<&'a ConfidenceExperimentFailureDocument> {
    document
        .experiment_failures
        .iter()
        .find(|failure| failure.experiment == experiment)
}

fn paired_timing_metrics(
    baseline_ns: &[u64],
    candidate_ns: &[u64],
    pairs: u64,
) -> Option<(f64, f64)> {
    if pairs == 0 || baseline_ns.len() != pairs as usize || candidate_ns.len() != pairs as usize {
        return None;
    }
    let speedups = baseline_ns
        .iter()
        .zip(candidate_ns)
        .map(|(&baseline, &candidate)| baseline as f64 / candidate.max(1) as f64)
        .collect::<Vec<_>>();
    let median = median_f64(&speedups)?;
    let deviations = speedups
        .iter()
        .map(|speedup| (speedup - median).abs())
        .collect::<Vec<_>>();
    let relative_mad = median_f64(&deviations)? / median.max(1e-9);
    Some((median, relative_mad))
}

fn assess_megakernel_case(
    case: &ConfidenceMegakernelDocument,
    min_speedup: f64,
) -> ConfidenceAssessment {
    let reject = |reason: String| ConfidenceAssessment {
        decision: ConfidenceDecision::Reject,
        paired_median_speedup: 0.0,
        relative_mad: f64::INFINITY,
        reason,
    };
    if case.schema != "smid.megakernel-ab.v1" {
        return reject("unsupported megakernel case schema".into());
    }
    if !case.max_abs_error.is_finite()
        || !case.max_rel_error.is_finite()
        || case.max_abs_error > 2e-3
        || case.max_rel_error > 2e-2
    {
        return reject(format!(
            "A/B numerical gate failed ({:.3e} abs, {:.3e} rel)",
            case.max_abs_error, case.max_rel_error
        ));
    }
    let pairs = case.measured_pairs;
    let Some(expected_steps) = pairs.checked_mul(case.steps_per_trial) else {
        return reject("sample step count overflow".into());
    };
    let baseline = &case.baseline;
    let megakernel = &case.megakernel;
    let Some(expected_baseline_fused) = expected_steps.checked_mul(2) else {
        return reject("baseline launch count overflow".into());
    };
    let baseline_contract = !baseline.enabled
        && baseline.launches.full_decode == 0
        && baseline.launches.fused == expected_baseline_fused
        && baseline.launches.parallel_qkv == expected_steps
        && baseline.launches.rope_attention == expected_steps
        && baseline.launches.kv_append == expected_steps;
    let megakernel_contract = megakernel.enabled
        && megakernel.launches.full_decode == expected_steps
        && megakernel.launches.fused == expected_steps
        && megakernel.launches.parallel_qkv == expected_steps
        && megakernel.launches.rope_attention == expected_steps
        && megakernel.launches.kv_append == expected_steps;
    if !baseline_contract || !megakernel_contract {
        return reject("launch contract failed".into());
    }
    let Some((paired_median_speedup, relative_mad)) =
        paired_timing_metrics(&baseline.elapsed_ns, &megakernel.elapsed_ns, pairs)
    else {
        return reject("paired sample count mismatch".into());
    };
    if pairs < 5 || relative_mad > 0.10 {
        return ConfidenceAssessment {
            decision: ConfidenceDecision::CollectMore,
            paired_median_speedup,
            relative_mad,
            reason: format!(
                "unstable/insufficient samples (n={pairs}, relative MAD={relative_mad:.3})"
            ),
        };
    }
    if paired_median_speedup >= min_speedup {
        ConfidenceAssessment {
            decision: ConfidenceDecision::Enable,
            paired_median_speedup,
            relative_mad,
            reason: format!("median paired speedup meets {min_speedup:.3}x gate"),
        }
    } else {
        ConfidenceAssessment {
            decision: ConfidenceDecision::KeepBaseline,
            paired_median_speedup,
            relative_mad,
            reason: format!("median paired speedup is below {min_speedup:.3}x gate"),
        }
    }
}

fn assess_confidence_document(
    document: &ConfidenceBatchDocument,
    min_speedup: f64,
) -> ConfidenceAssessment {
    let reject = |reason: String| ConfidenceAssessment {
        decision: ConfidenceDecision::Reject,
        paired_median_speedup: 0.0,
        relative_mad: f64::INFINITY,
        reason,
    };
    if !matches!(
        document.schema.as_str(),
        "smid.confidence-batch.v1" | "smid.confidence-batch.v2"
    ) {
        return reject("unsupported schema".into());
    }
    if !confidence_correctness_gate(document) {
        return reject("L1/L2 correctness gate failed".into());
    }

    let Some(matrix) = document.megakernel_matrix_ab.as_ref() else {
        let Some(megakernel) = document.megakernel_ab.as_ref() else {
            return reject("megakernel telemetry missing".into());
        };
        if megakernel
            .topology
            .as_deref()
            .is_some_and(|topology| topology != "qwen3-qkv-qk-rmsnorm-rope-attention")
        {
            return reject("unsupported megakernel topology".into());
        }
        return assess_megakernel_case(megakernel, min_speedup);
    };
    if matrix.schema != "smid.megakernel-matrix-ab.v1" {
        return reject("unsupported megakernel matrix schema".into());
    }
    if document.gpu_sku() != Some(matrix.gpu_sku.as_str()) {
        return reject("GPU SKU disagrees across megakernel telemetry".into());
    }
    if let Some(failure) = matrix.failures.first() {
        return reject(confidence_failure_summary(failure));
    }
    if matrix.cases.is_empty() {
        return reject("megakernel topology matrix is empty".into());
    }

    const REQUIRED_TOPOLOGIES: [&str; 6] = [
        "llama-mistral-standard-rope-attention",
        "qwen2-qkv-bias-rope-attention",
        "llama3-qkv-scaled-rope-attention",
        "qwen3-qkv-qk-rmsnorm-rope-attention",
        "gemma2-qkv-softcap-rope-attention",
        "gemma3-qkv-qk-rmsnorm-linear-rope-attention",
    ];
    let required = REQUIRED_TOPOLOGIES
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>();
    let mut observed = std::collections::BTreeSet::new();
    for case in &matrix.cases {
        let Some(topology) = case.topology.as_deref() else {
            return ConfidenceAssessment {
                decision: ConfidenceDecision::CollectMore,
                paired_median_speedup: 0.0,
                relative_mad: f64::INFINITY,
                reason: "megakernel topology label missing".into(),
            };
        };
        if !required.contains(topology) {
            return reject(format!("unsupported megakernel topology {topology}"));
        }
        if !observed.insert(topology) {
            return reject(format!("duplicate megakernel topology {topology}"));
        }
        if case.gpu_sku != matrix.gpu_sku
            || case.measured_pairs != matrix.measured_pairs
            || case.steps_per_trial != matrix.steps_per_trial
        {
            return reject(format!(
                "megakernel matrix contract disagrees for {topology}"
            ));
        }
    }
    if observed != required {
        return ConfidenceAssessment {
            decision: ConfidenceDecision::CollectMore,
            paired_median_speedup: 0.0,
            relative_mad: f64::INFINITY,
            reason: "megakernel major-family topology matrix is incomplete".into(),
        };
    }

    let mut minimum_speedup = f64::INFINITY;
    let mut maximum_relative_mad = 0.0f64;
    let mut slowest_topology = "unknown";
    let mut needs_more = false;
    for case in &matrix.cases {
        let topology = case.topology.as_deref().unwrap_or("unknown");
        let assessment = assess_megakernel_case(case, min_speedup);
        if assessment.decision == ConfidenceDecision::Reject {
            return reject(format!("{topology}: {}", assessment.reason));
        }
        needs_more |= assessment.decision == ConfidenceDecision::CollectMore;
        if assessment.paired_median_speedup < minimum_speedup {
            minimum_speedup = assessment.paired_median_speedup;
            slowest_topology = topology;
        }
        maximum_relative_mad = maximum_relative_mad.max(assessment.relative_mad);
    }
    if needs_more {
        return ConfidenceAssessment {
            decision: ConfidenceDecision::CollectMore,
            paired_median_speedup: minimum_speedup,
            relative_mad: maximum_relative_mad,
            reason: format!(
                "megakernel family samples unstable/insufficient (n={}, max relative MAD={maximum_relative_mad:.3})",
                matrix.measured_pairs
            ),
        };
    }
    if minimum_speedup >= min_speedup {
        ConfidenceAssessment {
            decision: ConfidenceDecision::Enable,
            paired_median_speedup: minimum_speedup,
            relative_mad: maximum_relative_mad,
            reason: format!(
                "megakernel clears {min_speedup:.3}x on every family (minimum {minimum_speedup:.4}x at {slowest_topology})"
            ),
        }
    } else {
        ConfidenceAssessment {
            decision: ConfidenceDecision::KeepBaseline,
            paired_median_speedup: minimum_speedup,
            relative_mad: maximum_relative_mad,
            reason: format!(
                "megakernel misses {min_speedup:.3}x on {slowest_topology} ({minimum_speedup:.4}x)"
            ),
        }
    }
}

fn assess_batched_megakernel_case(
    case: &ConfidenceBatchedMegakernelDocument,
    min_speedup: f64,
) -> ConfidenceAssessment {
    let reject = |reason: String| ConfidenceAssessment {
        decision: ConfidenceDecision::Reject,
        paired_median_speedup: 0.0,
        relative_mad: f64::INFINITY,
        reason,
    };
    if case.schema != "smid.batched-megakernel-ab.v1" || case.batch_size <= 1 {
        return reject("unsupported batched megakernel case schema or batch size".into());
    }
    if !case.max_abs_error.is_finite()
        || !case.max_rel_error.is_finite()
        || case.max_abs_error > 2e-3
        || case.max_rel_error > 2e-2
    {
        return reject(format!(
            "A/B numerical gate failed ({:.3e} abs, {:.3e} rel)",
            case.max_abs_error, case.max_rel_error
        ));
    }
    let pairs = case.measured_pairs;
    let Some(expected_steps) = pairs.checked_mul(case.steps_per_trial) else {
        return reject("sample step count overflow".into());
    };
    let baseline = &case.baseline;
    let megakernel = &case.megakernel;
    let baseline_contract = !baseline.enabled
        && baseline.launches.full_decode == 0
        && baseline.launches.fused == 0
        && baseline.launches.parallel_qkv == 0
        && baseline.launches.rope_attention == 0
        && baseline.launches.kv_append == expected_steps
        && baseline.launches.batched_attention == expected_steps;
    let megakernel_contract = megakernel.enabled
        && megakernel.launches.full_decode == expected_steps
        && megakernel.launches.fused == expected_steps
        && megakernel.launches.parallel_qkv == expected_steps
        && megakernel.launches.rope_attention == expected_steps
        && megakernel.launches.kv_append == expected_steps
        && megakernel.launches.batched_attention == expected_steps;
    if !baseline_contract || !megakernel_contract {
        return reject("physical launch contract failed".into());
    }
    let Some((paired_median_speedup, relative_mad)) =
        paired_timing_metrics(&baseline.elapsed_ns, &megakernel.elapsed_ns, pairs)
    else {
        return reject("paired sample count mismatch".into());
    };
    if pairs < 5 || relative_mad > 0.10 {
        return ConfidenceAssessment {
            decision: ConfidenceDecision::CollectMore,
            paired_median_speedup,
            relative_mad,
            reason: format!(
                "unstable/insufficient samples (n={pairs}, relative MAD={relative_mad:.3})"
            ),
        };
    }
    let decision = if paired_median_speedup >= min_speedup {
        ConfidenceDecision::Enable
    } else {
        ConfidenceDecision::KeepBaseline
    };
    ConfidenceAssessment {
        decision,
        paired_median_speedup,
        relative_mad,
        reason: format!(
            "batch {} median paired speedup is {:.4}x",
            case.batch_size, paired_median_speedup
        ),
    }
}

fn assess_batched_megakernel_document(
    document: &ConfidenceBatchDocument,
    min_speedup: f64,
) -> ConfidenceAssessment {
    let reject = |reason: String| ConfidenceAssessment {
        decision: ConfidenceDecision::Reject,
        paired_median_speedup: 0.0,
        relative_mad: f64::INFINITY,
        reason,
    };
    if !confidence_correctness_gate(document) {
        return reject("L1/L2 correctness gate failed".into());
    }
    let Some(matrix) = document.batched_megakernel_matrix_ab.as_ref() else {
        return ConfidenceAssessment {
            decision: ConfidenceDecision::CollectMore,
            paired_median_speedup: 0.0,
            relative_mad: f64::INFINITY,
            reason: "continuous-batch megakernel matrix missing".into(),
        };
    };
    let expected_batch_sizes: &[u64] = match matrix.schema.as_str() {
        "smid.batched-megakernel-matrix-ab.v1" => &[2, 4, 8],
        "smid.batched-megakernel-matrix-ab.v2" => &[2, 4, 8, 16, 32],
        _ => return reject("unsupported batched megakernel matrix schema".into()),
    };
    if document.gpu_sku() != Some(matrix.gpu_sku.as_str())
        || matrix.batch_sizes != expected_batch_sizes
    {
        return reject("batched megakernel matrix contract failed".into());
    }
    if let Some(failure) = matrix.failures.first() {
        return reject(confidence_failure_summary(failure));
    }
    const REQUIRED_TOPOLOGIES: [&str; 6] = [
        "llama-mistral-standard-rope-attention",
        "qwen2-qkv-bias-rope-attention",
        "llama3-qkv-scaled-rope-attention",
        "qwen3-qkv-qk-rmsnorm-rope-attention",
        "gemma2-qkv-softcap-rope-attention",
        "gemma3-qkv-qk-rmsnorm-linear-rope-attention",
    ];
    let required = REQUIRED_TOPOLOGIES
        .into_iter()
        .flat_map(|topology| {
            expected_batch_sizes
                .iter()
                .copied()
                .map(move |batch_size| (topology, batch_size))
        })
        .collect::<std::collections::BTreeSet<_>>();
    let mut observed = std::collections::BTreeSet::new();
    let mut minimum_speedup = f64::INFINITY;
    let mut maximum_relative_mad = 0.0f64;
    let mut slowest = ("unknown", 0);
    let mut needs_more = false;
    let mut keep_baseline = false;
    for case in &matrix.cases {
        if !required.contains(&(case.topology.as_str(), case.batch_size)) {
            return reject(format!(
                "unsupported batched megakernel cell {}/batch-{}",
                case.topology, case.batch_size
            ));
        }
        if case.gpu_sku != matrix.gpu_sku
            || case.measured_pairs != matrix.measured_pairs
            || case.steps_per_trial != matrix.steps_per_trial
            || !observed.insert((case.topology.as_str(), case.batch_size))
        {
            return reject("batched megakernel case disagrees with matrix contract".into());
        }
        let assessment = assess_batched_megakernel_case(case, min_speedup);
        if assessment.decision == ConfidenceDecision::Reject {
            return reject(format!(
                "{}/batch-{}: {}",
                case.topology, case.batch_size, assessment.reason
            ));
        }
        needs_more |= assessment.decision == ConfidenceDecision::CollectMore;
        keep_baseline |= assessment.decision == ConfidenceDecision::KeepBaseline;
        if assessment.paired_median_speedup < minimum_speedup {
            minimum_speedup = assessment.paired_median_speedup;
            slowest = (&case.topology, case.batch_size);
        }
        maximum_relative_mad = maximum_relative_mad.max(assessment.relative_mad);
    }
    if observed != required {
        return ConfidenceAssessment {
            decision: ConfidenceDecision::CollectMore,
            paired_median_speedup: 0.0,
            relative_mad: f64::INFINITY,
            reason: "continuous-batch family/size matrix is incomplete".into(),
        };
    }
    let decision = if needs_more {
        ConfidenceDecision::CollectMore
    } else if keep_baseline {
        ConfidenceDecision::KeepBaseline
    } else {
        ConfidenceDecision::Enable
    };
    ConfidenceAssessment {
        decision,
        paired_median_speedup: minimum_speedup,
        relative_mad: maximum_relative_mad,
        reason: format!(
            "{}-case batch matrix minimum {:.4}x at {}/batch-{}",
            required.len(),
            minimum_speedup,
            slowest.0,
            slowest.1
        ),
    }
}

fn assess_exact_prefill_document(
    document: &ConfidenceBatchDocument,
    min_speedup: f64,
) -> ConfidenceAssessment {
    let reject = |reason: String| ConfidenceAssessment {
        decision: ConfidenceDecision::Reject,
        paired_median_speedup: 0.0,
        relative_mad: f64::INFINITY,
        reason,
    };
    if let Some(failure) = confidence_experiment_failure(document, "exact-prefill") {
        return reject(confidence_failure_summary(failure));
    }
    let Some(experiment) = document.exact_prefill_tiling_ab.as_ref() else {
        return ConfidenceAssessment {
            decision: ConfidenceDecision::CollectMore,
            paired_median_speedup: 0.0,
            relative_mad: f64::INFINITY,
            reason: "exact-prefill telemetry missing".into(),
        };
    };
    if let Some(failure) = experiment.failures.first() {
        return reject(confidence_failure_summary(failure));
    }
    if !confidence_correctness_gate(document)
        || experiment.schema != "smid.exact-prefill-tiling-ab.v1"
    {
        return reject("unsupported schema or L1/L2 correctness gate failed".into());
    }
    if document.gpu_sku() != Some(experiment.gpu_sku.as_str()) {
        return reject("GPU SKU disagrees across confidence experiments".into());
    }
    if experiment.cases.is_empty() {
        return reject("exact-prefill shape matrix is empty".into());
    }
    let mut minimum_speedup = f64::INFINITY;
    let mut maximum_relative_mad = 0.0f64;
    let mut slowest_shape = None;
    for case in &experiment.cases {
        if case.m == 0 || case.n == 0 || case.k == 0 {
            return reject("exact-prefill shape contains a zero dimension".into());
        }
        if !case.max_abs_error.is_finite()
            || !case.max_rel_error.is_finite()
            || case.max_abs_error != 0.0
            || case.max_rel_error != 0.0
        {
            return reject(format!(
                "exact-prefill numerical gate failed for {}x{}x{} ({:.3e} abs, {:.3e} rel)",
                case.m, case.n, case.k, case.max_abs_error, case.max_rel_error
            ));
        }
        let Some((speedup, relative_mad)) = paired_timing_metrics(
            &case.k16_elapsed_ns,
            &case.k32_elapsed_ns,
            experiment.measured_pairs,
        ) else {
            return reject(format!(
                "exact-prefill paired sample mismatch for {}x{}x{}",
                case.m, case.n, case.k
            ));
        };
        if speedup < minimum_speedup {
            minimum_speedup = speedup;
            slowest_shape = Some((case.m, case.n, case.k));
        }
        maximum_relative_mad = maximum_relative_mad.max(relative_mad);
    }
    if experiment.measured_pairs < 5 || maximum_relative_mad > 0.10 {
        return ConfidenceAssessment {
            decision: ConfidenceDecision::CollectMore,
            paired_median_speedup: minimum_speedup,
            relative_mad: maximum_relative_mad,
            reason: format!(
                "exact-prefill samples unstable/insufficient (n={}, max relative MAD={maximum_relative_mad:.3})",
                experiment.measured_pairs
            ),
        };
    }
    let shape = slowest_shape.unwrap_or_default();
    if minimum_speedup >= min_speedup {
        ConfidenceAssessment {
            decision: ConfidenceDecision::Enable,
            paired_median_speedup: minimum_speedup,
            relative_mad: maximum_relative_mad,
            reason: format!(
                "K=32 clears {min_speedup:.3}x on every shape (minimum {:.4}x at {}x{}x{})",
                minimum_speedup, shape.0, shape.1, shape.2
            ),
        }
    } else {
        ConfidenceAssessment {
            decision: ConfidenceDecision::KeepBaseline,
            paired_median_speedup: minimum_speedup,
            relative_mad: maximum_relative_mad,
            reason: format!(
                "K=32 misses {min_speedup:.3}x on {}x{}x{} ({minimum_speedup:.4}x)",
                shape.0, shape.1, shape.2
            ),
        }
    }
}

fn assess_packed_bf16_gemv_document(
    document: &ConfidenceBatchDocument,
    min_speedup: f64,
) -> ConfidenceAssessment {
    let reject = |reason: String| ConfidenceAssessment {
        decision: ConfidenceDecision::Reject,
        paired_median_speedup: 0.0,
        relative_mad: f64::INFINITY,
        reason,
    };
    if let Some(failure) = confidence_experiment_failure(document, "packed-bf16-gemv") {
        return reject(confidence_failure_summary(failure));
    }
    let Some(experiment) = document.packed_bf16_gemv_ab.as_ref() else {
        return ConfidenceAssessment {
            decision: ConfidenceDecision::CollectMore,
            paired_median_speedup: 0.0,
            relative_mad: f64::INFINITY,
            reason: "packed BF16 GEMV telemetry missing".into(),
        };
    };
    if let Some(failure) = experiment.failures.first() {
        return reject(confidence_failure_summary(failure));
    }
    if !confidence_correctness_gate(document) || experiment.schema != "smid.packed-bf16-gemv-ab.v2"
    {
        return reject("unsupported schema or L1/L2 correctness gate failed".into());
    }
    if document.gpu_sku() != Some(experiment.gpu_sku.as_str()) {
        return reject("GPU SKU disagrees across confidence experiments".into());
    }
    if experiment.cases.is_empty() {
        return reject("packed BF16 GEMV shape matrix is empty".into());
    }
    let mut minimum_speedup = f64::INFINITY;
    let mut maximum_relative_mad = 0.0f64;
    let mut slowest_shape = None;
    let mut topologies = std::collections::BTreeSet::new();
    for case in &experiment.cases {
        let Some(topology) = case.topology.as_deref() else {
            return ConfidenceAssessment {
                decision: ConfidenceDecision::CollectMore,
                paired_median_speedup: 0.0,
                relative_mad: f64::INFINITY,
                reason: "packed BF16 GEMV fused-topology telemetry missing".into(),
            };
        };
        topologies.insert(topology);
        if case.n == 0 || case.k == 0 || case.k % 2 != 0 {
            return reject("packed BF16 GEMV shape is zero or pair-unaligned".into());
        }
        let expected_launches = experiment.measured_pairs;
        if case.scalar_arm_scalar_launches != expected_launches
            || case.scalar_arm_packed_launches != 0
            || case.packed_arm_scalar_launches != 0
            || case.packed_arm_packed_launches != expected_launches
        {
            return reject(format!(
                "packed BF16 GEMV physical launch contract failed for {topology}: scalar arm scalar/packed={}/{}, packed arm scalar/packed={}/{} (expected {expected_launches}/0 and 0/{expected_launches})",
                case.scalar_arm_scalar_launches,
                case.scalar_arm_packed_launches,
                case.packed_arm_scalar_launches,
                case.packed_arm_packed_launches,
            ));
        }
        if !case.max_abs_error.is_finite()
            || !case.max_rel_error.is_finite()
            || case.max_abs_error > 2e-4
        {
            return reject(format!(
                "packed BF16 GEMV numerical gate failed for 1x{}x{} ({:.3e} abs, {:.3e} rel)",
                case.n, case.k, case.max_abs_error, case.max_rel_error
            ));
        }
        let Some((speedup, relative_mad)) = paired_timing_metrics(
            &case.scalar_elapsed_ns,
            &case.packed_elapsed_ns,
            experiment.measured_pairs,
        ) else {
            return reject(format!(
                "packed BF16 GEMV paired sample mismatch for 1x{}x{}",
                case.n, case.k
            ));
        };
        if speedup < minimum_speedup {
            minimum_speedup = speedup;
            slowest_shape = Some((case.n, case.k));
        }
        maximum_relative_mad = maximum_relative_mad.max(relative_mad);
    }
    const REQUIRED_TOPOLOGIES: [&str; 4] = [
        "standalone-attention",
        "standalone-mlp",
        "fused-silu-mlp",
        "fused-qkv-gqa",
    ];
    if REQUIRED_TOPOLOGIES
        .iter()
        .any(|topology| !topologies.contains(topology))
    {
        return ConfidenceAssessment {
            decision: ConfidenceDecision::CollectMore,
            paired_median_speedup: minimum_speedup,
            relative_mad: maximum_relative_mad,
            reason: "packed BF16 GEMV topology matrix is incomplete".into(),
        };
    }
    if experiment.measured_pairs < 5 || maximum_relative_mad > 0.10 {
        return ConfidenceAssessment {
            decision: ConfidenceDecision::CollectMore,
            paired_median_speedup: minimum_speedup,
            relative_mad: maximum_relative_mad,
            reason: format!(
                "packed BF16 GEMV samples unstable/insufficient (n={}, max relative MAD={maximum_relative_mad:.3})",
                experiment.measured_pairs
            ),
        };
    }
    let shape = slowest_shape.unwrap_or_default();
    if minimum_speedup >= min_speedup {
        ConfidenceAssessment {
            decision: ConfidenceDecision::Enable,
            paired_median_speedup: minimum_speedup,
            relative_mad: maximum_relative_mad,
            reason: format!(
                "packed BF16 GEMV clears {min_speedup:.3}x on every shape (minimum {:.4}x at 1x{}x{})",
                minimum_speedup, shape.0, shape.1
            ),
        }
    } else {
        ConfidenceAssessment {
            decision: ConfidenceDecision::KeepBaseline,
            paired_median_speedup: minimum_speedup,
            relative_mad: maximum_relative_mad,
            reason: format!(
                "packed BF16 GEMV misses {min_speedup:.3}x on 1x{}x{} ({minimum_speedup:.4}x)",
                shape.0, shape.1
            ),
        }
    }
}

fn assess_greedy_prefill_document(
    document: &ConfidenceBatchDocument,
    min_speedup: f64,
) -> ConfidenceAssessment {
    let reject = |reason: String| ConfidenceAssessment {
        decision: ConfidenceDecision::Reject,
        paired_median_speedup: 0.0,
        relative_mad: f64::INFINITY,
        reason,
    };
    if let Some(failure) = confidence_experiment_failure(document, "greedy-prefill") {
        return reject(confidence_failure_summary(failure));
    }
    let Some(experiment) = document.greedy_prefill_ab.as_ref() else {
        return ConfidenceAssessment {
            decision: ConfidenceDecision::CollectMore,
            paired_median_speedup: 0.0,
            relative_mad: f64::INFINITY,
            reason: "greedy-prefill telemetry missing".into(),
        };
    };
    if !confidence_correctness_gate(document) || experiment.schema != "smid.greedy-prefill-ab.v1" {
        return reject("unsupported schema or L1/L2 correctness gate failed".into());
    }
    if experiment.prompt_rows == 0
        || experiment.selected_rows == 0
        || experiment.selected_rows > experiment.prompt_rows
        || experiment.vocab_size == 0
    {
        return reject("invalid greedy-prefill row/vocabulary contract".into());
    }
    let expected_baseline_bytes = experiment
        .prompt_rows
        .checked_mul(experiment.vocab_size)
        .and_then(|values| values.checked_mul(std::mem::size_of::<f32>() as u64));
    let expected_indexed_bytes = experiment
        .selected_rows
        .checked_mul(std::mem::size_of::<f32>() as u64);
    if expected_baseline_bytes != Some(experiment.baseline_dtoh_bytes)
        || expected_indexed_bytes != Some(experiment.indexed_dtoh_bytes)
    {
        return reject("greedy-prefill device-to-host byte contract failed".into());
    }
    let Some((speedup, relative_mad)) = paired_timing_metrics(
        &experiment.logits_elapsed_ns,
        &experiment.indexed_elapsed_ns,
        experiment.measured_pairs,
    ) else {
        return reject("greedy-prefill paired sample count mismatch".into());
    };
    if experiment.measured_pairs < 5 || relative_mad > 0.10 {
        return ConfidenceAssessment {
            decision: ConfidenceDecision::CollectMore,
            paired_median_speedup: speedup,
            relative_mad,
            reason: format!(
                "greedy-prefill samples unstable/insufficient (n={}, relative MAD={relative_mad:.3})",
                experiment.measured_pairs
            ),
        };
    }
    if speedup >= min_speedup {
        ConfidenceAssessment {
            decision: ConfidenceDecision::Enable,
            paired_median_speedup: speedup,
            relative_mad,
            reason: format!(
                "indexed terminal-row ArgMax meets {min_speedup:.3}x gate and reduces D2H {}x",
                experiment.baseline_dtoh_bytes as f64 / experiment.indexed_dtoh_bytes.max(1) as f64
            ),
        }
    } else {
        ConfidenceAssessment {
            decision: ConfidenceDecision::KeepBaseline,
            paired_median_speedup: speedup,
            relative_mad,
            reason: format!("indexed ArgMax speedup is below {min_speedup:.3}x gate"),
        }
    }
}

const RUNTIME_POLICY_TOPOLOGIES: [&str; 6] = [
    "llama-mistral-standard-rope-attention",
    "qwen2-qkv-bias-rope-attention",
    "llama3-qkv-scaled-rope-attention",
    "qwen3-qkv-qk-rmsnorm-rope-attention",
    "gemma2-qkv-softcap-rope-attention",
    "gemma3-qkv-qk-rmsnorm-linear-rope-attention",
];
const RUNTIME_POLICY_BATCH_SIZES: [u32; 6] = [1, 2, 4, 8, 16, 32];

fn rejected_runtime_candidate(reason: impl Into<String>) -> smid_runtime::policy::PolicyCandidate {
    smid_runtime::policy::PolicyCandidate {
        decision: smid_runtime::policy::PolicyDecision::Reject,
        paired_median_speedup: 0.0,
        relative_mad: 0.0,
        reason: reason.into(),
    }
}

fn collect_more_runtime_candidate(
    reason: impl Into<String>,
) -> smid_runtime::policy::PolicyCandidate {
    smid_runtime::policy::PolicyCandidate {
        decision: smid_runtime::policy::PolicyDecision::CollectMore,
        paired_median_speedup: 0.0,
        relative_mad: 0.0,
        reason: reason.into(),
    }
}

fn decode_policy_candidate(
    document: &ConfidenceBatchDocument,
    topology: &str,
    batch_size: u32,
    min_speedup: f64,
) -> smid_runtime::policy::PolicyCandidate {
    if !confidence_correctness_gate(document) {
        return rejected_runtime_candidate("L1/L2 correctness gate failed");
    }
    let (experiment, failures) = if batch_size == 1 {
        (
            "decode-megakernel",
            document
                .megakernel_matrix_ab
                .as_ref()
                .map(|matrix| matrix.failures.as_slice())
                .unwrap_or_default(),
        )
    } else {
        (
            "batched-decode-megakernel",
            document
                .batched_megakernel_matrix_ab
                .as_ref()
                .map(|matrix| matrix.failures.as_slice())
                .unwrap_or_default(),
        )
    };
    let matching_failure = failures
        .iter()
        .chain(document.experiment_failures.iter())
        .find(|failure| {
            failure.experiment == experiment
                && failure
                    .topology
                    .as_deref()
                    .map_or(true, |failed_topology| failed_topology == topology)
                && failure
                    .batch_size
                    .map_or(true, |failed_batch| failed_batch == u64::from(batch_size))
        });
    if let Some(failure) = matching_failure {
        return rejected_runtime_candidate(confidence_failure_summary(failure));
    }
    if batch_size == 1 {
        let Some(case) = document.megakernel_matrix_ab.as_ref().and_then(|matrix| {
            matrix
                .cases
                .iter()
                .find(|case| case.topology.as_deref() == Some(topology))
        }) else {
            return collect_more_runtime_candidate(format!(
                "decode megakernel cell {topology}/batch-1 is missing"
            ));
        };
        return assess_megakernel_case(case, min_speedup).runtime_candidate();
    }
    let Some(case) = document
        .batched_megakernel_matrix_ab
        .as_ref()
        .and_then(|matrix| {
            matrix
                .cases
                .iter()
                .find(|case| case.topology == topology && case.batch_size == u64::from(batch_size))
        })
    else {
        return collect_more_runtime_candidate(format!(
            "decode megakernel cell {topology}/batch-{batch_size} is missing"
        ));
    };
    assess_batched_megakernel_case(case, min_speedup).runtime_candidate()
}

fn compile_runtime_policy(
    documents: &[ConfidenceBatchDocument],
    campaign: &str,
    required_skus: &[String],
    min_speedup: f64,
) -> Result<smid_runtime::policy::RuntimePolicy> {
    let mut latest = std::collections::BTreeMap::<String, &ConfidenceBatchDocument>::new();
    for document in documents {
        let Some(gpu_sku) = document.gpu_sku() else {
            continue;
        };
        if required_skus.is_empty() || required_skus.iter().any(|required| required == gpu_sku) {
            latest.entry(gpu_sku.to_owned()).or_insert(document);
        }
    }
    for required in required_skus {
        anyhow::ensure!(
            latest.contains_key(required),
            "cannot write runtime policy: no confidence document for required GPU SKU {required}"
        );
    }
    anyhow::ensure!(
        !latest.is_empty(),
        "cannot write runtime policy without GPU confidence documents"
    );

    let mut sources = Vec::with_capacity(latest.len());
    let mut skus = std::collections::BTreeMap::new();
    for (gpu_sku, document) in latest {
        anyhow::ensure!(
            !document.git_sha.trim().is_empty(),
            "cannot write runtime policy: confidence run {} has no source git SHA",
            document.run_id
        );
        let mut decode_megakernel = std::collections::BTreeMap::new();
        for topology in RUNTIME_POLICY_TOPOLOGIES {
            let batches = RUNTIME_POLICY_BATCH_SIZES
                .into_iter()
                .map(|batch_size| {
                    (
                        batch_size,
                        decode_policy_candidate(document, topology, batch_size, min_speedup),
                    )
                })
                .collect();
            decode_megakernel.insert(topology.to_owned(), batches);
        }
        sources.push(smid_runtime::policy::PolicySource {
            gpu_sku: gpu_sku.clone(),
            run_id: document.run_id.clone(),
            captured_at: document.captured_at.to_rfc3339(),
            git_sha: document.git_sha.clone(),
        });
        skus.insert(
            gpu_sku,
            smid_runtime::policy::GpuRuntimePolicy {
                decode_megakernel,
                exact_prefill_k32: assess_exact_prefill_document(document, min_speedup)
                    .runtime_candidate(),
                packed_bf16_gemv: assess_packed_bf16_gemv_document(document, min_speedup)
                    .runtime_candidate(),
                indexed_greedy_prefill: assess_greedy_prefill_document(document, min_speedup)
                    .runtime_candidate(),
                split_k_wmma: std::collections::BTreeMap::new(),
            },
        );
    }
    let policy = smid_runtime::policy::RuntimePolicy {
        schema: smid_runtime::policy::RUNTIME_POLICY_SCHEMA.into(),
        campaign: campaign.to_owned(),
        generated_at: chrono::Utc::now().to_rfc3339(),
        min_speedup,
        sources,
        skus,
    };
    policy
        .validate()
        .map_err(anyhow::Error::msg)
        .context("compiled runtime policy is invalid")?;
    Ok(policy)
}

fn read_smid_benchmark_row(path: &std::path::Path) -> Result<smid_bench::report::Row> {
    let bytes =
        std::fs::read(path).with_context(|| format!("read benchmark report {}", path.display()))?;
    let rows: Vec<smid_bench::report::Row> = serde_json::from_slice(&bytes)
        .with_context(|| format!("parse benchmark report {}", path.display()))?;
    rows.into_iter()
        .find(|row| row.stack == "smid")
        .with_context(|| {
            format!(
                "benchmark report {} has no measured smid row",
                path.display()
            )
        })
}

fn cmd_promote_split_k_policy(
    base_policy: PathBuf,
    output: PathBuf,
    gpu: String,
    batch_size: u32,
    factor: u32,
    baseline_report: PathBuf,
    candidate_reports: Vec<PathBuf>,
) -> Result<()> {
    anyhow::ensure!(batch_size > 0, "--batch-size must be positive");
    anyhow::ensure!(matches!(factor, 2 | 4 | 8), "--factor must be 2, 4, or 8");
    anyhow::ensure!(
        candidate_reports.len() >= 3,
        "split-K promotion requires at least three independent candidate reports"
    );
    let mut policy: smid_runtime::policy::RuntimePolicy = serde_json::from_slice(
        &std::fs::read(&base_policy)
            .with_context(|| format!("read base policy {}", base_policy.display()))?,
    )
    .with_context(|| format!("parse base policy {}", base_policy.display()))?;
    policy
        .validate()
        .map_err(anyhow::Error::msg)
        .context("base runtime policy is invalid")?;
    let baseline = read_smid_benchmark_row(&baseline_report)?;
    anyhow::ensure!(
        baseline.throughput_tok_s.is_finite() && baseline.throughput_tok_s > 0.0,
        "baseline throughput must be finite and positive"
    );
    let expected_workload = format!("throughput-batch-{batch_size}");
    let launch_marker = format!("split_k={factor}");
    let mut throughputs = Vec::with_capacity(candidate_reports.len());
    let mut sources = Vec::with_capacity(candidate_reports.len());
    let mut run_ids = std::collections::BTreeSet::new();
    for report_path in &candidate_reports {
        let row = read_smid_benchmark_row(report_path)?;
        anyhow::ensure!(
            row.throughput_tok_s.is_finite() && row.throughput_tok_s > 0.0,
            "candidate {} has invalid throughput",
            report_path.display()
        );
        anyhow::ensure!(
            row.mmlu_score + 0.1 >= baseline.mmlu_score,
            "candidate {} exceeds the 0.1-point MMLU drop ceiling",
            report_path.display()
        );
        let run_dir = report_path
            .parent()
            .with_context(|| format!("candidate {} has no run directory", report_path.display()))?;
        let telemetry_path = run_dir.join("telemetry.json");
        let telemetry: smid_storage::telemetry::TelemetryRecord = serde_json::from_slice(
            &std::fs::read(&telemetry_path)
                .with_context(|| format!("read {}", telemetry_path.display()))?,
        )
        .with_context(|| format!("parse {}", telemetry_path.display()))?;
        anyhow::ensure!(
            matches!(
                telemetry.outcome,
                smid_storage::telemetry::RunOutcome::Success
                    | smid_storage::telemetry::RunOutcome::Failed
            ) && !telemetry.preempted
                && telemetry.finished_at.is_some()
                && telemetry.acceptance_evaluated
                && telemetry.gpu_sku == gpu
                && telemetry.workload == expected_workload
                && telemetry.tags.iter().any(|tag| tag == &format!("perf:splitk{factor}")),
            "candidate run {} does not match the completed {gpu}/{expected_workload}/split-K={factor} contract",
            telemetry.run_id
        );
        anyhow::ensure!(
            run_ids.insert(telemetry.run_id.clone()),
            "candidate run {} was supplied more than once",
            telemetry.run_id
        );
        let launch_log_path = run_dir.join("logs/baselines/smid-bench-serve.stderr.log");
        let launch_log = std::fs::read_to_string(&launch_log_path)
            .with_context(|| format!("read launch log {}", launch_log_path.display()))?;
        anyhow::ensure!(
            launch_log.contains("split-K WMMA fused projection fired")
                && launch_log.contains(&launch_marker),
            "candidate run {} lacks a physical {launch_marker} launch",
            telemetry.run_id
        );
        let captured_at = telemetry
            .finished_at
            .context("successful candidate telemetry has no finish timestamp")?;
        throughputs.push(row.throughput_tok_s);
        sources.push(smid_runtime::policy::PolicySource {
            gpu_sku: gpu.clone(),
            run_id: telemetry.run_id,
            captured_at: captured_at.to_rfc3339(),
            git_sha: telemetry.smid_git_sha,
        });
    }
    let median = median_f64(&throughputs).context("candidate throughput median is invalid")?;
    let deviations = throughputs
        .iter()
        .map(|sample| (sample - median).abs())
        .collect::<Vec<_>>();
    let relative_mad = median_f64(&deviations).context("candidate MAD is invalid")? / median;
    let speedup = median / baseline.throughput_tok_s;
    anyhow::ensure!(
        relative_mad <= 0.05,
        "split-K evidence is unstable: relative MAD {relative_mad:.4} exceeds 0.05"
    );
    anyhow::ensure!(
        speedup >= policy.min_speedup,
        "split-K median speedup {speedup:.4}x misses policy gate {:.4}x",
        policy.min_speedup
    );
    let sku = policy
        .skus
        .get_mut(&gpu)
        .with_context(|| format!("base policy has no GPU SKU {gpu}"))?;
    sku.split_k_wmma.insert(
        batch_size,
        smid_runtime::policy::SplitKPolicyCandidate {
            factor,
            candidate: smid_runtime::policy::PolicyCandidate {
                decision: smid_runtime::policy::PolicyDecision::Enable,
                paired_median_speedup: speedup,
                relative_mad,
                reason: format!(
                    "{} independent L4 samples: median {median:.4} tok/s, {speedup:.4}x retained single-pass, relative MAD {relative_mad:.4}; physical split-K={factor} launches and MMLU ceiling passed",
                    throughputs.len()
                ),
            },
        },
    );
    for source in sources {
        if !policy
            .sources
            .iter()
            .any(|existing| existing.run_id == source.run_id)
        {
            policy.sources.push(source);
        }
    }
    policy.campaign = format!("{}+split-k-confidence", policy.campaign);
    policy.generated_at = chrono::Utc::now().to_rfc3339();
    policy
        .validate()
        .map_err(anyhow::Error::msg)
        .context("promoted runtime policy is invalid")?;
    std::fs::write(&output, serde_json::to_vec_pretty(&policy)?)
        .with_context(|| format!("write promoted policy {}", output.display()))?;
    println!(
        "Promoted {gpu} batch {batch_size} split-K={factor}: median={median:.4} tok/s speedup={speedup:.4}x relative_mad={relative_mad:.4} samples={}\nRuntime policy: {}",
        throughputs.len(),
        output.display()
    );
    Ok(())
}

async fn cmd_telemetry_confidence(
    last: usize,
    campaign: String,
    required_skus: Vec<String>,
    min_speedup: f64,
    enforce: bool,
    policy_output: Option<PathBuf>,
) -> Result<()> {
    anyhow::ensure!(last > 0, "--last must be positive");
    anyhow::ensure!(
        min_speedup.is_finite() && min_speedup > 0.0,
        "--min-speedup must be finite and positive"
    );
    use smid_storage::backend::ObjectStore;
    let storage = open_storage().await?;
    let keys = storage
        .list("runs/")
        .await?
        .into_iter()
        .filter(|key| key.ends_with("/confidence.json"))
        .collect::<Vec<_>>();
    let mut documents = Vec::new();
    let mut malformed = Vec::new();
    for key in keys {
        let Some(bytes) = storage.get(&key).await? else {
            continue;
        };
        match serde_json::from_slice::<ConfidenceBatchDocument>(&bytes) {
            Ok(document) if document.campaign == campaign => documents.push(document),
            Ok(_) => {}
            Err(error) => malformed.push(format!("{key}: {error}")),
        }
    }
    documents.sort_by_key(|document| std::cmp::Reverse(document.captured_at));
    documents.truncate(last);
    anyhow::ensure!(
        !documents.is_empty(),
        "no valid confidence results found for campaign '{campaign}'"
    );

    println!("# GPU confidence — {campaign}\n");
    println!(
        "| captured_at | run_id | gpu | megakernel | batched megakernel | exact K32 | packed BF16 GEMV | indexed prefill |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    let mut latest_megakernel_by_sku = std::collections::BTreeMap::new();
    let mut latest_batched_megakernel_by_sku = std::collections::BTreeMap::new();
    let mut latest_exact_prefill_by_sku = std::collections::BTreeMap::new();
    let mut latest_packed_bf16_gemv_by_sku = std::collections::BTreeMap::new();
    let mut latest_greedy_prefill_by_sku = std::collections::BTreeMap::new();
    let mut reasons = Vec::new();
    for document in &documents {
        let gpu_sku = document.gpu_sku().unwrap_or("unknown");
        let megakernel = assess_confidence_document(document, min_speedup);
        let batched_megakernel = assess_batched_megakernel_document(document, min_speedup);
        let exact_prefill = assess_exact_prefill_document(document, min_speedup);
        let packed_bf16_gemv = assess_packed_bf16_gemv_document(document, min_speedup);
        let greedy_prefill = assess_greedy_prefill_document(document, min_speedup);
        println!(
            "| {} | {} | {} | {:.4}x {} | {:.4}x {} | {:.4}x {} | {:.4}x {} | {:.4}x {} |",
            document.captured_at.to_rfc3339(),
            document.run_id,
            gpu_sku,
            megakernel.paired_median_speedup,
            megakernel.decision.label(),
            batched_megakernel.paired_median_speedup,
            batched_megakernel.decision.label(),
            exact_prefill.paired_median_speedup,
            exact_prefill.decision.label(),
            packed_bf16_gemv.paired_median_speedup,
            packed_bf16_gemv.decision.label(),
            greedy_prefill.paired_median_speedup,
            greedy_prefill.decision.label(),
        );
        reasons.push(format!(
            "{} megakernel (rel MAD {:.3}): {}",
            document.run_id, megakernel.relative_mad, megakernel.reason
        ));
        reasons.push(format!(
            "{} batched-megakernel (max rel MAD {:.3}): {}",
            document.run_id, batched_megakernel.relative_mad, batched_megakernel.reason
        ));
        reasons.push(format!(
            "{} exact-prefill (max rel MAD {:.3}): {}",
            document.run_id, exact_prefill.relative_mad, exact_prefill.reason
        ));
        reasons.push(format!(
            "{} packed-bf16-gemv (max rel MAD {:.3}): {}",
            document.run_id, packed_bf16_gemv.relative_mad, packed_bf16_gemv.reason
        ));
        reasons.push(format!(
            "{} greedy-prefill (rel MAD {:.3}): {}",
            document.run_id, greedy_prefill.relative_mad, greedy_prefill.reason
        ));
        latest_megakernel_by_sku
            .entry(gpu_sku.to_owned())
            .or_insert(megakernel.decision);
        latest_batched_megakernel_by_sku
            .entry(gpu_sku.to_owned())
            .or_insert(batched_megakernel.decision);
        latest_exact_prefill_by_sku
            .entry(gpu_sku.to_owned())
            .or_insert(exact_prefill.decision);
        latest_packed_bf16_gemv_by_sku
            .entry(gpu_sku.to_owned())
            .or_insert(packed_bf16_gemv.decision);
        latest_greedy_prefill_by_sku
            .entry(gpu_sku.to_owned())
            .or_insert(greedy_prefill.decision);
    }
    println!();
    for reason in reasons {
        println!("- {reason}");
    }
    if !malformed.is_empty() {
        eprintln!(
            "warning: ignored {} malformed confidence document(s)",
            malformed.len()
        );
        for error in malformed.iter().take(5) {
            eprintln!("  {error}");
        }
    }

    let required_skus = if required_skus.is_empty() {
        latest_megakernel_by_sku.keys().cloned().collect::<Vec<_>>()
    } else {
        required_skus
    };
    let missing = required_skus
        .iter()
        .filter(|sku| {
            !latest_megakernel_by_sku.contains_key(*sku)
                || !latest_batched_megakernel_by_sku.contains_key(*sku)
                || !latest_exact_prefill_by_sku.contains_key(*sku)
                || !latest_packed_bf16_gemv_by_sku.contains_key(*sku)
                || !latest_greedy_prefill_by_sku.contains_key(*sku)
        })
        .cloned()
        .collect::<Vec<_>>();
    let non_enable = required_skus
        .iter()
        .flat_map(|sku| {
            [
                ("megakernel", latest_megakernel_by_sku.get(sku)),
                ("exact-k32", latest_exact_prefill_by_sku.get(sku)),
                ("packed-bf16-gemv", latest_packed_bf16_gemv_by_sku.get(sku)),
                ("indexed-prefill", latest_greedy_prefill_by_sku.get(sku)),
            ]
            .into_iter()
            .filter_map(move |(experiment, decision)| {
                decision
                    .filter(|decision| **decision != ConfidenceDecision::Enable)
                    .map(|decision| format!("{sku}/{experiment}={}", decision.label()))
            })
        })
        .collect::<Vec<_>>();
    let invalid_batched_policy = required_skus
        .iter()
        .filter_map(|sku| {
            latest_batched_megakernel_by_sku
                .get(sku)
                .filter(|decision| {
                    matches!(
                        decision,
                        ConfidenceDecision::CollectMore | ConfidenceDecision::Reject
                    )
                })
                .map(|decision| format!("{sku}/batched-megakernel={}", decision.label()))
        })
        .collect::<Vec<_>>();
    let all_batched_enable = required_skus
        .iter()
        .all(|sku| latest_batched_megakernel_by_sku.get(sku) == Some(&ConfidenceDecision::Enable));
    let overall = if !missing.is_empty() {
        "incomplete"
    } else if non_enable.is_empty() && invalid_batched_policy.is_empty() && all_batched_enable {
        "enable-on-required-skus"
    } else if non_enable.is_empty() && invalid_batched_policy.is_empty() {
        "batch-policy-ready"
    } else {
        "keep-default-off"
    };
    println!(
        "\nOverall: {overall} (required SKUs: {})",
        required_skus.join(", ")
    );
    if !missing.is_empty() {
        println!("Missing: {}", missing.join(", "));
    }
    if !non_enable.is_empty() {
        println!("Non-enable decisions: {}", non_enable.join(", "));
    }
    if !invalid_batched_policy.is_empty() {
        println!(
            "Invalid batched policies: {}",
            invalid_batched_policy.join(", ")
        );
    }
    if let Some(path) = policy_output {
        let policy = compile_runtime_policy(&documents, &campaign, &required_skus, min_speedup)?;
        let bytes = serde_json::to_vec_pretty(&policy)?;
        std::fs::write(&path, bytes)
            .with_context(|| format!("write runtime policy {}", path.display()))?;
        println!("Runtime policy: {}", path.display());
    }
    if enforce {
        anyhow::ensure!(
            missing.is_empty() && non_enable.is_empty() && invalid_batched_policy.is_empty(),
            "GPU confidence gate failed: overall={overall}"
        );
    }
    Ok(())
}

async fn cmd_replay(
    reproducer_path: PathBuf,
    weights_path: Option<PathBuf>,
    atol: f64,
    rtol: f64,
) -> Result<()> {
    use base64::{engine::general_purpose::STANDARD as B64, Engine as _};

    let bytes = std::fs::read(&reproducer_path)?;
    let repro: smid_storage::Reproducer = serde_json::from_slice(&bytes)?;

    println!("# Replay {}", reproducer_path.display());
    println!("- op: {}", repro.op_kind);
    println!("- shape: {:?}", repro.shape);
    println!("- dtypes: {:?}", repro.dtypes);
    if let Some(h) = &repro.weight_hash {
        println!("- weight_hash: {h}");
    }
    println!("- input_hash:  {}", repro.input_hash);

    let input_bytes = match (&repro.input_bytes_b64, repro.input_object_keys.first()) {
        (Some(b64), _) => B64
            .decode(b64.as_bytes())
            .map_err(|e| anyhow::anyhow!("decode input_bytes_b64: {e}"))?,
        (None, Some(_key)) => anyhow::bail!(
            "reproducer references object-store inputs, but offline replay does not fetch them yet"
        ),
        (None, None) => anyhow::bail!("reproducer has no inputs to replay"),
    };

    let actual_input_hash = blake3::hash(&input_bytes).to_hex().to_string();
    if actual_input_hash != repro.input_hash {
        tracing::warn!(
            "input_hash mismatch: expected {} got {}",
            repro.input_hash,
            actual_input_hash
        );
    }

    let weight_bytes = match weights_path.as_ref() {
        Some(p) => std::fs::read(p)?,
        None => {
            // Synthesise zero weights of the right shape so the replay
            // can at least exercise the op shape end-to-end. Useful for
            // a crash repro; for accuracy repro, pass --weights.
            tracing::warn!(
                "no --weights provided; synthesising zeros (replay will not validate numerics)"
            );
            match repro.op_kind.as_str() {
                "MatMul" => {
                    let k = repro.shape[2] as usize;
                    let n = repro.shape[1] as usize;
                    vec![0u8; k * n * 4]
                }
                _ => Vec::new(),
            }
        }
    };

    match repro.op_kind.as_str() {
        "MatMul" => {
            let m = repro.shape[0] as usize;
            let n = repro.shape[1] as usize;
            let k = repro.shape[2] as usize;
            let a: Vec<f32> = input_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let w: Vec<f32> = weight_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            if a.len() != m * k {
                anyhow::bail!("input length {} ≠ m·k = {}·{} = {}", a.len(), m, k, m * k);
            }
            if w.len() != k * n && !w.is_empty() {
                anyhow::bail!("weight length {} ≠ k·n = {}·{} = {}", w.len(), k, n, k * n);
            }
            let reference = smid_component_tests::reference::matmul_f32(&a, &w, m, n, k);
            // Run smid through the engine to compare.
            let case = smid_component_tests::l1::KernelCase::matmul_f32(m, n, k, 0);
            let mut engine = smid_runtime::engine::Engine::compile_cpu_fallback(&case.module)?;
            engine.weights.insert("W".into(), w.clone());
            let mut inputs = std::collections::HashMap::new();
            inputs.insert(smid_ir::TensorId(0), a.clone());
            let smid_out = engine.run_module(&inputs)?;

            let compare =
                smid_component_tests::reference::compare(&smid_out, &reference, rtol, atol);
            println!(
                "- compare: max_abs={:.3e} max_rel={:.3e} → {}",
                compare.max_abs_error,
                compare.max_rel_error,
                if compare.passed { "PASS" } else { "FAIL" }
            );
            if !compare.passed {
                println!("- first {} mismatches:", compare.mismatched_samples.len());
                for s in &compare.mismatched_samples {
                    println!(
                        "  idx={} smid={:.6} ref={:.6} abs={:.3e} rel={:.3e}",
                        s.index, s.smid, s.reference, s.abs_diff, s.rel_diff
                    );
                }
            }
        }
        other => {
            anyhow::bail!("replay does not yet support op kind {other}");
        }
    }

    Ok(())
}

/// The smid git sha at orchestrate time. The published smid binary is
/// built from this same commit (the dev loop builds then orchestrates),
/// so this is the right correlation key for `smid telemetry triage` —
/// which commit produced a given run. Falls back to `"unknown"` if git
/// is unavailable or the cwd isn't a repo; never panics.
fn current_smid_git_sha() -> String {
    match std::process::Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
    {
        Ok(out) if out.status.success() => String::from_utf8_lossy(&out.stdout).trim().to_string(),
        _ => "unknown".to_string(),
    }
}

fn runtime_env_with_git_sha(runtime_env: &[String], smid_git_sha: &str) -> Vec<String> {
    let mut resolved: Vec<String> = runtime_env
        .iter()
        .filter(|entry| {
            !entry.starts_with("SMID_GIT_SHA=")
                && !entry.starts_with("SMID_RUNTIME_POLICY=")
                && !entry.starts_with("SMID_GPU_SKU=")
        })
        .cloned()
        .collect();
    // The typed campaign field is authoritative. Do not permit an unvalidated
    // runtime_env entry to make remote telemetry disagree with the
    // orchestrator's immutable job identity.
    resolved.push(format!("SMID_GIT_SHA={smid_git_sha}"));
    resolved
}

/// Quote one opaque CLI value for the generated POSIX shell command.
fn shell_single_quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\"'\"'"))
}

struct OrchestrateFilters {
    layers: Vec<String>,
    only_tags: Vec<String>,
    excluded_offer_ids: Vec<i64>,
}

fn merge_excluded_offer_ids(
    campaign_ids: &[i64],
    cli_ids: impl IntoIterator<Item = i64>,
) -> std::collections::HashSet<i64> {
    campaign_ids.iter().copied().chain(cli_ids).collect()
}

fn campaign_job_passed(outcome: smid_orchestrate::JobOutcome) -> bool {
    matches!(
        outcome,
        smid_orchestrate::JobOutcome::Success | smid_orchestrate::JobOutcome::DedupHit
    )
}

#[cfg(test)]
mod orchestrate_offer_exclusion_tests {
    use super::{campaign_job_passed, merge_excluded_offer_ids};

    #[test]
    fn campaign_and_cli_offer_exclusions_are_unioned_and_deduplicated() {
        let merged = merge_excluded_offer_ids(&[46906142, 45699395], [46906142, 47000000]);
        assert_eq!(merged.len(), 3);
        assert!(merged.contains(&46906142));
        assert!(merged.contains(&45699395));
        assert!(merged.contains(&47000000));
    }

    #[test]
    fn successful_and_cached_jobs_both_pass_campaign_aggregation() {
        assert!(campaign_job_passed(smid_orchestrate::JobOutcome::Success));
        assert!(campaign_job_passed(smid_orchestrate::JobOutcome::DedupHit));
        assert!(!campaign_job_passed(
            smid_orchestrate::JobOutcome::Preempted
        ));
        assert!(!campaign_job_passed(smid_orchestrate::JobOutcome::Failed));
    }
}

async fn cmd_orchestrate(
    campaign_path: PathBuf,
    dry_run: bool,
    preflight: bool,
    confirm_spend: bool,
    binary_key_override: Option<String>,
    filters: OrchestrateFilters,
) -> Result<()> {
    let OrchestrateFilters {
        layers: layers_filter,
        only_tags,
        excluded_offer_ids,
    } = filters;
    let yaml = std::fs::read_to_string(&campaign_path)?;
    let campaign = smid_orchestrate::Campaign::from_yaml(&yaml)?;
    let mut jobs = campaign.jobs();
    let ceilings = campaign.ceilings();

    let parsed_layers: Vec<smid_orchestrate::TestLayer> = layers_filter
        .iter()
        .filter_map(|s| smid_orchestrate::TestLayer::parse(s))
        .collect();
    let original_jobs = jobs.len();
    if !parsed_layers.is_empty() {
        jobs.retain(|j| parsed_layers.contains(&j.layer));
    }
    if !only_tags.is_empty() {
        jobs.retain(|j| j.matches_tags(&only_tags));
    }
    if jobs.is_empty() {
        anyhow::bail!("campaign filters selected zero jobs; refusing an empty live plan");
    }

    println!("# Campaign: {}", campaign.name);
    println!("- region: {}", campaign.region);
    println!(
        "- ceilings: ${:.2}/job, ${:.2}/session",
        ceilings.per_job_usd, ceilings.per_session_usd
    );
    println!("- idle timeout: {}s", campaign.idle_timeout_s);
    println!("- max wall/job: {}s", campaign.max_wall_s);
    println!(
        "- persistent volume: {}",
        campaign.volume_id.as_deref().unwrap_or("none")
    );
    println!(
        "- instance market: {}",
        if campaign.allow_on_demand {
            "on-demand"
        } else {
            "bid/spot"
        }
    );
    if !parsed_layers.is_empty() {
        println!(
            "- layer filter: {}",
            parsed_layers
                .iter()
                .map(|l| format!("{l:?}"))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    if !only_tags.is_empty() {
        println!("- only-tags: {}", only_tags.join(", "));
    }
    let excluded_offer_ids =
        merge_excluded_offer_ids(&campaign.excluded_offer_ids, excluded_offer_ids);
    if !excluded_offer_ids.is_empty() {
        let mut ids: Vec<_> = excluded_offer_ids.iter().copied().collect();
        ids.sort_unstable();
        println!(
            "- excluded Vast offers: {}",
            ids.iter()
                .map(i64::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    println!(
        "- planned jobs: {} (of {} after filter)",
        jobs.len(),
        original_jobs
    );
    for (i, j) in jobs.iter().enumerate() {
        let tag_str = if j.tags.is_empty() {
            String::new()
        } else {
            format!(" tags=[{}]", j.tags.join(", "))
        };
        let gate_str = j
            .acceptance
            .as_ref()
            .map(|gate| format!(" gates=[{}]", benchmark_acceptance_summary(gate)))
            .unwrap_or_default();
        println!(
            "  [{:02}] layer={:?} sample={} model={} gpu={} workload={}{}{}",
            i + 1,
            j.layer,
            j.sample_index + 1,
            j.model,
            j.gpu_sku,
            j.workload,
            tag_str,
            gate_str,
        );
    }

    if dry_run {
        println!("\n(dry-run): not provisioning any instances.");
        return Ok(());
    }
    if !preflight && !confirm_spend {
        println!(
            "\n(no --confirm-spend): refusing to provision. Re-run with --confirm-spend to start GPU instances under the printed ceilings."
        );
        return Ok(());
    }

    // --- live provisioning path -------------------------------------
    use vastai_client::VastAiClient;
    let vastai_key = std::env::var("VASTAI_API_KEY").context("VASTAI_API_KEY not set")?;
    // Endpoint/region are consumed by `S3ObjectStore::from_smid_env_with_bucket`
    // via process env; fail fast here so missing vars never reach provision.
    let _s3_endpoint =
        std::env::var("SMID_STORAGE_ENDPOINT").context("SMID_STORAGE_ENDPOINT not set")?;
    let env_s3_bucket =
        std::env::var("SMID_STORAGE_BUCKET").context("SMID_STORAGE_BUCKET not set")?;
    let s3_bucket = campaign.bucket.clone().unwrap_or(env_s3_bucket);
    let _s3_region = std::env::var("SMID_STORAGE_REGION").context("SMID_STORAGE_REGION not set")?;

    // `campaign.bucket` is an actual storage selector, not a telemetry-only
    // label. Construct the client against that bucket so a credential copied
    // from another project cannot silently send run markers to the wrong
    // namespace.
    let storage = smid_storage::S3ObjectStore::from_smid_env_with_bucket(Some(&s3_bucket)).await?;
    let coordinator = vastai_provider::RunCoordinator::new();

    let smid_binary_key = binary_key_override
        .or_else(|| campaign.smid_binary_key.clone())
        .ok_or_else(|| anyhow::anyhow!(
            "no smid binary key: pass `--binary-key <KEY>` or set `smid_binary_key:` in the campaign yaml. \
             Run `smid storage upload-binary --binary <path>` to publish a binary first."
        ))?;
    let model_required = jobs.iter().any(|job| {
        matches!(
            job.layer,
            smid_orchestrate::TestLayer::L3 | smid_orchestrate::TestLayer::L4
        )
    });
    let mut smid_model_keys: Vec<String> = if model_required {
        jobs.iter()
            .map(|job| {
                campaign
                    .model_key_for(&job.model)
                    .map(str::to_owned)
                    .with_context(|| {
                        format!(
                            "L3/L4 campaign has no compiled model artifact for '{}'",
                            job.model
                        )
                    })
            })
            .collect::<Result<_>>()?
    } else {
        Vec::new()
    };
    smid_model_keys.sort();
    smid_model_keys.dedup();
    let mut runtime_policy_keys = jobs
        .iter()
        .filter_map(|job| campaign.runtime_policy_key_for(&job.gpu_sku))
        .map(str::to_owned)
        .collect::<Vec<_>>();
    runtime_policy_keys.sort();
    runtime_policy_keys.dedup();
    let smid_binary_hash =
        preflight_campaign_artifacts(&storage, &smid_binary_key, &smid_model_keys, model_required)
            .await?;
    preflight_runtime_policy_artifacts(&storage, &runtime_policy_keys).await?;

    let container_image = campaign
        .container_image
        .clone()
        .unwrap_or_else(|| "python:3.11-slim".into());

    let bid_ceiling = jobs
        .iter()
        .map(|j| j.max_cost_usd)
        .fold(0.0_f64, f64::max)
        .max(0.30);
    let vastai_client = VastAiClient::new(vastai_key);
    if preflight {
        println!(
            "\n- storage: bucket={} binary=present model_artifacts={} runtime_policies={}",
            s3_bucket,
            smid_model_keys.len(),
            runtime_policy_keys.len(),
        );
        preflight_vast_campaign(
            &vastai_client,
            &jobs,
            &container_image,
            bid_ceiling,
            campaign.volume_id.as_deref(),
            ceilings.per_session_usd,
            &excluded_offer_ids,
        )
        .await?;
        println!("\n(preflight): PASS — read-only checks complete; no instance provisioned.");
        return Ok(());
    }

    let smid_git_sha = campaign
        .smid_git_sha
        .clone()
        .unwrap_or_else(current_smid_git_sha);
    let requested_tags = only_tags.clone();
    let mut execution_runtime_env = campaign.runtime_env.clone();
    if !requested_tags.is_empty() {
        execution_runtime_env.push(format!("SMID_ONLY_TAGS={}", requested_tags.join(",")));
    }
    let factory = {
        let campaign_name = campaign.name.clone();
        let runtime_env = runtime_env_with_git_sha(&execution_runtime_env, &smid_git_sha);
        let requested_tags = requested_tags.clone();
        let persistent = campaign.volume_id.is_some();
        std::sync::Arc::new(move |ctx: &vastai_provider::JobContext| -> Result<String> {
            let raw = orchestrate_onstart_script(
                OnstartStorage { persistent },
                &campaign_name,
                &runtime_env,
                &requested_tags,
                ctx,
            );
            Ok(raw)
        })
    };

    let provider = std::sync::Arc::new(vastai_provider::VastAiProvider::new(
        vastai_client,
        bid_ceiling,
        factory,
        coordinator.clone(),
        excluded_offer_ids,
    ));

    let config = smid_orchestrate::orchestrator::OrchestratorConfig {
        ceilings,
        container_image: container_image.clone(),
        max_dollars_per_hour: bid_ceiling,
        volume_id: campaign.volume_id.clone(),
    };
    let mut orchestrator = smid_orchestrate::orchestrator::Orchestrator::new(
        storage.clone(),
        provider.clone(),
        config,
    );

    let total = jobs.len();
    let mut succeeded = 0usize;
    let mut failed = 0usize;
    let mut total_spend = 0.0f64;
    // One artifact-source git SHA for all jobs in this invocation. A live
    // campaign pins it next to the content-addressed binary; ad-hoc campaigns
    // fall back to the control-plane checkout for backward compatibility.
    for (i, job) in jobs.iter().enumerate() {
        use smid_storage::backend::ObjectStore;
        let run_id = uuid::Uuid::new_v4().to_string();
        // Mint a presigned URL for the smid binary, scoped to this job's
        // run_id-token-based identity. 30-min TTL is enough for image
        // pull + binary download + test run on typical spot hosts.
        let binary_url = storage
            .presigned_url(&smid_binary_key, std::time::Duration::from_secs(1800))
            .await
            .with_context(|| format!("presign {smid_binary_key}"))?;
        let model_key = campaign
            .model_key_for(&job.model)
            .unwrap_or_default()
            .to_string();
        let runtime_policy_key = campaign
            .runtime_policy_key_for(&job.gpu_sku)
            .unwrap_or_default()
            .to_owned();
        // Large model GETs need a long TTL; resume retries may span the warm-up.
        let model_url = if model_key.is_empty() {
            String::new()
        } else {
            storage
                .presigned_url(&model_key, std::time::Duration::from_secs(7200))
                .await
                .with_context(|| format!("presign model {model_key}"))?
        };
        let runtime_policy_url = if runtime_policy_key.is_empty() {
            String::new()
        } else {
            storage
                .presigned_url(&runtime_policy_key, std::time::Duration::from_secs(1800))
                .await
                .with_context(|| format!("presign policy {runtime_policy_key}"))?
        };

        let started_put_url = storage
            .presigned_put_url(
                &format!("runs/{run_id}/.STARTED"),
                std::time::Duration::from_secs(1800),
            )
            .await
            .with_context(|| format!("presign-put .STARTED for {run_id}"))?;
        let onstart_log_put_url = storage
            .presigned_put_url(
                &format!("runs/{run_id}/logs/onstart.log"),
                std::time::Duration::from_secs(7200),
            )
            .await
            .with_context(|| format!("presign-put onstart.log for {run_id}"))?;
        let serve_log_put_url = storage
            .presigned_put_url(
                &format!("runs/{run_id}/logs/serve.log"),
                std::time::Duration::from_secs(7200),
            )
            .await
            .with_context(|| format!("presign-put serve.log for {run_id}"))?;
        let benchmark_put_url = storage
            .presigned_put_url(
                &format!("runs/{run_id}/benchmark.json"),
                std::time::Duration::from_secs(7200),
            )
            .await
            .with_context(|| format!("presign-put benchmark.json for {run_id}"))?;
        let ok_key = format!("runs/{run_id}/.OK");
        let fail_key = format!("runs/{run_id}/.FAIL");
        let ok_put_url = storage
            .presigned_put_url(&ok_key, std::time::Duration::from_secs(7200))
            .await
            .with_context(|| format!("presign-put .OK for {run_id}"))?;
        let fail_put_url = storage
            .presigned_put_url(&fail_key, std::time::Duration::from_secs(7200))
            .await
            .with_context(|| format!("presign-put .FAIL for {run_id}"))?;

        coordinator.begin(vastai_provider::JobContext {
            run_id: run_id.clone(),
            layer: job.layer,
            workload: job.workload.clone(),
            gpu_sku: job.gpu_sku.clone(),
            model_id: job.model.clone(),
            min_smid_mmlu: job
                .acceptance
                .as_ref()
                .and_then(|acceptance| acceptance.min_mmlu),
            binary_url,
            started_put_url,
            model_key: model_key.clone(),
            model_url,
            runtime_policy_key: runtime_policy_key.clone(),
            runtime_policy_url,
            onstart_log_put_url,
            serve_log_put_url,
            benchmark_put_url,
            ok_put_url,
            fail_put_url,
            ok_key,
            fail_key,
            instance_id: None,
        });

        let identity = smid_orchestrate::orchestrator::JobIdentity {
            smid_binary_hash,
            execution_spec_hash: campaign_execution_spec_hash(
                job,
                (!model_key.is_empty()).then_some(model_key.as_str()),
                (!runtime_policy_key.is_empty()).then_some(runtime_policy_key.as_str()),
                &container_image,
                &execution_runtime_env,
            )?,
            smid_git_sha: smid_git_sha.clone(),
        };
        println!(
            "\n# [{}/{}] {} layer={:?} gpu={} workload={} run_id={}",
            i + 1,
            total,
            job.model,
            job.layer,
            job.gpu_sku,
            job.workload,
            run_id,
        );
        // Per-job poll budget. `job.max_wall_s` is already clamped to the
        // layer's wall cap by `Campaign::jobs()` (campaign.rs), so L3 gets
        // ~1500s and L4 gets its full 3600s. The old `campaign.max_wall_s
        // .min(1500)` clamped *every* layer to 1500s and killed long L4
        // runs (15 GB model pull + 3 baseline container pulls + JIT + bench)
        // before they could finish.
        let runner = orchestrate_smoke::OrchestrateRunner {
            storage: storage.clone(),
            coordinator: coordinator.clone(),
            poll_interval: std::time::Duration::from_secs(5),
            max_wait: std::time::Duration::from_secs(job.max_wall_s),
            // Pass the provider so the runner can poll the instance's
            // `cur_state` and bail early if vast.ai reports the host
            // as `offline`/`exited`/`stopped` for >30s. Without this,
            // a dead host wastes the full `max_wait` (65 min for L4)
            // on object store polls for .OK/.FAIL that will never come — the
            // failure mode behind L4 runs #16 (ccc9dc0e) and #17
            // (1be54141) on 2026-06-29.
            dead_host: Some(provider.clone()),
            dead_host_grace: std::time::Duration::from_secs(30),
            // The first onstart action writes a presigned-PUT beacon before
            // apt, model fetch, or benchmark setup. Five minutes without it
            // means the rented container never began; fail fast instead of
            // burning the full one-hour L4 wall on a broken host.
            startup_grace: Some(std::time::Duration::from_secs(300)),
        };
        match orchestrator
            .run_job(run_id.clone(), job, &identity, &runner)
            .await
        {
            Ok(report) => {
                total_spend += report.spend_usd;
                if campaign_job_passed(report.outcome) {
                    succeeded += 1;
                } else {
                    failed += 1;
                }
                println!(
                    "  → {:?} spend=${:.4} run={} instance={} offer={}",
                    report.outcome,
                    report.spend_usd,
                    report.run_id,
                    report.instance_id.as_deref().unwrap_or("<none>"),
                    report.provider_offer_id.as_deref().unwrap_or("<none>"),
                );
                if let Some(reason) = report.failure_reason.as_deref() {
                    println!("    failure_reason: {reason}");
                }
                // Append a per-run summary to the local `progress/runs/`
                // journal when a progress dir is configured (opt-in via
                // `progress/` or `SMID_PROGRESS_DIR`). No-op otherwise,
                // so campaigns without a local journal are unaffected.
                if let Err(e) =
                    smid_orchestrate::progress::write_local_progress(&report, i + 1, total)
                {
                    tracing::warn!("progress: write_local_progress failed: {e:#}");
                }
            }
            Err(e) => {
                failed += 1;
                tracing::error!("orchestrator run_job failed: {e:#}");
                println!("  → error: {e:#}");
            }
        }
    }

    println!(
        "\n# Summary: {succeeded} succeeded, {failed} failed, total spend ${:.4}",
        total_spend
    );
    if failed > 0 {
        anyhow::bail!("{failed} job(s) failed");
    }
    Ok(())
}

/// Real onstart: curl the smid binary by presigned URL, run the
/// per-layer test command, write `runs/<run_id>/.OK` on success or
/// `runs/<run_id>/.FAIL` (with `runs/<run_id>/logs/onstart.log`) on
/// failure. The host-side `OrchestrateRunner` polls both keys.
struct OnstartStorage {
    persistent: bool,
}

fn orchestrate_onstart_script(
    storage: OnstartStorage,
    campaign: &str,
    runtime_env: &[String],
    only_tags: &[String],
    ctx: &vastai_provider::JobContext,
) -> String {
    use smid_orchestrate::TestLayer;
    let OnstartStorage { persistent } = storage;
    let cache_key = blake3::hash(ctx.model_key.as_bytes()).to_hex();
    let model_path = if persistent {
        format!("/workspace/persistent/smid_cache/models/{cache_key}.smid")
    } else {
        "/tmp/model.smid".into()
    };
    let vllm_venv = if persistent {
        "/workspace/persistent/toolkit/vllm-0.25.1"
    } else {
        "/opt/vllm-venv"
    };
    let runtime_policy_path = "/tmp/smid-runtime-policy.json";
    let runtime_policy_fetch = if ctx.runtime_policy_url.is_empty() {
        String::new()
    } else {
        format!(
            "echo \"[$(date -u +%FT%TZ)] fetching runtime policy for {}\"\n\
             rm -f {runtime_policy_path}.partial\n\
             if ! curl -fL --retry 5 --retry-delay 2 --connect-timeout 30 --max-time 120 \
               -o {runtime_policy_path}.partial \"{}\"; then\n\
               echo \"[FATAL] runtime policy fetch failed for {}\" >&2\n\
               exit 73\n\
             fi\n\
             if [ ! -s {runtime_policy_path}.partial ]; then\n\
               echo \"[FATAL] runtime policy fetch produced an empty artifact\" >&2\n\
               exit 74\n\
             fi\n\
             mv {runtime_policy_path}.partial {runtime_policy_path}\n",
            ctx.gpu_sku, ctx.runtime_policy_url, ctx.runtime_policy_key,
        )
    };
    let runtime_policy_exports = if ctx.runtime_policy_url.is_empty() {
        String::new()
    } else {
        format!(
            "export SMID_RUNTIME_POLICY={runtime_policy_path};\nexport SMID_GPU_SKU={};\n",
            shell_single_quote(&ctx.gpu_sku),
        )
    };
    let min_smid_mmlu_arg = ctx
        .min_smid_mmlu
        .map(|floor| format!(" --min-smid-mmlu {floor}"))
        .unwrap_or_default();
    let persistent_prelude = if persistent {
        "mkdir -p /workspace/persistent/hf_cache /workspace/persistent/toolkit \
         /workspace/persistent/smid_cache/models\n\
         export HF_HOME=/workspace/persistent/hf_cache\n\
         export HUGGINGFACE_HUB_CACHE=/workspace/persistent/hf_cache/hub\n"
    } else {
        ""
    };
    // Typed per-SKU policy fields are authoritative even if this helper is
    // called directly instead of through `runtime_env_with_git_sha`.
    let runtime_env = runtime_env
        .iter()
        .map(String::as_str)
        .filter(|entry| {
            !entry.starts_with("SMID_RUNTIME_POLICY=") && !entry.starts_with("SMID_GPU_SKU=")
        })
        .collect::<Vec<_>>();
    // Bash `export` block emitted just before the layer command.
    // Empty when the campaign sets no `runtime_env:` field. Used for
    // runtime toggles like `SMID_BF16_MATMUL=1` that the engine reads
    // when it builds the CUDA dispatch table.
    let runtime_env_exports: String = if runtime_env.is_empty() {
        String::new()
    } else {
        let mut s = String::new();
        for kv in &runtime_env {
            s.push_str("export ");
            s.push_str(kv);
            s.push_str(";\n");
        }
        s.push_str("echo \"runtime_env applied: ");
        s.push_str(&runtime_env.join(" "));
        s.push_str("\";\n");
        s
    };
    let only_tag_args = only_tags
        .iter()
        .map(|tag| format!(" --only-tag {}", shell_single_quote(tag)))
        .collect::<String>();
    let layer_cmd = match ctx.layer {
        TestLayer::L0 => "/usr/local/bin/smid component-tests smoke".into(),
        TestLayer::L1 => format!(
            "/usr/local/bin/smid component-tests kernels --upload-on-failure --run-id \"$SMID_RUN_ID\"{only_tag_args}"
        ),
        TestLayer::L2 if ctx.workload == "component-tests-confidence" => {
            "/usr/local/bin/smid component-tests confidence --upload --run-id \"$SMID_RUN_ID\" --output /tmp/smid-confidence.json".into()
        }
        TestLayer::L2 => "/usr/local/bin/smid component-tests fingerprint --upload-on-failure --run-id \"$SMID_RUN_ID\"".into(),
        TestLayer::L3 => {
            // L3 = serve + probe. Starts the runtime as a background
            // server bound to localhost, polls /health until up, hits
            // /v1/chat/completions to confirm the full request path
            // works on a real GPU box. The model.smid file was curled
            // into the content-addressed model cache by the prelude.
            "nohup /usr/local/bin/smid serve --binary __SMID_MODEL_PATH__ --addr 127.0.0.1:18080 \
              > /var/log/smid-serve.log 2>&1 & \
             SERVE_PID=$!; \
             echo \"L3: serve pid=$SERVE_PID, waiting for /health (up to __SMID_HEALTH_TIMEOUT_S__s)\"; \
             for i in $(seq 1 __SMID_HEALTH_TIMEOUT_S__); do \
               if curl -fsS --max-time 2 http://127.0.0.1:18080/health >/dev/null 2>&1; then \
                 echo \"L3: /health up after ${i}s\"; break; \
               fi; \
               if ! kill -0 \"$SERVE_PID\" 2>/dev/null; then \
                 echo \"L3: serve process exited before /health at ${i}s\"; break; \
               fi; \
               if [ $((i % 60)) -eq 0 ]; then \
                 echo \"L3: still compiling/loading after ${i}s; latest serve log:\"; \
                 tail -8 /var/log/smid-serve.log || true; \
               fi; \
               sleep 1; \
             done; \
             HEALTH=$(curl -fsS --max-time 5 http://127.0.0.1:18080/health) \
               || { echo 'L3: health probe failed after bounded __SMID_HEALTH_TIMEOUT_S__s startup, dumping serve log'; tail -120 /var/log/smid-serve.log; exit 2; }; \
             echo \"L3 health response: $HEALTH\"; \
             if ! printf '%s' \"$HEALTH\" | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d.get(\"status\") == \"ok\" and d.get(\"engine_ready\") is True and d.get(\"execution_target\") == \"cuda\" and d.get(\"tokenizer_ready\") is True and d.get(\"chat_template_ready\") is True, d'; then \
               echo 'L3: health payload failed CUDA/model-asset readiness contract'; exit 5; \
             fi; \
             echo \"L3: posting chat completion\"; \
             RESP=$(curl -fsS --max-time 120 -X POST http://127.0.0.1:18080/v1/chat/completions \
               -H 'Content-Type: application/json' \
               -d \"{\\\"model\\\":\\\"$SMID_MODEL_ID\\\",\\\"messages\\\":[{\\\"role\\\":\\\"user\\\",\\\"content\\\":\\\"Hello, who are you?\\\"}],\\\"max_tokens\\\":32}\") \
               || { echo 'L3: chat completion probe FAILED (HTTP error or curl error), dumping serve log'; tail -80 /var/log/smid-serve.log; exit 3; }; \
             echo \"L3 chat response: $RESP\"; \
             if ! printf '%s' \"$RESP\" | python3 -c 'import json,os,sys; d=json.load(sys.stdin); c=d.get(\"choices\", [{}])[0].get(\"message\", {}).get(\"content\"); assert d.get(\"model\") == os.environ[\"SMID_MODEL_ID\"] and isinstance(c, str) and c.strip(), d'; then \
               echo 'L3: chat response failed model/content contract'; exit 4; \
             fi; \
             echo \"L3: uploading serve log to s3://$S3_BUCKET/runs/$SMID_RUN_ID/logs/serve.log\"; \
             aws --endpoint-url \"$S3_ENDPOINT\" s3 cp /var/log/smid-serve.log \
               \"s3://$S3_BUCKET/runs/$SMID_RUN_ID/logs/serve.log\" || true; \
             echo \"L3: serve log tail (last 60 lines):\"; \
             tail -60 /var/log/smid-serve.log || true; \
             kill -TERM $SERVE_PID 2>/dev/null || true; \
             true"
                .replace("__SMID_MODEL_PATH__", &model_path)
                .replace(
                    "__SMID_HEALTH_TIMEOUT_S__",
                    &COLD_MODEL_HEALTH_TIMEOUT_S.to_string(),
                )
        }
        TestLayer::L4 => {
            // L4 = the Phase-1 headline benchmark. vast.ai disables
            // Docker-in-Docker (only -e/-h/-p; no --privileged, no
            // docker.sock mount — see memory vastai-disables-docker-in-docker),
            // so the vLLM / SGLang baselines are pip-installed into TWO
            // ISOLATED venvs (vLLM 0.6.3 pins torch 2.4/cu121, SGLang 0.4.1
            // pins torch 2.5/cu124 — incompatible, hence separate venvs) and
            // launched as processes sharing the H100 with smid. TRT-LLM is
            // deferred (not pip-installable; needs the nvidia container +
            // trtllm-build). `&&`-chained so a venv/install failure aborts
            // before the bench -> non-zero rc -> the prelude's fail_capture
            // writes `.FAIL`. The baselines download `$SMID_MODEL_ID` from HF
            // on first launch (~15 GB, no token — Qwen is open). `$SMID_*`
            // are exported by the prelude below from the JobContext.
            //
            // The bounded common apt prelude installs `python3-venv`, pip,
            // Python headers, and Ninja. Current vLLM invokes
            // TorchInductor/Triton, whose first startup compiles a Python.h
            // CUDA helper and then executes `ninja` to build the generated
            // graph. The CUDA devel image already supplies the remaining
            // compiler toolkit needed by both engines.
            //
            // SGLang's `srt` extra pins `flashinfer==0.1.6`, which is NOT on
            // PyPI (flashinfer ships only its own wheel index). Pass
            // `--find-links https://flashinfer.ai/whl/cu121/torch2.4/flashinfer/`
            // so pip can resolve it; sglang 0.4.1's srt extra also pulls
            // vllm>=0.6.3.post1 → torch 2.4 / cu121, matching the
            // cu121torch2.4 flashinfer wheel (cp310, linux_x86_64).
            //
            // vLLM is pinned to 0.6.6 (NOT 0.6.3): Qwen2.5-7B-Instruct's
            // config.json uses a YaRN `rope_scaling` format that vLLM 0.6.3
            // can't parse — it crashed at startup with
            // `assert "factor" in rope_scaling` (AssertionError in
            // config.py:_get_and_verify_max_len), never reaching /health →
            // the 600s health-timeout fired on every run (2026-06-25 L4
            // runs 4ee02db2/7aa7a4bc/d938cece, root-caused via the
            // /tmp/smid-bench-vllm.log capture). Qwen2.5 rope_scaling support
            // landed in vLLM 0.6.4+; 0.6.6 is the safe pin. vLLM 0.6.6 pulls
            // torch 2.5 / cu124 — fine in its OWN venv (/opt/vllm-venv),
            // isolated from SGLang's cu121 venv (the reason for two venvs).
            //
            // transformers<5.0 cap on BOTH venvs: transformers v5 (mid-2025,
            // PR huggingface/transformers#40936) removed the
            // `all_special_tokens_extended` tokenizer attribute that vLLM
            // 0.6.6 + SGLang 0.4.1 (both Dec-2024 era) still reference in
            // get_cached_tokenizer → `AttributeError: Qwen2Tokenizer has no
            // attribute all_special_tokens_extended` at engine init (L4 run
            // 27fd1cb5, 2026-06-25). `pip install vllm==0.6.6` with no cap
            // pulls the latest transformers (5.x), which crashes one step
            // AFTER the rope_scaling fix succeeded (engine config loaded
            // fine). Both baselines only require transformers>=4.45.0, so a
            // `<5.0` cap lets pip resolve each to its highest compatible 4.x
            // (which still has the attribute) without hard-pinning a single
            // version that might fight either baseline's own deps. Fixed in
            // vLLM proper only via PR #29686 (merged 2025-11-28, post-0.11.0)
            // — not backported to 0.6.6, so the cap is the local fix.
            //
            // SGLang 0.4.1 needs a fully-pinned COHERENT stack, not just a
            // `<5.0` cap: run c6e937a9 (2026-06-26) installed `sglang[all]
            // ==0.4.1` "transformers<5.0" and crashed at server import with
            // `ImportError: cannot import name 'AutoProcessor'` + "Skipping
            // import of cpp extensions ... found torch 2.5.1" because the
            // unbounded `sgl-kernel>=0.0.2.post8` dep resolved to the LATEST
            // (0.3.21, which needs torch>=2.11) and torch floated to 2.5.1+cu124
            // — incompatible with the flashinfer 0.1.6 cu121/torch2.4 wheel and
            // with SGLang 0.4.1's transformers import surface. Pin an explicit
            // coherent set, all cross-checked against SGLang 0.4.1's
            // pyproject (raw.githubusercontent v0.4.1) + PyPI:
            //   - sgl-kernel 0.1.0 — SGLang 0.4.1 floors at >=0.0.2.post8, but
            //     the ENTIRE 0.0.x line was YANKED from PyPI (earliest now
            //     published is 0.1.0, 2025-04, cp39-abi3 so it runs on 3.10).
            //     Run #9 (8f38af1d, $0.13) died because the guessed
            //     `0.0.3.post1` doesn't exist. 0.1.0 has NO torch constraint —
            //     the torch>=2.11 requirement only entered the 0.3.x line that
            //     broke run #8's unbounded resolve.
            //   - torch 2.4.0+cu121 / torchvision 0.19.0 — matches the
            //     flashinfer 0.1.6 cu121torch2.4 wheel.
            //   - flashinfer 0.1.6, vllm-range satisfied by sglang's own pin.
            //   - transformers 4.48.3 — has AutoProcessor (run #8 crash), under
            //     the v5 attribute removal.
            //   - outlines 0.0.46 (sglang needs <0.1.0) + xgrammar 0.1.6
            //     (sglang floor) — pinned so pip can't grab incompatible latest.
            //   - pyairports — outlines imports it (outlines/types/airports.py)
            //     but doesn't declare it as a dep; run #11 (cb69c2c8) reached
            //     `ModuleNotFoundError: No module named 'pyairports'` at SGLang
            //     server import. A known outlines packaging gap; add explicitly.
            // vLLM is in its OWN venv and unaffected — it stays on the looser
            // `transformers<5.0` cap that run c6e937a9 PROVED works (vLLM
            // served real traffic that run).
            //
            // SGLANG TEMPORARILY DROPPED (2026-06-27). vLLM is the primary
            // Phase-1 baseline (TRT-LLM already deferred under pivot A); SGLang
            // was the third. Its 2024-era dependency stack blocked 4 paid runs
            // (#9 sgl-kernel phantom version; #11/#12 outlines 0.0.46's broken
            // `from pyairports.airports import AIRPORT_LIST` — the PyPI
            // `pyairports` 0.0.1 doesn't provide that submodule, a known
            // outlines packaging bug). smid+vLLM measured cleanly every run.
            // To unblock the smid-vs-vLLM headline number we run vLLM-only;
            // SGLang returns as a non-blocking extra once its outlines
            // packaging is solved offline. The known-good SGLang install
            // (for when it returns) was:
            //   python3 -m venv /opt/sglang-venv && \
            //   /opt/sglang-venv/bin/pip install --progress-bar off --no-cache-dir \
            //     --extra-index-url https://download.pytorch.org/whl/cu121 \
            //     --find-links https://flashinfer.ai/whl/cu121/torch2.4/flashinfer/ \
            //     "sglang[all]==0.4.1" "sgl-kernel==0.1.0" \
            //     "torch==2.4.0" "torchvision==0.19.0" "flashinfer==0.1.6" \
            //     "transformers==4.48.3" "outlines==<fixed>" "xgrammar==0.1.6" && \
            // (then `--baselines vllm,sglang`).
            //
            // CURRENT BASELINE REFRESH (2026-07-28). The incident history
            // above explains the retired 2024 pins. A performance release gate
            // must compare against a contemporary engine, so the active lane is
            // vLLM 0.25.1 with its native Transformers-v5 stack. uv 0.11.31 is
            // pinned and selects the PyTorch/CUDA wheel compatible with the
            // actual host driver (`--torch-backend=auto`), as recommended by
            // current vLLM installation guidance. The versioned readiness
            // marker prevents an older persistent venv from being reused.
             "if [ ! -f __SMID_VLLM_VENV__/.smid-ready-vllm-0.25.1 ]; then \
                rm -rf __SMID_VLLM_VENV__ && \
                python3 -m venv __SMID_VLLM_VENV__ && \
                __SMID_VLLM_VENV__/bin/pip install --progress-bar off --no-cache-dir uv==0.11.31 && \
                timeout --signal=KILL 1500 __SMID_VLLM_VENV__/bin/uv pip install \
                  --python __SMID_VLLM_VENV__/bin/python --no-cache \
                  vllm==0.25.1 --torch-backend=auto && \
                __SMID_VLLM_VENV__/bin/python -c 'import vllm; assert vllm.__version__ == \"0.25.1\"' && \
                touch __SMID_VLLM_VENV__/.smid-ready-vllm-0.25.1; \
              fi && \
             /usr/local/bin/smid bench --binary __SMID_MODEL_PATH__ \
               --baselines vllm \
               --model-id \"$SMID_MODEL_ID\" \
               --workload \"$SMID_WORKLOAD\" \
               --target \"$SMID_TARGET\" \
               --json-out /tmp/smid-bench-report.json__SMID_MIN_MMLU_ARG__"
                 .replace("__SMID_VLLM_VENV__", vllm_venv)
                 .replace("__SMID_MODEL_PATH__", &model_path)
                 .replace("__SMID_MIN_MMLU_ARG__", &min_smid_mmlu_arg)
        }
        // No `other =>` / `_` arm: TestLayer is not `#[non_exhaustive]`, so
        // the compiler enforces full coverage — adding a new variant is a
        // compile error here, which is better than silently hitting a stub.
    };
    let layer_label = format!("{:?}", ctx.layer);
    format!(
        r#"#!/bin/bash
mkdir -p /var/log
exec > >(tee -a /var/log/smid-onstart.log) 2>&1
set -uo pipefail

# Presigned fixed-object transfers only — no long-lived bucket credentials
# are exported into the rented container (Wave C / NOW.md ops exit).
export SMID_RUN_ID="{run_id}"
export SMID_CAMPAIGN="{campaign}"
export SMID_LAYER="{layer_label}"
export SMID_WORKLOAD="{workload}"
export SMID_TARGET="{gpu_sku}"
export SMID_MODEL_ID="{model_id}"
export SMID_VLLM_VENV="{vllm_venv}"
export SMID_ONSTART_LOG_PUT_URL="{onstart_log_put_url}"
export SMID_SERVE_LOG_PUT_URL="{serve_log_put_url}"
export SMID_BENCHMARK_PUT_URL="{benchmark_put_url}"
export SMID_OK_PUT_URL="{ok_put_url}"
export SMID_FAIL_PUT_URL="{fail_put_url}"
{persistent_prelude}
# Surface smid's tracing lines (engine target, kernel_count, L2 fp
# stats) in the onstart log so post-run diagnostics don't require
# SSH-into-box.
export RUST_LOG="${{RUST_LOG:-info}}"
# Force L2 to fail loudly when the real engine target is CUDA but
# fewer kernels were loaded than nodes in the module — that's silent
# CPU fallback and would hide codegen bugs behind reference-engine
# agreement. Always on for paid runs; dev boxes without nvcc just
# don't set this, so local iteration keeps working.
export SMID_STRICT_KERNELS=1
# L2 compares the CPU reference with real device execution. Without this
# flag, non-MatMul nodes retain host activations and can trivially agree with
# the reference even though their CUDA kernels were loaded.
if [ "$SMID_LAYER" = "L1" ] || [ "$SMID_LAYER" = "L2" ]; then
  export SMID_DEVICE_ACTIVATIONS=1
fi

echo "[$(date -u +%FT%TZ)] smid orchestrate (run=$SMID_RUN_ID layer=$SMID_LAYER) starting on $(hostname)"

# Early beacon — upload an empty placeholder so the operator side
# can see "the script started executing" even if we hang later.
# Uses curl-against-presigned-PUT semantics? No — awscli isn't
# installed yet at this point. Defer the beacon until after install.

_smid_uploaded_ok=0
fail_capture() {{
  # Accept the failing rc as $1 (explicit call) so the function can
  # see the *real* layer-command exit code. Without this, `local rc=$?`
  # captured the exit status of the `if [ "$rc" -ne 0 ]` test that
  # wraps the explicit call — which is always 0 — so fail_capture could
  # never observe a nonzero rc and never wrote `.FAIL`. The EXIT-trap
  # call passes no arg, so `${{1:-$?}}` falls back to the script's exit
  # status, which is the real failing code when we `exit "$rc"`.
  local rc="${{1:-$?}}"
  echo "[$(date -u +%FT%TZ)] fail_capture rc=$rc ok_marker_already_written=${{_smid_uploaded_ok}}" >&2
  if command -v curl >/dev/null 2>&1; then
    curl -fsS --max-time 60 -X PUT --upload-file /var/log/smid-onstart.log \
      "$SMID_ONSTART_LOG_PUT_URL" >/dev/null 2>&1 || true
    if [ -s /var/log/smid-serve.log ] && [ -n "$SMID_SERVE_LOG_PUT_URL" ]; then
      curl -fsS --max-time 60 -X PUT --upload-file /var/log/smid-serve.log \
        "$SMID_SERVE_LOG_PUT_URL" >/dev/null 2>&1 || true
    fi
    if [ "${{_smid_uploaded_ok}}" != "1" ] && [ "$rc" -ne 0 ] && [ -n "$SMID_FAIL_PUT_URL" ]; then
      printf 'rc=%s on %s at %s\n' "$rc" "$(hostname)" "$(date -u +%FT%TZ)" | \
        curl -fsS --max-time 60 -X PUT --upload-file - "$SMID_FAIL_PUT_URL" >/dev/null 2>&1 || true
    fi
  fi
  if [ -n "${{SERVE_PID:-}}" ]; then
    kill -TERM "$SERVE_PID" 2>/dev/null || true
  fi
}}
trap fail_capture EXIT

# Pre-apt beacon via host-minted presigned PUT (no credentials on box).
if command -v curl >/dev/null 2>&1; then
  printf 'started %s on %s\n' "$(date -u +%FT%TZ)" "$(hostname)" | \
    curl -fsS --max-time 60 -X PUT --upload-file - "{started_put_url}" >/dev/null 2>&1 || true
fi

timeout 600 apt-get update -qq && \
timeout 600 apt-get install -y -qq --no-install-recommends curl ca-certificates python3-pip python3-venv python3-dev ninja-build >/dev/null

printf 'started %s (post-apt)\n' "$(date -u +%FT%TZ)" | \
  curl -fsS --max-time 60 -X PUT --upload-file - "{started_put_url}" >/dev/null 2>&1 || true

( while true; do
    curl -fsS --max-time 60 -X PUT --upload-file /var/log/smid-onstart.log \
      "$SMID_ONSTART_LOG_PUT_URL" >/dev/null 2>&1 || true
    sleep 30
  done ) &
_smid_log_tail_pid=$!

echo "[$(date -u +%FT%TZ)] fetching smid binary via presigned URL"
curl -fsSL --max-time 120 --retry 3 --retry-delay 5 "{binary_url}" -o /usr/local/bin/smid
chmod +x /usr/local/bin/smid
echo "[$(date -u +%FT%TZ)] smid --version: $(/usr/local/bin/smid --version 2>&1 || true)"
if ! /usr/local/bin/smid --version >/dev/null 2>&1; then
  echo "[FATAL] smid binary will not execute on this host — likely a glibc/arch mismatch. diag:" >&2
  /usr/local/bin/smid --version 2>&1 | head -20 >&2
  echo "[FATAL] ldd summary:" >&2
  ldd /usr/local/bin/smid 2>&1 | head -20 >&2 || true
  echo "[FATAL] host glibc:" >&2
  ldd --version 2>&1 | head -2 >&2 || true
  fail_capture 71
  exit 71
fi
if [ -n "{model_url}" ]; then
  if [ -s "{model_path}" ]; then
    echo "[$(date -u +%FT%TZ)] content-addressed model already present ($(wc -c < "{model_path}") bytes), skipping fetch"
  else
    mkdir -p "$(dirname "{model_path}")"
    rm -f "{model_path}.partial"
    echo "[$(date -u +%FT%TZ)] fetching .smid model via resumed presigned GET"
    # Resume with curl -C - across attempts. Long wall + retries replace the
    # previous long-lived AWS credential multipart path.
    _model_ok=0
    for _attempt in 1 2 3 4 5; do
      if timeout --signal=KILL 1500 curl -fL --retry 3 --retry-delay 5 \
           -C - --connect-timeout 30 --max-time 1500 \
           -o "{model_path}.partial" "{model_url}"; then
        _model_ok=1
        break
      fi
      echo "[$(date -u +%FT%TZ)] model fetch attempt $_attempt failed; retrying" >&2
      sleep 5
    done
    if [ "$_model_ok" != "1" ] || [ ! -s "{model_path}.partial" ]; then
      echo "[FATAL] model fetch failed for {model_key}" >&2
      fail_capture 75
      exit 75
    fi
    mv "{model_path}.partial" "{model_path}"
    echo "[$(date -u +%FT%TZ)] model size: $(wc -c < "{model_path}") bytes"
  fi
fi

{runtime_policy_fetch}
echo "[$(date -u +%FT%TZ)] running per-layer command (layer=$SMID_LAYER)"
{runtime_env_exports}{runtime_policy_exports}{layer_cmd}
rc=$?
kill "$_smid_log_tail_pid" 2>/dev/null || true

if [ "$rc" -eq 0 ] && [ "$SMID_LAYER" = "L4" ]; then
  echo "[$(date -u +%FT%TZ)] uploading structured benchmark result"
  if ! curl -fsS --max-time 120 -X PUT --upload-file /tmp/smid-bench-report.json \
      "$SMID_BENCHMARK_PUT_URL"; then
    echo "[FATAL] benchmark succeeded but benchmark.json upload failed" >&2
    rc=72
  fi
fi

if [ "$rc" -ne 0 ]; then
  echo "[$(date -u +%FT%TZ)] layer command FAILED rc=$rc — aborting before .OK" >&2
  fail_capture "$rc"
  exit "$rc"
fi

curl -fsS --max-time 60 -X PUT --upload-file /var/log/smid-onstart.log \
  "$SMID_ONSTART_LOG_PUT_URL" || true

echo "[$(date -u +%FT%TZ)] writing OK marker"
printf 'ok %s\n' "$(date -u +%FT%TZ)" | \
  curl -fsS --max-time 60 -X PUT --upload-file - "$SMID_OK_PUT_URL"
_smid_uploaded_ok=1
echo "[$(date -u +%FT%TZ)] done"
"#,
        run_id = ctx.run_id,
        binary_url = ctx.binary_url,
        started_put_url = ctx.started_put_url,
        model_key = ctx.model_key,
        model_url = ctx.model_url,
        onstart_log_put_url = ctx.onstart_log_put_url,
        serve_log_put_url = ctx.serve_log_put_url,
        benchmark_put_url = ctx.benchmark_put_url,
        ok_put_url = ctx.ok_put_url,
        fail_put_url = ctx.fail_put_url,
        workload = ctx.workload,
        gpu_sku = ctx.gpu_sku,
        model_id = ctx.model_id,
    )
}

/// Verify every immutable input before the provider can search or provision.
///
/// A missing key normally fails much later inside a paid onstart. Keeping this
/// check host-side turns wrong-bucket and stale-campaign mistakes into a
/// zero-cost error.
async fn preflight_campaign_artifacts<S: smid_storage::ObjectStore>(
    storage: &S,
    binary_key: &str,
    model_keys: &[String],
    models_required: bool,
) -> Result<blake3::Hash> {
    let binary_hash = content_addressed_artifact_hash(binary_key, "smid-binary")?;
    if !storage.head(binary_key).await? {
        anyhow::bail!("campaign binary artifact is absent from the selected bucket: {binary_key}");
    }

    if models_required {
        anyhow::ensure!(
            !model_keys.is_empty(),
            "L3/L4 campaign requires at least one compiled model artifact"
        );
    }
    for model_key in model_keys {
        content_addressed_artifact_hash(model_key, "model-weights")?;
        if !storage.head(model_key).await? {
            anyhow::bail!(
                "campaign model artifact is absent from the selected bucket: {model_key}"
            );
        }
    }

    Ok(binary_hash)
}

async fn preflight_runtime_policy_artifacts<S: smid_storage::ObjectStore>(
    storage: &S,
    policy_keys: &[String],
) -> Result<()> {
    for policy_key in policy_keys {
        content_addressed_artifact_hash(policy_key, "runtime-policy")?;
        if !storage.head(policy_key).await? {
            anyhow::bail!(
                "campaign runtime policy artifact is absent from the selected bucket: {policy_key}"
            );
        }
    }
    Ok(())
}

fn content_addressed_artifact_hash(key: &str, expected_kind: &str) -> Result<blake3::Hash> {
    let parts: Vec<_> = key.split('/').collect();
    anyhow::ensure!(
        parts.len() == 4 && parts[0] == "artifacts" && parts[1] == expected_kind,
        "artifact key must be content-addressed as artifacts/{expected_kind}/<2-hex-prefix>/<64-hex-blake3>: {key}"
    );
    let prefix = parts[2];
    let hex = parts[3];
    anyhow::ensure!(
        prefix.len() == 2 && hex.len() == 64 && hex.starts_with(prefix),
        "artifact key has an invalid blake3 prefix: {key}"
    );
    blake3::Hash::from_hex(hex)
        .with_context(|| format!("artifact key has an invalid blake3 digest: {key}"))
}

fn campaign_execution_spec_hash(
    job: &smid_orchestrate::CampaignJob,
    model_key: Option<&str>,
    runtime_policy_key: Option<&str>,
    container_image: &str,
    runtime_env: &[String],
) -> Result<blake3::Hash> {
    // Acceptance thresholds are intentionally excluded: cached measurements
    // are re-evaluated against the current gate without paying for a rerun.
    // Cost and timeout fields likewise do not change benchmark semantics.
    if job.sample_index == 0 {
        let stable_spec = (
            "smid-campaign-execution-spec-v2",
            job.model.as_str(),
            model_key,
            runtime_policy_key,
            job.workload.as_str(),
            job.layer,
            container_image,
            runtime_env,
        );
        return Ok(blake3::hash(&serde_json::to_vec(&stable_spec)?));
    }
    let stable_spec = (
        "smid-campaign-execution-spec-v3",
        job.model.as_str(),
        model_key,
        runtime_policy_key,
        job.workload.as_str(),
        job.layer,
        container_image,
        runtime_env,
        job.sample_index,
    );
    Ok(blake3::hash(&serde_json::to_vec(&stable_spec)?))
}

fn benchmark_acceptance_summary(acceptance: &smid_orchestrate::BenchmarkAcceptance) -> String {
    let mut parts = Vec::new();
    if let Some(value) = acceptance.min_throughput_tok_s {
        parts.push(format!("throughput>={value} tok/s"));
    }
    if let Some(value) = acceptance.max_ttft_p50_ms {
        parts.push(format!("ttft_p50<={value} ms"));
    }
    if let Some(value) = acceptance.min_mmlu {
        parts.push(format!("mmlu>={value}"));
    }
    if let Some(value) = acceptance.max_mmlu_drop_from_exact {
        parts.push(format!("mmlu_drop<={value}"));
    }
    if let Some(value) = acceptance.min_speedup_vs_baseline {
        parts.push(format!("speedup>={value}x"));
    }
    parts.join(", ")
}

async fn preflight_vast_campaign(
    client: &vastai_client::VastAiClient,
    jobs: &[smid_orchestrate::CampaignJob],
    image: &str,
    market_ceiling_dph: f64,
    volume_id: Option<&str>,
    session_ceiling_usd: f64,
    excluded_offer_ids: &std::collections::HashSet<i64>,
) -> Result<()> {
    use std::collections::{BTreeMap, BTreeSet};

    use smid_orchestrate::ProvisionRequest;

    let instances = client.list_instances().await?;
    let existing_smid: Vec<_> = instances
        .iter()
        .filter(|instance| instance.label.starts_with("smid-"))
        .collect();
    println!(
        "- vast account: {} active instance(s), {} smid-labelled",
        instances.len(),
        existing_smid.len()
    );
    if !existing_smid.is_empty() {
        let details = existing_smid
            .iter()
            .map(|instance| {
                format!(
                    "{}:{}:${:.4}/hr",
                    instance.id,
                    instance.state(),
                    instance.dph_total
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        anyhow::bail!(
            "existing smid Vast instance(s) require operator review before another campaign: {details}"
        );
    }

    let volumes = client.list_volumes().await?;
    let volume_machine = match volume_id {
        Some(raw_id) => {
            let (resolved_id, machine_id) =
                vastai_provider::resolve_volume_machine(&volumes, raw_id)?;
            println!(
                "- persistent storage: volume {resolved_id} verified on machine {machine_id} ({} account volume(s))",
                volumes.len()
            );
            Some(machine_id)
        }
        None => {
            println!(
                "- persistent storage: none configured ({} account volume(s))",
                volumes.len()
            );
            None
        }
    };

    let markets: BTreeSet<(String, bool)> = jobs
        .iter()
        .map(|job| (job.gpu_sku.clone(), job.allow_on_demand))
        .collect();
    let mut cheapest_by_market = BTreeMap::new();
    for (gpu_sku, on_demand) in markets {
        let request = ProvisionRequest {
            gpu_sku: gpu_sku.clone(),
            image: image.to_string(),
            max_dollars_per_hour: market_ceiling_dph,
            allow_on_demand: on_demand,
            volume_id: volume_id.map(str::to_string),
        };
        let query =
            vastai_provider::market_search_query(&request, market_ceiling_dph, volume_machine);
        let effective_ceiling_dph = query
            .max_dph
            .expect("market search always carries a price ceiling");
        let response = client.search_offers(&query).await?;
        let offer =
            vastai_provider::select_unexcluded_offer(&response.offers, excluded_offer_ids)
            .with_context(|| {
                format!(
                    "no compatible unexcluded {} offer for {gpu_sku} below ${effective_ceiling_dph:.2}/hr",
                    if on_demand { "on-demand" } else { "bid/spot" }
                )
            })?;
        let excluded_in_page = response
            .offers
            .iter()
            .filter(|offer| excluded_offer_ids.contains(&offer.id))
            .count() as u64;
        let available = response
            .total
            .saturating_sub(excluded_in_page)
            .max((response.offers.len() as u64).saturating_sub(excluded_in_page));
        println!(
            "- market: {available} compatible unexcluded {} {gpu_sku} offer(s); cheapest={} GPU(s) at ${:.4}/hr (offer {})",
            if on_demand { "on-demand" } else { "bid/spot" },
            offer.gpu_count,
            offer.dph_total,
            offer.id,
        );
        cheapest_by_market.insert((gpu_sku, on_demand), offer.dph_total);
    }

    let projected_full_wall_usd: f64 = jobs
        .iter()
        .map(|job| {
            let dph = cheapest_by_market[&(job.gpu_sku.clone(), job.allow_on_demand)];
            projected_job_cost(job, dph)
        })
        .sum();
    let selected_job_ceiling_usd: f64 = jobs.iter().map(|job| job.max_cost_usd).sum();
    let hard_selected_ceiling_usd = selected_job_ceiling_usd.min(session_ceiling_usd);
    println!(
        "- projected full-wall spend: ${projected_full_wall_usd:.2}; hard selected-plan ceiling: ${hard_selected_ceiling_usd:.2}"
    );

    Ok(())
}

fn projected_job_cost(job: &smid_orchestrate::CampaignJob, dollars_per_hour: f64) -> f64 {
    (dollars_per_hour * job.max_wall_s as f64 / 3600.0).min(job.max_cost_usd)
}

async fn open_storage() -> Result<smid_storage::S3ObjectStore> {
    smid_storage::S3ObjectStore::from_smid_env().await
}

async fn cmd_storage_ping(prefix: String) -> Result<()> {
    use smid_storage::backend::ObjectStore;
    let s = open_storage().await?;
    let key = format!(
        "{}/{}",
        prefix.trim_end_matches('/'),
        chrono::Utc::now().timestamp_millis()
    );
    let payload = format!("smid-storage-ping {}", chrono::Utc::now().to_rfc3339()).into_bytes();
    let started = std::time::Instant::now();
    s.put(&key, payload.clone()).await?;
    let got = s
        .get(&key)
        .await?
        .ok_or_else(|| anyhow::anyhow!("put succeeded but get returned None for {key}"))?;
    if got != payload {
        anyhow::bail!("round-trip mismatch at {key}");
    }
    s.delete(&key).await?;
    let elapsed_ms = started.elapsed().as_millis();
    println!(
        "ok endpoint={} bucket={} key={} {} ms",
        s.endpoint(),
        s.bucket(),
        key,
        elapsed_ms
    );
    Ok(())
}

async fn cmd_storage_presign(key: String, ttl_s: u64, fetch: bool) -> Result<()> {
    use smid_storage::backend::ObjectStore;
    let s = open_storage().await?;
    let ttl = std::time::Duration::from_secs(ttl_s);

    // If --fetch is set we need a known payload at the key to compare
    // bytes against. Write one (small, identifiable) before signing.
    let expected = if fetch {
        let body = format!(
            "smid storage presign-test {} {}\n",
            chrono::Utc::now().to_rfc3339(),
            uuid::Uuid::new_v4()
        )
        .into_bytes();
        s.put(&key, body.clone()).await?;
        Some(body)
    } else {
        None
    };

    let url = s.presigned_url(&key, ttl).await?;
    println!("url: {url}");
    println!("ttl_s: {ttl_s}");
    println!("bucket: {}", s.bucket());

    if let Some(want) = expected {
        let resp = reqwest::get(&url).await.context("presigned GET failed")?;
        let status = resp.status();
        let got = resp
            .bytes()
            .await
            .context("read presigned response")?
            .to_vec();
        if !status.is_success() {
            anyhow::bail!(
                "presigned fetch returned {status}: {}",
                String::from_utf8_lossy(&got)
            );
        }
        if got != want {
            anyhow::bail!(
                "presigned body mismatch (got {} bytes, expected {})",
                got.len(),
                want.len()
            );
        }
        // Clean up the test object so we don't leave smoke residue.
        s.delete(&key).await?;
        println!("fetch: ok ({} bytes; key cleaned up)", got.len());
    }
    Ok(())
}

async fn cmd_storage_list(prefix: String) -> Result<()> {
    use smid_storage::backend::ObjectStore;
    let s = open_storage().await?;
    let keys = s.list(&prefix).await?;
    println!("{} objects under '{}':", keys.len(), prefix);
    for k in keys {
        println!("  {k}");
    }
    Ok(())
}

async fn cmd_storage_get(key: String, output: PathBuf, overwrite: bool) -> Result<()> {
    use std::io::Write;

    use smid_storage::backend::ObjectStore;
    anyhow::ensure!(!key.trim().is_empty(), "--key must not be empty");
    let storage = open_storage().await?;
    let bytes = storage
        .get(&key)
        .await?
        .with_context(|| format!("object key {key:?} does not exist"))?;
    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create destination directory {}", parent.display()))?;
    }
    if overwrite {
        std::fs::write(&output, &bytes)
            .with_context(|| format!("write downloaded object {}", output.display()))?;
    } else {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&output)
            .with_context(|| {
                format!(
                    "create downloaded object {}; pass --overwrite to replace it",
                    output.display()
                )
            })?;
        file.write_all(&bytes)
            .with_context(|| format!("write downloaded object {}", output.display()))?;
    }
    println!(
        "downloaded {key} -> {} ({} bytes)",
        output.display(),
        bytes.len()
    );
    Ok(())
}

async fn cmd_storage_heartbeats(orphan_after_s: i64, orphans_only: bool) -> Result<()> {
    let s = open_storage().await?;
    let hb = smid_storage::HeartbeatStore::new(s);
    let stale_after = chrono::Duration::seconds(orphan_after_s);
    let entries = if orphans_only {
        hb.orphans(stale_after).await?
    } else {
        hb.list().await?
    };
    println!(
        "{} {} heartbeat record(s) (orphan-after={}s):",
        entries.len(),
        if orphans_only { "orphan" } else { "live" },
        orphan_after_s
    );
    let now = chrono::Utc::now();
    for h in entries {
        let age = (now - h.last_seen).num_seconds();
        println!(
            "  instance={} run={} gpu={} ${:.2}/h started_at={} age={}s campaign={}",
            h.instance_id, h.run_id, h.gpu_sku, h.dollars_per_hour, h.started_at, age, h.campaign
        );
    }
    Ok(())
}

async fn cmd_storage_upload_binary(
    binary: PathBuf,
    kind: String,
    model_id: Option<String>,
) -> Result<()> {
    use smid_storage::backend::ObjectStore;
    use smid_storage::paths::{artifact_key, ArtifactKind};

    let artifact_kind = match kind.as_str() {
        "smid-binary" => ArtifactKind::SmidBinary,
        "analysis-bundle" => ArtifactKind::AnalysisBundle,
        "kernel-cubin" => ArtifactKind::KernelCubin,
        "model-weights" => ArtifactKind::ModelWeights,
        "runtime-policy" => ArtifactKind::RuntimePolicy,
        other => anyhow::bail!(
            "unknown kind '{other}' (expected: smid-binary, analysis-bundle, kernel-cubin, model-weights, runtime-policy)"
        ),
    };

    let (key, file_size) = if artifact_kind == ArtifactKind::ModelWeights {
        let model_id = model_id.context("--model-id is required for --kind model-weights")?;
        let entry = inspect_model_manifest_spec(&format!("{model_id}={}", binary.display()))?;
        (entry.artifact_key, entry.bytes)
    } else {
        anyhow::ensure!(
            model_id.is_none(),
            "--model-id is only valid with --kind model-weights"
        );
        if artifact_kind == ArtifactKind::SmidBinary {
            validate_smid_binary_portability(&binary)?;
        }
        if artifact_kind == ArtifactKind::RuntimePolicy {
            let bytes = std::fs::read(&binary)
                .with_context(|| format!("read runtime policy {}", binary.display()))?;
            let policy: smid_runtime::policy::RuntimePolicy = serde_json::from_slice(&bytes)
                .with_context(|| format!("parse runtime policy {}", binary.display()))?;
            policy
                .validate()
                .map_err(anyhow::Error::msg)
                .with_context(|| format!("validate runtime policy {}", binary.display()))?;
        }
        let (hash, file_size) = hash_artifact_file(&binary)?;
        (artifact_key(artifact_kind, &hash), file_size)
    };
    let size = file_size as usize;

    let s = open_storage().await?;
    // Content-addressed: if the same hash is already present, skip the put.
    if s.head(&key).await? {
        println!("key: {key}\nbytes: {size}\nstatus: already-present (idempotent)");
        return Ok(());
    }
    let started = std::time::Instant::now();
    // Multipart parts are streamed from disk. Use them well below the
    // provider's 5 GB single-PUT ceiling so a family batch cannot allocate a
    // multi-gigabyte Vec per concurrent model publication.
    if use_multipart_upload(file_size) {
        s.put_file_multipart(&key, &binary).await?;
    } else {
        let bytes = std::fs::read(&binary).with_context(|| format!("read {}", binary.display()))?;
        s.put(&key, bytes).await?;
    }
    println!(
        "key: {key}\nbytes: {size}\nupload_ms: {}",
        started.elapsed().as_millis()
    );
    Ok(())
}

const MULTIPART_UPLOAD_THRESHOLD_BYTES: u64 = 512 * 1024 * 1024;
const CAMPAIGN_MAX_GLIBC: (u32, u32, u32) = (2, 35, 0);

fn validate_smid_binary_portability(path: &std::path::Path) -> Result<()> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    anyhow::ensure!(
        bytes.starts_with(b"\x7fELF"),
        "smid-binary artifact {} is not an ELF executable",
        path.display()
    );
    let prefix = b"GLIBC_";
    let mut maximum = None;
    for (start, window) in bytes.windows(prefix.len()).enumerate() {
        if window != prefix {
            continue;
        }
        let version_bytes = bytes[start + prefix.len()..]
            .iter()
            .copied()
            .take_while(|byte| byte.is_ascii_digit() || *byte == b'.')
            .collect::<Vec<_>>();
        let Ok(version) = std::str::from_utf8(&version_bytes) else {
            continue;
        };
        let mut components = version
            .split('.')
            .filter_map(|part| part.parse::<u32>().ok());
        let Some(major) = components.next() else {
            continue;
        };
        let Some(minor) = components.next() else {
            continue;
        };
        let parsed = (major, minor, components.next().unwrap_or(0));
        maximum = Some(maximum.map_or(parsed, |current: (u32, u32, u32)| current.max(parsed)));
    }
    if let Some(required) = maximum {
        anyhow::ensure!(
            required <= CAMPAIGN_MAX_GLIBC,
            "smid-binary {} requires GLIBC_{}.{}.{} but the standard Ubuntu 22.04 campaign image provides at most GLIBC_{}.{}.{}; rebuild with `cargo xtask dev portable`",
            path.display(),
            required.0,
            required.1,
            required.2,
            CAMPAIGN_MAX_GLIBC.0,
            CAMPAIGN_MAX_GLIBC.1,
            CAMPAIGN_MAX_GLIBC.2,
        );
    }
    Ok(())
}

fn use_multipart_upload(file_size: u64) -> bool {
    file_size > MULTIPART_UPLOAD_THRESHOLD_BYTES
}

fn hash_artifact_file(path: &std::path::Path) -> Result<(blake3::Hash, u64)> {
    // Stream-hash so we don't materialise the full file in RAM — critical for
    // 14 GB+ model.smid artifacts on memory-constrained build hosts.
    let file_size = std::fs::metadata(path)
        .with_context(|| format!("stat {}", path.display()))?
        .len();
    let mut hasher = blake3::Hasher::new();
    let mut file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut buffer = vec![0u8; 8 * 1024 * 1024];
    use std::io::Read as _;
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok((hasher.finalize(), file_size))
}

#[derive(Debug, serde::Serialize)]
struct ModelManifestEntry {
    model_id: String,
    path: String,
    artifact_key: String,
    bytes: u64,
    embedded_model_id: String,
    weight_tensors: usize,
    weight_bytes: u64,
    tokenizer_embedded: bool,
    chat_template_embedded: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    remote_present: Option<bool>,
}

#[derive(Debug, serde::Serialize)]
struct ModelManifestFailure {
    spec: String,
    error: String,
}

#[derive(serde::Serialize)]
struct ModelManifestReport<'a> {
    schema: &'static str,
    models: &'a [ModelManifestEntry],
    errors: &'a [ModelManifestFailure],
}

fn inspect_model_manifest_spec(spec: &str) -> Result<ModelManifestEntry> {
    use smid_storage::paths::{artifact_key, ArtifactKind};

    let (model_id, path) = spec
        .split_once('=')
        .with_context(|| format!("invalid --model '{spec}'; expected MODEL_ID=PATH"))?;
    anyhow::ensure!(!model_id.trim().is_empty(), "--model has an empty model id");
    anyhow::ensure!(
        !path.trim().is_empty(),
        "--model '{model_id}' has an empty path"
    );
    let path = PathBuf::from(path);
    let archive = smid_ir::binary::SmidBinaryArchive::open(&path)
        .with_context(|| format!("inspect compiled model {}", path.display()))?;
    let metadata = archive.metadata();
    let embedded_model_id = metadata.model_name.as_str().to_string();
    anyhow::ensure!(
        embedded_model_id == model_id,
        "model id mismatch for {}: manifest declares '{}' but binary embeds '{}'",
        path.display(),
        model_id,
        embedded_model_id
    );
    anyhow::ensure!(
        !metadata.tokenizer.is_empty(),
        "compiled model '{}' has no embedded tokenizer",
        model_id
    );
    anyhow::ensure!(
        !metadata.tokenizer_config.is_empty(),
        "compiled model '{}' has no embedded tokenizer_config/chat template",
        model_id
    );
    let (hash, bytes) = hash_artifact_file(&path)?;

    Ok(ModelManifestEntry {
        model_id: model_id.to_string(),
        path: path.display().to_string(),
        artifact_key: artifact_key(ArtifactKind::ModelWeights, &hash),
        bytes,
        embedded_model_id,
        weight_tensors: metadata.weight_entries.len(),
        weight_bytes: metadata.weight_data_size.to_native(),
        tokenizer_embedded: true,
        chat_template_embedded: true,
        remote_present: None,
    })
}

async fn cmd_storage_model_manifest(
    model_specs: Vec<String>,
    verify_remote: bool,
    json: bool,
) -> Result<()> {
    let mut entries = Vec::with_capacity(model_specs.len());
    let mut model_ids = std::collections::BTreeSet::new();
    let mut failures = Vec::new();
    for spec in &model_specs {
        match inspect_model_manifest_spec(spec) {
            Ok(entry) if model_ids.insert(entry.model_id.clone()) => entries.push(entry),
            Ok(entry) => failures.push(ModelManifestFailure {
                spec: spec.clone(),
                error: format!("duplicate --model entry for '{}'", entry.model_id),
            }),
            Err(error) => failures.push(ModelManifestFailure {
                spec: spec.clone(),
                error: format!("{error:#}"),
            }),
        }
    }
    entries.sort_by(|left, right| left.model_id.cmp(&right.model_id));

    if verify_remote {
        use smid_storage::ObjectStore;
        let storage = open_storage().await?;
        let mut checks = tokio::task::JoinSet::new();
        for (index, entry) in entries.iter().enumerate() {
            let storage = storage.clone();
            let key = entry.artifact_key.clone();
            checks.spawn(async move { Ok::<_, anyhow::Error>((index, storage.head(&key).await?)) });
        }
        while let Some(result) = checks.join_next().await {
            let (index, present) = result.context("remote artifact check task failed")??;
            entries[index].remote_present = Some(present);
        }
    }

    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&ModelManifestReport {
                schema: "smid.model-manifest.v1",
                models: &entries,
                errors: &failures,
            })?
        );
    } else {
        println!("smid_model_keys:");
        for entry in &entries {
            println!(
                "  {}: {}",
                serde_json::to_string(&entry.model_id)?,
                serde_json::to_string(&entry.artifact_key)?,
            );
        }
        println!("\n# inspected model artifacts:");
        for entry in &entries {
            let remote = match entry.remote_present {
                Some(true) => "present",
                Some(false) => "MISSING",
                None => "not-checked",
            };
            println!(
                "# {}: bytes={} weights={} weight_bytes={} remote={}",
                entry.model_id, entry.bytes, entry.weight_tensors, entry.weight_bytes, remote,
            );
        }
        if !failures.is_empty() {
            println!("\n# invalid model artifacts:");
            for failure in &failures {
                println!("# {}: {}", failure.spec, failure.error.replace('\n', " | "));
            }
        }
    }

    let missing: Vec<_> = entries
        .iter()
        .filter(|entry| entry.remote_present == Some(false))
        .map(|entry| entry.model_id.as_str())
        .collect();
    anyhow::ensure!(
        failures.is_empty(),
        "{} model artifact(s) failed local validation",
        failures.len()
    );
    anyhow::ensure!(
        missing.is_empty(),
        "remote model artifacts missing for: {}",
        missing.join(", ")
    );
    Ok(())
}

#[cfg(test)]
mod compile_matrix_tests {
    use super::{
        command_failure_tail, compile_matrix_output_name, parse_compile_jobs,
        parse_compile_matrix_models,
    };

    #[test]
    fn matrix_worker_bound_is_hard_capped() {
        assert_eq!(parse_compile_jobs("1").unwrap(), 1);
        assert_eq!(parse_compile_jobs("4").unwrap(), 4);
        assert!(parse_compile_jobs("0").is_err());
        assert!(parse_compile_jobs("5").is_err());
        assert!(parse_compile_jobs("many").is_err());
    }

    #[test]
    fn matrix_planning_uses_stable_collision_resistant_output_names() {
        let root = tempfile::tempdir().unwrap();
        let qwen = root.path().join("qwen");
        let llama = root.path().join("llama");
        std::fs::create_dir_all(&qwen).unwrap();
        std::fs::create_dir_all(&llama).unwrap();
        let specs = vec![
            format!("Qwen/Qwen2.5-0.5B={}", qwen.display()),
            format!("TinyLlama/TinyLlama-1.1B={}", llama.display()),
        ];
        let output = root.path().join("out");
        let models = parse_compile_matrix_models(&specs, &output).unwrap();
        assert_eq!(models.len(), 2);
        assert!(models[0].output.starts_with(&output));
        assert!(models[0]
            .output
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("qwen-qwen2-5-0-5b-"));
        assert_ne!(models[0].output, models[1].output);
        assert_eq!(
            compile_matrix_output_name("same/model"),
            compile_matrix_output_name("same/model")
        );
    }

    #[test]
    fn matrix_planning_fails_before_work_on_bad_or_duplicate_cells() {
        let root = tempfile::tempdir().unwrap();
        let checkpoint = root.path().join("checkpoint");
        std::fs::create_dir_all(&checkpoint).unwrap();
        let duplicate = vec![
            format!("model/id={}", checkpoint.display()),
            format!("model/id={}", checkpoint.display()),
        ];
        let error = parse_compile_matrix_models(&duplicate, root.path())
            .unwrap_err()
            .to_string();
        assert!(error.contains("duplicate --model entry"), "{error}");

        let error = parse_compile_matrix_models(&["bad-spec".into()], root.path())
            .unwrap_err()
            .to_string();
        assert!(error.contains("MODEL_ID=CHECKPOINT"), "{error}");
    }

    #[test]
    fn compiler_failure_output_is_bounded_to_the_actionable_tail() {
        let input = (0..40)
            .map(|line| format!("line-{line}"))
            .collect::<Vec<_>>()
            .join("\n");
        let tail = command_failure_tail(input.as_bytes());
        assert!(!tail.contains("line-15"));
        assert!(tail.starts_with("line-16"));
        assert!(tail.ends_with("line-39"));
    }
}

#[cfg(test)]
mod model_manifest_tests {
    use super::{
        cmd_storage_upload_binary, inspect_model_manifest_spec, use_multipart_upload,
        validate_smid_binary_portability, MULTIPART_UPLOAD_THRESHOLD_BYTES,
    };
    use smid_ir::binary::{SmidBinary, WeightEntry};
    use smid_ir::ops::DType;
    use std::io::Write;

    fn write_model(model_id: &str, include_assets: bool) -> tempfile::NamedTempFile {
        let mut binary = SmidBinary::new(model_id);
        binary.schema_version = 1;
        binary.weight_entries.push(WeightEntry {
            name: "model.weight".into(),
            hash: [0; 32],
            shape: vec![2],
            dtype: DType::Bf16,
            offset: 0,
            size: 4,
        });
        binary.weight_data_size = 4;
        if include_assets {
            binary.tokenizer = br#"{"version":"1.0"}"#.to_vec();
            binary.tokenizer_config = br#"{"chat_template":"{{ messages }}"}"#.to_vec();
        }
        let bytes = binary.to_bytes(&[0, 0, 0, 0]).unwrap();
        let mut file = tempfile::NamedTempFile::new().unwrap();
        std::io::Write::write_all(&mut file, &bytes).unwrap();
        file
    }

    #[test]
    fn manifest_inspection_validates_identity_assets_and_hashes() {
        let file = write_model("Qwen/Qwen2.5-7B-Instruct", true);
        let spec = format!("Qwen/Qwen2.5-7B-Instruct={}", file.path().display());
        let entry = inspect_model_manifest_spec(&spec).unwrap();
        assert_eq!(entry.model_id, "Qwen/Qwen2.5-7B-Instruct");
        assert_eq!(entry.embedded_model_id, entry.model_id);
        assert_eq!(entry.weight_tensors, 1);
        assert_eq!(entry.weight_bytes, 4);
        assert!(entry.tokenizer_embedded);
        assert!(entry.chat_template_embedded);
        assert!(entry.artifact_key.starts_with("artifacts/model-weights/"));
        assert_eq!(entry.remote_present, None);
    }

    #[test]
    fn manifest_inspection_fails_closed_on_mismatch_or_missing_assets() {
        let file = write_model("embedded/model", true);
        let error =
            inspect_model_manifest_spec(&format!("declared/model={}", file.path().display()))
                .unwrap_err()
                .to_string();
        assert!(error.contains("model id mismatch"), "{error}");

        let file = write_model("assetless/model", false);
        let error =
            inspect_model_manifest_spec(&format!("assetless/model={}", file.path().display()))
                .unwrap_err()
                .to_string();
        assert!(error.contains("no embedded tokenizer"), "{error}");

        let error = inspect_model_manifest_spec("missing-separator")
            .unwrap_err()
            .to_string();
        assert!(error.contains("expected MODEL_ID=PATH"), "{error}");
    }

    #[tokio::test]
    async fn model_publication_requires_identity_before_storage_is_opened() {
        let file = write_model("valid/model", true);
        let error =
            cmd_storage_upload_binary(file.path().to_path_buf(), "model-weights".into(), None)
                .await
                .unwrap_err()
                .to_string();
        assert!(error.contains("--model-id is required"), "{error}");

        let error = cmd_storage_upload_binary(
            file.path().to_path_buf(),
            "smid-binary".into(),
            Some("valid/model".into()),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("only valid with --kind model-weights"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn runtime_policy_publication_validates_before_storage_is_opened() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(br#"{"schema":"smid.runtime-policy.v0"}"#)
            .unwrap();
        let error =
            cmd_storage_upload_binary(file.path().to_path_buf(), "runtime-policy".into(), None)
                .await
                .unwrap_err()
                .to_string();
        assert!(error.contains("parse runtime policy"), "{error}");
    }

    #[test]
    fn model_sized_uploads_stream_before_single_put_memory_becomes_material() {
        assert!(!use_multipart_upload(MULTIPART_UPLOAD_THRESHOLD_BYTES));
        assert!(use_multipart_upload(MULTIPART_UPLOAD_THRESHOLD_BYTES + 1));
        assert!(use_multipart_upload(15 * 1024 * 1024 * 1024));
    }

    #[test]
    fn smid_binary_publication_rejects_non_elf_and_newer_glibc() {
        let mut non_elf = tempfile::NamedTempFile::new().unwrap();
        non_elf.write_all(b"not-an-elf").unwrap();
        let error = validate_smid_binary_portability(non_elf.path())
            .unwrap_err()
            .to_string();
        assert!(error.contains("not an ELF"), "{error}");

        let mut too_new = tempfile::NamedTempFile::new().unwrap();
        too_new
            .write_all(b"\x7fELF\0GLIBC_2.2.5\0GLIBC_2.39\0")
            .unwrap();
        let error = validate_smid_binary_portability(too_new.path())
            .unwrap_err()
            .to_string();
        assert!(error.contains("requires GLIBC_2.39.0"), "{error}");
        assert!(error.contains("cargo xtask dev portable"), "{error}");
    }

    #[test]
    fn smid_binary_publication_accepts_campaign_compatible_glibc() {
        let mut compatible = tempfile::NamedTempFile::new().unwrap();
        compatible
            .write_all(b"\x7fELF\0GLIBC_2.2.5\0GLIBC_2.30\0")
            .unwrap();
        validate_smid_binary_portability(compatible.path()).unwrap();
    }
}

async fn cmd_component_tests_smoke() -> Result<()> {
    let report = smid_component_tests::run_smoke()?;
    // One-line, grep-friendly format for parsing from onstart logs.
    println!(
        "component-tests/smoke ok compile_ms={} forward_ms={} output_len={} first_out={:.6}",
        report.compile_ms, report.forward_ms, report.output_len, report.first_output_element,
    );
    Ok(())
}

fn l1_kernel_cases() -> Vec<smid_component_tests::KernelCase> {
    use smid_component_tests::KernelCase;

    // A small, fixed suite. Same shapes the L1 doc lists; deterministic
    // seeds so failures repro across runs.
    //
    // The non-MatMul cases exercise the workstream-B/C+D device-resident
    // arms (RMSNorm / RoPE / Elementwise / Softmax / Attention) on GPU
    // when `SMID_DEVICE_ACTIVATIONS=1` — without them only MatMul is
    // GPU-validated. These are the cases that actually touch GPU
    // transcendentals (rsqrtf / sinf-cosf / expf / tanhf); their
    // constructors keep the tight 1e-5 tolerance and we bump ONLY if a
    // GPU run shows a real numeric miss, not pre-emptively.
    vec![
        // MatMul (f32) — the weighted-matmul device path.
        KernelCase::matmul_f32(1, 4, 4, 0),
        KernelCase::matmul_f32(8, 8, 8, 1),
        KernelCase::matmul_f32(16, 32, 16, 2),
        KernelCase::matmul_f32(64, 64, 64, 3),
        // Bf16 weighted GEMM and its f32-input WMMA companion. Strict paid
        // L1 compiles these with typed device weights and rejects a missing
        // tensor-core symbol; local runs use the matching CPU simulations.
        KernelCase::matmul_bf16weight(4, 320, 320, 4),
        KernelCase::matmul_bf16ab_tensorcore(2, 400, 320, 5),
        // RMSNorm — rsqrtf on the device path.
        KernelCase::rms_norm(4, 8, true, 10),
        // RoPE — sinf/cosf rotation on the device path.
        KernelCase::rope(2, 8, 3, 10000.0, 11),
        // Gemma 3 global-attention RoPE — distinct theta plus uniform
        // factor-8 inverse-frequency interpolation.
        KernelCase::rope_linear(2, 8, 37, 1_000_000.0, 8.0, 27),
        // Continuous batching with unrelated request ages. Keeps the model
        // body batched while applying each row's exact absolute position.
        KernelCase::rope_batched_irregular(2, 8, &[3, 11, 7], 10000.0, 24),
        // Elementwise — SiLU (sigmoid/expf) and GELU (tanhf) variants.
        KernelCase::elementwise_silu(32, 12),
        KernelCase::elementwise_gelu(32, 13),
        // Softmax — expf on the device path (looser 1e-4 tol).
        KernelCase::softmax(4, 16, 14),
        // More rows than width plus all-negative values catches incomplete
        // row coverage and float-ordering mistakes in the max reduction.
        KernelCase::softmax_all_negative(33, 16, 19),
        // Greedy sampling boundary — keep logits on device and return only
        // one argmax index per row. 257 exercises a non-warp-aligned
        // vocabulary width; four rows exercise batched decode.
        KernelCase::argmax(1, 257, 17),
        KernelCase::argmax(4, 257, 18),
        // Cross-warp ties plus all-NaN/all--inf rows lock deterministic
        // first-index and non-finite fallback behavior across GPU families.
        KernelCase::argmax_adversarial(),
        // Attention — the flash-attention device path + device K/V cache.
        KernelCase::attention_mha(2, 8, 4, 15),
        // Attention growth — crosses the lazy 16-row device allocation.
        // Distinct per-step K/V rows make failure to preserve old rows
        // observable in the final reference comparison.
        KernelCase::attention_gqa(4, 2, 8, 20, 16),
        // Standard split-half Q/K RoPE folded into attention and K-cache
        // persistence. Four steps make incorrect cached rotation observable.
        KernelCase::fused_rope_attention_gqa(4, 2, 8, 4, 40),
        // Full decode boundary: BF16 Q/K/V projection, standard RoPE,
        // attention, and rotated K/V persistence in one launch. Each
        // projection exceeds the production BF16 promotion threshold.
        KernelCase::fused_decode_qkv_rope_attention(20, 10, 32, 320, 4, 41),
        // Qwen 2/2.5 learned Q/K/V projection biases folded into the same
        // exact projection-to-attention launch.
        KernelCase::fused_decode_qkv_bias_rope_attention(28, 4, 128, 1024, 4, 46),
        // Gemma 2 keeps standard RoPE but applies a checkpoint-defined tanh
        // cap to scaled attention scores. The stress-scaled Q/K weights make
        // that nonlinear path numerically observable in four decode steps.
        KernelCase::fused_decode_qkv_gemma2_softcap_attention(4, 2, 1024, 4, 45),
        // Qwen 3 decode boundary adds learned per-head Q/K RMSNorm between
        // projection and RoPE without materializing either normalized tensor.
        KernelCase::fused_decode_qkv_qk_norm_rope_attention(16, 8, 128, 1024, 4, 42),
        // Gemma 3 global-attention boundary adds factor-8 linear RoPE at its
        // production 256-wide head and maximum 1024-thread GQA block.
        KernelCase::fused_decode_qkv_qk_norm_linear_rope_attention(4, 1, 256, 1152, 4, 8.0, 43),
        // Llama 3 decode boundary folds the canonical static per-pair
        // factor-8 wavelength schedule into the same projection/attention
        // launch at its production 32Q/8KV/128-wide head topology.
        KernelCase::fused_decode_qkv_llama3_rope_attention(32, 8, 128, 1024, 4, 44),
        // True multi-request decode — distinct rows and independent caches
        // exercise the packed metadata ABI and the batched GQA kernel's
        // attention-owned K/V persistence.
        KernelCase::attention_batched_gqa(3, 4, 2, 8, 3, 23),
        // Ragged multi-request prefill — unequal request spans share one
        // model pass while retaining isolated causal KV histories.
        KernelCase::attention_ragged_prefill_gqa(&[2, 4, 3], 4, 2, 8, 25),
        // Fused MatMul→SiLU — the re-enabled (MatMul, Elementwise) fusion.
        // Launches `smid_fused_<head>` under SMID_FUSED_MATMUL=1; per-node
        // matmul+silu otherwise. m=1 is the decode shape (the hardest case
        // for the 2D grid: grid_y=1, one row of threads).
        KernelCase::fused_matmul_silu(1, 16, 8, 20),
        // Fused MatMul→SiLU at a prefill-ish row count (grid_y > 1).
        KernelCase::fused_matmul_silu(8, 32, 16, 21),
        // Production precision path: f32 activation tiles + bf16 weights,
        // WMMA accumulation, and SiLU applied inside the fused kernel. M=2
        // stays outside the deliberate single-row GEMV dispatch tier.
        KernelCase::fused_matmul_silu_bf16ab(2, 320, 320, 22),
        // Qwen-family attention projection: WMMA matmul plus learned column
        // bias in the masked output store, with both named resources loaded.
        KernelCase::fused_matmul_bias_bf16ab(2, 320, 320, 26),
        // Long-K decode down-projection discriminator. This exceeds the BF16
        // promotion threshold and strict L1 requires the split-K partial and
        // stable reduction kernels to launch physically.
        KernelCase::fused_matmul_add_bf16ab_splitk(2, 160, 640, 2, 49),
        KernelCase::fused_matmul_add_bf16ab_splitk(2, 160, 640, 4, 50),
        KernelCase::fused_matmul_add_bf16ab_splitk(2, 160, 640, 8, 51),
        // Exact production path: F32 activations with BF16 weights. Cover
        // both the fused decode GEMV (M=1) and tiled prefill (M=16) symbols.
        KernelCase::fused_matmul_silu_bf16w(1, 320, 320, 28),
        KernelCase::fused_matmul_silu_bf16w(16, 320, 320, 29),
        KernelCase::fused_matmul_bias_bf16w(1, 320, 320, 30),
        KernelCase::fused_matmul_bias_bf16w(16, 320, 320, 31),
        // Second gated-MLP boundary: exact BF16 up projection multiplied by
        // the already-activated gate in its sole output store.
        KernelCase::fused_matmul_mul_bf16w(1, 320, 320, 32),
        KernelCase::fused_matmul_mul_bf16w(16, 320, 320, 33),
        // Exact projection + residual boundaries at decode and prefill M.
        KernelCase::fused_matmul_add_bf16w(1, 320, 320, 34),
        KernelCase::fused_matmul_add_bf16w(16, 320, 320, 35),
        // One exact multi-output launch for unbiased Q/K/V. The trailing
        // elementwise sum makes all three projection results observable. M=8
        // is the continuous-batch discriminator for the optional low-M tiled
        // route; M=1 and M=16 retain decode/prefill boundary coverage.
        KernelCase::fused_qkv_bf16w(1, 320, 320, 36),
        KernelCase::fused_qkv_bf16w(8, 320, 320, 47),
        KernelCase::fused_qkv_bf16w(16, 320, 320, 37),
        // Qwen-family learned-bias Q/K/V in one exact multi-output launch.
        KernelCase::fused_qkv_bias_bf16w(1, 320, 320, 38),
        KernelCase::fused_qkv_bias_bf16w(8, 320, 320, 48),
        KernelCase::fused_qkv_bias_bf16w(16, 320, 320, 39),
    ]
}

async fn cmd_component_tests_kernels(
    upload_on_failure: bool,
    run_id: String,
    only_tags: Vec<String>,
) -> Result<()> {
    let mut cases = l1_kernel_cases();
    if !only_tags.is_empty() {
        let available = cases
            .iter()
            .map(|case| case.tag.as_str())
            .collect::<std::collections::BTreeSet<_>>();
        let unknown = only_tags
            .iter()
            .filter(|tag| !available.contains(tag.as_str()))
            .cloned()
            .collect::<Vec<_>>();
        anyhow::ensure!(
            unknown.is_empty(),
            "L1 tag filter matched no case family for: {} (available: {})",
            unknown.join(", "),
            available.into_iter().collect::<Vec<_>>().join(", ")
        );
        cases.retain(|case| only_tags.contains(&case.tag));
        println!(
            "component-tests/kernels selected tags={} cases={}",
            only_tags.join(","),
            cases.len()
        );
    }
    let total = cases.len();
    let report = smid_component_tests::run_kernel_verifier(&run_id, cases)?;
    println!(
        "component-tests/kernels run_id={} total={} passed={} failed={}",
        run_id, total, report.passed, report.failed,
    );
    if report.failed == 0 {
        return Ok(());
    }

    // Failed: emit the per-mismatch summary inline so the onstart log
    // carries a quick-look diagnosis even when the upload step is off.
    for m in &report.diff_report.mismatches {
        println!(
            "  fail case={} kernel={} tag={} shape={:?} max_abs={:.3e} max_rel={:.3e} error={}",
            m.case_name,
            m.kernel_name,
            m.tag,
            m.shape,
            m.max_abs_error,
            m.max_rel_error,
            m.error.as_deref().unwrap_or("none"),
        );
    }

    if upload_on_failure {
        use smid_storage::FailureCapture;
        let s = open_storage().await?;
        let store = smid_storage::FailureStore::new(s);
        let component_tags: Vec<String> = report
            .diff_report
            .mismatches
            .iter()
            .map(|m| m.tag.clone())
            .collect();
        let kd_key = store.put_kernel_diff(&report.diff_report).await?;
        let mut repro_key: Option<String> = None;
        let mut repro_keys = Vec::with_capacity(report.reproducers.len());
        for (index, r) in report.reproducers.iter().enumerate() {
            if index == 0 {
                repro_key = Some(store.put_reproducer(&run_id, r).await?);
            }
            repro_keys.push(store.put_indexed_reproducer(&run_id, index, r).await?);
        }

        // Capture the emitted `.cu` + `.ptx` + nvcc log for the *first*
        // failing case. The kernel diff alone doesn't tell us whether
        // the bug was in the emitted source or in nvcc's translation —
        // these three files do, and they're cheap to include. We pick
        // the first failure (rather than rerunning all) because L1
        // failures on the GPU box tend to be the same kernel template
        // missing the same lowering across the suite.
        let (cu_key, ptx_key, compile_log_key) =
            match upload_first_failure_artifacts(&store, &run_id).await {
                Ok(keys) => keys,
                Err(e) => {
                    eprintln!(
                        "warning: failed to upload .cu/.ptx/compile_log: {e}. \
                         continuing with capture without them."
                    );
                    (None, None, None)
                }
            };

        let smid_git_sha = std::env::var("SMID_GIT_SHA").unwrap_or_else(|_| "unknown".into());
        let summary = format!("L1 kernels: {} of {} cases failed", report.failed, total);
        let capture = FailureCapture {
            run_id: run_id.clone(),
            campaign: std::env::var("SMID_CAMPAIGN").unwrap_or_else(|_| "n/a".into()),
            layer: "L1".into(),
            component_tags,
            summary,
            captured_at: chrono::Utc::now(),
            log_keys: vec![],
            kernel_diff_key: Some(kd_key),
            compile_log_key,
            reproducer_key: repro_key,
            reproducer_keys: repro_keys,
            cu_source_key: cu_key,
            ptx_key,
            smid_git_sha,
        };
        store.put_capture(&capture).await?;
        println!("uploaded capture to {}", capture.storage_key());
    }
    anyhow::bail!("L1 kernels: {} of {} cases failed", report.failed, total);
}

/// Build a representative MatMul module that mirrors the L1 suite's
/// first failing shape, emit codegen artifacts for it, and upload the
/// resulting `.cu` + `.ptx` + compile_log to the failure store.
///
/// Returns `(cu_source_key, ptx_key, compile_log_key)`. Any of these
/// can be `None` — e.g. PTX is `None` on a box without nvcc, in which
/// case the compile_log still carries the diagnostic so the bundle is
/// self-describing.
async fn upload_first_failure_artifacts<S: smid_storage::ObjectStore>(
    store: &smid_storage::FailureStore<S>,
    run_id: &str,
) -> Result<(Option<String>, Option<String>, Option<String>)> {
    use smid_codegen_cuda::emitter::{emit_artifacts, WeightMap};
    use smid_component_tests::KernelCase;

    // Use the smallest case from the L1 suite as the representative.
    // Smaller is faster to compile; we just want the codegen path to
    // exercise.
    let case = KernelCase::matmul_f32(1, 4, 4, 0);
    let arch = std::env::var("SMID_ARCH").unwrap_or_else(|_| "sm_80".into());
    let artifacts = emit_artifacts(&case.module, &WeightMap::new(), &arch);

    let cu_key = store
        .put_cu_source(run_id, artifacts.cu_source.into_bytes())
        .await
        .ok();
    let ptx_key = if let Some(ptx) = artifacts.ptx {
        store.put_ptx(run_id, ptx.into_bytes()).await.ok()
    } else {
        None
    };
    let compile_log_key = store
        .put_compile_log(run_id, artifacts.compile_log.into_bytes())
        .await
        .ok();
    Ok((cu_key, ptx_key, compile_log_key))
}

fn l2_module_cases() -> Vec<smid_component_tests::ModuleCase> {
    use smid_component_tests::ModuleCase;

    // Suite covers each op-kind the codegen emits a kernel for. The
    // L1 pass-rate we already have (MatMul) tells us the harness works;
    // this is where we discover bugs in the codegen paths that have
    // never been exercised on a real GPU before.
    vec![
        // MatMul (already passing on GPU — sanity)
        ModuleCase::two_layer_matmul_f32(4, 0),
        ModuleCase::two_layer_matmul_f32(8, 1),
        ModuleCase::two_layer_matmul_f32(16, 2),
        // Softmax — attention scoring; emit_softmax_kernel
        ModuleCase::softmax_f32(8, 10),
        ModuleCase::softmax_f32(64, 11),
        // RMSNorm — transformer block input norm; emit_norm_kernel
        ModuleCase::rms_norm_f32(8, 20),
        ModuleCase::rms_norm_f32(128, 21),
        // Elementwise (Silu activation); emit_elementwise_kernel
        ModuleCase::silu_f32(8, 30),
        ModuleCase::silu_f32(128, 31),
        // Reduce (sum)
        ModuleCase::reduce_sum_f32(64, 40),
        // Gather (embedding lookup)
        ModuleCase::gather_f32(8, 50),
        // RoPE (rotary position embedding)
        ModuleCase::rope_f32(16, 60),
        // Gemma 3 global attention: asymmetric GQA Q/K branches each cross
        // weighted per-head RMSNorm into factor-8 linear RoPE.
        ModuleCase::gemma3_qk_norm_linear_rope_f32(4, 61),
        // Real-family attention topologies. Non-zero positions make rotary
        // schedules observable; each Attention runs with a request-local KV
        // cache so strict L2 must launch CUDA rather than the cacheless CPU
        // shortcut.
        ModuleCase::llama_mistral_standard_rope_gqa_f32(17, 62),
        ModuleCase::llama3_scaled_rope_gqa_f32(8192, 63),
        ModuleCase::qwen2_biased_qkv_rope_gqa_f32(29, 64),
        // MatMul → Silu epilogue fusion path
        ModuleCase::matmul_silu_f32(8, 70),
    ]
}

async fn cmd_component_tests_fingerprint(upload_on_failure: bool, run_id: String) -> Result<()> {
    let cases = l2_module_cases();
    let total = cases.len();
    let report = smid_component_tests::run_self_consistency_suite(&run_id, cases)?;
    println!(
        "component-tests/fingerprint run_id={} total={} passed={} failed={}",
        run_id, total, report.passed, report.failed,
    );
    if report.failed == 0 {
        return Ok(());
    }

    for d in &report.divergences {
        println!(
            "  fail case={} node={} reason={}",
            d.case_name, d.node_index, d.reason
        );
    }

    if upload_on_failure {
        use smid_storage::FailureCapture;
        let s = open_storage().await?;
        let store = smid_storage::FailureStore::new(s.clone());
        let smid_git_sha = std::env::var("SMID_GIT_SHA").unwrap_or_else(|_| "unknown".into());

        // Upload the per-case fingerprints as side artefacts so the
        // operator can diff them offline. Two files per failing case:
        // `runs/<run_id>/fingerprint/<case>-reference.json` and
        // `runs/<run_id>/fingerprint/<case>-real.json`.
        use smid_storage::backend::ObjectStore;
        for d in &report.divergences {
            if !d.reference_fp_json.is_empty() {
                let _ = s
                    .put(
                        &format!("runs/{run_id}/fingerprint/{}-reference.json", d.case_name),
                        d.reference_fp_json.clone(),
                    )
                    .await;
            }
            if !d.real_fp_json.is_empty() {
                let _ = s
                    .put(
                        &format!("runs/{run_id}/fingerprint/{}-real.json", d.case_name),
                        d.real_fp_json.clone(),
                    )
                    .await;
            }
        }

        let summary = format!(
            "L2 fingerprint: {} of {} cases diverged ({})",
            report.failed,
            total,
            report
                .divergences
                .iter()
                .map(|d| format!("{}@node{}={}", d.case_name, d.node_index, d.reason))
                .collect::<Vec<_>>()
                .join(", "),
        );
        let capture = FailureCapture {
            run_id: run_id.clone(),
            campaign: std::env::var("SMID_CAMPAIGN").unwrap_or_else(|_| "n/a".into()),
            layer: "L2".into(),
            component_tags: vec!["fingerprint:module-self-consistency".into()],
            summary,
            captured_at: chrono::Utc::now(),
            log_keys: vec![],
            kernel_diff_key: None,
            compile_log_key: None,
            reproducer_key: None,
            reproducer_keys: vec![],
            cu_source_key: None,
            ptx_key: None,
            smid_git_sha,
        };
        store.put_capture(&capture).await?;
        println!("uploaded capture to {}", capture.storage_key());
    }

    anyhow::bail!(
        "L2 fingerprint: {} of {} cases diverged",
        report.failed,
        total
    );
}

async fn cmd_component_tests_confidence(
    run_id: String,
    upload: bool,
    output: PathBuf,
    measured_pairs: u32,
    warmup_pairs: u32,
    steps_per_trial: u32,
) -> Result<()> {
    let l1_total = l1_kernel_cases().len();
    cmd_component_tests_kernels(true, run_id.clone(), Vec::new()).await?;
    let l2_total = l2_module_cases().len();
    cmd_component_tests_fingerprint(true, run_id.clone()).await?;

    let (megakernel_matrix, batched_megakernel_matrix) =
        smid_component_tests::run_decode_megakernel_matrices_ab(
            measured_pairs,
            warmup_pairs,
            steps_per_trial,
            &[2, 4, 8, 16, 32],
        )?;
    let megakernel = megakernel_matrix
        .cases
        .iter()
        .find(|case| case.topology == "qwen3-qkv-qk-rmsnorm-rope-attention")
        .cloned();
    let mut experiment_failures = Vec::new();
    let exact_prefill =
        match smid_component_tests::run_exact_prefill_tiling_ab(measured_pairs, warmup_pairs) {
            Ok(report) => Some(report),
            Err(error) => {
                experiment_failures.push(smid_component_tests::ConfidenceExperimentFailure {
                    experiment: "exact-prefill",
                    topology: None,
                    batch_size: None,
                    error: format!("{error:#}"),
                });
                None
            }
        };
    let packed_bf16_gemv =
        match smid_component_tests::run_packed_bf16_gemv_ab(measured_pairs, warmup_pairs) {
            Ok(report) => Some(report),
            Err(error) => {
                experiment_failures.push(smid_component_tests::ConfidenceExperimentFailure {
                    experiment: "packed-bf16-gemv",
                    topology: None,
                    batch_size: None,
                    error: format!("{error:#}"),
                });
                None
            }
        };
    let greedy_prefill =
        match smid_component_tests::run_greedy_prefill_boundary_ab(measured_pairs, warmup_pairs) {
            Ok(report) => Some(report),
            Err(error) => {
                experiment_failures.push(smid_component_tests::ConfidenceExperimentFailure {
                    experiment: "greedy-prefill",
                    topology: None,
                    batch_size: None,
                    error: format!("{error:#}"),
                });
                None
            }
        };
    let failure_count = megakernel_matrix.failures.len()
        + batched_megakernel_matrix.failures.len()
        + exact_prefill
            .as_ref()
            .map(|report| report.failures.len())
            .unwrap_or(0)
        + packed_bf16_gemv
            .as_ref()
            .map(|report| report.failures.len())
            .unwrap_or(0)
        + experiment_failures.len();
    let report = serde_json::json!({
        "schema": "smid.confidence-batch.v2",
        "run_id": run_id,
        "campaign": std::env::var("SMID_CAMPAIGN").unwrap_or_else(|_| "local".into()),
        "git_sha": std::env::var("SMID_GIT_SHA").unwrap_or_else(|_| "unknown".into()),
        "captured_at": chrono::Utc::now(),
        "gpu_sku": megakernel_matrix.gpu_sku.clone(),
        "l1": {
            "total": l1_total,
            "passed": l1_total,
            "failed": 0,
        },
        "l2": {
            "total": l2_total,
            "passed": l2_total,
            "failed": 0,
        },
        "megakernel_ab": megakernel,
        "megakernel_matrix_ab": megakernel_matrix,
        "batched_megakernel_matrix_ab": batched_megakernel_matrix,
        "exact_prefill_tiling_ab": exact_prefill,
        "packed_bf16_gemv_ab": packed_bf16_gemv,
        "greedy_prefill_ab": greedy_prefill,
        "experiment_failures": experiment_failures,
    });
    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create confidence output directory {}", parent.display()))?;
    }
    let encoded = serde_json::to_vec_pretty(&report)?;
    std::fs::write(&output, &encoded)
        .with_context(|| format!("write confidence result {}", output.display()))?;

    let speedup = report["megakernel_matrix_ab"]["cases"]
        .as_array()
        .and_then(|cases| {
            cases
                .iter()
                .filter_map(|case| case["speedup"].as_f64())
                .reduce(f64::min)
        })
        .unwrap_or(0.0);
    println!(
        "component-tests/confidence run_id={} l1={}/{} l2={}/{} megakernel_min_family_speedup={:.4} batched_megakernel_min_speedup={:.4} exact_prefill_k32_speedup={:.4} packed_bf16_gemv_speedup={:.4} greedy_prefill_speedup={:.4} output={}",
        report["run_id"].as_str().unwrap_or("unknown"),
        l1_total,
        l1_total,
        l2_total,
        l2_total,
        speedup,
        report["batched_megakernel_matrix_ab"]["cases"]
            .as_array()
            .and_then(|cases| cases.iter().filter_map(|case| case["speedup"].as_f64()).reduce(f64::min))
            .unwrap_or(0.0),
        report["exact_prefill_tiling_ab"]["geometric_mean_speedup"]
            .as_f64()
            .unwrap_or(0.0),
        report["packed_bf16_gemv_ab"]["geometric_mean_speedup"]
            .as_f64()
            .unwrap_or(0.0),
        report["greedy_prefill_ab"]["speedup"].as_f64().unwrap_or(0.0),
        output.display(),
    );
    if upload {
        use smid_storage::backend::ObjectStore;
        let key = format!(
            "runs/{}/confidence.json",
            report["run_id"].as_str().unwrap_or("unknown")
        );
        open_storage().await?.put(&key, encoded).await?;
        println!("uploaded confidence result to {key}");
    }
    anyhow::ensure!(
        failure_count == 0,
        "confidence batch retained {failure_count} failed experiment cell(s) in {}",
        output.display()
    );
    Ok(())
}

async fn cmd_storage_vastai_orphans(destroy: bool, confirm_destroy: bool) -> Result<()> {
    // We only touch instances whose label starts with `smid-`. This is a
    // hard rule so the operator can't accidentally clobber other tenants
    // on the same vast.ai account (e.g. the user's `rullur-builder`).
    let client = vastai_client::VastAiClient::from_env()?;
    let instances = client.list_instances().await?;

    let mut smid_orphans: Vec<(i64, String, String, f64)> = Vec::new();
    let mut other_kept: usize = 0;
    for inst in instances {
        if inst.label.starts_with("smid-") {
            smid_orphans.push((inst.id, inst.state().to_owned(), inst.label, inst.dph_total));
        } else if !inst.label.is_empty() {
            other_kept += 1;
        }
    }

    println!(
        "{} smid-labelled instance(s); {} non-smid instance(s) skipped",
        smid_orphans.len(),
        other_kept
    );
    for (id, state, label, dph) in &smid_orphans {
        println!("  id={id} state={state:8} ${:.4}/h label={label}", dph);
    }
    if !destroy || smid_orphans.is_empty() {
        if !destroy && !smid_orphans.is_empty() {
            println!("\n(no --destroy): re-run with --destroy to issue DELETE on each.");
        }
        return Ok(());
    }
    anyhow::ensure!(
        confirm_destroy,
        "--destroy requires --confirm-destroy after reviewing the printed inventory"
    );
    println!("\ndestroying {} instance(s):", smid_orphans.len());
    for (id, _, label, _) in &smid_orphans {
        print!("  id={id} label={label} ... ");
        match client.destroy_instance(*id).await {
            Ok(()) => println!("ok"),
            Err(error) => println!("err {error:#}"),
        }
    }
    Ok(())
}

async fn cmd_storage_volume_layout(root: PathBuf) -> Result<()> {
    let layout = smid_orchestrate::VolumeLayout::new(root);
    println!("Volume layout under {}:", layout.root.display());
    println!("  persistent (never auto-deleted):");
    println!("    {}", layout.hf_cache().display());
    println!("    {}", layout.toolkit().display());
    println!("    {}", layout.smid_cache().display());
    println!("  scratch (wiped on instance teardown):");
    println!("    {}", layout.scratch_root().display());
    println!();
    println!("Protected paths (gc must never touch):");
    for p in layout.protected_paths() {
        println!("  {}", p.display());
    }
    Ok(())
}

async fn cmd_storage_volume_inventory(
    root: PathBuf,
    volume_id: String,
    instance_id: String,
    no_upload: bool,
) -> Result<()> {
    let layout = smid_orchestrate::VolumeLayout::new(&root);
    let inv = smid_orchestrate::VolumeInventory::scan(&layout, &volume_id, &instance_id)?;
    println!(
        "Volume {}: {} file(s), {} bytes under {}/persistent",
        inv.volume_id,
        inv.persistent_files.len(),
        inv.persistent_total_bytes,
        inv.root.display(),
    );
    let json = serde_json::to_vec_pretty(&inv)?;
    if no_upload {
        println!("--no-upload: not writing to Hetzner.");
        println!("{}", String::from_utf8_lossy(&json));
        return Ok(());
    }
    let s = open_storage().await?;
    use smid_storage::backend::ObjectStore;
    s.put(&inv.storage_key(), json).await?;
    println!("uploaded to {}", inv.storage_key());
    Ok(())
}

async fn cmd_telemetry_summary(last: usize) -> Result<()> {
    let s = open_storage().await?;
    let store = smid_storage::TelemetryStore::new(s);
    let mut ids = store.list_run_ids().await?;
    ids.sort();
    ids.reverse();
    let ids: Vec<String> = ids.into_iter().take(last).collect();
    let records = store.get_many(&ids, TELEMETRY_READ_CONCURRENCY).await?;
    println!("# Telemetry summary (last {})\n", records.len());
    println!("| run_id | campaign | gpu | model | outcome | tok/s | mmlu | $ | $/test |");
    println!("|---|---|---|---|---|---|---|---|---|");
    for r in records {
        println!(
            "| {} | {} | {} | {} | {:?} | {:.0} | {:.2} | {:.3} | {:.3} |",
            r.run_id,
            r.campaign,
            r.gpu_sku,
            r.model,
            r.outcome,
            r.throughput_tok_s,
            r.mmlu,
            r.total_cost_usd,
            r.cost_per_successful_test_usd
        );
    }
    Ok(())
}

async fn cmd_telemetry_economics(options: TelemetryEconomicsOptions) -> Result<()> {
    let s = open_storage().await?;
    let store = smid_storage::TelemetryStore::new(s);
    let mut ids = store.list_run_ids().await?;
    ids.sort();
    ids.reverse();

    let ids: Vec<_> = ids.into_iter().take(options.last).collect();
    let mut records = store.get_many(&ids, TELEMETRY_READ_CONCURRENCY).await?;
    records.retain(|record| {
        if options.gpu.as_ref().is_some_and(|v| v != &record.gpu_sku)
            || options.model.as_ref().is_some_and(|v| v != &record.model)
            || options
                .workload
                .as_ref()
                .is_some_and(|v| v != &record.workload)
            || options
                .campaign
                .as_ref()
                .is_some_and(|v| v != &record.campaign)
        {
            return false;
        }
        true
    });

    let windows =
        smid_storage::aggregate_economics(&records, options.group_by.into(), options.target_usd)?;
    if options.json {
        println!("{}", serde_json::to_string_pretty(&windows)?);
    } else {
        print!("{}", render_economics_dashboard(&windows, records.len()));
    }
    Ok(())
}

fn render_economics_dashboard(
    windows: &[smid_storage::EconomicsWindow],
    record_count: usize,
) -> String {
    use std::fmt::Write;

    let mut output = format!(
        "# Campaign economics ({record_count} selected records)\n\n\
         Terminal L0-L3 component successes qualify directly; L4 requires an explicit acceptance policy. \
         Dedup hits do not inflate successes or attempts.\n\n\
         | group | qualified / attempts | ungated L4 success | failed | preempted | ceiling | idle | dedup | unfinished | spend | $ / qualified | success rate | verdict |\n\
         |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n"
    );
    for window in windows {
        let cost = window
            .cost_per_qualified_success_usd
            .map(|value| format!("${value:.4}"))
            .unwrap_or_else(|| "N/A".into());
        let verdict = match window.verdict {
            smid_storage::EconomicsVerdict::Pass => "PASS",
            smid_storage::EconomicsVerdict::Fail => "FAIL",
            smid_storage::EconomicsVerdict::NoEvidence => "NO EVIDENCE",
        };
        writeln!(
            output,
            "| {} | {} / {} | {} | {} | {} | {} | {} | {} | {} | ${:.4} | {} | {:.1}% | {} |",
            window.group,
            window.qualified_successes,
            window.attempted_runs,
            window.unqualified_successes,
            window.failed_runs,
            window.preempted_runs,
            window.cost_ceiling_runs,
            window.idle_timeout_runs,
            window.dedup_hits,
            window.unfinished_runs,
            window.total_cost_usd,
            cost,
            window.qualified_success_rate * 100.0,
            verdict,
        )
        .expect("writing to a String cannot fail");
    }
    if windows.is_empty() {
        output.push_str("\nNo telemetry matched the selected window and filters.\n");
    }
    output
}

async fn cmd_ingest(checkpoint: PathBuf, out: PathBuf) -> Result<()> {
    tracing::info!("ingesting checkpoint: {}", checkpoint.display());
    std::fs::create_dir_all(&out)?;

    let module = smid_ingest::pipeline::ingest(&checkpoint)?;
    module.validate_ssa()?;
    tracing::info!(
        "IR built: {} inputs, {} outputs, {} nodes",
        module.inputs.len(),
        module.outputs.len(),
        module.nodes.len()
    );

    let bytes = smid_ir::archive::serialize(&module)?;
    let ir_path = out.join("module.smid-ir");
    std::fs::write(&ir_path, &bytes)?;
    tracing::info!("IR written to: {}", ir_path.display());

    Ok(())
}

async fn cmd_analyze(ir: PathBuf, checkpoint: PathBuf, target: String) -> Result<()> {
    tracing::info!("analyzing IR: {} for target: {}", ir.display(), target);
    let bytes = std::fs::read(&ir)?;
    let archive = smid_ir::archive::IrArchive::parse(&bytes)?;
    let module = archive.module();
    tracing::info!("loaded IR with {} nodes", module.nodes.len());

    let mut bundle = smid_analysis::bundle::AnalysisBundle::new(module.nodes.len() as u32);

    for node in module.nodes.iter() {
        use smid_ir::ops::ArchivedOp;
        if let ArchivedOp::MatMul(m) = &node.op {
            let rows = m.k.to_native() as usize;
            let cols = m.n.to_native() as usize;

            let data: Vec<f32> = if let Some(name) = m.weight_name.as_ref().map(|s| s.as_str()) {
                tracing::info!("reading real weight: {} ({}x{})", name, rows, cols);
                match smid_ingest::checkpoint::load_tensor_f32(&checkpoint, name) {
                    Ok(d) => d,
                    Err(e) => {
                        tracing::warn!(
                            "failed to read weight {}: {}. using synthetic fallback.",
                            name,
                            e
                        );
                        (0..rows * cols)
                            .map(|i| ((i % 17) as f32 - 8.0) * 0.01)
                            .collect()
                    }
                }
            } else {
                tracing::debug!("no weight_name for node {:?}, using synthetic", node.id);
                (0..rows * cols)
                    .map(|i| ((i % 17) as f32 - 8.0) * 0.01)
                    .collect()
            };

            let analysis = smid_analysis::weight_structure::analyze_matrix(&data, rows, cols)?;
            let mut hash = [0u8; 32];
            hash[0] = node.id.0.to_native() as u8;
            bundle.insert_weight(hash, analysis);
        }
    }

    let bundle_path = ir.with_extension("smid-analysis");
    let bundle_bytes = bundle.to_bytes()?;
    std::fs::write(&bundle_path, &bundle_bytes)?;
    tracing::info!("analysis bundle written to: {}", bundle_path.display());

    Ok(())
}

async fn cmd_select(bundle: PathBuf, target: String) -> Result<()> {
    tracing::info!(
        "running selection: bundle={} target={}",
        bundle.display(),
        target
    );
    let bundle_bytes = std::fs::read(&bundle)?;
    let bundle_archive = smid_analysis::bundle::AnalysisBundleArchive::parse(&bundle_bytes)?;
    let _archived_bundle = bundle_archive.bundle();

    // Phase 1: selection is a no-op CLI (it's done inside compile).
    tracing::info!("selection complete (integrated into compile pipeline)");

    Ok(())
}

async fn cmd_component_tests_compare_hf(
    binary: PathBuf,
    reference: PathBuf,
    atol: f32,
    rtol: f32,
) -> Result<()> {
    use smid_ir::TensorId;
    use smid_runtime::engine::{Engine, RequestKvCache};
    use std::collections::HashMap;

    // 1. Load the smid binary + build engine.
    tracing::info!("compare-hf: loading {}", binary.display());
    let bytes = std::fs::read(&binary)?;
    let archive = smid_ir::binary::SmidBinaryArchive::parse(&bytes)?;
    let engine = Engine::from_binary(&archive)?;

    // 2. Load the HF reference index.
    let index_path = reference.join("index.json");
    let index_raw = std::fs::read_to_string(&index_path)
        .with_context(|| format!("read {}", index_path.display()))?;
    let index: serde_json::Value = serde_json::from_str(&index_raw)?;
    let prompt_token_ids: Vec<u32> = index["prompt_token_ids"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("index.json missing prompt_token_ids"))?
        .iter()
        .map(|v| v.as_u64().unwrap_or(0) as u32)
        .collect();
    if prompt_token_ids.is_empty() {
        anyhow::bail!("index.json prompt_token_ids is empty");
    }
    println!("prompt has {} tokens", prompt_token_ids.len());

    // 3. Pull the HF logits dump. Shape is `(1, seq_len, vocab)`
    // little-endian f32. We compare smid's last-step logits to
    // the corresponding sequence slot.
    let logits_meta = index["captures"]["logits"]
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("index.json captures.logits missing"))?;
    let shape: Vec<usize> = logits_meta["shape"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("logits.shape missing"))?
        .iter()
        .map(|v| v.as_u64().unwrap_or(0) as usize)
        .collect();
    if shape.len() != 3 {
        anyhow::bail!("expected logits shape (1, seq, vocab), got {:?}", shape);
    }
    let (seq_len, vocab) = (shape[1], shape[2]);
    let logits_path = reference.join(logits_meta["path"].as_str().unwrap_or("logits.bin"));
    let logits_bytes = std::fs::read(&logits_path)?;
    let hf_logits_flat: Vec<f32> = logits_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if hf_logits_flat.len() != seq_len * vocab {
        anyhow::bail!(
            "logits.bin len {} != seq*vocab {}",
            hf_logits_flat.len(),
            seq_len * vocab
        );
    }
    if seq_len != prompt_token_ids.len() {
        anyhow::bail!(
            "logits seq_len {} != prompt token count {}",
            seq_len,
            prompt_token_ids.len()
        );
    }

    // 4. Run smid's engine over the prompt tokens, capture the
    // last-step logits via the same observer hook the sampling path
    // uses.
    let mut cache = RequestKvCache::new();
    let module = engine.module();
    let input_tensor = module
        .inputs
        .first()
        .copied()
        .ok_or_else(|| anyhow::anyhow!("module has no inputs"))?;
    let mut smid_logits: Option<Vec<f32>> = None;
    for (pos, &tok) in prompt_token_ids.iter().enumerate() {
        let mut inputs = HashMap::<TensorId, Vec<f32>>::new();
        inputs.insert(input_tensor, vec![tok as f32]);
        let l = engine.run_module_with_kv_cache_logits(&inputs, pos as u32, &mut cache)?;
        if pos == prompt_token_ids.len() - 1 {
            smid_logits = Some(l);
        }
    }
    let smid_logits = smid_logits.ok_or_else(|| anyhow::anyhow!("engine never produced logits"))?;

    // 4b. Parity check: multi-token prefill should produce
    // numerically identical logits to the per-token loop above. If
    // the two diverge here we know the multi-token RoPE / attention
    // helpers regressed before we even compare to HF.
    {
        let mut prefill_cache = RequestKvCache::new();
        let prefill_logits =
            engine.run_module_prefill_with_kv_cache(&prompt_token_ids, 0, &mut prefill_cache)?;
        let parity =
            smid_component_tests::reference::compare(&prefill_logits, &smid_logits, 1e-3, 1e-4);
        println!(
            "multi-token-prefill vs per-token parity: passed={} max_abs={:.3e} (idx {})",
            parity.passed, parity.max_abs_error, parity.max_abs_index
        );
        if !parity.passed {
            for s in parity.mismatched_samples.iter().take(4) {
                println!(
                    "  PARITY i={} prefill={:.6} per_token={:.6} abs={:.3e}",
                    s.index, s.smid, s.reference, s.abs_diff
                );
            }
        }
    }

    // 5. Slice the HF logits to the last sequence position.
    let last_start = (seq_len - 1) * vocab;
    let hf_last = &hf_logits_flat[last_start..last_start + vocab];

    // 6. Diff with the existing `reference::compare` helper.
    let result =
        smid_component_tests::reference::compare(&smid_logits, hf_last, rtol as f64, atol as f64);
    println!(
        "last-step logits diff: passed={} max_abs={:.3e} (idx {}) max_rel={:.3e}",
        result.passed, result.max_abs_error, result.max_abs_index, result.max_rel_error
    );
    for s in result.mismatched_samples.iter().take(8) {
        println!(
            "  i={} smid={:.6} hf={:.6} abs={:.3e} rel={:.3e}",
            s.index, s.smid, s.reference, s.abs_diff, s.rel_diff
        );
    }
    let smid_argmax = smid_logits
        .iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
            if v > bv {
                (i, v)
            } else {
                (bi, bv)
            }
        })
        .0;
    let hf_argmax = hf_last
        .iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
            if v > bv {
                (i, v)
            } else {
                (bi, bv)
            }
        })
        .0;
    println!("argmax: smid={} hf={}", smid_argmax, hf_argmax);
    if !result.passed {
        anyhow::bail!("compare-hf: logits diverged");
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PackedWeight {
    name: String,
    /// Checkpoint-native tensor order. Hugging Face linear weights are
    /// `[out_features, in_features]`, i.e. `[n, k]` for our MatMul IR.
    shape: Vec<u32>,
}

impl PackedWeight {
    fn element_count(&self) -> Result<usize> {
        self.shape.iter().try_fold(1usize, |count, &dim| {
            count
                .checked_mul(dim as usize)
                .with_context(|| format!("weight {} element count overflow", self.name))
        })
    }

    fn bf16_byte_size(&self) -> Result<u64> {
        let elements = u64::try_from(self.element_count()?)
            .with_context(|| format!("weight {} is too large", self.name))?;
        elements
            .checked_mul(2)
            .with_context(|| format!("weight {} byte size overflow", self.name))
    }
}

fn packed_weight_plan(module: &smid_ir::IrModule) -> Result<Vec<PackedWeight>> {
    use smid_ir::ops::Op;

    let mut plan = Vec::new();
    let mut known_shapes = std::collections::HashMap::<String, Vec<u32>>::new();
    let mut add = |name: &str, shape: Vec<u32>| -> Result<()> {
        if let Some(previous) = known_shapes.get(name) {
            if previous != &shape {
                anyhow::bail!(
                    "weight {name} is required with conflicting shapes {previous:?} and {shape:?}"
                );
            }
            return Ok(());
        }
        known_shapes.insert(name.to_string(), shape.clone());
        plan.push(PackedWeight {
            name: name.to_string(),
            shape,
        });
        Ok(())
    };

    for node in &module.nodes {
        match &node.op {
            Op::MatMul(m) if m.b_is_weight => {
                let name = m.weight_name.as_deref().with_context(|| {
                    format!(
                        "weighted MatMul node {:?} has no checkpoint tensor name",
                        node.id
                    )
                })?;
                add(name, vec![m.n, m.k])?;
            }
            Op::Norm(n) => {
                if let Some(name) = n.gamma_name.as_deref() {
                    let dim = *n.normalized_shape.last().unwrap_or(&1);
                    add(name, vec![dim])?;
                }
            }
            Op::BiasAdd(b) => add(&b.bias_name, vec![b.dim])?,
            Op::Gather(g) => add(
                "model.embed_tokens.weight",
                vec![g.vocab_size, g.embedding_dim],
            )?,
            _ => {}
        }
    }
    Ok(plan)
}

fn validate_packed_weight_metadata(
    plan: &[PackedWeight],
    metas: &[smid_ingest::checkpoint::TensorMeta],
) -> Result<()> {
    for required in plan {
        let meta = metas
            .iter()
            .find(|meta| meta.name == required.name)
            .with_context(|| {
                format!(
                    "required checkpoint tensor '{}' is missing; refusing to emit a synthetic model",
                    required.name
                )
            })?;
        if meta.shape != required.shape {
            anyhow::bail!(
                "checkpoint tensor '{}' has shape {:?}, expected {:?}; refusing to emit a corrupt model",
                required.name,
                meta.shape,
                required.shape
            );
        }
        if !meta.supports_bf16_packing() {
            anyhow::bail!(
                "checkpoint tensor '{}' has unsupported dtype {:?}; expected BF16, F16, or F32",
                required.name,
                meta.dtype
            );
        }
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CompileMatrixModel {
    model_id: String,
    checkpoint: PathBuf,
    output: PathBuf,
}

#[derive(Debug)]
struct CompileMatrixCell {
    model: CompileMatrixModel,
    reused: bool,
    manifest: Option<ModelManifestEntry>,
    error: Option<String>,
}

fn parse_compile_jobs(value: &str) -> std::result::Result<usize, String> {
    let jobs = value
        .parse::<usize>()
        .map_err(|_| format!("invalid worker count '{value}'; expected an integer from 1 to 4"))?;
    if (1..=4).contains(&jobs) {
        Ok(jobs)
    } else {
        Err(format!(
            "invalid worker count '{value}'; expected an integer from 1 to 4"
        ))
    }
}

fn compile_matrix_output_name(model_id: &str) -> String {
    let mut slug = model_id
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() {
                character.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect::<String>();
    while slug.contains("--") {
        slug = slug.replace("--", "-");
    }
    let slug = slug.trim_matches('-');
    let slug = if slug.is_empty() { "model" } else { slug };
    let digest = blake3::hash(model_id.as_bytes()).to_hex();
    format!("{}-{}", slug, &digest[..8])
}

fn parse_compile_matrix_models(
    specs: &[String],
    output_root: &std::path::Path,
) -> Result<Vec<CompileMatrixModel>> {
    let mut seen = std::collections::BTreeSet::new();
    let mut models = Vec::with_capacity(specs.len());
    for spec in specs {
        let (model_id, checkpoint) = spec
            .split_once('=')
            .with_context(|| format!("invalid --model '{spec}'; expected MODEL_ID=CHECKPOINT"))?;
        let model_id = model_id.trim();
        let checkpoint = checkpoint.trim();
        anyhow::ensure!(!model_id.is_empty(), "--model has an empty model id");
        anyhow::ensure!(
            !checkpoint.is_empty(),
            "--model '{model_id}' has an empty checkpoint path"
        );
        anyhow::ensure!(
            seen.insert(model_id.to_owned()),
            "duplicate --model entry for '{model_id}'"
        );
        let checkpoint = PathBuf::from(checkpoint);
        anyhow::ensure!(
            checkpoint.exists(),
            "checkpoint for '{model_id}' does not exist: {}",
            checkpoint.display()
        );
        models.push(CompileMatrixModel {
            model_id: model_id.to_owned(),
            checkpoint,
            output: output_root.join(compile_matrix_output_name(model_id)),
        });
    }
    Ok(models)
}

fn command_failure_tail(bytes: &[u8]) -> String {
    const MAX_LINES: usize = 24;
    let text = String::from_utf8_lossy(bytes);
    let lines = text.lines().collect::<Vec<_>>();
    lines[lines.len().saturating_sub(MAX_LINES)..].join(" | ")
}

fn run_compile_matrix_cell(
    executable: &std::path::Path,
    model: CompileMatrixModel,
    target: &str,
    force: bool,
    experimental_approx: bool,
) -> CompileMatrixCell {
    let binary = model.output.join("model.smid");
    if binary.exists() && !force {
        let spec = format!("{}={}", model.model_id, binary.display());
        return match inspect_model_manifest_spec(&spec) {
            Ok(manifest) => CompileMatrixCell {
                model,
                reused: true,
                manifest: Some(manifest),
                error: None,
            },
            Err(error) => CompileMatrixCell {
                model,
                reused: false,
                manifest: None,
                error: Some(format!(
                    "existing output failed validation ({error:#}); pass --force to rebuild"
                )),
            },
        };
    }

    let mut command = std::process::Command::new(executable);
    command
        .arg("compile")
        .arg("--checkpoint")
        .arg(&model.checkpoint)
        .arg("--target")
        .arg(target)
        .arg("--out")
        .arg(&model.output)
        .arg("--name")
        .arg(&model.model_id);
    if experimental_approx {
        command.arg("--experimental-approx");
    }
    let output = match command.output() {
        Ok(output) => output,
        Err(error) => {
            return CompileMatrixCell {
                model,
                reused: false,
                manifest: None,
                error: Some(format!("failed to start compiler: {error}")),
            };
        }
    };
    if !output.status.success() {
        let detail = command_failure_tail(&output.stderr);
        return CompileMatrixCell {
            model,
            reused: false,
            manifest: None,
            error: Some(format!("compiler exited with {}: {detail}", output.status)),
        };
    }
    let spec = format!("{}={}", model.model_id, binary.display());
    let (manifest, error) = match inspect_model_manifest_spec(&spec) {
        Ok(manifest) => (Some(manifest), None),
        Err(error) => (
            None,
            Some(format!(
                "compiler output failed publication validation: {error:#}"
            )),
        ),
    };
    CompileMatrixCell {
        model,
        reused: false,
        manifest,
        error,
    }
}

async fn cmd_compile_matrix(
    specs: Vec<String>,
    target: String,
    output_root: PathBuf,
    jobs: usize,
    force: bool,
    dry_run: bool,
    experimental_approx: bool,
) -> Result<()> {
    let models = parse_compile_matrix_models(&specs, &output_root)?;
    if dry_run {
        println!("# Compile matrix plan: target={target} jobs={jobs}");
        for model in &models {
            println!(
                "- {}: {} -> {}",
                model.model_id,
                model.checkpoint.display(),
                model.output.join("model.smid").display()
            );
        }
        println!("\n(dry-run): no compiler process started.");
        return Ok(());
    }
    std::fs::create_dir_all(&output_root)
        .with_context(|| format!("create matrix output root {}", output_root.display()))?;
    let executable = std::env::current_exe().context("resolve current smid executable")?;
    let semaphore = std::sync::Arc::new(tokio::sync::Semaphore::new(jobs));
    let mut tasks = tokio::task::JoinSet::new();
    for model in models {
        let permit = semaphore
            .clone()
            .acquire_owned()
            .await
            .context("compile matrix semaphore closed")?;
        let executable = executable.clone();
        let target = target.clone();
        tasks.spawn_blocking(move || {
            let _permit = permit;
            run_compile_matrix_cell(&executable, model, &target, force, experimental_approx)
        });
    }

    let mut cells = Vec::new();
    while let Some(result) = tasks.join_next().await {
        cells.push(result.context("compile matrix worker panicked")?);
    }
    cells.sort_by(|left, right| left.model.model_id.cmp(&right.model.model_id));

    println!("# Compile matrix: target={target} jobs={jobs}");
    let mut failed = 0usize;
    for cell in &cells {
        let binary = cell.model.output.join("model.smid");
        match &cell.error {
            Some(error) => {
                failed += 1;
                println!("- {}: FAILED — {}", cell.model.model_id, error);
            }
            None => {
                println!(
                    "- {}: {} — {}",
                    cell.model.model_id,
                    if cell.reused { "reused" } else { "compiled" },
                    binary.display()
                );
            }
        }
    }
    let manifests = cells
        .iter()
        .filter_map(|cell| cell.manifest.as_ref())
        .collect::<Vec<_>>();
    if !manifests.is_empty() {
        println!("\nsmid_model_keys:");
        for manifest in &manifests {
            println!(
                "  {}: {}",
                serde_json::to_string(&manifest.model_id)?,
                serde_json::to_string(&manifest.artifact_key)?
            );
        }
        println!("\n# inspected model artifacts:");
        for manifest in &manifests {
            println!(
                "# {}: bytes={} weights={} weight_bytes={}",
                manifest.model_id, manifest.bytes, manifest.weight_tensors, manifest.weight_bytes
            );
        }
    }
    anyhow::ensure!(
        failed == 0,
        "{failed} of {} model-family compile cell(s) failed",
        cells.len()
    );
    Ok(())
}

fn executable_selection_histogram(
    selection: &smid_selection::result::SelectionResult,
) -> Result<std::collections::BTreeMap<String, usize>> {
    let mut counts = std::collections::BTreeMap::new();
    let mut unsupported = std::collections::BTreeMap::<String, Vec<u32>>::new();
    for choice in &selection.choices {
        let name = choice.algorithm.name().to_owned();
        *counts.entry(name.clone()).or_default() += 1;
        // The current CUDA emitter/runtime implements the exact IR operations
        // with custom kernels and fusion groups. Planning-only cuBLASLt and
        // approximation candidates must not be advertised as compiled until
        // they have a selection-aware lowering.
        if !name.starts_with("exact-") {
            unsupported.entry(name).or_default().push(choice.node_id.0);
        }
    }
    anyhow::ensure!(
        unsupported.is_empty(),
        "algorithm selection chose backend(s) without executable lowering: {}",
        unsupported
            .iter()
            .map(|(name, nodes)| format!("{name} at nodes {nodes:?}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    Ok(counts)
}

fn should_analyze_weight_structure(rows: usize, cols: usize, experimental_approx: bool) -> bool {
    experimental_approx && rows.saturating_mul(cols) < 1_000_000
}

async fn cmd_adapter_validate(binary: PathBuf, adapter: String) -> Result<()> {
    use smid_ir::binary::{
        CapabilityManifest, ADAPTER_NATIVE_OPENAI, ADAPTER_VLLM, BINARY_SCHEMA_VERSION,
    };
    let archive = smid_ir::binary::SmidBinaryArchive::open(&binary)
        .with_context(|| format!("open {}", binary.display()))?;
    let meta = archive.metadata();
    anyhow::ensure!(
        meta.schema_version.to_native() == BINARY_SCHEMA_VERSION,
        "unsupported .smid binary schema {}; expected {BINARY_SCHEMA_VERSION}",
        meta.schema_version.to_native()
    );
    let manifest = CapabilityManifest::parse(meta.capabilities_json.as_ref())
        .map_err(|e| anyhow::anyhow!("capability manifest: {e:?}"))?;
    match adapter.as_str() {
        ADAPTER_NATIVE_OPENAI => {
            manifest
                .require_adapter(ADAPTER_NATIVE_OPENAI)
                .map_err(|e| anyhow::anyhow!("{e:?}"))?;
            println!(
                "ok: {} declares adapter `{ADAPTER_NATIVE_OPENAI}` (features={:?})",
                binary.display(),
                manifest.features
            );
        }
        ADAPTER_VLLM => {
            if let Err(err) = manifest.require_adapter(ADAPTER_VLLM) {
                anyhow::bail!(
                    "{err:?}\n\
                     The shared capability manifest exists, but this bundle does not yet \
                     declare `{ADAPTER_VLLM}`. The vLLM adapter consumer is still roadmap \
                     work (ADR 0014); do not claim dual-adapter compatibility."
                );
            }
            println!(
                "ok: {} declares adapter `{ADAPTER_VLLM}` (features={:?})",
                binary.display(),
                manifest.features
            );
            println!(
                "note: capability declared, but no in-tree vLLM consumer is shipped yet"
            );
        }
        other => anyhow::bail!(
            "unknown adapter `{other}`; expected `{ADAPTER_NATIVE_OPENAI}` or `{ADAPTER_VLLM}`"
        ),
    }
    if !meta.target_sku.is_empty() {
        println!(
            "target: {} (sm_{})",
            meta.target_sku.as_str(),
            meta.target_sm.to_native()
        );
    }
    if !meta.selection_summary_json.is_empty() {
        println!(
            "selection_summary: {} bytes",
            meta.selection_summary_json.len()
        );
    }
    if !meta.runtime_policy_json.is_empty() {
        println!(
            "runtime_policy: embedded ({} bytes)",
            meta.runtime_policy_json.len()
        );
    } else {
        println!("runtime_policy: not embedded (env/campaign sidecar may still apply)");
    }
    Ok(())
}

async fn cmd_compile(
    checkpoint: PathBuf,
    target: String,
    out: PathBuf,
    name: Option<String>,
    experimental_approx: bool,
    runtime_policy: Option<PathBuf>,
) -> Result<()> {
    tracing::info!(
        "compiling checkpoint: {} for target: {} into {}",
        checkpoint.display(),
        target,
        out.display()
    );
    std::fs::create_dir_all(&out)?;

    // 1. Ingest → IR.
    let module = smid_ingest::pipeline::ingest(&checkpoint)?;
    module.validate_ssa()?;
    tracing::info!(
        "IR: {} inputs, {} outputs, {} nodes",
        module.inputs.len(),
        module.outputs.len(),
        module.nodes.len()
    );

    // Validate every required checkpoint tensor before analysis or CUDA
    // codegen does expensive work. Missing, malformed, and unsupported
    // tensors are hard errors: a compiler must never substitute synthetic
    // values into a deployable model.
    let packed_weights = packed_weight_plan(&module)?;
    tracing::info!("memory-mapping safetensors shards");
    let ckpt_cache = smid_ingest::checkpoint::CheckpointCache::open(&checkpoint)
        .with_context(|| format!("open checkpoint cache at {}", checkpoint.display()))?;
    validate_packed_weight_metadata(&packed_weights, ckpt_cache.metas())?;
    tracing::info!(
        "checkpoint preflight passed for {} packed tensors",
        packed_weights.len()
    );

    // 2. Analyze → AnalysisBundle + collect weights for constant-folding.
    let mut bundle = smid_analysis::bundle::AnalysisBundle::new(module.nodes.len() as u32);
    let weight_map = smid_codegen_cuda::emitter::WeightMap::new();
    for node in &module.nodes {
        use smid_ir::ops::Op;
        if let Op::MatMul(m) = &node.op {
            let rows = m.k as usize;
            let cols = m.n as usize;

            // Weight-structure analysis only influences experimental
            // approximate selection. In the deployable exact-only path it was
            // pure work: SmolLM2 spent ~30 seconds decoding and scanning 210
            // small matrices, then emitted the same kernels. Skip every scan
            // unless the operator explicitly asks to evaluate approximate
            // candidates; even then retain the existing one-million-element
            // bound to avoid multi-minute checkpoint expansion.
            let analysis = if !should_analyze_weight_structure(rows, cols, experimental_approx) {
                smid_analysis::weight_structure::WeightAnalysis::default()
            } else if let Some(name) = m.weight_name.as_ref() {
                tracing::info!("analyzing weight: {} ({}x{})", name, rows, cols);
                match smid_ingest::checkpoint::load_tensor_f32(&checkpoint, name) {
                    Ok(d) => smid_analysis::weight_structure::analyze_matrix(&d, rows, cols)?,
                    Err(_) => smid_analysis::weight_structure::WeightAnalysis::default(),
                }
            } else {
                smid_analysis::weight_structure::WeightAnalysis::default()
            };
            let mut hash = [0u8; 32];
            hash[0] = node.id.0 as u8;
            bundle.insert_weight(hash, analysis);
        }
    }
    tracing::info!(
        "analysis bundle built, {} weights for constant-folding",
        weight_map.len()
    );

    // 3. Resolve CUDA target (needed for selection cost model).
    let cuda_target = smid_codegen_cuda::CudaTarget::from_sku(&target).ok_or_else(|| {
        anyhow::anyhow!(
            "unsupported CUDA target `{target}`; expected h100-sxm-80gb, h200-sxm-141gb, \
             a100-sxm-40gb, a100-sxm-80gb, l4-24gb, l40s, or an sm_80/sm_89/sm_90 alias"
        )
    })?;

    // 4. Select → SelectionResult.
    let catalog = smid_algorithms::default_catalog();
    let target_desc = smid_algorithms::algorithm::Target {
        // Algorithm applicability uses canonical SKU IDs. Without this,
        // accepted aliases such as `h100` or `sm_90` miss H100-specific
        // cuBLASLt candidates despite having the right bandwidth/SM.
        id: cuda_target.name.clone(),
        hbm_bandwidth_gb_s: cuda_target.hbm_bandwidth_gb_s,
    };
    // Selection must describe executable output, not merely a backend that is
    // present in the dependency graph. cuBLASLt remains planning-only until a
    // selection-aware mixed BF16/F32 runtime lowering exists, so it is not an
    // applicable candidate here. Capabilities otherwise come from the exact
    // requested SM instead of the historical all-targets-look-like-H100
    // default.
    let mut sel_ctx = smid_algorithms::algorithm::Context::cuda(cuda_target.sm, false);
    sel_ctx.allow_unvalidated_approx = experimental_approx;
    if experimental_approx {
        tracing::warn!(
            "--experimental-approx enabled: unvalidated approximation algorithms may be selected"
        );
    }
    let selection = smid_selection::optimizer::select_with_context(
        &module,
        &bundle,
        &catalog,
        &target_desc,
        &sel_ctx,
    )?;
    let selection_histogram = executable_selection_histogram(&selection)?;
    tracing::info!(
        "selection complete: {} choices, total cost: {:.2}, executable algorithms: {:?}",
        selection.choices.len(),
        selection.total_cost(),
        selection_histogram,
    );

    // 5. Tile-shape candidate lookup (planning telemetry only). These entries
    // are not applied until a selection-aware cuBLASLt lowering is wired.
    let tile_db = smid_codegen_cuda::autotune::default_tile_database();
    let arch = cuda_target.arch();
    let mut tiled_nodes = 0u32;
    let mut matmul_nodes = 0u32;
    for node in &module.nodes {
        use smid_ir::ops::Op;
        if let Op::MatMul(m) = &node.op {
            matmul_nodes += 1;
            let key = smid_codegen_cuda::autotune::MatmulKey::with_sku(
                m.m,
                m.n,
                m.k,
                m.a_dtype,
                &arch,
                &cuda_target.name,
            );
            if let Some(cfg) = tile_db.lookup(&key) {
                tracing::info!(
                    "node {:?}: matmul {}x{}x{} -> tile {}x{}x{} ({} TFlops)",
                    node.id,
                    m.m,
                    m.n,
                    m.k,
                    cfg.tile_m,
                    cfg.tile_n,
                    cfg.tile_k,
                    cfg.estimated_tflops
                );
                tiled_nodes += 1;
            }
        }
    }
    tracing::info!(
        "tile-shape lookup: {} / {} matmul nodes matched",
        tiled_nodes,
        matmul_nodes
    );

    // 5. Emit GPU kernels (with constant-folded weights).
    let gpu_out = out.join("cuda");
    let gpu_files = smid_codegen_cuda::emitter::emit_and_compile_with_weights_and_target(
        &module,
        &gpu_out,
        &weight_map,
        &arch,
    )?;
    tracing::info!("GPU codegen emitted {} file(s)", gpu_files.len());
    for path in &gpu_files {
        tracing::info!("  {}", path.display());
    }

    // 6. Build quality fingerprint from calibration set.
    let calibration = smid_analysis::calibration::default_llama_calibration();
    let mut fingerprint = smid_eval::fingerprint::QualityFingerprint::new(
        &calibration.hash,
        0.01, // 1% divergence threshold for Phase 2
    );
    // Phase 2: synthetic expected outputs. In production, these come from
    // running the exact model on the calibration set.
    for sample in &calibration.samples {
        fingerprint.add_expected(&sample.id, &format!("[expected: {}]", sample.prompt));
    }
    let fingerprint_json = fingerprint.to_json()?;
    tracing::info!(
        "quality fingerprint built: {} samples, {} bytes",
        fingerprint.expected_output_hashes.len(),
        fingerprint_json.len()
    );

    // 7. Package → .smid binary with embedded IR + weights.
    let model_name = name.unwrap_or_else(|| {
        checkpoint
            .file_name()
            .and_then(|s| s.to_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| "smid-model".into())
    });
    let mut smid_binary = smid_ir::binary::SmidBinary::new(model_name);
    smid_binary.fingerprint = fingerprint_json;
    smid_binary.target_sku = cuda_target.name.clone();
    smid_binary.target_sm = cuda_target.sm;
    let selection_choices: Vec<serde_json::Value> = selection
        .choices
        .iter()
        .map(|choice| {
            serde_json::json!({
                "node_id": choice.node_id.0,
                "op_kind": format!("{:?}", choice.op_kind),
                "algorithm": choice.algorithm.name(),
                "estimated_cost": choice.estimated_cost,
            })
        })
        .collect();
    smid_binary.selection_summary_json = serde_json::to_vec(&serde_json::json!({
        "schema": "smid.selection-summary.v1",
        "target_sku": cuda_target.name,
        "target_sm": cuda_target.sm,
        "total_cost": selection.total_cost(),
        "algorithm_histogram": selection_histogram,
        "choice_count": selection.choices.len(),
        "choices": selection_choices,
    }))?;
    if let Some(policy_path) = runtime_policy.as_ref() {
        let bytes = std::fs::read(policy_path).with_context(|| {
            format!("read --runtime-policy {}", policy_path.display())
        })?;
        let policy: smid_runtime::policy::RuntimePolicy = serde_json::from_slice(&bytes)
            .with_context(|| format!("parse --runtime-policy {}", policy_path.display()))?;
        policy
            .validate()
            .map_err(anyhow::Error::msg)
            .with_context(|| format!("validate --runtime-policy {}", policy_path.display()))?;
        anyhow::ensure!(
            policy.skus.contains_key(&cuda_target.name),
            "--runtime-policy has no entry for compile target {}",
            cuda_target.name
        );
        smid_binary.runtime_policy_hash = *blake3::hash(&bytes).as_bytes();
        smid_binary.runtime_policy_json = bytes;
        tracing::info!(
            "embedded runtime policy from {} ({} bytes, hash={})",
            policy_path.display(),
            smid_binary.runtime_policy_json.len(),
            blake3::Hash::from(smid_binary.runtime_policy_hash).to_hex()
        );
    } else {
        smid_binary.runtime_policy_json = Vec::new();
        smid_binary.runtime_policy_hash = [0u8; 32];
    }
    smid_binary.capabilities_json = smid_ir::binary::CapabilityManifest::native_exact()
        .to_json_bytes()
        .map_err(|e| anyhow::anyhow!("serialize capability manifest: {e:?}"))?;
    smid_binary
        .validate_capabilities()
        .map_err(|e| anyhow::anyhow!("capability manifest invalid: {e:?}"))?;
    smid_binary
        .require_target_identity()
        .map_err(|e| anyhow::anyhow!("target identity missing: {e:?}"))?;

    // Embed tokenizer.json if present alongside the checkpoint. Without this
    // the server falls back to stringifying raw token IDs.
    let tokenizer_path = checkpoint.join("tokenizer.json");
    if tokenizer_path.exists() {
        match std::fs::read(&tokenizer_path) {
            Ok(bytes) => {
                tracing::info!("embedding tokenizer.json: {} bytes", bytes.len());
                smid_binary.tokenizer = bytes;
            }
            Err(e) => {
                tracing::warn!(
                    "failed to read {}: {}. binary will have no tokenizer.",
                    tokenizer_path.display(),
                    e
                );
            }
        }
    } else {
        tracing::warn!(
            "no tokenizer.json at {}. binary will have no tokenizer.",
            tokenizer_path.display()
        );
    }

    // Embed tokenizer_config.json: holds the Jinja2 chat_template and
    // the bos/eos token strings. Optional — the server formats raw
    // message concatenation when this is absent, which is wrong for any
    // instruct model.
    let tokenizer_config_path = checkpoint.join("tokenizer_config.json");
    if tokenizer_config_path.exists() {
        match std::fs::read(&tokenizer_config_path) {
            Ok(bytes) => {
                tracing::info!("embedding tokenizer_config.json: {} bytes", bytes.len());
                smid_binary.tokenizer_config = bytes;
            }
            Err(e) => {
                tracing::warn!(
                    "failed to read {}: {}. binary will have no chat template.",
                    tokenizer_config_path.display(),
                    e
                );
            }
        }
    }

    // Single-pass write directly into model.smid — no temp file, no
    // intermediate Vec<u8>. The old temp-file approach hit ENOSPC on
    // Mistral-7B (needed 2× 29 GB = 58 GB of disk during the copy);
    // by computing the rkyv payload up-front in a no-I/O walk, we
    // can write header + payload + raw_data in one stream and use
    // exactly the final binary's size on disk.
    //
    // Layout (matches `binary.rs::to_bytes`):
    //   [0..32]                 header (magic, versions, payload_len, padding)
    //   [32..32+payload_len]    rkyv-encoded SmidBinary metadata
    //   [32+payload_len..]      raw_data: IR + weights + kernels
    let ir_bytes = smid_ir::archive::serialize(&module)?;
    let ir_size = ir_bytes.len() as u64;
    // First pass: walk the weight plan, load each tensor once to compute a
    // blake3 content hash (required for CAS honesty), and fix offsets/sizes
    // so the rkyv metadata payload length is known before streaming.
    smid_binary.ir_offset = 0;
    smid_binary.ir_size = ir_size;
    let mut weight_offset = ir_size;
    let weight_data_offset = weight_offset;
    // Weights land in the .smid binary as bf16 (`u16` LE bits), 2
    // bytes per element. Mistral-7B drops from a 29 GB f32 file to
    // ~14 GB, matching the source safetensors size — and the engine's
    // bf16 matmul kernel consumes bf16 weights directly anyway, so
    // there's no precision drop vs the previous f32 pipeline (the
    // f32 form was already being rounded to bf16 at GPU upload time).
    tracing::info!(
        "hashing {} packed weight tensors for content identity",
        packed_weights.len()
    );
    for weight in &packed_weights {
        let byte_size = weight.bf16_byte_size()?;
        let bytes = ckpt_cache
            .load_tensor_bf16_bytes(&weight.name)
            .with_context(|| format!("hash checkpoint tensor '{}'", weight.name))?;
        let expected_bytes = usize::try_from(byte_size)
            .with_context(|| format!("weight {} is too large for this host", weight.name))?;
        if bytes.len() != expected_bytes {
            anyhow::bail!(
                "checkpoint tensor '{}' produced {} bf16 bytes, expected {}; refusing to emit a corrupt model",
                weight.name,
                bytes.len(),
                expected_bytes
            );
        }
        let digest = blake3::hash(&bytes);
        smid_binary
            .weight_entries
            .push(smid_ir::binary::WeightEntry {
                name: weight.name.clone(),
                hash: *digest.as_bytes(),
                shape: weight.shape.clone(),
                dtype: smid_ir::ops::DType::Bf16,
                offset: weight_offset,
                size: byte_size,
            });
        weight_offset += byte_size;
    }
    smid_binary.weight_data_offset = weight_data_offset;
    smid_binary.weight_data_size = weight_offset - weight_data_offset;

    // Kernel offsets — read each kernel file's size (small, ~MB
    // range each) without reading its contents.
    let mut current_offset = weight_offset;
    let mut kernel_sizes: Vec<u64> = Vec::with_capacity(gpu_files.len());
    for (i, path) in gpu_files.iter().enumerate() {
        let size = std::fs::metadata(path)
            .with_context(|| format!("stat kernel {}", path.display()))?
            .len();
        smid_binary
            .kernel_entries
            .push(smid_ir::binary::KernelEntry {
                name: format!("smid_kernel_{}", i),
                offset: current_offset,
                size,
                arch: target.clone(),
            });
        kernel_sizes.push(size);
        current_offset += size;
    }

    tracing::info!(
        "packaged binary: ir={} bytes, weights={} entries ({} bytes), kernels={}",
        ir_size,
        smid_binary.weight_entries.len(),
        smid_binary.weight_data_size,
        smid_binary.kernel_entries.len()
    );

    // Second pass (I/O): open model.smid, write header + rkyv
    // payload, then stream IR + each weight + each kernel directly
    // into the file. No temp file; disk usage == final binary size.
    let binary_path = out.join("model.smid");
    let out_file = std::fs::File::create(&binary_path)?;
    let mut out_writer = std::io::BufWriter::new(out_file);

    use std::io::Write as _;
    let payload = smid_binary
        .to_payload_bytes()
        .map_err(|e| anyhow::anyhow!("serialize metadata: {e:?}"))?;
    let payload_len = payload.len() as u64;
    out_writer.write_all(smid_ir::archive::MAGIC)?;
    out_writer.write_all(&smid_ir::archive::RKYV_MAJOR.to_le_bytes())?;
    out_writer.write_all(&smid_ir::archive::SCHEMA_VERSION.to_le_bytes())?;
    out_writer.write_all(&smid_ir::binary::ARCHIVE_KIND_BINARY.to_le_bytes())?;
    out_writer.write_all(&payload_len.to_le_bytes())?;
    out_writer.write_all(&[0u8; 7])?;
    out_writer.write_all(&payload)?;

    // IR
    out_writer.write_all(&ir_bytes)?;

    // Weights: load each from the mmap'd safetensors and write its
    // f32 bytes straight to the output. Loop matches the first pass
    // by name (deduped) so offsets stay aligned with what the
    // metadata records.
    tracing::info!("shard cache live; weight stream will reuse it");
    let write_weight = |weight: &PackedWeight,
                        w: &mut std::io::BufWriter<std::fs::File>|
     -> Result<()> {
        // bf16 path: when source safetensors are already bf16 the
        // cache returns the bytes by zero-copy; we just dump them
        // into the .smid stream. For f32/f16 sources the cache
        // round-to-nearest-evens to bf16 inline. The runtime's
        // bf16 weight reader on the other side reinterprets these
        // bytes as `__nv_bfloat16` (GPU) or expands to f32 via
        // `bf16_bits_to_f32` (CPU).
        let bytes = ckpt_cache
            .load_tensor_bf16_bytes(&weight.name)
            .with_context(|| format!("load required checkpoint tensor '{}'", weight.name))?;
        let expected_bytes = usize::try_from(weight.bf16_byte_size()?)
            .with_context(|| format!("weight {} is too large for this host", weight.name))?;
        if bytes.len() != expected_bytes {
            anyhow::bail!(
                "checkpoint tensor '{}' produced {} bf16 bytes, expected {}; refusing to emit a corrupt model",
                weight.name,
                bytes.len(),
                expected_bytes
            );
        }
        let digest = blake3::hash(&bytes);
        if let Some(entry) = smid_binary
            .weight_entries
            .iter()
            .find(|entry| entry.name == weight.name)
        {
            anyhow::ensure!(
                entry.hash == *digest.as_bytes(),
                "weight '{}' content changed between hash pass and write pass",
                weight.name
            );
        }
        w.write_all(&bytes)?;
        Ok(())
    };
    for weight in &packed_weights {
        write_weight(weight, &mut out_writer)?;
    }

    // Kernels
    for path in gpu_files.iter() {
        let data = std::fs::read(path)?;
        out_writer.write_all(&data)?;
    }
    out_writer.flush()?;
    drop(out_writer);
    let written = std::fs::metadata(&binary_path)?.len();
    let _ = kernel_sizes;
    tracing::info!(
        ".smid binary written to: {} ({} bytes)",
        binary_path.display(),
        written
    );

    tracing::info!("compile complete");
    Ok(())
}

async fn cmd_serve(
    binary: PathBuf,
    addr: String,
    max_batch_size: Option<usize>,
    kv_cache_tokens: Option<usize>,
    default_max_tokens: Option<u32>,
    max_prefill_tokens_per_pass: Option<usize>,
    max_queued_requests: Option<usize>,
) -> Result<()> {
    tracing::info!("serving binary: {} on {}", binary.display(), addr);
    // mmap instead of std::fs::read so a 14 GB+ .smid doesn't have
    // to fit in RAM as a Vec<u8> on top of the engine's own weight
    // expansion.
    let archive = smid_ir::binary::SmidBinaryArchive::open(&binary)?;
    tracing::info!(
        "mmap'd .smid binary ({} bytes)",
        std::fs::metadata(&binary).map(|m| m.len()).unwrap_or(0)
    );
    tracing::info!(
        "parsed metadata: model={}, kernels={}, weights={}",
        archive.metadata().model_name,
        archive.metadata().kernel_entries.len(),
        archive.metadata().weight_entries.len()
    );

    smid_runtime::server::serve_with_config(
        &addr,
        Some(archive),
        smid_runtime::server::ServeConfig {
            max_batch_size,
            kv_cache_tokens,
            default_max_tokens,
            max_prefill_tokens_per_pass,
            max_queued_requests,
        },
    )
    .await
}

/// Spawn `smid serve --binary <binary> --addr <addr>` as a child process and
/// return the tokio `Child` handle. The caller owns the child and MUST call
/// `start_kill()` + `wait().await` before any other process tries to allocate
/// GPU memory — the child holds its own CUDA context, and only the OS can
/// release it (a tokio task in this process would share our CUDA context and
/// could never free it; see L4 run 6ebcf563 — 67 GiB retained after abort,
/// vLLM OOM'd at load).
///
/// `kill_on_drop(true)` is set as a safety net for the early-return path
/// (e.g. spawn succeeded but the bench then errors out before reaching the
/// explicit kill). Without it, a panic or early `return` would leak the
/// child and its VRAM.
///
/// stdout/stderr are redirected to `/tmp/smid-bench-serve.{stdout,stderr}.log`
/// (sibling of the per-baseline logs the harness already writes to
/// `/tmp/smid-bench-<baseline>.log`) so the L4 onstart's fail_capture trap
/// can pull them on FAIL. Environment is inherited — `SMID_BF16_MATMUL`,
/// `SMID_FUSED_MATMUL`, `SMID_DEVICE_ACTIVATIONS` set on the bench flow
/// through to the child automatically.
async fn spawn_smid_serve_subprocess(
    binary: &std::path::Path,
    addr: &str,
) -> Result<tokio::process::Child> {
    use tokio::process::Command;
    let exe = std::env::current_exe().context("locate current smid binary via current_exe()")?;
    let stdout_path = "/tmp/smid-bench-serve.stdout.log";
    let stderr_path = "/tmp/smid-bench-serve.stderr.log";
    let stdout_log = std::fs::File::create(stdout_path)
        .with_context(|| format!("failed to open smid serve stdout log {stdout_path}"))?;
    let stderr_log = std::fs::File::create(stderr_path)
        .with_context(|| format!("failed to open smid serve stderr log {stderr_path}"))?;
    let mut cmd = Command::new(&exe);
    cmd.arg("serve")
        .arg("--binary")
        .arg(binary)
        .arg("--addr")
        .arg(addr)
        .stdout(std::process::Stdio::from(stdout_log))
        .stderr(std::process::Stdio::from(stderr_log))
        .kill_on_drop(true);
    let child = cmd.spawn().with_context(|| {
        format!(
            "failed to spawn smid serve child ({} serve --binary {} --addr {})",
            exe.display(),
            binary.display(),
            addr
        )
    })?;
    tracing::info!(
        "spawned smid serve child (pid={}) on {addr}; logs -> {stdout_path} + {stderr_path}",
        child.id().unwrap_or(0),
    );
    Ok(child)
}

fn parse_benchmark_baselines(baselines: &str, model_id: &str) -> Result<Vec<smid_bench::Baseline>> {
    let names: Vec<&str> = baselines
        .split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .collect();
    if names.is_empty() {
        anyhow::bail!(
            "at least one benchmark baseline is required (supported: vllm, sglang, trt-llm)"
        );
    }

    let mut seen = std::collections::HashSet::new();
    let mut parsed = Vec::with_capacity(names.len());
    for name in names {
        if !seen.insert(name) {
            anyhow::bail!("duplicate benchmark baseline '{name}'");
        }
        let baseline = match name {
            "vllm" => smid_bench::Baseline::vllm(model_id),
            "sglang" => smid_bench::Baseline::sglang(model_id),
            "trt-llm" => smid_bench::Baseline::trt_llm(),
            other => anyhow::bail!(
                "unknown benchmark baseline '{other}' (supported: vllm, sglang, trt-llm)"
            ),
        };
        parsed.push(baseline);
    }
    Ok(parsed)
}

fn parse_benchmark_workload(workload: &str) -> Result<smid_bench::Workload> {
    match workload {
        "chat-mixed" => Ok(smid_bench::Workload::chat_mixed()),
        "long-context-decode" => Ok(smid_bench::Workload::long_context_decode()),
        "long-prefill" => Ok(smid_bench::Workload::long_prefill()),
        "throughput-batch-2" => Ok(smid_bench::Workload::throughput_batch_2()),
        "throughput-batch-4" => Ok(smid_bench::Workload::throughput_batch_4()),
        "throughput-batch-8" => Ok(smid_bench::Workload::throughput_batch_8()),
        other => anyhow::bail!(
            "unknown benchmark workload '{other}' (supported: chat-mixed, \
             long-context-decode, long-prefill, throughput-batch-2, \
             throughput-batch-4, throughput-batch-8)"
        ),
    }
}

fn benchmark_protocol_for_target(target: &str) -> Result<smid_bench::ReproProtocol> {
    match target {
        "h100-sxm-80gb" => Ok(smid_bench::ReproProtocol::h100()),
        "h200-sxm-141gb" => Ok(smid_bench::ReproProtocol::h200()),
        "a100-sxm-80gb" => Ok(smid_bench::ReproProtocol::a100_80gb()),
        "a100-sxm-40gb" => Ok(smid_bench::ReproProtocol::a100_40gb()),
        "l4-24gb" => Ok(smid_bench::ReproProtocol::l4_24gb()),
        "any-cuda-spot" => Ok(smid_bench::ReproProtocol::any_cuda_spot()),
        other => anyhow::bail!(
            "unknown benchmark target '{other}' (supported: h100-sxm-80gb, \
             h200-sxm-141gb, a100-sxm-80gb, a100-sxm-40gb, l4-24gb, any-cuda-spot)"
        ),
    }
}

async fn cmd_bench(
    binary: PathBuf,
    baselines: String,
    workload: String,
    target: String,
    model_id: Option<String>,
    json_out: Option<PathBuf>,
    min_smid_mmlu: Option<f64>,
) -> Result<()> {
    tracing::info!(
        "benchmarking binary: {} with baselines: {}",
        binary.display(),
        baselines
    );

    // Validate the cheap CLI selectors before opening a multi-GB artifact or
    // spawning anything. A typo must fail before it can consume benchmark
    // setup time or silently substitute a different experiment.
    let workload = parse_benchmark_workload(&workload)?;
    let protocol = benchmark_protocol_for_target(&target)?;
    let _ = parse_benchmark_baselines(&baselines, "__validation_only__")?;
    validate_mmlu_floor(min_smid_mmlu)?;
    let required_fusions = required_fusion_health_from_env()?;
    let max_host_weight_bytes = parse_optional_positive_u64_env("SMID_MAX_HOST_WEIGHT_BYTES")?;

    // Parse the .smid binary ONLY to extract the embedded model name (we
    // don't keep the 15+ GB of weights in memory — both this metadata probe
    // and the subprocess use mmap). Drop the probe mapping immediately.
    let model_name = {
        let archive = smid_ir::binary::SmidBinaryArchive::open(&binary)?;
        tracing::info!(
            "mmap'd .smid binary ({} bytes) for model-name probe",
            std::fs::metadata(&binary)
                .map(|metadata| metadata.len())
                .unwrap_or(0)
        );
        archive.metadata().model_name.to_string()
    };

    // The baselines serve `--model <hf_id>` and download the model from HF on
    // first launch, so they need the HF id (e.g. `Qwen/Qwen2.5-7B-Instruct`) —
    // not the .smid's internal model_name. Fall back to the embedded name when
    // `--model-id` wasn't passed (local-only; the L4 onstart always exports it).
    let model_id = model_id.unwrap_or_else(|| model_name.clone());

    let baseline_list = parse_benchmark_baselines(&baselines, &model_id)?;

    // Spawn the smid server as a CHILD PROCESS, not a tokio task in this
    // process. A tokio task shares the parent's CUDA context — `CudaDevice`
    // is process-global and only released on process exit — so the in-process
    // "server" can never actually free VRAM (run 6ebcf563: 67 GiB retained
    // after `server_handle.abort()`, baselines then OOM'd at load). An
    // out-of-process `smid serve` child gets its own CUDA context, which the
    // OS reclaims when we `start_kill()` (SIGKILL) the child. This mirrors
    // what the L4 onstart already does for the L3 smoke check
    // (main.rs:1044 — `nohup /usr/local/bin/smid serve ...`).
    let port: u16 = 3939;
    let addr = format!("127.0.0.1:{port}");
    let mut server_child = spawn_smid_serve_subprocess(&binary, &addr)
        .await
        .context("L4 requires a live Smid measurement; refusing baseline-only fallback")?;

    // Wait for /health. The engine compiles EAGERLY inside `serve`
    // (Engine::from_binary before the listener binds), and the bf16 JIT of a
    // 7B model is ~60-90s on an H100 — so a 15s window expired before smid was
    // ever listening, leaving `smid_port=None` (smid never measured) AND, worse,
    // letting smid's compile race into VRAM a baseline had already taken (L4 run
    // c6e937a9: 15s health fail → vLLM spawned at 0.9 util → smid compile OOM →
    // CPU fallback). The shared cold-model window lets Smid come up and grab
    // its ~15 GB FIRST on both H100 and slower L4 cold-JIT paths; the
    // baselines do not start until after the measured child is killed below.
    let initial_health = match wait_for_smid_health(
        port,
        std::time::Duration::from_secs(COLD_MODEL_HEALTH_TIMEOUT_S),
        true,
    )
    .await
    {
        Ok(health) => health,
        Err(error) => {
            // Kill the child so its VRAM is released even if engine compilation
            // stalled. Baselines must not run when Smid itself was not measured.
            let _ = server_child.start_kill();
            let _ = server_child.wait().await;
            anyhow::bail!(
                "Smid server health check failed ({error}); refusing baseline-only benchmark"
            );
        }
    };
    if let Some(max_bytes) = max_host_weight_bytes {
        if let Err(error) = validate_host_weight_residency(&initial_health, max_bytes) {
            let _ = server_child.start_kill();
            let _ = server_child.wait().await;
            anyhow::bail!(
                "Smid host-weight residency check failed before measurement ({error}); \
                 refusing baseline-only benchmark"
            );
        }
    }
    let armed_fusions = match arm_required_fusion_health(&initial_health, &required_fusions) {
        Ok(armed) => armed,
        Err(error) => {
            let _ = server_child.start_kill();
            let _ = server_child.wait().await;
            anyhow::bail!(
                "Smid fusion health check failed before measurement ({error}); refusing baseline-only benchmark"
            );
        }
    };
    tracing::info!("smid server healthy on :{port} (engine compiled, GPU-resident)");

    // Measure smid ALONE on the pristine GPU, then KILL THE CHILD PROCESS
    // before any baseline spawns. smid's runtime holds ~67 GiB resident for
    // a 7B model (run 6ebcf563: in-process abort left vLLM only 24 MiB free
    // → vLLM OOM'd at load; same-SKU sequential design requires the OS to
    // actually reclaim the CUDA context). Same-SKU sequential, fully
    // isolated: measure smid → kill child (frees VRAM) → measure baselines
    // on a smid-free card → assemble the report from smid's saved RunResult.
    let measured = smid_bench::run_smid_benchmark(port, &model_name, &workload, &protocol).await;
    let fusion_health_result = if measured.is_ok() && !armed_fusions.is_empty() {
        match wait_for_smid_health(port, std::time::Duration::from_secs(5), true).await {
            Ok(health) => validate_required_fusion_growth(&health, &armed_fusions),
            Err(error) => Err(error.context(
                "Smid fusion health became unavailable after an otherwise successful measurement",
            )),
        }
    } else {
        Ok(())
    };
    // SIGKILL (not SIGTERM) the child: SIGTERM is ignored by a stalled
    // CUDA call (the same signal-ignored hang the L4 onstart hardened
    // against, commit 748dc63). `kill_on_drop=true` is the safety net
    // for the early-return path; explicit kill here is the main one.
    if let Some(pid) = server_child.id() {
        tracing::info!("killing smid serve child (pid={pid}) to free GPU memory");
        let _ = server_child.start_kill();
        let _ = server_child.wait().await;
        tracing::info!("smid serve child (pid={pid}) exited");
    } else {
        tracing::warn!("smid serve child has no pid (already reaped?); skipping kill");
    }
    let smid_pre_measured =
        measured.context("Smid measurement failed; refusing baseline-only benchmark")?;
    fusion_health_result?;
    validate_smid_measurement(&smid_pre_measured, min_smid_mmlu)?;
    tracing::info!(
        "smid measured alone (throughput={:.2} tok/s, mmlu={:.2}); quality floor passed",
        smid_pre_measured.throughput_tok_s,
        smid_pre_measured.mmlu_score
    );
    tracing::info!("sleeping 5s for CUDA context reclaim before baselines");
    tokio::time::sleep(std::time::Duration::from_secs(5)).await;

    let report = smid_bench::run_with_smid(
        &baseline_list,
        &workload,
        &protocol,
        Some(smid_pre_measured),
        &model_name,
    )
    .await?;

    emit_benchmark_report(&report, json_out.as_deref())?;
    Ok(())
}

fn validate_mmlu_floor(min_smid_mmlu: Option<f64>) -> Result<()> {
    if let Some(floor) = min_smid_mmlu {
        anyhow::ensure!(
            floor.is_finite() && (0.0..=100.0).contains(&floor),
            "--min-smid-mmlu must be finite and in 0..=100"
        );
    }
    Ok(())
}

fn validate_smid_measurement(
    measured: &smid_bench::RunResult,
    min_smid_mmlu: Option<f64>,
) -> Result<()> {
    anyhow::ensure!(
        measured.success,
        "Smid pre-baseline measurement reported failure: {}",
        measured.error.as_deref().unwrap_or("no error detail")
    );
    anyhow::ensure!(
        measured.tokens_generated > 0
            && measured.throughput_tok_s.is_finite()
            && measured.throughput_tok_s > 0.0
            && measured.ttft_ms.is_finite()
            && measured.ttft_ms >= 0.0
            && measured.mmlu_score.is_finite()
            && (0.0..=100.0).contains(&measured.mmlu_score),
        "Smid pre-baseline measurement emitted invalid metrics: tokens={} throughput={} ttft_ms={} mmlu={}",
        measured.tokens_generated,
        measured.throughput_tok_s,
        measured.ttft_ms,
        measured.mmlu_score
    );
    let Some(floor) = min_smid_mmlu else {
        return Ok(());
    };
    anyhow::ensure!(
        measured.mmlu_score >= floor,
        "Smid pre-baseline quality gate failed: MMLU {:.2} < required {:.2}; refusing to launch baselines",
        measured.mmlu_score,
        floor
    );
    Ok(())
}

fn emit_benchmark_report(
    report: &smid_bench::Report,
    json_out: Option<&std::path::Path>,
) -> Result<()> {
    if let Some(path) = json_out {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create benchmark report dir {}", parent.display()))?;
        }
        std::fs::write(path, &report.json)
            .with_context(|| format!("write benchmark JSON {}", path.display()))?;
    }
    println!("{}", report.markdown);
    Ok(())
}

fn parse_required_env_flag(name: &str) -> Result<bool> {
    match std::env::var(name) {
        Err(std::env::VarError::NotPresent) => Ok(false),
        Ok(value) if value == "0" => Ok(false),
        Ok(value) if value == "1" => Ok(true),
        Ok(value) => anyhow::bail!("{name} must be 0 or 1, got {value:?}"),
        Err(error) => Err(error).with_context(|| format!("read {name}")),
    }
}

fn parse_optional_positive_u64_env(name: &str) -> Result<Option<u64>> {
    match std::env::var(name) {
        Err(std::env::VarError::NotPresent) => Ok(None),
        Ok(value) => {
            let parsed = value
                .parse::<u64>()
                .with_context(|| format!("{name} must be a positive integer, got {value:?}"))?;
            anyhow::ensure!(parsed > 0, "{name} must be greater than zero");
            Ok(Some(parsed))
        }
        Err(error) => Err(error).with_context(|| format!("read {name}")),
    }
}

fn validate_host_weight_residency(health: &serde_json::Value, max_bytes: u64) -> Result<u64> {
    let actual_bytes = health["host_weight_bytes"].as_u64().with_context(|| {
        "health.host_weight_bytes is missing or not an unsigned integer".to_string()
    })?;
    anyhow::ensure!(
        actual_bytes <= max_bytes,
        "retained host weights use {actual_bytes} bytes, exceeding \
         SMID_MAX_HOST_WEIGHT_BYTES={max_bytes}"
    );
    tracing::info!(
        actual_bytes,
        max_bytes,
        "host-weight residency benchmark contract passed"
    );
    Ok(actual_bytes)
}

#[derive(Debug, Clone, Copy)]
struct RequiredFusionHealth {
    env_name: &'static str,
    label: &'static str,
    plan_field: &'static str,
    launch_field: &'static str,
}

const REQUIRED_FUSION_HEALTH: [RequiredFusionHealth; 5] = [
    RequiredFusionHealth {
        env_name: "SMID_REQUIRE_FUSED_MATMUL_ELEMENTWISE",
        label: "MatMul+Elementwise",
        plan_field: "matmul_elementwise_groups",
        launch_field: "fused_matmul_elementwise",
    },
    RequiredFusionHealth {
        env_name: "SMID_REQUIRE_FUSED_MATMUL_BIAS",
        label: "MatMul+Bias",
        plan_field: "matmul_bias_groups",
        launch_field: "fused_matmul_bias",
    },
    RequiredFusionHealth {
        env_name: "SMID_REQUIRE_FUSED_PARALLEL_MATMUL",
        label: "shared Q/K/V MatMul",
        plan_field: "parallel_matmul_groups",
        launch_field: "fused_parallel_matmul",
    },
    RequiredFusionHealth {
        env_name: "SMID_REQUIRE_FUSED_ROPE_ATTENTION",
        label: "RoPE+Attention",
        plan_field: "rope_attention_groups",
        launch_field: "fused_rope_attention",
    },
    RequiredFusionHealth {
        env_name: "SMID_REQUIRE_FUSED_DECODE_QKV_ROPE_ATTENTION",
        label: "decode QKV+RoPE+Attention",
        plan_field: "decode_qkv_rope_attention_groups",
        launch_field: "fused_decode_qkv_rope_attention",
    },
];

#[derive(Debug, Clone, Copy)]
struct ArmedFusionHealth {
    requirement: RequiredFusionHealth,
    initial_launches: u64,
}

fn required_fusion_health_from_env() -> Result<Vec<RequiredFusionHealth>> {
    REQUIRED_FUSION_HEALTH
        .iter()
        .copied()
        .filter_map(|requirement| {
            parse_required_env_flag(requirement.env_name)
                .map(|enabled| enabled.then_some(requirement))
                .transpose()
        })
        .collect()
}

fn validate_fusion_health(
    health: &serde_json::Value,
    requirement: RequiredFusionHealth,
) -> Result<(u64, u64)> {
    let groups = health["fusion_plan"][requirement.plan_field]
        .as_u64()
        .with_context(|| {
            format!(
                "health.fusion_plan.{} is missing or not an unsigned integer",
                requirement.plan_field
            )
        })?;
    anyhow::ensure!(
        groups > 0,
        "compiled model has no weighted {} fusion groups",
        requirement.label
    );
    let launches = health["cuda_launches"][requirement.launch_field]
        .as_u64()
        .with_context(|| {
            format!(
                "health.cuda_launches.{} is missing or not an unsigned integer",
                requirement.launch_field
            )
        })?;
    Ok((groups, launches))
}

fn arm_required_fusion_health(
    health: &serde_json::Value,
    requirements: &[RequiredFusionHealth],
) -> Result<Vec<ArmedFusionHealth>> {
    requirements
        .iter()
        .copied()
        .map(|requirement| {
            let (groups, initial_launches) = validate_fusion_health(health, requirement)?;
            tracing::info!(
                fusion = requirement.label,
                groups,
                initial_launches,
                "required fusion benchmark contract is armed"
            );
            Ok(ArmedFusionHealth {
                requirement,
                initial_launches,
            })
        })
        .collect()
}

fn validate_required_fusion_growth(
    health: &serde_json::Value,
    armed: &[ArmedFusionHealth],
) -> Result<()> {
    for armed in armed {
        let (_, final_launches) = validate_fusion_health(health, armed.requirement)?;
        anyhow::ensure!(
            final_launches > armed.initial_launches,
            "fused {} launch counter did not advance during measurement \
             (before={}, after={final_launches})",
            armed.requirement.label,
            armed.initial_launches
        );
        tracing::info!(
            fusion = armed.requirement.label,
            initial_launches = armed.initial_launches,
            final_launches,
            "required fusion launch counter advanced"
        );
    }
    Ok(())
}

async fn wait_for_smid_health(
    port: u16,
    timeout: std::time::Duration,
    require_release_ready: bool,
) -> Result<serde_json::Value> {
    let client = reqwest::Client::new();
    let url = format!("http://127.0.0.1:{port}/health");
    let start = std::time::Instant::now();
    let mut last_health = None;
    loop {
        if start.elapsed() > timeout {
            anyhow::bail!(
                "smid /health did not become ready within {timeout:?}; last response: {}",
                last_health.unwrap_or_else(|| "none".into())
            );
        }
        if let Ok(r) = client
            .get(&url)
            .timeout(std::time::Duration::from_secs(1))
            .send()
            .await
        {
            if r.status().is_success() {
                match r.json::<serde_json::Value>().await {
                    Ok(body)
                        if !require_release_ready
                            || (body["engine_ready"] == true
                                && body["execution_target"] == "cuda"
                                && body["tokenizer_ready"] == true
                                && body["chat_template_ready"] == true) =>
                    {
                        return Ok(body);
                    }
                    Ok(body) => last_health = Some(body.to_string()),
                    Err(error) => last_health = Some(format!("invalid JSON: {error}")),
                }
            }
        }
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    }
}

async fn cmd_calibration_list() -> Result<()> {
    let set = smid_analysis::calibration::default_llama_calibration();
    println!("Calibration set: {}", set.name);
    println!("Model: {}", set.model_name);
    println!("Hash: {}", set.hash);
    println!("Samples: {}", set.samples.len());
    for sample in &set.samples {
        println!("  [{}] {} — {}", sample.id, sample.category, sample.prompt);
    }
    Ok(())
}

async fn cmd_calibration_build(input: PathBuf, out: PathBuf, model: String) -> Result<()> {
    tracing::info!(
        "building calibration set from {} -> {} for model {}",
        input.display(),
        out.display(),
        model
    );
    let mut set = smid_analysis::calibration::CalibrationSet::new(
        input.file_name().unwrap_or_default().to_string_lossy(),
        model,
    );

    let entries = std::fs::read_dir(&input)?;
    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) == Some("txt") {
            let id = path
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string();
            let prompt = std::fs::read_to_string(&path)?;
            let category = path
                .parent()
                .and_then(|p| p.file_name())
                .unwrap_or_default()
                .to_string_lossy()
                .to_string();
            set.add(id, prompt, category);
        }
    }

    set.compute_hash();
    set.save(&out)?;
    tracing::info!(
        "built calibration set with {} samples: {}",
        set.samples.len(),
        out.display()
    );
    Ok(())
}

struct AbortTaskOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortTaskOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

fn parse_eval_chat_response(status: reqwest::StatusCode, body: &[u8]) -> Result<String> {
    if !status.is_success() {
        let detail: String = String::from_utf8_lossy(body).chars().take(512).collect();
        anyhow::bail!("eval chat completion returned HTTP {status}: {detail}");
    }

    let response: serde_json::Value =
        serde_json::from_slice(body).context("failed to parse eval chat completion response")?;
    if let Some(message) = response
        .get("error")
        .and_then(|error| error.get("message"))
        .and_then(|message| message.as_str())
    {
        anyhow::bail!("eval chat completion returned an error: {message}");
    }
    let content = response
        .get("choices")
        .and_then(|choices| choices.as_array())
        .and_then(|choices| choices.first())
        .and_then(|choice| choice.get("message"))
        .and_then(|message| message.get("content"))
        .and_then(|content| content.as_str())
        .context("eval chat completion response has no assistant content")?;
    if content.trim().is_empty() {
        anyhow::bail!("eval chat completion response has empty assistant content");
    }
    Ok(content.to_string())
}

async fn request_eval_answer(
    client: &reqwest::Client,
    base_url: &str,
    model: &str,
    prompt: &str,
) -> Result<String> {
    let body = serde_json::json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 16,
        "stream": false,
    });
    let response = client
        .post(format!("{base_url}/v1/chat/completions"))
        .json(&body)
        .timeout(std::time::Duration::from_secs(60))
        .send()
        .await
        .context("failed to send eval chat completion request")?;
    let status = response.status();
    let body = response
        .bytes()
        .await
        .context("failed to read eval chat completion response")?;
    parse_eval_chat_response(status, &body)
}

async fn cmd_eval(binary: PathBuf, suite: String, count: usize, via_server: bool) -> Result<()> {
    tracing::info!(
        "running eval suite '{}' on binary: {} ({} questions, via_server={})",
        suite,
        binary.display(),
        count,
        via_server,
    );

    // Validate binary exists and can be parsed.
    let bytes = std::fs::read(&binary)?;
    let archive = smid_ir::binary::SmidBinaryArchive::parse(&bytes)?;
    tracing::info!(
        "loaded binary: model={}, {} weights, {} kernels",
        archive.metadata().model_name,
        archive.metadata().weight_entries.len(),
        archive.metadata().kernel_entries.len()
    );
    let model_name = archive.metadata().model_name.to_string();

    match suite.as_str() {
        "mmlu" | "mmlu-smoke" => {
            let (accuracy, results) = if via_server {
                tracing::info!("spawning smid server for live MMLU eval");
                let port: u16 = 3940;
                let addr = format!("127.0.0.1:{port}");
                let bytes_for_server = bytes.clone();
                let _server_guard = AbortTaskOnDrop(tokio::spawn(async move {
                    let archive = match smid_ir::binary::SmidBinaryArchive::parse(&bytes_for_server)
                    {
                        Ok(a) => a,
                        Err(e) => {
                            tracing::warn!("failed to re-parse archive for server: {e:?}");
                            return;
                        }
                    };
                    if let Err(e) = smid_runtime::server::serve(&addr, Some(archive)).await {
                        tracing::warn!("smid server exited: {e}");
                    }
                }));
                wait_for_smid_health(port, std::time::Duration::from_secs(15), false).await?;
                let base_url = format!("http://127.0.0.1:{port}");
                let questions = smid_eval::suites::builtin_questions();
                let take = count.min(questions.len());
                let mut results: Vec<smid_eval::suites::MmluResult> = Vec::with_capacity(take);
                let mut correct = 0usize;
                let client = reqwest::Client::new();
                for (index, q) in questions.iter().take(take).enumerate() {
                    let prompt = smid_eval::suites::format_mmlu_prompt(q);
                    let output = request_eval_answer(&client, &base_url, &model_name, &prompt)
                        .await
                        .with_context(|| format!("MMLU question {} failed", index + 1))?;
                    let result = smid_eval::suites::score_mmlu(&output, q.answer);
                    if result.correct {
                        correct += 1;
                    }
                    results.push(result);
                }
                let accuracy = if take == 0 {
                    0.0
                } else {
                    correct as f64 / take as f64
                };
                (accuracy, results)
            } else {
                tracing::info!(
                    "running MMLU smoke test (built-in heuristic model, {} questions)",
                    count
                );
                smid_eval::suites::run_mmlu_builtin(count)?
            };

            println!("MMLU Smoke Test Results");
            println!("=======================");
            println!("Binary: {}", binary.display());
            println!("Model:  {}", archive.metadata().model_name);
            println!("Questions: {}", results.len());
            println!("Accuracy: {:.1}%", accuracy * 100.0);
            println!();

            let mut by_subject: std::collections::HashMap<String, (usize, usize)> =
                std::collections::HashMap::new();
            for r in &results {
                // Determine subject from built-in questions (simplified grouping).
                let entry = by_subject.entry("general".to_string()).or_insert((0, 0));
                entry.1 += 1;
                if r.correct {
                    entry.0 += 1;
                }
            }
            println!("Per-subject breakdown:");
            for (subject, (correct, total)) in &by_subject {
                println!(
                    "  {}: {}/{} ({:.1}%)",
                    subject,
                    correct,
                    total,
                    *correct as f64 / *total as f64 * 100.0
                );
            }

            tracing::info!(
                "eval complete: accuracy {:.1}% (smoke test — real eval requires Phase 2 runtime integration)",
                accuracy * 100.0
            );
        }
        other => {
            anyhow::bail!(
                "unknown eval suite '{}'. Available: mmlu, mmlu-smoke",
                other
            );
        }
    }

    Ok(())
}

#[cfg(test)]
mod confidence_analysis_tests {
    use super::{
        assess_batched_megakernel_document, assess_confidence_document,
        assess_exact_prefill_document, assess_greedy_prefill_document,
        assess_packed_bf16_gemv_document, compile_runtime_policy, ConfidenceArmDocument,
        ConfidenceBatchDocument, ConfidenceBatchedMegakernelDocument,
        ConfidenceBatchedMegakernelMatrixDocument, ConfidenceDecision,
        ConfidenceExactPrefillCaseDocument, ConfidenceExactPrefillDocument,
        ConfidenceExperimentFailureDocument, ConfidenceGreedyPrefillDocument,
        ConfidenceLaunchDocument, ConfidenceMegakernelDocument, ConfidenceMegakernelMatrixDocument,
        ConfidencePackedBf16GemvCaseDocument, ConfidencePackedBf16GemvDocument,
        ConfidenceSuiteSummary,
    };

    fn document(baseline_ns: Vec<u64>, megakernel_ns: Vec<u64>) -> ConfidenceBatchDocument {
        let pairs = baseline_ns.len() as u64;
        let steps_per_trial = 2;
        let expected_steps = pairs * steps_per_trial;
        ConfidenceBatchDocument {
            schema: "smid.confidence-batch.v1".into(),
            run_id: "run-1".into(),
            campaign: "megakernel-confidence".into(),
            captured_at: chrono::Utc::now(),
            git_sha: "confidence-source-sha".into(),
            gpu_sku: Some("h100-sxm-80gb".into()),
            l1: ConfidenceSuiteSummary {
                total: 38,
                passed: 38,
                failed: 0,
            },
            l2: ConfidenceSuiteSummary {
                total: 17,
                passed: 17,
                failed: 0,
            },
            megakernel_ab: Some(ConfidenceMegakernelDocument {
                schema: "smid.megakernel-ab.v1".into(),
                topology: Some("qwen3-qkv-qk-rmsnorm-rope-attention".into()),
                gpu_sku: "h100-sxm-80gb".into(),
                measured_pairs: pairs,
                steps_per_trial,
                baseline: ConfidenceArmDocument {
                    enabled: false,
                    elapsed_ns: baseline_ns,
                    launches: ConfidenceLaunchDocument {
                        fused: 2 * expected_steps,
                        parallel_qkv: expected_steps,
                        rope_attention: expected_steps,
                        kv_append: expected_steps,
                        full_decode: 0,
                        batched_attention: 0,
                    },
                },
                megakernel: ConfidenceArmDocument {
                    enabled: true,
                    elapsed_ns: megakernel_ns,
                    launches: ConfidenceLaunchDocument {
                        fused: expected_steps,
                        parallel_qkv: expected_steps,
                        rope_attention: expected_steps,
                        kv_append: expected_steps,
                        full_decode: expected_steps,
                        batched_attention: 0,
                    },
                },
                max_abs_error: 1e-4,
                max_rel_error: 1e-3,
            }),
            megakernel_matrix_ab: None,
            batched_megakernel_matrix_ab: None,
            exact_prefill_tiling_ab: None,
            packed_bf16_gemv_ab: None,
            greedy_prefill_ab: None,
            experiment_failures: Vec::new(),
        }
    }

    fn add_megakernel_matrix(document: &mut ConfidenceBatchDocument) {
        const TOPOLOGIES: [&str; 6] = [
            "llama-mistral-standard-rope-attention",
            "qwen2-qkv-bias-rope-attention",
            "llama3-qkv-scaled-rope-attention",
            "qwen3-qkv-qk-rmsnorm-rope-attention",
            "gemma2-qkv-softcap-rope-attention",
            "gemma3-qkv-qk-rmsnorm-linear-rope-attention",
        ];
        let cases = TOPOLOGIES
            .into_iter()
            .map(|topology| {
                let mut case = document.megakernel_ab.as_ref().unwrap().clone();
                case.topology = Some(topology.into());
                case
            })
            .collect();
        document.megakernel_matrix_ab = Some(ConfidenceMegakernelMatrixDocument {
            schema: "smid.megakernel-matrix-ab.v1".into(),
            gpu_sku: document.megakernel_ab.as_ref().unwrap().gpu_sku.clone(),
            measured_pairs: document.megakernel_ab.as_ref().unwrap().measured_pairs,
            steps_per_trial: document.megakernel_ab.as_ref().unwrap().steps_per_trial,
            cases,
            failures: Vec::new(),
        });
    }

    fn add_batched_megakernel_matrix(document: &mut ConfidenceBatchDocument) {
        const TOPOLOGIES: [&str; 6] = [
            "llama-mistral-standard-rope-attention",
            "qwen2-qkv-bias-rope-attention",
            "llama3-qkv-scaled-rope-attention",
            "qwen3-qkv-qk-rmsnorm-rope-attention",
            "gemma2-qkv-softcap-rope-attention",
            "gemma3-qkv-qk-rmsnorm-linear-rope-attention",
        ];
        let expected_steps = document.megakernel_ab.as_ref().unwrap().measured_pairs
            * document.megakernel_ab.as_ref().unwrap().steps_per_trial;
        let mut cases = Vec::new();
        for topology in TOPOLOGIES {
            for batch_size in [2, 4, 8, 16, 32] {
                let mut baseline = document.megakernel_ab.as_ref().unwrap().baseline.clone();
                baseline.launches.fused = 0;
                baseline.launches.parallel_qkv = 0;
                baseline.launches.rope_attention = 0;
                baseline.launches.batched_attention = expected_steps;
                let mut megakernel = document.megakernel_ab.as_ref().unwrap().megakernel.clone();
                megakernel.launches.batched_attention = expected_steps;
                cases.push(ConfidenceBatchedMegakernelDocument {
                    schema: "smid.batched-megakernel-ab.v1".into(),
                    topology: topology.into(),
                    gpu_sku: document.megakernel_ab.as_ref().unwrap().gpu_sku.clone(),
                    batch_size,
                    measured_pairs: document.megakernel_ab.as_ref().unwrap().measured_pairs,
                    steps_per_trial: document.megakernel_ab.as_ref().unwrap().steps_per_trial,
                    baseline,
                    megakernel,
                    max_abs_error: 1e-4,
                    max_rel_error: 1e-3,
                });
            }
        }
        document.batched_megakernel_matrix_ab = Some(ConfidenceBatchedMegakernelMatrixDocument {
            schema: "smid.batched-megakernel-matrix-ab.v2".into(),
            gpu_sku: document.megakernel_ab.as_ref().unwrap().gpu_sku.clone(),
            batch_sizes: vec![2, 4, 8, 16, 32],
            measured_pairs: document.megakernel_ab.as_ref().unwrap().measured_pairs,
            steps_per_trial: document.megakernel_ab.as_ref().unwrap().steps_per_trial,
            cases,
            failures: Vec::new(),
        });
    }

    #[test]
    fn stable_paired_speedup_recommends_enablement() {
        let result = assess_confidence_document(&document(vec![110; 7], vec![100; 7]), 1.03);
        assert_eq!(result.decision, ConfidenceDecision::Enable);
        assert!((result.paired_median_speedup - 1.10).abs() < 1e-12);
        assert_eq!(result.relative_mad, 0.0);
    }

    #[test]
    fn neutral_result_keeps_two_launch_baseline() {
        let result = assess_confidence_document(&document(vec![101; 7], vec![100; 7]), 1.03);
        assert_eq!(result.decision, ConfidenceDecision::KeepBaseline);
    }

    #[test]
    fn launch_or_numerical_mismatch_is_rejected() {
        let mut launch_mismatch = document(vec![110; 7], vec![100; 7]);
        launch_mismatch
            .megakernel_ab
            .as_mut()
            .unwrap()
            .baseline
            .launches
            .fused -= 1;
        assert_eq!(
            assess_confidence_document(&launch_mismatch, 1.03).decision,
            ConfidenceDecision::Reject
        );

        let mut numerical_mismatch = document(vec![110; 7], vec![100; 7]);
        numerical_mismatch
            .megakernel_ab
            .as_mut()
            .unwrap()
            .max_abs_error = 0.1;
        assert_eq!(
            assess_confidence_document(&numerical_mismatch, 1.03).decision,
            ConfidenceDecision::Reject
        );
    }

    #[test]
    fn noisy_or_short_result_requests_more_samples() {
        let short = assess_confidence_document(&document(vec![110; 4], vec![100; 4]), 1.03);
        assert_eq!(short.decision, ConfidenceDecision::CollectMore);

        let noisy = assess_confidence_document(
            &document(vec![50, 70, 90, 110, 130, 150, 170], vec![100; 7]),
            1.03,
        );
        assert_eq!(noisy.decision, ConfidenceDecision::CollectMore);
    }

    #[test]
    fn megakernel_matrix_requires_every_major_family_to_clear_the_gate() {
        let mut doc = document(vec![110; 7], vec![100; 7]);
        add_megakernel_matrix(&mut doc);
        let result = assess_confidence_document(&doc, 1.03);
        assert_eq!(result.decision, ConfidenceDecision::Enable);
        assert!((result.paired_median_speedup - 1.10).abs() < 1e-12);

        let gemma3 = doc
            .megakernel_matrix_ab
            .as_mut()
            .unwrap()
            .cases
            .last_mut()
            .unwrap();
        gemma3.baseline.elapsed_ns = vec![101; 7];
        assert_eq!(
            assess_confidence_document(&doc, 1.03).decision,
            ConfidenceDecision::KeepBaseline
        );
    }

    #[test]
    fn megakernel_matrix_rejects_bad_cases_and_collects_missing_families() {
        let mut doc = document(vec![110; 7], vec![100; 7]);
        add_megakernel_matrix(&mut doc);
        doc.megakernel_matrix_ab.as_mut().unwrap().cases.pop();
        assert_eq!(
            assess_confidence_document(&doc, 1.03).decision,
            ConfidenceDecision::CollectMore
        );

        add_megakernel_matrix(&mut doc);
        doc.megakernel_matrix_ab.as_mut().unwrap().cases[1].max_abs_error = 0.1;
        assert_eq!(
            assess_confidence_document(&doc, 1.03).decision,
            ConfidenceDecision::Reject
        );
    }

    #[test]
    fn v2_matrix_survives_missing_legacy_case_and_rejects_retained_failures() {
        let mut doc = document(vec![110; 7], vec![100; 7]);
        add_megakernel_matrix(&mut doc);
        doc.schema = "smid.confidence-batch.v2".into();
        doc.megakernel_ab = None;
        assert_eq!(
            assess_confidence_document(&doc, 1.03).decision,
            ConfidenceDecision::Enable
        );

        doc.megakernel_matrix_ab.as_mut().unwrap().failures.push(
            ConfidenceExperimentFailureDocument {
                experiment: "decode-megakernel".into(),
                topology: Some("qwen2-qkv-bias-rope-attention".into()),
                batch_size: Some(1),
                error: "launch failed".into(),
            },
        );
        let result = assess_confidence_document(&doc, 1.03);
        assert_eq!(result.decision, ConfidenceDecision::Reject);
        assert!(result.reason.contains("qwen2-qkv-bias-rope-attention"));
    }

    #[test]
    fn retained_top_level_failure_is_not_misclassified_as_missing_telemetry() {
        let mut doc = document(vec![110; 7], vec![100; 7]);
        doc.schema = "smid.confidence-batch.v2".into();
        doc.experiment_failures
            .push(ConfidenceExperimentFailureDocument {
                experiment: "exact-prefill".into(),
                topology: None,
                batch_size: None,
                error: "numerical mismatch".into(),
            });
        let result = assess_exact_prefill_document(&doc, 1.03);
        assert_eq!(result.decision, ConfidenceDecision::Reject);
        assert!(result.reason.contains("numerical mismatch"));
    }

    #[test]
    fn batched_megakernel_matrix_requires_all_families_sizes_and_physical_launches() {
        let mut doc = document(vec![110; 7], vec![100; 7]);
        add_batched_megakernel_matrix(&mut doc);
        let result = assess_batched_megakernel_document(&doc, 1.03);
        assert_eq!(result.decision, ConfidenceDecision::Enable);
        assert!((result.paired_median_speedup - 1.10).abs() < 1e-12);

        doc.batched_megakernel_matrix_ab.as_mut().unwrap().cases[5]
            .megakernel
            .launches
            .full_decode -= 1;
        assert_eq!(
            assess_batched_megakernel_document(&doc, 1.03).decision,
            ConfidenceDecision::Reject
        );

        add_batched_megakernel_matrix(&mut doc);
        doc.batched_megakernel_matrix_ab.as_mut().unwrap().cases[5]
            .baseline
            .launches
            .fused = 1;
        assert_eq!(
            assess_batched_megakernel_document(&doc, 1.03).decision,
            ConfidenceDecision::Reject
        );

        add_batched_megakernel_matrix(&mut doc);
        doc.batched_megakernel_matrix_ab
            .as_mut()
            .unwrap()
            .cases
            .pop();
        assert_eq!(
            assess_batched_megakernel_document(&doc, 1.03).decision,
            ConfidenceDecision::CollectMore
        );
    }

    #[test]
    fn runtime_policy_preserves_independent_family_and_batch_decisions() {
        let mut doc = document(vec![110; 7], vec![100; 7]);
        add_megakernel_matrix(&mut doc);
        add_batched_megakernel_matrix(&mut doc);
        let matrix = doc.batched_megakernel_matrix_ab.as_mut().unwrap();
        let slow = matrix
            .cases
            .iter_mut()
            .find(|case| {
                case.topology == "gemma2-qkv-softcap-rope-attention" && case.batch_size == 4
            })
            .unwrap();
        slow.megakernel.elapsed_ns = vec![120; 7];
        matrix.failures.push(ConfidenceExperimentFailureDocument {
            experiment: "batched-decode-megakernel".into(),
            topology: Some("qwen2-qkv-bias-rope-attention".into()),
            batch_size: Some(8),
            error: "injected launch failure".into(),
        });

        let policy = compile_runtime_policy(
            &[doc],
            "megakernel-confidence",
            &["h100-sxm-80gb".into()],
            1.03,
        )
        .unwrap();
        let decode = &policy.skus["h100-sxm-80gb"].decode_megakernel;
        assert_eq!(
            decode["llama-mistral-standard-rope-attention"][&1].decision,
            smid_runtime::policy::PolicyDecision::Enable
        );
        assert_eq!(
            decode["gemma2-qkv-softcap-rope-attention"][&4].decision,
            smid_runtime::policy::PolicyDecision::KeepBaseline
        );
        assert_eq!(
            decode["qwen2-qkv-bias-rope-attention"][&8].decision,
            smid_runtime::policy::PolicyDecision::Reject
        );
        assert_eq!(policy.sources[0].git_sha, "confidence-source-sha");
        assert_eq!(policy.validate(), Ok(()));
    }

    #[test]
    fn exact_prefill_policy_requires_every_shape_to_clear_the_gate() {
        let mut doc = document(vec![110; 7], vec![100; 7]);
        doc.exact_prefill_tiling_ab = Some(ConfidenceExactPrefillDocument {
            schema: "smid.exact-prefill-tiling-ab.v1".into(),
            gpu_sku: "h100-sxm-80gb".into(),
            measured_pairs: 7,
            cases: vec![
                ConfidenceExactPrefillCaseDocument {
                    m: 257,
                    n: 2048,
                    k: 1024,
                    k16_elapsed_ns: vec![110; 7],
                    k32_elapsed_ns: vec![100; 7],
                    max_abs_error: 0.0,
                    max_rel_error: 0.0,
                },
                ConfidenceExactPrefillCaseDocument {
                    m: 129,
                    n: 4096,
                    k: 1024,
                    k16_elapsed_ns: vec![101; 7],
                    k32_elapsed_ns: vec![100; 7],
                    max_abs_error: 0.0,
                    max_rel_error: 0.0,
                },
            ],
            failures: Vec::new(),
        });
        let result = assess_exact_prefill_document(&doc, 1.03);
        assert_eq!(result.decision, ConfidenceDecision::KeepBaseline);
        assert!((result.paired_median_speedup - 1.01).abs() < 1e-12);

        doc.exact_prefill_tiling_ab.as_mut().unwrap().cases[1].k16_elapsed_ns = vec![108; 7];
        assert_eq!(
            assess_exact_prefill_document(&doc, 1.03).decision,
            ConfidenceDecision::Enable
        );

        doc.exact_prefill_tiling_ab.as_mut().unwrap().cases[0].max_abs_error = 1e-7;
        assert_eq!(
            assess_exact_prefill_document(&doc, 1.03).decision,
            ConfidenceDecision::Reject
        );
    }

    #[test]
    fn packed_bf16_gemv_policy_requires_every_shape_and_numerical_gate() {
        let mut doc = document(vec![110; 7], vec![100; 7]);
        doc.packed_bf16_gemv_ab = Some(ConfidencePackedBf16GemvDocument {
            schema: "smid.packed-bf16-gemv-ab.v2".into(),
            gpu_sku: "h100-sxm-80gb".into(),
            measured_pairs: 7,
            cases: vec![
                ConfidencePackedBf16GemvCaseDocument {
                    topology: Some("standalone-attention".into()),
                    n: 4096,
                    k: 4096,
                    scalar_elapsed_ns: vec![110; 7],
                    packed_elapsed_ns: vec![100; 7],
                    scalar_arm_scalar_launches: 7,
                    scalar_arm_packed_launches: 0,
                    packed_arm_scalar_launches: 0,
                    packed_arm_packed_launches: 7,
                    max_abs_error: 1e-5,
                    max_rel_error: 1e-4,
                },
                ConfidencePackedBf16GemvCaseDocument {
                    topology: Some("standalone-mlp".into()),
                    n: 11008,
                    k: 4096,
                    scalar_elapsed_ns: vec![101; 7],
                    packed_elapsed_ns: vec![100; 7],
                    scalar_arm_scalar_launches: 7,
                    scalar_arm_packed_launches: 0,
                    packed_arm_scalar_launches: 0,
                    packed_arm_packed_launches: 7,
                    max_abs_error: 1e-5,
                    max_rel_error: 1e-4,
                },
                ConfidencePackedBf16GemvCaseDocument {
                    topology: Some("fused-silu-mlp".into()),
                    n: 11008,
                    k: 4096,
                    scalar_elapsed_ns: vec![108; 7],
                    packed_elapsed_ns: vec![100; 7],
                    scalar_arm_scalar_launches: 7,
                    scalar_arm_packed_launches: 0,
                    packed_arm_scalar_launches: 0,
                    packed_arm_packed_launches: 7,
                    max_abs_error: 1e-5,
                    max_rel_error: 1e-4,
                },
                ConfidencePackedBf16GemvCaseDocument {
                    topology: Some("fused-qkv-gqa".into()),
                    n: 6144,
                    k: 4096,
                    scalar_elapsed_ns: vec![108; 7],
                    packed_elapsed_ns: vec![100; 7],
                    scalar_arm_scalar_launches: 7,
                    scalar_arm_packed_launches: 0,
                    packed_arm_scalar_launches: 0,
                    packed_arm_packed_launches: 7,
                    max_abs_error: 1e-5,
                    max_rel_error: 1e-4,
                },
            ],
            failures: Vec::new(),
        });
        let result = assess_packed_bf16_gemv_document(&doc, 1.03);
        assert_eq!(result.decision, ConfidenceDecision::KeepBaseline);
        assert!((result.paired_median_speedup - 1.01).abs() < 1e-12);

        doc.packed_bf16_gemv_ab.as_mut().unwrap().cases[1].scalar_elapsed_ns = vec![108; 7];
        assert_eq!(
            assess_packed_bf16_gemv_document(&doc, 1.03).decision,
            ConfidenceDecision::Enable
        );

        doc.packed_bf16_gemv_ab.as_mut().unwrap().cases[0].packed_arm_scalar_launches = 7;
        assert_eq!(
            assess_packed_bf16_gemv_document(&doc, 1.03).decision,
            ConfidenceDecision::Reject
        );
        doc.packed_bf16_gemv_ab.as_mut().unwrap().cases[0].packed_arm_scalar_launches = 0;

        doc.packed_bf16_gemv_ab.as_mut().unwrap().cases[0].max_abs_error = 1e-2;
        assert_eq!(
            assess_packed_bf16_gemv_document(&doc, 1.03).decision,
            ConfidenceDecision::Reject
        );
    }

    #[test]
    fn greedy_prefill_policy_validates_data_movement_contract() {
        let mut doc = document(vec![110; 7], vec![100; 7]);
        doc.greedy_prefill_ab = Some(ConfidenceGreedyPrefillDocument {
            schema: "smid.greedy-prefill-ab.v1".into(),
            measured_pairs: 7,
            prompt_rows: 451,
            selected_rows: 3,
            vocab_size: 513,
            logits_elapsed_ns: vec![120; 7],
            indexed_elapsed_ns: vec![100; 7],
            baseline_dtoh_bytes: 451 * 513 * 4,
            indexed_dtoh_bytes: 3 * 4,
        });
        assert_eq!(
            assess_greedy_prefill_document(&doc, 1.03).decision,
            ConfidenceDecision::Enable
        );

        doc.greedy_prefill_ab.as_mut().unwrap().indexed_dtoh_bytes += 4;
        assert_eq!(
            assess_greedy_prefill_document(&doc, 1.03).decision,
            ConfidenceDecision::Reject
        );
    }

    #[test]
    fn legacy_confidence_documents_remain_megakernel_assessable() {
        let doc = document(vec![110; 7], vec![100; 7]);
        assert_eq!(
            assess_confidence_document(&doc, 1.03).decision,
            ConfidenceDecision::Enable
        );
        assert_eq!(
            assess_exact_prefill_document(&doc, 1.03).decision,
            ConfidenceDecision::CollectMore
        );
        assert_eq!(
            assess_packed_bf16_gemv_document(&doc, 1.03).decision,
            ConfidenceDecision::CollectMore
        );
        assert_eq!(
            assess_greedy_prefill_document(&doc, 1.03).decision,
            ConfidenceDecision::CollectMore
        );
    }
}

#[cfg(test)]
mod eval_response_tests {
    use super::{parse_eval_chat_response, AbortTaskOnDrop};
    use reqwest::StatusCode;

    #[test]
    fn eval_chat_parser_requires_a_successful_non_empty_response() {
        let valid = br#"{"choices":[{"message":{"content":"A"}}]}"#;
        assert_eq!(
            parse_eval_chat_response(StatusCode::OK, valid).unwrap(),
            "A"
        );

        for invalid in [
            br#"not json"#.as_slice(),
            br#"{"choices":[]}"#.as_slice(),
            br#"{"choices":[{"message":{"content":"  "}}]}"#.as_slice(),
            br#"{"error":{"message":"inference failed"}}"#.as_slice(),
        ] {
            assert!(parse_eval_chat_response(StatusCode::OK, invalid).is_err());
        }

        let error = parse_eval_chat_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            br#"{"error":{"message":"engine failed"}}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("HTTP 500"));
        assert!(error.contains("engine failed"));
    }

    #[tokio::test]
    async fn eval_server_task_is_aborted_on_early_return() {
        let task = tokio::spawn(std::future::pending::<()>());
        let abort_handle = task.abort_handle();
        drop(AbortTaskOnDrop(task));
        tokio::task::yield_now().await;
        assert!(abort_handle.is_finished());
    }
}

async fn cmd_lora() -> Result<()> {
    anyhow::bail!(
        "LoRA management is not implemented and is outside the public-preview scope; see docs/STRATEGY.md"
    )
}

#[cfg(test)]
mod compile_weight_tests {
    use super::{
        executable_selection_histogram, packed_weight_plan, should_analyze_weight_structure,
        validate_packed_weight_metadata,
    };
    use smid_algorithms::{algorithm::OpKind, CuBlasLtMatMul, ExactMatMul};
    use smid_ir::{
        ir::{IrModule, Node, NodeId},
        ops::{DType, Gather, MatMul, Op},
        TensorId,
    };

    fn node(id: u32, op: Op) -> Node {
        Node {
            id: NodeId(id),
            op,
            inputs: vec![],
            outputs: vec![TensorId(id)],
        }
    }

    fn weighted_matmul(name: Option<&str>, n: u32, k: u32) -> Op {
        Op::MatMul(MatMul {
            m: 1,
            n,
            k,
            a_dtype: DType::F32,
            b_dtype: DType::Bf16,
            c_dtype: DType::F32,
            b_is_weight: true,
            weight_name: name.map(str::to_string),
        })
    }

    #[test]
    fn plan_records_checkpoint_native_linear_shape_and_deduplicates() {
        let module = IrModule {
            inputs: vec![],
            outputs: vec![],
            nodes: vec![
                node(0, weighted_matmul(Some("lm_head.weight"), 32_000, 4_096)),
                node(1, weighted_matmul(Some("lm_head.weight"), 32_000, 4_096)),
                node(
                    2,
                    Op::Gather(Gather {
                        vocab_size: 32_000,
                        embedding_dim: 4_096,
                    }),
                ),
            ],
        };

        let plan = packed_weight_plan(&module).unwrap();
        assert_eq!(plan.len(), 2);
        assert_eq!(plan[0].name, "lm_head.weight");
        assert_eq!(plan[0].shape, vec![32_000, 4_096]);
        assert_eq!(plan[1].name, "model.embed_tokens.weight");
        assert_eq!(plan[1].shape, vec![32_000, 4_096]);
        assert_eq!(plan[0].bf16_byte_size().unwrap(), 262_144_000);
    }

    #[test]
    fn plan_rejects_unnamed_or_conflicting_checkpoint_weights() {
        let unnamed = IrModule {
            inputs: vec![],
            outputs: vec![],
            nodes: vec![node(0, weighted_matmul(None, 8, 4))],
        };
        assert!(packed_weight_plan(&unnamed)
            .unwrap_err()
            .to_string()
            .contains("has no checkpoint tensor name"));

        let conflicting = IrModule {
            inputs: vec![],
            outputs: vec![],
            nodes: vec![
                node(0, weighted_matmul(Some("shared.weight"), 8, 4)),
                node(1, weighted_matmul(Some("shared.weight"), 16, 4)),
            ],
        };
        assert!(packed_weight_plan(&conflicting)
            .unwrap_err()
            .to_string()
            .contains("conflicting shapes"));
    }

    #[test]
    fn metadata_preflight_rejects_missing_required_tensor() {
        let module = IrModule {
            inputs: vec![],
            outputs: vec![],
            nodes: vec![node(0, weighted_matmul(Some("required.weight"), 8, 4))],
        };
        let plan = packed_weight_plan(&module).unwrap();
        let error = validate_packed_weight_metadata(&plan, &[])
            .unwrap_err()
            .to_string();
        assert!(error.contains("required checkpoint tensor 'required.weight' is missing"));
        assert!(error.contains("refusing to emit a synthetic model"));
    }

    #[test]
    fn selection_contract_accepts_exact_and_rejects_planning_only_backends() {
        let exact = smid_selection::result::SelectionResult {
            choices: vec![smid_selection::result::AlgorithmChoice {
                node_id: NodeId(7),
                op_kind: OpKind::MatMul,
                algorithm: std::sync::Arc::new(ExactMatMul),
                estimated_cost: 1.0,
            }],
        };
        assert_eq!(
            executable_selection_histogram(&exact)
                .unwrap()
                .get("exact-matmul"),
            Some(&1)
        );

        let planning_only = smid_selection::result::SelectionResult {
            choices: vec![smid_selection::result::AlgorithmChoice {
                node_id: NodeId(11),
                op_kind: OpKind::MatMul,
                algorithm: std::sync::Arc::new(CuBlasLtMatMul),
                estimated_cost: 0.5,
            }],
        };
        let error = executable_selection_histogram(&planning_only)
            .unwrap_err()
            .to_string();
        assert!(error.contains("cublaslt-matmul at nodes [11]"), "{error}");
    }

    #[test]
    fn exact_compilation_skips_structure_scans_that_cannot_change_codegen() {
        assert!(!should_analyze_weight_structure(576, 1_536, false));
        assert!(should_analyze_weight_structure(576, 1_536, true));
        assert!(!should_analyze_weight_structure(4_096, 4_096, true));
    }
}

#[cfg(test)]
mod onstart_tests {
    use super::{
        benchmark_acceptance_summary, campaign_execution_spec_hash, l1_kernel_cases,
        l2_module_cases, orchestrate_onstart_script, preflight_campaign_artifacts,
        preflight_runtime_policy_artifacts, projected_job_cost, runtime_env_with_git_sha,
        OnstartStorage,
    };
    use crate::vastai_provider::{self, JobContext};
    use smid_orchestrate::TestLayer;
    use smid_storage::paths::{artifact_key, ArtifactKind};
    use smid_storage::{backend::InMemoryObjectStore, ObjectStore};

    #[tokio::test]
    async fn artifact_preflight_rejects_missing_inputs_before_provisioning() {
        let storage = InMemoryObjectStore::new();
        let binary_key = artifact_key(ArtifactKind::SmidBinary, &blake3::hash(b"bin"));
        let model_key = artifact_key(ArtifactKind::ModelWeights, &blake3::hash(b"model"));
        let err = preflight_campaign_artifacts(&storage, &binary_key, &[], false)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("binary artifact is absent"));

        storage.put(&binary_key, vec![1]).await.unwrap();
        let err = preflight_campaign_artifacts(&storage, &binary_key, &[], true)
            .await
            .unwrap_err();
        assert!(err
            .to_string()
            .contains("requires at least one compiled model artifact"));

        let err = preflight_campaign_artifacts(
            &storage,
            &binary_key,
            std::slice::from_ref(&model_key),
            true,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("model artifact is absent"));

        let err = preflight_campaign_artifacts(&storage, "artifacts/bin", &[], false)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("must be content-addressed"));

        let policy_key = artifact_key(ArtifactKind::RuntimePolicy, &blake3::hash(b"policy"));
        let err = preflight_runtime_policy_artifacts(&storage, &[policy_key])
            .await
            .unwrap_err();
        assert!(err
            .to_string()
            .contains("runtime policy artifact is absent"));
    }

    #[test]
    fn paid_l1_suite_contains_advertised_precision_families() {
        let cases = l1_kernel_cases();
        assert_eq!(cases.len(), 49);
        assert_eq!(
            cases
                .iter()
                .filter(|case| case.tag == smid_orchestrate::tag::KERNEL_MATMUL_NAIVE)
                .count(),
            15
        );
        assert_eq!(
            cases
                .iter()
                .filter(|case| case.tag == smid_orchestrate::tag::KERNEL_MATMUL_TENSORCORE)
                .count(),
            6
        );
        assert!(cases
            .iter()
            .filter(|case| case.tag == smid_orchestrate::tag::KERNEL_MATMUL_TENSORCORE)
            .all(|case| case.shape.first().copied().unwrap_or_default() > 1));
        assert_eq!(
            cases
                .iter()
                .filter(|case| case.tag == smid_orchestrate::tag::KERNEL_SOFTMAX)
                .count(),
            2
        );
        assert!(cases.iter().any(|case| case.op_kind == "MatMulBf16W"));
        assert!(cases.iter().any(|case| case.op_kind == "MatMulBf16AB"));
        assert!(cases
            .iter()
            .any(|case| case.op_kind == "FusedMatmulSiluBf16AB"));
        assert!(cases
            .iter()
            .any(|case| case.op_kind == "FusedMatmulBiasBf16AB"));
        assert_eq!(
            cases
                .iter()
                .filter(|case| case.op_kind.starts_with("FusedMatmulAddBf16ABSplitK"))
                .count(),
            3
        );
        assert_eq!(
            cases
                .iter()
                .filter(|case| case.op_kind == "FusedMatmulSiluBf16W")
                .count(),
            2
        );
        assert_eq!(
            cases
                .iter()
                .filter(|case| case.op_kind == "FusedMatmulBiasBf16W")
                .count(),
            2
        );
        assert_eq!(
            cases
                .iter()
                .filter(|case| case.op_kind == "FusedMatmulMulBf16W")
                .count(),
            2
        );
        assert_eq!(
            cases
                .iter()
                .filter(|case| case.op_kind == "FusedMatmulAddBf16W")
                .count(),
            2
        );
        assert_eq!(
            cases
                .iter()
                .filter(|case| case.op_kind == "FusedQkvBf16W")
                .count(),
            3
        );
        assert_eq!(
            cases
                .iter()
                .filter(|case| case.op_kind == "FusedQkvBiasBf16W")
                .count(),
            3
        );
        assert!(cases.iter().any(|case| case.op_kind == "BatchedAttention"));
        assert!(cases
            .iter()
            .any(|case| case.op_kind == "FusedRopeAttention"));
        assert!(cases
            .iter()
            .any(|case| case.op_kind == "FusedDecodeQkvRopeAttention"));
        assert!(cases.iter().any(|case| case
            .name
            .starts_with("fused-decode-qkv-gemma2-softcap-attention-")));
        assert!(cases.iter().any(|case| case
            .name
            .starts_with("fused-decode-qkv-bias-rope-attention-")));
        assert!(cases
            .iter()
            .any(|case| case.op_kind == "FusedDecodeQkvQkNormRopeAttention"));
        assert!(cases
            .iter()
            .any(|case| case.op_kind == "FusedDecodeQkvQkNormLinearRopeAttention"));
        assert!(cases
            .iter()
            .any(|case| case.op_kind == "FusedDecodeQkvLlama3RopeAttention"));
        assert!(cases
            .iter()
            .any(|case| case.op_kind == "RaggedPrefillAttention"));
        assert!(cases.iter().any(|case| case.op_kind == "BatchedRoPE"));
        assert!(cases
            .iter()
            .any(|case| case.name.starts_with("rope-linear-")));
    }

    #[test]
    fn paid_l2_suite_contains_real_family_attention_graphs() {
        let cases = l2_module_cases();
        assert_eq!(cases.len(), 17);
        let case = cases
            .iter()
            .find(|case| case.name.starts_with("gemma3-qk-norm-linear-rope-"))
            .expect("Gemma 3 composed graph must remain in the paid L2 matrix");
        assert_eq!(case.module.nodes.len(), 4);
        assert_eq!(
            case.module
                .nodes
                .iter()
                .filter(|node| matches!(&node.op, smid_ir::ops::Op::Norm(_)))
                .count(),
            2
        );
        assert_eq!(
            case.module
                .nodes
                .iter()
                .filter(|node| matches!(
                    &node.op,
                    smid_ir::ops::Op::RotaryPositionEmbedding(
                        smid_ir::ops::RotaryPositionEmbedding {
                            scaling: smid_ir::ops::RopeScaling::Linear(_),
                            ..
                        }
                    )
                ))
                .count(),
            2
        );
        for prefix in [
            "llama-mistral-standard-",
            "llama3-scaled-",
            "qwen2-biased-qkv-rope-gqa-",
        ] {
            let case = cases
                .iter()
                .find(|case| case.name.starts_with(prefix))
                .unwrap_or_else(|| panic!("{prefix} graph must remain in the paid L2 matrix"));
            assert!(case.position > 0);
            assert!(case
                .module
                .nodes
                .iter()
                .any(|node| matches!(node.op, smid_ir::ops::Op::Attention(_))));
        }
    }

    #[tokio::test]
    async fn artifact_preflight_accepts_complete_content_addressed_inputs() {
        let storage = InMemoryObjectStore::new();
        let binary_hash = blake3::hash(b"bin");
        let binary_key = artifact_key(ArtifactKind::SmidBinary, &binary_hash);
        let model_key = artifact_key(ArtifactKind::ModelWeights, &blake3::hash(b"model"));
        let second_model_key =
            artifact_key(ArtifactKind::ModelWeights, &blake3::hash(b"second-model"));
        let policy_key = artifact_key(ArtifactKind::RuntimePolicy, &blake3::hash(b"policy"));
        storage.put(&binary_key, vec![1]).await.unwrap();
        storage.put(&model_key, vec![2]).await.unwrap();
        storage.put(&second_model_key, vec![3]).await.unwrap();
        storage.put(&policy_key, vec![4]).await.unwrap();

        let parsed = preflight_campaign_artifacts(
            &storage,
            &binary_key,
            &[model_key, second_model_key],
            true,
        )
        .await
        .unwrap();
        assert_eq!(parsed, binary_hash);
        preflight_runtime_policy_artifacts(&storage, &[policy_key])
            .await
            .unwrap();
    }

    #[test]
    fn preflight_projection_respects_wall_time_and_hard_job_ceiling() {
        let mut job = smid_orchestrate::CampaignJob {
            campaign: "c".into(),
            model: "m".into(),
            gpu_sku: "h100-sxm-80gb".into(),
            workload: "w".into(),
            layer: TestLayer::L4,
            sample_index: 0,
            tags: vec![],
            acceptance: None,
            max_cost_usd: 10.0,
            max_wall_s: 1800,
            idle_timeout_s: 600,
            allow_on_demand: true,
        };
        assert_eq!(projected_job_cost(&job, 4.0), 2.0);
        job.max_cost_usd = 1.0;
        assert_eq!(projected_job_cost(&job, 4.0), 1.0);
    }

    #[test]
    fn execution_spec_hash_tracks_compute_inputs_but_not_acceptance_policy() {
        let mut job = smid_orchestrate::CampaignJob {
            campaign: "c".into(),
            model: "Qwen/Qwen2.5-7B-Instruct".into(),
            gpu_sku: "h100-sxm-80gb".into(),
            workload: "chat-mixed".into(),
            layer: TestLayer::L4,
            sample_index: 0,
            tags: vec![],
            acceptance: None,
            max_cost_usd: 10.0,
            max_wall_s: 3600,
            idle_timeout_s: 600,
            allow_on_demand: true,
        };
        let base = campaign_execution_spec_hash(
            &job,
            Some("artifacts/model-weights/aa/aa00"),
            None,
            "cuda:12.6",
            &["SMID_BF16_MATMUL=1".into()],
        )
        .unwrap();

        job.acceptance = Some(smid_orchestrate::BenchmarkAcceptance {
            min_speedup_vs_baseline: Some(2.0),
            ..Default::default()
        });
        assert_eq!(
            campaign_execution_spec_hash(
                &job,
                Some("artifacts/model-weights/aa/aa00"),
                None,
                "cuda:12.6",
                &["SMID_BF16_MATMUL=1".into()],
            )
            .unwrap(),
            base
        );
        assert_ne!(
            campaign_execution_spec_hash(
                &job,
                Some("artifacts/model-weights/bb/bb00"),
                None,
                "cuda:12.6",
                &["SMID_BF16_MATMUL=1".into()],
            )
            .unwrap(),
            base
        );
        assert_ne!(
            campaign_execution_spec_hash(
                &job,
                Some("artifacts/model-weights/aa/aa00"),
                None,
                "cuda:12.6",
                &["SMID_BF16_MATMUL=0".into()],
            )
            .unwrap(),
            base
        );
        assert_ne!(
            campaign_execution_spec_hash(
                &job,
                Some("artifacts/model-weights/aa/aa00"),
                Some("artifacts/runtime-policy/cc/cc00"),
                "cuda:12.6",
                &["SMID_BF16_MATMUL=1".into()],
            )
            .unwrap(),
            base
        );
        job.sample_index = 1;
        assert_ne!(
            campaign_execution_spec_hash(
                &job,
                Some("artifacts/model-weights/aa/aa00"),
                None,
                "cuda:12.6",
                &["SMID_BF16_MATMUL=1".into()],
            )
            .unwrap(),
            base,
            "independent samples must not dedup against sample zero"
        );
    }

    #[test]
    fn acceptance_summary_surfaces_release_thresholds() {
        let summary = benchmark_acceptance_summary(&smid_orchestrate::BenchmarkAcceptance {
            max_mmlu_drop_from_exact: Some(0.1),
            min_speedup_vs_baseline: Some(2.0),
            ..Default::default()
        });
        assert_eq!(summary, "mmlu_drop<=0.1, speedup>=2x");
    }

    fn ctx(layer: TestLayer, workload: &str, gpu_sku: &str) -> JobContext {
        ctx_with_model(layer, workload, gpu_sku, "Qwen/Qwen2.5-7B-Instruct")
    }

    fn ctx_with_model(
        layer: TestLayer,
        workload: &str,
        gpu_sku: &str,
        model_id: &str,
    ) -> JobContext {
        JobContext {
            run_id: "test-run".into(),
            layer,
            workload: workload.into(),
            gpu_sku: gpu_sku.into(),
            model_id: model_id.into(),
            min_smid_mmlu: None,
            binary_url: "http://example/binary".into(),
            started_put_url: "http://example/started-put".into(),
            model_key: "artifacts/model-weights/example".into(),
            model_url: "http://example/model".into(),
            runtime_policy_key: String::new(),
            runtime_policy_url: String::new(),
            onstart_log_put_url: "http://example/onstart-put".into(),
            serve_log_put_url: "http://example/serve-put".into(),
            benchmark_put_url: "http://example/bench-put".into(),
            ok_put_url: "http://example/ok-put".into(),
            fail_put_url: "http://example/fail-put".into(),
            ok_key: "runs/test-run/.OK".into(),
            fail_key: "runs/test-run/.FAIL".into(),
            instance_id: None,
        }
    }

    fn script(layer: TestLayer, workload: &str, gpu_sku: &str) -> String {
        script_with_persistence(layer, workload, gpu_sku, false)
    }

    fn script_with_persistence(
        layer: TestLayer,
        workload: &str,
        gpu_sku: &str,
        persistent: bool,
    ) -> String {
        orchestrate_onstart_script(
            OnstartStorage { persistent },
            "l4-bench",
            &["SMID_BF16_MATMUL=1".to_string()],
            &[],
            &ctx(layer, workload, gpu_sku),
        )
    }

    fn l4_script_with_mmlu_floor(floor: f64) -> String {
        let mut context = ctx(TestLayer::L4, "chat-mixed", "h100-sxm-80gb");
        context.min_smid_mmlu = Some(floor);
        orchestrate_onstart_script(
            OnstartStorage { persistent: false },
            "l4-bench",
            &[
                "SMID_BF16_MATMUL=1".to_string(),
                "SMID_REQUIRE_SATURATION=1".to_string(),
                "SMID_SATURATION_INTERVAL_MS=100".to_string(),
                "SMID_SATURATION_MIN_SAMPLES=10".to_string(),
            ],
            &[],
            &context,
        )
    }

    #[test]
    fn l1_onstart_propagates_quoted_component_tags() {
        let tags = vec!["kernel:attention".to_string(), "tag'with-quote".to_string()];
        let s = orchestrate_onstart_script(
            OnstartStorage { persistent: false },
            "l1-real",
            &[],
            &tags,
            &ctx(TestLayer::L1, "component-tests-kernels", "any-cuda-spot"),
        );
        assert!(s.contains("--only-tag 'kernel:attention'"));
        assert!(s.contains("--only-tag 'tag'\"'\"'with-quote'"));
    }

    #[test]
    fn pinned_git_sha_is_authoritative_in_remote_environment() {
        let env = runtime_env_with_git_sha(
            &[
                "SMID_BF16_MATMUL=1".to_string(),
                "SMID_GIT_SHA=deadbeef".to_string(),
                "SMID_RUNTIME_POLICY=/tmp/untrusted.json".to_string(),
                "SMID_GPU_SKU=wrong-gpu".to_string(),
            ],
            "b63be5d",
        );
        assert_eq!(
            env,
            vec![
                "SMID_BF16_MATMUL=1".to_string(),
                "SMID_GIT_SHA=b63be5d".to_string()
            ]
        );
    }

    #[test]
    fn onstart_fetches_typed_per_sku_runtime_policy_authoritatively() {
        let mut context = ctx(TestLayer::L3, "serve-probe", "l4-24gb");
        context.runtime_policy_key =
            "artifacts/runtime-policy/89/891bc0abcf94b59dd277509bc0de6c3a1c3d472179c7f96f7b091f65ccbae479"
                .into();
        context.runtime_policy_url = "http://example/runtime-policy".into();
        let s = orchestrate_onstart_script(
            OnstartStorage { persistent: false },
            "l3-policy-smoke",
            &["SMID_RUNTIME_POLICY=/tmp/untrusted.json".into()],
            &[],
            &context,
        );
        assert!(s.contains("http://example/runtime-policy"));
        assert!(
            s.contains("curl -fL --retry 5")
                && s.contains("[FATAL] runtime policy fetch failed")
                && s.contains("exit 73")
                && s.contains("exit 74"),
            "runtime policy fetch is not fail-fast and bounded:\n{s}"
        );
        assert!(
            s.contains("mv /tmp/smid-runtime-policy.json.partial /tmp/smid-runtime-policy.json")
        );
        assert!(s.contains("export SMID_RUNTIME_POLICY=/tmp/smid-runtime-policy.json"));
        assert!(s.contains("export SMID_GPU_SKU='l4-24gb'"));
        assert!(!s.contains("export SMID_RUNTIME_POLICY=/tmp/untrusted.json"));
        assert!(
            !s.contains("AWS_ACCESS_KEY_ID="),
            "onstart must not export long-lived storage credentials:\n{s}"
        );
    }

    #[test]
    fn persistent_onstart_reuses_content_addressed_model_and_tool_caches() {
        let s = script_with_persistence(TestLayer::L4, "chat-mixed", "h100-sxm-80gb", true);
        assert!(s.contains("export HF_HOME=/workspace/persistent/hf_cache"));
        assert!(s.contains("export SMID_VLLM_VENV=\"/workspace/persistent/toolkit/vllm-0.25.1\""));
        assert!(s.contains("/workspace/persistent/smid_cache/models/"));
        assert!(s.contains(".smid.partial"));
        assert!(s.contains("mv \"/workspace/persistent/smid_cache/models/"));
        assert!(s.contains(".smid-ready-vllm-0.25.1"));
        assert!(!s.contains("--binary /tmp/model.smid"));
    }

    #[test]
    fn l4_onstart_invokes_smid_bench_with_baselines_target_and_trap() {
        let s = l4_script_with_mmlu_floor(50.0);
        // Must NOT be the bare defensive stub.
        assert!(
            !s.contains("unsupported layer"),
            "L4 fell through to the defensive stub:\n{s}"
        );
        assert!(s.contains("smid bench"), "missing `smid bench`:\n{s}");
        // The launch gate intentionally compares only Smid and the pinned vLLM
        // baseline. Additional runtimes would broaden and slow the paired cell.
        assert!(
            s.contains("--baselines vllm"),
            "missing vllm baseline:\n{s}"
        );
        assert!(
            !s.contains("--baselines vllm,sglang"),
            "sglang should be dropped from the live baseline request:\n{s}"
        );
        assert!(
            !s.contains("trt-llm"),
            "L4 must not request the deferred trt-llm baseline:\n{s}"
        );
        // HF model id threaded through so the pip-installed baseline can
        // `--model <hf_id>` and download from HF.
        assert!(
            s.contains("--model-id \"$SMID_MODEL_ID\""),
            "missing model-id flag:\n{s}"
        );
        assert!(
            s.contains("--workload \"$SMID_WORKLOAD\""),
            "missing workload flag:\n{s}"
        );
        assert!(
            s.contains("--target \"$SMID_TARGET\""),
            "missing target flag:\n{s}"
        );
        assert!(
            s.contains("--json-out /tmp/smid-bench-report.json"),
            "missing structured benchmark output:\n{s}"
        );
        assert!(
            s.contains("export SMID_REQUIRE_SATURATION=1;")
                && s.contains("export SMID_SATURATION_INTERVAL_MS=100;")
                && s.contains("export SMID_SATURATION_MIN_SAMPLES=10;"),
            "missing fail-closed saturation environment:\n{s}"
        );
        assert!(
            s.contains("--min-smid-mmlu 50"),
            "missing fail-fast Smid quality floor:\n{s}"
        );
        assert!(
            s.contains("$SMID_BENCHMARK_PUT_URL")
                && s.contains("benchmark succeeded but benchmark.json upload failed"),
            "benchmark JSON must upload via presigned PUT before the success marker:\n{s}"
        );
        assert!(
            !s.contains("AWS_ACCESS_KEY_ID=") && !s.contains("aws --endpoint-url"),
            "L4 onstart must not export or use long-lived storage credentials:\n{s}"
        );
        // The Ubuntu-22.04 cuda devel image ships python3 but not its venv,
        // pip, development headers, or Ninja. vLLM's Triton startup compiles
        // a helper that includes Python.h and then runs Ninja, so all are
        // required.
        assert!(
            s.contains("timeout 600 apt-get install")
                && s.contains("python3-pip python3-venv python3-dev ninja-build"),
            "missing apt-get venv/pip/dev/ninja install:\n{s}"
        );
        assert!(
            s.contains("venv /opt/vllm-venv"),
            "missing vllm venv setup:\n{s}"
        );
        assert!(
            s.contains("uv==0.11.31") && s.contains("vllm==0.25.1 --torch-backend=auto"),
            "missing current pinned vllm install through uv auto CUDA selection:\n{s}"
        );
        assert!(
            s.contains("timeout --signal=KILL 1500")
                && s.contains(r#"assert vllm.__version__ == "0.25.1""#),
            "missing bounded install and import/version verification:\n{s}"
        );
        assert!(
            !s.contains("transformers<5.0") && !s.contains("uvloop<0.20"),
            "retired vllm 0.6.6 compatibility pins leaked into active install:\n{s}"
        );
        // SGLang venv should NOT be installed while it's dropped (saves ~6 GB +
        // ~8 min and avoids the outlines packaging trap).
        assert!(
            !s.contains("venv /opt/sglang-venv"),
            "sglang venv should be dropped while sglang is out:\n{s}"
        );
        // Prelude exports the workload + gpu_sku + model_id the bench reads.
        assert!(
            s.contains("export SMID_WORKLOAD=\"chat-mixed\""),
            "missing SMID_WORKLOAD export:\n{s}"
        );
        assert!(
            s.contains("export SMID_TARGET=\"h100-sxm-80gb\""),
            "missing SMID_TARGET export:\n{s}"
        );
        assert!(
            s.contains("export SMID_MODEL_ID=\"Qwen/Qwen2.5-7B-Instruct\""),
            "missing SMID_MODEL_ID export:\n{s}"
        );
        // Reuses the existing fail_capture / EXIT trap (the whole point of
        // NOT early-returning like the old `other` arm).
        assert!(s.contains("fail_capture"), "missing fail_capture:\n{s}");
        assert!(
            s.contains("trap fail_capture EXIT"),
            "missing EXIT trap:\n{s}"
        );
        // Pre-apt .STARTED beacon via raw `curl -X PUT` to the host-minted
        // presigned-PUT URL, BEFORE apt installs awscli — the only trace that
        // survives an apt-prelude hang (run bcb3c84a zero-capture, $2.42).
        assert!(
            s.contains("curl -fsS --max-time 60 -X PUT --upload-file - \"{started_put_url}\"")
                .then_some(())
                .or_else(|| s
                    .contains("-X PUT --upload-file - \"http://example/started-put\"")
                    .then_some(()))
                .is_some(),
            "missing pre-apt curl-PUT .STARTED beacon:\n{s}"
        );
        // The beacon must come BEFORE the apt-get prelude (else it can't
        // outlive an apt hang). Assert ordering by byte offset.
        let beacon_at = s.find("-X PUT --upload-file").expect("beacon present");
        let apt_at = s.find("apt-get update").expect("apt present");
        assert!(
            beacon_at < apt_at,
            "the curl-PUT beacon must precede apt-get:\n{s}"
        );
        // apt is timeout-bounded so a dead mirror aborts to the EXIT trap
        // instead of burning the full wall. awscli is no longer installed —
        // campaign transfers are presigned curl only.
        assert!(
            s.contains("timeout 600 apt-get update"),
            "apt-get not timeout-bounded:\n{s}"
        );
        assert!(
            !s.contains("pip install --quiet --no-cache-dir awscli"),
            "campaign onstart must not install awscli for credentialed uploads:\n{s}"
        );
        // Background periodic log uploader — a hung layer_cmd never reaches
        // the EXIT trap, so this tails /var/log/smid-onstart.log to object store every
        // 30s for live diagnosis (presign + curl from the host).
        assert!(
            s.contains("_smid_log_tail_pid"),
            "missing periodic log uploader:\n{s}"
        );
        // The ~15 GB model is fetched via resumed presigned GET (`curl -C -`),
        // not long-lived AWS credentials. `timeout 1500` bounds a stall.
        assert!(
            s.contains("curl -fL --retry 3")
                && s.contains("-C -")
                && s.contains("/tmp/model.smid")
                && s.contains("http://example/model"),
            "missing resumed presigned model fetch:\n{s}"
        );
        assert!(s.contains("timeout --signal=KILL 1500"), "missing SIGKILL model-fetch timeout bound:\n{s}");
        // Idempotent fetch: a container restart re-runs the onstart; if the
        // 15 GB model already downloaded, skip the re-fetch (run b03f2b1f
        // restarted then re-stalled at 2.8 GiB on every re-fetch).
        assert!(
            s.contains("model already present"),
            "missing idempotent model-fetch skip:\n{s}"
        );
        // venv pip installs are NOT --quiet: the ~11-min `pip install vllm`
        // phase is otherwise a blind silent gap (run b03f2b1f restarted here
        // with zero log trace). --progress-bar off keeps the log clean of \r
        // spam while still emitting the per-package Download lines.
        assert!(s.contains("--progress-bar off"), "missing --progress-bar off on venv pip installs (need observability of the install phase):\n{s}");
        assert!(
            !s.contains("--quiet --no-cache-dir vllm"),
            "vllm pip install still --quiet (hides the install phase from diagnostics):\n{s}"
        );
        // Fixed-object log/marker uploads use host-minted presigned PUTs.
        assert!(
            s.contains("$SMID_ONSTART_LOG_PUT_URL")
                && s.contains("$SMID_OK_PUT_URL")
                && s.contains("$SMID_FAIL_PUT_URL"),
            "missing presigned log/marker PUT URLs:\n{s}"
        );
    }

    #[test]
    fn l4_onstart_is_valid_bash_after_baseline_substitution() {
        use std::io::Write;
        use std::process::{Command, Stdio};

        let script = l4_script_with_mmlu_floor(50.0);
        let mut child = Command::new("bash")
            .arg("-n")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("bash must be available for generated onstart validation");
        child
            .stdin
            .take()
            .expect("bash stdin")
            .write_all(script.as_bytes())
            .expect("write generated onstart to bash");
        let output = child.wait_with_output().expect("wait for bash -n");
        assert!(
            output.status.success(),
            "generated L4 onstart is not valid bash:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn l3_onstart_still_serves_and_probes() {
        // Regression guard: the L4 arm was inserted into the same match as
        // L3 — ensure the L3 serve+probe arm is intact.
        let s = script(TestLayer::L3, "chat-mixed", "a100-sxm-40gb");
        assert!(s.contains("smid serve"), "L3 lost its serve command:\n{s}");
        assert!(
            s.contains("/v1/chat/completions"),
            "L3 lost its chat probe:\n{s}"
        );
        assert!(
            s.contains("\\\"model\\\":\\\"$SMID_MODEL_ID\\\"")
                && !s.contains("\\\"model\\\":\\\"smid\\\""),
            "L3 chat probe does not request the loaded model identity:\n{s}"
        );
        assert!(
            s.contains("d.get(\"execution_target\") == \"cuda\"")
                && s.contains("os.environ[\"SMID_MODEL_ID\"]")
                && s.contains("c.strip()"),
            "L3 does not validate CUDA readiness and non-empty chat content:\n{s}"
        );
        assert!(
            s.contains("fail_capture"),
            "L3 lost its fail_capture trap:\n{s}"
        );
        assert!(
            s.contains("waiting for /health (up to 600s)")
                && s.contains("for i in $(seq 1 600)")
                && s.contains("kill -0 \"$SERVE_PID\""),
            "L3 cold-JIT wait is not bounded or process-aware:\n{s}"
        );
        assert!(
            s.contains("runs/$SMID_RUN_ID/logs/serve.log"),
            "L3 server log is not preserved by fail_capture:\n{s}"
        );
        assert!(
            s.contains("kill -TERM \"$SERVE_PID\""),
            "L3 server is not cleaned up after a failed probe:\n{s}"
        );
        assert!(
            !s.contains("unsupported layer"),
            "L3 hit the defensive stub:\n{s}"
        );
    }

    #[test]
    fn l3_onstart_is_valid_bash_with_response_contracts() {
        use std::io::Write;
        use std::process::{Command, Stdio};

        let script = script(TestLayer::L3, "serve-probe", "l4-24gb");
        let mut child = Command::new("bash")
            .arg("-n")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("bash must be available for generated onstart validation");
        child
            .stdin
            .take()
            .expect("bash stdin")
            .write_all(script.as_bytes())
            .expect("write generated onstart to bash");
        let output = child.wait_with_output().expect("wait for bash -n");
        assert!(
            output.status.success(),
            "generated L3 onstart is not valid bash:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn l2_onstart_requires_real_device_dispatch() {
        let s = script(
            TestLayer::L2,
            "component-tests-fingerprint",
            "a100-sxm-40gb",
        );
        assert!(s.contains("export SMID_STRICT_KERNELS=1"));
        assert!(s.contains("export SMID_DEVICE_ACTIVATIONS=1"));
        assert!(s.contains("component-tests fingerprint"));
    }

    #[test]
    fn confidence_onstart_batches_l1_l2_and_megakernel_ab() {
        let s = script(TestLayer::L2, "component-tests-confidence", "h100-sxm-80gb");
        assert!(s.contains("export SMID_STRICT_KERNELS=1"));
        assert!(s.contains("export SMID_DEVICE_ACTIVATIONS=1"));
        assert!(s.contains("component-tests confidence"));
        assert!(s.contains("--upload"));
        assert!(s.contains("/tmp/smid-confidence.json"));
    }

    #[test]
    fn confidence_onstart_is_compacted_below_vast_inline_limit() {
        let raw = script(TestLayer::L2, "component-tests-confidence", "h100-sxm-80gb");
        let payload = vastai_provider::compact_onstart_script(&raw, None).unwrap();
        assert!(payload.len() <= vastai_provider::VAST_ONSTART_MAX_BYTES);
        assert!(payload.len() < raw.len());
        assert!(payload.contains("base64 -d | gzip -d"));
    }

    #[test]
    fn l1_onstart_requires_real_device_dispatch() {
        let s = script(TestLayer::L1, "component-tests-kernels", "any-cuda-spot");
        assert!(s.contains("export SMID_STRICT_KERNELS=1"));
        assert!(s.contains("if [ \"$SMID_LAYER\" = \"L1\" ] || [ \"$SMID_LAYER\" = \"L2\" ]"));
        assert!(s.contains("export SMID_DEVICE_ACTIVATIONS=1"));
        assert!(s.contains("component-tests kernels"));
    }
}

#[cfg(test)]
mod bench_config_tests {
    use super::{
        arm_required_fusion_health, benchmark_protocol_for_target, emit_benchmark_report,
        parse_benchmark_baselines, parse_benchmark_workload, validate_fusion_health,
        validate_host_weight_residency, validate_mmlu_floor, validate_required_fusion_growth,
        validate_smid_measurement, REQUIRED_FUSION_HEALTH,
    };

    fn fusion_health(
        [(elementwise_groups, elementwise_launches), (bias_groups, bias_launches), (parallel_groups, parallel_launches), (rope_attention_groups, rope_attention_launches), (decode_groups, decode_launches)]: [(u64, u64); 5],
    ) -> serde_json::Value {
        serde_json::json!({
            "fusion_plan": {
                "matmul_elementwise_groups": elementwise_groups,
                "matmul_bias_groups": bias_groups,
                "parallel_matmul_groups": parallel_groups,
                "rope_attention_groups": rope_attention_groups,
                "decode_qkv_rope_attention_groups": decode_groups,
            },
            "cuda_launches": {
                "fused_matmul_elementwise": elementwise_launches,
                "fused_matmul_bias": bias_launches,
                "fused_parallel_matmul": parallel_launches,
                "fused_rope_attention": rope_attention_launches,
                "fused_decode_qkv_rope_attention": decode_launches,
            },
        })
    }

    #[test]
    fn fusion_acceptance_requires_each_static_topology_and_counter_growth() {
        let before = fusion_health([(32, 0), (84, 7), (28, 2), (28, 3), (28, 4)]);
        let armed = arm_required_fusion_health(&before, &REQUIRED_FUSION_HEALTH).unwrap();
        assert_eq!(armed.len(), 5);
        assert_eq!(armed[0].initial_launches, 0);
        assert_eq!(armed[1].initial_launches, 7);
        assert_eq!(armed[2].initial_launches, 2);
        assert_eq!(armed[3].initial_launches, 3);
        assert_eq!(armed[4].initial_launches, 4);

        let after = fusion_health([(32, 96), (84, 259), (28, 30), (28, 31), (28, 32)]);
        validate_required_fusion_growth(&after, &armed).unwrap();

        let stalled = validate_required_fusion_growth(
            &fusion_health([(32, 0), (84, 259), (28, 30), (28, 31), (28, 32)]),
            &armed,
        )
        .unwrap_err()
        .to_string();
        assert!(stalled.contains("did not advance"));
        assert!(stalled.contains("MatMul+Elementwise"));
        assert!(stalled.contains("before=0, after=0"));
    }

    #[test]
    fn fusion_acceptance_fails_closed_on_missing_or_zero_telemetry() {
        let bias = REQUIRED_FUSION_HEALTH[1];
        let zero_groups = validate_fusion_health(
            &fusion_health([(1, 0), (0, 0), (1, 0), (1, 0), (1, 0)]),
            bias,
        )
        .unwrap_err()
        .to_string();
        assert!(zero_groups.contains("no weighted MatMul+Bias fusion groups"));

        let missing_plan = validate_fusion_health(
            &serde_json::json!({
            "cuda_launches": {"fused_matmul_bias": 1}
            }),
            bias,
        )
        .unwrap_err()
        .to_string();
        assert!(missing_plan.contains("matmul_bias_groups is missing"));

        let missing_counter = validate_fusion_health(
            &serde_json::json!({
                "fusion_plan": {"matmul_bias_groups": 1}
            }),
            bias,
        )
        .unwrap_err()
        .to_string();
        assert!(missing_counter.contains("fused_matmul_bias is missing"));
    }

    #[test]
    fn host_weight_acceptance_enforces_ceiling_and_fails_closed() {
        let health = serde_json::json!({
            "host_weight_bytes": 2_181_500_000_u64,
            "host_weight_tensors": 86,
        });
        assert_eq!(
            validate_host_weight_residency(&health, 2_250_000_000).unwrap(),
            2_181_500_000
        );

        let exceeded = validate_host_weight_residency(&health, 2_000_000_000)
            .unwrap_err()
            .to_string();
        assert!(exceeded.contains("2181500000 bytes"));
        assert!(exceeded.contains("SMID_MAX_HOST_WEIGHT_BYTES=2000000000"));

        let missing = validate_host_weight_residency(&serde_json::json!({}), u64::MAX)
            .unwrap_err()
            .to_string();
        assert!(missing.contains("host_weight_bytes is missing"));

        let malformed = validate_host_weight_residency(
            &serde_json::json!({"host_weight_bytes": "2181500000"}),
            u64::MAX,
        )
        .unwrap_err()
        .to_string();
        assert!(malformed.contains("not an unsigned integer"));
    }

    #[test]
    fn benchmark_json_is_written_to_requested_path() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested/benchmark.json");
        let report = smid_bench::Report {
            markdown: "# report".into(),
            json: "[{\"stack\":\"smid\"}]".into(),
            workload_hash: "abc".into(),
        };
        emit_benchmark_report(&report, Some(&path)).unwrap();
        assert_eq!(
            std::fs::read_to_string(path).unwrap(),
            "[{\"stack\":\"smid\"}]"
        );
    }

    #[test]
    fn smid_mmlu_floor_fails_before_baselines_on_gross_quality_loss() {
        let measured = smid_bench::RunResult {
            baseline: "smid".into(),
            workload: "long-context-decode".into(),
            ttft_ms: 1397.4,
            throughput_tok_s: 11.08,
            mmlu_score: 0.0,
            error_budget: 0.0,
            speedup: 1.0,
            duration: std::time::Duration::from_secs(1),
            tokens_generated: 128,
            success: true,
            error: None,
            saturation: None,
        };
        let error = validate_smid_measurement(&measured, Some(50.0))
            .unwrap_err()
            .to_string();
        assert!(error.contains("MMLU 0.00 < required 50.00"));
        assert!(error.contains("refusing to launch baselines"));

        let mut passing = measured;
        passing.mmlu_score = 50.0;
        validate_smid_measurement(&passing, Some(50.0)).unwrap();
        validate_smid_measurement(&passing, None).unwrap();

        let mut failed = passing.clone();
        failed.success = false;
        failed.error = Some("engine diverged".into());
        assert!(validate_smid_measurement(&failed, None)
            .unwrap_err()
            .to_string()
            .contains("engine diverged"));

        let mut invalid = passing;
        invalid.tokens_generated = 0;
        assert!(validate_smid_measurement(&invalid, None)
            .unwrap_err()
            .to_string()
            .contains("invalid metrics"));
    }

    #[test]
    fn smid_mmlu_floor_rejects_invalid_configuration() {
        validate_mmlu_floor(None).unwrap();
        validate_mmlu_floor(Some(0.0)).unwrap();
        validate_mmlu_floor(Some(100.0)).unwrap();
        assert!(validate_mmlu_floor(Some(-0.1)).is_err());
        assert!(validate_mmlu_floor(Some(100.1)).is_err());
        assert!(validate_mmlu_floor(Some(f64::NAN)).is_err());
    }

    #[test]
    fn benchmark_baselines_are_strict_and_deduplicated() {
        let parsed = parse_benchmark_baselines("vllm, sglang", "Qwen/Qwen2.5-7B-Instruct").unwrap();
        assert_eq!(
            parsed
                .iter()
                .map(|baseline| baseline.name.as_str())
                .collect::<Vec<_>>(),
            vec!["vllm", "sglang"]
        );

        assert!(parse_benchmark_baselines("", "model").is_err());
        assert!(parse_benchmark_baselines("vllm,vllm", "model").is_err());
        let err = parse_benchmark_baselines("vllm,typo", "model").unwrap_err();
        assert!(err
            .to_string()
            .contains("unknown benchmark baseline 'typo'"));
    }

    #[test]
    fn benchmark_workloads_are_strict_and_preserve_batch_size() {
        assert_eq!(
            parse_benchmark_workload("chat-mixed").unwrap().batch_size,
            1
        );
        assert_eq!(
            parse_benchmark_workload("throughput-batch-2")
                .unwrap()
                .batch_size,
            2
        );
        assert_eq!(
            parse_benchmark_workload("throughput-batch-4")
                .unwrap()
                .batch_size,
            4
        );
        assert_eq!(
            parse_benchmark_workload("throughput-batch-8")
                .unwrap()
                .batch_size,
            8
        );
        let err = parse_benchmark_workload("throughput-batch-80").unwrap_err();
        assert!(err.to_string().contains("unknown benchmark workload"));
    }

    #[test]
    fn benchmark_protocol_cites_the_requested_gpu_sku() {
        for target in [
            "h100-sxm-80gb",
            "h200-sxm-141gb",
            "a100-sxm-80gb",
            "a100-sxm-40gb",
            "l4-24gb",
            "any-cuda-spot",
        ] {
            assert_eq!(
                benchmark_protocol_for_target(target).unwrap().gpu_sku,
                target
            );
        }
        let err = benchmark_protocol_for_target("a100-smx-80gb").unwrap_err();
        assert!(err.to_string().contains("unknown benchmark target"));
    }
}

#[cfg(test)]
mod bench_subprocess_tests {
    //! Lifecycle tests for the `smid serve` subprocess that `cmd_bench`
    //! spawns. The whole point of moving the bench's smid server from an
    //! in-process tokio task to an out-of-process child is to actually
    //! release VRAM between smid measurement and baseline measurement —
    //! verified here by the kill contract (start_kill + wait terminates
    //! the child deterministically), not by an actual GPU which isn't
    //! available in CI.
    use super::spawn_smid_serve_subprocess;
    use std::time::{Duration, Instant};

    #[tokio::test]
    async fn spawned_child_can_be_killed_and_reaped_within_a_few_seconds() {
        // Pass a deliberately invalid .smid path: spawn itself still
        // succeeds (the OS creates the child process), but the child
        // crashes immediately on read. We just want to exercise the
        // kill lifecycle, not measure anything.
        let bogus = std::path::Path::new("/tmp/smid-bench-test-nonexistent.smid");
        let addr = "127.0.0.1:1";
        let mut child = spawn_smid_serve_subprocess(bogus, addr)
            .await
            .expect("spawn_smid_serve_subprocess should succeed even with a bogus binary path");
        let pid = child.id().expect("spawned child must have a pid");
        assert!(pid > 0, "child pid should be non-zero, got {pid}");

        // The child is its own process: it MUST die when we kill it.
        // (Contrast the old in-process design, where the CudaDevice was
        // held by the bench process and could never be released — the
        // very bug these tests guard against.)
        let start = Instant::now();
        let _ = child.start_kill();
        let status = child
            .wait()
            .await
            .expect("child.wait() after start_kill() should return cleanly");
        let elapsed = start.elapsed();

        // SIGKILL + reap should be near-instant. 10s is a generous upper
        // bound that catches hangs (the failure mode we want to detect)
        // without flaking on a slow CI host.
        assert!(
            elapsed < Duration::from_secs(10),
            "kill+reap took too long: {elapsed:?}"
        );
        // SIGKILL exit shows up as `signal: Some(9)` on Unix. We don't
        // care about the *kind* of exit — only that the process is gone.
        // (Using `status.success()` would be wrong; SIGKILL is not
        // "success".)
        tracing::info!("child pid={pid} reaped after {elapsed:?} with status {status:?}");
    }

    #[tokio::test]
    async fn kill_on_drop_terminates_child_if_handler_drops_it_early() {
        // Safety-net test: `cmd_bench` sets `kill_on_drop(true)` on the
        // child so that an early `return` or panic in the bench path
        // (e.g. an unexpected panic) still terminates the
        // smid server. Without this, a panic in the bench orchestrator
        // would leak the live child + its VRAM.
        //
        // We can't easily simulate a panic in async code without
        // tokio::task::spawn; instead we drop the `Child` and verify the
        // child is no longer running. Tokio's `kill_on_drop` sends the
        // kill signal but cannot synchronously `wait(2)` from Drop, so a
        // terminated zombie may remain in /proc until the parent runtime
        // exits. A zombie has already released its CUDA context and VRAM;
        // normal cmd_bench paths still call `wait().await` explicitly.
        let bogus = std::path::Path::new("/tmp/smid-bench-test-nonexistent.smid");
        let child = spawn_smid_serve_subprocess(bogus, "127.0.0.1:1")
            .await
            .expect("spawn should succeed");
        let pid = child.id().expect("child must have a pid");

        // Drop the child — kill_on_drop fires here.
        drop(child);

        // Poll /proc for up to 5s waiting for the process to disappear or
        // enter the zombie state. On macOS this is /proc-less; skip there.
        #[cfg(target_os = "linux")]
        {
            let stat_path = format!("/proc/{pid}/stat");
            let start = Instant::now();
            loop {
                let state = std::fs::read_to_string(&stat_path)
                    .ok()
                    .and_then(|stat| stat.rsplit_once(") ").map(|(_, tail)| tail.to_string()))
                    .and_then(|tail| tail.chars().next());
                if state.is_none() || state == Some('Z') {
                    break;
                }
                if start.elapsed() > Duration::from_secs(5) {
                    panic!(
                        "child pid={pid} still running after 5s (state={state:?}) — kill_on_drop did not terminate it"
                    );
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            // Best we can do cross-platform: just give the drop a moment
            // to settle, then succeed.
            tokio::time::sleep(Duration::from_millis(200)).await;
            tracing::info!("non-linux host; skipped /proc presence check for pid={pid}");
        }
    }
}
