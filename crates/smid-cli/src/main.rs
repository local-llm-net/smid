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

use anyhow::Result;
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "smid")]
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
        /// Opt-in for unvalidated approximate algorithms
        /// (Maddness, Performer, Polynomial attention)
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
    },
    /// Run benchmarks against pinned baselines
    Bench {
        /// Path to .smid binary
        #[arg(long)]
        binary: PathBuf,
        /// Comma-separated baseline names (vllm,sglang,trt-llm)
        #[arg(long, default_value = "vllm,sglang")]
        baselines: String,
        /// Workload name (chat-mixed, long-context-decode, long-prefill, throughput-batch-8)
        #[arg(long, default_value = "chat-mixed")]
        workload: String,
        /// Target GPU SKU for reproducibility protocol
        #[arg(long, default_value = "h100-sxm-80gb")]
        target: String,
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
    /// Run an autonomous benchmark campaign against vast.ai
    Orchestrate {
        /// Path to a campaign.yaml
        #[arg(long)]
        campaign: PathBuf,
        /// Parse + expand the matrix without provisioning any instances
        #[arg(long, default_value_t = false)]
        dry_run: bool,
        /// Restrict to a single test layer (`L0`/`L1`/`L2`/`L3`/`L4`).
        /// Repeat to allow multiple.
        #[arg(long = "layer")]
        layers: Vec<String>,
        /// Restrict to jobs carrying any of these component tags.
        /// Repeat to allow multiple.
        #[arg(long = "only-tag")]
        only_tags: Vec<String>,
    },
    /// Hetzner object-storage operations
    Storage {
        #[command(subcommand)]
        cmd: StorageCmd,
    },
    /// Read telemetry from object storage and print summaries
    Telemetry {
        #[command(subcommand)]
        cmd: TelemetryCmd,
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
enum StorageCmd {
    /// List object keys under a prefix
    List {
        /// Key prefix (e.g. `runs/`, `dedup/`)
        #[arg(long, default_value = "")]
        prefix: String,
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
    /// Aggregate by component tag and rank by failure-rate × spend
    Triage {
        /// Number of runs to consider (most recent)
        #[arg(long, default_value = "200")]
        last: usize,
        /// Upload the markdown report to reports/{date}/triage.md
        #[arg(long, default_value_t = false)]
        upload: bool,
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
    let cli = Cli::parse();

    match cli.command {
        Commands::Ingest { checkpoint, out } => cmd_ingest(checkpoint, out).await,
        Commands::Analyze { ir, checkpoint, target } => cmd_analyze(ir, checkpoint, target).await,
        Commands::Select { bundle, target } => cmd_select(bundle, target).await,
        Commands::Compile {
            checkpoint,
            target,
            out,
            experimental_approx,
        } => cmd_compile(checkpoint, target, out, experimental_approx).await,
        Commands::Serve { binary, addr } => cmd_serve(binary, addr).await,
        Commands::Bench { binary, baselines, workload, target } => {
            cmd_bench(binary, baselines, workload, target).await
        }
        Commands::Eval { binary, suite, count, via_server } => {
            cmd_eval(binary, suite, count, via_server).await
        }
        Commands::Calibration { cmd } => match cmd {
            CalibrationCmd::List => cmd_calibration_list().await,
            CalibrationCmd::Build { input, out, model } => {
                cmd_calibration_build(input, out, model).await
            }
        },
        Commands::Lora => cmd_lora().await,
        Commands::Orchestrate {
            campaign,
            dry_run,
            layers,
            only_tags,
        } => cmd_orchestrate(campaign, dry_run, layers, only_tags).await,
        Commands::Storage { cmd } => match cmd {
            StorageCmd::List { prefix } => cmd_storage_list(prefix).await,
            StorageCmd::Heartbeats {
                orphan_after_s,
                orphans_only,
            } => cmd_storage_heartbeats(orphan_after_s, orphans_only).await,
            StorageCmd::VolumeLayout { root } => cmd_storage_volume_layout(root).await,
            StorageCmd::VolumeInventory {
                root,
                volume_id,
                instance_id,
                no_upload,
            } => cmd_storage_volume_inventory(root, volume_id, instance_id, no_upload).await,
        },
        Commands::Telemetry { cmd } => match cmd {
            TelemetryCmd::Summary { last } => cmd_telemetry_summary(last).await,
            TelemetryCmd::Triage { last, upload } => cmd_telemetry_triage(last, upload).await,
        },
        Commands::Replay {
            reproducer,
            weights,
            atol,
            rtol,
        } => cmd_replay(reproducer, weights, atol, rtol).await,
    }
}

async fn cmd_telemetry_triage(last: usize, upload: bool) -> Result<()> {
    let s = open_storage().await?;
    let store = smid_storage::TelemetryStore::new(s.clone());
    let mut ids = store.list_run_ids().await?;
    ids.sort();
    ids.reverse();
    let ids: Vec<String> = ids.into_iter().take(last).collect();

    let mut records: Vec<smid_storage::TelemetryRecord> = Vec::with_capacity(ids.len());
    for id in &ids {
        if let Some(r) = store.get(id).await? {
            records.push(r);
        }
    }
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
                anyhow::bail!(
                    "input length {} ≠ m·k = {}·{} = {}",
                    a.len(),
                    m,
                    k,
                    m * k
                );
            }
            if w.len() != k * n && !w.is_empty() {
                anyhow::bail!(
                    "weight length {} ≠ k·n = {}·{} = {}",
                    w.len(),
                    k,
                    n,
                    k * n
                );
            }
            let reference = smid_component_tests::reference::matmul_f32(&a, &w, m, n, k);
            // Run smid through the engine to compare.
            let case = smid_component_tests::l1::KernelCase::matmul_f32(m, n, k, 0);
            let mut engine = smid_runtime::engine::Engine::compile_cpu_fallback(&case.module)?;
            engine.weights.insert("W".into(), w.clone());
            let mut inputs = std::collections::HashMap::new();
            inputs.insert(smid_ir::TensorId(0), a.clone());
            let smid_out = engine.run_module(&inputs)?;

            let compare = smid_component_tests::reference::compare(&smid_out, &reference, rtol, atol);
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

async fn cmd_orchestrate(
    campaign_path: PathBuf,
    dry_run: bool,
    layers_filter: Vec<String>,
    only_tags: Vec<String>,
) -> Result<()> {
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

    println!("# Campaign: {}", campaign.name);
    println!("- region: {}", campaign.region);
    println!(
        "- ceilings: ${:.2}/job, ${:.2}/session",
        ceilings.per_job_usd, ceilings.per_session_usd
    );
    println!("- idle timeout: {}s", campaign.idle_timeout_s);
    println!("- max wall/job: {}s", campaign.max_wall_s);
    println!(
        "- spot only: {}",
        if campaign.allow_on_demand {
            "no (on-demand fallback allowed)"
        } else {
            "yes"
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
        println!(
            "  [{:02}] layer={:?} model={} gpu={} workload={}{}",
            i + 1,
            j.layer,
            j.model,
            j.gpu_sku,
            j.workload,
            tag_str,
        );
    }

    if dry_run {
        println!("\n(dry-run): not provisioning any instances.");
        return Ok(());
    }

    // Production path lights up once VastAiProvider lands in this crate's
    // dependency graph. Until then we refuse to provision so a user
    // cannot accidentally spend money.
    tracing::warn!("provider not yet wired; refusing to provision");
    anyhow::bail!(
        "vast.ai provider not yet wired into the orchestrator. Run with --dry-run to validate the campaign, then connect the provider once the API surface lands."
    )
}

async fn open_storage() -> Result<smid_storage::S3ObjectStore> {
    smid_storage::S3ObjectStore::from_hetzner_env().await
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
            h.instance_id,
            h.run_id,
            h.gpu_sku,
            h.dollars_per_hour,
            h.started_at,
            age,
            h.campaign
        );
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
    println!("# Telemetry summary (last {})\n", ids.len());
    println!("| run_id | campaign | gpu | model | outcome | tok/s | mmlu | $ | $/test |");
    println!("|---|---|---|---|---|---|---|---|---|");
    for id in ids {
        if let Some(r) = store.get(&id).await? {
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
    }
    Ok(())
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
                        tracing::warn!("failed to read weight {}: {}. using synthetic fallback.", name, e);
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

            let analysis =
                smid_analysis::weight_structure::analyze_matrix(&data, rows, cols,
                )?;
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

async fn cmd_compile(
    checkpoint: PathBuf,
    target: String,
    out: PathBuf,
    experimental_approx: bool,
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

    // 2. Analyze → AnalysisBundle + collect weights for constant-folding.
    let mut bundle = smid_analysis::bundle::AnalysisBundle::new(module.nodes.len() as u32);
    let mut weight_map = smid_codegen_cuda::emitter::WeightMap::new();
    for node in &module.nodes {
        use smid_ir::ops::Op;
        if let Op::MatMul(m) = &node.op {
            let rows = m.k as usize;
            let cols = m.n as usize;

            let data: Vec<f32> = if let Some(name) = m.weight_name.as_ref() {
                tracing::info!("reading real weight: {} ({}x{})", name, rows, cols);
                match smid_ingest::checkpoint::load_tensor_f32(&checkpoint, name) {
                    Ok(d) => d,
                    Err(e) => {
                        tracing::warn!("failed to read weight {}: {}. using synthetic fallback.", name, e);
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

            // Store weight for constant-folding if this is a weight matrix.
            if m.b_is_weight {
                weight_map.insert(node.id.0, data.clone());
            }

            let analysis =
                smid_analysis::weight_structure::analyze_matrix(&data, rows, cols,
                )?;
            let mut hash = [0u8; 32];
            hash[0] = node.id.0 as u8;
            bundle.insert_weight(hash, analysis);
        }
    }
    tracing::info!("analysis bundle built, {} weights for constant-folding", weight_map.len());

    // 3. Resolve CUDA target (needed for selection cost model).
    let cuda_target = smid_codegen_cuda::CudaTarget::from_sku(&target
    ).unwrap_or_else(|| {
        tracing::warn!("unknown target '{}', defaulting to A100", target);
        smid_codegen_cuda::CudaTarget::from_sku("a100").unwrap()
    });

    // 4. Select → SelectionResult.
    let catalog = smid_algorithms::default_catalog();
    let target_desc = smid_algorithms::algorithm::Target {
        id: target.clone(),
        hbm_bandwidth_gb_s: cuda_target.hbm_bandwidth_gb_s,
    };
    let mut sel_ctx = smid_algorithms::algorithm::Context::default();
    sel_ctx.allow_unvalidated_approx = experimental_approx;
    if experimental_approx {
        tracing::warn!("--experimental-approx enabled: unvalidated approximation algorithms may be selected");
    }
    let selection = smid_selection::optimizer::select_with_context(
        &module,
        &bundle,
        &catalog,
        &target_desc,
        &sel_ctx,
    )?;
    tracing::info!(
        "selection complete: {} choices, total cost: {:.2}",
        selection.choices.len(),
        selection.total_cost()
    );

    // 5. Tile-shape autotuning (Phase 1: lookup table).
    let tile_db = smid_codegen_cuda::autotune::default_tile_database();
    let arch = cuda_target.arch();
    let mut tiled_nodes = 0u32;
    for node in &module.nodes {
        use smid_ir::ops::Op;
        if let Op::MatMul(m) = &node.op {
            let key = smid_codegen_cuda::autotune::MatmulKey::with_sku(
                m.m, m.n, m.k, m.a_dtype, &arch, &cuda_target.name
            );
            if let Some(cfg) = tile_db.lookup(&key) {
                tracing::info!(
                    "node {:?}: matmul {}x{}x{} -> tile {}x{}x{} ({} TFlops)",
                    node.id, m.m, m.n, m.k,
                    cfg.tile_m, cfg.tile_n, cfg.tile_k,
                    cfg.estimated_tflops
                );
                tiled_nodes += 1;
            }
        }
    }
    tracing::info!("tile-shape lookup: {} / {} matmul nodes matched", tiled_nodes, weight_map.len() as u32);

    // 5. Emit GPU kernels (with constant-folded weights).
    let gpu_out = out.join("cuda");
    let gpu_files = smid_codegen_cuda::emitter::emit_and_compile_with_weights_and_target(
        &module, &gpu_out, &weight_map, &arch
    )?;
    tracing::info!(
        "GPU codegen emitted {} file(s)",
        gpu_files.len()
    );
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
    let mut smid_binary = smid_ir::binary::SmidBinary::new("llama-3-8b");
    smid_binary.fingerprint = fingerprint_json;

    // Build raw data: serialized IR + packed weights.
    let ir_bytes = smid_ir::archive::serialize(&module)?;
    let mut raw_data = Vec::new();

    // IR section.
    let ir_offset = raw_data.len() as u64;
    raw_data.extend_from_slice(&ir_bytes);
    let ir_size = ir_bytes.len() as u64;
    smid_binary.ir_offset = ir_offset;
    smid_binary.ir_size = ir_size;

    // Weight section: pack each weight tensor and record its offset.
    use smid_ir::ops::Op;
    let weight_data_offset = raw_data.len() as u64;
    let mut weight_offset = weight_data_offset;
    for node in &module.nodes {
        if let Op::MatMul(m) = &node.op {
            if m.b_is_weight {
                if let Some(wn) = m.weight_name.as_ref() {
                    let rows = m.k as usize;
                    let cols = m.n as usize;
                    let data: Vec<f32> = smid_ingest::checkpoint::load_tensor_f32(&checkpoint, wn)
                        .unwrap_or_else(|_| {
                            (0..rows * cols)
                                .map(|i| ((i % 17) as f32 - 8.0) * 0.01)
                                .collect()
                        });
                    // Pack f32 → bytes.
                    let mut bytes = Vec::with_capacity(data.len() * 4);
                    for v in &data {
                        bytes.extend_from_slice(&v.to_le_bytes());
                    }
                    let size = bytes.len() as u64;
                    smid_binary.weight_entries.push(smid_ir::binary::WeightEntry {
                        name: wn.to_string(),
                        hash: [0u8; 32],
                        shape: vec![rows as u32, cols as u32],
                        dtype: smid_ir::ops::DType::F32,
                        offset: weight_offset,
                        size,
                    });
                    raw_data.extend_from_slice(&bytes);
                    weight_offset += size;
                }
            }
        }
    }
    smid_binary.weight_data_offset = weight_data_offset;
    smid_binary.weight_data_size = weight_offset - weight_data_offset;

    for (i, path) in gpu_files.iter().enumerate() {
        let data = std::fs::read(path)?;
        smid_binary.kernel_entries.push(smid_ir::binary::KernelEntry {
            name: format!("smid_kernel_{}", i),
            offset: raw_data.len() as u64,
            size: data.len() as u64,
            arch: target.clone(),
        });
        raw_data.extend_from_slice(&data);
    }

    tracing::info!(
        "packaged binary: ir={} bytes, weights={} entries ({} bytes), kernels={}",
        ir_size,
        smid_binary.weight_entries.len(),
        smid_binary.weight_data_size,
        smid_binary.kernel_entries.len()
    );

    let binary_bytes = smid_ir::binary::serialize_binary(&smid_binary, &raw_data)?;
    let binary_path = out.join("model.smid");
    std::fs::write(&binary_path, &binary_bytes)?;
    tracing::info!(".smid binary written to: {} ({} bytes)", binary_path.display(), binary_bytes.len());

    tracing::info!("compile complete");
    Ok(())
}

async fn cmd_serve(binary: PathBuf, addr: String) -> Result<()> {
    tracing::info!(
        "serving binary: {} on {}",
        binary.display(),
        addr
    );
    let bytes = std::fs::read(&binary)?;
    tracing::info!("loaded .smid binary ({} bytes)", bytes.len());

    let archive = smid_ir::binary::SmidBinaryArchive::parse(&bytes)?;
    tracing::info!(
        "parsed metadata: model={}, kernels={}, weights={}",
        archive.metadata().model_name,
        archive.metadata().kernel_entries.len(),
        archive.metadata().weight_entries.len()
    );

    smid_runtime::server::serve(&addr, Some(archive)).await
}

async fn cmd_bench(binary: PathBuf, baselines: String, workload: String, target: String) -> Result<()> {
    tracing::info!("benchmarking binary: {} with baselines: {}", binary.display(), baselines);

    // Load and parse the .smid binary so the spawned server can use it.
    let bytes = std::fs::read(&binary)?;
    tracing::info!("loaded .smid binary ({} bytes)", bytes.len());
    let archive = smid_ir::binary::SmidBinaryArchive::parse(&bytes)?;
    let model_name = archive.metadata().model_name.to_string();

    let baseline_list: Vec<smid_bench::Baseline> = baselines
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|name| match name {
            "vllm" => smid_bench::Baseline::vllm(),
            "sglang" => smid_bench::Baseline::sglang(),
            "trt-llm" => smid_bench::Baseline::trt_llm(),
            other => {
                tracing::warn!("unknown baseline '{}', using vllm as fallback", other);
                smid_bench::Baseline::vllm()
            }
        })
        .collect();

    let workload = match workload.as_str() {
        "chat-mixed" => smid_bench::Workload::chat_mixed(),
        "long-context-decode" => smid_bench::Workload::long_context_decode(),
        "long-prefill" => smid_bench::Workload::long_prefill(),
        "throughput-batch-8" => smid_bench::Workload::throughput_batch_8(),
        _ => {
            tracing::warn!("unknown workload '{}', using chat-mixed", workload);
            smid_bench::Workload::chat_mixed()
        }
    };

    let protocol = if target.contains("h200") {
        smid_bench::ReproProtocol::h200()
    } else {
        smid_bench::ReproProtocol::h100()
    };

    // Spawn the smid server on a per-bench port. The task is dropped when this
    // function returns, which closes the listener and terminates the server.
    let port: u16 = 3939;
    let addr = format!("127.0.0.1:{port}");
    let server_addr = addr.clone();
    let server_handle = tokio::spawn(async move {
        if let Err(e) = smid_runtime::server::serve(&server_addr, Some(archive)).await {
            tracing::warn!("smid server exited: {e}");
        }
    });

    // Wait for /health.
    let smid_port = match wait_for_smid_health(port, std::time::Duration::from_secs(15)).await {
        Ok(()) => {
            tracing::info!("smid server healthy on :{port}");
            Some(port)
        }
        Err(e) => {
            tracing::warn!("smid server health check failed: {e}; running without live smid row");
            None
        }
    };

    let report = smid_bench::run_with_smid(
        &baseline_list,
        &workload,
        &protocol,
        smid_port,
        &model_name,
    )
    .await?;

    println!("{}", report.markdown);
    server_handle.abort();
    Ok(())
}

async fn wait_for_smid_health(port: u16, timeout: std::time::Duration) -> Result<()> {
    let client = reqwest::Client::new();
    let url = format!("http://127.0.0.1:{port}/health");
    let start = std::time::Instant::now();
    loop {
        if start.elapsed() > timeout {
            anyhow::bail!("smid /health did not respond within {timeout:?}");
        }
        if let Ok(r) = client.get(&url).timeout(std::time::Duration::from_secs(1)).send().await {
            if r.status().is_success() {
                return Ok(());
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
            let id = path.file_stem().unwrap_or_default().to_string_lossy().to_string();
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
                let server_handle = tokio::spawn(async move {
                    let archive = match smid_ir::binary::SmidBinaryArchive::parse(&bytes_for_server) {
                        Ok(a) => a,
                        Err(e) => {
                            tracing::warn!("failed to re-parse archive for server: {e:?}");
                            return;
                        }
                    };
                    if let Err(e) =
                        smid_runtime::server::serve(&addr, Some(archive)).await
                    {
                        tracing::warn!("smid server exited: {e}");
                    }
                });
                wait_for_smid_health(port, std::time::Duration::from_secs(15)).await?;
                let base_url = format!("http://127.0.0.1:{port}");
                let questions = smid_eval::suites::builtin_questions();
                let take = count.min(questions.len());
                let mut results: Vec<smid_eval::suites::MmluResult> = Vec::with_capacity(take);
                let mut correct = 0usize;
                let client = reqwest::Client::new();
                for q in questions.iter().take(take) {
                    let prompt = smid_eval::suites::format_mmlu_prompt(q);
                    let body = serde_json::json!({
                        "model": model_name,
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 16,
                        "stream": false,
                    });
                    let output = match client
                        .post(format!("{base_url}/v1/chat/completions"))
                        .json(&body)
                        .timeout(std::time::Duration::from_secs(60))
                        .send()
                        .await
                    {
                        Ok(r) => match r.json::<serde_json::Value>().await {
                            Ok(v) => v["choices"][0]["message"]["content"]
                                .as_str()
                                .unwrap_or("")
                                .to_string(),
                            Err(_) => String::new(),
                        },
                        Err(e) => {
                            tracing::warn!("eval request failed: {e}");
                            String::new()
                        }
                    };
                    let result = smid_eval::suites::score_mmlu(&output, q.answer);
                    if result.correct {
                        correct += 1;
                    }
                    results.push(result);
                }
                server_handle.abort();
                let accuracy = if take == 0 { 0.0 } else { correct as f64 / take as f64 };
                (accuracy, results)
            } else {
                tracing::info!("running MMLU smoke test (built-in heuristic model, {} questions)", count);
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

async fn cmd_lora() -> Result<()> {
    println!("LoRA Adapter Management");
    println!("=======================");
    println!();
    println!("Status: Phase 4 — LoRA adapter loading and compilation is planned but");
    println!("not yet implemented. The LoRA pipeline will support:");
    println!();
    println!("  • Loading PEFT-format adapters (peft_config.json + adapter_model.safetensors)");
    println!("  • Merging LoRA weights into the base model at compile time");
    println!("  • Batched multi-adapter serving with shared base model KV cache");
    println!("  • Adapter hot-swap without server restart");
    println!();
    println!("Supported adapter formats (planned):");
    println!("  • peft (HuggingFace PEFT)");
    println!("  • LoRA (rank-decomposition matrices A @ B)");
    println!("  • QLoRA (4-bit quantized base + 16-bit adapters)");
    println!();
    println!("Expected CLI usage (Phase 4):");
    println!("  smid lora merge --base ./model.smid --adapter ./lora --out ./merged.smid");
    println!("  smid lora list --binary ./merged.smid");
    println!("  smid lora hot-swap --server http://localhost:3000 --adapter ./new-lora");
    println!();
    println!("See docs/roadmap/phase-4-lora-prod.md for the implementation plan.");

    Ok(())
}
