use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus};

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use serde::{Deserialize, Serialize};

const EXACT_L4_CAMPAIGN: &str = "campaigns/l4-splitk8-policy-qwen7b-l4.yaml";
const STORAGE_ENV: [&str; 5] = [
    "SMID_STORAGE_ENDPOINT",
    "SMID_STORAGE_BUCKET",
    "SMID_STORAGE_REGION",
    "SMID_STORAGE_ACCESS_KEY",
    "SMID_STORAGE_SECRET_KEY",
];

#[derive(Parser)]
#[command(about = "Smid's versioned development and operator workflows")]
struct Cli {
    #[command(subcommand)]
    command: TopLevel,
}

#[derive(Subcommand)]
enum TopLevel {
    /// Check local tools, credentials, cache paths, and optional remote access.
    Doctor(DoctorArgs),
    /// Run the standard Rust development loop.
    Dev(DevArgs),
    /// Fetch or verify pinned Hugging Face inputs.
    Hf {
        #[command(subcommand)]
        command: HfCommand,
    },
    /// Inspect or publish Hetzner Object Storage artifacts.
    Storage {
        #[command(subcommand)]
        command: StorageCommand,
    },
    /// Inspect or clean up Vast resources through the typed client.
    Vast {
        #[command(subcommand)]
        command: VastCommand,
    },
    /// Dry-run, preflight, or launch the north-star benchmark.
    Launch(LaunchArgs),
    /// Validate measured-window GPU saturation in a benchmark artifact.
    Saturation {
        #[command(subcommand)]
        command: SaturationCommand,
    },
    /// Inspect or safely prune repository-local caches.
    Cache {
        #[command(subcommand)]
        command: CacheCommand,
    },
}

#[derive(Args)]
struct DoctorArgs {
    /// Explicit dotenv-style input. It is parsed, never sourced by a shell.
    #[arg(long)]
    env_file: Option<PathBuf>,
    /// Also perform read-only Hetzner and Vast calls.
    #[arg(long)]
    online: bool,
    /// Emit a stable JSON report.
    #[arg(long)]
    json: bool,
}

#[derive(Clone, Copy, ValueEnum)]
enum DevAction {
    Check,
    Test,
    Build,
    /// Build the glibc-compatible paid-run binary into dist/smid.
    Portable,
}

#[derive(Args)]
struct DevArgs {
    #[arg(value_enum, default_value = "check")]
    action: DevAction,
    /// Use the incremental, optimized release-dev profile.
    #[arg(long)]
    optimized: bool,
    /// Optional package selection.
    #[arg(long)]
    package: Option<String>,
}

#[derive(Subcommand)]
enum HfCommand {
    /// Download an immutable repository revision into the local HF cache.
    Fetch(HfFetchArgs),
    /// Re-hash a previously fetched local directory against its manifest.
    Verify(HfVerifyArgs),
}

#[derive(Args)]
struct HfFetchArgs {
    #[arg(long)]
    repo: String,
    /// Commit SHA or immutable tag; moving branches such as main are rejected.
    #[arg(long)]
    revision: String,
    #[arg(long)]
    local_dir: PathBuf,
    #[arg(long = "include")]
    include: Vec<String>,
    #[arg(long)]
    env_file: Option<PathBuf>,
}

#[derive(Args)]
struct HfVerifyArgs {
    #[arg(long)]
    local_dir: PathBuf,
}

#[derive(Subcommand)]
enum StorageCommand {
    /// Perform a put/get/delete round trip.
    Ping(EnvArgs),
    /// List an object prefix without mutation.
    Inventory(StorageInventoryArgs),
    /// Download one exact object without silently replacing a local file.
    Fetch(StorageFetchArgs),
    /// Publish a content-addressed artifact through smid-storage.
    Publish(StoragePublishArgs),
}

#[derive(Args)]
struct EnvArgs {
    #[arg(long)]
    env_file: PathBuf,
}

#[derive(Args)]
struct StorageInventoryArgs {
    #[arg(long)]
    env_file: PathBuf,
    #[arg(long, default_value = "")]
    prefix: String,
}

#[derive(Args)]
struct StorageFetchArgs {
    #[arg(long)]
    env_file: PathBuf,
    #[arg(long)]
    key: String,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    overwrite: bool,
}

#[derive(Args)]
struct StoragePublishArgs {
    #[arg(long)]
    env_file: PathBuf,
    #[arg(long)]
    file: PathBuf,
    #[arg(long, default_value = "smid-binary")]
    kind: String,
    #[arg(long)]
    model_id: Option<String>,
}

#[derive(Subcommand)]
enum VastCommand {
    /// List Smid-labelled instances; never mutates resources.
    Status(EnvArgs),
    /// List potential orphans, or destroy only after explicit confirmation.
    Orphans(VastOrphansArgs),
}

#[derive(Args)]
struct VastOrphansArgs {
    #[arg(long)]
    env_file: PathBuf,
    #[arg(long)]
    destroy: bool,
    #[arg(long, requires = "destroy")]
    confirm_destroy: bool,
}

#[derive(Args)]
struct LaunchArgs {
    #[arg(long)]
    env_file: Option<PathBuf>,
    #[arg(long)]
    binary_key: Option<String>,
    /// Perform paid-run checks without provisioning.
    #[arg(long, conflicts_with = "confirm_spend")]
    preflight: bool,
    /// Provision under the campaign's printed hard ceilings.
    #[arg(long, conflicts_with = "preflight")]
    confirm_spend: bool,
}

#[derive(Subcommand)]
enum SaturationCommand {
    /// Fail when required stacks have missing, sparse, or malformed telemetry.
    Validate(SaturationValidateArgs),
}

#[derive(Args)]
struct SaturationValidateArgs {
    /// Benchmark JSON emitted by `smid bench --json-out`.
    #[arg(long)]
    report: PathBuf,
    /// Stacks that must contain saturation telemetry.
    #[arg(
        long = "require-stack",
        value_delimiter = ',',
        default_value = "smid,vllm"
    )]
    require_stacks: Vec<String>,
    /// Minimum valid samples for each required stack.
    #[arg(long, default_value_t = 10)]
    min_samples: usize,
    /// Minimum successful-query fraction for each required stack.
    #[arg(long, default_value_t = 0.9)]
    min_success_ratio: f64,
    /// Optional p50 GPU-busy gate expressed as a fraction in 0..=1.
    #[arg(long)]
    min_gpu_busy_p50: Option<f32>,
}

#[derive(Subcommand)]
enum CacheCommand {
    /// Show sizes for the managed cache roots.
    Status,
    /// Delete scratch and Rust incremental state; preserve HF and artifacts.
    Gc(CacheGcArgs),
}

#[derive(Args)]
struct CacheGcArgs {
    /// Without this flag, only print the deletion plan.
    #[arg(long)]
    confirm: bool,
}

#[derive(Serialize)]
struct DoctorReport {
    repository: String,
    tools: BTreeMap<String, String>,
    environment: BTreeMap<String, bool>,
    cache_root: String,
    online_checks: BTreeMap<String, bool>,
}

#[derive(Serialize, Deserialize)]
struct HfManifest {
    schema: String,
    repo: String,
    revision: String,
    hf_cli: String,
    files: BTreeMap<String, String>,
}

fn main() -> Result<()> {
    let root = repository_root()?;
    std::env::set_current_dir(&root).context("enter repository root")?;
    match Cli::parse().command {
        TopLevel::Doctor(args) => doctor(&root, args),
        TopLevel::Dev(args) => dev(args),
        TopLevel::Hf { command } => hf(&root, command),
        TopLevel::Storage { command } => storage(command),
        TopLevel::Vast { command } => vast(command),
        TopLevel::Launch(args) => launch(args),
        TopLevel::Saturation { command } => saturation(command),
        TopLevel::Cache { command } => cache(&root, command),
    }
}

fn repository_root() -> Result<PathBuf> {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(Path::to_path_buf)
        .context("xtask must live directly under the repository root")
}

fn doctor(root: &Path, args: DoctorArgs) -> Result<()> {
    let env = load_optional_env(args.env_file.as_deref())?;
    let mut tools = BTreeMap::new();
    for (name, invocation) in [
        ("cargo", vec!["cargo", "--version"]),
        ("rustc", vec!["rustc", "--version"]),
        ("hf", vec!["hf", "--version"]),
        ("docker", vec!["docker", "--version"]),
        ("nvidia-smi", vec!["nvidia-smi", "--version"]),
    ] {
        tools.insert(
            name.into(),
            command_version(&invocation).unwrap_or_else(|error| format!("missing: {error}")),
        );
    }
    let mut environment = BTreeMap::new();
    for name in STORAGE_ENV
        .into_iter()
        .chain(["VASTAI_API_KEY", "HF_TOKEN"])
    {
        environment.insert(
            name.into(),
            env_value(&env, name).is_some()
                || std::env::var(name).is_ok_and(|value| !value.is_empty()),
        );
    }
    let mut online_checks = BTreeMap::new();
    if args.online {
        require_env(&env, &STORAGE_ENV)?;
        require_env(&env, &["VASTAI_API_KEY"])?;
        online_checks.insert(
            "hetzner".into(),
            run_smid(&env, &["storage", "list", "--prefix", "_doctor/"]).is_ok(),
        );
        online_checks.insert(
            "vast".into(),
            run_smid(&env, &["storage", "vastai-orphans"]).is_ok(),
        );
    }
    let online_ok = online_checks.values().all(|ok| *ok);
    let report = DoctorReport {
        repository: root.display().to_string(),
        tools,
        environment,
        cache_root: root.join(".cache/smid").display().to_string(),
        online_checks,
    };
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("repository: {}", report.repository);
        for (name, value) in report.tools {
            println!("tool {name}: {value}");
        }
        for (name, present) in report.environment {
            println!("env {name}: {}", if present { "set" } else { "missing" });
        }
        for (name, ok) in report.online_checks {
            println!("online {name}: {}", if ok { "ok" } else { "failed" });
        }
        println!("cache: {}", report.cache_root);
    }
    if args.online && !online_ok {
        bail!("one or more read-only online checks failed");
    }
    Ok(())
}

fn dev(args: DevArgs) -> Result<()> {
    if matches!(args.action, DevAction::Portable) {
        if args.optimized || args.package.is_some() {
            bail!("portable builds do not accept --optimized or --package");
        }
        let mut command = Command::new("docker");
        command.args([
            "buildx",
            "build",
            "--platform",
            "linux/amd64",
            "--file",
            "Dockerfile.build",
            "--target",
            "export",
            "--output",
            "type=local,dest=./dist",
            ".",
        ]);
        run(&mut command, "portable Linux build")?;
        println!("portable binary: dist/smid");
        return Ok(());
    }
    let action = match args.action {
        DevAction::Check => "check",
        DevAction::Test => "test",
        DevAction::Build => "build",
        DevAction::Portable => unreachable!("handled above"),
    };
    let mut command = Command::new("cargo");
    command.arg(action).arg("--workspace");
    if args.optimized {
        command.args(["--profile", "release-dev"]);
    }
    if let Some(package) = args.package {
        command.args(["--package", &package]);
    }
    run(&mut command, "Rust development command")
}

fn hf(root: &Path, command: HfCommand) -> Result<()> {
    match command {
        HfCommand::Fetch(args) => {
            if matches!(args.revision.as_str(), "main" | "master" | "latest") {
                bail!(
                    "--revision must be immutable (commit SHA or fixed tag), not {}",
                    args.revision
                );
            }
            let env = load_optional_env(args.env_file.as_deref())?;
            let cache = root.join(".cache/smid/hf");
            fs::create_dir_all(&cache).context("create managed HF cache")?;
            let mut child = Command::new("hf");
            child
                .args([
                    "download",
                    &args.repo,
                    "--revision",
                    &args.revision,
                    "--cache-dir",
                ])
                .arg(&cache)
                .arg("--local-dir")
                .arg(&args.local_dir);
            for pattern in &args.include {
                child.args(["--include", pattern]);
            }
            apply_env(&mut child, &env);
            run(&mut child, "Hugging Face download")?;
            let manifest = HfManifest {
                schema: "smid.hf-input.v1".into(),
                repo: args.repo,
                revision: args.revision,
                hf_cli: command_version(&["hf", "--version"]).unwrap_or_else(|_| "unknown".into()),
                files: hash_tree(&args.local_dir)?,
            };
            fs::write(
                args.local_dir.join(".smid-hf-manifest.json"),
                serde_json::to_vec_pretty(&manifest)?,
            )?;
            println!(
                "verified input manifest: {}",
                args.local_dir.join(".smid-hf-manifest.json").display()
            );
            Ok(())
        }
        HfCommand::Verify(args) => {
            let path = args.local_dir.join(".smid-hf-manifest.json");
            let expected: HfManifest = serde_json::from_slice(
                &fs::read(&path).with_context(|| format!("read {}", path.display()))?,
            )?;
            let actual = hash_tree(&args.local_dir)?;
            if expected.files != actual {
                bail!(
                    "HF input verification failed for {}",
                    args.local_dir.display()
                );
            }
            println!(
                "ok repo={} revision={} files={}",
                expected.repo,
                expected.revision,
                actual.len()
            );
            Ok(())
        }
    }
}

fn storage(command: StorageCommand) -> Result<()> {
    match command {
        StorageCommand::Ping(args) => {
            let env = load_env_file(&args.env_file)?;
            require_env(&env, &STORAGE_ENV)?;
            run_smid(&env, &["storage", "ping"])
        }
        StorageCommand::Inventory(args) => {
            let env = load_env_file(&args.env_file)?;
            require_env(&env, &STORAGE_ENV)?;
            run_smid(&env, &["storage", "list", "--prefix", &args.prefix])
        }
        StorageCommand::Fetch(args) => {
            let env = load_env_file(&args.env_file)?;
            require_env(&env, &STORAGE_ENV)?;
            let output = args.output.to_string_lossy().into_owned();
            let mut cli = vec!["storage", "get", "--key", &args.key, "--output", &output];
            if args.overwrite {
                cli.push("--overwrite");
            }
            run_smid(&env, &cli)
        }
        StorageCommand::Publish(args) => {
            let env = load_env_file(&args.env_file)?;
            require_env(&env, &STORAGE_ENV)?;
            let file = args.file.to_string_lossy().into_owned();
            let mut cli = vec![
                "storage",
                "upload-binary",
                "--binary",
                &file,
                "--kind",
                &args.kind,
            ];
            if let Some(model_id) = args.model_id.as_deref() {
                cli.extend(["--model-id", model_id]);
            }
            run_smid(&env, &cli)
        }
    }
}

fn vast(command: VastCommand) -> Result<()> {
    match command {
        VastCommand::Status(args) => {
            let env = load_env_file(&args.env_file)?;
            require_env(&env, &["VASTAI_API_KEY"])?;
            run_smid(&env, &["storage", "vastai-orphans"])
        }
        VastCommand::Orphans(args) => {
            if args.destroy && !args.confirm_destroy {
                bail!("--destroy requires --confirm-destroy");
            }
            let env = load_env_file(&args.env_file)?;
            require_env(&env, &["VASTAI_API_KEY"])?;
            let cli = if args.destroy {
                vec![
                    "storage",
                    "vastai-orphans",
                    "--destroy",
                    "--confirm-destroy",
                ]
            } else {
                vec!["storage", "vastai-orphans"]
            };
            run_smid(&env, &cli)
        }
    }
}

fn launch(args: LaunchArgs) -> Result<()> {
    let env = load_optional_env(args.env_file.as_deref())?;
    if args.preflight || args.confirm_spend {
        require_env(&env, &STORAGE_ENV)?;
        require_env(&env, &["VASTAI_API_KEY"])?;
    }
    let mut cli = vec!["orchestrate", "--campaign", EXACT_L4_CAMPAIGN];
    if args.preflight {
        cli.push("--preflight");
    } else if args.confirm_spend {
        cli.push("--confirm-spend");
    } else {
        cli.push("--dry-run");
    }
    if let Some(binary_key) = args.binary_key.as_deref() {
        cli.extend(["--binary-key", binary_key]);
    }
    run_smid(&env, &cli)
}

fn saturation(command: SaturationCommand) -> Result<()> {
    match command {
        SaturationCommand::Validate(args) => validate_saturation(args),
    }
}

fn validate_saturation(args: SaturationValidateArgs) -> Result<()> {
    anyhow::ensure!(
        args.min_samples > 0,
        "--min-samples must be greater than zero"
    );
    anyhow::ensure!(
        args.min_success_ratio.is_finite() && (0.0..=1.0).contains(&args.min_success_ratio),
        "--min-success-ratio must be in 0..=1"
    );
    if let Some(minimum) = args.min_gpu_busy_p50 {
        anyhow::ensure!(
            minimum.is_finite() && (0.0..=1.0).contains(&minimum),
            "--min-gpu-busy-p50 must be in 0..=1"
        );
    }
    anyhow::ensure!(
        !args.require_stacks.is_empty(),
        "at least one --require-stack is required"
    );
    let bytes = fs::read(&args.report)
        .with_context(|| format!("read benchmark report {}", args.report.display()))?;
    let rows: Vec<smid_bench::Row> = serde_json::from_slice(&bytes)
        .with_context(|| format!("parse benchmark report {}", args.report.display()))?;
    let mut paired_gpu_uuid: Option<&str> = None;
    for required in &args.require_stacks {
        let matching = rows
            .iter()
            .filter(|row| row.stack == *required)
            .collect::<Vec<_>>();
        anyhow::ensure!(
            matching.len() == 1,
            "benchmark must contain exactly one {required:?} row, found {}",
            matching.len()
        );
        let saturation = matching[0]
            .saturation
            .as_ref()
            .with_context(|| format!("benchmark stack {required:?} has no saturation telemetry"))?;
        anyhow::ensure!(
            saturation.stack == *required,
            "row stack {required:?} contains telemetry for {:?}",
            saturation.stack
        );
        saturation.validate(args.min_samples, args.min_success_ratio)?;
        if let Some(expected_uuid) = paired_gpu_uuid {
            anyhow::ensure!(
                saturation.gpu_uuid == expected_uuid,
                "paired stacks changed GPU: expected {expected_uuid}, but {required} used {}",
                saturation.gpu_uuid
            );
        } else {
            paired_gpu_uuid = Some(&saturation.gpu_uuid);
        }
        if let Some(minimum) = args.min_gpu_busy_p50 {
            anyhow::ensure!(
                saturation.gpu_busy_p50 >= minimum,
                "{required} GPU-busy p50 {:.1}% is below required {:.1}%",
                saturation.gpu_busy_p50 * 100.0,
                minimum * 100.0
            );
        }
        let attempts = saturation.sample_count + saturation.failed_sample_count;
        println!(
            "{required}: samples={}/{} gpu_busy_p50/p99={:.1}%/{:.1}% memory_active_p50/p99={:.1}%/{:.1}% window_ms={:.1}",
            saturation.sample_count,
            attempts,
            saturation.gpu_busy_p50 * 100.0,
            saturation.gpu_busy_p99 * 100.0,
            saturation.memory_controller_active_p50 * 100.0,
            saturation.memory_controller_active_p99 * 100.0,
            saturation.measured_window_ms,
        );
    }
    println!(
        "validated measured-window saturation for {} stack(s)",
        args.require_stacks.len()
    );
    Ok(())
}

fn cache(root: &Path, command: CacheCommand) -> Result<()> {
    let cache_root = root.join(".cache/smid");
    match command {
        CacheCommand::Status => {
            for child in ["cargo", "hf", "scratch", "artifacts"] {
                let path = cache_root.join(child);
                println!("{child}: {} bytes ({})", tree_size(&path)?, path.display());
            }
            Ok(())
        }
        CacheCommand::Gc(args) => {
            let mut targets = vec![cache_root.join("scratch")];
            collect_named_dirs(
                &cache_root.join("cargo/target"),
                "incremental",
                &mut targets,
            )?;
            targets.sort();
            targets.dedup();
            let bytes = targets
                .iter()
                .map(|path| tree_size(path))
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .sum::<u64>();
            for target in &targets {
                println!("{}", target.display());
            }
            println!("reclaimable: {bytes} bytes");
            if !args.confirm {
                println!("dry-run: pass --confirm to delete only the paths above");
                return Ok(());
            }
            for target in targets {
                if target.exists() {
                    fs::remove_dir_all(&target)
                        .with_context(|| format!("remove {}", target.display()))?;
                }
            }
            println!("removed {bytes} bytes; HF inputs and artifacts were preserved");
            Ok(())
        }
    }
}

fn run_smid(env: &BTreeMap<String, String>, args: &[&str]) -> Result<()> {
    let mut command = Command::new("cargo");
    command
        .args(["run", "--quiet", "-p", "smid-cli", "--"])
        .args(args);
    apply_env(&mut command, env);
    run(&mut command, "smid operator command")
}

fn run(command: &mut Command, label: &str) -> Result<()> {
    let status = command.status().with_context(|| format!("start {label}"))?;
    ensure_success(status, label)
}

fn ensure_success(status: ExitStatus, label: &str) -> Result<()> {
    if status.success() {
        Ok(())
    } else {
        bail!("{label} failed with {status}")
    }
}

fn command_version(argv: &[&str]) -> Result<String> {
    let output = Command::new(argv[0]).args(&argv[1..]).output()?;
    if !output.status.success() {
        bail!("{} exited {}", argv[0], output.status);
    }
    let text = if output.stdout.is_empty() {
        &output.stderr
    } else {
        &output.stdout
    };
    Ok(String::from_utf8_lossy(text).trim().to_owned())
}

fn load_optional_env(path: Option<&Path>) -> Result<BTreeMap<String, String>> {
    path.map(load_env_file)
        .transpose()
        .map(Option::unwrap_or_default)
}

fn load_env_file(path: &Path) -> Result<BTreeMap<String, String>> {
    let body =
        fs::read_to_string(path).with_context(|| format!("read env file {}", path.display()))?;
    let mut values = BTreeMap::new();
    for (index, raw) in body.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = line.strip_prefix("export ").unwrap_or(line);
        let (name, value) = line
            .split_once('=')
            .with_context(|| format!("{}:{}: expected NAME=VALUE", path.display(), index + 1))?;
        let name = name.trim();
        if name.is_empty()
            || !name
                .chars()
                .all(|character| character == '_' || character.is_ascii_alphanumeric())
        {
            bail!("{}:{}: invalid variable name", path.display(), index + 1);
        }
        let value = value
            .trim()
            .trim_matches(|character| character == '\'' || character == '"')
            .to_owned();
        values.insert(name.to_owned(), value);
    }
    Ok(values)
}

fn env_value<'a>(env: &'a BTreeMap<String, String>, name: &str) -> Option<&'a str> {
    env.get(name)
        .map(String::as_str)
        .filter(|value| !value.is_empty())
}

fn require_env(env: &BTreeMap<String, String>, names: &[&str]) -> Result<()> {
    let missing = names
        .iter()
        .filter(|name| {
            env_value(env, name).is_none()
                && std::env::var(name).map_or(true, |value| value.is_empty())
        })
        .copied()
        .collect::<Vec<_>>();
    if missing.is_empty() {
        Ok(())
    } else {
        bail!("missing required environment: {}", missing.join(", "))
    }
}

fn apply_env(command: &mut Command, env: &BTreeMap<String, String>) {
    command.envs(env);
    command.env("HF_HOME", ".cache/smid/hf");
    command.env("HF_HUB_CACHE", ".cache/smid/hf/hub");
}

fn hash_tree(root: &Path) -> Result<BTreeMap<String, String>> {
    let mut files = BTreeMap::new();
    hash_tree_inner(root, root, &mut files)?;
    Ok(files)
}

fn hash_tree_inner(
    root: &Path,
    current: &Path,
    files: &mut BTreeMap<String, String>,
) -> Result<()> {
    for entry in fs::read_dir(current).with_context(|| format!("read {}", current.display()))? {
        let entry = entry?;
        let path = entry.path();
        if path.file_name().and_then(|value| value.to_str()) == Some(".smid-hf-manifest.json") {
            continue;
        }
        if entry.file_type()?.is_dir() {
            hash_tree_inner(root, &path, files)?;
        } else if entry.file_type()?.is_file() {
            let relative = path
                .strip_prefix(root)?
                .to_string_lossy()
                .replace('\\', "/");
            files.insert(
                relative,
                blake3::hash(&fs::read(&path)?).to_hex().to_string(),
            );
        }
    }
    Ok(())
}

fn tree_size(path: &Path) -> Result<u64> {
    if !path.exists() {
        return Ok(0);
    }
    if path.is_file() {
        return Ok(path.metadata()?.len());
    }
    let mut total = 0;
    for entry in fs::read_dir(path)? {
        total += tree_size(&entry?.path())?;
    }
    Ok(total)
}

fn collect_named_dirs(root: &Path, name: &str, output: &mut Vec<PathBuf>) -> Result<()> {
    if !root.exists() {
        return Ok(());
    }
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        if !entry.file_type()?.is_dir() {
            continue;
        }
        let path = entry.path();
        if path.file_name().and_then(|value| value.to_str()) == Some(name) {
            output.push(path);
        } else {
            collect_named_dirs(&path, name, output)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn summary(stack: &str) -> smid_bench::GpuSaturation {
        smid_bench::GpuSaturation {
            schema: "smid.gpu-saturation.v1".into(),
            source: "nvidia-smi".into(),
            stack: stack.into(),
            gpu_uuid: "GPU-test".into(),
            measured_window_ms: 2_000.0,
            sample_interval_ms: 100,
            sample_count: 20,
            failed_sample_count: 0,
            gpu_busy_p50: 0.91,
            gpu_busy_p99: 1.0,
            memory_controller_active_p50: 0.55,
            memory_controller_active_p99: 0.8,
            memory_used_mib_p50: Some(20_000.0),
            memory_used_mib_p99: Some(20_000.0),
            power_draw_w_p50: Some(65.0),
            power_draw_w_p99: Some(72.0),
        }
    }

    fn row(stack: &str, saturation: Option<smid_bench::GpuSaturation>) -> smid_bench::Row {
        smid_bench::Row {
            stack: stack.into(),
            ttft_p50_ms: 10.0,
            throughput_tok_s: 100.0,
            mmlu_score: 100.0,
            error_budget: 0.0,
            speedup_vs_baseline: 1.0,
            saturation,
        }
    }

    fn report_path(label: &str) -> PathBuf {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("smid-{label}-{}-{nonce}.json", std::process::id()))
    }

    fn args(report: PathBuf) -> SaturationValidateArgs {
        SaturationValidateArgs {
            report,
            require_stacks: vec!["smid".into(), "vllm".into()],
            min_samples: 10,
            min_success_ratio: 0.9,
            min_gpu_busy_p50: Some(0.9),
        }
    }

    #[test]
    fn saturation_validator_accepts_complete_paired_report() {
        let path = report_path("valid-saturation");
        let rows = vec![
            row("vllm", Some(summary("vllm"))),
            row("smid", Some(summary("smid"))),
        ];
        fs::write(&path, serde_json::to_vec(&rows).unwrap()).unwrap();
        validate_saturation(args(path.clone())).unwrap();
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn saturation_validator_rejects_legacy_zero_placeholder_report() {
        let path = report_path("missing-saturation");
        let rows = vec![row("vllm", None), row("smid", None)];
        fs::write(&path, serde_json::to_vec(&rows).unwrap()).unwrap();
        let error = validate_saturation(args(path.clone()))
            .unwrap_err()
            .to_string();
        fs::remove_file(path).unwrap();
        assert!(error.contains("has no saturation telemetry"), "{error}");
    }

    #[test]
    fn saturation_validator_rejects_cross_gpu_pair() {
        let path = report_path("cross-gpu-saturation");
        let mut smid = summary("smid");
        smid.gpu_uuid = "GPU-other".into();
        let rows = vec![row("vllm", Some(summary("vllm"))), row("smid", Some(smid))];
        fs::write(&path, serde_json::to_vec(&rows).unwrap()).unwrap();
        let error = validate_saturation(args(path.clone()))
            .unwrap_err()
            .to_string();
        fs::remove_file(path).unwrap();
        assert!(error.contains("paired stacks changed GPU"), "{error}");
    }
}
