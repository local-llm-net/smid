//! Smid command-line interface.
//!
//! ```bash
//! $ smid ingest --checkpoint ./model --out ./cache
//! $ smid analyze --ir ./cache/module.smid-ir --target h100-sxm-80gb
//! $ smid select --bundle ./analysis.bundle --target h100-sxm-80gb
//! $ smid compile --selection ./selection --target h100-sxm-80gb --out ./build
//! $ smid serve --binary ./build/model.smid
//! $ smid bench --binary ./build/model.smid --baselines vllm,sglang
//! ```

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
    Ingest,
    /// Run offline analysis (weight-structure + sensitivity)
    Analyze,
    /// Run algorithm selection
    Select,
    /// Compile the annotated graph to a target-specific binary
    Compile,
    /// Serve a compiled .smid binary
    Serve,
    /// Run benchmarks against pinned baselines
    Bench,
    /// Run quality evaluation suites
    Eval,
    /// Manage calibration sets
    Calibration,
    /// Apply or compile LoRA adapters
    Lora,
}

#[tokio::main]
async fn main() -> Result<()> {
    let _cli = Cli::parse();

    match _cli.command {
        Commands::Ingest => todo!("ingest"),
        Commands::Analyze => todo!("analyze"),
        Commands::Select => todo!("select"),
        Commands::Compile => todo!("compile"),
        Commands::Serve => todo!("serve"),
        Commands::Bench => todo!("bench"),
        Commands::Eval => todo!("eval"),
        Commands::Calibration => todo!("calibration"),
        Commands::Lora => todo!("lora"),
    }
}
