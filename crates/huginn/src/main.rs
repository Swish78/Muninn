mod report;
mod sim;
mod trace;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, ValueEnum};
use muninn_core::fingerprint::DEFAULT_CHUNK_BYTES;
use muninn_core::policy::{LeastLoaded, Policy, PrefixAware, RoundRobin};
use muninn_core::scoring::ScoringConfig;
use tabled::Table;

use crate::report::SummaryRow;
use crate::sim::{simulate, SimConfig};
use crate::trace::{load_trace, TraceFormat};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum PolicyKind {
    RoundRobin,
    LeastLoaded,
    PrefixAware,
}

#[derive(Debug, Parser)]
#[command(
    name = "huginn",
    about = "Offline trace replay and policy comparison tool for Muninn"
)]
struct Cli {
    /// Path to the trace file.
    #[arg(long)]
    trace: PathBuf,

    /// Input trace format.
    #[arg(long, value_enum, default_value_t = TraceFormat::Jsonl)]
    format: TraceFormat,

    /// Number of simulated workers.
    #[arg(long, default_value_t = 4)]
    workers: u32,

    /// Concurrent request capacity per worker used for load normalization.
    #[arg(long, default_value_t = 8)]
    capacity: u32,

    /// Policies to evaluate (repeat flag to compare multiple; defaults to all three).
    #[arg(long = "policy", value_enum)]
    policies: Vec<PolicyKind>,

    /// Chunk size in bytes for prompt fingerprinting.
    #[arg(long, default_value_t = DEFAULT_CHUNK_BYTES)]
    chunk_bytes: usize,

    /// Maximum number of chunk nodes stored per worker's prefix index.
    #[arg(long, default_value_t = 4096)]
    index_capacity: usize,

    /// Weight applied to cached prefix fraction in prefix-aware scoring.
    #[arg(long, default_value_t = 1.0)]
    overlap_weight: f64,

    /// Weight applied to normalized worker load in prefix-aware scoring.
    #[arg(long, default_value_t = 0.5)]
    load_weight: f64,

    /// Fraction of requests [0.0, 1.0] deliberately steered to a colder worker to seed its cache.
    #[arg(long, default_value_t = 0.0)]
    seed_fraction: f64,

    /// Deterministic RNG seed used for prefix-aware cache seeding.
    #[arg(long, default_value_t = 0)]
    rng_seed: u64,

    /// Fallback request duration (ms) when a trace entry omits one.
    #[arg(long, default_value_t = 100)]
    default_duration_ms: u64,

    /// Print full reports as JSON instead of a terminal table.
    #[arg(long)]
    json: bool,
}

fn build_policy(
    kind: PolicyKind,
    scoring: ScoringConfig,
    cfg: &SimConfig,
    rng_seed: u64,
) -> Box<dyn Policy> {
    match kind {
        PolicyKind::RoundRobin => Box::new(RoundRobin::default()),
        PolicyKind::LeastLoaded => Box::new(LeastLoaded),
        PolicyKind::PrefixAware => Box::new(PrefixAware::with_seed(
            scoring,
            cfg.chunk_bytes,
            cfg.index_capacity,
            rng_seed,
        )),
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let entries = load_trace(
        &cli.trace,
        cli.format,
        cli.chunk_bytes,
        cli.default_duration_ms,
    )?;

    let policies = if cli.policies.is_empty() {
        vec![
            PolicyKind::RoundRobin,
            PolicyKind::LeastLoaded,
            PolicyKind::PrefixAware,
        ]
    } else {
        cli.policies
    };

    let sim_cfg = SimConfig {
        num_workers: cli.workers,
        worker_capacity: cli.capacity,
        chunk_bytes: cli.chunk_bytes,
        index_capacity: cli.index_capacity,
    };
    let scoring = ScoringConfig {
        overlap_weight: cli.overlap_weight,
        load_weight: cli.load_weight,
        seed_fraction: cli.seed_fraction,
    };

    let reports: Vec<_> = policies
        .into_iter()
        .map(|kind| {
            let mut policy = build_policy(kind, scoring, &sim_cfg, cli.rng_seed);
            simulate(policy.as_mut(), &entries, &sim_cfg)
        })
        .collect();

    if cli.json {
        println!("{}", serde_json::to_string_pretty(&reports)?);
    } else {
        let rows: Vec<SummaryRow> = reports.iter().map(SummaryRow::from).collect();
        println!(
            "Trace: {} ({} requests, {} workers, chunk={}B, cache={} nodes/worker)\n",
            cli.trace.display(),
            entries.len(),
            cli.workers,
            cli.chunk_bytes,
            cli.index_capacity
        );
        println!("{}", Table::new(rows));
    }

    Ok(())
}
