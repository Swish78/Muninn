//! Command-line interface for `huginn`.

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};
use muninn_core::fingerprint::DEFAULT_CHUNK_BYTES;
use muninn_core::index::EvictionPolicy;
use muninn_core::policy::{DEFAULT_INDEX_CAPACITY, PolicyKind, TieBreak};

use crate::trace::TraceFormat;
use crate::workload::WorkloadKind;

/// Offline trace generator, replay simulator, and policy comparison tool for Muninn.
#[derive(Debug, Parser)]
#[command(
    name = "huginn",
    about = "Offline trace generator and policy replay tool for Muninn"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Generate a synthetic JSONL trace with known prefix-sharing structure.
    Gen(GenArgs),
    /// Replay a trace through one or more routing policies and print a comparison.
    Run(RunArgs),
}

#[derive(Debug, Args)]
pub struct GenArgs {
    /// Workload sharing structure to generate.
    #[arg(long, value_enum)]
    pub kind: WorkloadKind,

    /// Number of requests to emit.
    #[arg(long, default_value_t = 200)]
    pub requests: usize,

    /// Mean arrival rate in requests per second (Poisson arrivals).
    #[arg(long, default_value_t = 10.0)]
    pub rate: f64,

    /// Deterministic RNG seed.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,

    /// Output file path (writes to stdout when omitted).
    #[arg(long)]
    pub out: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub struct RunArgs {
    /// Path to the trace file.
    #[arg(long)]
    pub trace: PathBuf,

    /// Input trace format.
    #[arg(long, value_enum, default_value_t = TraceFormat::Jsonl)]
    pub format: TraceFormat,

    /// Number of simulated workers.
    #[arg(long, default_value_t = 4)]
    pub workers: u32,

    /// Concurrent request slots per worker.
    #[arg(long, default_value_t = 8)]
    pub slots: u32,

    /// Ground-truth prefix cache capacity per worker (in chunks).
    #[arg(long, default_value_t = 4096)]
    pub cache_chunks: usize,

    /// Policies to evaluate (repeat flag to compare; defaults to all three).
    #[arg(long = "policy")]
    pub policies: Vec<PolicyKind>,

    /// Chunk size in bytes for prompt fingerprinting.
    #[arg(long, default_value_t = DEFAULT_CHUNK_BYTES)]
    pub chunk_bytes: usize,

    /// Policy belief index capacity per worker (in chunk nodes).
    #[arg(long, default_value_t = DEFAULT_INDEX_CAPACITY)]
    pub index_capacity: usize,

    /// Weight applied to cached prefix fraction in prefix-aware scoring.
    #[arg(long, default_value_t = 1.0)]
    pub overlap_weight: f64,

    /// Weight applied to normalized worker load in prefix-aware scoring.
    #[arg(long, default_value_t = 0.5)]
    pub load_weight: f64,

    /// Fraction of requests [0.0, 1.0] steered to a colder worker to seed its cache.
    #[arg(long, default_value_t = 0.0)]
    pub seed_fraction: f64,

    /// Deterministic RNG seed for prefix-aware cache seeding.
    #[arg(long, default_value_t = 0)]
    pub rng_seed: u64,

    /// Leaf eviction policy for prefix-aware belief indices (`lru` or `sieve`).
    #[arg(long, default_value_t = EvictionPolicy::Lru)]
    pub eviction: EvictionPolicy,

    /// Tie-breaking strategy for equal-score workers (`first` or `rendezvous`).
    #[arg(long, default_value_t = TieBreak::First)]
    pub tie_break: TieBreak,

    /// TinyLFU admission threshold (`1` disables filtering; `2` filters one-hit wonders).
    #[arg(long, default_value_t = 1)]
    pub admission_min_count: u8,

    /// Per-worker Bloom pre-filter size in bits (`0` disables Bloom pre-filtering).
    #[arg(long, default_value_t = 0)]
    pub bloom_bits: usize,

    /// Simulated prefill cost per uncached chunk (relative model microseconds).
    #[arg(long, default_value_t = 5_000)]
    pub prefill_us_per_chunk: u64,

    /// Simulated decode cost per output token (relative model microseconds).
    #[arg(long, default_value_t = 1_000)]
    pub decode_us_per_token: u64,

    /// Emit full summaries as JSON instead of an aligned table.
    #[arg(long)]
    pub json: bool,
}
