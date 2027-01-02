use std::fs::File;
use std::io::{BufWriter, stdout};

use anyhow::{Context, Result, bail};
use clap::Parser;
use muninn_core::policy::{Policy, PolicyKind, PolicyParams, PrefixAware};
use muninn_core::scoring::ScoringConfig;

use huginn::cli::{Cli, Command, GenArgs, RunArgs};
use huginn::sim::{SimConfig, simulate};
use huginn::summary::{Summary, format_table};
use huginn::trace::{load, write};
use huginn::workload::generate;

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Gen(args) => run_gen(args),
        Command::Run(args) => run_replay(args),
    }
}

fn run_gen(args: GenArgs) -> Result<()> {
    if args.rate <= 0.0 {
        bail!("--rate must be positive");
    }
    let records = generate(args.kind, args.requests, args.rate, args.seed);
    match args.out {
        Some(path) => {
            let file = File::create(&path)
                .with_context(|| format!("failed to create output file {}", path.display()))?;
            write(&records, BufWriter::new(file))?;
        }
        None => {
            write(&records, BufWriter::new(stdout().lock()))?;
        }
    }
    Ok(())
}

fn build_policy(kind: PolicyKind, params: &PolicyParams, rng_seed: u64) -> Box<dyn Policy + Send> {
    if kind == PolicyKind::PrefixAware && rng_seed != 0 {
        Box::new(PrefixAware::with_seed(
            params.scoring,
            params.chunk_bytes,
            params.index_capacity,
            rng_seed,
        ))
    } else {
        kind.build(params)
    }
}

fn run_replay(args: RunArgs) -> Result<()> {
    let records = load(&args.trace, args.format, args.chunk_bytes)?;
    let policies = if args.policies.is_empty() {
        PolicyKind::ALL.to_vec()
    } else {
        args.policies
    };

    let sim_cfg = SimConfig {
        num_workers: args.workers,
        slots: args.slots,
        cache_chunks: args.cache_chunks,
        chunk_bytes: args.chunk_bytes,
        prefill_us_per_chunk: args.prefill_us_per_chunk,
        decode_us_per_token: args.decode_us_per_token,
    };
    let params = PolicyParams {
        scoring: ScoringConfig {
            overlap_weight: args.overlap_weight,
            load_weight: args.load_weight,
            seed_fraction: args.seed_fraction,
        },
        chunk_bytes: args.chunk_bytes,
        index_capacity: args.index_capacity,
    };

    let summaries: Vec<Summary> = policies
        .into_iter()
        .map(|kind| {
            let mut policy = build_policy(kind, &params, args.rng_seed);
            let result = simulate(policy.as_mut(), &records, &sim_cfg);
            Summary::from_result(policy.name(), &result, sim_cfg.num_workers)
        })
        .collect();

    if args.json {
        println!("{}", serde_json::to_string_pretty(&summaries)?);
    } else {
        println!(
            "Trace: {} ({} requests, {} workers, slots={}, chunk={}B, true_cache={} chunks, belief_cache={} nodes)\n",
            args.trace.display(),
            records.len(),
            sim_cfg.num_workers,
            sim_cfg.slots,
            sim_cfg.chunk_bytes,
            sim_cfg.cache_chunks,
            params.index_capacity
        );
        print!("{}", format_table(&summaries));
    }

    Ok(())
}
