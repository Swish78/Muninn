use std::fs::File;
use std::io::{BufWriter, stdout};

use anyhow::{Context, Result, bail};
use clap::Parser;
use muninn_core::fingerprint::fingerprint;
use muninn_core::policy::{Policy, PolicyKind, PolicyParams, PrefixAware};
use muninn_core::scoring::ScoringConfig;
use muninn_core::sketch::HyperLogLog;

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

fn build_policy(kind: PolicyKind, params: &PolicyParams, args: &RunArgs) -> Box<dyn Policy + Send> {
    if kind == PolicyKind::PrefixAware {
        let mut p = PrefixAware::with_seed(
            params.scoring,
            params.chunk_bytes,
            params.index_capacity,
            args.rng_seed,
        )
        .with_eviction(args.eviction)
        .with_tie_break(args.tie_break)
        .with_admission_min_count(args.admission_min_count);
        if args.bloom_bits > 0 {
            p = p.with_bloom_filter(args.bloom_bits, 4);
        }
        Box::new(p)
    } else {
        kind.build(params)
    }
}

fn run_replay(args: RunArgs) -> Result<()> {
    let records = load(&args.trace, args.format, args.chunk_bytes)?;
    let policies = if args.policies.is_empty() {
        PolicyKind::ALL.to_vec()
    } else {
        args.policies.clone()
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

    let mut hll = HyperLogLog::new(10);
    for rec in &records {
        let fp = fingerprint(&rec.request(), args.chunk_bytes);
        if let Some(&first) = fp.first() {
            hll.insert(first);
        }
    }
    let unique_prefixes = hll.estimate().round() as u64;

    let summaries: Vec<Summary> = policies
        .into_iter()
        .map(|kind| {
            let mut policy = build_policy(kind, &params, &args);
            let result = simulate(policy.as_mut(), &records, &sim_cfg);
            Summary::from_result(policy.name(), &result, sim_cfg.num_workers)
        })
        .collect();

    if args.json {
        println!("{}", serde_json::to_string_pretty(&summaries)?);
    } else {
        println!(
            "Trace: {} ({} requests, ~{} unique prefixes, {} workers, slots={}, chunk={}B, eviction={}, tie_break={})\n",
            args.trace.display(),
            records.len(),
            unique_prefixes,
            sim_cfg.num_workers,
            sim_cfg.slots,
            sim_cfg.chunk_bytes,
            args.eviction,
            args.tie_break
        );
        print!("{}", format_table(&summaries));
    }

    Ok(())
}
