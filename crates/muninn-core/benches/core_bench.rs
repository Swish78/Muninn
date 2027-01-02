use criterion::{Criterion, black_box, criterion_group, criterion_main};
use muninn_core::fingerprint::{DEFAULT_CHUNK_BYTES, fingerprint};
use muninn_core::index::{CompressedPrefixIndex, EvictionPolicy, PrefixIndex};
use muninn_core::policy::{Policy, PrefixAware};
use muninn_core::request::{Message, Request};
use muninn_core::scoring::ScoringConfig;
use muninn_core::worker::{WorkerId, WorkerState};

fn sample_request(sys: &str, user: &str) -> Request {
    Request::new(
        "bench",
        vec![
            Message {
                role: "system".into(),
                content: sys.into(),
            },
            Message {
                role: "user".into(),
                content: user.into(),
            },
        ],
    )
}

fn bench_fingerprint(c: &mut Criterion) {
    let sys = "You are a helpful assistant. ".repeat(64);
    let req = sample_request(&sys, "Summarize this document.");
    c.bench_function("fingerprint_128b", |b| {
        b.iter(|| fingerprint(black_box(&req), DEFAULT_CHUNK_BYTES))
    });
}

fn bench_index_eviction(c: &mut Criterion) {
    let mut group = c.benchmark_group("prefix_index_churn");
    for policy in [EvictionPolicy::Lru, EvictionPolicy::Sieve] {
        group.bench_function(policy.as_str(), |b| {
            b.iter(|| {
                let mut idx = PrefixIndex::with_eviction(256, policy);
                for tick in 0..1000u64 {
                    let seq = [tick % 8, (tick % 8) + 100, tick + 10_000];
                    idx.insert(&seq, tick);
                    black_box(idx.longest_match(&seq));
                }
            })
        });
    }
    group.finish();
}

fn bench_compressed_index(c: &mut Criterion) {
    let prefix: Vec<u64> = (0..32).collect();
    c.bench_function("compressed_prefix_lookup", |b| {
        let mut idx = CompressedPrefixIndex::new(1024);
        idx.insert(&prefix, 1);
        b.iter(|| black_box(idx.longest_match(black_box(&prefix))))
    });
}

fn bench_policy_decide(c: &mut Criterion) {
    let sys = "Shared system prompt instructions. ".repeat(32);
    let req = sample_request(&sys, "Explain radix trees.");
    let workers: Vec<WorkerState> = (0..4).map(|i| WorkerState::new(WorkerId(i), 8)).collect();
    let mut policy = PrefixAware::new(ScoringConfig::default(), DEFAULT_CHUNK_BYTES, 4096);
    let mut tick = 0u64;
    c.bench_function("prefix_aware_decide_4w", |b| {
        b.iter(|| {
            tick += 1;
            black_box(policy.decide(black_box(&req), black_box(&workers), tick))
        })
    });
}

criterion_group!(
    benches,
    bench_fingerprint,
    bench_index_eviction,
    bench_compressed_index,
    bench_policy_decide
);
criterion_main!(benches);
