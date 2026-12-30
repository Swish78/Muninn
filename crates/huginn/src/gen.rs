//! Synthetic workload generators with known prefix-sharing structure.

use clap::ValueEnum;
use muninn_core::request::Message;

use crate::rng::Rng;
use crate::trace::TraceRecord;

const WORDS: &[&str] = &[
    "alpha", "beacon", "cache", "delta", "epoch", "frame", "graph", "hash", "index", "joint",
    "kernel", "layer", "model", "node", "offset", "prefix", "query", "radix", "shard", "token",
    "union", "vector", "worker", "yield", "zone", "atlas", "bridge", "chunk", "drift", "edge",
    "filter", "guard", "header", "input", "jitter", "key", "lease", "merge", "nonce", "order",
];

/// Workload shape produced by [`generate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum WorkloadKind {
    /// K fixed long system prompts (~1,500 bytes each) plus short random user prompts.
    SharedSystem,
    /// C conversations advancing one turn at a time with full growing history.
    MultiTurn,
    /// One shared tools block + system prompt followed by growing tool-call history.
    Agent,
    /// Fully random prompts with no sharing (control workload).
    Unique,
}

fn random_text(rng: &mut Rng, min_bytes: usize) -> String {
    let mut out = String::with_capacity(min_bytes + 16);
    while out.len() < min_bytes {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(WORDS[rng.below(WORDS.len())]);
    }
    out
}

fn msg(role: &str, content: String) -> Message {
    Message {
        role: role.into(),
        content,
    }
}

/// Generate `requests` synthetic trace records with Poisson arrivals at `rate_per_s`.
pub fn generate(
    kind: WorkloadKind,
    requests: usize,
    rate_per_s: f64,
    seed: u64,
) -> Vec<TraceRecord> {
    assert!(rate_per_s > 0.0, "rate_per_s must be positive");
    let mut rng = Rng::new(seed);
    let mut t_s = 0.0f64;
    let mut records = Vec::with_capacity(requests);

    match kind {
        WorkloadKind::SharedSystem => {
            let num_systems = 4;
            let systems: Vec<String> = (0..num_systems)
                .map(|_| random_text(&mut rng, 1500))
                .collect();
            for _ in 0..requests {
                let sys = systems[rng.below(systems.len())].clone();
                let user = random_text(&mut rng, 80);
                let out_tokens = 32 + rng.below(97) as u32;
                records.push(TraceRecord {
                    t_ms: (t_s * 1000.0) as u64,
                    model: "sim".into(),
                    messages: vec![msg("system", sys), msg("user", user)],
                    output_tokens: out_tokens,
                });
                t_s += rng.exp(rate_per_s);
            }
        }
        WorkloadKind::MultiTurn => {
            let num_convs = 8;
            let mut convs: Vec<Vec<Message>> = (0..num_convs)
                .map(|_| vec![msg("system", random_text(&mut rng, 800))])
                .collect();
            for _ in 0..requests {
                let c = rng.below(convs.len());
                let role = if convs[c].len() % 2 == 1 {
                    "user"
                } else {
                    "assistant"
                };
                convs[c].push(msg(role, random_text(&mut rng, 160)));
                let out_tokens = 32 + rng.below(97) as u32;
                records.push(TraceRecord {
                    t_ms: (t_s * 1000.0) as u64,
                    model: "sim".into(),
                    messages: convs[c].clone(),
                    output_tokens: out_tokens,
                });
                t_s += rng.exp(rate_per_s);
            }
        }
        WorkloadKind::Agent => {
            let shared_system = random_text(&mut rng, 900);
            let shared_tools = random_text(&mut rng, 1200);
            let num_loops = 6;
            let mut loops: Vec<Vec<Message>> = (0..num_loops)
                .map(|_| {
                    vec![
                        msg("system", shared_system.clone()),
                        msg("tools", shared_tools.clone()),
                    ]
                })
                .collect();
            for _ in 0..requests {
                let l = rng.below(loops.len());
                let step = loops[l].len();
                let role = match step % 3 {
                    2 => "user",
                    0 => "assistant",
                    _ => "tool",
                };
                loops[l].push(msg(role, random_text(&mut rng, 180)));
                let out_tokens = 24 + rng.below(73) as u32;
                records.push(TraceRecord {
                    t_ms: (t_s * 1000.0) as u64,
                    model: "sim".into(),
                    messages: loops[l].clone(),
                    output_tokens: out_tokens,
                });
                t_s += rng.exp(rate_per_s);
            }
        }
        WorkloadKind::Unique => {
            for _ in 0..requests {
                let out_tokens = 32 + rng.below(97) as u32;
                records.push(TraceRecord {
                    t_ms: (t_s * 1000.0) as u64,
                    model: "sim".into(),
                    messages: vec![msg("user", random_text(&mut rng, 600))],
                    output_tokens: out_tokens,
                });
                t_s += rng.exp(rate_per_s);
            }
        }
    }

    records
}

#[cfg(test)]
mod tests {
    use super::*;
    use muninn_core::fingerprint::{DEFAULT_CHUNK_BYTES, fingerprint};

    #[test]
    fn deterministic_for_same_seed_and_differs_across_seeds() {
        let a = generate(WorkloadKind::SharedSystem, 20, 10.0, 42);
        let b = generate(WorkloadKind::SharedSystem, 20, 10.0, 42);
        let c = generate(WorkloadKind::SharedSystem, 20, 10.0, 99);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(a.len(), 20);
        for pair in a.windows(2) {
            assert!(pair[0].t_ms <= pair[1].t_ms);
        }
    }

    #[test]
    fn shared_system_shares_prefix_only_when_system_matches() {
        let recs = generate(WorkloadKind::SharedSystem, 40, 10.0, 7);
        let sys0 = &recs[0].messages[0].content;
        let f0 = fingerprint(&recs[0].request(), DEFAULT_CHUNK_BYTES);
        let sys_chunks = sys0.len() / DEFAULT_CHUNK_BYTES;
        assert!(sys_chunks >= 10);

        let mut saw_same = false;
        let mut saw_diff = false;
        for r in &recs[1..] {
            let fi = fingerprint(&r.request(), DEFAULT_CHUNK_BYTES);
            if r.messages[0].content == *sys0 {
                assert_eq!(&f0[..sys_chunks], &fi[..sys_chunks]);
                saw_same = true;
            } else {
                assert_ne!(f0[0], fi[0]);
                saw_diff = true;
            }
        }
        assert!(saw_same && saw_diff);
    }

    #[test]
    fn multi_turn_appends_to_fingerprint_prefix() {
        let recs = generate(WorkloadKind::MultiTurn, 40, 10.0, 11);
        for i in 0..recs.len() {
            for j in (i + 1)..recs.len() {
                if recs[j].messages.starts_with(&recs[i].messages) {
                    let fi = fingerprint(&recs[i].request(), DEFAULT_CHUNK_BYTES);
                    let fj = fingerprint(&recs[j].request(), DEFAULT_CHUNK_BYTES);
                    assert_eq!(fi.as_slice(), &fj[..fi.len()]);
                }
            }
        }
    }

    #[test]
    fn unique_prompts_have_distinct_leading_chunks() {
        let recs = generate(WorkloadKind::Unique, 20, 10.0, 5);
        for i in 0..recs.len() {
            let fi = fingerprint(&recs[i].request(), DEFAULT_CHUNK_BYTES);
            for r in &recs[(i + 1)..] {
                let fj = fingerprint(&r.request(), DEFAULT_CHUNK_BYTES);
                assert_ne!(fi[0], fj[0]);
            }
        }
    }
}
