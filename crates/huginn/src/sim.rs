use std::cmp::Reverse;
use std::collections::BinaryHeap;

use muninn_core::fingerprint::fingerprint;
use muninn_core::index::PrefixIndex;
use muninn_core::policy::Policy;
use muninn_core::worker::{WorkerId, WorkerState};

use crate::report::{SimReport, WorkerStats};
use crate::trace::TraceEntry;

#[derive(Debug, Clone, Copy)]
pub struct SimConfig {
    pub num_workers: u32,
    pub worker_capacity: u32,
    pub chunk_bytes: usize,
    pub index_capacity: usize,
}

/// Replay `entries` through `policy`, tracking ground-truth prefix caches and in-flight load.
pub fn simulate(policy: &mut dyn Policy, entries: &[TraceEntry], cfg: &SimConfig) -> SimReport {
    let mut workers: Vec<WorkerState> = (0..cfg.num_workers)
        .map(|i| WorkerState::new(WorkerId(i), cfg.worker_capacity))
        .collect();
    let mut caches: Vec<PrefixIndex> = (0..cfg.num_workers)
        .map(|_| PrefixIndex::new(cfg.index_capacity))
        .collect();
    let mut stats: Vec<WorkerStats> = (0..cfg.num_workers).map(WorkerStats::new).collect();

    // Min-heap of (finish_ms, worker_idx).
    let mut in_flight: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();

    let mut total_requests: u64 = 0;
    let mut fingerprinted_requests: u64 = 0;
    let mut hit_requests: u64 = 0;
    let mut total_chunks: u64 = 0;
    let mut hit_chunks: u64 = 0;
    let mut spilled_requests: u64 = 0;
    let mut seeded_requests: u64 = 0;

    for (idx, entry) in entries.iter().enumerate() {
        let now_ms = entry.timestamp_ms;
        let tick = (idx as u64) + 1;

        // Release any requests that have completed by `now_ms`.
        while let Some(&Reverse((finish_ms, w_idx))) = in_flight.peek() {
            if finish_ms <= now_ms {
                in_flight.pop();
                workers[w_idx].in_flight = workers[w_idx].in_flight.saturating_sub(1);
            } else {
                break;
            }
        }

        let Some(decision) = policy.decide(&entry.request, &workers, tick) else {
            continue;
        };
        let w_idx = decision.worker_id.0 as usize;

        let fp = fingerprint(&entry.request, cfg.chunk_bytes);
        total_requests += 1;

        let chosen_overlap = caches[w_idx].longest_match(&fp);
        let best_overlap = caches
            .iter()
            .zip(workers.iter())
            .filter(|(_, w)| w.healthy)
            .map(|(c, _)| c.longest_match(&fp))
            .max()
            .unwrap_or(0);

        if !fp.is_empty() {
            fingerprinted_requests += 1;
            total_chunks += fp.len() as u64;
            hit_chunks += chosen_overlap as u64;
            if chosen_overlap > 0 {
                hit_requests += 1;
                stats[w_idx].hits += 1;
            }
            if decision.seeded {
                seeded_requests += 1;
            } else if decision.spilled || best_overlap > chosen_overlap {
                spilled_requests += 1;
            }
        }

        caches[w_idx].insert(&fp, tick);
        workers[w_idx].in_flight += 1;
        stats[w_idx].requests += 1;
        stats[w_idx].peak_in_flight = stats[w_idx].peak_in_flight.max(workers[w_idx].in_flight);

        let finish_ms = now_ms.saturating_add(entry.duration_ms);
        in_flight.push(Reverse((finish_ms, w_idx)));
    }

    SimReport::from_counters(
        policy.name(),
        total_requests,
        fingerprinted_requests,
        hit_requests,
        total_chunks,
        hit_chunks,
        spilled_requests,
        seeded_requests,
        stats,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use muninn_core::policy::{PrefixAware, RoundRobin};
    use muninn_core::request::{Message, Request};
    use muninn_core::scoring::ScoringConfig;

    fn shared_trace(count: usize) -> Vec<TraceEntry> {
        let sys = "You are a careful coding assistant with a long shared system prompt. ".repeat(6);
        (0..count)
            .map(|i| TraceEntry {
                timestamp_ms: (i as u64) * 50,
                duration_ms: 40,
                request: Request::new(
                    "m",
                    vec![
                        Message {
                            role: "system".into(),
                            content: sys.clone(),
                        },
                        Message {
                            role: "user".into(),
                            content: format!("question {i}"),
                        },
                    ],
                ),
            })
            .collect()
    }

    #[test]
    fn prefix_aware_beats_round_robin_on_shared_prefix() {
        let trace = shared_trace(20);
        let cfg = SimConfig {
            num_workers: 4,
            worker_capacity: 8,
            chunk_bytes: 64,
            index_capacity: 1024,
        };

        let mut rr = RoundRobin::default();
        let rr_rep = simulate(&mut rr, &trace, &cfg);

        let mut pa = PrefixAware::new(
            ScoringConfig::default(),
            cfg.chunk_bytes,
            cfg.index_capacity,
        );
        let pa_rep = simulate(&mut pa, &trace, &cfg);

        assert!(pa_rep.request_hit_rate > rr_rep.request_hit_rate);
        assert!(pa_rep.chunk_hit_rate > rr_rep.chunk_hit_rate);
        assert_eq!(pa_rep.spilled_requests, 0);
        assert!(pa_rep.load_skew > rr_rep.load_skew);
    }

    #[test]
    fn zero_workers_records_no_requests() {
        let trace = shared_trace(3);
        let cfg = SimConfig {
            num_workers: 0,
            worker_capacity: 8,
            chunk_bytes: 64,
            index_capacity: 1024,
        };
        let mut rr = RoundRobin::default();
        let rep = simulate(&mut rr, &trace, &cfg);
        assert_eq!(rep.requests, 0);
        assert_eq!(rep.load_skew, 0.0);
    }
}
