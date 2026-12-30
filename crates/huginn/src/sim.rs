//! Discrete-event simulator driving `muninn-core` policies over [`TraceRecord`]s.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use muninn_core::fingerprint::fingerprint;
use muninn_core::policy::Policy;
use muninn_core::worker::{WorkerId, WorkerState};

use crate::trace::TraceRecord;
use crate::worker::{PendingRequest, SimWorker, StartedRequest, WorkerModel};

/// Simulation parameters (latency costs are relative model units, not real GPU timings).
#[derive(Debug, Clone, Copy)]
pub struct SimConfig {
    pub num_workers: u32,
    pub slots: u32,
    pub cache_chunks: usize,
    pub chunk_bytes: usize,
    pub prefill_us_per_chunk: u64,
    pub decode_us_per_token: u64,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            num_workers: 4,
            slots: 8,
            cache_chunks: 4096,
            chunk_bytes: 128,
            prefill_us_per_chunk: 5_000,
            decode_us_per_token: 1_000,
        }
    }
}

/// Per-request simulation outcome used to build summary metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Outcome {
    pub seq: usize,
    pub worker_id: WorkerId,
    pub matched_chunks: usize,
    pub total_chunks: usize,
    pub best_overlap_at_arrival: usize,
    pub chosen_overlap_at_arrival: usize,
    pub seeded: bool,
    pub spilled: bool,
    pub queue_wait_us: u64,
    pub ttft_us: u64,
    pub e2e_us: u64,
    pub finish_us: u64,
}

/// Result of a simulation run, including any requests dropped when no healthy worker existed.
#[derive(Debug, Clone)]
pub struct SimResult {
    pub outcomes: Vec<Outcome>,
    pub dropped: usize,
}

fn record_started(started: StartedRequest, worker_id: WorkerId, outcomes: &mut Vec<Outcome>) {
    let ttft_us = started.queue_wait_us.saturating_add(started.prefill_us);
    let e2e_us = ttft_us.saturating_add(started.decode_us);
    outcomes.push(Outcome {
        seq: started.seq,
        worker_id,
        matched_chunks: started.matched_chunks,
        total_chunks: started.total_chunks,
        best_overlap_at_arrival: started.best_overlap_at_arrival,
        chosen_overlap_at_arrival: started.chosen_overlap_at_arrival,
        seeded: started.seeded,
        spilled: started.spilled,
        queue_wait_us: started.queue_wait_us,
        ttft_us,
        e2e_us,
        finish_us: started.finish_us,
    });
}

fn start_if_ready(
    workers: &mut [SimWorker],
    w_idx: usize,
    now_us: u64,
    start_tick: &mut u64,
    heap: &mut BinaryHeap<Reverse<(u64, usize, usize)>>,
    outcomes: &mut Vec<Outcome>,
) {
    *start_tick += 1;
    if let Some(started) = workers[w_idx].try_start(now_us, *start_tick) {
        let s_seq = started.seq;
        let s_finish = started.finish_us;
        record_started(started, WorkerId(w_idx as u32), outcomes);
        heap.push(Reverse((s_finish, s_seq, w_idx)));
    }
}

/// Replay `trace` through `policy` against `cfg.num_workers` simulated workers.
pub fn simulate(policy: &mut dyn Policy, trace: &[TraceRecord], cfg: &SimConfig) -> SimResult {
    let model = WorkerModel {
        slots: cfg.slots,
        cache_chunks: cfg.cache_chunks,
        prefill_us_per_chunk: cfg.prefill_us_per_chunk,
        decode_us_per_token: cfg.decode_us_per_token,
    };
    let mut workers: Vec<SimWorker> = (0..cfg.num_workers).map(|_| SimWorker::new(model)).collect();

    // Min-heap of `(finish_us, seq, worker_idx)` for deterministic tie-breaking.
    let mut heap: BinaryHeap<Reverse<(u64, usize, usize)>> = BinaryHeap::new();
    let mut outcomes = Vec::with_capacity(trace.len());
    let mut dropped = 0usize;
    let mut start_tick = 0u64;

    for (seq, rec) in trace.iter().enumerate() {
        let now_us = rec.t_ms.saturating_mul(1_000);

        // Process every completion at or before this arrival time.
        while let Some(&Reverse((finish_us, _, w_idx))) = heap.peek() {
            if finish_us <= now_us {
                heap.pop();
                workers[w_idx].finish();
                start_if_ready(
                    &mut workers,
                    w_idx,
                    finish_us,
                    &mut start_tick,
                    &mut heap,
                    &mut outcomes,
                );
            } else {
                break;
            }
        }

        let states: Vec<WorkerState> = workers
            .iter()
            .enumerate()
            .map(|(i, w)| WorkerState {
                id: WorkerId(i as u32),
                healthy: true,
                in_flight: w.in_flight(),
                waiting: 0,
                capacity: cfg.slots,
            })
            .collect();

        let req = rec.request();
        let Some(decision) = policy.decide(&req, &states, seq as u64) else {
            dropped += 1;
            continue;
        };

        let w_idx = decision.worker_id.0 as usize;
        if w_idx >= workers.len() {
            dropped += 1;
            continue;
        }

        let fp = fingerprint(&req, cfg.chunk_bytes);
        let best_overlap = workers.iter().map(|w| w.longest_match(&fp)).max().unwrap_or(0);
        let chosen_overlap = workers[w_idx].longest_match(&fp);

        workers[w_idx].enqueue(PendingRequest {
            seq,
            arrival_us: now_us,
            fp,
            output_tokens: rec.output_tokens,
            best_overlap_at_arrival: best_overlap,
            chosen_overlap_at_arrival: chosen_overlap,
            seeded: decision.seeded,
            spilled: decision.spilled,
        });

        start_if_ready(
            &mut workers,
            w_idx,
            now_us,
            &mut start_tick,
            &mut heap,
            &mut outcomes,
        );
    }

    // Drain remaining completions and queued requests.
    while let Some(Reverse((finish_us, _, w_idx))) = heap.pop() {
        workers[w_idx].finish();
        start_if_ready(
            &mut workers,
            w_idx,
            finish_us,
            &mut start_tick,
            &mut heap,
            &mut outcomes,
        );
    }

    outcomes.sort_by_key(|o| o.seq);
    SimResult { outcomes, dropped }
}

#[cfg(test)]
mod tests {
    use super::*;
    use muninn_core::policy::{PrefixAware, RoundRobin};
    use muninn_core::request::Message;
    use muninn_core::scoring::ScoringConfig;

    fn shared_trace(count: usize, t_step_ms: u64) -> Vec<TraceRecord> {
        let sys = "You are a helpful assistant with a long shared prefix. ".repeat(6);
        (0..count)
            .map(|i| TraceRecord {
                t_ms: (i as u64) * t_step_ms,
                model: "m".into(),
                messages: vec![
                    Message {
                        role: "system".into(),
                        content: sys.clone(),
                    },
                    Message {
                        role: "user".into(),
                        content: format!("question {i}"),
                    },
                ],
                output_tokens: 10,
            })
            .collect()
    }

    #[test]
    fn deterministic_and_conserves_all_requests() {
        let trace = shared_trace(12, 20);
        let cfg = SimConfig {
            num_workers: 3,
            chunk_bytes: 64,
            ..SimConfig::default()
        };
        let mut p1 = PrefixAware::new(ScoringConfig::default(), cfg.chunk_bytes, cfg.cache_chunks);
        let mut p2 = PrefixAware::new(ScoringConfig::default(), cfg.chunk_bytes, cfg.cache_chunks);
        let r1 = simulate(&mut p1, &trace, &cfg);
        let r2 = simulate(&mut p2, &trace, &cfg);
        assert_eq!(r1.outcomes, r2.outcomes);
        assert_eq!(r1.outcomes.len(), trace.len());
        assert_eq!(r1.dropped, 0);
    }

    #[test]
    fn single_worker_routes_everything_to_worker_zero() {
        let trace = shared_trace(5, 10);
        let cfg = SimConfig {
            num_workers: 1,
            chunk_bytes: 64,
            ..SimConfig::default()
        };
        let mut rr = RoundRobin::default();
        let res = simulate(&mut rr, &trace, &cfg);
        assert!(res.outcomes.iter().all(|o| o.worker_id == WorkerId(0)));
    }

    #[test]
    fn burst_on_one_slot_increases_queue_wait() {
        let trace = shared_trace(4, 0);
        let cfg = SimConfig {
            num_workers: 1,
            slots: 1,
            chunk_bytes: 64,
            prefill_us_per_chunk: 1_000,
            decode_us_per_token: 500,
            cache_chunks: 1024,
        };
        let mut rr = RoundRobin::default();
        let res = simulate(&mut rr, &trace, &cfg);
        for pair in res.outcomes.windows(2) {
            assert!(pair[1].queue_wait_us > pair[0].queue_wait_us);
        }
    }

    #[test]
    fn zero_workers_drops_requests_without_panicking() {
        let trace = shared_trace(3, 10);
        let cfg = SimConfig {
            num_workers: 0,
            ..SimConfig::default()
        };
        let mut rr = RoundRobin::default();
        let res = simulate(&mut rr, &trace, &cfg);
        assert!(res.outcomes.is_empty());
        assert_eq!(res.dropped, 3);
    }

    #[test]
    fn prefix_aware_beats_round_robin_on_two_workers() {
        let trace = shared_trace(6, 500);
        let cfg = SimConfig {
            num_workers: 2,
            chunk_bytes: 64,
            ..SimConfig::default()
        };
        let mut rr = RoundRobin::default();
        let mut pa = PrefixAware::new(ScoringConfig::default(), cfg.chunk_bytes, cfg.cache_chunks);
        let rr_hits: usize = simulate(&mut rr, &trace, &cfg)
            .outcomes
            .iter()
            .map(|o| o.matched_chunks)
            .sum();
        let pa_hits: usize = simulate(&mut pa, &trace, &cfg)
            .outcomes
            .iter()
            .map(|o| o.matched_chunks)
            .sum();
        assert!(pa_hits > rr_hits);
    }
}
