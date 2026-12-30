//! Aggregate metrics and plain aligned table reporting for simulation runs.

use std::fmt::Write as _;

use serde::Serialize;

use crate::sim::SimResult;

/// Summary metrics for one policy run.
///
/// Latency values (`ttft_p*_model_us`, `makespan_model_us`) are in **relative model units**,
/// not predicted real-GPU latencies.
#[derive(Debug, Clone, Serialize)]
pub struct Summary {
    pub policy: String,
    pub requests: usize,
    pub dropped: usize,
    /// `sum(matched_chunks) / sum(total_chunks)` against ground-truth worker caches.
    pub chunk_hit_rate: f64,
    /// Among requests where some worker was warm (`best_overlap > 0`), the fraction
    /// sent to a worker with strictly less overlap than the warmest worker.
    pub spill_rate: f64,
    /// Fraction of requests deliberately steered to a colder worker for cache seeding.
    pub seed_rate: f64,
    /// `max_requests_per_worker / mean_requests_per_worker` (`1.0` is perfectly even).
    pub load_skew: f64,
    pub ttft_p50_model_us: u64,
    pub ttft_p95_model_us: u64,
    pub ttft_p99_model_us: u64,
    pub makespan_model_us: u64,
}

/// Nearest-rank percentile over a slice of integer samples. Returns `0` for an empty slice.
pub fn percentile(samples: &mut [u64], pct: f64) -> u64 {
    if samples.is_empty() {
        return 0;
    }
    samples.sort_unstable();
    let p = pct.clamp(0.0, 100.0);
    let rank = ((p / 100.0) * samples.len() as f64).ceil() as usize;
    let idx = rank.saturating_sub(1).min(samples.len() - 1);
    samples[idx]
}

impl Summary {
    /// Compute aggregate metrics from a [`SimResult`].
    pub fn from_result(policy: &str, result: &SimResult, num_workers: u32) -> Self {
        let outcomes = &result.outcomes;
        let requests = outcomes.len();

        let total_chunks: u64 = outcomes.iter().map(|o| o.total_chunks as u64).sum();
        let matched_chunks: u64 = outcomes.iter().map(|o| o.matched_chunks as u64).sum();
        let chunk_hit_rate = if total_chunks == 0 {
            0.0
        } else {
            matched_chunks as f64 / total_chunks as f64
        };

        let warm_requests = outcomes
            .iter()
            .filter(|o| o.best_overlap_at_arrival > 0)
            .count();
        let spilled_requests = outcomes
            .iter()
            .filter(|o| {
                o.best_overlap_at_arrival > 0
                    && !o.seeded
                    && o.chosen_overlap_at_arrival < o.best_overlap_at_arrival
            })
            .count();
        let spill_rate = if warm_requests == 0 {
            0.0
        } else {
            spilled_requests as f64 / warm_requests as f64
        };

        let seeded_requests = outcomes.iter().filter(|o| o.seeded).count();
        let seed_rate = if requests == 0 {
            0.0
        } else {
            seeded_requests as f64 / requests as f64
        };

        let load_skew = if num_workers == 0 || requests == 0 {
            0.0
        } else {
            let mut counts = vec![0u64; num_workers as usize];
            for o in outcomes {
                if let Some(slot) = counts.get_mut(o.worker_id.0 as usize) {
                    *slot += 1;
                }
            }
            let max_reqs = counts.into_iter().max().unwrap_or(0) as f64;
            let mean_reqs = requests as f64 / num_workers as f64;
            max_reqs / mean_reqs
        };

        let mut ttfts: Vec<u64> = outcomes.iter().map(|o| o.ttft_us).collect();
        let ttft_p50_model_us = percentile(&mut ttfts, 50.0);
        let ttft_p95_model_us = percentile(&mut ttfts, 95.0);
        let ttft_p99_model_us = percentile(&mut ttfts, 99.0);
        let makespan_model_us = outcomes.iter().map(|o| o.finish_us).max().unwrap_or(0);

        Self {
            policy: policy.to_string(),
            requests,
            dropped: result.dropped,
            chunk_hit_rate,
            spill_rate,
            seed_rate,
            load_skew,
            ttft_p50_model_us,
            ttft_p95_model_us,
            ttft_p99_model_us,
            makespan_model_us,
        }
    }
}

/// Format summaries as a plain aligned table. Latency columns are relative model units.
pub fn format_table(summaries: &[Summary]) -> String {
    let mut out = String::new();
    let _ = writeln!(
        &mut out,
        "{:<14} {:>6} {:>7} {:>7} {:>7} {:>6} {:>10} {:>10} {:>10} {:>11}",
        "Policy",
        "Reqs",
        "Hit%",
        "Spill%",
        "Seed%",
        "Skew",
        "TTFT p50*",
        "TTFT p95*",
        "TTFT p99*",
        "Makespan*"
    );
    let _ = writeln!(&mut out, "{}", "-".repeat(96));
    for s in summaries {
        let _ = writeln!(
            &mut out,
            "{:<14} {:>6} {:>6.1}% {:>6.1}% {:>6.1}% {:>5.2}x {:>10} {:>10} {:>10} {:>11}",
            s.policy,
            s.requests,
            s.chunk_hit_rate * 100.0,
            s.spill_rate * 100.0,
            s.seed_rate * 100.0,
            s.load_skew,
            s.ttft_p50_model_us,
            s.ttft_p95_model_us,
            s.ttft_p99_model_us,
            s.makespan_model_us
        );
    }
    let _ = writeln!(
        &mut out,
        "\n* Relative model units (not predicted real-GPU latency)."
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::Outcome;
    use muninn_core::worker::WorkerId;

    #[allow(clippy::too_many_arguments)]
    fn outcome(
        seq: usize,
        worker: u32,
        matched: usize,
        total: usize,
        best_arr: usize,
        chosen_arr: usize,
        ttft_us: u64,
        finish_us: u64,
    ) -> Outcome {
        Outcome {
            seq,
            worker_id: WorkerId(worker),
            matched_chunks: matched,
            total_chunks: total,
            best_overlap_at_arrival: best_arr,
            chosen_overlap_at_arrival: chosen_arr,
            seeded: false,
            spilled: chosen_arr < best_arr,
            queue_wait_us: 0,
            ttft_us,
            e2e_us: finish_us,
            finish_us,
        }
    }

    #[test]
    fn percentile_handles_known_and_empty_slices() {
        assert_eq!(percentile(&mut [], 50.0), 0);
        let mut s = vec![50, 10, 40, 20, 30];
        assert_eq!(percentile(&mut s, 50.0), 30);
        assert_eq!(percentile(&mut s, 95.0), 50);
        assert_eq!(percentile(&mut s, 100.0), 50);
    }

    #[test]
    fn empty_result_does_not_panic_or_divide_by_zero() {
        let res = SimResult {
            outcomes: Vec::new(),
            dropped: 0,
        };
        let s = Summary::from_result("round-robin", &res, 4);
        assert_eq!(s.chunk_hit_rate, 0.0);
        assert_eq!(s.spill_rate, 0.0);
        assert_eq!(s.load_skew, 0.0);
        assert_eq!(s.makespan_model_us, 0);
    }

    #[test]
    fn skew_even_vs_concentrated() {
        let even = SimResult {
            outcomes: (0..40)
                .map(|i| outcome(i, (i % 4) as u32, 0, 10, 0, 0, 10, 20))
                .collect(),
            dropped: 0,
        };
        let skewed = SimResult {
            outcomes: (0..40)
                .map(|i| outcome(i, 0, 0, 10, 0, 0, 10, 20))
                .collect(),
            dropped: 0,
        };
        assert!((Summary::from_result("rr", &even, 4).load_skew - 1.0).abs() < 1e-9);
        assert!((Summary::from_result("pa", &skewed, 4).load_skew - 4.0).abs() < 1e-9);
    }

    #[test]
    fn hit_rate_and_warm_only_spill_rate() {
        let res = SimResult {
            outcomes: vec![
                // cold request (excluded from spill denominator)
                outcome(0, 0, 0, 10, 0, 0, 100, 200),
                // warm hit (not spilled)
                outcome(1, 0, 5, 10, 5, 5, 50, 250),
                // warm spill (chosen < best)
                outcome(2, 1, 0, 10, 5, 0, 120, 320),
            ],
            dropped: 0,
        };
        let s = Summary::from_result("pa", &res, 2);
        assert!((s.chunk_hit_rate - (5.0 / 30.0)).abs() < 1e-9);
        assert!((s.spill_rate - 0.5).abs() < 1e-9);
        assert_eq!(s.makespan_model_us, 320);
    }
}
