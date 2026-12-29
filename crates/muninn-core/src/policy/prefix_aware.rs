use std::collections::HashMap;

use crate::fingerprint::fingerprint;
use crate::index::PrefixIndex;
use crate::policy::{Decision, Policy};
use crate::request::Request;
use crate::scoring::{ScoringConfig, score};
use crate::worker::{WorkerId, WorkerState};

/// Tiny deterministic SplitMix64 PRNG so cache seeding is reproducible across replays.
#[derive(Debug, Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0.0, 1.0)`.
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }
}

pub struct PrefixAware {
    cfg: ScoringConfig,
    chunk_bytes: usize,
    index_capacity: usize,
    indices: HashMap<WorkerId, PrefixIndex>,
    rng: SplitMix64,
}

impl PrefixAware {
    pub fn new(cfg: ScoringConfig, chunk_bytes: usize, index_capacity: usize) -> Self {
        Self::with_seed(cfg, chunk_bytes, index_capacity, 0)
    }

    pub fn with_seed(
        cfg: ScoringConfig,
        chunk_bytes: usize,
        index_capacity: usize,
        rng_seed: u64,
    ) -> Self {
        Self {
            cfg,
            chunk_bytes,
            index_capacity,
            indices: HashMap::new(),
            rng: SplitMix64(rng_seed),
        }
    }
}

impl Policy for PrefixAware {
    fn name(&self) -> &'static str {
        "prefix-aware"
    }

    fn decide(&mut self, req: &Request, workers: &[WorkerState], now: u64) -> Option<Decision> {
        let fp = fingerprint(req, self.chunk_bytes);
        let total_chunks = fp.len();

        let mut best: Option<(WorkerId, usize, f64)> = None;
        let mut best_overlap = 0usize;
        let mut coldest: Option<(WorkerId, usize, f64)> = None;

        for w in workers.iter().filter(|w| w.healthy) {
            let overlap = self
                .indices
                .get(&w.id)
                .map_or(0, |ix| ix.longest_match(&fp));
            let load = w.load();
            let s = score(overlap, total_chunks, load, &self.cfg);

            if overlap > best_overlap {
                best_overlap = overlap;
            }
            if best.is_none_or(|(_, _, b)| s > b) {
                best = Some((w.id, overlap, s));
            }
            if coldest.is_none_or(|(_, c_ov, c_load)| {
                overlap < c_ov || (overlap == c_ov && load < c_load)
            }) {
                coldest = Some((w.id, overlap, load));
            }
        }

        let (mut chosen_id, mut chosen_overlap, _) = best?;
        let mut seeded = false;

        // Deliberately warm a colder healthy worker with probability `seed_fraction`.
        let seed_prob = self.cfg.seed_fraction.clamp(0.0, 1.0);
        if let Some((cold_id, cold_overlap, _)) = coldest.filter(|&(_, cold_overlap, _)| {
            seed_prob > 0.0 && total_chunks > 0 && cold_overlap < best_overlap
        }) {
            if self.rng.next_f64() < seed_prob {
                chosen_id = cold_id;
                chosen_overlap = cold_overlap;
                seeded = true;
            }
        }

        let spilled = !seeded && best_overlap > chosen_overlap;

        let capacity = self.index_capacity;
        self.indices
            .entry(chosen_id)
            .or_insert_with(|| PrefixIndex::new(capacity))
            .insert(&fp, now);

        Some(Decision {
            worker_id: chosen_id,
            overlap_chunks: chosen_overlap,
            total_chunks,
            spilled,
            seeded,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::testutil::{chat, workers};

    fn policy() -> PrefixAware {
        PrefixAware::new(ScoringConfig::default(), 16, 1024)
    }

    fn sys_a() -> String {
        "You are a helpful assistant. ".repeat(10)
    }

    fn sys_b() -> String {
        "Completely different rules. ".repeat(10)
    }

    #[test]
    fn no_workers_means_no_choice() {
        assert_eq!(policy().select(&chat(&sys_a(), "q"), &[], 0), None);
    }

    #[test]
    fn all_unhealthy_means_no_choice() {
        let mut ws = workers(2);
        ws.iter_mut().for_each(|w| w.healthy = false);
        assert_eq!(policy().select(&chat(&sys_a(), "q"), &ws, 0), None);
    }

    #[test]
    fn a_cold_start_picks_the_first_worker() {
        let ws = workers(3);
        assert_eq!(
            policy().select(&chat(&sys_a(), "q"), &ws, 1),
            Some(WorkerId(0))
        );
    }

    #[test]
    fn the_same_system_prompt_sticks_to_the_same_worker() {
        let ws = workers(3);
        let mut p = policy();
        let first = p.select(&chat(&sys_a(), "q1"), &ws, 1).unwrap();
        let second = p.select(&chat(&sys_a(), "q2"), &ws, 2).unwrap();
        assert_eq!(first, second);
    }

    #[test]
    fn an_unrelated_prompt_goes_to_the_least_loaded_worker() {
        let mut ws = workers(3);
        let mut p = policy();
        let a = p.select(&chat(&sys_a(), "q"), &ws, 1).unwrap();
        ws[a.0 as usize].in_flight = 1;
        let b = p.select(&chat(&sys_b(), "q"), &ws, 2).unwrap();
        assert_eq!(b, WorkerId(1));
    }

    #[test]
    fn an_overloaded_worker_loses_its_affinity() {
        let mut ws = workers(2);
        let mut p = policy();
        let first = p.select(&chat(&sys_a(), "q1"), &ws, 1).unwrap();
        ws[first.0 as usize].in_flight = 40; // load 5.0
        let next = p.select(&chat(&sys_a(), "q2"), &ws, 2).unwrap();
        assert_ne!(first, next);
    }

    #[test]
    fn an_unhealthy_worker_is_never_chosen() {
        let mut ws = workers(2);
        let mut p = policy();
        let first = p.select(&chat(&sys_a(), "q1"), &ws, 1).unwrap();
        ws[first.0 as usize].healthy = false;
        let next = p.select(&chat(&sys_a(), "q2"), &ws, 2).unwrap();
        assert_ne!(first, next);
    }

    #[test]
    fn a_prompt_too_short_to_fingerprint_acts_like_least_loaded() {
        let mut ws = workers(2);
        ws[0].in_flight = 3;
        let id = policy().select(&chat("s", "u"), &ws, 1).unwrap();
        assert_eq!(id, WorkerId(1));
    }

    #[test]
    fn decision_reports_overlap_and_total_chunks() {
        let ws = workers(2);
        let mut p = policy();
        let d1 = p.decide(&chat(&sys_a(), "q1"), &ws, 1).unwrap();
        assert_eq!(d1.worker_id, WorkerId(0));
        assert_eq!(d1.overlap_chunks, 0);
        assert!(d1.total_chunks > 0);
        assert!(!d1.spilled);
        assert!(!d1.seeded);

        let d2 = p.decide(&chat(&sys_a(), "q1"), &ws, 2).unwrap();
        assert_eq!(d2.worker_id, WorkerId(0));
        assert_eq!(d2.overlap_chunks, d2.total_chunks);
        assert!(!d2.spilled);
        assert!(!d2.seeded);
    }

    #[test]
    fn overloaded_worker_sets_spilled_true() {
        let mut ws = workers(2);
        let mut p = policy();
        let first = p.decide(&chat(&sys_a(), "q1"), &ws, 1).unwrap();
        ws[first.worker_id.0 as usize].in_flight = 40;
        let next = p.decide(&chat(&sys_a(), "q2"), &ws, 2).unwrap();
        assert_ne!(next.worker_id, first.worker_id);
        assert!(next.spilled);
        assert!(!next.seeded);
    }

    #[test]
    fn seeding_routes_to_colder_worker_and_is_deterministic() {
        let ws = workers(2);
        let cfg = ScoringConfig {
            overlap_weight: 1.0,
            load_weight: 0.5,
            seed_fraction: 1.0,
        };
        let mut p = PrefixAware::with_seed(cfg, 16, 1024, 42);
        let d1 = p.decide(&chat(&sys_a(), "q1"), &ws, 1).unwrap();
        assert!(!d1.seeded); // both workers are equally cold on first request

        let d2 = p.decide(&chat(&sys_a(), "q2"), &ws, 2).unwrap();
        assert_ne!(d2.worker_id, d1.worker_id);
        assert!(d2.seeded);
        assert!(!d2.spilled);
    }
}
