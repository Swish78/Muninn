use std::collections::HashMap;

use crate::fingerprint::fingerprint;
use crate::index::PrefixIndex;
use crate::policy::Policy;
use crate::request::Request;
use crate::scoring::{score, ScoringConfig};
use crate::worker::{WorkerId, WorkerState};

pub struct PrefixAware {
    cfg: ScoringConfig,
    chunk_bytes: usize,
    index_capacity: usize,
    indices: HashMap<WorkerId, PrefixIndex>,
}

impl PrefixAware {
    pub fn new(cfg: ScoringConfig, chunk_bytes: usize, index_capacity: usize) -> Self {
        Self {
            cfg,
            chunk_bytes,
            index_capacity,
            indices: HashMap::new(),
        }
    }
}

impl Policy for PrefixAware {
    fn name(&self) -> &'static str {
        "prefix-aware"
    }

    fn select(&mut self, req: &Request, workers: &[WorkerState], now: u64) -> Option<WorkerId> {
        let fp = fingerprint(req, self.chunk_bytes);

        let mut best: Option<(WorkerId, f64)> = None;
        for w in workers.iter().filter(|w| w.healthy) {
            let overlap = self.indices.get(&w.id).map_or(0, |ix| ix.longest_match(&fp));
            let s = score(overlap, fp.len(), w.load(), &self.cfg);
            let better = match best {
                None => true,
                Some((_, b)) => s > b,
            };
            if better {
                best = Some((w.id, s));
            }
        }

        let (id, _) = best?;
        let capacity = self.index_capacity;
        self.indices
            .entry(id)
            .or_insert_with(|| PrefixIndex::new(capacity))
            .insert(&fp, now);
        Some(id)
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
        assert_eq!(policy().select(&chat(&sys_a(), "q"), &ws, 1), Some(WorkerId(0)));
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
}
