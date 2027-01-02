use std::collections::HashMap;

use xxhash_rust::xxh3::xxh3_64;

use crate::fingerprint::fingerprint;
use crate::index::{BloomFilter, EvictionPolicy, PrefixIndex, TinyLfu};
use crate::policy::{CacheEvent, Decision, Policy, TieBreak, rendezvous_weight};
use crate::request::Request;
use crate::scoring::{ScoringConfig, score};
use crate::worker::{WorkerId, WorkerState};

const DEFAULT_ADMISSION_WIDTH: usize = 512;
const DEFAULT_ADMISSION_WINDOW: usize = 4096;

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
    eviction: EvictionPolicy,
    tie_break: TieBreak,
    admission_min_count: u8,
    bloom_cfg: Option<(usize, u32)>,
    indices: HashMap<WorkerId, PrefixIndex>,
    admissions: HashMap<WorkerId, TinyLfu>,
    blooms: HashMap<WorkerId, BloomFilter>,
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
            eviction: EvictionPolicy::Lru,
            tie_break: TieBreak::First,
            admission_min_count: 1,
            bloom_cfg: None,
            indices: HashMap::new(),
            admissions: HashMap::new(),
            blooms: HashMap::new(),
            rng: SplitMix64(rng_seed),
        }
    }

    /// Configure the per-worker radix-tree leaf eviction policy (`Lru` or `Sieve`).
    pub fn with_eviction(mut self, eviction: EvictionPolicy) -> Self {
        self.eviction = eviction;
        self
    }

    /// Configure tie-breaking when workers have equal scores (`First` or `Rendezvous`).
    pub fn with_tie_break(mut self, tie_break: TieBreak) -> Self {
        self.tie_break = tie_break;
        self
    }

    /// Enable TinyLFU admission filtering; `min_count = 2` skips one-hit-wonder prefixes.
    pub fn with_admission_min_count(mut self, min_count: u8) -> Self {
        self.admission_min_count = min_count.max(1);
        self
    }

    /// Enable per-worker Bloom pre-filters on chunk 0 before radix-tree lookup.
    pub fn with_bloom_filter(mut self, min_bits: usize, num_hashes: u32) -> Self {
        self.bloom_cfg = Some((min_bits, num_hashes));
        self
    }

    fn store_raw(&mut self, worker_id: WorkerId, chunks: &[u64], now: u64) {
        if let (Some(&first), Some((bits, hashes))) = (chunks.first(), self.bloom_cfg) {
            self.blooms
                .entry(worker_id)
                .or_insert_with(|| BloomFilter::new(bits, hashes))
                .insert(first);
        }
        let capacity = self.index_capacity;
        let eviction = self.eviction;
        self.indices
            .entry(worker_id)
            .or_insert_with(|| PrefixIndex::with_eviction(capacity, eviction))
            .insert(chunks, now);
    }

    fn insert_chunks(&mut self, worker_id: WorkerId, chunks: &[u64], now: u64) {
        if let Some(&first) = chunks.first().filter(|_| self.admission_min_count >= 2) {
            let lfu = self.admissions.entry(worker_id).or_insert_with(|| {
                TinyLfu::new(DEFAULT_ADMISSION_WIDTH, DEFAULT_ADMISSION_WINDOW)
            });
            if !lfu.admit_threshold(first, self.admission_min_count) {
                return;
            }
        }
        self.store_raw(worker_id, chunks, now);
    }
}

impl Policy for PrefixAware {
    fn name(&self) -> &'static str {
        "prefix-aware"
    }

    fn decide(&mut self, req: &Request, workers: &[WorkerState], now: u64) -> Option<Decision> {
        let fp = fingerprint(req, self.chunk_bytes);
        let total_chunks = fp.len();
        let req_hash = fp
            .first()
            .copied()
            .unwrap_or_else(|| xxh3_64(&req.render()));

        let mut best: Option<(WorkerId, usize, f64, u64)> = None;
        let mut best_overlap = 0usize;
        let mut coldest: Option<(WorkerId, usize, f64)> = None;

        for w in workers.iter().filter(|w| w.healthy) {
            let bloom_skip = match (self.bloom_cfg.is_some(), fp.first()) {
                (true, Some(&first)) => self
                    .blooms
                    .get(&w.id)
                    .is_some_and(|bf| !bf.might_contain(first)),
                _ => false,
            };
            let overlap = if bloom_skip {
                0
            } else {
                self.indices
                    .get(&w.id)
                    .map_or(0, |ix| ix.longest_match(&fp))
            };
            let load = w.load();
            let s = score(overlap, total_chunks, load, &self.cfg);
            let rw = match self.tie_break {
                TieBreak::First => 0,
                TieBreak::Rendezvous => rendezvous_weight(req_hash, w.id),
            };

            if overlap > best_overlap {
                best_overlap = overlap;
            }
            let replace_best = match best {
                None => true,
                Some((_, _, b_score, b_rw)) => {
                    s > b_score + 1e-12
                        || (self.tie_break == TieBreak::Rendezvous
                            && (s - b_score).abs() <= 1e-12
                            && rw > b_rw)
                }
            };
            if replace_best {
                best = Some((w.id, overlap, s, rw));
            }
            if coldest.is_none_or(|(_, c_ov, c_load)| {
                overlap < c_ov || (overlap == c_ov && load < c_load)
            }) {
                coldest = Some((w.id, overlap, load));
            }
        }

        let (mut chosen_id, mut chosen_overlap, _, _) = best?;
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
        self.insert_chunks(chosen_id, &fp, now);

        Some(Decision {
            worker_id: chosen_id,
            overlap_chunks: chosen_overlap,
            total_chunks,
            spilled,
            seeded,
        })
    }

    fn forget_worker(&mut self, id: WorkerId) {
        self.indices.remove(&id);
        self.admissions.remove(&id);
        self.blooms.remove(&id);
    }

    fn apply_event(&mut self, event: &CacheEvent, now: u64) {
        match event {
            CacheEvent::Stored { worker_id, chunks } => {
                // External KV events represent ground truth, bypassing admission filtering.
                self.store_raw(*worker_id, chunks, now);
            }
            CacheEvent::Cleared { worker_id } => self.forget_worker(*worker_id),
        }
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

    #[test]
    fn forget_worker_and_apply_event_update_belief() {
        let ws = workers(2);
        let mut p = policy().with_bloom_filter(256, 3);
        let req = chat(&sys_a(), "q1");
        let fp = fingerprint(&req, 16);

        p.apply_event(
            &CacheEvent::Stored {
                worker_id: WorkerId(1),
                chunks: fp.clone(),
            },
            1,
        );
        let d1 = p.decide(&req, &ws, 2).unwrap();
        assert_eq!(d1.worker_id, WorkerId(1));
        assert_eq!(d1.overlap_chunks, fp.len());

        p.forget_worker(WorkerId(1));
        let d2 = p.decide(&req, &ws, 3).unwrap();
        assert_eq!(d2.worker_id, WorkerId(0));
        assert_eq!(d2.overlap_chunks, 0);
    }

    #[test]
    fn admission_filter_ignores_first_occurrence() {
        let ws = workers(2);
        let mut p = policy().with_admission_min_count(2);
        let req = chat(&sys_a(), "q1");
        let d1 = p.decide(&req, &ws, 1).unwrap();
        assert_eq!(d1.overlap_chunks, 0);
        // Still cold on second sight because first sight was not admitted.
        let d2 = p.decide(&req, &ws, 2).unwrap();
        assert_eq!(d2.overlap_chunks, 0);
        // Admitted on second sight, warm on third.
        let d3 = p.decide(&req, &ws, 3).unwrap();
        assert!(d3.overlap_chunks > 0);
    }

    #[test]
    fn rendezvous_tie_break_is_deterministic_and_supports_sieve() {
        let ws = workers(4);
        let mut p1 = policy()
            .with_eviction(EvictionPolicy::Sieve)
            .with_tie_break(TieBreak::Rendezvous);
        let mut p2 = policy()
            .with_eviction(EvictionPolicy::Sieve)
            .with_tie_break(TieBreak::Rendezvous);
        let req = chat(&sys_a(), "q1");
        assert_eq!(p1.select(&req, &ws, 1), p2.select(&req, &ws, 1));
    }
}
