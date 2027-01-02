//! Lightweight Count-Min Sketch frequency estimator for TinyLFU-style cache admission.

use xxhash_rust::xxh3::xxh3_64_with_seed;

const ROWS: usize = 4;
const ROW_SEEDS: [u64; ROWS] = [
    0x9e37_79b9_7f4a_7c15,
    0xbf58_476d_1ce4_e5b9,
    0x94d0_49bb_1331_11eb,
    0x517c_c1b7_2722_0a95,
];

/// Fixed-memory 4-row Count-Min Sketch with periodic halving (W-TinyLFU aging).
#[derive(Debug, Clone)]
pub struct TinyLfu {
    width: usize,
    counters: Vec<u8>,
    samples: usize,
    sample_window: usize,
}

impl TinyLfu {
    /// Create a sketch with `width` counters per row, halving counts every `sample_window` records.
    pub fn new(width: usize, sample_window: usize) -> Self {
        let width = width.max(1);
        let sample_window = sample_window.max(1);
        Self {
            width,
            counters: vec![0u8; width * ROWS],
            samples: 0,
            sample_window,
        }
    }

    fn slot(&self, row: usize, key: u64) -> usize {
        let h = xxh3_64_with_seed(&key.to_le_bytes(), ROW_SEEDS[row]);
        row * self.width + (h as usize % self.width)
    }

    /// Record one observation of `key`, aging all counters when the window fills.
    pub fn record(&mut self, key: u64) {
        for row in 0..ROWS {
            let idx = self.slot(row, key);
            self.counters[idx] = self.counters[idx].saturating_add(1);
        }
        self.samples += 1;
        if self.samples >= self.sample_window {
            self.age();
        }
    }

    /// Return the approximate frequency of `key` (never underestimates true count between agings).
    pub fn estimate(&self, key: u64) -> u8 {
        (0..ROWS)
            .map(|row| self.counters[self.slot(row, key)])
            .min()
            .unwrap_or(0)
    }

    /// Admit `candidate` if its estimated frequency is at least `victim`'s.
    pub fn should_admit(&self, candidate: u64, victim: u64) -> bool {
        self.estimate(candidate) >= self.estimate(victim)
    }

    /// Record `key` and return `true` once its estimated frequency reaches `min_count`.
    /// Passing `min_count = 2` filters out one-hit-wonder prefixes.
    pub fn admit_threshold(&mut self, key: u64, min_count: u8) -> bool {
        self.record(key);
        self.estimate(key) >= min_count
    }

    /// Halve all counters so old popularity gradually decays.
    pub fn age(&mut self) {
        for c in &mut self.counters {
            *c /= 2;
        }
        self.samples = 0;
    }

    /// Clear all frequency counts.
    pub fn clear(&mut self) {
        self.counters.fill(0);
        self.samples = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_one_hit_wonders_and_admits_repeated_keys() {
        let mut lfu = TinyLfu::new(256, 1024);
        assert!(!lfu.admit_threshold(42, 2));
        assert!(lfu.admit_threshold(42, 2));
        assert!(!lfu.admit_threshold(99, 2));
    }

    #[test]
    fn compares_hot_vs_cold_candidates() {
        let mut lfu = TinyLfu::new(256, 1024);
        for _ in 0..10 {
            lfu.record(1);
        }
        lfu.record(2);
        assert!(lfu.should_admit(1, 2));
        assert!(!lfu.should_admit(2, 1));
    }

    #[test]
    fn aging_halves_counts() {
        let mut lfu = TinyLfu::new(64, 10);
        for _ in 0..8 {
            lfu.record(7);
        }
        assert!(lfu.estimate(7) >= 8);
        lfu.age();
        assert!(lfu.estimate(7) >= 4 && lfu.estimate(7) <= 5);
    }
}
