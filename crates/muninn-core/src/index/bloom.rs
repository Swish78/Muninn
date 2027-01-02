//! Compact Bloom filter for fast "definitely absent" pre-checks before radix traversal.

use xxhash_rust::xxh3::xxh3_64_with_seed;

const SEED_A: u64 = 0x243f_6a88_85a3_08d3;
const SEED_B: u64 = 0x1319_8a2e_0370_7344;

/// Fixed-size bitset Bloom filter using Kirsch-Mitzenmacher double hashing (`xxh3`).
/// Guarantees zero false negatives; small false-positive rate depends on `bits` and `num_hashes`.
#[derive(Debug, Clone)]
pub struct BloomFilter {
    words: Vec<u64>,
    bits: usize,
    num_hashes: u32,
}

impl BloomFilter {
    /// Create an empty filter with at least `min_bits` bits (rounded up to a multiple of 64).
    pub fn new(min_bits: usize, num_hashes: u32) -> Self {
        let words_len = min_bits.max(64).div_ceil(64);
        Self {
            words: vec![0u64; words_len],
            bits: words_len * 64,
            num_hashes: num_hashes.max(1),
        }
    }

    fn hashes(&self, key: u64) -> (u64, u64) {
        let bytes = key.to_le_bytes();
        let h1 = xxh3_64_with_seed(&bytes, SEED_A);
        let h2 = xxh3_64_with_seed(&bytes, SEED_B).max(1);
        (h1, h2)
    }

    /// Record `key` in the filter.
    pub fn insert(&mut self, key: u64) {
        let (h1, h2) = self.hashes(key);
        let m = self.bits as u64;
        for i in 0..u64::from(self.num_hashes) {
            let bit = (h1.wrapping_add(i.wrapping_mul(h2)) % m) as usize;
            self.words[bit / 64] |= 1u64 << (bit % 64);
        }
    }

    /// Return `false` only if `key` was definitely never inserted (zero false negatives).
    pub fn might_contain(&self, key: u64) -> bool {
        let (h1, h2) = self.hashes(key);
        let m = self.bits as u64;
        for i in 0..u64::from(self.num_hashes) {
            let bit = (h1.wrapping_add(i.wrapping_mul(h2)) % m) as usize;
            if (self.words[bit / 64] & (1u64 << (bit % 64))) == 0 {
                return false;
            }
        }
        true
    }

    /// Reset all bits to zero.
    pub fn clear(&mut self) {
        self.words.fill(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_false_negatives_and_low_false_positive_rate() {
        let mut bf = BloomFilter::new(8192, 4);
        for k in 0..500u64 {
            bf.insert(k);
        }
        for k in 0..500u64 {
            assert!(bf.might_contain(k));
        }
        let fps = (10_000..11_000u64)
            .filter(|&k| bf.might_contain(k))
            .count();
        assert!(fps < 50, "false positives too high: {fps}/1000");

        bf.clear();
        assert!(!bf.might_contain(0));
    }
}
