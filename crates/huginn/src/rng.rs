//! Deterministic pseudo-random generator (SplitMix64) for reproducible traces.

/// Seedable SplitMix64 PRNG so synthetic workloads stay identical across platforms.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    /// Create a new generator initialized from `seed`.
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Generate the next 64-bit pseudo-random integer.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Return a value in `0..n`. Panics if `n == 0`.
    pub fn below(&mut self, n: usize) -> usize {
        assert!(n > 0, "upper bound must be positive");
        (self.next_u64() as usize) % n
    }

    /// Return a floating-point value uniformly distributed in `[0.0, 1.0)`.
    pub fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }

    /// Sample from an exponential distribution with rate `rate` (> 0).
    pub fn exp(&mut self, rate: f64) -> f64 {
        assert!(rate > 0.0, "rate must be positive");
        let u = self.f64();
        -(1.0 - u).ln() / rate
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix64_matches_reference_first_value() {
        let mut rng = Rng::new(0);
        assert_eq!(rng.next_u64(), 0xe220_a839_7b1d_cdaf);
    }

    #[test]
    fn same_seed_repeats_and_different_seed_differs() {
        let mut a = Rng::new(123);
        let mut b = Rng::new(123);
        let mut c = Rng::new(456);
        let seq_a: Vec<u64> = (0..10).map(|_| a.next_u64()).collect();
        let seq_b: Vec<u64> = (0..10).map(|_| b.next_u64()).collect();
        let seq_c: Vec<u64> = (0..10).map(|_| c.next_u64()).collect();
        assert_eq!(seq_a, seq_b);
        assert_ne!(seq_a, seq_c);
    }

    #[test]
    fn below_stays_in_range() {
        let mut rng = Rng::new(7);
        for _ in 0..1000 {
            assert!(rng.below(13) < 13);
        }
    }

    #[test]
    fn f64_stays_in_unit_interval() {
        let mut rng = Rng::new(9);
        for _ in 0..1000 {
            let v = rng.f64();
            assert!((0.0..1.0).contains(&v));
        }
    }

    #[test]
    fn exp_sample_mean_matches_inverse_rate() {
        let mut rng = Rng::new(42);
        let rate = 5.0;
        let n = 10_000;
        let sum: f64 = (0..n).map(|_| rng.exp(rate)).sum();
        let mean = sum / n as f64;
        let expected = 1.0 / rate;
        assert!((mean - expected).abs() < 0.02, "mean={mean} vs {expected}");
    }
}
