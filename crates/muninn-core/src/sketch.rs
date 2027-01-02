//! Constant-memory streaming sketches: HyperLogLog cardinality and P² quantiles.

use xxhash_rust::xxh3::xxh3_64_with_seed;

const HLL_SEED: u64 = 0x6a09_e667_f3bc_c908;

/// HyperLogLog distinct-count estimator using `2^precision` byte registers.
#[derive(Debug, Clone)]
pub struct HyperLogLog {
    precision: u8,
    registers: Vec<u8>,
}

impl HyperLogLog {
    /// Create an empty HyperLogLog with `precision` clamped to `4..=16`.
    pub fn new(precision: u8) -> Self {
        let precision = precision.clamp(4, 16);
        let m = 1usize << precision;
        Self {
            precision,
            registers: vec![0u8; m],
        }
    }

    /// Record one hashed key.
    pub fn insert(&mut self, key: u64) {
        let h = xxh3_64_with_seed(&key.to_le_bytes(), HLL_SEED);
        let idx = (h >> (64 - self.precision)) as usize;
        let remaining_bits = 64 - u32::from(self.precision);
        let tail = (h << self.precision) | (1u64 << (u32::from(self.precision) - 1));
        let rank = (tail.leading_zeros() + 1).min(remaining_bits + 1) as u8;
        if rank > self.registers[idx] {
            self.registers[idx] = rank;
        }
    }

    /// Return the estimated number of distinct keys inserted.
    pub fn estimate(&self) -> f64 {
        let m = self.registers.len() as f64;
        let alpha = match self.registers.len() {
            16 => 0.673,
            32 => 0.697,
            64 => 0.709,
            _ => 0.7213 / (1.0 + 1.079 / m),
        };
        let sum: f64 = self
            .registers
            .iter()
            .map(|&r| 2.0f64.powi(-(i32::from(r))))
            .sum();
        let raw = alpha * m * m / sum;
        let zeros = self.registers.iter().filter(|&&r| r == 0).count();
        if raw <= 2.5 * m && zeros > 0 {
            m * (m / zeros as f64).ln()
        } else {
            raw
        }
    }

    /// Merge another HyperLogLog of the same precision into `self`.
    pub fn merge(&mut self, other: &Self) {
        assert_eq!(self.precision, other.precision, "HLL precision mismatch");
        for (a, &b) in self.registers.iter_mut().zip(&other.registers) {
            if b > *a {
                *a = b;
            }
        }
    }

    /// Reset all registers to zero.
    pub fn clear(&mut self) {
        self.registers.fill(0);
    }
}

/// P² streaming quantile estimator (Jain & Chlamtac, 1985). Uses O(1) memory (5 markers).
#[derive(Debug, Clone)]
pub struct P2Quantile {
    p: f64,
    count: usize,
    q: [f64; 5],
    n: [i64; 5],
    np: [f64; 5],
    dn: [f64; 5],
}

impl P2Quantile {
    /// Create a streaming estimator for quantile `q` in `(0.0, 1.0)`.
    pub fn new(quantile: f64) -> Self {
        let p = quantile.clamp(0.001, 0.999);
        Self {
            p,
            count: 0,
            q: [0.0; 5],
            n: [0; 5],
            np: [0.0; 5],
            dn: [0.0, p / 2.0, p, (1.0 + p) / 2.0, 1.0],
        }
    }

    /// Number of observed samples.
    pub fn count(&self) -> usize {
        self.count
    }

    /// Observe one sample.
    pub fn observe(&mut self, x: f64) {
        if self.count < 5 {
            self.q[self.count] = x;
            self.count += 1;
            if self.count == 5 {
                self.q.sort_by(f64::total_cmp);
                self.n = [1, 2, 3, 4, 5];
                self.np = [
                    1.0,
                    1.0 + 2.0 * self.p,
                    1.0 + 4.0 * self.p,
                    3.0 + 2.0 * self.p,
                    5.0,
                ];
            }
            return;
        }

        self.count += 1;
        let k = if x < self.q[0] {
            self.q[0] = x;
            0
        } else if x >= self.q[4] {
            self.q[4] = x;
            3
        } else {
            let mut found = 0;
            for i in 0..4 {
                if self.q[i] <= x && x < self.q[i + 1] {
                    found = i;
                    break;
                }
            }
            found
        };

        for n in &mut self.n[(k + 1)..] {
            *n += 1;
        }
        for (np, dn) in self.np.iter_mut().zip(&self.dn) {
            *np += dn;
        }

        for i in 1..4 {
            let d = self.np[i] - self.n[i] as f64;
            if (d >= 1.0 && self.n[i + 1] - self.n[i] > 1)
                || (d <= -1.0 && self.n[i - 1] - self.n[i] < -1)
            {
                let di = if d >= 0.0 { 1i64 } else { -1i64 };
                let ds = di as f64;
                let span = (self.n[i + 1] - self.n[i - 1]) as f64;
                let left = (self.n[i] - self.n[i - 1] + di) as f64 * (self.q[i + 1] - self.q[i])
                    / (self.n[i + 1] - self.n[i]) as f64;
                let right = (self.n[i + 1] - self.n[i] - di) as f64 * (self.q[i] - self.q[i - 1])
                    / (self.n[i] - self.n[i - 1]) as f64;
                let q_hat = self.q[i] + (ds / span) * (left + right);
                if self.q[i - 1] < q_hat && q_hat < self.q[i + 1] {
                    self.q[i] = q_hat;
                } else {
                    let j = (i as i64 + di) as usize;
                    self.q[i] += ds * (self.q[j] - self.q[i]) / (self.n[j] - self.n[i]) as f64;
                }
                self.n[i] += di;
            }
        }
    }

    /// Return the current quantile estimate, or `None` when empty.
    pub fn estimate(&self) -> Option<f64> {
        if self.count == 0 {
            return None;
        }
        if self.count < 5 {
            let mut tmp = self.q[..self.count].to_vec();
            tmp.sort_by(f64::total_cmp);
            let idx = ((self.count - 1) as f64 * self.p).round() as usize;
            return Some(tmp[idx]);
        }
        Some(self.q[2])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hyperloglog_estimates_distinct_count_and_merges() {
        let mut a = HyperLogLog::new(10);
        let mut b = HyperLogLog::new(10);
        for k in 0..3000u64 {
            a.insert(k);
        }
        for k in 2000..5000u64 {
            b.insert(k);
        }
        let est_a = a.estimate();
        assert!((est_a - 3000.0).abs() / 3000.0 < 0.15, "est_a={est_a}");

        a.merge(&b);
        let est_merged = a.estimate();
        assert!(
            (est_merged - 5000.0).abs() / 5000.0 < 0.15,
            "est_merged={est_merged}"
        );
    }

    #[test]
    fn p2_quantile_tracks_median_and_p95() {
        let mut median = P2Quantile::new(0.5);
        let mut p95 = P2Quantile::new(0.95);
        for i in 1..=1000 {
            let v = i as f64;
            median.observe(v);
            p95.observe(v);
        }
        let m = median.estimate().unwrap();
        let high = p95.estimate().unwrap();
        assert!((m - 500.0).abs() < 40.0, "median={m}");
        assert!((high - 950.0).abs() < 40.0, "p95={high}");
    }
}
