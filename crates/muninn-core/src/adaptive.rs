//! Adaptive routing controllers: AIMD `load_weight` tuning and UCB1 multi-armed bandit.

/// Additive-Increase / Multiplicative-Decrease tuner for `ScoringConfig::load_weight`.
#[derive(Debug, Clone, Copy)]
pub struct AimdLoadWeight {
    weight: f64,
    min_weight: f64,
    max_weight: f64,
    add_step: f64,
    mul_decay: f64,
    target_skew: f64,
}

impl AimdLoadWeight {
    /// Create a controller starting at `initial_weight` within `[min_weight, max_weight]`.
    pub fn new(
        initial_weight: f64,
        min_weight: f64,
        max_weight: f64,
        add_step: f64,
        mul_decay: f64,
        target_skew: f64,
    ) -> Self {
        Self {
            weight: initial_weight.clamp(min_weight, max_weight),
            min_weight,
            max_weight,
            add_step: add_step.max(0.0),
            mul_decay: mul_decay.clamp(0.1, 1.0),
            target_skew: target_skew.max(1.0),
        }
    }

    /// Current recommended `load_weight`.
    pub fn weight(&self) -> f64 {
        self.weight
    }

    /// Adjust `load_weight`: additively increase when skew exceeds `target_skew`,
    /// multiplicatively decay toward locality otherwise.
    pub fn update(&mut self, observed_skew: f64) -> f64 {
        if observed_skew > self.target_skew {
            self.weight = (self.weight + self.add_step).min(self.max_weight);
        } else {
            self.weight = (self.weight * self.mul_decay).max(self.min_weight);
        }
        self.weight
    }
}

/// UCB1 bandit for choosing among discrete routing parameter arms (e.g. `seed_fraction`).
#[derive(Debug, Clone)]
pub struct Ucb1 {
    pulls: Vec<u64>,
    rewards: Vec<f64>,
    total_pulls: u64,
    exploration: f64,
}

impl Ucb1 {
    /// Create a bandit with `num_arms` arms (must be positive).
    pub fn new(num_arms: usize) -> Self {
        assert!(num_arms > 0, "num_arms must be positive");
        Self {
            pulls: vec![0; num_arms],
            rewards: vec![0.0; num_arms],
            total_pulls: 0,
            exploration: 2.0f64.sqrt(),
        }
    }

    /// Select the next arm to pull (pulls each unvisited arm once first).
    pub fn select_arm(&self) -> usize {
        if let Some(unpulled) = self.pulls.iter().position(|&c| c == 0) {
            return unpulled;
        }
        let log_t = (self.total_pulls as f64).ln();
        let mut best_arm = 0;
        let mut best_score = f64::NEG_INFINITY;
        for (i, (&pulls, &reward)) in self.pulls.iter().zip(&self.rewards).enumerate() {
            let n = pulls as f64;
            let mean = reward / n;
            let bonus = self.exploration * (log_t / n).sqrt();
            let score = mean + bonus;
            if score > best_score {
                best_score = score;
                best_arm = i;
            }
        }
        best_arm
    }

    /// Record an observed reward for `arm`.
    pub fn update(&mut self, arm: usize, reward: f64) {
        self.pulls[arm] += 1;
        self.rewards[arm] += reward;
        self.total_pulls += 1;
    }

    /// Number of times `arm` has been pulled.
    pub fn pulls(&self, arm: usize) -> u64 {
        self.pulls[arm]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aimd_increases_on_skew_and_decays_when_balanced() {
        let mut ctrl = AimdLoadWeight::new(0.5, 0.1, 2.0, 0.25, 0.5, 1.5);
        assert!((ctrl.update(2.2) - 0.75).abs() < 1e-9);
        assert!((ctrl.update(1.1) - 0.375).abs() < 1e-9);
        assert!((ctrl.update(1.0) - 0.1875).abs() < 1e-9);
        assert!((ctrl.update(1.0) - 0.1).abs() < 1e-9);
    }

    #[test]
    fn ucb1_explores_all_arms_then_favors_best() {
        let mut b = Ucb1::new(3);
        for expected in 0..3 {
            let arm = b.select_arm();
            assert_eq!(arm, expected);
            let reward = if arm == 2 { 1.0 } else { 0.0 };
            b.update(arm, reward);
        }
        for _ in 0..30 {
            let arm = b.select_arm();
            let reward = if arm == 2 { 1.0 } else { 0.0 };
            b.update(arm, reward);
        }
        assert!(b.pulls(2) > b.pulls(0));
        assert!(b.pulls(2) > b.pulls(1));
    }
}
