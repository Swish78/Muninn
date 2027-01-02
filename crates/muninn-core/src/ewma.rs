//! Finagle/Linkerd-style Peak-EWMA latency-aware load estimator.

/// Tracks latency per worker: spikes raise cost immediately, quiet periods decay exponentially.
#[derive(Debug, Clone, Copy)]
pub struct PeakEwma {
    tau_ms: f64,
    cost_us: f64,
    last_ms: u64,
    initialized: bool,
}

impl PeakEwma {
    /// Create a new tracker with decay time constant `tau_ms` (must be positive).
    pub fn new(tau_ms: f64) -> Self {
        Self {
            tau_ms: tau_ms.max(1.0),
            cost_us: 0.0,
            last_ms: 0,
            initialized: false,
        }
    }

    /// Record one completed request latency (`latency_us`) observed at `now_ms`.
    pub fn observe(&mut self, latency_us: f64, now_ms: u64) {
        let sample = latency_us.max(0.0);
        if !self.initialized {
            self.cost_us = sample;
            self.last_ms = now_ms;
            self.initialized = true;
            return;
        }
        if sample >= self.cost_us {
            // Peak behavior: immediately jump up on latency spikes.
            self.cost_us = sample;
        } else {
            let dt = now_ms.saturating_sub(self.last_ms) as f64;
            let weight = (-dt / self.tau_ms).exp();
            self.cost_us = self.cost_us * weight + sample * (1.0 - weight);
        }
        self.last_ms = now_ms.max(self.last_ms);
    }

    /// Current exponentially decayed latency estimate at `now_ms`.
    pub fn decayed_cost(&self, now_ms: u64) -> f64 {
        if !self.initialized {
            return 0.0;
        }
        let dt = now_ms.saturating_sub(self.last_ms) as f64;
        self.cost_us * (-dt / self.tau_ms).exp()
    }

    /// Convert latency estimate and active request count into a normalized load penalty.
    /// Falls back cleanly to `in_flight / capacity` when no latency history exists yet.
    pub fn weighted_load(
        &self,
        in_flight: u32,
        now_ms: u64,
        baseline_us: f64,
        capacity: u32,
    ) -> f64 {
        let base_load = in_flight as f64 / capacity.max(1) as f64;
        let factor = (self.decayed_cost(now_ms) / baseline_us.max(1.0)).max(1.0);
        base_load * factor
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spikes_jump_immediately_and_decay_downward() {
        let mut e = PeakEwma::new(1000.0);
        e.observe(100.0, 0);
        assert!((e.decayed_cost(0) - 100.0).abs() < 1e-6);

        // Spike jumps straight to 1000 without lagging behind.
        e.observe(1000.0, 100);
        assert!((e.decayed_cost(100) - 1000.0).abs() < 1e-6);

        // Lower observation decays cost downward smoothly.
        e.observe(100.0, 1100);
        let after = e.decayed_cost(1100);
        assert!(after < 1000.0 && after > 100.0);
    }

    #[test]
    fn slow_worker_receives_higher_weighted_load_than_fast_worker() {
        let mut fast = PeakEwma::new(1000.0);
        let mut slow = PeakEwma::new(1000.0);
        fast.observe(100.0, 0);
        slow.observe(400.0, 0);
        assert!(slow.weighted_load(2, 0, 100.0, 8) > fast.weighted_load(2, 0, 100.0, 8));
    }

    #[test]
    fn cold_tracker_matches_plain_load() {
        let e = PeakEwma::new(1000.0);
        assert!((e.weighted_load(4, 0, 100.0, 8) - 0.5).abs() < 1e-9);
    }
}
