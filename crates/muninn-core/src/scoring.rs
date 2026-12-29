#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScoringConfig {
    pub overlap_weight: f64,
    pub load_weight: f64,
    /// Fraction of requests `[0.0, 1.0]` deliberately steered to a colder worker to warm its cache.
    pub seed_fraction: f64,
}

impl Default for ScoringConfig {
    fn default() -> Self {
        Self {
            overlap_weight: 1.0,
            load_weight: 0.5,
            seed_fraction: 0.0,
        }
    }
}

/// `overlap_chunks` of `total_chunks` matched in this worker's cache; `load` is `WorkerState::load()`.
/// A request with zero chunks has zero overlap (never produce NaN).
pub fn score(overlap_chunks: usize, total_chunks: usize, load: f64, cfg: &ScoringConfig) -> f64 {
    let overlap = if total_chunks == 0 {
        0.0
    } else {
        overlap_chunks as f64 / total_chunks as f64
    };
    cfg.overlap_weight * overlap - cfg.load_weight * load
}

#[cfg(test)]
mod tests {
    use super::*;

    const CFG: ScoringConfig = ScoringConfig {
        overlap_weight: 1.0,
        load_weight: 0.5,
        seed_fraction: 0.0,
    };

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn an_empty_request_has_no_overlap_and_no_nan() {
        let s = score(0, 0, 0.0, &CFG);
        assert!(!s.is_nan());
        assert!(approx(s, 0.0));
    }

    #[test]
    fn full_overlap_on_an_idle_worker() {
        assert!(approx(score(10, 10, 0.0, &CFG), 1.0));
    }

    #[test]
    fn half_overlap() {
        assert!(approx(score(5, 10, 0.0, &CFG), 0.5));
    }

    #[test]
    fn load_is_a_penalty() {
        assert!(approx(score(0, 10, 1.0, &CFG), -0.5));
    }

    #[test]
    fn a_badly_overloaded_warm_worker_loses_to_a_cold_idle_one() {
        assert!(score(10, 10, 4.0, &CFG) < score(0, 10, 0.0, &CFG));
    }

    #[test]
    fn more_overlap_scores_higher_at_equal_load() {
        assert!(score(8, 10, 0.2, &CFG) > score(2, 10, 0.2, &CFG));
    }
}
