use serde::Serialize;
use tabled::Tabled;

#[derive(Debug, Clone, Serialize)]
pub struct WorkerStats {
    pub worker_id: u32,
    pub requests: u64,
    pub hits: u64,
    pub peak_in_flight: u32,
}

impl WorkerStats {
    pub fn new(worker_id: u32) -> Self {
        Self {
            worker_id,
            requests: 0,
            hits: 0,
            peak_in_flight: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SimReport {
    pub policy: String,
    pub requests: u64,
    pub fingerprinted_requests: u64,
    pub hit_requests: u64,
    pub spilled_requests: u64,
    pub seeded_requests: u64,
    pub request_hit_rate: f64,
    pub chunk_hit_rate: f64,
    pub spill_rate: f64,
    pub seed_rate: f64,
    /// `max(worker_requests) / mean(worker_requests)`. 1.0 is perfectly balanced.
    pub load_skew: f64,
    pub max_in_flight: u32,
    pub per_worker: Vec<WorkerStats>,
}

impl SimReport {
    #[allow(clippy::too_many_arguments)]
    pub fn from_counters(
        policy: &str,
        requests: u64,
        fingerprinted_requests: u64,
        hit_requests: u64,
        total_chunks: u64,
        hit_chunks: u64,
        spilled_requests: u64,
        seeded_requests: u64,
        per_worker: Vec<WorkerStats>,
    ) -> Self {
        let ratio = |num: u64, den: u64| {
            if den == 0 {
                0.0
            } else {
                num as f64 / den as f64
            }
        };

        let load_skew = if per_worker.is_empty() || requests == 0 {
            0.0
        } else {
            let max_reqs = per_worker.iter().map(|w| w.requests).max().unwrap_or(0) as f64;
            let mean_reqs = requests as f64 / per_worker.len() as f64;
            max_reqs / mean_reqs
        };

        let max_in_flight = per_worker
            .iter()
            .map(|w| w.peak_in_flight)
            .max()
            .unwrap_or(0);

        Self {
            policy: policy.to_string(),
            requests,
            fingerprinted_requests,
            hit_requests,
            spilled_requests,
            seeded_requests,
            request_hit_rate: ratio(hit_requests, fingerprinted_requests),
            chunk_hit_rate: ratio(hit_chunks, total_chunks),
            spill_rate: ratio(spilled_requests, fingerprinted_requests),
            seed_rate: ratio(seeded_requests, fingerprinted_requests),
            load_skew,
            max_in_flight,
            per_worker,
        }
    }
}

#[derive(Tabled)]
pub struct SummaryRow {
    #[tabled(rename = "Policy")]
    pub policy: String,
    #[tabled(rename = "Requests")]
    pub requests: u64,
    #[tabled(rename = "Req Hit %")]
    pub req_hit_pct: String,
    #[tabled(rename = "Chunk Hit %")]
    pub chunk_hit_pct: String,
    #[tabled(rename = "Spill %")]
    pub spill_pct: String,
    #[tabled(rename = "Seed %")]
    pub seed_pct: String,
    #[tabled(rename = "Load Skew")]
    pub load_skew: String,
    #[tabled(rename = "Peak In-Flight")]
    pub max_in_flight: u32,
}

impl From<&SimReport> for SummaryRow {
    fn from(r: &SimReport) -> Self {
        Self {
            policy: r.policy.clone(),
            requests: r.requests,
            req_hit_pct: format!("{:.1}%", r.request_hit_rate * 100.0),
            chunk_hit_pct: format!("{:.1}%", r.chunk_hit_rate * 100.0),
            spill_pct: format!("{:.1}%", r.spill_rate * 100.0),
            seed_pct: format!("{:.1}%", r.seed_rate * 100.0),
            load_skew: format!("{:.2}x", r.load_skew),
            max_in_flight: r.max_in_flight,
        }
    }
}
