//! Instance-owned Prometheus metrics registry for `muninn`.

use muninn_core::worker::WorkerState;
use prometheus::{
    Encoder, Histogram, HistogramOpts, IntCounter, IntCounterVec, IntGaugeVec, Opts, Registry,
    TextEncoder,
};

/// Prometheus metrics with no global state so tests can construct isolated instances.
pub struct Metrics {
    registry: Registry,
    requests_total: IntCounterVec,
    failovers_total: IntCounter,
    no_healthy_workers_total: IntCounter,
    spilled_total: IntCounter,
    seeded_total: IntCounter,
    route_seconds: Histogram,
    in_flight: IntGaugeVec,
    worker_healthy: IntGaugeVec,
}

impl Default for Metrics {
    fn default() -> Self {
        Self::new()
    }
}

impl Metrics {
    /// Create a fresh metrics registry and register all Muninn series.
    pub fn new() -> Self {
        let registry = Registry::new();

        let requests_total = IntCounterVec::new(
            Opts::new("muninn_requests_total", "Total forwarded requests"),
            &["worker", "status"],
        )
        .expect("valid counter vec");
        let failovers_total = IntCounter::new(
            "muninn_failovers_total",
            "Total failovers after worker connect errors",
        )
        .expect("valid counter");
        let no_healthy_workers_total = IntCounter::new(
            "muninn_no_healthy_workers_total",
            "Requests rejected because no worker was healthy",
        )
        .expect("valid counter");
        let spilled_total = IntCounter::new(
            "muninn_spilled_total",
            "Requests spilled off a warmer worker due to load",
        )
        .expect("valid counter");
        let seeded_total = IntCounter::new(
            "muninn_seeded_total",
            "Requests steered to a colder worker to seed its cache",
        )
        .expect("valid counter");
        let route_seconds = Histogram::with_opts(
            HistogramOpts::new(
                "muninn_route_seconds",
                "Latency of routing decisions inside Pool::route",
            )
            .buckets(vec![
                0.000_005, 0.000_01, 0.000_025, 0.000_05, 0.000_1, 0.000_25, 0.000_5, 0.001,
                0.005, 0.01,
            ]),
        )
        .expect("valid histogram");
        let in_flight = IntGaugeVec::new(
            Opts::new("muninn_in_flight", "In-flight requests tracked per worker"),
            &["worker"],
        )
        .expect("valid gauge vec");
        let worker_healthy = IntGaugeVec::new(
            Opts::new("muninn_worker_healthy", "Worker health flag (1 or 0)"),
            &["worker"],
        )
        .expect("valid gauge vec");

        registry
            .register(Box::new(requests_total.clone()))
            .expect("register requests_total");
        registry
            .register(Box::new(failovers_total.clone()))
            .expect("register failovers_total");
        registry
            .register(Box::new(no_healthy_workers_total.clone()))
            .expect("register no_healthy_workers_total");
        registry
            .register(Box::new(spilled_total.clone()))
            .expect("register spilled_total");
        registry
            .register(Box::new(seeded_total.clone()))
            .expect("register seeded_total");
        registry
            .register(Box::new(route_seconds.clone()))
            .expect("register route_seconds");
        registry
            .register(Box::new(in_flight.clone()))
            .expect("register in_flight");
        registry
            .register(Box::new(worker_healthy.clone()))
            .expect("register worker_healthy");

        Self {
            registry,
            requests_total,
            failovers_total,
            no_healthy_workers_total,
            spilled_total,
            seeded_total,
            route_seconds,
            in_flight,
            worker_healthy,
        }
    }

    pub fn record_request(&self, worker_id: u32, status: u16) {
        self.requests_total
            .with_label_values(&[&worker_id.to_string(), &status.to_string()])
            .inc();
    }

    pub fn record_failover(&self) {
        self.failovers_total.inc();
    }

    pub fn record_no_healthy(&self) {
        self.no_healthy_workers_total.inc();
    }

    pub fn record_spilled(&self) {
        self.spilled_total.inc();
    }

    pub fn record_seeded(&self) {
        self.seeded_total.inc();
    }

    pub fn observe_route_seconds(&self, secs: f64) {
        self.route_seconds.observe(secs);
    }

    /// Update per-worker gauges from `snapshot` and render Prometheus text format.
    pub fn render(&self, snapshot: &[WorkerState]) -> String {
        for w in snapshot {
            let label = w.id.0.to_string();
            self.in_flight
                .with_label_values(&[&label])
                .set(i64::from(w.in_flight));
            self.worker_healthy
                .with_label_values(&[&label])
                .set(i64::from(w.healthy));
        }

        let mut buf = Vec::new();
        let encoder = TextEncoder::new();
        let families = self.registry.gather();
        let _ = encoder.encode(&families, &mut buf);
        String::from_utf8(buf).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use muninn_core::worker::WorkerId;

    #[test]
    fn renders_counters_and_snapshot_gauges() {
        let m = Metrics::new();
        m.record_request(1, 200);
        m.record_failover();
        m.record_no_healthy();
        m.record_spilled();
        m.record_seeded();
        m.observe_route_seconds(0.000_042);

        let mut w0 = WorkerState::new(WorkerId(0), 8);
        w0.in_flight = 3;
        let mut w1 = WorkerState::new(WorkerId(1), 8);
        w1.healthy = false;

        let out = m.render(&[w0, w1]);
        assert!(out.contains("muninn_requests_total{status=\"200\",worker=\"1\"} 1"));
        assert!(out.contains("muninn_failovers_total 1"));
        assert!(out.contains("muninn_no_healthy_workers_total 1"));
        assert!(out.contains("muninn_spilled_total 1"));
        assert!(out.contains("muninn_seeded_total 1"));
        assert!(out.contains("muninn_route_seconds_count 1"));
        assert!(out.contains("muninn_in_flight{worker=\"0\"} 3"));
        assert!(out.contains("muninn_worker_healthy{worker=\"1\"} 0"));
    }
}
