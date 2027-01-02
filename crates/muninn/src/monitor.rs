//! Background worker health checks (with hysteresis) and Prometheus `/metrics` scraping.

use std::collections::HashMap;
use std::time::Duration;

use futures_util::future::join_all;
use muninn_core::worker::WorkerId;
use tokio::task::JoinHandle;
use tracing::debug;

use crate::pool::Pool;

const WAITING_METRIC: &str = "vllm:num_requests_waiting";

/// Tracks consecutive probe outcomes per worker so transient blips do not flip health.
#[derive(Debug, Default)]
pub struct HealthTracker {
    streaks: HashMap<WorkerId, (u32, u32)>,
}

impl HealthTracker {
    /// Update streak for `id` and return the resulting desired health flag.
    pub fn record(
        &mut self,
        id: WorkerId,
        ok: bool,
        currently_healthy: bool,
        unhealthy_threshold: u32,
        healthy_threshold: u32,
    ) -> bool {
        let entry = self.streaks.entry(id).or_insert((0, 0));
        if ok {
            entry.0 = entry.0.saturating_add(1);
            entry.1 = 0;
            if !currently_healthy && entry.0 >= healthy_threshold.max(1) {
                true
            } else {
                currently_healthy
            }
        } else {
            entry.0 = 0;
            entry.1 = entry.1.saturating_add(1);
            if currently_healthy && entry.1 >= unhealthy_threshold.max(1) {
                false
            } else {
                currently_healthy
            }
        }
    }
}

/// Result of probing one worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProbeResult {
    pub id: WorkerId,
    pub ok: bool,
    pub waiting: u32,
}

/// Extract a Prometheus metric value by exact name, summing across all label sets.
pub fn metric_value(text: &str, name: &str) -> Option<f64> {
    let mut total = 0.0f64;
    let mut found = false;

    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some(rest) = line.strip_prefix(name) else {
            continue;
        };
        let Some(first) = rest.chars().next() else {
            continue;
        };
        if first != '{' && !first.is_whitespace() {
            continue;
        }

        // Value is the first whitespace-separated token after optional `{labels}`.
        let after_labels = if first == '{' {
            let Some(close) = rest.find('}') else {
                continue;
            };
            &rest[(close + 1)..]
        } else {
            rest
        };

        let Some(val_str) = after_labels.split_whitespace().next() else {
            continue;
        };
        if let Ok(val) = val_str.parse::<f64>() {
            total += val;
            found = true;
        }
    }

    found.then_some(total)
}

/// Probe one worker's `/health`, and if healthy, scrape `/metrics` for waiting queue depth.
pub async fn probe(client: &reqwest::Client, base_url: &str, timeout: Duration) -> (bool, u32) {
    let base = base_url.trim_end_matches('/');
    let health_ok = client
        .get(format!("{base}/health"))
        .timeout(timeout)
        .send()
        .await
        .is_ok_and(|r| r.status().is_success());

    if !health_ok {
        return (false, 0);
    }

    let waiting = match client
        .get(format!("{base}/metrics"))
        .timeout(timeout)
        .send()
        .await
    {
        Ok(resp) if resp.status().is_success() => resp
            .text()
            .await
            .ok()
            .and_then(|body| metric_value(&body, WAITING_METRIC))
            .map(|v| v.max(0.0).round() as u32)
            .unwrap_or(0),
        _ => 0,
    };

    (true, waiting)
}

/// Probe all workers in parallel and apply health updates using hysteresis thresholds.
pub async fn probe_all_with_tracker(
    pool: &Pool,
    client: &reqwest::Client,
    timeout: Duration,
    tracker: &mut HealthTracker,
    unhealthy_threshold: u32,
    healthy_threshold: u32,
) {
    let snapshot: HashMap<WorkerId, bool> =
        pool.snapshot().into_iter().map(|w| (w.id, w.healthy)).collect();
    let targets: Vec<(WorkerId, String)> = pool
        .worker_ids()
        .into_iter()
        .filter_map(|id| pool.url(id).map(|u| (id, u.to_string())))
        .collect();

    let futs = targets.into_iter().map(|(id, url)| async move {
        let (ok, waiting) = probe(client, &url, timeout).await;
        ProbeResult { id, ok, waiting }
    });

    for res in join_all(futs).await {
        let currently_healthy = snapshot.get(&res.id).copied().unwrap_or(true);
        let new_healthy = tracker.record(
            res.id,
            res.ok,
            currently_healthy,
            unhealthy_threshold,
            healthy_threshold,
        );
        debug!(
            worker = res.id.0,
            probe_ok = res.ok,
            healthy = new_healthy,
            waiting = res.waiting,
            "probed worker"
        );
        pool.set_healthy(res.id, new_healthy);
        pool.set_waiting(res.id, res.waiting);
    }
}

/// Probe all workers in parallel with immediate transitions (thresholds = 1).
pub async fn probe_all(pool: &Pool, client: &reqwest::Client, timeout: Duration) {
    let mut tracker = HealthTracker::default();
    probe_all_with_tracker(pool, client, timeout, &mut tracker, 1, 1).await;
}

/// Spawn a background task probing all workers every `interval` (thresholds = 1).
pub fn spawn(
    pool: Pool,
    client: reqwest::Client,
    interval: Duration,
    timeout: Duration,
) -> JoinHandle<()> {
    spawn_with_hysteresis(pool, client, interval, timeout, 1, 1)
}

/// Spawn a background task probing all workers with configurable health hysteresis.
pub fn spawn_with_hysteresis(
    pool: Pool,
    client: reqwest::Client,
    interval: Duration,
    timeout: Duration,
    unhealthy_threshold: u32,
    healthy_threshold: u32,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut tracker = HealthTracker::default();
        let mut ticker = tokio::time::interval(interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            ticker.tick().await;
            probe_all_with_tracker(
                &pool,
                &client,
                timeout,
                &mut tracker,
                unhealthy_threshold,
                healthy_threshold,
            )
            .await;
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_prometheus_text_with_comments_labels_and_exact_names() {
        let text = "\
# HELP vllm:num_requests_waiting Number of waiting requests
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting_by_reason{reason=\"oom\"} 99
vllm:num_requests_waiting{model_name=\"a\"} 2.0
vllm:num_requests_waiting{model_name=\"b\"} 3.5
";
        assert_eq!(metric_value(text, WAITING_METRIC), Some(5.5));
        assert_eq!(metric_value(text, "vllm:missing_metric"), None);
    }

    #[test]
    fn parses_unlabeled_gauge() {
        let text = "vllm:num_requests_waiting 4\n";
        assert_eq!(metric_value(text, WAITING_METRIC), Some(4.0));
    }

    #[test]
    fn health_tracker_enforces_hysteresis_thresholds() {
        let mut tracker = HealthTracker::default();
        let id = WorkerId(0);

        // Requires 3 consecutive failures to go down.
        assert!(tracker.record(id, false, true, 3, 2));
        assert!(tracker.record(id, false, true, 3, 2));
        // A success resets the failure streak.
        assert!(tracker.record(id, true, true, 3, 2));
        assert!(tracker.record(id, false, true, 3, 2));
        assert!(tracker.record(id, false, true, 3, 2));
        assert!(!tracker.record(id, false, true, 3, 2));

        // Requires 2 consecutive successes to recover.
        assert!(!tracker.record(id, true, false, 3, 2));
        assert!(tracker.record(id, true, false, 3, 2));
    }
}
