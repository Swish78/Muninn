//! Background worker health checks and Prometheus `/metrics` scraping.

use std::time::Duration;

use futures_util::future::join_all;
use muninn_core::worker::WorkerId;
use tokio::task::JoinHandle;
use tracing::debug;

use crate::pool::Pool;

const WAITING_METRIC: &str = "vllm:num_requests_waiting";

/// Result of probing one worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProbeResult {
    pub id: WorkerId,
    pub healthy: bool,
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

/// Probe all workers in parallel and update their health and waiting counts in `pool`.
pub async fn probe_all(pool: &Pool, client: &reqwest::Client, timeout: Duration) {
    let targets: Vec<(WorkerId, String)> = pool
        .worker_ids()
        .into_iter()
        .filter_map(|id| pool.url(id).map(|u| (id, u.to_string())))
        .collect();

    let futs = targets.into_iter().map(|(id, url)| async move {
        let (healthy, waiting) = probe(client, &url, timeout).await;
        ProbeResult {
            id,
            healthy,
            waiting,
        }
    });

    for res in join_all(futs).await {
        debug!(
            worker = res.id.0,
            healthy = res.healthy,
            waiting = res.waiting,
            "probed worker"
        );
        pool.set_healthy(res.id, res.healthy);
        pool.set_waiting(res.id, res.waiting);
    }
}

/// Spawn a background task probing all workers every `interval`.
pub fn spawn(
    pool: Pool,
    client: reqwest::Client,
    interval: Duration,
    timeout: Duration,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            ticker.tick().await;
            probe_all(&pool, &client, timeout).await;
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
}
