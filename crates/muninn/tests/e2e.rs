use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use muninn::config::{Config, MonitorSection, PrefixSection, ScoringSection, WorkerConfig};
use muninn::server::{AppState, app, build_state};
use muninn_core::policy::PolicyKind;
use muninn_mock::{MockConfig, MockHandle, spawn as spawn_mock};
use reqwest::StatusCode;
use serde_json::json;
use tokio::net::TcpListener;
use tokio::task::JoinHandle;

struct TestCluster {
    url: String,
    state: Arc<AppState>,
    mocks: Vec<MockHandle>,
    server_task: JoinHandle<()>,
    monitor_task: JoinHandle<()>,
}

impl Drop for TestCluster {
    fn drop(&mut self) {
        self.server_task.abort();
        self.monitor_task.abort();
    }
}

async fn spawn_cluster(
    num_mocks: usize,
    policy: PolicyKind,
    decode_tokens: usize,
    decode_ms_per_token: u64,
) -> TestCluster {
    let mut mocks = Vec::with_capacity(num_mocks);
    let mut workers = Vec::with_capacity(num_mocks);
    for i in 0..num_mocks {
        let mock = spawn_mock(MockConfig {
            name: format!("mock-{i}"),
            chunk_bytes: 32,
            cache_capacity: 1024,
            max_running: 8,
            prefill_ms_per_chunk: 0,
            decode_tokens,
            decode_ms_per_token,
            start_healthy: true,
        })
        .await
        .unwrap();
        workers.push(WorkerConfig {
            url: mock.url(),
            capacity: 8,
        });
        mocks.push(mock);
    }

    let cfg = Config {
        listen: "127.0.0.1:0".into(),
        policy,
        request_timeout_ms: 0,
        workers,
        scoring: ScoringSection::default(),
        prefix: PrefixSection {
            chunk_bytes: 32,
            index_capacity: 1024,
        },
        monitor: MonitorSection {
            interval_ms: 50,
            timeout_ms: 200,
            unhealthy_threshold: 1,
            healthy_threshold: 1,
        },
    };

    let state = build_state(&cfg).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());

    let monitor_task = muninn::monitor::spawn(
        state.pool.clone(),
        state.client.clone(),
        Duration::from_millis(cfg.monitor.interval_ms),
        Duration::from_millis(cfg.monitor.timeout_ms),
    );
    let router = app(Arc::clone(&state));
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    TestCluster {
        url,
        state,
        mocks,
        server_task,
        monitor_task,
    }
}

async fn wait_until(timeout: Duration, mut cond: impl FnMut() -> bool) -> bool {
    let deadline = tokio::time::Instant::now() + timeout;
    while tokio::time::Instant::now() < deadline {
        if cond() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    cond()
}

#[tokio::test]
async fn non_stream_request_succeeds_with_worker_header() {
    let cluster = spawn_cluster(2, PolicyKind::PrefixAware, 2, 0).await;
    let client = reqwest::Client::new();

    let resp = client
        .post(format!("{}/v1/chat/completions", cluster.url))
        .json(&json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(resp.headers().get("x-muninn-worker").is_some());
}

#[tokio::test]
async fn stream_request_ends_with_done_and_releases_in_flight() {
    let cluster = spawn_cluster(2, PolicyKind::PrefixAware, 4, 5).await;
    let client = reqwest::Client::new();

    let resp = client
        .post(format!("{}/v1/chat/completions", cluster.url))
        .json(&json!({
            "model": "test",
            "stream": true,
            "messages": [{"role": "user", "content": "stream please"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let text = resp.text().await.unwrap();
    assert!(text.ends_with("data: [DONE]\n\n"), "body: {text}");

    let released = wait_until(Duration::from_secs(2), || {
        cluster.state.pool.snapshot().iter().all(|w| w.in_flight == 0)
    })
    .await;
    assert!(released, "in_flight did not return to 0");
}

#[tokio::test]
async fn mid_stream_disconnect_releases_in_flight() {
    let cluster = spawn_cluster(1, PolicyKind::PrefixAware, 100, 30).await;
    let client = reqwest::Client::new();

    let mut resp = client
        .post(format!("{}/v1/chat/completions", cluster.url))
        .json(&json!({
            "model": "test",
            "stream": true,
            "messages": [{"role": "user", "content": "long stream"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    // Read one chunk, then drop the response to simulate client disconnect.
    let _ = resp.chunk().await.unwrap();
    drop(resp);

    let released = wait_until(Duration::from_secs(2), || {
        cluster.state.pool.snapshot().iter().all(|w| w.in_flight == 0)
    })
    .await;
    assert!(released, "in_flight stayed stuck after client disconnect");
}

async fn send_and_worker(client: &reqwest::Client, url: &str, sys: &str, i: usize) -> String {
    let resp = client
        .post(format!("{url}/v1/chat/completions"))
        .json(&json!({
            "model": "test",
            "messages": [
                {"role": "system", "content": sys},
                {"role": "user", "content": format!("q{i}")}
            ]
        }))
        .send()
        .await
        .unwrap();
    let w = resp
        .headers()
        .get("x-muninn-worker")
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    let _ = resp.bytes().await.unwrap();
    w
}

#[tokio::test]
async fn prefix_aware_sticks_while_round_robin_spreads() {
    let sys = "You are a helpful assistant with a long shared system prompt. ".repeat(5);
    let client = reqwest::Client::new();

    let pa = spawn_cluster(3, PolicyKind::PrefixAware, 1, 0).await;
    let mut pa_workers = HashSet::new();
    for i in 0..6 {
        pa_workers.insert(send_and_worker(&client, &pa.url, &sys, i).await);
    }
    assert_eq!(pa_workers.len(), 1);

    let rr = spawn_cluster(3, PolicyKind::RoundRobin, 1, 0).await;
    let mut rr_workers = HashSet::new();
    for i in 0..6 {
        rr_workers.insert(send_and_worker(&client, &rr.url, &sys, i).await);
    }
    assert_eq!(rr_workers.len(), 3);
}

#[tokio::test]
async fn unhealthy_mock_is_avoided_after_monitor_tick() {
    let cluster = spawn_cluster(2, PolicyKind::RoundRobin, 1, 0).await;
    cluster.mocks[0].set_healthy(false);

    let detected = wait_until(Duration::from_secs(2), || {
        !cluster.state.pool.snapshot()[0].healthy
    })
    .await;
    assert!(detected, "monitor did not mark mock 0 unhealthy");

    let client = reqwest::Client::new();
    for _ in 0..4 {
        let resp = client
            .post(format!("{}/v1/chat/completions", cluster.url))
            .json(&json!({
                "model": "test",
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get("x-muninn-worker")
                .unwrap()
                .to_str()
                .unwrap(),
            "1"
        );
    }
}

#[tokio::test]
async fn failover_succeeds_when_worker_is_dropped() {
    let mut cluster = spawn_cluster(2, PolicyKind::RoundRobin, 1, 0).await;
    // Pause monitor so the router discovers the dead port during forwarding.
    cluster.monitor_task.abort();
    let dead = cluster.mocks.remove(0);
    drop(dead);

    let client = reqwest::Client::new();
    let resp = client
        .post(format!("{}/v1/chat/completions", cluster.url))
        .json(&json!({
            "model": "test",
            "messages": [{"role": "user", "content": "failover test"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get("x-muninn-worker")
            .unwrap()
            .to_str()
            .unwrap(),
        "1"
    );

    let metrics = client
        .get(format!("{}/metrics", cluster.url))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(metrics.contains("muninn_failovers_total 1"), "metrics:\n{metrics}");
}

#[tokio::test]
async fn invalid_json_400_all_unhealthy_503_and_metrics_healthz() {
    let cluster = spawn_cluster(1, PolicyKind::RoundRobin, 1, 0).await;
    let client = reqwest::Client::new();

    let h_ok = client
        .get(format!("{}/healthz", cluster.url))
        .send()
        .await
        .unwrap();
    assert_eq!(h_ok.status(), StatusCode::OK);

    let bad = client
        .post(format!("{}/v1/chat/completions", cluster.url))
        .body("{not valid json")
        .send()
        .await
        .unwrap();
    assert_eq!(bad.status(), StatusCode::BAD_REQUEST);

    cluster.mocks[0].set_healthy(false);
    let down = wait_until(Duration::from_secs(2), || {
        !cluster.state.pool.snapshot()[0].healthy
    })
    .await;
    assert!(down);

    let h_down = client
        .get(format!("{}/healthz", cluster.url))
        .send()
        .await
        .unwrap();
    assert_eq!(h_down.status(), StatusCode::SERVICE_UNAVAILABLE);

    let rej = client
        .post(format!("{}/v1/chat/completions", cluster.url))
        .json(&json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(rej.status(), StatusCode::SERVICE_UNAVAILABLE);

    let metrics = client
        .get(format!("{}/metrics", cluster.url))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(metrics.contains("muninn_no_healthy_workers_total 1"));
    assert!(metrics.contains("muninn_requests_total") || metrics.contains("muninn_in_flight"));
}

#[tokio::test]
async fn models_passthrough_and_request_timeout_returns_504() {
    let cluster = spawn_cluster(1, PolicyKind::RoundRobin, 5, 40).await;
    let client = reqwest::Client::new();

    let models_resp = client
        .get(format!("{}/v1/models", cluster.url))
        .send()
        .await
        .unwrap();
    assert_eq!(models_resp.status(), StatusCode::OK);
    let body: serde_json::Value = models_resp.json().await.unwrap();
    assert_eq!(body["object"], "list");
    assert_eq!(body["data"][0]["id"], "mock");

    // Spin up a tight-timeout proxy pointing at the same slow mock.
    let timeout_cfg = Config {
        listen: "127.0.0.1:0".into(),
        policy: PolicyKind::RoundRobin,
        request_timeout_ms: 25,
        workers: vec![WorkerConfig {
            url: cluster.mocks[0].url(),
            capacity: 8,
        }],
        scoring: ScoringSection::default(),
        prefix: PrefixSection::default(),
        monitor: MonitorSection::default(),
    };
    let timeout_state = build_state(&timeout_cfg).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let timeout_url = format!("http://{}", listener.local_addr().unwrap());
    let task = tokio::spawn(async move {
        let _ = axum::serve(listener, app(timeout_state)).await;
    });

    let slow = client
        .post(format!("{timeout_url}/v1/chat/completions"))
        .json(&json!({
            "model": "test",
            "messages": [{"role": "user", "content": "slow request"}]
        }))
        .send()
        .await
        .unwrap();
    task.abort();
    assert_eq!(slow.status(), StatusCode::GATEWAY_TIMEOUT);
}
