use std::time::Duration;

use muninn_mock::{MockConfig, MockStats, spawn};
use reqwest::StatusCode;
use serde_json::json;

fn fast_cfg(name: &str) -> MockConfig {
    MockConfig {
        name: name.into(),
        chunk_bytes: 32,
        cache_capacity: 1024,
        max_running: 4,
        prefill_ms_per_chunk: 0,
        decode_tokens: 3,
        decode_ms_per_token: 0,
        start_healthy: true,
    }
}

#[tokio::test]
async fn non_stream_chat_and_completion_return_mock_headers() {
    let mock = spawn(fast_cfg("w-alpha")).await.unwrap();
    let client = reqwest::Client::new();

    let chat_resp = client
        .post(format!("{}/v1/chat/completions", mock.url()))
        .json(&json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hello world"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(chat_resp.status(), StatusCode::OK);
    assert_eq!(
        chat_resp
            .headers()
            .get("x-mock-worker")
            .unwrap()
            .to_str()
            .unwrap(),
        "w-alpha"
    );
    let body: serde_json::Value = chat_resp.json().await.unwrap();
    assert_eq!(body["object"], "chat.completion");

    let cmpl_resp = client
        .post(format!("{}/v1/completions", mock.url()))
        .json(&json!({ "model": "test", "prompt": "hi there" }))
        .send()
        .await
        .unwrap();
    assert_eq!(cmpl_resp.status(), StatusCode::OK);
    let cmpl_body: serde_json::Value = cmpl_resp.json().await.unwrap();
    assert_eq!(cmpl_body["object"], "text_completion");
}

#[tokio::test]
async fn streaming_response_ends_with_done_marker() {
    let mock = spawn(fast_cfg("w-stream")).await.unwrap();
    let client = reqwest::Client::new();

    let resp = client
        .post(format!("{}/v1/chat/completions", mock.url()))
        .json(&json!({
            "model": "test",
            "stream": true,
            "messages": [{"role": "user", "content": "stream me"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let text = resp.text().await.unwrap();
    assert!(text.contains("chat.completion.chunk"), "body: {text}");
    assert!(text.ends_with("data: [DONE]\n\n"), "body: {text}");
    assert_eq!(mock.running(), 0);
}

#[tokio::test]
async fn repeated_prefix_records_cache_hits_and_stats() {
    let mock = spawn(fast_cfg("w-cache")).await.unwrap();
    let client = reqwest::Client::new();
    let sys = "Shared system instructions for caching. ".repeat(5);

    let first = client
        .post(format!("{}/v1/chat/completions", mock.url()))
        .json(&json!({
            "model": "test",
            "messages": [
                {"role": "system", "content": sys},
                {"role": "user", "content": "question one"}
            ]
        }))
        .send()
        .await
        .unwrap();
    let first_cached: usize = first
        .headers()
        .get("x-mock-cached-chunks")
        .unwrap()
        .to_str()
        .unwrap()
        .parse()
        .unwrap();
    assert_eq!(first_cached, 0);

    let second = client
        .post(format!("{}/v1/chat/completions", mock.url()))
        .json(&json!({
            "model": "test",
            "messages": [
                {"role": "system", "content": sys},
                {"role": "user", "content": "question two"}
            ]
        }))
        .send()
        .await
        .unwrap();
    let second_cached: usize = second
        .headers()
        .get("x-mock-cached-chunks")
        .unwrap()
        .to_str()
        .unwrap()
        .parse()
        .unwrap();
    assert!(second_cached > 0);

    let stats: MockStats = client
        .get(format!("{}/stats", mock.url()))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(stats.requests, 2);
    assert!(stats.chunk_queries > 0);
    assert_eq!(stats.chunk_hits, second_cached as u64);
    assert_eq!(stats, mock.stats());
}

#[tokio::test]
async fn health_toggle_and_admin_endpoints_work() {
    let mock = spawn(fast_cfg("w-health")).await.unwrap();
    let client = reqwest::Client::new();

    let h1 = client
        .get(format!("{}/health", mock.url()))
        .send()
        .await
        .unwrap();
    assert_eq!(h1.status(), StatusCode::OK);

    let _ = client
        .post(format!("{}/admin/health/down", mock.url()))
        .send()
        .await
        .unwrap();
    let h2 = client
        .get(format!("{}/health", mock.url()))
        .send()
        .await
        .unwrap();
    assert_eq!(h2.status(), StatusCode::SERVICE_UNAVAILABLE);

    let _ = client
        .post(format!("{}/admin/health/up", mock.url()))
        .send()
        .await
        .unwrap();
    let h3 = client
        .get(format!("{}/health", mock.url()))
        .send()
        .await
        .unwrap();
    assert_eq!(h3.status(), StatusCode::OK);

    mock.set_healthy(false);
    let h4 = client
        .get(format!("{}/health", mock.url()))
        .send()
        .await
        .unwrap();
    assert_eq!(h4.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn concurrency_limit_exposes_waiting_and_returns_to_zero() {
    let mut cfg = fast_cfg("w-queue");
    cfg.max_running = 1;
    cfg.decode_tokens = 3;
    cfg.decode_ms_per_token = 40;

    let mock = spawn(cfg).await.unwrap();
    let client = reqwest::Client::new();
    let url = format!("{}/v1/chat/completions", mock.url());

    let mut handles = Vec::new();
    for i in 0..3 {
        let c = client.clone();
        let u = url.clone();
        handles.push(tokio::spawn(async move {
            c.post(u)
                .json(&json!({
                    "model": "test",
                    "messages": [{"role": "user", "content": format!("req {i}")}]
                }))
                .send()
                .await
                .unwrap()
                .status()
        }));
    }

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    let mut saw_waiting = false;
    while tokio::time::Instant::now() < deadline {
        if mock.waiting() >= 1 {
            saw_waiting = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(saw_waiting, "expected at least one queued request");

    let metrics = client
        .get(format!("{}/metrics", mock.url()))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(metrics.contains("vllm:num_requests_running"));
    assert!(metrics.contains("vllm:num_requests_waiting"));
    assert!(metrics.contains("vllm:prefix_cache_queries_total"));
    assert!(metrics.contains("vllm:prefix_cache_hits_total"));

    for h in handles {
        assert_eq!(h.await.unwrap(), StatusCode::OK);
    }
    assert_eq!(mock.running(), 0);
    assert_eq!(mock.waiting(), 0);
}
