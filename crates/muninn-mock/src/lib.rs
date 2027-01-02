//! Fake vLLM worker with a simulated prefix cache, concurrency queue, SSE streaming,
//! Prometheus `/metrics`, `/health`, and `/stats` for local dev and integration tests.

use std::convert::Infallible;
use std::future::Future;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use axum::Json;
use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderValue, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use bytes::Bytes;
use futures_util::stream;
use muninn_core::fingerprint::fingerprint;
use muninn_core::index::PrefixIndex;
use muninn_core::request::{Message, Request};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio::task::JoinHandle;

/// Configuration for a simulated vLLM worker.
#[derive(Debug, Clone)]
pub struct MockConfig {
    pub name: String,
    /// Chunk size used by the worker's simulated prefix cache.
    /// Defaults to 64 (deliberately different from Muninn's default 128).
    pub chunk_bytes: usize,
    /// Maximum number of chunk nodes held by the worker's prefix cache.
    pub cache_capacity: usize,
    /// Maximum concurrently executing requests; additional requests wait in queue.
    pub max_running: usize,
    /// Simulated prefill delay per *uncached* chunk (ms).
    pub prefill_ms_per_chunk: u64,
    /// Number of tokens emitted per response.
    pub decode_tokens: usize,
    /// Delay per emitted token (ms).
    pub decode_ms_per_token: u64,
    /// Initial health state reported by `GET /health`.
    pub start_healthy: bool,
}

impl Default for MockConfig {
    fn default() -> Self {
        Self {
            name: "mock-0".into(),
            chunk_bytes: 64,
            cache_capacity: 4096,
            max_running: 4,
            prefill_ms_per_chunk: 2,
            decode_tokens: 4,
            decode_ms_per_token: 2,
            start_healthy: true,
        }
    }
}

/// Snapshot of mock worker counters exposed by `GET /stats` and [`MockHandle::stats`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MockStats {
    pub requests: u64,
    pub chunk_queries: u64,
    pub chunk_hits: u64,
}

struct MockState {
    cfg: MockConfig,
    healthy: AtomicBool,
    running: AtomicU64,
    waiting: AtomicU64,
    requests: AtomicU64,
    chunk_queries: AtomicU64,
    chunk_hits: AtomicU64,
    tick: AtomicU64,
    cache: Mutex<PrefixIndex>,
    slots: Arc<Semaphore>,
}

impl MockState {
    fn new(cfg: MockConfig) -> Self {
        let slots = Arc::new(Semaphore::new(cfg.max_running.max(1)));
        let cache = Mutex::new(PrefixIndex::new(cfg.cache_capacity));
        let healthy = AtomicBool::new(cfg.start_healthy);
        Self {
            cfg,
            healthy,
            running: AtomicU64::new(0),
            waiting: AtomicU64::new(0),
            requests: AtomicU64::new(0),
            chunk_queries: AtomicU64::new(0),
            chunk_hits: AtomicU64::new(0),
            tick: AtomicU64::new(0),
            cache,
            slots,
        }
    }

    fn stats(&self) -> MockStats {
        MockStats {
            requests: self.requests.load(Ordering::Relaxed),
            chunk_queries: self.chunk_queries.load(Ordering::Relaxed),
            chunk_hits: self.chunk_hits.load(Ordering::Relaxed),
        }
    }
}

/// RAII guard for the `vllm:num_requests_waiting` gauge.
/// Guarantees the counter drops even if the client disconnects while queued.
struct WaitingGuard(Arc<MockState>);

impl WaitingGuard {
    fn enter(state: Arc<MockState>) -> Self {
        state.waiting.fetch_add(1, Ordering::Relaxed);
        Self(state)
    }
}

impl Drop for WaitingGuard {
    fn drop(&mut self) {
        self.0.waiting.fetch_sub(1, Ordering::Relaxed);
    }
}

/// RAII guard for the `vllm:num_requests_running` gauge and semaphore slot.
/// Held inside the response stream so disconnects mid-stream always release capacity.
struct RunningGuard {
    state: Arc<MockState>,
    _permit: OwnedSemaphorePermit,
}

impl RunningGuard {
    fn enter(state: Arc<MockState>, permit: OwnedSemaphorePermit) -> Self {
        state.running.fetch_add(1, Ordering::Relaxed);
        Self {
            state,
            _permit: permit,
        }
    }
}

impl Drop for RunningGuard {
    fn drop(&mut self) {
        self.state.running.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Handle to a spawned mock worker. Aborts the server task on drop.
pub struct MockHandle {
    addr: SocketAddr,
    state: Arc<MockState>,
    task: JoinHandle<()>,
}

impl MockHandle {
    /// Base HTTP URL of this mock worker (e.g. `http://127.0.0.1:54321`).
    pub fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// Toggle whether `GET /health` returns 200 or 503.
    pub fn set_healthy(&self, healthy: bool) {
        self.state.healthy.store(healthy, Ordering::Relaxed);
    }

    /// Read current request and prefix-cache counters.
    pub fn stats(&self) -> MockStats {
        self.state.stats()
    }

    /// Read current running request count.
    pub fn running(&self) -> u64 {
        self.state.running.load(Ordering::Relaxed)
    }

    /// Read current waiting request count.
    pub fn waiting(&self) -> u64 {
        self.state.waiting.load(Ordering::Relaxed)
    }
}

impl Drop for MockHandle {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn router(state: Arc<MockState>) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(handle_inference))
        .route("/v1/completions", post(handle_inference))
        .route("/v1/models", get(handle_models))
        .route("/health", get(handle_health))
        .route("/admin/health/up", post(handle_health_up))
        .route("/admin/health/down", post(handle_health_down))
        .route("/metrics", get(handle_metrics))
        .route("/stats", get(handle_stats))
        .with_state(state)
}

/// Spawn a mock worker on `127.0.0.1:0` (ephemeral port).
pub async fn spawn(cfg: MockConfig) -> Result<MockHandle, std::io::Error> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let state = Arc::new(MockState::new(cfg));
    let app = router(Arc::clone(&state));
    let task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Ok(MockHandle { addr, state, task })
}

/// Serve a mock worker on `listener` until `shutdown` resolves.
pub async fn run(
    cfg: MockConfig,
    listener: TcpListener,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> Result<(), std::io::Error> {
    let state = Arc::new(MockState::new(cfg));
    let app = router(state);
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown)
        .await
}

async fn handle_models(State(state): State<Arc<MockState>>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": "mock",
            "object": "model",
            "owned_by": state.cfg.name
        }]
    }))
}

async fn handle_health(State(state): State<Arc<MockState>>) -> StatusCode {
    if state.healthy.load(Ordering::Relaxed) {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    }
}

async fn handle_health_up(State(state): State<Arc<MockState>>) -> StatusCode {
    state.healthy.store(true, Ordering::Relaxed);
    StatusCode::OK
}

async fn handle_health_down(State(state): State<Arc<MockState>>) -> StatusCode {
    state.healthy.store(false, Ordering::Relaxed);
    StatusCode::OK
}

async fn handle_stats(State(state): State<Arc<MockState>>) -> Json<MockStats> {
    Json(state.stats())
}

async fn handle_metrics(State(state): State<Arc<MockState>>) -> Response {
    let running = state.running.load(Ordering::Relaxed);
    let waiting = state.waiting.load(Ordering::Relaxed);
    let queries = state.chunk_queries.load(Ordering::Relaxed);
    let hits = state.chunk_hits.load(Ordering::Relaxed);

    let body = format!(
        "# TYPE vllm:num_requests_running gauge\n\
         vllm:num_requests_running {running}\n\
         # TYPE vllm:num_requests_waiting gauge\n\
         vllm:num_requests_waiting {waiting}\n\
         # TYPE vllm:prefix_cache_queries_total counter\n\
         vllm:prefix_cache_queries_total {queries}\n\
         # TYPE vllm:prefix_cache_hits_total counter\n\
         vllm:prefix_cache_hits_total {hits}\n"
    );
    (
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
        .into_response()
}

fn extract_request(is_chat: bool, body: &Value) -> Request {
    let model = body
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("mock")
        .to_string();

    if is_chat {
        let messages = body
            .get("messages")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .map(|m| {
                        let role = m
                            .get("role")
                            .and_then(Value::as_str)
                            .unwrap_or("user")
                            .to_string();
                        let content = match m.get("content") {
                            Some(Value::String(s)) => s.clone(),
                            Some(Value::Array(parts)) => parts
                                .iter()
                                .filter_map(|p| p.get("text").and_then(Value::as_str))
                                .collect::<String>(),
                            _ => String::new(),
                        };
                        Message { role, content }
                    })
                    .collect()
            })
            .unwrap_or_default();
        Request::new(model, messages)
    } else {
        let prompt = match body.get("prompt") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(arr)) => arr
                .first()
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            _ => String::new(),
        };
        Request::from_prompt(model, prompt)
    }
}

fn attach_mock_headers(resp: &mut Response, worker_name: &str, cached_chunks: usize) {
    let headers = resp.headers_mut();
    if let Ok(val) = HeaderValue::from_str(worker_name) {
        headers.insert("x-mock-worker", val);
    }
    if let Ok(val) = HeaderValue::from_str(&cached_chunks.to_string()) {
        headers.insert("x-mock-cached-chunks", val);
    }
}

fn make_chunk_json(is_chat: bool, model: &str, token: &str) -> String {
    let payload = if is_chat {
        json!({
            "id": "mock-cmpl",
            "object": "chat.completion.chunk",
            "model": model,
            "choices": [{
                "index": 0,
                "delta": { "content": token },
                "finish_reason": Value::Null
            }]
        })
    } else {
        json!({
            "id": "mock-cmpl",
            "object": "text_completion",
            "model": model,
            "choices": [{
                "index": 0,
                "text": token,
                "finish_reason": Value::Null
            }]
        })
    };
    format!("data: {payload}\n\n")
}

struct StreamState {
    _guard: RunningGuard,
    is_chat: bool,
    model: String,
    remaining: usize,
    decode_delay: Duration,
    sent_done: bool,
}

async fn handle_inference(
    State(state): State<Arc<MockState>>,
    uri: Uri,
    Json(body): Json<Value>,
) -> Response {
    let is_chat = uri.path().trim_end_matches('/').ends_with("/chat/completions");
    let stream_resp = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let req = extract_request(is_chat, &body);
    let model = req.model.clone();

    let waiting_guard = WaitingGuard::enter(Arc::clone(&state));
    let Ok(permit) = Arc::clone(&state.slots).acquire_owned().await else {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    };
    drop(waiting_guard);
    let running_guard = RunningGuard::enter(Arc::clone(&state), permit);

    let fp = fingerprint(&req, state.cfg.chunk_bytes.max(1));
    let total_chunks = fp.len();
    let tick = state.tick.fetch_add(1, Ordering::Relaxed) + 1;
    let cached_chunks = {
        let mut cache = state.cache.lock();
        let matched = cache.longest_match(&fp);
        cache.insert(&fp, tick);
        matched
    };

    state.requests.fetch_add(1, Ordering::Relaxed);
    state
        .chunk_queries
        .fetch_add(total_chunks as u64, Ordering::Relaxed);
    state
        .chunk_hits
        .fetch_add(cached_chunks as u64, Ordering::Relaxed);

    let uncached = total_chunks.saturating_sub(cached_chunks) as u64;
    let prefill_delay =
        Duration::from_millis(uncached.saturating_mul(state.cfg.prefill_ms_per_chunk));
    if !prefill_delay.is_zero() {
        tokio::time::sleep(prefill_delay).await;
    }

    let decode_tokens = state.cfg.decode_tokens;
    let decode_delay = Duration::from_millis(state.cfg.decode_ms_per_token);

    if stream_resp {
        let initial = StreamState {
            _guard: running_guard,
            is_chat,
            model,
            remaining: decode_tokens,
            decode_delay,
            sent_done: false,
        };
        let sse_stream = stream::unfold(initial, |mut st| async move {
            if st.remaining > 0 {
                if !st.decode_delay.is_zero() {
                    tokio::time::sleep(st.decode_delay).await;
                }
                let idx = st.remaining;
                st.remaining -= 1;
                let line = make_chunk_json(st.is_chat, &st.model, &format!("tok{idx} "));
                Some((Ok::<Bytes, Infallible>(Bytes::from(line)), st))
            } else if !st.sent_done {
                st.sent_done = true;
                Some((
                    Ok::<Bytes, Infallible>(Bytes::from_static(b"data: [DONE]\n\n")),
                    st,
                ))
            } else {
                None
            }
        });

        let mut resp = Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream")
            .header(header::CACHE_CONTROL, "no-cache")
            .body(Body::from_stream(sse_stream))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
        attach_mock_headers(&mut resp, &state.cfg.name, cached_chunks);
        resp
    } else {
        let total_decode = decode_delay.saturating_mul(decode_tokens as u32);
        if !total_decode.is_zero() {
            tokio::time::sleep(total_decode).await;
        }
        let text = format!("mock reply from {} (cached={cached_chunks})", state.cfg.name);
        let payload = if is_chat {
            json!({
                "id": "mock-cmpl",
                "object": "chat.completion",
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": text },
                    "finish_reason": "stop"
                }]
            })
        } else {
            json!({
                "id": "mock-cmpl",
                "object": "text_completion",
                "model": model,
                "choices": [{
                    "index": 0,
                    "text": text,
                    "finish_reason": "stop"
                }]
            })
        };
        drop(running_guard);
        let mut resp = Json(payload).into_response();
        attach_mock_headers(&mut resp, &state.cfg.name, cached_chunks);
        resp
    }
}
