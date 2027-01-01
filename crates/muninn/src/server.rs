//! Axum HTTP server, route handlers, and failover loop.

use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderMap, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tracing::{info, warn};

use crate::config::Config;
use crate::convert;
use crate::metrics::Metrics;
use crate::monitor;
use crate::pool::Pool;
use crate::proxy::{self, ForwardError};

const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;

/// Shared application state passed to axum handlers.
pub struct AppState {
    pub pool: Pool,
    pub client: reqwest::Client,
    pub metrics: Metrics,
}

/// Build [`AppState`] from a validated [`Config`].
pub fn build_state(cfg: &Config) -> Result<Arc<AppState>, reqwest::Error> {
    let pool = Pool::new(&cfg.workers, cfg.build_policy());
    let client = proxy::build_client()?;
    let metrics = Metrics::new();
    Ok(Arc::new(AppState {
        pool,
        client,
        metrics,
    }))
}

/// Construct the axum [`Router`] with inference, health, and metrics routes.
pub fn app(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(handle_inference))
        .route("/v1/completions", post(handle_inference))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .route("/healthz", get(handle_healthz))
        .route("/metrics", get(handle_metrics))
        .with_state(state)
}

/// Run the proxy server and background monitor until `shutdown` resolves.
pub async fn run(
    cfg: &Config,
    listener: TcpListener,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> Result<(), std::io::Error> {
    let state = build_state(cfg).map_err(std::io::Error::other)?;
    let monitor_handle = monitor::spawn(
        state.pool.clone(),
        state.client.clone(),
        Duration::from_millis(cfg.monitor.interval_ms),
        Duration::from_millis(cfg.monitor.timeout_ms),
    );

    info!(
        policy = state.pool.policy_name(),
        workers = state.pool.worker_count(),
        "muninn ready"
    );

    let result = axum::serve(listener, app(state))
        .with_graceful_shutdown(shutdown)
        .await;
    monitor_handle.abort();
    result
}

fn json_error(status: StatusCode, msg: &str) -> Response {
    let body = serde_json::to_string(&json!({ "error": { "message": msg } }))
        .unwrap_or_else(|_| "{\"error\":{\"message\":\"internal error\"}}".into());
    (status, [(header::CONTENT_TYPE, "application/json")], body).into_response()
}

async fn handle_healthz(State(state): State<Arc<AppState>>) -> StatusCode {
    if state.pool.snapshot().iter().any(|w| w.healthy) {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    }
}

async fn handle_metrics(State(state): State<Arc<AppState>>) -> Response {
    let body = state.metrics.render(&state.pool.snapshot());
    (
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
        .into_response()
}

async fn handle_inference(
    State(state): State<Arc<AppState>>,
    uri: Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let json: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(err) => return json_error(StatusCode::BAD_REQUEST, &format!("invalid JSON: {err}")),
    };

    let path = uri.path();
    let req = convert::from_body(path, &json);
    let max_attempts = state.pool.worker_count().max(1);

    for _ in 0..max_attempts {
        let t0 = Instant::now();
        let Some(permit) = state.pool.route(&req) else {
            state.metrics.record_no_healthy();
            return json_error(StatusCode::SERVICE_UNAVAILABLE, "no healthy workers");
        };
        state
            .metrics
            .observe_route_seconds(t0.elapsed().as_secs_f64());

        let decision = permit.decision();
        if decision.seeded {
            state.metrics.record_seeded();
        } else if decision.spilled {
            state.metrics.record_spilled();
        }

        let worker_id = permit.worker();
        let Some(base_url) = state.pool.url(worker_id) else {
            return json_error(StatusCode::INTERNAL_SERVER_ERROR, "invalid worker id");
        };

        match proxy::forward(&state.client, base_url, path, &headers, body.clone(), permit).await {
            Ok(resp) => {
                state
                    .metrics
                    .record_request(worker_id.0, resp.status().as_u16());
                return resp;
            }
            Err(ForwardError::Connect(err)) => {
                warn!(worker = worker_id.0, url = base_url, error = %err, "worker connect failed; failing over");
                state.pool.set_healthy(worker_id, false);
                state.metrics.record_failover();
            }
            Err(ForwardError::Other(err)) => {
                warn!(worker = worker_id.0, url = base_url, error = %err, "upstream request failed");
                return json_error(StatusCode::BAD_GATEWAY, &err.to_string());
            }
        }
    }

    state.metrics.record_no_healthy();
    json_error(StatusCode::SERVICE_UNAVAILABLE, "no healthy workers")
}
