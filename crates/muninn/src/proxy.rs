//! Streaming HTTP forwarding to upstream vLLM workers, owning the pool [`Permit`].

use std::time::Duration;

use axum::body::Body;
use axum::http::{HeaderMap, HeaderValue, header};
use axum::response::Response;
use bytes::Bytes;
use futures_util::{StreamExt, stream};
use thiserror::Error;

use crate::pool::Permit;

const FORWARDED_REQUEST_HEADERS: &[header::HeaderName] = &[
    header::CONTENT_TYPE,
    header::AUTHORIZATION,
    header::ACCEPT,
];

const HOP_BY_HOP_HEADERS: &[&str] = &[
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "content-length",
];

/// Errors produced while forwarding a request to an upstream worker.
#[derive(Debug, Error)]
pub enum ForwardError {
    #[error("failed to connect to upstream worker: {0}")]
    Connect(#[source] reqwest::Error),
    #[error("upstream request failed: {0}")]
    Other(#[source] reqwest::Error),
}

/// Build the shared upstream HTTP client (short connect timeout, no overall read timeout).
pub fn build_client() -> Result<reqwest::Client, reqwest::Error> {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(2))
        .build()
}

/// Forward the original request `body` bytes to `{base_url}{path}` and stream the reply back.
///
/// The [`Permit`] is moved into the response body stream so the worker's `in_flight` count
/// stays incremented until the full reply is sent or the client disconnects.
pub async fn forward(
    client: &reqwest::Client,
    base_url: &str,
    path: &str,
    request_headers: &HeaderMap,
    body: Bytes,
    permit: Permit,
) -> Result<Response, ForwardError> {
    let url = format!("{}{}", base_url.trim_end_matches('/'), path);
    let mut req = client.post(url).body(body);
    for name in FORWARDED_REQUEST_HEADERS {
        if let Some(val) = request_headers.get(name) {
            req = req.header(name, val);
        }
    }

    let upstream = req.send().await.map_err(|err| {
        if err.is_connect() {
            ForwardError::Connect(err)
        } else {
            ForwardError::Other(err)
        }
    })?;

    let status = upstream.status();
    let worker_id = permit.worker().0;
    let mut builder = Response::builder().status(status);
    for (name, value) in upstream.headers() {
        let lower = name.as_str().to_ascii_lowercase();
        if !HOP_BY_HOP_HEADERS.contains(&lower.as_str()) {
            builder = builder.header(name, value);
        }
    }
    if let Ok(val) = HeaderValue::from_str(&worker_id.to_string()) {
        builder = builder.header("x-muninn-worker", val);
    }

    // Move `permit` into the stream state so hyper drops it on EOF or client disconnect.
    let byte_stream = stream::unfold(
        (upstream.bytes_stream(), permit),
        |(mut inner, permit)| async move { inner.next().await.map(|item| (item, (inner, permit))) },
    );

    Ok(builder
        .body(Body::from_stream(byte_stream))
        .unwrap_or_else(|_| Response::new(Body::empty())))
}
