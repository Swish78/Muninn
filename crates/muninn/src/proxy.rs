//! Streaming HTTP forwarding to upstream vLLM workers, owning the pool [`Permit`].

use std::io;
use std::time::{Duration, Instant};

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
    #[error("upstream request timed out: {0}")]
    Timeout(#[source] reqwest::Error),
    #[error("upstream request failed: {0}")]
    Other(#[source] reqwest::Error),
}

/// Build the shared upstream HTTP client (short connect timeout, no global read timeout).
pub fn build_client() -> Result<reqwest::Client, reqwest::Error> {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(2))
        .build()
}

fn attach_request_headers(
    mut req: reqwest::RequestBuilder,
    request_headers: &HeaderMap,
) -> reqwest::RequestBuilder {
    for name in FORWARDED_REQUEST_HEADERS {
        if let Some(val) = request_headers.get(name) {
            req = req.header(name, val);
        }
    }
    req
}

fn map_send_err(err: reqwest::Error) -> ForwardError {
    if err.is_connect() {
        ForwardError::Connect(err)
    } else if err.is_timeout() {
        ForwardError::Timeout(err)
    } else {
        ForwardError::Other(err)
    }
}

fn finish_response(
    upstream: reqwest::Response,
    permit: Permit,
    deadline: Option<Instant>,
) -> Response {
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

    // Move `permit` and the upstream stream into the body future: when hyper drops the
    // body (EOF or client disconnect), the upstream connection cancels and `in_flight` drops.
    let byte_stream = stream::unfold(
        (upstream.bytes_stream(), permit, deadline, false),
        |(mut inner, permit, deadline, timed_out)| async move {
            if timed_out {
                return None;
            }
            let next = match deadline {
                Some(dl) => {
                    let rem = dl.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        return Some((
                            Err(io::Error::new(
                                io::ErrorKind::TimedOut,
                                "upstream stream timed out",
                            )),
                            (inner, permit, deadline, true),
                        ));
                    }
                    match tokio::time::timeout(rem, inner.next()).await {
                        Ok(item) => item,
                        Err(_) => {
                            return Some((
                                Err(io::Error::new(
                                    io::ErrorKind::TimedOut,
                                    "upstream stream timed out",
                                )),
                                (inner, permit, deadline, true),
                            ));
                        }
                    }
                }
                None => inner.next().await,
            };
            next.map(|res| (res.map_err(io::Error::other), (inner, permit, deadline, false)))
        },
    );

    builder
        .body(Body::from_stream(byte_stream))
        .unwrap_or_else(|_| Response::new(Body::empty()))
}

async fn send_and_finish(
    client_req: reqwest::RequestBuilder,
    request_headers: &HeaderMap,
    permit: Permit,
    timeout: Option<Duration>,
) -> Result<Response, ForwardError> {
    let mut req = attach_request_headers(client_req, request_headers);
    let deadline = timeout.map(|d| Instant::now() + d);
    if let Some(d) = timeout {
        req = req.timeout(d);
    }
    let upstream = req.send().await.map_err(map_send_err)?;
    Ok(finish_response(upstream, permit, deadline))
}

/// Forward original POST `body` bytes to `{base_url}{path}` and stream the reply back.
pub async fn forward(
    client: &reqwest::Client,
    base_url: &str,
    path: &str,
    request_headers: &HeaderMap,
    body: Bytes,
    permit: Permit,
    timeout: Option<Duration>,
) -> Result<Response, ForwardError> {
    let url = format!("{}{}", base_url.trim_end_matches('/'), path);
    send_and_finish(client.post(url).body(body), request_headers, permit, timeout).await
}

/// Forward a GET request (e.g. `/v1/models`) to `{base_url}{path}`.
pub async fn forward_get(
    client: &reqwest::Client,
    base_url: &str,
    path: &str,
    request_headers: &HeaderMap,
    permit: Permit,
    timeout: Option<Duration>,
) -> Result<Response, ForwardError> {
    let url = format!("{}{}", base_url.trim_end_matches('/'), path);
    send_and_finish(client.get(url), request_headers, permit, timeout).await
}
