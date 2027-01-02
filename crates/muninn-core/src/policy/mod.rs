use crate::request::Request;
use crate::worker::{WorkerId, WorkerState};

mod join_idle;
mod kind;
mod least_loaded;
mod prefix_aware;
mod round_robin;
mod routing;

pub use join_idle::JoinIdleQueue;
pub use kind::{DEFAULT_INDEX_CAPACITY, ParsePolicyKindError, PolicyKind, PolicyParams};
pub use least_loaded::LeastLoaded;
pub use prefix_aware::PrefixAware;
pub use round_robin::RoundRobin;
pub use routing::{ParseTieBreakError, TieBreak, p2c_pick, pick_rendezvous, rendezvous_weight};

/// Cache update event emitted by an exact KV-cache observer (e.g. vLLM KV events).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CacheEvent {
    /// A worker stored the given chunk hash sequence in its KV cache.
    Stored {
        worker_id: WorkerId,
        chunks: Vec<u64>,
    },
    /// A worker's KV cache was cleared (e.g. restart or full flush).
    Cleared { worker_id: WorkerId },
}

/// Metadata describing a single routing decision, for metrics and offline replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Decision {
    pub worker_id: WorkerId,
    pub overlap_chunks: usize,
    pub total_chunks: usize,
    /// True when load forced the request off a warmer healthy worker.
    pub spilled: bool,
    /// True when the request was deliberately steered to a colder worker to warm its cache.
    pub seeded: bool,
}

impl Decision {
    pub fn basic(worker_id: WorkerId) -> Self {
        Self {
            worker_id,
            overlap_chunks: 0,
            total_chunks: 0,
            spilled: false,
            seeded: false,
        }
    }
}

pub trait Policy {
    fn name(&self) -> &'static str;

    /// Choose a healthy worker for `req` and return decision metadata.
    /// `now` is a logical tick supplied by the caller.
    /// Returns None when there is no healthy worker.
    fn decide(&mut self, req: &Request, workers: &[WorkerState], now: u64) -> Option<Decision>;

    /// Convenience wrapper returning only the chosen worker ID.
    fn select(&mut self, req: &Request, workers: &[WorkerState], now: u64) -> Option<WorkerId> {
        self.decide(req, workers, now).map(|d| d.worker_id)
    }

    /// Discard any cached belief state for `id` (e.g. after a worker restarts).
    fn forget_worker(&mut self, _id: WorkerId) {}

    /// Apply an external cache event (no-op for stateless policies).
    fn apply_event(&mut self, _event: &CacheEvent, _now: u64) {}
}

/// Helpers shared by the policy tests.
#[cfg(test)]
pub(crate) mod testutil {
    use crate::request::{Message, Request};
    use crate::worker::{WorkerId, WorkerState};

    pub fn workers(n: u32) -> Vec<WorkerState> {
        (0..n).map(|i| WorkerState::new(WorkerId(i), 8)).collect()
    }

    pub fn chat(system: &str, user: &str) -> Request {
        Request::new(
            "m",
            vec![
                Message {
                    role: "system".into(),
                    content: system.into(),
                },
                Message {
                    role: "user".into(),
                    content: user.into(),
                },
            ],
        )
    }
}
