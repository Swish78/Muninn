use crate::request::Request;
use crate::worker::{WorkerId, WorkerState};

mod least_loaded;
mod prefix_aware;
mod round_robin;

pub use least_loaded::LeastLoaded;
pub use prefix_aware::PrefixAware;
pub use round_robin::RoundRobin;

pub trait Policy {
    fn name(&self) -> &'static str;

    /// Choose a healthy worker for `req`. `now` is a logical tick supplied by the caller.
    /// Returns None when there is no healthy worker.
    fn select(&mut self, req: &Request, workers: &[WorkerState], now: u64) -> Option<WorkerId>;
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
