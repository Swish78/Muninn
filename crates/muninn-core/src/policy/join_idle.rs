//! Join-Idle-Queue (JIQ) baseline policy: prefers idle workers, falls back to least-loaded.

use crate::policy::{Decision, LeastLoaded, Policy};
use crate::request::Request;
use crate::worker::WorkerState;

/// Routes to an idle healthy worker (`in_flight == 0 && waiting == 0`) in round-robin order;
/// if all healthy workers are busy, falls back to least-loaded.
#[derive(Debug, Default)]
pub struct JoinIdleQueue {
    next: usize,
}

impl Policy for JoinIdleQueue {
    fn name(&self) -> &'static str {
        "join-idle-queue"
    }

    fn decide(&mut self, req: &Request, workers: &[WorkerState], now: u64) -> Option<Decision> {
        let n = workers.len();
        for i in 0..n {
            let idx = (self.next + i) % n;
            let w = &workers[idx];
            if w.healthy && w.in_flight == 0 && w.waiting == 0 {
                self.next = idx + 1;
                return Some(Decision::basic(w.id));
            }
        }

        LeastLoaded.decide(req, workers, now)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::testutil::{chat, workers};
    use crate::worker::WorkerId;

    #[test]
    fn spreads_across_idle_workers_and_falls_back_to_least_loaded() {
        let mut ws = workers(3);
        let mut p = JoinIdleQueue::default();
        let req = chat("s", "u");

        assert_eq!(p.select(&req, &ws, 0), Some(WorkerId(0)));
        assert_eq!(p.select(&req, &ws, 1), Some(WorkerId(1)));

        ws[0].in_flight = 4;
        ws[1].in_flight = 2;
        ws[2].in_flight = 5;
        assert_eq!(p.select(&req, &ws, 2), Some(WorkerId(1)));
    }

    #[test]
    fn returns_none_when_all_unhealthy() {
        let mut ws = workers(2);
        ws.iter_mut().for_each(|w| w.healthy = false);
        assert_eq!(JoinIdleQueue::default().select(&chat("s", "u"), &ws, 0), None);
    }
}
