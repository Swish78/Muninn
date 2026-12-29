use crate::policy::{Decision, Policy};
use crate::request::Request;
use crate::worker::WorkerState;

#[derive(Debug, Default)]
pub struct LeastLoaded;

impl Policy for LeastLoaded {
    fn name(&self) -> &'static str {
        "least-loaded"
    }

    /// The healthy worker with the lowest `load()`. Ties go to the earlier worker in the slice.
    fn decide(&mut self, _req: &Request, workers: &[WorkerState], _now: u64) -> Option<Decision> {
        workers
            .iter()
            .filter(|w| w.healthy)
            .min_by(|a, b| a.load().total_cmp(&b.load()))
            .map(|w| Decision::basic(w.id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::testutil::{chat, workers};
    use crate::worker::WorkerId;

    #[test]
    fn picks_the_least_busy_worker() {
        let mut ws = workers(3);
        ws[0].in_flight = 3;
        ws[1].in_flight = 1;
        ws[2].in_flight = 2;
        assert_eq!(
            LeastLoaded.select(&chat("s", "u"), &ws, 0),
            Some(WorkerId(1))
        );
    }

    #[test]
    fn counts_waiting_requests_too() {
        let mut ws = workers(2);
        ws[0].in_flight = 1;
        ws[1].in_flight = 1;
        ws[1].waiting = 4;
        assert_eq!(
            LeastLoaded.select(&chat("s", "u"), &ws, 0),
            Some(WorkerId(0))
        );
    }

    #[test]
    fn ties_go_to_the_first_worker() {
        let ws = workers(3);
        assert_eq!(
            LeastLoaded.select(&chat("s", "u"), &ws, 0),
            Some(WorkerId(0))
        );
    }

    #[test]
    fn skips_unhealthy_workers() {
        let mut ws = workers(2);
        ws[0].healthy = false;
        ws[1].in_flight = 5;
        assert_eq!(
            LeastLoaded.select(&chat("s", "u"), &ws, 0),
            Some(WorkerId(1))
        );
    }

    #[test]
    fn no_healthy_worker_means_no_choice() {
        let mut ws = workers(1);
        ws[0].healthy = false;
        assert_eq!(LeastLoaded.select(&chat("s", "u"), &ws, 0), None);
    }
}
