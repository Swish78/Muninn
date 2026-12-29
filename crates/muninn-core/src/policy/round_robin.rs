use crate::policy::{Decision, Policy};
use crate::request::Request;
use crate::worker::WorkerState;

#[derive(Debug, Default)]
pub struct RoundRobin {
    next: usize,
}

impl Policy for RoundRobin {
    fn name(&self) -> &'static str {
        "round-robin"
    }

    /// Cycle through workers in order, skipping unhealthy ones.
    fn decide(&mut self, _req: &Request, workers: &[WorkerState], _now: u64) -> Option<Decision> {
        let n = workers.len();
        for i in 0..n {
            let idx = (self.next + i) % n;
            if workers[idx].healthy {
                self.next = idx + 1;
                return Some(Decision::basic(workers[idx].id));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::testutil::{chat, workers};

    #[test]
    fn cycles_through_workers() {
        let ws = workers(3);
        let mut p = RoundRobin::default();
        let req = chat("s", "u");
        let picks: Vec<u32> = (0..6).map(|_| p.select(&req, &ws, 0).unwrap().0).collect();
        assert_eq!(picks, vec![0, 1, 2, 0, 1, 2]);
    }

    #[test]
    fn skips_unhealthy_workers() {
        let mut ws = workers(3);
        ws[1].healthy = false;
        let mut p = RoundRobin::default();
        let req = chat("s", "u");
        let picks: Vec<u32> = (0..4).map(|_| p.select(&req, &ws, 0).unwrap().0).collect();
        assert_eq!(picks, vec![0, 2, 0, 2]);
    }

    #[test]
    fn no_workers_means_no_choice() {
        let mut p = RoundRobin::default();
        assert_eq!(p.select(&chat("s", "u"), &[], 0), None);
    }

    #[test]
    fn all_unhealthy_means_no_choice() {
        let mut ws = workers(2);
        ws.iter_mut().for_each(|w| w.healthy = false);
        let mut p = RoundRobin::default();
        assert_eq!(p.select(&chat("s", "u"), &ws, 0), None);
    }
}
