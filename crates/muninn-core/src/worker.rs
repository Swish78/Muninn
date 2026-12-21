use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct WorkerId(pub u32);

#[derive(Debug, Clone, PartialEq)]
pub struct WorkerState {
    pub id: WorkerId,
    pub healthy: bool,
    /// Requests this router has sent and not yet finished.
    pub in_flight: u32,
    /// Requests queued inside the worker (from its own metrics; 0 if unknown).
    pub waiting: u32,
    /// Rough number of concurrent requests the worker handles well.
    pub capacity: u32,
}

impl WorkerState {
    /// A new worker is healthy and idle.
    pub fn new(id: WorkerId, capacity: u32) -> Self {
        Self {
            id,
            healthy: true,
            in_flight: 0,
            waiting: 0,
            capacity,
        }
    }

    /// (in_flight + waiting) / capacity. Can exceed 1.0 when overloaded.
    /// A capacity of 0 must be treated as 1 (never divide by zero).
    pub fn load(&self) -> f64 {
        (self.in_flight + self.waiting) as f64 / self.capacity.max(1) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_worker_is_healthy_and_idle() {
        let w = WorkerState::new(WorkerId(1), 8);
        assert!(w.healthy);
        assert_eq!(w.load(), 0.0);
    }

    #[test]
    fn load_counts_running_and_waiting() {
        let mut w = WorkerState::new(WorkerId(0), 8);
        w.in_flight = 4;
        w.waiting = 4;
        assert_eq!(w.load(), 1.0);
    }

    #[test]
    fn load_can_exceed_one() {
        let mut w = WorkerState::new(WorkerId(0), 8);
        w.in_flight = 16;
        assert_eq!(w.load(), 2.0);
    }

    #[test]
    fn zero_capacity_does_not_divide_by_zero() {
        let mut w = WorkerState::new(WorkerId(0), 0);
        w.in_flight = 3;
        assert_eq!(w.load(), 3.0);
    }
}
