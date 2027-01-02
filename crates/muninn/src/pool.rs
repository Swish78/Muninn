//! Thread-safe worker pool wrapping a `muninn-core` policy with RAII `in_flight` permits.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use muninn_core::policy::{Decision, Policy};
use muninn_core::request::Request;
use muninn_core::worker::{WorkerId, WorkerState};
use parking_lot::Mutex;

use crate::config::WorkerConfig;

struct Inner {
    policy: Box<dyn Policy + Send>,
    workers: Vec<WorkerState>,
}

/// Cheaply cloneable shared handle to the routing policy and worker states.
#[derive(Clone)]
pub struct Pool {
    inner: Arc<Mutex<Inner>>,
    urls: Arc<Vec<String>>,
    tick: Arc<AtomicU64>,
    policy_name: &'static str,
}

/// RAII guard holding one `in_flight` slot on a worker until dropped.
pub struct Permit {
    inner: Arc<Mutex<Inner>>,
    worker_id: WorkerId,
    decision: Decision,
}

impl Permit {
    /// Worker selected for this request.
    pub fn worker(&self) -> WorkerId {
        self.worker_id
    }

    /// Decision metadata recorded when this permit was issued.
    pub fn decision(&self) -> Decision {
        self.decision
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        let mut inner = self.inner.lock();
        if let Some(w) = inner.workers.get_mut(self.worker_id.0 as usize) {
            w.in_flight = w.in_flight.saturating_sub(1);
        }
    }
}

impl Pool {
    /// Create a pool from configured workers and a boxed `Send` policy.
    pub fn new(workers: &[WorkerConfig], policy: Box<dyn Policy + Send>) -> Self {
        let policy_name = policy.name();
        let urls = workers.iter().map(|w| w.base_url().to_string()).collect();
        let states = workers
            .iter()
            .enumerate()
            .map(|(i, w)| WorkerState::new(WorkerId(i as u32), w.capacity))
            .collect();
        Self {
            inner: Arc::new(Mutex::new(Inner {
                policy,
                workers: states,
            })),
            urls: Arc::new(urls),
            tick: Arc::new(AtomicU64::new(0)),
            policy_name,
        }
    }

    /// Select a healthy worker under a single lock and increment its `in_flight` count.
    /// The returned [`Permit`] releases that slot on drop.
    pub fn route(&self, req: &Request) -> Option<Permit> {
        let tick = self.tick.fetch_add(1, Ordering::Relaxed) + 1;
        let mut inner = self.inner.lock();
        let Inner { policy, workers } = &mut *inner;
        let decision = policy.decide(req, workers, tick)?;
        let id = decision.worker_id;
        if let Some(w) = workers.get_mut(id.0 as usize) {
            w.in_flight += 1;
        }
        Some(Permit {
            inner: Arc::clone(&self.inner),
            worker_id: id,
            decision,
        })
    }

    /// Base URL for `id`, if valid.
    pub fn url(&self, id: WorkerId) -> Option<&str> {
        self.urls.get(id.0 as usize).map(String::as_str)
    }

    /// All worker IDs in slice order.
    pub fn worker_ids(&self) -> Vec<WorkerId> {
        (0..self.urls.len() as u32).map(WorkerId).collect()
    }

    /// Number of configured workers.
    pub fn worker_count(&self) -> usize {
        self.urls.len()
    }

    /// Clone current worker states (for metrics and `/healthz`).
    pub fn snapshot(&self) -> Vec<WorkerState> {
        self.inner.lock().workers.clone()
    }

    /// Update a worker's health flag. When a worker recovers (`unhealthy -> healthy`),
    /// discard its cached prefix belief since it may have restarted with an empty KV cache.
    pub fn set_healthy(&self, id: WorkerId, healthy: bool) {
        let mut inner = self.inner.lock();
        let Inner { policy, workers } = &mut *inner;
        if let Some(w) = workers.get_mut(id.0 as usize) {
            let was_healthy = w.healthy;
            w.healthy = healthy;
            if !was_healthy && healthy {
                policy.forget_worker(id);
            }
        }
    }

    /// Update a worker's reported waiting queue depth.
    pub fn set_waiting(&self, id: WorkerId, waiting: u32) {
        let mut inner = self.inner.lock();
        if let Some(w) = inner.workers.get_mut(id.0 as usize) {
            w.waiting = waiting;
        }
    }

    /// Name of the active policy.
    pub fn policy_name(&self) -> &'static str {
        self.policy_name
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use muninn_core::policy::{LeastLoaded, PrefixAware};
    use muninn_core::request::Message;
    use muninn_core::scoring::ScoringConfig;

    fn worker_cfgs(n: usize) -> Vec<WorkerConfig> {
        (0..n)
            .map(|i| WorkerConfig {
                url: format!("http://w{i}:8000"),
                capacity: 8,
            })
            .collect()
    }

    #[test]
    fn route_increments_and_drop_decrements_in_flight() {
        let pool = Pool::new(&worker_cfgs(2), Box::new(LeastLoaded));
        let req = Request::from_prompt("m", "hello");
        let permit = pool.route(&req).unwrap();
        assert_eq!(pool.snapshot()[permit.worker().0 as usize].in_flight, 1);
        drop(permit);
        assert_eq!(pool.snapshot()[0].in_flight, 0);
        assert_eq!(pool.snapshot()[1].in_flight, 0);
    }

    #[test]
    fn least_loaded_alternates_when_permits_are_held() {
        let pool = Pool::new(&worker_cfgs(2), Box::new(LeastLoaded));
        let req = Request::from_prompt("m", "hello");
        let p1 = pool.route(&req).unwrap();
        let p2 = pool.route(&req).unwrap();
        assert_ne!(p1.worker(), p2.worker());
    }

    #[test]
    fn skips_unhealthy_and_returns_none_when_all_down() {
        let pool = Pool::new(&worker_cfgs(2), Box::new(LeastLoaded));
        pool.set_healthy(WorkerId(0), false);
        let req = Request::from_prompt("m", "hello");
        assert_eq!(pool.route(&req).unwrap().worker(), WorkerId(1));

        pool.set_healthy(WorkerId(1), false);
        assert!(pool.route(&req).is_none());
    }

    #[test]
    fn prefix_aware_sticks_for_shared_system_prompt() {
        let policy = Box::new(PrefixAware::new(ScoringConfig::default(), 32, 1024));
        let pool = Pool::new(&worker_cfgs(3), policy);
        let sys = "Shared system prompt instructions. ".repeat(6);
        let r1 = Request::new(
            "m",
            vec![
                Message {
                    role: "system".into(),
                    content: sys.clone(),
                },
                Message {
                    role: "user".into(),
                    content: "q1".into(),
                },
            ],
        );
        let r2 = Request::new(
            "m",
            vec![
                Message {
                    role: "system".into(),
                    content: sys,
                },
                Message {
                    role: "user".into(),
                    content: "q2".into(),
                },
            ],
        );
        let p1 = pool.route(&r1).unwrap();
        let w1 = p1.worker();
        drop(p1);
        let p2 = pool.route(&r2).unwrap();
        assert_eq!(p2.worker(), w1);
    }

    #[test]
    fn permit_may_outlive_pool_and_types_are_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        fn assert_send<T: Send>() {}
        assert_send_sync::<Pool>();
        assert_send::<Permit>();

        let pool = Pool::new(&worker_cfgs(1), Box::new(LeastLoaded));
        let permit = pool.route(&Request::from_prompt("m", "hi")).unwrap();
        drop(pool);
        assert_eq!(permit.worker(), WorkerId(0));
    }

    #[test]
    fn recovery_from_unhealthy_forgets_worker_prefix() {
        let policy = Box::new(PrefixAware::new(ScoringConfig::default(), 16, 1024));
        let pool = Pool::new(&worker_cfgs(2), policy);
        let req = Request::new(
            "m",
            vec![Message {
                role: "system".into(),
                content: "Shared prefix block. ".repeat(6),
            }],
        );
        let p1 = pool.route(&req).unwrap();
        assert_eq!(p1.worker(), WorkerId(0));
        drop(p1);

        pool.set_healthy(WorkerId(0), false);
        pool.set_healthy(WorkerId(0), true);

        let p2 = pool.route(&req).unwrap();
        assert_eq!(p2.decision().overlap_chunks, 0);
    }
}
