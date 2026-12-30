//! Simulated worker with bounded concurrency, FIFO queue, and ground-truth prefix cache.

use std::collections::VecDeque;

use muninn_core::index::PrefixIndex;

/// A request queued on a simulated worker.
#[derive(Debug, Clone)]
pub struct PendingRequest {
    pub seq: usize,
    pub arrival_us: u64,
    pub fp: Vec<u64>,
    pub output_tokens: u32,
    pub best_overlap_at_arrival: usize,
    pub chosen_overlap_at_arrival: usize,
    pub seeded: bool,
    pub spilled: bool,
}

/// A request that has acquired a concurrency slot and started execution.
#[derive(Debug, Clone)]
pub struct StartedRequest {
    pub seq: usize,
    pub matched_chunks: usize,
    pub total_chunks: usize,
    pub best_overlap_at_arrival: usize,
    pub chosen_overlap_at_arrival: usize,
    pub seeded: bool,
    pub spilled: bool,
    pub queue_wait_us: u64,
    pub prefill_us: u64,
    pub decode_us: u64,
    pub finish_us: u64,
}

/// Per-worker cost parameters in integer microseconds.
#[derive(Debug, Clone, Copy)]
pub struct WorkerModel {
    pub slots: u32,
    pub cache_chunks: usize,
    pub prefill_us_per_chunk: u64,
    pub decode_us_per_token: u64,
}

/// State machine modeling one vLLM-like worker's cache and FIFO queue.
pub struct SimWorker {
    slots: u32,
    running: u32,
    queue: VecDeque<PendingRequest>,
    cache: PrefixIndex,
    prefill_us_per_chunk: u64,
    decode_us_per_token: u64,
}

impl SimWorker {
    /// Create an idle worker with an empty prefix cache.
    pub fn new(model: WorkerModel) -> Self {
        Self {
            slots: model.slots.max(1),
            running: 0,
            queue: VecDeque::new(),
            cache: PrefixIndex::new(model.cache_chunks),
            prefill_us_per_chunk: model.prefill_us_per_chunk,
            decode_us_per_token: model.decode_us_per_token,
        }
    }

    /// Router-visible in-flight count (`running + queued`).
    pub fn in_flight(&self) -> u32 {
        self.running + self.queue.len() as u32
    }

    /// Read-only lookup against this worker's ground-truth prefix cache.
    pub fn longest_match(&self, fp: &[u64]) -> usize {
        self.cache.longest_match(fp)
    }

    /// Enqueue an arriving request at the tail of the FIFO queue.
    pub fn enqueue(&mut self, req: PendingRequest) {
        self.queue.push_back(req);
    }

    /// If a slot is free and a request is waiting, start the FIFO head at `now_us`.
    /// Cache lookup and insertion happen at start time (when prefill actually runs).
    pub fn try_start(&mut self, now_us: u64, tick: u64) -> Option<StartedRequest> {
        if self.running >= self.slots {
            return None;
        }
        let req = self.queue.pop_front()?;
        self.running += 1;

        let total_chunks = req.fp.len();
        let matched_chunks = self.cache.longest_match(&req.fp);
        self.cache.insert(&req.fp, tick);

        let uncached = total_chunks.saturating_sub(matched_chunks) as u64;
        let prefill_us = uncached.saturating_mul(self.prefill_us_per_chunk);
        let decode_us = (req.output_tokens as u64).saturating_mul(self.decode_us_per_token);
        let queue_wait_us = now_us.saturating_sub(req.arrival_us);
        let finish_us = now_us.saturating_add(prefill_us).saturating_add(decode_us);

        Some(StartedRequest {
            seq: req.seq,
            matched_chunks,
            total_chunks,
            best_overlap_at_arrival: req.best_overlap_at_arrival,
            chosen_overlap_at_arrival: req.chosen_overlap_at_arrival,
            seeded: req.seeded,
            spilled: req.spilled,
            queue_wait_us,
            prefill_us,
            decode_us,
            finish_us,
        })
    }

    /// Release one running slot after a request finishes.
    pub fn finish(&mut self) {
        self.running = self.running.saturating_sub(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(seq: usize, arrival_us: u64, fp: Vec<u64>) -> PendingRequest {
        PendingRequest {
            seq,
            arrival_us,
            fp,
            output_tokens: 10,
            best_overlap_at_arrival: 0,
            chosen_overlap_at_arrival: 0,
            seeded: false,
            spilled: false,
        }
    }

    fn model(slots: u32, cache_chunks: usize) -> WorkerModel {
        WorkerModel {
            slots,
            cache_chunks,
            prefill_us_per_chunk: 100,
            decode_us_per_token: 10,
        }
    }

    #[test]
    fn free_worker_starts_immediately_with_zero_wait() {
        let mut w = SimWorker::new(model(1, 16));
        w.enqueue(req(0, 50, vec![1, 2, 3]));
        let s = w.try_start(50, 1).unwrap();
        assert_eq!(s.queue_wait_us, 0);
        assert_eq!(s.matched_chunks, 0);
        assert_eq!(s.prefill_us, 300);
        assert_eq!(s.decode_us, 100);
        assert_eq!(s.finish_us, 450);
    }

    #[test]
    fn full_worker_queues_in_fifo_order() {
        let mut w = SimWorker::new(model(1, 16));
        w.enqueue(req(0, 0, vec![1]));
        w.enqueue(req(1, 10, vec![2]));
        w.enqueue(req(2, 20, vec![3]));

        let s0 = w.try_start(0, 1).unwrap();
        assert_eq!(s0.seq, 0);
        assert!(w.try_start(10, 2).is_none());
        assert_eq!(w.in_flight(), 3);

        w.finish();
        let s1 = w.try_start(s0.finish_us, 3).unwrap();
        assert_eq!(s1.seq, 1);
        assert_eq!(s1.queue_wait_us, s0.finish_us - 10);
    }

    #[test]
    fn repeated_prompt_hits_cache_and_reduces_prefill() {
        let mut w = SimWorker::new(model(1, 16));
        w.enqueue(req(0, 0, vec![1, 2, 3, 4]));
        let first = w.try_start(0, 1).unwrap();
        w.finish();

        w.enqueue(req(1, first.finish_us, vec![1, 2, 3, 9]));
        let second = w.try_start(first.finish_us, 2).unwrap();
        assert_eq!(second.matched_chunks, 3);
        assert!(second.prefill_us < first.prefill_us);
    }

    #[test]
    fn small_cache_truncates_matches() {
        let mut w = SimWorker::new(model(1, 2));
        w.enqueue(req(0, 0, vec![1, 2, 3, 4]));
        let _ = w.try_start(0, 1).unwrap();
        w.finish();

        w.enqueue(req(1, 1000, vec![1, 2, 3, 4]));
        let second = w.try_start(1000, 2).unwrap();
        assert_eq!(second.matched_chunks, 2);
    }
}
