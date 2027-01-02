//! Deterministic tie-breaking and load-balancing helpers: Rendezvous (HRW) and P2C.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use thiserror::Error;
use xxhash_rust::xxh3::xxh3_64_with_seed;

use crate::worker::{WorkerId, WorkerState};

/// Tie-breaking strategy used when two healthy workers have equal scores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TieBreak {
    /// Keep the earliest healthy worker in slice order (default, deterministic).
    #[default]
    First,
    /// Highest Random Weight (Rendezvous) hashing; minimizes churn on worker add/remove.
    Rendezvous,
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("unknown tie-break `{input}`; valid values are: first, rendezvous")]
pub struct ParseTieBreakError {
    pub input: String,
}

impl TieBreak {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::First => "first",
            Self::Rendezvous => "rendezvous",
        }
    }
}

impl fmt::Display for TieBreak {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TieBreak {
    type Err = ParseTieBreakError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "first" => Ok(Self::First),
            "rendezvous" => Ok(Self::Rendezvous),
            other => Err(ParseTieBreakError {
                input: other.to_string(),
            }),
        }
    }
}

/// Deterministic Rendezvous (Highest Random Weight) score for `(request_hash, worker_id)`.
pub fn rendezvous_weight(request_hash: u64, worker_id: WorkerId) -> u64 {
    xxh3_64_with_seed(&worker_id.0.to_le_bytes(), request_hash)
}

/// Select the healthy worker with the highest Rendezvous weight for `request_hash`.
pub fn pick_rendezvous(request_hash: u64, workers: &[WorkerState]) -> Option<WorkerId> {
    workers
        .iter()
        .filter(|w| w.healthy)
        .max_by_key(|w| rendezvous_weight(request_hash, w.id))
        .map(|w| w.id)
}

/// Power of Two Choices (P2C): pick two distinct healthy workers using `rng_a`/`rng_b`
/// and return the less loaded one.
pub fn p2c_pick(workers: &[WorkerState], rng_a: u64, rng_b: u64) -> Option<WorkerId> {
    let healthy_count = workers.iter().filter(|w| w.healthy).count();
    if healthy_count == 0 {
        return None;
    }
    if healthy_count == 1 {
        return workers.iter().find(|w| w.healthy).map(|w| w.id);
    }

    let i = (rng_a as usize) % healthy_count;
    let mut j = (rng_b as usize) % (healthy_count - 1);
    if j >= i {
        j += 1;
    }

    let mut first = None;
    let mut second = None;
    for (pos, w) in workers.iter().filter(|w| w.healthy).enumerate() {
        if pos == i {
            first = Some(w);
        } else if pos == j {
            second = Some(w);
        }
        if first.is_some() && second.is_some() {
            break;
        }
    }
    match (first, second) {
        (Some(a), Some(b)) => {
            if b.load() < a.load() {
                Some(b.id)
            } else {
                Some(a.id)
            }
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::testutil::workers;

    #[test]
    fn tie_break_round_trips_from_str() {
        for t in [TieBreak::First, TieBreak::Rendezvous] {
            assert_eq!(t.as_str().parse::<TieBreak>().unwrap(), t);
        }
        assert!("hash".parse::<TieBreak>().is_err());
    }

    #[test]
    fn rendezvous_minimizes_remapping_when_a_worker_drops() {
        let full = workers(4);
        let mut without_2 = workers(4);
        without_2[2].healthy = false;

        for key in 0..200u64 {
            let before = pick_rendezvous(key, &full).unwrap();
            let after = pick_rendezvous(key, &without_2).unwrap();
            if before != WorkerId(2) {
                assert_eq!(before, after, "key {key} moved unnecessarily");
            } else {
                assert_ne!(after, WorkerId(2));
            }
        }
    }

    #[test]
    fn p2c_picks_less_loaded_of_two_distinct_healthy_workers() {
        let mut ws = workers(3);
        ws[0].in_flight = 10;
        ws[1].in_flight = 1;
        ws[2].healthy = false;
        assert_eq!(p2c_pick(&ws, 0, 0), Some(WorkerId(1)));
        assert_eq!(p2c_pick(&[], 0, 0), None);
    }
}
