use std::collections::HashMap;
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use thiserror::Error;

const ROOT: usize = 0;

/// Leaf eviction strategy used by [`PrefixIndex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EvictionPolicy {
    /// Evict the least-recently-used leaf (mirrors vLLM's approximate LRU eviction).
    #[default]
    Lru,
    /// NSDI '24 SIEVE clock-like eviction adapted to radix-tree leaves (amortized O(1)).
    Sieve,
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("unknown eviction policy `{input}`; valid values are: lru, sieve")]
pub struct ParseEvictionPolicyError {
    pub input: String,
}

impl EvictionPolicy {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lru => "lru",
            Self::Sieve => "sieve",
        }
    }
}

impl fmt::Display for EvictionPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for EvictionPolicy {
    type Err = ParseEvictionPolicyError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "lru" => Ok(Self::Lru),
            "sieve" => Ok(Self::Sieve),
            other => Err(ParseEvictionPolicyError {
                input: other.to_string(),
            }),
        }
    }
}

#[derive(Debug)]
struct Node {
    parent: usize,
    key: u64,
    children: HashMap<u64, usize>,
    last_used: u64,
    visited: bool,
    leaf_prev: Option<usize>,
    leaf_next: Option<usize>,
    in_leaf_queue: bool,
}

#[derive(Debug)]
pub struct PrefixIndex {
    /// nodes[0] is the root. It is never evicted and does not count toward `live`.
    nodes: Vec<Option<Node>>,
    /// Slots in `nodes` that are free for reuse.
    free: Vec<usize>,
    /// Number of live nodes, excluding the root.
    live: usize,
    capacity: usize,
    eviction: EvictionPolicy,
    /// Intrusive FIFO queue of live non-root leaves used by SIEVE eviction.
    leaf_head: Option<usize>,
    leaf_tail: Option<usize>,
    sieve_hand: Option<usize>,
}

impl PrefixIndex {
    /// `capacity` is the maximum number of nodes (chunk hashes) to remember.
    /// Defaults to [`EvictionPolicy::Lru`].
    pub fn new(capacity: usize) -> Self {
        Self::with_eviction(capacity, EvictionPolicy::Lru)
    }

    /// Create a prefix index with an explicit leaf eviction policy (`Lru` or `Sieve`).
    pub fn with_eviction(capacity: usize, eviction: EvictionPolicy) -> Self {
        let root = Node {
            parent: ROOT,
            key: 0,
            children: HashMap::new(),
            last_used: 0,
            visited: false,
            leaf_prev: None,
            leaf_next: None,
            in_leaf_queue: false,
        };
        Self {
            nodes: vec![Some(root)],
            free: Vec::new(),
            live: 0,
            capacity,
            eviction,
            leaf_head: None,
            leaf_tail: None,
            sieve_hand: None,
        }
    }

    /// Active eviction policy.
    pub fn eviction(&self) -> EvictionPolicy {
        self.eviction
    }

    /// Number of stored nodes (excluding the root).
    pub fn len(&self) -> usize {
        self.live
    }

    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    fn node(&self, id: usize) -> &Node {
        self.nodes[id].as_ref().expect("live node")
    }

    fn node_mut(&mut self, id: usize) -> &mut Node {
        self.nodes[id].as_mut().expect("live node")
    }

    /// How many leading hashes of `chunks` are stored? Read-only.
    pub fn longest_match(&self, chunks: &[u64]) -> usize {
        let mut cur = ROOT;
        let mut matched = 0;
        for key in chunks {
            match self.node(cur).children.get(key) {
                Some(&child) => {
                    cur = child;
                    matched += 1;
                }
                None => break,
            }
        }
        matched
    }

    /// Store `chunks`, refreshing recency/`visited` on existing nodes along the path.
    /// If a new node is needed and the index is full, evict a leaf (never the node we
    /// are attaching to). If nothing can be evicted, stop.
    pub fn insert(&mut self, chunks: &[u64], now: u64) {
        let mut cur = ROOT;
        for &key in chunks {
            let existing = self.node(cur).children.get(&key).copied();
            let next = match existing {
                Some(child) => {
                    self.node_mut(child).visited = true;
                    child
                }
                None => {
                    if self.live >= self.capacity && !self.evict_leaf(cur) {
                        return; // nothing evictable: truncate
                    }
                    self.alloc(cur, key, now)
                }
            };
            self.node_mut(next).last_used = now;
            cur = next;
        }
    }

    fn push_leaf(&mut self, id: usize) {
        debug_assert!(id != ROOT);
        debug_assert!(!self.node(id).in_leaf_queue);
        let tail = self.leaf_tail;
        let n = self.node_mut(id);
        n.leaf_prev = tail;
        n.leaf_next = None;
        n.in_leaf_queue = true;
        match tail {
            Some(t) => self.node_mut(t).leaf_next = Some(id),
            None => self.leaf_head = Some(id),
        }
        self.leaf_tail = Some(id);
    }

    fn remove_leaf(&mut self, id: usize) {
        let (prev, next, in_queue) = {
            let n = self.node(id);
            (n.leaf_prev, n.leaf_next, n.in_leaf_queue)
        };
        if !in_queue {
            return;
        }
        match prev {
            Some(p) => self.node_mut(p).leaf_next = next,
            None => self.leaf_head = next,
        }
        match next {
            Some(n) => self.node_mut(n).leaf_prev = prev,
            None => self.leaf_tail = prev,
        }
        let n = self.node_mut(id);
        n.leaf_prev = None;
        n.leaf_next = None;
        n.in_leaf_queue = false;
        if self.sieve_hand == Some(id) {
            self.sieve_hand = next.or(self.leaf_head);
        }
    }

    fn alloc(&mut self, parent: usize, key: u64, now: u64) -> usize {
        if parent != ROOT && self.node(parent).children.is_empty() {
            self.remove_leaf(parent);
        }
        let node = Node {
            parent,
            key,
            children: HashMap::new(),
            last_used: now,
            visited: false,
            leaf_prev: None,
            leaf_next: None,
            in_leaf_queue: false,
        };
        let id = match self.free.pop() {
            Some(slot) => {
                self.nodes[slot] = Some(node);
                slot
            }
            None => {
                self.nodes.push(Some(node));
                self.nodes.len() - 1
            }
        };
        self.node_mut(parent).children.insert(key, id);
        self.live += 1;
        self.push_leaf(id);
        id
    }

    fn evict_node(&mut self, id: usize) {
        self.remove_leaf(id);
        let (parent, key) = {
            let n = self.node(id);
            (n.parent, n.key)
        };
        self.node_mut(parent).children.remove(&key);
        self.nodes[id] = None;
        self.free.push(id);
        self.live -= 1;
        if parent != ROOT && self.node(parent).children.is_empty() {
            self.push_leaf(parent);
        }
    }

    fn evict_leaf(&mut self, protected: usize) -> bool {
        match self.eviction {
            EvictionPolicy::Lru => self.evict_lru_leaf(protected),
            EvictionPolicy::Sieve => self.evict_sieve_leaf(protected),
        }
    }

    /// Evict the least-recently-used leaf other than `protected`. Returns false if none exists.
    fn evict_lru_leaf(&mut self, protected: usize) -> bool {
        let victim = self
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(id, slot)| slot.as_ref().map(|n| (id, n)))
            .filter(|&(id, n)| id != ROOT && id != protected && n.children.is_empty())
            .min_by_key(|&(id, n)| (n.last_used, id))
            .map(|(id, _)| id);

        let Some(id) = victim else {
            return false;
        };
        self.evict_node(id);
        true
    }

    /// Amortized O(1) SIEVE leaf eviction. Clears `visited` bits as the hand sweeps;
    /// evicts the first unvisited leaf other than `protected`.
    fn evict_sieve_leaf(&mut self, protected: usize) -> bool {
        if self.leaf_head.is_none() {
            return false;
        }
        if self.leaf_head == Some(protected) && self.leaf_tail == Some(protected) {
            return false;
        }
        let Some(mut cur) = self.sieve_hand.or(self.leaf_head) else {
            return false;
        };
        let max_steps = self.live.saturating_mul(2).saturating_add(2);
        for _ in 0..max_steps {
            let next = self
                .node(cur)
                .leaf_next
                .or(self.leaf_head)
                .expect("non-empty leaf queue");
            if cur == protected {
                cur = next;
                continue;
            }
            if self.node(cur).visited {
                self.node_mut(cur).visited = false;
                cur = next;
            } else {
                self.sieve_hand = if next == cur { None } else { Some(next) };
                self.evict_node(cur);
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_leaf_invariants(idx: &PrefixIndex) {
        let mut queue_count = 0usize;
        let mut cur = idx.leaf_head;
        let mut prev = None;
        while let Some(id) = cur {
            let n = idx.node(id);
            assert!(id != ROOT);
            assert!(n.in_leaf_queue);
            assert!(n.children.is_empty());
            assert_eq!(n.leaf_prev, prev);
            prev = Some(id);
            cur = n.leaf_next;
            queue_count += 1;
            assert!(queue_count <= idx.live);
        }
        assert_eq!(prev, idx.leaf_tail);
        let live_leaves = idx
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(id, slot)| slot.as_ref().map(|n| (id, n)))
            .filter(|&(id, n)| id != ROOT && n.children.is_empty())
            .count();
        assert_eq!(queue_count, live_leaves);
        if let Some(h) = idx.sieve_hand {
            assert!(idx.node(h).in_leaf_queue);
        }
    }

    #[test]
    fn eviction_policy_round_trips_from_str() {
        for p in [EvictionPolicy::Lru, EvictionPolicy::Sieve] {
            assert_eq!(p.as_str().parse::<EvictionPolicy>().unwrap(), p);
            assert_eq!(p.to_string(), p.as_str());
        }
        let err = "fifo".parse::<EvictionPolicy>().unwrap_err();
        assert!(err.to_string().contains("fifo"));
    }

    #[test]
    fn empty_index_matches_nothing() {
        let idx = PrefixIndex::new(16);
        assert_eq!(idx.longest_match(&[1, 2, 3]), 0);
        assert!(idx.is_empty());
    }

    #[test]
    fn inserted_path_is_found() {
        let mut idx = PrefixIndex::new(16);
        idx.insert(&[1, 2, 3], 1);
        assert_eq!(idx.longest_match(&[1, 2, 3]), 3);
        assert_eq!(idx.longest_match(&[1, 2, 3, 4, 5]), 3);
        assert_eq!(idx.longest_match(&[1, 2]), 2);
    }

    #[test]
    fn diverging_path_matches_only_the_common_part() {
        let mut idx = PrefixIndex::new(16);
        idx.insert(&[1, 2, 3], 1);
        assert_eq!(idx.longest_match(&[1, 2, 9]), 2);
        assert_eq!(idx.longest_match(&[9, 2, 3]), 0);
    }

    #[test]
    fn branches_share_nodes() {
        let mut idx = PrefixIndex::new(16);
        idx.insert(&[1, 2, 3], 1);
        idx.insert(&[1, 2, 4], 2);
        assert_eq!(idx.len(), 4); // 1, 2, 3, 4
    }

    #[test]
    fn reinserting_does_not_grow() {
        let mut idx = PrefixIndex::new(16);
        idx.insert(&[1, 2, 3], 1);
        idx.insert(&[1, 2, 3], 2);
        assert_eq!(idx.len(), 3);
    }

    #[test]
    fn evicts_the_least_recently_used_leaf_when_full() {
        let mut idx = PrefixIndex::new(3);
        idx.insert(&[1, 2], 1);
        idx.insert(&[7], 2);
        idx.insert(&[8], 3); // full: oldest leaf is "2" (tick 1)
        assert_eq!(idx.len(), 3);
        assert_eq!(idx.longest_match(&[1, 2]), 1); // "2" is gone, "1" survives
        assert_eq!(idx.longest_match(&[7]), 1);
        assert_eq!(idx.longest_match(&[8]), 1);
        assert_leaf_invariants(&idx);
    }

    #[test]
    fn touching_a_path_protects_it_from_eviction() {
        let mut idx = PrefixIndex::new(3);
        idx.insert(&[1, 2], 1);
        idx.insert(&[7], 2);
        idx.insert(&[1, 2], 3); // refresh: [1,2] is now newer than [7]
        idx.insert(&[8], 4); // evicts the oldest leaf, which is "7"
        assert_eq!(idx.longest_match(&[1, 2]), 2);
        assert_eq!(idx.longest_match(&[7]), 0);
        assert_eq!(idx.longest_match(&[8]), 1);
        assert_leaf_invariants(&idx);
    }

    #[test]
    fn sieve_protects_visited_leaf_and_evicts_one_hit_wonder() {
        let mut idx = PrefixIndex::with_eviction(3, EvictionPolicy::Sieve);
        idx.insert(&[1, 2], 1);
        idx.insert(&[7], 2);
        // Second touch marks [1, 2] visited.
        idx.insert(&[1, 2], 3);
        // Inserting [8] sweeps past visited leaf "2", clears its bit, evicts unvisited "7".
        idx.insert(&[8], 4);
        assert_eq!(idx.longest_match(&[1, 2]), 2);
        assert_eq!(idx.longest_match(&[7]), 0);
        assert_eq!(idx.longest_match(&[8]), 1);
        assert_leaf_invariants(&idx);
    }

    #[test]
    fn only_leaves_are_evicted() {
        let mut idx = PrefixIndex::new(3);
        idx.insert(&[1, 2, 3], 1);
        idx.insert(&[9], 2); // must evict leaf "3", not interior "1" or "2"
        assert_eq!(idx.longest_match(&[1, 2, 3]), 2);
        assert_eq!(idx.longest_match(&[9]), 1);
        assert_eq!(idx.len(), 3);
    }

    #[test]
    fn a_prefix_longer_than_capacity_is_truncated() {
        for policy in [EvictionPolicy::Lru, EvictionPolicy::Sieve] {
            let mut idx = PrefixIndex::with_eviction(3, policy);
            idx.insert(&[1, 2, 3, 4, 5], 1);
            assert_eq!(idx.len(), 3);
            assert_eq!(idx.longest_match(&[1, 2, 3, 4, 5]), 3);
            assert_leaf_invariants(&idx);
        }
    }

    #[test]
    fn zero_capacity_stores_nothing() {
        for policy in [EvictionPolicy::Lru, EvictionPolicy::Sieve] {
            let mut idx = PrefixIndex::with_eviction(0, policy);
            idx.insert(&[1, 2], 1);
            assert_eq!(idx.len(), 0);
            assert_eq!(idx.longest_match(&[1, 2]), 0);
            assert_leaf_invariants(&idx);
        }
    }
}

#[cfg(test)]
mod property_tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn never_exceeds_capacity(
            cap in 1usize..20,
            seqs in prop::collection::vec(prop::collection::vec(0u64..4, 1..8), 1..40),
        ) {
            let mut idx = PrefixIndex::new(cap);
            for (tick, s) in seqs.iter().enumerate() {
                idx.insert(s, tick as u64);
                prop_assert!(idx.len() <= cap);
            }
        }

        #[test]
        fn sieve_never_exceeds_capacity_and_keeps_queue_invariants(
            cap in 1usize..20,
            seqs in prop::collection::vec(prop::collection::vec(0u64..4, 1..8), 1..40),
        ) {
            let mut idx = PrefixIndex::with_eviction(cap, EvictionPolicy::Sieve);
            for (tick, s) in seqs.iter().enumerate() {
                idx.insert(s, tick as u64);
                prop_assert!(idx.len() <= cap);
                super::tests::assert_leaf_invariants(&idx);
            }
        }

        #[test]
        fn a_prefix_that_fits_is_fully_matched_right_after_insert(
            cap in 8usize..20, // sequences are at most 7 long, so they always fit
            seqs in prop::collection::vec(prop::collection::vec(0u64..4, 1..8), 1..40),
        ) {
            for policy in [EvictionPolicy::Lru, EvictionPolicy::Sieve] {
                let mut idx = PrefixIndex::with_eviction(cap, policy);
                for (tick, s) in seqs.iter().enumerate() {
                    idx.insert(s, tick as u64);
                    prop_assert_eq!(idx.longest_match(s), s.len());
                }
            }
        }
    }
}
