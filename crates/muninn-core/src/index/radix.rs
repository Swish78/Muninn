use std::collections::HashMap;

const ROOT: usize = 0;

#[derive(Debug)]
struct Node {
    parent: usize,
    key: u64,
    children: HashMap<u64, usize>,
    last_used: u64,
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
}

impl PrefixIndex {
    /// `capacity` is the maximum number of nodes (chunk hashes) to remember.
    pub fn new(capacity: usize) -> Self {
        let root = Node {
            parent: ROOT,
            key: 0,
            children: HashMap::new(),
            last_used: 0,
        };
        Self {
            nodes: vec![Some(root)],
            free: Vec::new(),
            live: 0,
            capacity,
        }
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

    /// Store `chunks`, refreshing `last_used = now` on every node of the path.
    /// If a new node is needed and the index is full, evict the least-recently-used
    /// leaf (never the node we are attaching to). If nothing can be evicted, stop.
    pub fn insert(&mut self, chunks: &[u64], now: u64) {
        let mut cur = ROOT;
        for &key in chunks {
            let existing = self.node(cur).children.get(&key).copied();
            let next = match existing {
                Some(child) => child,
                None => {
                    if self.live >= self.capacity && !self.evict_lru_leaf(cur) {
                        return; // nothing evictable: truncate
                    }
                    self.alloc(cur, key, now)
                }
            };
            self.node_mut(next).last_used = now;
            cur = next;
        }
    }

    fn alloc(&mut self, parent: usize, key: u64, now: u64) -> usize {
        let node = Node {
            parent,
            key,
            children: HashMap::new(),
            last_used: now,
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
        id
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
        let (parent, key) = {
            let n = self.node(id);
            (n.parent, n.key)
        };
        self.node_mut(parent).children.remove(&key);
        self.nodes[id] = None;
        self.free.push(id);
        self.live -= 1;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let mut idx = PrefixIndex::new(3);
        idx.insert(&[1, 2, 3, 4, 5], 1);
        assert_eq!(idx.len(), 3);
        assert_eq!(idx.longest_match(&[1, 2, 3, 4, 5]), 3);
    }

    #[test]
    fn zero_capacity_stores_nothing() {
        let mut idx = PrefixIndex::new(0);
        idx.insert(&[1, 2], 1);
        assert_eq!(idx.len(), 0);
        assert_eq!(idx.longest_match(&[1, 2]), 0);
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
        fn a_prefix_that_fits_is_fully_matched_right_after_insert(
            cap in 8usize..20, // sequences are at most 7 long, so they always fit
            seqs in prop::collection::vec(prop::collection::vec(0u64..4, 1..8), 1..40),
        ) {
            let mut idx = PrefixIndex::new(cap);
            for (tick, s) in seqs.iter().enumerate() {
                idx.insert(s, tick as u64);
                prop_assert_eq!(idx.longest_match(s), s.len());
            }
        }
    }
}
