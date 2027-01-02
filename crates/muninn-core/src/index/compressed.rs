//! Compressed radix tree (Patricia trie) collapsing single-child chunk chains into edges.

use std::collections::HashMap;

const ROOT: usize = 0;

#[derive(Debug)]
struct CNode {
    parent: usize,
    edge: Vec<u64>,
    /// Keyed by `child.edge[0]`.
    children: HashMap<u64, usize>,
    last_used: u64,
}

/// Space-efficient radix tree storing unbranched chunk sequences as single edges.
///
/// Compared to [`super::PrefixIndex`], a 20-chunk shared system prompt takes 1 node instead
/// of 20, reducing allocation count and pointer chasing.
#[derive(Debug)]
pub struct CompressedPrefixIndex {
    nodes: Vec<Option<CNode>>,
    free: Vec<usize>,
    /// Total chunk hashes stored across all live non-root edges.
    live_chunks: usize,
    /// Number of live non-root nodes.
    live_nodes: usize,
    capacity: usize,
}

impl CompressedPrefixIndex {
    /// `capacity` is the maximum total number of chunk hashes stored.
    pub fn new(capacity: usize) -> Self {
        let root = CNode {
            parent: ROOT,
            edge: Vec::new(),
            children: HashMap::new(),
            last_used: 0,
        };
        Self {
            nodes: vec![Some(root)],
            free: Vec::new(),
            live_chunks: 0,
            live_nodes: 0,
            capacity,
        }
    }

    /// Total number of chunk hashes stored.
    pub fn len(&self) -> usize {
        self.live_chunks
    }

    pub fn is_empty(&self) -> bool {
        self.live_chunks == 0
    }

    /// Number of live non-root nodes (always `<= len()`).
    pub fn node_count(&self) -> usize {
        self.live_nodes
    }

    fn node(&self, id: usize) -> &CNode {
        self.nodes[id].as_ref().expect("live compressed node")
    }

    fn node_mut(&mut self, id: usize) -> &mut CNode {
        self.nodes[id].as_mut().expect("live compressed node")
    }

    /// Longest leading chunk prefix present in this index. Read-only.
    pub fn longest_match(&self, chunks: &[u64]) -> usize {
        let mut cur = ROOT;
        let mut pos = 0;
        while pos < chunks.len() {
            let Some(&child) = self.node(cur).children.get(&chunks[pos]) else {
                break;
            };
            let edge = &self.node(child).edge;
            let common = edge
                .iter()
                .zip(&chunks[pos..])
                .take_while(|(a, b)| a == b)
                .count();
            pos += common;
            if common < edge.len() {
                break;
            }
            cur = child;
        }
        pos
    }

    /// Insert `chunks`, splitting edges on divergence and evicting LRU leaves when full.
    pub fn insert(&mut self, chunks: &[u64], now: u64) {
        if self.capacity == 0 || chunks.is_empty() {
            return;
        }
        let mut cur = ROOT;
        let mut pos = 0;

        while pos < chunks.len() {
            let existing = self.node(cur).children.get(&chunks[pos]).copied();
            match existing {
                Some(child) => {
                    self.node_mut(child).last_used = now;
                    let common = self
                        .node(child)
                        .edge
                        .iter()
                        .zip(&chunks[pos..])
                        .take_while(|(a, b)| a == b)
                        .count();
                    let edge_len = self.node(child).edge.len();
                    pos += common;

                    if common == edge_len {
                        cur = child;
                    } else {
                        let mid = self.split_edge(cur, child, common, now);
                        cur = mid;
                    }
                }
                None => {
                    let needed = (chunks.len() - pos).min(self.capacity.saturating_sub(pos));
                    while self.live_chunks + needed > self.capacity && self.evict_lru_leaf(cur) {}
                    let free_space = self.capacity.saturating_sub(self.live_chunks);
                    let take = free_space.min(chunks.len() - pos);
                    if take == 0 {
                        return;
                    }
                    let edge = chunks[pos..(pos + take)].to_vec();
                    let id = self.alloc(cur, edge, now);
                    self.live_chunks += take;
                    self.node_mut(id).last_used = now;
                    return;
                }
            }
        }
    }

    fn alloc(&mut self, parent: usize, edge: Vec<u64>, now: u64) -> usize {
        debug_assert!(!edge.is_empty());
        let first = edge[0];
        let node = CNode {
            parent,
            edge,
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
        self.node_mut(parent).children.insert(first, id);
        self.live_nodes += 1;
        id
    }

    /// Split `child` at `offset`, returning the new intermediate prefix node ID.
    fn split_edge(&mut self, parent: usize, child: usize, offset: usize, now: u64) -> usize {
        let child_node = self.node_mut(child);
        let tail = child_node.edge.split_off(offset);
        let prefix = std::mem::replace(&mut child_node.edge, tail);
        let tail_first = child_node.edge[0];
        let mid_last = now.max(child_node.last_used);
        let mid = self.alloc(parent, prefix, mid_last);
        self.node_mut(mid).children.insert(tail_first, child);
        self.node_mut(child).parent = mid;
        mid
    }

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

        let (parent, first_key, edge_len) = {
            let n = self.node(id);
            (n.parent, n.edge[0], n.edge.len())
        };
        self.node_mut(parent).children.remove(&first_key);
        self.nodes[id] = None;
        self.free.push(id);
        self.live_nodes -= 1;
        self.live_chunks -= edge_len;

        // Re-compress `parent` if it is non-root and now has exactly one child.
        if parent != ROOT && self.node(parent).children.len() == 1 {
            let only_key = *self.node(parent).children.keys().next().expect("one child");
            let only = self
                .node_mut(parent)
                .children
                .remove(&only_key)
                .expect("one child");
            let (only_edge, only_children, only_last) = {
                let n = self.node_mut(only);
                (
                    std::mem::take(&mut n.edge),
                    std::mem::take(&mut n.children),
                    n.last_used,
                )
            };
            let grand_ids: Vec<usize> = only_children.values().copied().collect();
            for gid in grand_ids {
                self.node_mut(gid).parent = parent;
            }
            let p = self.node_mut(parent);
            p.edge.extend_from_slice(&only_edge);
            p.children = only_children;
            p.last_used = p.last_used.max(only_last);
            self.nodes[only] = None;
            self.free.push(only);
            self.live_nodes -= 1;
        }

        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compresses_long_unbranched_prefix_into_one_node() {
        let mut idx = CompressedPrefixIndex::new(64);
        let seq: Vec<u64> = (1..=20).collect();
        idx.insert(&seq, 1);
        assert_eq!(idx.len(), 20);
        assert_eq!(idx.node_count(), 1);
        assert_eq!(idx.longest_match(&seq), 20);
    }

    #[test]
    fn splits_edges_on_divergence_and_shares_prefix() {
        let mut idx = CompressedPrefixIndex::new(64);
        idx.insert(&[1, 2, 3, 4, 5], 1);
        idx.insert(&[1, 2, 3, 9, 8], 2);
        assert_eq!(idx.len(), 7); // [1,2,3], [4,5], [9,8]
        assert_eq!(idx.node_count(), 3);
        assert_eq!(idx.longest_match(&[1, 2, 3, 4, 5]), 5);
        assert_eq!(idx.longest_match(&[1, 2, 3, 9, 8]), 5);
        assert_eq!(idx.longest_match(&[1, 2, 3, 7]), 3);
    }

    #[test]
    fn evicts_lru_leaf_and_recompresses_parent() {
        let mut idx = CompressedPrefixIndex::new(7);
        idx.insert(&[1, 2, 3, 4, 5], 1);
        idx.insert(&[1, 2, 3, 9, 8], 2); // splits at [1,2,3], fills 7/7 chunks
        assert_eq!(idx.node_count(), 3);
        idx.insert(&[7, 8], 3); // evicts older leaf [4,5], merges [1,2,3] + [9,8]
        assert_eq!(idx.longest_match(&[1, 2, 3, 9, 8]), 5);
        assert_eq!(idx.longest_match(&[7, 8]), 2);
        assert!(idx.len() <= 7);
    }
}

#[cfg(test)]
mod property_tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn never_exceeds_capacity_and_matches_inserted_fitting_prefix(
            cap in 8usize..24,
            seqs in prop::collection::vec(prop::collection::vec(0u64..4, 1..8), 1..40),
        ) {
            let mut idx = CompressedPrefixIndex::new(cap);
            for (tick, s) in seqs.iter().enumerate() {
                idx.insert(s, tick as u64);
                prop_assert!(idx.len() <= cap);
                prop_assert!(idx.node_count() <= idx.len());
                prop_assert_eq!(idx.longest_match(s), s.len());
            }
        }
    }
}
