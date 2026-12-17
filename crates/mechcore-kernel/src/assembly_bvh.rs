//! Assembly-level AABB Bounding Volume Hierarchy (`AssemblyBvh`) with stable `InstanceId`
//! leaves, O(k log N) incremental refit, threshold-triggered full rebuild, and broad-phase
//! overlapping-pair queries.

use std::collections::HashMap;

/// Stable identifier of an assembly instance leaf inside `AssemblyBvh`.
pub type InstanceId = u32;

/// Default dirty-leaf ratio above which `update_dirty` triggers a full rebuild instead of refit.
pub const DEFAULT_REBUILD_RATIO_THRESHOLD: f32 = 0.25;

#[inline]
pub fn aabb_union(a: [f32; 6], b: [f32; 6]) -> [f32; 6] {
    [
        a[0].min(b[0]),
        a[1].min(b[1]),
        a[2].min(b[2]),
        a[3].max(b[3]),
        a[4].max(b[4]),
        a[5].max(b[5]),
    ]
}

#[inline]
pub fn aabb_overlaps(a: [f32; 6], b: [f32; 6], pad: f32) -> bool {
    a[0] <= b[3] + pad
        && a[3] + pad >= b[0]
        && a[1] <= b[4] + pad
        && a[4] + pad >= b[1]
        && a[2] <= b[5] + pad
        && a[5] + pad >= b[2]
}

#[inline]
fn aabb_center(a: [f32; 6], axis: usize) -> f32 {
    0.5 * (a[axis] + a[axis + 3])
}

#[derive(Debug, Clone)]
struct BvhNode {
    aabb: [f32; 6],
    parent: Option<usize>,
    left: usize,
    right: usize,
    /// `Some(id)` for leaf nodes, `None` for internal nodes.
    instance_id: Option<InstanceId>,
}

/// Statistics for verifying incremental refit vs. full rebuild behavior.
#[derive(Debug, Clone, Default)]
pub struct AssemblyBvhStats {
    pub leaf_count: usize,
    pub node_count: usize,
    pub refit_count: u64,
    pub transform_refit_count: u64,
    pub rebuild_count: u64,
    pub approx_bytes: usize,
}

/// Arena-allocated binary AABB BVH bound to stable `InstanceId` leaves.
#[derive(Debug, Clone)]
pub struct AssemblyBvh {
    nodes: Vec<BvhNode>,
    root: Option<usize>,
    leaf_by_instance: HashMap<InstanceId, usize>,
    /// Canonical list of all current leaf `(InstanceId, aabb)` kept for fast threshold rebuilds.
    leaves_snapshot: HashMap<InstanceId, [f32; 6]>,
    rebuild_ratio_threshold: f32,
    pub refit_count: u64,
    pub transform_refit_count: u64,
    pub rebuild_count: u64,
}

impl Default for AssemblyBvh {
    fn default() -> Self {
        Self::new(DEFAULT_REBUILD_RATIO_THRESHOLD)
    }
}

impl AssemblyBvh {
    pub fn new(rebuild_ratio_threshold: f32) -> Self {
        Self {
            nodes: Vec::new(),
            root: None,
            leaf_by_instance: HashMap::new(),
            leaves_snapshot: HashMap::new(),
            rebuild_ratio_threshold: rebuild_ratio_threshold.clamp(0.01, 1.0),
            refit_count: 0,
            transform_refit_count: 0,
            rebuild_count: 0,
        }
    }

    /// Builds a fresh BVH from `(InstanceId, world_aabb)` items.
    pub fn build(items: &[(InstanceId, [f32; 6])]) -> Self {
        let mut bvh = Self::default();
        bvh.rebuild_from_slice(items);
        bvh
    }

    /// Performs a full top-down longest-axis median rebuild.
    pub fn rebuild_from_slice(&mut self, items: &[(InstanceId, [f32; 6])]) {
        self.nodes.clear();
        self.leaf_by_instance.clear();
        self.leaves_snapshot.clear();
        self.root = None;
        self.rebuild_count += 1;

        if items.is_empty() {
            return;
        }
        self.nodes.reserve(items.len() * 2);
        let mut work: Vec<(InstanceId, [f32; 6])> = Vec::with_capacity(items.len());
        for &(id, aabb) in items {
            self.leaves_snapshot.insert(id, aabb);
            work.push((id, aabb));
        }
        // Sort deterministically by InstanceId first so identical inputs yield identical trees.
        work.sort_by_key(|(id, _)| *id);
        let root_idx = self.build_recursive(&mut work, None);
        self.root = Some(root_idx);
    }

    fn build_recursive(
        &mut self,
        slice: &mut [(InstanceId, [f32; 6])],
        parent: Option<usize>,
    ) -> usize {
        if slice.len() == 1 {
            let (id, aabb) = slice[0];
            let idx = self.nodes.len();
            self.nodes.push(BvhNode {
                aabb,
                parent,
                left: usize::MAX,
                right: usize::MAX,
                instance_id: Some(id),
            });
            self.leaf_by_instance.insert(id, idx);
            return idx;
        }

        // Compute centroid bounds to choose split axis
        let mut cmin = [f32::INFINITY; 3];
        let mut cmax = [f32::NEG_INFINITY; 3];
        for &(_, bb) in slice.iter() {
            for ax in 0..3 {
                let c = aabb_center(bb, ax);
                cmin[ax] = cmin[ax].min(c);
                cmax[ax] = cmax[ax].max(c);
            }
        }
        let ext = [cmax[0] - cmin[0], cmax[1] - cmin[1], cmax[2] - cmin[2]];
        let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
            0
        } else if ext[1] >= ext[2] {
            1
        } else {
            2
        };

        let mid = slice.len() / 2;
        slice.select_nth_unstable_by(mid, |a, b| {
            aabb_center(a.1, axis)
                .partial_cmp(&aabb_center(b.1, axis))
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });

        let node_idx = self.nodes.len();
        self.nodes.push(BvhNode {
            aabb: [0.0; 6],
            parent,
            left: usize::MAX,
            right: usize::MAX,
            instance_id: None,
        });

        let (left_slice, right_slice) = slice.split_at_mut(mid);
        let left_idx = self.build_recursive(left_slice, Some(node_idx));
        let right_idx = self.build_recursive(right_slice, Some(node_idx));
        let merged = aabb_union(self.nodes[left_idx].aabb, self.nodes[right_idx].aabb);

        let node = &mut self.nodes[node_idx];
        node.left = left_idx;
        node.right = right_idx;
        node.aabb = merged;
        node_idx
    }

    /// Incrementally refits dirty leaves when topology is unchanged and dirty ratio <= threshold;
    /// otherwise performs a full rebuild. Returns `true` if a full rebuild was triggered.
    pub fn update_dirty(
        &mut self,
        dirty_updates: &[(InstanceId, [f32; 6])],
        all_items_if_topology_changed: Option<&[(InstanceId, [f32; 6])]>,
    ) -> bool {
        self.update_dirty_typed(dirty_updates, false, all_items_if_topology_changed)
    }

    /// Typed dirty update separating pure transform/pose sweeps (`transform_only = true`,
    /// which stay on fast O(k log N) refit without thrashing full rebuilds during joint motion)
    /// from structural/geometry edits (`transform_only = false`, subject to `rebuild_ratio_threshold`).
    pub fn update_dirty_typed(
        &mut self,
        dirty_updates: &[(InstanceId, [f32; 6])],
        transform_only: bool,
        all_items_if_topology_changed: Option<&[(InstanceId, [f32; 6])]>,
    ) -> bool {
        if let Some(all_items) = all_items_if_topology_changed {
            self.rebuild_from_slice(all_items);
            return true;
        }
        if dirty_updates.is_empty() {
            return false;
        }

        let leaf_count = self.leaf_by_instance.len();
        let mut unknown_leaf = false;
        for &(id, aabb) in dirty_updates {
            self.leaves_snapshot.insert(id, aabb);
            if !self.leaf_by_instance.contains_key(&id) {
                unknown_leaf = true;
            }
        }

        let dirty_ratio = (dirty_updates.len() as f32) / (leaf_count.max(1) as f32);
        let exceed_struct_threshold = !transform_only && dirty_ratio > self.rebuild_ratio_threshold;
        if unknown_leaf || self.root.is_none() || exceed_struct_threshold {
            let snapshot: Vec<(InstanceId, [f32; 6])> =
                self.leaves_snapshot.iter().map(|(&k, &v)| (k, v)).collect();
            self.rebuild_from_slice(&snapshot);
            return true;
        }

        // Incremental O(k log N) bottom-up refit
        for &(id, new_aabb) in dirty_updates {
            if let Some(&leaf_idx) = self.leaf_by_instance.get(&id) {
                self.nodes[leaf_idx].aabb = new_aabb;
                let mut cur = self.nodes[leaf_idx].parent;
                while let Some(p_idx) = cur {
                    let left_bb = self.nodes[self.nodes[p_idx].left].aabb;
                    let right_bb = self.nodes[self.nodes[p_idx].right].aabb;
                    let merged = aabb_union(left_bb, right_bb);
                    if self.nodes[p_idx].aabb == merged {
                        break;
                    }
                    self.nodes[p_idx].aabb = merged;
                    cur = self.nodes[p_idx].parent;
                }
            }
        }
        self.refit_count += 1;
        if transform_only {
            self.transform_refit_count += 1;
        }
        false
    }

    pub fn approx_bytes(&self) -> usize {
        self.nodes.len() * std::mem::size_of::<BvhNode>()
            + self.leaf_by_instance.len() * 16
            + self.leaves_snapshot.len() * 32
    }

    /// Queries all instances whose AABB overlaps `query_aabb` (with optional padding).
    pub fn query_aabb(&self, query_aabb: [f32; 6], pad_mm: f32) -> Vec<InstanceId> {
        let mut hits = Vec::new();
        let Some(root) = self.root else {
            return hits;
        };
        let mut stack = Vec::with_capacity(64);
        stack.push(root);
        while let Some(idx) = stack.pop() {
            let node = &self.nodes[idx];
            if !aabb_overlaps(node.aabb, query_aabb, pad_mm) {
                continue;
            }
            if let Some(id) = node.instance_id {
                hits.push(id);
            } else {
                stack.push(node.left);
                stack.push(node.right);
            }
        }
        hits.sort_unstable();
        hits
    }

    /// Broad-phase self-overlap query returning sorted, deduplicated `(a, b)` pairs (`a < b`).
    pub fn query_overlapping_pairs(&self, pad_mm: f32) -> Vec<(InstanceId, InstanceId)> {
        let mut pairs = Vec::new();
        let Some(root) = self.root else {
            return pairs;
        };
        self.self_collide(root, pad_mm, &mut pairs);
        pairs.sort_unstable();
        pairs.dedup();
        pairs
    }

    fn self_collide(&self, node_idx: usize, pad: f32, out: &mut Vec<(InstanceId, InstanceId)>) {
        let node = &self.nodes[node_idx];
        if node.instance_id.is_some() {
            return;
        }
        let l = node.left;
        let r = node.right;
        self.self_collide(l, pad, out);
        self.self_collide(r, pad, out);
        self.pair_collide(l, r, pad, out);
    }

    fn pair_collide(
        &self,
        a_idx: usize,
        b_idx: usize,
        pad: f32,
        out: &mut Vec<(InstanceId, InstanceId)>,
    ) {
        let a = &self.nodes[a_idx];
        let b = &self.nodes[b_idx];
        if !aabb_overlaps(a.aabb, b.aabb, pad) {
            return;
        }
        match (a.instance_id, b.instance_id) {
            (Some(ia), Some(ib)) => {
                if ia != ib {
                    out.push(if ia < ib { (ia, ib) } else { (ib, ia) });
                }
            }
            (Some(_), None) => {
                self.pair_collide(a_idx, b.left, pad, out);
                self.pair_collide(a_idx, b.right, pad, out);
            }
            (None, Some(_)) => {
                self.pair_collide(a.left, b_idx, pad, out);
                self.pair_collide(a.right, b_idx, pad, out);
            }
            (None, None) => {
                // Descend into the larger volume node first
                self.pair_collide(a.left, b.left, pad, out);
                self.pair_collide(a.left, b.right, pad, out);
                self.pair_collide(a.right, b.left, pad, out);
                self.pair_collide(a.right, b.right, pad, out);
            }
        }
    }

    pub fn stats(&self) -> AssemblyBvhStats {
        AssemblyBvhStats {
            leaf_count: self.leaf_by_instance.len(),
            node_count: self.nodes.len(),
            refit_count: self.refit_count,
            transform_refit_count: self.transform_refit_count,
            rebuild_count: self.rebuild_count,
            approx_bytes: self.approx_bytes(),
        }
    }
}
