//! Phase 2 Assembly DAG (`AssemblyDag`) separating `PartDefinition` (shared `Arc<CompiledNode>`)
//! from `InstanceNode` (`local_transform`, `world_transform`, `world_aabb`, two-class dirty flags),
//! supporting COW instance detaching, zero-geometry-recompute pose updates, incremental `AssemblyBvh`
//! synchronization, and cross-part semantic selector disambiguation (`instance_path + semantic + feature_id`).

use crate::assembly_bvh::{AssemblyBvh, InstanceId};
use crate::compile_cache::{
    fnv1a_bytes, fnv1a_combine, rank_selector_candidates, CompileCacheKey, CompiledNode,
    SemanticKind, SelectorCandidate,
};
use glam::{Mat4, Vec3};
use std::collections::HashMap;
use std::sync::Arc;

/// Stable identifier for a shared `PartDefinition`.
pub type PartDefId = u32;

/// Shared immutable geometry definition referenced by one or more `InstanceNode`s.
#[derive(Debug, Clone)]
pub struct PartDefinition {
    pub id: PartDefId,
    pub name: String,
    pub cache_key: CompileCacheKey,
    pub compiled: Arc<CompiledNode>,
    pub local_aabb: [f32; 6],
}

/// Two-class dirty tracking:
/// - `geometry`: parameter/feature edit requiring geometry/CompiledNode update.
/// - `transform`: joint/pose/explode change requiring ONLY transform + AABB + BVH update.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DirtyFlags {
    pub geometry: bool,
    pub transform: bool,
}

/// Lightweight instance node referencing a shared `PartDefinition` via `PartDefId`.
#[derive(Debug, Clone)]
pub struct InstanceNode {
    pub id: InstanceId,
    pub node_id: String,
    pub instance_path: String,
    pub parent: Option<InstanceId>,
    pub children: Vec<InstanceId>,
    pub part_def: Option<PartDefId>,
    pub local_transform: Mat4,
    pub world_transform: Mat4,
    pub world_aabb: [f32; 6],
    pub dirty: DirtyFlags,
}

/// Transforms a local AABB `[minx, miny, minz, maxx, maxy, maxz]` by an affine `Mat4` in O(1).
#[inline]
pub fn transform_aabb(local: [f32; 6], mat: Mat4) -> [f32; 6] {
    let xs = [local[0], local[3]];
    let ys = [local[1], local[4]];
    let zs = [local[2], local[5]];
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    for &x in &xs {
        for &y in &ys {
            for &z in &zs {
                let p = mat.transform_point3(Vec3::new(x, y, z));
                bmin[0] = bmin[0].min(p.x);
                bmin[1] = bmin[1].min(p.y);
                bmin[2] = bmin[2].min(p.z);
                bmax[0] = bmax[0].max(p.x);
                bmax[1] = bmax[1].max(p.y);
                bmax[2] = bmax[2].max(p.z);
            }
        }
    }
    [bmin[0], bmin[1], bmin[2], bmax[0], bmax[1], bmax[2]]
}

/// Provenance record tracking when an instance was COW-detached from a shared `PartDefinition`.
#[derive(Debug, Clone)]
pub struct DetachRecord {
    pub instance_id: InstanceId,
    pub instance_path: String,
    pub orig_def_name: String,
    pub new_def_name: String,
    pub edit_tag: String,
}

/// Hierarchical assembly DAG with instancing, COW detach, two-class dirty propagation, and BVH sync.
#[derive(Debug, Clone)]
pub struct AssemblyDag {
    part_defs: Vec<PartDefinition>,
    part_def_by_name: HashMap<String, PartDefId>,
    instances: Vec<InstanceNode>,
    instance_by_node_id: HashMap<String, InstanceId>,
    roots: Vec<InstanceId>,
    pub bvh: AssemblyBvh,
    topology_dirty: bool,
    detach_history: Vec<DetachRecord>,
    /// Counters for verifying zero-geometry-recompute on pose/transform updates.
    pub geometry_update_count: u64,
    pub transform_update_count: u64,
}

impl Default for AssemblyDag {
    fn default() -> Self {
        Self::new()
    }
}

impl AssemblyDag {
    pub fn new() -> Self {
        Self {
            part_defs: Vec::new(),
            part_def_by_name: HashMap::new(),
            instances: Vec::new(),
            instance_by_node_id: HashMap::new(),
            roots: Vec::new(),
            bvh: AssemblyBvh::default(),
            topology_dirty: true,
            detach_history: Vec::new(),
            geometry_update_count: 0,
            transform_update_count: 0,
        }
    }

    /// Registers or returns an existing `PartDefinition` sharing `Arc<CompiledNode>`.
    pub fn register_part_def(
        &mut self,
        name: impl Into<String>,
        cache_key: CompileCacheKey,
        compiled: Arc<CompiledNode>,
    ) -> PartDefId {
        let name_str = name.into();
        if let Some(&existing_id) = self.part_def_by_name.get(&name_str) {
            let def = &mut self.part_defs[existing_id as usize];
            def.local_aabb = compiled.bbox;
            def.cache_key = cache_key;
            def.compiled = compiled;
            return existing_id;
        }
        let id = self.part_defs.len() as PartDefId;
        let local_aabb = compiled.bbox;
        self.part_defs.push(PartDefinition {
            id,
            name: name_str.clone(),
            cache_key,
            compiled,
            local_aabb,
        });
        self.part_def_by_name.insert(name_str, id);
        id
    }

    /// Adds an `InstanceNode` under an optional parent, sharing `part_def` without copying geometry.
    pub fn add_instance(
        &mut self,
        node_id: impl Into<String>,
        parent: Option<InstanceId>,
        part_def: Option<PartDefId>,
        local_transform: Mat4,
    ) -> Result<InstanceId, String> {
        let nid = node_id.into();
        if self.instance_by_node_id.contains_key(&nid) {
            return Err(format!("Duplicate AssemblyDag instance node_id '{nid}'"));
        }
        let instance_path = match parent {
            Some(pid) => {
                let p = self
                    .instances
                    .get(pid as usize)
                    .ok_or_else(|| format!("Unknown parent InstanceId {pid}"))?;
                format!("{}/{}", p.instance_path, nid)
            }
            None => nid.clone(),
        };
        let id = self.instances.len() as InstanceId;
        self.instances.push(InstanceNode {
            id,
            node_id: nid.clone(),
            instance_path,
            parent,
            children: Vec::new(),
            part_def,
            local_transform,
            world_transform: Mat4::IDENTITY,
            world_aabb: [0.0; 6],
            dirty: DirtyFlags {
                geometry: false,
                transform: true,
            },
        });
        if let Some(pid) = parent {
            self.instances[pid as usize].children.push(id);
        } else {
            self.roots.push(id);
        }
        self.instance_by_node_id.insert(nid, id);
        self.topology_dirty = true;
        Ok(id)
    }

    pub fn part_def(&self, id: PartDefId) -> Option<&PartDefinition> {
        self.part_defs.get(id as usize)
    }

    pub fn part_defs(&self) -> &[PartDefinition] {
        &self.part_defs
    }

    pub fn instance(&self, id: InstanceId) -> Option<&InstanceNode> {
        self.instances.get(id as usize)
    }

    pub fn instance_by_name(&self, node_id: &str) -> Option<&InstanceNode> {
        self.instance_by_node_id
            .get(node_id)
            .and_then(|&id| self.instances.get(id as usize))
    }

    pub fn instances(&self) -> &[InstanceNode] {
        &self.instances
    }

    /// Transform-only dirty update (joint/pose/explode change). NEVER marks geometry dirty!
    pub fn set_local_transform(
        &mut self,
        inst_id: InstanceId,
        new_local: Mat4,
    ) -> Result<(), String> {
        if (inst_id as usize) >= self.instances.len() {
            return Err(format!("Unknown InstanceId {inst_id}"));
        }
        self.instances[inst_id as usize].local_transform = new_local;
        self.mark_transform_dirty_recursive(inst_id);
        Ok(())
    }

    fn mark_transform_dirty_recursive(&mut self, inst_id: InstanceId) {
        let mut stack = vec![inst_id];
        while let Some(cur) = stack.pop() {
            let node = &mut self.instances[cur as usize];
            node.dirty.transform = true;
            for &ch in &node.children {
                stack.push(ch);
            }
        }
    }

    /// Geometry-dirty update on a shared `PartDefinition`: updates its `Arc<CompiledNode>`
    /// and marks all referencing instances geometry-dirty so their AABBs & BVH refit.
    pub fn update_part_definition(
        &mut self,
        def_id: PartDefId,
        new_key: CompileCacheKey,
        new_compiled: Arc<CompiledNode>,
    ) -> Result<(), String> {
        let def = self
            .part_defs
            .get_mut(def_id as usize)
            .ok_or_else(|| format!("Unknown PartDefId {def_id}"))?;
        def.local_aabb = new_compiled.bbox;
        def.cache_key = new_key;
        def.compiled = new_compiled;
        self.geometry_update_count += 1;

        for inst in &mut self.instances {
            if inst.part_def == Some(def_id) {
                inst.dirty.geometry = true;
            }
        }
        Ok(())
    }

    /// Copy-on-Write detach: splits a single `InstanceNode` off its shared `PartDefinition`
    /// into a new independent `PartDefinition` with updated provenance and structured `CompileCacheKey`.
    /// All sibling instances remain bound to the original shared `Arc<CompiledNode>`.
    pub fn detach_instance_cow(
        &mut self,
        inst_id: InstanceId,
        edit_tag: &str,
        edit_params_hash: u64,
        edited_node: CompiledNode,
    ) -> Result<PartDefId, String> {
        let inst = self
            .instances
            .get(inst_id as usize)
            .ok_or_else(|| format!("Unknown InstanceId {inst_id}"))?;
        let orig_def_id = inst.part_def.ok_or_else(|| {
            format!("Instance '{}' has no PartDefinition to detach", inst.instance_path)
        })?;
        let orig_def = &self.part_defs[orig_def_id as usize];
        let inst_path = inst.instance_path.clone();

        // Build updated provenance & structured versioned cache key
        let mut updated = edited_node;
        let detach_marker = format!("cow_detach:{inst_path}:{edit_tag}");
        if !updated.source_features.contains(&orig_def.name) {
            updated.source_features.push(orig_def.name.clone());
        }
        if !updated.source_features.contains(&detach_marker) {
            updated.source_features.push(detach_marker);
        }

        let new_key = CompileCacheKey::new(
            "CowDetach",
            fnv1a_combine(fnv1a_bytes(edit_tag.as_bytes()), edit_params_hash),
            vec![orig_def.cache_key.digest()],
            orig_def.cache_key.relevant_flags,
        );

        let orig_def_name = orig_def.name.clone();
        let new_def_name = format!("{}__{}__{}", orig_def_name, inst.node_id, self.part_defs.len());
        let new_def_id = self.register_part_def(new_def_name.clone(), new_key, Arc::new(updated));

        self.instances[inst_id as usize].part_def = Some(new_def_id);
        self.instances[inst_id as usize].dirty.geometry = true;
        self.detach_history.push(DetachRecord {
            instance_id: inst_id,
            instance_path: inst_path,
            orig_def_name,
            new_def_name,
            edit_tag: edit_tag.to_string(),
        });
        self.geometry_update_count += 1;
        Ok(new_def_id)
    }

    /// Flushes dirty transforms and geometry AABBs in parent->child order and incrementally
    /// syncs `self.bvh` (refit if below threshold, full rebuild if topology changed or > threshold).
    /// Returns `(updated_instances, bvh_rebuilt)`.
    pub fn sync_transforms_and_bvh(&mut self) -> (usize, bool) {
        let mut dirty_bvh: Vec<(InstanceId, [f32; 6])> = Vec::new();
        let mut updated_count = 0usize;
        let mut any_geom_dirty = false;

        // Topological BFS/stack from roots so parents always update before children
        let mut stack: Vec<(InstanceId, Mat4, bool)> = self
            .roots
            .iter()
            .rev()
            .map(|&r| (r, Mat4::IDENTITY, false))
            .collect();

        while let Some((id, parent_world, ancestor_dirty)) = stack.pop() {
            let needs_xform = ancestor_dirty || self.instances[id as usize].dirty.transform;
            let needs_geom = self.instances[id as usize].dirty.geometry;
            if needs_geom {
                any_geom_dirty = true;
            }

            if needs_xform {
                let local = self.instances[id as usize].local_transform;
                self.instances[id as usize].world_transform = parent_world * local;
                self.instances[id as usize].dirty.transform = false;
                self.transform_update_count += 1;
            }

            let world = self.instances[id as usize].world_transform;
            if needs_xform || needs_geom || self.topology_dirty {
                if let Some(def_id) = self.instances[id as usize].part_def {
                    let local_bb = self.part_defs[def_id as usize].local_aabb;
                    let wbb = transform_aabb(local_bb, world);
                    self.instances[id as usize].world_aabb = wbb;
                    dirty_bvh.push((id, wbb));
                }
                self.instances[id as usize].dirty.geometry = false;
                updated_count += 1;
            }

            let children = self.instances[id as usize].children.clone();
            for ch in children.into_iter().rev() {
                stack.push((ch, world, needs_xform));
            }
        }

        let rebuilt = if self.topology_dirty {
            let all_leaves: Vec<(InstanceId, [f32; 6])> = self
                .instances
                .iter()
                .filter(|n| n.part_def.is_some())
                .map(|n| (n.id, n.world_aabb))
                .collect();
            self.topology_dirty = false;
            self.bvh.update_dirty(&[], Some(&all_leaves))
        } else {
            // Pure transform/pose updates use fast O(k log N) refit; geometry/structural updates enforce rebuild threshold.
            self.bvh.update_dirty_typed(&dirty_bvh, !any_geom_dirty, None)
        };

        (updated_count, rebuilt)
    }

    /// Broad-phase collision pair query using the synchronized `AssemblyBvh`.
    pub fn broad_phase_pairs(&self, pad_mm: f32) -> Vec<(InstanceId, InstanceId)> {
        self.bvh.query_overlapping_pairs(pad_mm)
    }

    /// Cross-part semantic selector disambiguation: returns ranked candidates carrying
    /// `instance_path`, `name` (semantic label), and `feature_id` so identical repeated parts
    /// (e.g. 50 instances all having `top_rim`) can be unambiguously addressed.
    pub fn rank_cross_part_candidates(
        &self,
        requested: &str,
        want_kind: SemanticKind,
        instance_filter: Option<&str>,
        max_results: usize,
    ) -> Vec<SelectorCandidate> {
        let mut all_cands: Vec<SelectorCandidate> = Vec::new();
        for inst in &self.instances {
            if let Some(filter) = instance_filter {
                if !inst.instance_path.contains(filter) && inst.node_id != filter {
                    continue;
                }
            }
            let Some(def_id) = inst.part_def else {
                continue;
            };
            let def = &self.part_defs[def_id as usize];
            let detach_note = self
                .detach_history
                .iter()
                .rev()
                .find(|d| d.instance_id == inst.id)
                .map(|d| format!(" [detached from '{}' via {}]", d.orig_def_name, d.edit_tag))
                .unwrap_or_default();
            let local_cands =
                rank_selector_candidates(requested, want_kind, &def.compiled.semantic_labels);
            for mut c in local_cands {
                c.instance_path = Some(inst.instance_path.clone());
                if c.feature_id.is_none() {
                    c.feature_id = Some(def.name.clone());
                }
                c.reason = format!("{} @ {}{}", c.reason, inst.instance_path, detach_note);
                all_cands.push(c);
            }
        }
        all_cands.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.instance_path.cmp(&b.instance_path))
                .then_with(|| a.name.cmp(&b.name))
        });
        all_cands.truncate(max_results.max(1));
        all_cands
    }

    pub fn detach_history(&self) -> &[DetachRecord] {
        &self.detach_history
    }

    /// Approximate total heap footprint of unique `PartDefinition`s + `InstanceNode` arena + `AssemblyBvh`.
    pub fn approx_bytes(&self) -> usize {
        let defs_bytes: usize = self
            .part_defs
            .iter()
            .map(|d| d.compiled.approx_bytes + d.name.len() + 64)
            .sum();
        let inst_bytes = self.instances.len() * (std::mem::size_of::<InstanceNode>() + 48);
        defs_bytes + inst_bytes + self.bvh.approx_bytes()
    }
}
