//! Global double-precision (`f64`) geometric kernel and scale-adaptive tolerances.
//!
//! All exact CSG, AABB analytical booleans, and layered CDT modeling run in `f64`
//! (`GeoMesh`) with tolerances scaled to the model bounding-box diagonal, and only
//! narrow to render-ready `f32` (`Mesh`) at the visualization / export boundary.

use crate::mesh::Mesh;
use crate::topo_lineage::TopoMap;
use glam::{DVec3, Vec3};
use std::collections::HashMap;

/// Bounding-box-scaled tolerances for `f64` geometric predicates and welding.
#[derive(Debug, Clone, Copy)]
pub struct AdaptiveTol {
    pub diag: f64,
    pub position_eps: f64,
    pub coplanar_eps: f64,
    pub area_eps: f64,
    pub angle_cos_eps: f64,
}

impl AdaptiveTol {
    /// Computes adaptive tolerances from a model's axis-aligned bounding box.
    #[inline]
    pub fn from_aabb(min: DVec3, max: DVec3) -> Self {
        let diag = if min.is_finite() && max.is_finite() {
            (max - min).length().max(1.0)
        } else {
            1.0
        };
        Self {
            diag,
            position_eps: (diag * 1e-9).clamp(1e-12, 1e-4),
            coplanar_eps: (diag * 1e-8).clamp(1e-11, 1e-4),
            area_eps: (diag * diag * 1e-12).clamp(1e-18, 1e-6),
            angle_cos_eps: 1e-7,
        }
    }

    /// Computes combined adaptive tolerances across two bounding boxes.
    #[inline]
    pub fn from_aabbs(min_a: DVec3, max_a: DVec3, min_b: DVec3, max_b: DVec3) -> Self {
        Self::from_aabb(min_a.min(min_b), max_a.max(max_b))
    }
}

/// Pure `f64` directed half-edge topology audit result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeoTopologyAudit {
    pub is_watertight: bool,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub degenerate_triangles: usize,
    pub triangle_count: usize,
}

/// Double-precision (`f64`) procedural geometry container (zero UV).
#[derive(Debug, Clone, Default)]
pub struct GeoMesh {
    pub positions: Vec<[f64; 3]>,
    pub normals: Vec<[f64; 3]>,
    pub colors: Vec<[u8; 3]>,
    pub material_ids: Vec<u8>,
    pub indices: Vec<u32>,
    /// Optional persistent topological identity, surface parameters, and Boolean lineage.
    pub topo: TopoMap,
}

impl GeoMesh {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn with_capacity(vertex_cap: usize, index_cap: usize) -> Self {
        Self {
            positions: Vec::with_capacity(vertex_cap),
            normals: Vec::with_capacity(vertex_cap),
            colors: Vec::with_capacity(vertex_cap),
            material_ids: Vec::with_capacity(vertex_cap),
            indices: Vec::with_capacity(index_cap),
            topo: TopoMap::default(),
        }
    }

    #[inline]
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    #[inline]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    #[inline]
    pub fn push_vertex_with_mat(
        &mut self,
        pos: [f64; 3],
        normal: [f64; 3],
        color: [u8; 3],
        material_id: u8,
    ) -> u32 {
        let idx =
            u32::try_from(self.positions.len()).expect("GeoMesh vertex count exceeds u32::MAX");
        self.positions.push(pos);
        self.normals.push(normal);
        self.colors.push(color);
        self.material_ids.push(material_id);
        idx
    }

    #[inline]
    pub fn push_triangle(&mut self, a: u32, b: u32, c: u32) {
        self.indices.push(a);
        self.indices.push(b);
        self.indices.push(c);
    }

    /// Overrides the material ID for every vertex in this mesh.
    #[inline]
    pub fn set_material_id(&mut self, mat_id: u8) {
        if self.material_ids.len() != self.positions.len() {
            self.material_ids.resize(self.positions.len(), mat_id);
        }
        self.material_ids.fill(mat_id);
    }

    /// Appends another `GeoMesh` into `self`, rebasing indices.
    pub fn append(&mut self, other: &GeoMesh) {
        let orig_len = self.positions.len();
        let new_len = orig_len
            .checked_add(other.positions.len())
            .expect("GeoMesh::append vertex count overflow");
        assert!(
            new_len <= u32::MAX as usize,
            "GeoMesh::append exceeds u32::MAX vertices ({new_len})"
        );
        let base = orig_len as u32;

        self.normals.resize(orig_len, [0.0, 0.0, 1.0]);
        self.colors.resize(orig_len, [186, 192, 198]);
        self.material_ids.resize(orig_len, 0);

        self.positions.extend_from_slice(&other.positions);
        if other.normals.len() == other.positions.len() {
            self.normals.extend_from_slice(&other.normals);
        } else {
            self.normals.resize(new_len, [0.0, 0.0, 1.0]);
        }
        if other.colors.len() == other.positions.len() {
            self.colors.extend_from_slice(&other.colors);
        } else {
            self.colors.resize(new_len, [186, 192, 198]);
        }
        if other.material_ids.len() == other.positions.len() {
            self.material_ids.extend_from_slice(&other.material_ids);
        } else {
            self.material_ids.resize(new_len, 0);
        }

        self.indices.reserve(other.indices.len());
        for &idx in &other.indices {
            self.indices.push(base + idx);
        }
    }

    /// Widens a render `f32` `Mesh` into a double-precision `GeoMesh`.
    pub fn from_mesh(mesh: &Mesh) -> Self {
        let v_count = mesh.positions.len();
        let mut out = Self::with_capacity(v_count, mesh.indices.len());
        for i in 0..v_count {
            let p = mesh.positions[i];
            let n = mesh.normals.get(i).copied().unwrap_or([0.0, 0.0, 1.0]);
            let c = mesh.colors.get(i).copied().unwrap_or([186, 192, 198]);
            let m = mesh.material_ids.get(i).copied().unwrap_or(0);
            out.positions.push([p[0] as f64, p[1] as f64, p[2] as f64]);
            out.normals.push([n[0] as f64, n[1] as f64, n[2] as f64]);
            out.colors.push(c);
            out.material_ids.push(m);
        }
        out.indices.extend_from_slice(&mesh.indices);
        out
    }

    /// Converts double-precision `GeoMesh` into a render/export `f32` `Mesh`.
    pub fn to_mesh(&self) -> Mesh {
        let v_count = self.positions.len();
        let mut out = Mesh::with_capacity(v_count, self.indices.len());
        for i in 0..v_count {
            let p = self.positions[i];
            let n = self.normals.get(i).copied().unwrap_or([0.0, 0.0, 1.0]);
            let nv = DVec3::from_array(n);
            let n_unit = if nv.is_finite() && nv.length_squared() > 1e-24 {
                nv.normalize().as_vec3().to_array()
            } else {
                Vec3::Z.to_array()
            };
            let c = self.colors.get(i).copied().unwrap_or([186, 192, 198]);
            let m = self.material_ids.get(i).copied().unwrap_or(0);
            out.push_vertex_with_mat([p[0] as f32, p[1] as f32, p[2] as f32], n_unit, c, m);
        }
        out.indices.extend_from_slice(&self.indices);
        out
    }

    /// Computes exact `f64` AABB `(min, max)`, skipping non-finite coordinates.
    pub fn compute_aabb(&self) -> (DVec3, DVec3) {
        if self.positions.is_empty() {
            return (DVec3::ZERO, DVec3::ZERO);
        }
        let mut min_v = DVec3::splat(f64::INFINITY);
        let mut max_v = DVec3::splat(f64::NEG_INFINITY);
        let mut any = false;
        for &p in &self.positions {
            let v = DVec3::from_array(p);
            if !v.is_finite() {
                continue;
            }
            min_v = min_v.min(v);
            max_v = max_v.max(v);
            any = true;
        }
        if !any {
            (DVec3::ZERO, DVec3::ZERO)
        } else {
            (min_v, max_v)
        }
    }

    /// Computes scale-adaptive geometric tolerances for this mesh.
    #[inline]
    pub fn adaptive_tol(&self) -> AdaptiveTol {
        let (min_v, max_v) = self.compute_aabb();
        AdaptiveTol::from_aabb(min_v, max_v)
    }

    /// Computes signed enclosed volume in `f64` (mm³).
    pub fn signed_volume(&self) -> f64 {
        let mut vol6 = 0.0;
        for tri in self.indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= self.positions.len()
                || i1 >= self.positions.len()
                || i2 >= self.positions.len()
            {
                continue;
            }
            let a = DVec3::from_array(self.positions[i0]);
            let b = DVec3::from_array(self.positions[i1]);
            let c = DVec3::from_array(self.positions[i2]);
            vol6 += a.dot(b.cross(c));
        }
        vol6 / 6.0
    }

    /// Pure `f64` watertightness and manifoldness audit using adaptive spatial welding.
    pub fn audit_topology(&self) -> GeoTopologyAudit {
        audit_surface(&self.positions, &self.indices, |p| p, false)
    }

    /// Validate the actual positions written to STL, with exact matching
    /// across material seams. Reject a fold introduced by rounding too.
    pub(crate) fn renderable(&self) -> bool {
        let round = |p: [f64; 3]| p.map(|x| (x as f32) as f64);
        if !audit_surface(&self.positions, &self.indices, round, true).is_watertight {
            return false;
        }
        self.rounding_preserves_faces()
    }

    pub(crate) fn rounding_preserves_faces(&self) -> bool {
        let round = |p: [f64; 3]| p.map(|x| (x as f32) as f64);
        self.indices.chunks_exact(3).all(|t| {
            let p = [t[0], t[1], t[2]].map(|id| self.positions[id as usize]);
            let normal = |[a, b, c]: [[f64; 3]; 3]| {
                let [a, b, c] = [a, b, c].map(DVec3::from_array);
                (b - a).cross(c - a)
            };
            normal(p).dot(normal(p.map(round))) > 0.
        })
    }

    /// Topology-preserving cleanup of microscopic short edges and zero-area sliver triangles.
    ///
    /// Operates on exact position clusters so hard-edge attribute splits stay welded together
    /// without opening cracks:
    /// 1. Link-condition-verified edge collapse on micro-edges (`< short_eps`) or the shortest
    ///    edge of degenerate triangles (`area2 < area2_floor`).
    /// 2. Zero-drift diagonal edge flip on obtuse collinear triangles whose edges are all long.
    /// Returns the number of degenerate triangles eliminated.
    pub fn cleanup_micro_slivers(&mut self) -> usize {
        use std::collections::HashSet;

        let tri_count = self.indices.len() / 3;
        if tri_count == 0 || self.indices.len() % 3 != 0 || self.positions.is_empty() {
            return 0;
        }
        if self
            .indices
            .iter()
            .any(|&i| (i as usize) >= self.positions.len())
        {
            return 0;
        }

        let tol = self.adaptive_tol();
        // Bound the repair radius for collapsed render geometry,
        // while clamping by bounding-box diagonal so sub-millimeter micro-parts are never over-collapsed.
        let micro_edge_eps = (tol.position_eps * 20.0).max(1.5e-3).min(tol.diag * 1e-4);
        let sliver_edge_eps = 2.0e-2_f64.min(tol.diag * 1e-3).max(micro_edge_eps);
        let micro_edge_sq = micro_edge_eps * micro_edge_eps;
        let sliver_edge_sq = sliver_edge_eps * sliver_edge_eps;
        let area2_floor = (tol.area_eps * 2.0)
            .max(2.0e-6)
            .min(tol.diag * tol.diag * 1e-8)
            .max(tol.area_eps);

        // Build exact-position clusters so attribute-split hard-edge vertices move in lockstep.
        let mut pos_key_map: HashMap<[u64; 3], u32> = HashMap::with_capacity(self.positions.len());
        let mut vert_cluster: Vec<u32> = Vec::with_capacity(self.positions.len());
        let mut cluster_pos: Vec<DVec3> = Vec::new();
        let mut cluster_members: Vec<Vec<usize>> = Vec::new();

        for (vi, &p) in self.positions.iter().enumerate() {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return 0;
            }
            // Pure f64 bit-exact key (normalizing -0.0 to +0.0) so hard-edge duplicates stay locked in f64.
            let key = [
                if p[0] == 0.0 { 0u64 } else { p[0].to_bits() },
                if p[1] == 0.0 { 0u64 } else { p[1].to_bits() },
                if p[2] == 0.0 { 0u64 } else { p[2].to_bits() },
            ];
            let cid = *pos_key_map.entry(key).or_insert_with(|| {
                let id = cluster_pos.len() as u32;
                cluster_pos.push(DVec3::from_array(p));
                cluster_members.push(Vec::new());
                id
            });
            vert_cluster.push(cid);
            cluster_members[cid as usize].push(vi);
        }

        // Fast check: if no degenerate triangle and no micro-edge exists, return immediately.
        let mut needs_work = false;
        for tri in self.indices.chunks_exact(3) {
            let (c0, c1, c2) = (
                vert_cluster[tri[0] as usize],
                vert_cluster[tri[1] as usize],
                vert_cluster[tri[2] as usize],
            );
            if c0 == c1 || c1 == c2 || c2 == c0 {
                needs_work = true;
                break;
            }
            let (a, b, c) = (
                cluster_pos[c0 as usize],
                cluster_pos[c1 as usize],
                cluster_pos[c2 as usize],
            );
            let area2 = (b - a).cross(c - a).length();
            if area2 < area2_floor
                || (b - a).length_squared() < micro_edge_sq
                || (c - b).length_squared() < micro_edge_sq
                || (a - c).length_squared() < micro_edge_sq
            {
                needs_work = true;
                break;
            }
        }
        if !needs_work {
            return 0;
        }

        let mut tris: Vec<[u32; 3]> = self
            .indices
            .chunks_exact(3)
            .map(|t| [t[0], t[1], t[2]])
            .collect();
        let mut active: Vec<bool> = vec![true; tris.len()];
        let mut removed = 0usize;

        // Union-find over cluster IDs for O(1) cluster remapping.
        let mut c_parent: Vec<u32> = (0..cluster_pos.len() as u32).collect();
        let find_c = |parent: &mut [u32], mut x: u32| -> u32 {
            while parent[x as usize] != x {
                let p = parent[x as usize];
                parent[x as usize] = parent[p as usize];
                x = p;
            }
            x
        };

        // Pass 1: Link-condition-verified micro-edge & sliver shortest-edge collapse.
        for _pass in 0..8 {
            let nc = cluster_pos.len();
            let mut c_tris: Vec<Vec<usize>> = vec![Vec::new(); nc];
            let mut c_adj: Vec<HashSet<u32>> = vec![HashSet::new(); nc];
            let mut candidates: Vec<(f64, u32, u32)> = Vec::new();

            for (ti, t) in tris.iter().enumerate() {
                if !active[ti] {
                    continue;
                }
                let c0 = find_c(&mut c_parent, vert_cluster[t[0] as usize]);
                let c1 = find_c(&mut c_parent, vert_cluster[t[1] as usize]);
                let c2 = find_c(&mut c_parent, vert_cluster[t[2] as usize]);
                if c0 == c1 || c1 == c2 || c2 == c0 {
                    active[ti] = false;
                    removed += 1;
                    continue;
                }
                let cs = [c0, c1, c2];
                for k in 0..3 {
                    let u = cs[k];
                    let v = cs[(k + 1) % 3];
                    c_tris[u as usize].push(ti);
                    c_adj[u as usize].insert(v);
                    c_adj[v as usize].insert(u);
                }
                let p0 = cluster_pos[c0 as usize];
                let p1 = cluster_pos[c1 as usize];
                let p2 = cluster_pos[c2 as usize];
                let d01 = (p1 - p0).length_squared();
                let d12 = (p2 - p1).length_squared();
                let d20 = (p0 - p2).length_squared();
                let area2 = (p1 - p0).cross(p2 - p0).length();

                for (d, u, v) in [(d01, c0, c1), (d12, c1, c2), (d20, c2, c0)] {
                    if d < micro_edge_sq {
                        let (a, b) = if u < v { (u, v) } else { (v, u) };
                        candidates.push((d, a, b));
                    }
                }
                if area2 < area2_floor {
                    let (dmin, u, v) = if d01 <= d12 && d01 <= d20 {
                        (d01, c0, c1)
                    } else if d12 <= d20 {
                        (d12, c1, c2)
                    } else {
                        (d20, c2, c0)
                    };
                    if dmin < sliver_edge_sq {
                        let (a, b) = if u < v { (u, v) } else { (v, u) };
                        candidates.push((dmin, a, b));
                    }
                }
            }

            if candidates.is_empty() {
                break;
            }
            candidates.sort_by(|a, b| a.0.total_cmp(&b.0));

            let mut touched: Vec<bool> = vec![false; nc];
            let mut collapsed_any = false;

            for (_len_sq, u_raw, v_raw) in candidates {
                let u = find_c(&mut c_parent, u_raw);
                let v = find_c(&mut c_parent, v_raw);
                if u == v || touched[u as usize] || touched[v as usize] {
                    continue;
                }
                if !c_adj[u as usize].contains(&v) {
                    continue;
                }
                // Manifold Link Condition: u and v must share exactly 2 common neighbors.
                let common = c_adj[u as usize].intersection(&c_adj[v as usize]).count();
                if common != 2 {
                    continue;
                }

                // Verify no surviving triangle incident to u flips its normal.
                let target_pos = cluster_pos[v as usize];
                let mut valid = true;
                for &ti in &c_tris[u as usize] {
                    if !active[ti] {
                        continue;
                    }
                    let t = tris[ti];
                    let c0 = find_c(&mut c_parent, vert_cluster[t[0] as usize]);
                    let c1 = find_c(&mut c_parent, vert_cluster[t[1] as usize]);
                    let c2 = find_c(&mut c_parent, vert_cluster[t[2] as usize]);
                    if c0 == v || c1 == v || c2 == v {
                        continue; // Incident to collapsed edge (u, v): will be removed cleanly.
                    }
                    let old_p = [
                        cluster_pos[c0 as usize],
                        cluster_pos[c1 as usize],
                        cluster_pos[c2 as usize],
                    ];
                    let old_n = (old_p[1] - old_p[0]).cross(old_p[2] - old_p[0]);
                    let old_len = old_n.length();
                    let new_p = [
                        if c0 == u { target_pos } else { old_p[0] },
                        if c1 == u { target_pos } else { old_p[1] },
                        if c2 == u { target_pos } else { old_p[2] },
                    ];
                    let new_n = (new_p[1] - new_p[0]).cross(new_p[2] - new_p[0]);
                    let new_len = new_n.length();
                    if old_len > area2_floor && new_len > 1e-18 && old_n.dot(new_n) <= 0.0 {
                        valid = false;
                        break;
                    }
                }
                if !valid {
                    continue;
                }

                // Perform collapse u -> v: move all hard-edge vertices of cluster u to cluster v's position.
                c_parent[u as usize] = v;
                for &vi in &cluster_members[u as usize] {
                    self.positions[vi] = target_pos.to_array();
                }
                let moved = std::mem::take(&mut cluster_members[u as usize]);
                cluster_members[v as usize].extend(moved);

                for &ti in &c_tris[u as usize] {
                    if !active[ti] {
                        continue;
                    }
                    let t = tris[ti];
                    let c0 = find_c(&mut c_parent, vert_cluster[t[0] as usize]);
                    let c1 = find_c(&mut c_parent, vert_cluster[t[1] as usize]);
                    let c2 = find_c(&mut c_parent, vert_cluster[t[2] as usize]);
                    if c0 == c1 || c1 == c2 || c2 == c0 {
                        active[ti] = false;
                        removed += 1;
                    }
                }

                touched[u as usize] = true;
                touched[v as usize] = true;
                for &nb in &c_adj[u as usize] {
                    touched[nb as usize] = true;
                }
                for &nb in &c_adj[v as usize] {
                    touched[nb as usize] = true;
                }
                collapsed_any = true;
            }

            if !collapsed_any {
                break;
            }
        }

        // Pass 2: Zero-drift diagonal edge flip for remaining obtuse collinear triangles
        // (all 3 edges long, area2 < area2_floor).
        for _flip_pass in 0..4 {
            let mut dir_edge_tri: HashMap<(u32, u32), (usize, usize)> =
                HashMap::with_capacity(tris.len() * 3);
            let mut undir_edges: HashSet<(u32, u32)> = HashSet::with_capacity(tris.len() * 2);
            let mut bad_tris: Vec<usize> = Vec::new();

            for (ti, t) in tris.iter().enumerate() {
                if !active[ti] {
                    continue;
                }
                let cs = [
                    find_c(&mut c_parent, vert_cluster[t[0] as usize]),
                    find_c(&mut c_parent, vert_cluster[t[1] as usize]),
                    find_c(&mut c_parent, vert_cluster[t[2] as usize]),
                ];
                if cs[0] == cs[1] || cs[1] == cs[2] || cs[2] == cs[0] {
                    active[ti] = false;
                    removed += 1;
                    continue;
                }
                for k in 0..3 {
                    let u = cs[k];
                    let v = cs[(k + 1) % 3];
                    dir_edge_tri.insert((u, v), (ti, k));
                    let ek = if u < v { (u, v) } else { (v, u) };
                    undir_edges.insert(ek);
                }
                let p0 = cluster_pos[cs[0] as usize];
                let p1 = cluster_pos[cs[1] as usize];
                let p2 = cluster_pos[cs[2] as usize];
                if (p1 - p0).cross(p2 - p0).length() < area2_floor {
                    bad_tris.push(ti);
                }
            }

            if bad_tris.is_empty() {
                break;
            }

            let mut flipped_any = false;
            let mut tri_used: Vec<bool> = vec![false; tris.len()];
            for ti in bad_tris {
                if !active[ti] || tri_used[ti] {
                    continue;
                }
                let t1 = tris[ti];
                let cs1 = [
                    find_c(&mut c_parent, vert_cluster[t1[0] as usize]),
                    find_c(&mut c_parent, vert_cluster[t1[1] as usize]),
                    find_c(&mut c_parent, vert_cluster[t1[2] as usize]),
                ];
                let ps1 = [
                    cluster_pos[cs1[0] as usize],
                    cluster_pos[cs1[1] as usize],
                    cluster_pos[cs1[2] as usize],
                ];
                // Find longest edge k of the obtuse triangle.
                let lens = [
                    (ps1[1] - ps1[0]).length_squared(),
                    (ps1[2] - ps1[1]).length_squared(),
                    (ps1[0] - ps1[2]).length_squared(),
                ];
                let k_long = if lens[0] >= lens[1] && lens[0] >= lens[2] {
                    0
                } else if lens[1] >= lens[2] {
                    1
                } else {
                    2
                };
                let u = cs1[k_long];
                let v = cs1[(k_long + 1) % 3];
                let b_c = cs1[(k_long + 2) % 3];

                // Neighbor triangle across opposite directed edge (v, u)
                let Some(&(tj, k2)) = dir_edge_tri.get(&(v, u)) else {
                    continue;
                };
                if tj == ti || !active[tj] || tri_used[tj] {
                    continue;
                }
                let t2 = tris[tj];
                let cs2 = [
                    find_c(&mut c_parent, vert_cluster[t2[0] as usize]),
                    find_c(&mut c_parent, vert_cluster[t2[1] as usize]),
                    find_c(&mut c_parent, vert_cluster[t2[2] as usize]),
                ];
                let d_c = cs2[(k2 + 2) % 3];
                if d_c == b_c {
                    continue;
                }
                let bd_key = if b_c < d_c { (b_c, d_c) } else { (d_c, b_c) };
                if undir_edges.contains(&bd_key) {
                    continue;
                }

                // T1 = (u, v, b), T2 = (v, u, d) => flip to (u, d, b) and (d, v, b)
                let pu = cluster_pos[u as usize];
                let pv = cluster_pos[v as usize];
                let pb = cluster_pos[b_c as usize];
                let pd = cluster_pos[d_c as usize];
                let n2 = (pu - pv).cross(pd - pv);
                let na = (pd - pu).cross(pb - pu);
                let nb = (pv - pd).cross(pb - pd);
                if na.length() < area2_floor || nb.length() < area2_floor {
                    continue;
                }
                if n2.length() > area2_floor && (na.dot(n2) <= 0.0 || nb.dot(n2) <= 0.0) {
                    continue;
                }

                let vu = t1[k_long];
                let vv = t1[(k_long + 1) % 3];
                let vb = t1[(k_long + 2) % 3];
                let vd = t2[(k2 + 2) % 3];
                tris[ti] = [vu, vd, vb];
                tris[tj] = [vd, vv, vb];
                tri_used[ti] = true;
                tri_used[tj] = true;
                undir_edges.insert(bd_key);
                flipped_any = true;
                removed += 1;
            }
            if !flipped_any {
                break;
            }
        }

        if removed > 0 {
            let mut remap: Vec<u32> = vec![u32::MAX; self.positions.len()];
            let mut new_pos = Vec::with_capacity(self.positions.len());
            let mut new_norm = Vec::with_capacity(self.normals.len());
            let mut new_col = Vec::with_capacity(self.colors.len());
            let mut new_mat = Vec::with_capacity(self.material_ids.len());
            let mut new_indices = Vec::with_capacity(self.indices.len());
            for (ti, t) in tris.iter().enumerate() {
                if !active[ti] {
                    continue;
                }
                for &old_v in t {
                    let ov = old_v as usize;
                    let nv = if remap[ov] == u32::MAX {
                        let id = new_pos.len() as u32;
                        remap[ov] = id;
                        new_pos.push(self.positions[ov]);
                        new_norm.push(self.normals.get(ov).copied().unwrap_or([0.0, 0.0, 1.0]));
                        new_col.push(self.colors.get(ov).copied().unwrap_or([186, 192, 198]));
                        new_mat.push(self.material_ids.get(ov).copied().unwrap_or(0));
                        id
                    } else {
                        remap[ov]
                    };
                    new_indices.push(nv);
                }
            }
            self.positions = new_pos;
            self.normals = new_norm;
            self.colors = new_col;
            self.material_ids = new_mat;
            self.indices = new_indices;
            self.topo = Default::default();
        }
        removed
    }

    /// Recovers analytical surfaces (`Plane`/`Cylinder`/`Cone`/`Sphere`/`Torus`),
    /// boundary curves (`Line`/`Circle`), and persistent `FaceId`/`EdgeId` into `self.topo`.
    pub fn recover_topology(&mut self, source_part: &str) -> &TopoMap {
        self.topo = crate::surface_recovery::recover_topology(self, source_part);
        &self.topo
    }

    /// Computes a recovered `TopoMap` without mutating `self`.
    pub fn compute_topology(&self, source_part: &str) -> TopoMap {
        crate::surface_recovery::recover_topology(self, source_part)
    }
}

// Shared scale and orientation rules for f64 geometry and per-part inspection.
// Exact mode additionally refuses to bridge a crack during STL validation.
pub(crate) fn audit_surface<P: Copy>(
    points: &[P],
    indices: &[u32],
    convert: impl Fn(P) -> [f64; 3],
    exact: bool,
) -> GeoTopologyAudit {
    let n = indices.len() / 3;
    let mut stats = GeoTopologyAudit {
        triangle_count: n,
        is_watertight: false,
        degenerate_triangles: 0,
        boundary_edges: 0,
        non_manifold_edges: 0,
    };
    if n == 0 || indices.len() % 3 != 0 {
        stats.degenerate_triangles = usize::from(!indices.is_empty());
        return stats;
    }
    let mut min = DVec3::splat(f64::INFINITY);
    let mut max = -min;
    for &id in indices {
        let Some(&point) = points.get(id as usize) else {
            stats.degenerate_triangles = n;
            return stats;
        };
        let p = DVec3::from_array(convert(point));
        if !p.is_finite() {
            stats.degenerate_triangles = n;
            return stats;
        }
        min = min.min(p);
        max = max.max(p);
    }
    let tol = AdaptiveTol::from_aabb(min, max);
    let scale = (1. / (tol.position_eps * 10.)).clamp(1e4, 1e8);
    let mut ids = HashMap::with_capacity(points.len().min(n));
    let mut edges = Vec::with_capacity(indices.len());
    // Avoid allocating a full scene worth of IDs per small part.
    let mut cached = if points.len() <= indices.len() * 2 {
        vec![u32::MAX; points.len()]
    } else {
        Vec::new()
    };
    for t in indices.chunks_exact(3) {
        let [a, b, c] =
            [t[0], t[1], t[2]].map(|id| DVec3::from_array(convert(points[id as usize])));
        let mut weld = |id: u32, p: DVec3| {
            if let Some(&v) = cached.get(id as usize) {
                if v != u32::MAX {
                    return v;
                }
            }
            let key = if exact {
                p.to_array().map(|v| (v + 0.).to_bits())
            } else {
                ((p - min) * scale)
                    .to_array()
                    .map(|v| (v.round() + 0.).to_bits())
            };
            let next = ids.len() as u32;
            let v = *ids.entry(key).or_insert(next);
            if let Some(dst) = cached.get_mut(id as usize) {
                *dst = v
            }
            v
        };
        let (i, j, k) = (weld(t[0], a), weld(t[1], b), weld(t[2], c));
        if i == j || j == k || i == k {
            stats.degenerate_triangles += 1;
            continue;
        }
        let area = (b - a).cross(c - a).length_squared();
        if !area.is_finite() || area <= tol.area_eps * tol.area_eps {
            stats.degenerate_triangles += 1;
            // Keep edge incidence independent of the area diagnostic.
        }
        for (u, v) in [(i, j), (j, k), (k, i)] {
            let pair = ((u.min(v) as u64) << 32) | u.max(v) as u64;
            edges.push((pair << 1) | u64::from(u > v));
        }
    }
    edges.sort_unstable();
    for group in edges.chunk_by(|a, b| a >> 1 == b >> 1) {
        if group.len() == 1 {
            stats.boundary_edges += 1
        } else if group.len() != 2 || group[0] == group[1] {
            stats.non_manifold_edges += 1
        }
    }
    stats.is_watertight = stats.degenerate_triangles == 0
        && stats.boundary_edges == 0
        && stats.non_manifold_edges == 0;
    stats
}
