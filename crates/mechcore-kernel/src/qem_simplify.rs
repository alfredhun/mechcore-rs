//! Topology-Preserving Quadric Error Metrics (QEM) Mesh Simplification.
//!
//! Pure-Rust, zero-dependency `f64` Garland-Heckbert edge-collapse decimator with:
//! - Exact **Link Condition** check to guarantee 2-manifold watertight topology preservation
//! - Normal-flip and degenerate-triangle rejection guards
//! - Open-boundary edge locking
//! - CAD **FaceId seam & 3-plane corner locking** (preserves recovered analytical face
//!   boundaries and sharp creases so simplified meshes stay compatible with STEP recovery)
//! - Feature-preserving perpendicular barrier quadrics along crease/seam edges.

use crate::geo_kernel::GeoMesh;
use crate::mesh::Mesh;
use crate::topo_lineage::FaceId;
use glam::DVec3;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

/// Symmetric 4×4 quadric error matrix stored in upper-triangular form (10 `f64` scalars).
#[derive(Debug, Clone, Copy, Default)]
pub struct Quadric {
    pub a00: f64,
    pub a01: f64,
    pub a02: f64,
    pub a03: f64,
    pub a11: f64,
    pub a12: f64,
    pub a13: f64,
    pub a22: f64,
    pub a23: f64,
    pub a33: f64,
}

impl Quadric {
    /// Builds a plane quadric from `a*x + b*y + c*z + d = 0` weighted by `w`.
    #[inline]
    pub fn from_plane(a: f64, b: f64, c: f64, d: f64, w: f64) -> Self {
        Self {
            a00: w * a * a,
            a01: w * a * b,
            a02: w * a * c,
            a03: w * a * d,
            a11: w * b * b,
            a12: w * b * c,
            a13: w * b * d,
            a22: w * c * c,
            a23: w * c * d,
            a33: w * d * d,
        }
    }

    #[inline]
    pub fn add(&self, o: &Self) -> Self {
        Self {
            a00: self.a00 + o.a00,
            a01: self.a01 + o.a01,
            a02: self.a02 + o.a02,
            a03: self.a03 + o.a03,
            a11: self.a11 + o.a11,
            a12: self.a12 + o.a12,
            a13: self.a13 + o.a13,
            a22: self.a22 + o.a22,
            a23: self.a23 + o.a23,
            a33: self.a33 + o.a33,
        }
    }

    #[inline]
    pub fn add_assign(&mut self, o: &Self) {
        *self = self.add(o);
    }

    /// Evaluates quadratic error `v^T Q v >= 0` at 3D point `p`.
    #[inline]
    pub fn evaluate(&self, p: DVec3) -> f64 {
        let (x, y, z) = (p.x, p.y, p.z);
        let val = self.a00 * x * x
            + 2.0 * self.a01 * x * y
            + 2.0 * self.a02 * x * z
            + 2.0 * self.a03 * x
            + self.a11 * y * y
            + 2.0 * self.a12 * y * z
            + 2.0 * self.a13 * y
            + self.a22 * z * z
            + 2.0 * self.a23 * z
            + self.a33;
        val.max(0.0)
    }

    /// Solves the 3×3 linear system for the optimal collapse position, falling back to the
    /// best of `{v0, v1, midpoint}` when the quadric is singular or ill-conditioned.
    pub fn optimal_point(&self, v0: DVec3, v1: DVec3) -> (DVec3, f64) {
        let det = self.a00 * (self.a11 * self.a22 - self.a12 * self.a12)
            - self.a01 * (self.a01 * self.a22 - self.a12 * self.a02)
            + self.a02 * (self.a01 * self.a12 - self.a11 * self.a02);

        if det.abs() > 1e-12 {
            let inv = 1.0 / det;
            let c00 = self.a11 * self.a22 - self.a12 * self.a12;
            let c01 = -(self.a01 * self.a22 - self.a12 * self.a02);
            let c02 = self.a01 * self.a12 - self.a11 * self.a02;
            let c11 = self.a00 * self.a22 - self.a02 * self.a02;
            let c12 = -(self.a00 * self.a12 - self.a01 * self.a02);
            let c22 = self.a00 * self.a11 - self.a01 * self.a01;

            let bx = -self.a03;
            let by = -self.a13;
            let bz = -self.a23;

            let px = (c00 * bx + c01 * by + c02 * bz) * inv;
            let py = (c01 * bx + c11 * by + c12 * bz) * inv;
            let pz = (c02 * bx + c12 * by + c22 * bz) * inv;
            if px.is_finite() && py.is_finite() && pz.is_finite() {
                let p = DVec3::new(px, py, pz);
                let edge_len = (v1 - v0).length();
                let mid = (v0 + v1) * 0.5;
                // Guard against runaway extrapolation on nearly coplanar quadrics.
                if (p - mid).length() <= edge_len * 2.0 + 1e-6 {
                    return (p, self.evaluate(p));
                }
            }
        }

        let mid = (v0 + v1) * 0.5;
        let e0 = self.evaluate(v0);
        let e1 = self.evaluate(v1);
        let em = self.evaluate(mid);
        if em <= e0 && em <= e1 {
            (mid, em)
        } else if e0 <= e1 {
            (v0, e0)
        } else {
            (v1, e1)
        }
    }
}

/// Configuration for topology-preserving QEM mesh simplification.
#[derive(Debug, Clone)]
pub struct SimplifyOptions {
    /// Target fraction of input triangles to retain (e.g. `0.5` = 50%). Ignored if `target_triangles` is `Some`.
    pub target_ratio: f64,
    /// Explicit target triangle count (takes precedence over `target_ratio`).
    pub target_triangles: Option<usize>,
    /// Maximum allowed quadric error (`<= 0.0` disables error cap).
    pub max_error: f64,
    /// Lock open boundary vertices so mesh boundaries never deform.
    pub preserve_boundaries: bool,
    /// Preserve `GeoMesh::topo.tri_face_ids` CAD face boundaries and 3-face corners.
    pub preserve_face_boundaries: bool,
    /// Dihedral angle (degrees) above which an edge is treated as a sharp CAD crease.
    pub crease_angle_deg: f64,
    /// Weight multiplier for perpendicular seam/crease barrier planes.
    pub feature_weight: f64,
}

impl Default for SimplifyOptions {
    fn default() -> Self {
        Self {
            target_ratio: 0.5,
            target_triangles: None,
            max_error: 1e-1,
            preserve_boundaries: true,
            preserve_face_boundaries: true,
            crease_angle_deg: 30.0,
            feature_weight: 100.0,
        }
    }
}

/// Summary report returned by `simplify_geo_mesh` / `simplify_mesh`.
#[derive(Debug, Clone, Copy, Default)]
pub struct SimplifyReport {
    pub input_triangles: usize,
    pub output_triangles: usize,
    pub collapses_performed: usize,
    pub max_quadric_error: f64,
    pub watertight: bool,
}

#[derive(Debug, Clone, Copy)]
struct CollapseCandidate {
    cost: f64,
    u: usize,
    v: usize,
    ver_u: u32,
    ver_v: u32,
    target: DVec3,
}

impl PartialEq for CollapseCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.cost == other.cost && self.u == other.u && self.v == other.v
    }
}
impl Eq for CollapseCandidate {}
impl PartialOrd for CollapseCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for CollapseCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse ordering so BinaryHeap behaves as a min-heap on `cost`.
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.u.cmp(&self.u))
            .then_with(|| other.v.cmp(&self.v))
    }
}

struct SimpTri {
    verts: [usize; 3],
    alive: bool,
    face_id: FaceId,
    color: [u8; 3],
    material_id: u8,
}

#[inline]
fn tri_normal_area(p0: DVec3, p1: DVec3, p2: DVec3) -> (DVec3, f64) {
    let cross = (p1 - p0).cross(p2 - p0);
    let len = cross.length();
    if len > 1e-18 {
        (cross / len, 0.5 * len)
    } else {
        (DVec3::ZERO, 0.0)
    }
}

#[inline]
fn edge_pair(a: usize, b: usize) -> (usize, usize) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

/// Simplifies a `GeoMesh` using topology-preserving QEM edge collapses.
/// Preserves manifoldness (Link Condition), outward normals, open boundaries, sharp CAD creases,
/// 3-plane CAD corners, and `FaceId` face-boundary partitions.
pub fn simplify_geo_mesh(src: &GeoMesh, opts: &SimplifyOptions) -> (GeoMesh, SimplifyReport) {
    let input_tris = src.triangle_count();
    if input_tris <= 4 {
        let audit = src.audit_topology();
        return (
            src.clone(),
            SimplifyReport {
                input_triangles: input_tris,
                output_triangles: input_tris,
                collapses_performed: 0,
                max_quadric_error: 0.0,
                watertight: audit.is_watertight,
            },
        );
    }

    let target_tris = opts
        .target_triangles
        .unwrap_or_else(|| ((input_tris as f64) * opts.target_ratio.clamp(0.01, 1.0)).round() as usize)
        .max(4);
    if target_tris >= input_tris {
        let audit = src.audit_topology();
        return (
            src.clone(),
            SimplifyReport {
                input_triangles: input_tris,
                output_triangles: input_tris,
                collapses_performed: 0,
                max_quadric_error: 0.0,
                watertight: audit.is_watertight,
            },
        );
    }

    // 1. Spatial weld in f64 to build manifold vertex-triangle graph.
    let tol = src.adaptive_tol();
    let inv_grid = (1.0 / (tol.position_eps * 10.0)).clamp(1e4, 1e8);
    let mut weld_map: HashMap<[i64; 3], usize> = HashMap::with_capacity(src.vertex_count());
    let mut positions: Vec<DVec3> = Vec::with_capacity(src.vertex_count());
    let mut v_to_w: Vec<usize> = Vec::with_capacity(src.vertex_count());
    for &p in &src.positions {
        let key = [
            (p[0] * inv_grid).round() as i64,
            (p[1] * inv_grid).round() as i64,
            (p[2] * inv_grid).round() as i64,
        ];
        let wid = *weld_map.entry(key).or_insert_with(|| {
            let id = positions.len();
            positions.push(DVec3::from_array(p));
            id
        });
        v_to_w.push(wid);
    }

    let n_verts = positions.len();
    let has_face_ids = opts.preserve_face_boundaries
        && src.topo.tri_face_ids.len() == input_tris
        && src.topo.tri_face_ids.iter().any(|f| f.0 != 0);

    let mut tris: Vec<SimpTri> = Vec::with_capacity(input_tris);
    let mut vert_tris: Vec<Vec<usize>> = vec![Vec::new(); n_verts];
    let mut edge_tris: HashMap<(usize, usize), Vec<usize>> = HashMap::with_capacity(input_tris * 2);

    for (ti, chunk) in src.indices.chunks_exact(3).enumerate() {
        let a = v_to_w[chunk[0] as usize];
        let b = v_to_w[chunk[1] as usize];
        let c = v_to_w[chunk[2] as usize];
        if a == b || b == c || c == a {
            continue;
        }
        let idx = tris.len();
        let fid = if has_face_ids {
            src.topo.tri_face_ids[ti]
        } else {
            FaceId(0)
        };
        let color = src.colors.get(chunk[0] as usize).copied().unwrap_or([180; 3]);
        let mat = src.material_ids.get(chunk[0] as usize).copied().unwrap_or(0);
        tris.push(SimpTri {
            verts: [a, b, c],
            alive: true,
            face_id: fid,
            color,
            material_id: mat,
        });
        vert_tris[a].push(idx);
        vert_tris[b].push(idx);
        vert_tris[c].push(idx);
        edge_tris.entry(edge_pair(a, b)).or_default().push(idx);
        edge_tris.entry(edge_pair(b, c)).or_default().push(idx);
        edge_tris.entry(edge_pair(c, a)).or_default().push(idx);
    }

    // 2. Initialize vertex quadrics + classify boundary/crease/CAD-corner vertices.
    let mut quadrics: Vec<Quadric> = vec![Quadric::default(); n_verts];
    let mut tri_normals: Vec<DVec3> = Vec::with_capacity(tris.len());
    for t in &tris {
        let (n, area) = tri_normal_area(
            positions[t.verts[0]],
            positions[t.verts[1]],
            positions[t.verts[2]],
        );
        tri_normals.push(n);
        if area > 1e-18 {
            let d = -n.dot(positions[t.verts[0]]);
            let q = Quadric::from_plane(n.x, n.y, n.z, d, area);
            quadrics[t.verts[0]].add_assign(&q);
            quadrics[t.verts[1]].add_assign(&q);
            quadrics[t.verts[2]].add_assign(&q);
        }
    }

    let crease_cos = opts.crease_angle_deg.clamp(5.0, 175.0).to_radians().cos();
    let mut is_boundary = vec![false; n_verts];
    let mut seam_degree = vec![0u32; n_verts];
    let mut feature_edges: HashSet<(usize, usize)> = HashSet::new();

    for (&ek, adj) in &edge_tris {
        let (u, v) = ek;
        let is_open = adj.len() != 2;
        if is_open {
            is_boundary[u] = true;
            is_boundary[v] = true;
        }
        let is_feature = if is_open {
            true
        } else {
            let t0 = adj[0];
            let t1 = adj[1];
            let diff_face = has_face_ids && tris[t0].face_id != tris[t1].face_id;
            let sharp = tri_normals[t0].dot(tri_normals[t1]) < crease_cos;
            diff_face || sharp
        };
        if is_feature {
            feature_edges.insert(ek);
            seam_degree[u] += 1;
            seam_degree[v] += 1;
            let edge_vec = positions[v] - positions[u];
            let edge_len = edge_vec.length();
            if edge_len > 1e-12 && opts.feature_weight > 0.0 {
                // Add perpendicular barrier plane quadric to lock feature curve geometry.
                let n0 = tri_normals[adj[0]];
                let barrier_n = edge_vec.cross(n0).normalize_or_zero();
                if barrier_n.length_squared() > 0.5 {
                    let d = -barrier_n.dot(positions[u]);
                    let bq = Quadric::from_plane(
                        barrier_n.x,
                        barrier_n.y,
                        barrier_n.z,
                        d,
                        opts.feature_weight * edge_len,
                    );
                    quadrics[u].add_assign(&bq);
                    quadrics[v].add_assign(&bq);
                }
            }
        }
    }

    // Lock open boundaries (if enabled) and 3-plane CAD corners (`seam_degree >= 3`).
    let mut is_locked = vec![false; n_verts];
    let mut is_on_seam = vec![false; n_verts];
    for v in 0..n_verts {
        if (opts.preserve_boundaries && is_boundary[v]) || seam_degree[v] >= 3 {
            is_locked[v] = true;
        } else if seam_degree[v] >= 1 {
            is_on_seam[v] = true;
        }
    }

    let mut vert_alive = vec![true; n_verts];
    let mut vert_version = vec![0u32; n_verts];

    let evaluate_edge = |u: usize,
                         v: usize,
                         positions: &[DVec3],
                         quadrics: &[Quadric],
                         is_locked: &[bool],
                         is_on_seam: &[bool],
                         feature_edges: &HashSet<(usize, usize)>|
     -> Option<(DVec3, f64)> {
        if is_locked[u] && is_locked[v] {
            return None;
        }
        let q = quadrics[u].add(&quadrics[v]);
        let (target, cost) = if is_locked[u] {
            if is_on_seam[v] && !feature_edges.contains(&edge_pair(u, v)) {
                return None;
            }
            (positions[u], q.evaluate(positions[u]))
        } else if is_locked[v] {
            if is_on_seam[u] && !feature_edges.contains(&edge_pair(u, v)) {
                return None;
            }
            (positions[v], q.evaluate(positions[v]))
        } else if is_on_seam[u] && !is_on_seam[v] {
            (positions[u], q.evaluate(positions[u]))
        } else if !is_on_seam[u] && is_on_seam[v] {
            (positions[v], q.evaluate(positions[v]))
        } else if is_on_seam[u] && is_on_seam[v] {
            if !feature_edges.contains(&edge_pair(u, v)) {
                return None;
            }
            q.optimal_point(positions[u], positions[v])
        } else {
            q.optimal_point(positions[u], positions[v])
        };
        Some((target, cost))
    };

    // 3. Populate min-heap with initial collapsible edges.
    let mut heap: BinaryHeap<CollapseCandidate> = BinaryHeap::with_capacity(edge_tris.len());
    for &(u, v) in edge_tris.keys() {
        if let Some((target, cost)) = evaluate_edge(
            u,
            v,
            &positions,
            &quadrics,
            &is_locked,
            &is_on_seam,
            &feature_edges,
        ) {
            heap.push(CollapseCandidate {
                cost,
                u,
                v,
                ver_u: 0,
                ver_v: 0,
                target,
            });
        }
    }

    let mut alive_tris = tris.len();
    let mut collapses = 0usize;
    let mut max_err_seen = 0.0f64;

    // 4. Main edge-collapse loop.
    while alive_tris > target_tris {
        let Some(cand) = heap.pop() else {
            break;
        };
        if opts.max_error > 0.0 && cand.cost > opts.max_error {
            break;
        }
        let (u, v) = (cand.u, cand.v);
        if !vert_alive[u]
            || !vert_alive[v]
            || vert_version[u] != cand.ver_u
            || vert_version[v] != cand.ver_v
        {
            continue;
        }

        // Gather active incident triangles and neighbor sets for Link Condition check.
        let mut neighbors_u: HashSet<usize> = HashSet::new();
        let mut neighbors_v: HashSet<usize> = HashSet::new();
        let mut shared_tris: Vec<usize> = Vec::new();
        for &ti in &vert_tris[u] {
            if !tris[ti].alive {
                continue;
            }
            let tv = tris[ti].verts;
            if tv.contains(&v) {
                shared_tris.push(ti);
            }
            for &w in &tv {
                if w != u {
                    neighbors_u.insert(w);
                }
            }
        }
        if shared_tris.is_empty() || shared_tris.len() > 2 {
            continue;
        }
        for &ti in &vert_tris[v] {
            if !tris[ti].alive {
                continue;
            }
            for &w in &tris[ti].verts {
                if w != v {
                    neighbors_v.insert(w);
                }
            }
        }

        // Exact topological Link Condition: common neighbors must equal the opposite vertices
        // of the shared triangles only (prevents non-manifold fins & pinch vertices).
        let common_count = neighbors_u.intersection(&neighbors_v).count();
        if common_count != shared_tris.len() {
            continue;
        }
        // Prevent pinching two boundary vertices across an interior edge.
        if is_boundary[u] && is_boundary[v] && shared_tris.len() != 1 {
            continue;
        }

        // Normal-flip & degenerate-triangle guard on all surviving incident triangles.
        let p_new = cand.target;
        let mut flip_or_degen = false;
        for &ti in vert_tris[u].iter().chain(vert_tris[v].iter()) {
            if !tris[ti].alive || shared_tris.contains(&ti) {
                continue;
            }
            let tv = tris[ti].verts;
            let (old_n, old_area) = tri_normal_area(positions[tv[0]], positions[tv[1]], positions[tv[2]]);
            let np = [
                if tv[0] == u || tv[0] == v { p_new } else { positions[tv[0]] },
                if tv[1] == u || tv[1] == v { p_new } else { positions[tv[1]] },
                if tv[2] == u || tv[2] == v { p_new } else { positions[tv[2]] },
            ];
            let (new_n, new_area) = tri_normal_area(np[0], np[1], np[2]);
            if new_area <= 1e-12 || (old_area > 1e-12 && old_n.dot(new_n) < 0.25) {
                flip_or_degen = true;
                break;
            }
        }
        if flip_or_degen {
            continue;
        }

        // Commit collapse: merge `v` into `u`.
        for &ti in &shared_tris {
            if tris[ti].alive {
                tris[ti].alive = false;
                alive_tris -= 1;
            }
        }
        positions[u] = p_new;
        let qv = quadrics[v];
        quadrics[u].add_assign(&qv);
        is_locked[u] = is_locked[u] || is_locked[v];
        is_on_seam[u] = is_on_seam[u] || is_on_seam[v];
        is_boundary[u] = is_boundary[u] || is_boundary[v];
        vert_alive[v] = false;
        vert_version[u] = vert_version[u].wrapping_add(1);

        // Redirect surviving triangles of `v` to `u` and transfer feature edge memberships.
        let moved_tris = std::mem::take(&mut vert_tris[v]);
        for ti in moved_tris {
            if !tris[ti].alive {
                continue;
            }
            for slot in &mut tris[ti].verts {
                if *slot == v {
                    *slot = u;
                }
            }
            vert_tris[u].push(ti);
        }
        vert_tris[u].retain(|&ti| tris[ti].alive);

        let mut new_neighbors: HashSet<usize> = HashSet::new();
        for &ti in &vert_tris[u] {
            for &w in &tris[ti].verts {
                if w != u && vert_alive[w] {
                    if feature_edges.remove(&edge_pair(v, w)) {
                        feature_edges.insert(edge_pair(u, w));
                    }
                    new_neighbors.insert(w);
                }
            }
        }
        feature_edges.remove(&edge_pair(u, v));

        // Re-evaluate edges incident to `u`.
        for w in new_neighbors {
            let (eu, ev) = edge_pair(u, w);
            if let Some((target, cost)) = evaluate_edge(
                eu,
                ev,
                &positions,
                &quadrics,
                &is_locked,
                &is_on_seam,
                &feature_edges,
            ) {
                heap.push(CollapseCandidate {
                    cost,
                    u: eu,
                    v: ev,
                    ver_u: vert_version[eu],
                    ver_v: vert_version[ev],
                    target,
                });
            }
        }

        collapses += 1;
        max_err_seen = max_err_seen.max(cand.cost);
    }

    // 5. Rebuild compact GeoMesh preserving FaceId tags, colors, and materials.
    let mut out = GeoMesh::with_capacity(alive_tris * 3, alive_tris * 3);
    let mut out_face_ids: Vec<FaceId> = Vec::with_capacity(alive_tris);

    for t in &tris {
        if !t.alive {
            continue;
        }
        let p0 = positions[t.verts[0]];
        let p1 = positions[t.verts[1]];
        let p2 = positions[t.verts[2]];
        let (n, area) = tri_normal_area(p0, p1, p2);
        if area <= 1e-14 {
            continue;
        }
        let na = n.to_array();
        let i0 = out.push_vertex_with_mat(p0.to_array(), na, t.color, t.material_id);
        let i1 = out.push_vertex_with_mat(p1.to_array(), na, t.color, t.material_id);
        let i2 = out.push_vertex_with_mat(p2.to_array(), na, t.color, t.material_id);
        out.push_triangle(i0, i1, i2);
        if has_face_ids {
            out_face_ids.push(t.face_id);
        }
    }

    if has_face_ids {
        let mut face_tri_map: HashMap<FaceId, Vec<usize>> = HashMap::new();
        for (ti, &fid) in out_face_ids.iter().enumerate() {
            if fid.0 != 0 {
                face_tri_map.entry(fid).or_default().push(ti);
            }
        }
        out.topo.tri_face_ids = out_face_ids;
        for f in &src.topo.faces {
            if let Some(new_tris) = face_tri_map.remove(&f.id) {
                let mut cloned = f.clone();
                cloned.triangle_indices = new_tris;
                cloned.loops.clear();
                out.topo.faces.push(cloned);
            }
        }
    }

    let audit = out.audit_topology();
    let report = SimplifyReport {
        input_triangles: input_tris,
        output_triangles: out.triangle_count(),
        collapses_performed: collapses,
        max_quadric_error: max_err_seen,
        watertight: audit.is_watertight,
    };
    (out, report)
}

/// Convenience wrapper for `f32` `Mesh` simplification via the `f64` QEM kernel.
pub fn simplify_mesh(src: &Mesh, opts: &SimplifyOptions) -> (Mesh, SimplifyReport) {
    let geo = GeoMesh::from_mesh(src);
    let (out_geo, report) = simplify_geo_mesh(&geo, opts);
    (out_geo.to_mesh(), report)
}
