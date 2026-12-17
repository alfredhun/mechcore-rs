//! Solid booleans: 2D profile CDT, manifold and rational arrangement engines,
//! then the local BVH / adaptive-predicate / winding classifier for inputs
//! that cannot be processed as closed solids.

use crate::geo_kernel::{AdaptiveTol, GeoMesh};
use crate::mesh::Mesh;
use crate::predicates::{orient2d, orient3d};
use crate::schema::BooleanKind;
use crate::winding::triangle_solid_angle_f64;
use glam::{DVec2, DVec3};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

const AABB_PAD: f64 = 1e-5;
const BVH_LEAF_LIMIT: usize = 8;
const COPLANAR_DIST_TOL: f64 = 1e-5;
const EDGE_QUANT_SCALE: f64 = 1e4;
const SLIVER_AREA2_EPS: f64 = 1e-12;

type Seg3D = (DVec3, DVec3);
type QuantPos = (i64, i64, i64);
type EdgeKey = (QuantPos, QuantPos);

/// Outcome metadata returned by `boolean_meshes_robust` for transactional audit & rollback.
#[derive(Debug, Clone, Copy)]
pub struct BooleanAudit {
    pub input_target_tris: u32,
    pub input_tool_tris: u32,
    pub output_triangles: u32,
    pub retried: bool,
    pub perturbed_eps_mm: f32,
}

#[derive(Clone, Copy)]
struct Aabb {
    min: DVec3,
    max: DVec3,
}

impl Aabb {
    #[inline]
    fn from_min_max(min: DVec3, max: DVec3) -> Self {
        Self { min, max }
    }

    #[inline]
    fn from_point(p: DVec3) -> Self {
        Self { min: p, max: p }
    }

    #[inline]
    fn from_tri(v0: DVec3, v1: DVec3, v2: DVec3) -> Self {
        Self {
            min: v0.min(v1).min(v2),
            max: v0.max(v1).max(v2),
        }
    }

    #[inline]
    fn padded(&self, pad: f64) -> Self {
        let p = DVec3::splat(pad);
        Self {
            min: self.min - p,
            max: self.max + p,
        }
    }

    #[inline]
    fn union(&self, other: &Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    #[inline]
    fn center(&self) -> DVec3 {
        (self.min + self.max) * 0.5
    }

    #[inline]
    fn overlaps(&self, other: &Self) -> bool {
        self.max.x >= other.min.x
            && other.max.x >= self.min.x
            && self.max.y >= other.min.y
            && other.max.y >= self.min.y
            && self.max.z >= other.min.z
            && other.max.z >= self.min.z
    }
}

struct BvhNode {
    bounds: Aabb,
    left: usize,
    right: usize,
    start: usize,
    count: usize,
}

struct AabbBvh {
    nodes: Vec<BvhNode>,
    indices: Vec<usize>,
    tri_aabbs: Vec<Aabb>,
}

impl AabbBvh {
    fn build(tris: &[InputTri]) -> Self {
        let tri_aabbs: Vec<Aabb> = tris.iter().map(|t| t.aabb).collect();
        let mut indices: Vec<usize> = (0..tris.len()).collect();
        let mut nodes = Vec::with_capacity(tris.len().saturating_mul(2).max(1));
        if !tris.is_empty() {
            Self::build_recursive(&mut nodes, &mut indices, &tri_aabbs, 0, tris.len());
        }
        Self {
            nodes,
            indices,
            tri_aabbs,
        }
    }

    fn build_recursive(
        nodes: &mut Vec<BvhNode>,
        indices: &mut [usize],
        tri_aabbs: &[Aabb],
        start: usize,
        end: usize,
    ) -> usize {
        let mut bounds = tri_aabbs[indices[start]];
        let mut c_min = bounds.center();
        let mut c_max = c_min;
        for &idx in &indices[(start + 1)..end] {
            let b = tri_aabbs[idx];
            bounds = bounds.union(&b);
            let c = b.center();
            c_min = c_min.min(c);
            c_max = c_max.max(c);
        }

        let count = end - start;
        let node_idx = nodes.len();
        nodes.push(BvhNode {
            bounds,
            left: 0,
            right: 0,
            start,
            count,
        });

        if count <= BVH_LEAF_LIMIT {
            return node_idx;
        }

        let extent = c_max - c_min;
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };

        let axis_span = match axis {
            0 => extent.x,
            1 => extent.y,
            _ => extent.z,
        };
        if axis_span < 1e-12 {
            return node_idx;
        }

        let mid_offset = count / 2;
        indices[start..end].select_nth_unstable_by(mid_offset, |&a, &b| {
            let ca = tri_aabbs[a].center();
            let cb = tri_aabbs[b].center();
            let va = match axis {
                0 => ca.x,
                1 => ca.y,
                _ => ca.z,
            };
            let vb = match axis {
                0 => cb.x,
                1 => cb.y,
                _ => cb.z,
            };
            va.total_cmp(&vb)
        });

        let mid = start + mid_offset;
        let left = Self::build_recursive(nodes, indices, tri_aabbs, start, mid);
        let right = Self::build_recursive(nodes, indices, tri_aabbs, mid, end);
        nodes[node_idx].left = left;
        nodes[node_idx].right = right;
        nodes[node_idx].count = 0;
        node_idx
    }

    fn query_overlaps(&self, query: &Aabb, out: &mut Vec<usize>) {
        out.clear();
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = Vec::with_capacity(64);
        stack.push(0usize);
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni];
            if !node.bounds.overlaps(query) {
                continue;
            }
            if node.count > 0 {
                let end = node.start + node.count;
                for &tri_idx in &self.indices[node.start..end] {
                    if self.tri_aabbs[tri_idx].overlaps(query) {
                        out.push(tri_idx);
                    }
                }
            } else {
                stack.push(node.left);
                stack.push(node.right);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct TriVertex {
    pos: DVec3,
    normal: DVec3,
    color: [u8; 3],
    material_id: u8,
}

#[derive(Clone, Copy)]
struct InputTri {
    verts: [TriVertex; 3],
    face_normal: DVec3,
    aabb: Aabb,
}

#[derive(Clone, Copy)]
struct SubTri {
    verts: [TriVertex; 3],
    face_normal: DVec3,
    /// `cut_edges[i]` is true when edge `(verts[i], verts[(i + 1) % 3])` lies on an intersection cut.
    cut_edges: [bool; 3],
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TriClass {
    Outside,
    Inside,
    CoplanarSame,
    CoplanarOpp,
}

/// 2D projection frame preserving CCW winding for a 3D triangle with `face_normal`.
#[derive(Clone, Copy)]
struct Proj2D {
    drop_axis: u8,
    flip_axes: bool,
}

impl Proj2D {
    #[inline]
    fn from_normal(n: DVec3) -> Self {
        let ax = n.x.abs();
        let ay = n.y.abs();
        let az = n.z.abs();
        if az >= ax && az >= ay {
            Self {
                drop_axis: 2,
                flip_axes: n.z < 0.0,
            }
        } else if ax >= ay {
            Self {
                drop_axis: 0,
                flip_axes: n.x < 0.0,
            }
        } else {
            Self {
                drop_axis: 1,
                flip_axes: n.y < 0.0,
            }
        }
    }

    #[inline]
    fn project(&self, p: DVec3) -> DVec2 {
        let (u, v) = match self.drop_axis {
            0 => (p.y, p.z),
            1 => (p.z, p.x),
            _ => (p.x, p.y),
        };
        if self.flip_axes {
            DVec2::new(v, u)
        } else {
            DVec2::new(u, v)
        }
    }
}

#[inline]
fn sign_f64(v: f64) -> i8 {
    if v > 0.0 {
        1
    } else if v < 0.0 {
        -1
    } else {
        0
    }
}

#[inline]
fn quantize_pos(p: DVec3) -> QuantPos {
    (
        (p.x * EDGE_QUANT_SCALE).round() as i64,
        (p.y * EDGE_QUANT_SCALE).round() as i64,
        (p.z * EDGE_QUANT_SCALE).round() as i64,
    )
}

#[inline]
fn make_edge_key(a: DVec3, b: DVec3) -> EdgeKey {
    let ka = quantize_pos(a);
    let kb = quantize_pos(b);
    if ka <= kb {
        (ka, kb)
    } else {
        (kb, ka)
    }
}

/// Clips 2D segment `(s0, s1)` (with 3D endpoints `(p0, p1)`) against CCW 2D triangle `tri_2d`
/// using exact `orient2d`. Returns the clipped 3D segment if non-degenerate.
fn clip_coplanar_edge_against_tri(
    s0: DVec2,
    s1: DVec2,
    p0: DVec3,
    p1: DVec3,
    tri_2d: [DVec2; 3],
) -> Option<Seg3D> {
    let mut t_lo = 0.0f64;
    let mut t_hi = 1.0f64;

    for k in 0..3 {
        let ea = tri_2d[k];
        let eb = tri_2d[(k + 1) % 3];
        let o0 = orient2d(ea.to_array(), eb.to_array(), s0.to_array());
        let o1 = orient2d(ea.to_array(), eb.to_array(), s1.to_array());
        let elen = (eb - ea).length().max(1e-12);
        let tol = 1e-10 * elen;

        if o0 < -tol && o1 < -tol {
            return None;
        }
        if o0 >= -tol && o1 >= -tol {
            continue;
        }
        let denom = o0 - o1;
        if denom.abs() < 1e-24 {
            continue;
        }
        let t = (o0 / denom).clamp(0.0, 1.0);
        if o0 < 0.0 {
            t_lo = t_lo.max(t);
        } else {
            t_hi = t_hi.min(t);
        }
        if t_lo >= t_hi {
            return None;
        }
    }

    if t_hi - t_lo <= 1e-9 {
        return None;
    }
    let q0 = p0.lerp(p1, t_lo);
    let q1 = p0.lerp(p1, t_hi);
    if (q1 - q0).length_squared() <= 1e-18 {
        return None;
    }
    Some((q0, q1))
}

/// Computes the 1D intersection interval of triangle `tri` with an opposing plane, given
/// exact `orient3d` values `o` and signs `s`, projected onto line direction `dir`.
fn tri_plane_interval(
    tri: &InputTri,
    o: [f64; 3],
    s: [i8; 3],
    dir: DVec3,
) -> Option<(DVec3, f64, DVec3, f64)> {
    let mut pts = [DVec3::ZERO; 6];
    let mut count = 0usize;

    for k in 0..3 {
        if s[k] == 0 && count < 6 {
            pts[count] = tri.verts[k].pos;
            count += 1;
        }
    }
    for i in 0..3 {
        let j = (i + 1) % 3;
        if (s[i] > 0 && s[j] < 0) || (s[i] < 0 && s[j] > 0) {
            let denom = o[i] - o[j];
            if denom.abs() > 0.0 && count < 6 {
                let t = (o[i] / denom).clamp(0.0, 1.0);
                pts[count] = tri.verts[i].pos.lerp(tri.verts[j].pos, t);
                count += 1;
            }
        }
    }

    if count == 0 {
        return None;
    }

    let mut min_p = pts[0];
    let mut max_p = pts[0];
    let mut min_t = pts[0].dot(dir);
    let mut max_t = min_t;
    for p in &pts[1..count] {
        let t = p.dot(dir);
        if t < min_t {
            min_t = t;
            min_p = *p;
        }
        if t > max_t {
            max_t = t;
            max_p = *p;
        }
    }
    Some((min_p, min_t, max_p, max_t))
}

/// Exact Shewchuk `orient3d` triangle-triangle intersection.
/// Appends resulting cut segments into `out_a` (for `tri_a`) and `out_b` (for `tri_b`).
fn intersect_tri_pair(
    tri_a: &InputTri,
    tri_b: &InputTri,
    out_a: &mut Vec<Seg3D>,
    out_b: &mut Vec<Seg3D>,
) {
    let a0 = tri_a.verts[0].pos.to_array();
    let a1 = tri_a.verts[1].pos.to_array();
    let a2 = tri_a.verts[2].pos.to_array();
    let b0 = tri_b.verts[0].pos.to_array();
    let b1 = tri_b.verts[1].pos.to_array();
    let b2 = tri_b.verts[2].pos.to_array();

    let oa = [
        orient3d(b0, b1, b2, a0),
        orient3d(b0, b1, b2, a1),
        orient3d(b0, b1, b2, a2),
    ];
    let sa = [sign_f64(oa[0]), sign_f64(oa[1]), sign_f64(oa[2])];
    if (sa[0] > 0 && sa[1] > 0 && sa[2] > 0) || (sa[0] < 0 && sa[1] < 0 && sa[2] < 0) {
        return;
    }

    let ob = [
        orient3d(a0, a1, a2, b0),
        orient3d(a0, a1, a2, b1),
        orient3d(a0, a1, a2, b2),
    ];
    let sb = [sign_f64(ob[0]), sign_f64(ob[1]), sign_f64(ob[2])];
    if (sb[0] > 0 && sb[1] > 0 && sb[2] > 0) || (sb[0] < 0 && sb[1] < 0 && sb[2] < 0) {
        return;
    }

    // Coplanar case: all 3 vertices of either triangle lie on the opposing plane.
    if (sa[0] == 0 && sa[1] == 0 && sa[2] == 0) || (sb[0] == 0 && sb[1] == 0 && sb[2] == 0) {
        let proj_a = Proj2D::from_normal(tri_a.face_normal);
        let a_2d = [
            proj_a.project(tri_a.verts[0].pos),
            proj_a.project(tri_a.verts[1].pos),
            proj_a.project(tri_a.verts[2].pos),
        ];
        // Ensure a_2d is CCW
        let a_ccw = if orient2d(a_2d[0].to_array(), a_2d[1].to_array(), a_2d[2].to_array()) >= 0.0 {
            a_2d
        } else {
            [a_2d[0], a_2d[2], a_2d[1]]
        };
        for k in 0..3 {
            let p0 = tri_b.verts[k].pos;
            let p1 = tri_b.verts[(k + 1) % 3].pos;
            if let Some(seg) = clip_coplanar_edge_against_tri(
                proj_a.project(p0),
                proj_a.project(p1),
                p0,
                p1,
                a_ccw,
            ) {
                out_a.push(seg);
            }
        }

        let proj_b = Proj2D::from_normal(tri_b.face_normal);
        let b_2d = [
            proj_b.project(tri_b.verts[0].pos),
            proj_b.project(tri_b.verts[1].pos),
            proj_b.project(tri_b.verts[2].pos),
        ];
        let b_ccw = if orient2d(b_2d[0].to_array(), b_2d[1].to_array(), b_2d[2].to_array()) >= 0.0 {
            b_2d
        } else {
            [b_2d[0], b_2d[2], b_2d[1]]
        };
        for k in 0..3 {
            let p0 = tri_a.verts[k].pos;
            let p1 = tri_a.verts[(k + 1) % 3].pos;
            if let Some(seg) = clip_coplanar_edge_against_tri(
                proj_b.project(p0),
                proj_b.project(p1),
                p0,
                p1,
                b_ccw,
            ) {
                out_b.push(seg);
            }
        }
        return;
    }

    // Transversal intersection along the line of intersection of the two planes.
    let dir = tri_a.face_normal.cross(tri_b.face_normal);
    if dir.length_squared() < 1e-20 {
        return;
    }

    let Some((pa_min, ta_min, pa_max, ta_max)) = tri_plane_interval(tri_a, oa, sa, dir) else {
        return;
    };
    let Some((pb_min, tb_min, pb_max, tb_max)) = tri_plane_interval(tri_b, ob, sb, dir) else {
        return;
    };

    let lo = ta_min.max(tb_min);
    let hi = ta_max.min(tb_max);

    // Near-grazing transversal pairs (where f64 interval overlap is within 1e-8 of zero)
    // are certified using unrounded exact LPI (Line-Plane Intersection) indirect predicates
    // so double-rounding cannot introduce false positives or drop tight crossings.
    if (hi - lo).abs() <= 1e-8 {
        if let Some((ep0, ep1)) = exact_lpi_tri_pair_segment(tri_a, tri_b, sa, sb) {
            out_a.push((ep0, ep1));
            out_b.push((ep0, ep1));
        }
        return;
    }
    if hi - lo <= 1e-12 {
        return;
    }

    let p0 = if ta_min >= tb_min { pa_min } else { pb_min };
    let p1 = if ta_max <= tb_max { pa_max } else { pb_max };
    if (p1 - p0).length_squared() <= 1e-18 {
        return;
    }

    out_a.push((p0, p1));
    out_b.push((p0, p1));
}

/// Exact indirect-predicate fallback for near-grazing transversal triangle pairs.
/// Certifies edge-triangle crossings with unrounded `ImplicitPoint3D::Lpi` points and
/// orders endpoints deterministically via exact `cmp_lex_indirect`.
fn exact_lpi_tri_pair_segment(
    tri_a: &InputTri,
    tri_b: &InputTri,
    sa: [i8; 3],
    sb: [i8; 3],
) -> Option<Seg3D> {
    use crate::implicit_predicates::{
        cmp_lex_indirect, point_in_triangle_3d_indirect, segment_intersects_triangle_lpi,
        ImplicitPoint3D,
    };

    let a = [
        tri_a.verts[0].pos.to_array(),
        tri_a.verts[1].pos.to_array(),
        tri_a.verts[2].pos.to_array(),
    ];
    let b = [
        tri_b.verts[0].pos.to_array(),
        tri_b.verts[1].pos.to_array(),
        tri_b.verts[2].pos.to_array(),
    ];

    let mut hits: Vec<ImplicitPoint3D> = Vec::with_capacity(8);
    for k in 0..3 {
        if sa[k] == 0 {
            let p = ImplicitPoint3D::Explicit(a[k]);
            if point_in_triangle_3d_indirect(&p, b[0], b[1], b[2]) {
                hits.push(p);
            }
        }
        if sb[k] == 0 {
            let p = ImplicitPoint3D::Explicit(b[k]);
            if point_in_triangle_3d_indirect(&p, a[0], a[1], a[2]) {
                hits.push(p);
            }
        }
        if let Some(lpi) = segment_intersects_triangle_lpi(a[k], a[(k + 1) % 3], b[0], b[1], b[2]) {
            hits.push(lpi);
        }
        if let Some(lpi) = segment_intersects_triangle_lpi(b[k], b[(k + 1) % 3], a[0], a[1], a[2]) {
            hits.push(lpi);
        }
    }
    if hits.len() < 2 {
        return None;
    }

    // Order exact implicit endpoints lexicographically without premature rounding.
    let mut min_idx = 0usize;
    let mut max_idx = 0usize;
    for i in 1..hits.len() {
        if cmp_lex_indirect(&hits[i], &hits[min_idx]) == Some(std::cmp::Ordering::Less) {
            min_idx = i;
        }
        if cmp_lex_indirect(&hits[i], &hits[max_idx]) == Some(std::cmp::Ordering::Greater) {
            max_idx = i;
        }
    }
    if min_idx == max_idx {
        return None;
    }
    let p0 = DVec3::from_array(hits[min_idx].approx_f64()?);
    let p1 = DVec3::from_array(hits[max_idx].approx_f64()?);
    if (p1 - p0).length_squared() <= 1e-18 {
        return None;
    }
    Some((p0, p1))
}

fn process_tri_a_intersections(
    ti: usize,
    tris_a: &[InputTri],
    tris_b: &[InputTri],
    bvh_b: &AabbBvh,
) -> Option<(usize, Vec<Seg3D>, Vec<(usize, Seg3D)>)> {
    let tri_a = &tris_a[ti];
    let mut hits = Vec::new();
    bvh_b.query_overlaps(&tri_a.aabb.padded(AABB_PAD), &mut hits);
    if hits.is_empty() {
        return None;
    }
    let mut local_a = Vec::new();
    let mut local_b = Vec::new();
    let mut tmp_b = Vec::new();
    for uj in hits {
        tmp_b.clear();
        intersect_tri_pair(tri_a, &tris_b[uj], &mut local_a, &mut tmp_b);
        for seg in &tmp_b {
            local_b.push((uj, *seg));
        }
    }
    if local_a.is_empty() && local_b.is_empty() {
        None
    } else {
        Some((ti, local_a, local_b))
    }
}

/// Deduplicates and splits mutually crossing 2D cut segments at their exact `orient2d` intersections.
fn prepare_2d_cut_segments(raw_cuts: &[Seg3D], proj: Proj2D) -> Vec<(DVec2, DVec2)> {
    let mut unique: Vec<(DVec2, DVec2)> = Vec::with_capacity(raw_cuts.len());
    for &(p3, q3) in raw_cuts {
        let p = proj.project(p3);
        let q = proj.project(q3);
        if (q - p).length_squared() <= 1e-16 {
            continue;
        }
        let dup = unique.iter().any(|&(u, v)| {
            ((p - u).length_squared() <= 1e-14 && (q - v).length_squared() <= 1e-14)
                || ((p - v).length_squared() <= 1e-14 && (q - u).length_squared() <= 1e-14)
        });
        if !dup {
            unique.push((p, q));
        }
    }

    if unique.len() <= 1 {
        return unique;
    }

    let n = unique.len();
    let mut split_segs = Vec::with_capacity(n);
    let mut ts = Vec::new();

    for i in 0..n {
        let (pi0, pi1) = unique[i];
        ts.clear();
        ts.push(0.0f64);
        ts.push(1.0f64);

        for j in 0..n {
            if i == j {
                continue;
            }
            let (pj0, pj1) = unique[j];
            let s0 = orient2d(pj0.to_array(), pj1.to_array(), pi0.to_array());
            let s1 = orient2d(pj0.to_array(), pj1.to_array(), pi1.to_array());
            let r0 = orient2d(pi0.to_array(), pi1.to_array(), pj0.to_array());
            let r1 = orient2d(pi0.to_array(), pi1.to_array(), pj1.to_array());

            let i_crosses_j = (s0 > 0.0 && s1 < 0.0) || (s0 < 0.0 && s1 > 0.0);
            let j_spans_i = (r0 >= 0.0 && r1 <= 0.0) || (r0 <= 0.0 && r1 >= 0.0);
            if i_crosses_j && j_spans_i {
                let denom = s0 - s1;
                if denom.abs() > 0.0 {
                    let t = s0 / denom;
                    if t > 1e-7 && t < 1.0 - 1e-7 {
                        ts.push(t);
                    }
                }
            }
        }

        ts.sort_by(|a, b| a.total_cmp(b));
        let mut prev_t = ts[0];
        for &t in &ts[1..] {
            if t - prev_t > 1e-7 {
                let a = pi0.lerp(pi1, prev_t);
                let b = pi0.lerp(pi1, t);
                if (b - a).length_squared() > 1e-16 {
                    split_segs.push((a, b));
                }
                prev_t = t;
            }
        }
    }

    split_segs
}

#[inline]
fn ensure_ccw(a: DVec2, b: DVec2, c: DVec2) -> Option<[DVec2; 3]> {
    let o = orient2d(a.to_array(), b.to_array(), c.to_array());
    if o > 1e-14 {
        Some([a, b, c])
    } else if o < -1e-14 {
        Some([a, c, b])
    } else {
        None
    }
}

/// Inserts a 2D point `pt` into the triangle list if it lies strictly inside a triangle
/// or strictly in the interior of one of its edges.
fn insert_point_2d(tris: &mut Vec<[DVec2; 3]>, pt: DVec2) {
    let mut next = Vec::with_capacity(tris.len() + 2);
    for &[v0, v1, v2] in tris.iter() {
        // Skip if pt coincides with an existing vertex
        if (pt - v0).length_squared() <= 1e-14
            || (pt - v1).length_squared() <= 1e-14
            || (pt - v2).length_squared() <= 1e-14
        {
            next.push([v0, v1, v2]);
            continue;
        }
        // Quick 2D AABB reject
        let min_p = v0.min(v1).min(v2) - DVec2::splat(1e-7);
        let max_p = v0.max(v1).max(v2) + DVec2::splat(1e-7);
        if pt.x < min_p.x || pt.x > max_p.x || pt.y < min_p.y || pt.y > max_p.y {
            next.push([v0, v1, v2]);
            continue;
        }

        let verts = [v0, v1, v2];
        let o0 = orient2d(v0.to_array(), v1.to_array(), pt.to_array());
        let o1 = orient2d(v1.to_array(), v2.to_array(), pt.to_array());
        let o2 = orient2d(v2.to_array(), v0.to_array(), pt.to_array());
        let os = [o0, o1, o2];

        let mut on_edge: Option<usize> = None;
        let mut outside = false;
        for k in 0..3 {
            let ea = verts[k];
            let eb = verts[(k + 1) % 3];
            let elen = (eb - ea).length().max(1e-12);
            let tol = 1e-8 * elen;
            if os[k] < -tol {
                outside = true;
                break;
            }
            if os[k].abs() <= tol {
                let t = (pt - ea).dot(eb - ea) / (elen * elen);
                if t > 1e-6 && t < 1.0 - 1e-6 {
                    on_edge = Some(k);
                }
            }
        }

        if outside {
            next.push([v0, v1, v2]);
        } else if let Some(ek) = on_edge {
            let va = verts[ek];
            let vb = verts[(ek + 1) % 3];
            let vc = verts[(ek + 2) % 3];
            if let Some(t1) = ensure_ccw(va, pt, vc) {
                next.push(t1);
            }
            if let Some(t2) = ensure_ccw(pt, vb, vc) {
                next.push(t2);
            }
        } else if o0 > 0.0 && o1 > 0.0 && o2 > 0.0 {
            if let Some(t1) = ensure_ccw(v0, v1, pt) {
                next.push(t1);
            }
            if let Some(t2) = ensure_ccw(v1, v2, pt) {
                next.push(t2);
            }
            if let Some(t3) = ensure_ccw(v2, v0, pt) {
                next.push(t3);
            }
        } else {
            next.push([v0, v1, v2]);
        }
    }
    *tris = next;
}

/// Splits all sub-triangles intersected by segment `[p, q]` along exact `orient2d` chords.
fn split_tris_by_segment_2d(tris: &mut Vec<[DVec2; 3]>, p: DVec2, q: DVec2) {
    let pq = q - p;
    let pq_len2 = pq.length_squared();
    if pq_len2 <= 1e-16 {
        return;
    }
    let pq_len = pq_len2.sqrt();
    let line_tol = 1e-9 * pq_len;
    let seg_min = p.min(q) - DVec2::splat(1e-7);
    let seg_max = p.max(q) + DVec2::splat(1e-7);

    let mut next = Vec::with_capacity(tris.len() + 4);
    for &[v0, v1, v2] in tris.iter() {
        let t_min = v0.min(v1).min(v2);
        let t_max = v0.max(v1).max(v2);
        if t_max.x < seg_min.x || t_min.x > seg_max.x || t_max.y < seg_min.y || t_min.y > seg_max.y
        {
            next.push([v0, v1, v2]);
            continue;
        }

        let v = [v0, v1, v2];
        let o = [
            orient2d(p.to_array(), q.to_array(), v0.to_array()),
            orient2d(p.to_array(), q.to_array(), v1.to_array()),
            orient2d(p.to_array(), q.to_array(), v2.to_array()),
        ];
        let s = [
            if o[0].abs() <= line_tol {
                0i8
            } else if o[0] > 0.0 {
                1i8
            } else {
                -1i8
            },
            if o[1].abs() <= line_tol {
                0i8
            } else if o[1] > 0.0 {
                1i8
            } else {
                -1i8
            },
            if o[2].abs() <= line_tol {
                0i8
            } else if o[2] > 0.0 {
                1i8
            } else {
                -1i8
            },
        ];

        let mut n_pos = 0usize;
        let mut n_neg = 0usize;
        let mut n_zero = 0usize;
        for &sk in &s {
            if sk > 0 {
                n_pos += 1;
            } else if sk < 0 {
                n_neg += 1;
            } else {
                n_zero += 1;
            }
        }

        if n_pos == 0 || n_neg == 0 {
            next.push([v0, v1, v2]);
            continue;
        }

        if n_zero == 1 {
            let iz = if s[0] == 0 {
                0
            } else if s[1] == 0 {
                1
            } else {
                2
            };
            let ip = (iz + 1) % 3;
            let iq = (iz + 2) % 3;
            let denom = o[ip] - o[iq];
            if denom.abs() <= 1e-24 {
                next.push([v0, v1, v2]);
                continue;
            }
            let t = (o[ip] / denom).clamp(0.0, 1.0);
            let c = v[ip].lerp(v[iq], t);
            let u0 = (v[iz] - p).dot(pq) / pq_len2;
            let u1 = (c - p).dot(pq) / pq_len2;
            if u0.max(u1) <= 1e-7 || u0.min(u1) >= 1.0 - 1e-7 {
                next.push([v0, v1, v2]);
                continue;
            }
            if let Some(t1) = ensure_ccw(v[iz], v[ip], c) {
                next.push(t1);
            }
            if let Some(t2) = ensure_ccw(v[iz], c, v[iq]) {
                next.push(t2);
            }
        } else {
            // One vertex alone on one side, two vertices on the opposite side.
            let lone_sign = if n_pos == 1 { 1i8 } else { -1i8 };
            let ia = if s[0] == lone_sign {
                0
            } else if s[1] == lone_sign {
                1
            } else {
                2
            };
            let ib = (ia + 1) % 3;
            let ic = (ia + 2) % 3;

            let denom_ab = o[ia] - o[ib];
            let denom_ac = o[ia] - o[ic];
            if denom_ab.abs() <= 1e-24 || denom_ac.abs() <= 1e-24 {
                next.push([v0, v1, v2]);
                continue;
            }
            let cab = v[ia].lerp(v[ib], (o[ia] / denom_ab).clamp(0.0, 1.0));
            let cac = v[ia].lerp(v[ic], (o[ia] / denom_ac).clamp(0.0, 1.0));

            let u0 = (cab - p).dot(pq) / pq_len2;
            let u1 = (cac - p).dot(pq) / pq_len2;
            if u0.max(u1) <= 1e-7 || u0.min(u1) >= 1.0 - 1e-7 {
                next.push([v0, v1, v2]);
                continue;
            }

            if let Some(t1) = ensure_ccw(v[ia], cab, cac) {
                next.push(t1);
            }
            // Split quad [cab, v[ib], v[ic], cac] along shorter diagonal
            if (cab - v[ic]).length_squared() <= (cac - v[ib]).length_squared() {
                if let Some(t2) = ensure_ccw(cab, v[ib], v[ic]) {
                    next.push(t2);
                }
                if let Some(t3) = ensure_ccw(cab, v[ic], cac) {
                    next.push(t3);
                }
            } else {
                if let Some(t2) = ensure_ccw(cab, v[ib], cac) {
                    next.push(t2);
                }
                if let Some(t3) = ensure_ccw(v[ib], v[ic], cac) {
                    next.push(t3);
                }
            }
        }
    }
    *tris = next;
}

/// Returns true if 2D edge `(u, w)` lies collinearly along any cut segment in `segs`.
fn is_edge_on_cut_segments(u: DVec2, w: DVec2, segs: &[(DVec2, DVec2)]) -> bool {
    let e_len = (w - u).length();
    if e_len <= 1e-10 {
        return false;
    }
    for &(p, q) in segs {
        let pq = q - p;
        let pq_len2 = pq.length_squared();
        if pq_len2 <= 1e-16 {
            continue;
        }
        let pq_len = pq_len2.sqrt();
        let dist_u = orient2d(p.to_array(), q.to_array(), u.to_array()).abs() / pq_len;
        let dist_w = orient2d(p.to_array(), q.to_array(), w.to_array()).abs() / pq_len;
        if dist_u <= 1e-6 && dist_w <= 1e-6 {
            let tu = (u - p).dot(pq) / pq_len2;
            let tw = (w - p).dot(pq) / pq_len2;
            let lo = tu.min(tw).max(0.0);
            let hi = tu.max(tw).min(1.0);
            if (hi - lo) * pq_len >= 0.5 * e_len.min(pq_len) && (hi - lo) * pq_len > 1e-7 {
                return true;
            }
        }
    }
    false
}

/// Locally sub-triangulates a single input triangle along its 3D cut segments.
/// Untouched triangles pass straight through with ZERO subdivision.
fn subdivide_single_triangle(tri: &InputTri, raw_cuts: &[Seg3D]) -> Vec<SubTri> {
    if raw_cuts.is_empty() {
        return vec![SubTri {
            verts: tri.verts,
            face_normal: tri.face_normal,
            cut_edges: [false, false, false],
        }];
    }

    let proj = Proj2D::from_normal(tri.face_normal);
    let a2 = proj.project(tri.verts[0].pos);
    let b2 = proj.project(tri.verts[1].pos);
    let c2 = proj.project(tri.verts[2].pos);
    let denom = orient2d(a2.to_array(), b2.to_array(), c2.to_array());
    if denom.abs() <= 1e-18 {
        return vec![SubTri {
            verts: tri.verts,
            face_normal: tri.face_normal,
            cut_edges: [false, false, false],
        }];
    }

    let segs_2d = prepare_2d_cut_segments(raw_cuts, proj);
    let mut point_splits: Vec<DVec2> = Vec::new();
    for &(p3, q3) in raw_cuts {
        if (q3 - p3).length_squared() <= 1e-16 {
            point_splits.push(proj.project(p3));
        }
    }
    if segs_2d.is_empty() && point_splits.is_empty() {
        return vec![SubTri {
            verts: tri.verts,
            face_normal: tri.face_normal,
            cut_edges: [false, false, false],
        }];
    }

    let mut tris_2d: Vec<[DVec2; 3]> = if denom > 0.0 {
        vec![[a2, b2, c2]]
    } else {
        vec![[a2, c2, b2]]
    };

    for pt in point_splits {
        insert_point_2d(&mut tris_2d, pt);
    }
    for &(p, q) in &segs_2d {
        insert_point_2d(&mut tris_2d, p);
        insert_point_2d(&mut tris_2d, q);
        split_tris_by_segment_2d(&mut tris_2d, p, q);
    }

    let v0 = tri.verts[0];
    let v1 = tri.verts[1];
    let v2 = tri.verts[2];

    let lift_vertex = |p2: DVec2| -> TriVertex {
        let w0 = orient2d(b2.to_array(), c2.to_array(), p2.to_array()) / denom;
        let w1 = orient2d(c2.to_array(), a2.to_array(), p2.to_array()) / denom;
        let w2 = 1.0 - w0 - w1;
        let pos = v0.pos * w0 + v1.pos * w1 + v2.pos * w2;
        let n_interp = v0.normal * w0 + v1.normal * w1 + v2.normal * w2;
        let normal = if n_interp.length_squared() > 1e-12 {
            n_interp.normalize()
        } else {
            tri.face_normal
        };
        let color = [
            ((v0.color[0] as f64) * w0 + (v1.color[0] as f64) * w1 + (v2.color[0] as f64) * w2)
                .round()
                .clamp(0.0, 255.0) as u8,
            ((v0.color[1] as f64) * w0 + (v1.color[1] as f64) * w1 + (v2.color[1] as f64) * w2)
                .round()
                .clamp(0.0, 255.0) as u8,
            ((v0.color[2] as f64) * w0 + (v1.color[2] as f64) * w1 + (v2.color[2] as f64) * w2)
                .round()
                .clamp(0.0, 255.0) as u8,
        ];
        TriVertex {
            pos,
            normal,
            color,
            material_id: v0.material_id,
        }
    };

    let mut out = Vec::with_capacity(tris_2d.len());
    for [p0, p1, p2] in tris_2d {
        let lv0 = lift_vertex(p0);
        let mut lv1 = lift_vertex(p1);
        let mut lv2 = lift_vertex(p2);
        let mut c0 = is_edge_on_cut_segments(p0, p1, &segs_2d);
        let c1 = is_edge_on_cut_segments(p1, p2, &segs_2d);
        let mut c2 = is_edge_on_cut_segments(p2, p0, &segs_2d);

        let n_sub = (lv1.pos - lv0.pos).cross(lv2.pos - lv0.pos);
        if n_sub.length() < SLIVER_AREA2_EPS {
            continue;
        }
        // Guarantee sub-triangle winding agrees with parent triangle outward normal
        if n_sub.dot(tri.face_normal) < 0.0 {
            std::mem::swap(&mut lv1, &mut lv2);
            // After swapping (0, 1, 2) -> (0, 2, 1):
            // edge 0 is (0->2) [was edge 2], edge 1 is (2->1) [was edge 1], edge 2 is (1->0) [was edge 0]
            std::mem::swap(&mut c0, &mut c2);
        }
        out.push(SubTri {
            verts: [lv0, lv1, lv2],
            face_normal: tri.face_normal,
            cut_edges: [c0, c1, c2],
        });
    }
    out
}

fn subdivide_mesh_tris(tris: &[InputTri], cuts: &[Vec<Seg3D>]) -> Vec<SubTri> {
    #[cfg(feature = "parallel")]
    let nested: Vec<Vec<SubTri>> = (0..tris.len())
        .into_par_iter()
        .map(|ti| subdivide_single_triangle(&tris[ti], &cuts[ti]))
        .collect();

    #[cfg(not(feature = "parallel"))]
    let nested: Vec<Vec<SubTri>> = (0..tris.len())
        .map(|ti| subdivide_single_triangle(&tris[ti], &cuts[ti]))
        .collect();

    let total: usize = nested.iter().map(Vec::len).sum();
    let mut flat = Vec::with_capacity(total);
    for chunk in nested {
        flat.extend(chunk);
    }
    flat
}

/// Union-Find with path compression.
struct DisjointSet {
    parent: Vec<usize>,
}

impl DisjointSet {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[rb] = ra;
        }
    }
}

/// Groups post-subdivision triangles into connected components across **non-cut** shared edges.
fn build_connected_components(sub_tris: &[SubTri]) -> Vec<Vec<usize>> {
    let n = sub_tris.len();
    if n == 0 {
        return Vec::new();
    }

    let mut cut_edge_keys: HashSet<EdgeKey> = HashSet::new();
    let mut non_cut_edges: HashMap<EdgeKey, Vec<usize>> = HashMap::with_capacity(n * 2);

    for (ti, tri) in sub_tris.iter().enumerate() {
        for e in 0..3 {
            let ek = make_edge_key(tri.verts[e].pos, tri.verts[(e + 1) % 3].pos);
            if tri.cut_edges[e] {
                cut_edge_keys.insert(ek);
            } else {
                non_cut_edges.entry(ek).or_default().push(ti);
            }
        }
    }

    let mut dsu = DisjointSet::new(n);
    for (ek, incident) in non_cut_edges {
        if cut_edge_keys.contains(&ek) {
            continue;
        }
        if incident.len() == 2 {
            dsu.union(incident[0], incident[1]);
        }
    }

    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for ti in 0..n {
        let r = dsu.find(ti);
        groups.entry(r).or_default().push(ti);
    }
    groups.into_values().collect()
}

/// Exact Simulation-of-Simplicity (SoS) 2D orientation of edge `(p0, p1)` against perturbed
/// point `q_eps = (q[0] + eps, q[1] + eps^2)` in the YZ plane.
#[inline]
fn orient2d_sos_sign(p0: [f64; 2], p1: [f64; 2], q: [f64; 2]) -> i8 {
    let o = orient2d(p0, p1, q);
    if o > 0.0 {
        return 1;
    }
    if o < 0.0 {
        return -1;
    }
    let dz = p1[1] - p0[1];
    if dz > 0.0 {
        -1
    } else if dz < 0.0 {
        1
    } else {
        let dy = p1[0] - p0[0];
        if dy > 0.0 {
            1
        } else if dy < 0.0 {
            -1
        } else {
            0
        }
    }
}

/// Checks whether an `InputTri` slice forms a closed 2-manifold (every edge shared by 2 tris).
fn is_input_mesh_closed(tris: &[InputTri]) -> bool {
    if tris.is_empty() {
        return false;
    }
    let mut edge_counts: HashMap<EdgeKey, u32> = HashMap::with_capacity(tris.len() * 2);
    for t in tris {
        for e in 0..3 {
            let ek = make_edge_key(t.verts[e].pos, t.verts[(e + 1) % 3].pos);
            *edge_counts.entry(ek).or_insert(0) += 1;
        }
    }
    edge_counts.values().all(|&c| c == 2)
}

/// Exact +X ray-casting point-in-solid test using BVH acceleration, exact `orient3d`,
/// and Simulation-of-Simplicity (SoS) perturbation to eliminate ray-edge/vertex degeneracies.
fn is_inside_ray_exact_bvh(
    q: DVec3,
    opp_tris: &[InputTri],
    opp_bvh: &AabbBvh,
    opp_aabb: &Aabb,
) -> bool {
    let ray_box = Aabb {
        min: DVec3::new(q.x - 1e-10, q.y - 1e-10, q.z - 1e-10),
        max: DVec3::new(opp_aabb.max.x + 1e-6, q.y + 1e-10, q.z + 1e-10),
    };
    let mut cands = Vec::new();
    opp_bvh.query_overlaps(&ray_box, &mut cands);
    let q_yz = [q.y, q.z];
    let q_arr = q.to_array();
    let mut crossings = 0u32;

    for ti in cands {
        let t = &opp_tris[ti];
        let a = t.verts[0].pos;
        let b = t.verts[1].pos;
        let c = t.verts[2].pos;
        let a_yz = [a.y, a.z];
        let b_yz = [b.y, b.z];
        let c_yz = [c.y, c.z];

        let nx_raw = orient2d(a_yz, b_yz, c_yz);
        let nx_sign: i8 = if nx_raw > 0.0 {
            1
        } else if nx_raw < 0.0 {
            -1
        } else {
            continue;
        };

        if orient2d_sos_sign(a_yz, b_yz, q_yz) * nx_sign <= 0 {
            continue;
        }
        if orient2d_sos_sign(b_yz, c_yz, q_yz) * nx_sign <= 0 {
            continue;
        }
        if orient2d_sos_sign(c_yz, a_yz, q_yz) * nx_sign <= 0 {
            continue;
        }

        let o3 = orient3d(a.to_array(), b.to_array(), c.to_array(), q_arr);
        let o3_sign: i8 = if o3 > 0.0 {
            1
        } else if o3 < 0.0 {
            -1
        } else {
            0
        };
        // orient3d(a,b,c,q) = normal.x * (x_hit - q.x). Count forward hits only.
        if o3_sign * nx_sign > 0 {
            crossings += 1;
        }
    }
    crossings % 2 == 1
}

/// Propagates intersection endpoints lying on a triangle edge to the neighboring triangle
/// sharing that edge, preventing T-junction cracks in local 2D sub-triangulation.
fn propagate_edge_splits_for_cuts(tris: &[InputTri], cuts: &mut [Vec<Seg3D>]) {
    let mut edge_to_tris: HashMap<EdgeKey, Vec<usize>> = HashMap::with_capacity(tris.len() * 2);
    for (ti, t) in tris.iter().enumerate() {
        for e in 0..3 {
            let ek = make_edge_key(t.verts[e].pos, t.verts[(e + 1) % 3].pos);
            edge_to_tris.entry(ek).or_default().push(ti);
        }
    }

    let mut extra: Vec<(usize, Seg3D)> = Vec::new();
    for (ti, segs) in cuts.iter().enumerate() {
        if segs.is_empty() {
            continue;
        }
        let t = &tris[ti];
        for e in 0..3 {
            let va = t.verts[e].pos;
            let vb = t.verts[(e + 1) % 3].pos;
            let ab = vb - va;
            let ab_len2 = ab.length_squared();
            if ab_len2 <= 1e-18 {
                continue;
            }
            let ek = make_edge_key(va, vb);
            let Some(neighbors) = edge_to_tris.get(&ek) else {
                continue;
            };
            if neighbors.len() < 2 {
                continue;
            }
            for &(p, q) in segs {
                for pt in [p, q] {
                    let param = (pt - va).dot(ab) / ab_len2;
                    if param <= 1e-6 || param >= 1.0 - 1e-6 {
                        continue;
                    }
                    let proj_pt = va + ab * param;
                    if (pt - proj_pt).length_squared() <= 1e-10 {
                        for &nb in neighbors {
                            if nb != ti {
                                extra.push((nb, (pt, pt)));
                            }
                        }
                    }
                }
            }
        }
    }
    for (nb, seg) in extra {
        cuts[nb].push(seg);
    }
}

/// Winding classifier for the local arrangement fallback.
fn generalized_winding_number_f64(p: DVec3, opp_tris: &[InputTri]) -> f64 {
    let mut sum = 0.0f64;
    for t in opp_tris {
        sum += triangle_solid_angle_f64(p, t.verts[0].pos, t.verts[1].pos, t.verts[2].pos);
    }
    sum / (4.0 * PI)
}

/// Classifies a connected component against the opposing solid:
/// - Picks the largest-area triangle's centroid `c` and normal `n`.
/// - Checks coplanarity against opposing triangles via BVH + exact `orient2d`.
/// - Otherwise evaluates exact `f64` solid-angle Generalized Winding Number (`> 0.5 => Inside`).
fn classify_single_component(
    sub_tris: &[SubTri],
    comp: &[usize],
    opp_tris: &[InputTri],
    opp_bvh: &AabbBvh,
    opp_global_aabb: &Aabb,
    opp_closed: bool,
    tree: Option<&crate::winding_tree::WindingTree>,
) -> TriClass {
    let mut best_ti = comp[0];
    let mut best_area_sq = -1.0f64;
    for &ti in comp {
        let t = &sub_tris[ti];
        let a2 = (t.verts[1].pos - t.verts[0].pos)
            .cross(t.verts[2].pos - t.verts[0].pos)
            .length_squared();
        if a2 > best_area_sq {
            best_area_sq = a2;
            best_ti = ti;
        }
    }

    let rep = &sub_tris[best_ti];
    let c = (rep.verts[0].pos + rep.verts[1].pos + rep.verts[2].pos) / 3.0;
    let n = rep.face_normal;

    if !opp_global_aabb
        .padded(AABB_PAD)
        .overlaps(&Aabb::from_point(c))
    {
        return TriClass::Outside;
    }

    // Check if centroid lies on any opposing triangle (coplanar face detection)
    let mut cand = Vec::new();
    opp_bvh.query_overlaps(
        &Aabb::from_point(c).padded(COPLANAR_DIST_TOL * 2.0),
        &mut cand,
    );
    for opp_idx in cand {
        let opp = &opp_tris[opp_idx];
        let dist = (c - opp.verts[0].pos).dot(opp.face_normal).abs();
        if dist <= COPLANAR_DIST_TOL {
            let proj = Proj2D::from_normal(opp.face_normal);
            let oa = proj.project(opp.verts[0].pos);
            let ob = proj.project(opp.verts[1].pos);
            let oc = proj.project(opp.verts[2].pos);
            let cp = proj.project(c);
            let tri_orient = orient2d(oa.to_array(), ob.to_array(), oc.to_array());
            let (ta, tb, tc) = if tri_orient >= 0.0 {
                (oa, ob, oc)
            } else {
                (oa, oc, ob)
            };
            let scale = tri_orient.abs().max(1e-12);
            let tol = -1e-7 * scale;
            let o0 = orient2d(ta.to_array(), tb.to_array(), cp.to_array());
            let o1 = orient2d(tb.to_array(), tc.to_array(), cp.to_array());
            let o2 = orient2d(tc.to_array(), ta.to_array(), cp.to_array());
            if o0 >= tol && o1 >= tol && o2 >= tol {
                return if n.dot(opp.face_normal) > 0.0 {
                    TriClass::CoplanarSame
                } else {
                    TriClass::CoplanarOpp
                };
            }
        }
    }

    if opp_closed {
        if is_inside_ray_exact_bvh(c, opp_tris, opp_bvh, opp_global_aabb) {
            TriClass::Inside
        } else {
            TriClass::Outside
        }
    } else {
        let gwn = tree.map_or_else(
            || generalized_winding_number_f64(c, opp_tris),
            |t| t.solid_angle(c) / (4.0 * PI),
        );
        if gwn > 0.5 {
            TriClass::Inside
        } else {
            TriClass::Outside
        }
    }
}

fn classify_components(
    sub_tris: &[SubTri],
    components: &[Vec<usize>],
    opp_tris: &[InputTri],
    opp_bvh: &AabbBvh,
    opp_global_aabb: &Aabb,
) -> Vec<TriClass> {
    let opp_closed = is_input_mesh_closed(opp_tris);
    let mut faces;
    let tree = if !opp_closed && components.len() >= 32 && opp_tris.len() >= 128 {
        faces = opp_tris
            .iter()
            .map(|t| [t.verts[0].pos, t.verts[1].pos, t.verts[2].pos])
            .collect::<Vec<_>>();
        Some(crate::winding_tree::WindingTree::new(&mut faces))
    } else {
        None
    };
    #[cfg(feature = "parallel")]
    {
        components
            .par_iter()
            .map(|comp| {
                classify_single_component(
                    sub_tris,
                    comp,
                    opp_tris,
                    opp_bvh,
                    opp_global_aabb,
                    opp_closed,
                    tree.as_ref(),
                )
            })
            .collect()
    }

    #[cfg(not(feature = "parallel"))]
    {
        components
            .iter()
            .map(|comp| {
                classify_single_component(
                    sub_tris,
                    comp,
                    opp_tris,
                    opp_bvh,
                    opp_global_aabb,
                    opp_closed,
                    tree.as_ref(),
                )
            })
            .collect()
    }
}

/// Evaluates the same routed operation used by the document compiler.

fn extract_input_tris_geo(mesh: &GeoMesh) -> Vec<InputTri> {
    let mut tris = Vec::with_capacity(mesh.triangle_count());
    for chunk in mesh.indices.chunks_exact(3) {
        let (ia, ib, ic) = (chunk[0] as usize, chunk[1] as usize, chunk[2] as usize);
        if ia >= mesh.positions.len() || ib >= mesh.positions.len() || ic >= mesh.positions.len() {
            continue;
        }
        let pa = DVec3::from_array(mesh.positions[ia]);
        let pb = DVec3::from_array(mesh.positions[ib]);
        let pc = DVec3::from_array(mesh.positions[ic]);
        let face_n_raw = (pb - pa).cross(pc - pa);
        let area2 = face_n_raw.length();
        if area2 < SLIVER_AREA2_EPS {
            continue;
        }
        let face_normal = face_n_raw / area2;
        let get_v = |idx: usize, pos: DVec3| -> TriVertex {
            let n = mesh
                .normals
                .get(idx)
                .map(|&a| DVec3::from_array(a))
                .unwrap_or(face_normal);
            let normal = if n.length_squared() > 1e-18 {
                n.normalize()
            } else {
                face_normal
            };
            TriVertex {
                pos,
                normal,
                color: mesh.colors.get(idx).copied().unwrap_or([186, 192, 198]),
                material_id: mesh.material_ids.get(idx).copied().unwrap_or(0),
            }
        };
        tris.push(InputTri {
            verts: [get_v(ia, pa), get_v(ib, pb), get_v(ic, pc)],
            face_normal,
            aabb: Aabb::from_tri(pa, pb, pc),
        });
    }
    tris
}

fn emit_selected_components_geo(
    out: &mut GeoMesh,
    sub_tris: &[SubTri],
    components: &[Vec<usize>],
    classes: &[TriClass],
    keep: impl Fn(TriClass) -> bool,
    flip: bool,
) {
    for (comp, &cls) in components.iter().zip(classes.iter()) {
        if !keep(cls) {
            continue;
        }
        for &ti in comp {
            let t = &sub_tris[ti];
            let v0 = t.verts[0];
            let v1 = t.verts[1];
            let v2 = t.verts[2];
            let area2 = (v1.pos - v0.pos).cross(v2.pos - v0.pos).length();
            if area2 < SLIVER_AREA2_EPS {
                continue;
            }
            let push_v = |m: &mut GeoMesh, v: TriVertex, flip_n: bool| -> u32 {
                let n_raw = if v.normal.length_squared() > 1e-12 {
                    v.normal
                } else {
                    t.face_normal
                };
                let n = if flip_n { -n_raw } else { n_raw };
                m.push_vertex_with_mat(v.pos.to_array(), n.to_array(), v.color, v.material_id)
            };
            if flip {
                let ia = push_v(out, v0, true);
                let ib = push_v(out, v2, true);
                let ic = push_v(out, v1, true);
                out.push_triangle(ia, ib, ic);
            } else {
                let ia = push_v(out, v0, false);
                let ib = push_v(out, v1, false);
                let ic = push_v(out, v2, false);
                out.push_triangle(ia, ib, ic);
            }
        }
    }
}

pub fn boolean_meshes(target: &Mesh, tool: &Mesh, op: BooleanKind) -> Mesh {
    boolean_meshes_robust(target, tool, op).0
}

type MeshFingerprint = u64;

// Part IDs can be reused after any edit. Include connectivity and all
// render attributes, even when the vertex count and bounds are unchanged.
fn mesh_fingerprint(m: &Mesh) -> MeshFingerprint {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut h = DefaultHasher::new();
    for vectors in [&m.positions, &m.normals] {
        vectors.len().hash(&mut h);
        for x in vectors.iter().flatten() {
            h.write_u32(x.to_bits());
        }
    }
    m.curvatures.len().hash(&mut h);
    for x in &m.curvatures {
        h.write_u32(x.to_bits());
    }
    m.colors.hash(&mut h);
    m.material_ids.hash(&mut h);
    m.indices.hash(&mut h);
    h.finish()
}

/// Stateful `f64` Boolean pipeline cache that eliminates redundant `Mesh -> MeshGL -> merge()`
/// round-trips across chained `FeatureOp::Boolean` operations inside a document compile pass.
#[derive(Default)]
pub struct BooleanSession {
    fingerprints: HashMap<String, MeshFingerprint>,
    geo_cache: HashMap<String, GeoMesh>,
    solid_cache: HashMap<String, crate::solid_boolean::CachedSolid>,
}

impl BooleanSession {
    pub fn new() -> Self {
        Self::default()
    }

    /// Invalidates cached geometry/solid state when a part ID is overwritten by a non-boolean op.
    pub fn invalidate(&mut self, id: &str) {
        self.fingerprints.remove(id);
        self.geo_cache.remove(id);
        self.solid_cache.remove(id);
    }

    /// Seeds an exact `f64` `GeoMesh` for a newly created primitive part so downstream Booleans
    /// avoid narrowing coordinates through `f32` `Mesh` before evaluation.
    pub fn seed_geo(&mut self, id: &str, mesh: &Mesh, geo: GeoMesh) {
        self.solid_cache.remove(id);
        self.fingerprints
            .insert(id.to_string(), mesh_fingerprint(mesh));
        self.geo_cache.insert(id.to_string(), geo);
    }

    /// Returns the cached `f64` `GeoMesh` (carrying `TopoMap` lineage) for `id`, if present.
    pub fn get_geo(&self, id: &str) -> Option<&GeoMesh> {
        self.geo_cache.get(id)
    }

    /// Evaluates a chained batch `Union` (`target_id ∪ tool_0 ∪ tool_1 ...`) in `f64` `GeoMesh`
    /// space, preserving `TopoMap` face origins and `CachedSolid` handles across steps.
    pub fn evaluate_batch_union(
        &mut self,
        result_id: &str,
        target_id: &str,
        target_mesh: &Mesh,
        tools: &[(&str, &Mesh)],
    ) -> (Mesh, BooleanAudit) {
        if tools.is_empty() {
            let out = target_mesh.clone();
            let audit = BooleanAudit {
                input_target_tris: out.triangle_count().min(u32::MAX as usize) as u32,
                input_tool_tris: 0,
                output_triangles: out.triangle_count().min(u32::MAX as usize) as u32,
                retried: false,
                perturbed_eps_mm: 0.0,
            };
            return (out, audit);
        }
        if tools.len() == 1 {
            return self.evaluate_op(
                result_id,
                target_id,
                target_mesh,
                tools[0].0,
                tools[0].1,
                BooleanKind::Union,
            );
        }

        let input_target_tris = target_mesh.triangle_count().min(u32::MAX as usize) as u32;
        let mut total_tool_tris = 0u32;
        let mut any_retried = false;
        let mut max_eps = 0.0f32;

        let mut cur_id = target_id.to_string();
        let mut cur_mesh = target_mesh.clone();
        for (idx, &(tid, tmesh)) in tools.iter().enumerate() {
            total_tool_tris = total_tool_tris.saturating_add(tmesh.triangle_count().min(u32::MAX as usize) as u32);
            let step_out_id = if idx + 1 == tools.len() {
                result_id.to_string()
            } else {
                format!("__batch_union_{result_id}_{idx}")
            };
            let (next_m, step_audit) = self.evaluate_op(
                &step_out_id,
                &cur_id,
                &cur_mesh,
                tid,
                tmesh,
                BooleanKind::Union,
            );
            any_retried |= step_audit.retried;
            if step_audit.perturbed_eps_mm > max_eps {
                max_eps = step_audit.perturbed_eps_mm;
            }
            if idx > 0 {
                self.invalidate(&cur_id);
            }
            cur_id = step_out_id;
            cur_mesh = next_m;
        }
        let audit = BooleanAudit {
            input_target_tris,
            input_tool_tris: total_tool_tris,
            output_triangles: cur_mesh.triangle_count().min(u32::MAX as usize) as u32,
            retried: any_retried,
            perturbed_eps_mm: max_eps,
        };
        (cur_mesh, audit)
    }

    fn sync_entry(&mut self, id: &str, mesh: &Mesh) -> GeoMesh {
        let fp = mesh_fingerprint(mesh);
        if self.fingerprints.get(id).copied() == Some(fp) {
            if let Some(g) = self.geo_cache.get(id) {
                return g.clone();
            }
        } else {
            self.solid_cache.remove(id);
            self.geo_cache.remove(id);
        }
        let g = GeoMesh::from_mesh(mesh);
        self.fingerprints.insert(id.to_string(), fp);
        self.geo_cache.insert(id.to_string(), g.clone());
        g
    }

    /// Evaluates `target_id <op> tool_id` using cached `f64` `GeoMesh` and persistent `CachedSolid`
    /// handles where possible, storing the resulting state under `result_id`.
    pub fn evaluate_op(
        &mut self,
        result_id: &str,
        target_id: &str,
        target_mesh: &Mesh,
        tool_id: &str,
        tool_mesh: &Mesh,
        op: BooleanKind,
    ) -> (Mesh, BooleanAudit) {
        // Two distinct operands sharing an ID cannot share a solid handle.
        if target_id == tool_id && !std::ptr::eq(target_mesh, tool_mesh) {
            self.invalidate(result_id);
            return boolean_meshes_robust(target_mesh, tool_mesh, op);
        }
        let mut retried = false;
        let t_geo = self.sync_entry(target_id, target_mesh);
        let u_geo = self.sync_entry(tool_id, tool_mesh);

        let input_target_tris = t_geo.triangle_count().min(u32::MAX as usize) as u32;
        let input_tool_tris = u_geo.triangle_count().min(u32::MAX as usize) as u32;

        // 1. Empty & Disjoint Fast Path (f64 adaptive tolerance)
        if let Some(fast_geo) = try_trivial_geo(&t_geo, &u_geo, op) {
            let out_mesh = fast_geo.to_mesh();
            let audit = BooleanAudit {
                input_target_tris,
                input_tool_tris,
                output_triangles: out_mesh.triangle_count().min(u32::MAX as usize) as u32,
                retried: false,
                perturbed_eps_mm: 0.0,
            };
            self.solid_cache.remove(result_id);
            self.fingerprints
                .insert(result_id.to_string(), mesh_fingerprint(&out_mesh));
            self.geo_cache.insert(result_id.to_string(), fast_geo);
            return (out_mesh, audit);
        }

        // 2. Exact f64 AABB / Coplanar Box Analytical Fast Path
        if let Some(aabb_geo) = crate::aabb_boolean::try_boolean_geo(&t_geo, &u_geo, op) {
            let out_mesh = aabb_geo.to_mesh();
            let audit = BooleanAudit {
                input_target_tris,
                input_tool_tris,
                output_triangles: out_mesh.triangle_count().min(u32::MAX as usize) as u32,
                retried: false,
                perturbed_eps_mm: 0.0,
            };
            self.solid_cache.remove(result_id);
            self.fingerprints
                .insert(result_id.to_string(), mesh_fingerprint(&out_mesh));
            self.geo_cache.insert(result_id.to_string(), aabb_geo);
            return (out_mesh, audit);
        }

        // 3. Layered f64 CDT Fast Path (through-holes, blind bores, countersunk frustums)
        if op == BooleanKind::Subtract {
            if let Some(cdt_geo) = crate::profile_cdt::try_subtract_geo(&t_geo, &u_geo)
                .or_else(|| crate::curved_drill::subtract(&t_geo, &u_geo))
            {
                let out_mesh = cdt_geo.to_mesh();
                let audit = BooleanAudit {
                    input_target_tris,
                    input_tool_tris,
                    output_triangles: out_mesh.triangle_count().min(u32::MAX as usize) as u32,
                    retried: false,
                    perturbed_eps_mm: 0.0,
                };
                self.solid_cache.remove(result_id);
                self.fingerprints
                    .insert(result_id.to_string(), mesh_fingerprint(&out_mesh));
                self.geo_cache.insert(result_id.to_string(), cdt_geo);
                return (out_mesh, audit);
            }
        }

        // 4. Persistent CachedSolid path (eliminates repeated MeshGL packing + gl.merge())
        let left_cached = if !self.solid_cache.contains_key(target_id) {
            if let Some(s) = crate::solid_boolean::CachedSolid::from_geo(&t_geo) {
                self.solid_cache.insert(target_id.to_string(), s);
                true
            } else {
                false
            }
        } else {
            true
        };
        let right_cached = if !self.solid_cache.contains_key(tool_id) {
            if let Some(s) = crate::solid_boolean::CachedSolid::from_geo(&u_geo) {
                self.solid_cache.insert(tool_id.to_string(), s);
                true
            } else {
                false
            }
        } else {
            true
        };

        if left_cached && right_cached {
            let solid_res = {
                let left = &self.solid_cache[target_id];
                let right = &self.solid_cache[tool_id];
                left.boolean(right, op, &mut retried)
            };
            if let Some((cached, res_geo)) = solid_res {
                let res_mesh = res_geo.to_mesh();
                let audit = BooleanAudit {
                    input_target_tris,
                    input_tool_tris,
                    output_triangles: res_mesh.triangle_count().min(u32::MAX as usize) as u32,
                    retried,
                    perturbed_eps_mm: 0.0,
                };
                self.fingerprints
                    .insert(result_id.to_string(), mesh_fingerprint(&res_mesh));
                self.geo_cache.insert(result_id.to_string(), res_geo);
                if let Some(s) = cached {
                    self.solid_cache.insert(result_id.to_string(), s);
                } else {
                    self.solid_cache.remove(result_id);
                }
                return (res_mesh, audit);
            }
        }

        // 5. Fallback: Pure f64 BVH + Shewchuk exact orient3d + SoS ray / GWN classifier
        let out_geo = evaluate_fallback_winding_geo(&t_geo, &u_geo, op, &mut retried);
        let out_mesh = out_geo.to_mesh();
        let audit = BooleanAudit {
            input_target_tris,
            input_tool_tris,
            output_triangles: out_mesh.triangle_count().min(u32::MAX as usize) as u32,
            retried,
            perturbed_eps_mm: 0.0,
        };
        self.solid_cache.remove(result_id);
        self.fingerprints
            .insert(result_id.to_string(), mesh_fingerprint(&out_mesh));
        self.geo_cache.insert(result_id.to_string(), out_geo);
        (out_mesh, audit)
    }

    /// Evaluates a chain of subtractions `target - tool_0 - tool_1 - ...` in a single unified
    /// solid-boolean pass when possible, dramatically reducing repeated target mesh processing.
    pub fn evaluate_batch_subtract(
        &mut self,
        result_id: &str,
        target_id: &str,
        target_mesh: &Mesh,
        tools: &[(&str, &Mesh)],
    ) -> (Mesh, BooleanAudit) {
        if tools.is_empty() {
            let out = target_mesh.clone();
            let audit = BooleanAudit {
                input_target_tris: out.triangle_count().min(u32::MAX as usize) as u32,
                input_tool_tris: 0,
                output_triangles: out.triangle_count().min(u32::MAX as usize) as u32,
                retried: false,
                perturbed_eps_mm: 0.0,
            };
            return (out, audit);
        }
        if tools.len() == 1 {
            return self.evaluate_op(
                result_id,
                target_id,
                target_mesh,
                tools[0].0,
                tools[0].1,
                BooleanKind::Subtract,
            );
        }

        let mut retried = false;
        let t_geo = self.sync_entry(target_id, target_mesh);
        let input_target_tris = t_geo.triangle_count().min(u32::MAX as usize) as u32;
        let mut input_tool_tris = 0u32;

        // Filter out tools whose AABB does not overlap the target and deduplicate identical tool IDs.
        let (t_min, t_max) = t_geo.compute_aabb();
        let t_aabb = Aabb::from_min_max(t_min, t_max);
        let mut active_tool_ids: Vec<&str> = Vec::with_capacity(tools.len());
        let mut active_tool_meshes: Vec<&Mesh> = Vec::with_capacity(tools.len());
        let mut active_tool_geos: Vec<GeoMesh> = Vec::with_capacity(tools.len());
        let mut seen_ids: HashSet<&str> = HashSet::with_capacity(tools.len());
        for &(tid, tmesh) in tools {
            if !seen_ids.insert(tid) {
                continue;
            }
            let u_geo = self.sync_entry(tid, tmesh);
            input_tool_tris = input_tool_tris
                .saturating_add(u_geo.triangle_count().min(u32::MAX as usize) as u32);
            if u_geo.triangle_count() == 0 {
                continue;
            }
            let (u_min, u_max) = u_geo.compute_aabb();
            let tol = AdaptiveTol::from_aabbs(t_min, t_max, u_min, u_max);
            let pad = tol.coplanar_eps.max(AABB_PAD);
            if t_aabb
                .padded(pad)
                .overlaps(&Aabb::from_min_max(u_min, u_max))
            {
                active_tool_ids.push(tid);
                active_tool_meshes.push(tmesh);
                active_tool_geos.push(u_geo);
            }
        }

        if active_tool_ids.is_empty() {
            let out_mesh = t_geo.to_mesh();
            let audit = BooleanAudit {
                input_target_tris,
                input_tool_tris,
                output_triangles: out_mesh.triangle_count().min(u32::MAX as usize) as u32,
                retried: false,
                perturbed_eps_mm: 0.0,
            };
            self.solid_cache.remove(result_id);
            self.fingerprints
                .insert(result_id.to_string(), mesh_fingerprint(&out_mesh));
            self.geo_cache.insert(result_id.to_string(), t_geo);
            return (out_mesh, audit);
        }

        if active_tool_ids.len() == 1 {
            let (out_mesh, mut audit) = self.evaluate_op(
                result_id,
                target_id,
                target_mesh,
                active_tool_ids[0],
                active_tool_meshes[0],
                BooleanKind::Subtract,
            );
            audit.input_tool_tris = input_tool_tris;
            return (out_mesh, audit);
        }

        // Fast-path check: if target is box or flat-capped profile, sequential fast paths
        // (aabb_boolean / profile_cdt) are sub-millisecond and keep analytical precision.
        // Reuse the computed first step instead of discarding and recomputing it.
        let first_fast = crate::aabb_boolean::try_boolean_geo(
            &t_geo,
            &active_tool_geos[0],
            BooleanKind::Subtract,
        )
        .or_else(|| {
            crate::profile_cdt::try_subtract_geo(&t_geo, &active_tool_geos[0])
                .or_else(|| crate::curved_drill::subtract(&t_geo, &active_tool_geos[0]))
        });

        if first_fast.is_none() {
            let left_ok = if !self.solid_cache.contains_key(target_id) {
                if let Some(s) = crate::solid_boolean::CachedSolid::from_geo(&t_geo) {
                    self.solid_cache.insert(target_id.to_string(), s);
                    true
                } else {
                    false
                }
            } else {
                true
            };
            let mut all_tools_ok = left_ok;
            if all_tools_ok {
                for (tid, u_geo) in active_tool_ids.iter().zip(active_tool_geos.iter()) {
                    if !self.solid_cache.contains_key(*tid) {
                        if let Some(s) = crate::solid_boolean::CachedSolid::from_geo(u_geo) {
                            self.solid_cache.insert((*tid).to_string(), s);
                        } else {
                            all_tools_ok = false;
                            break;
                        }
                    }
                }
            }

            if all_tools_ok {
                let unified_opt = {
                    let refs: Vec<&crate::solid_boolean::CachedSolid> = active_tool_ids
                        .iter()
                        .map(|tid| &self.solid_cache[*tid])
                        .collect();
                    crate::solid_boolean::CachedSolid::batch_union(&refs)
                };
                if let Some(unified_tools) = unified_opt {
                    let solid_res = {
                        let left = &self.solid_cache[target_id];
                        left.boolean(&unified_tools, BooleanKind::Subtract, &mut retried)
                    };
                    if let Some((cached, res_geo)) = solid_res {
                        let res_mesh = res_geo.to_mesh();
                        let audit = BooleanAudit {
                            input_target_tris,
                            input_tool_tris,
                            output_triangles: res_mesh.triangle_count().min(u32::MAX as usize)
                                as u32,
                            retried,
                            perturbed_eps_mm: 0.0,
                        };
                        self.fingerprints
                            .insert(result_id.to_string(), mesh_fingerprint(&res_mesh));
                        self.geo_cache.insert(result_id.to_string(), res_geo);
                        if let Some(s) = cached {
                            self.solid_cache.insert(result_id.to_string(), s);
                        } else {
                            self.solid_cache.remove(result_id);
                        }
                        return (res_mesh, audit);
                    }
                }
            }
        }

        // Sequential fallback (also covers AABB / profile_cdt fast paths, reusing first_fast if hit).
        let (mut cur_mesh, mut cur_id, start_idx) = if let Some(fast_geo) = first_fast {
            let step0_id = format!("{result_id}__batch_step_0");
            let step0_mesh = fast_geo.to_mesh();
            self.seed_geo(&step0_id, &step0_mesh, fast_geo);
            (step0_mesh, step0_id, 1usize)
        } else {
            (target_mesh.clone(), target_id.to_string(), 0usize)
        };
        let mut any_retried = retried;
        let active_len = active_tool_ids.len();
        for idx in start_idx..active_len {
            let tid = active_tool_ids[idx];
            let tmesh = active_tool_meshes[idx];
            let next_id = if idx + 1 == active_len {
                result_id.to_string()
            } else {
                format!("{result_id}__batch_step_{idx}")
            };
            let (m, a) = self.evaluate_op(
                &next_id,
                &cur_id,
                &cur_mesh,
                tid,
                tmesh,
                BooleanKind::Subtract,
            );
            any_retried |= a.retried;
            if cur_id != target_id {
                self.invalidate(&cur_id);
            }
            cur_mesh = m;
            cur_id = next_id;
        }
        let audit = BooleanAudit {
            input_target_tris,
            input_tool_tris,
            output_triangles: cur_mesh.triangle_count().min(u32::MAX as usize) as u32,
            retried: any_retried,
            perturbed_eps_mm: 0.0,
        };
        (cur_mesh, audit)
    }
}

fn try_trivial_geo(target: &GeoMesh, tool: &GeoMesh, op: BooleanKind) -> Option<GeoMesh> {
    if target.triangle_count() == 0 {
        return Some(match op {
            BooleanKind::Union => tool.clone(),
            BooleanKind::Subtract | BooleanKind::Intersect => GeoMesh::new(),
        });
    }
    if tool.triangle_count() == 0 {
        return Some(match op {
            BooleanKind::Union | BooleanKind::Subtract => target.clone(),
            BooleanKind::Intersect => GeoMesh::new(),
        });
    }
    let (t_min, t_max) = target.compute_aabb();
    let (u_min, u_max) = tool.compute_aabb();
    let tol = AdaptiveTol::from_aabbs(t_min, t_max, u_min, u_max);
    let pad = tol.coplanar_eps.max(AABB_PAD);
    let t_aabb = Aabb::from_min_max(t_min, t_max);
    let u_aabb = Aabb::from_min_max(u_min, u_max);
    if !t_aabb.padded(pad).overlaps(&u_aabb) {
        return Some(match op {
            BooleanKind::Subtract => target.clone(),
            BooleanKind::Intersect => GeoMesh::new(),
            BooleanKind::Union => {
                let mut m = target.clone();
                m.append(tool);
                m
            }
        });
    }
    None
}

/// Pure `f64` Boolean entry point keeping all intermediate geometry in double precision.
pub fn boolean_geo_meshes(
    target: &GeoMesh,
    tool: &GeoMesh,
    op: BooleanKind,
) -> (GeoMesh, BooleanAudit) {
    let mut retried = false;
    let result = evaluate_geo(target, tool, op, &mut retried);
    let audit = BooleanAudit {
        input_target_tris: target.triangle_count().min(u32::MAX as usize) as u32,
        input_tool_tris: tool.triangle_count().min(u32::MAX as usize) as u32,
        output_triangles: result.triangle_count().min(u32::MAX as usize) as u32,
        retried,
        perturbed_eps_mm: 0.0,
    };
    (result, audit)
}

/// Evaluates `target - tools[0] - tools[1] - ...` using unified batch boolean intersection
/// when applicable, falling back cleanly to sequential evaluation for analytical fast paths.

/// Pure `f64` batch subtraction `target - tools[0] - tools[1] - ...` keeping all coordinates
/// and intermediate geometry in double precision (`GeoMesh` + `MeshGL64`).
pub fn boolean_subtract_batch_geo(target: &GeoMesh, tools: &[&GeoMesh]) -> (GeoMesh, BooleanAudit) {
    let input_target_tris = target.triangle_count().min(u32::MAX as usize) as u32;
    let input_tool_tris: u32 = tools
        .iter()
        .map(|g| g.triangle_count().min(u32::MAX as usize) as u32)
        .fold(0u32, u32::saturating_add);
    if tools.is_empty() {
        let out = target.clone();
        let audit = BooleanAudit {
            input_target_tris,
            input_tool_tris: 0,
            output_triangles: out.triangle_count().min(u32::MAX as usize) as u32,
            retried: false,
            perturbed_eps_mm: 0.0,
        };
        return (out, audit);
    }
    if tools.len() == 1 {
        return boolean_geo_meshes(target, tools[0], BooleanKind::Subtract);
    }

    let first_fast = crate::aabb_boolean::try_boolean_geo(target, tools[0], BooleanKind::Subtract)
        .or_else(|| {
            crate::profile_cdt::try_subtract_geo(target, tools[0])
                .or_else(|| crate::curved_drill::subtract(target, tools[0]))
        });

    if first_fast.is_none() {
        let mut retried = false;
        if let Some(res_geo) =
            crate::solid_boolean::evaluate_batch_subtract_geo(target, tools, &mut retried)
        {
            let audit = BooleanAudit {
                input_target_tris,
                input_tool_tris,
                output_triangles: res_geo.triangle_count().min(u32::MAX as usize) as u32,
                retried,
                perturbed_eps_mm: 0.0,
            };
            return (res_geo, audit);
        }
    }

    let (mut cur, start_idx) = if let Some(fast) = first_fast {
        (fast, 1usize)
    } else {
        (target.clone(), 0usize)
    };
    let mut any_retried = false;
    for t in &tools[start_idx..] {
        let (next, a) = boolean_geo_meshes(&cur, t, BooleanKind::Subtract);
        any_retried |= a.retried;
        cur = next;
    }
    let audit = BooleanAudit {
        input_target_tris,
        input_tool_tris,
        output_triangles: cur.triangle_count().min(u32::MAX as usize) as u32,
        retried: any_retried,
        perturbed_eps_mm: 0.0,
    };
    (cur, audit)
}

/// Evaluates `target - tools[0] - tools[1] - ...` via pure-`f64` batch subtraction and narrows
/// to `f32` `Mesh` once at the boundary.
pub fn boolean_subtract_batch(target: &Mesh, tools: &[&Mesh]) -> (Mesh, BooleanAudit) {
    if tools.is_empty() {
        let out = target.clone();
        let audit = BooleanAudit {
            input_target_tris: out.triangle_count().min(u32::MAX as usize) as u32,
            input_tool_tris: 0,
            output_triangles: out.triangle_count().min(u32::MAX as usize) as u32,
            retried: false,
            perturbed_eps_mm: 0.0,
        };
        return (out, audit);
    }
    if tools.len() == 1 {
        return boolean_meshes_robust(target, tools[0], BooleanKind::Subtract);
    }
    let t_geo = GeoMesh::from_mesh(target);
    let u_geos: Vec<GeoMesh> = tools.iter().map(|m| GeoMesh::from_mesh(m)).collect();
    let u_refs: Vec<&GeoMesh> = u_geos.iter().collect();
    let (res_geo, audit) = boolean_subtract_batch_geo(&t_geo, &u_refs);
    (res_geo.to_mesh(), audit)
}

pub fn boolean_meshes_robust(target: &Mesh, tool: &Mesh, op: BooleanKind) -> (Mesh, BooleanAudit) {
    let t_geo = GeoMesh::from_mesh(target);
    let u_geo = GeoMesh::from_mesh(tool);
    let (res_geo, audit) = boolean_geo_meshes(&t_geo, &u_geo, op);
    (res_geo.to_mesh(), audit)
}

fn evaluate_geo(target: &GeoMesh, tool: &GeoMesh, op: BooleanKind, retried: &mut bool) -> GeoMesh {
    // 1. Empty & Disjoint Fast Path (f64 adaptive tolerance)
    if let Some(fast) = try_trivial_geo(target, tool, op) {
        return fast;
    }

    // 2. Exact f64 AABB / Coplanar Box Analytical Fast Path
    if let Some(mesh) = crate::aabb_boolean::try_boolean_geo(target, tool, op) {
        return mesh;
    }

    // 3. Layered f64 CDT Fast Path (through-holes, blind bores, countersunk frustums)
    if op == BooleanKind::Subtract {
        if let Some(mesh) = crate::profile_cdt::try_subtract_geo(target, tool)
            .or_else(|| crate::curved_drill::subtract(target, tool))
        {
            return mesh;
        }
    }

    // 4. General 3D Solid Boolean
    if let Some(mesh) = crate::solid_boolean::evaluate_geo(target, tool, op, retried) {
        return mesh;
    }

    // 5. Fallback pure-f64 local arrangement + exact SoS ray / GWN path
    evaluate_fallback_winding_geo(target, tool, op, retried)
}

fn evaluate_fallback_winding_geo(
    target: &GeoMesh,
    tool: &GeoMesh,
    op: BooleanKind,
    retried: &mut bool,
) -> GeoMesh {
    let (t_min, t_max) = target.compute_aabb();
    let (u_min, u_max) = tool.compute_aabb();
    let t_aabb = Aabb::from_min_max(t_min, t_max);
    let u_aabb = Aabb::from_min_max(u_min, u_max);

    *retried = true;
    let tris_a = extract_input_tris_geo(target);
    let tris_b = extract_input_tris_geo(tool);
    if tris_a.is_empty() {
        return match op {
            BooleanKind::Union => tool.clone(),
            BooleanKind::Subtract | BooleanKind::Intersect => GeoMesh::new(),
        };
    }
    if tris_b.is_empty() {
        return match op {
            BooleanKind::Union | BooleanKind::Subtract => target.clone(),
            BooleanKind::Intersect => GeoMesh::new(),
        };
    }

    // 2 & 3. Flat AabbBvh + Parallel Candidate Pair Discovery + Exact Shewchuk orient3d Intersections
    let bvh_a = AabbBvh::build(&tris_a);
    let bvh_b = AabbBvh::build(&tris_b);

    #[cfg(feature = "parallel")]
    let pair_results: Vec<(usize, Vec<Seg3D>, Vec<(usize, Seg3D)>)> = (0..tris_a.len())
        .into_par_iter()
        .filter_map(|ti| process_tri_a_intersections(ti, &tris_a, &tris_b, &bvh_b))
        .collect();

    #[cfg(not(feature = "parallel"))]
    let pair_results: Vec<(usize, Vec<Seg3D>, Vec<(usize, Seg3D)>)> = (0..tris_a.len())
        .filter_map(|ti| process_tri_a_intersections(ti, &tris_a, &tris_b, &bvh_b))
        .collect();

    let mut cuts_a: Vec<Vec<Seg3D>> = vec![Vec::new(); tris_a.len()];
    let mut cuts_b: Vec<Vec<Seg3D>> = vec![Vec::new(); tris_b.len()];
    for (ti, segs_a, segs_b) in pair_results {
        cuts_a[ti].extend(segs_a);
        for (uj, seg) in segs_b {
            cuts_b[uj].push(seg);
        }
    }

    // 3b. Cross-triangle shared edge-split propagation to eliminate T-junctions
    propagate_edge_splits_for_cuts(&tris_a, &mut cuts_a);
    propagate_edge_splits_for_cuts(&tris_b, &mut cuts_b);

    // 4. Local 2D Constrained Sub-Triangulation (untouched triangles pass straight through)
    let sub_a = subdivide_mesh_tris(&tris_a, &cuts_a);
    let sub_b = subdivide_mesh_tris(&tris_b, &cuts_b);

    // 5. Connected-Component Grouping + Parallel Exact f64 Solid-Angle GWN Classification
    let comps_a = build_connected_components(&sub_a);
    let comps_b = build_connected_components(&sub_b);

    let classes_a = classify_components(&sub_a, &comps_a, &tris_b, &bvh_b, &u_aabb);
    let classes_b = classify_components(&sub_b, &comps_b, &tris_a, &bvh_a, &t_aabb);

    // 6. Pure-f64 Boolean Selection & Clean Assembly
    let est_tris = sub_a.len() + sub_b.len();
    let mut result = GeoMesh::with_capacity(est_tris.saturating_mul(3), est_tris.saturating_mul(3));
    match op {
        BooleanKind::Union => {
            emit_selected_components_geo(
                &mut result,
                &sub_a,
                &comps_a,
                &classes_a,
                |c| matches!(c, TriClass::Outside | TriClass::CoplanarSame),
                false,
            );
            emit_selected_components_geo(
                &mut result,
                &sub_b,
                &comps_b,
                &classes_b,
                |c| matches!(c, TriClass::Outside),
                false,
            );
        }
        BooleanKind::Subtract => {
            emit_selected_components_geo(
                &mut result,
                &sub_a,
                &comps_a,
                &classes_a,
                |c| matches!(c, TriClass::Outside | TriClass::CoplanarOpp),
                false,
            );
            emit_selected_components_geo(
                &mut result,
                &sub_b,
                &comps_b,
                &classes_b,
                |c| matches!(c, TriClass::Inside),
                true,
            );
        }
        BooleanKind::Intersect => {
            emit_selected_components_geo(
                &mut result,
                &sub_a,
                &comps_a,
                &classes_a,
                |c| matches!(c, TriClass::Inside | TriClass::CoplanarSame),
                false,
            );
            emit_selected_components_geo(
                &mut result,
                &sub_b,
                &comps_b,
                &classes_b,
                |c| matches!(c, TriClass::Inside),
                false,
            );
        }
    }

    if !result.indices.is_empty()
        && (!result.audit_topology().is_watertight || !result.renderable())
    {
        result.cleanup_micro_slivers();
    }
    result
}
