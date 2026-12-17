//! Fast `f64` layered-CDT Boolean subtraction for Z-axis extrusions, blind bores,
//! and tapered/countersunk frustum bores.
//!
//! - **Through-holes** (single or multi-hole arrays): single `spade` CDT for both caps,
//!   reusing original wall triangles verbatim.
//! - **Top / bottom blind bores** (single or multi-hole arrays): single `spade` CDT on the
//!   cut cap only, reusing the untouched opposite cap, outer walls, clamped inverted bore
//!   walls, and inverted bore floor cap with full cutter material/color fidelity.
//! - **Countersunk / tapered frustum bores** (through or blind): exact `f64` Z-plane
//!   ruling interpolation + `spade` CDT cap(s) + analytical conical wall stitching.

use crate::geo_kernel::{AdaptiveTol, GeoMesh};
use crate::schema::BooleanKind;
use crate::topo_lineage::{BooleanOrigin, FaceId, SurfaceParam};
use glam::{DVec2, DVec3};
use spade::{ConstrainedDelaunayTriangulation, Point2, Triangulation};
use std::collections::HashMap;

type Tint = ([u8; 3], u8);

#[inline]
fn cross2d([a, b, c]: [[f64; 3]; 3]) -> f64 {
    let a = DVec2::new(a[0], a[1]);
    let b = DVec2::new(b[0], b[1]);
    let c = DVec2::new(c[0], c[1]);
    (b - a).perp_dot(c - a)
}

#[inline]
fn xy_key_f64([x, y, _]: [f64; 3], inv_grid: f64) -> [i64; 2] {
    [(x * inv_grid).round() as i64, (y * inv_grid).round() as i64]
}

struct Prism<'a> {
    mesh: &'a GeoMesh,
    levels: [f64; 2],
    walls: Vec<[usize; 3]>,
    cap_tris: [Vec<[usize; 3]>; 2],
    // Directed bottom edges, with solid material on their left in XY.
    edges: Vec<[usize; 2]>,
    caps: [Tint; 2],
    area2: f64,
}

impl<'a> Prism<'a> {
    fn extract(mesh: &'a GeoMesh, levels: [f64; 2], keep_caps: bool, tol: &AdaptiveTol) -> Option<Self> {
        let [lo, hi] = levels;
        if hi <= lo + tol.position_eps
            || mesh.indices.len() % 3 != 0
            || mesh.positions.iter().any(|&[x, y, z]| {
                !x.is_finite()
                    || !y.is_finite()
                    || !z.is_finite()
                    || ((z - lo).abs() > tol.coplanar_eps && (z - hi).abs() > tol.coplanar_eps)
            })
        {
            return None;
        }
        let is_hi = |z: f64| (z - hi).abs() <= (z - lo).abs();

        let mut walls = Vec::new();
        let mut cap_tris = [Vec::new(), Vec::new()];
        let mut edges = Vec::new();
        let mut caps = [None; 2];
        let mut area2 = [0.0; 2];

        for t in mesh.indices.chunks_exact(3) {
            let ids = [t[0] as usize, t[1] as usize, t[2] as usize];
            let p = [
                *mesh.positions.get(ids[0])?,
                *mesh.positions.get(ids[1])?,
                *mesh.positions.get(ids[2])?,
            ];
            let s0 = is_hi(p[0][2]);
            let s1 = is_hi(p[1][2]);
            let s2 = is_hi(p[2][2]);

            if s0 == s1 && s1 == s2 {
                let side = usize::from(s0);
                let area = if side == 1 { cross2d(p) } else { -cross2d(p) };
                if area <= 0.0 {
                    return None;
                }
                area2[side] += area;
                cap_tris[side].push(ids);
                for i in ids {
                    let tint = (*mesh.colors.get(i)?, *mesh.material_ids.get(i)?);
                    if *caps[side].get_or_insert(tint) != tint && keep_caps {
                        return None;
                    }
                }
            } else {
                let a = (0..3).find(|&j| is_hi(p[j][2]) == is_hi(p[(j + 1) % 3][2]))?;
                let b = (a + 1) % 3;
                let c = (a + 2) % 3;
                let xy_eq = |u: [f64; 3], v: [f64; 3]| {
                    (u[0] - v[0]).abs() <= tol.coplanar_eps
                        && (u[1] - v[1]).abs() <= tol.coplanar_eps
                };
                if !xy_eq(p[c], p[a]) && !xy_eq(p[c], p[b]) {
                    return None;
                }
                if !is_hi(p[a][2]) {
                    edges.push([ids[a], ids[b]]);
                }
                walls.push(ids);
            }
        }
        if edges.len() < 3
            || walls.len() != 2 * edges.len()
            || (area2[1] - area2[0]).abs() > 1e-8 * area2[1].max(1.0)
            || !mesh.audit_topology().is_watertight
        {
            return None;
        }
        Some(Self {
            mesh,
            levels,
            walls,
            cap_tris,
            edges,
            caps: [caps[0]?, caps[1]?],
            area2: area2[1],
        })
    }

    fn append_walls(&self, out: &mut GeoMesh, levels: [f64; 2], invert: bool) -> Option<()> {
        let mid_z = 0.5 * (self.levels[0] + self.levels[1]);
        let mut remap = vec![u32::MAX; self.mesh.vertex_count()];
        for tri in &self.walls {
            let mut ids = [0u32; 3];
            for (id, &i) in ids.iter_mut().zip(tri) {
                if remap[i] == u32::MAX {
                    let [x, y, z] = self.mesh.positions[i];
                    let pos = [x, y, levels[usize::from(z >= mid_z)]];
                    let n = *self.mesh.normals.get(i)?;
                    let nv = DVec3::from_array(n);
                    if !nv.is_finite() || nv.length_squared() < 1e-20 {
                        return None;
                    }
                    let normal = if invert {
                        [-n[0], -n[1], -n[2]]
                    } else {
                        n
                    };
                    remap[i] = out.push_vertex_with_mat(
                        pos,
                        normal,
                        *self.mesh.colors.get(i)?,
                        *self.mesh.material_ids.get(i)?,
                    );
                }
                *id = remap[i];
            }
            if invert {
                ids.swap(1, 2);
            }
            out.indices.extend(ids);
        }
        Some(())
    }

    fn append_cap(&self, out: &mut GeoMesh, side: usize, z_override: f64, invert: bool) -> Option<()> {
        let mut remap = vec![u32::MAX; self.mesh.vertex_count()];
        let normal = match (side, invert) {
            (0, false) => [0.0, 0.0, -1.0],
            (0, true) => [0.0, 0.0, 1.0],
            (1, false) => [0.0, 0.0, 1.0],
            _ => [0.0, 0.0, -1.0],
        };
        for tri in &self.cap_tris[side] {
            let mut ids = [0u32; 3];
            for (id, &i) in ids.iter_mut().zip(tri) {
                if remap[i] == u32::MAX {
                    let [x, y, _] = self.mesh.positions[i];
                    remap[i] = out.push_vertex_with_mat(
                        [x, y, z_override],
                        normal,
                        *self.mesh.colors.get(i)?,
                        *self.mesh.material_ids.get(i)?,
                    );
                }
                *id = remap[i];
            }
            if invert {
                ids.swap(1, 2);
            }
            out.indices.extend(ids);
        }
        Some(())
    }
}

/// Extracted tapered frustum (e.g. countersunk cone with `r_bot > 0` and `r_top > 0`).
struct Frustum<'a> {
    mesh: &'a GeoMesh,
    levels: [f64; 2],
    /// Ordered ring rulings: each entry is `(bot_pos, top_pos, outward_normal, color, mat)`.
    rulings: Vec<([f64; 3], [f64; 3], [f64; 3], [u8; 3], u8)>,
    cap_tris: [Vec<[usize; 3]>; 2],
}

impl<'a> Frustum<'a> {
    fn extract(mesh: &'a GeoMesh, levels: [f64; 2], tol: &AdaptiveTol) -> Option<Self> {
        let [lo, hi] = levels;
        if hi <= lo + tol.position_eps
            || mesh.indices.len() % 3 != 0
            || mesh.positions.iter().any(|&[x, y, z]| {
                !x.is_finite()
                    || !y.is_finite()
                    || !z.is_finite()
                    || ((z - lo).abs() > tol.coplanar_eps && (z - hi).abs() > tol.coplanar_eps)
            })
        {
            return None;
        }
        let is_hi = |z: f64| (z - hi).abs() <= (z - lo).abs();

        let mut cap_tris = [Vec::new(), Vec::new()];
        let mut bot_wall_tris: Vec<(usize, usize, usize)> = Vec::new(); // (b0, b1, t1)
        let mut top_wall_tris: Vec<(usize, usize, usize)> = Vec::new(); // (b0, t1, t0)
        let mut wall_count = 0usize;

        for t in mesh.indices.chunks_exact(3) {
            let ids = [t[0] as usize, t[1] as usize, t[2] as usize];
            let p = [
                *mesh.positions.get(ids[0])?,
                *mesh.positions.get(ids[1])?,
                *mesh.positions.get(ids[2])?,
            ];
            let s0 = is_hi(p[0][2]);
            let s1 = is_hi(p[1][2]);
            let s2 = is_hi(p[2][2]);

            if s0 == s1 && s1 == s2 {
                let side = usize::from(s0);
                let area = if side == 1 { cross2d(p) } else { -cross2d(p) };
                if area <= 0.0 {
                    return None;
                }
                cap_tris[side].push(ids);
            } else {
                wall_count += 1;
                let a = (0..3).find(|&j| is_hi(p[j][2]) == is_hi(p[(j + 1) % 3][2]))?;
                let b = (a + 1) % 3;
                let c = (a + 2) % 3;
                if !is_hi(p[a][2]) {
                    // Two bottom vertices (a -> b), one top vertex c
                    bot_wall_tris.push((ids[a], ids[b], ids[c]));
                } else {
                    // Two top vertices (a -> b), one bottom vertex c
                    top_wall_tris.push((ids[c], ids[a], ids[b]));
                }
            }
        }

        if bot_wall_tris.len() < 3
            || bot_wall_tris.len() != top_wall_tris.len()
            || wall_count != 2 * bot_wall_tris.len()
            || cap_tris[0].is_empty()
            || cap_tris[1].is_empty()
            || !mesh.audit_topology().is_watertight
        {
            return None;
        }

        let inv_grid = (1.0 / (tol.position_eps * 10.0)).clamp(1e4, 1e8);
        // Pair each bottom vertex b0 with its next bottom vertex b1 and its corresponding top vertex t0.
        // From bot_wall_tris: (b0, b1, t1) gives directed bottom edge b0 -> b1 and diagonal (b0, t1).
        // From top_wall_tris: (b0, t1, t0) has bottom vertex b0 and two top vertices t1 -> t0 (reversed of t0 -> t1).
        let mut next_bot: HashMap<[i64; 2], (usize, usize)> = HashMap::with_capacity(bot_wall_tris.len());
        for &(b0, b1, _t1) in &bot_wall_tris {
            let k0 = xy_key_f64(mesh.positions[b0], inv_grid);
            if next_bot.insert(k0, (b0, b1)).is_some() {
                return None;
            }
        }

        let mut bot_to_top: HashMap<[i64; 2], usize> = HashMap::with_capacity(top_wall_tris.len());
        for &(b0, _t1, t0) in &top_wall_tris {
            let k0 = xy_key_f64(mesh.positions[b0], inv_grid);
            if bot_to_top.insert(k0, t0).is_some() {
                return None;
            }
        }

        // Walk the single closed ring in CCW bottom order.
        let n_seg = bot_wall_tris.len();
        let mut rulings = Vec::with_capacity(n_seg);
        let start_key = xy_key_f64(mesh.positions[bot_wall_tris[0].0], inv_grid);
        let mut cur_key = start_key;
        for _ in 0..n_seg {
            let &(b0, b1) = next_bot.get(&cur_key)?;
            let &t0 = bot_to_top.get(&cur_key)?;
            let bp = mesh.positions[b0];
            let tp = mesh.positions[t0];
            let n = *mesh.normals.get(b0)?;
            let nv = DVec3::from_array(n);
            if !nv.is_finite() || nv.length_squared() < 1e-20 {
                return None;
            }
            let c = *mesh.colors.get(b0)?;
            let m = *mesh.material_ids.get(b0)?;
            rulings.push((bp, tp, nv.normalize().to_array(), c, m));
            cur_key = xy_key_f64(mesh.positions[b1], inv_grid);
        }
        if cur_key != start_key {
            return None;
        }

        Some(Self {
            mesh,
            levels,
            rulings,
            cap_tris,
        })
    }

    fn slice_ring(&self, z: f64) -> Vec<[f64; 3]> {
        let [lo, hi] = self.levels;
        let t = ((z - lo) / (hi - lo)).clamp(0.0, 1.0);
        self.rulings
            .iter()
            .map(|(bp, tp, _, _, _)| {
                [
                    bp[0] + (tp[0] - bp[0]) * t,
                    bp[1] + (tp[1] - bp[1]) * t,
                    z,
                ]
            })
            .collect()
    }

    fn append_inverted_wall(&self, out: &mut GeoMesh, z_lo: f64, z_hi: f64) {
        let bot = self.slice_ring(z_lo);
        let top = self.slice_ring(z_hi);
        let n = self.rulings.len();
        let base = out.vertex_count() as u32;
        for i in 0..n {
            let (_, _, norm, color, mat) = self.rulings[i];
            let inv_n = [-norm[0], -norm[1], -norm[2]];
            out.push_vertex_with_mat(bot[i], inv_n, color, mat);
            out.push_vertex_with_mat(top[i], inv_n, color, mat);
        }
        for i in 0..n {
            let next = (i + 1) % n;
            let b0 = base + (i * 2) as u32;
            let t0 = b0 + 1;
            let b1 = base + (next * 2) as u32;
            let t1 = b1 + 1;
            out.push_triangle(b0, t1, b1);
            out.push_triangle(b0, t0, t1);
        }
    }

    fn append_inverted_cap(&self, out: &mut GeoMesh, side: usize, z_override: f64) -> Option<()> {
        let mut remap = vec![u32::MAX; self.mesh.vertex_count()];
        let normal = if side == 0 {
            [0.0, 0.0, 1.0]
        } else {
            [0.0, 0.0, -1.0]
        };
        for tri in &self.cap_tris[side] {
            let mut ids = [0u32; 3];
            for (id, &i) in ids.iter_mut().zip(tri) {
                if remap[i] == u32::MAX {
                    let [x, y, _] = self.mesh.positions[i];
                    remap[i] = out.push_vertex_with_mat(
                        [x, y, z_override],
                        normal,
                        *self.mesh.colors.get(i)?,
                        *self.mesh.material_ids.get(i)?,
                    );
                }
                *id = remap[i];
            }
            ids.swap(1, 2);
            out.indices.extend(ids);
        }
        Some(())
    }
}

/// Runs a single 2D constrained Delaunay triangulation for `target_edges` minus `hole_edges`.
/// Returns `(vertices_xy, triangles_ccw, area2)` if the loops are strictly disjoint, closed,
/// and match `expected_area2`.
fn build_cdt_cap(
    target_edges: &[([f64; 3], [f64; 3])],
    hole_edges: &[([f64; 3], [f64; 3])],
    expected_area2: f64,
    area_ref: f64,
    tol: &AdaptiveTol,
) -> Option<(Vec<[f64; 2]>, Vec<[u32; 3]>)> {
    if expected_area2 <= tol.area_eps {
        return None;
    }
    let inv_grid = (1.0 / (tol.position_eps * 10.0)).clamp(1e4, 1e8);
    let count = target_edges.len() + hole_edges.len();
    let mut points = Vec::with_capacity(count);
    let mut starts = HashMap::with_capacity(count);
    let mut ends = Vec::with_capacity(count);

    for &(a, b) in target_edges {
        if starts.insert(xy_key_f64(a, inv_grid), points.len()).is_some() {
            return None;
        }
        points.push(Point2::new(a[0], a[1]));
        ends.push(xy_key_f64(b, inv_grid));
    }
    for &(a, b) in hole_edges {
        // Hole boundary is reversed (b -> a) so solid remains on the left.
        if starts.insert(xy_key_f64(b, inv_grid), points.len()).is_some() {
            return None;
        }
        points.push(Point2::new(b[0], b[1]));
        ends.push(xy_key_f64(a, inv_grid));
    }

    let mut constraints = Vec::with_capacity(count);
    let mut incoming = vec![false; count];
    for (from, key) in ends.iter().enumerate() {
        let to = *starts.get(key)?;
        if from == to || std::mem::replace(&mut incoming[to], true) {
            return None;
        }
        constraints.push([from, to]);
    }

    let mut conflict = false;
    let cdt = ConstrainedDelaunayTriangulation::<_>::try_bulk_load_cdt(points, constraints, |_| {
        conflict = true;
    })
    .ok()?;
    if conflict || cdt.num_vertices() != count || cdt.num_constraints() != count {
        return None;
    }

    let verts: Vec<[f64; 2]> = cdt
        .vertices()
        .map(|v| {
            let p = v.position();
            [p.x, p.y]
        })
        .collect();

    let mut seen = vec![false; cdt.num_all_faces()];
    let mut stack = Vec::new();
    for e in cdt.convex_hull() {
        stack.push((e.rev().face().as_inner()?, e.is_constraint_edge()));
    }

    let mut area2 = 0.0;
    let mut tris = Vec::with_capacity(count * 2);
    while let Some((face, inside)) = stack.pop() {
        if std::mem::replace(&mut seen[face.index()], true) {
            continue;
        }
        if inside {
            let [a, b, c] = face.vertices().map(|v| v.index() as u32);
            let pa = [verts[a as usize][0], verts[a as usize][1], 0.0];
            let pb = [verts[b as usize][0], verts[b as usize][1], 0.0];
            let pc = [verts[c as usize][0], verts[c as usize][1], 0.0];
            area2 += cross2d([pa, pb, pc]);
            tris.push([a, b, c]);
        }
        for e in face.adjacent_edges() {
            if let Some(other) = e.rev().face().as_inner() {
                stack.push((other, inside ^ e.is_constraint_edge()));
            }
        }
    }

    if (area2 - expected_area2).abs() > 1e-8 * area_ref.max(1.0) {
        return None;
    }

    Some((verts, tris))
}

fn emit_cdt_cap_into(
    out: &mut GeoMesh,
    verts: &[[f64; 2]],
    tris: &[[u32; 3]],
    z: f64,
    normal_up: bool,
    tint: Tint,
) {
    let base = out.vertex_count() as u32;
    let normal = if normal_up {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 0.0, -1.0]
    };
    for &[x, y] in verts {
        out.push_vertex_with_mat([x, y, z], normal, tint.0, tint.1);
    }
    for &[a, b, c] in tris {
        if normal_up {
            out.push_triangle(base + a, base + b, base + c);
        } else {
            out.push_triangle(base + a, base + c, base + b);
        }
    }
}

fn ring_area2(ring: &[[f64; 3]]) -> f64 {
    let mut sum = 0.0;
    let n = ring.len();
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    sum
}

/// Attempts fast `f64` layered-CDT subtraction (`target - tool`).
///
/// Supports:
/// 1. Through-holes (single or multi-hole prism arrays),
/// 2. Top or bottom blind bores (single or multi-hole prism arrays),
/// 3. Countersunk / tapered frustum bores (through, top-blind, or bottom-blind).
pub(crate) fn try_subtract_geo(target_mesh: &GeoMesh, tool_mesh: &GeoMesh) -> Option<GeoMesh> {
    let (min_v, max_v) = target_mesh.compute_aabb();
    let (tmin_v, tmax_v) = tool_mesh.compute_aabb();
    let tol = AdaptiveTol::from_aabbs(min_v, max_v, tmin_v, tmax_v);

    // Quick AABB disjoint reject in XY.
    if tmax_v.x <= min_v.x + tol.position_eps
        || tmin_v.x >= max_v.x - tol.position_eps
        || tmax_v.y <= min_v.y + tol.position_eps
        || tmin_v.y >= max_v.y - tol.position_eps
    {
        return None;
    }

    let strictly_inside_xy = tmin_v.x > min_v.x + tol.position_eps
        && tmax_v.x < max_v.x - tol.position_eps
        && tmin_v.y > min_v.y + tol.position_eps
        && tmax_v.y < max_v.y - tol.position_eps;

    let lo = min_v.z;
    let hi = max_v.z;
    let t_lo = tmin_v.z;
    let t_hi = tmax_v.z;

    let is_through = t_lo <= lo + tol.coplanar_eps && t_hi >= hi - tol.coplanar_eps;
    let is_top_blind =
        t_lo > lo + tol.coplanar_eps && t_lo < hi - tol.coplanar_eps && t_hi >= hi - tol.coplanar_eps;
    let is_bot_blind =
        t_lo <= lo + tol.coplanar_eps && t_hi > lo + tol.coplanar_eps && t_hi < hi - tol.coplanar_eps;

    if !is_through && !is_top_blind && !is_bot_blind {
        return None;
    }

    let target = Prism::extract(target_mesh, [lo, hi], true, &tol)?;

    if !strictly_inside_xy {
        if !is_through {
            return None;
        }
        let tool = Prism::extract(tool_mesh, [t_lo, t_hi], false, &tol)?;
        return try_subtract_open_slot_geo(target_mesh, tool_mesh, &target, &tool, [lo, hi], &tol);
    }
    let target_edges: Vec<([f64; 3], [f64; 3])> = target
        .edges
        .iter()
        .map(|&[u, v]| (target.mesh.positions[u], target.mesh.positions[v]))
        .collect();

    // Path 1: Vertical prism tool (handles through-holes AND blind holes, including 100+ hole arrays).
    if let Some(tool) = Prism::extract(tool_mesh, [t_lo, t_hi], false, &tol) {
        let expected = target.area2 - tool.area2;
        if expected <= tol.area_eps {
            return None;
        }
        let hole_edges: Vec<([f64; 3], [f64; 3])> = tool
            .edges
            .iter()
            .map(|&[u, v]| (tool.mesh.positions[u], tool.mesh.positions[v]))
            .collect();

        let (verts, tris) = build_cdt_cap(&target_edges, &hole_edges, expected, target.area2, &tol)?;

        let count = target.edges.len() + tool.edges.len();
        let mut out = GeoMesh::with_capacity(count * 6, count * 12);

        if is_through {
            emit_cdt_cap_into(&mut out, &verts, &tris, lo, false, target.caps[0]);
            emit_cdt_cap_into(&mut out, &verts, &tris, hi, true, target.caps[1]);
            target.append_walls(&mut out, [lo, hi], false)?;
            tool.append_walls(&mut out, [lo, hi], true)?;
        } else if is_top_blind {
            // Untouched bottom cap + outer walls, CDT top cap, clamped inverted bore walls, inverted bore floor.
            target.append_cap(&mut out, 0, lo, false)?;
            emit_cdt_cap_into(&mut out, &verts, &tris, hi, true, target.caps[1]);
            target.append_walls(&mut out, [lo, hi], false)?;
            tool.append_walls(&mut out, [t_lo, hi], true)?;
            tool.append_cap(&mut out, 0, t_lo, true)?;
        } else {
            // Bottom blind bore: untouched top cap + outer walls, CDT bottom cap, clamped bore walls, inverted bore ceiling.
            emit_cdt_cap_into(&mut out, &verts, &tris, lo, false, target.caps[0]);
            target.append_cap(&mut out, 1, hi, false)?;
            target.append_walls(&mut out, [lo, hi], false)?;
            tool.append_walls(&mut out, [lo, t_hi], true)?;
            tool.append_cap(&mut out, 1, t_hi, true)?;
        }

        if !out.audit_topology().is_watertight {
            return None;
        }
        if !target_mesh.topo.is_empty() || !tool_mesh.topo.is_empty() {
            let mut recovered = crate::surface_recovery::recover_topology(&out, "profile_cdt");
            for face in &mut recovered.faces {
                let from_tool = matches!(face.surface, SurfaceParam::Cylinder { outward: false, .. })
                    || (is_top_blind && matches!(face.surface, SurfaceParam::Plane { origin, .. } if (origin[2] - t_lo).abs() <= tol.coplanar_eps * 10.0))
                    || (is_bot_blind && matches!(face.surface, SurfaceParam::Plane { origin, .. } if (origin[2] - t_hi).abs() <= tol.coplanar_eps * 10.0));
                let parent_face = if from_tool {
                    tool_mesh.topo.faces.first().map(|f| f.id).unwrap_or(FaceId(0))
                } else {
                    target_mesh.topo.faces.first().map(|f| f.id).unwrap_or(FaceId(0))
                };
                face.origin = BooleanOrigin::BooleanDerived {
                    op_id: "profile_cdt".to_string(),
                    op: BooleanKind::Subtract,
                            from_tool,
                            inverted: from_tool,
                    parent_face,
                };
            }
            out.topo = recovered;
        }
        return Some(out);
    }

    // Path 2: Tapered frustum / countersunk cone tool (through, top-blind, or bottom-blind).
    if let Some(frustum) = Frustum::extract(tool_mesh, [t_lo, t_hi], &tol) {
        let n_seg = frustum.rulings.len();
        let mut out = GeoMesh::with_capacity((target.edges.len() + n_seg) * 6, (target.edges.len() + n_seg) * 12);

        if is_through {
            let bot_ring = frustum.slice_ring(lo);
            let top_ring = frustum.slice_ring(hi);
            let bot_area = ring_area2(&bot_ring);
            let top_area = ring_area2(&top_ring);
            if bot_area <= tol.area_eps || top_area <= tol.area_eps {
                return None;
            }
            let bot_edges: Vec<_> = (0..n_seg)
                .map(|i| (bot_ring[i], bot_ring[(i + 1) % n_seg]))
                .collect();
            let top_edges: Vec<_> = (0..n_seg)
                .map(|i| (top_ring[i], top_ring[(i + 1) % n_seg]))
                .collect();

            let (bv, bt) = build_cdt_cap(&target_edges, &bot_edges, target.area2 - bot_area, target.area2, &tol)?;
            let (tv, tt) = build_cdt_cap(&target_edges, &top_edges, target.area2 - top_area, target.area2, &tol)?;

            emit_cdt_cap_into(&mut out, &bv, &bt, lo, false, target.caps[0]);
            emit_cdt_cap_into(&mut out, &tv, &tt, hi, true, target.caps[1]);
            target.append_walls(&mut out, [lo, hi], false)?;
            frustum.append_inverted_wall(&mut out, lo, hi);
        } else if is_top_blind {
            let top_ring = frustum.slice_ring(hi);
            let top_area = ring_area2(&top_ring);
            if top_area <= tol.area_eps {
                return None;
            }
            let top_edges: Vec<_> = (0..n_seg)
                .map(|i| (top_ring[i], top_ring[(i + 1) % n_seg]))
                .collect();
            let (tv, tt) = build_cdt_cap(&target_edges, &top_edges, target.area2 - top_area, target.area2, &tol)?;

            target.append_cap(&mut out, 0, lo, false)?;
            emit_cdt_cap_into(&mut out, &tv, &tt, hi, true, target.caps[1]);
            target.append_walls(&mut out, [lo, hi], false)?;
            frustum.append_inverted_wall(&mut out, t_lo, hi);
            frustum.append_inverted_cap(&mut out, 0, t_lo)?;
        } else {
            let bot_ring = frustum.slice_ring(lo);
            let bot_area = ring_area2(&bot_ring);
            if bot_area <= tol.area_eps {
                return None;
            }
            let bot_edges: Vec<_> = (0..n_seg)
                .map(|i| (bot_ring[i], bot_ring[(i + 1) % n_seg]))
                .collect();
            let (bv, bt) = build_cdt_cap(&target_edges, &bot_edges, target.area2 - bot_area, target.area2, &tol)?;

            emit_cdt_cap_into(&mut out, &bv, &bt, lo, false, target.caps[0]);
            target.append_cap(&mut out, 1, hi, false)?;
            target.append_walls(&mut out, [lo, hi], false)?;
            frustum.append_inverted_wall(&mut out, lo, t_hi);
            frustum.append_inverted_cap(&mut out, 1, t_hi)?;
        }

        if !out.audit_topology().is_watertight {
            return None;
        }
        if !target_mesh.topo.is_empty() || !tool_mesh.topo.is_empty() {
            let mut recovered = crate::surface_recovery::recover_topology(&out, "profile_cdt_frustum");
            for face in &mut recovered.faces {
                let from_tool = matches!(face.surface, SurfaceParam::Cone { outward: false, .. })
                    || (is_top_blind && matches!(face.surface, SurfaceParam::Plane { origin, .. } if (origin[2] - t_lo).abs() <= tol.coplanar_eps * 10.0))
                    || (is_bot_blind && matches!(face.surface, SurfaceParam::Plane { origin, .. } if (origin[2] - t_hi).abs() <= tol.coplanar_eps * 10.0));
                let parent_face = if from_tool {
                    tool_mesh.topo.faces.first().map(|f| f.id).unwrap_or(FaceId(0))
                } else {
                    target_mesh.topo.faces.first().map(|f| f.id).unwrap_or(FaceId(0))
                };
                face.origin = BooleanOrigin::BooleanDerived {
                    op_id: "profile_cdt_frustum".to_string(),
                    op: BooleanKind::Subtract,
                            from_tool,
                            inverted: from_tool,
                    parent_face,
                };
            }
            out.topo = recovered;
        }
        return Some(out);
    }

    None
}

struct ClipSeg2 {
    a: [f64; 2],
    b: [f64; 2],
    na: [f64; 3],
    nb: [f64; 3],
    color: [u8; 3],
    mat: u8,
}

fn extract_prism_segs(prism: &Prism<'_>) -> Option<Vec<ClipSeg2>> {
    let mut segs = Vec::with_capacity(prism.edges.len());
    for &[u, v] in &prism.edges {
        let pa = prism.mesh.positions[u];
        let pb = prism.mesh.positions[v];
        let na = *prism.mesh.normals.get(u)?;
        let nb = *prism.mesh.normals.get(v)?;
        let na_v = DVec3::from_array(na);
        let nb_v = DVec3::from_array(nb);
        if !na_v.is_finite()
            || !nb_v.is_finite()
            || na_v.length_squared() < 1e-20
            || nb_v.length_squared() < 1e-20
        {
            return None;
        }
        segs.push(ClipSeg2 {
            a: [pa[0], pa[1]],
            b: [pb[0], pb[1]],
            na,
            nb,
            color: *prism.mesh.colors.get(u)?,
            mat: *prism.mesh.material_ids.get(u)?,
        });
    }
    Some(segs)
}

fn point_in_segs_2d(p: [f64; 2], segs: &[ClipSeg2]) -> bool {
    let mut inside = false;
    for seg in segs {
        let (x1, y1) = (seg.a[0], seg.a[1]);
        let (x2, y2) = (seg.b[0], seg.b[1]);
        let crosses = (y1 > p[1]) != (y2 > p[1]);
        if crosses {
            let x_int = x1 + (p[1] - y1) * (x2 - x1) / (y2 - y1);
            if p[0] < x_int {
                inside = !inside;
            }
        }
    }
    inside
}

fn point_seg_dist_sq_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len_sq = dx * dx + dy * dy;
    if len_sq <= 1e-30 {
        let ex = p[0] - a[0];
        let ey = p[1] - a[1];
        return ex * ex + ey * ey;
    }
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len_sq).clamp(0.0, 1.0);
    let qx = a[0] + t * dx;
    let qy = a[1] + t * dy;
    let ex = p[0] - qx;
    let ey = p[1] - qy;
    ex * ex + ey * ey
}

fn min_dist_sq_to_segs_2d(p: [f64; 2], segs: &[ClipSeg2]) -> f64 {
    let mut best = f64::INFINITY;
    for seg in segs {
        let d = point_seg_dist_sq_2d(p, seg.a, seg.b);
        if d < best {
            best = d;
        }
    }
    best
}

fn try_subtract_open_slot_geo(
    target_mesh: &GeoMesh,
    tool_mesh: &GeoMesh,
    target: &Prism<'_>,
    tool: &Prism<'_>,
    levels: [f64; 2],
    tol: &AdaptiveTol,
) -> Option<GeoMesh> {
    let target_segs = extract_prism_segs(target)?;
    let tool_segs = extract_prism_segs(tool)?;

    let mut t_splits: Vec<Vec<(f64, [f64; 2])>> = vec![Vec::new(); target_segs.len()];
    let mut u_splits: Vec<Vec<(f64, [f64; 2])>> = vec![Vec::new(); tool_segs.len()];
    let boundary_eps = (tol.position_eps * 10.0).max(1e-7);
    let boundary_eps_sq = boundary_eps * boundary_eps;
    let mut crossing_count = 0usize;

    for (i, ts) in target_segs.iter().enumerate() {
        let d1x = ts.b[0] - ts.a[0];
        let d1y = ts.b[1] - ts.a[1];
        let l1_sq = d1x * d1x + d1y * d1y;
        if l1_sq <= boundary_eps_sq {
            return None;
        }
        for (j, us) in tool_segs.iter().enumerate() {
            let d2x = us.b[0] - us.a[0];
            let d2y = us.b[1] - us.a[1];
            let l2_sq = d2x * d2x + d2y * d2y;
            if l2_sq <= boundary_eps_sq {
                return None;
            }
            let denom = d1x * d2y - d1y * d2x;
            let scale = (l1_sq * l2_sq).sqrt();
            if denom.abs() <= 1e-11 * scale {
                // Reject collinear/nearly-parallel overlaps to Manifold.
                if point_seg_dist_sq_2d(ts.a, us.a, us.b) <= boundary_eps_sq
                    || point_seg_dist_sq_2d(ts.b, us.a, us.b) <= boundary_eps_sq
                    || point_seg_dist_sq_2d(us.a, ts.a, ts.b) <= boundary_eps_sq
                    || point_seg_dist_sq_2d(us.b, ts.a, ts.b) <= boundary_eps_sq
                {
                    return None;
                }
                continue;
            }
            let rx = us.a[0] - ts.a[0];
            let ry = us.a[1] - ts.a[1];
            let t = (rx * d2y - ry * d2x) / denom;
            let u = (rx * d1y - ry * d1x) / denom;
            if t >= -1e-9 && t <= 1.0 + 1e-9 && u >= -1e-9 && u <= 1.0 + 1e-9 {
                let mut tc = t.clamp(0.0, 1.0);
                let mut uc = u.clamp(0.0, 1.0);
                let t_edge_tol = (boundary_eps / l1_sq.sqrt()).clamp(1e-7, 0.05);
                let u_edge_tol = (boundary_eps / l2_sq.sqrt()).clamp(1e-7, 0.05);
                let t_snap = if tc <= t_edge_tol {
                    tc = 0.0;
                    Some(ts.a)
                } else if tc >= 1.0 - t_edge_tol {
                    tc = 1.0;
                    Some(ts.b)
                } else {
                    None
                };
                let u_snap = if uc <= u_edge_tol {
                    uc = 0.0;
                    Some(us.a)
                } else if uc >= 1.0 - u_edge_tol {
                    uc = 1.0;
                    Some(us.b)
                } else {
                    None
                };
                // Pick one canonical shared point so split segments match bit-for-bit.
                let pt = if let Some(tp) = t_snap {
                    if let Some(up) = u_snap {
                        let dx = tp[0] - up[0];
                        let dy = tp[1] - up[1];
                        if dx * dx + dy * dy > boundary_eps_sq {
                            return None;
                        }
                    }
                    tp
                } else if let Some(up) = u_snap {
                    up
                } else {
                    [ts.a[0] + tc * d1x, ts.a[1] + tc * d1y]
                };
                if tc > 0.0 && tc < 1.0 {
                    t_splits[i].push((tc, pt));
                }
                if uc > 0.0 && uc < 1.0 {
                    u_splits[j].push((uc, pt));
                }
                crossing_count += 1;
            }
        }
    }

    if crossing_count < 2 {
        return None;
    }

    let mut surviving: Vec<ClipSeg2> = Vec::with_capacity(target_segs.len() + tool_segs.len());

    let lerp_n = |na: [f64; 3], nb: [f64; 3], t: f64, invert: bool| -> Option<[f64; 3]> {
        let a = DVec3::from_array(na);
        let b = DVec3::from_array(nb);
        let mut n = a.lerp(b, t).normalize_or_zero();
        if n.length_squared() < 1e-12 {
            return None;
        }
        if invert {
            n = -n;
        }
        Some(n.to_array())
    };

    // Split target segments and keep pieces strictly outside tool.
    for (i, ts) in target_segs.iter().enumerate() {
        let mut pts = Vec::with_capacity(t_splits[i].len() + 2);
        pts.push((0.0, ts.a));
        t_splits[i].sort_by(|x, y| x.0.total_cmp(&y.0));
        for &(tc, pt) in &t_splits[i] {
            if let Some(&(prev_t, _)) = pts.last() {
                if (tc - prev_t).abs() <= 1e-6 {
                    continue;
                }
            }
            pts.push((tc, pt));
        }
        pts.push((1.0, ts.b));
        for w in pts.windows(2) {
            let (t0, p0) = w[0];
            let (t1, p1) = w[1];
            let dx = p1[0] - p0[0];
            let dy = p1[1] - p0[1];
            if dx * dx + dy * dy <= boundary_eps_sq {
                return None;
            }
            let mid = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];
            if min_dist_sq_to_segs_2d(mid, &tool_segs) <= boundary_eps_sq {
                return None;
            }
            if !point_in_segs_2d(mid, &tool_segs) {
                surviving.push(ClipSeg2 {
                    a: p0,
                    b: p1,
                    na: lerp_n(ts.na, ts.nb, t0, false)?,
                    nb: lerp_n(ts.na, ts.nb, t1, false)?,
                    color: ts.color,
                    mat: ts.mat,
                });
            }
        }
    }

    // Split tool segments and keep pieces strictly inside target, reversed with inverted normals.
    for (j, us) in tool_segs.iter().enumerate() {
        let mut pts = Vec::with_capacity(u_splits[j].len() + 2);
        pts.push((0.0, us.a));
        u_splits[j].sort_by(|x, y| x.0.total_cmp(&y.0));
        for &(uc, pt) in &u_splits[j] {
            if let Some(&(prev_u, _)) = pts.last() {
                if (uc - prev_u).abs() <= 1e-6 {
                    continue;
                }
            }
            pts.push((uc, pt));
        }
        pts.push((1.0, us.b));
        for w in pts.windows(2) {
            let (u0, p0) = w[0];
            let (u1, p1) = w[1];
            let dx = p1[0] - p0[0];
            let dy = p1[1] - p0[1];
            if dx * dx + dy * dy <= boundary_eps_sq {
                return None;
            }
            let mid = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];
            if min_dist_sq_to_segs_2d(mid, &target_segs) <= boundary_eps_sq {
                return None;
            }
            if point_in_segs_2d(mid, &target_segs) {
                surviving.push(ClipSeg2 {
                    a: p1,
                    b: p0,
                    na: lerp_n(us.na, us.nb, u1, true)?,
                    nb: lerp_n(us.na, us.nb, u0, true)?,
                    color: us.color,
                    mat: us.mat,
                });
            }
        }
    }

    if surviving.len() < 3 {
        return None;
    }

    let expected_area2: f64 = surviving
        .iter()
        .map(|seg| seg.a[0] * seg.b[1] - seg.a[1] * seg.b[0])
        .sum();
    if expected_area2 <= tol.area_eps || expected_area2 >= target.area2 - tol.area_eps {
        return None;
    }

    let cap_edges: Vec<([f64; 3], [f64; 3])> = surviving
        .iter()
        .map(|seg| ([seg.a[0], seg.a[1], levels[0]], [seg.b[0], seg.b[1], levels[0]]))
        .collect();
    let (verts, tris) = build_cdt_cap(&cap_edges, &[], expected_area2, target.area2, tol)?;

    let [lo, hi] = levels;
    let mut out = GeoMesh::with_capacity(surviving.len() * 6, surviving.len() * 12);
    emit_cdt_cap_into(&mut out, &verts, &tris, lo, false, target.caps[0]);
    emit_cdt_cap_into(&mut out, &verts, &tris, hi, true, target.caps[1]);

    for seg in &surviving {
        let a_lo = out.push_vertex_with_mat([seg.a[0], seg.a[1], lo], seg.na, seg.color, seg.mat);
        let b_lo = out.push_vertex_with_mat([seg.b[0], seg.b[1], lo], seg.nb, seg.color, seg.mat);
        let b_hi = out.push_vertex_with_mat([seg.b[0], seg.b[1], hi], seg.nb, seg.color, seg.mat);
        let a_hi = out.push_vertex_with_mat([seg.a[0], seg.a[1], hi], seg.na, seg.color, seg.mat);
        out.push_triangle(a_lo, b_lo, b_hi);
        out.push_triangle(a_lo, b_hi, a_hi);
    }

    if !out.audit_topology().is_watertight || !out.renderable() {
        return None;
    }

    if !target_mesh.topo.is_empty() || !tool_mesh.topo.is_empty() {
        let mut recovered = crate::surface_recovery::recover_topology(&out, "profile_cdt_slot");
        for face in &mut recovered.faces {
            let from_tool = matches!(face.surface, SurfaceParam::Cylinder { outward: false, .. });
            let parent_face = if from_tool {
                tool_mesh.topo.faces.first().map(|f| f.id).unwrap_or(FaceId(0))
            } else {
                target_mesh.topo.faces.first().map(|f| f.id).unwrap_or(FaceId(0))
            };
            face.origin = BooleanOrigin::BooleanDerived {
                op_id: "profile_cdt_slot".to_string(),
                op: BooleanKind::Subtract,
                    from_tool,
                    inverted: from_tool,
                parent_face,
            };
        }
        out.topo = recovered;
    }

    Some(out)
}
