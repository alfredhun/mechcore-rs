//! General Mesh Bevel/Chamfer & Shell Operators driven by Semantic Selectors (v1.5.7).
//!
//! - `bevel_mesh`: Watertight geometric chamfer (`segments == 1`) and smooth curved fillet
//!   (`segments >= 2`) along selector-matched crease edges, with coplanar-group vertex insetting
//!   and watertight corner patch stitching.
//! - `shell_mesh`: Watertight thin-walled hollowing with angle-weighted miter-clamped inner
//!   offset and outward-normal rim quads along open boundary half-edges.
//! - Strictly zero-texture (no UVs) and zero external crate dependencies beyond `std` & `glam`.

use crate::geo_kernel::GeoMesh;
use crate::mesh::Mesh;
use crate::schema::SemanticSelector;
use crate::surface_recovery::recover_topology;
use crate::topo_lineage::CurveParam;
use glam::{DVec3, Vec3};
use std::collections::{HashMap, HashSet};

#[inline]
fn quantize_pos(p: [f32; 3]) -> (i64, i64, i64) {
    (
        (p[0] as f64 * 1000.0).round() as i64,
        (p[1] as f64 * 1000.0).round() as i64,
        (p[2] as f64 * 1000.0).round() as i64,
    )
}

#[inline]
fn edge_key(u: usize, v: usize) -> (usize, usize) {
    if u < v {
        (u, v)
    } else {
        (v, u)
    }
}

#[inline]
fn avg_color(c0: [u8; 3], c1: [u8; 3]) -> [u8; 3] {
    [
        ((c0[0] as u16 + c1[0] as u16) / 2) as u8,
        ((c0[1] as u16 + c1[1] as u16) / 2) as u8,
        ((c0[2] as u16 + c1[2] as u16) / 2) as u8,
    ]
}

struct WeldedFace {
    verts: [usize; 3],
    normal: Vec3,
    centroid: Vec3,
    color: [u8; 3],
    material_id: u8,
}

struct WeldedMesh {
    positions: Vec<Vec3>,
    faces: Vec<WeldedFace>,
    aabb_min: Vec3,
    aabb_max: Vec3,
}

impl WeldedMesh {
    fn from_mesh(src: &Mesh) -> Self {
        let mut key_to_id: HashMap<(i64, i64, i64), usize> =
            HashMap::with_capacity(src.vertex_count());
        let mut orig_to_welded: Vec<usize> = Vec::with_capacity(src.vertex_count());
        let mut pos_sum: Vec<Vec3> = Vec::new();
        let mut pos_cnt: Vec<u32> = Vec::new();

        for &p in &src.positions {
            let k = quantize_pos(p);
            let v = Vec3::from_array(p);
            let wid = if let Some(&existing) = key_to_id.get(&k) {
                pos_sum[existing] += v;
                pos_cnt[existing] += 1;
                existing
            } else {
                let id = pos_sum.len();
                key_to_id.insert(k, id);
                pos_sum.push(v);
                pos_cnt.push(1);
                id
            };
            orig_to_welded.push(wid);
        }

        let positions: Vec<Vec3> = pos_sum
            .into_iter()
            .zip(pos_cnt)
            .map(|(s, c)| s / (c.max(1) as f32))
            .collect();

        let mut aabb_min = Vec3::splat(f32::INFINITY);
        let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
        for &p in &positions {
            if p.is_finite() {
                aabb_min = aabb_min.min(p);
                aabb_max = aabb_max.max(p);
            }
        }
        if !aabb_min.is_finite() || !aabb_max.is_finite() {
            aabb_min = Vec3::ZERO;
            aabb_max = Vec3::ZERO;
        }

        let mut faces = Vec::with_capacity(src.triangle_count());
        for tri in src.indices.chunks_exact(3) {
            let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if ia >= orig_to_welded.len()
                || ib >= orig_to_welded.len()
                || ic >= orig_to_welded.len()
            {
                continue;
            }
            let (wa, wb, wc) = (orig_to_welded[ia], orig_to_welded[ib], orig_to_welded[ic]);
            if wa == wb || wb == wc || wc == wa {
                continue;
            }
            let pa = positions[wa];
            let pb = positions[wb];
            let pc = positions[wc];
            let cross = (pb - pa).cross(pc - pa);
            let len = cross.length();
            if len < 1e-6 {
                continue;
            }
            let normal = cross / len;
            let centroid = (pa + pb + pc) * (1.0 / 3.0);
            let color = src.colors.get(ia).copied().unwrap_or([186, 192, 198]);
            let material_id = src.material_ids.get(ia).copied().unwrap_or(0);
            faces.push(WeldedFace {
                verts: [wa, wb, wc],
                normal,
                centroid,
                color,
                material_id,
            });
        }

        Self {
            positions,
            faces,
            aabb_min,
            aabb_max,
        }
    }
}

fn face_matches_selector(
    face: &WeldedFace,
    selector: &SemanticSelector,
    aabb_min: Vec3,
    aabb_max: Vec3,
) -> bool {
    let z_span = (aabb_max.z - aabb_min.z).max(1e-4);
    let eps_z = (z_span * 1e-3).max(1e-2);
    match selector {
        SemanticSelector::All => true,
        SemanticSelector::Top | SemanticSelector::TopRim => {
            face.normal.z > 0.7 && face.centroid.z >= aabb_max.z - eps_z
        }
        SemanticSelector::Bottom | SemanticSelector::BottomRim => {
            face.normal.z < -0.7 && face.centroid.z <= aabb_min.z + eps_z
        }
        SemanticSelector::Sides | SemanticSelector::OuterRim | SemanticSelector::Vertical => {
            face.normal.z.abs() < 0.3
        }
        SemanticSelector::Horizontal => face.normal.z.abs() > 0.7,
        SemanticSelector::ByNormal { dir, tolerance_deg } => {
            let d = Vec3::from_array(*dir).normalize_or_zero();
            d.length_squared() > 1e-8 && face.normal.dot(d) >= tolerance_deg.to_radians().cos()
        }
        SemanticSelector::ZRange { min_z, max_z } => {
            face.centroid.z >= *min_z - 1e-4 && face.centroid.z <= *max_z + 1e-4
        }
        SemanticSelector::SharpEdges { .. } | SemanticSelector::NamedEdge { .. } => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn push_tri_checked(
    out: &mut Mesh,
    a: Vec3,
    b: Vec3,
    c: Vec3,
    na: Vec3,
    nb: Vec3,
    nc: Vec3,
    color: [u8; 3],
    material_id: u8,
) {
    let cross = (b - a).cross(c - a);
    let len = cross.length();
    if len < 1e-7 {
        return;
    }
    let flat_n = cross / len;
    let norm_or = |n: Vec3| -> [f32; 3] {
        if n.length_squared() > 1e-8 {
            n.normalize().to_array()
        } else {
            flat_n.to_array()
        }
    };
    let ia = out.push_vertex_with_mat(a.to_array(), norm_or(na), color, material_id);
    let ib = out.push_vertex_with_mat(b.to_array(), norm_or(nb), color, material_id);
    let ic = out.push_vertex_with_mat(c.to_array(), norm_or(nc), color, material_id);
    out.push_triangle(ia, ib, ic);
}

fn eval_bevel_arc(
    p0: Vec3,
    p1: Vec3,
    ctrl: Vec3,
    n0: Vec3,
    n1: Vec3,
    segs: usize,
) -> Vec<(Vec3, Vec3)> {
    let mut pts = Vec::with_capacity(segs + 1);
    for k in 0..=segs {
        let t = (k as f32) / (segs as f32);
        let omt = 1.0 - t;
        let p = p0 * (omt * omt) + ctrl * (2.0 * omt * t) + p1 * (t * t);
        let n = n0.lerp(n1, t).normalize_or_zero();
        pts.push((p, n));
    }
    pts
}

struct CornerArc {
    src_group: usize,
    dst_group: usize,
    points: Vec<(Vec3, Vec3)>,
    color: [u8; 3],
    material_id: u8,
}

/// Performs watertight geometric edge chamfer (`segments == 1`) or smooth fillet (`segments >= 2`)
/// on crease edges matching `selector`. Returns `src.clone()` if no edges match.
pub fn bevel_mesh(src: &Mesh, selector: &SemanticSelector, width: f32, segments: u32) -> Mesh {
    bevel_mesh_checked(src, selector, width, segments).unwrap_or_else(|_| src.clone())
}

/// Checked bevel returning `Err(0)` when `selector` matches zero edges (never silently no-ops).
pub fn bevel_mesh_checked(
    src: &Mesh,
    selector: &SemanticSelector,
    width: f32,
    segments: u32,
) -> Result<Mesh, usize> {
    if src.triangle_count() == 0 || !width.is_finite() || width <= 0.0 {
        return Err(0);
    }
    let segs = segments.clamp(1, 8) as usize;
    let wm = WeldedMesh::from_mesh(src);
    if wm.faces.is_empty() {
        return Err(0);
    }

    // Build edge -> adjacent faces map.
    let mut edge_faces: HashMap<(usize, usize), Vec<usize>> =
        HashMap::with_capacity(wm.faces.len() * 2);
    for (fi, f) in wm.faces.iter().enumerate() {
        let [a, b, c] = f.verts;
        edge_faces.entry(edge_key(a, b)).or_default().push(fi);
        edge_faces.entry(edge_key(b, c)).or_default().push(fi);
        edge_faces.entry(edge_key(c, a)).or_default().push(fi);
    }

    let z_span = (wm.aabb_max.z - wm.aabb_min.z).max(1e-4);
    let xy_span = (wm.aabb_max.x - wm.aabb_min.x)
        .max(wm.aabb_max.y - wm.aabb_min.y)
        .max(1e-4);
    let eps_z = (z_span * 1e-3).max(1e-2);
    let eps_xy = (xy_span * 1e-3).max(1e-2);
    let xy_center_x = (wm.aabb_min.x + wm.aabb_max.x) * 0.5;
    let xy_center_y = (wm.aabb_min.y + wm.aabb_max.y) * 0.5;
    let mut max_xy_r = 0.0_f32;
    for &p in &wm.positions {
        let r = ((p.x - xy_center_x).powi(2) + (p.y - xy_center_y).powi(2)).sqrt();
        max_xy_r = max_xy_r.max(r);
    }

    let cos_thresh = match selector {
        SemanticSelector::SharpEdges { min_angle_deg } => min_angle_deg.to_radians().cos(),
        _ => 25.0_f32.to_radians().cos(),
    };

    let named_edge_curves: Vec<(CurveParam, f64)> = match selector {
        SemanticSelector::NamedEdge { name } => {
            let geo = GeoMesh::from_mesh(src);
            let topo = recover_topology(&geo, "part");
            topo.select_edges_matching(name)
                .into_iter()
                .map(|e| (e.curve.clone(), e.fit_tolerance))
                .collect()
        }
        _ => Vec::new(),
    };

    let mut selected_edges: HashSet<(usize, usize)> = HashSet::new();
    for (&ek, adj) in &edge_faces {
        if adj.len() != 2 {
            continue;
        }
        let f0 = &wm.faces[adj[0]];
        let f1 = &wm.faces[adj[1]];
        if f0.normal.dot(f1.normal) >= cos_thresh {
            continue;
        }
        let pu = wm.positions[ek.0];
        let pv = wm.positions[ek.1];
        let mid = (pu + pv) * 0.5;
        let dir = (pv - pu).normalize_or_zero();

        let matched = match selector {
            SemanticSelector::All | SemanticSelector::SharpEdges { .. } => true,
            SemanticSelector::TopRim => {
                mid.z >= wm.aabb_max.z - eps_z
                    || face_matches_selector(f0, &SemanticSelector::Top, wm.aabb_min, wm.aabb_max)
                    || face_matches_selector(f1, &SemanticSelector::Top, wm.aabb_min, wm.aabb_max)
            }
            SemanticSelector::BottomRim => {
                mid.z <= wm.aabb_min.z + eps_z
                    || face_matches_selector(f0, &SemanticSelector::Bottom, wm.aabb_min, wm.aabb_max)
                    || face_matches_selector(f1, &SemanticSelector::Bottom, wm.aabb_min, wm.aabb_max)
            }
            SemanticSelector::OuterRim => {
                let on_box_rim = mid.x <= wm.aabb_min.x + eps_xy
                    || mid.x >= wm.aabb_max.x - eps_xy
                    || mid.y <= wm.aabb_min.y + eps_xy
                    || mid.y >= wm.aabb_max.y - eps_xy;
                let mid_r = ((mid.x - xy_center_x).powi(2) + (mid.y - xy_center_y).powi(2)).sqrt();
                on_box_rim || (max_xy_r > 1e-4 && mid_r >= max_xy_r - eps_xy * 2.0)
            }
            SemanticSelector::Vertical => dir.z.abs() > 0.85,
            SemanticSelector::Horizontal => dir.z.abs() < 0.15,
            SemanticSelector::Top
            | SemanticSelector::Bottom
            | SemanticSelector::Sides
            | SemanticSelector::ByNormal { .. }
            | SemanticSelector::ZRange { .. } => {
                face_matches_selector(f0, selector, wm.aabb_min, wm.aabb_max)
                    || face_matches_selector(f1, selector, wm.aabb_min, wm.aabb_max)
            }
            SemanticSelector::NamedEdge { .. } => {
                let pu_d = DVec3::new(pu.x as f64, pu.y as f64, pu.z as f64);
                let pv_d = DVec3::new(pv.x as f64, pv.y as f64, pv.z as f64);
                let mid_d = DVec3::new(mid.x as f64, mid.y as f64, mid.z as f64);
                let chord_len = (pv_d - pu_d).length();
                named_edge_curves.iter().any(|(curve, fit_tol)| {
                    let end_tol = (fit_tol + 2e-2).max(5e-2);
                    let mid_tol = end_tol + 0.15 * chord_len;
                    curve.distance_to_point(pu_d) <= end_tol
                        && curve.distance_to_point(pv_d) <= end_tol
                        && curve.distance_to_point(mid_d) <= mid_tol
                })
            }
        };

        if matched {
            selected_edges.insert(ek);
        }
    }

    if selected_edges.is_empty() {
        return Err(0);
    }

    // Clamp bevel width relative to minimum edge length adjacent to selected vertices so
    // inset edges never cross midpoints.
    let mut selected_verts: HashSet<usize> = HashSet::with_capacity(selected_edges.len() * 2);
    let mut min_edge_len = f32::INFINITY;
    for &(u, v) in &selected_edges {
        selected_verts.insert(u);
        selected_verts.insert(v);
        let len = (wm.positions[v] - wm.positions[u]).length();
        if len > 1e-5 {
            min_edge_len = min_edge_len.min(len);
        }
    }
    for f in &wm.faces {
        let [a, b, c] = f.verts;
        for (u, v) in [(a, b), (b, c), (c, a)] {
            if selected_verts.contains(&u) || selected_verts.contains(&v) {
                let len = (wm.positions[v] - wm.positions[u]).length();
                if len > 1e-5 {
                    min_edge_len = min_edge_len.min(len);
                }
            }
        }
    }
    if !min_edge_len.is_finite() {
        return Err(0);
    }
    let w = width.clamp(1e-4, (min_edge_len * 0.35).max(1e-4));

    // Build per-vertex incident face lists.
    let n_verts = wm.positions.len();
    let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); n_verts];
    for (fi, f) in wm.faces.iter().enumerate() {
        for &v in &f.verts {
            vert_faces[v].push(fi);
        }
    }

    // Partition each vertex's incident faces into connected groups separated by selected edges.
    // Faces in the same group share unselected edges (such as coplanar quad diagonals) and thus
    // receive the exact same inset vertex position, guaranteeing zero cracks.
    let mut face_corner_group: HashMap<(usize, usize), usize> =
        HashMap::with_capacity(wm.faces.len() * 3);
    let mut vert_group_pos: Vec<Vec<Vec3>> = vec![Vec::new(); n_verts];
    let mut vert_group_norm: Vec<Vec<Vec3>> = vec![Vec::new(); n_verts];

    for v in 0..n_verts {
        let inc = &vert_faces[v];
        if inc.is_empty() {
            continue;
        }
        if !selected_verts.contains(&v) {
            vert_group_pos[v].push(wm.positions[v]);
            let mut n_sum = Vec3::ZERO;
            for &fi in inc {
                face_corner_group.insert((fi, v), 0);
                n_sum += wm.faces[fi].normal;
            }
            vert_group_norm[v].push(n_sum.normalize_or_zero());
            continue;
        }

        // BFS over incident faces connected via unselected edges (v, other).
        let mut visited: Vec<bool> = vec![false; inc.len()];
        let mut face_to_local: HashMap<usize, usize> = HashMap::with_capacity(inc.len());
        for (li, &fi) in inc.iter().enumerate() {
            face_to_local.insert(fi, li);
        }

        for start_li in 0..inc.len() {
            if visited[start_li] {
                continue;
            }
            let g_id = vert_group_pos[v].len();
            let mut queue = vec![start_li];
            visited[start_li] = true;
            let mut group_faces = Vec::new();

            while let Some(cur_li) = queue.pop() {
                let fi = inc[cur_li];
                group_faces.push(fi);
                face_corner_group.insert((fi, v), g_id);

                let f = &wm.faces[fi];
                for &other in &f.verts {
                    if other == v {
                        continue;
                    }
                    let ek = edge_key(v, other);
                    if selected_edges.contains(&ek) {
                        continue;
                    }
                    if let Some(adj) = edge_faces.get(&ek) {
                        for &nfi in adj {
                            if let Some(&nli) = face_to_local.get(&nfi) {
                                if !visited[nli] {
                                    visited[nli] = true;
                                    queue.push(nli);
                                }
                            }
                        }
                    }
                }
            }

            // Compute inward tangent vectors for all selected edges bordering this group at v.
            let mut in_dirs: Vec<Vec3> = Vec::new();
            let mut seen_other: HashSet<usize> = HashSet::new();
            let mut n_sum = Vec3::ZERO;

            for &fi in &group_faces {
                let f = &wm.faces[fi];
                n_sum += f.normal;
                let [va, vb, vc] = f.verts;
                let (o1, o2) = if va == v {
                    (vb, vc)
                } else if vb == v {
                    (vc, va)
                } else {
                    (va, vb)
                };
                for (edge_other, third) in [(o1, o2), (o2, o1)] {
                    if selected_edges.contains(&edge_key(v, edge_other))
                        && seen_other.insert(edge_other)
                    {
                        let edge_dir = (wm.positions[edge_other] - wm.positions[v])
                            .normalize_or_zero();
                        let to_third = wm.positions[third] - wm.positions[v];
                        let in_vec = to_third - edge_dir * to_third.dot(edge_dir);
                        if in_vec.length_squared() > 1e-10 {
                            in_dirs.push(in_vec.normalize());
                        }
                    }
                }
            }

            let delta = if in_dirs.is_empty() {
                Vec3::ZERO
            } else if in_dirs.len() == 1 {
                in_dirs[0] * w
            } else {
                let mut sum_dir = Vec3::ZERO;
                for &d in &in_dirs {
                    sum_dir += d;
                }
                let b = sum_dir.normalize_or_zero();
                if b.length_squared() < 1e-8 {
                    Vec3::ZERO
                } else {
                    let mut cos_sum = 0.0_f32;
                    for &d in &in_dirs {
                        cos_sum += b.dot(d);
                    }
                    let avg_cos = (cos_sum / (in_dirs.len() as f32)).max(0.35);
                    let raw = b * (w / avg_cos);
                    let max_len = w * 2.5;
                    if raw.length() > max_len {
                        raw.normalize_or_zero() * max_len
                    } else {
                        raw
                    }
                }
            };

            vert_group_pos[v].push(wm.positions[v] + delta);
            vert_group_norm[v].push(n_sum.normalize_or_zero());
        }
    }

    let mut out = Mesh::with_capacity(
        src.vertex_count() + selected_edges.len() * (segs + 1) * 4,
        src.index_count() + selected_edges.len() * segs * 6,
    );

    // 1. Emit all original faces with their inset group vertices.
    for (fi, f) in wm.faces.iter().enumerate() {
        let [a, b, c] = f.verts;
        let ga = *face_corner_group.get(&(fi, a)).unwrap_or(&0);
        let gb = *face_corner_group.get(&(fi, b)).unwrap_or(&0);
        let gc = *face_corner_group.get(&(fi, c)).unwrap_or(&0);
        let pa = vert_group_pos[a][ga];
        let pb = vert_group_pos[b][gb];
        let pc = vert_group_pos[c][gc];
        push_tri_checked(
            &mut out,
            pa,
            pb,
            pc,
            f.normal,
            f.normal,
            f.normal,
            f.color,
            f.material_id,
        );
    }

    // 2. Emit bevel strips along every selected edge in deterministic sorted order,
    //    and collect directed boundary arcs for multi-group corners.
    let mut sorted_edges: Vec<(usize, usize)> = selected_edges.iter().copied().collect();
    sorted_edges.sort_unstable();

    let mut corner_arcs: HashMap<usize, Vec<CornerArc>> = HashMap::new();

    for (u, v) in sorted_edges {
        let Some(adj) = edge_faces.get(&(u, v)) else {
            continue;
        };
        if adj.len() != 2 {
            continue;
        }
        let f0_idx = adj[0];
        let f1_idx = adj[1];
        let f0 = &wm.faces[f0_idx];
        let f1 = &wm.faces[f1_idx];

        // Orient (eu, ev) to match f0's CCW half-edge order.
        let [a, b, c] = f0.verts;
        let (eu, ev) = if (a == u && b == v) || (b == u && c == v) || (c == u && a == v) {
            (u, v)
        } else {
            (v, u)
        };

        let g0_u = *face_corner_group.get(&(f0_idx, eu)).unwrap_or(&0);
        let g0_v = *face_corner_group.get(&(f0_idx, ev)).unwrap_or(&0);
        let g1_u = *face_corner_group.get(&(f1_idx, eu)).unwrap_or(&0);
        let g1_v = *face_corner_group.get(&(f1_idx, ev)).unwrap_or(&0);

        let p0_u = vert_group_pos[eu][g0_u];
        let p1_u = vert_group_pos[eu][g1_u];
        let p0_v = vert_group_pos[ev][g0_v];
        let p1_v = vert_group_pos[ev][g1_v];

        let ed_uv = (wm.positions[ev] - wm.positions[eu]).normalize_or_zero();
        let ctrl_u = if vert_group_pos[eu].len() <= 2 {
            wm.positions[eu]
        } else {
            let mid_u = (p0_u + p1_u) * 0.5;
            wm.positions[eu] + ed_uv * (mid_u - wm.positions[eu]).dot(ed_uv)
        };
        let ctrl_v = if vert_group_pos[ev].len() <= 2 {
            wm.positions[ev]
        } else {
            let mid_v = (p0_v + p1_v) * 0.5;
            wm.positions[ev] + ed_uv * (mid_v - wm.positions[ev]).dot(ed_uv)
        };

        let arc_u = eval_bevel_arc(p0_u, p1_u, ctrl_u, f0.normal, f1.normal, segs);
        let arc_v = eval_bevel_arc(p0_v, p1_v, ctrl_v, f0.normal, f1.normal, segs);

        let strip_color = avg_color(f0.color, f1.color);
        let strip_mat = f0.material_id;

        for k in 0..segs {
            let (pu0, nu0) = arc_u[k];
            let (pu1, nu1) = arc_u[k + 1];
            let (pv0, nv0) = arc_v[k];
            let (pv1, nv1) = arc_v[k + 1];
            push_tri_checked(
                &mut out,
                pu0,
                pu1,
                pv1,
                nu0,
                nu1,
                nv1,
                strip_color,
                strip_mat,
            );
            push_tri_checked(
                &mut out,
                pu0,
                pv1,
                pv0,
                nu0,
                nv1,
                nv0,
                strip_color,
                strip_mat,
            );
        }

        // At eu, the strip traversed g0_u -> g1_u, so the adjacent corner patch traverses g1_u -> g0_u.
        if vert_group_pos[eu].len() >= 3 && g0_u != g1_u {
            let mut rev_pts = arc_u;
            rev_pts.reverse();
            corner_arcs.entry(eu).or_default().push(CornerArc {
                src_group: g1_u,
                dst_group: g0_u,
                points: rev_pts,
                color: strip_color,
                material_id: strip_mat,
            });
        }
        // At ev, the strip traversed g1_v -> g0_v, so the adjacent corner patch traverses g0_v -> g1_v.
        if vert_group_pos[ev].len() >= 3 && g0_v != g1_v {
            corner_arcs.entry(ev).or_default().push(CornerArc {
                src_group: g0_v,
                dst_group: g1_v,
                points: arc_v,
                color: strip_color,
                material_id: strip_mat,
            });
        }
    }

    // 3. Emit watertight corner patches at every vertex with >= 3 incident groups.
    let mut corner_verts: Vec<usize> = corner_arcs.keys().copied().collect();
    corner_verts.sort_unstable();

    for v in corner_verts {
        let Some(arcs) = corner_arcs.get(&v) else {
            continue;
        };
        if arcs.len() < 3 {
            continue;
        }
        let mut avg_n = Vec3::ZERO;
        for &gn in &vert_group_norm[v] {
            avg_n += gn;
        }
        let corner_n = avg_n.normalize_or_zero();

        let mut used = vec![false; arcs.len()];
        for start in 0..arcs.len() {
            if used[start] {
                continue;
            }
            let mut loop_pts: Vec<(Vec3, Vec3)> = Vec::new();
            let mut cur_idx = start;
            let start_group = arcs[start].src_group;
            let color = arcs[start].color;
            let mat = arcs[start].material_id;

            loop {
                used[cur_idx] = true;
                let arc = &arcs[cur_idx];
                // Append all points except the last (which equals the next arc's first point).
                if arc.points.len() > 1 {
                    loop_pts.extend_from_slice(&arc.points[..(arc.points.len() - 1)]);
                }
                let next_g = arc.dst_group;
                if next_g == start_group {
                    break;
                }
                let Some(next_idx) = (0..arcs.len())
                    .find(|&i| !used[i] && arcs[i].src_group == next_g)
                else {
                    break;
                };
                cur_idx = next_idx;
            }

            let m = loop_pts.len();
            if m < 3 {
                continue;
            }

            // Ensure consistent outward winding relative to corner_n.
            let mut signed_area = 0.0_f32;
            let p0 = loop_pts[0].0;
            for i in 1..(m - 1) {
                signed_area += (loop_pts[i].0 - p0)
                    .cross(loop_pts[i + 1].0 - p0)
                    .dot(corner_n);
            }
            if signed_area < 0.0 {
                loop_pts.reverse();
            }

            if m == 3 {
                push_tri_checked(
                    &mut out,
                    loop_pts[0].0,
                    loop_pts[1].0,
                    loop_pts[2].0,
                    loop_pts[0].1,
                    loop_pts[1].1,
                    loop_pts[2].1,
                    color,
                    mat,
                );
            } else {
                let mut p_sum = Vec3::ZERO;
                for &(p, _) in &loop_pts {
                    p_sum += p;
                }
                let avg_p = p_sum / (m as f32);
                let bulge = if segs >= 2 { 0.36 } else { 0.0 };
                let center_p = avg_p.lerp(wm.positions[v], bulge);

                for i in 0..m {
                    let (pa, na) = loop_pts[i];
                    let (pb, nb) = loop_pts[(i + 1) % m];
                    push_tri_checked(
                        &mut out,
                        center_p,
                        pa,
                        pb,
                        corner_n,
                        na,
                        nb,
                        color,
                        mat,
                    );
                }
            }
        }
    }

    Ok(out)
}

/// Hollows `src` into a watertight thin-walled shell of thickness `wall_thickness`, removing
/// faces matched by `open_selector` (except `SemanticSelector::All`, which keeps a closed hollow
/// shell without opening) and stitching open boundary half-edges with outward-normal rim quads.
pub fn shell_mesh(
    src: &Mesh,
    open_selector: &SemanticSelector,
    wall_thickness: f32,
) -> Mesh {
    shell_mesh_checked(src, open_selector, wall_thickness).unwrap_or_else(|_| src.clone())
}

/// Checked shell returning `Err(0)` when a non-`All` `open_selector` matches zero faces.
pub fn shell_mesh_checked(
    src: &Mesh,
    open_selector: &SemanticSelector,
    wall_thickness: f32,
) -> Result<Mesh, usize> {
    if src.triangle_count() == 0 || !wall_thickness.is_finite() || wall_thickness <= 0.0 {
        return Err(0);
    }
    let wm = WeldedMesh::from_mesh(src);
    if wm.faces.is_empty() {
        return Err(0);
    }

    let mut kept_faces: Vec<usize> = Vec::with_capacity(wm.faces.len());
    for (fi, f) in wm.faces.iter().enumerate() {
        let is_open = match open_selector {
            SemanticSelector::All => false,
            _ => face_matches_selector(f, open_selector, wm.aabb_min, wm.aabb_max),
        };
        if !is_open {
            kept_faces.push(fi);
        }
    }
    if kept_faces.is_empty()
        || (!matches!(open_selector, SemanticSelector::All) && kept_faces.len() == wm.faces.len())
    {
        return Err(0);
    }

    let n_verts = wm.positions.len();
    let mut vert_norm_sum: Vec<Vec3> = vec![Vec3::ZERO; n_verts];
    let mut vert_face_norms: Vec<Vec<Vec3>> = vec![Vec::new(); n_verts];
    let mut half_edges: HashMap<(usize, usize), ([u8; 3], u8)> =
        HashMap::with_capacity(kept_faces.len() * 3);

    for &fi in &kept_faces {
        let f = &wm.faces[fi];
        let [a, b, c] = f.verts;
        let pa = wm.positions[a];
        let pb = wm.positions[b];
        let pc = wm.positions[c];

        let ang_a = (pb - pa)
            .normalize_or_zero()
            .dot((pc - pa).normalize_or_zero())
            .clamp(-1.0, 1.0)
            .acos();
        let ang_b = (pc - pb)
            .normalize_or_zero()
            .dot((pa - pb).normalize_or_zero())
            .clamp(-1.0, 1.0)
            .acos();
        let ang_c = (pa - pc)
            .normalize_or_zero()
            .dot((pb - pc).normalize_or_zero())
            .clamp(-1.0, 1.0)
            .acos();

        vert_norm_sum[a] += f.normal * ang_a;
        vert_norm_sum[b] += f.normal * ang_b;
        vert_norm_sum[c] += f.normal * ang_c;

        vert_face_norms[a].push(f.normal);
        vert_face_norms[b].push(f.normal);
        vert_face_norms[c].push(f.normal);

        half_edges.insert((a, b), (f.color, f.material_id));
        half_edges.insert((b, c), (f.color, f.material_id));
        half_edges.insert((c, a), (f.color, f.material_id));
    }

    // Miter-clamped inward offset: offset_dir = n / cos_factor.max(0.5), capped at 2.0 * wall_thickness.
    let mut inner_pos: Vec<Vec3> = Vec::with_capacity(n_verts);
    for v in 0..n_verts {
        let n = vert_norm_sum[v].normalize_or_zero();
        if n.length_squared() < 1e-8 {
            inner_pos.push(wm.positions[v]);
            continue;
        }
        let mut cos_factor = 1.0_f32;
        for &fn_i in &vert_face_norms[v] {
            let d = n.dot(fn_i);
            if d > 0.0 {
                cos_factor = cos_factor.min(d);
            }
        }
        let miter_scale = (1.0 / cos_factor.max(0.5)).min(2.0);
        inner_pos.push(wm.positions[v] - n * (wall_thickness * miter_scale));
    }

    let mut out = Mesh::with_capacity(kept_faces.len() * 6, kept_faces.len() * 6);

    // 1. Emit outer kept triangles (original winding) & inner cavity triangles (reversed winding).
    for &fi in &kept_faces {
        let f = &wm.faces[fi];
        let [a, b, c] = f.verts;
        push_tri_checked(
            &mut out,
            wm.positions[a],
            wm.positions[b],
            wm.positions[c],
            f.normal,
            f.normal,
            f.normal,
            f.color,
            f.material_id,
        );
        let neg_n = -f.normal;
        push_tri_checked(
            &mut out,
            inner_pos[a],
            inner_pos[c],
            inner_pos[b],
            neg_n,
            neg_n,
            neg_n,
            f.color,
            f.material_id,
        );
    }

    // 2. Emit watertight rim quads for every open boundary half-edge (u, v) lacking twin (v, u).
    let mut boundary_edges: Vec<(usize, usize, [u8; 3], u8)> = Vec::new();
    for (&(u, v), &(color, mat)) in &half_edges {
        if !half_edges.contains_key(&(v, u)) {
            boundary_edges.push((u, v, color, mat));
        }
    }
    boundary_edges.sort_unstable_by_key(|&(u, v, _, _)| (u, v));

    for (u, v, color, mat) in boundary_edges {
        let ou = wm.positions[u];
        let ov = wm.positions[v];
        let iu = inner_pos[u];
        let iv = inner_pos[v];
        let rim_n = {
            let c1 = (iu - ou).cross(iv - ou);
            if c1.length_squared() > 1e-10 {
                c1.normalize()
            } else {
                (iv - ou).cross(ov - ou).normalize_or_zero()
            }
        };
        push_tri_checked(&mut out, ou, iu, iv, rim_n, rim_n, rim_n, color, mat);
        push_tri_checked(&mut out, ou, iv, ov, rim_n, rim_n, rim_n, color, mat);
    }

    Ok(out)
}
