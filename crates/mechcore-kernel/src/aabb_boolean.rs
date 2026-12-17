//! Exact `f64` axis-aligned box / orthogonal-grid analytical Boolean fast path.
//!
//! Handles Union, Subtract, and Intersect of axis-aligned boxes (including coplanar
//! touching merges, coincident cancellation, and rectangular cuts) in pure `f64` with
//! zero `MeshGL` marshaling overhead, zero T-junctions, and 12-triangle collapse when
//! the resulting solid is a single uniform-face box.

use crate::geo_kernel::{AdaptiveTol, GeoMesh};
use crate::schema::BooleanKind;
use crate::surface_recovery::ortho_ref_dir;
use crate::topo_lineage::{BooleanOrigin, FaceId, SurfaceParam};
use glam::DVec3;

type Tint = ([u8; 3], u8);

/// Canonical 6 face directions: 0=-X, 1=+X, 2=-Y, 3=+Y, 4=-Z, 5=+Z.
const FACE_NORMALS: [[f64; 3]; 6] = [
    [-1.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, -1.0],
    [0.0, 0.0, 1.0],
];

struct ExactBox {
    min: [f64; 3],
    max: [f64; 3],
    face_tints: [Tint; 6],
}

impl ExactBox {
    #[inline]
    fn contains_point(&self, p: [f64; 3]) -> bool {
        p[0] > self.min[0]
            && p[0] < self.max[0]
            && p[1] > self.min[1]
            && p[1] < self.max[1]
            && p[2] > self.min[2]
            && p[2] < self.max[2]
    }

    #[inline]
    fn face_coord(&self, dir: usize) -> f64 {
        let axis = dir / 2;
        if dir % 2 == 0 {
            self.min[axis]
        } else {
            self.max[axis]
        }
    }
}

/// Recognizes an exact closed axis-aligned rectangular box in O(T) time.
fn extract_exact_box(mesh: &GeoMesh, tol: &AdaptiveTol) -> Option<ExactBox> {
    if mesh.indices.len() < 36 || mesh.indices.len() % 3 != 0 {
        return None;
    }
    let (min_v, max_v) = mesh.compute_aabb();
    let size = max_v - min_v;
    if !size.is_finite()
        || size.x <= tol.position_eps
        || size.y <= tol.position_eps
        || size.z <= tol.position_eps
    {
        return None;
    }

    let min = min_v.to_array();
    let max = max_v.to_array();
    let mut face_area2 = [0.0f64; 6];
    let mut face_tints: [Option<Tint>; 6] = [None; 6];

    for tri in mesh.indices.chunks_exact(3) {
        let ids = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        let p0 = DVec3::from_array(*mesh.positions.get(ids[0])?);
        let p1 = DVec3::from_array(*mesh.positions.get(ids[1])?);
        let p2 = DVec3::from_array(*mesh.positions.get(ids[2])?);
        if !p0.is_finite() || !p1.is_finite() || !p2.is_finite() {
            return None;
        }

        let cross = (p1 - p0).cross(p2 - p0);
        let len = cross.length();
        if len <= tol.area_eps {
            return None;
        }
        let n = cross / len;

        // Determine canonical axis-aligned face.
        let dir = if n.x < -1.0 + 1e-6 {
            0
        } else if n.x > 1.0 - 1e-6 {
            1
        } else if n.y < -1.0 + 1e-6 {
            2
        } else if n.y > 1.0 - 1e-6 {
            3
        } else if n.z < -1.0 + 1e-6 {
            4
        } else if n.z > 1.0 - 1e-6 {
            5
        } else {
            return None;
        };

        let axis = dir / 2;
        let expected_coord = if dir % 2 == 0 { min[axis] } else { max[axis] };
        let fn_vec = DVec3::from_array(FACE_NORMALS[dir]);

        for &id in &ids {
            let p = mesh.positions[id];
            if (p[axis] - expected_coord).abs() > tol.coplanar_eps {
                return None;
            }
            let vn = DVec3::from_array(*mesh.normals.get(id)?);
            if !vn.is_finite() || vn.dot(fn_vec) < 0.999 {
                return None;
            }
            let tint = (*mesh.colors.get(id)?, *mesh.material_ids.get(id)?);
            if *face_tints[dir].get_or_insert(tint) != tint {
                return None;
            }
        }

        face_area2[dir] += len;
    }

    let expected = [
        2.0 * size.y * size.z,
        2.0 * size.y * size.z,
        2.0 * size.x * size.z,
        2.0 * size.x * size.z,
        2.0 * size.x * size.y,
        2.0 * size.x * size.y,
    ];
    for dir in 0..6 {
        if (face_area2[dir] - expected[dir]).abs() > expected[dir] * 1e-6 + tol.area_eps {
            return None;
        }
    }

    Some(ExactBox {
        min,
        max,
        face_tints: [
            face_tints[0]?,
            face_tints[1]?,
            face_tints[2]?,
            face_tints[3]?,
            face_tints[4]?,
            face_tints[5]?,
        ],
    })
}

/// Builds a deduplicated, ascending stack array of up to 4 axis coordinates.
fn unique_sorted_coords(raw: [f64; 4], eps: f64) -> ([f64; 4], usize) {
    let mut vals = raw;
    vals.sort_by(f64::total_cmp);
    let mut out = [0.0f64; 4];
    let mut n = 0usize;
    for v in vals {
        if n == 0 || (v - out[n - 1]).abs() > eps {
            out[n] = v;
            n += 1;
        }
    }
    (out, n)
}

#[inline]
fn emit_axis_quad(
    out: &mut GeoMesh,
    dir: usize,
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
    z0: f64,
    z1: f64,
    tint: Tint,
) {
    let corners: [[f64; 3]; 4] = match dir {
        0 => [
            [x0, y0, z0],
            [x0, y0, z1],
            [x0, y1, z1],
            [x0, y1, z0],
        ],
        1 => [
            [x1, y0, z0],
            [x1, y1, z0],
            [x1, y1, z1],
            [x1, y0, z1],
        ],
        2 => [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y0, z1],
            [x0, y0, z1],
        ],
        3 => [
            [x0, y1, z0],
            [x0, y1, z1],
            [x1, y1, z1],
            [x1, y1, z0],
        ],
        4 => [
            [x0, y0, z0],
            [x0, y1, z0],
            [x1, y1, z0],
            [x1, y0, z0],
        ],
        _ => [
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
    };
    let n = FACE_NORMALS[dir];
    let base = out.vertex_count() as u32;
    for c in corners {
        out.push_vertex_with_mat(c, n, tint.0, tint.1);
    }
    out.push_triangle(base, base + 1, base + 2);
    out.push_triangle(base, base + 2, base + 3);
}

#[inline]
fn resolve_face_tint(
    box_a: &ExactBox,
    box_b: &ExactBox,
    op: BooleanKind,
    dir: usize,
    plane_coord: f64,
    cell_in_a: bool,
    cell_in_b: bool,
    eps: f64,
) -> Tint {
    match op {
        BooleanKind::Subtract => {
            // Exposed face on box_b's interior boundary uses box_b's opposite face tint.
            if (plane_coord - box_b.face_coord(dir ^ 1)).abs() <= eps
                && (plane_coord - box_a.face_coord(dir)).abs() > eps
            {
                box_b.face_tints[dir ^ 1]
            } else {
                box_a.face_tints[dir]
            }
        }
        BooleanKind::Union => {
            if cell_in_a && (plane_coord - box_a.face_coord(dir)).abs() <= eps {
                box_a.face_tints[dir]
            } else if cell_in_b && (plane_coord - box_b.face_coord(dir)).abs() <= eps {
                box_b.face_tints[dir]
            } else if cell_in_a {
                box_a.face_tints[dir]
            } else {
                box_b.face_tints[dir]
            }
        }
        BooleanKind::Intersect => {
            if (plane_coord - box_a.face_coord(dir)).abs() <= eps {
                box_a.face_tints[dir]
            } else {
                box_b.face_tints[dir]
            }
        }
    }
}

/// Attempts an exact `f64` axis-aligned box Boolean (Union / Subtract / Intersect).
///
/// Returns `None` if either operand is not an exact axis-aligned box, allowing the
/// caller to fall through to CDT or general 3D solid Booleans.
pub(crate) fn try_boolean_geo(a: &GeoMesh, b: &GeoMesh, op: BooleanKind) -> Option<GeoMesh> {
    let (a_min, a_max) = a.compute_aabb();
    let (b_min, b_max) = b.compute_aabb();
    let tol = AdaptiveTol::from_aabbs(a_min, a_max, b_min, b_max);

    let box_a = extract_exact_box(a, &tol)?;
    let box_b = extract_exact_box(b, &tol)?;

    let (xs, xn) = unique_sorted_coords(
        [box_a.min[0], box_a.max[0], box_b.min[0], box_b.max[0]],
        tol.position_eps,
    );
    let (ys, yn) = unique_sorted_coords(
        [box_a.min[1], box_a.max[1], box_b.min[1], box_b.max[1]],
        tol.position_eps,
    );
    let (zs, zn) = unique_sorted_coords(
        [box_a.min[2], box_a.max[2], box_b.min[2], box_b.max[2]],
        tol.position_eps,
    );

    if xn < 2 || yn < 2 || zn < 2 {
        return Some(GeoMesh::new());
    }
    let nx = xn - 1;
    let ny = yn - 1;
    let nz = zn - 1;

    let mut filled = [[[false; 3]; 3]; 3];
    let mut in_a_grid = [[[false; 3]; 3]; 3];
    let mut in_b_grid = [[[false; 3]; 3]; 3];
    let mut filled_count = 0usize;
    let mut min_cell = [usize::MAX; 3];
    let mut max_cell = [0usize; 3];

    for ix in 0..nx {
        let cx = 0.5 * (xs[ix] + xs[ix + 1]);
        for iy in 0..ny {
            let cy = 0.5 * (ys[iy] + ys[iy + 1]);
            for iz in 0..nz {
                let cz = 0.5 * (zs[iz] + zs[iz + 1]);
                let ia = box_a.contains_point([cx, cy, cz]);
                let ib = box_b.contains_point([cx, cy, cz]);
                in_a_grid[ix][iy][iz] = ia;
                in_b_grid[ix][iy][iz] = ib;
                let keep = match op {
                    BooleanKind::Union => ia || ib,
                    BooleanKind::Subtract => ia && !ib,
                    BooleanKind::Intersect => ia && ib,
                };
                filled[ix][iy][iz] = keep;
                if keep {
                    filled_count += 1;
                    min_cell[0] = min_cell[0].min(ix);
                    min_cell[1] = min_cell[1].min(iy);
                    min_cell[2] = min_cell[2].min(iz);
                    max_cell[0] = max_cell[0].max(ix);
                    max_cell[1] = max_cell[1].max(iy);
                    max_cell[2] = max_cell[2].max(iz);
                }
            }
        }
    }

    if filled_count == 0 {
        return Some(GeoMesh::new());
    }

    // Fast collapse: if the filled cells form a single contiguous box AND each of its
    // 6 faces has a uniform (color, material_id), emit a minimal 12-triangle box directly.
    let span_x = max_cell[0] - min_cell[0] + 1;
    let span_y = max_cell[1] - min_cell[1] + 1;
    let span_z = max_cell[2] - min_cell[2] + 1;
    if filled_count == span_x * span_y * span_z {
        let mut uniform_tints: [Option<Tint>; 6] = [None; 6];
        let mut all_uniform = true;

        'check: for ix in min_cell[0]..=max_cell[0] {
            for iy in min_cell[1]..=max_cell[1] {
                for iz in min_cell[2]..=max_cell[2] {
                    let ia = in_a_grid[ix][iy][iz];
                    let ib = in_b_grid[ix][iy][iz];
                    let checks = [
                        (ix == min_cell[0], 0usize, xs[ix]),
                        (ix == max_cell[0], 1usize, xs[ix + 1]),
                        (iy == min_cell[1], 2usize, ys[iy]),
                        (iy == max_cell[1], 3usize, ys[iy + 1]),
                        (iz == min_cell[2], 4usize, zs[iz]),
                        (iz == max_cell[2], 5usize, zs[iz + 1]),
                    ];
                    for (is_outer, dir, coord) in checks {
                        if is_outer {
                            let t = resolve_face_tint(
                                &box_a,
                                &box_b,
                                op,
                                dir,
                                coord,
                                ia,
                                ib,
                                tol.coplanar_eps,
                            );
                            if *uniform_tints[dir].get_or_insert(t) != t {
                                all_uniform = false;
                                break 'check;
                            }
                        }
                    }
                }
            }
        }

        if all_uniform {
            let mut out = GeoMesh::with_capacity(24, 36);
            let x0 = xs[min_cell[0]];
            let x1 = xs[max_cell[0] + 1];
            let y0 = ys[min_cell[1]];
            let y1 = ys[max_cell[1] + 1];
            let z0 = zs[min_cell[2]];
            let z1 = zs[max_cell[2] + 1];
            let track_lineage = !a.topo.is_empty() || !b.topo.is_empty();
            for dir in 0..6 {
                if let Some(tint) = uniform_tints[dir] {
                    let t0 = out.triangle_count();
                    emit_axis_quad(&mut out, dir, x0, x1, y0, y1, z0, z1, tint);
                    if track_lineage {
                        let n = DVec3::from_array(FACE_NORMALS[dir]);
                        let origin_pt = [
                            if dir == 0 { x0 } else if dir == 1 { x1 } else { 0.5 * (x0 + x1) },
                            if dir == 2 { y0 } else if dir == 3 { y1 } else { 0.5 * (y0 + y1) },
                            if dir == 4 { z0 } else if dir == 5 { z1 } else { 0.5 * (z0 + z1) },
                        ];
                        let surf = SurfaceParam::Plane {
                            origin: origin_pt,
                            normal: FACE_NORMALS[dir],
                            ref_dir: ortho_ref_dir(n).to_array(),
                        };
                        let parent_a = a.topo.faces.get(dir).map(|f| f.id).unwrap_or(FaceId(0));
                        let parent_b = b.topo.faces.get(dir).map(|f| f.id).unwrap_or(FaceId(0));
                        let orig = if parent_a.0 != 0 && parent_b.0 != 0 && op == BooleanKind::Union {
                            BooleanOrigin::MergedCoplanar {
                                op_id: "aabb_boolean".to_string(),
                                parents: vec![parent_a, parent_b],
                            }
                        } else {
                            BooleanOrigin::BooleanDerived {
                                op_id: "aabb_boolean".to_string(),
                                op,
                                from_tool: parent_a.0 == 0 && parent_b.0 != 0,
                                inverted: false,
                                parent_face: if parent_a.0 != 0 { parent_a } else { parent_b },
                            }
                        };
                        out.topo.register_face(surf, orig, vec![t0, t0 + 1]);
                    }
                }
            }
            return Some(out);
        }
    }

    // General conforming orthogonal polyhedron emission: every exposed grid face aligns
    // strictly to the shared (xs, ys, zs) grid, guaranteeing zero T-junctions.
    let mut out = GeoMesh::with_capacity(filled_count * 24, filled_count * 36);
    for ix in 0..nx {
        let (x0, x1) = (xs[ix], xs[ix + 1]);
        for iy in 0..ny {
            let (y0, y1) = (ys[iy], ys[iy + 1]);
            for iz in 0..nz {
                if !filled[ix][iy][iz] {
                    continue;
                }
                let (z0, z1) = (zs[iz], zs[iz + 1]);
                let ia = in_a_grid[ix][iy][iz];
                let ib = in_b_grid[ix][iy][iz];

                let neighbors = [
                    (ix == 0 || !filled[ix - 1][iy][iz], 0usize, x0),
                    (ix + 1 == nx || !filled[ix + 1][iy][iz], 1usize, x1),
                    (iy == 0 || !filled[ix][iy - 1][iz], 2usize, y0),
                    (iy + 1 == ny || !filled[ix][iy + 1][iz], 3usize, y1),
                    (iz == 0 || !filled[ix][iy][iz - 1], 4usize, z0),
                    (iz + 1 == nz || !filled[ix][iy][iz + 1], 5usize, z1),
                ];
                for (exposed, dir, coord) in neighbors {
                    if exposed {
                        let tint = resolve_face_tint(
                            &box_a,
                            &box_b,
                            op,
                            dir,
                            coord,
                            ia,
                            ib,
                            tol.coplanar_eps,
                        );
                        let t0 = out.triangle_count();
                        emit_axis_quad(&mut out, dir, x0, x1, y0, y1, z0, z1, tint);
                        if !a.topo.is_empty() || !b.topo.is_empty() {
                            let from_tool = op == BooleanKind::Subtract
                                && (coord - box_b.face_coord(dir ^ 1)).abs() <= tol.coplanar_eps
                                && (coord - box_a.face_coord(dir)).abs() > tol.coplanar_eps;
                            let n = DVec3::from_array(FACE_NORMALS[dir]);
                            let origin_pt = [
                                if dir == 0 { x0 } else if dir == 1 { x1 } else { 0.5 * (x0 + x1) },
                                if dir == 2 { y0 } else if dir == 3 { y1 } else { 0.5 * (y0 + y1) },
                                if dir == 4 { z0 } else if dir == 5 { z1 } else { 0.5 * (z0 + z1) },
                            ];
                            let surf = SurfaceParam::Plane {
                                origin: origin_pt,
                                normal: FACE_NORMALS[dir],
                                ref_dir: ortho_ref_dir(n).to_array(),
                            };
                            let parent_face = if from_tool {
                                b.topo.faces.get(dir ^ 1).map(|f| f.id).unwrap_or(FaceId(0))
                            } else {
                                a.topo.faces.get(dir).map(|f| f.id).unwrap_or(FaceId(0))
                            };
                            out.topo.register_face(
                                surf,
                                BooleanOrigin::BooleanDerived {
                                    op_id: "aabb_boolean".to_string(),
                                    op,
                                    from_tool,
                                    inverted: from_tool,
                                    parent_face,
                                },
                                vec![t0, t0 + 1],
                            );
                        }
                    }
                }
            }
        }
    }

    Some(out)
}
