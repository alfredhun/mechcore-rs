//! Pure-Rust Generalized Winding Number (GWN) Fault-Tolerant Mesh Layer (v1.1).
//!
//! Implements the exact Van Oosterom & Strackee (1983) / Jacobson et al. (2013) solid-angle
//! Generalized Winding Number formula in `f64`:
//! - Completely independent of individual face normal consistency or watertightness.
//! - Handles open holes, missing triangles, non-manifold edges, self-intersections, and scan soups.
//! - Provides `winding_repair_mesh()` to turn any dirty imported STL/OBJ into a 100% watertight
//!   2-manifold solid via Dual Contouring on the smooth winding field `f(p) = 0.5 - |w(p)|`.

use crate::mesh::Mesh;
use glam::{DVec3, Vec3};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Exact signed solid angle of triangle `(v0, v1, v2)` as seen from query point `p` (in `f64`).
#[inline]
pub fn triangle_solid_angle_f64(p: DVec3, v0: DVec3, v1: DVec3, v2: DVec3) -> f64 {
    let a = v0 - p;
    let b = v1 - p;
    let c = v2 - p;
    let la = a.length();
    let lb = b.length();
    let lc = c.length();
    if la < 1e-12 || lb < 1e-12 || lc < 1e-12 {
        return 0.0;
    }
    let num = a.dot(b.cross(c));
    let denom = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
    2.0 * num.atan2(denom)
}

/// Computes the exact Generalized Winding Number `w(p)` of an arbitrary triangle soup `mesh`.
/// For closed outward-oriented meshes: `w(p) ≈ 1.0` inside, `0.0` outside.
/// For inverted meshes: `w(p) ≈ -1.0` inside. For open/punctured meshes: smoothly degrades around `0.5`.
pub fn generalized_winding_number(mesh: &Mesh, p: [f32; 3]) -> f64 {
    let qp = DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64);
    let mut sum = 0.0f64;
    for tri in mesh.indices.chunks_exact(3) {
        let p0 = mesh.positions[tri[0] as usize];
        let p1 = mesh.positions[tri[1] as usize];
        let p2 = mesh.positions[tri[2] as usize];
        let v0 = DVec3::new(p0[0] as f64, p0[1] as f64, p0[2] as f64);
        let v1 = DVec3::new(p1[0] as f64, p1[1] as f64, p1[2] as f64);
        let v2 = DVec3::new(p2[0] as f64, p2[1] as f64, p2[2] as f64);
        sum += triangle_solid_angle_f64(qp, v0, v1, v2);
    }
    sum / (4.0 * std::f64::consts::PI)
}

/// Fault-tolerant inside/outside test using Generalized Winding Number (`|w(p)| >= threshold`).
#[inline]
pub fn is_inside_winding(mesh: &Mesh, p: [f32; 3], threshold: f64) -> bool {
    generalized_winding_number(mesh, p).abs() >= threshold
}

/// Repairs an arbitrary dirty, open, self-intersecting, or normal-flipped `Mesh` into a
/// guaranteed 100% watertight 2-manifold solid using Generalized Winding Number + Dual Contouring.
pub fn winding_repair_mesh(
    src: &Mesh,
    resolution: u32,
    threshold: f32,
    rgb_override: Option<[u8; 3]>,
    mat_override: Option<u8>,
) -> Mesh {
    if src.triangle_count() == 0 {
        return Mesh::new();
    }

    let (bmin_arr, bmax_arr) = src.compute_aabb();
    let bmin = Vec3::from_array(bmin_arr);
    let bmax = Vec3::from_array(bmax_arr);
    let extent = (bmax - bmin).max(Vec3::splat(1e-3));
    let res = resolution.clamp(12, 96) as usize;
    let max_ext = extent.x.max(extent.y.max(extent.z));
    let step = max_ext / (res as f32);

    // Pad by 2 voxels on every side so outer shell is guaranteed outside (watertight closure)
    let origin = bmin - Vec3::splat(step * 2.0);
    let nx = ((extent.x / step).ceil() as usize).clamp(4, 112) + 4;
    let ny = ((extent.y / step).ceil() as usize).clamp(4, 112) + 4;
    let nz = ((extent.z / step).ceil() as usize).clamp(4, 112) + 4;

    let gx = nx + 1;
    let gy = ny + 1;
    let gz = nz + 1;
    let total_pts = gx * gy * gz;
    let thr = (threshold as f64).clamp(0.15, 0.85);

    let rgb = rgb_override.unwrap_or_else(|| src.colors.first().copied().unwrap_or([186, 192, 198]));
    let mat_id = mat_override.unwrap_or_else(|| src.material_ids.first().copied().unwrap_or(0));

    // Pre-pack triangles in f64 for cache-friendly solid-angle evaluation
    let tris_f64: Vec<[DVec3; 3]> = src
        .indices
        .chunks_exact(3)
        .map(|t| {
            let p0 = src.positions[t[0] as usize];
            let p1 = src.positions[t[1] as usize];
            let p2 = src.positions[t[2] as usize];
            [
                DVec3::new(p0[0] as f64, p0[1] as f64, p0[2] as f64),
                DVec3::new(p1[0] as f64, p1[1] as f64, p1[2] as f64),
                DVec3::new(p2[0] as f64, p2[1] as f64, p2[2] as f64),
            ]
        })
        .collect();

    let eval_field = |p: Vec3| -> f32 {
        let qp = DVec3::new(p.x as f64, p.y as f64, p.z as f64);
        let mut sum = 0.0f64;
        for tri in &tris_f64 {
            sum += triangle_solid_angle_f64(qp, tri[0], tri[1], tri[2]);
        }
        let w = (sum / (4.0 * std::f64::consts::PI)).abs();
        // Negative inside (w > thr), positive outside (w < thr)
        (thr - w) as f32
    };

    let idx_pt = |x: usize, y: usize, z: usize| -> usize { (z * gy + y) * gx + x };
    let pos_pt = |x: usize, y: usize, z: usize| -> Vec3 {
        origin + Vec3::new(x as f32 * step, y as f32 * step, z as f32 * step)
    };

    #[cfg(feature = "parallel")]
    let values: Vec<f32> = (0..total_pts)
        .into_par_iter()
        .map(|flat| {
            let x = flat % gx;
            let rem = flat / gx;
            let y = rem % gy;
            let z = rem / gy;
            if x == 0 || y == 0 || z == 0 || x == nx || y == ny || z == nz {
                eval_field(pos_pt(x, y, z)).max(0.1)
            } else {
                eval_field(pos_pt(x, y, z))
            }
        })
        .collect();

    #[cfg(not(feature = "parallel"))]
    let values: Vec<f32> = (0..total_pts)
        .map(|flat| {
            let x = flat % gx;
            let rem = flat / gx;
            let y = rem % gy;
            let z = rem / gy;
            if x == 0 || y == 0 || z == 0 || x == nx || y == ny || z == nz {
                eval_field(pos_pt(x, y, z)).max(0.1)
            } else {
                eval_field(pos_pt(x, y, z))
            }
        })
        .collect();

    // Topology-safe marching tetrahedra over the generalized winding field.
    return crate::marching_tets::marching_tets_mesh(
        gx,
        gy,
        gz,
        &values,
        origin,
        step,
        |_| Vec3::ZERO,
        rgb,
        mat_id,
    );

    #[allow(dead_code)]
    const CUBE_EDGES: [(usize, usize); 12] = [
        (0, 1), (2, 3), (4, 5), (6, 7),
        (0, 2), (1, 3), (4, 6), (5, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ];
    const CORNER_OFF: [[usize; 3]; 8] = [
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
        [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
    ];

    let mut cell_to_vert = vec![u32::MAX; nx * ny * nz];
    let idx_cell = |x: usize, y: usize, z: usize| -> usize { (z * ny + y) * nx + x };
    let mut mesh = Mesh::new();

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let mut cv = [0.0f32; 8];
                let mut mask = 0u8;
                for c in 0..8 {
                    let o = CORNER_OFF[c];
                    let v = values[idx_pt(x + o[0], y + o[1], z + o[2])];
                    cv[c] = v;
                    if v < 0.0 {
                        mask |= 1 << c;
                    }
                }
                if mask == 0 || mask == 0xFF {
                    continue;
                }

                let mut sum_p = Vec3::ZERO;
                let mut cnt = 0.0f32;
                for &(c0, c1) in &CUBE_EDGES {
                    let i0 = (mask & (1 << c0)) != 0;
                    let i1 = (mask & (1 << c1)) != 0;
                    if i0 == i1 {
                        continue;
                    }
                    let o0 = CORNER_OFF[c0];
                    let o1 = CORNER_OFF[c1];
                    let p0 = pos_pt(x + o0[0], y + o0[1], z + o0[2]);
                    let p1 = pos_pt(x + o1[0], y + o1[1], z + o1[2]);
                    let denom = cv[c0] - cv[c1];
                    let t = if denom.abs() > 1e-8 {
                        (cv[c0] / denom).clamp(0.05, 0.95)
                    } else {
                        0.5
                    };
                    sum_p += p0.lerp(p1, t);
                    cnt += 1.0;
                }
                if cnt <= 0.0 {
                    continue;
                }
                let v_pos = sum_p / cnt;
                // Finite-difference gradient on scalar grid for smooth outward normal
                let gx_v = (cv[1] + cv[3] + cv[5] + cv[7]) - (cv[0] + cv[2] + cv[4] + cv[6]);
                let gy_v = (cv[2] + cv[3] + cv[6] + cv[7]) - (cv[0] + cv[1] + cv[4] + cv[5]);
                let gz_v = (cv[4] + cv[5] + cv[6] + cv[7]) - (cv[0] + cv[1] + cv[2] + cv[3]);
                let n = Vec3::new(gx_v, gy_v, gz_v).normalize_or_zero();
                let v_norm = if n.length_squared() > 1e-6 { n } else { Vec3::Z };

                let vi = mesh.push_vertex(v_pos.to_array(), v_norm.to_array(), rgb);
                if let Some(m) = mesh.material_ids.last_mut() {
                    *m = mat_id;
                }
                cell_to_vert[idx_cell(x, y, z)] = vi;
            }
        }
    }

    let emit_quad = |mesh: &mut Mesh, a: u32, b: u32, c: u32, d: u32, flip: bool| {
        if a == u32::MAX || b == u32::MAX || c == u32::MAX || d == u32::MAX {
            return;
        }
        if !flip {
            mesh.push_triangle(a, b, c);
            mesh.push_triangle(a, c, d);
        } else {
            mesh.push_triangle(a, c, b);
            mesh.push_triangle(a, d, c);
        }
    };

    for z in 1..nz {
        for y in 1..ny {
            for x in 0..nx {
                let s0 = values[idx_pt(x, y, z)] < 0.0;
                let s1 = values[idx_pt(x + 1, y, z)] < 0.0;
                if s0 != s1 {
                    emit_quad(
                        &mut mesh,
                        cell_to_vert[idx_cell(x, y - 1, z - 1)],
                        cell_to_vert[idx_cell(x, y, z - 1)],
                        cell_to_vert[idx_cell(x, y, z)],
                        cell_to_vert[idx_cell(x, y - 1, z)],
                        !s0,
                    );
                }
            }
        }
    }
    for z in 1..nz {
        for y in 0..ny {
            for x in 1..nx {
                let s0 = values[idx_pt(x, y, z)] < 0.0;
                let s1 = values[idx_pt(x, y + 1, z)] < 0.0;
                if s0 != s1 {
                    emit_quad(
                        &mut mesh,
                        cell_to_vert[idx_cell(x - 1, y, z - 1)],
                        cell_to_vert[idx_cell(x - 1, y, z)],
                        cell_to_vert[idx_cell(x, y, z)],
                        cell_to_vert[idx_cell(x, y, z - 1)],
                        !s0,
                    );
                }
            }
        }
    }
    for z in 0..nz {
        for y in 1..ny {
            for x in 1..nx {
                let s0 = values[idx_pt(x, y, z)] < 0.0;
                let s1 = values[idx_pt(x, y, z + 1)] < 0.0;
                if s0 != s1 {
                    emit_quad(
                        &mut mesh,
                        cell_to_vert[idx_cell(x - 1, y - 1, z)],
                        cell_to_vert[idx_cell(x, y - 1, z)],
                        cell_to_vert[idx_cell(x, y, z)],
                        cell_to_vert[idx_cell(x - 1, y, z)],
                        !s0,
                    );
                }
            }
        }
    }

    mesh
}
