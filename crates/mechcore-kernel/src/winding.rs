//! Mesh repair through local topology cleanup or a sampled generalized winding field.
//!
//! The fallback uses the Van Oosterom & Strackee (1983) solid-angle formula
//! and Jacobson et al. (2013) generalized winding numbers in double precision.
//! Sampling resolution and input orientation affect the reconstructed surface.

use crate::mesh::Mesh;
use glam::{DVec3, Vec3};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Signed solid angle of triangle `(v0, v1, v2)` as seen from query point `p` (in `f64`).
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

/// Computes the Generalized Winding Number `w(p)` of an arbitrary triangle soup `mesh`.
/// For closed outward-oriented meshes: `w(p) ≈ 1.0` inside, `0.0` outside.
/// For inverted meshes: `w(p) ≈ -1.0` inside. For open/punctured meshes: smoothly degrades around `0.5`.
pub fn generalized_winding_number(mesh: &Mesh, p: [f32; 3]) -> f64 {
    let qp = Vec3::from_array(p).as_dvec3();
    let mut sum = 0.0f64;
    for tri in mesh.indices.chunks_exact(3) {
        let Some(indices) = valid_triangle(mesh, tri) else {
            continue;
        };
        let [a, b, c] = indices.map(|i| Vec3::from_array(mesh.positions[i]).as_dvec3());
        sum += triangle_solid_angle_f64(qp, a, b, c);
    }
    sum / (4.0 * std::f64::consts::PI)
}

/// Fault-tolerant inside/outside test using Generalized Winding Number (`|w(p)| >= threshold`).
#[inline]
pub fn is_inside_winding(mesh: &Mesh, p: [f32; 3], threshold: f64) -> bool {
    generalized_winding_number(mesh, p).abs() >= threshold
}

/// Returns the original vertex indices of a finite, non-collinear facet.
fn valid_triangle(src: &Mesh, tri: &[u32]) -> Option<[usize; 3]> {
    let ids = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
    if ids.iter().any(|&id| id >= src.positions.len()) {
        return None;
    }
    let [a, b, c] = ids.map(|id| Vec3::from_array(src.positions[id]).as_dvec3());
    let area = (b - a).cross(c - a).length_squared();
    (area.is_finite() && area > 0.0).then_some(ids)
}

/// The position key is independent of winding, face order and signed zeros.
/// Matching whole faces preserves material seams between coincident corners.
fn face_key(points: [[f32; 3]; 3]) -> [[u32; 3]; 3] {
    let mut key = points.map(|p| p.map(|x| (x + 0.0).to_bits()));
    key.sort_unstable();
    key
}

/// Try a topology-only repair for a single shell with at most one planar hole.
/// Leave multiple loops, intersecting geometry and ambiguous patches to the field.
fn local_repair(
    src: &Mesh,
    facets: &[[usize; 3]],
    threshold: f32,
    rgb_override: Option<[u8; 3]>,
    mat_override: Option<u8>,
) -> Option<Mesh> {
    use crate::inspect::audit_mesh_topology;
    use manifold_rust::{
        manifold::Manifold,
        types::{Error, MeshGL},
    };
    use std::collections::HashMap;

    let soup: Vec<_> = facets
        .iter()
        .map(|f| f.map(|i| src.positions[i].map(f64::from)))
        .collect();
    let options = meshrepair::Options {
        weld_tolerance: -1.0, // Never merge distinct positions across thin features.
        ..meshrepair::Options::print_ready()
    };
    let (repaired, report) = meshrepair::repair_soup(&soup, &options);
    drop(soup);
    let stats = report.output;
    if !stats.watertight || !stats.manifold || stats.shells != 1
        || !stats.volume.is_finite() || stats.volume <= 0.0
        || report.input.shells != 1 || report.holes_filled > 1
        || report.orientation_conflicts != 0 || report.isolated_faces_removed != 0
        || report.non_manifold_edges_split != 0 || report.non_manifold_vertices_removed != 0
        || report.t_junctions_fixed != 0
        // A planar opening subtends half the unit sphere at the missing
        // surface. Preserve stricter GWN thresholds by sampling the field.
        || (report.holes_filled == 1 && threshold > 0.5)
    {
        return None;
    }

    let gl = MeshGL {
        num_prop: 3,
        vert_properties: repaired
            .vertices
            .iter()
            .flatten()
            .map(|&x| x as f32)
            .collect(),
        tri_verts: repaired.triangles.as_flattened().to_vec(),
        ..Default::default()
    };
    let candidate = Manifold::from_mesh_gl(&gl);
    if candidate.status() != Error::NoError
        || candidate.is_empty()
        || candidate.has_self_intersections()
    {
        return None;
    }

    let originals: HashMap<_, _> = facets
        .iter()
        .map(|&f| (face_key(f.map(|i| src.positions[i])), f))
        .collect();
    let mut result = Mesh::with_capacity(
        src.vertex_count().min(gl.tri_verts.len()),
        gl.tri_verts.len(),
    );
    // Reuse indexed corners with valid smooth normals, while leaving
    // hard edges split and generating fresh vertices for the new cap.
    let mut shared = vec![None; src.vertex_count()];
    let mut patch_normal = None;
    for face in repaired.triangles {
        let points = face.map(|v| repaired.vertices[v as usize].map(|x| x as f32));
        let [a, b, c] = points.map(|p| Vec3::from_array(p).as_dvec3());
        let normal = (b - a).cross(c - a).try_normalize()?;
        let original = originals.get(&face_key(points));
        if original.is_none() {
            // A connected cap must lie in a single plane. Curved tears or a
            // missing corner cannot be reconstructed from one planar polygon.
            let axis = patch_normal.get_or_insert(normal);
            if axis.dot(normal) < 1.0 - 1e-8 {
                return None;
            }
        }
        let ids = points.map(|p| {
            let i = original.and_then(|f| f.iter().copied().find(|&i| src.positions[i] == p));
            let n = i
                .and_then(|i| src.normals.get(i).copied())
                .and_then(|n| Vec3::from_array(n).try_normalize())
                .filter(|n| n.dot(normal.as_vec3()) > 0.0);
            if let (Some(i), Some(_)) = (i, n) {
                if let Some(index) = shared[i] {
                    return index;
                }
            }
            let rgb = rgb_override
                .or_else(|| i.and_then(|i| src.colors.get(i).copied()))
                .or_else(|| src.colors.first().copied())
                .unwrap_or([186, 192, 198]);
            let mat = mat_override
                .or_else(|| i.and_then(|i| src.material_ids.get(i).copied()))
                .or_else(|| src.material_ids.first().copied())
                .unwrap_or(0);
            let index = result.push_vertex_with_mat(
                p,
                n.unwrap_or_else(|| normal.as_vec3()).to_array(),
                rgb,
                mat,
            );
            if let (Some(i), Some(_)) = (i, n) {
                shared[i] = Some(index);
            }
            index
        });
        result.indices.extend(ids);
    }
    audit_mesh_topology(&result, result.indices.len(), 0, &[])
        .is_watertight
        .then_some(result)
}

/// Repair simple shells locally, retaining dimensions and face attributes.
/// Other inputs use a sampled generalized winding field and Marching Tetrahedra.
pub fn winding_repair_mesh(
    src: &Mesh,
    resolution: u32,
    threshold: f32,
    rgb_override: Option<[u8; 3]>,
    mat_override: Option<u8>,
) -> Mesh {
    let facets: Vec<_> = src
        .indices
        .chunks_exact(3)
        .filter_map(|t| valid_triangle(src, t))
        .collect();
    if facets.is_empty() {
        return Mesh::new();
    }
    if let Some(mesh) = local_repair(src, &facets, threshold, rgb_override, mat_override) {
        return mesh;
    }

    // Compute the field bounds from referenced, valid geometry only.
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    let mut tris_f64: Vec<[DVec3; 3]> = facets
        .into_iter()
        .map(|ids| {
            ids.map(|i| {
                let v = Vec3::from_array(src.positions[i]);
                bmin = bmin.min(v);
                bmax = bmax.max(v);
                v.as_dvec3()
            })
        })
        .collect();
    let extent = (bmax - bmin).max(Vec3::splat(1e-3));

    // Work-budget guard: cap effective grid resolution on large triangle soups to bound CPU time
    const MAX_WORK_OPS: u64 = 150_000_000;
    let tri_count = tris_f64.len().max(1) as u64;
    let max_pts = (MAX_WORK_OPS / tri_count).max(16 * 16 * 16);
    let max_res_from_budget = ((max_pts as f64).cbrt().floor() as usize)
        .saturating_sub(5)
        .clamp(12, 96);
    let res = (resolution.clamp(12, 96) as usize).min(max_res_from_budget);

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

    let rgb =
        rgb_override.unwrap_or_else(|| src.colors.first().copied().unwrap_or([186, 192, 198]));
    let mat_id = mat_override.unwrap_or_else(|| src.material_ids.first().copied().unwrap_or(0));

    // Coarse AABB distance guard: points strictly outside padded bounds are outside the solid
    let eval_min = bmin - Vec3::splat(step * 1.5);
    let eval_max = bmax + Vec3::splat(step * 1.5);

    let tree = crate::winding_tree::WindingTree::new(&mut tris_f64);
    let eval_field = |p: Vec3| -> f32 {
        if p.x < eval_min.x
            || p.x > eval_max.x
            || p.y < eval_min.y
            || p.y > eval_max.y
            || p.z < eval_min.z
            || p.z > eval_max.z
        {
            return thr as f32;
        }
        let qp = DVec3::new(p.x as f64, p.y as f64, p.z as f64);
        let sum = tree.solid_angle(qp);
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

    // Central-difference gradient over the sampled scalar field for smooth outward normals
    let inv_step = 1.0 / step.max(1e-6);
    let grid_grad = |p: Vec3| -> Vec3 {
        let local = (p - origin) * inv_step;
        let ix = (local.x.round() as isize).clamp(0, nx as isize) as usize;
        let iy = (local.y.round() as isize).clamp(0, ny as isize) as usize;
        let iz = (local.z.round() as isize).clamp(0, nz as isize) as usize;
        let xm = ix.saturating_sub(1);
        let xp = (ix + 1).min(nx);
        let ym = iy.saturating_sub(1);
        let yp = (iy + 1).min(ny);
        let zm = iz.saturating_sub(1);
        let zp = (iz + 1).min(nz);
        let gx_v = values[idx_pt(xp, iy, iz)] - values[idx_pt(xm, iy, iz)];
        let gy_v = values[idx_pt(ix, yp, iz)] - values[idx_pt(ix, ym, iz)];
        let gz_v = values[idx_pt(ix, iy, zp)] - values[idx_pt(ix, iy, zm)];
        Vec3::new(gx_v, gy_v, gz_v).normalize_or_zero()
    };

    // Extract the generalized winding field.
    crate::marching_tets::marching_tets_mesh(
        gx, gy, gz, &values, origin, step, grid_grad, rgb, mat_id,
    )
}
