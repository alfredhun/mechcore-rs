//! Implicit fields sampled on a uniform grid, with shared-edge tetrahedral
//! extraction and parallel corner and normal evaluation on native builds.

use crate::mesh::Mesh;
use crate::schema::SdfNode;
use glam::Vec3;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[inline]
fn smin_poly(a: f32, b: f32, k: f32) -> f32 {
    if k <= 1e-6 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

/// Evaluates an `SdfNode` tree at 3D point `p` (in millimeters).
/// Negative values are inside the solid, positive values are outside, `0.0` is the surface.
pub fn eval_sdf(node: &SdfNode, p: Vec3) -> f32 {
    match node {
        SdfNode::Sphere { center, radius } => (p - Vec3::from_array(*center)).length() - *radius,
        SdfNode::Box {
            center,
            size,
            radius,
        } => {
            let r = radius.max(0.0);
            let half = Vec3::new(
                (size[0] * 0.5 - r).max(0.0),
                (size[1] * 0.5 - r).max(0.0),
                (size[2] * 0.5 - r).max(0.0),
            );
            let q = (p - Vec3::from_array(*center)).abs() - half;
            q.max(Vec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0) - r
        }
        SdfNode::Cylinder {
            center,
            radius,
            height,
        } => {
            let d_p = p - Vec3::from_array(*center);
            let radial = (d_p.x * d_p.x + d_p.y * d_p.y).sqrt() - *radius;
            let axial = d_p.z.abs() - (*height * 0.5);
            let dx = radial.max(0.0);
            let dy = axial.max(0.0);
            (dx * dx + dy * dy).sqrt() + radial.max(axial).min(0.0)
        }
        SdfNode::Capsule { a, b, radius } => {
            let pa = p - Vec3::from_array(*a);
            let ba = Vec3::from_array(*b) - Vec3::from_array(*a);
            let denom = ba.length_squared().max(1e-12);
            let h = (pa.dot(ba) / denom).clamp(0.0, 1.0);
            (pa - ba * h).length() - *radius
        }
        SdfNode::Torus {
            center,
            major_radius,
            minor_radius,
        } => {
            let d_p = p - Vec3::from_array(*center);
            let qx = (d_p.x * d_p.x + d_p.y * d_p.y).sqrt() - *major_radius;
            let qy = d_p.z;
            (qx * qx + qy * qy).sqrt() - *minor_radius
        }
        SdfNode::GyroidLattice { period, thickness } => {
            let k = std::f32::consts::TAU / period.max(1e-3);
            let (sx, cx) = (k * p.x).sin_cos();
            let (sy, cy) = (k * p.y).sin_cos();
            let (sz, cz) = (k * p.z).sin_cos();
            let v = sx * cy + sy * cz + sz * cx;
            let grad = Vec3::new(
                k * (cx * cy - sz * sx),
                k * (cy * cz - sx * sy),
                k * (cz * cx - sy * sz),
            );
            let grad_norm = grad.length().max(k * 0.5);
            // Local first-order distance estimate. The gradient norm varies with position.
            (v.abs() / grad_norm) - (*thickness * 0.5)
        }
        SdfNode::Union { a, b } => eval_sdf(a, p).min(eval_sdf(b, p)),
        SdfNode::Subtract { a, b } => eval_sdf(a, p).max(-eval_sdf(b, p)),
        SdfNode::Intersect { a, b } => eval_sdf(a, p).max(eval_sdf(b, p)),
        SdfNode::SmoothUnion { a, b, radius } => smin_poly(eval_sdf(a, p), eval_sdf(b, p), *radius),
        SdfNode::SmoothSubtract { a, b, radius } => {
            -smin_poly(-eval_sdf(a, p), eval_sdf(b, p), *radius)
        }
        SdfNode::SmoothIntersect { a, b, radius } => {
            -smin_poly(-eval_sdf(a, p), -eval_sdf(b, p), *radius)
        }
        SdfNode::Shell { child, thickness } => eval_sdf(child, p).abs() - (*thickness * 0.5),
        SdfNode::Translate { child, offset } => eval_sdf(child, p - Vec3::from_array(*offset)),
    }
}

/// Central-difference gradient (outward unit normal) of the SDF at point `p`.
#[inline]
fn eval_grad(node: &SdfNode, p: Vec3, eps: f32) -> Vec3 {
    let dx =
        eval_sdf(node, p + Vec3::new(eps, 0.0, 0.0)) - eval_sdf(node, p - Vec3::new(eps, 0.0, 0.0));
    let dy =
        eval_sdf(node, p + Vec3::new(0.0, eps, 0.0)) - eval_sdf(node, p - Vec3::new(0.0, eps, 0.0));
    let dz =
        eval_sdf(node, p + Vec3::new(0.0, 0.0, eps)) - eval_sdf(node, p - Vec3::new(0.0, 0.0, eps));
    Vec3::new(dx, dy, dz).normalize_or_zero()
}

// A distance bound at the block center may only skip a block when the
// field changes by at most the distance travelled. The normalized Gyroid
// approximation does not have this property, even in a composite field.
fn allows_distance_pruning(node: &SdfNode) -> bool {
    match node {
        SdfNode::GyroidLattice { .. } => false,
        SdfNode::Union { a, b }
        | SdfNode::Subtract { a, b }
        | SdfNode::Intersect { a, b }
        | SdfNode::SmoothUnion { a, b, .. }
        | SdfNode::SmoothIntersect { a, b, .. }
        | SdfNode::SmoothSubtract { a, b, .. } => {
            allows_distance_pruning(a) && allows_distance_pruning(b)
        }
        SdfNode::Shell { child, .. } | SdfNode::Translate { child, .. } => {
            allows_distance_pruning(child)
        }
        SdfNode::Sphere { .. }
        | SdfNode::Box { .. }
        | SdfNode::Cylinder { .. }
        | SdfNode::Capsule { .. }
        | SdfNode::Torus { .. } => true,
    }
}

/// Extract the zero level set of a field in millimetres. A positive layer
/// around the sampling grid closes surfaces extending past its boundary.
pub fn build_sdf_mesh(
    root: &SdfNode,
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
    resolution: u32,
    rgb: [u8; 3],
    material_id: u8,
) -> Mesh {
    let res = resolution.clamp(12, 160) as usize;
    let bmin = Vec3::from_array(bounds_min);
    let bmax = Vec3::from_array(bounds_max);
    let extent = bmax - bmin;
    if !extent.is_finite() || extent.min_element() <= 0.0 {
        return Mesh::new();
    }
    // High-resolution SDF / Gyroid fields route through the adaptive Lipschitz-pruned
    // f64 octree QEF Dual Contouring kernel (O(N^2) narrow-band instead of O(N^3) dense).
    if res >= 48 {
        let max_depth = if res >= 128 {
            7
        } else if res >= 64 {
            6
        } else {
            5
        };
        let cfg = crate::octree_sdf::OctreeSdfConfig {
            max_depth,
            min_depth: 2,
            qef_regularization: 1e-3,
            rgb,
            material_id,
        };
        let (oct_mesh, _stats) =
            crate::octree_sdf::build_octree_sdf_mesh(root, bounds_min, bounds_max, &cfg);
        if oct_mesh.triangle_count() > 0 {
            return oct_mesh;
        }
    }
    let max_ext = extent.x.max(extent.y.max(extent.z));
    let step = max_ext / (res as f32);
    if step <= 0.0 {
        return Mesh::new();
    }

    // Pad by 2 voxels on every side so outer grid corners are guaranteed positive (watertight closure).
    let origin = bmin - Vec3::splat(step * 2.0);
    let nx = ((extent.x / step).ceil() as usize).clamp(4, 180) + 4;
    let ny = ((extent.y / step).ceil() as usize).clamp(4, 180) + 4;
    let nz = ((extent.z / step).ceil() as usize).clamp(4, 180) + 4;

    let gx = nx + 1;
    let gy = ny + 1;
    let gz = nz + 1;
    let total_pts = gx * gy * gz;

    let pos_pt = |x: usize, y: usize, z: usize| -> Vec3 {
        origin + Vec3::new(x as f32 * step, y as f32 * step, z as f32 * step)
    };

    // Two-level coarse-to-fine pruning for distance-bounded fields.
    const BLOCK: usize = 4;
    let bx_n = gx.div_ceil(BLOCK);
    let by_n = gy.div_ceil(BLOCK);
    let bz_n = gz.div_ceil(BLOCK);
    // Conservative half-diagonal of a 4x4x4 voxel block + safety margin
    let block_radius = (BLOCK as f32) * step * 0.866_025_4 * 1.8 + step * 3.0;
    let mut coarse_sign = Vec::new();
    if allows_distance_pruning(root) {
        coarse_sign.resize(bx_n * by_n * bz_n, 0.0f32);
        for bz in 0..bz_n {
            for by in 0..by_n {
                for bx in 0..bx_n {
                    let cx = ((bx * BLOCK + BLOCK / 2).min(nx)) as f32;
                    let cy = ((by * BLOCK + BLOCK / 2).min(ny)) as f32;
                    let cz = ((bz * BLOCK + BLOCK / 2).min(nz)) as f32;
                    let center = origin + Vec3::new(cx * step, cy * step, cz * step);
                    let d = eval_sdf(root, center);
                    // 0.0 => active narrow-band block requiring fine evaluation; non-zero => uniform sign
                    if d.abs() > block_radius {
                        coarse_sign[(bz * by_n + by) * bx_n + bx] = d;
                    }
                }
            }
        }
    }

    let eval_corner = |flat: usize| -> f32 {
        let x = flat % gx;
        let rem = flat / gx;
        let y = rem % gy;
        let z = rem / gy;
        let cs = if coarse_sign.is_empty() {
            0.0
        } else {
            coarse_sign[((z / BLOCK) * by_n + (y / BLOCK)) * bx_n + (x / BLOCK)]
        };
        // Match octree clipping even on the low-resolution path. Padding
        // closes the contour but must not extend an unbounded lattice.
        let p = pos_pt(x, y, z);
        let clip = (bmin - p).max(p - bmax).max_element();
        let raw = if cs != 0.0 {
            cs
        } else {
            eval_sdf(root, p)
        }.max(clip);
        if x == 0 || y == 0 || z == 0 || x == nx || y == ny || z == nz {
            raw.max(step * 0.25)
        } else {
            raw
        }
    };

    #[cfg(feature = "parallel")]
    let values: Vec<f32> = (0..total_pts).into_par_iter().map(eval_corner).collect();

    #[cfg(not(feature = "parallel"))]
    let values: Vec<f32> = (0..total_pts).map(eval_corner).collect();

    let mut mesh =
        crate::marching_tets::contour_grid(gx, gy, gz, &values, origin, step, rgb, material_id);
    let eps = (step * 0.15).max(1e-4);
    let update_normal = |(p, normal): (&[f32; 3], &mut [f32; 3])| {
        let point = Vec3::from_array(*p);
        let q = (bmin - point).max(point - bmax);
        let gradient = if q.max_element() >= -eps && q.max_element() >= eval_sdf(root, point) {
            let axis = if q.x >= q.y && q.x >= q.z { 0 } else if q.y >= q.z { 1 } else { 2 };
            let mut n = Vec3::ZERO;
            n[axis] = if point[axis] - bmin[axis] < bmax[axis] - point[axis] { -1.0 } else { 1.0 };
            n
        } else {
            eval_grad(root, point, eps)
        };
        // Keep the directed crossing normal at stationary points.
        if gradient != Vec3::ZERO {
            *normal = gradient.to_array();
        }
    };
    #[cfg(feature = "parallel")]
    mesh.positions
        .par_iter()
        .zip(mesh.normals.par_iter_mut())
        .for_each(update_normal);

    #[cfg(not(feature = "parallel"))]
    mesh.positions
        .iter()
        .zip(mesh.normals.iter_mut())
        .for_each(update_normal);

    mesh
}
