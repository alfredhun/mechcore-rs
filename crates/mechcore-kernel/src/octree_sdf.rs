//! Adaptive Octree Signed Distance Field (SDF) Evaluator & Sharp-Feature Dual Contouring.
//!
//! Pure-Rust, zero-dependency `f64` adaptive octree narrow-band pruning + QEF Dual Contouring:
//! - Prunes distant cells using field-dependent bounds.
//! - Uses dual quads where each cell has one surface patch, and a consistent
//!   tetrahedral subdivision on the same active leaves for ambiguous fields.

use crate::geo_kernel::GeoMesh;
use crate::mesh::Mesh;
use crate::schema::SdfNode;
use glam::DVec3;
use std::collections::HashMap;

#[inline]
fn smin_poly_d(a: f64, b: f64, k: f64) -> f64 {
    if k <= 1e-9 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

/// Double-precision (`f64`) evaluation of an `SdfNode` tree at 3D point `p` (mm).
/// Negative values are inside the solid, positive values are outside, `0.0` is the surface.
pub fn eval_sdf_f64(node: &SdfNode, p: DVec3) -> f64 {
    match node {
        SdfNode::Sphere { center, radius } => {
            (p - DVec3::new(center[0] as f64, center[1] as f64, center[2] as f64)).length()
                - (*radius as f64)
        }
        SdfNode::Box {
            center,
            size,
            radius,
        } => {
            let r = (*radius as f64).max(0.0);
            let half = DVec3::new(
                (size[0] as f64 * 0.5 - r).max(0.0),
                (size[1] as f64 * 0.5 - r).max(0.0),
                (size[2] as f64 * 0.5 - r).max(0.0),
            );
            let c = DVec3::new(center[0] as f64, center[1] as f64, center[2] as f64);
            let q = (p - c).abs() - half;
            q.max(DVec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0) - r
        }
        SdfNode::Cylinder {
            center,
            radius,
            height,
        } => {
            let c = DVec3::new(center[0] as f64, center[1] as f64, center[2] as f64);
            let d = p - c;
            let radial = d.x.hypot(d.y) - (*radius as f64);
            let axial = d.z.abs() - (*height as f64 * 0.5);
            radial.max(0.0).hypot(axial.max(0.0)) + radial.max(axial).min(0.0)
        }
        SdfNode::Capsule { a, b, radius } => {
            let va = DVec3::new(a[0] as f64, a[1] as f64, a[2] as f64);
            let vb = DVec3::new(b[0] as f64, b[1] as f64, b[2] as f64);
            let pa = p - va;
            let ba = vb - va;
            let denom = ba.length_squared().max(1e-18);
            let h = (pa.dot(ba) / denom).clamp(0.0, 1.0);
            (pa - ba * h).length() - (*radius as f64)
        }
        SdfNode::Torus {
            center,
            major_radius,
            minor_radius,
        } => {
            let c = DVec3::new(center[0] as f64, center[1] as f64, center[2] as f64);
            let d = p - c;
            let qx = d.x.hypot(d.y) - (*major_radius as f64);
            qx.hypot(d.z) - (*minor_radius as f64)
        }
        SdfNode::GyroidLattice { period, thickness } => {
            let k = std::f64::consts::TAU / (*period as f64).max(1e-4);
            let (sx, cx) = (k * p.x).sin_cos();
            let (sy, cy) = (k * p.y).sin_cos();
            let (sz, cz) = (k * p.z).sin_cos();
            let v = sx * cy + sy * cz + sz * cx;
            let grad = DVec3::new(
                k * (cx * cy - sz * sx),
                k * (cy * cz - sx * sy),
                k * (cz * cx - sy * sz),
            );
            let grad_norm = grad.length().max(k * 0.5);
            (v.abs() / grad_norm) - (*thickness as f64 * 0.5)
        }
        SdfNode::Union { a, b } => eval_sdf_f64(a, p).min(eval_sdf_f64(b, p)),
        SdfNode::Subtract { a, b } => eval_sdf_f64(a, p).max(-eval_sdf_f64(b, p)),
        SdfNode::Intersect { a, b } => eval_sdf_f64(a, p).max(eval_sdf_f64(b, p)),
        SdfNode::SmoothUnion { a, b, radius } => {
            smin_poly_d(eval_sdf_f64(a, p), eval_sdf_f64(b, p), *radius as f64)
        }
        SdfNode::SmoothSubtract { a, b, radius } => {
            -smin_poly_d(-eval_sdf_f64(a, p), eval_sdf_f64(b, p), *radius as f64)
        }
        SdfNode::SmoothIntersect { a, b, radius } => {
            -smin_poly_d(-eval_sdf_f64(a, p), -eval_sdf_f64(b, p), *radius as f64)
        }
        SdfNode::Shell { child, thickness } => eval_sdf_f64(child, p).abs() - (*thickness as f64 * 0.5),
        SdfNode::Translate { child, offset } => {
            let off = DVec3::new(offset[0] as f64, offset[1] as f64, offset[2] as f64);
            eval_sdf_f64(child, p - off)
        }
    }
}

/// Conservative global Lipschitz bound for octree interval pruning.
fn sdf_lipschitz_bound(node: &SdfNode) -> f64 {
    match node {
        // For |v| / max(|grad v|, k/2), the numerator contributes at
        // most 1. |v| <= 3/2 by 2|ab| <= a^2+b^2 and the Hessian
        // row sum is <= 4 k^2, giving 1 + 1.5 * 4 / (0.5)^2.
        SdfNode::GyroidLattice { .. } => 25.0,
        SdfNode::Union { a, b }
        | SdfNode::Subtract { a, b }
        | SdfNode::Intersect { a, b }
        | SdfNode::SmoothUnion { a, b, .. }
        | SdfNode::SmoothSubtract { a, b, .. }
        | SdfNode::SmoothIntersect { a, b, .. } => {
            sdf_lipschitz_bound(a).max(sdf_lipschitz_bound(b))
        }
        SdfNode::Shell { child, .. } | SdfNode::Translate { child, .. } => sdf_lipschitz_bound(child),
        SdfNode::Sphere { .. }
        | SdfNode::Box { .. }
        | SdfNode::Cylinder { .. }
        | SdfNode::Capsule { .. }
        | SdfNode::Torus { .. } => 1.0,
    }
}

#[inline]
pub fn eval_grad_f64(node: &SdfNode, p: DVec3, eps: f64) -> DVec3 {
    let dx = eval_sdf_f64(node, p + DVec3::new(eps, 0.0, 0.0))
        - eval_sdf_f64(node, p - DVec3::new(eps, 0.0, 0.0));
    let dy = eval_sdf_f64(node, p + DVec3::new(0.0, eps, 0.0))
        - eval_sdf_f64(node, p - DVec3::new(0.0, eps, 0.0));
    let dz = eval_sdf_f64(node, p + DVec3::new(0.0, 0.0, eps))
        - eval_sdf_f64(node, p - DVec3::new(0.0, 0.0, eps));
    DVec3::new(dx, dy, dz).normalize_or_zero()
}

/// Configuration for adaptive octree SDF surface extraction.
#[derive(Debug, Clone, Copy)]
pub struct OctreeSdfConfig {
    /// Maximum octree subdivision depth (`4..=8`, giving effective grids `16³..=256³`).
    pub max_depth: u32,
    /// Minimum depth before Lipschitz pruning starts (prevents missing tiny disconnected features).
    pub min_depth: u32,
    /// Tikhonov regularization for QEF sharp-feature solver (smaller = sharper creases).
    pub qef_regularization: f64,
    pub rgb: [u8; 3],
    pub material_id: u8,
}

impl Default for OctreeSdfConfig {
    fn default() -> Self {
        Self {
            max_depth: 6,
            min_depth: 2,
            qef_regularization: 1e-3,
            rgb: [180, 188, 196],
            material_id: 0,
        }
    }
}

/// Performance and pruning telemetry for adaptive octree SDF extraction.
#[derive(Debug, Clone, Copy, Default)]
pub struct OctreeSdfStats {
    pub effective_grid_res: u32,
    pub nodes_visited: usize,
    pub nodes_pruned: usize,
    pub active_leaves: usize,
    pub vertex_count: usize,
    pub triangle_count: usize,
    /// Fraction of grid cells without a sampled crossing (`0.0..1.0`).
    pub pruning_ratio: f64,
}

/// Solves a 3×3 symmetric positive-definite system `A x = b` via Cramer's rule.
fn solve_3x3(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<DVec3> {
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if det.abs() < 1e-15 || !det.is_finite() {
        return None;
    }
    let inv = 1.0 / det;
    let dx = b[0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (b[1] * a[2][2] - a[1][2] * b[2])
        + a[0][2] * (b[1] * a[2][1] - a[1][1] * b[2]);
    let dy = a[0][0] * (b[1] * a[2][2] - a[1][2] * b[2])
        - b[0] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * b[2] - b[1] * a[2][0]);
    let dz = a[0][0] * (a[1][1] * b[2] - b[1] * a[2][1])
        - a[0][1] * (a[1][0] * b[2] - b[1] * a[2][0])
        + b[0] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    let res = DVec3::new(dx * inv, dy * inv, dz * inv);
    if res.is_finite() {
        Some(res)
    } else {
        None
    }
}

const CUBE_CORNERS: [[u32; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [1, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [0, 1, 1],
    [1, 1, 1],
];

const CUBE_EDGES: [(usize, usize); 12] = [
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
];

type ActiveCell = ((u32, u32, u32), [f64; 8]);

// A checkerboard face would produce four incident quads on a single
// dual edge. Opposite isolated corners can also pinch a vertex.
fn ambiguous_cell(v: &[f64; 8]) -> bool {
    let s = v.map(|x| x < 0.0);
    for [a, b, c, d] in [
        [0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 4, 5],
        [2, 3, 6, 7], [0, 2, 4, 6], [1, 3, 5, 7],
    ] {
        if s[a] == s[d] && s[b] == s[c] && s[a] != s[b] {
            return true;
        }
    }
    let n = s.iter().filter(|&&x| x).count();
    (n == 2 || n == 6) && (0..4).any(|i| s[i] == (n == 2) && s[i] == s[7 - i])
}

// Reuse only crossing leaves and their f64 samples. Apply one triangulation
// across the whole contour so adjacent cells always agree on face diagonals.
fn contour_active_cells(
    cells: &[ActiveCell],
    origin: DVec3,
    step: f64,
    grid: u32,
    cfg: &OctreeSdfConfig,
    gradient: impl Fn(DVec3) -> DVec3,
) -> GeoMesh {
    let mut mesh = GeoMesh::new();
    let mut crossings = HashMap::with_capacity(cells.len() * 3);
    let stride = grid + 1;
    let far = origin + DVec3::splat(step * grid as f64);
    let ulp = origin.abs().max(far.abs()).max_element() * f32::EPSILON as f64;
    // Leave room for f32 export and the inspector's 0.001 mm weld grid.
    let margin = (0.00125_f64.max(2.0 * ulp) / step).min(0.125);
    for &((x, y, z), vals) in cells {
        let xyz = CUBE_CORNERS.map(|[i, j, k]| [x + i, y + j, z + k]);
        let corners = xyz.map(|c| origin + DVec3::from_array(c.map(f64::from)) * step);
        for tet in crate::marching_tets::TETS {
            let mut neg = [0; 4];
            let mut pos = [0; 4];
            let (mut ni, mut no) = (0, 0);
            for i in tet {
                if vals[i] < 0.0 {
                    neg[ni] = i;
                    ni += 1;
                } else {
                    pos[no] = i;
                    no += 1;
                }
            }
            if ni == 0 || no == 0 {
                continue;
            }
            let hint = corners[pos[0]] - corners[neg[0]];
            let mut cross = |i: usize, o: usize| {
                // Kuhn edges have a component-wise minimum and a 3-bit direction.
                let [gx, gy, gz] = xyz[i.min(o)];
                let key = ((gz * stride + gy) * stride + gx) * 8 + (i ^ o) as u32;
                *crossings.entry(key).or_insert_with(|| {
                    let t = (-vals[i] / (vals[o] - vals[i])).clamp(margin, 1.0 - margin);
                    let p = corners[i].lerp(corners[o], t);
                    let n = gradient(p).try_normalize()
                        .unwrap_or_else(|| (corners[o] - corners[i]).normalize());
                    mesh.push_vertex_with_mat(p.to_array(), n.to_array(), cfg.rgb, cfg.material_id)
                })
            };
            let a = cross(neg[0], pos[0]);
            let (b, c, fourth) = match ni {
                1 => (cross(neg[0], pos[1]), cross(neg[0], pos[2]), None),
                3 => (cross(neg[1], pos[0]), cross(neg[2], pos[0]), None),
                _ => (
                    cross(neg[1], pos[0]),
                    cross(neg[1], pos[1]),
                    Some(cross(neg[0], pos[1])),
                ),
            };
            let mut emit = |u: u32, v: u32| {
                let [pa, pu, pv] = [a, u, v].map(|j| DVec3::from_array(mesh.positions[j as usize]));
                if (pu - pa).cross(pv - pa).dot(hint) >= 0.0 {
                    mesh.push_triangle(a, u, v);
                } else {
                    mesh.push_triangle(a, v, u);
                }
            };
            emit(b, c);
            if let Some(d) = fourth {
                emit(c, d);
            }
        }
    }
    mesh
}

/// Extract a clipped adaptive contour with QEF or shared-edge tetrahedra.
pub fn build_octree_sdf_geo(
    root: &SdfNode,
    bounds_min: [f64; 3],
    bounds_max: [f64; 3],
    cfg: &OctreeSdfConfig,
) -> (GeoMesh, OctreeSdfStats) {
    let bmin = DVec3::from_array(bounds_min);
    let bmax = DVec3::from_array(bounds_max);
    let extent = bmax - bmin;
    if !extent.is_finite() || extent.min_element() <= 0.0 {
        return (GeoMesh::new(), OctreeSdfStats::default());
    }

    let max_depth = cfg.max_depth.clamp(3, 8);
    let min_depth = cfg.min_depth.min(max_depth.saturating_sub(1));
    let grid_n = 1u32 << max_depth;
    // Pad cubic domain so outer boundary corners are strictly positive (guarantees watertight closure).
    let max_ext = extent.x.max(extent.y.max(extent.z));
    let pad = max_ext * (4.0 / (grid_n as f64));
    let domain_size = max_ext + 2.0 * pad;
    let center_mid = (bmin + bmax) * 0.5;
    let origin = center_mid - DVec3::splat(domain_size * 0.5);
    let cell_size = domain_size / (grid_n as f64);
    let lipschitz = sdf_lipschitz_bound(root);
    let half_ext = extent * 0.5;

    // Intersect `root` with the exact `[bmin, bmax]` bounding box SDF (Lipschitz = 1.0) so:
    // 1. Finite shapes inside `[bmin, bmax]` are 100% untouched.
    // 2. Unbounded fields (e.g., Gyroid lattices) on non-cubic boxes are clipped cleanly to
    //    `[bmin, bmax]` with sharp QEF boundary faces and guaranteed watertight closure.
    let eval_clipped = |p: DVec3| -> f64 {
        let q = (p - center_mid).abs() - half_ext;
        let box_d = q.max(DVec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0);
        eval_sdf_f64(root, p).max(box_d)
    };
    let eval_clipped_grad = |p: DVec3, eps: f64| -> DVec3 {
        let dx = eval_clipped(p + DVec3::new(eps, 0.0, 0.0))
            - eval_clipped(p - DVec3::new(eps, 0.0, 0.0));
        let dy = eval_clipped(p + DVec3::new(0.0, eps, 0.0))
            - eval_clipped(p - DVec3::new(0.0, eps, 0.0));
        let dz = eval_clipped(p + DVec3::new(0.0, 0.0, eps))
            - eval_clipped(p - DVec3::new(0.0, 0.0, eps));
        DVec3::new(dx, dy, dz).normalize_or_zero()
    };

    let eval_clamped = |gx: u32, gy: u32, gz: u32| -> f64 {
        let p = origin
            + DVec3::new(
                gx as f64 * cell_size,
                gy as f64 * cell_size,
                gz as f64 * cell_size,
            );
        let raw = eval_clipped(p);
        if gx <= 1
            || gy <= 1
            || gz <= 1
            || gx >= grid_n - 1
            || gy >= grid_n - 1
            || gz >= grid_n - 1
        {
            raw.max(cell_size * 0.25)
        } else {
            raw
        }
    };

    // 1. Recursive adaptive octree traversal with exact AABB + conservative Lipschitz pruning.
    let mut nodes_visited = 0usize;
    let mut nodes_pruned = 0usize;
    // Bucket leaves by layer to bound corner-cache memory even if pruning
    // is weak for rapidly varying lattices.
    let mut layers = vec![Vec::new(); grid_n as usize];
    let clip_margin = cell_size * 1.5;

    // Iterative explicit stack: (depth, ix, iy, iz)
    let mut stack: Vec<(u32, u32, u32, u32)> = Vec::with_capacity(1024);
    stack.push((0, 0, 0, 0));

    while let Some((depth, ix, iy, iz)) = stack.pop() {
        nodes_visited += 1;
        let span = 1u32 << (max_depth - depth);
        let node_size = (span as f64) * cell_size;
        let half = node_size * 0.5;
        let nmin_x = origin.x + (ix as f64) * cell_size;
        let nmin_y = origin.y + (iy as f64) * cell_size;
        let nmin_z = origin.z + (iz as f64) * cell_size;
        let cx = nmin_x + half;
        let cy = nmin_y + half;
        let cz = nmin_z + half;

        // Immediately prune branches strictly outside the requested non-cubic `[bmin, bmax]`.
        if nmin_x + node_size < bmin.x - clip_margin
            || nmin_x > bmax.x + clip_margin
            || nmin_y + node_size < bmin.y - clip_margin
            || nmin_y > bmax.y + clip_margin
            || nmin_z + node_size < bmin.z - clip_margin
            || nmin_z > bmax.z + clip_margin
        {
            nodes_pruned += 1;
            continue;
        }

        if depth >= min_depth {
            let d = eval_clipped(DVec3::new(cx, cy, cz));
            // Conservative half-diagonal * Lipschitz + 1.25-cell margin so no crossing is ever missed.
            let bound = lipschitz * (half * 1.732_050_807_568_877_2 + cell_size * 1.25);
            let touches_clamp_shell = ix <= 1
                || iy <= 1
                || iz <= 1
                || ix + span >= grid_n - 1
                || iy + span >= grid_n - 1
                || iz + span >= grid_n - 1;
            if d > bound || (d < -bound && !touches_clamp_shell) {
                nodes_pruned += 1;
                continue;
            }
        }

        if depth == max_depth {
            layers[iz as usize].push((ix, iy));
        } else {
            let child_span = span >> 1;
            let next_d = depth + 1;
            for dz in 0..2u32 {
                for dy in 0..2u32 {
                    for dx in 0..2u32 {
                        stack.push((
                            next_d,
                            ix + dx * child_span,
                            iy + dy * child_span,
                            iz + dz * child_span,
                        ));
                    }
                }
            }
        }
    }

    // 2. Cache adjacent XY layers and retain only sign-changing cells.
    let side = grid_n as usize + 1;
    let plane = side * side;
    let mut corner_cache = vec![f64::NAN; 2 * plane];
    let grad_eps = (cell_size * 0.1).max(1e-5);
    let reg = cfg.qef_regularization.max(1e-6);

    let mut active_cells: Vec<ActiveCell> = Vec::new();

    for (z, layer) in layers.into_iter().enumerate() {
        let upper = ((z + 1) & 1) * plane;
        corner_cache[upper..upper + plane].fill(f64::NAN);
        let iz = z as u32;
        for (ix, iy) in layer {
            let vals = CUBE_CORNERS.map(|[dx, dy, dz]| {
                let (x, y, z) = (ix + dx, iy + dy, iz + dz);
                let slot = &mut corner_cache[((z as usize & 1) * side + y as usize) * side + x as usize];
                if slot.is_nan() {
                    *slot = eval_clamped(x, y, z);
                }
                *slot
            });
            if vals.iter().any(|&v| (v < 0.0) != (vals[0] < 0.0)) {
                active_cells.push(((ix, iy, iz), vals));
            }
        }
    }
    drop(corner_cache);
    let active_leaves = active_cells.len();
    let finish = |out: GeoMesh| {
        let stats = OctreeSdfStats {
            effective_grid_res: grid_n,
            nodes_visited,
            nodes_pruned,
            active_leaves,
            vertex_count: out.vertex_count(),
            triangle_count: out.triangle_count(),
            pruning_ratio: 1.0 - active_leaves as f64 / (grid_n as f64).powi(3),
        };
        (out, stats)
    };
    let fallback = || contour_active_cells(&active_cells, origin, cell_size, grid_n, cfg,
        |p| eval_clipped_grad(p, grad_eps));
    if active_cells.iter().any(|(_, vals)| ambiguous_cell(vals)) {
        return finish(fallback());
    }

    let mut out = GeoMesh::new();
    let mut cell_to_vert = HashMap::with_capacity(active_leaves);
    for &((ix, iy, iz), vals) in &active_cells {
        let cell_min = origin
            + DVec3::new(
                ix as f64 * cell_size,
                iy as f64 * cell_size,
                iz as f64 * cell_size,
            );
        let cell_max = cell_min + DVec3::splat(cell_size);

        // Compute Hermite crossing points & normals via 6-step f64 bisection on sign-changing edges.
        let mut mass = DVec3::ZERO;
        let mut count = 0usize;
        let mut ata = [[0.0f64; 3]; 3];
        let mut atb = [0.0f64; 3];
        let mut avg_n = DVec3::ZERO;

        for &(c0, c1) in &CUBE_EDGES {
            let v0 = vals[c0];
            let v1 = vals[c1];
            if (v0 < 0.0) == (v1 < 0.0) {
                continue;
            }
            let p0 = cell_min
                + DVec3::new(
                    CUBE_CORNERS[c0][0] as f64 * cell_size,
                    CUBE_CORNERS[c0][1] as f64 * cell_size,
                    CUBE_CORNERS[c0][2] as f64 * cell_size,
                );
            let p1 = cell_min
                + DVec3::new(
                    CUBE_CORNERS[c1][0] as f64 * cell_size,
                    CUBE_CORNERS[c1][1] as f64 * cell_size,
                    CUBE_CORNERS[c1][2] as f64 * cell_size,
                );
            let mut a = p0;
            let mut b = p1;
            let mut va = v0;
            // Initial linear interpolation + 6-step bisection
            for _ in 0..6 {
                let m = (a + b) * 0.5;
                let vm = eval_clipped(m);
                if (va < 0.0) == (vm < 0.0) {
                    a = m;
                    va = vm;
                } else {
                    b = m;
                }
            }
            let crossing = (a + b) * 0.5;
            let n = eval_clipped_grad(crossing, grad_eps);
            mass += crossing;
            count += 1;
            if n.length_squared() > 0.5 {
                avg_n += n;
                let na = n.to_array();
                let rhs = n.dot(crossing);
                for r in 0..3 {
                    atb[r] += na[r] * rhs;
                    for c in 0..3 {
                        ata[r][c] += na[r] * na[c];
                    }
                }
            }
        }

        let mass_pt = if count > 0 {
            mass / (count as f64)
        } else {
            (cell_min + cell_max) * 0.5
        };

        // Tikhonov-regularized QEF solve anchored at `mass_pt` (recovers sharp corners cleanly).
        let mp = mass_pt.to_array();
        for d in 0..3 {
            ata[d][d] += reg;
            atb[d] += reg * mp[d];
        }
        let dual_pos = match solve_3x3(ata, atb) {
            Some(p)
                if p.x >= cell_min.x - cell_size * 0.05
                    && p.x <= cell_max.x + cell_size * 0.05
                    && p.y >= cell_min.y - cell_size * 0.05
                    && p.y <= cell_max.y + cell_size * 0.05
                    && p.z >= cell_min.z - cell_size * 0.05
                    && p.z <= cell_max.z + cell_size * 0.05 =>
            {
                p.clamp(cell_min, cell_max)
            }
            _ => mass_pt,
        };
        let dual_n = {
            let g = eval_clipped_grad(dual_pos, grad_eps);
            if g.length_squared() > 0.5 {
                g
            } else {
                avg_n.normalize_or_zero()
            }
        };

        let vid = out.push_vertex_with_mat(
            dual_pos.to_array(),
            dual_n.to_array(),
            cfg.rgb,
            cfg.material_id,
        );
        cell_to_vert.insert((ix, iy, iz), vid);
    }

    // 3. Emit consistently oriented dual quads across every sign-changing grid edge.
    let emit_quad = |out: &mut GeoMesh, v0: u32, v1: u32, v2: u32, v3: u32, flip: bool| {
        let p0 = DVec3::from_array(out.positions[v0 as usize]);
        let p1 = DVec3::from_array(out.positions[v1 as usize]);
        let p2 = DVec3::from_array(out.positions[v2 as usize]);
        let p3 = DVec3::from_array(out.positions[v3 as usize]);
        let d02 = (p0 - p2).length_squared();
        let d13 = (p1 - p3).length_squared();
        if !flip {
            if d02 <= d13 {
                out.push_triangle(v0, v1, v2);
                out.push_triangle(v0, v2, v3);
            } else {
                out.push_triangle(v0, v1, v3);
                out.push_triangle(v1, v2, v3);
            }
        } else if d02 <= d13 {
            out.push_triangle(v0, v2, v1);
            out.push_triangle(v0, v3, v2);
        } else {
            out.push_triangle(v0, v3, v1);
            out.push_triangle(v1, v3, v2);
        }
    };

    for &((ix, iy, iz), vals) in &active_cells {
        // Edge along +X at corner (1,1,1) -> (0,1,1)? No, use corner (1,1,1) vs neighbors:
        // Easier & canonical: inspect the 3 edges meeting at corner (ix+1, iy+1, iz+1):
        //   X-edge: (ix, iy+1, iz+1) [corner 6] -> (ix+1, iy+1, iz+1) [corner 7]
        //     shared by 4 cells: (ix, iy, iz), (ix, iy+1, iz), (ix, iy+1, iz+1), (ix, iy, iz+1)
        let s6 = vals[6] < 0.0;
        let s7 = vals[7] < 0.0;
        if s6 != s7 {
            if let (Some(&v0), Some(&v1), Some(&v2), Some(&v3)) = (
                cell_to_vert.get(&(ix, iy, iz)),
                cell_to_vert.get(&(ix, iy + 1, iz)),
                cell_to_vert.get(&(ix, iy + 1, iz + 1)),
                cell_to_vert.get(&(ix, iy, iz + 1)),
            ) {
                // Outward normal points from inside (<0) to outside (>=0).
                // Right-hand rule on (v0 -> v1 -> v2 -> v3) around +X points along +X.
                // If s6 is inside and s7 is outside, outward is +X => flip = false.
                emit_quad(&mut out, v0, v1, v2, v3, !s6);
            }
        }

        //   Y-edge: (ix+1, iy, iz+1) [corner 5] -> (ix+1, iy+1, iz+1) [corner 7]
        //     shared by 4 cells: (ix, iy, iz), (ix, iy, iz+1), (ix+1, iy, iz+1), (ix+1, iy, iz)
        let s5 = vals[5] < 0.0;
        if s5 != s7 {
            if let (Some(&v0), Some(&v1), Some(&v2), Some(&v3)) = (
                cell_to_vert.get(&(ix, iy, iz)),
                cell_to_vert.get(&(ix, iy, iz + 1)),
                cell_to_vert.get(&(ix + 1, iy, iz + 1)),
                cell_to_vert.get(&(ix + 1, iy, iz)),
            ) {
                // Right-hand rule on (v0 -> v1 -> v2 -> v3) around +Y points along +Y.
                emit_quad(&mut out, v0, v1, v2, v3, !s5);
            }
        }

        //   Z-edge: (ix+1, iy+1, iz) [corner 3] -> (ix+1, iy+1, iz+1) [corner 7]
        //     shared by 4 cells: (ix, iy, iz), (ix+1, iy, iz), (ix+1, iy+1, iz), (ix, iy+1, iz)
        let s3 = vals[3] < 0.0;
        if s3 != s7 {
            if let (Some(&v0), Some(&v1), Some(&v2), Some(&v3)) = (
                cell_to_vert.get(&(ix, iy, iz)),
                cell_to_vert.get(&(ix + 1, iy, iz)),
                cell_to_vert.get(&(ix + 1, iy + 1, iz)),
                cell_to_vert.get(&(ix, iy + 1, iz)),
            ) {
                // Right-hand rule on (v0 -> v1 -> v2 -> v3) around +Z points along +Z.
                emit_quad(&mut out, v0, v1, v2, v3, !s3);
            }
        }
    }

    drop(cell_to_vert);
    if active_leaves > 0 {
        let render = out.to_mesh();
        if !out.audit_topology().is_watertight
            || !crate::inspect::audit_mesh_topology(&render, render.indices.len(), 0, &[]).is_watertight
        {
            return finish(fallback());
        }
    }
    finish(out)
}

/// Convenience `f32` `Mesh` wrapper around `build_octree_sdf_geo`.
pub fn build_octree_sdf_mesh(
    root: &SdfNode,
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
    cfg: &OctreeSdfConfig,
) -> (Mesh, OctreeSdfStats) {
    let (geo, stats) = build_octree_sdf_geo(
        root,
        [bounds_min[0] as f64, bounds_min[1] as f64, bounds_min[2] as f64],
        [bounds_max[0] as f64, bounds_max[1] as f64, bounds_max[2] as f64],
        cfg,
    );
    (geo.to_mesh(), stats)
}
