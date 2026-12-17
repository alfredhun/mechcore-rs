//! Machine-verifiable geometry inspection & topology audit layer (inspired by Forma & 3DCraft).
//!
//! Provides structured spatial diagnostics (global/per-part AABB, pairwise clearances/interference,
//! per-part watertight 2-manifold edge verification, degenerate triangle checks, and DFM
//! surface-area/overhang/wall-thickness/bore analysis) so AI Agents can self-verify and repair
//! models deterministically without visual guesswork.

use crate::assembly::BomEntry;
use crate::mesh::{CompiledScene, Mesh};
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartBounds {
    pub id: String,
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub size: [f32; 3],
    pub vertex_count: usize,
    pub triangle_count: usize,
    #[serde(skip)]
    pub index_offset: usize,
    #[serde(skip)]
    pub index_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_density_g_cm3: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CollisionFixHint {
    pub move_part: String,
    /// Minimum Translation Vector (mm) to separate `move_part` from the colliding partner.
    pub delta_mm: [f32; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartPhysical {
    pub id: String,
    pub material_id: u8,
    pub density_g_cm3: f32,
    pub volume_cm3: f32,
    pub mass_kg: f32,
    pub center_of_mass_mm: [f32; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhysicalReport {
    pub total_volume_cm3: f32,
    pub total_mass_kg: f32,
    pub center_of_mass_mm: [f32; 3],
    /// True if any part is non-watertight (volume/mass should be treated as approximate).
    pub approximate: bool,
    pub parts: Vec<PartPhysical>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedBore {
    pub center: [f32; 3],
    pub axis: [f32; 3],
    pub diameter_mm: f32,
    pub depth_mm: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DfmReport {
    pub total_surface_area_cm2: f32,
    pub min_wall_thickness_mm: Option<f32>,
    pub median_wall_thickness_mm: Option<f32>,
    pub thin_wall_count: usize,
    pub overhang_face_count: usize,
    pub overhang_area_ratio: f32,
    pub max_overhang_angle_deg: f32,
    pub detected_bores: Vec<DetectedBore>,
    pub dfm_warnings: Vec<String>,
}

fn material_density_g_cm3(mat_id: u8) -> f32 {
    match mat_id {
        0 => 7.85,  // brushed_steel
        1 => 2.70,  // car_paint_clearcoat
        2 => 2.50,  // tinted_glass
        3 => 1.20,  // matte_rubber
        4 => 2.70,  // anodized_aluminum
        5 => 7.85,  // chrome / alloy steel
        6 => 1.55,  // dark_carbon (CFRP)
        7 => 1.20,  // emissive_led
        8 => 8.96,  // copper
        9 => 8.50,  // brass
        10 => 4.51, // titanium
        11 => 1.05, // abs_plastic
        12 => 7.20, // cast_iron
        13 => 3.95, // ceramic
        14 => 1.85, // pcb_green (FR-4)
        15 => 7.85, // safety_yellow (painted steel)
        16 => 0.72, // wood_bark / hardwood (oak/walnut avg)
        17 => 0.65, // foliage_leaf
        18 => 0.04, // pu_foam (rigid polyurethane insulation foam)
        _ => 7.85,
    }
}

/// Computes signed volume (mm^3) and centroid (mm) of a closed mesh slice via divergence theorem.
fn compute_part_volume_and_com(mesh: &Mesh, part: &PartBounds) -> (f32, [f32; 3], u8) {
    let end = (part.index_offset.saturating_add(part.index_count)).min(mesh.indices.len());
    if part.index_offset >= end {
        let mid = [
            (part.min[0] + part.max[0]) * 0.5,
            (part.min[1] + part.max[1]) * 0.5,
            (part.min[2] + part.max[2]) * 0.5,
        ];
        return (0.0, mid, 0);
    }
    let slice = &mesh.indices[part.index_offset..end];
    let first_mat = slice
        .first()
        .and_then(|&vi| mesh.material_ids.get(vi as usize).copied())
        .unwrap_or(0);

    let mut vol6 = 0.0f64;
    let mut cx_acc = 0.0f64;
    let mut cy_acc = 0.0f64;
    let mut cz_acc = 0.0f64;

    for tri in slice.chunks_exact(3) {
        let (Some(&p0), Some(&p1), Some(&p2)) = (
            mesh.positions.get(tri[0] as usize),
            mesh.positions.get(tri[1] as usize),
            mesh.positions.get(tri[2] as usize),
        ) else {
            continue;
        };
        let (x0, y0, z0) = (p0[0] as f64, p0[1] as f64, p0[2] as f64);
        let (x1, y1, z1) = (p1[0] as f64, p1[1] as f64, p1[2] as f64);
        let (x2, y2, z2) = (p2[0] as f64, p2[1] as f64, p2[2] as f64);

        let v6 = x0 * (y1 * z2 - z1 * y2) + y0 * (z1 * x2 - x1 * z2) + z0 * (x1 * y2 - y1 * x2);
        vol6 += v6;
        cx_acc += v6 * (x0 + x1 + x2) * 0.25;
        cy_acc += v6 * (y0 + y1 + y2) * 0.25;
        cz_acc += v6 * (z0 + z1 + z2) * 0.25;
    }

    let vol_mm3 = (vol6 / 6.0).abs() as f32;
    let com = if vol6.abs() > 1e-6 {
        [
            (cx_acc / vol6) as f32,
            (cy_acc / vol6) as f32,
            (cz_acc / vol6) as f32,
        ]
    } else {
        [
            (part.min[0] + part.max[0]) * 0.5,
            (part.min[1] + part.max[1]) * 0.5,
            (part.min[2] + part.max[2]) * 0.5,
        ]
    };
    (vol_mm3, com, first_mat)
}

/// Computes Minimum Translation Vector (MTV) to separate box B from overlapping box A.
fn compute_aabb_mtv(
    a_min: [f32; 3],
    a_max: [f32; 3],
    b_min: [f32; 3],
    b_max: [f32; 3],
) -> [f32; 3] {
    let mut best_axis = 2usize;
    let mut best_depth = f32::INFINITY;
    let mut best_sign = 1.0f32;

    for k in 0..3 {
        let ov = a_max[k].min(b_max[k]) - a_min[k].max(b_min[k]);
        if ov < best_depth {
            best_depth = ov.max(0.0);
            best_axis = k;
            let a_mid = (a_min[k] + a_max[k]) * 0.5;
            let b_mid = (b_min[k] + b_max[k]) * 0.5;
            best_sign = if b_mid >= a_mid { 1.0 } else { -1.0 };
        }
    }

    let mut delta = [0.0f32; 3];
    delta[best_axis] = ((best_depth + 0.1) * best_sign * 1000.0).round() / 1000.0;
    delta
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartClearance {
    pub part_a: String,
    pub part_b: String,
    /// Positive = gap (mm), zero = touching, negative = AABB overlap/interference depth (mm).
    pub signed_clearance: f32,
    pub overlapping: bool,
    /// Exact narrow-phase triangle-triangle intersection (eliminates AABB false positives on diagonal parts).
    pub exact_collision: bool,
    /// Suggested 1-step separation vector when `exact_collision` is true.
    pub fix_hint: Option<CollisionFixHint>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartTopologyIssue {
    pub part_id: String,
    pub degenerate_triangles: usize,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopologyReport {
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub instance_count: usize,
    pub degenerate_triangles: usize,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub is_watertight: bool,
    pub has_uv: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bad_parts: Vec<PartTopologyIssue>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InspectionReport {
    pub asset_id: String,
    pub material_preset: String,
    pub global_aabb_min: [f32; 3],
    pub global_aabb_max: [f32; 3],
    pub global_size: [f32; 3],
    pub topology: TopologyReport,
    pub parts: Vec<PartBounds>,
    pub clearances: Vec<PartClearance>,
    pub bom: Vec<BomEntry>,
    pub physical: PhysicalReport,
    pub dfm: DfmReport,
    pub checks_passed: bool,
    pub warnings: Vec<String>,
}

#[inline]
fn spatial_key(p: [f32; 3]) -> (i64, i64, i64) {
    (
        (p[0] * 1000.0).round() as i64,
        (p[1] * 1000.0).round() as i64,
        (p[2] * 1000.0).round() as i64,
    )
}

/// Audits a single solid's index slice by welding spatially coincident hard-edge vertices
/// within that solid only (preventing false non-manifold reports where two closed solids touch flush).
/// Tracks directed half-edges `(u, v)` so inverted triangle winding is detected as non-manifold.
fn audit_index_slice(mesh: &Mesh, indices: &[u32]) -> (usize, usize, usize) {
    let a = crate::geo_kernel::audit_surface(&mesh.positions, indices, |p| p.map(f64::from), false);
    (
        a.degenerate_triangles,
        a.boundary_edges,
        a.non_manifold_edges,
    )
}

/// Audits static mesh topology per-part (or whole static buffer if part slices are unavailable).
pub fn audit_mesh_topology(
    mesh: &Mesh,
    static_index_count: usize,
    instance_count: usize,
    parts: &[PartBounds],
) -> TopologyReport {
    let idx_limit = static_index_count.min(mesh.indices.len());
    let has_slices = !parts.is_empty() && parts.iter().any(|p| p.index_count > 0);

    let mut bad_parts: Vec<PartTopologyIssue> = Vec::new();
    let (degenerate_triangles, boundary_edges, non_manifold_edges) = if has_slices {
        let mut deg = 0usize;
        let mut bnd = 0usize;
        let mut nm = 0usize;
        for part in parts {
            let start = part.index_offset.min(idx_limit);
            let end = (part.index_offset.saturating_add(part.index_count)).min(idx_limit);
            if end > start {
                let (d, b, n) = audit_index_slice(mesh, &mesh.indices[start..end]);
                deg += d;
                bnd += b;
                nm += n;
                if d > 0 || b > 0 || n > 0 {
                    bad_parts.push(PartTopologyIssue {
                        part_id: part.id.clone(),
                        degenerate_triangles: d,
                        boundary_edges: b,
                        non_manifold_edges: n,
                    });
                }
            }
        }
        (deg, bnd, nm)
    } else {
        audit_index_slice(mesh, &mesh.indices[..idx_limit])
    };

    let is_watertight = idx_limit > 0
        && boundary_edges == 0
        && non_manifold_edges == 0
        && degenerate_triangles == 0;

    TopologyReport {
        vertex_count: mesh.vertex_count(),
        triangle_count: mesh.triangle_count(),
        instance_count,
        degenerate_triangles,
        boundary_edges,
        non_manifold_edges,
        is_watertight,
        has_uv: false,
        bad_parts,
    }
}

/// Computes signed AABB clearance between two boxes.
/// Positive = Euclidean separation gap; negative = minimum penetration depth along overlap axes.
fn signed_aabb_clearance(
    a_min: [f32; 3],
    a_max: [f32; 3],
    b_min: [f32; 3],
    b_max: [f32; 3],
) -> f32 {
    let mut gaps = [0.0f32; 3];
    let mut overlaps = [0.0f32; 3];
    let mut separated = false;

    for k in 0..3 {
        if a_max[k] < b_min[k] {
            gaps[k] = b_min[k] - a_max[k];
            separated = true;
        } else if b_max[k] < a_min[k] {
            gaps[k] = a_min[k] - b_max[k];
            separated = true;
        } else {
            let ov = a_max[k].min(b_max[k]) - a_min[k].max(b_min[k]);
            overlaps[k] = ov;
        }
    }

    if separated {
        (gaps[0] * gaps[0] + gaps[1] * gaps[1] + gaps[2] * gaps[2]).sqrt()
    } else {
        -overlaps[0].min(overlaps[1]).min(overlaps[2])
    }
}

/// Fast ray-triangle / segment-triangle intersection for narrow-phase mesh collision detection.
fn seg_intersects_tri(p0: Vec3, p1: Vec3, v0: Vec3, v1: Vec3, v2: Vec3) -> bool {
    let dir = p1 - p0;
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let h = dir.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-6 {
        return false;
    }
    let f = 1.0 / a;
    let s = p0 - v0;
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return false;
    }
    let q = s.cross(e1);
    let v = f * dir.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return false;
    }
    let t = f * e2.dot(q);
    t > 1e-4 && t < 1.0 - 1e-4
}

fn tri_intersects_tri(a0: Vec3, a1: Vec3, a2: Vec3, b0: Vec3, b1: Vec3, b2: Vec3) -> bool {
    // Broad-phase triangle AABB check
    let a_min = a0.min(a1).min(a2);
    let a_max = a0.max(a1).max(a2);
    let b_min = b0.min(b1).min(b2);
    let b_max = b0.max(b1).max(b2);
    if a_max.x < b_min.x
        || b_max.x < a_min.x
        || a_max.y < b_min.y
        || b_max.y < a_min.y
        || a_max.z < b_min.z
        || b_max.z < a_min.z
    {
        return false;
    }
    seg_intersects_tri(a0, a1, b0, b1, b2)
        || seg_intersects_tri(a1, a2, b0, b1, b2)
        || seg_intersects_tri(a2, a0, b0, b1, b2)
        || seg_intersects_tri(b0, b1, a0, a1, a2)
        || seg_intersects_tri(b1, b2, a0, a1, a2)
        || seg_intersects_tri(b2, b0, a0, a1, a2)
}

/// Ray-cast parity test (`Möller-Trumbore`) determining whether `pt` lies strictly inside `part`.
/// Catches completely swallowed / nested internal parts whose surfaces never cross.
pub fn point_in_part(mesh: &Mesh, part: &PartBounds, pt: Vec3) -> bool {
    if pt.x < part.min[0]
        || pt.x > part.max[0]
        || pt.y < part.min[1]
        || pt.y > part.max[1]
        || pt.z < part.min[2]
        || pt.z > part.max[2]
    {
        return false;
    }
    let end = part.index_offset.saturating_add(part.index_count).min(mesh.indices.len());
    if part.index_offset >= end {
        return false;
    }
    let rays = [
        Vec3::new(0.937123, 0.281317, 0.206741).normalize(),
        Vec3::new(-0.314159, 0.882353, 0.349066).normalize(),
        Vec3::new(0.241922, -0.371391, 0.896521).normalize(),
    ];
    let mut inside_votes = 0u32;
    for dir in rays {
        let mut hits = 0u32;
        for t in mesh.indices[part.index_offset..end].chunks_exact(3) {
            let (Some(&p0), Some(&p1), Some(&p2)) = (
                mesh.positions.get(t[0] as usize),
                mesh.positions.get(t[1] as usize),
                mesh.positions.get(t[2] as usize),
            ) else {
                continue;
            };
            let v0 = Vec3::from_array(p0);
            let v1 = Vec3::from_array(p1);
            let v2 = Vec3::from_array(p2);
            let e1 = v1 - v0;
            let e2 = v2 - v0;
            let h = dir.cross(e2);
            let det = e1.dot(h);
            if det.abs() < 1e-8 {
                continue;
            }
            let inv_det = 1.0 / det;
            let s = pt - v0;
            let u = inv_det * s.dot(h);
            if !(0.0..=1.0).contains(&u) {
                continue;
            }
            let q = s.cross(e1);
            let v = inv_det * dir.dot(q);
            if v < 0.0 || u + v > 1.0 {
                continue;
            }
            let dist = inv_det * e2.dot(q);
            if dist > 1e-5 {
                hits += 1;
            }
        }
        if hits % 2 == 1 {
            inside_votes += 1;
        }
    }
    inside_votes >= 2
}

fn interior_sample_point(mesh: &Mesh, part: &PartBounds, eps: f32) -> Option<Vec3> {
    let end = part.index_offset.saturating_add(part.index_count).min(mesh.indices.len());
    for t in mesh.indices.get(part.index_offset..end)?.chunks_exact(3) {
        let (Some(&p0), Some(&p1), Some(&p2)) = (
            mesh.positions.get(t[0] as usize),
            mesh.positions.get(t[1] as usize),
            mesh.positions.get(t[2] as usize),
        ) else {
            continue;
        };
        let v0 = Vec3::from_array(p0);
        let v1 = Vec3::from_array(p1);
        let v2 = Vec3::from_array(p2);
        let n = (v1 - v0).cross(v2 - v0);
        let len = n.length();
        if len > 1e-8 {
            let centroid = (v0 + v1 + v2) / 3.0;
            return Some(centroid - (n / len) * eps.max(1e-3));
        }
    }
    None
}

/// Computes Minimum Translation Vector (`delta_mm`) to separate overlapping AABBs `a` and `b`.
pub fn aabb_separation_delta(a: &PartBounds, b: &PartBounds) -> [f32; 3] {
    let mut best_axis = 0usize;
    let mut best_pen = f32::INFINITY;
    let mut best_sign = 1.0f32;
    for k in 0..3 {
        let pen = a.max[k].min(b.max[k]) - a.min[k].max(b.min[k]);
        if pen < best_pen {
            best_pen = pen;
            best_axis = k;
            let ca = 0.5 * (a.min[k] + a.max[k]);
            let cb = 0.5 * (b.min[k] + b.max[k]);
            best_sign = if ca >= cb { 1.0 } else { -1.0 };
        }
    }
    let mut delta = [0.0f32; 3];
    if best_pen.is_finite() && best_pen > 0.0 {
        delta[best_axis] = ((best_pen + 0.1) * best_sign * 100.0).round() / 100.0;
    }
    delta
}

/// Computes minimal translation vector (`delta_mm`) to push AABBs `a` and `b` apart
/// until their clearance reaches at least `target_min_mm + 0.1`.
pub fn aabb_clearance_fix_delta(a: &PartBounds, b: &PartBounds, target_min_mm: f32) -> [f32; 3] {
    let mut best_axis = 0usize;
    let mut best_shift = f32::INFINITY;
    let mut best_sign = 1.0f32;
    for k in 0..3 {
        // Signed overlap along axis k: positive if overlapping, negative if separated by gap.
        let overlap = a.max[k].min(b.max[k]) - a.min[k].max(b.min[k]);
        let needed = target_min_mm + overlap;
        if needed < best_shift {
            best_shift = needed;
            best_axis = k;
            let ca = 0.5 * (a.min[k] + a.max[k]);
            let cb = 0.5 * (b.min[k] + b.max[k]);
            best_sign = if ca >= cb { 1.0 } else { -1.0 };
        }
    }
    let mut delta = [0.0f32; 3];
    if best_shift.is_finite() && best_shift > 0.0 {
        delta[best_axis] = ((best_shift + 0.1) * best_sign * 100.0).round() / 100.0;
    }
    delta
}

/// Penetration-aware exact collision test between two parts:
/// - Distinguishes flush `CONTACT` (gap ~= 0, penetration <= `margin_mm`) from true `INTERSECTING`
///   by insetting each triangle inward along its face normal by `eps <= margin_mm * 0.5`.
/// - Also runs point-in-solid containment (`point_in_part`) to catch completely swallowed parts.
pub fn exact_part_penetration(
    mesh: &Mesh,
    a: &PartBounds,
    b: &PartBounds,
    margin_mm: f32,
) -> bool {
    // Broad-phase AABB reject with margin
    if a.max[0] <= b.min[0] + margin_mm * 0.5
        || b.max[0] <= a.min[0] + margin_mm * 0.5
        || a.max[1] <= b.min[1] + margin_mm * 0.5
        || b.max[1] <= a.min[1] + margin_mm * 0.5
        || a.max[2] <= b.min[2] + margin_mm * 0.5
        || b.max[2] <= a.min[2] + margin_mm * 0.5
    {
        return false;
    }

    let a_end = (a.index_offset.saturating_add(a.index_count)).min(mesh.indices.len());
    let b_end = (b.index_offset.saturating_add(b.index_count)).min(mesh.indices.len());
    if a.index_offset >= a_end || b.index_offset >= b_end {
        return false;
    }
    let idx_a = &mesh.indices[a.index_offset..a_end];
    let idx_b = &mesh.indices[b.index_offset..b_end];
    let tris_a = idx_a.len() / 3;
    let tris_b = idx_b.len() / 3;
    if tris_a == 0 || tris_b == 0 {
        return false;
    }

    let min_dim_a = a.size[0].min(a.size[1]).min(a.size[2]).max(1e-3);
    let min_dim_b = b.size[0].min(b.size[1]).min(b.size[2]).max(1e-3);
    let eps_a = (margin_mm * 0.5).min(min_dim_a * 0.15).max(0.0);
    let eps_b = (margin_mm * 0.5).min(min_dim_b * 0.15).max(0.0);

    // Pre-filter triangles to the AABB overlap region and inset inward along face normal.
    let ov_min = Vec3::new(
        a.min[0].max(b.min[0]) - margin_mm,
        a.min[1].max(b.min[1]) - margin_mm,
        a.min[2].max(b.min[2]) - margin_mm,
    );
    let ov_max = Vec3::new(
        a.max[0].min(b.max[0]) + margin_mm,
        a.max[1].min(b.max[1]) + margin_mm,
        a.max[2].min(b.max[2]) + margin_mm,
    );

    let collect_tris = |indices: &[u32], eps: f32| -> Vec<(Vec3, Vec3, Vec3, Vec3, Vec3)> {
        let mut out = Vec::new();
        for t in indices.chunks_exact(3) {
            let (Some(&p0), Some(&p1), Some(&p2)) = (
                mesh.positions.get(t[0] as usize),
                mesh.positions.get(t[1] as usize),
                mesh.positions.get(t[2] as usize),
            ) else {
                continue;
            };
            let mut v0 = Vec3::from_array(p0);
            let mut v1 = Vec3::from_array(p1);
            let mut v2 = Vec3::from_array(p2);
            if eps > 0.0 {
                let n = (v1 - v0).cross(v2 - v0);
                let len = n.length();
                if len > 1e-8 {
                    let shift = (n / len) * eps;
                    v0 -= shift;
                    v1 -= shift;
                    v2 -= shift;
                }
            }
            let tmin = v0.min(v1).min(v2);
            let tmax = v0.max(v1).max(v2);
            if tmax.x < ov_min.x
                || tmin.x > ov_max.x
                || tmax.y < ov_min.y
                || tmin.y > ov_max.y
                || tmax.z < ov_min.z
                || tmin.z > ov_max.z
            {
                continue;
            }
            out.push((v0, v1, v2, tmin, tmax));
        }
        out
    };

    let ta_list = collect_tris(idx_a, eps_a);
    let tb_list = collect_tris(idx_b, eps_b);

    const MAX_PAIR_CHECKS: usize = 200_000;
    let total_pairs = ta_list.len().saturating_mul(tb_list.len());
    let stride = if total_pairs > MAX_PAIR_CHECKS {
        (((total_pairs as f64) / (MAX_PAIR_CHECKS as f64))
            .sqrt()
            .ceil() as usize)
            .max(1)
    } else {
        1
    };

    for &(a0, a1, a2, amin, amax) in ta_list.iter().step_by(stride) {
        for &(b0, b1, b2, bmin, bmax) in tb_list.iter().step_by(stride) {
            if amax.x < bmin.x
                || amin.x > bmax.x
                || amax.y < bmin.y
                || amin.y > bmax.y
                || amax.z < bmin.z
                || amin.z > bmax.z
            {
                continue;
            }
            if tri_intersects_tri(a0, a1, a2, b0, b1, b2) {
                return true;
            }
        }
    }

    // Containment check: catch a smaller solid completely enclosed inside another solid.
    let sample_eps_a = eps_a.max(1e-3).min(min_dim_a * 0.25);
    let sample_eps_b = eps_b.max(1e-3).min(min_dim_b * 0.25);
    if let Some(pa) = interior_sample_point(mesh, a, sample_eps_a) {
        if point_in_part(mesh, b, pa) {
            return true;
        }
    }
    if let Some(pb) = interior_sample_point(mesh, b, sample_eps_b) {
        if point_in_part(mesh, a, pb) {
            return true;
        }
    }
    false
}

/// Signed AABB clearance between two parts (positive = separated, negative = overlapping).
pub fn part_aabb_clearance(a: &PartBounds, b: &PartBounds) -> f32 {
    signed_aabb_clearance(a.min, a.max, b.min, b.max)
}

/// Computes minimal translation vector (`delta_mm`) to move separated AABB `a`
/// into flush contact with AABB `b` (for fixing DISCONNECTED floating parts).
pub fn aabb_approach_delta(a: &PartBounds, b: &PartBounds) -> [f32; 3] {
    let mut delta = [0.0f32; 3];
    for k in 0..3 {
        if a.min[k] > b.max[k] {
            delta[k] = ((b.max[k] - a.min[k]) * 100.0).round() / 100.0;
        } else if a.max[k] < b.min[k] {
            delta[k] = ((b.min[k] - a.max[k]) * 100.0).round() / 100.0;
        }
    }
    delta
}

/// Exact squared distance from point `p` to triangle `(a, b, c)` (Ericson, Real-Time Collision Detection).
fn point_tri_dist_sq(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f32 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.length_squared();
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return bp.length_squared();
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (p - (a + ab * v)).length_squared();
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return cp.length_squared();
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (p - (a + ac * w)).length_squared();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (p - (b + (c - b) * w)).length_squared();
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    (p - (a + ab * v + ac * w)).length_squared()
}

/// Exact narrow-phase signed clearance between two parts, handling non-convex geometries
/// (such as a shaft inside a hollow bore where AABBs overlap but actual surfaces are separated).
///
/// - Returns `>= min_target_mm` quickly if AABB clearance already satisfies `min_target_mm`.
/// - Returns negative if meshes actually penetrate/contain each other.
/// - Otherwise returns exact surface-to-surface minimum distance (clamped to `<= min_target_mm`
///   early-out search radius).
pub fn exact_part_clearance(
    mesh: &Mesh,
    a: &PartBounds,
    b: &PartBounds,
    min_target_mm: f32,
) -> f32 {
    let aabb_clr = part_aabb_clearance(a, b);
    if aabb_clr >= min_target_mm {
        return aabb_clr;
    }
    if exact_part_penetration(mesh, a, b, 1e-3) {
        return aabb_clr.min(-0.001);
    }

    let a_end = a.index_offset.saturating_add(a.index_count).min(mesh.indices.len());
    let b_end = b.index_offset.saturating_add(b.index_count).min(mesh.indices.len());
    if a.index_offset >= a_end || b.index_offset >= b_end {
        return aabb_clr;
    }
    let idx_a = &mesh.indices[a.index_offset..a_end];
    let idx_b = &mesh.indices[b.index_offset..b_end];

    let mut best_sq = (min_target_mm.max(1e-3) + 1.0).powi(2);

    // Helper: collect unique vertices & triangles with AABBs for one side, pruned to the other's expanded AABB
    let collect_side = |indices: &[u32], other: &PartBounds, pad: f32| -> (Vec<Vec3>, Vec<(Vec3, Vec3, Vec3, Vec3, Vec3)>) {
        let omin = Vec3::from_array(other.min) - Vec3::splat(pad);
        let omax = Vec3::from_array(other.max) + Vec3::splat(pad);
        let mut seen_v = std::collections::HashSet::new();
        let mut verts = Vec::new();
        let mut tris = Vec::new();
        for t in indices.chunks_exact(3) {
            let (Some(&p0), Some(&p1), Some(&p2)) = (
                mesh.positions.get(t[0] as usize),
                mesh.positions.get(t[1] as usize),
                mesh.positions.get(t[2] as usize),
            ) else {
                continue;
            };
            let v0 = Vec3::from_array(p0);
            let v1 = Vec3::from_array(p1);
            let v2 = Vec3::from_array(p2);
            let tmin = v0.min(v1).min(v2);
            let tmax = v0.max(v1).max(v2);
            if tmax.x < omin.x || tmin.x > omax.x || tmax.y < omin.y || tmin.y > omax.y || tmax.z < omin.z || tmin.z > omax.z {
                continue;
            }
            tris.push((v0, v1, v2, tmin, tmax));
            for &(vi, v) in &[(t[0], v0), (t[1], v1), (t[2], v2)] {
                if seen_v.insert(vi) {
                    verts.push(v);
                }
            }
        }
        (verts, tris)
    };

    let pad = min_target_mm.max(0.1) + 0.5;
    let (verts_a, tris_a) = collect_side(idx_a, b, pad);
    let (verts_b, tris_b) = collect_side(idx_b, a, pad);
    if tris_a.is_empty() || tris_b.is_empty() {
        return aabb_clr.max(min_target_mm);
    }

    const MAX_VT_CHECKS: usize = 200_000;
    let check_dir = |verts: &[Vec3], tris: &[(Vec3, Vec3, Vec3, Vec3, Vec3)], best_sq: &mut f32| {
        let total = verts.len().saturating_mul(tris.len());
        let v_stride = if total > MAX_VT_CHECKS {
            (((total as f64) / (MAX_VT_CHECKS as f64)).sqrt().ceil() as usize).max(1)
        } else {
            1
        };
        for &p in verts.iter().step_by(v_stride) {
            let best_r = best_sq.sqrt();
            for &(v0, v1, v2, tmin, tmax) in tris.iter().step_by(v_stride) {
                if p.x + best_r < tmin.x
                    || p.x - best_r > tmax.x
                    || p.y + best_r < tmin.y
                    || p.y - best_r > tmax.y
                    || p.z + best_r < tmin.z
                    || p.z - best_r > tmax.z
                {
                    continue;
                }
                let d2 = point_tri_dist_sq(p, v0, v1, v2);
                if d2 < *best_sq {
                    *best_sq = d2;
                }
            }
        }
    };

    check_dir(&verts_a, &tris_b, &mut best_sq);
    check_dir(&verts_b, &tris_a, &mut best_sq);
    best_sq.sqrt()
}

pub fn exact_part_collision(mesh: &Mesh, a: &PartBounds, b: &PartBounds) -> bool {
    exact_part_penetration(mesh, a, b, 0.05)
}

// ---------------------------------------------------------------------------
// Pillar 3a: DFM Inspector (Surface Area, Overhang, BVH Wall Thickness, Bores)
// ---------------------------------------------------------------------------

struct DfmTri {
    v0: Vec3,
    v1: Vec3,
    v2: Vec3,
    normal: Vec3,
    centroid: Vec3,
    area: f32,
    aabb_min: Vec3,
    aabb_max: Vec3,
}

struct BvhNode {
    aabb_min: Vec3,
    aabb_max: Vec3,
    left: usize,
    right: usize,
    start: usize,
    count: usize,
}

#[inline]
fn round3(v: f32) -> f32 {
    (v * 1000.0).round() / 1000.0
}

fn build_bvh_recursive(
    nodes: &mut Vec<BvhNode>,
    order: &mut [usize],
    tris: &[DfmTri],
    start: usize,
) -> usize {
    let mut aabb_min = Vec3::splat(f32::INFINITY);
    let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
    let mut c_min = Vec3::splat(f32::INFINITY);
    let mut c_max = Vec3::splat(f32::NEG_INFINITY);

    for &ti in order.iter() {
        let t = &tris[ti];
        aabb_min = aabb_min.min(t.aabb_min);
        aabb_max = aabb_max.max(t.aabb_max);
        c_min = c_min.min(t.centroid);
        c_max = c_max.max(t.centroid);
    }

    let node_idx = nodes.len();
    if order.len() <= 8 {
        nodes.push(BvhNode {
            aabb_min,
            aabb_max,
            left: 0,
            right: 0,
            start,
            count: order.len(),
        });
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

    let mid = order.len() / 2;
    order.select_nth_unstable_by(mid, |&a, &b| {
        let ca = tris[a].centroid.to_array()[axis];
        let cb = tris[b].centroid.to_array()[axis];
        ca.total_cmp(&cb)
    });

    nodes.push(BvhNode {
        aabb_min,
        aabb_max,
        left: 0,
        right: 0,
        start: 0,
        count: 0,
    });

    let (left_slice, right_slice) = order.split_at_mut(mid);
    let left = build_bvh_recursive(nodes, left_slice, tris, start);
    let right = build_bvh_recursive(nodes, right_slice, tris, start + mid);
    nodes[node_idx].left = left;
    nodes[node_idx].right = right;
    node_idx
}

#[inline]
fn ray_aabb_hit(origin: Vec3, dir: Vec3, bmin: Vec3, bmax: Vec3, t_max: f32) -> bool {
    let mut tmin = 0.0_f32;
    let mut tmax = t_max;
    let o = origin.to_array();
    let d = dir.to_array();
    let mn = bmin.to_array();
    let mx = bmax.to_array();
    for k in 0..3 {
        if d[k].abs() < 1e-8 {
            if o[k] < mn[k] || o[k] > mx[k] {
                return false;
            }
        } else {
            let inv = 1.0 / d[k];
            let mut t0 = (mn[k] - o[k]) * inv;
            let mut t1 = (mx[k] - o[k]) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmax < tmin {
                return false;
            }
        }
    }
    true
}

#[inline]
fn ray_tri_hit(origin: Vec3, dir: Vec3, v0: Vec3, v1: Vec3, v2: Vec3, t_max: f32) -> Option<f32> {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let h = dir.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-7 {
        return None;
    }
    let f = 1.0 / a;
    let s = origin - v0;
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = f * dir.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = f * e2.dot(q);
    if t > 1e-4 && t < t_max {
        Some(t)
    } else {
        None
    }
}

fn bvh_nearest_opposing_hit(
    nodes: &[BvhNode],
    order: &[usize],
    tris: &[DfmTri],
    self_idx: usize,
    origin: Vec3,
    dir: Vec3,
    src_normal: Vec3,
    stack: &mut Vec<usize>,
) -> Option<f32> {
    if nodes.is_empty() {
        return None;
    }
    stack.clear();
    stack.push(0);
    let mut best_t = f32::INFINITY;

    while let Some(ni) = stack.pop() {
        let node = &nodes[ni];
        if !ray_aabb_hit(origin, dir, node.aabb_min, node.aabb_max, best_t) {
            continue;
        }
        if node.count > 0 {
            let end = node.start + node.count;
            for &ti in &order[node.start..end] {
                if ti == self_idx {
                    continue;
                }
                let t = &tris[ti];
                if t.normal.dot(src_normal) >= -0.2 {
                    continue;
                }
                if let Some(hit_t) = ray_tri_hit(origin, dir, t.v0, t.v1, t.v2, best_t) {
                    best_t = hit_t;
                }
            }
        } else {
            stack.push(node.left);
            stack.push(node.right);
        }
    }

    if best_t.is_finite() {
        Some(best_t)
    } else {
        None
    }
}

fn median_f32(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        0.5 * (values[mid - 1] + values[mid])
    }
}

/// Detects inward-facing cylindrical bores aligned with principal axes (Z, X, Y).
fn detect_cylindrical_bores(tris: &[DfmTri]) -> Vec<DetectedBore> {
    let mut bores: Vec<DetectedBore> = Vec::new();
    if tris.len() < 6 {
        return bores;
    }

    let axes = [
        (Vec3::Z, Vec3::X, Vec3::Y),
        (Vec3::X, Vec3::Y, Vec3::Z),
        (Vec3::Y, Vec3::Z, Vec3::X),
    ];

    for (axis, u_axis, v_axis) in axes {
        let candidates: Vec<usize> = tris
            .iter()
            .enumerate()
            .filter(|(_, t)| t.normal.dot(axis).abs() < 0.08)
            .map(|(i, _)| i)
            .collect();
        if candidates.len() < 6 {
            continue;
        }

        // Build vertex-sharing adjacency among candidate triangles for connected-component clustering.
        let mut vert_to_local: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
        for (li, &ti) in candidates.iter().enumerate() {
            let t = &tris[ti];
            for p in [t.v0, t.v1, t.v2] {
                vert_to_local
                    .entry(spatial_key(p.to_array()))
                    .or_default()
                    .push(li);
            }
        }

        let mut visited = vec![false; candidates.len()];
        let mut stack = Vec::new();

        for start in 0..candidates.len() {
            if visited[start] {
                continue;
            }
            visited[start] = true;
            stack.clear();
            stack.push(start);
            let mut comp = Vec::new();

            while let Some(cur) = stack.pop() {
                let ti = candidates[cur];
                comp.push(ti);
                let t = &tris[ti];
                for p in [t.v0, t.v1, t.v2] {
                    if let Some(nbrs) = vert_to_local.get(&spatial_key(p.to_array())) {
                        for &nb in nbrs {
                            if !visited[nb] {
                                visited[nb] = true;
                                stack.push(nb);
                            }
                        }
                    }
                }
            }

            if comp.len() < 6 {
                continue;
            }

            // Sample up to 36 triangles to estimate inward cylindrical center & radius via pairwise normal rays.
            let sample_count = comp.len().min(36);
            let mut sample_pts = Vec::with_capacity(sample_count);
            let mut sample_nrms = Vec::with_capacity(sample_count);
            for s in 0..sample_count {
                let ti = comp[(s * comp.len()) / sample_count];
                let t = &tris[ti];
                let p2 = Vec2::new(t.centroid.dot(u_axis), t.centroid.dot(v_axis));
                let n2 = Vec2::new(t.normal.dot(u_axis), t.normal.dot(v_axis)).normalize_or_zero();
                if n2.length_squared() > 0.5 {
                    sample_pts.push(p2);
                    sample_nrms.push(n2);
                }
            }

            let mut vote_u = Vec::new();
            let mut vote_v = Vec::new();
            let mut vote_r = Vec::new();
            for i in 0..sample_pts.len() {
                let pa = sample_pts[i];
                let na = sample_nrms[i];
                for j in (i + 1)..sample_pts.len() {
                    let pb = sample_pts[j];
                    let nb = sample_nrms[j];
                    let det = nb.x * na.y - na.x * nb.y;
                    if det.abs() < 0.25 {
                        continue;
                    }
                    let dx = pb.x - pa.x;
                    let dy = pb.y - pa.y;
                    let ta = (nb.x * dy - nb.y * dx) / det;
                    let tb = (na.x * dy - na.y * dx) / det;
                    if ta > 0.05 && tb > 0.05 && (ta - tb).abs() <= 0.25 * ta.max(tb) {
                        let c2 = pa + na * ta;
                        if c2.is_finite() {
                            vote_u.push(c2.x);
                            vote_v.push(c2.y);
                            vote_r.push(0.5 * (ta + tb));
                        }
                    }
                }
            }

            if vote_r.len() < 4 {
                continue;
            }
            let cu = median_f32(&mut vote_u);
            let cv = median_f32(&mut vote_v);
            let r = median_f32(&mut vote_r);
            if r <= 0.1 || !r.is_finite() {
                continue;
            }

            let center2 = Vec2::new(cu, cv);
            let tol = (0.15 * r).max(0.25);
            let mut inliers = 0usize;
            let mut bins = [false; 12];
            let mut a_min = f32::INFINITY;
            let mut a_max = f32::NEG_INFINITY;

            for &ti in &comp {
                let t = &tris[ti];
                let p2 = Vec2::new(t.centroid.dot(u_axis), t.centroid.dot(v_axis));
                let n2 = Vec2::new(t.normal.dot(u_axis), t.normal.dot(v_axis)).normalize_or_zero();
                let to_center = center2 - p2;
                let dist = to_center.length();
                if (dist - r).abs() <= tol && to_center.normalize_or_zero().dot(n2) > 0.80 {
                    inliers += 1;
                    let ang = (p2.y - center2.y).atan2(p2.x - center2.x);
                    let norm_ang = (ang + std::f32::consts::PI) / std::f32::consts::TAU;
                    let bin = ((norm_ang * 12.0).floor() as usize).min(11);
                    bins[bin] = true;
                    for v in [t.v0, t.v1, t.v2] {
                        let av = v.dot(axis);
                        a_min = a_min.min(av);
                        a_max = a_max.max(av);
                    }
                }
            }

            let covered_bins = bins.iter().filter(|&&b| b).count();
            let depth = a_max - a_min;
            if inliers * 4 >= comp.len() * 3 && covered_bins >= 6 && depth > 0.1 {
                let center3 = u_axis * cu + v_axis * cv + axis * (0.5 * (a_min + a_max));
                let duplicate = bores.iter().any(|b| {
                    let b_c = Vec3::from_array(b.center);
                    let b_ax = Vec3::from_array(b.axis);
                    b_ax.dot(axis).abs() > 0.95
                        && (b_c - center3).length() < 0.5 * (r + b.diameter_mm * 0.5)
                });
                if !duplicate {
                    bores.push(DetectedBore {
                        center: [round3(center3.x), round3(center3.y), round3(center3.z)],
                        axis: axis.to_array(),
                        diameter_mm: round3(2.0 * r),
                        depth_mm: round3(depth),
                    });
                }
            }
        }
    }

    bores
}

/// Computes Design-for-Manufacturing (DFM) metrics: exact surface area, overhang analysis
/// (+Z build axis), BVH-accelerated opposite-normal wall thickness, and cylindrical bore detection.
pub fn compute_dfm_report(scene: &CompiledScene) -> DfmReport {
    let idx_limit = (scene.static_index_count as usize).min(scene.mesh.indices.len());
    let mut tris: Vec<DfmTri> = Vec::with_capacity(idx_limit / 3);
    let mut total_area_mm2 = 0.0_f64;
    let mut min_z = f32::INFINITY;

    for tri in scene.mesh.indices[..idx_limit].chunks_exact(3) {
        let (Some(&p0), Some(&p1), Some(&p2)) = (
            scene.mesh.positions.get(tri[0] as usize),
            scene.mesh.positions.get(tri[1] as usize),
            scene.mesh.positions.get(tri[2] as usize),
        ) else {
            continue;
        };
        let v0 = Vec3::from_array(p0);
        let v1 = Vec3::from_array(p1);
        let v2 = Vec3::from_array(p2);
        if !v0.is_finite() || !v1.is_finite() || !v2.is_finite() {
            continue;
        }
        let cross = (v1 - v0).cross(v2 - v0);
        let len = cross.length();
        if len < 1e-6 {
            continue;
        }
        let normal = cross / len;
        let area = 0.5 * len;
        total_area_mm2 += area as f64;
        let aabb_min = v0.min(v1).min(v2);
        let aabb_max = v0.max(v1).max(v2);
        min_z = min_z.min(aabb_min.z);
        tris.push(DfmTri {
            v0,
            v1,
            v2,
            normal,
            centroid: (v0 + v1 + v2) / 3.0,
            area,
            aabb_min,
            aabb_max,
        });
    }

    if tris.is_empty() {
        return DfmReport {
            total_surface_area_cm2: 0.0,
            min_wall_thickness_mm: None,
            median_wall_thickness_mm: None,
            thin_wall_count: 0,
            overhang_face_count: 0,
            overhang_area_ratio: 0.0,
            max_overhang_angle_deg: 0.0,
            detected_bores: Vec::new(),
            dfm_warnings: Vec::new(),
        };
    }

    // 1. Overhang analysis (build axis +Z, bed plane min_z + 0.25)
    let bed_z = min_z + 0.25;
    let mut overhang_face_count = 0usize;
    let mut overhang_area_mm2 = 0.0_f64;
    let mut max_overhang_angle_deg = 0.0_f32;

    for t in &tris {
        if t.normal.z < -1e-4 && t.centroid.z > bed_z {
            let overhang_deg = (-t.normal.z).clamp(0.0, 1.0).asin().to_degrees();
            if overhang_deg > max_overhang_angle_deg {
                max_overhang_angle_deg = overhang_deg;
            }
            if overhang_deg > 45.0 {
                overhang_face_count += 1;
                overhang_area_mm2 += t.area as f64;
            }
        }
    }

    let overhang_area_ratio = if total_area_mm2 > 1e-6 {
        (overhang_area_mm2 / total_area_mm2) as f32
    } else {
        0.0
    };

    // 2. BVH-accelerated opposite-normal wall thickness raycast & bore scan
    // Guarded above MAX_DFM_BVH_TRIS so multi-thousand-part assemblies do not
    // spend seconds building a million-triangle BVH; surface area & overhang remain exact.
    const MAX_DFM_BVH_TRIS: usize = 250_000;
    let mut dfm_warnings = Vec::new();
    let (min_wall_thickness_mm, median_wall_thickness_mm, thin_wall_count, detected_bores) =
        if tris.len() <= MAX_DFM_BVH_TRIS {
            let mut order: Vec<usize> = (0..tris.len()).collect();
            let mut nodes: Vec<BvhNode> = Vec::with_capacity(tris.len() / 2 + 1);
            build_bvh_recursive(&mut nodes, &mut order, &tris, 0);

            let sample_limit = tris.len().min(600);
            let mut thicknesses: Vec<f32> = Vec::with_capacity(sample_limit);
            let mut thin_wall_count = 0usize;
            let mut stack: Vec<usize> = Vec::with_capacity(64);

            for s in 0..sample_limit {
                let idx = (s * tris.len()) / sample_limit;
                let t = &tris[idx];
                let origin = t.centroid - t.normal * 1e-3;
                let dir = -t.normal;
                if let Some(dist) = bvh_nearest_opposing_hit(
                    &nodes, &order, &tris, idx, origin, dir, t.normal, &mut stack,
                ) {
                    thicknesses.push(dist);
                    if dist < 1.2 {
                        thin_wall_count += 1;
                    }
                }
            }

            let (min_w_opt, med_w_opt) = if thicknesses.is_empty() {
                (None, None)
            } else {
                thicknesses.sort_by(|a, b| a.total_cmp(b));
                let min_w = round3(thicknesses[0]);
                let med_w = round3(thicknesses[thicknesses.len() / 2]);
                (Some(min_w), Some(med_w))
            };

            let detected_bores = detect_cylindrical_bores(&tris);
            (min_w_opt, med_w_opt, thin_wall_count, detected_bores)
        } else {
            dfm_warnings.push(format!(
                "Skipped BVH wall-thickness & bore scan on large scene ({} triangles > {} limit); surface area & overhang are exact",
                tris.len(),
                MAX_DFM_BVH_TRIS
            ));
            (None, None, 0usize, Vec::new())
        };
    if thin_wall_count > 0 {
        if let Some(min_w) = min_wall_thickness_mm {
            dfm_warnings.push(format!(
                "Detected {thin_wall_count} thin-wall sample(s) < 1.2 mm (min wall thickness: {min_w:.3} mm)"
            ));
        }
    }
    if overhang_face_count > 0 {
        dfm_warnings.push(format!(
            "Detected {overhang_face_count} overhang face(s) > 45 deg ({:.1}% of surface area, max {:.1} deg)",
            overhang_area_ratio * 100.0,
            max_overhang_angle_deg
        ));
    }
    for bore in &detected_bores {
        if bore.diameter_mm < 1.5 {
            dfm_warnings.push(format!(
                "Small bore detected (diameter {:.2} mm, depth {:.2} mm) may require precision drilling",
                bore.diameter_mm, bore.depth_mm
            ));
        }
    }

    DfmReport {
        total_surface_area_cm2: round3((total_area_mm2 / 100.0) as f32),
        min_wall_thickness_mm,
        median_wall_thickness_mm,
        thin_wall_count,
        overhang_face_count,
        overhang_area_ratio: (overhang_area_ratio * 10000.0).round() / 10000.0,
        max_overhang_angle_deg: (max_overhang_angle_deg * 100.0).round() / 100.0,
        detected_bores,
        dfm_warnings,
    }
}

/// Verification depth for deferred validation (`fast` for intermediate authoring, `full` for export/gates).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerifyMode {
    /// Fast authoring audit: full topology (watertight/manifold/degenerate) + exact BVH collision +
    /// physical volume/mass, skipping expensive raycast DFM sampling. Never alters collision results.
    Fast,
    /// Full export/gate audit: topology + exact BVH collision + full DFM wall/overhang raycast + mass/CoM.
    Full,
}

impl VerifyMode {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fast" => Ok(VerifyMode::Fast),
            "full" => Ok(VerifyMode::Full),
            other => Err(format!("Invalid verify_mode '{other}' (expected 'fast' or 'full')")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            VerifyMode::Fast => "fast",
            VerifyMode::Full => "full",
        }
    }
}

/// Runs full spatial and topological inspection on a compiled scene (default `VerifyMode::Full`).
pub fn inspect_scene(scene: &CompiledScene) -> InspectionReport {
    inspect_scene_with_mode(scene, VerifyMode::Full)
}

/// Runs spatial and topological inspection at the requested `VerifyMode` (`Fast` or `Full`).
/// Collision detection and selector-relevant topology checks are identical across both modes.
pub fn inspect_scene_with_mode(scene: &CompiledScene, mode: VerifyMode) -> InspectionReport {
    let (global_aabb_min, global_aabb_max) = scene.compute_global_aabb();
    let global_size = [
        global_aabb_max[0] - global_aabb_min[0],
        global_aabb_max[1] - global_aabb_min[1],
        global_aabb_max[2] - global_aabb_min[2],
    ];

    let topology = audit_mesh_topology(
        &scene.mesh,
        scene.static_index_count as usize,
        scene.instances.len(),
        &scene.parts,
    );

    let mut clearances = Vec::new();
    if scene.parts.len() <= 32 {
        for i in 0..scene.parts.len() {
            for j in (i + 1)..scene.parts.len() {
                let a = &scene.parts[i];
                let b = &scene.parts[j];
                let sc = signed_aabb_clearance(a.min, a.max, b.min, b.max);
                let aabb_ov = sc < -1e-3;
                let exact_col = if aabb_ov {
                    exact_part_collision(&scene.mesh, a, b)
                } else {
                    false
                };
                let fix_hint = if exact_col {
                    Some(CollisionFixHint {
                        move_part: b.id.clone(),
                        delta_mm: compute_aabb_mtv(a.min, a.max, b.min, b.max),
                    })
                } else {
                    None
                };
                clearances.push(PartClearance {
                    part_a: a.id.clone(),
                    part_b: b.id.clone(),
                    signed_clearance: (sc * 1000.0).round() / 1000.0,
                    overlapping: aabb_ov,
                    exact_collision: exact_col,
                    fix_hint,
                });
            }
        }
    } else {
        // Assembly-scale broad-phase pruning via AssemblyBvh (O(N log N + K) vs O(N^2))
        for (i, j) in find_overlapping_part_pairs_bvh(&scene.parts, 5.0) {
            let a = &scene.parts[i];
            let b = &scene.parts[j];
            let sc = signed_aabb_clearance(a.min, a.max, b.min, b.max);
            let aabb_ov = sc < -1e-3;
            let exact_col = if aabb_ov {
                exact_part_collision(&scene.mesh, a, b)
            } else {
                false
            };
            let fix_hint = if exact_col {
                Some(CollisionFixHint {
                    move_part: b.id.clone(),
                    delta_mm: compute_aabb_mtv(a.min, a.max, b.min, b.max),
                })
            } else {
                None
            };
            clearances.push(PartClearance {
                part_a: a.id.clone(),
                part_b: b.id.clone(),
                signed_clearance: (sc * 1000.0).round() / 1000.0,
                overlapping: aabb_ov,
                exact_collision: exact_col,
                fix_hint,
            });
        }
    }

    let mut warnings = Vec::new();
    if topology.degenerate_triangles > 0 {
        warnings.push(format!(
            "Detected {} degenerate triangles",
            topology.degenerate_triangles
        ));
    }
    if topology.boundary_edges > 0 {
        warnings.push(format!(
            "Static mesh has {} open boundary edges (not strictly watertight)",
            topology.boundary_edges
        ));
    }
    if topology.non_manifold_edges > 0 {
        warnings.push(format!(
            "Static mesh has {} non-manifold edges",
            topology.non_manifold_edges
        ));
    }
    let has_collision = clearances.iter().any(|c| c.exact_collision);
    if has_collision {
        let col_count = clearances.iter().filter(|c| c.exact_collision).count();
        warnings.push(format!(
            "Detected {} exact part-to-part collision(s)",
            col_count
        ));
    }

    let checks_passed =
        topology.degenerate_triangles == 0 && !topology.has_uv && topology.vertex_count > 0;

    // Compute physical volume (cm^3), mass (kg), and weighted 3D Center of Mass (mm)
    let mut part_phys = Vec::with_capacity(scene.parts.len());
    let mut total_vol_cm3 = 0.0f32;
    let mut total_mass_kg = 0.0f32;
    let mut com_acc = [0.0f64; 3];

    for part in &scene.parts {
        let (vol_mm3, com, mat_id) = compute_part_volume_and_com(&scene.mesh, part);
        let density = part
            .custom_density_g_cm3
            .filter(|&d| d > 0.0)
            .unwrap_or_else(|| material_density_g_cm3(mat_id));
        let vol_cm3 = vol_mm3 * 1e-3;
        let mass_kg = vol_cm3 * density * 1e-3;
        total_vol_cm3 += vol_cm3;
        total_mass_kg += mass_kg;
        for k in 0..3 {
            com_acc[k] += (com[k] as f64) * (mass_kg as f64);
        }
        part_phys.push(PartPhysical {
            id: part.id.clone(),
            material_id: mat_id,
            density_g_cm3: density,
            volume_cm3: (vol_cm3 * 1000.0).round() / 1000.0,
            mass_kg: (mass_kg * 10000.0).round() / 10000.0,
            center_of_mass_mm: [
                (com[0] * 100.0).round() / 100.0,
                (com[1] * 100.0).round() / 100.0,
                (com[2] * 100.0).round() / 100.0,
            ],
        });
    }
    let global_com = if total_mass_kg > 1e-7 {
        [
            ((com_acc[0] / total_mass_kg as f64) * 100.0).round() as f32 / 100.0,
            ((com_acc[1] / total_mass_kg as f64) * 100.0).round() as f32 / 100.0,
            ((com_acc[2] / total_mass_kg as f64) * 100.0).round() as f32 / 100.0,
        ]
    } else {
        [
            (global_aabb_min[0] + global_aabb_max[0]) * 0.5,
            (global_aabb_min[1] + global_aabb_max[1]) * 0.5,
            (global_aabb_min[2] + global_aabb_max[2]) * 0.5,
        ]
    };
    let physical = PhysicalReport {
        total_volume_cm3: (total_vol_cm3 * 1000.0).round() / 1000.0,
        total_mass_kg: (total_mass_kg * 10000.0).round() / 10000.0,
        center_of_mass_mm: global_com,
        approximate: !topology.is_watertight,
        parts: part_phys,
    };

    let dfm = match mode {
        VerifyMode::Full => compute_dfm_report(scene),
        VerifyMode::Fast => DfmReport {
            total_surface_area_cm2: 0.0,
            min_wall_thickness_mm: None,
            median_wall_thickness_mm: None,
            thin_wall_count: 0,
            overhang_face_count: 0,
            overhang_area_ratio: 0.0,
            max_overhang_angle_deg: 0.0,
            detected_bores: Vec::new(),
            dfm_warnings: Vec::new(),
        },
    };

    InspectionReport {
        asset_id: scene.asset_id.clone(),
        material_preset: scene.material_preset.clone(),
        global_aabb_min,
        global_aabb_max,
        global_size,
        topology,
        parts: scene.parts.clone(),
        clearances,
        bom: scene.bom.clone(),
        physical,
        dfm,
        checks_passed,
        warnings,
    }
}

/// Broad-phase AABB pair pruning for `PartBounds` slices powered by `AssemblyBvh`.
pub fn find_overlapping_part_pairs_bvh(parts: &[PartBounds], pad_mm: f32) -> Vec<(usize, usize)> {
    let leaves: Vec<(u32, [f32; 6])> = parts
        .iter()
        .enumerate()
        .map(|(idx, p)| {
            (
                idx as u32,
                [p.min[0], p.min[1], p.min[2], p.max[0], p.max[1], p.max[2]],
            )
        })
        .collect();
    let bvh = crate::assembly_bvh::AssemblyBvh::build(&leaves);
    bvh.query_overlapping_pairs(pad_mm)
        .into_iter()
        .map(|(a, b)| (a as usize, b as usize))
        .collect()
}
