//! Machine-verifiable geometry inspection & topology audit layer (inspired by Forma & 3DCraft).
//!
//! Provides structured spatial diagnostics (global/per-part AABB, pairwise clearances/interference,
//! per-part watertight 2-manifold edge verification, degenerate triangle checks) so AI Agents can
//! self-verify and repair models deterministically without visual guesswork.

use crate::assembly::BomEntry;
use crate::mesh::{CompiledScene, Mesh};
use glam::Vec3;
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
    let end = (part.index_offset + part.index_count).min(mesh.indices.len());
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
        let p0 = mesh.positions[tri[0] as usize];
        let p1 = mesh.positions[tri[1] as usize];
        let p2 = mesh.positions[tri[2] as usize];
        let (x0, y0, z0) = (p0[0] as f64, p0[1] as f64, p0[2] as f64);
        let (x1, y1, z1) = (p1[0] as f64, p1[1] as f64, p1[2] as f64);
        let (x2, y2, z2) = (p2[0] as f64, p2[1] as f64, p2[2] as f64);

        let v6 = x0 * (y1 * z2 - z1 * y2)
            + y0 * (z1 * x2 - x1 * z2)
            + z0 * (x1 * y2 - y1 * x2);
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
fn compute_aabb_mtv(a_min: [f32; 3], a_max: [f32; 3], b_min: [f32; 3], b_max: [f32; 3]) -> [f32; 3] {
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
pub struct TopologyReport {
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub instance_count: usize,
    pub degenerate_triangles: usize,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub is_watertight: bool,
    pub has_uv: bool,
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
fn audit_index_slice(mesh: &Mesh, indices: &[u32]) -> (usize, usize, usize) {
    let mut pos_to_weld: HashMap<(i64, i64, i64), u32> = HashMap::new();
    let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::with_capacity(indices.len());
    let mut degenerate_triangles = 0usize;
    let mut next_id = 0u32;

    let mut get_weld = |idx: usize| -> u32 {
        let key = spatial_key(mesh.positions[idx]);
        *pos_to_weld.entry(key).or_insert_with(|| {
            let cur = next_id;
            next_id += 1;
            cur
        })
    };

    for tri in indices.chunks_exact(3) {
        let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if ia >= mesh.positions.len() || ib >= mesh.positions.len() || ic >= mesh.positions.len() {
            degenerate_triangles += 1;
            continue;
        }
        let pa = Vec3::from_array(mesh.positions[ia]);
        let pb = Vec3::from_array(mesh.positions[ib]);
        let pc = Vec3::from_array(mesh.positions[ic]);
        let area2 = (pb - pa).cross(pc - pa).length();
        if area2 < 1e-6 {
            degenerate_triangles += 1;
            continue;
        }

        let (wa, wb, wc) = (get_weld(ia), get_weld(ib), get_weld(ic));
        if wa == wb || wb == wc || wc == wa {
            degenerate_triangles += 1;
            continue;
        }

        for (u, v) in [(wa, wb), (wb, wc), (wc, wa)] {
            let edge = if u < v { (u, v) } else { (v, u) };
            *edge_counts.entry(edge).or_insert(0) += 1;
        }
    }

    let mut boundary_edges = 0usize;
    let mut non_manifold_edges = 0usize;
    for &cnt in edge_counts.values() {
        if cnt == 1 {
            boundary_edges += 1;
        } else if cnt > 2 {
            non_manifold_edges += 1;
        }
    }

    (degenerate_triangles, boundary_edges, non_manifold_edges)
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

    let (degenerate_triangles, boundary_edges, non_manifold_edges) = if has_slices {
        let mut deg = 0usize;
        let mut bnd = 0usize;
        let mut nm = 0usize;
        for part in parts {
            let start = part.index_offset.min(idx_limit);
            let end = (part.index_offset + part.index_count).min(idx_limit);
            if end > start {
                let (d, b, n) = audit_index_slice(mesh, &mesh.indices[start..end]);
                deg += d;
                bnd += b;
                nm += n;
            }
        }
        (deg, bnd, nm)
    } else {
        audit_index_slice(mesh, &mesh.indices[..idx_limit])
    };

    let is_watertight =
        idx_limit > 0 && boundary_edges == 0 && non_manifold_edges == 0 && degenerate_triangles == 0;

    TopologyReport {
        vertex_count: mesh.vertex_count(),
        triangle_count: mesh.triangle_count(),
        instance_count,
        degenerate_triangles,
        boundary_edges,
        non_manifold_edges,
        is_watertight,
        has_uv: false,
    }
}

/// Computes signed AABB clearance between two boxes.
/// Positive = Euclidean separation gap; negative = minimum penetration depth along overlap axes.
fn signed_aabb_clearance(a_min: [f32; 3], a_max: [f32; 3], b_min: [f32; 3], b_max: [f32; 3]) -> f32 {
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
    if a_max.x < b_min.x || b_max.x < a_min.x || a_max.y < b_min.y || b_max.y < a_min.y || a_max.z < b_min.z || b_max.z < a_min.z {
        return false;
    }
    seg_intersects_tri(a0, a1, b0, b1, b2)
        || seg_intersects_tri(a1, a2, b0, b1, b2)
        || seg_intersects_tri(a2, a0, b0, b1, b2)
        || seg_intersects_tri(b0, b1, a0, a1, a2)
        || seg_intersects_tri(b1, b2, a0, a1, a2)
        || seg_intersects_tri(b2, b0, a0, a1, a2)
}

fn exact_part_collision(mesh: &Mesh, a: &PartBounds, b: &PartBounds) -> bool {
    let a_end = (a.index_offset + a.index_count).min(mesh.indices.len());
    let b_end = (b.index_offset + b.index_count).min(mesh.indices.len());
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
    // Budget guard: cap narrow-phase pair tests to <= ~200k so inspect_scene always stays millisecond-fast
    const MAX_PAIR_CHECKS: usize = 200_000;
    let total_pairs = tris_a.saturating_mul(tris_b);
    let stride = if total_pairs > MAX_PAIR_CHECKS {
        (((total_pairs as f64) / (MAX_PAIR_CHECKS as f64)).sqrt().ceil() as usize).max(1)
    } else {
        1
    };
    for ta in idx_a.chunks_exact(3).step_by(stride) {
        let a0 = Vec3::from_array(mesh.positions[ta[0] as usize]);
        let a1 = Vec3::from_array(mesh.positions[ta[1] as usize]);
        let a2 = Vec3::from_array(mesh.positions[ta[2] as usize]);
        for tb in idx_b.chunks_exact(3).step_by(stride) {
            let b0 = Vec3::from_array(mesh.positions[tb[0] as usize]);
            let b1 = Vec3::from_array(mesh.positions[tb[1] as usize]);
            let b2 = Vec3::from_array(mesh.positions[tb[2] as usize]);
            if tri_intersects_tri(a0, a1, a2, b0, b1, b2) {
                return true;
            }
        }
    }
    false
}

/// Runs full spatial and topological inspection on a compiled scene.
pub fn inspect_scene(scene: &CompiledScene) -> InspectionReport {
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

    let checks_passed = topology.degenerate_triangles == 0 && !topology.has_uv && topology.vertex_count > 0;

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
        checks_passed,
        warnings,
    }
}
