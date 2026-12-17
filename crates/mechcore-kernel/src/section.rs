//! Deterministic 2D cross-section slicer & geometric analyzer (`section(axis, pos)`).
//!
//! Slices compiled single-part or multi-part assembly meshes with an orthogonal plane
//! (`X`, `Y`, or `Z`) using Simulation of Simplicity (SoS) half-space perturbation to
//! eliminate coplanar duplicates and vertex-on-plane degeneracy. Stitches directed
//! intersection segments into closed 2D loops and reports signed area (outer vs hole),
//! perimeter, watertightness (`open_segments`), and 2D minimum wall thickness.

use crate::mesh::CompiledScene;
use crate::schema::Axis3;
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SectionLoop {
    pub signed_area_mm2: f32,
    pub perimeter_mm: f32,
    pub is_hole: bool,
    pub bbox_2d: [f32; 4],
    pub vertex_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartSection {
    pub part_id: String,
    pub outer_loops: usize,
    pub hole_loops: usize,
    pub open_segments: usize,
    pub net_area_mm2: f32,
    pub total_perimeter_mm: f32,
    pub bbox_2d: [f32; 4],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_wall_2d_mm: Option<f32>,
    pub loops: Vec<SectionLoop>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SectionReport {
    pub axis: String,
    pub pos_mm: f32,
    pub total_net_area_mm2: f32,
    pub total_outer_loops: usize,
    pub total_hole_loops: usize,
    pub parts: Vec<PartSection>,
}

#[inline]
fn round3(v: f32) -> f32 {
    (v * 1000.0).round() / 1000.0
}

#[inline]
fn project_2d(p: Vec3, axis: Axis3) -> Vec2 {
    match axis {
        Axis3::Z => Vec2::new(p.x, p.y),
        Axis3::X => Vec2::new(p.y, p.z),
        Axis3::Y => Vec2::new(p.z, p.x),
    }
}

#[inline]
fn plane_normal(axis: Axis3) -> Vec3 {
    match axis {
        Axis3::X => Vec3::X,
        Axis3::Y => Vec3::Y,
        Axis3::Z => Vec3::Z,
    }
}

#[inline]
fn plane_coord(p: Vec3, axis: Axis3) -> f32 {
    match axis {
        Axis3::X => p.x,
        Axis3::Y => p.y,
        Axis3::Z => p.z,
    }
}

#[inline]
fn quant_key(p: Vec2) -> (i64, i64) {
    // 1e-3 mm quantization grid (1 micron) for robust loop stitching
    ((p.x * 1000.0).round() as i64, (p.y * 1000.0).round() as i64)
}

fn point_to_seg_dist_sq_2d(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq < 1e-12 {
        return p.distance_squared(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    p.distance_squared(a + ab * t)
}

fn slice_index_range(
    positions: &[[f32; 3]],
    indices: &[u32],
    axis: Axis3,
    pos_mm: f32,
    part_id: String,
) -> Option<PartSection> {
    let n_plane = plane_normal(axis);
    let mut segs: Vec<(Vec2, Vec2)> = Vec::new();

    // Uniform SoS plane shift if any vertex lies right on the cut plane:
    // shifts the plane infinitesimally inward (+1e-4 mm or -1e-4 mm) to avoid coplanar degeneracy
    // continuously across the entire mesh without per-vertex discontinuities.
    let mut eff_pos = pos_mm;
    let has_on_plane = indices.iter().any(|&vi| {
        positions
            .get(vi as usize)
            .map(|p| (plane_coord(Vec3::from_array(*p), axis) - pos_mm).abs() < 1e-5)
            .unwrap_or(false)
    });
    if has_on_plane {
        // Pick the side (+ or -) that stays inside the mesh bounds
        let mut min_c = f32::INFINITY;
        let mut max_c = f32::NEG_INFINITY;
        for &vi in indices {
            if let Some(p) = positions.get(vi as usize) {
                let c = plane_coord(Vec3::from_array(*p), axis);
                min_c = min_c.min(c);
                max_c = max_c.max(c);
            }
        }
        let mid_c = 0.5 * (min_c + max_c);
        eff_pos = if pos_mm >= mid_c { pos_mm - 1e-4 } else { pos_mm + 1e-4 };
    }

    for tri in indices.chunks_exact(3) {
        let (Some(&p0), Some(&p1), Some(&p2)) = (
            positions.get(tri[0] as usize),
            positions.get(tri[1] as usize),
            positions.get(tri[2] as usize),
        ) else {
            continue;
        };
        let v = [Vec3::from_array(p0), Vec3::from_array(p1), Vec3::from_array(p2)];
        let mut d = [0.0f32; 3];
        for i in 0..3 {
            let raw = plane_coord(v[i], axis) - eff_pos;
            d[i] = if raw == 0.0 { 1e-7 } else { raw };
        }
        let neg_count = d.iter().filter(|&&x| x < 0.0).count();
        if neg_count == 0 || neg_count == 3 {
            continue;
        }

        // Collect the 2 edge crossings
        let mut hits = [Vec3::ZERO; 2];
        let mut hcount = 0usize;
        for &(i, j) in &[(0usize, 1usize), (1, 2), (2, 0)] {
            if (d[i] < 0.0) != (d[j] < 0.0) {
                let t = d[i] / (d[i] - d[j]);
                hits[hcount] = v[i].lerp(v[j], t);
                hcount += 1;
                if hcount == 2 {
                    break;
                }
            }
        }
        if hcount != 2 {
            continue;
        }
        let tri_n = (v[1] - v[0]).cross(v[2] - v[0]);
        let desired_dir = n_plane.cross(tri_n);
        let seg_vec = hits[1] - hits[0];
        let (a3, b3) = if seg_vec.dot(desired_dir) >= 0.0 {
            (hits[0], hits[1])
        } else {
            (hits[1], hits[0])
        };
        let a2 = project_2d(a3, axis);
        let b2 = project_2d(b3, axis);
        if quant_key(a2) != quant_key(b2) {
            segs.push((a2, b2));
        }
    }

    if segs.is_empty() {
        return None;
    }

    // Build directed adjacency map for loop stitching
    let mut adj: HashMap<(i64, i64), Vec<usize>> = HashMap::with_capacity(segs.len());
    for (idx, &(a, _)) in segs.iter().enumerate() {
        adj.entry(quant_key(a)).or_default().push(idx);
    }

    let mut used = vec![false; segs.len()];
    let mut loop_polys: Vec<(Vec<Vec2>, f32, f32, [f32; 4])> = Vec::new();
    let mut open_segments = 0usize;

    for start_idx in 0..segs.len() {
        if used[start_idx] {
            continue;
        }
        used[start_idx] = true;
        let (s0, s1) = segs[start_idx];
        let start_key = quant_key(s0);
        let mut poly: Vec<Vec2> = vec![s0, s1];
        let mut cur_key = quant_key(s1);
        let mut closed = cur_key == start_key;

        while !closed {
            let Some(&cur_pt) = poly.last() else { break; };
            let mut next_opt = adj.get(&cur_key).and_then(|list| {
                list.iter().copied().find(|&cand| !used[cand])
            });
            // Secondary micro-tolerance stitch (<= 0.01mm) across quantization bucket boundaries
            if next_opt.is_none() {
                let mut best_d2 = 1e-4f32; // (0.01 mm)^2
                let mut best_c = None;
                for (cand, &(ca, _)) in segs.iter().enumerate() {
                    if !used[cand] {
                        let d2 = cur_pt.distance_squared(ca);
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best_c = Some(cand);
                        }
                    }
                }
                next_opt = best_c;
            }
            let Some(next_idx) = next_opt else {
                if cur_pt.distance_squared(s0) < 1e-4 {
                    closed = true;
                }
                break;
            };
            used[next_idx] = true;
            let (_, nb) = segs[next_idx];
            cur_key = quant_key(nb);
            if cur_key == start_key {
                closed = true;
            } else {
                poly.push(nb);
            }
        }

        if closed && poly.len() >= 3 {
            // Shoelace signed area + perimeter + 2D bbox
            let mut area2 = 0.0f32;
            let mut perim = 0.0f32;
            let mut umin = f32::INFINITY;
            let mut vmin = f32::INFINITY;
            let mut umax = f32::NEG_INFINITY;
            let mut vmax = f32::NEG_INFINITY;
            let m = poly.len();
            for i in 0..m {
                let a = poly[i];
                let b = poly[(i + 1) % m];
                area2 += a.x * b.y - b.x * a.y;
                perim += a.distance(b);
                umin = umin.min(a.x);
                vmin = vmin.min(a.y);
                umax = umax.max(a.x);
                vmax = vmax.max(a.y);
            }
            let signed_area = 0.5 * area2;
            if signed_area.abs() > 1e-6 {
                loop_polys.push((poly, signed_area, perim, [umin, vmin, umax, vmax]));
            }
        } else {
            open_segments += poly.len().saturating_sub(1);
        }
    }

    if loop_polys.is_empty() && open_segments == 0 {
        return None;
    }

    let mut outer_loops = 0usize;
    let mut hole_loops = 0usize;
    let mut net_area = 0.0f32;
    let mut total_perim = 0.0f32;
    let mut g_bbox = [f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
    let mut loops = Vec::with_capacity(loop_polys.len());

    for (poly, signed_area, perim, bb) in &loop_polys {
        let is_hole = *signed_area < 0.0;
        if is_hole {
            hole_loops += 1;
        } else {
            outer_loops += 1;
        }
        net_area += *signed_area;
        total_perim += *perim;
        g_bbox[0] = g_bbox[0].min(bb[0]);
        g_bbox[1] = g_bbox[1].min(bb[1]);
        g_bbox[2] = g_bbox[2].max(bb[2]);
        g_bbox[3] = g_bbox[3].max(bb[3]);
        loops.push(SectionLoop {
            signed_area_mm2: round3(*signed_area),
            perimeter_mm: round3(*perim),
            is_hole,
            bbox_2d: [round3(bb[0]), round3(bb[1]), round3(bb[2]), round3(bb[3])],
            vertex_count: poly.len(),
        });
    }

    // Compute 2D min wall thickness between outer loops and hole loops (if both exist)
    let mut min_wall_sq = f32::INFINITY;
    if outer_loops > 0 && hole_loops > 0 {
        for (poly_h, area_h, _, _) in &loop_polys {
            if *area_h >= 0.0 {
                continue;
            }
            for (poly_o, area_o, _, _) in &loop_polys {
                if *area_o <= 0.0 {
                    continue;
                }
                let mo = poly_o.len();
                let mh = poly_h.len();
                for &ph in poly_h {
                    for i in 0..mo {
                        let d2 = point_to_seg_dist_sq_2d(ph, poly_o[i], poly_o[(i + 1) % mo]);
                        if d2 < min_wall_sq {
                            min_wall_sq = d2;
                        }
                    }
                }
                for &po in poly_o {
                    for i in 0..mh {
                        let d2 = point_to_seg_dist_sq_2d(po, poly_h[i], poly_h[(i + 1) % mh]);
                        if d2 < min_wall_sq {
                            min_wall_sq = d2;
                        }
                    }
                }
            }
        }
    }
    let min_wall_2d_mm = if min_wall_sq.is_finite() {
        Some(round3(min_wall_sq.sqrt()))
    } else {
        None
    };

    if !g_bbox[0].is_finite() {
        g_bbox = [0.0; 4];
    } else {
        g_bbox = [round3(g_bbox[0]), round3(g_bbox[1]), round3(g_bbox[2]), round3(g_bbox[3])];
    }

    Some(PartSection {
        part_id,
        outer_loops,
        hole_loops,
        open_segments,
        net_area_mm2: round3(net_area),
        total_perimeter_mm: round3(total_perim),
        bbox_2d: g_bbox,
        min_wall_2d_mm,
        loops,
    })
}

/// Slices a compiled scene (either a specific `part_id` or all parts) along an orthogonal plane.
pub fn slice_section(
    scene: &CompiledScene,
    part_id: Option<&str>,
    axis: Axis3,
    pos_mm: f32,
) -> Result<SectionReport, String> {
    if !pos_mm.is_finite() {
        return Err(format!("section pos_mm must be finite (got {pos_mm})"));
    }

    let mut sections: Vec<PartSection> = Vec::new();
    let idx_limit = (scene.static_index_count as usize).min(scene.mesh.indices.len());

    if let Some(pid) = part_id {
        let pb = scene
            .parts
            .iter()
            .find(|p| p.id == pid)
            .ok_or_else(|| format!("section references unknown part_id '{pid}'"))?;
        let start = pb.index_offset.min(idx_limit);
        let end = pb.index_offset.saturating_add(pb.index_count).min(idx_limit);
        if end > start {
            if let Some(sec) = slice_index_range(
                &scene.mesh.positions,
                &scene.mesh.indices[start..end],
                axis,
                pos_mm,
                pb.id.clone(),
            ) {
                sections.push(sec);
            }
        }
    } else if !scene.parts.is_empty() {
        for pb in &scene.parts {
            let start = pb.index_offset.min(idx_limit);
            let end = pb.index_offset.saturating_add(pb.index_count).min(idx_limit);
            if end > start {
                if let Some(sec) = slice_index_range(
                    &scene.mesh.positions,
                    &scene.mesh.indices[start..end],
                    axis,
                    pos_mm,
                    pb.id.clone(),
                ) {
                    sections.push(sec);
                }
            }
        }
    } else if idx_limit > 0 {
        if let Some(sec) = slice_index_range(
            &scene.mesh.positions,
            &scene.mesh.indices[..idx_limit],
            axis,
            pos_mm,
            scene.asset_id.clone(),
        ) {
            sections.push(sec);
        }
    }

    let total_net_area_mm2 = round3(sections.iter().map(|s| s.net_area_mm2).sum());
    let total_outer_loops = sections.iter().map(|s| s.outer_loops).sum();
    let total_hole_loops = sections.iter().map(|s| s.hole_loops).sum();
    let axis_str = match axis {
        Axis3::X => "X",
        Axis3::Y => "Y",
        Axis3::Z => "Z",
    };

    Ok(SectionReport {
        axis: axis_str.to_string(),
        pos_mm: round3(pos_mm),
        total_net_area_mm2,
        total_outer_loops,
        total_hole_loops,
        parts: sections,
    })
}
