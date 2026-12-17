//! Discrete per-vertex curvature computation for zero-texture procedural edge-wear shaders.
//!
//! Uses `rayon` for multi-core parallel evaluation on native targets (`feature = "parallel"`),
//! and seamlessly falls back to sequential iteration on `wasm32-unknown-unknown`.

use crate::mesh::Mesh;
use glam::Vec3;
use std::collections::HashMap;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[inline]
fn quantize_pos_key(p: [f32; 3]) -> (i64, i64, i64) {
    (
        (p[0] * 1000.0).round() as i64,
        (p[1] * 1000.0).round() as i64,
        (p[2] * 1000.0).round() as i64,
    )
}

/// Computes normalized vertex curvature in `[0.0, 1.0]` for every vertex in `mesh`.
///
/// Combines:
/// 1. Topological edge-neighbor normal divergence (captures smooth curvature on cylinders,
///    tori, and organic spline branches).
/// 2. Coincident-position hard-edge dihedral divergence (captures sharp 90-degree rims on
///    flange edges, bolt holes, and box corners where normals are split across vertices).
pub fn compute_vertex_curvatures(mesh: &mut Mesh) {
    let v_count = mesh.vertex_count();
    if v_count == 0 {
        mesh.curvatures.clear();
        return;
    }

    // Build deduplicated topological neighbor lists from triangle indices
    let mut neighbors: Vec<Vec<u32>> = vec![Vec::new(); v_count];
    for tri in mesh.indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if a < v_count && b < v_count && c < v_count {
            neighbors[a].push(tri[1]);
            neighbors[a].push(tri[2]);
            neighbors[b].push(tri[0]);
            neighbors[b].push(tri[2]);
            neighbors[c].push(tri[0]);
            neighbors[c].push(tri[1]);
        }
    }
    for nb_list in &mut neighbors {
        nb_list.sort_unstable();
        nb_list.dedup();
    }

    // Group spatially coincident vertices so hard-edge normal splits still report high curvature
    let mut spatial_groups: HashMap<(i64, i64, i64), Vec<u32>> = HashMap::with_capacity(v_count);
    for (idx, &pos) in mesh.positions.iter().enumerate() {
        spatial_groups
            .entry(quantize_pos_key(pos))
            .or_default()
            .push(idx as u32);
    }

    let positions = &mesh.positions;
    let normals = &mesh.normals;

    let calc_one = |i: usize| -> f32 {
        let ni = normals
            .get(i)
            .copied()
            .map(Vec3::from_array)
            .unwrap_or(Vec3::Z)
            .normalize_or_zero();
        let pi = Vec3::from_array(positions[i]);

        // 1. Smooth topological curvature from adjacent triangle vertices
        let mut smooth_sum = 0.0f32;
        let mut smooth_cnt = 0u32;
        for &nb in &neighbors[i] {
            let nb_idx = nb as usize;
            let nj = normals
                .get(nb_idx)
                .copied()
                .map(Vec3::from_array)
                .unwrap_or(Vec3::Z)
                .normalize_or_zero();
            let pj = Vec3::from_array(positions[nb_idx]);
            let edge_len = (pj - pi).length();
            if edge_len > 1e-5 {
                let normal_diff = (1.0 - ni.dot(nj).clamp(-1.0, 1.0)) * 0.5;
                smooth_sum += normal_diff.sqrt();
                smooth_cnt += 1;
            }
        }
        let smooth_curv = if smooth_cnt > 0 {
            (smooth_sum / (smooth_cnt as f32)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // 2. Sharp-edge dihedral curvature across split vertices sharing the same 3D coordinate
        let mut sharp_curv = 0.0f32;
        if let Some(group) = spatial_groups.get(&quantize_pos_key(positions[i])) {
            for &other in group {
                let o_idx = other as usize;
                if o_idx != i {
                    let no = normals
                        .get(o_idx)
                        .copied()
                        .map(Vec3::from_array)
                        .unwrap_or(Vec3::Z)
                        .normalize_or_zero();
                    let dihedral = (1.0 - ni.dot(no).clamp(-1.0, 1.0)) * 0.5;
                    sharp_curv = sharp_curv.max(dihedral.sqrt());
                }
            }
        }

        smooth_curv.max(sharp_curv).clamp(0.0, 1.0)
    };

    #[cfg(feature = "parallel")]
    let curvatures: Vec<f32> = if v_count < 4096 {
        (0..v_count).map(calc_one).collect()
    } else {
        (0..v_count).into_par_iter().with_min_len(512).map(calc_one).collect()
    };

    #[cfg(not(feature = "parallel"))]
    let curvatures: Vec<f32> = (0..v_count).map(calc_one).collect();

    mesh.curvatures = curvatures;
}
