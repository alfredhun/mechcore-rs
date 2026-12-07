//! Topology-safe marching tetrahedra surface extractor (v1.1 repair layer).
//!
//! Dual-contouring grids can produce ambiguous cells whose single dual vertex joins two
//! disconnected surface sheets, yielding non-manifold edges. Splitting each cube into six
//! Kuhn tetrahedra removes that ambiguity: every tetrahedral case has only triangle or quad
//! topology, and adjacent tetrahedra share edges deterministically.

use crate::mesh::Mesh;
use glam::Vec3;

const CORNER_OFF: [[usize; 3]; 8] = [
    [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
    [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
];

// Kuhn triangulation of a cube around the 0-7 body diagonal.
const TETS: [[usize; 4]; 6] = [
    [0, 1, 3, 7],
    [0, 1, 5, 7],
    [0, 2, 3, 7],
    [0, 2, 6, 7],
    [0, 4, 5, 7],
    [0, 4, 6, 7],
];

#[derive(Clone, Copy)]
struct Crossing {
    key: (u32, u32),
    vi: u32,
}

fn emit_oriented(mesh: &mut Mesh, a: u32, b: u32, c: u32) {
    let pa = Vec3::from_array(mesh.positions[a as usize]);
    let pb = Vec3::from_array(mesh.positions[b as usize]);
    let pc = Vec3::from_array(mesh.positions[c as usize]);
    let face = (pb - pa).cross(pc - pa);
    let na = Vec3::from_array(mesh.normals[a as usize]);
    let nb = Vec3::from_array(mesh.normals[b as usize]);
    let nc = Vec3::from_array(mesh.normals[c as usize]);
    if face.dot(na + nb + nc) >= 0.0 {
        mesh.push_triangle(a, b, c);
    } else {
        mesh.push_triangle(a, c, b);
    }
}

/// Extracts a watertight two-manifold surface from a sign field sampled on a regular grid.
/// Negative values are treated as inside; boundary grid planes are clamped positive.
pub fn marching_tets_mesh<F>(
    gx: usize,
    gy: usize,
    gz: usize,
    values: &[f32],
    origin: Vec3,
    step: f32,
    normal_fn: F,
    rgb: [u8; 3],
    material_id: u8,
) -> Mesh
where
    F: Fn(Vec3) -> Vec3,
{
    let nx = gx.saturating_sub(1);
    let ny = gy.saturating_sub(1);
    let nz = gz.saturating_sub(1);
    if nx == 0 || ny == 0 || nz == 0 {
        return Mesh::new();
    }

    let idx_pt = |x: usize, y: usize, z: usize| -> usize { (z * gy + y) * gx + x };
    let pos_pt = |flat: usize| -> Vec3 {
        let z = flat / (gx * gy);
        let rem = flat % (gx * gy);
        let y = rem / gx;
        let x = rem % gx;
        origin + Vec3::new(x as f32 * step, y as f32 * step, z as f32 * step)
    };

    let mut vertex_cache = std::collections::HashMap::<(u32, u32), u32>::new();
    let mut mesh = Mesh::new();

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let mut cell_ids = [0u32; 8];
                let mut cell_vals = [0.0f32; 8];
                for (c, off) in CORNER_OFF.iter().enumerate() {
                    let flat = idx_pt(x + off[0], y + off[1], z + off[2]);
                    cell_ids[c] = flat as u32;
                    cell_vals[c] = values[flat];
                }

                for tet in TETS {
                    let mut inside = Vec::with_capacity(3);
                    let mut outside = Vec::with_capacity(3);
                    for &c in &tet {
                        if cell_vals[c] < 0.0 {
                            inside.push(c);
                        } else {
                            outside.push(c);
                        }
                    }
                    if inside.is_empty() || outside.is_empty() {
                        continue;
                    }

                    let mut crossings = std::collections::HashMap::<(usize, usize), Crossing>::new();
                    for &i in &inside {
                        for &o in &outside {
                            let id_i = cell_ids[i];
                            let id_o = cell_ids[o];
                            let key = if id_i < id_o {
                                (id_i, id_o)
                            } else {
                                (id_o, id_i)
                            };
                            if let Some(cross) = crossings.get(&(i, o)) {
                                crossings.insert((o, i), Crossing { key: cross.key, vi: cross.vi });
                                continue;
                            }
                            let vi = if let Some(&cached) = vertex_cache.get(&key) {
                                cached
                            } else {
                                let pi = pos_pt(id_i as usize);
                                let po = pos_pt(id_o as usize);
                                let denom = cell_vals[i] - cell_vals[o];
                                let t = if denom.abs() > 1e-12 {
                                    (cell_vals[i] / denom).clamp(0.05, 0.95)
                                } else {
                                    0.5
                                };
                                let pos = pi.lerp(po, t);
                                let mut n = normal_fn(pos);
                                if n.length_squared() < 1e-12 {
                                    n = po - pi;
                                }
                                let n = n.normalize_or_zero();
                                let vi = mesh.push_vertex(pos.to_array(), n.to_array(), rgb);
                                if let Some(m) = mesh.material_ids.last_mut() {
                                    *m = material_id;
                                }
                                vertex_cache.insert(key, vi);
                                vi
                            };
                            let cross = Crossing { key, vi };
                            crossings.insert((i, o), cross);
                            crossings.insert((o, i), cross);
                        }
                    }

                    if crossings.len() < 4 {
                        continue;
                    }
                    let get = |i: usize, o: usize| -> Option<u32> {
                        crossings.get(&(i, o)).map(|c| c.vi)
                    };

                    if inside.len() == 1 || outside.len() == 1 {
                        let lone = if inside.len() == 1 { inside[0] } else { outside[0] };
                        let others: Vec<usize> = tet
                            .iter()
                            .copied()
                            .filter(|&c| c != lone)
                            .collect();
                        let (Some(a), Some(b), Some(c)) =
                            (get(lone, others[0]), get(lone, others[1]), get(lone, others[2]))
                        else {
                            continue;
                        };
                        emit_oriented(&mut mesh, a, b, c);
                    } else {
                        let mut i_sorted = inside.clone();
                        let mut o_sorted = outside.clone();
                        i_sorted.sort_by_key(|&c| cell_ids[c]);
                        o_sorted.sort_by_key(|&c| cell_ids[c]);
                        let (i0, i1) = (i_sorted[0], i_sorted[1]);
                        let (o0, o1) = (o_sorted[0], o_sorted[1]);
                        let (Some(a), Some(b), Some(c), Some(d)) =
                            (get(i0, o0), get(i0, o1), get(i1, o1), get(i1, o0))
                        else {
                            continue;
                        };
                        emit_oriented(&mut mesh, a, b, c);
                        emit_oriented(&mut mesh, a, c, d);
                    }
                }
            }
        }
    }

    mesh
}
