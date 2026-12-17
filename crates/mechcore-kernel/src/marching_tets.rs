//! Marching tetrahedra on a regular grid. The six Kuhn tetrahedra sharing
//! the 0-7 body diagonal use the same diagonals on adjacent cube faces.
use crate::mesh::Mesh;
use glam::Vec3;

const CORNER_OFF: [[usize; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [1, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [0, 1, 1],
    [1, 1, 1],
];

pub(crate) const TETS: [[usize; 4]; 6] = [
    [0, 1, 3, 7],
    [0, 1, 5, 7],
    [0, 2, 3, 7],
    [0, 2, 6, 7],
    [0, 4, 5, 7],
    [0, 4, 6, 7],
];

fn emit_oriented(mesh: &mut Mesh, a: u32, b: u32, c: u32, outward_hint: Vec3) {
    let [pa, pb, pc] = [a, b, c].map(|v| Vec3::from_array(mesh.positions[v as usize]));
    if (pb - pa).cross(pc - pa).dot(outward_hint) >= 0.0 {
        mesh.push_triangle(a, b, c)
    } else {
        mesh.push_triangle(a, c, b)
    }
}

/// Extract a zero level set from a regular grid. Negative samples are inside.
/// Provide a positive outer sample layer if a closed surface is required.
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
    let mut mesh = contour_grid(gx, gy, gz, values, origin, step, rgb, material_id);
    for (pos, normal) in mesh.positions.iter().zip(&mut mesh.normals) {
        let n = normal_fn(Vec3::from_array(*pos));
        if n.is_finite() && n.length_squared() >= 1e-12 {
            *normal = n.normalize().to_array();
        }
    }
    mesh
}

/// Return a shared-index contour with outward edge directions as fallback normals.
/// The SDF caller can evaluate expensive analytic-field gradients in parallel.
pub(crate) fn contour_grid(
    gx: usize,
    gy: usize,
    gz: usize,
    values: &[f32],
    origin: Vec3,
    step: f32,
    rgb: [u8; 3],
    material_id: u8,
) -> Mesh {
    let Some(total_pts) = gx.checked_mul(gy).and_then(|n| n.checked_mul(gz)) else {
        return Mesh::new();
    };
    if gx < 2
        || gy < 2
        || gz < 2
        || values.len() < total_pts
        || !(step.is_finite() && step > 0.0 && origin.is_finite())
        || !values[..total_pts].iter().all(|v| v.is_finite())
    {
        return Mesh::new();
    }
    let far = origin + Vec3::new((gx - 1) as f32, (gy - 1) as f32, (gz - 1) as f32) * step;
    if !far.is_finite() {
        return Mesh::new();
    }

    // Different edges crossing near an on-surface lattice point must not
    // collapse into a single position. Use model units, not a fixed fraction
    // of the voxel: inspection welds at 0.001 mm and rejects double areas
    // under 1e-6 mm^2. Also allow for rounding at translated coordinates.
    let ulp = origin.abs().max(far.abs()).max_element() * f32::EPSILON;
    let margin = (0.00125_f32.max(2.0 * ulp) / step).min(0.125);

    // Every Kuhn edge has a component-wise smaller endpoint and one of
    // seven positive direction masks. Only the current and next XY planes
    // can be touched again, independent of depth or triangle count.
    let plane = gx * gy;
    let empty = [u32::MAX; 7];
    let mut cache = vec![empty; 2 * plane];
    let mut mesh = Mesh::new();
    let offsets = CORNER_OFF.map(|[x, y, z]| x + y * gx + z * plane);
    for z in 0..gz - 1 {
        let lower = (z & 1) * plane;
        let upper = plane - lower;
        cache[upper..upper + plane].fill(empty);
        for y in 0..gy - 1 {
            for x in 0..gx - 1 {
                let xy = y * gx + x;
                let base = z * plane + xy;
                let cell_vals = offsets.map(|off| values[base + off]);
                if cell_vals.iter().all(|&v| (v < 0.0) == (cell_vals[0] < 0.0)) {
                    continue;
                }
                let corners = CORNER_OFF.map(|[dx, dy, dz]| {
                    origin + Vec3::new((x + dx) as f32, (y + dy) as f32, (z + dz) as f32) * step
                });
                for tet in TETS {
                    let mut inside = [0usize; 4];
                    let mut in_len = 0usize;
                    let mut outside = [0usize; 4];
                    let mut out_len = 0usize;
                    for c in tet {
                        if cell_vals[c] < 0.0 {
                            inside[in_len] = c;
                            in_len += 1;
                        } else {
                            outside[out_len] = c;
                            out_len += 1;
                        }
                    }
                    if in_len == 0 || out_len == 0 {
                        continue;
                    }
                    // Both triangles in the quadrilateral split touch this
                    // crossing edge, so its inside-to-outside direction orients both.
                    let outward_hint = corners[outside[0]] - corners[inside[0]];

                    let mut get_crossing = |i: usize, o: usize| -> u32 {
                        let start = i.min(o);
                        let layer = if start < 4 { lower } else { upper };
                        let slot = &mut cache[layer + xy + offsets[start & 3]][(i ^ o) - 1];
                        if *slot != u32::MAX {
                            return *slot;
                        }
                        let pi = corners[i];
                        let po = corners[o];
                        let inside = -f64::from(cell_vals[i]);
                        let outside = f64::from(cell_vals[o]);
                        let t = ((inside / (inside + outside)) as f32).clamp(margin, 1.0 - margin);
                        let pos = pi.lerp(po, t);
                        let n = (po - pi).normalize_or_zero();
                        *slot = mesh.push_vertex_with_mat(
                            pos.to_array(),
                            n.to_array(),
                            rgb,
                            material_id,
                        );
                        *slot
                    };
                    let a = get_crossing(inside[0], outside[0]);
                    if in_len == 1 {
                        let b = get_crossing(inside[0], outside[1]);
                        let c = get_crossing(inside[0], outside[2]);
                        emit_oriented(&mut mesh, a, b, c, outward_hint);
                    } else if out_len == 1 {
                        let b = get_crossing(inside[1], outside[0]);
                        let c = get_crossing(inside[2], outside[0]);
                        emit_oriented(&mut mesh, a, b, c, outward_hint);
                    } else {
                        let b = get_crossing(inside[0], outside[1]);
                        let c = get_crossing(inside[1], outside[1]);
                        let d = get_crossing(inside[1], outside[0]);
                        emit_oriented(&mut mesh, a, b, c, outward_hint);
                        emit_oriented(&mut mesh, a, c, d, outward_hint);
                    }
                }
            }
        }
    }
    mesh
}
