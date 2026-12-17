//! Opt-in zero-dependency UV coordinate generation for external renderers (Blender, Three.js,
//! Unreal, Substance) while keeping MechCore-RS's core `Mesh` strictly zero-UV by default.
//!
//! - `UvMode::Box`: Uniform texel-density 6-face normal-dominant projection packed into a
//!   3x2 atlas with 2% gutter padding (zero stretching, zero face overlap, ideal for hard-surface CAD).
//! - `UvMode::Cylindrical`: Seam-safe radial + axial projection around the vertical axis
//!   (automatically fixes triangles straddling the +-pi seam).

use glam::Vec3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UvMode {
    Box,
    Cylindrical,
}

impl UvMode {
    pub fn parse(raw: &str) -> Result<Option<Self>, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "none" | "off" | "false" => Ok(None),
            "box" | "triplanar" | "atlas" => Ok(Some(Self::Box)),
            "cylindrical" | "cyl" | "cylinder" => Ok(Some(Self::Cylindrical)),
            other => Err(format!(
                "unknown uv_mode '{other}' (expected none|box|cylindrical)"
            )),
        }
    }
}

/// Computes per-vertex `[u, v]` coordinates (in `[0.0, 1.0]`) for an expanded triangle list
/// where `indices` are sequential triples `[3*t, 3*t+1, 3*t+2]`.
///
/// `vertical_axis` specifies which coordinate is vertical (`1` for glTF Y-up, `2` for CAD Z-up).
pub fn compute_triangle_uvs(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    indices: &[u32],
    mode: UvMode,
    vertical_axis: usize,
) -> Vec<[f32; 2]> {
    let mut uvs = vec![[0.0f32, 0.0f32]; positions.len()];
    if positions.is_empty() || indices.len() < 3 {
        return uvs;
    }

    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    for p in positions {
        for k in 0..3 {
            bmin[k] = bmin[k].min(p[k]);
            bmax[k] = bmax[k].max(p[k]);
        }
    }
    let extent = [
        (bmax[0] - bmin[0]).max(1e-6),
        (bmax[1] - bmin[1]).max(1e-6),
        (bmax[2] - bmin[2]).max(1e-6),
    ];
    let max_span = extent[0].max(extent[1]).max(extent[2]).max(1e-6);

    match mode {
        UvMode::Box => {
            // 3x2 atlas layout with 2% padding per cell to prevent mipmap bleeding
            const PAD: f32 = 0.02;
            const CELL_W: f32 = 1.0 / 3.0;
            const CELL_H: f32 = 1.0 / 2.0;
            let usable_w = CELL_W * (1.0 - 2.0 * PAD);
            let usable_h = CELL_H * (1.0 - 2.0 * PAD);

            for tri in indices.chunks_exact(3) {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
                    continue;
                }
                let p0 = Vec3::from_array(positions[i0]);
                let p1 = Vec3::from_array(positions[i1]);
                let p2 = Vec3::from_array(positions[i2]);
                let fnrm = (p1 - p0).cross(p2 - p0);
                let n = if fnrm.length_squared() > 1e-12 {
                    fnrm.normalize()
                } else {
                    Vec3::from_array(normals.get(i0).copied().unwrap_or([0.0, 1.0, 0.0]))
                };
                let ax = n.x.abs();
                let ay = n.y.abs();
                let az = n.z.abs();

                // Assign face slot 0..5: +X(0), -X(1), +Y(2), -Y(3), +Z(4), -Z(5)
                let slot = if ax >= ay && ax >= az {
                    if n.x >= 0.0 { 0 } else { 1 }
                } else if ay >= ax && ay >= az {
                    if n.y >= 0.0 { 2 } else { 3 }
                } else if n.z >= 0.0 {
                    4
                } else {
                    5
                };
                let col = (slot % 3) as f32;
                let row = (slot / 3) as f32;
                let u_off = col * CELL_W + CELL_W * PAD;
                let v_off = row * CELL_H + CELL_H * PAD;

                for idx in [i0, i1, i2] {
                    let p = positions[idx];
                    // Uniform physical texel density using `max_span` across all 6 faces
                    let (lu, lv) = match slot {
                        0 | 1 => ((p[2] - bmin[2]) / max_span, (p[1] - bmin[1]) / max_span),
                        2 | 3 => ((p[0] - bmin[0]) / max_span, (p[2] - bmin[2]) / max_span),
                        _ => ((p[0] - bmin[0]) / max_span, (p[1] - bmin[1]) / max_span),
                    };
                    uvs[idx] = [
                        (u_off + lu.clamp(0.0, 1.0) * usable_w).clamp(0.0, 1.0),
                        (v_off + lv.clamp(0.0, 1.0) * usable_h).clamp(0.0, 1.0),
                    ];
                }
            }
        }
        UvMode::Cylindrical => {
            let v_ax = vertical_axis.min(2);
            let (a0, a1) = match v_ax {
                0 => (1, 2),
                1 => (0, 2),
                _ => (0, 1),
            };
            let cx = 0.5 * (bmin[a0] + bmax[a0]);
            let cy = 0.5 * (bmin[a1] + bmax[a1]);
            let h_span = extent[v_ax].max(1e-6);

            for tri in indices.chunks_exact(3) {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
                    continue;
                }
                let mut tu = [0.0f32; 3];
                let mut tv = [0.0f32; 3];
                let mut is_pole = [false; 3];
                for (k, &idx) in [i0, i1, i2].iter().enumerate() {
                    let p = positions[idx];
                    let dx = p[a0] - cx;
                    let dy = p[a1] - cy;
                    if dx * dx + dy * dy < 1e-8 {
                        is_pole[k] = true;
                    } else {
                        let ang = dy.atan2(dx); // [-pi, pi]
                        tu[k] = ang / std::f32::consts::TAU + 0.5;
                    }
                    tv[k] = ((p[v_ax] - bmin[v_ax]) / h_span).clamp(0.0, 1.0);
                }
                // Unwrap seam across non-pole vertices first
                let mut u_min = f32::INFINITY;
                let mut u_max = f32::NEG_INFINITY;
                for k in 0..3 {
                    if !is_pole[k] {
                        u_min = u_min.min(tu[k]);
                        u_max = u_max.max(tu[k]);
                    }
                }
                if u_max - u_min > 0.5 {
                    for k in 0..3 {
                        if !is_pole[k] && tu[k] < 0.5 {
                            tu[k] += 1.0;
                        }
                    }
                }
                // Assign pole vertices the average u of the non-pole rim vertices
                let mut sum_u = 0.0f32;
                let mut cnt_u = 0usize;
                for k in 0..3 {
                    if !is_pole[k] {
                        sum_u += tu[k];
                        cnt_u += 1;
                    }
                }
                let pole_u = if cnt_u > 0 { sum_u / (cnt_u as f32) } else { 0.5 };
                for k in 0..3 {
                    if is_pole[k] {
                        tu[k] = pole_u;
                    }
                }
                uvs[i0] = [tu[0], tv[0]];
                uvs[i1] = [tu[1], tv[1]];
                uvs[i2] = [tu[2], tv[2]];
            }
        }
    }

    uvs
}
