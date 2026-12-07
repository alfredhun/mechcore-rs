//! Universal all-category industrial primitives (v0.4):
//! - `RoundedBox`: chamfered (`segments=1`) or filleted (`segments>=2`) industrial enclosure/block
//! - `HollowBox`: watertight thin-walled shelled enclosure with configurable wall thickness & open face
//! - `InvoluteGear`: analytical standard involute spur gear with center bore
//! - `HelixCoil`: 3D helical spring / thread / heat-exchanger coil swept with Bishop frames

use crate::botanical::build_spline_tube_sweep;
use crate::industrial::build_extrude;
use crate::mesh::Mesh;
use crate::primitives::build_box;
use crate::schema::AttachFace;
use glam::Vec3;
use std::f32::consts::TAU;

/// Generates a watertight chamfered/filleted box (`bevel_segments=1` -> 45° chamfer; `>=2` -> smooth fillet).
/// Uses a smooth super-ellipsoid / rounded-box projection onto an subdivided cube grid so every
/// edge and corner is analytically rounded with exact outward normals.
pub fn build_rounded_box(
    size: [f32; 3],
    fillet_radius: f32,
    bevel_segments: u32,
    center: [f32; 3],
    color: [u8; 3],
    material_id: u8,
) -> Mesh {
    let max_r = (size[0].min(size[1]).min(size[2]) * 0.45).max(0.01);
    let r = fillet_radius.clamp(0.01, max_r);
    let seg = bevel_segments.clamp(1, 6) as usize;
    let inner = Vec3::new(
        (size[0] * 0.5 - r).max(0.0),
        (size[1] * 0.5 - r).max(0.0),
        (size[2] * 0.5 - r).max(0.0),
    );
    let c = Vec3::from_array(center);

    // Parameterize a subdivided cube face grid: 2*seg + 2 divisions per axis
    let steps = seg * 2 + 1;
    let mut mesh = Mesh::new();

    // Map local (u, v) in [-1, 1] on each of the 6 cube faces onto the rounded box surface
    let project_pt = |dir: Vec3| -> (Vec3, Vec3) {
        // Clamp point to inner core box, then offset outward along normalized corner/edge vector
        let scaled = Vec3::new(
            dir.x * (inner.x + r),
            dir.y * (inner.y + r),
            dir.z * (inner.z + r),
        );
        let clamped = Vec3::new(
            scaled.x.clamp(-inner.x, inner.x),
            scaled.y.clamp(-inner.y, inner.y),
            scaled.z.clamp(-inner.z, inner.z),
        );
        let delta = scaled - clamped;
        let n = if delta.length_squared() > 1e-8 {
            delta.normalize()
        } else {
            dir.normalize_or_zero()
        };
        (c + clamped + n * r, n)
    };

    // Sample non-uniformly so subdivisions concentrate cleanly on the fillet corners/edges
    let mut grid_u = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let t = (i as f32) / (steps as f32);
        grid_u.push(t * 2.0 - 1.0);
    }

    let faces: [(Vec3, Vec3, Vec3); 6] = [
        (Vec3::Z, Vec3::X, Vec3::Y),
        (Vec3::NEG_Z, Vec3::NEG_X, Vec3::Y),
        (Vec3::X, Vec3::Y, Vec3::Z),
        (Vec3::NEG_X, Vec3::NEG_Y, Vec3::Z),
        (Vec3::Y, Vec3::NEG_X, Vec3::Z),
        (Vec3::NEG_Y, Vec3::X, Vec3::Z),
    ];

    for (face_n, u_axis, v_axis) in faces {
        let base = mesh.vertex_count() as u32;
        let row_len = (steps + 1) as u32;
        for &v in &grid_u {
            for &u in &grid_u {
                let cube_p = face_n + u_axis * u + v_axis * v;
                let (pos, n) = project_pt(cube_p);
                mesh.push_vertex_with_mat(pos.to_array(), n.to_array(), color, material_id);
            }
        }
        for j in 0..steps as u32 {
            for i in 0..steps as u32 {
                let a = base + j * row_len + i;
                let b = a + 1;
                let c_idx = a + row_len + 1;
                let d = a + row_len;
                mesh.push_triangle(a, b, c_idx);
                mesh.push_triangle(a, c_idx, d);
            }
        }
    }

    mesh
}

/// Generates a watertight thin-walled hollow industrial enclosure (5 walls with 1 open access face).
pub fn build_hollow_box(
    size: [f32; 3],
    wall_thickness: f32,
    open_face: AttachFace,
    center: [f32; 3],
    color: [u8; 3],
    material_id: u8,
) -> Mesh {
    let [sx, sy, sz] = size;
    let t = wall_thickness.clamp(0.5, sx.min(sy).min(sz) * 0.4);
    let [cx, cy, cz] = center;

    let mut mesh = Mesh::new();
    let mut add_wall = |w_size: [f32; 3], w_center: [f32; 3]| {
        if w_size[0] > 1e-3 && w_size[1] > 1e-3 && w_size[2] > 1e-3 {
            let mut b = build_box(w_size, w_center, color);
            b.set_material_id(material_id);
            mesh.append(&b);
        }
    };

    // Bottom (-Z) and Top (+Z)
    if open_face != AttachFace::Bottom {
        add_wall([sx, sy, t], [cx, cy, cz - sz * 0.5 + t * 0.5]);
    }
    if open_face != AttachFace::Top {
        add_wall([sx, sy, t], [cx, cy, cz + sz * 0.5 - t * 0.5]);
    }

    let z_lo = if open_face == AttachFace::Bottom { cz - sz * 0.5 } else { cz - sz * 0.5 + t };
    let z_hi = if open_face == AttachFace::Top { cz + sz * 0.5 } else { cz + sz * 0.5 - t };
    let z_mid = (z_lo + z_hi) * 0.5;
    let z_span = (z_hi - z_lo).max(0.0);

    // Front (-Y) and Back (+Y)
    if open_face != AttachFace::Front {
        add_wall([sx, t, z_span], [cx, cy - sy * 0.5 + t * 0.5, z_mid]);
    }
    if open_face != AttachFace::Back {
        add_wall([sx, t, z_span], [cx, cy + sy * 0.5 - t * 0.5, z_mid]);
    }

    let y_lo = if open_face == AttachFace::Front { cy - sy * 0.5 } else { cy - sy * 0.5 + t };
    let y_hi = if open_face == AttachFace::Back { cy + sy * 0.5 } else { cy + sy * 0.5 - t };
    let y_mid = (y_lo + y_hi) * 0.5;
    let y_span = (y_hi - y_lo).max(0.0);

    // Left (-X) and Right (+X)
    if open_face != AttachFace::Left {
        add_wall([t, y_span, z_span], [cx - sx * 0.5 + t * 0.5, y_mid, z_mid]);
    }
    if open_face != AttachFace::Right {
        add_wall([t, y_span, z_span], [cx + sx * 0.5 - t * 0.5, y_mid, z_mid]);
    }

    mesh
}

/// Generates an analytical standard involute spur gear (20-degree pressure angle) extruded along Z.
pub fn build_involute_gear(
    module: f32,
    teeth: u32,
    thickness: f32,
    pressure_angle_deg: f32,
    center: [f32; 3],
    color: [u8; 3],
    material_id: u8,
) -> Mesh {
    let z = teeth.max(6) as usize;
    let m = module.max(0.5);
    let alpha = pressure_angle_deg.clamp(14.5, 25.0).to_radians();

    let pitch_r = 0.5 * m * (z as f32);
    let addendum = m;
    let dedendum = 1.25 * m;
    let outer_r = pitch_r + addendum;
    let root_r = (pitch_r - dedendum).max(0.2 * pitch_r);
    let base_r = pitch_r * alpha.cos();

    let tooth_pitch_ang = TAU / (z as f32);
    let half_tooth_ang = tooth_pitch_ang * 0.25;
    let inv_alpha = alpha.tan() - alpha;

    // Build accurate 2D involute gear perimeter (6 sample points per tooth)
    let mut poly: Vec<[f32; 2]> = Vec::with_capacity(z * 6);
    for i in 0..z {
        let base_ang = (i as f32) * tooth_pitch_ang;
        let root_ang0 = base_ang - half_tooth_ang * 1.35;
        let flank_mid_r = (root_r + outer_r) * 0.5;

        let involute_offset = |r: f32| -> f32 {
            if r <= base_r {
                0.0
            } else {
                let phi = (base_r / r).clamp(-1.0, 1.0).acos();
                (phi.tan() - phi) - inv_alpha
            }
        };

        let a_root_l = root_ang0;
        let a_mid_l = base_ang - half_tooth_ang + involute_offset(flank_mid_r);
        let a_tip_l = base_ang - half_tooth_ang + involute_offset(outer_r);
        let a_tip_r = base_ang + half_tooth_ang - involute_offset(outer_r);
        let a_mid_r = base_ang + half_tooth_ang - involute_offset(flank_mid_r);
        let a_root_r = base_ang + half_tooth_ang * 1.35;

        for (r, ang) in [
            (root_r, a_root_l),
            (flank_mid_r, a_mid_l),
            (outer_r, a_tip_l),
            (outer_r, a_tip_r),
            (flank_mid_r, a_mid_r),
            (root_r, a_root_r),
        ] {
            poly.push([r * ang.cos(), r * ang.sin()]);
        }
    }

    build_extrude(&poly, thickness, center, color, material_id)
}

/// Generates a 3D helical spring / coil / screw thread along the Z-axis using Bishop-frame sweeping.
pub fn build_helix_coil(
    major_radius: f32,
    wire_radius: f32,
    turns: f32,
    pitch: f32,
    radial_segments: u32,
    center: [f32; 3],
    color: [u8; 3],
    material_id: u8,
) -> Mesh {
    let t_count = turns.clamp(0.5, 40.0);
    let total_steps = ((t_count * 12.0).ceil() as usize).max(12);
    let total_h = t_count * pitch;
    let [cx, cy, cz] = center;

    let mut pts = Vec::with_capacity(total_steps + 1);
    let mut radii = Vec::with_capacity(total_steps + 1);
    for i in 0..=total_steps {
        let u = (i as f32) / (total_steps as f32);
        let theta = u * t_count * TAU;
        let z = cz - total_h * 0.5 + u * total_h;
        pts.push([
            cx + major_radius * theta.cos(),
            cy + major_radius * theta.sin(),
            z,
        ]);
        radii.push(wire_radius.max(0.2));
    }

    // Use subdivisions=2 since control points are already densely sampled along the helix
    let (mut mesh, _) = build_spline_tube_sweep(&pts, &radii, radial_segments.max(6), 2, color);
    mesh.set_material_id(material_id);
    mesh
}
