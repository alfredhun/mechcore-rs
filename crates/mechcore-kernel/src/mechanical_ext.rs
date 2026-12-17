//! Universal all-category industrial primitives (v1.5.7):
//! - `RoundedBox`: chamfered (`segments=1`) or filleted (`segments>=2`) industrial enclosure/block
//! - `HollowBox`: watertight thin-walled shelled enclosure with configurable wall thickness & open face
//! - `InvoluteGear`: analytical standard involute spur gear with center bore
//! - `HelixCoil`: 3D helical spring / thread / heat-exchanger coil swept with Bishop frames

use crate::botanical::build_spline_tube_sweep;
use crate::industrial::build_extrude;
use crate::mesh::Mesh;
use crate::schema::AttachFace;
use glam::Vec3;
use std::f32::consts::{FRAC_PI_4, TAU};

/// Non-uniform 1D samples in `[-half, +half]` concentrating vertices on the `[-half, -inner]`
/// and `[+inner, +half]` fillet arcs with equal angular spacing along the circular fillet.
fn axis_samples(half: f32, r: f32, seg: usize) -> Vec<f32> {
    let inner = (half - r).max(0.0);
    let mut samples = Vec::with_capacity(seg * 2 + 2);
    for k in 0..=seg {
        let t = (k as f32) / (seg as f32);
        let theta = FRAC_PI_4 * (1.0 - t);
        samples.push(-(inner + r * theta.tan()));
    }
    for k in 0..=seg {
        let t = (k as f32) / (seg as f32);
        let theta = FRAC_PI_4 * t;
        samples.push(inner + r * theta.tan());
    }
    samples
}

/// Generates a watertight chamfered/filleted box (`bevel_segments=1` -> 45° chamfer; `>=2` -> smooth fillet).
/// Uses a smooth rounded-box projection onto a non-uniformly subdivided cube grid so every
/// edge and corner is analytically rounded at the exact `fillet_radius` with exact outward normals.
pub fn build_rounded_box(
    size: [f32; 3],
    fillet_radius: f32,
    bevel_segments: u32,
    center: [f32; 3],
    color: [u8; 3],
    material_id: u8,
) -> Mesh {
    let max_r = (size[0].min(size[1]).min(size[2]) * 0.45).max(1e-5);
    let r = fillet_radius.clamp(1e-5_f32.min(max_r), max_r);
    let seg = bevel_segments.clamp(1, 6) as usize;
    let half = Vec3::new(size[0] * 0.5, size[1] * 0.5, size[2] * 0.5);
    let inner = Vec3::new(
        (half.x - r).max(0.0),
        (half.y - r).max(0.0),
        (half.z - r).max(0.0),
    );
    let c = Vec3::from_array(center);

    let xs = axis_samples(half.x, r, seg);
    let ys = axis_samples(half.y, r, seg);
    let zs = axis_samples(half.z, r, seg);
    let steps = seg * 2 + 1;
    let mut mesh = Mesh::new();

    let project_pt = |scaled: Vec3| -> (Vec3, Vec3) {
        let clamped = Vec3::new(
            scaled.x.clamp(-inner.x, inner.x),
            scaled.y.clamp(-inner.y, inner.y),
            scaled.z.clamp(-inner.z, inner.z),
        );
        let delta = scaled - clamped;
        let n = if delta.length_squared() > 1e-8 {
            delta.normalize()
        } else {
            scaled.normalize_or_zero()
        };
        (c + clamped + n * r, n)
    };

    // Each face: (fixed_offset, u_axis, v_axis, u_samples, v_samples) with u_axis x v_axis = outward
    let faces: [(Vec3, Vec3, Vec3, &[f32], &[f32]); 6] = [
        (Vec3::new(0.0, 0.0, half.z), Vec3::X, Vec3::Y, &xs, &ys),
        (Vec3::new(0.0, 0.0, -half.z), Vec3::NEG_X, Vec3::Y, &xs, &ys),
        (Vec3::new(half.x, 0.0, 0.0), Vec3::Y, Vec3::Z, &ys, &zs),
        (Vec3::new(-half.x, 0.0, 0.0), Vec3::NEG_Y, Vec3::Z, &ys, &zs),
        (Vec3::new(0.0, half.y, 0.0), Vec3::NEG_X, Vec3::Z, &xs, &zs),
        (Vec3::new(0.0, -half.y, 0.0), Vec3::X, Vec3::Z, &xs, &zs),
    ];

    for (face_off, u_axis, v_axis, u_grid, v_grid) in faces {
        let base = mesh.vertex_count() as u32;
        let row_len = (steps + 1) as u32;
        for &v in v_grid {
            for &u in u_grid {
                let cube_p = face_off + u_axis * u + v_axis * v;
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

/// Generates a single watertight thin-walled hollow industrial enclosure
/// (stitched outer + inner shell with 4 mitered rim quads around `open_face`).
pub fn build_hollow_box(
    size: [f32; 3],
    wall_thickness: f32,
    open_face: AttachFace,
    center: [f32; 3],
    color: [u8; 3],
    material_id: u8,
) -> Mesh {
    let [sx, sy, sz] = size;
    let max_t = (sx.min(sy).min(sz) * 0.45).max(1e-5);
    let t = wall_thickness.clamp(1e-5_f32.min(max_t), max_t);
    let c = Vec3::from_array(center);

    // Local right-handed orthonormal frame (u_ax, v_ax, w_ax) where +w_ax is the open face normal
    let (u_ax, v_ax, w_ax, su, sv, sw) = match open_face {
        AttachFace::Top | AttachFace::Center => (Vec3::X, Vec3::Y, Vec3::Z, sx, sy, sz),
        AttachFace::Bottom => (Vec3::X, Vec3::NEG_Y, Vec3::NEG_Z, sx, sy, sz),
        AttachFace::Right => (Vec3::Y, Vec3::Z, Vec3::X, sy, sz, sx),
        AttachFace::Left => (Vec3::NEG_Y, Vec3::Z, Vec3::NEG_X, sy, sz, sx),
        AttachFace::Back => (Vec3::NEG_X, Vec3::Z, Vec3::Y, sx, sz, sy),
        AttachFace::Front => (Vec3::X, Vec3::Z, Vec3::NEG_Y, sx, sz, sy),
    };

    let hu = su * 0.5;
    let hv = sv * 0.5;
    let hw = sw * 0.5;
    let iu = (hu - t).max(1e-3);
    let iv = (hv - t).max(1e-3);
    let iw0 = (-hw + t).min(hw - 1e-3);
    let iw1 = hw;

    let pt = |u: f32, v: f32, w: f32| -> [f32; 3] { (c + u_ax * u + v_ax * v + w_ax * w).to_array() };

    let mut mesh = Mesh::with_capacity(14 * 4, 14 * 6);
    let mut push_quad = |p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3], normal: Vec3| {
        let n = normal.to_array();
        let a = mesh.push_vertex_with_mat(p0, n, color, material_id);
        let b = mesh.push_vertex_with_mat(p1, n, color, material_id);
        let c_idx = mesh.push_vertex_with_mat(p2, n, color, material_id);
        let d = mesh.push_vertex_with_mat(p3, n, color, material_id);
        mesh.push_triangle(a, b, c_idx);
        mesh.push_triangle(a, c_idx, d);
    };

    // Outer 8 corners
    let ob0 = pt(-hu, -hv, -hw);
    let ob1 = pt(hu, -hv, -hw);
    let ob2 = pt(hu, hv, -hw);
    let ob3 = pt(-hu, hv, -hw);
    let ot0 = pt(-hu, -hv, hw);
    let ot1 = pt(hu, -hv, hw);
    let ot2 = pt(hu, hv, hw);
    let ot3 = pt(-hu, hv, hw);

    // Inner cavity 8 corners
    let ib0 = pt(-iu, -iv, iw0);
    let ib1 = pt(iu, -iv, iw0);
    let ib2 = pt(iu, iv, iw0);
    let ib3 = pt(-iu, iv, iw0);
    let it0 = pt(-iu, -iv, iw1);
    let it1 = pt(iu, -iv, iw1);
    let it2 = pt(iu, iv, iw1);
    let it3 = pt(-iu, iv, iw1);

    // 5 Outer walls
    push_quad(ob0, ob3, ob2, ob1, -w_ax); // outer bottom (-W)
    push_quad(ob1, ob2, ot2, ot1, u_ax);  // outer +U
    push_quad(ob3, ob0, ot0, ot3, -u_ax); // outer -U
    push_quad(ob2, ob3, ot3, ot2, v_ax);  // outer +V
    push_quad(ob0, ob1, ot1, ot0, -v_ax); // outer -V

    // 5 Inner cavity walls (normals facing into cavity)
    push_quad(ib0, ib1, ib2, ib3, w_ax);  // inner floor (+W)
    push_quad(ib2, ib1, it1, it2, -u_ax); // inner +U wall
    push_quad(ib0, ib3, it3, it0, u_ax);  // inner -U wall
    push_quad(ib3, ib2, it2, it3, -v_ax); // inner +V wall
    push_quad(ib1, ib0, it0, it1, v_ax);  // inner -V wall

    // 4 Rim quads around open_face (+W), watertight with zero T-junctions
    push_quad(ot0, ot1, it1, it0, w_ax); // -V rim
    push_quad(ot1, ot2, it2, it1, w_ax); // +U rim
    push_quad(ot2, ot3, it3, it2, w_ax); // +V rim
    push_quad(ot3, ot0, it0, it3, w_ax); // -U rim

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
    let m = module.max(1e-3);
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
    let base_half_ang = half_tooth_ang + inv_alpha;
    let root_half_ang = base_half_ang.min(tooth_pitch_ang * 0.45);
    let max_off = (base_half_ang - 1e-4).max(0.0);

    let flank_steps: usize = 4;
    let flank_start_r = base_r.max(root_r);
    let has_root_step = root_r < flank_start_r - 1e-4;
    let pts_per_tooth = flank_steps * 2 + if has_root_step { 2 } else { 0 };

    let involute_angle = |r: f32| -> f32 {
        if r <= base_r {
            0.0
        } else {
            let phi = (base_r / r).clamp(-1.0, 1.0).acos();
            (phi.tan() - phi).min(max_off)
        }
    };

    // Build accurate 2D involute gear perimeter with `flank_steps = 4` true involute points per flank
    let mut poly: Vec<[f32; 2]> = Vec::with_capacity(z * pts_per_tooth);
    for i in 0..z {
        let base_ang = (i as f32) * tooth_pitch_ang;

        if has_root_step {
            let a_root_l = base_ang - root_half_ang;
            poly.push([root_r * a_root_l.cos(), root_r * a_root_l.sin()]);
        }

        // Left flank: ascending from flank_start_r to outer_r
        for k in 0..flank_steps {
            let frac = (k as f32) / ((flank_steps - 1) as f32);
            let r = flank_start_r + (outer_r - flank_start_r) * frac;
            let off = involute_angle(r);
            let ang = base_ang - (base_half_ang - off);
            poly.push([r * ang.cos(), r * ang.sin()]);
        }

        // Right flank: descending from outer_r to flank_start_r
        for k in (0..flank_steps).rev() {
            let frac = (k as f32) / ((flank_steps - 1) as f32);
            let r = flank_start_r + (outer_r - flank_start_r) * frac;
            let off = involute_angle(r);
            let ang = base_ang + (base_half_ang - off);
            poly.push([r * ang.cos(), r * ang.sin()]);
        }

        if has_root_step {
            let a_root_r = base_ang + root_half_ang;
            poly.push([root_r * a_root_r.cos(), root_r * a_root_r.sin()]);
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
