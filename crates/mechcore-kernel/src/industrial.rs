//! Industrial-grade procedural geometry operators (v0.3):
//! - Multi-section `Loft` (NASA OpenVSP-style Super-Ellipse & NACA 4-digit analytical airfoils)
//! - 2D profile `Revolve` (tires, rims, jet engine nacelles, pressure vessels)
//! - 2D polygon `Extrude` (brackets, spoilers, chassis ribs, profiles)
//! - `Mirror`, `LinearArray`, and `PolarArray` (symmetric vehicle/aircraft & turbine/wheel patterns)
//! - Zero-texture multi-material ID mapping (Clearcoat, Glass, Rubber, Chrome, Aluminum, Emissive)

use crate::mesh::Mesh;
use crate::schema::{Axis3, LoftSection, MirrorPlane};
use glam::{Mat3, Quat, Vec3};
use std::f32::consts::{PI, TAU};

/// Maps a semantic material preset name to its compact 1-byte procedural `material_id`.
pub fn material_id_from_name(name: &str) -> u8 {
    match name {
        "brushed_steel" | "stainless_steel" | "steel" => 0,
        "car_paint" | "car_paint_clearcoat" | "clearcoat" => 1,
        "tinted_glass" | "glass" | "cockpit_glass" => 2,
        "matte_rubber" | "rubber" | "tire" => 3,
        "anodized_aluminum" | "aluminum" | "aircraft_skin" => 4,
        "chrome" | "polished_chrome" => 5,
        "dark_carbon" | "carbon" | "cfrp" => 6,
        "emissive_led" | "led" | "headlight" | "taillight" => 7,
        "copper" | "pure_copper" | "busbar" => 8,
        "brass" | "bronze" => 9,
        "titanium" | "ti_alloy" | "titanium_ti6al4v" => 10,
        "abs_plastic" | "plastic" | "polymer" | "nylon" => 11,
        "cast_iron" | "dark_steel" | "iron" => 12,
        "ceramic" | "ceramic_pot" | "porcelain" | "terracotta" | "insulator" => 13,
        "pcb_green" | "pcb" | "fr4" => 14,
        "safety_yellow" | "machinery_yellow" | "industrial_yellow" => 15,
        "wood_bark" | "wood" | "bonsai_organic" | "oak" | "walnut" | "pine" | "timber" | "hardwood" => 16,
        "foliage_leaf" | "leaf" | "foliage" => 17,
        "pu_foam" | "foam" | "polyurethane_foam" | "insulation_foam" => 18,
        _ => 0,
    }
}

/// Default RGB base color for all 16 procedural industrial materials when op color is omitted.
pub fn default_color_for_material(mat_id: u8) -> [u8; 3] {
    match mat_id {
        0 => [186, 192, 198],  // brushed_steel
        1 => [32, 92, 178],    // car_paint_clearcoat
        2 => [24, 34, 46],     // tinted_glass
        3 => [36, 38, 42],     // matte_rubber
        4 => [214, 220, 226],  // anodized_aluminum
        5 => [232, 236, 240],  // chrome
        6 => [50, 54, 60],     // dark_carbon
        7 => [255, 242, 210],  // emissive_led
        8 => [206, 118, 76],   // copper
        9 => [212, 178, 88],   // brass
        10 => [164, 162, 156], // titanium
        11 => [216, 220, 224], // abs_plastic
        12 => [74, 78, 84],    // cast_iron
        13 => [242, 240, 234], // ceramic
        14 => [32, 118, 64],   // pcb_green
        15 => [242, 190, 24],  // safety_yellow
        16 => [110, 82, 58],   // wood_bark / hardwood
        17 => [64, 138, 56],   // foliage_leaf
        18 => [244, 238, 214], // pu_foam
        _ => [186, 192, 198],
    }
}

#[inline]
fn signed_pow(v: f32, p: f32) -> f32 {
    v.signum() * v.abs().powf(p)
}

/// Evaluates a single `LoftSection` into an ordered closed ring of `samples` 3D points.
fn sample_loft_section(section: &LoftSection, samples: usize) -> Vec<Vec3> {
    let n = samples.max(6);
    match section {
        LoftSection::SuperEllipse {
            center,
            rx,
            ry,
            exponent,
            axis,
        } => {
            let c = Vec3::from_array(*center);
            let exp = (2.0 / exponent.clamp(0.4, 16.0)).clamp(0.12, 5.0);
            let mut ring = Vec::with_capacity(n);
            for i in 0..n {
                let theta = TAU * (i as f32) / (n as f32);
                let u = rx * signed_pow(theta.cos(), exp);
                let v = ry * signed_pow(theta.sin(), exp);
                let p = match axis {
                    // Section lies in YZ plane (normal along +X, e.g. fuselage/car body along X)
                    Axis3::X => Vec3::new(c.x, c.y + u, c.z + v),
                    // Section lies in XZ plane (normal along +Y)
                    Axis3::Y => Vec3::new(c.x + u, c.y, c.z + v),
                    // Section lies in XY plane (normal along +Z)
                    Axis3::Z => Vec3::new(c.x + u, c.y + v, c.z),
                };
                ring.push(p);
            }
            ring
        }
        LoftSection::NacaAirfoil {
            origin,
            chord,
            thickness_pct,
            camber_pct,
            camber_pos_pct,
            twist_deg,
            span_axis,
        } => {
            // Exact analytical NASA NACA 4-digit airfoil ring (trailing edge -> upper -> leading -> lower)
            let orig = Vec3::from_array(*origin);
            let t = (thickness_pct / 100.0).clamp(0.02, 0.40);
            let m = (camber_pct / 100.0).clamp(0.0, 0.12);
            let p_pos = (camber_pos_pct / 100.0).clamp(0.1, 0.9);
            let twist = twist_deg.to_radians();
            let (sin_tw, cos_tw) = twist.sin_cos();

            let mut ring = Vec::with_capacity(n);
            for i in 0..n {
                // Cosine spacing around perimeter for high resolution at leading & trailing edges
                let beta = TAU * (i as f32) / (n as f32);
                let x = 0.5 * (1.0 + beta.cos()); // 1.0 -> 0.0 -> 1.0
                let is_upper = beta <= PI;

                // NACA thickness distribution (closed trailing edge coefficient -0.1036)
                let yt = 5.0
                    * t
                    * (0.2969 * x.sqrt()
                        - 0.1260 * x
                        - 0.3516 * x * x
                        + 0.2843 * x * x * x
                        - 0.1036 * x * x * x * x);

                let yc = if m < 1e-5 {
                    0.0
                } else if x < p_pos {
                    (m / (p_pos * p_pos)) * (2.0 * p_pos * x - x * x)
                } else {
                    (m / ((1.0 - p_pos) * (1.0 - p_pos)))
                        * ((1.0 - 2.0 * p_pos) + 2.0 * p_pos * x - x * x)
                };

                let lx = (x - 0.25) * chord; // pitch around quarter-chord
                let lz = (if is_upper { yc + yt } else { yc - yt }) * chord;

                let rx = lx * cos_tw + lz * sin_tw;
                let rz = -lx * sin_tw + lz * cos_tw;

                let pt = match span_axis {
                    // Standard wing spanning along Y (chord along X, thickness along Z)
                    Axis3::Y => Vec3::new(orig.x + rx, orig.y, orig.z + rz),
                    // Vertical tail fin spanning along Z (chord along X, thickness along Y)
                    Axis3::Z => Vec3::new(orig.x + rx, orig.y + rz, orig.z),
                    // Span along X (chord along Y, thickness along Z)
                    Axis3::X => Vec3::new(orig.x, orig.y + rx, orig.z + rz),
                };
                ring.push(pt);
            }
            ring
        }
        LoftSection::Polygon { points } => {
            if points.is_empty() {
                return vec![Vec3::ZERO; n];
            }
            let src: Vec<Vec3> = points.iter().map(|&p| Vec3::from_array(p)).collect();
            let m = src.len();
            if m == n {
                return src;
            }
            // Uniform arc-parameter resampling to `n` points
            let mut ring = Vec::with_capacity(n);
            for i in 0..n {
                let f = (i as f32) * (m as f32) / (n as f32);
                let idx0 = (f.floor() as usize) % m;
                let idx1 = (idx0 + 1) % m;
                let frac = f - f.floor();
                ring.push(src[idx0].lerp(src[idx1], frac));
            }
            ring
        }
    }
}

/// Recomputes smooth area-weighted vertex normals for a mesh in place.
fn recompute_smooth_normals(mesh: &mut Mesh) {
    let mut accum = vec![Vec3::ZERO; mesh.vertex_count()];
    for tri in mesh.indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let p0 = Vec3::from_array(mesh.positions[a]);
        let p1 = Vec3::from_array(mesh.positions[b]);
        let p2 = Vec3::from_array(mesh.positions[c]);
        let fn_v = (p1 - p0).cross(p2 - p0);
        accum[a] += fn_v;
        accum[b] += fn_v;
        accum[c] += fn_v;
    }
    for (i, n) in accum.into_iter().enumerate() {
        let u = n.normalize_or_zero();
        mesh.normals[i] = if u.length_squared() > 1e-6 {
            u.to_array()
        } else {
            [0.0, 0.0, 1.0]
        };
    }
}

/// Builds a watertight multi-section lofted solid (fuselage, wing, car body, duct).
pub fn build_loft(
    sections: &[LoftSection],
    radial_segments: u32,
    closed_caps: bool,
    color: [u8; 3],
    material_id: u8,
) -> Mesh {
    let n_sec = sections.len();
    let rad = radial_segments.max(6) as usize;
    if n_sec < 2 {
        return Mesh::new();
    }

    let rings: Vec<Vec<Vec3>> = sections
        .iter()
        .map(|s| sample_loft_section(s, rad))
        .collect();

    let mut mesh = Mesh::with_capacity(n_sec * rad + 2, (n_sec - 1) * rad * 6 + rad * 6);
    for ring in &rings {
        for &p in ring {
            mesh.push_vertex_with_mat(p.to_array(), [0.0, 0.0, 1.0], color, material_id);
        }
    }

    // Check overall orientation so outward normals point away from the loft centerline
    let c0: Vec3 = rings[0].iter().copied().sum::<Vec3>() / (rad as f32);
    let c1: Vec3 = rings[1].iter().copied().sum::<Vec3>() / (rad as f32);
    let spine = c1 - c0;
    let r_vec0 = rings[0][0] - c0;
    let r_vec1 = rings[0][1] - c0;
    let flip_winding = r_vec0.cross(r_vec1).dot(spine) < 0.0;

    for s in 0..(n_sec - 1) {
        let b0 = (s * rad) as u32;
        let b1 = ((s + 1) * rad) as u32;
        for j in 0..rad {
            let next = (j + 1) % rad;
            let a = b0 + j as u32;
            let b = b0 + next as u32;
            let c = b1 + next as u32;
            let d = b1 + j as u32;
            if flip_winding {
                mesh.push_triangle(a, c, b);
                mesh.push_triangle(a, d, c);
            } else {
                mesh.push_triangle(a, b, c);
                mesh.push_triangle(a, c, d);
            }
        }
    }

    recompute_smooth_normals(&mut mesh);

    if closed_caps {
        // Start cap (flat normal)
        let first_c: Vec3 = rings[0].iter().copied().sum::<Vec3>() / (rad as f32);
        let cap_n0 = (-spine).normalize_or_zero();
        let cap0_center = mesh.push_vertex_with_mat(
            first_c.to_array(),
            cap_n0.to_array(),
            color,
            material_id,
        );
        let cap0_ring = mesh.vertex_count() as u32;
        for &p in &rings[0] {
            mesh.push_vertex_with_mat(p.to_array(), cap_n0.to_array(), color, material_id);
        }
        for j in 0..rad {
            let next = (j + 1) % rad;
            if flip_winding {
                mesh.push_triangle(cap0_center, cap0_ring + j as u32, cap0_ring + next as u32);
            } else {
                mesh.push_triangle(cap0_center, cap0_ring + next as u32, cap0_ring + j as u32);
            }
        }

        // End cap (flat normal)
        let last_ring = &rings[n_sec - 1];
        let prev_ring = &rings[n_sec - 2];
        let last_c: Vec3 = last_ring.iter().copied().sum::<Vec3>() / (rad as f32);
        let prev_c: Vec3 = prev_ring.iter().copied().sum::<Vec3>() / (rad as f32);
        let cap_n1 = (last_c - prev_c).normalize_or_zero();
        let cap1_center = mesh.push_vertex_with_mat(
            last_c.to_array(),
            cap_n1.to_array(),
            color,
            material_id,
        );
        let cap1_ring = mesh.vertex_count() as u32;
        for &p in last_ring {
            mesh.push_vertex_with_mat(p.to_array(), cap_n1.to_array(), color, material_id);
        }
        for j in 0..rad {
            let next = (j + 1) % rad;
            if flip_winding {
                mesh.push_triangle(cap1_center, cap1_ring + next as u32, cap1_ring + j as u32);
            } else {
                mesh.push_triangle(cap1_center, cap1_ring + j as u32, cap1_ring + next as u32);
            }
        }
    }

    mesh
}

/// Revolves a 2D closed or open profile `[radius, axial]` 360 degrees around `axis`.
pub fn build_revolve(
    profile: &[[f32; 2]],
    segments: u32,
    axis: Axis3,
    center: [f32; 3],
    color: [u8; 3],
    material_id: u8,
) -> Mesh {
    let m = profile.len();
    let seg = segments.max(6) as usize;
    if m < 2 {
        return Mesh::new();
    }
    let c = Vec3::from_array(center);
    let mut mesh = Mesh::with_capacity(m * seg, m * seg * 6);

    for &[r_raw, h] in profile {
        let r = r_raw.max(0.0);
        for j in 0..seg {
            let theta = TAU * (j as f32) / (seg as f32);
            let (s, co) = theta.sin_cos();
            let pos = match axis {
                Axis3::X => [c.x + h, c.y + r * co, c.z + r * s],
                Axis3::Y => [c.x + r * co, c.y + h, c.z + r * s],
                Axis3::Z => [c.x + r * co, c.y + r * s, c.z + h],
            };
            mesh.push_vertex_with_mat(pos, [0.0, 0.0, 1.0], color, material_id);
        }
    }

    // Connect profile loop (automatically closes last point back to first if >= 3 points)
    let edge_count = if m >= 3 { m } else { m - 1 };
    for i in 0..edge_count {
        let next_i = (i + 1) % m;
        let r0 = (i * seg) as u32;
        let r1 = (next_i * seg) as u32;
        for j in 0..seg {
            let next_j = (j + 1) % seg;
            let a = r0 + j as u32;
            let b = r0 + next_j as u32;
            let c_idx = r1 + next_j as u32;
            let d = r1 + j as u32;
            mesh.push_triangle(a, b, c_idx);
            mesh.push_triangle(a, c_idx, d);
        }
    }

    recompute_smooth_normals(&mut mesh);
    mesh
}

/// Pure-Rust Ear-Clipping triangulator for arbitrary simple 2D polygons (convex or concave, CCW).
fn triangulate_ccw_polygon_2d(pts: &[[f32; 2]]) -> Vec<[usize; 3]> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    let cross2 = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| -> f32 {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    let pt_in_tri = |p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]| -> bool {
        let d1 = cross2(a, b, p);
        let d2 = cross2(b, c, p);
        let d3 = cross2(c, a, p);
        d1 >= -1e-6 && d2 >= -1e-6 && d3 >= -1e-6
    };

    let mut rem: Vec<usize> = (0..n).collect();
    let mut tris = Vec::with_capacity(n.saturating_sub(2));
    let mut guard = 0usize;
    let max_iters = n * n + 8;

    while rem.len() > 3 && guard < max_iters {
        guard += 1;
        let m = rem.len();
        let mut clipped = false;
        for i in 0..m {
            let prev = rem[(i + m - 1) % m];
            let curr = rem[i];
            let next = rem[(i + 1) % m];
            if cross2(pts[prev], pts[curr], pts[next]) <= 1e-6 {
                continue;
            }
            let mut has_inside = false;
            for &other in &rem {
                if other == prev || other == curr || other == next {
                    continue;
                }
                if pt_in_tri(pts[other], pts[prev], pts[curr], pts[next]) {
                    has_inside = true;
                    break;
                }
            }
            if !has_inside {
                tris.push([prev, curr, next]);
                rem.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            break;
        }
    }
    if rem.len() == 3 {
        tris.push([rem[0], rem[1], rem[2]]);
    }
    tris
}

/// Extrudes a 2D closed polygon along the Z-axis with crisp side walls and flat top/bottom caps.
pub fn build_extrude(
    polygon: &[[f32; 2]],
    height: f32,
    center: [f32; 3],
    color: [u8; 3],
    material_id: u8,
) -> Mesh {
    let n = polygon.len();
    if n < 3 {
        return Mesh::new();
    }
    let half_h = height * 0.5;
    let [cx, cy, cz] = center;

    // Ensure CCW winding in XY plane via signed shoelace area
    let mut signed_area = 0.0f32;
    for i in 0..n {
        let p0 = polygon[i];
        let p1 = polygon[(i + 1) % n];
        signed_area += p0[0] * p1[1] - p1[0] * p0[1];
    }
    let pts: Vec<[f32; 2]> = if signed_area < 0.0 {
        polygon.iter().copied().rev().collect()
    } else {
        polygon.to_vec()
    };

    let mut mesh = Mesh::with_capacity(n * 6 + 2, n * 12);

    // Side walls (per-edge crisp normals)
    for i in 0..n {
        let p0 = pts[i];
        let p1 = pts[(i + 1) % n];
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let len = (dx * dx + dy * dy).sqrt().max(1e-6);
        let normal = [dy / len, -dx / len, 0.0];
        let v0 = mesh.push_vertex_with_mat([cx + p0[0], cy + p0[1], cz - half_h], normal, color, material_id);
        let v1 = mesh.push_vertex_with_mat([cx + p1[0], cy + p1[1], cz - half_h], normal, color, material_id);
        let v2 = mesh.push_vertex_with_mat([cx + p1[0], cy + p1[1], cz + half_h], normal, color, material_id);
        let v3 = mesh.push_vertex_with_mat([cx + p0[0], cy + p0[1], cz + half_h], normal, color, material_id);
        mesh.push_triangle(v0, v1, v2);
        mesh.push_triangle(v0, v2, v3);
    }

    // Exact Ear-Clipping triangulation for both convex and concave (U/C/L-channel) caps
    let cap_tris = triangulate_ccw_polygon_2d(&pts);

    // Top cap (+Z)
    let top_b = mesh.vertex_count() as u32;
    for p in &pts {
        mesh.push_vertex_with_mat([cx + p[0], cy + p[1], cz + half_h], [0.0, 0.0, 1.0], color, material_id);
    }
    for [a, b, c] in &cap_tris {
        mesh.push_triangle(top_b + *a as u32, top_b + *b as u32, top_b + *c as u32);
    }

    // Bottom cap (-Z, reversed winding)
    let bot_b = mesh.vertex_count() as u32;
    for p in &pts {
        mesh.push_vertex_with_mat([cx + p[0], cy + p[1], cz - half_h], [0.0, 0.0, -1.0], color, material_id);
    }
    for [a, b, c] in &cap_tris {
        mesh.push_triangle(bot_b + *a as u32, bot_b + *c as u32, bot_b + *b as u32);
    }

    mesh
}

/// Mirrors a mesh across the specified coordinate plane, preserving watertightness and outward normals.
pub fn mirror_mesh(src: &Mesh, plane: MirrorPlane) -> Mesh {
    let mut out = src.clone();
    let flip = |v: [f32; 3]| -> [f32; 3] {
        match plane {
            MirrorPlane::YZ => [-v[0], v[1], v[2]],
            MirrorPlane::XZ => [v[0], -v[1], v[2]],
            MirrorPlane::XY => [v[0], v[1], -v[2]],
        }
    };
    for p in &mut out.positions {
        *p = flip(*p);
    }
    for n in &mut out.normals {
        *n = flip(*n);
    }
    // Reverse triangle winding after reflection so front-face orientation stays outward
    for tri in out.indices.chunks_exact_mut(3) {
        tri.swap(1, 2);
    }
    out
}

/// Translates a mesh by `delta`, returning a new copy (used by `LinearArray`).
pub fn translate_mesh(src: &Mesh, delta: [f32; 3]) -> Mesh {
    let mut out = src.clone();
    for p in &mut out.positions {
        p[0] += delta[0];
        p[1] += delta[1];
        p[2] += delta[2];
    }
    out
}

/// Rotates a mesh around `axis` passing through `center` by `angle_rad` (used by `PolarArray`).
pub fn rotate_mesh_around_axis(src: &Mesh, axis: Axis3, center: [f32; 3], angle_rad: f32) -> Mesh {
    let rot = match axis {
        Axis3::X => Mat3::from_rotation_x(angle_rad),
        Axis3::Y => Mat3::from_rotation_y(angle_rad),
        Axis3::Z => Mat3::from_rotation_z(angle_rad),
    };
    let c = Vec3::from_array(center);
    let mut out = src.clone();
    for p in &mut out.positions {
        let rel = Vec3::from_array(*p) - c;
        *p = (rot * rel + c).to_array();
    }
    for n in &mut out.normals {
        *n = (rot * Vec3::from_array(*n)).normalize_or_zero().to_array();
    }
    out
}

/// Sweeps an arbitrary 2D closed polygon (`profile`, convex or concave) along a 3D polyline `path`
/// using rotation-minimizing Bishop parallel transport frames (for bent square tubes, roll cages,
/// curved I-beams, rails, and seals).
pub fn build_profile_sweep(
    profile: &[[f32; 2]],
    path: &[[f32; 3]],
    closed_caps: bool,
    color: [u8; 3],
    material_id: u8,
) -> Mesh {
    let n_prof = profile.len();
    let n_path = path.len();
    if n_prof < 3 || n_path < 2 {
        return Mesh::new();
    }

    // Ensure CCW 2D profile winding
    let mut area = 0.0f32;
    for i in 0..n_prof {
        let a = profile[i];
        let b = profile[(i + 1) % n_prof];
        area += a[0] * b[1] - b[0] * a[1];
    }
    let pts2d: Vec<[f32; 2]> = if area < 0.0 {
        profile.iter().copied().rev().collect()
    } else {
        profile.to_vec()
    };

    let spine: Vec<Vec3> = path.iter().map(|&p| Vec3::from_array(p)).collect();
    let mut tangents = Vec::with_capacity(n_path);
    let mut normals = Vec::with_capacity(n_path);
    let mut binormals = Vec::with_capacity(n_path);

    let mut prev_t = Vec3::Z;
    let mut prev_n = Vec3::X;
    for i in 0..n_path {
        let raw_t = if i == 0 {
            spine[1] - spine[0]
        } else if i + 1 == n_path {
            spine[i] - spine[i - 1]
        } else {
            spine[i + 1] - spine[i - 1]
        };
        let t_dir = if raw_t.length_squared() > 1e-6 {
            raw_t.normalize()
        } else {
            prev_t
        };
        let n_dir = if i == 0 {
            let up = if t_dir.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
            up.cross(t_dir).normalize_or_zero()
        } else {
            let q = Quat::from_rotation_arc(prev_t, t_dir);
            let tr = q * prev_n;
            (tr - t_dir * tr.dot(t_dir)).normalize_or_zero()
        };
        let b_dir = t_dir.cross(n_dir).normalize_or_zero();
        tangents.push(t_dir);
        normals.push(n_dir);
        binormals.push(b_dir);
        prev_t = t_dir;
        prev_n = n_dir;
    }

    let mut mesh = Mesh::with_capacity(n_path * n_prof + n_prof * 2, (n_path - 1) * n_prof * 6 + n_prof * 6);

    // Emit swept rings
    for i in 0..n_path {
        for &[u, v] in &pts2d {
            let p = spine[i] + normals[i] * u + binormals[i] * v;
            mesh.push_vertex_with_mat(p.to_array(), [0.0, 0.0, 1.0], color, material_id);
        }
    }
    for i in 0..(n_path - 1) {
        let r0 = (i * n_prof) as u32;
        let r1 = ((i + 1) * n_prof) as u32;
        for j in 0..n_prof {
            let next = (j + 1) % n_prof;
            let a = r0 + j as u32;
            let b = r0 + next as u32;
            let c = r1 + next as u32;
            let d = r1 + j as u32;
            mesh.push_triangle(a, b, c);
            mesh.push_triangle(a, c, d);
        }
    }
    recompute_smooth_normals(&mut mesh);

    if closed_caps {
        let cap_tris = triangulate_ccw_polygon_2d(&pts2d);
        // Start cap (-tangent)
        let s_n = (-tangents[0]).to_array();
        let s_base = mesh.vertex_count() as u32;
        for &[u, v] in &pts2d {
            let p = spine[0] + normals[0] * u + binormals[0] * v;
            mesh.push_vertex_with_mat(p.to_array(), s_n, color, material_id);
        }
        for [a, b, c] in &cap_tris {
            mesh.push_triangle(s_base + *a as u32, s_base + *c as u32, s_base + *b as u32);
        }

        // End cap (+tangent)
        let last = n_path - 1;
        let e_n = tangents[last].to_array();
        let e_base = mesh.vertex_count() as u32;
        for &[u, v] in &pts2d {
            let p = spine[last] + normals[last] * u + binormals[last] * v;
            mesh.push_vertex_with_mat(p.to_array(), e_n, color, material_id);
        }
        for [a, b, c] in &cap_tris {
            mesh.push_triangle(e_base + *a as u32, e_base + *b as u32, e_base + *c as u32);
        }
    }

    mesh
}
