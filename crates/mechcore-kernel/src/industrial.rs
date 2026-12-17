//! Industrial-grade procedural geometry operators (v1.5.7):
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
        "wood_bark" | "wood" | "bonsai_organic" | "oak" | "walnut" | "pine" | "timber"
        | "hardwood" => 16,
        "foliage_leaf" | "leaf" | "foliage" => 17,
        "pu_foam" | "foam" | "polyurethane_foam" | "insulation_foam" => 18,
        _ => 0,
    }
}

/// Default RGB base color for all 19 procedural industrial materials when op color is omitted.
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

/// Computes the Newell area-weighted normal vector of a 3D closed polygon ring.
fn newell_normal(ring: &[Vec3]) -> Vec3 {
    let n = ring.len();
    let mut acc = Vec3::ZERO;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        acc.x += (a.y - b.y) * (a.z + b.z);
        acc.y += (a.z - b.z) * (a.x + b.x);
        acc.z += (a.x - b.x) * (a.y + b.y);
    }
    acc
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
                    * (0.2969 * x.sqrt() - 0.1260 * x - 0.3516 * x * x + 0.2843 * x * x * x
                        - 0.1036 * x * x * x * x);

                let (yc, dyc_dx) = if m < 1e-5 {
                    (0.0, 0.0)
                } else if x < p_pos {
                    let denom = p_pos * p_pos;
                    (
                        (m / denom) * (2.0 * p_pos * x - x * x),
                        (2.0 * m / denom) * (p_pos - x),
                    )
                } else {
                    let denom = (1.0 - p_pos) * (1.0 - p_pos);
                    (
                        (m / denom) * ((1.0 - 2.0 * p_pos) + 2.0 * p_pos * x - x * x),
                        (2.0 * m / denom) * (p_pos - x),
                    )
                };

                // Apply thickness perpendicular to camber line
                let theta_c = dyc_dx.atan();
                let (sin_c, cos_c) = theta_c.sin_cos();
                let (px, pz) = if is_upper {
                    (x - yt * sin_c, yc + yt * cos_c)
                } else {
                    (x + yt * sin_c, yc - yt * cos_c)
                };

                let lx = (px - 0.25) * chord; // pitch around quarter-chord
                let lz = pz * chord;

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

/// Recomputes vertex normals with a crease angle threshold (degrees).
/// Faces meeting at an angle greater than `crease_deg` keep crisp hard edges by duplicating
/// the vertex with separate normals while preserving exact spatial coordinates (watertight).
fn recompute_normals_with_crease(mesh: &mut Mesh, crease_deg: f32) {
    let cos_thresh = crease_deg.to_radians().cos();
    let tri_count = mesh.indices.len() / 3;
    if tri_count == 0 {
        return;
    }

    let mut face_normals = Vec::with_capacity(tri_count);
    let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); mesh.vertex_count()];
    for (f_idx, tri) in mesh.indices.chunks_exact(3).enumerate() {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let p0 = Vec3::from_array(mesh.positions[a]);
        let p1 = Vec3::from_array(mesh.positions[b]);
        let p2 = Vec3::from_array(mesh.positions[c]);
        let fn_v = (p1 - p0).cross(p2 - p0);
        face_normals.push(fn_v);
        vert_faces[a].push(f_idx);
        vert_faces[b].push(f_idx);
        vert_faces[c].push(f_idx);
    }

    let mut new_mesh = Mesh::with_capacity(mesh.indices.len(), mesh.indices.len());
    for (f_idx, tri) in mesh.indices.chunks_exact(3).enumerate() {
        let fn_cur = face_normals[f_idx];
        let fn_cur_dir = fn_cur.normalize_or_zero();
        let mut new_tri = [0u32; 3];
        for (k, &vi_u32) in tri.iter().enumerate() {
            let vi = vi_u32 as usize;
            let mut accum = Vec3::ZERO;
            for &adj_f in &vert_faces[vi] {
                let adj_fn = face_normals[adj_f];
                let adj_dir = adj_fn.normalize_or_zero();
                if fn_cur_dir.dot(adj_dir) >= cos_thresh {
                    accum += adj_fn;
                }
            }
            let n = accum.normalize_or_zero();
            let final_n = if n.length_squared() > 1e-6 {
                n.to_array()
            } else if fn_cur_dir.length_squared() > 1e-6 {
                fn_cur_dir.to_array()
            } else {
                [0.0, 0.0, 1.0]
            };
            new_tri[k] = new_mesh.push_vertex_with_mat(
                mesh.positions[vi],
                final_n,
                mesh.colors[vi],
                mesh.material_ids[vi],
            );
        }
        new_mesh.push_triangle(new_tri[0], new_tri[1], new_tri[2]);
    }
    *mesh = new_mesh;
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

/// Emits a flat loft end cap using 2D ear-clipping (`triangulate_ccw_polygon_2d`) projected onto the
/// ring plane, falling back to a centroid fan only if ear-clipping cannot triangulate a degenerate ring.
fn push_loft_cap(
    mesh: &mut Mesh,
    ring: &[Vec3],
    desired_out_dir: Vec3,
    flip_fan: bool,
    color: [u8; 3],
    material_id: u8,
) {
    let n = ring.len();
    if n < 3 {
        return;
    }
    let raw_newell = newell_normal(ring);
    let out_n = if raw_newell.length_squared() > 1e-10 {
        let unit = raw_newell.normalize();
        if unit.dot(desired_out_dir) < 0.0 {
            -unit
        } else {
            unit
        }
    } else {
        let u = desired_out_dir.normalize_or_zero();
        if u.length_squared() > 1e-6 {
            u
        } else {
            Vec3::Z
        }
    };

    let ref_v = if out_n.z.abs() < 0.9 {
        Vec3::Z
    } else {
        Vec3::X
    };
    let u_axis = ref_v.cross(out_n).normalize_or_zero();
    let v_axis = out_n.cross(u_axis).normalize_or_zero();

    let mut pts2d: Vec<[f32; 2]> = ring
        .iter()
        .map(|&p| [p.dot(u_axis), p.dot(v_axis)])
        .collect();
    let mut signed_area = 0.0f32;
    for i in 0..n {
        let a = pts2d[i];
        let b = pts2d[(i + 1) % n];
        signed_area += a[0] * b[1] - b[0] * a[1];
    }

    let reversed = signed_area < 0.0;
    if reversed {
        pts2d.reverse();
    }
    let cap_tris = triangulate_ccw_polygon_2d(&pts2d);
    let n_arr = out_n.to_array();

    if !cap_tris.is_empty() && cap_tris.len() == n.saturating_sub(2) {
        let base = mesh.vertex_count() as u32;
        for &p in ring {
            mesh.push_vertex_with_mat(p.to_array(), n_arr, color, material_id);
        }
        for [a, b, c] in cap_tris {
            let ia = if reversed { n - 1 - a } else { a } as u32;
            let ib = if reversed { n - 1 - b } else { b } as u32;
            let ic = if reversed { n - 1 - c } else { c } as u32;
            mesh.push_triangle(base + ia, base + ib, base + ic);
        }
    } else {
        let center: Vec3 = ring.iter().copied().sum::<Vec3>() / (n as f32);
        let c_idx = mesh.push_vertex_with_mat(center.to_array(), n_arr, color, material_id);
        let ring_base = mesh.vertex_count() as u32;
        for &p in ring {
            mesh.push_vertex_with_mat(p.to_array(), n_arr, color, material_id);
        }
        for j in 0..n {
            let next = (j + 1) % n;
            if flip_fan {
                mesh.push_triangle(c_idx, ring_base + next as u32, ring_base + j as u32);
            } else {
                mesh.push_triangle(c_idx, ring_base + j as u32, ring_base + next as u32);
            }
        }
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

    // Check overall orientation via Newell normal of rings[0] so outward normals point away from centerline
    let c0: Vec3 = rings[0].iter().copied().sum::<Vec3>() / (rad as f32);
    let c1: Vec3 = rings[1].iter().copied().sum::<Vec3>() / (rad as f32);
    let spine = c1 - c0;
    let newell0 = newell_normal(&rings[0]);
    let flip_winding = newell0.dot(spine) < 0.0;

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
        // Start cap (outward normal along -spine)
        push_loft_cap(
            &mut mesh,
            &rings[0],
            -spine,
            !flip_winding,
            color,
            material_id,
        );

        // End cap (outward normal along last_c - prev_c)
        let last_ring = &rings[n_sec - 1];
        let prev_ring = &rings[n_sec - 2];
        let last_c: Vec3 = last_ring.iter().copied().sum::<Vec3>() / (rad as f32);
        let prev_c: Vec3 = prev_ring.iter().copied().sum::<Vec3>() / (rad as f32);
        push_loft_cap(
            &mut mesh,
            last_ring,
            last_c - prev_c,
            flip_winding,
            color,
            material_id,
        );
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

    // Normalize closed 2D profile winding (CCW in [r, h]) via shoelace signed area so normals point outward
    let prof_pts: Vec<[f32; 2]> = if m >= 3 {
        let mut signed_area = 0.0f32;
        for i in 0..m {
            let p0 = profile[i];
            let p1 = profile[(i + 1) % m];
            signed_area += p0[0] * p1[1] - p1[0] * p0[1];
        }
        if signed_area < 0.0 {
            profile.iter().copied().rev().collect()
        } else {
            profile.to_vec()
        }
    } else {
        profile.to_vec()
    };

    let c = Vec3::from_array(center);
    let mut mesh = Mesh::with_capacity(m * seg, m * seg * 6);
    let mut ring_starts: Vec<u32> = Vec::with_capacity(m);
    let mut is_pole: Vec<bool> = Vec::with_capacity(m);

    for &[r_raw, h] in &prof_pts {
        let r = r_raw.max(0.0);
        let start = mesh.vertex_count() as u32;
        ring_starts.push(start);
        if r <= 1e-4 {
            is_pole.push(true);
            let pos = match axis {
                Axis3::X => [c.x + h, c.y, c.z],
                Axis3::Y => [c.x, c.y + h, c.z],
                Axis3::Z => [c.x, c.y, c.z + h],
            };
            mesh.push_vertex_with_mat(pos, [0.0, 0.0, 1.0], color, material_id);
        } else {
            is_pole.push(false);
            for j in 0..seg {
                let theta = TAU * (j as f32) / (seg as f32);
                let (s, co) = theta.sin_cos();
                // Right-handed for all 3 axes: dP/dtheta x dP/dh = +r_hat (outward)
                let pos = match axis {
                    Axis3::X => [c.x + h, c.y + r * co, c.z + r * s],
                    Axis3::Y => [c.x + r * co, c.y + h, c.z - r * s],
                    Axis3::Z => [c.x + r * co, c.y + r * s, c.z + h],
                };
                mesh.push_vertex_with_mat(pos, [0.0, 0.0, 1.0], color, material_id);
            }
        }
    }

    // Connect profile loop (automatically closes last point back to first if >= 3 points)
    let edge_count = if m >= 3 { m } else { m - 1 };
    for i in 0..edge_count {
        let next_i = (i + 1) % m;
        // Skip zero-height axis segments along the pole
        if is_pole[i] && is_pole[next_i] {
            continue;
        }
        let r0 = ring_starts[i];
        let r1 = ring_starts[next_i];
        for j in 0..seg {
            let next_j = (j + 1) % seg;
            if is_pole[i] {
                mesh.push_triangle(r0, r1 + next_j as u32, r1 + j as u32);
            } else if is_pole[next_i] {
                mesh.push_triangle(r0 + j as u32, r0 + next_j as u32, r1);
            } else {
                let a = r0 + j as u32;
                let b = r0 + next_j as u32;
                let c_idx = r1 + next_j as u32;
                let d = r1 + j as u32;
                mesh.push_triangle(a, b, c_idx);
                mesh.push_triangle(a, c_idx, d);
            }
        }
    }

    recompute_normals_with_crease(&mut mesh, 42.0);
    mesh
}

/// Pure-Rust Ear-Clipping triangulator for arbitrary simple (or bridged-hole) 2D polygons (CCW).
pub(crate) fn triangulate_ccw_polygon_2d(pts: &[[f32; 2]]) -> Vec<[usize; 3]> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    let cross2 = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| -> f64 {
        let ax = a[0] as f64;
        let ay = a[1] as f64;
        let bx = b[0] as f64;
        let by = b[1] as f64;
        let cx = c[0] as f64;
        let cy = c[1] as f64;
        (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    };
    let same_pt = |a: [f32; 2], b: [f32; 2]| -> bool {
        let dx = a[0] as f64 - b[0] as f64;
        let dy = a[1] as f64 - b[1] as f64;
        dx * dx + dy * dy <= 1e-12
    };
    let pt_in_tri = |p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2], eps: f64| -> bool {
        let d1 = cross2(a, b, p);
        let d2 = cross2(b, c, p);
        let d3 = cross2(c, a, p);
        d1 >= -eps && d2 >= -eps && d3 >= -eps
    };

    let mut rem: Vec<usize> = (0..n).collect();
    let mut tris = Vec::with_capacity(n.saturating_sub(2));
    let mut guard = 0usize;
    let max_iters = n * n + 16;

    while rem.len() > 3 && guard < max_iters {
        guard += 1;
        let m = rem.len();
        let mut clipped = false;

        // Pass 1: strict f64 ear check (rejects points on or inside ear boundary)
        for i in 0..m {
            let prev = rem[(i + m - 1) % m];
            let curr = rem[i];
            let next = rem[(i + 1) % m];
            if cross2(pts[prev], pts[curr], pts[next]) <= 1e-10 {
                continue;
            }
            let mut has_inside = false;
            for &other in &rem {
                if other == prev
                    || other == curr
                    || other == next
                    || same_pt(pts[other], pts[prev])
                    || same_pt(pts[other], pts[curr])
                    || same_pt(pts[other], pts[next])
                {
                    continue;
                }
                if pt_in_tri(pts[other], pts[prev], pts[curr], pts[next], 1e-10) {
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

        // Pass 2: relaxed fallback for nearly-collinear / cyclic boundary vertices
        if !clipped {
            for i in 0..m {
                let prev = rem[(i + m - 1) % m];
                let curr = rem[i];
                let next = rem[(i + 1) % m];
                if cross2(pts[prev], pts[curr], pts[next]) <= 0.0 {
                    continue;
                }
                let mut has_strictly_inside = false;
                for &other in &rem {
                    if other == prev
                        || other == curr
                        || other == next
                        || same_pt(pts[other], pts[prev])
                        || same_pt(pts[other], pts[curr])
                        || same_pt(pts[other], pts[next])
                    {
                        continue;
                    }
                    let d1 = cross2(pts[prev], pts[curr], pts[other]);
                    let d2 = cross2(pts[curr], pts[next], pts[other]);
                    let d3 = cross2(pts[next], pts[prev], pts[other]);
                    if d1 > 1e-10 && d2 > 1e-10 && d3 > 1e-10 {
                        has_strictly_inside = true;
                        break;
                    }
                }
                if !has_strictly_inside {
                    tris.push([prev, curr, next]);
                    rem.remove(i);
                    clipped = true;
                    break;
                }
            }
        }

        // Pass 3: last-resort clip of smallest non-negative convex corner so simple caps never leave a hole
        if !clipped {
            let mut best_i = None;
            let mut best_area = f64::INFINITY;
            for i in 0..m {
                let prev = rem[(i + m - 1) % m];
                let curr = rem[i];
                let next = rem[(i + 1) % m];
                let a = cross2(pts[prev], pts[curr], pts[next]);
                if a >= -1e-12 && a < best_area {
                    best_area = a;
                    best_i = Some(i);
                }
            }
            if let Some(i) = best_i {
                let prev = rem[(i + m - 1) % m];
                let curr = rem[i];
                let next = rem[(i + 1) % m];
                tris.push([prev, curr, next]);
                rem.remove(i);
            } else {
                break;
            }
        }
    }
    if rem.len() == 3 {
        tris.push([rem[0], rem[1], rem[2]]);
    } else if rem.len() > 3 {
        for i in 1..(rem.len() - 1) {
            tris.push([rem[0], rem[i], rem[i + 1]]);
        }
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
        let v0 = mesh.push_vertex_with_mat(
            [cx + p0[0], cy + p0[1], cz - half_h],
            normal,
            color,
            material_id,
        );
        let v1 = mesh.push_vertex_with_mat(
            [cx + p1[0], cy + p1[1], cz - half_h],
            normal,
            color,
            material_id,
        );
        let v2 = mesh.push_vertex_with_mat(
            [cx + p1[0], cy + p1[1], cz + half_h],
            normal,
            color,
            material_id,
        );
        let v3 = mesh.push_vertex_with_mat(
            [cx + p0[0], cy + p0[1], cz + half_h],
            normal,
            color,
            material_id,
        );
        mesh.push_triangle(v0, v1, v2);
        mesh.push_triangle(v0, v2, v3);
    }

    // Exact Ear-Clipping triangulation for both convex and concave (U/C/L-channel) caps
    let cap_tris = triangulate_ccw_polygon_2d(&pts);

    // Top cap (+Z)
    let top_b = mesh.vertex_count() as u32;
    for p in &pts {
        mesh.push_vertex_with_mat(
            [cx + p[0], cy + p[1], cz + half_h],
            [0.0, 0.0, 1.0],
            color,
            material_id,
        );
    }
    for [a, b, c] in &cap_tris {
        mesh.push_triangle(top_b + *a as u32, top_b + *b as u32, top_b + *c as u32);
    }

    // Bottom cap (-Z, reversed winding)
    let bot_b = mesh.vertex_count() as u32;
    for p in &pts {
        mesh.push_vertex_with_mat(
            [cx + p[0], cy + p[1], cz - half_h],
            [0.0, 0.0, -1.0],
            color,
            material_id,
        );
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
    rotate_about(src, center, rot)
}

pub(crate) fn polar_copy(src: &Mesh, axis: Axis3, center: [f32; 3], i: u32, count: u32) -> Mesh {
    let (s, c) = crate::primitives::circle_sample(i as usize, count as usize);
    let cols = match axis {
        Axis3::X => [1., 0., 0., 0., c, s, 0., -s, c],
        Axis3::Y => [c, 0., -s, 0., 1., 0., s, 0., c],
        Axis3::Z => [c, s, 0., -s, c, 0., 0., 0., 1.],
    };
    rotate_about(src, center, Mat3::from_cols_array(&cols))
}

fn rotate_about(src: &Mesh, center: [f32; 3], rot: Mat3) -> Mesh {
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
            let up = if t_dir.z.abs() < 0.9 {
                Vec3::Z
            } else {
                Vec3::X
            };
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

    let mut mesh = Mesh::with_capacity(
        n_path * n_prof + n_prof * 2,
        (n_path - 1) * n_prof * 6 + n_prof * 6,
    );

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

/// Loop subdivision surface smoothing with crease-angle preservation and spatial welding.
/// Preserves hard mechanical edges meeting above `crease_angle_deg` while smoothing organic housings.
pub fn subdivide_mesh_loop(src: &Mesh, levels: u32, crease_angle_deg: f32) -> Mesh {
    use std::collections::{HashMap, HashSet};

    if src.indices.len() < 3 || levels == 0 {
        return src.clone();
    }

    let s_key = |p: [f32; 3]| -> (i64, i64, i64) {
        (
            (p[0] * 1000.0).round() as i64,
            (p[1] * 1000.0).round() as i64,
            (p[2] * 1000.0).round() as i64,
        )
    };

    let mut pos_map: HashMap<(i64, i64, i64), usize> = HashMap::new();
    let mut verts: Vec<Vec3> = Vec::new();
    let mut tris: Vec<[usize; 3]> = Vec::new();
    let mut tri_attrs: Vec<([u8; 3], u8)> = Vec::new();

    let n_pos = src.positions.len();
    for tri in src.indices.chunks_exact(3) {
        if (tri[0] as usize) >= n_pos || (tri[1] as usize) >= n_pos || (tri[2] as usize) >= n_pos {
            continue;
        }
        let mut idx = [0usize; 3];
        for k in 0..3 {
            let vi = tri[k] as usize;
            let p = src.positions[vi];
            let key = s_key(p);
            idx[k] = *pos_map.entry(key).or_insert_with(|| {
                let id = verts.len();
                verts.push(Vec3::from_array(p));
                id
            });
        }
        if idx[0] == idx[1] || idx[1] == idx[2] || idx[2] == idx[0] {
            continue;
        }
        let v0 = tri[0] as usize;
        tris.push(idx);
        let col = src.colors.get(v0).copied().unwrap_or([186, 192, 198]);
        let mat = src.material_ids.get(v0).copied().unwrap_or(0);
        tri_attrs.push((col, mat));
    }

    let cos_thresh = crease_angle_deg.to_radians().cos();
    let iters = levels.clamp(1, 3);

    for _ in 0..iters {
        let mut edge_tris: HashMap<(usize, usize), Vec<(usize, usize)>> = HashMap::new();
        let mut face_normals: Vec<Vec3> = Vec::with_capacity(tris.len());
        let mut adj_verts: Vec<HashSet<usize>> = vec![HashSet::new(); verts.len()];

        for (fi, &t) in tris.iter().enumerate() {
            let n = (verts[t[1]] - verts[t[0]])
                .cross(verts[t[2]] - verts[t[0]])
                .normalize_or_zero();
            face_normals.push(n);
            for k in 0..3 {
                let u = t[k];
                let v = t[(k + 1) % 3];
                let opp = t[(k + 2) % 3];
                adj_verts[u].insert(v);
                adj_verts[v].insert(u);
                let edge = if u < v { (u, v) } else { (v, u) };
                edge_tris.entry(edge).or_default().push((fi, opp));
            }
        }

        let mut crease_edges: HashSet<(usize, usize)> = HashSet::new();
        let mut crease_vert_count: Vec<usize> = vec![0; verts.len()];
        for (&edge, adj) in &edge_tris {
            let is_crease = if adj.len() != 2 {
                true
            } else {
                let n0 = face_normals[adj[0].0];
                let n1 = face_normals[adj[1].0];
                n0.dot(n1) < cos_thresh
            };
            if is_crease {
                crease_edges.insert(edge);
                crease_vert_count[edge.0] += 1;
                crease_vert_count[edge.1] += 1;
            }
        }

        let mut new_verts: Vec<Vec3> = Vec::with_capacity(verts.len() + edge_tris.len());
        for (vi, &v) in verts.iter().enumerate() {
            if crease_vert_count[vi] > 0 {
                new_verts.push(v);
            } else {
                let k = adj_verts[vi].len();
                if k < 3 {
                    new_verts.push(v);
                } else {
                    let beta = if k == 3 {
                        3.0 / 16.0
                    } else {
                        3.0 / (8.0 * k as f32)
                    };
                    let sum: Vec3 = adj_verts[vi].iter().map(|&nb| verts[nb]).sum();
                    new_verts.push(v * (1.0 - (k as f32) * beta) + sum * beta);
                }
            }
        }

        let mut edge_mid_idx: HashMap<(usize, usize), usize> =
            HashMap::with_capacity(edge_tris.len());
        for (&edge, adj) in &edge_tris {
            let mid_pos = if crease_edges.contains(&edge) || adj.len() != 2 {
                (verts[edge.0] + verts[edge.1]) * 0.5
            } else {
                (verts[edge.0] + verts[edge.1]) * 0.375
                    + (verts[adj[0].1] + verts[adj[1].1]) * 0.125
            };
            let id = new_verts.len();
            new_verts.push(mid_pos);
            edge_mid_idx.insert(edge, id);
        }

        let mut new_tris = Vec::with_capacity(tris.len() * 4);
        let mut new_attrs = Vec::with_capacity(tris.len() * 4);
        for (fi, &t) in tris.iter().enumerate() {
            let e01 = if t[0] < t[1] {
                (t[0], t[1])
            } else {
                (t[1], t[0])
            };
            let e12 = if t[1] < t[2] {
                (t[1], t[2])
            } else {
                (t[2], t[1])
            };
            let e20 = if t[2] < t[0] {
                (t[2], t[0])
            } else {
                (t[0], t[2])
            };
            let m01 = edge_mid_idx[&e01];
            let m12 = edge_mid_idx[&e12];
            let m20 = edge_mid_idx[&e20];
            let attr = tri_attrs[fi];

            new_tris.push([t[0], m01, m20]);
            new_tris.push([m01, t[1], m12]);
            new_tris.push([m20, m12, t[2]]);
            new_tris.push([m01, m12, m20]);
            new_attrs.extend_from_slice(&[attr, attr, attr, attr]);
        }

        verts = new_verts;
        tris = new_tris;
        tri_attrs = new_attrs;
    }

    // Emit shared vertex indices (0..verts.len()) so recompute_normals_with_crease smooths across adjacent faces
    let mut vert_attrs: Vec<([u8; 3], u8)> = vec![([186, 192, 198], 0); verts.len()];
    for (fi, t) in tris.iter().enumerate() {
        let attr = tri_attrs[fi];
        vert_attrs[t[0]] = attr;
        vert_attrs[t[1]] = attr;
        vert_attrs[t[2]] = attr;
    }
    let mut out = Mesh::with_capacity(verts.len(), tris.len() * 3);
    for (vi, &p) in verts.iter().enumerate() {
        let (col, mat) = vert_attrs[vi];
        out.push_vertex_with_mat(p.to_array(), [0.0, 0.0, 1.0], col, mat);
    }
    for t in &tris {
        out.push_triangle(t[0] as u32, t[1] as u32, t[2] as u32);
    }
    recompute_normals_with_crease(&mut out, crease_angle_deg);
    out
}
