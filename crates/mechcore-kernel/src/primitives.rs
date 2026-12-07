//! Procedural mechanical primitives: Cylinder, Box, Cone, Torus, and analytical
//! PolarHolePattern (exact watertight through-hole topology via star-shaped polar sectors).

use crate::mesh::Mesh;
use glam::{Vec2, Vec3};
use std::f32::consts::{PI, TAU};

/// Default metallic RGB color derived from material preset when op color is omitted.
pub fn preset_color(preset: &str) -> [u8; 3] {
    match preset {
        "brushed_steel" | "stainless_steel" => [186, 192, 198],
        "cast_iron" | "dark_steel" => [88, 92, 98],
        "anodized_aluminum" => [205, 212, 220],
        "brass" => [206, 174, 96],
        "copper" => [196, 122, 86],
        "bonsai_organic" | "wood_bark" => [110, 82, 58],
        _ => [178, 184, 190],
    }
}

/// Generates a closed right circular cylinder aligned with the Z-axis.
pub fn build_cylinder(
    radius: f32,
    height: f32,
    segments: u32,
    center: [f32; 3],
    color: [u8; 3],
) -> Mesh {
    let seg = segments.max(3) as usize;
    let half_h = height * 0.5;
    let c = Vec3::from_array(center);
    let mut mesh = Mesh::with_capacity(seg * 4 + 2, seg * 12);

    // Side wall vertices (bottom ring + top ring)
    let side_base = mesh.vertex_count() as u32;
    for i in 0..seg {
        let theta = TAU * (i as f32) / (seg as f32);
        let (sin_t, cos_t) = theta.sin_cos();
        let n = [cos_t, sin_t, 0.0];
        let x = c.x + radius * cos_t;
        let y = c.y + radius * sin_t;
        mesh.push_vertex([x, y, c.z - half_h], n, color);
        mesh.push_vertex([x, y, c.z + half_h], n, color);
    }
    for i in 0..seg {
        let next = (i + 1) % seg;
        let b0 = side_base + (i * 2) as u32;
        let t0 = b0 + 1;
        let b1 = side_base + (next * 2) as u32;
        let t1 = b1 + 1;
        mesh.push_triangle(b0, b1, t1);
        mesh.push_triangle(b0, t1, t0);
    }

    // Top cap (+Z)
    let top_center = mesh.push_vertex([c.x, c.y, c.z + half_h], [0.0, 0.0, 1.0], color);
    let top_ring = mesh.vertex_count() as u32;
    for i in 0..seg {
        let theta = TAU * (i as f32) / (seg as f32);
        let (sin_t, cos_t) = theta.sin_cos();
        mesh.push_vertex(
            [c.x + radius * cos_t, c.y + radius * sin_t, c.z + half_h],
            [0.0, 0.0, 1.0],
            color,
        );
    }
    for i in 0..seg {
        let next = (i + 1) % seg;
        mesh.push_triangle(top_center, top_ring + i as u32, top_ring + next as u32);
    }

    // Bottom cap (-Z)
    let bot_center = mesh.push_vertex([c.x, c.y, c.z - half_h], [0.0, 0.0, -1.0], color);
    let bot_ring = mesh.vertex_count() as u32;
    for i in 0..seg {
        let theta = TAU * (i as f32) / (seg as f32);
        let (sin_t, cos_t) = theta.sin_cos();
        mesh.push_vertex(
            [c.x + radius * cos_t, c.y + radius * sin_t, c.z - half_h],
            [0.0, 0.0, -1.0],
            color,
        );
    }
    for i in 0..seg {
        let next = (i + 1) % seg;
        mesh.push_triangle(bot_center, bot_ring + next as u32, bot_ring + i as u32);
    }

    mesh
}

/// Generates an axis-aligned box with crisp per-face normals (24 vertices, 12 triangles).
pub fn build_box(size: [f32; 3], center: [f32; 3], color: [u8; 3]) -> Mesh {
    let hx = size[0] * 0.5;
    let hy = size[1] * 0.5;
    let hz = size[2] * 0.5;
    let [cx, cy, cz] = center;

    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        // +Z
        (
            [0.0, 0.0, 1.0],
            [
                [cx - hx, cy - hy, cz + hz],
                [cx + hx, cy - hy, cz + hz],
                [cx + hx, cy + hy, cz + hz],
                [cx - hx, cy + hy, cz + hz],
            ],
        ),
        // -Z
        (
            [0.0, 0.0, -1.0],
            [
                [cx - hx, cy + hy, cz - hz],
                [cx + hx, cy + hy, cz - hz],
                [cx + hx, cy - hy, cz - hz],
                [cx - hx, cy - hy, cz - hz],
            ],
        ),
        // +X
        (
            [1.0, 0.0, 0.0],
            [
                [cx + hx, cy - hy, cz - hz],
                [cx + hx, cy + hy, cz - hz],
                [cx + hx, cy + hy, cz + hz],
                [cx + hx, cy - hy, cz + hz],
            ],
        ),
        // -X
        (
            [-1.0, 0.0, 0.0],
            [
                [cx - hx, cy + hy, cz - hz],
                [cx - hx, cy - hy, cz - hz],
                [cx - hx, cy - hy, cz + hz],
                [cx - hx, cy + hy, cz + hz],
            ],
        ),
        // +Y
        (
            [0.0, 1.0, 0.0],
            [
                [cx + hx, cy + hy, cz - hz],
                [cx - hx, cy + hy, cz - hz],
                [cx - hx, cy + hy, cz + hz],
                [cx + hx, cy + hy, cz + hz],
            ],
        ),
        // -Y
        (
            [0.0, -1.0, 0.0],
            [
                [cx - hx, cy - hy, cz - hz],
                [cx + hx, cy - hy, cz - hz],
                [cx + hx, cy - hy, cz + hz],
                [cx - hx, cy - hy, cz + hz],
            ],
        ),
    ];

    let mut mesh = Mesh::with_capacity(24, 36);
    for (normal, quad) in faces {
        let base = mesh.vertex_count() as u32;
        for p in quad {
            mesh.push_vertex(p, normal, color);
        }
        mesh.push_triangle(base, base + 1, base + 2);
        mesh.push_triangle(base, base + 2, base + 3);
    }
    mesh
}

/// Generates a cone or frustum aligned with the Z-axis with analytically exact slanted normals.
pub fn build_cone(
    bottom_radius: f32,
    top_radius: f32,
    height: f32,
    segments: u32,
    center: [f32; 3],
    color: [u8; 3],
) -> Mesh {
    let seg = segments.max(3) as usize;
    let half_h = height * 0.5;
    let c = Vec3::from_array(center);
    let dr = bottom_radius - top_radius;
    let slant_len = (dr * dr + height * height).sqrt().max(1e-6);
    let nz = dr / slant_len;
    let nr = height / slant_len;

    let mut mesh = Mesh::with_capacity(seg * 4 + 2, seg * 12);

    // Side surface
    let side_base = mesh.vertex_count() as u32;
    for i in 0..seg {
        let theta = TAU * (i as f32) / (seg as f32);
        let (sin_t, cos_t) = theta.sin_cos();
        let n = [nr * cos_t, nr * sin_t, nz];
        mesh.push_vertex(
            [
                c.x + bottom_radius * cos_t,
                c.y + bottom_radius * sin_t,
                c.z - half_h,
            ],
            n,
            color,
        );
        mesh.push_vertex(
            [
                c.x + top_radius * cos_t,
                c.y + top_radius * sin_t,
                c.z + half_h,
            ],
            n,
            color,
        );
    }
    for i in 0..seg {
        let next = (i + 1) % seg;
        let b0 = side_base + (i * 2) as u32;
        let t0 = b0 + 1;
        let b1 = side_base + (next * 2) as u32;
        let t1 = b1 + 1;
        mesh.push_triangle(b0, b1, t1);
        if top_radius > 1e-5 {
            mesh.push_triangle(b0, t1, t0);
        }
    }

    // Bottom cap
    if bottom_radius > 1e-5 {
        let bot_c = mesh.push_vertex([c.x, c.y, c.z - half_h], [0.0, 0.0, -1.0], color);
        let bot_r = mesh.vertex_count() as u32;
        for i in 0..seg {
            let theta = TAU * (i as f32) / (seg as f32);
            let (sin_t, cos_t) = theta.sin_cos();
            mesh.push_vertex(
                [
                    c.x + bottom_radius * cos_t,
                    c.y + bottom_radius * sin_t,
                    c.z - half_h,
                ],
                [0.0, 0.0, -1.0],
                color,
            );
        }
        for i in 0..seg {
            let next = (i + 1) % seg;
            mesh.push_triangle(bot_c, bot_r + next as u32, bot_r + i as u32);
        }
    }

    // Top cap (for frustum)
    if top_radius > 1e-5 {
        let top_c = mesh.push_vertex([c.x, c.y, c.z + half_h], [0.0, 0.0, 1.0], color);
        let top_r = mesh.vertex_count() as u32;
        for i in 0..seg {
            let theta = TAU * (i as f32) / (seg as f32);
            let (sin_t, cos_t) = theta.sin_cos();
            mesh.push_vertex(
                [
                    c.x + top_radius * cos_t,
                    c.y + top_radius * sin_t,
                    c.z + half_h,
                ],
                [0.0, 0.0, 1.0],
                color,
            );
        }
        for i in 0..seg {
            let next = (i + 1) % seg;
            mesh.push_triangle(top_c, top_r + i as u32, top_r + next as u32);
        }
    }

    mesh
}

/// Generates a parametric torus lying in the XY plane around the Z-axis.
pub fn build_torus(
    major_radius: f32,
    minor_radius: f32,
    major_segments: u32,
    minor_segments: u32,
    center: [f32; 3],
    color: [u8; 3],
) -> Mesh {
    let maj = major_segments.max(3) as usize;
    let min = minor_segments.max(3) as usize;
    let c = Vec3::from_array(center);
    let mut mesh = Mesh::with_capacity(maj * min, maj * min * 6);

    for i in 0..maj {
        let u = TAU * (i as f32) / (maj as f32);
        let (sin_u, cos_u) = u.sin_cos();
        for j in 0..min {
            let v = TAU * (j as f32) / (min as f32);
            let (sin_v, cos_v) = v.sin_cos();
            let r = major_radius + minor_radius * cos_v;
            let pos = [c.x + r * cos_u, c.y + r * sin_u, c.z + minor_radius * sin_v];
            let normal = [cos_v * cos_u, cos_v * sin_u, sin_v];
            mesh.push_vertex(pos, normal, color);
        }
    }

    for i in 0..maj {
        let next_i = (i + 1) % maj;
        for j in 0..min {
            let next_j = (j + 1) % min;
            let a = (i * min + j) as u32;
            let b = (next_i * min + j) as u32;
            let c_idx = (next_i * min + next_j) as u32;
            let d = (i * min + next_j) as u32;
            mesh.push_triangle(a, b, c_idx);
            mesh.push_triangle(a, c_idx, d);
        }
    }

    mesh
}

/// Ray-circle intersection returning the smallest positive `t > 0` for ray `o + t * d`
/// intersecting circle centered at origin with radius `r`.
fn ray_circle_positive_t(origin: Vec2, dir: Vec2, radius: f32) -> Option<f32> {
    let b = origin.dot(dir);
    let c = origin.length_squared() - radius * radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let sqrt_d = disc.sqrt();
    let t1 = -b - sqrt_d;
    let t2 = -b + sqrt_d;
    if t1 > 1e-5 {
        Some(t1)
    } else if t2 > 1e-5 {
        Some(t2)
    } else {
        None
    }
}

/// Ray-line intersection returning `t > 0` where `o + t * d` crosses the line through origin
/// with unit normal `line_normal`.
fn ray_origin_line_positive_t(origin: Vec2, dir: Vec2, line_normal: Vec2) -> Option<f32> {
    let denom = dir.dot(line_normal);
    if denom.abs() < 1e-6 {
        return None;
    }
    let t = -origin.dot(line_normal) / denom;
    if t > 1e-5 {
        Some(t)
    } else {
        None
    }
}

/// Constructs an exact watertight cylindrical flange with `count` circular through-holes
/// arranged symmetrically on `bolt_circle_radius`, plus an optional concentric central bore.
///
/// Algorithm: Polar star-shaped sector decomposition.
/// Each angular sector `[-pi/count, +pi/count]` around a bolt hole at `(R_bc, 0)` is
/// star-shaped with respect to the hole center. Casting `hole_segments` analytical rays from
/// `(R_bc, 0)` to the exact sector boundary (outer arc, inner bore arc, and sector side lines)
/// produces a clean, zero-overlap, watertight quad strip on both top and bottom faces,
/// stitched to the cylindrical outer wall, bolt-hole bore walls, and optional center-bore wall.
#[allow(clippy::too_many_arguments)]
pub fn build_cylinder_with_polar_holes(
    outer_radius: f32,
    height: f32,
    center: [f32; 3],
    color: [u8; 3],
    count: u32,
    bolt_circle_radius: f32,
    hole_radius: f32,
    hole_segments: u32,
    center_bore_radius: Option<f32>,
) -> Mesh {
    let n_holes = count.max(1) as usize;
    let m = hole_segments.max(8) as usize;
    let half_h = height * 0.5;
    let c = Vec3::from_array(center);
    let bore_r = center_bore_radius.unwrap_or(0.0).max(0.0);

    let sector_half = PI / (n_holes as f32);
    let hole_origin = Vec2::new(bolt_circle_radius, 0.0);

    // Build canonical sector ray angles including exact corner rays so sector corners are crisp.
    let mut ray_angles: Vec<f32> = Vec::with_capacity(m + 4);
    for k in 0..m {
        ray_angles.push(TAU * (k as f32) / (m as f32));
    }

    // Add exact angles pointing from hole_origin to the 2 (or 4) sector corners so
    // adjacent sectors share exact boundary vertices with zero T-junctions.
    if n_holes >= 2 {
        let (sin_s, cos_s) = sector_half.sin_cos();
        let outer_top = Vec2::new(outer_radius * cos_s, outer_radius * sin_s);
        let outer_bot = Vec2::new(outer_radius * cos_s, -outer_radius * sin_s);
        let inner_top = Vec2::new(bore_r * cos_s, bore_r * sin_s);
        let inner_bot = Vec2::new(bore_r * cos_s, -bore_r * sin_s);
        let mut corners = vec![outer_top, outer_bot];
        if bore_r > 1e-4 {
            corners.push(inner_top);
            corners.push(inner_bot);
        } else {
            corners.push(Vec2::ZERO);
        }
        for pt in corners {
            let v = pt - hole_origin;
            let mut ang = v.y.atan2(v.x);
            if ang < 0.0 {
                ang += TAU;
            }
            if ray_angles.iter().all(|&a| (a - ang).abs() > 0.02 && (TAU - (a - ang).abs()) > 0.02) {
                ray_angles.push(ang);
            }
        }
    }
    ray_angles.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    // Precompute local 2D inner (hole) and outer (sector boundary) rings for one sector.
    let mut local_hole_pts: Vec<Vec2> = Vec::with_capacity(ray_angles.len());
    let mut local_bound_pts: Vec<Vec2> = Vec::with_capacity(ray_angles.len());

    let line_top_n = Vec2::new(-sector_half.sin(), sector_half.cos());
    let line_bot_n = Vec2::new(-sector_half.sin(), -sector_half.cos());

    for &phi in &ray_angles {
        let dir = Vec2::new(phi.cos(), phi.sin());
        let h_pt = hole_origin + dir * hole_radius;

        let mut t_best = ray_circle_positive_t(hole_origin, dir, outer_radius).unwrap_or(outer_radius);
        if bore_r > 1e-4 {
            if let Some(t_bore) = ray_circle_positive_t(hole_origin, dir, bore_r) {
                t_best = t_best.min(t_bore);
            }
        }
        if n_holes >= 2 {
            if let Some(t_top) = ray_origin_line_positive_t(hole_origin, dir, line_top_n) {
                let p = hole_origin + dir * t_top;
                if p.y >= -1e-4 && p.x * sector_half.cos() + p.y * sector_half.sin() >= -1e-4 {
                    t_best = t_best.min(t_top);
                }
            }
            if let Some(t_bot) = ray_origin_line_positive_t(hole_origin, dir, line_bot_n) {
                let p = hole_origin + dir * t_bot;
                if p.y <= 1e-4 && p.x * sector_half.cos() - p.y * sector_half.sin() >= -1e-4 {
                    t_best = t_best.min(t_bot);
                }
            }
        }

        let b_pt = hole_origin + dir * t_best.max(hole_radius + 1e-3);
        local_hole_pts.push(h_pt);
        local_bound_pts.push(b_pt);
    }

    let k_len = ray_angles.len();
    let est_verts = n_holes * k_len * 6;
    let est_indices = n_holes * k_len * 24;
    let mut mesh = Mesh::with_capacity(est_verts, est_indices);

    // Emit each sector rotated by `s * 2pi / n_holes`.
    for s in 0..n_holes {
        let sector_ang = TAU * (s as f32) / (n_holes as f32);
        let (sin_a, cos_a) = sector_ang.sin_cos();
        let rot = |p: Vec2| -> Vec2 {
            Vec2::new(p.x * cos_a - p.y * sin_a, p.x * sin_a + p.y * cos_a)
        };
        let sector_hole_center = rot(hole_origin);

        // 1. Top annular face (+Z)
        let top_h_base = mesh.vertex_count() as u32;
        for &p in &local_hole_pts {
            let w = rot(p);
            mesh.push_vertex([c.x + w.x, c.y + w.y, c.z + half_h], [0.0, 0.0, 1.0], color);
        }
        let top_b_base = mesh.vertex_count() as u32;
        for &p in &local_bound_pts {
            let w = rot(p);
            mesh.push_vertex([c.x + w.x, c.y + w.y, c.z + half_h], [0.0, 0.0, 1.0], color);
        }
        for i in 0..k_len {
            let next = (i + 1) % k_len;
            let h0 = top_h_base + i as u32;
            let h1 = top_h_base + next as u32;
            let b0 = top_b_base + i as u32;
            let b1 = top_b_base + next as u32;
            mesh.push_triangle(h0, b0, b1);
            mesh.push_triangle(h0, b1, h1);
        }

        // 2. Bottom annular face (-Z, reversed winding)
        let bot_h_base = mesh.vertex_count() as u32;
        for &p in &local_hole_pts {
            let w = rot(p);
            mesh.push_vertex([c.x + w.x, c.y + w.y, c.z - half_h], [0.0, 0.0, -1.0], color);
        }
        let bot_b_base = mesh.vertex_count() as u32;
        for &p in &local_bound_pts {
            let w = rot(p);
            mesh.push_vertex([c.x + w.x, c.y + w.y, c.z - half_h], [0.0, 0.0, -1.0], color);
        }
        for i in 0..k_len {
            let next = (i + 1) % k_len;
            let h0 = bot_h_base + i as u32;
            let h1 = bot_h_base + next as u32;
            let b0 = bot_b_base + i as u32;
            let b1 = bot_b_base + next as u32;
            mesh.push_triangle(h0, b1, b0);
            mesh.push_triangle(h0, h1, b1);
        }

        // 3. Inner bolt-hole cylindrical wall (inward-pointing radial normals)
        let wall_base = mesh.vertex_count() as u32;
        for &p in &local_hole_pts {
            let w = rot(p);
            let radial = (sector_hole_center - w).normalize_or_zero();
            let n = [radial.x, radial.y, 0.0];
            mesh.push_vertex([c.x + w.x, c.y + w.y, c.z - half_h], n, color);
            mesh.push_vertex([c.x + w.x, c.y + w.y, c.z + half_h], n, color);
        }
        for i in 0..k_len {
            let next = (i + 1) % k_len;
            let b0 = wall_base + (i * 2) as u32;
            let t0 = b0 + 1;
            let b1 = wall_base + (next * 2) as u32;
            let t1 = b1 + 1;
            mesh.push_triangle(b0, t1, b1);
            mesh.push_triangle(b0, t0, t1);
        }

        // 4. Outer rim wall and optional center-bore wall stitched along boundary edges
        for i in 0..k_len {
            let next = (i + 1) % k_len;
            let p0 = local_bound_pts[i];
            let p1 = local_bound_pts[next];
            let r0 = p0.length();
            let r1 = p1.length();

            // Outer cylindrical rim segment
            if (r0 - outer_radius).abs() < 1e-2 && (r1 - outer_radius).abs() < 1e-2 {
                let w0 = rot(p0);
                let w1 = rot(p1);
                let n0 = w0.normalize_or_zero();
                let n1 = w1.normalize_or_zero();
                let v0 = mesh.push_vertex([c.x + w0.x, c.y + w0.y, c.z - half_h], [n0.x, n0.y, 0.0], color);
                let v1 = mesh.push_vertex([c.x + w0.x, c.y + w0.y, c.z + half_h], [n0.x, n0.y, 0.0], color);
                let v2 = mesh.push_vertex([c.x + w1.x, c.y + w1.y, c.z - half_h], [n1.x, n1.y, 0.0], color);
                let v3 = mesh.push_vertex([c.x + w1.x, c.y + w1.y, c.z + half_h], [n1.x, n1.y, 0.0], color);
                mesh.push_triangle(v0, v2, v3);
                mesh.push_triangle(v0, v3, v1);
            }
            // Concentric central bore cylindrical wall segment
            else if bore_r > 1e-4 && (r0 - bore_r).abs() < 1e-2 && (r1 - bore_r).abs() < 1e-2 {
                let w0 = rot(p0);
                let w1 = rot(p1);
                let n0 = (-w0).normalize_or_zero();
                let n1 = (-w1).normalize_or_zero();
                let v0 = mesh.push_vertex([c.x + w0.x, c.y + w0.y, c.z - half_h], [n0.x, n0.y, 0.0], color);
                let v1 = mesh.push_vertex([c.x + w0.x, c.y + w0.y, c.z + half_h], [n0.x, n0.y, 0.0], color);
                let v2 = mesh.push_vertex([c.x + w1.x, c.y + w1.y, c.z - half_h], [n1.x, n1.y, 0.0], color);
                let v3 = mesh.push_vertex([c.x + w1.x, c.y + w1.y, c.z + half_h], [n1.x, n1.y, 0.0], color);
                mesh.push_triangle(v0, v3, v2);
                mesh.push_triangle(v0, v1, v3);
            }
        }
    }

    mesh
}
