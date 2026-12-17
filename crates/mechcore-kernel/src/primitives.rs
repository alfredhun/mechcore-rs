//! Procedural mechanical primitives: Cylinder, Box, Cone, Torus, and analytical
//! PolarHolePattern (exact watertight through-hole topology via star-shaped polar sectors).

use crate::mesh::Mesh;
use glam::{Vec2, Vec3};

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
        let (sin_t, cos_t) = circle_sample(i, seg);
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
        let (sin_t, cos_t) = circle_sample(i, seg);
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
        let (sin_t, cos_t) = circle_sample(i, seg);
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
        let (sin_t, cos_t) = circle_sample(i, seg);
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
        if bottom_radius > 1e-5 {
            mesh.push_triangle(b0, b1, t1);
        }
        if top_radius > 1e-5 {
            mesh.push_triangle(b0, t1, t0);
        }
    }

    // Bottom cap
    if bottom_radius > 1e-5 {
        let bot_c = mesh.push_vertex([c.x, c.y, c.z - half_h], [0.0, 0.0, -1.0], color);
        let bot_r = mesh.vertex_count() as u32;
        for i in 0..seg {
            let (sin_t, cos_t) = circle_sample(i, seg);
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
            let (sin_t, cos_t) = circle_sample(i, seg);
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
        let (sin_u, cos_u) = circle_sample(i, maj);
        for j in 0..min {
            let (sin_v, cos_v) = circle_sample(j, min);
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

/// Constructs an exact watertight cylindrical flange with `count` circular through-holes
/// arranged symmetrically on `bolt_circle_radius`, plus an optional concentric central bore.
///
/// Algorithm: Unified single-sector bridged ear-clipping (`f64`).
/// Each angular sector `[-pi/count, +pi/count]` around a bolt hole at `(R_bc, 0)` is bounded
/// by the outer arc, optional inner bore arc, and sector rays, with the bolt hole bridged
/// along `+X` (plus `-X` when `count == 1` and `center_bore > 0`) into a simple CCW polygon
/// triangulated in `f64` and stitched cleanly to outer, center-bore, and bolt-hole walls.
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
    let r_out = outer_radius as f64;
    let bcr = bolt_circle_radius as f64;
    let hr = hole_radius as f64;
    let bore_r = center_bore_radius.unwrap_or(0.0).max(0.0) as f64;
    let has_bore = bore_r > 1e-4;

    // Half-sector angle alpha = pi / n_holes (for n_holes == 1, alpha = pi).
    let alpha = std::f64::consts::PI / (n_holes as f64);

    // Dynamic outer arc subdivision per half-sector so the outer polygon chord sagitta
    // never encroaches on thin webs between the bolt hole and outer rim.
    let base_k_arc = (32usize.div_ceil(n_holes)).max(4);
    let web_outer = (r_out - (bcr + hr)).max(1e-4);
    let cos_arg = (1.0 - 0.5 * web_outer / r_out.max(1e-4)).clamp(-1.0, 1.0);
    let max_dtheta = (2.0 * cos_arg.acos()).max(1e-3);
    let k_arc = ((alpha / max_dtheta).ceil() as usize).clamp(base_k_arc, 64);

    // Canonical sector 2D vertex kind: shared divider vertices use exact f64 `div_dirs`
    // so adjacent sectors share bit-identical 0-ULP coordinates.
    #[derive(Clone, Copy)]
    enum PtKind {
        AtOrigin,
        TopDivider(f64),
        BotDivider(f64),
        Interior(f64, f64),
    }

    // Build canonical CCW bridged-sector polygon:
    // - n_holes >= 2: outer arc [-alpha..+alpha] -> top divider -> inner bore arc [+alpha..-alpha]
    //   (or origin if no bore) -> bottom divider -> +X bridge into CW bolt hole -> back to (R, 0).
    // - n_holes == 1: upper outer arc [0..pi] -> (-X bridge to CW center bore if has_bore) ->
    //   lower outer arc [-pi..0] -> +X bridge into CW bolt hole -> back to (R, 0).
    // Bridge twin vertices share `canon_idx` so the emitted 3D cap has zero duplicate vertices.
    let mut poly_pts: Vec<[f32; 2]> = Vec::with_capacity(k_arc * 4 + m + 12);
    let mut poly_kinds: Vec<PtKind> = Vec::with_capacity(k_arc * 4 + m + 12);
    let mut poly_canon: Vec<usize> = Vec::with_capacity(k_arc * 4 + m + 12);
    let mut unique_kinds: Vec<PtKind> = Vec::with_capacity(k_arc * 4 + m + 8);

    let push_new = |pt: [f32; 2],
                    kind: PtKind,
                    poly_pts: &mut Vec<[f32; 2]>,
                    poly_kinds: &mut Vec<PtKind>,
                    poly_canon: &mut Vec<usize>,
                    unique_kinds: &mut Vec<PtKind>|
     -> usize {
        let uid = unique_kinds.len();
        unique_kinds.push(kind);
        poly_pts.push(pt);
        poly_kinds.push(kind);
        poly_canon.push(uid);
        uid
    };
    let push_twin = |uid: usize,
                     pt: [f32; 2],
                     kind: PtKind,
                     poly_pts: &mut Vec<[f32; 2]>,
                     poly_kinds: &mut Vec<PtKind>,
                     poly_canon: &mut Vec<usize>| {
        poly_pts.push(pt);
        poly_kinds.push(kind);
        poly_canon.push(uid);
    };

    // Track explicit boundary vertex IDs (in `unique_kinds`) for crisp 3-wall stitching:
    // - outer_ring_ccw: CCW around origin from -alpha to +alpha (or full circle for n==1)
    // - bore_ring_cw: CW around origin from +alpha to -alpha (or full circle for n==1)
    // - hole_ring_cw: CW around (bcr, 0)
    let mut outer_upper_ids: Vec<usize> = Vec::with_capacity(k_arc + 1);
    let mut outer_lower_ids: Vec<usize> = Vec::with_capacity(k_arc + 1);
    let mut bore_ring_cw_ids: Vec<usize> = Vec::new();
    let mut hole_ring_cw_ids: Vec<usize> = Vec::with_capacity(m + 1);

    // 1. Upper outer arc: theta = 0 .. +alpha
    let u_outer_start = push_new(
        [r_out as f32, 0.0],
        PtKind::Interior(r_out, 0.0),
        &mut poly_pts,
        &mut poly_kinds,
        &mut poly_canon,
        &mut unique_kinds,
    );
    outer_upper_ids.push(u_outer_start);
    for i in 1..k_arc {
        let t = alpha * (i as f64) / (k_arc as f64);
        let (x, y) = (r_out * t.cos(), r_out * t.sin());
        let uid = push_new(
            [x as f32, y as f32],
            PtKind::Interior(x, y),
            &mut poly_pts,
            &mut poly_kinds,
            &mut poly_canon,
            &mut unique_kinds,
        );
        outer_upper_ids.push(uid);
    }

    if n_holes >= 2 {
        let (sin_a, cos_a) = alpha.sin_cos();
        let u_top_out = push_new(
            [(r_out * cos_a) as f32, (r_out * sin_a) as f32],
            PtKind::TopDivider(r_out),
            &mut poly_pts,
            &mut poly_kinds,
            &mut poly_canon,
            &mut unique_kinds,
        );
        outer_upper_ids.push(u_top_out);

        // 2. Inner bore arc (+alpha down to -alpha, CW around origin) or AtOrigin
        if has_bore {
            let u_top_bore = push_new(
                [(bore_r * cos_a) as f32, (bore_r * sin_a) as f32],
                PtKind::TopDivider(bore_r),
                &mut poly_pts,
                &mut poly_kinds,
                &mut poly_canon,
                &mut unique_kinds,
            );
            bore_ring_cw_ids.push(u_top_bore);
            for i in (1..k_arc).rev() {
                let t = alpha * (i as f64) / (k_arc as f64);
                let (x, y) = (bore_r * t.cos(), bore_r * t.sin());
                let uid = push_new(
                    [x as f32, y as f32],
                    PtKind::Interior(x, y),
                    &mut poly_pts,
                    &mut poly_kinds,
                    &mut poly_canon,
                    &mut unique_kinds,
                );
                bore_ring_cw_ids.push(uid);
            }
            let u_mid_bore = push_new(
                [bore_r as f32, 0.0],
                PtKind::Interior(bore_r, 0.0),
                &mut poly_pts,
                &mut poly_kinds,
                &mut poly_canon,
                &mut unique_kinds,
            );
            bore_ring_cw_ids.push(u_mid_bore);
            for i in 1..k_arc {
                let t = alpha * (i as f64) / (k_arc as f64);
                let (x, y) = (bore_r * t.cos(), -bore_r * t.sin());
                let uid = push_new(
                    [x as f32, y as f32],
                    PtKind::Interior(x, y),
                    &mut poly_pts,
                    &mut poly_kinds,
                    &mut poly_canon,
                    &mut unique_kinds,
                );
                bore_ring_cw_ids.push(uid);
            }
            let u_bot_bore = push_new(
                [(bore_r * cos_a) as f32, (-bore_r * sin_a) as f32],
                PtKind::BotDivider(bore_r),
                &mut poly_pts,
                &mut poly_kinds,
                &mut poly_canon,
                &mut unique_kinds,
            );
            bore_ring_cw_ids.push(u_bot_bore);
        } else {
            push_new(
                [0.0, 0.0],
                PtKind::AtOrigin,
                &mut poly_pts,
                &mut poly_kinds,
                &mut poly_canon,
                &mut unique_kinds,
            );
        }

        // 3. Lower outer arc (-alpha up to 0, CCW around origin)
        let u_bot_out = push_new(
            [(r_out * cos_a) as f32, (-r_out * sin_a) as f32],
            PtKind::BotDivider(r_out),
            &mut poly_pts,
            &mut poly_kinds,
            &mut poly_canon,
            &mut unique_kinds,
        );
        outer_lower_ids.push(u_bot_out);
        for i in (1..k_arc).rev() {
            let t = alpha * (i as f64) / (k_arc as f64);
            let (x, y) = (r_out * t.cos(), -r_out * t.sin());
            let uid = push_new(
                [x as f32, y as f32],
                PtKind::Interior(x, y),
                &mut poly_pts,
                &mut poly_kinds,
                &mut poly_canon,
                &mut unique_kinds,
            );
            outer_lower_ids.push(uid);
        }
        outer_lower_ids.push(u_outer_start);
    } else {
        // n_holes == 1: (-R, 0) on -X axis
        let u_neg_out = push_new(
            [(-r_out) as f32, 0.0],
            PtKind::Interior(-r_out, 0.0),
            &mut poly_pts,
            &mut poly_kinds,
            &mut poly_canon,
            &mut unique_kinds,
        );
        outer_upper_ids.push(u_neg_out);

        if has_bore {
            // -X bridge from (-R, 0) to (-bore_r, 0), CW full bore loop, and bridge back to (-R, 0)
            let bore_segs = (k_arc * 2).max(24);
            let u_neg_bore = push_new(
                [(-bore_r) as f32, 0.0],
                PtKind::Interior(-bore_r, 0.0),
                &mut poly_pts,
                &mut poly_kinds,
                &mut poly_canon,
                &mut unique_kinds,
            );
            bore_ring_cw_ids.push(u_neg_bore);
            for k in 1..bore_segs {
                let t = std::f64::consts::PI - std::f64::consts::TAU * (k as f64) / (bore_segs as f64);
                let (x, y) = (bore_r * t.cos(), bore_r * t.sin());
                let uid = push_new(
                    [x as f32, y as f32],
                    PtKind::Interior(x, y),
                    &mut poly_pts,
                    &mut poly_kinds,
                    &mut poly_canon,
                    &mut unique_kinds,
                );
                bore_ring_cw_ids.push(uid);
            }
            bore_ring_cw_ids.push(u_neg_bore);
            // Close bore loop back to (-bore_r, 0) then bridge back to (-R, 0)
            push_twin(
                u_neg_bore,
                [(-bore_r) as f32, 0.0],
                PtKind::Interior(-bore_r, 0.0),
                &mut poly_pts,
                &mut poly_kinds,
                &mut poly_canon,
            );
            push_twin(
                u_neg_out,
                [(-r_out) as f32, 0.0],
                PtKind::Interior(-r_out, 0.0),
                &mut poly_pts,
                &mut poly_kinds,
                &mut poly_canon,
            );
        }

        // Lower outer arc (-pi up to 0)
        outer_lower_ids.push(u_neg_out);
        for i in (1..k_arc).rev() {
            let t = alpha * (i as f64) / (k_arc as f64);
            let (x, y) = (r_out * t.cos(), -r_out * t.sin());
            let uid = push_new(
                [x as f32, y as f32],
                PtKind::Interior(x, y),
                &mut poly_pts,
                &mut poly_kinds,
                &mut poly_canon,
                &mut unique_kinds,
            );
            outer_lower_ids.push(uid);
        }
        outer_lower_ids.push(u_outer_start);
    }

    // 4. +X bridge from (R, 0) -> (bcr + hr, 0), CW bolt hole loop, back to (R, 0) (implicit closing edge)
    push_twin(
        u_outer_start,
        [r_out as f32, 0.0],
        PtKind::Interior(r_out, 0.0),
        &mut poly_pts,
        &mut poly_kinds,
        &mut poly_canon,
    );
    let u_hole_start = push_new(
        [(bcr + hr) as f32, 0.0],
        PtKind::Interior(bcr + hr, 0.0),
        &mut poly_pts,
        &mut poly_kinds,
        &mut poly_canon,
        &mut unique_kinds,
    );
    hole_ring_cw_ids.push(u_hole_start);
    for k in 1..m {
        let phi = -std::f64::consts::TAU * (k as f64) / (m as f64);
        let (x, y) = (bcr + hr * phi.cos(), hr * phi.sin());
        let uid = push_new(
            [x as f32, y as f32],
            PtKind::Interior(x, y),
            &mut poly_pts,
            &mut poly_kinds,
            &mut poly_canon,
            &mut unique_kinds,
        );
        hole_ring_cw_ids.push(uid);
    }
    hole_ring_cw_ids.push(u_hole_start);
    push_twin(
        u_hole_start,
        [(bcr + hr) as f32, 0.0],
        PtKind::Interior(bcr + hr, 0.0),
        &mut poly_pts,
        &mut poly_kinds,
        &mut poly_canon,
    );

    // Triangulate the canonical bridged sector ONCE in f64 and map through `poly_canon`
    // so bridge twin vertices share identical 3D indices (zero duplicate vertices).
    let raw_tris = crate::industrial::triangulate_ccw_polygon_2d(&poly_pts);
    let sector_tris: Vec<[u32; 3]> = raw_tris
        .into_iter()
        .filter_map(|[a, b, c_i]| {
            let ua = poly_canon[a] as u32;
            let ub = poly_canon[b] as u32;
            let uc = poly_canon[c_i] as u32;
            if ua != ub && ub != uc && uc != ua {
                Some([ua, ub, uc])
            } else {
                None
            }
        })
        .collect();

    // Combine lower + upper outer arc into a single CCW sequence from -alpha to +alpha
    let mut outer_arc_ccw_ids: Vec<usize> =
        Vec::with_capacity(outer_lower_ids.len() + outer_upper_ids.len());
    outer_arc_ccw_ids.extend_from_slice(&outer_lower_ids);
    outer_arc_ccw_ids.extend_from_slice(&outer_upper_ids[1..]);

    let u_len = unique_kinds.len();
    let est_verts = n_holes * (u_len * 2 + (outer_arc_ccw_ids.len() + bore_ring_cw_ids.len() + hole_ring_cw_ids.len()) * 2);
    let est_indices = n_holes * (sector_tris.len() * 6 + (outer_arc_ccw_ids.len() + bore_ring_cw_ids.len() + hole_ring_cw_ids.len()) * 6);
    let mut mesh = Mesh::with_capacity(est_verts, est_indices);

    // Precompute exact f64 divider unit vectors for every inter-sector seam.
    let div_dirs: Vec<(f64, f64)> = (0..n_holes)
        .map(|s| {
            let ang = ((2 * s + 1) as f64) * std::f64::consts::PI / (n_holes as f64);
            (ang.cos(), ang.sin())
        })
        .collect();

    for s in 0..n_holes {
        let sector_ang = std::f64::consts::TAU * (s as f64) / (n_holes as f64);
        let (sin_a, cos_a) = sector_ang.sin_cos();
        let rot_f64 = |x: f64, y: f64| -> Vec2 {
            Vec2::new(
                (x * cos_a - y * sin_a) as f32,
                (x * sin_a + y * cos_a) as f32,
            )
        };
        let top_div_idx = s;
        let bot_div_idx = (s + n_holes - 1) % n_holes;
        let world_pts: Vec<Vec2> = unique_kinds
            .iter()
            .map(|&kind| match kind {
                PtKind::AtOrigin => Vec2::ZERO,
                PtKind::TopDivider(r) => {
                    let (dx, dy) = div_dirs[top_div_idx];
                    Vec2::new((r * dx) as f32, (r * dy) as f32)
                }
                PtKind::BotDivider(r) => {
                    let (dx, dy) = div_dirs[bot_div_idx];
                    Vec2::new((r * dx) as f32, (r * dy) as f32)
                }
                PtKind::Interior(x, y) => rot_f64(x, y),
            })
            .collect();
        let sector_hole_center = rot_f64(bcr, 0.0);

        // 1. Top cap (+Z, CCW)
        let top_base = mesh.vertex_count() as u32;
        for &w in &world_pts {
            mesh.push_vertex([c.x + w.x, c.y + w.y, c.z + half_h], [0.0, 0.0, 1.0], color);
        }
        for &[a, b, c_i] in &sector_tris {
            mesh.push_triangle(top_base + a, top_base + b, top_base + c_i);
        }

        // 2. Bottom cap (-Z, reversed winding)
        let bot_base = mesh.vertex_count() as u32;
        for &w in &world_pts {
            mesh.push_vertex([c.x + w.x, c.y + w.y, c.z - half_h], [0.0, 0.0, -1.0], color);
        }
        for &[a, b, c_i] in &sector_tris {
            mesh.push_triangle(bot_base + a, bot_base + c_i, bot_base + b);
        }

        // 3. Outer cylindrical rim wall (outer_arc_ccw_ids runs CCW around origin -> outward normals)
        for pair in outer_arc_ccw_ids.windows(2) {
            let w0 = world_pts[pair[0]];
            let w1 = world_pts[pair[1]];
            let n0 = w0.normalize_or_zero();
            let n1 = w1.normalize_or_zero();
            let v0 = mesh.push_vertex([c.x + w0.x, c.y + w0.y, c.z - half_h], [n0.x, n0.y, 0.0], color);
            let v1 = mesh.push_vertex([c.x + w0.x, c.y + w0.y, c.z + half_h], [n0.x, n0.y, 0.0], color);
            let v2 = mesh.push_vertex([c.x + w1.x, c.y + w1.y, c.z - half_h], [n1.x, n1.y, 0.0], color);
            let v3 = mesh.push_vertex([c.x + w1.x, c.y + w1.y, c.z + half_h], [n1.x, n1.y, 0.0], color);
            mesh.push_triangle(v0, v2, v3);
            mesh.push_triangle(v0, v3, v1);
        }

        // 4. Center bore cylindrical wall (bore_ring_cw_ids runs CW around origin -> inward normals)
        for pair in bore_ring_cw_ids.windows(2) {
            let w0 = world_pts[pair[0]];
            let w1 = world_pts[pair[1]];
            let n0 = (-w0).normalize_or_zero();
            let n1 = (-w1).normalize_or_zero();
            let v0 = mesh.push_vertex([c.x + w0.x, c.y + w0.y, c.z - half_h], [n0.x, n0.y, 0.0], color);
            let v1 = mesh.push_vertex([c.x + w0.x, c.y + w0.y, c.z + half_h], [n0.x, n0.y, 0.0], color);
            let v2 = mesh.push_vertex([c.x + w1.x, c.y + w1.y, c.z - half_h], [n1.x, n1.y, 0.0], color);
            let v3 = mesh.push_vertex([c.x + w1.x, c.y + w1.y, c.z + half_h], [n1.x, n1.y, 0.0], color);
            mesh.push_triangle(v0, v2, v3);
            mesh.push_triangle(v0, v3, v1);
        }

        // 5. Bolt hole cylindrical wall (hole_ring_cw_ids runs CW around hole center -> inward normals)
        for pair in hole_ring_cw_ids.windows(2) {
            let w0 = world_pts[pair[0]];
            let w1 = world_pts[pair[1]];
            let n0 = (sector_hole_center - w0).normalize_or_zero();
            let n1 = (sector_hole_center - w1).normalize_or_zero();
            let v0 = mesh.push_vertex([c.x + w0.x, c.y + w0.y, c.z - half_h], [n0.x, n0.y, 0.0], color);
            let v1 = mesh.push_vertex([c.x + w0.x, c.y + w0.y, c.z + half_h], [n0.x, n0.y, 0.0], color);
            let v2 = mesh.push_vertex([c.x + w1.x, c.y + w1.y, c.z - half_h], [n1.x, n1.y, 0.0], color);
            let v3 = mesh.push_vertex([c.x + w1.x, c.y + w1.y, c.z + half_h], [n1.x, n1.y, 0.0], color);
            mesh.push_triangle(v0, v2, v3);
            mesh.push_triangle(v0, v3, v1);
        }
    }

    mesh
}

// Avoid almost-coincident seams at cardinal meridians. Only exact quarter
// turns are snapped, so arbitrary near-axis geometry stays untouched.
pub(crate) fn circle_sample(i: usize, n: usize) -> (f32, f32) {
    let (s, c) = circle_sample64(i, n);
    (s as f32, c as f32)
}
fn circle_sample64(i: usize, n: usize) -> (f64, f64) {
    let phase = 4 * i as u64;
    if phase % n as u64 == 0 {
        return [(0., 1.), (1., 0.), (0., -1.), (-1., 0.)][(phase / n as u64 % 4) as usize];
    }
    (std::f64::consts::TAU * i as f64 / n as f64).sin_cos()
}

/// Generates a parametric torus in pure `f64` double precision (`GeoMesh`) lying in the XY plane.
pub fn build_torus_geo(
    major_radius: f64,
    minor_radius: f64,
    major_segments: u32,
    minor_segments: u32,
    center: [f64; 3],
    color: [u8; 3],
) -> crate::geo_kernel::GeoMesh {
    let maj = major_segments.max(3) as usize;
    let min = minor_segments.max(3) as usize;
    let mut mesh = crate::geo_kernel::GeoMesh::with_capacity(maj * min, maj * min * 6);

    for i in 0..maj {
        let (sin_u, cos_u) = circle_sample64(i, maj);
        for j in 0..min {
            let (sin_v, cos_v) = circle_sample64(j, min);
            let r = major_radius + minor_radius * cos_v;
            let pos = [
                center[0] + r * cos_u,
                center[1] + r * sin_u,
                center[2] + minor_radius * sin_v,
            ];
            let normal = [cos_v * cos_u, cos_v * sin_u, sin_v];
            mesh.push_vertex_with_mat(pos, normal, color, 0);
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

/// Generates a closed Z-aligned cylinder in pure `f64` double precision (`GeoMesh`).
pub fn build_cylinder_geo(
    radius: f64,
    height: f64,
    segments: u32,
    center: [f64; 3],
    color: [u8; 3],
) -> crate::geo_kernel::GeoMesh {
    let segs = segments.max(3) as usize;
    let half_h = height * 0.5;
    let mut mesh = crate::geo_kernel::GeoMesh::with_capacity(segs * 4 + 2, segs * 12);

    // Side wall
    let wall_base = mesh.vertex_count() as u32;
    for i in 0..segs {
        let (s, c) = circle_sample64(i, segs);
        let x = center[0] + radius * c;
        let y = center[1] + radius * s;
        mesh.push_vertex_with_mat([x, y, center[2] - half_h], [c, s, 0.0], color, 0);
        mesh.push_vertex_with_mat([x, y, center[2] + half_h], [c, s, 0.0], color, 0);
    }
    for i in 0..segs {
        let next = (i + 1) % segs;
        let b0 = wall_base + (i * 2) as u32;
        let t0 = b0 + 1;
        let b1 = wall_base + (next * 2) as u32;
        let t1 = b1 + 1;
        mesh.push_triangle(b0, b1, t1);
        mesh.push_triangle(b0, t1, t0);
    }

    // Top cap (+Z)
    let top_center = mesh.push_vertex_with_mat(
        [center[0], center[1], center[2] + half_h],
        [0.0, 0.0, 1.0],
        color,
        0,
    );
    let top_ring = mesh.vertex_count() as u32;
    for i in 0..segs {
        let (s, c) = circle_sample64(i, segs);
        mesh.push_vertex_with_mat(
            [
                center[0] + radius * c,
                center[1] + radius * s,
                center[2] + half_h,
            ],
            [0.0, 0.0, 1.0],
            color,
            0,
        );
    }
    for i in 0..segs {
        let next = (i + 1) % segs;
        mesh.push_triangle(top_center, top_ring + i as u32, top_ring + next as u32);
    }

    // Bottom cap (-Z)
    let bot_center = mesh.push_vertex_with_mat(
        [center[0], center[1], center[2] - half_h],
        [0.0, 0.0, -1.0],
        color,
        0,
    );
    let bot_ring = mesh.vertex_count() as u32;
    for i in 0..segs {
        let (s, c) = circle_sample64(i, segs);
        mesh.push_vertex_with_mat(
            [
                center[0] + radius * c,
                center[1] + radius * s,
                center[2] - half_h,
            ],
            [0.0, 0.0, -1.0],
            color,
            0,
        );
    }
    for i in 0..segs {
        let next = (i + 1) % segs;
        mesh.push_triangle(bot_center, bot_ring + next as u32, bot_ring + i as u32);
    }
    mesh
}

/// Generates an axis-aligned box in pure `f64` double precision (`GeoMesh`).
pub fn build_box_geo(
    size: [f64; 3],
    center: [f64; 3],
    color: [u8; 3],
) -> crate::geo_kernel::GeoMesh {
    let hx = size[0] * 0.5;
    let hy = size[1] * 0.5;
    let hz = size[2] * 0.5;
    let (cx, cy, cz) = (center[0], center[1], center[2]);
    let mut mesh = crate::geo_kernel::GeoMesh::with_capacity(24, 36);
    let faces: [([f64; 3], [[f64; 3]; 4]); 6] = [
        (
            [0.0, 0.0, 1.0],
            [
                [cx - hx, cy - hy, cz + hz],
                [cx + hx, cy - hy, cz + hz],
                [cx + hx, cy + hy, cz + hz],
                [cx - hx, cy + hy, cz + hz],
            ],
        ),
        (
            [0.0, 0.0, -1.0],
            [
                [cx - hx, cy + hy, cz - hz],
                [cx + hx, cy + hy, cz - hz],
                [cx + hx, cy - hy, cz - hz],
                [cx - hx, cy - hy, cz - hz],
            ],
        ),
        (
            [1.0, 0.0, 0.0],
            [
                [cx + hx, cy - hy, cz - hz],
                [cx + hx, cy + hy, cz - hz],
                [cx + hx, cy + hy, cz + hz],
                [cx + hx, cy - hy, cz + hz],
            ],
        ),
        (
            [-1.0, 0.0, 0.0],
            [
                [cx - hx, cy + hy, cz - hz],
                [cx - hx, cy - hy, cz - hz],
                [cx - hx, cy - hy, cz + hz],
                [cx - hx, cy + hy, cz + hz],
            ],
        ),
        (
            [0.0, 1.0, 0.0],
            [
                [cx + hx, cy + hy, cz - hz],
                [cx - hx, cy + hy, cz - hz],
                [cx - hx, cy + hy, cz + hz],
                [cx + hx, cy + hy, cz + hz],
            ],
        ),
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
    for (n, quad) in faces {
        let base = mesh.vertex_count() as u32;
        for p in quad {
            mesh.push_vertex_with_mat(p, n, color, 0);
        }
        mesh.push_triangle(base, base + 1, base + 2);
        mesh.push_triangle(base, base + 2, base + 3);
    }
    mesh
}
