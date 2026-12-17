//! 2D Dimensioned Engineering Drawing SVG Exporter (1200x900 4-Quadrant Layout).
//!
//! Extracts spatially-welded silhouette, boundary, and sharp crease edges (`< cos(25 deg)`)
//! from a `CompiledScene` and projects them into Front (XZ), Top (XY), Right (YZ), and
//! Isometric 3D views with centerlines, engineering dimension lines + arrowheads, and an
//! ISO-style title block.

use crate::mesh::CompiledScene;
use glam::{Mat4, Quat, Vec2, Vec3};
use std::collections::HashMap;
use std::fmt::Write as _;

fn xml_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

#[inline]
fn spatial_key(p: [f32; 3]) -> (i64, i64, i64) {
    (
        (p[0] * 1000.0).round() as i64,
        (p[1] * 1000.0).round() as i64,
        (p[2] * 1000.0).round() as i64,
    )
}

struct WeldedDrawingMesh {
    verts: Vec<Vec3>,
    tri_normals: Vec<Vec3>,
    edges: Vec<(usize, usize, Vec<usize>)>,
    triangle_count: usize,
}

fn build_welded_drawing_mesh(scene: &CompiledScene) -> WeldedDrawingMesh {
    let mut key_to_idx: HashMap<(i64, i64, i64), usize> = HashMap::new();
    let mut verts: Vec<Vec3> = Vec::new();
    let mut tri_normals: Vec<Vec3> = Vec::new();
    let mut edge_adj: HashMap<(usize, usize), Vec<usize>> = HashMap::new();

    let mut push_tri = |p0: Vec3, p1: Vec3, p2: Vec3| {
        if !p0.is_finite() || !p1.is_finite() || !p2.is_finite() {
            return;
        }
        let n = (p1 - p0).cross(p2 - p0);
        let len_sq = n.length_squared();
        if len_sq < 1e-10 {
            return;
        }
        let normal = n / len_sq.sqrt();

        let mut get_v = |p: Vec3| -> usize {
            let k = spatial_key(p.to_array());
            if let Some(&idx) = key_to_idx.get(&k) {
                idx
            } else {
                let idx = verts.len();
                verts.push(p);
                key_to_idx.insert(k, idx);
                idx
            }
        };

        let i0 = get_v(p0);
        let i1 = get_v(p1);
        let i2 = get_v(p2);
        if i0 == i1 || i1 == i2 || i2 == i0 {
            return;
        }

        let ti = tri_normals.len();
        tri_normals.push(normal);
        for (a, b) in [(i0, i1), (i1, i2), (i2, i0)] {
            let key = if a < b { (a, b) } else { (b, a) };
            edge_adj.entry(key).or_default().push(ti);
        }
    };

    let idx_len = scene.mesh.indices.len();
    let static_end = (scene.static_index_count as usize).min(idx_len);
    for tri in scene.mesh.indices[..static_end].chunks_exact(3) {
        let (Some(&a), Some(&b), Some(&c)) = (
            scene.mesh.positions.get(tri[0] as usize),
            scene.mesh.positions.get(tri[1] as usize),
            scene.mesh.positions.get(tri[2] as usize),
        ) else {
            continue;
        };
        push_tri(Vec3::from_array(a), Vec3::from_array(b), Vec3::from_array(c));
    }

    for inst in &scene.instances {
        let Some(slice) = scene.prototype_slices.get(inst.prototype_index as usize) else {
            continue;
        };
        let raw_q = Quat::from_xyzw(
            inst.rotation[0],
            inst.rotation[1],
            inst.rotation[2],
            inst.rotation[3],
        );
        let q = if raw_q.is_finite() && raw_q.length_squared() > 1e-8 {
            raw_q.normalize()
        } else {
            Quat::IDENTITY
        };
        let mat = Mat4::from_scale_rotation_translation(
            Vec3::from_array(inst.scale),
            q,
            Vec3::from_array(inst.position),
        );
        let flip = inst.scale[0] * inst.scale[1] * inst.scale[2] < 0.0;
        let i_start = (slice.index_offset as usize).min(idx_len);
        let i_end = i_start.saturating_add(slice.index_count as usize).min(idx_len);
        for tri in scene.mesh.indices[i_start..i_end].chunks_exact(3) {
            let (Some(&a), Some(&b), Some(&c)) = (
                scene.mesh.positions.get(tri[0] as usize),
                scene.mesh.positions.get(tri[1] as usize),
                scene.mesh.positions.get(tri[2] as usize),
            ) else {
                continue;
            };
            let p0 = mat.transform_point3(Vec3::from_array(a));
            let p1 = mat.transform_point3(Vec3::from_array(b));
            let p2 = mat.transform_point3(Vec3::from_array(c));
            if flip {
                push_tri(p0, p2, p1);
            } else {
                push_tri(p0, p1, p2);
            }
        }
    }

    let triangle_count = tri_normals.len();
    let edges: Vec<(usize, usize, Vec<usize>)> = edge_adj
        .into_iter()
        .map(|((a, b), adj)| (a, b, adj))
        .collect();

    WeldedDrawingMesh {
        verts,
        tri_normals,
        edges,
        triangle_count,
    }
}

struct ViewBox {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}

impl ViewBox {
    fn cx(&self) -> f32 {
        self.x + self.w * 0.5
    }
    fn cy(&self) -> f32 {
        self.y + self.h * 0.5
    }
}

/// Projects and renders visible & hidden feature edges for a view.
fn render_view_edges<F>(
    svg: &mut String,
    mesh: &WeldedDrawingMesh,
    view_dir: Vec3,
    project: F,
    cx: f32,
    cy: f32,
    scale: f32,
) where
    F: Fn(Vec3) -> Vec2,
{
    let crease_cos = 25.0_f32.to_radians().cos();
    let mut hidden_lines: Vec<(Vec2, Vec2)> = Vec::new();
    let mut visible_lines: Vec<(Vec2, Vec2)> = Vec::new();

    for &(ia, ib, ref adj) in &mesh.edges {
        let mut any_front = false;
        let mut any_back = false;
        for &ti in adj {
            let d = mesh.tri_normals[ti].dot(view_dir);
            if d > 1e-4 {
                any_front = true;
            } else if d < -1e-4 {
                any_back = true;
            }
        }

        let is_feature = if adj.len() != 2 {
            // Boundary or non-manifold edge
            true
        } else {
            let n0 = mesh.tri_normals[adj[0]];
            let n1 = mesh.tri_normals[adj[1]];
            let is_crease = n0.dot(n1) < crease_cos;
            let is_silhouette = any_front && any_back;
            is_crease || is_silhouette
        };

        if !is_feature {
            continue;
        }

        let ua = project(mesh.verts[ia]);
        let ub = project(mesh.verts[ib]);
        let sa = Vec2::new(cx + ua.x * scale, cy - ua.y * scale);
        let sb = Vec2::new(cx + ub.x * scale, cy - ub.y * scale);
        if (sb - sa).length_squared() < 0.04 {
            continue;
        }

        if any_front {
            visible_lines.push((sa, sb));
        } else {
            hidden_lines.push((sa, sb));
        }
    }

    if !hidden_lines.is_empty() {
        svg.push_str(
            "    <g stroke=\"#94a3b8\" stroke-width=\"0.7\" stroke-dasharray=\"4,3\" stroke-linecap=\"round\" fill=\"none\">\n",
        );
        for (a, b) in hidden_lines {
            let _ = writeln!(
                svg,
                "      <line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\"/>",
                a.x, a.y, b.x, b.y
            );
        }
        svg.push_str("    </g>\n");
    }

    if !visible_lines.is_empty() {
        svg.push_str(
            "    <g stroke=\"#111827\" stroke-width=\"1.3\" stroke-linecap=\"round\" fill=\"none\">\n",
        );
        for (a, b) in visible_lines {
            let _ = writeln!(
                svg,
                "      <line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\"/>",
                a.x, a.y, b.x, b.y
            );
        }
        svg.push_str("    </g>\n");
    }
}

/// Draws a horizontal engineering dimension line below a projected bounding box.
fn draw_horizontal_dimension(
    svg: &mut String,
    x0: f32,
    x1: f32,
    part_bottom_y: f32,
    offset: f32,
    label: &str,
) {
    let dim_y = part_bottom_y + offset;
    let ext_start = part_bottom_y + 4.0;
    let ext_end = dim_y + 6.0;
    let mid_x = (x0 + x1) * 0.5;
    let arrow = 6.5_f32;
    let half_h = 2.6_f32;

    svg.push_str("    <g stroke=\"#1e293b\" stroke-width=\"0.8\" fill=\"#1e293b\">\n");
    // Extension lines
    let _ = writeln!(
        svg,
        "      <line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"#64748b\"/>",
        x0, ext_start, x0, ext_end
    );
    let _ = writeln!(
        svg,
        "      <line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"#64748b\"/>",
        x1, ext_start, x1, ext_end
    );
    // Main dimension line
    let _ = writeln!(
        svg,
        "      <line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\"/>",
        x0, dim_y, x1, dim_y
    );
    // Left & right arrowheads
    let _ = writeln!(
        svg,
        "      <polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\"/>",
        x0, dim_y, x0 + arrow, dim_y - half_h, x0 + arrow, dim_y + half_h
    );
    let _ = writeln!(
        svg,
        "      <polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\"/>",
        x1, dim_y, x1 - arrow, dim_y - half_h, x1 - arrow, dim_y + half_h
    );
    // White label halo + text
    let label_w = (label.len() as f32 * 6.4).max(46.0) + 8.0;
    let _ = writeln!(
        svg,
        "      <rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"14\" fill=\"#ffffff\" stroke=\"none\"/>",
        mid_x - label_w * 0.5,
        dim_y - 7.5,
        label_w
    );
    let _ = writeln!(
        svg,
        "      <text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"10.5\" stroke=\"none\" fill=\"#0f172a\">{}</text>",
        mid_x,
        dim_y + 3.5,
        xml_escape(label)
    );
    svg.push_str("    </g>\n");
}

/// Draws a vertical engineering dimension line to the right of a projected bounding box.
fn draw_vertical_dimension(
    svg: &mut String,
    y_top: f32,
    y_bot: f32,
    part_right_x: f32,
    offset: f32,
    label: &str,
) {
    let dim_x = part_right_x + offset;
    let ext_start = part_right_x + 4.0;
    let ext_end = dim_x + 6.0;
    let mid_y = (y_top + y_bot) * 0.5;
    let arrow = 6.5_f32;
    let half_w = 2.6_f32;

    svg.push_str("    <g stroke=\"#1e293b\" stroke-width=\"0.8\" fill=\"#1e293b\">\n");
    // Extension lines
    let _ = writeln!(
        svg,
        "      <line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"#64748b\"/>",
        ext_start, y_top, ext_end, y_top
    );
    let _ = writeln!(
        svg,
        "      <line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"#64748b\"/>",
        ext_start, y_bot, ext_end, y_bot
    );
    // Main dimension line
    let _ = writeln!(
        svg,
        "      <line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\"/>",
        dim_x, y_top, dim_x, y_bot
    );
    // Top & bottom arrowheads
    let _ = writeln!(
        svg,
        "      <polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\"/>",
        dim_x, y_top, dim_x - half_w, y_top + arrow, dim_x + half_w, y_top + arrow
    );
    let _ = writeln!(
        svg,
        "      <polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\"/>",
        dim_x, y_bot, dim_x - half_w, y_bot - arrow, dim_x + half_w, y_bot - arrow
    );
    // Rotated vertical label with white halo
    let label_w = (label.len() as f32 * 6.4).max(46.0) + 8.0;
    let _ = writeln!(
        svg,
        "      <g transform=\"translate({:.2},{:.2}) rotate(-90)\">",
        dim_x, mid_y
    );
    let _ = writeln!(
        svg,
        "        <rect x=\"{:.2}\" y=\"-7.5\" width=\"{:.2}\" height=\"14\" fill=\"#ffffff\" stroke=\"none\"/>",
        -label_w * 0.5,
        label_w
    );
    let _ = writeln!(
        svg,
        "        <text x=\"0\" y=\"3.5\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"10.5\" stroke=\"none\" fill=\"#0f172a\">{}</text>",
        xml_escape(label)
    );
    svg.push_str("      </g>\n");
    svg.push_str("    </g>\n");
}

/// Draws horizontal and vertical engineering centerlines through `(cx, cy)`.
fn draw_centerlines(svg: &mut String, cx: f32, cy: f32, half_w: f32, half_h: f32) {
    let pad = 12.0;
    svg.push_str(
        "    <g stroke=\"#dc2626\" stroke-width=\"0.65\" stroke-dasharray=\"8,3,2,3\" opacity=\"0.75\">\n",
    );
    let _ = writeln!(
        svg,
        "      <line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\"/>",
        cx - half_w - pad,
        cy,
        cx + half_w + pad,
        cy
    );
    let _ = writeln!(
        svg,
        "      <line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\"/>",
        cx,
        cy - half_h - pad,
        cx,
        cy + half_h + pad
    );
    svg.push_str("    </g>\n");
}

fn format_scale_ratio(px_per_mm: f32) -> String {
    // Reference 1:1 drafting density ~= 3.78 px/mm (96 DPI)
    let ratio = px_per_mm / 3.7795_f32;
    if ratio >= 1.0 {
        format!("{:.2}:1", ratio)
    } else if ratio > 1e-4 {
        format!("1:{:.2}", 1.0 / ratio)
    } else {
        "NTS".to_string()
    }
}

/// Generates a 1200x900 4-quadrant dimensioned engineering drawing SVG (`Front (XZ)`,
/// `Top (XY)`, `Right (YZ)`, `Isometric 3D`) with ISO title block.
pub fn export_svg_drawing(scene: &CompiledScene, title: &str) -> String {
    let drawing_mesh = build_welded_drawing_mesh(scene);
    let (aabb_min, aabb_max) = scene.compute_global_aabb();
    let size = [
        (aabb_max[0] - aabb_min[0]).max(0.0),
        (aabb_max[1] - aabb_min[1]).max(0.0),
        (aabb_max[2] - aabb_min[2]).max(0.0),
    ];
    let mid = Vec3::new(
        (aabb_min[0] + aabb_max[0]) * 0.5,
        (aabb_min[1] + aabb_max[1]) * 0.5,
        (aabb_min[2] + aabb_max[2]) * 0.5,
    );

    // 4-quadrant layout above the ISO title block (y = 24..784)
    let top_view = ViewBox { x: 24.0, y: 24.0, w: 576.0, h: 380.0 };
    let iso_view = ViewBox { x: 600.0, y: 24.0, w: 576.0, h: 380.0 };
    let front_view = ViewBox { x: 24.0, y: 404.0, w: 576.0, h: 380.0 };
    let right_view = ViewBox { x: 600.0, y: 404.0, w: 576.0, h: 380.0 };

    // Shared orthographic scale leaving margin for labels and dimension lines
    let avail_w = 576.0 - 140.0;
    let avail_h = 380.0 - 120.0;
    let sx_top = avail_w / size[0].max(1e-3);
    let sy_top = avail_h / size[1].max(1e-3);
    let sx_front = avail_w / size[0].max(1e-3);
    let sy_front = avail_h / size[2].max(1e-3);
    let sx_right = avail_w / size[1].max(1e-3);
    let sy_right = avail_h / size[2].max(1e-3);
    let ortho_scale = sx_top
        .min(sy_top)
        .min(sx_front)
        .min(sy_front)
        .min(sx_right)
        .min(sy_right)
        .clamp(0.01, 200.0);

    // Isometric basis and independent fit scale
    let iso_dir = Vec3::new(1.0, -1.0, 0.85).normalize();
    let iso_right = Vec3::Z.cross(iso_dir).normalize();
    let iso_up = iso_dir.cross(iso_right).normalize();
    let mut iso_min = Vec2::splat(f32::INFINITY);
    let mut iso_max = Vec2::splat(f32::NEG_INFINITY);
    for &v in &drawing_mesh.verts {
        let d = v - mid;
        let p2 = Vec2::new(d.dot(iso_right), d.dot(iso_up));
        iso_min = iso_min.min(p2);
        iso_max = iso_max.max(p2);
    }
    let (iso_center_offset, iso_scale) = if iso_min.is_finite() && iso_max.is_finite() {
        let span = (iso_max - iso_min).max(Vec2::splat(1e-3));
        let sc = ((576.0 - 100.0) / span.x)
            .min((380.0 - 90.0) / span.y)
            .clamp(0.01, 200.0);
        ((iso_min + iso_max) * 0.5, sc)
    } else {
        (Vec2::ZERO, ortho_scale)
    };

    let display_title = if title.trim().is_empty() {
        scene.asset_id.as_str()
    } else {
        title.trim()
    };

    let mut svg = String::with_capacity(32768);
    svg.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    svg.push_str(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1200\" height=\"900\" viewBox=\"0 0 1200 900\">\n",
    );
    // White drafting sheet background & frames
    svg.push_str("  <rect x=\"0\" y=\"0\" width=\"1200\" height=\"900\" fill=\"#ffffff\"/>\n");
    svg.push_str(
        "  <rect x=\"14\" y=\"14\" width=\"1172\" height=\"872\" fill=\"none\" stroke=\"#0f172a\" stroke-width=\"2\"/>\n",
    );
    svg.push_str(
        "  <rect x=\"24\" y=\"24\" width=\"1152\" height=\"852\" fill=\"none\" stroke=\"#334155\" stroke-width=\"1\"/>\n",
    );
    // Quadrant dividers
    svg.push_str(
        "  <g stroke=\"#cbd5e1\" stroke-width=\"0.8\">\n    <line x1=\"600\" y1=\"24\" x2=\"600\" y2=\"784\"/>\n    <line x1=\"24\" y1=\"404\" x2=\"1176\" y2=\"404\"/>\n    <line x1=\"24\" y1=\"784\" x2=\"1176\" y2=\"784\"/>\n  </g>\n",
    );

    // Quadrant labels
    let view_labels = [
        (&top_view, "TOP (XY)"),
        (&iso_view, "ISOMETRIC 3D"),
        (&front_view, "FRONT (XZ)"),
        (&right_view, "RIGHT (YZ)"),
    ];
    for (vb, lbl) in view_labels {
        let _ = writeln!(
            svg,
            "  <text x=\"{:.1}\" y=\"{:.1}\" font-family=\"sans-serif\" font-size=\"12\" font-weight=\"700\" fill=\"#334155\" letter-spacing=\"0.8\">{lbl}</text>",
            vb.x + 14.0,
            vb.y + 22.0
        );
    }

    // 1. TOP VIEW (XY) — looking from +Z
    {
        let cx = top_view.cx() - 18.0;
        let cy = top_view.cy() - 8.0;
        let hw = size[0] * 0.5 * ortho_scale;
        let hh = size[1] * 0.5 * ortho_scale;
        svg.push_str("  <g id=\"view-top\">\n");
        draw_centerlines(&mut svg, cx, cy, hw, hh);
        render_view_edges(
            &mut svg,
            &drawing_mesh,
            Vec3::Z,
            |p| Vec2::new(p.x - mid.x, p.y - mid.y),
            cx,
            cy,
            ortho_scale,
        );
        draw_horizontal_dimension(
            &mut svg,
            cx - hw,
            cx + hw,
            cy + hh,
            24.0,
            &format!("L {:.2} mm", size[0]),
        );
        draw_vertical_dimension(
            &mut svg,
            cy - hh,
            cy + hh,
            cx + hw,
            26.0,
            &format!("W {:.2} mm", size[1]),
        );
        svg.push_str("  </g>\n");
    }

    // 2. ISOMETRIC 3D VIEW
    {
        let cx = iso_view.cx();
        let cy = iso_view.cy() + 6.0;
        svg.push_str("  <g id=\"view-isometric\">\n");
        render_view_edges(
            &mut svg,
            &drawing_mesh,
            iso_dir,
            |p| {
                let d = p - mid;
                Vec2::new(
                    d.dot(iso_right) - iso_center_offset.x,
                    d.dot(iso_up) - iso_center_offset.y,
                )
            },
            cx,
            cy,
            iso_scale,
        );
        svg.push_str("  </g>\n");
    }

    // 3. FRONT VIEW (XZ) — looking from -Y
    {
        let cx = front_view.cx() - 18.0;
        let cy = front_view.cy() - 8.0;
        let hw = size[0] * 0.5 * ortho_scale;
        let hh = size[2] * 0.5 * ortho_scale;
        svg.push_str("  <g id=\"view-front\">\n");
        draw_centerlines(&mut svg, cx, cy, hw, hh);
        render_view_edges(
            &mut svg,
            &drawing_mesh,
            Vec3::NEG_Y,
            |p| Vec2::new(p.x - mid.x, p.z - mid.z),
            cx,
            cy,
            ortho_scale,
        );
        draw_horizontal_dimension(
            &mut svg,
            cx - hw,
            cx + hw,
            cy + hh,
            24.0,
            &format!("L {:.2} mm", size[0]),
        );
        draw_vertical_dimension(
            &mut svg,
            cy - hh,
            cy + hh,
            cx + hw,
            26.0,
            &format!("H {:.2} mm", size[2]),
        );
        svg.push_str("  </g>\n");
    }

    // 4. RIGHT VIEW (YZ) — looking from +X
    {
        let cx = right_view.cx() - 18.0;
        let cy = right_view.cy() - 8.0;
        let hw = size[1] * 0.5 * ortho_scale;
        let hh = size[2] * 0.5 * ortho_scale;
        svg.push_str("  <g id=\"view-right\">\n");
        draw_centerlines(&mut svg, cx, cy, hw, hh);
        render_view_edges(
            &mut svg,
            &drawing_mesh,
            Vec3::X,
            |p| Vec2::new(p.y - mid.y, p.z - mid.z),
            cx,
            cy,
            ortho_scale,
        );
        draw_horizontal_dimension(
            &mut svg,
            cx - hw,
            cx + hw,
            cy + hh,
            24.0,
            &format!("W {:.2} mm", size[1]),
        );
        draw_vertical_dimension(
            &mut svg,
            cy - hh,
            cy + hh,
            cx + hw,
            26.0,
            &format!("H {:.2} mm", size[2]),
        );
        svg.push_str("  </g>\n");
    }

    // ISO Title Block (y = 784..876)
    let scale_str = format_scale_ratio(ortho_scale);
    let envelope_str = format!("{:.2} x {:.2} x {:.2} mm", size[0], size[1], size[2]);
    let tri_count = drawing_mesh.triangle_count;
    let part_count = scene.parts.len();

    svg.push_str("  <g id=\"iso-title-block\">\n");
    svg.push_str(
        "    <rect x=\"24\" y=\"784\" width=\"1152\" height=\"92\" fill=\"#f8fafc\" stroke=\"#0f172a\" stroke-width=\"1.2\"/>\n",
    );
    // Title block cell dividers
    svg.push_str(
        "    <g stroke=\"#334155\" stroke-width=\"0.9\">\n      <line x1=\"460\" y1=\"784\" x2=\"460\" y2=\"876\"/>\n      <line x1=\"740\" y1=\"784\" x2=\"740\" y2=\"876\"/>\n      <line x1=\"960\" y1=\"784\" x2=\"960\" y2=\"876\"/>\n      <line x1=\"460\" y1=\"830\" x2=\"1176\" y2=\"830\"/>\n    </g>\n",
    );
    // Left cell: Title & generator
    svg.push_str(
        "    <text x=\"38\" y=\"805\" font-family=\"sans-serif\" font-size=\"10\" fill=\"#64748b\">DRAWING TITLE</text>\n",
    );
    let _ = writeln!(
        svg,
        "    <text x=\"38\" y=\"832\" font-family=\"sans-serif\" font-size=\"18\" font-weight=\"700\" fill=\"#0f172a\">{}</text>",
        xml_escape(display_title)
    );
    let _ = writeln!(
        svg,
        "    <text x=\"38\" y=\"860\" font-family=\"monospace\" font-size=\"11\" fill=\"#475569\">MechCore-RS v1.5.7 | Asset: {}</text>",
        xml_escape(&scene.asset_id)
    );

    // Mid-left cell: Overall L x W x H & Units
    svg.push_str(
        "    <text x=\"474\" y=\"803\" font-family=\"sans-serif\" font-size=\"9.5\" fill=\"#64748b\">OVERALL ENVELOPE (L x W x H)</text>\n",
    );
    let _ = writeln!(
        svg,
        "    <text x=\"474\" y=\"821\" font-family=\"monospace\" font-size=\"12\" font-weight=\"700\" fill=\"#0f172a\">{envelope_str}</text>"
    );
    svg.push_str(
        "    <text x=\"474\" y=\"848\" font-family=\"sans-serif\" font-size=\"9.5\" fill=\"#64748b\">UNITS / PROJECTION</text>\n",
    );
    svg.push_str(
        "    <text x=\"474\" y=\"866\" font-family=\"monospace\" font-size=\"12\" fill=\"#0f172a\">mm | Third-Angle (Z-Up)</text>\n",
    );

    // Mid-right cell: Scale & Mesh stats
    svg.push_str(
        "    <text x=\"754\" y=\"803\" font-family=\"sans-serif\" font-size=\"9.5\" fill=\"#64748b\">SCALE</text>\n",
    );
    let _ = writeln!(
        svg,
        "    <text x=\"754\" y=\"821\" font-family=\"monospace\" font-size=\"12\" font-weight=\"700\" fill=\"#0f172a\">{scale_str}</text>"
    );
    svg.push_str(
        "    <text x=\"754\" y=\"848\" font-family=\"sans-serif\" font-size=\"9.5\" fill=\"#64748b\">TRIANGLES / PARTS</text>\n",
    );
    let _ = writeln!(
        svg,
        "    <text x=\"754\" y=\"866\" font-family=\"monospace\" font-size=\"12\" fill=\"#0f172a\">{tri_count} tris | {part_count} parts</text>"
    );

    // Far-right cell: Material & Sheet
    svg.push_str(
        "    <text x=\"974\" y=\"803\" font-family=\"sans-serif\" font-size=\"9.5\" fill=\"#64748b\">MATERIAL PRESET</text>\n",
    );
    let _ = writeln!(
        svg,
        "    <text x=\"974\" y=\"821\" font-family=\"monospace\" font-size=\"12\" fill=\"#0f172a\">{}</text>",
        xml_escape(&scene.material_preset)
    );
    svg.push_str(
        "    <text x=\"974\" y=\"848\" font-family=\"sans-serif\" font-size=\"9.5\" fill=\"#64748b\">SHEET / STANDARD</text>\n",
    );
    svg.push_str(
        "    <text x=\"974\" y=\"866\" font-family=\"monospace\" font-size=\"12\" fill=\"#0f172a\">1/1 | ISO 7200</text>\n",
    );

    svg.push_str("  </g>\n");
    svg.push_str("</svg>\n");
    svg
}
