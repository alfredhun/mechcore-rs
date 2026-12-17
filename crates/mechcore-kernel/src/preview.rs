//! Zero-GPU pure-Rust CPU 4-view studio preview renderer (Front / Right / Top / Isometric).
//!
//! Produces a standard lossless PNG (`image/png`) using zero external image or compression crates
//! (RFC 1951 stored-block DEFLATE + IEEE CRC32 + Adler32), enabling multimodal AI Agents to
//! visually inspect compiled zero-texture assets directly over MCP without a browser or GPU.

use crate::mesh::CompiledScene;
use crate::schema::Axis3;
use glam::{Mat4, Quat, Vec3};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Optional cross-section cutaway plane for inspecting internal cavities and wall thickness.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ClipPlane {
    pub axis: Axis3,
    pub pos: f32,
    #[serde(default = "default_keep_neg")]
    pub keep_negative: bool,
}

fn default_keep_neg() -> bool {
    true
}

struct OrthoView {
    right: Vec3,
    up: Vec3,
    forward: Vec3,
}

impl OrthoView {
    fn from_dir(view_dir: Vec3, world_up: Vec3) -> Self {
        let forward = view_dir.normalize_or_zero();
        let right = forward.cross(world_up).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        Self { right, up, forward }
    }
}

struct Framebuffer {
    width: usize,
    height: usize,
    rgb: Vec<u8>,
    depth: Vec<f32>,
}

impl Framebuffer {
    fn new_quadrant(width: usize, height: usize) -> Self {
        let pixels = width * height;
        let mut rgb = Vec::with_capacity(pixels * 3);
        let cx = (width as f32) * 0.5;
        let cy = (height as f32) * 0.5;
        for y in 0..height {
            let qy = y as f32 - cy;
            for x in 0..width {
                let qx = x as f32 - cx;
                let dist = ((qx * qx + qy * qy).sqrt() / cx.max(1.0)).min(1.4);
                let falloff = (1.0 - dist * 0.65).clamp(0.0, 1.0);
                rgb.push((15.0 + 19.0 * falloff) as u8);
                rgb.push((18.0 + 22.0 * falloff) as u8);
                rgb.push((26.0 + 28.0 * falloff) as u8);
            }
        }
        Self {
            width,
            height,
            rgb,
            depth: vec![f32::INFINITY; pixels],
        }
    }

    fn new(width: usize, height: usize, _bg: [u8; 3]) -> Self {
        let pixels = width * height;
        let mut rgb = Vec::with_capacity(pixels * 3);
        let half_w = (width as f32) * 0.5;
        let half_h = (height as f32) * 0.5;
        let q_w = half_w * 0.5;
        let q_h = half_h * 0.5;
        for y in 0..height {
            let qy = (y % (height / 2).max(1)) as f32 - q_h;
            for x in 0..width {
                let qx = (x % (width / 2).max(1)) as f32 - q_w;
                let dist = ((qx * qx + qy * qy).sqrt() / q_w.max(1.0)).min(1.4);
                let falloff = (1.0 - dist * 0.65).clamp(0.0, 1.0);
                let r = (15.0 + 19.0 * falloff) as u8;
                let g = (18.0 + 22.0 * falloff) as u8;
                let b = (26.0 + 28.0 * falloff) as u8;
                rgb.push(r);
                rgb.push(g);
                rgb.push(b);
            }
        }
        Self {
            width,
            height,
            rgb,
            depth: vec![f32::INFINITY; pixels],
        }
    }

    #[inline]
    fn set_pixel(&mut self, x: usize, y: usize, color: [u8; 3]) {
        if x < self.width && y < self.height {
            let idx = (y * self.width + x) * 3;
            self.rgb[idx] = color[0];
            self.rgb[idx + 1] = color[1];
            self.rgb[idx + 2] = color[2];
        }
    }

    /// Screen-space depth-based ambient occlusion (SSAO) for crisp crevice & joint contact shadows.
    fn apply_ssao(&mut self, world_radius: f32) {
        let w = self.width;
        let h = self.height;
        let dirs: [(isize, isize); 8] = [
            (1, 0), (-1, 0), (0, 1), (0, -1),
            (1, 1), (-1, 1), (1, -1), (-1, -1),
        ];
        let radii: [isize; 2] = [3, 6];
        let depth_scale = (world_radius * 0.045).max(1e-3);

        for y in 0..h {
            for x in 0..w {
                let pix = y * w + x;
                let z = self.depth[pix];
                if !z.is_finite() {
                    continue;
                }
                let mut occ = 0.0f32;
                let mut samples = 0.0f32;
                for &r in &radii {
                    for &(dx, dy) in &dirs {
                        let nx = x as isize + dx * r;
                        let ny = y as isize + dy * r;
                        if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                            continue;
                        }
                        let nz = self.depth[(ny as usize) * w + (nx as usize)];
                        if nz.is_finite() {
                            let dz = z - nz; // positive if neighbor is closer to camera
                            if dz > 0.0 {
                                let factor = (dz / depth_scale).min(1.0);
                                occ += factor * (1.0 / (r as f32 * 0.35));
                            }
                            samples += 1.0;
                        }
                    }
                }
                if samples > 0.0 {
                    let ao = (1.0 - (occ / samples) * 0.65).clamp(0.42, 1.0);
                    let idx = pix * 3;
                    self.rgb[idx] = ((self.rgb[idx] as f32) * ao) as u8;
                    self.rgb[idx + 1] = ((self.rgb[idx + 1] as f32) * ao) as u8;
                    self.rgb[idx + 2] = ((self.rgb[idx + 2] as f32) * ao) as u8;
                }
            }
        }
    }

    /// 2x2 box-filter downsample for 2x SSAA anti-aliasing.
    fn downsample_2x(&self) -> Framebuffer {
        let out_w = self.width / 2;
        let out_h = self.height / 2;
        let mut out_rgb = vec![0u8; out_w * out_h * 3];
        for y in 0..out_h {
            for x in 0..out_w {
                let sx = x * 2;
                let sy = y * 2;
                let i00 = (sy * self.width + sx) * 3;
                let i10 = (sy * self.width + sx + 1) * 3;
                let i01 = ((sy + 1) * self.width + sx) * 3;
                let i11 = ((sy + 1) * self.width + sx + 1) * 3;
                let oi = (y * out_w + x) * 3;
                for c in 0..3 {
                    let sum = self.rgb[i00 + c] as u16
                        + self.rgb[i10 + c] as u16
                        + self.rgb[i01 + c] as u16
                        + self.rgb[i11 + c] as u16;
                    out_rgb[oi + c] = (sum >> 2) as u8;
                }
            }
        }
        Framebuffer {
            width: out_w,
            height: out_h,
            rgb: out_rgb,
            depth: Vec::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn rasterize_triangle(
        &mut self,
        vp_x: usize,
        vp_y: usize,
        vp_w: usize,
        vp_h: usize,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        n0: Vec3,
        n1: Vec3,
        n2: Vec3,
        c0: [f32; 3],
        c1: [f32; 3],
        c2: [f32; 3],
        k0: f32,
        k1: f32,
        k2: f32,
        mat_id: u8,
        w_coord: [f32; 3],
        clip: Option<ClipPlane>,
    ) {
        let min_x = p0[0].min(p1[0]).min(p2[0]).floor().max(0.0) as usize;
        let max_x = (p0[0].max(p1[0]).max(p2[0]).ceil() as usize).min(vp_w.saturating_sub(1));
        let min_y = p0[1].min(p1[1]).min(p2[1]).floor().max(0.0) as usize;
        let max_y = (p0[1].max(p1[1]).max(p2[1]).ceil() as usize).min(vp_h.saturating_sub(1));

        let edge = |ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32| -> f32 {
            (px - ax) * (by - ay) - (py - ay) * (bx - ax)
        };

        let area = edge(p0[0], p0[1], p1[0], p1[1], p2[0], p2[1]);
        if area.abs() < 1e-5 {
            return;
        }
        let inv_area = 1.0 / area;
        // Geometric screen-space winding: front-facing CCW triangles yield area > 0, backfaces area < 0.
        let is_backface = area < 0.0;

        // Two-light studio setup in view space
        let l1 = Vec3::new(0.45, 0.55, 0.70).normalize();
        let l2 = Vec3::new(-0.65, -0.30, 0.50).normalize();
        let view_v = Vec3::Z;
        let half_v = (l1 + view_v).normalize();

        for y in min_y..=max_y {
            let py = y as f32 + 0.5;
            for x in min_x..=max_x {
                let px = x as f32 + 0.5;
                let w0 = edge(p1[0], p1[1], p2[0], p2[1], px, py) * inv_area;
                let w1 = edge(p2[0], p2[1], p0[0], p0[1], px, py) * inv_area;
                let w2 = 1.0 - w0 - w1;
                if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                    continue;
                }

                if let Some(cp) = clip {
                    let wc = w0 * w_coord[0] + w1 * w_coord[1] + w2 * w_coord[2];
                    let discard = if cp.keep_negative { wc > cp.pos } else { wc < cp.pos };
                    if discard {
                        continue;
                    }
                }
                let z = w0 * p0[2] + w1 * p1[2] + w2 * p2[2];
                let gx = vp_x + x;
                let gy = vp_y + y;
                let pix = gy * self.width + gx;
                if z >= self.depth[pix] {
                    continue;
                }
                self.depth[pix] = z;

                let mut n = (n0 * w0 + n1 * w1 + n2 * w2).normalize_or_zero();
                if is_backface {
                    n = -n;
                }
                // Backface Stencil Trick: highlight sliced solid interiors in cutaway orange
                if clip.is_some() && is_backface {
                    let out_idx = pix * 3;
                    let shade = 0.65 + 0.35 * n.dot(l1).max(0.0);
                    self.rgb[out_idx] = (235.0 * shade) as u8;
                    self.rgb[out_idx + 1] = (108.0 * shade) as u8;
                    self.rgb[out_idx + 2] = (36.0 * shade) as u8;
                    continue;
                }
                let curv = (k0 * w0 + k1 * w1 + k2 * w2).clamp(0.0, 1.0);
                let wear = ((curv - 0.45) / 0.47).clamp(0.0, 1.0);

                let r_base = c0[0] * w0 + c1[0] * w1 + c2[0] * w2;
                let g_base = c0[1] * w0 + c1[1] * w1 + c2[1] * w2;
                let b_base = c0[2] * w0 + c1[2] * w1 + c2[2] * w2;

                let (r_out, g_out, b_out) = if mat_id == 7 {
                    // Emissive LED (headlights / taillights / wingtip nav lights)
                    ((r_base * 1.35).min(1.0), (g_base * 1.35).min(1.0), (b_base * 1.35).min(1.0))
                } else {
                    let (spec_pow, spec_k, wear_k, fres_k) = match mat_id {
                        1 => (96.0, 0.85, 0.25, 0.35),  // car_paint_clearcoat
                        2 => (128.0, 0.95, 0.10, 0.48), // tinted_glass
                        3 => (8.0, 0.06, 0.08, 0.04),   // matte_rubber
                        4 => (56.0, 0.60, 0.38, 0.20),  // anodized_aluminum
                        5 => (128.0, 1.00, 0.20, 0.40), // chrome
                        6 => (28.0, 0.24, 0.30, 0.12),  // dark_carbon
                        8 => (72.0, 0.78, 0.32, 0.25),  // copper
                        9 => (68.0, 0.74, 0.32, 0.22),  // brass
                        10 => (52.0, 0.58, 0.36, 0.20), // titanium
                        11 => (22.0, 0.22, 0.12, 0.10), // abs_plastic
                        12 => (14.0, 0.15, 0.42, 0.08), // cast_iron
                        13 => (110.0, 0.88, 0.08, 0.34),// ceramic
                        14 => (36.0, 0.34, 0.14, 0.16), // pcb_green
                        15 => (88.0, 0.76, 0.28, 0.30), // safety_yellow
                        16 => (10.0, 0.08, 0.08, 0.05), // wood_bark
                        17 => (18.0, 0.14, 0.05, 0.10), // foliage_leaf
                        18 => (6.0, 0.04, 0.04, 0.03),  // pu_foam
                        _ => (48.0, 0.55, 0.45, 0.18),  // brushed_steel
                    };
                    let r_t = r_base + (0.95 - r_base) * wear * wear_k;
                    let g_t = g_base + (0.97 - g_base) * wear * wear_k;
                    let b_t = b_base + (1.00 - b_base) * wear * wear_k;

                    // Zero-UV procedural micro-surface modulation
                    let micro = match mat_id {
                        0 | 10 => {
                            // Anisotropic brushed metal grain
                            let s = ((px * 0.85 + py * 0.25 + z * 0.05).sin() * 0.5 + 0.5) * 0.045;
                            0.97 + s
                        }
                        6 => {
                            // Woven carbon fiber diagonal micro-weave
                            let u = ((px + py) * 0.45).sin();
                            let v = ((px - py) * 0.45).sin();
                            0.95 + 0.06 * (u * v)
                        }
                        12 => {
                            // Cast iron subtle speckle
                            let h = (((gx as u32).wrapping_mul(73856093) ^ (gy as u32).wrapping_mul(19349663)) & 0xff) as f32 / 255.0;
                            0.94 + h * 0.08
                        }
                        _ => 1.0,
                    };

                    let diff = n.dot(l1).max(0.0) * 0.78 + n.dot(l2).max(0.0) * 0.34;
                    let ndh = n.dot(half_v).max(0.0);
                    let spec = if mat_id == 1 {
                        // Dual-lobe automotive/robot clearcoat specular
                        ndh.powf(18.0) * 0.22 + ndh.powf(spec_pow) * spec_k
                    } else {
                        ndh.powf(spec_pow) * spec_k
                    };
                    let fres = (1.0 - n.dot(view_v).max(0.0)).powi(3) * fres_k;
                    let lit = (0.24 + diff) * micro;
                    (
                        (r_t * lit + spec + fres).clamp(0.0, 1.0),
                        (g_t * lit + spec + fres).clamp(0.0, 1.0),
                        (b_t * lit + spec + fres).clamp(0.0, 1.0),
                    )
                };

                let out_idx = pix * 3;
                self.rgb[out_idx] = (r_out * 255.0) as u8;
                self.rgb[out_idx + 1] = (g_out * 255.0) as u8;
                self.rgb[out_idx + 2] = (b_out * 255.0) as u8;
            }
        }
    }
}

/// Renders a 2x2 studio contact sheet (Front / Right / Top / Isometric) as a lossless PNG.
pub fn render_four_view_png(scene: &CompiledScene, size_px: u32) -> Vec<u8> {
    render_four_view_png_with_clip(scene, size_px, None)
}

/// Renders a 2x2 studio contact sheet with an optional cross-section cutaway plane.
pub fn render_four_view_png_with_clip(
    scene: &CompiledScene,
    size_px: u32,
    clip: Option<ClipPlane>,
) -> Vec<u8> {
    let out_total = (size_px.clamp(128, 1536) & !1) as usize;
    let out_half = out_total / 2;
    let half = out_total; // 2x SSAA supersampling per quadrant

    let (min_arr, max_arr) = scene.compute_global_aabb();
    let min_v = Vec3::from_array(min_arr);
    let max_v = Vec3::from_array(max_arr);
    let center = (min_v + max_v) * 0.5;
    let radius = ((max_v - min_v).length() * 0.5).max(1.0);
    let scale = (half as f32 * 0.42) / radius;

    let views = [
        // Top-left: Front (-Y looking toward +Y, Z-up)
        (0usize, 0usize, OrthoView::from_dir(Vec3::Y, Vec3::Z)),
        // Top-right: Right (+X looking toward -X, Z-up)
        (out_half, 0usize, OrthoView::from_dir(Vec3::NEG_X, Vec3::Z)),
        // Bottom-left: Top (+Z looking down -Z, +Y up)
        (0usize, out_half, OrthoView::from_dir(Vec3::NEG_Z, Vec3::Y)),
        // Bottom-right: Isometric 3/4 view
        (out_half, out_half, OrthoView::from_dir(Vec3::new(-1.0, 1.0, -0.75), Vec3::Z)),
    ];

    let static_end = (scene.static_index_count as usize).min(scene.mesh.indices.len());
    let static_indices = &scene.mesh.indices[..static_end];

    let project = |p: Vec3, v: &OrthoView| -> [f32; 3] {
        let rel = p - center;
        let sx = rel.dot(v.right) * scale + (half as f32) * 0.5;
        let sy = (half as f32) * 0.5 - rel.dot(v.up) * scale;
        let sz = rel.dot(v.forward);
        [sx, sy, sz]
    };

    let project_normal = |n: Vec3, v: &OrthoView| -> Vec3 {
        Vec3::new(n.dot(v.right), n.dot(v.up), -n.dot(v.forward)).normalize_or_zero()
    };

    let render_view = |(dst_x, dst_y, view): &(usize, usize, OrthoView)| -> (usize, usize, Framebuffer) {
        let mut qfb = Framebuffer::new_quadrant(half, half);
        // 1. Static geometry
        for tri in static_indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let p0 = project(Vec3::from_array(scene.mesh.positions[i0]), view);
            let p1 = project(Vec3::from_array(scene.mesh.positions[i1]), view);
            let p2 = project(Vec3::from_array(scene.mesh.positions[i2]), view);
            let n0 = project_normal(Vec3::from_array(scene.mesh.normals[i0]), view);
            let n1 = project_normal(Vec3::from_array(scene.mesh.normals[i1]), view);
            let n2 = project_normal(Vec3::from_array(scene.mesh.normals[i2]), view);
            let col = |idx: usize| -> [f32; 3] {
                let c = scene.mesh.colors[idx];
                [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0]
            };
            let k0 = scene.mesh.curvatures.get(i0).copied().unwrap_or(0.0);
            let k1 = scene.mesh.curvatures.get(i1).copied().unwrap_or(0.0);
            let k2 = scene.mesh.curvatures.get(i2).copied().unwrap_or(0.0);
            qfb.rasterize_triangle(
                0,
                0,
                half,
                half,
                p0,
                p1,
                p2,
                n0,
                n1,
                n2,
                col(i0),
                col(i1),
                col(i2),
                k0,
                k1,
                k2,
                scene.mesh.material_ids.get(i0).copied().unwrap_or(0),
                if let Some(cp) = clip {
                    let ax = match cp.axis { Axis3::X => 0, Axis3::Y => 1, Axis3::Z => 2 };
                    [
                        scene.mesh.positions[i0][ax],
                        scene.mesh.positions[i1][ax],
                        scene.mesh.positions[i2][ax],
                    ]
                } else {
                    [0.0; 3]
                },
                clip,
            );
        }

        // 2. GPU instances (e.g. botanical leaves)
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
            let q = if raw_q.length_squared() > 1e-8 {
                raw_q.normalize()
            } else {
                Quat::IDENTITY
            };
            let mat = Mat4::from_scale_rotation_translation(
                Vec3::from_array(inst.scale),
                q,
                Vec3::from_array(inst.position),
            );
            let ic = [
                inst.color[0] as f32 / 255.0,
                inst.color[1] as f32 / 255.0,
                inst.color[2] as f32 / 255.0,
            ];

            let i_start = (slice.index_offset as usize).min(scene.mesh.indices.len());
            let i_end = i_start
                .saturating_add(slice.index_count as usize)
                .min(scene.mesh.indices.len());
            for tri in scene.mesh.indices[i_start..i_end].chunks_exact(3) {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                let w0 = mat.transform_point3(Vec3::from_array(scene.mesh.positions[i0]));
                let w1 = mat.transform_point3(Vec3::from_array(scene.mesh.positions[i1]));
                let w2 = mat.transform_point3(Vec3::from_array(scene.mesh.positions[i2]));
                let p0 = project(w0, view);
                let p1 = project(w1, view);
                let p2 = project(w2, view);
                let n0 = project_normal(q * Vec3::from_array(scene.mesh.normals[i0]), view);
                let n1 = project_normal(q * Vec3::from_array(scene.mesh.normals[i1]), view);
                let n2 = project_normal(q * Vec3::from_array(scene.mesh.normals[i2]), view);
                let mat_id = scene.mesh.material_ids.get(i0).copied().unwrap_or(3);
                qfb.rasterize_triangle(
                    0, 0, half, half, p0, p1, p2, n0, n1, n2, ic, ic, ic, 0.2, 0.2, 0.2,
                    mat_id,
                    if let Some(cp) = clip {
                        match cp.axis {
                            Axis3::X => [w0.x, w1.x, w2.x],
                            Axis3::Y => [w0.y, w1.y, w2.y],
                            Axis3::Z => [w0.z, w1.z, w2.z],
                        }
                    } else {
                        [0.0; 3]
                    },
                    clip,
                );
            }
        }

        qfb.apply_ssao(radius);
        let ds = qfb.downsample_2x();
        (*dst_x, *dst_y, ds)
    };

    // Parallelize all 4 orthographic viewports + SSAO + 2x SSAA downsample across CPU cores when enabled
    #[cfg(feature = "parallel")]
    let quadrants: Vec<(usize, usize, Framebuffer)> = views.par_iter().map(render_view).collect();
    #[cfg(not(feature = "parallel"))]
    let quadrants: Vec<(usize, usize, Framebuffer)> = views.iter().map(render_view).collect();

    let mut out_fb = Framebuffer::new(out_total, out_total, [18, 22, 30]);
    for (dst_x, dst_y, q) in quadrants {
        for y in 0..q.height {
            let src_row = y * q.width * 3;
            let dst_row = ((dst_y + y) * out_total + dst_x) * 3;
            out_fb.rgb[dst_row..dst_row + q.width * 3]
                .copy_from_slice(&q.rgb[src_row..src_row + q.width * 3]);
        }
    }

    // Subtle 1px studio crosshair separating the 4 orthographic quadrants
    let divider = [48, 54, 66];
    for x in 0..out_total {
        out_fb.set_pixel(x, out_half, divider);
    }
    for y in 0..out_total {
        out_fb.set_pixel(out_half, y, divider);
    }

    encode_rgb_png(out_total as u32, out_total as u32, &out_fb.rgb)
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let mut a = 1u32;
    let mut b = 0u32;
    for &byte in data {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

fn push_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(payload);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// Pure-Rust zero-dependency lossless RGB PNG encoder (zlib stored DEFLATE blocks).
fn encode_rgb_png(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    let row_bytes = (width as usize) * 3;
    let mut raw = Vec::with_capacity((row_bytes + 1) * (height as usize));
    for y in 0..(height as usize) {
        raw.push(0); // filter type 0 (None)
        let start = y * row_bytes;
        raw.extend_from_slice(&rgb[start..start + row_bytes]);
    }

    // Wrap raw scanlines in valid zlib stream with RFC 1951 stored blocks (max 65535 bytes/block)
    let mut zlib = Vec::with_capacity(raw.len() + (raw.len() / 65535 + 1) * 5 + 6);
    zlib.push(0x78); // CMF: DEFLATE, 32K window
    zlib.push(0x01); // FLG: no dict, check bits valid

    let mut pos = 0usize;
    while pos < raw.len() {
        let len = (raw.len() - pos).min(65535);
        let is_final = pos + len >= raw.len();
        zlib.push(if is_final { 0x01 } else { 0x00 });
        let l16 = len as u16;
        zlib.extend_from_slice(&l16.to_le_bytes());
        zlib.extend_from_slice(&(!l16).to_le_bytes());
        zlib.extend_from_slice(&raw[pos..pos + len]);
        pos += len;
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = Vec::with_capacity(zlib.len() + 64);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]); // PNG signature

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(2); // color type: Truecolor RGB
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace
    push_png_chunk(&mut png, b"IHDR", &ihdr);
    push_png_chunk(&mut png, b"IDAT", &zlib);
    push_png_chunk(&mut png, b"IEND", &[]);
    png
}
