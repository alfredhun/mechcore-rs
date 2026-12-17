//! Pure-Rust ordinary photo/image to declarative MechCore-RS JSON code-ification (v1.0).
//!
//! Ported & unified from MechVision's `lathe_reconstructor.py` and `lighting_estimator.py`:
//! - Reads `.png`, `.jpg`, or `.bmp` images using the 100% pure-Rust `image` crate (MIT/Apache-2.0).
//! - Preserves PNG alpha transparency (`alpha < 128` treated as background when present),
//!   falling back to adaptive border-median background segmentation for opaque images.
//! - Extracts dominant sRGB color & estimates studio lighting preset from image luminance/warmth.
//! - Emits clean, human-editable `AssetDocument` JSON code in 3 modes:
//!   - `"revolve"`: Symmetric 360-degree lathe profile (`FeatureOp::Revolve`)
//!   - `"extrude"`: Silhouetted 2D contour extrusion (`FeatureOp::Extrude`)
//!   - `"loft"`: Multi-station Super-Ellipse loft matching side-view silhouette (`FeatureOp::Loft`)

use crate::schema::{AssetDocument, Axis3, FeatureOp, LoftSection};
use std::collections::HashMap;
#[cfg(feature = "image-io")]
use std::path::Path;

/// Result of converting an ordinary image into declarative MechCore-RS JSON code.
#[derive(Debug, Clone)]
pub struct ImageCodeResult {
    pub document: AssetDocument,
    pub lighting_preset: String,
    pub dominant_rgb: [u8; 3],
    pub foreground_ratio: f32,
}

/// Estimates the best studio lighting preset from image brightness and warm/cool balance.
fn estimate_lighting_preset(rgb_pixels: &[[u8; 3]]) -> String {
    if rgb_pixels.is_empty() {
        return "industrial_studio".to_string();
    }
    let mut r_sum = 0.0f64;
    let mut g_sum = 0.0f64;
    let mut b_sum = 0.0f64;
    for p in rgb_pixels {
        r_sum += p[0] as f64;
        g_sum += p[1] as f64;
        b_sum += p[2] as f64;
    }
    let n = rgb_pixels.len() as f64;
    let mr = r_sum / n;
    let mg = g_sum / n;
    let mb = b_sum / n;
    let lum = 0.299 * mr + 0.587 * mg + 0.114 * mb;
    let warmth = mr - mb;

    if lum < 72.0 {
        "dramatic_rim".to_string()
    } else if warmth > 18.0 {
        "interior_warm".to_string()
    } else if lum > 178.0 {
        "outdoor_sun".to_string()
    } else if warmth < -10.0 {
        "automotive_showroom".to_string()
    } else {
        "industrial_studio".to_string()
    }
}

fn image_pixels_to_code(
    width: u32,
    height: u32,
    rgb_data: &[u8],
    alpha_data: Option<&[u8]>,
    asset_id: &str,
    mode: &str,
    target_height_mm: f32,
    depth_mm: f32,
    material: Option<String>,
) -> Result<ImageCodeResult, String> {
    let w = width as usize;
    let h = height as usize;
    let pixel_count = w
        .checked_mul(h)
        .ok_or_else(|| "Image dimensions overflow".to_string())?;
    let expected_rgb = pixel_count
        .checked_mul(3)
        .ok_or_else(|| "Image RGB buffer size overflow".to_string())?;
    if w < 4 || h < 4 || rgb_data.len() < expected_rgb {
        return Err("Invalid image dimensions or RGB buffer too small".to_string());
    }

    let use_alpha = match alpha_data {
        Some(a) => a.len() >= pixel_count && a.iter().take(pixel_count).any(|&v| v < 128),
        None => false,
    };

    let luma = |x: usize, y: usize| -> f32 {
        let i = (y * w + x) * 3;
        0.299 * (rgb_data[i] as f32) + 0.587 * (rgb_data[i + 1] as f32) + 0.114 * (rgb_data[i + 2] as f32)
    };

    let bg_luma = if use_alpha {
        0.0f32
    } else {
        // Estimate background luma from image border median
        let mut border = Vec::with_capacity(2 * (w + h));
        for x in 0..w {
            border.push(luma(x, 0));
            border.push(luma(x, h - 1));
        }
        for y in 0..h {
            border.push(luma(0, y));
            border.push(luma(w - 1, y));
        }
        border.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        border[border.len() / 2]
    };

    // Segment foreground silhouette mask
    let mut mask = vec![false; pixel_count];
    let mut fg_pixels: Vec<[u8; 3]> = Vec::new();
    let mut min_y = h;
    let mut max_y = 0usize;
    let mut min_x = w;
    let mut max_x = 0usize;

    for y in 0..h {
        for x in 0..w {
            let p_idx = y * w + x;
            let is_fg = if use_alpha {
                alpha_data.map(|a| a[p_idx] >= 128).unwrap_or(false)
            } else {
                (luma(x, y) - bg_luma).abs() > 18.0
            };
            if is_fg {
                mask[p_idx] = true;
                min_y = min_y.min(y);
                max_y = max_y.max(y);
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                let idx = p_idx * 3;
                fg_pixels.push([rgb_data[idx], rgb_data[idx + 1], rgb_data[idx + 2]]);
            }
        }
    }

    let fg_ratio = (fg_pixels.len() as f32) / (pixel_count as f32);
    let has_silhouette = fg_pixels.len() >= 20 && max_y > min_y && max_x > min_x;
    if !has_silhouette {
        return Err(format!(
            "Image '{}' contained no detectable foreground silhouette ({} foreground pixels; minimum 20 required)",
            asset_id,
            fg_pixels.len()
        ));
    }

    let lighting_preset = estimate_lighting_preset(&fg_pixels);
    let dominant_rgb = {
        let mut rs: Vec<u8> = fg_pixels.iter().map(|p| p[0]).collect();
        let mut gs: Vec<u8> = fg_pixels.iter().map(|p| p[1]).collect();
        let mut bs: Vec<u8> = fg_pixels.iter().map(|p| p[2]).collect();
        rs.sort_unstable();
        gs.sort_unstable();
        bs.sort_unstable();
        [rs[rs.len() / 2], gs[gs.len() / 2], bs[bs.len() / 2]]
    };

    let span_y = (max_y - min_y) as f32;
    let mm_per_px = target_height_mm.max(10.0) / span_y.max(1.0);
    let mat_name = material.unwrap_or_else(|| "anodized_aluminum".to_string());

    let steps = 20usize;
    let op = match mode {
        "extrude" => {
            // Trace left & right silhouette boundaries to form a clean 2D closed polygon
            let mut left_pts = Vec::with_capacity(steps);
            let mut right_pts = Vec::with_capacity(steps);
            let cx_px = (min_x + max_x) as f32 * 0.5;
            for s in 0..steps {
                let y = max_y - ((s * (max_y - min_y)) / (steps - 1));
                let mut lx = None;
                let mut rx = None;
                for x in min_x..=max_x {
                    if mask[y * w + x] {
                        if lx.is_none() {
                            lx = Some(x);
                        }
                        rx = Some(x);
                    }
                }
                if let (Some(l), Some(r)) = (lx, rx) {
                    let z_mm = ((max_y - y) as f32) * mm_per_px;
                    left_pts.push([((l as f32) - cx_px) * mm_per_px, z_mm]);
                    right_pts.push([((r as f32) - cx_px) * mm_per_px, z_mm]);
                }
            }
            let mut poly: Vec<[f32; 2]> = Vec::new();
            if left_pts.len() >= 3 {
                let mut raw_poly = Vec::with_capacity(right_pts.len() + left_pts.len());
                raw_poly.extend(right_pts);
                left_pts.reverse();
                raw_poly.extend(left_pts);
                for pt in raw_poly {
                    let keep = match poly.last() {
                        Some(&prev) => {
                            let dx = pt[0] - prev[0];
                            let dy = pt[1] - prev[1];
                            dx * dx + dy * dy > 1e-3
                        }
                        None => true,
                    };
                    if keep {
                        poly.push(pt);
                    }
                }
                if poly.len() >= 2 {
                    let first = poly[0];
                    let last = poly[poly.len() - 1];
                    if (first[0] - last[0]).powi(2) + (first[1] - last[1]).powi(2) <= 1e-3 {
                        poly.pop();
                    }
                }
            }
            if poly.len() < 3 {
                return Err(format!(
                    "Image '{}' silhouette could not form a valid 2D extrusion polygon",
                    asset_id
                ));
            }
            FeatureOp::Extrude {
                id: "image_extruded_body".to_string(),
                polygon: poly,
                height: depth_mm.max(4.0),
                center: [0.0, 0.0, depth_mm.max(4.0) * 0.5],
                attach_on: None,
                color: Some(dominant_rgb),
                material: Some(mat_name.clone()),
            }
        }
        "loft" => {
            // Multi-station Super-Ellipse loft along X matching the photo's side silhouette
            let span_x = (max_x - min_x) as f32;
            let stations = 10usize;
            let mut sections = Vec::with_capacity(stations);
            for s in 0..stations {
                let x = min_x + ((s * (max_x - min_x)) / (stations - 1));
                let mut ty = None;
                let mut by = None;
                for y in min_y..=max_y {
                    if mask[y * w + x] {
                        if ty.is_none() {
                            ty = Some(y);
                        }
                        by = Some(y);
                    }
                }
                let (y_top, y_bot) = match (ty, by) {
                    (Some(a), Some(b)) => (a, b),
                    _ => (min_y, max_y),
                };
                let x_mm = ((x as f32) - (min_x as f32) - span_x * 0.5) * mm_per_px;
                let h_mm = (((y_bot - y_top) as f32).max(2.0)) * mm_per_px;
                let z_mid = ((max_y as f32) - ((y_top + y_bot) as f32 * 0.5)) * mm_per_px;
                sections.push(LoftSection::SuperEllipse {
                    center: [x_mm, 0.0, z_mid],
                    rx: (depth_mm * 0.5).max(8.0),
                    ry: (h_mm * 0.5).max(4.0),
                    exponent: 3.0,
                    axis: Axis3::X,
                });
            }
            FeatureOp::Loft {
                id: "image_lofted_body".to_string(),
                sections,
                radial_segments: 24,
                closed_caps: true,
                color: Some(dominant_rgb),
                material: Some(mat_name.clone()),
            }
        }
        _ => {
            // Default: "revolve" (360-degree symmetric lathe reconstruction from silhouette)
            let mut profile = Vec::with_capacity(steps);
            for s in 0..steps {
                let y = max_y - ((s * (max_y - min_y)) / (steps - 1));
                let mut lx = None;
                let mut rx = None;
                for x in min_x..=max_x {
                    if mask[y * w + x] {
                        if lx.is_none() {
                            lx = Some(x);
                        }
                        rx = Some(x);
                    }
                }
                let half_w_mm = match (lx, rx) {
                    (Some(l), Some(r)) if r > l => ((r - l) as f32 * 0.5) * mm_per_px,
                    _ => 2.0,
                };
                let z_mm = ((max_y - y) as f32) * mm_per_px;
                profile.push([half_w_mm.max(1.5), z_mm]);
            }
            FeatureOp::Revolve {
                id: "image_revolved_body".to_string(),
                profile,
                segments: 32,
                axis: Axis3::Z,
                center: [0.0, 0.0, 0.0],
                color: Some(dominant_rgb),
                material: Some(mat_name.clone()),
            }
        }
    };

    let doc = AssetDocument {
        asset_id: asset_id.to_string(),
        units: "mm".to_string(),
        coordinate_system: "right_handed_z_up".to_string(),
        material_preset: mat_name,
        ops: vec![op],
        assembly: Vec::new(),
        explode_factor: 0.0,
        strict_topology: false,
        part_anchors: HashMap::new(),
        part_anchor_axes: std::collections::HashMap::new(),
        assertions: Vec::new(),
        allow_contact: Vec::new(),
        part_densities: HashMap::new(),
    };
    doc.validate()?;

    Ok(ImageCodeResult {
        document: doc,
        lighting_preset,
        dominant_rgb,
        foreground_ratio: fg_ratio,
    })
}

/// Converts raw RGB image bytes (`width x height`) into declarative MechCore-RS JSON code.
pub fn image_rgb_to_code(
    width: u32,
    height: u32,
    rgb_data: &[u8],
    asset_id: &str,
    mode: &str,
    target_height_mm: f32,
    depth_mm: f32,
    material: Option<String>,
) -> Result<ImageCodeResult, String> {
    image_pixels_to_code(
        width,
        height,
        rgb_data,
        None,
        asset_id,
        mode,
        target_height_mm,
        depth_mm,
        material,
    )
}

/// Loads an image file (`.png`, `.jpg`, `.bmp`) from disk and converts it to MechCore-RS JSON code.
#[cfg(feature = "image-io")]
pub fn image_file_to_code(
    image_path: &Path,
    asset_id: Option<&str>,
    mode: &str,
    target_height_mm: f32,
    depth_mm: f32,
    material: Option<String>,
) -> Result<ImageCodeResult, String> {
    let img = image::open(image_path)
        .map_err(|e| format!("Failed to decode image '{}': {e}", image_path.display()))?
        .to_rgba8();
    let (w, h) = img.dimensions();
    let raw = img.as_raw();
    let pixel_count = (w as usize) * (h as usize);
    let mut rgb = Vec::with_capacity(pixel_count * 3);
    let mut alpha = Vec::with_capacity(pixel_count);
    for px in raw.chunks_exact(4) {
        rgb.push(px[0]);
        rgb.push(px[1]);
        rgb.push(px[2]);
        alpha.push(px[3]);
    }
    let id = asset_id
        .map(|s| s.to_string())
        .or_else(|| {
            image_path
                .file_stem()
                .and_then(|s| s.to_str())
                .map(|s| s.to_string())
        })
        .unwrap_or_else(|| "image_reconstructed".to_string());
    image_pixels_to_code(
        w,
        h,
        &rgb,
        Some(&alpha),
        &id,
        mode,
        target_height_mm,
        depth_mm,
        material,
    )
}
