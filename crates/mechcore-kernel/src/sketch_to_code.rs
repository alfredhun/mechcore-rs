//! Pure-Rust 2D CAD Sketch Importer (DXF & SVG -> Editable MechCore-RS JSON, v1.1).
//!
//! Zero external crates:
//! - Parses ASCII `.dxf` (`LWPOLYLINE` vertices & `CIRCLE` entities) into exact millimeter-scale
//!   `FeatureOp::Extrude` and `FeatureOp::Cylinder` declarative JSON.
//! - Parses `.svg` (`<polygon>`, `<polyline>`, `<rect>`, `<circle>`, `<path d="M/L/H/V/Z...">`)
//!   into clean editable `FeatureOp::Extrude` and `FeatureOp::Cylinder` JSON.

use crate::cad_to_code::CadCodeResult;
use crate::schema::{AssetDocument, FeatureOp};
use std::collections::HashMap;

fn dedup_polygon(raw: Vec<[f32; 2]>) -> Vec<[f32; 2]> {
    let mut out: Vec<[f32; 2]> = Vec::with_capacity(raw.len());
    for pt in raw {
        let keep = match out.last() {
            Some(&p) => (pt[0] - p[0]).powi(2) + (pt[1] - p[1]).powi(2) > 1e-4,
            None => true,
        };
        if keep {
            out.push(pt);
        }
    }
    if out.len() >= 2 {
        let f = out[0];
        let l = out[out.len() - 1];
        if (f[0] - l[0]).powi(2) + (f[1] - l[1]).powi(2) <= 1e-4 {
            out.pop();
        }
    }
    out
}

/// Parses an ASCII AutoCAD `.dxf` text directly into an editable `AssetDocument`.
pub fn dxf_text_to_code(
    dxf_text: &str,
    asset_id: &str,
    extrude_height_mm: f32,
    material: Option<String>,
) -> Result<CadCodeResult, String> {
    let lines: Vec<&str> = dxf_text.lines().map(|l| l.trim()).collect();
    let mut polygons: Vec<Vec<[f32; 2]>> = Vec::new();
    let mut circles: Vec<([f32; 2], f32)> = Vec::new();

    let mut i = 0usize;
    let mut in_lwpoly = false;
    let mut in_circle = false;
    let mut cur_poly: Vec<[f32; 2]> = Vec::new();
    let mut pending_x: Option<f32> = None;
    let mut cx = 0.0f32;
    let mut cy = 0.0f32;
    let mut cr = 0.0f32;

    while i + 1 < lines.len() {
        let code = lines[i];
        let val = lines[i + 1];
        i += 2;

        if code == "0" {
            if in_lwpoly && cur_poly.len() >= 3 {
                polygons.push(dedup_polygon(std::mem::take(&mut cur_poly)));
            }
            if in_circle && cr > 0.01 {
                circles.push(([cx, cy], cr));
            }
            cur_poly.clear();
            pending_x = None;
            in_lwpoly = val.eq_ignore_ascii_case("LWPOLYLINE");
            in_circle = val.eq_ignore_ascii_case("CIRCLE");
            cx = 0.0;
            cy = 0.0;
            cr = 0.0;
            continue;
        }

        if in_lwpoly {
            if code == "10" {
                pending_x = val.parse::<f32>().ok();
            } else if code == "20" {
                if let (Some(x), Ok(y)) = (pending_x.take(), val.parse::<f32>()) {
                    cur_poly.push([x, y]);
                }
            }
        } else if in_circle {
            if code == "10" {
                cx = val.parse::<f32>().unwrap_or(0.0);
            } else if code == "20" {
                cy = val.parse::<f32>().unwrap_or(0.0);
            } else if code == "40" {
                cr = val.parse::<f32>().unwrap_or(0.0);
            }
        }
    }
    if in_lwpoly && cur_poly.len() >= 3 {
        polygons.push(dedup_polygon(cur_poly));
    }
    if in_circle && cr > 0.01 {
        circles.push(([cx, cy], cr));
    }

    let h = extrude_height_mm.max(1.0);
    let mat_name = material.unwrap_or_else(|| "anodized_aluminum".to_string());
    let mut ops = Vec::new();

    for (idx, poly) in polygons.iter().enumerate() {
        if poly.len() >= 3 {
            ops.push(FeatureOp::Extrude {
                id: format!("dxf_profile_{}", idx + 1),
                polygon: poly.clone(),
                height: h,
                center: [0.0, 0.0, h * 0.5],
                attach_on: None,
                color: None,
                material: Some(mat_name.clone()),
            });
        }
    }
    for (idx, &(c, r)) in circles.iter().enumerate() {
        ops.push(FeatureOp::Cylinder {
            id: format!("dxf_circle_{}", idx + 1),
            radius: r,
            height: h,
            segments: 36,
            center: [c[0], c[1], h * 0.5],
            attach_on: None,
            color: None,
            material: Some(mat_name.clone()),
        });
    }

    if ops.is_empty() {
        return Err("DXF contained no supported LWPOLYLINE or CIRCLE entities".to_string());
    }

    let doc = AssetDocument {
        asset_id: asset_id.to_string(),
        units: "mm".to_string(),
        coordinate_system: "right_handed_z_up".to_string(),
        material_preset: mat_name,
        ops,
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

    Ok(CadCodeResult {
        document: doc,
        source_format: "DXF".to_string(),
        detected_entities: polygons.len() + circles.len(),
        detected_cylinders: circles.len(),
        detected_circles: circles.len(),
        warnings: Vec::new(),
    })
}

fn strip_xml_comments(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(s) = rest.find("<!--") {
        out.push_str(&rest[..s]);
        let after = &rest[s + 4..];
        if let Some(e) = after.find("-->") {
            rest = &after[e + 3..];
        } else {
            return out;
        }
    }
    out.push_str(rest);
    out
}

fn strip_svg_defs(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(s) = rest.find("<defs") {
        let after_name = &rest[s + 5..];
        let valid_boundary = after_name
            .as_bytes()
            .first()
            .map(|&b| b.is_ascii_whitespace() || b == b'>' || b == b'/')
            .unwrap_or(false);
        if !valid_boundary {
            out.push_str(&rest[..s + 5]);
            rest = after_name;
            continue;
        }
        out.push_str(&rest[..s]);
        if let Some(gt) = after_name.find('>') {
            let tag_inner = &after_name[..gt];
            if tag_inner.trim_end().ends_with('/') {
                rest = &after_name[gt + 1..];
                continue;
            }
            let body = &after_name[gt + 1..];
            if let Some(end_idx) = body.find("</defs>") {
                rest = &body[end_idx + 7..];
            } else {
                return out;
            }
        } else {
            return out;
        }
    }
    out.push_str(rest);
    out
}

fn extract_attr<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let bytes = tag.as_bytes();
    for q in ['"', '\''] {
        let key = format!("{name}={q}");
        let mut search_start = 0usize;
        while let Some(rel) = tag[search_start..].find(&key) {
            let pos = search_start + rel;
            if pos == 0 || bytes[pos - 1].is_ascii_whitespace() {
                let start = pos + key.len();
                if let Some(rel_end) = tag[start..].find(q) {
                    return Some(&tag[start..start + rel_end]);
                }
                return None;
            }
            search_start = pos + 1;
        }
    }
    None
}

fn parse_svg_num(val: &str) -> Option<f32> {
    let s = val.trim();
    let stripped = s
        .strip_suffix("mm")
        .or_else(|| s.strip_suffix("px"))
        .or_else(|| s.strip_suffix("pt"))
        .unwrap_or(s)
        .trim();
    stripped.parse::<f32>().ok().filter(|v| v.is_finite())
}

fn parse_number_list(s: &str) -> Vec<f32> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_ascii_digit() || ch == '.' || ch == '-' || ch == '+' || ch == 'e' || ch == 'E' {
            if (ch == '-' || ch == '+') && !cur.is_empty() && !cur.ends_with('e') && !cur.ends_with('E') {
                if let Ok(v) = cur.parse::<f32>() {
                    out.push(v);
                }
                cur.clear();
            }
            cur.push(ch);
        } else if !cur.is_empty() {
            if let Ok(v) = cur.parse::<f32>() {
                out.push(v);
            }
            cur.clear();
        }
    }
    if !cur.is_empty() {
        if let Ok(v) = cur.parse::<f32>() {
            out.push(v);
        }
    }
    out
}

/// Parses an `.svg` vector drawing (`<polygon>`, `<rect>`, `<circle>`, `<path d="M/L/H/V/Z">`)
/// directly into an editable `AssetDocument`.
pub fn svg_text_to_code(
    svg_text: &str,
    asset_id: &str,
    extrude_height_mm: f32,
    material: Option<String>,
) -> Result<CadCodeResult, String> {
    let h = extrude_height_mm.max(1.0);
    let mat_name = material.unwrap_or_else(|| "anodized_aluminum".to_string());
    let mut ops = Vec::new();
    let mut circles_n = 0usize;

    let cleaned_svg = strip_svg_defs(&strip_xml_comments(svg_text));

    for raw_tag in cleaned_svg.split('<') {
        let tag = match raw_tag.split('>').next() {
            Some(t) => t.trim(),
            None => continue,
        };
        if tag.starts_with("polygon") || tag.starts_with("polyline") {
            if let Some(pts_str) = extract_attr(tag, "points") {
                let nums = parse_number_list(pts_str);
                let raw: Vec<[f32; 2]> = nums.chunks_exact(2).map(|c| [c[0], -c[1]]).collect();
                let poly = dedup_polygon(raw);
                if poly.len() >= 3 {
                    ops.push(FeatureOp::Extrude {
                        id: format!("svg_poly_{}", ops.len() + 1),
                        polygon: poly,
                        height: h,
                        center: [0.0, 0.0, h * 0.5],
                        attach_on: None,
                        color: None,
                        material: Some(mat_name.clone()),
                    });
                }
            }
        } else if tag.starts_with("rect") {
            let x = extract_attr(tag, "x").and_then(parse_svg_num).unwrap_or(0.0);
            let y = extract_attr(tag, "y").and_then(parse_svg_num).unwrap_or(0.0);
            let w = extract_attr(tag, "width").and_then(parse_svg_num).unwrap_or(0.0);
            let rh = extract_attr(tag, "height").and_then(parse_svg_num).unwrap_or(0.0);
            if w > 0.1 && rh > 0.1 {
                ops.push(FeatureOp::Box {
                    id: format!("svg_rect_{}", ops.len() + 1),
                    size: [w, rh, h],
                    center: [x + w * 0.5, -(y + rh * 0.5), h * 0.5],
                    attach_on: None,
                    color: None,
                    material: Some(mat_name.clone()),
                });
            }
        } else if tag.starts_with("circle") {
            let cx = extract_attr(tag, "cx").and_then(parse_svg_num).unwrap_or(0.0);
            let cy = extract_attr(tag, "cy").and_then(parse_svg_num).unwrap_or(0.0);
            let r = extract_attr(tag, "r").and_then(parse_svg_num).unwrap_or(0.0);
            if r > 0.1 {
                circles_n += 1;
                ops.push(FeatureOp::Cylinder {
                    id: format!("svg_circle_{}", ops.len() + 1),
                    radius: r,
                    height: h,
                    segments: 36,
                    center: [cx, -cy, h * 0.5],
                    attach_on: None,
                    color: None,
                    material: Some(mat_name.clone()),
                });
            }
        } else if tag.starts_with("path") {
            if let Some(d) = extract_attr(tag, "d") {
                let mut pts = Vec::new();
                let mut cur_x = 0.0f32;
                let mut cur_y = 0.0f32;
                let mut cmd = 'M';
                let mut token = String::new();
                let flush = |cmd: char, tok: &str, cx: &mut f32, cy: &mut f32, pts: &mut Vec<[f32; 2]>| {
                    let nums = parse_number_list(tok);
                    match cmd {
                        'M' | 'L' => {
                            for p in nums.chunks_exact(2) {
                                *cx = p[0];
                                *cy = p[1];
                                pts.push([*cx, -*cy]);
                            }
                        }
                        'm' | 'l' => {
                            for p in nums.chunks_exact(2) {
                                *cx += p[0];
                                *cy += p[1];
                                pts.push([*cx, -*cy]);
                            }
                        }
                        'H' => {
                            for &x in &nums {
                                *cx = x;
                                pts.push([*cx, -*cy]);
                            }
                        }
                        'h' => {
                            for &dx in &nums {
                                *cx += dx;
                                pts.push([*cx, -*cy]);
                            }
                        }
                        'V' => {
                            for &y in &nums {
                                *cy = y;
                                pts.push([*cx, -*cy]);
                            }
                        }
                        'v' => {
                            for &dy in &nums {
                                *cy += dy;
                                pts.push([*cx, -*cy]);
                            }
                        }
                        _ => {}
                    }
                };
                for ch in d.chars() {
                    if ch.is_ascii_alphabetic() && ch != 'e' && ch != 'E' {
                        if !token.trim().is_empty() {
                            flush(cmd, &token, &mut cur_x, &mut cur_y, &mut pts);
                            token.clear();
                        }
                        cmd = ch;
                    } else {
                        token.push(ch);
                    }
                }
                if !token.trim().is_empty() {
                    flush(cmd, &token, &mut cur_x, &mut cur_y, &mut pts);
                }
                let poly = dedup_polygon(pts);
                if poly.len() >= 3 {
                    ops.push(FeatureOp::Extrude {
                        id: format!("svg_path_{}", ops.len() + 1),
                        polygon: poly,
                        height: h,
                        center: [0.0, 0.0, h * 0.5],
                        attach_on: None,
                        color: None,
                        material: Some(mat_name.clone()),
                    });
                }
            }
        }
    }

    if ops.is_empty() {
        return Err("SVG contained no supported <polygon>, <rect>, <circle>, or <path> elements".to_string());
    }

    let entity_count = ops.len();
    let doc = AssetDocument {
        asset_id: asset_id.to_string(),
        units: "mm".to_string(),
        coordinate_system: "right_handed_z_up".to_string(),
        material_preset: mat_name,
        ops,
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

    Ok(CadCodeResult {
        document: doc,
        source_format: "SVG".to_string(),
        detected_entities: entity_count,
        detected_cylinders: circles_n,
        detected_circles: circles_n,
        warnings: Vec::new(),
    })
}
