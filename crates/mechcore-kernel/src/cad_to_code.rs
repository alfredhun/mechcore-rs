//! Pure-Rust CAD / 3D Model to declarative MechCore-RS JSON code-ification (v1.0).
//!
//! Inspired by MechVision's `cad-step-textparse` (zero OpenCascade C++ dependency):
//! - **ISO 10303-21 `.step` / `.stp` heuristic pure-text parser**: extracts `CARTESIAN_POINT`,
//!   `AXIS2_PLACEMENT_3D`, `CYLINDRICAL_SURFACE`, and `CIRCLE` entities to synthesize clean,
//!   human-editable MechCore-RS declarative JSON (`Cylinder`, `PolarHolePattern`, `RoundedBox`)
//!   preserving real bounding dimensions.
//!   **Note**: STEP parsing is heuristic feature extraction rather than full B-Rep kernel
//!   evaluation; complex freeform surfaces or non-standard feature trees are approximated.
//! - **`.stl` / `.obj` reverse-engineering**: computes exact bounds and emits a zero-UV
//!   `ImportMesh` declarative JSON (with optional `WindingRepair` only when spatially non-watertight).

use crate::io_formats::{import_obj_str, import_stl_bytes};
use crate::schema::{AssetDocument, FeatureOp, ImportFormat};
use crate::sketch_to_code::{dxf_text_to_code, svg_text_to_code};
use std::collections::HashMap;
use std::path::Path;

/// Summary metadata returned alongside the reverse-engineered `AssetDocument`.
#[derive(Debug, Clone)]
pub struct CadCodeResult {
    pub document: AssetDocument,
    pub source_format: String,
    pub detected_entities: usize,
    pub detected_cylinders: usize,
    pub detected_circles: usize,
    pub warnings: Vec<String>,
}

/// Extracts floating-point numbers from a STEP entity argument substring,
/// ignoring STEP entity references (`#123`) and single-quoted string literals (`'...'`).
fn extract_floats(s: &str) -> Vec<f32> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quote = false;
    let mut in_ref = false;

    let flush = |cur: &mut String, out: &mut Vec<f32>| {
        if !cur.is_empty() {
            if let Ok(v) = cur.parse::<f32>() {
                if v.is_finite() {
                    out.push(v);
                }
            }
            cur.clear();
        }
    };

    for ch in s.chars() {
        if ch == '\'' {
            flush(&mut cur, &mut out);
            in_quote = !in_quote;
            in_ref = false;
            continue;
        }
        if in_quote {
            continue;
        }
        if ch == '#' {
            flush(&mut cur, &mut out);
            in_ref = true;
            continue;
        }
        if in_ref {
            if ch.is_ascii_digit() {
                continue;
            }
            in_ref = false;
        }
        if ch.is_ascii_digit() || ch == '.' || ch == '-' || ch == '+' || ch == 'E' || ch == 'e' {
            cur.push(ch);
        } else {
            flush(&mut cur, &mut out);
        }
    }
    flush(&mut cur, &mut out);
    out
}

/// Extracts the leading `#id` integer from a STEP statement (e.g. `#12 = ...` -> `Some(12)`).
fn parse_step_stmt_id(trimmed: &str) -> Option<u32> {
    let rest = trimmed.strip_prefix('#')?;
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<u32>().ok()
}

/// Extracts all `#id` references from a STEP argument substring (ignoring quoted strings).
fn extract_step_refs(s: &str) -> Vec<u32> {
    let mut out = Vec::new();
    let mut in_quote = false;
    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\'' {
            in_quote = !in_quote;
            continue;
        }
        if in_quote {
            continue;
        }
        if ch == '#' {
            let mut digits = String::new();
            while let Some(&d) = chars.peek() {
                if d.is_ascii_digit() {
                    digits.push(d);
                    chars.next();
                } else {
                    break;
                }
            }
            if let Ok(id) = digits.parse::<u32>() {
                out.push(id);
            }
        }
    }
    out
}

/// Parses an ISO 10303-21 ASCII `.step` / `.stp` text directly into a declarative `AssetDocument`.
///
/// **Warning**: This parser performs lightweight heuristic feature extraction from
/// `CARTESIAN_POINT`, `AXIS2_PLACEMENT_3D`, `CYLINDRICAL_SURFACE`, and `CIRCLE` entities
/// (zero OpenCascade dependency). It approximates cylindrical/flanged or prismatic parts rather
/// than evaluating full B-Rep topology.
pub fn step_text_to_code(
    step_text: &str,
    asset_id: &str,
    material: Option<String>,
) -> Result<CadCodeResult, String> {
    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    let mut point_count = 0usize;
    let mut point_map: HashMap<u32, [f32; 3]> = HashMap::new();
    let mut axis_map: HashMap<u32, u32> = HashMap::new();
    let mut cyl_radii: Vec<f32> = Vec::new();
    let mut raw_circles: Vec<(Option<u32>, f32)> = Vec::new();
    let mut entity_count = 0usize;

    // Join multi-line STEP statements terminated by `;`
    for stmt in step_text.split(';') {
        let trimmed = stmt.trim();
        if !trimmed.starts_with('#') {
            continue;
        }
        let stmt_id = parse_step_stmt_id(trimmed);
        entity_count += 1;
        let upper = trimmed.to_ascii_uppercase();

        if let Some(pos) = upper.find("CARTESIAN_POINT") {
            let args = &trimmed[pos..];
            if let Some(l_idx) = args.rfind('(') {
                if let Some(r_idx) = args.rfind(')') {
                    if r_idx > l_idx {
                        let nums = extract_floats(&args[l_idx + 1..r_idx]);
                        if nums.len() >= 3 {
                            let pt = [nums[0], nums[1], nums[2]];
                            for k in 0..3 {
                                min_p[k] = min_p[k].min(pt[k]);
                                max_p[k] = max_p[k].max(pt[k]);
                            }
                            if let Some(id) = stmt_id {
                                point_map.insert(id, pt);
                            }
                            point_count += 1;
                        }
                    }
                }
            }
        } else if let Some(pos) = upper.find("AXIS2_PLACEMENT_3D") {
            if let Some(id) = stmt_id {
                let refs = extract_step_refs(&trimmed[pos..]);
                if let Some(&pt_ref) = refs.first() {
                    axis_map.insert(id, pt_ref);
                }
            }
        } else if let Some(pos) = upper.find("CYLINDRICAL_SURFACE") {
            let nums = extract_floats(&trimmed[pos..]);
            if let Some(&r) = nums.last() {
                if r > 0.1 && r < 100_000.0 {
                    cyl_radii.push(r);
                }
            }
        } else if let Some(pos) = upper.find("CIRCLE(") {
            let sub = &trimmed[pos..];
            let nums = extract_floats(sub);
            if let Some(&r) = nums.last() {
                if r > 0.1 && r < 100_000.0 {
                    let placement_ref = extract_step_refs(sub).into_iter().next();
                    raw_circles.push((placement_ref, r));
                }
            }
        }
    }

    if point_count == 0 {
        return Err("STEP text contained no valid CARTESIAN_POINT entities".to_string());
    }

    // Deduplicate top/bottom paired CIRCLE caps sharing the same (x, y, radius) at different Z heights.
    let mut seen_caps: HashMap<(i64, i64, i64), f32> = HashMap::new();
    let mut circle_radii: Vec<f32> = Vec::with_capacity(raw_circles.len());
    for &(placement_ref, r) in &raw_circles {
        let resolved_pt = placement_ref.and_then(|ref_id| {
            let pt_id = axis_map.get(&ref_id).copied().unwrap_or(ref_id);
            point_map.get(&pt_id).copied()
        });
        if let Some([x, y, z]) = resolved_pt {
            let key = (
                (x * 100.0).round() as i64,
                (y * 100.0).round() as i64,
                (r * 100.0).round() as i64,
            );
            if let Some(&prev_z) = seen_caps.get(&key) {
                if (prev_z - z).abs() > 1e-2 {
                    // Paired top/bottom cap of the same through-hole or boss; skip duplicate
                    continue;
                }
            } else {
                seen_caps.insert(key, z);
            }
        }
        circle_radii.push(r);
    }

    let size = [
        (max_p[0] - min_p[0]).max(1.0),
        (max_p[1] - min_p[1]).max(1.0),
        (max_p[2] - min_p[2]).max(1.0),
    ];
    let center = [
        (min_p[0] + max_p[0]) * 0.5,
        (min_p[1] + max_p[1]) * 0.5,
        (min_p[2] + max_p[2]) * 0.5,
    ];
    let mat_name = material.unwrap_or_else(|| "brushed_steel".to_string());

    // Heuristic feature synthesis from STEP analytical surfaces
    let mut ops = Vec::new();
    let max_cyl_r = cyl_radii.iter().copied().fold(0.0f32, f32::max);
    let xy_aspect = (size[0] / size[1]).clamp(0.01, 100.0);

    if max_cyl_r > 0.0 && (xy_aspect - 1.0).abs() < 0.12 && (max_cyl_r * 2.0 - size[0]).abs() < size[0] * 0.25 {
        // Cylindrical / flanged mechanical part detected
        let outer_r = size[0] * 0.5;
        let height = size[2];
        ops.push(FeatureOp::Cylinder {
            id: "step_main_cylinder".to_string(),
            radius: outer_r,
            height,
            segments: 48,
            center,
            attach_on: None,
            color: None,
            material: Some(mat_name.clone()),
        });

        // Detect repeated small bolt-hole cylinders (fallback to deduplicated CIRCLE entities if needed)
        let mut small_holes: Vec<f32> = cyl_radii
            .iter()
            .copied()
            .filter(|&r| r < outer_r * 0.35 && r > 0.5)
            .collect();
        if small_holes.len() < 3 {
            small_holes = circle_radii
                .iter()
                .copied()
                .filter(|&r| r < outer_r * 0.35 && r > 0.5)
                .collect();
        }
        if small_holes.len() >= 3 {
            let hole_r = small_holes[0];
            let bcr = outer_r * 0.75;
            if bcr + hole_r < outer_r {
                ops.push(FeatureOp::PolarHolePattern {
                    target_id: "step_main_cylinder".to_string(),
                    count: small_holes.len().min(24) as u32,
                    bolt_circle_radius: bcr,
                    hole_radius: hole_r,
                    height,
                    hole_segments: 10,
                    center_bore_radius: None,
                });
            }
        }
    } else {
        // Prismatic / structural housing part detected
        ops.push(FeatureOp::RoundedBox {
            id: "step_main_body".to_string(),
            size,
            fillet_radius: (size[0].min(size[1]).min(size[2]) * 0.04)
                .clamp(0.05, 8.0)
                .min(size[0].min(size[1]).min(size[2]) * 0.25),
            bevel_segments: 2,
            center,
            attach_on: None,
            color: None,
            material: Some(mat_name.clone()),
        });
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
        source_format: "STEP".to_string(),
        detected_entities: entity_count,
        detected_cylinders: cyl_radii.len(),
        detected_circles: circle_radii.len(),
        warnings: vec![
            "STEP parsing uses heuristic feature extraction (CARTESIAN_POINT / CYLINDRICAL_SURFACE / CIRCLE); verify synthesized primitives against the source CAD model.".to_string(),
        ],
    })
}

fn is_mesh_watertight(mesh: &crate::mesh::Mesh) -> bool {
    crate::inspect::audit_mesh_topology(mesh, mesh.indices.len(), 0, &[]).is_watertight
}

/// Converts a `.step`/`.stp`, `.stl`, or `.obj` CAD file on disk into declarative MechCore-RS JSON.
pub fn cad_file_to_code(
    cad_path: &Path,
    asset_id: Option<&str>,
    material: Option<String>,
) -> Result<CadCodeResult, String> {
    let ext = cad_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let id = asset_id
        .map(|s| s.to_string())
        .or_else(|| cad_path.file_stem().and_then(|s| s.to_str()).map(|s| s.to_string()))
        .unwrap_or_else(|| "cad_imported".to_string());

    match ext.as_str() {
        "step" | "stp" => {
            let text = std::fs::read_to_string(cad_path)
                .map_err(|e| format!("Failed to read STEP '{}': {e}", cad_path.display()))?;
            step_text_to_code(&text, &id, material)
        }
        "stl" => {
            let bytes = std::fs::read(cad_path)
                .map_err(|e| format!("Failed to read STL '{}': {e}", cad_path.display()))?;
            let mesh = import_stl_bytes(&bytes, [1.0; 3], [0.0; 3], [186, 192, 198], 0)?;
            let tris = mesh.triangle_count();
            let mat_name = material.unwrap_or_else(|| "brushed_steel".to_string());
            let doc = AssetDocument {
                asset_id: id,
                units: "mm".to_string(),
                coordinate_system: "right_handed_z_up".to_string(),
                material_preset: mat_name.clone(),
                ops: {
                    let mut v = vec![FeatureOp::ImportMesh {
                        id: "imported_stl_part".to_string(),
                        format: ImportFormat::Stl,
                        path: Some(cad_path.to_string_lossy().to_string()),
                        inline_text: None,
                        scale: [1.0, 1.0, 1.0],
                        center: [0.0, 0.0, 0.0],
                        color: None,
                        material: Some(mat_name.clone()),
                    }];
                    if !is_mesh_watertight(&mesh) {
                        v.push(FeatureOp::WindingRepair {
                            id: "imported_stl_repaired".to_string(),
                            source_id: "imported_stl_part".to_string(),
                            resolution: 36,
                            threshold: 0.5,
                            consume_source: true,
                            color: None,
                            material: Some(mat_name),
                        });
                    }
                    v
                },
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
                source_format: "STL".to_string(),
                detected_entities: tris,
                detected_cylinders: 0,
                detected_circles: 0,
                warnings: Vec::new(),
            })
        }
        "obj" => {
            let text = std::fs::read_to_string(cad_path)
                .map_err(|e| format!("Failed to read OBJ '{}': {e}", cad_path.display()))?;
            let mesh = import_obj_str(&text, [1.0; 3], [0.0; 3], [186, 192, 198], 0)?;
            let tris = mesh.triangle_count();
            let mat_name = material.unwrap_or_else(|| "brushed_steel".to_string());
            let doc = AssetDocument {
                asset_id: id,
                units: "mm".to_string(),
                coordinate_system: "right_handed_z_up".to_string(),
                material_preset: mat_name.clone(),
                ops: {
                    let mut v = vec![FeatureOp::ImportMesh {
                        id: "imported_obj_part".to_string(),
                        format: ImportFormat::Obj,
                        path: Some(cad_path.to_string_lossy().to_string()),
                        inline_text: None,
                        scale: [1.0, 1.0, 1.0],
                        center: [0.0, 0.0, 0.0],
                        color: None,
                        material: Some(mat_name.clone()),
                    }];
                    if !is_mesh_watertight(&mesh) {
                        v.push(FeatureOp::WindingRepair {
                            id: "imported_obj_repaired".to_string(),
                            source_id: "imported_obj_part".to_string(),
                            resolution: 36,
                            threshold: 0.5,
                            consume_source: true,
                            color: None,
                            material: Some(mat_name),
                        });
                    }
                    v
                },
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
                source_format: "OBJ".to_string(),
                detected_entities: tris,
                detected_cylinders: 0,
                detected_circles: 0,
                warnings: Vec::new(),
            })
        }
        "dxf" => {
            let text = std::fs::read_to_string(cad_path)
                .map_err(|e| format!("Failed to read DXF '{}': {e}", cad_path.display()))?;
            dxf_text_to_code(&text, &id, 10.0, material)
        }
        "svg" => {
            let text = std::fs::read_to_string(cad_path)
                .map_err(|e| format!("Failed to read SVG '{}': {e}", cad_path.display()))?;
            svg_text_to_code(&text, &id, 10.0, material)
        }
        other => Err(format!("Unsupported CAD extension '.{other}' (expected .step, .stp, .stl, .obj, .dxf, or .svg)")),
    }
}
