//! Standard JSON-RPC 2.0 stdio MCP Server for MechCore-RS v1.0.
//!
//! Default visual output is a self-contained interactive browser `.html` file; `.png` preview is optional.
//!
//! Exposes 10 focused Agent tools:
//! - `compile_feature_tree`: One-shot compile JSON -> default interactive `.html` (optional `.mcb` & `.png`).
//! - `validate_schema`: Fast schema & geometric invariant validation.
//! - `inspect_scene`: Spatial bounds, exact collision + MTV `fix_hint`, watertight audit, BOM, physical mass/CoM.
//! - `instantiate_jig`: Parametric template instantiation -> default interactive `.html` (optional `.png`).
//! - `render_preview`: Optional zero-GPU CPU 4-view or `clip_plane` cutaway PNG returned as MCP `image/png`.
//! - `export_stl`: Export Binary STL for 3D printing / CAD.
//! - `evaluate_assembly`: Multi-level FK assembly (joints, mate anchors, BOM, exploded view) -> default `.html` (optional `.png`).
//! - `export_glb`: Export zero-UV multi-material glTF 2.0 `.glb`.
//! - `image_to_code`: Convert ordinary photo (`.png`/`.jpg`/`.bmp`) -> editable MechCore JSON + default `.html` (optional `.png`).
//! - `cad_to_code`: Convert `.step`/`.stp`/`.stl`/`.obj` or STEP text -> editable MechCore JSON + default `.html` (optional `.png`).

use mechcore_kernel::cad_to_code::{cad_file_to_code, step_text_to_code};
use mechcore_kernel::router::route_document_kernels;
use mechcore_kernel::sketch_to_code::{dxf_text_to_code, svg_text_to_code};
use mechcore_kernel::html_exporter::export_standalone_html;
use mechcore_kernel::image_to_code::image_file_to_code;
use mechcore_kernel::inspect::inspect_scene;
use mechcore_kernel::jigs::{instantiate_jig, list_jigs};
use mechcore_kernel::preview::{render_four_view_png, render_four_view_png_with_clip, ClipPlane};
use mechcore_kernel::schema::AssetDocument;
use mechcore_kernel::serializer::serialize_mcb;
use mechcore_kernel::{
    compile_document, compile_document_with_pose, export_json_to_glb, export_json_to_stl,
    inspect_json,
};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::time::Instant;

pub const SERVER_NAME: &str = "mechcore-rs";
pub const PROTOCOL_VERSION: &str = "2024-11-05";

/// Minimal zero-dependency RFC 4648 Base64 encoder for `.mcb` and PNG payloads over JSON-RPC.
fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn sanitize_stem(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "mechcore_asset".to_string()
    } else {
        cleaned
    }
}

/// Runs the blocking stdio MCP server loop until stdin EOF.
pub fn run_stdio_server() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    for line_res in stdin.lock().lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(resp) = handle_jsonrpc_line(trimmed) {
            serde_json::to_writer(&mut out, &resp)
                .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;
            out.write_all(b"\n")?;
            out.flush()?;
        }
    }
    Ok(())
}

/// Handles a single JSON-RPC 2.0 request line. Returns `None` for notifications (no `id`).
pub fn handle_jsonrpc_line(raw: &str) -> Option<Value> {
    let req: Value = match serde_json::from_str(raw) {
        Ok(v) => v,
        Err(e) => {
            return Some(json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": {
                    "code": -32700,
                    "message": format!("Parse error: {e}")
                }
            }));
        }
    };

    let id = req.get("id").cloned();
    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
    let params = req.get("params").cloned().unwrap_or(Value::Null);

    if method.starts_with("notifications/") {
        return None;
    }
    let Some(req_id) = id else {
        return None;
    };

    match method {
        "initialize" => Some(json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {
                    "tools": {}
                },
                "serverInfo": {
                    "name": SERVER_NAME,
                    "version": env!("CARGO_PKG_VERSION")
                }
            }
        })),
        "ping" => Some(json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {}
        })),
        "resources/list" => Some(json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": { "resources": [] }
        })),
        "prompts/list" => Some(json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": { "prompts": [] }
        })),
        "tools/list" => Some(json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [
                    {
                        "name": "compile_feature_tree",
                        "description": "One-shot compilation of a declarative MechCore-RS JSON feature tree. Defaults to outputting a self-contained interactive browser .html file (with embedded MCB1, 5 studio lighting presets, live cutaway slider, and Mass/BOM HUD). Optional .mcb binary and optional 4-view .png preview.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "feature_tree": {
                                    "description": "AssetDocument as a JSON object or serialized JSON string."
                                },
                                "output_html": {
                                    "type": "string",
                                    "description": "Output path for the default standalone interactive .html file (defaults to <asset_id>.html)."
                                },
                                "output_path": {
                                    "type": "string",
                                    "description": "Optional output path (.html writes HTML; .mcb writes MCB1 binary)."
                                },
                                "lighting_preset": {
                                    "type": "string",
                                    "description": "Studio lighting preset: industrial_studio (default), automotive_showroom, outdoor_sun, interior_warm, dramatic_rim."
                                },
                                "render_png": {
                                    "type": "boolean",
                                    "description": "Optional: if true, also render a 4-view PNG preview (default false)."
                                },
                                "output_png": {
                                    "type": "string",
                                    "description": "Optional file path to save the 4-view PNG when render_png is true."
                                },
                                "include_base64": {
                                    "type": "boolean",
                                    "description": "Optional: if true, include mcb_base64 in the JSON response (default false)."
                                }
                            },
                            "required": ["feature_tree"]
                        }
                    },
                    {
                        "name": "validate_schema",
                        "description": "Validate a MechCore-RS declarative JSON feature tree against schema and geometric invariants without generating mesh buffers.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "feature_tree": {
                                    "description": "AssetDocument as a JSON object or serialized JSON string."
                                }
                            },
                            "required": ["feature_tree"]
                        }
                    },
                    {
                        "name": "inspect_scene",
                        "description": "Compile and run machine-verifiable spatial inspection: global AABB, per-part bounds, exact triangle-triangle collision with MTV fix_hint, watertight topology audit, BOM, and physical volume/mass/CoM.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "feature_tree": {
                                    "description": "AssetDocument as a JSON object or serialized JSON string."
                                }
                            },
                            "required": ["feature_tree"]
                        }
                    },
                    {
                        "name": "instantiate_jig",
                        "description": "Instantiate a built-in industrial parametric Jig template (pipe_flange, mounting_bracket, electric_motor, industrial_enclosure, spur_gear, robot_arm_link, bonsai_tree). Defaults to exporting an interactive .html file; .png preview is optional.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "jig_name": {
                                    "type": "string",
                                    "description": "Template name, or 'list' to enumerate all templates."
                                },
                                "params": {
                                    "type": "object",
                                    "description": "Optional numeric/string parameter overrides."
                                },
                                "compile": {
                                    "type": "boolean",
                                    "description": "If true (default), compile and output standalone HTML + inspection."
                                },
                                "output_html": {
                                    "type": "string",
                                    "description": "Optional path for standalone HTML (defaults to <asset_id>.html)."
                                },
                                "output_path": {
                                    "type": "string",
                                    "description": "Optional .mcb or .html output path."
                                },
                                "render_png": {
                                    "type": "boolean",
                                    "description": "Optional: if true, also include a 4-view PNG preview (default false)."
                                }
                            },
                            "required": ["jig_name"]
                        }
                    },
                    {
                        "name": "render_preview",
                        "description": "Optional zero-GPU CPU software renderer producing a 4-view (Front/Right/Top/Isometric) or clip_plane cutaway PNG returned inline as MCP image/png content.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "feature_tree": {
                                    "description": "AssetDocument as a JSON object or serialized JSON string."
                                },
                                "size_px": {
                                    "type": "integer",
                                    "description": "Square image size in pixels (128..768, default 256)."
                                },
                                "output_path": {
                                    "type": "string",
                                    "description": "Optional path to save the rendered PNG."
                                },
                                "clip_plane": {
                                    "type": "object",
                                    "description": "Optional cutaway plane: { \"axis\": \"X\"|\"Y\"|\"Z\", \"position\": 0.0, \"keep_positive\": false }."
                                }
                            },
                            "required": ["feature_tree"]
                        }
                    },
                    {
                        "name": "export_stl",
                        "description": "Compile a declarative JSON feature tree and export directly to standard Binary STL for 3D printing or CAD import.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "feature_tree": {
                                    "description": "AssetDocument as a JSON object or serialized JSON string."
                                },
                                "output_path": {
                                    "type": "string",
                                    "description": "File path to write the Binary STL."
                                }
                            },
                            "required": ["feature_tree", "output_path"]
                        }
                    },
                    {
                        "name": "evaluate_assembly",
                        "description": "Solve a multi-level kinematic assembly (FK Revolute/Prismatic/Fixed joints, mate anchors, BOM, exploded view, collision audit). Defaults to outputting an interactive .html file; .png preview is optional.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "feature_tree": {
                                    "description": "AssetDocument with an assembly tree."
                                },
                                "joint_values": {
                                    "type": "object",
                                    "description": "Optional map of node_id -> angle_deg or slide_mm."
                                },
                                "explode_factor": {
                                    "type": "number",
                                    "description": "Optional exploded-view factor (0.0 = assembled, 1.0 = exploded)."
                                },
                                "output_html": {
                                    "type": "string",
                                    "description": "Optional path for standalone HTML (defaults to <asset_id>.html)."
                                },
                                "output_mcb": {
                                    "type": "string",
                                    "description": "Optional path to write the posed .mcb binary."
                                },
                                "render_png": {
                                    "type": "boolean",
                                    "description": "Optional: if true, also attach a 4-view PNG preview (default false)."
                                },
                                "render_preview": {
                                    "type": "boolean",
                                    "description": "Alias for render_png (default false)."
                                }
                            },
                            "required": ["feature_tree"]
                        }
                    },
                    {
                        "name": "export_glb",
                        "description": "Compile a declarative JSON feature tree and export directly to standard multi-material zero-UV glTF 2.0 Binary (.glb).",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "feature_tree": {
                                    "description": "AssetDocument as a JSON object or serialized JSON string."
                                },
                                "output_path": {
                                    "type": "string",
                                    "description": "File path to write the .glb file."
                                }
                            },
                            "required": ["feature_tree", "output_path"]
                        }
                    },
                    {
                        "name": "image_to_code",
                        "description": "Convert an ordinary photo (.png/.jpg/.bmp) into human-editable MechCore-RS declarative JSON code (revolve, extrude, or loft mode) + auto-estimated studio lighting + default standalone interactive .html file (optional .png preview).",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "image_path": {
                                    "type": "string",
                                    "description": "Path to a local .png, .jpg, or .bmp image file."
                                },
                                "asset_id": {
                                    "type": "string",
                                    "description": "Optional asset identifier."
                                },
                                "mode": {
                                    "type": "string",
                                    "description": "Reconstruction mode: revolve (default, symmetric lathe), extrude (2D contour), or loft (multi-station super-ellipse)."
                                },
                                "height_mm": {
                                    "type": "number",
                                    "description": "Target height in millimeters (default 200.0)."
                                },
                                "depth_mm": {
                                    "type": "number",
                                    "description": "Extrusion/loft thickness in millimeters (default 40.0)."
                                },
                                "material": {
                                    "type": "string",
                                    "description": "Optional MechCore material preset override."
                                },
                                "output_html": {
                                    "type": "string",
                                    "description": "Output path for default standalone interactive .html (defaults to <asset_id>.html)."
                                },
                                "output_json": {
                                    "type": "string",
                                    "description": "Optional path to save the generated editable MechCore JSON code."
                                },
                                "render_png": {
                                    "type": "boolean",
                                    "description": "Optional: if true, also attach a 4-view PNG preview (default false)."
                                }
                            },
                            "required": ["image_path"]
                        }
                    },
                    {
                        "name": "cad_to_code",
                        "description": "Reverse-engineer a 3D/2D CAD file (.step/.stp, .stl, .obj, .dxf, .svg) or raw STEP/DXF/SVG text into editable MechCore-RS declarative JSON code + Kernel Router summary + default standalone interactive .html file (optional .png preview).",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "cad_path": {
                                    "type": "string",
                                    "description": "Path to a local .step, .stp, .stl, or .obj file."
                                },
                                "step_text": {
                                    "type": "string",
                                    "description": "Raw ISO 10303-21 STEP ASCII text (alternative to cad_path)."
                                },
                                "dxf_text": {
                                    "type": "string",
                                    "description": "Raw ASCII AutoCAD DXF text (alternative to cad_path)."
                                },
                                "svg_text": {
                                    "type": "string",
                                    "description": "Raw SVG vector drawing text (alternative to cad_path)."
                                },
                                "extrude_height_mm": {
                                    "type": "number",
                                    "description": "Extrusion thickness in mm for 2D DXF/SVG sketches (default 10.0)."
                                },
                                "asset_id": {
                                    "type": "string",
                                    "description": "Optional asset identifier."
                                },
                                "material": {
                                    "type": "string",
                                    "description": "Optional MechCore material preset override (default brushed_steel)."
                                },
                                "output_html": {
                                    "type": "string",
                                    "description": "Output path for default standalone interactive .html (defaults to <asset_id>.html)."
                                },
                                "output_json": {
                                    "type": "string",
                                    "description": "Optional path to save the generated editable MechCore JSON code."
                                },
                                "render_png": {
                                    "type": "boolean",
                                    "description": "Optional: if true, also attach a 4-view PNG preview (default false)."
                                }
                            }
                        }
                    }
                ]
            }
        })),
        "tools/call" => Some(handle_tools_call(req_id, &params)),
        _ => Some(json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {
                "code": -32601,
                "message": format!("Method not found: {method}")
            }
        })),
    }
}

fn extract_feature_tree_json(args: &Value) -> Result<String, String> {
    let ft = args
        .get("feature_tree")
        .ok_or_else(|| "missing required argument 'feature_tree'".to_string())?;
    if let Some(s) = ft.as_str() {
        Ok(s.to_string())
    } else if ft.is_object() {
        serde_json::to_string(ft).map_err(|e| format!("failed to serialize feature_tree: {e}"))
    } else {
        Err("'feature_tree' must be a JSON object or JSON string".to_string())
    }
}

fn tool_ok(req_id: Value, payload: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": req_id,
        "result": {
            "content": [
                {
                    "type": "text",
                    "text": serde_json::to_string_pretty(&payload).unwrap_or_default()
                }
            ],
            "isError": false
        }
    })
}

fn tool_ok_with_optional_png(req_id: Value, payload: Value, png: Option<Vec<u8>>) -> Value {
    let Some(png_bytes) = png else {
        return tool_ok(req_id, payload);
    };
    json!({
        "jsonrpc": "2.0",
        "id": req_id,
        "result": {
            "content": [
                {
                    "type": "text",
                    "text": serde_json::to_string_pretty(&payload).unwrap_or_default()
                },
                {
                    "type": "image",
                    "data": base64_encode(&png_bytes),
                    "mimeType": "image/png"
                }
            ],
            "isError": false
        }
    })
}

fn tool_err(req_id: Value, message: String) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": req_id,
        "result": {
            "content": [
                {
                    "type": "text",
                    "text": serde_json::to_string_pretty(&json!({ "error": message })).unwrap_or(message)
                }
            ],
            "isError": true
        }
    })
}

fn handle_tools_call(req_id: Value, params: &Value) -> Value {
    let tool_name = params.get("name").and_then(Value::as_str).unwrap_or("");
    let args = params.get("arguments").unwrap_or(&Value::Null);

    match tool_name {
        "validate_schema" => {
            let json_str = match extract_feature_tree_json(args) {
                Ok(s) => s,
                Err(e) => return tool_err(req_id, e),
            };
            match serde_json::from_str::<AssetDocument>(&json_str) {
                Ok(doc) => match doc.validate() {
                    Ok(()) => tool_ok(
                        req_id,
                        json!({
                            "valid": true,
                            "asset_id": doc.asset_id,
                            "units": doc.units,
                            "coordinate_system": doc.coordinate_system,
                            "material_preset": doc.material_preset,
                            "op_count": doc.ops.len(),
                            "uv_channels": 0
                        }),
                    ),
                    Err(e) => tool_err(req_id, format!("Schema validation failed: {e}")),
                },
                Err(e) => tool_err(req_id, format!("JSON parse error: {e}")),
            }
        }
        "compile_feature_tree" => {
            let json_str = match extract_feature_tree_json(args) {
                Ok(s) => s,
                Err(e) => return tool_err(req_id, e),
            };
            let output_path = args.get("output_path").and_then(Value::as_str);
            let output_html_arg = args.get("output_html").and_then(Value::as_str);
            let lighting = args
                .get("lighting_preset")
                .and_then(Value::as_str)
                .unwrap_or("industrial_studio");
            let render_png = args
                .get("render_png")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let output_png = args.get("output_png").and_then(Value::as_str);
            let include_base64 = args
                .get("include_base64")
                .and_then(Value::as_bool)
                .unwrap_or(false);

            let doc: AssetDocument = match serde_json::from_str(&json_str) {
                Ok(d) => d,
                Err(e) => return tool_err(req_id, format!("JSON parse error: {e}")),
            };

            let t0 = Instant::now();
            let scene = match compile_document(&doc) {
                Ok(s) => s,
                Err(e) => return tool_err(req_id, format!("Compilation failed: {e}")),
            };
            let report = inspect_scene(&scene);
            let mcb = serialize_mcb(&scene);
            let html = export_standalone_html(&scene, &report, lighting);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

            // Default: always output standalone interactive HTML
            let html_path = if let Some(h) = output_html_arg {
                h.to_string()
            } else if let Some(p) = output_path {
                if p.to_ascii_lowercase().ends_with(".html") {
                    p.to_string()
                } else {
                    format!("{}.html", sanitize_stem(&scene.asset_id))
                }
            } else {
                format!("{}.html", sanitize_stem(&scene.asset_id))
            };

            if let Err(e) = fs::write(&html_path, html.as_bytes()) {
                return tool_err(req_id, format!("Failed to write HTML '{html_path}': {e}"));
            }

            if let Some(p) = output_path {
                if p.to_ascii_lowercase().ends_with(".mcb") {
                    if let Err(e) = fs::write(p, &mcb) {
                        return tool_err(req_id, format!("Failed to write MCB '{p}': {e}"));
                    }
                }
            }

            let png_opt = if render_png || output_png.is_some() {
                let png = render_four_view_png(&scene, 256);
                if let Some(pp) = output_png {
                    if let Err(e) = fs::write(pp, &png) {
                        return tool_err(req_id, format!("Failed to write PNG '{pp}': {e}"));
                    }
                }
                Some(png)
            } else {
                None
            };

            let mut payload = json!({
                "status": "ok",
                "format": "MCB1",
                "has_uv": false,
                "asset_id": scene.asset_id,
                "vertex_count": scene.mesh.vertex_count(),
                "triangle_count": scene.mesh.triangle_count(),
                "instance_count": scene.instances.len(),
                "mcb_bytes": mcb.len(),
                "html_bytes": html.len(),
                "output_html": html_path,
                "output_path": output_path,
                "output_png": output_png,
                "lighting_preset": lighting,
                "elapsed_ms": (elapsed_ms * 1000.0).round() / 1000.0
            });
            if include_base64 {
                payload["mcb_base64"] = Value::String(base64_encode(&mcb));
            }
            tool_ok_with_optional_png(req_id, payload, png_opt)
        }
        "inspect_scene" => {
            let json_str = match extract_feature_tree_json(args) {
                Ok(s) => s,
                Err(e) => return tool_err(req_id, e),
            };
            match inspect_json(&json_str) {
                Ok(report) => tool_ok(req_id, serde_json::to_value(report).unwrap_or(Value::Null)),
                Err(e) => tool_err(req_id, format!("Inspection failed: {e}")),
            }
        }
        "instantiate_jig" => {
            let jig_name = match args.get("jig_name").and_then(Value::as_str) {
                Some(n) => n,
                None => return tool_err(req_id, "missing required argument 'jig_name'".to_string()),
            };
            if jig_name == "list" {
                return tool_ok(req_id, json!({ "jigs": list_jigs() }));
            }
            let params_val = args.get("params").cloned().unwrap_or_else(|| json!({}));
            let do_compile = args.get("compile").and_then(Value::as_bool).unwrap_or(true);
            let output_path = args.get("output_path").and_then(Value::as_str);
            let output_html_arg = args.get("output_html").and_then(Value::as_str);
            let render_png = args
                .get("render_png")
                .and_then(Value::as_bool)
                .unwrap_or(false);

            match instantiate_jig(jig_name, &params_val) {
                Ok(doc) => {
                    if !do_compile && output_path.is_none() && output_html_arg.is_none() {
                        return tool_ok(req_id, json!({ "jig": jig_name, "feature_tree": doc }));
                    }
                    let t0 = Instant::now();
                    match compile_document(&doc) {
                        Ok(scene) => {
                            let mcb = serialize_mcb(&scene);
                            let report = inspect_scene(&scene);
                            let html = export_standalone_html(&scene, &report, "industrial_studio");
                            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

                            let html_path = output_html_arg
                                .map(|s| s.to_string())
                                .unwrap_or_else(|| format!("{}.html", sanitize_stem(&doc.asset_id)));
                            if let Err(e) = fs::write(&html_path, html.as_bytes()) {
                                return tool_err(req_id, format!("Failed to write '{html_path}': {e}"));
                            }
                            if let Some(path) = output_path {
                                if path.to_ascii_lowercase().ends_with(".mcb") {
                                    if let Err(e) = fs::write(path, &mcb) {
                                        return tool_err(req_id, format!("Failed to write '{path}': {e}"));
                                    }
                                }
                            }
                            let png_opt = if render_png {
                                Some(render_four_view_png(&scene, 256))
                            } else {
                                None
                            };
                            tool_ok_with_optional_png(
                                req_id,
                                json!({
                                    "jig": jig_name,
                                    "asset_id": doc.asset_id,
                                    "mcb_bytes": mcb.len(),
                                    "html_bytes": html.len(),
                                    "output_html": html_path,
                                    "output_path": output_path,
                                    "elapsed_ms": (elapsed_ms * 1000.0).round() / 1000.0,
                                    "inspection": report
                                }),
                                png_opt,
                            )
                        }
                        Err(e) => tool_err(req_id, format!("Jig compile failed: {e}")),
                    }
                }
                Err(e) => tool_err(req_id, e),
            }
        }
        "render_preview" => {
            let json_str = match extract_feature_tree_json(args) {
                Ok(s) => s,
                Err(e) => return tool_err(req_id, e),
            };
            let size_px = args
                .get("size_px")
                .and_then(Value::as_u64)
                .map(|v| v as u32)
                .unwrap_or(256);
            let output_path = args.get("output_path").and_then(Value::as_str);

            let t0 = Instant::now();
            let doc: AssetDocument = match serde_json::from_str(&json_str) {
                Ok(d) => d,
                Err(e) => return tool_err(req_id, format!("JSON parse error: {e}")),
            };
            let scene = match compile_document(&doc) {
                Ok(s) => s,
                Err(e) => return tool_err(req_id, format!("Compile failed: {e}")),
            };
            let clip_plane: Option<ClipPlane> = args
                .get("clip_plane")
                .and_then(|v| serde_json::from_value(v.clone()).ok());
            let png = render_four_view_png_with_clip(&scene, size_px, clip_plane);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

            if let Some(path) = output_path {
                if let Err(e) = fs::write(path, &png) {
                    return tool_err(req_id, format!("Failed to write PNG '{path}': {e}"));
                }
            }

            let summary = json!({
                "status": "ok",
                "asset_id": scene.asset_id,
                "views": ["Front", "Right", "Top", "Isometric"],
                "size_px": size_px.clamp(128, 768) & !1,
                "png_bytes": png.len(),
                "elapsed_ms": (elapsed_ms * 1000.0).round() / 1000.0,
                "output_path": output_path
            });

            tool_ok_with_optional_png(req_id, summary, Some(png))
        }
        "export_stl" => {
            let json_str = match extract_feature_tree_json(args) {
                Ok(s) => s,
                Err(e) => return tool_err(req_id, e),
            };
            let output_path = match args.get("output_path").and_then(Value::as_str) {
                Some(p) if !p.is_empty() => p,
                _ => return tool_err(req_id, "missing required argument 'output_path'".to_string()),
            };
            let t0 = Instant::now();
            match export_json_to_stl(&json_str) {
                Ok(stl) => {
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    if let Err(e) = fs::write(output_path, &stl) {
                        return tool_err(req_id, format!("Failed to write STL '{output_path}': {e}"));
                    }
                    let tris = if stl.len() >= 84 {
                        u32::from_le_bytes([stl[80], stl[81], stl[82], stl[83]])
                    } else {
                        0
                    };
                    tool_ok(
                        req_id,
                        json!({
                            "status": "ok",
                            "format": "STL_BINARY",
                            "triangle_count": tris,
                            "stl_bytes": stl.len(),
                            "elapsed_ms": (elapsed_ms * 1000.0).round() / 1000.0,
                            "output_path": output_path
                        }),
                    )
                }
                Err(e) => tool_err(req_id, format!("STL export failed: {e}")),
            }
        }
        "evaluate_assembly" => {
            let json_str = match extract_feature_tree_json(args) {
                Ok(s) => s,
                Err(e) => return tool_err(req_id, e),
            };
            let doc: AssetDocument = match serde_json::from_str(&json_str) {
                Ok(d) => d,
                Err(e) => return tool_err(req_id, format!("JSON parse error: {e}")),
            };
            let mut overrides: HashMap<String, f32> = HashMap::new();
            if let Some(obj) = args.get("joint_values").and_then(Value::as_object) {
                for (k, v) in obj {
                    if let Some(num) = v.as_f64() {
                        overrides.insert(k.clone(), num as f32);
                    }
                }
            }
            let explode_override = args
                .get("explode_factor")
                .and_then(Value::as_f64)
                .map(|v| v as f32);
            let output_html_arg = args.get("output_html").and_then(Value::as_str);
            let output_mcb = args.get("output_mcb").and_then(Value::as_str);
            let do_render = args
                .get("render_png")
                .or_else(|| args.get("render_preview"))
                .and_then(Value::as_bool)
                .unwrap_or(false);

            let t0 = Instant::now();
            let scene = match compile_document_with_pose(&doc, &overrides, explode_override) {
                Ok(s) => s,
                Err(e) => return tool_err(req_id, format!("Assembly FK failed: {e}")),
            };
            let mcb = serialize_mcb(&scene);
            let report = inspect_scene(&scene);
            let html = export_standalone_html(&scene, &report, "industrial_studio");
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let html_path = output_html_arg
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("{}.html", sanitize_stem(&scene.asset_id)));
            if let Err(e) = fs::write(&html_path, html.as_bytes()) {
                return tool_err(req_id, format!("Failed to write HTML '{html_path}': {e}"));
            }
            if let Some(path) = output_mcb {
                if let Err(e) = fs::write(path, &mcb) {
                    return tool_err(req_id, format!("Failed to write '{path}': {e}"));
                }
            }

            let summary = json!({
                "status": "ok",
                "asset_id": scene.asset_id,
                "mcb_bytes": mcb.len(),
                "html_bytes": html.len(),
                "output_html": html_path,
                "output_mcb": output_mcb,
                "elapsed_ms": (elapsed_ms * 1000.0).round() / 1000.0,
                "inspection": report
            });
            let png_opt = if do_render {
                Some(render_four_view_png(&scene, 256))
            } else {
                None
            };
            tool_ok_with_optional_png(req_id, summary, png_opt)
        }
        "export_glb" => {
            let json_str = match extract_feature_tree_json(args) {
                Ok(s) => s,
                Err(e) => return tool_err(req_id, e),
            };
            let output_path = match args.get("output_path").and_then(Value::as_str) {
                Some(p) if !p.is_empty() => p,
                _ => return tool_err(req_id, "missing required argument 'output_path'".to_string()),
            };
            let t0 = Instant::now();
            match export_json_to_glb(&json_str) {
                Ok(glb) => {
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    if let Err(e) = fs::write(output_path, &glb) {
                        return tool_err(req_id, format!("Failed to write GLB '{output_path}': {e}"));
                    }
                    tool_ok(
                        req_id,
                        json!({
                            "status": "ok",
                            "format": "GLTF2_GLB",
                            "has_uv": false,
                            "glb_bytes": glb.len(),
                            "elapsed_ms": (elapsed_ms * 1000.0).round() / 1000.0,
                            "output_path": output_path
                        }),
                    )
                }
                Err(e) => tool_err(req_id, format!("GLB export failed: {e}")),
            }
        }
        "image_to_code" => {
            let image_path = match args.get("image_path").and_then(Value::as_str) {
                Some(p) if !p.is_empty() => p,
                _ => return tool_err(req_id, "missing required argument 'image_path'".to_string()),
            };
            let asset_id = args.get("asset_id").and_then(Value::as_str);
            let mode = args.get("mode").and_then(Value::as_str).unwrap_or("revolve");
            let height_mm = args
                .get("height_mm")
                .and_then(Value::as_f64)
                .map(|v| v as f32)
                .unwrap_or(200.0);
            let depth_mm = args
                .get("depth_mm")
                .and_then(Value::as_f64)
                .map(|v| v as f32)
                .unwrap_or(40.0);
            let material = args
                .get("material")
                .and_then(Value::as_str)
                .map(|s| s.to_string());
            let output_html_arg = args.get("output_html").and_then(Value::as_str);
            let output_json = args.get("output_json").and_then(Value::as_str);
            let render_png = args
                .get("render_png")
                .and_then(Value::as_bool)
                .unwrap_or(false);

            let t0 = Instant::now();
            let res = match image_file_to_code(
                Path::new(image_path),
                asset_id,
                mode,
                height_mm,
                depth_mm,
                material,
            ) {
                Ok(r) => r,
                Err(e) => return tool_err(req_id, format!("image_to_code failed: {e}")),
            };
            let scene = match compile_document(&res.document) {
                Ok(s) => s,
                Err(e) => return tool_err(req_id, format!("Compile failed: {e}")),
            };
            let routing = route_document_kernels(&res.document);
            let report = inspect_scene(&scene);
            let html = export_standalone_html(&scene, &report, &res.lighting_preset);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let html_path = output_html_arg
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("{}.html", sanitize_stem(&res.document.asset_id)));
            if let Err(e) = fs::write(&html_path, html.as_bytes()) {
                return tool_err(req_id, format!("Failed to write HTML '{html_path}': {e}"));
            }
            if let Some(jp) = output_json {
                let pretty = serde_json::to_string_pretty(&res.document).unwrap_or_default();
                if let Err(e) = fs::write(jp, pretty.as_bytes()) {
                    return tool_err(req_id, format!("Failed to write JSON '{jp}': {e}"));
                }
            }
            let png_opt = if render_png {
                Some(render_four_view_png(&scene, 256))
            } else {
                None
            };

            tool_ok_with_optional_png(
                req_id,
                json!({
                    "status": "ok",
                    "mode": mode,
                    "asset_id": res.document.asset_id,
                    "lighting_preset": res.lighting_preset,
                    "dominant_rgb": res.dominant_rgb,
                    "foreground_ratio": res.foreground_ratio,
                    "output_html": html_path,
                    "output_json": output_json,
                    "html_bytes": html.len(),
                    "elapsed_ms": (elapsed_ms * 1000.0).round() / 1000.0,
                    "kernel_routing": routing,
                    "feature_tree": res.document,
                    "inspection": report
                }),
                png_opt,
            )
        }
        "cad_to_code" => {
            let cad_path = args.get("cad_path").and_then(Value::as_str);
            let step_text = args.get("step_text").and_then(Value::as_str);
            let dxf_text = args.get("dxf_text").and_then(Value::as_str);
            let svg_text = args.get("svg_text").and_then(Value::as_str);
            let extrude_h = args
                .get("extrude_height_mm")
                .and_then(Value::as_f64)
                .map(|v| v as f32)
                .unwrap_or(10.0);
            let asset_id = args.get("asset_id").and_then(Value::as_str);
            let material = args
                .get("material")
                .and_then(Value::as_str)
                .map(|s| s.to_string());
            let output_html_arg = args.get("output_html").and_then(Value::as_str);
            let output_json = args.get("output_json").and_then(Value::as_str);
            let render_png = args
                .get("render_png")
                .and_then(Value::as_bool)
                .unwrap_or(false);

            let t0 = Instant::now();
            let res = if let Some(text) = step_text {
                match step_text_to_code(text, asset_id.unwrap_or("step_part"), material) {
                    Ok(r) => r,
                    Err(e) => return tool_err(req_id, format!("STEP parse failed: {e}")),
                }
            } else if let Some(text) = dxf_text {
                match dxf_text_to_code(text, asset_id.unwrap_or("dxf_part"), extrude_h, material) {
                    Ok(r) => r,
                    Err(e) => return tool_err(req_id, format!("DXF parse failed: {e}")),
                }
            } else if let Some(text) = svg_text {
                match svg_text_to_code(text, asset_id.unwrap_or("svg_part"), extrude_h, material) {
                    Ok(r) => r,
                    Err(e) => return tool_err(req_id, format!("SVG parse failed: {e}")),
                }
            } else if let Some(path) = cad_path {
                match cad_file_to_code(Path::new(path), asset_id, material) {
                    Ok(r) => r,
                    Err(e) => return tool_err(req_id, format!("cad_to_code failed: {e}")),
                }
            } else {
                return tool_err(
                    req_id,
                    "provide 'cad_path' (.step/.stp/.stl/.obj/.dxf/.svg) or 'step_text'/'dxf_text'/'svg_text'".to_string(),
                );
            };
            let routing = route_document_kernels(&res.document);

            let scene = match compile_document(&res.document) {
                Ok(s) => s,
                Err(e) => return tool_err(req_id, format!("Compile failed: {e}")),
            };
            let report = inspect_scene(&scene);
            let html = export_standalone_html(&scene, &report, "industrial_studio");
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let html_path = output_html_arg
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("{}.html", sanitize_stem(&res.document.asset_id)));
            if let Err(e) = fs::write(&html_path, html.as_bytes()) {
                return tool_err(req_id, format!("Failed to write HTML '{html_path}': {e}"));
            }
            if let Some(jp) = output_json {
                let pretty = serde_json::to_string_pretty(&res.document).unwrap_or_default();
                if let Err(e) = fs::write(jp, pretty.as_bytes()) {
                    return tool_err(req_id, format!("Failed to write JSON '{jp}': {e}"));
                }
            }
            let png_opt = if render_png {
                Some(render_four_view_png(&scene, 256))
            } else {
                None
            };

            tool_ok_with_optional_png(
                req_id,
                json!({
                    "status": "ok",
                    "source_format": res.source_format,
                    "asset_id": res.document.asset_id,
                    "detected_entities": res.detected_entities,
                    "detected_cylinders": res.detected_cylinders,
                    "detected_circles": res.detected_circles,
                    "output_html": html_path,
                    "output_json": output_json,
                    "html_bytes": html.len(),
                    "elapsed_ms": (elapsed_ms * 1000.0).round() / 1000.0,
                    "kernel_routing": routing,
                    "feature_tree": res.document,
                    "inspection": report
                }),
                png_opt,
            )
        }
        _ => json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {
                "code": -32602,
                "message": format!("Unknown tool: {tool_name}")
            }
        }),
    }
}
