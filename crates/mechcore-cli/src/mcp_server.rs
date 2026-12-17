//! Standard JSON-RPC 2.0 stdio MCP Server for MechCore-RS v1.5.7.
//!
//! Exposes 5 streamlined v1.5.7 Agent tools (while retaining legacy tool-name dispatch):
//! - `eval`: Stateful incremental MechScript v2 compiler with `def` macros, loops, `bevel`/`shell`
//!   & `|` pipe syntax, FK assemblies, swept self-collision audit, auto-undo snapshots, and one-shot
//!   `out[]` export (`.html`/`.glb`/`.stl`/`.3mf`/`.step`/`.svg`/`.mcb`/`.png`/`.json`/`.urdf`).
//! - `pose`: Pose, explode, cutaway-render, or export the active session or a local `feature_tree_path` JSON.
//! - `inspect`: Audit active session or local JSON for watertight topology, DFM wall-thickness &
//!   overhang metrics, swept self-collisions, exact clearances, BOM, and physical mass/CoM.
//! - `import_cad`: Reverse-engineer external CAD (`.step`/`.stp`/`.stl`/`.obj`/`.dxf`/`.svg` or text)
//!   or photo (`.png`/`.jpg`/`.bmp`) into editable MechCore JSON and interactive `.html`.
//! - `tx`: Session transaction manager (`checkpoint`, `rollback`, `undo`, `list`, `reset`).

use mechcore_kernel::assembly::export_urdf_xml;
use mechcore_kernel::cad_export::{
    export_3mf, export_step_ap214, export_step_ap214_instanced, verify_step_roundtrip,
};
use mechcore_kernel::cad_to_code::{cad_file_to_code, step_text_to_code};
use mechcore_kernel::drawing::export_svg_drawing;
use mechcore_kernel::html_exporter::{export_standalone_html, export_standalone_html_with_mcb};
use mechcore_kernel::image_to_code::image_file_to_code;
use mechcore_kernel::inspect::{inspect_scene, inspect_scene_with_mode, VerifyMode};
use mechcore_kernel::io_formats::export_glb_with_uv;
use mechcore_kernel::section::slice_section;
use mechcore_kernel::uv::UvMode;
use mechcore_kernel::jigs::{instantiate_jig, list_jigs};
use mechcore_kernel::preview::{render_four_view_png, render_four_view_png_with_clip, ClipPlane};
use mechcore_kernel::router::route_document_kernels;
use mechcore_kernel::schema::AssetDocument;
use mechcore_kernel::script::{eval_mechscript_env, ScriptEnv};
use mechcore_kernel::serializer::{serialize_mcb, serialized_mcb_size};
use mechcore_kernel::sketch_to_code::{dxf_text_to_code, svg_text_to_code};
use mechcore_kernel::stl::export_binary_stl;
use mechcore_kernel::compile_cache::CompileCache;
use mechcore_kernel::{
    audit_swept_motion, audit_swept_motion_cached, audit_swept_motion_with_pose_cached,
    compile_document, compile_document_cached,
    compile_document_with_pose_cached, export_json_to_stl, inspect_json, CompileError,
    CompiledNodeMap,
};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::{self, BufRead, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

const MAX_RPC_LINE_BYTES: usize = 16 * 1024 * 1024; // 16 MiB
const MAX_UNDO_DEPTH: usize = 20;

#[derive(Clone)]
struct SessionSnapshot {
    doc: AssetDocument,
    env: ScriptEnv,
    nodes: CompiledNodeMap,
}

struct ScriptSession {
    doc: AssetDocument,
    env: ScriptEnv,
    nodes: CompiledNodeMap,
    cache: CompileCache,
    checkpoints: HashMap<String, SessionSnapshot>,
    undo_stack: Vec<SessionSnapshot>,
}

fn default_asset_doc() -> AssetDocument {
    AssetDocument {
        asset_id: "mechscript_asset".to_string(),
        units: "mm".to_string(),
        coordinate_system: "right_handed_z_up".to_string(),
        material_preset: "car_paint_clearcoat".to_string(),
        explode_factor: 0.0,
        strict_topology: true,
        part_anchors: HashMap::new(),
        part_anchor_axes: std::collections::HashMap::new(),
        assertions: Vec::new(),
        allow_contact: Vec::new(),
        part_densities: HashMap::new(),
        ops: Vec::new(),
        assembly: Vec::new(),
    }
}

fn script_session() -> &'static Mutex<ScriptSession> {
    static SESSION: OnceLock<Mutex<ScriptSession>> = OnceLock::new();
    SESSION.get_or_init(|| {
        Mutex::new(ScriptSession {
            doc: default_asset_doc(),
            env: ScriptEnv::default(),
            nodes: HashMap::new(),
            cache: CompileCache::default(),
            checkpoints: HashMap::new(),
            undo_stack: Vec::new(),
        })
    })
}

pub const SERVER_NAME: &str = "mechcore-rs";
pub const PROTOCOL_VERSION: &str = "2024-11-05";
pub const SERVER_INSTRUCTIONS: &str = "MechCore-RS v1.5.7 Headless CAD/Assembly Engine (Z-up, units: mm, at=[x,y,z] is part center).
DIRECT EXECUTION: Call `eval` directly with the complete model script and `out[]` on turn 1. Do NOT read README/source docs or run hello-world/smoke tests first—syntax errors auto-rollback with line diagnostics, and every success pushes an undo snapshot (20 levels).
TOOLS: `eval` (stateful MechScript v2 + one-shot `out[]` export), `pose` (FK pose/explode/cutaway/export), `inspect` (watertight/DFM/swept-collision/BOM/mass), `import_cad` (STEP/STL/OBJ/DXF/SVG/photo -> JSON+HTML), `tx` (checkpoint/rollback/undo/list/reset).
CANONICAL EXAMPLE:
  asset(\"flange\", mat=\"brushed_steel\")
  cyl(\"bore\", r=15, h=20)
  cyl(\"body\", r=45, h=12) | sub(\"bore\") | bevel(r=1.5)
  holes(\"body\", n=6, bcr=32, r=4, h=16)
PIPE RULE: `|` auto-binds upstream part id in place (`part | sub(\"tool\") | bevel(r=2) | shell(t=3)`). Same id updates in place; pass `reset:true` to start fresh.";

/// Resolves a user-supplied file path strictly within the workspace root
/// (`MECHCORE_WORKSPACE_DIR` if set and non-empty, otherwise `std::env::current_dir()`).
/// Rejects path traversal (`..`) and symlinks escaping the workspace root.
fn resolve_sandboxed_path(raw: &str, must_exist: bool) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("file path cannot be empty".to_string());
    }
    if trimmed.contains('\0') {
        return Err("file path cannot contain null bytes".to_string());
    }

    let workspace_raw = match env::var("MECHCORE_WORKSPACE_DIR") {
        Ok(val) if !val.trim().is_empty() => PathBuf::from(val),
        _ => env::current_dir()
            .map_err(|e| format!("failed to determine workspace directory: {e}"))?,
    };
    let root = fs::canonicalize(&workspace_raw).map_err(|e| {
        format!(
            "failed to canonicalize workspace root '{}': {e}",
            workspace_raw.display()
        )
    })?;

    let raw_path = Path::new(trimmed);
    let candidate = if raw_path.is_absolute() {
        raw_path.to_path_buf()
    } else {
        root.join(raw_path)
    };

    // Lexically normalize '.' and '..' components without touching the filesystem.
    let mut normalized = PathBuf::new();
    for comp in candidate.components() {
        match comp {
            Component::Prefix(p) => normalized.push(p.as_os_str()),
            Component::RootDir => normalized.push(Component::RootDir.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if !normalized.pop() {
                    return Err(format!(
                        "path '{raw}' escapes workspace root '{}'",
                        root.display()
                    ));
                }
            }
            Component::Normal(seg) => normalized.push(seg),
        }
    }

    if must_exist {
        let resolved = fs::canonicalize(&normalized)
            .map_err(|e| format!("failed to resolve path '{raw}': {e}"))?;
        if !resolved.starts_with(&root) {
            return Err(format!(
                "path '{raw}' resolves outside workspace root '{}'",
                root.display()
            ));
        }
        return Ok(resolved);
    }

    // For output paths that may not exist yet, canonicalize the deepest existing ancestor
    // to prevent symlink escapes, then append the remaining normalized components.
    let mut existing_ancestor = normalized.as_path();
    while !existing_ancestor.exists() {
        match existing_ancestor.parent() {
            Some(p) if !p.as_os_str().is_empty() => existing_ancestor = p,
            _ => {
                return Err(format!(
                    "path '{raw}' has no existing ancestor within workspace root '{}'",
                    root.display()
                ));
            }
        }
    }
    let canon_ancestor = fs::canonicalize(existing_ancestor)
        .map_err(|e| format!("failed to canonicalize parent of '{raw}': {e}"))?;
    if !canon_ancestor.starts_with(&root) {
        return Err(format!(
            "path '{raw}' resolves outside workspace root '{}'",
            root.display()
        ));
    }
    let rel_tail = normalized.strip_prefix(existing_ancestor).map_err(|_| {
        format!("path '{raw}' could not be resolved relative to workspace root")
    })?;
    let mut final_path = canon_ancestor;
    for comp in rel_tail.components() {
        match comp {
            Component::Normal(seg) => final_path.push(seg),
            _ => {
                return Err(format!(
                    "path '{raw}' contains invalid relative component"
                ));
            }
        }
    }
    if !final_path.starts_with(&root) {
        return Err(format!(
            "path '{raw}' escapes workspace root '{}'",
            root.display()
        ));
    }
    Ok(final_path)
}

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

/// Runs the blocking stdio MCP server loop until stdin EOF, capping each line at 16 MiB.
pub fn run_stdio_server() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut out = io::BufWriter::new(stdout.lock());
    let mut buf = Vec::new();

    loop {
        buf.clear();
        let n = {
            let mut limited = reader.by_ref().take((MAX_RPC_LINE_BYTES + 1) as u64);
            limited.read_until(b'\n', &mut buf)?
        };
        if n == 0 {
            break;
        }
        if buf.len() > MAX_RPC_LINE_BYTES {
            // Drain the remainder of the oversized line until '\n' or EOF.
            if !buf.ends_with(b"\n") {
                loop {
                    let available = reader.fill_buf()?;
                    if available.is_empty() {
                        break;
                    }
                    if let Some(pos) = available.iter().position(|&b| b == b'\n') {
                        reader.consume(pos + 1);
                        break;
                    }
                    let len = available.len();
                    reader.consume(len);
                }
            }
            let err_resp = json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": {
                    "code": -32600,
                    "message": format!("Invalid Request: line exceeds {MAX_RPC_LINE_BYTES} byte limit")
                }
            });
            serde_json::to_writer(&mut out, &err_resp)
                .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;
            out.write_all(b"\n")?;
            out.flush()?;
            continue;
        }

        let line = match std::str::from_utf8(&buf) {
            Ok(s) => s,
            Err(e) => {
                let err_resp = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": {
                        "code": -32700,
                        "message": format!("Parse error: invalid UTF-8: {e}")
                    }
                });
                serde_json::to_writer(&mut out, &err_resp)
                    .map_err(|err| io::Error::new(io::ErrorKind::Other, err))?;
                out.write_all(b"\n")?;
                out.flush()?;
                continue;
            }
        };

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

fn invalid_request(id: Value, message: impl Into<String>) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": -32600,
            "message": message.into()
        }
    })
}

/// Handles a single JSON-RPC 2.0 request line. Returns `None` for notifications (no `id` or `id: null`).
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

    let Some(obj) = req.as_object() else {
        return Some(invalid_request(
            Value::Null,
            "Invalid Request: payload must be a JSON object",
        ));
    };

    let id = obj.get("id").cloned();
    let resp_id = match &id {
        Some(v) if v.is_string() || v.is_number() => v.clone(),
        _ => Value::Null,
    };

    if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return Some(invalid_request(
            resp_id,
            "Invalid Request: 'jsonrpc' must be \"2.0\"",
        ));
    }

    let Some(method) = obj.get("method").and_then(Value::as_str) else {
        return Some(invalid_request(
            resp_id,
            "Invalid Request: 'method' must be a string",
        ));
    };
    if method.is_empty() {
        return Some(invalid_request(
            resp_id,
            "Invalid Request: 'method' cannot be empty",
        ));
    }

    if method.starts_with("notifications/") {
        return None;
    }

    let req_id = match id {
        None | Some(Value::Null) => return None,
        Some(v) if v.is_string() || v.is_number() => v,
        Some(_) => {
            return Some(invalid_request(
                Value::Null,
                "Invalid Request: 'id' must be a string, number, or null",
            ));
        }
    };

    let params = obj.get("params").cloned().unwrap_or(Value::Null);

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
                },
                "instructions": SERVER_INSTRUCTIONS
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
                        "name": "eval",
                        "description": "Stateful MechScript v2 CAD/Assembly compiler (Z-up, mm; at=[x,y,z] is center; auto-rollback on error; auto-undo; one-shot out[] export to .html/.glb/.stl/.3mf/.step/.svg/.mcb/.png/.json/.urdf). DIRECT EXECUTION: Call eval directly with the complete script on turn 1—do NOT read docs or run smoke/probe tests first.\nExample:\n  asset(\"flange\", mat=\"brushed_steel\")\n  cyl(\"bore\", r=15, h=20)\n  cyl(\"body\", r=45, h=12) | sub(\"bore\") | bevel(r=1.5)\n  holes(\"body\", n=6, bcr=32, r=4, h=16)\nFlow: asset(\"name\", mat=) | let r=82 | del(\"id\") | load(\"a.json\") | jig(\"pipe_flange|mounting_bracket|electric_motor|industrial_enclosure|spur_gear|robot_arm_link|bonsai_tree\", params='{}') | def f(a): (indented) | for i in 0..6: (sin/cos deg, \"b_\"+i) | pipe `|` auto-binds upstream id in place (`| sub(\"t\") | union(\"t\") | bevel(r=2) | shell(t=3)`).\nPrims (mat=, col=[r,g,b], at=[x,y,z]): cyl(\"id\", r=, h=, segs=48), box(\"id\", size=[x,y,z], r=0), cone(\"id\", r0=, r1=0, h=), torus(\"id\", R=, r=), hollow_box(\"id\", size=, t=, open=\"top\"), rev(\"id\", prof=[[r,h],...], axis=\"Z\"), loft(\"id\", secs=[[x,y,z,rx,ry,exp,\"Z\"],...]), extrude(\"id\", poly=[[x,y],...], h=), tube(\"id\", pts=[[x,y,z],...], r=), gear(\"id\", m=, z=, h=), coil(\"id\", R=, r=, turns=, pitch=).\nOps: holes(\"id\", n=, bcr=, r=, h=, bore=), sub/union/intersect(\"id\", \"target\", \"tool\"), bool(\"id\", op=\"Union|Subtract|Intersect\", target=, tool=), bevel(\"id\", src=, r=, sel=\"all|top|bottom|sides|top_rim|bottom_rim|outer_rim|vertical|horizontal|sharp\"), shell(\"id\", src=, t=), subdiv(\"id\", src=, levels=1..3, crease=42), mirror(\"id\", src=, plane=\"XY|XZ|YZ\"), array(\"id\", src=, n=, step=[x,y,z]), polar(\"id\", src=, n=, axis=\"Z\"), raw_op('{\"type\":...}').\nFK/Mates/Motion: anchor(\"part\", \"name\", [x,y,z], axis=[nx,ny,nz]), node(\"id\", parent=\"p\", part=\"m\", at=[x,y,z], rot=[rx,ry,rz], exp=[x,y,z], joint=\"X|Y|Z\", deg=0, lim=[lo,hi] | slide=\"X|Y|Z\", travel=0, mate=[\"pa\",\"ca\",\"point|coaxial|coplanar|flush|concentric_seat\"], gap=0, driver=\"drv\", ratio=1), couple(\"node\", driver=\"drv\", ratio=-0.5 | kind=\"rack_pinion\", r=15 | kind=\"screw\", pitch=4), assert_no_collision(margin=0.05), assert_clearance(\"a\", \"b\", min=1.0), assert_connected(gap=0.2), allow_contact(\"a\", \"b\"), on(\"node\", \"target\", face=\"top|bottom|left|right|front|back\", gap=0), align(\"node\", \"target\", axis=\"X|Y|Z|XY\", mode=\"min|center|max\", offset=0), density(\"part\", g_cm3).\nMaterials: brushed_steel, car_paint_clearcoat, anodized_aluminum, dark_carbon, matte_rubber, chrome, emissive_led, cast_iron, titanium, copper, brass, tinted_glass, abs_plastic, ceramic, pcb_green, safety_yellow.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "code": { "type": "string", "description": "MechScript v2 lines (incremental by default)." },
                                "reset": { "type": "boolean", "description": "If true, clear session before running code." },
                                "out": { "type": "array", "items": { "type": "string" }, "description": "Output paths (.html/.glb/.stl/.3mf/.step/.stp/.svg/.mcb/.png/.json/.urdf)." },
                                "size_px": { "type": "integer", "description": "PNG preview size (128..1536, default 512)." },
                                "render_png": { "type": "boolean", "description": "Attach inline 4-view PNG preview." },
                                "uv_mode": { "type": "string", "enum": ["none", "box", "cylindrical"], "description": "Optional opt-in UV unwrap mode for .glb export (default: none)." },
                                "step_mode": { "type": "string", "enum": ["auto", "flattened", "instanced"], "description": "STEP AP214 export structure: 'auto' (default: instanced for reused/large assemblies, flattened for single parts), 'flattened', or 'instanced'." },
                                "verify_mode": { "type": "string", "enum": ["fast", "full"], "description": "Deferred validation mode: 'fast' skips DFM/swept-motion during intermediate edits (auto-promoted to 'full' on any out[] export or strict_collision)." },
                                "strict_topology": { "type": "boolean", "description": "Default true: fail closed and rollback on empty booleans or any open/non-manifold/degenerate topology (with bad_parts & offending_tool_id diagnostics). Pass false only to inspect/debug open geometry." },
                                "strict_collision": { "type": "boolean", "description": "If true, fail without writing files when any static or full-motion-envelope collision/clearance assertion fails." },
                                "compact": { "type": "boolean", "description": "Default true (<2KB summary)." }
                            },
                            "required": ["code"]
                        }
                    },
                    {
                        "name": "pose",
                        "description": "Pose, explode, cutaway-render, or export the active session (or a local feature_tree_path JSON) without re-running script geometry. Supports joint_values, explode_factor, clip_plane, and out[] (.html/.glb/.stl/.3mf/.step/.stp/.svg/.mcb/.png/.json/.urdf).",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "feature_tree_path": { "type": "string", "description": "Optional local .json path (defaults to active eval session)." },
                                "feature_tree": { "description": "Optional inline AssetDocument JSON." },
                                "joint_values": { "type": "object", "description": "Map of node_id -> angle_deg or slide_mm." },
                                "explode_factor": { "type": "number", "description": "0.0 = assembled, 1.0 = exploded." },
                                "clip_plane": { "type": "object", "description": "Optional cutaway: {axis:\"X\"|\"Y\"|\"Z\", pos:0.0, keep_negative:true}." },
                                "out": { "type": "array", "items": { "type": "string" }, "description": "Output paths (.html/.glb/.stl/.3mf/.step/.stp/.svg/.mcb/.png/.json/.urdf)." },
                                "size_px": { "type": "integer", "description": "PNG size (128..1536, default 512)." },
                                "render_png": { "type": "boolean" },
                                "uv_mode": { "type": "string", "enum": ["none", "box", "cylindrical"], "description": "Optional opt-in UV unwrap mode for .glb export (default: none)." },
                                "step_mode": { "type": "string", "enum": ["auto", "flattened", "instanced"], "description": "STEP AP214 export structure: 'auto' (default), 'flattened', or 'instanced'." },
                                "verify_mode": { "type": "string", "enum": ["fast", "full"], "description": "Verification mode for pose (defaults to 'fast' when no out[] or strict_collision is requested; auto-promoted to 'full' on export or strict_collision)." },
                                "strict_topology": { "type": "boolean", "description": "Default true: fail closed without writing files if any part has open, non-manifold, or degenerate topology." },
                                "strict_collision": { "type": "boolean", "description": "If true, fail without writing files when any static or full-motion-envelope collision/clearance assertion fails." },
                                "compact": { "type": "boolean", "description": "Default true." }
                            }
                        }
                    },
                    {
                        "name": "inspect",
                        "description": "Audit active session (or feature_tree_path JSON): watertight topology, DFM wall-thickness & overhang metrics, swept self-collisions across joint ranges, exact clearance pairs, BOM, physical mass/CoM.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "feature_tree_path": { "type": "string", "description": "Optional local .json path (defaults to active eval session)." },
                                "feature_tree": { "description": "Optional inline AssetDocument JSON." },
                                "compact": { "type": "boolean", "description": "Default false for full inspect report." },
                                "include_all_clearances": { "type": "boolean", "description": "If true, include full O(N^2) clearance matrix (default false)." },
                                "section_plane": { "type": "object", "description": "Optional 2D cross-section slice: {axis:\"X\"|\"Y\"|\"Z\", pos:0.0, part_id?:\"...\"}." }
                            }
                        }
                    },
                    {
                        "name": "import_cad",
                        "description": "Reverse-engineer external CAD (.step/.stp/.stl/.obj/.dxf/.svg or raw text) or photo (.png/.jpg/.bmp) into editable MechCore JSON + interactive .html.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "cad_path": { "type": "string", "description": "Local .step/.stp/.stl/.obj/.dxf/.svg path." },
                                "step_text": { "type": "string" },
                                "dxf_text": { "type": "string" },
                                "svg_text": { "type": "string" },
                                "image_path": { "type": "string", "description": "Local .png/.jpg/.bmp photo path." },
                                "mode": { "type": "string", "description": "For image_path: revolve|extrude|loft." },
                                "height_mm": { "type": "number", "description": "Target height in mm for image_path (default 200)." },
                                "depth_mm": { "type": "number", "description": "Extrusion depth in mm for image_path (default 40)." },
                                "extrude_height_mm": { "type": "number" },
                                "asset_id": { "type": "string" },
                                "material": { "type": "string" },
                                "output_html": { "type": "string" },
                                "output_json": { "type": "string" },
                                "render_png": { "type": "boolean" }
                            }
                        }
                    },
                    {
                        "name": "tx",
                        "description": "Session transaction manager for the active eval session: save named checkpoints, rollback to a checkpoint, undo the latest mutation (up to 20 levels), list checkpoints/undo depth, or reset the session.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "action": {
                                    "type": "string",
                                    "enum": ["checkpoint", "rollback", "undo", "list", "reset"],
                                    "description": "Transaction action to perform on the active session."
                                },
                                "name": {
                                    "type": "string",
                                    "description": "Optional checkpoint name for 'checkpoint' or 'rollback' (default: \"default\")."
                                }
                            },
                            "required": ["action"]
                        }
                    },
                    {
                        "name": "eval_batch",
                        "description": "Transactional batch AI interface: executes multiple MechScript v2 steps in one call with COW rollback, CompileCache reuse, fast intermediate validation, mandatory full validation on out[] export or strict_collision, and structured top-5 candidate error diagnostics.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "steps": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "name": { "type": "string" },
                                            "code": { "type": "string" },
                                            "reset": { "type": "boolean" }
                                        },
                                        "required": ["code"]
                                    },
                                    "description": "Ordered list of MechScript v2 steps to execute atomically."
                                },
                                "reset": { "type": "boolean", "description": "If true, clear session before step 0." },
                                "commit_before_failure": { "type": "boolean", "description": "Default false (atomic rollback, committed_changes: []). If true, retains completed steps 0..k-1 on failure and reports exact committed_changes." },
                                "verify_mode": { "type": "string", "enum": ["fast", "full"], "description": "Final step verification mode (auto-promoted to 'full' when out[] or strict_collision is set)." },
                                "out": { "type": "array", "items": { "type": "string" }, "description": "Output paths (.html/.glb/.stl/.3mf/.step/.stp/.svg/.mcb/.png/.json/.urdf)." },
                                "uv_mode": { "type": "string", "enum": ["none", "box", "cylindrical"] },
                                "step_mode": { "type": "string", "enum": ["auto", "flattened", "instanced"] },
                                "strict_topology": { "type": "boolean", "description": "Default true: fail closed and rollback on empty booleans or any open/non-manifold/degenerate topology." },
                                "strict_collision": { "type": "boolean" },
                                "render_png": { "type": "boolean" },
                                "size_px": { "type": "integer" },
                                "compact": { "type": "boolean" }
                            },
                            "required": ["steps"]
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
    if let Some(path) = args.get("feature_tree_path").and_then(Value::as_str) {
        if !path.is_empty() {
            let safe_path = resolve_sandboxed_path(path, true)?;
            return fs::read_to_string(&safe_path)
                .map_err(|e| format!("failed to read feature_tree_path '{path}': {e}"));
        }
    }
    let ft = args
        .get("feature_tree")
        .ok_or_else(|| "missing required argument 'feature_tree' or 'feature_tree_path'".to_string())?;
    if let Some(s) = ft.as_str() {
        Ok(s.to_string())
    } else if ft.is_object() {
        serde_json::to_string(ft).map_err(|e| format!("failed to serialize feature_tree: {e}"))
    } else {
        Err("'feature_tree' must be a JSON object or JSON string".to_string())
    }
}

fn eval_doc_and_respond(req_id: Value, doc: &AssetDocument, args: &Value) -> Value {
    eval_doc_and_respond_with_cache_and_default(req_id, doc, args, None, VerifyMode::Full).0
}

fn eval_doc_and_respond_with_cache(
    req_id: Value,
    doc: &AssetDocument,
    args: &Value,
    cache: Option<&mut CompileCache>,
) -> (Value, Option<CompiledNodeMap>) {
    eval_doc_and_respond_with_cache_and_default(req_id, doc, args, cache, VerifyMode::Full)
}

fn eval_doc_and_respond_with_cache_and_default(
    req_id: Value,
    doc: &AssetDocument,
    args: &Value,
    mut cache: Option<&mut CompileCache>,
    default_verify: VerifyMode,
) -> (Value, Option<CompiledNodeMap>) {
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
    let mut output_html_arg = args.get("output_html").and_then(Value::as_str).map(|s| s.to_string());
    let mut output_mcb = args.get("output_mcb").and_then(Value::as_str).map(|s| s.to_string());
    let mut output_glb = args.get("output_glb").and_then(Value::as_str).map(|s| s.to_string());
    let mut output_stl = args.get("output_stl").and_then(Value::as_str).map(|s| s.to_string());
    let mut output_3mf = args.get("output_3mf").and_then(Value::as_str).map(|s| s.to_string());
    let mut output_step = args.get("output_step").and_then(Value::as_str).map(|s| s.to_string());
    let mut output_svg = args.get("output_svg").and_then(Value::as_str).map(|s| s.to_string());
    let mut output_png = args.get("output_png").and_then(Value::as_str).map(|s| s.to_string());
    let mut output_json = args.get("output_json").and_then(Value::as_str).map(|s| s.to_string());
    let mut output_urdf = args.get("output_urdf").and_then(Value::as_str).map(|s| s.to_string());

    if let Some(arr) = args.get("out").and_then(Value::as_array) {
        for item in arr {
            let Some(p) = item.as_str() else {
                return (tool_err(
                    req_id,
                    "all entries in 'out' must be file path strings".to_string(),
                ), None);
            };
            let low = p.to_ascii_lowercase();
            if low.ends_with(".html") || low.ends_with(".htm") {
                output_html_arg = Some(p.to_string());
            } else if low.ends_with(".glb") {
                output_glb = Some(p.to_string());
            } else if low.ends_with(".stl") {
                output_stl = Some(p.to_string());
            } else if low.ends_with(".3mf") {
                output_3mf = Some(p.to_string());
            } else if low.ends_with(".step") || low.ends_with(".stp") {
                output_step = Some(p.to_string());
            } else if low.ends_with(".svg") {
                output_svg = Some(p.to_string());
            } else if low.ends_with(".mcb") {
                output_mcb = Some(p.to_string());
            } else if low.ends_with(".png") {
                output_png = Some(p.to_string());
            } else if low.ends_with(".json") {
                output_json = Some(p.to_string());
            } else if low.ends_with(".urdf") || low.ends_with(".xml") {
                output_urdf = Some(p.to_string());
            } else {
                return (tool_err(
                    req_id,
                    format!(
                        "Unsupported extension in 'out': '{p}' (expected .html, .glb, .stl, .3mf, .step/.stp, .svg, .mcb, .png, .json, or .urdf)"
                    ),
                ), None);
            }
        }
    }

    let clip_plane: Option<ClipPlane> = match args.get("clip_plane") {
        None | Some(Value::Null) => None,
        Some(v) => match serde_json::from_value(v.clone()) {
            Ok(cp) => Some(cp),
            Err(e) => return (tool_err(req_id, format!("Invalid 'clip_plane': {e}")), None),
        },
    };
    let size_px = args
        .get("size_px")
        .and_then(Value::as_u64)
        .map(|v| u32::try_from(v).unwrap_or(u32::MAX))
        .unwrap_or(512);
    let compact = args
        .get("compact")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let include_all_clearances = args
        .get("include_all_clearances")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let do_render = args
        .get("render_png")
        .or_else(|| args.get("render_preview"))
        .and_then(Value::as_bool)
        .unwrap_or(false)
        || output_png.is_some();

    let t0 = Instant::now();
    let (scene, compiled_nodes) = match compile_document_with_pose_cached(
        doc,
        &overrides,
        explode_override,
        cache.as_deref_mut(),
    ) {
        Ok(pair) => pair,
        Err(e) => return (compile_error_response(req_id, e), None),
    };
    let strict_collision = args
        .get("strict_collision")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let requested_verify = match args.get("verify_mode").and_then(Value::as_str) {
        None => default_verify,
        Some(raw) => match VerifyMode::parse(raw) {
            Ok(m) => m,
            Err(e) => return (tool_err(req_id, e), None),
        },
    };
    let has_any_export = output_html_arg.is_some()
        || output_mcb.is_some()
        || output_glb.is_some()
        || output_stl.is_some()
        || output_3mf.is_some()
        || output_step.is_some()
        || output_svg.is_some()
        || output_png.is_some()
        || output_json.is_some()
        || output_urdf.is_some();
    // Mandatory fail-safe gate: any export or strict_collision forces Full verification.
    let effective_verify = if has_any_export || strict_collision {
        VerifyMode::Full
    } else {
        requested_verify
    };

    let mcb = if output_html_arg.is_some() || output_mcb.is_some() {
        serialize_mcb(&scene)
    } else {
        Vec::new()
    };
    let mut report = inspect_scene_with_mode(&scene, effective_verify);
    if doc.strict_topology && !report.topology.is_watertight && report.topology.triangle_count > 0 {
        return (
            tool_err_structured(
                req_id,
                json!({
                    "error": "strict_topology gate failed: scene contains non-watertight or degenerate geometry (rolled back; no files written)",
                    "topology": report.topology,
                    "retryable": true,
                    "hint": "Inspect topology.bad_parts; offset flush/coplanar boolean faces by >= 0.05 mm, avoid zero-radius cusps, or keep touching parts separate in assembly. Pass strict_topology: false only to inspect broken geometry.",
                    "committed_changes": []
                }),
            ),
            None,
        );
    }
    let req_pose_opt = if overrides.is_empty() {
        None
    } else {
        Some(&overrides)
    };
    let swept_report = if effective_verify == VerifyMode::Full {
        match audit_swept_motion_with_pose_cached(doc, cache.as_deref_mut(), req_pose_opt) {
            Ok(r) => r,
            Err(e) => return (tool_err(req_id, format!("Swept motion audit failed: {e}")), None),
        }
    } else {
        mechcore_kernel::SweptMotionReport {
            passed: !report.clearances.iter().any(|c| c.exact_collision),
            poses_checked: 0,
            violations: Vec::new(),
        }
    };
    let swept_collisions = swept_report.summary_warnings();
    if strict_collision && !swept_report.passed {
        let payload = serde_json::to_string_pretty(&json!({
            "error": "strict_collision gate failed: assembly has interference or clearance violations across motion envelope",
            "swept_motion": swept_report,
            "swept_collisions": swept_collisions
        }))
        .unwrap_or_else(|_| "strict_collision gate failed".to_string());
        return (tool_err(req_id, payload), None);
    }

    let uv_mode = match args.get("uv_mode") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => match UvMode::parse(s) {
            Ok(m) => m,
            Err(e) => return (tool_err(req_id, e), None),
        },
        Some(_) => {
            return (tool_err(
                req_id,
                "Invalid 'uv_mode' (expected string: none|box|cylindrical)".to_string(),
            ), None)
        }
    };

    let mut html_bytes: usize = 0;
    if let Some(ref raw_html) = output_html_arg {
        let safe_html = match resolve_sandboxed_path(raw_html, false) {
            Ok(p) => p,
            Err(e) => return (tool_err(req_id, e), None),
        };
        let html = export_standalone_html_with_mcb(&scene, &report, "industrial_studio", &mcb);
        html_bytes = html.len();
        if let Err(e) = fs::write(&safe_html, html.as_bytes()) {
            return (tool_err(req_id, format!("Failed to write HTML '{raw_html}': {e}")), None);
        }
    }
    if let Some(ref path) = output_mcb {
        let safe_path = match resolve_sandboxed_path(path, false) {
            Ok(p) => p,
            Err(e) => return (tool_err(req_id, e), None),
        };
        if let Err(e) = fs::write(&safe_path, &mcb) {
            return (tool_err(req_id, format!("Failed to write '{path}': {e}")), None);
        }
    }
    if let Some(ref path) = output_glb {
        let safe_path = match resolve_sandboxed_path(path, false) {
            Ok(p) => p,
            Err(e) => return (tool_err(req_id, e), None),
        };
        let glb = export_glb_with_uv(&scene, uv_mode);
        if let Err(e) = fs::write(&safe_path, &glb) {
            return (tool_err(req_id, format!("Failed to write GLB '{path}': {e}")), None);
        }
    }
    if let Some(ref path) = output_stl {
        let safe_path = match resolve_sandboxed_path(path, false) {
            Ok(p) => p,
            Err(e) => return (tool_err(req_id, e), None),
        };
        let stl = export_binary_stl(&scene);
        if let Err(e) = fs::write(&safe_path, &stl) {
            return (tool_err(req_id, format!("Failed to write STL '{path}': {e}")), None);
        }
    }
    if let Some(ref path) = output_3mf {
        let safe_path = match resolve_sandboxed_path(path, false) {
            Ok(p) => p,
            Err(e) => return (tool_err(req_id, e), None),
        };
        let bytes = export_3mf(&scene);
        if let Err(e) = fs::write(&safe_path, &bytes) {
            return (tool_err(req_id, format!("Failed to write 3MF '{path}': {e}")), None);
        }
    }
    let mut step_mode_used: Option<&'static str> = None;
    let mut step_compat_note: Option<&'static str> = None;
    if let Some(ref path) = output_step {
        let safe_path = match resolve_sandboxed_path(path, false) {
            Ok(p) => p,
            Err(e) => return (tool_err(req_id, e), None),
        };
        let step_mode_req = match args.get("step_mode").and_then(Value::as_str) {
            None | Some("auto") => "auto",
            Some("flattened") => "flattened",
            Some("instanced") => "instanced",
            Some(other) => {
                return (
                    tool_err(
                        req_id,
                        format!("Invalid 'step_mode' '{other}' (expected auto|flattened|instanced)"),
                    ),
                    None,
                )
            }
        };
        let use_instanced = match step_mode_req {
            "instanced" => !doc.assembly.is_empty(),
            "flattened" => false,
            _ => {
                !doc.assembly.is_empty()
                    && (scene.parts.len() > scene.bom.len() || scene.mesh.triangle_count() > 50_000)
            }
        };
        let step = if use_instanced {
            export_step_ap214_instanced(doc, &scene, &compiled_nodes, &overrides, explode_override)
        } else {
            export_step_ap214(doc, &scene)
        };
        let rt = verify_step_roundtrip(&step);
        if !rt.passed {
            return (
                tool_err_structured(
                    req_id,
                    json!({
                        "error": format!(
                            "STEP roundtrip verification failed before write: envelope={}, dangling_refs={}, solids={}, placements={}, degenerate_loops={}",
                            rt.structural.valid_envelope, rt.structural.dangling_refs, rt.structural.solid_count, rt.placement_count, rt.degenerate_loops
                        ),
                        "retryable": true,
                        "committed_changes": []
                    }),
                ),
                None,
            );
        }
        if let Err(e) = fs::write(&safe_path, step.as_bytes()) {
            return (tool_err(req_id, format!("Failed to write STEP '{path}': {e}")), None);
        }
        let actual_instanced = step.contains("NEXT_ASSEMBLY_USAGE_OCCURRENCE(");
        if actual_instanced {
            step_mode_used = Some("assembly_instanced");
            step_compat_note = Some("Exported as instanced AP214 assembly (NEXT_ASSEMBLY_USAGE_OCCURRENCE + AXIS2_PLACEMENT_3D; structural roundtrip verified; pass step_mode:'flattened' for single-body CAM/slicer export).");
        } else {
            step_mode_used = Some("flattened_brep");
            step_compat_note = Some("Exported as flattened AP214 B-Rep solids for maximum CAM/slicer compatibility (structural roundtrip verified; run OCP/FreeCAD for full B-Rep geometric validity).");
        }
    }
    if let Some(ref path) = output_svg {
        let safe_path = match resolve_sandboxed_path(path, false) {
            Ok(p) => p,
            Err(e) => return (tool_err(req_id, e), None),
        };
        let svg = export_svg_drawing(&scene, &scene.asset_id);
        if let Err(e) = fs::write(&safe_path, svg.as_bytes()) {
            return (tool_err(req_id, format!("Failed to write SVG '{path}': {e}")), None);
        }
    }
    if let Some(ref path) = output_json {
        let safe_path = match resolve_sandboxed_path(path, false) {
            Ok(p) => p,
            Err(e) => return (tool_err(req_id, e), None),
        };
        let pretty = match serde_json::to_string_pretty(doc) {
            Ok(s) => s,
            Err(e) => return (tool_err(req_id, format!("Failed to serialize JSON: {e}")), None),
        };
        if let Err(e) = fs::write(&safe_path, pretty.as_bytes()) {
            return (tool_err(req_id, format!("Failed to write JSON '{path}': {e}")), None);
        }
    }
    if let Some(ref path) = output_urdf {
        let safe_path = match resolve_sandboxed_path(path, false) {
            Ok(p) => p,
            Err(e) => return (tool_err(req_id, e), None),
        };
        match export_urdf_xml(doc) {
            Ok(xml) => {
                if let Err(e) = fs::write(&safe_path, xml.as_bytes()) {
                    return (tool_err(req_id, format!("Failed to write URDF '{path}': {e}")), None);
                }
            }
            Err(e) => return (tool_err(req_id, format!("URDF export failed: {e}")), None),
        }
    }

    let png_opt = if do_render {
        let png = render_four_view_png_with_clip(&scene, size_px, clip_plane);
        if let Some(ref path) = output_png {
            let safe_path = match resolve_sandboxed_path(path, false) {
                Ok(p) => p,
                Err(e) => return (tool_err(req_id, e), None),
            };
            if let Err(e) = fs::write(&safe_path, &png) {
                return (tool_err(req_id, format!("Failed to write PNG '{path}': {e}")), None);
            }
        }
        Some(png)
    } else {
        None
    };

    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0;
    let total_clearance_pairs = report.clearances.len();

    let summary = if compact {
        let exact_collision_count = report
            .clearances
            .iter()
            .filter(|c| c.exact_collision)
            .count();
        let mut obj = serde_json::Map::new();
        obj.insert("status".into(), json!("ok"));
        obj.insert("asset_id".into(), json!(scene.asset_id));
        obj.insert("ops_count".into(), json!(doc.ops.len()));
        obj.insert("assembly_nodes".into(), json!(doc.assembly.len()));
        obj.insert("part_count".into(), json!(report.parts.len()));
        obj.insert("bom_types".into(), json!(report.bom.len()));
        obj.insert("global_size_mm".into(), json!(report.global_size));
        obj.insert("topology".into(), json!(report.topology));
        obj.insert("total_mass_kg".into(), json!(report.physical.total_mass_kg));
        obj.insert("total_volume_cm3".into(), json!(report.physical.total_volume_cm3));
        obj.insert("center_of_mass_mm".into(), json!(report.physical.center_of_mass_mm));
        obj.insert("exact_collision_pairs".into(), json!(exact_collision_count));
        obj.insert("total_clearance_pairs".into(), json!(total_clearance_pairs));
        obj.insert("checks_passed".into(), json!(swept_report.passed));
        // Token-silent clean critique: omit verbose motion arrays when clean
        if swept_report.poses_checked > 0 {
            obj.insert("poses_checked".into(), json!(swept_report.poses_checked));
        }
        if !swept_report.passed {
            obj.insert("swept_motion".into(), json!(swept_report));
            obj.insert("swept_collisions".into(), json!(swept_collisions));
        }
        if !report.warnings.is_empty() {
            obj.insert("warnings".into(), json!(report.warnings));
        }
        for (k, v) in [
            ("output_html", &output_html_arg),
            ("output_mcb", &output_mcb),
            ("output_glb", &output_glb),
            ("output_stl", &output_stl),
            ("output_3mf", &output_3mf),
            ("output_step", &output_step),
            ("output_svg", &output_svg),
            ("output_png", &output_png),
            ("output_json", &output_json),
            ("output_urdf", &output_urdf),
        ] {
            if let Some(p) = v {
                obj.insert(k.into(), json!(p));
            }
        }
        obj.insert("elapsed_ms".into(), json!(elapsed_ms));
        Value::Object(obj)
    } else {
        if !include_all_clearances {
            report
                .clearances
                .retain(|c| c.overlapping || c.exact_collision);
        }
        json!({
            "status": "ok",
            "asset_id": scene.asset_id,
            "mcb_bytes": if mcb.is_empty() {
                serialized_mcb_size(&scene)
            } else {
                mcb.len()
            },
            "html_bytes": html_bytes,
            "output_html": output_html_arg,
            "output_mcb": output_mcb,
            "output_glb": output_glb,
            "output_stl": output_stl,
            "output_3mf": output_3mf,
            "output_step": output_step,
            "output_svg": output_svg,
            "output_png": output_png,
            "output_json": output_json,
            "output_urdf": output_urdf,
            "total_clearance_pairs": total_clearance_pairs,
            "checks_passed": swept_report.passed,
            "swept_motion": swept_report,
            "swept_collisions": swept_collisions,
            "elapsed_ms": elapsed_ms,
            "inspection": report
        })
    };

    let mut summary = summary;
    if let Some(map) = summary.as_object_mut() {
        if let Some(sm) = step_mode_used {
            map.insert("step_mode_used".into(), json!(sm));
        }
        if let Some(note) = step_compat_note {
            map.insert("step_compat_note".into(), json!(note));
        }
        if effective_verify == VerifyMode::Fast {
            map.insert("verify_mode_used".into(), json!("fast"));
            map.insert(
                "verify_note".into(),
                json!("fast mode skips swept-motion envelope & DFM raycast; export or strict_collision:true enforces full"),
            );
        }
    }
    (tool_ok_with_optional_png(req_id, summary, png_opt), Some(compiled_nodes))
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
    tool_err_structured(req_id, json!({ "error": message }))
}

fn tool_err_structured(req_id: Value, payload: Value) -> Value {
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
            "isError": true
        }
    })
}

fn compile_error_response(req_id: Value, err: CompileError) -> Value {
    match err {
        CompileError::SelectorMiss(miss) => tool_err_structured(
            req_id,
            json!({
                "error": miss.format_actionable(),
                "retryable": true,
                "hint": miss.hint,
                "failed_step": miss.step_index,
                "op_id": miss.op_id,
                "failed_selector": miss.requested,
                "candidates": miss.candidates.iter().take(5).collect::<Vec<_>>(),
                "committed_changes": []
            }),
        ),
        CompileError::TopologyViolation(v) => tool_err_structured(
            req_id,
            json!({
                "error": v.format_actionable(),
                "retryable": true,
                "hint": v.hint,
                "op_id": v.op_id,
                "target_id": v.target_id,
                "offending_tool_id": v.offending_tool_id,
                "empty_result": v.empty_result,
                "boundary_edges": v.boundary_edges,
                "non_manifold_edges": v.non_manifold_edges,
                "degenerate_triangles": v.degenerate_triangles,
                "committed_changes": []
            }),
        ),
        CompileError::Message(msg) => tool_err_structured(
            req_id,
            json!({
                "error": format!("Compile failed: {msg}"),
                "retryable": true,
                "committed_changes": []
            }),
        ),
    }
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
            if let Some(p) = output_path {
                let low = p.to_ascii_lowercase();
                if !(low.ends_with(".html") || low.ends_with(".htm") || low.ends_with(".mcb")) {
                    return tool_err(
                        req_id,
                        format!(
                            "Unsupported 'output_path' extension: '{p}' (expected .html, .htm, or .mcb)"
                        ),
                    );
                }
            }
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

            let html_path = if let Some(h) = output_html_arg {
                h.to_string()
            } else if let Some(p) = output_path {
                let low = p.to_ascii_lowercase();
                if low.ends_with(".html") || low.ends_with(".htm") {
                    p.to_string()
                } else {
                    format!("{}.html", sanitize_stem(&scene.asset_id))
                }
            } else {
                format!("{}.html", sanitize_stem(&scene.asset_id))
            };

            let safe_html = match resolve_sandboxed_path(&html_path, false) {
                Ok(p) => p,
                Err(e) => return tool_err(req_id, e),
            };
            if let Err(e) = fs::write(&safe_html, html.as_bytes()) {
                return tool_err(req_id, format!("Failed to write HTML '{html_path}': {e}"));
            }

            if let Some(p) = output_path {
                if p.to_ascii_lowercase().ends_with(".mcb") {
                    let safe_mcb = match resolve_sandboxed_path(p, false) {
                        Ok(sp) => sp,
                        Err(e) => return tool_err(req_id, e),
                    };
                    if let Err(e) = fs::write(&safe_mcb, &mcb) {
                        return tool_err(req_id, format!("Failed to write MCB '{p}': {e}"));
                    }
                }
            }

            let png_opt = if render_png || output_png.is_some() {
                let png = render_four_view_png(&scene, 256);
                if let Some(pp) = output_png {
                    let safe_png = match resolve_sandboxed_path(pp, false) {
                        Ok(sp) => sp,
                        Err(e) => return tool_err(req_id, e),
                    };
                    if let Err(e) = fs::write(&safe_png, &png) {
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
                Ok(report) => match serde_json::to_value(report) {
                    Ok(v) => tool_ok(req_id, v),
                    Err(e) => tool_err(req_id, format!("Failed to serialize report: {e}")),
                },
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
            if let Some(p) = output_path {
                let low = p.to_ascii_lowercase();
                if !(low.ends_with(".html") || low.ends_with(".htm") || low.ends_with(".mcb")) {
                    return tool_err(
                        req_id,
                        format!(
                            "Unsupported 'output_path' extension: '{p}' (expected .html, .htm, or .mcb)"
                        ),
                    );
                }
            }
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

                            let html_path = if let Some(h) = output_html_arg {
                                h.to_string()
                            } else if let Some(p) = output_path {
                                let low = p.to_ascii_lowercase();
                                if low.ends_with(".html") || low.ends_with(".htm") {
                                    p.to_string()
                                } else {
                                    format!("{}.html", sanitize_stem(&doc.asset_id))
                                }
                            } else {
                                format!("{}.html", sanitize_stem(&doc.asset_id))
                            };
                            let safe_html = match resolve_sandboxed_path(&html_path, false) {
                                Ok(sp) => sp,
                                Err(e) => return tool_err(req_id, e),
                            };
                            if let Err(e) = fs::write(&safe_html, html.as_bytes()) {
                                return tool_err(req_id, format!("Failed to write '{html_path}': {e}"));
                            }
                            if let Some(path) = output_path {
                                if path.to_ascii_lowercase().ends_with(".mcb") {
                                    let safe_mcb = match resolve_sandboxed_path(path, false) {
                                        Ok(sp) => sp,
                                        Err(e) => return tool_err(req_id, e),
                                    };
                                    if let Err(e) = fs::write(&safe_mcb, &mcb) {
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
                .map(|v| u32::try_from(v).unwrap_or(u32::MAX))
                .unwrap_or(256);
            let output_path = args.get("output_path").and_then(Value::as_str);
            if let Some(p) = output_path {
                if !p.to_ascii_lowercase().ends_with(".png") {
                    return tool_err(
                        req_id,
                        format!("Unsupported 'output_path' extension: '{p}' (expected .png)"),
                    );
                }
            }

            let t0 = Instant::now();
            let doc: AssetDocument = match serde_json::from_str(&json_str) {
                Ok(d) => d,
                Err(e) => return tool_err(req_id, format!("JSON parse error: {e}")),
            };
            let scene = match compile_document(&doc) {
                Ok(s) => s,
                Err(e) => return tool_err(req_id, format!("Compile failed: {e}")),
            };
            let clip_plane: Option<ClipPlane> = match args.get("clip_plane") {
                None | Some(Value::Null) => None,
                Some(v) => match serde_json::from_value(v.clone()) {
                    Ok(cp) => Some(cp),
                    Err(e) => return tool_err(req_id, format!("Invalid 'clip_plane': {e}")),
                },
            };
            let png = render_four_view_png_with_clip(&scene, size_px, clip_plane);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

            if let Some(path) = output_path {
                let safe_path = match resolve_sandboxed_path(path, false) {
                    Ok(sp) => sp,
                    Err(e) => return tool_err(req_id, e),
                };
                if let Err(e) = fs::write(&safe_path, &png) {
                    return tool_err(req_id, format!("Failed to write PNG '{path}': {e}"));
                }
            }

            let summary = json!({
                "status": "ok",
                "asset_id": scene.asset_id,
                "views": ["Front", "Right", "Top", "Isometric"],
                "size_px": size_px.clamp(128, 1536) & !1,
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
            if !output_path.to_ascii_lowercase().ends_with(".stl") {
                return tool_err(
                    req_id,
                    format!("Unsupported 'output_path' extension: '{output_path}' (expected .stl)"),
                );
            }
            let safe_path = match resolve_sandboxed_path(output_path, false) {
                Ok(sp) => sp,
                Err(e) => return tool_err(req_id, e),
            };
            let t0 = Instant::now();
            match export_json_to_stl(&json_str) {
                Ok(stl) => {
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    if let Err(e) = fs::write(&safe_path, &stl) {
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
            eval_doc_and_respond(req_id, &doc, args)
        }
        "eval" | "eval_script" => {
            let code = match args.get("code").and_then(Value::as_str) {
                Some(s) => s,
                None => return tool_err(req_id, "missing required argument 'code'".to_string()),
            };
            let reset = args.get("reset").and_then(Value::as_bool).unwrap_or(false);
            let strict_topology = args
                .get("strict_topology")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            {
                let mut sess = match script_session().lock() {
                    Ok(g) => g,
                    Err(e) => return tool_err(req_id, format!("session lock error: {e}")),
                };
                let prev_snap = SessionSnapshot {
                    doc: sess.doc.clone(),
                    env: sess.env.clone(),
                    nodes: sess.nodes.clone(),
                };
                if reset {
                    sess.doc = default_asset_doc();
                    sess.env = ScriptEnv::default();
                    sess.nodes.clear();
                }
                sess.doc.strict_topology = strict_topology;
                let s_ref = &mut *sess;
                if let Err(e) = eval_mechscript_env(code, &mut s_ref.doc, &mut s_ref.env) {
                    sess.doc = prev_snap.doc;
                    sess.env = prev_snap.env;
                    sess.nodes = prev_snap.nodes;
                    return tool_err_structured(
                        req_id,
                        json!({
                            "error": format!("MechScript error (rolled back): {e}"),
                            "retryable": true,
                            "committed_changes": []
                        }),
                    );
                }
                let (reply, new_nodes) = eval_doc_and_respond_with_cache(
                    req_id,
                    &s_ref.doc,
                    args,
                    Some(&mut s_ref.cache),
                );
                if reply.get("error").is_some()
                    || reply.pointer("/result/isError").and_then(Value::as_bool) == Some(true)
                {
                    sess.doc = prev_snap.doc;
                    sess.env = prev_snap.env;
                    sess.nodes = prev_snap.nodes;
                    return reply;
                }
                if let Some(nodes) = new_nodes {
                    sess.nodes = nodes;
                }
                sess.undo_stack.push(prev_snap);
                if sess.undo_stack.len() > MAX_UNDO_DEPTH {
                    let excess = sess.undo_stack.len() - MAX_UNDO_DEPTH;
                    sess.undo_stack.drain(0..excess);
                }
                reply
            }
        }
        "eval_batch" => {
            let Some(steps) = args.get("steps").and_then(Value::as_array) else {
                return tool_err(req_id, "missing required array argument 'steps'".to_string());
            };
            if steps.is_empty() {
                return tool_err(req_id, "'steps' array cannot be empty".to_string());
            }
            let reset = args.get("reset").and_then(Value::as_bool).unwrap_or(false);
            let strict_topology = args
                .get("strict_topology")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let commit_before_failure = args
                .get("commit_before_failure")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let t_batch = Instant::now();
            let mut sess = match script_session().lock() {
                Ok(g) => g,
                Err(e) => return tool_err(req_id, format!("session lock error: {e}")),
            };
            let prev_snap = SessionSnapshot {
                doc: sess.doc.clone(),
                env: sess.env.clone(),
                nodes: sess.nodes.clone(),
            };
            let prev_part_ids: std::collections::HashSet<String> =
                prev_snap.nodes.keys().cloned().collect();
            if reset {
                sess.doc = default_asset_doc();
                sess.env = ScriptEnv::default();
                sess.nodes.clear();
            }

            let mut final_nodes: Option<CompiledNodeMap> = None;
            let mut final_reply: Option<Value> = None;
            let mut last_good_snap = prev_snap.clone();
            let mut committed_step_names: Vec<String> = Vec::new();
            for (idx, step) in steps.iter().enumerate() {
                let step_label = step
                    .get("name")
                    .and_then(Value::as_str)
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| format!("step_{idx}"));
                let Some(code) = step.get("code").and_then(Value::as_str) else {
                    sess.doc = prev_snap.doc;
                    sess.env = prev_snap.env;
                    sess.nodes = prev_snap.nodes;
                    return tool_err_structured(
                        req_id,
                        json!({
                            "error": format!("step {idx} missing required 'code' string"),
                            "failed_step": idx,
                            "retryable": true,
                            "committed_changes": []
                        }),
                    );
                };
                if step.get("reset").and_then(Value::as_bool).unwrap_or(false) {
                    sess.doc = default_asset_doc();
                    sess.env = ScriptEnv::default();
                    sess.nodes.clear();
                }
                sess.doc.strict_topology = strict_topology;
                let s_ref = &mut *sess;
                if let Err(e) = eval_mechscript_env(code, &mut s_ref.doc, &mut s_ref.env) {
                    if commit_before_failure {
                        sess.doc = last_good_snap.doc;
                        sess.env = last_good_snap.env;
                        sess.nodes = last_good_snap.nodes;
                    } else {
                        sess.doc = prev_snap.doc;
                        sess.env = prev_snap.env;
                        sess.nodes = prev_snap.nodes;
                    }
                    return tool_err_structured(
                        req_id,
                        json!({
                            "error": format!("step {idx} MechScript error (rolled back): {e}"),
                            "failed_step": idx,
                            "batch_step": idx,
                            "retryable": true,
                            "committed_changes": if commit_before_failure { json!(committed_step_names) } else { json!([]) }
                        }),
                    );
                }

                let is_last = idx + 1 == steps.len();
                if !is_last {
                    // Intermediate steps compile with CompileCache (zero pollution on error) to catch SelectorMiss early
                    let s_ref = &mut *sess;
                    match compile_document_cached(&s_ref.doc, &mut s_ref.cache) {
                        Ok((_, nodes)) => {
                            s_ref.nodes = nodes;
                            if commit_before_failure {
                                last_good_snap = SessionSnapshot {
                                    doc: s_ref.doc.clone(),
                                    env: s_ref.env.clone(),
                                    nodes: s_ref.nodes.clone(),
                                };
                                committed_step_names.push(step_label);
                            }
                        }
                        Err(e) => {
                            if commit_before_failure {
                                sess.doc = last_good_snap.doc;
                                sess.env = last_good_snap.env;
                                sess.nodes = last_good_snap.nodes;
                            } else {
                                sess.doc = prev_snap.doc;
                                sess.env = prev_snap.env;
                                sess.nodes = prev_snap.nodes;
                            }
                            let mut err_resp = compile_error_response(req_id, e);
                            if let Some(txt) = err_resp
                                .pointer("/result/content/0/text")
                                .and_then(Value::as_str)
                            {
                                if let Ok(mut parsed) = serde_json::from_str::<Value>(txt) {
                                    if let Some(m) = parsed.as_object_mut() {
                                        m.insert("batch_step".into(), json!(idx));
                                        if commit_before_failure {
                                            m.insert("committed_changes".into(), json!(committed_step_names));
                                        }
                                    }
                                    if let Some(t) = err_resp.pointer_mut("/result/content/0/text") {
                                        *t = json!(serde_json::to_string_pretty(&parsed).unwrap_or_default());
                                    }
                                }
                            }
                            return err_resp;
                        }
                    }
                } else {
                    let s_ref = &mut *sess;
                    let (reply, nodes_opt) = eval_doc_and_respond_with_cache(
                        req_id.clone(),
                        &s_ref.doc,
                        args,
                        Some(&mut s_ref.cache),
                    );
                    if reply.get("error").is_some()
                        || reply.pointer("/result/isError").and_then(Value::as_bool) == Some(true)
                    {
                        if commit_before_failure {
                            sess.doc = last_good_snap.doc;
                            sess.env = last_good_snap.env;
                            sess.nodes = last_good_snap.nodes;
                        } else {
                            sess.doc = prev_snap.doc;
                            sess.env = prev_snap.env;
                            sess.nodes = prev_snap.nodes;
                        }
                        let mut err_reply = reply;
                        if let Some(txt) = err_reply
                            .pointer("/result/content/0/text")
                            .and_then(Value::as_str)
                        {
                            if let Ok(mut parsed) = serde_json::from_str::<Value>(txt) {
                                if let Some(m) = parsed.as_object_mut() {
                                    m.insert("batch_step".into(), json!(idx));
                                    if commit_before_failure {
                                        m.insert("committed_changes".into(), json!(committed_step_names));
                                    }
                                }
                                if let Some(t) = err_reply.pointer_mut("/result/content/0/text") {
                                    *t = json!(serde_json::to_string_pretty(&parsed).unwrap_or_default());
                                }
                            }
                        }
                        return err_reply;
                    }
                    final_nodes = nodes_opt;
                    final_reply = Some(reply);
                }
            }

            let mut changed_parts: Vec<String> = Vec::new();
            if let Some(nodes) = final_nodes {
                for (pid, (k, _)) in &nodes {
                    let changed = match prev_snap.nodes.get(pid) {
                        Some((old_k, _)) => old_k != k,
                        None => !prev_part_ids.contains(pid),
                    };
                    if changed {
                        changed_parts.push(pid.clone());
                    }
                }
                changed_parts.sort();
                sess.nodes = nodes;
            }
            sess.undo_stack.push(prev_snap);
            if sess.undo_stack.len() > MAX_UNDO_DEPTH {
                let excess = sess.undo_stack.len() - MAX_UNDO_DEPTH;
                sess.undo_stack.drain(0..excess);
            }

            // Enrich final compact response cleanly with batch metadata (steps_executed, changed_parts)
            let mut reply = final_reply.unwrap_or_else(|| tool_ok(req_id, json!({"status": "ok"})));
            if let Some(txt) = reply
                .pointer("/result/content/0/text")
                .and_then(Value::as_str)
            {
                if let Ok(mut parsed) = serde_json::from_str::<Value>(txt) {
                    if let Some(m) = parsed.as_object_mut() {
                        m.insert("steps_executed".into(), json!(steps.len()));
                        m.insert("changed_parts".into(), json!(changed_parts));
                        m.insert(
                            "batch_elapsed_ms".into(),
                            json!((t_batch.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0),
                        );
                    }
                    if let Some(t) = reply.pointer_mut("/result/content/0/text") {
                        *t = json!(serde_json::to_string_pretty(&parsed).unwrap_or_default());
                    }
                }
            }
            reply
        }
        "pose" => {
            let strict_opt = args.get("strict_topology").and_then(Value::as_bool);
            if args.get("feature_tree").is_some() || args.get("feature_tree_path").is_some() {
                let json_str = match extract_feature_tree_json(args) {
                    Ok(s) => s,
                    Err(e) => return tool_err(req_id, e),
                };
                let mut doc = match serde_json::from_str::<AssetDocument>(&json_str) {
                    Ok(d) => d,
                    Err(e) => return tool_err(req_id, format!("JSON parse error: {e}")),
                };
                if let Some(st) = strict_opt {
                    doc.strict_topology = st;
                }
                eval_doc_and_respond_with_cache_and_default(req_id, &doc, args, None, VerifyMode::Fast).0
            } else {
                let mut sess = match script_session().lock() {
                    Ok(g) => g,
                    Err(e) => return tool_err(req_id, format!("session lock error: {e}")),
                };
                let s_ref = &mut *sess;
                if let Some(st) = strict_opt {
                    let mut pose_doc = s_ref.doc.clone();
                    pose_doc.strict_topology = st;
                    eval_doc_and_respond_with_cache_and_default(
                        req_id,
                        &pose_doc,
                        args,
                        Some(&mut s_ref.cache),
                        VerifyMode::Fast,
                    )
                    .0
                } else {
                    eval_doc_and_respond_with_cache_and_default(
                        req_id,
                        &s_ref.doc,
                        args,
                        Some(&mut s_ref.cache),
                        VerifyMode::Fast,
                    )
                    .0
                }
            }
        }
        "inspect" => {
            let use_external = args.get("feature_tree").is_some() || args.get("feature_tree_path").is_some();
            let (scene, swept_report) = if use_external {
                let json_str = match extract_feature_tree_json(args) {
                    Ok(s) => s,
                    Err(e) => return tool_err(req_id, e),
                };
                let doc = match serde_json::from_str::<AssetDocument>(&json_str) {
                    Ok(d) => d,
                    Err(e) => return tool_err(req_id, format!("JSON parse error: {e}")),
                };
                let scene = match compile_document(&doc) {
                    Ok(s) => s,
                    Err(e) => return tool_err(req_id, format!("Inspect compile failed: {e}")),
                };
                let swept_report = match audit_swept_motion(&doc) {
                    Ok(r) => r,
                    Err(e) => return tool_err(req_id, format!("Swept motion audit failed: {e}")),
                };
                (scene, swept_report)
            } else {
                let mut sess = match script_session().lock() {
                    Ok(g) => g,
                    Err(e) => return tool_err(req_id, format!("session lock error: {e}")),
                };
                let s_ref = &mut *sess;
                let (scene, _) = match compile_document_cached(&s_ref.doc, &mut s_ref.cache) {
                    Ok(pair) => pair,
                    Err(e) => return compile_error_response(req_id, e),
                };
                let swept_report = match audit_swept_motion_cached(&s_ref.doc, Some(&mut s_ref.cache)) {
                    Ok(r) => r,
                    Err(e) => return tool_err(req_id, format!("Swept motion audit failed: {e}")),
                };
                (scene, swept_report)
            };
            let compact = args.get("compact").and_then(Value::as_bool).unwrap_or(false);
            let include_all = args
                .get("include_all_clearances")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let mut report = inspect_scene(&scene);
            let swept = swept_report.summary_warnings();
            let section_opt = match args.get("section_plane") {
                None | Some(Value::Null) => None,
                Some(Value::Object(sp)) => {
                    let ax_str = sp.get("axis").and_then(Value::as_str).unwrap_or("Z");
                    let ax = match ax_str.trim().to_ascii_uppercase().as_str() {
                        "X" => mechcore_kernel::schema::Axis3::X,
                        "Y" => mechcore_kernel::schema::Axis3::Y,
                        "Z" => mechcore_kernel::schema::Axis3::Z,
                        other => return tool_err(req_id, format!("Invalid section_plane.axis '{other}' (expected X|Y|Z)")),
                    };
                    let pos = sp
                        .get("pos")
                        .or_else(|| sp.get("pos_mm"))
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0) as f32;
                    let pid = sp
                        .get("part_id")
                        .and_then(Value::as_str)
                        .filter(|p| !p.trim().is_empty());
                    match slice_section(&scene, pid, ax, pos) {
                        Ok(sr) => Some(sr),
                        Err(e) => return tool_err(req_id, format!("Section slice failed: {e}")),
                    }
                }
                Some(_) => {
                    return tool_err(
                        req_id,
                        "Invalid 'section_plane' (expected object {axis, pos|pos_mm, part_id?})".to_string(),
                    );
                }
            };
            let total_pairs = report.clearances.len();
            if compact {
                let exact_cnt = report.clearances.iter().filter(|c| c.exact_collision).count();
                let mut payload = json!({
                    "status": "ok",
                    "asset_id": scene.asset_id,
                    "part_count": report.parts.len(),
                    "bom_types": report.bom.len(),
                    "topology": report.topology,
                    "dfm": {
                        "total_surface_area_cm2": report.dfm.total_surface_area_cm2,
                        "min_wall_thickness_mm": report.dfm.min_wall_thickness_mm,
                        "median_wall_thickness_mm": report.dfm.median_wall_thickness_mm,
                        "thin_wall_count": report.dfm.thin_wall_count,
                        "overhang_face_count": report.dfm.overhang_face_count,
                        "overhang_area_ratio": report.dfm.overhang_area_ratio,
                        "max_overhang_angle_deg": report.dfm.max_overhang_angle_deg
                    },
                    "total_mass_kg": report.physical.total_mass_kg,
                    "center_of_mass_mm": report.physical.center_of_mass_mm,
                    "exact_collision_pairs": exact_cnt,
                    "total_clearance_pairs": total_pairs,
                    "checks_passed": swept_report.passed,
                    "swept_motion": swept_report,
                    "swept_collisions": swept,
                    "warnings": report.warnings
                });
                if let (Some(sec), Some(map)) = (section_opt, payload.as_object_mut()) {
                    map.insert("section".into(), json!(sec));
                }
                tool_ok(req_id, payload)
            } else {
                if !include_all {
                    report.clearances.retain(|c| c.overlapping || c.exact_collision);
                }
                let mut payload = json!({
                    "status": "ok",
                    "total_clearance_pairs": total_pairs,
                    "checks_passed": swept_report.passed,
                    "swept_motion": swept_report,
                    "swept_collisions": swept,
                    "inspection": report
                });
                if let (Some(sec), Some(map)) = (section_opt, payload.as_object_mut()) {
                    map.insert("section".into(), json!(sec));
                }
                tool_ok(req_id, payload)
            }
        }
        "import_cad" => {
            let target_tool = if args.get("image_path").and_then(Value::as_str).is_some() {
                "image_to_code"
            } else {
                "cad_to_code"
            };
            let forwarded = json!({
                "name": target_tool,
                "arguments": args
            });
            handle_tools_call(req_id, &forwarded)
        }
        "tx" => {
            let action = match args.get("action").and_then(Value::as_str) {
                Some(a) => a,
                None => return tool_err(req_id, "missing required argument 'action'".to_string()),
            };
            let name = args
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("default")
                .to_string();
            let mut sess = match script_session().lock() {
                Ok(g) => g,
                Err(e) => return tool_err(req_id, format!("session lock error: {e}")),
            };
            match action {
                "checkpoint" => {
                    let snap = SessionSnapshot {
                        doc: sess.doc.clone(),
                        env: sess.env.clone(),
                        nodes: sess.nodes.clone(),
                    };
                    sess.checkpoints.insert(name.clone(), snap);
                    let mut names: Vec<String> = sess.checkpoints.keys().cloned().collect();
                    names.sort();
                    tool_ok(
                        req_id,
                        json!({
                            "status": "ok",
                            "action": "checkpoint",
                            "name": name,
                            "asset_id": sess.doc.asset_id,
                            "ops_count": sess.doc.ops.len(),
                            "assembly_nodes": sess.doc.assembly.len(),
                            "checkpoints": names,
                            "undo_depth": sess.undo_stack.len()
                        }),
                    )
                }
                "rollback" => {
                    let Some(target) = sess.checkpoints.get(&name).cloned() else {
                        return tool_err(req_id, format!("Checkpoint '{name}' not found"));
                    };
                    let prev = SessionSnapshot {
                        doc: sess.doc.clone(),
                        env: sess.env.clone(),
                        nodes: sess.nodes.clone(),
                    };
                    sess.undo_stack.push(prev);
                    if sess.undo_stack.len() > MAX_UNDO_DEPTH {
                        let excess = sess.undo_stack.len() - MAX_UNDO_DEPTH;
                        sess.undo_stack.drain(0..excess);
                    }
                    sess.doc = target.doc;
                    sess.env = target.env;
                    sess.nodes = target.nodes;
                    tool_ok(
                        req_id,
                        json!({
                            "status": "ok",
                            "action": "rollback",
                            "name": name,
                            "asset_id": sess.doc.asset_id,
                            "ops_count": sess.doc.ops.len(),
                            "assembly_nodes": sess.doc.assembly.len(),
                            "undo_depth": sess.undo_stack.len()
                        }),
                    )
                }
                "undo" => {
                    let Some(prev) = sess.undo_stack.pop() else {
                        return tool_err(
                            req_id,
                            "Undo stack is empty; nothing to undo".to_string(),
                        );
                    };
                    sess.doc = prev.doc;
                    sess.env = prev.env;
                    sess.nodes = prev.nodes;
                    tool_ok(
                        req_id,
                        json!({
                            "status": "ok",
                            "action": "undo",
                            "asset_id": sess.doc.asset_id,
                            "ops_count": sess.doc.ops.len(),
                            "assembly_nodes": sess.doc.assembly.len(),
                            "undo_depth": sess.undo_stack.len()
                        }),
                    )
                }
                "list" => {
                    let mut names: Vec<String> = sess.checkpoints.keys().cloned().collect();
                    names.sort();
                    tool_ok(
                        req_id,
                        json!({
                            "status": "ok",
                            "action": "list",
                            "asset_id": sess.doc.asset_id,
                            "ops_count": sess.doc.ops.len(),
                            "assembly_nodes": sess.doc.assembly.len(),
                            "checkpoints": names,
                            "undo_depth": sess.undo_stack.len()
                        }),
                    )
                }
                "reset" => {
                    sess.doc = default_asset_doc();
                    sess.env = ScriptEnv::default();
                    sess.nodes.clear();
                    sess.cache.clear();
                    sess.undo_stack.clear();
                    sess.checkpoints.clear();
                    tool_ok(
                        req_id,
                        json!({
                            "status": "ok",
                            "action": "reset",
                            "asset_id": sess.doc.asset_id,
                            "ops_count": 0,
                            "assembly_nodes": 0,
                            "checkpoints": [],
                            "undo_depth": 0
                        }),
                    )
                }
                other => tool_err(
                    req_id,
                    format!(
                        "Unknown tx action '{other}' (expected checkpoint, rollback, undo, list, or reset)"
                    ),
                ),
            }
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
            if !output_path.to_ascii_lowercase().ends_with(".glb") {
                return tool_err(
                    req_id,
                    format!("Unsupported 'output_path' extension: '{output_path}' (expected .glb)"),
                );
            }
            let safe_path = match resolve_sandboxed_path(output_path, false) {
                Ok(sp) => sp,
                Err(e) => return tool_err(req_id, e),
            };
            let uv_str = match args.get("uv_mode") {
                None | Some(Value::Null) => "none",
                Some(Value::String(s)) => s.as_str(),
                Some(_) => return tool_err(req_id, "Invalid 'uv_mode' (expected string: none|box|cylindrical)".to_string()),
            };
            let has_uv = match UvMode::parse(uv_str) {
                Ok(m) => m.is_some(),
                Err(e) => return tool_err(req_id, e),
            };
            let t0 = Instant::now();
            match mechcore_kernel::export_json_to_glb_with_uv(&json_str, uv_str) {
                Ok(glb) => {
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    if let Err(e) = fs::write(&safe_path, &glb) {
                        return tool_err(req_id, format!("Failed to write GLB '{output_path}': {e}"));
                    }
                    tool_ok(
                        req_id,
                        json!({
                            "status": "ok",
                            "format": "GLTF2_GLB",
                            "has_uv": has_uv,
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
            let safe_image_path = match resolve_sandboxed_path(image_path, true) {
                Ok(sp) => sp,
                Err(e) => return tool_err(req_id, e),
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
                &safe_image_path,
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
            let safe_html = match resolve_sandboxed_path(&html_path, false) {
                Ok(sp) => sp,
                Err(e) => return tool_err(req_id, e),
            };
            if let Err(e) = fs::write(&safe_html, html.as_bytes()) {
                return tool_err(req_id, format!("Failed to write HTML '{html_path}': {e}"));
            }
            if let Some(jp) = output_json {
                let safe_json = match resolve_sandboxed_path(jp, false) {
                    Ok(sp) => sp,
                    Err(e) => return tool_err(req_id, e),
                };
                let pretty = match serde_json::to_string_pretty(&res.document) {
                    Ok(s) => s,
                    Err(e) => return tool_err(req_id, format!("Failed to serialize JSON: {e}")),
                };
                if let Err(e) = fs::write(&safe_json, pretty.as_bytes()) {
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
                let safe_cad_path = match resolve_sandboxed_path(path, true) {
                    Ok(sp) => sp,
                    Err(e) => return tool_err(req_id, e),
                };
                match cad_file_to_code(&safe_cad_path, asset_id, material) {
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
            let safe_html = match resolve_sandboxed_path(&html_path, false) {
                Ok(sp) => sp,
                Err(e) => return tool_err(req_id, e),
            };
            if let Err(e) = fs::write(&safe_html, html.as_bytes()) {
                return tool_err(req_id, format!("Failed to write HTML '{html_path}': {e}"));
            }
            if let Some(jp) = output_json {
                let safe_json = match resolve_sandboxed_path(jp, false) {
                    Ok(sp) => sp,
                    Err(e) => return tool_err(req_id, e),
                };
                let pretty = match serde_json::to_string_pretty(&res.document) {
                    Ok(s) => s,
                    Err(e) => return tool_err(req_id, format!("Failed to serialize JSON: {e}")),
                };
                if let Err(e) = fs::write(&safe_json, pretty.as_bytes()) {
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


#[cfg(test)]
mod tests {
    use super::*;

    fn mcp_test_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(())).lock().unwrap_or_else(|e| e.into_inner())
    }

    fn test_guard() -> std::sync::MutexGuard<'static, ()> {
        static TEST_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        TEST_LOCK
            .get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn test_mcp_strict_collision_fail_closed_gate() {
        let _test_guard = mcp_test_lock();
        let _guard = test_guard();
        let tmp_dir = std::env::temp_dir().join("mechcore_mcp_strict_test");
        let _ = fs::create_dir_all(&tmp_dir);
        let blocked_out = tmp_dir.join("should_not_exist.step");
        let _ = fs::remove_file(&blocked_out);
        env::set_var("MECHCORE_WORKSPACE_DIR", &tmp_dir);

        // 1) Colliding arm hitting wall mid-stroke with strict_collision=true -> must fail without writing file
        let req_fail = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "eval",
                "arguments": {
                    "reset": true,
                    "strict_collision": true,
                    "out": ["should_not_exist.step"],
                    "code": "asset(\"gate_fail\")\nbox(\"wall\", size=[10,10,20], at=[0,20,0])\nbox(\"arm\", size=[30,6,6], at=[15,0,0])\nnode(\"base\", part=\"wall\")\nnode(\"swing\", parent=\"base\", part=\"arm\", joint=\"Z\", deg=0, lim=[0,90])\nassert_no_collision(margin=0.05)"
                }
            }
        });
        let resp = handle_jsonrpc_line(&req_fail.to_string()).expect("jsonrpc response");
        assert_eq!(resp["result"]["isError"], json!(true), "strict_collision must return isError=true: {resp}");
        assert!(!blocked_out.exists(), "strict_collision fail-closed gate must not write output files");

        // 2) Non-colliding wall moved to Y=50 -> must pass and write output file
        let ok_out = tmp_dir.join("ok_pass.step");
        let _ = fs::remove_file(&ok_out);
        let req_ok = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "eval",
                "arguments": {
                    "reset": true,
                    "strict_collision": true,
                    "out": ["ok_pass.step"],
                    "code": "asset(\"gate_ok\")\nbox(\"wall\", size=[10,10,20], at=[0,50,0])\nbox(\"arm\", size=[30,6,6], at=[15,0,0])\nnode(\"base\", part=\"wall\")\nnode(\"swing\", parent=\"base\", part=\"arm\", joint=\"Z\", deg=0, lim=[0,90])\nassert_no_collision(margin=0.05)"
                }
            }
        });
        let resp_ok = handle_jsonrpc_line(&req_ok.to_string()).expect("jsonrpc response");
        assert_eq!(resp_ok["result"]["isError"], json!(false), "collision-free assembly must pass: {resp_ok}");
        assert!(ok_out.exists(), "passing strict_collision should write output file");

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_mcp_section_plane_pos_mm_and_uv_mode_fail_fast() {
        let _test_guard = mcp_test_lock();
        let _guard = test_guard();
        let tmp_dir = std::env::temp_dir().join("mechcore_mcp_sec_uv_test");
        let _ = fs::create_dir_all(&tmp_dir);
        let partial_html = tmp_dir.join("should_not_write.html");
        let posed_glb = tmp_dir.join("posed_cyl_uv.glb");
        let _ = fs::remove_file(&partial_html);
        let _ = fs::remove_file(&posed_glb);
        env::set_var("MECHCORE_WORKSPACE_DIR", &tmp_dir);

        let flange_script = "asset(\"uv_sec\")\ncyl(\"bore\", r=10, h=30, segs=48)\nbox(\"flange\", size=[40,40,20]) | sub(\"bore\")";

        // 1) Invalid uv_mode must fail fast BEFORE writing any other out[] file
        let req_bad_uv = json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "eval",
                "arguments": {
                    "reset": true,
                    "uv_mode": "invalid_mode",
                    "out": ["should_not_write.html", "posed_cyl_uv.glb"],
                    "code": flange_script
                }
            }
        });
        let resp_bad = handle_jsonrpc_line(&req_bad_uv.to_string()).expect("resp");
        assert_eq!(resp_bad["result"]["isError"], json!(true));
        assert!(!partial_html.exists(), "invalid uv_mode must not leave partial .html on disk");

        // 2) Valid eval, then pose with uv_mode=cylindrical
        let req_eval = json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "eval",
                "arguments": {
                    "reset": true,
                    "code": flange_script
                }
            }
        });
        let resp_eval = handle_jsonrpc_line(&req_eval.to_string()).expect("resp");
        assert_eq!(resp_eval["result"]["isError"], json!(false));

        let req_pose = json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "name": "pose",
                "arguments": {
                    "out": ["posed_cyl_uv.glb"],
                    "uv_mode": "cylindrical"
                }
            }
        });
        let resp_pose = handle_jsonrpc_line(&req_pose.to_string()).expect("resp");
        assert_eq!(resp_pose["result"]["isError"], json!(false));
        let glb_bytes = fs::read(&posed_glb).expect("posed glb");
        assert!(glb_bytes.windows(10).any(|w| w == b"TEXCOORD_0"), "pose uv_mode=cylindrical must emit TEXCOORD_0");

        // 3) inspect with section_plane.pos_mm = 25.0 (outside Z in [-10, 10]) -> 0 parts (proves pos_mm is respected)
        let req_miss = json!({
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {
                "name": "inspect",
                "arguments": {
                    "compact": true,
                    "section_plane": { "axis": "Z", "pos_mm": 25.0 }
                }
            }
        });
        let resp_miss = handle_jsonrpc_line(&req_miss.to_string()).expect("resp");
        let txt_miss = resp_miss["result"]["content"][0]["text"].as_str().unwrap();
        let val_miss: Value = serde_json::from_str(txt_miss).unwrap();
        assert_eq!(val_miss["section"]["pos_mm"], json!(25.0));
        assert_eq!(val_miss["section"]["parts"].as_array().unwrap().len(), 0);

        // 4) inspect without section_plane must omit "section" key cleanly
        let req_nosec = json!({
            "jsonrpc": "2.0",
            "id": 14,
            "method": "tools/call",
            "params": {
                "name": "inspect",
                "arguments": { "compact": true }
            }
        });
        let resp_nosec = handle_jsonrpc_line(&req_nosec.to_string()).expect("resp");
        let txt_nosec = resp_nosec["result"]["content"][0]["text"].as_str().unwrap();
        let val_nosec: Value = serde_json::from_str(txt_nosec).unwrap();
        assert!(val_nosec.get("section").is_none(), "section key should be omitted when section_plane not requested");

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn mcp_phase1_selector_miss_and_cow_rollback() {
        let _test_guard = mcp_test_lock();
        // 1) Reset and build valid base part
        let req_ok = json!({
            "jsonrpc": "2.0",
            "id": 101,
            "method": "tools/call",
            "params": {
                "name": "eval",
                "arguments": {
                    "reset": true,
                    "code": "asset(\"p1_mcp\")\ncyl(\"flange\", r=40, h=12, segs=32)"
                }
            }
        });
        let resp_ok = handle_jsonrpc_line(&req_ok.to_string()).expect("resp_ok");
        assert_eq!(resp_ok["result"]["isError"], json!(false));

        // Save COW checkpoint
        let req_cp = json!({
            "jsonrpc": "2.0",
            "id": 102,
            "method": "tools/call",
            "params": {
                "name": "tx",
                "arguments": { "action": "checkpoint", "name": "v1" }
            }
        });
        let resp_cp = handle_jsonrpc_line(&req_cp.to_string()).expect("resp_cp");
        assert_eq!(resp_cp["result"]["isError"], json!(false));

        // 2) Run a failing bevel with non-matching NamedEdge selector -> structured SelectorMiss + auto-rollback
        let bad_bevel_json = serde_json::to_string(&mechcore_kernel::schema::FeatureOp::MeshBevel {
            id: "bad_bevel".into(),
            source_id: "flange".into(),
            selector: mechcore_kernel::schema::SemanticSelector::NamedEdge {
                name: "top_rim_typo".into(),
            },
            width: 1.5,
            segments: 2,
            consume_source: true,
        })
        .expect("serialize op");
        let req_miss = json!({
            "jsonrpc": "2.0",
            "id": 103,
            "method": "tools/call",
            "params": {
                "name": "eval",
                "arguments": {
                    "code": format!("raw_op('{bad_bevel_json}')")
                }
            }
        });
        let resp_miss = handle_jsonrpc_line(&req_miss.to_string()).expect("resp_miss");
        assert_eq!(resp_miss["result"]["isError"], json!(true));
        let txt = resp_miss["result"]["content"][0]["text"].as_str().unwrap_or("");
        let parsed: Value = serde_json::from_str(txt).expect("structured error json");
        assert_eq!(parsed["retryable"], json!(true));
        assert_eq!(parsed["op_id"], json!("bad_bevel"));
        assert_eq!(parsed["failed_selector"], json!("top_rim_typo"));
        assert_eq!(parsed["committed_changes"], json!([]));
        assert!(parsed["candidates"].as_array().map(|a| !a.is_empty()).unwrap_or(false));

        // 3) Rollback to checkpoint v1 and verify session is clean
        let req_rb = json!({
            "jsonrpc": "2.0",
            "id": 104,
            "method": "tools/call",
            "params": {
                "name": "tx",
                "arguments": { "action": "rollback", "name": "v1" }
            }
        });
        let resp_rb = handle_jsonrpc_line(&req_rb.to_string()).expect("resp_rb");
        assert_eq!(resp_rb["result"]["isError"], json!(false));
    }

    #[test]
    fn mcp_phase3_eval_batch_and_verify_mode_promotion() {
        let _test_guard = mcp_test_lock();
        let tmp_dir = std::env::temp_dir().join("mechcore_phase3_mcp_test");
        let _ = fs::create_dir_all(&tmp_dir);
        let step_out = tmp_dir.join("batch_export.step");
        let _ = fs::remove_file(&step_out);
        env::set_var("MECHCORE_WORKSPACE_DIR", &tmp_dir);

        // 1) Multi-step eval_batch with verify_mode="fast" (no export) -> 1 round-trip, fast mode active
        let req_fast = json!({
            "jsonrpc": "2.0",
            "id": 201,
            "method": "tools/call",
            "params": {
                "name": "eval_batch",
                "arguments": {
                    "reset": true,
                    "verify_mode": "fast",
                    "steps": [
                        { "name": "base", "code": "asset(\"p3_batch\")\ncyl(\"flange\", r=40, h=12, segs=32)" },
                        { "name": "bore", "code": "cyl(\"bore\", r=12, h=20, segs=24)" },
                        { "name": "cut", "code": "sub(\"body\", \"flange\", \"bore\")" }
                    ]
                }
            }
        });
        let resp_fast = handle_jsonrpc_line(&req_fast.to_string()).expect("resp_fast");
        assert_eq!(resp_fast["result"]["isError"], json!(false));
        let txt_fast = resp_fast["result"]["content"][0]["text"].as_str().unwrap_or("");
        let parsed_fast: Value = serde_json::from_str(txt_fast).expect("fast json");
        assert_eq!(parsed_fast["steps_executed"], json!(3));
        assert_eq!(parsed_fast["verify_mode_used"], json!("fast"));
        assert!(parsed_fast["changed_parts"].as_array().map(|a| !a.is_empty()).unwrap_or(false));

        // 2) eval_batch with verify_mode="fast" + out: ["batch_export.step"] -> MUST auto-promote to Full + STEP roundtrip gate
        let req_export = json!({
            "jsonrpc": "2.0",
            "id": 202,
            "method": "tools/call",
            "params": {
                "name": "eval_batch",
                "arguments": {
                    "verify_mode": "fast",
                    "out": ["batch_export.step"],
                    "steps": [
                        { "name": "boss", "code": "cyl(\"boss\", r=18, h=8, at=[0,0,10], segs=24)" }
                    ]
                }
            }
        });
        let resp_exp = handle_jsonrpc_line(&req_export.to_string()).expect("resp_exp");
        assert_eq!(resp_exp["result"]["isError"], json!(false));
        let txt_exp = resp_exp["result"]["content"][0]["text"].as_str().unwrap_or("");
        let parsed_exp: Value = serde_json::from_str(txt_exp).expect("exp json");
        assert!(parsed_exp.get("verify_mode_used").is_none(), "out[] export must auto-promote from fast to full");
        assert_eq!(parsed_exp["step_mode_used"], json!("flattened_brep"));
        assert!(step_out.exists(), "roundtrip-verified STEP file must be written");

        // 3) eval_batch failing at step 1 with SelectorMiss -> atomic rollback, top-5 candidates, committed_changes: []
        let bad_bevel_json = serde_json::to_string(&mechcore_kernel::schema::FeatureOp::MeshBevel {
            id: "bad_bevel".into(),
            source_id: "boss".into(),
            selector: mechcore_kernel::schema::SemanticSelector::NamedEdge {
                name: "top_rim_typo".into(),
            },
            width: 1.0,
            segments: 2,
            consume_source: true,
        })
        .expect("serialize op");
        let req_fail = json!({
            "jsonrpc": "2.0",
            "id": 203,
            "method": "tools/call",
            "params": {
                "name": "eval_batch",
                "arguments": {
                    "steps": [
                        { "name": "ok_pin", "code": "cyl(\"temp_pin\", r=3, h=10, at=[25,0,0], segs=16)" },
                        { "name": "fail_bevel", "code": format!("raw_op('{bad_bevel_json}')") }
                    ]
                }
            }
        });
        let resp_fail = handle_jsonrpc_line(&req_fail.to_string()).expect("resp_fail");
        assert_eq!(resp_fail["result"]["isError"], json!(true));
        let txt_fail = resp_fail["result"]["content"][0]["text"].as_str().unwrap_or("");
        let parsed_fail: Value = serde_json::from_str(txt_fail).expect("fail json");
        assert_eq!(parsed_fail["retryable"], json!(true));
        assert_eq!(parsed_fail["committed_changes"], json!([]));
        let cands = parsed_fail["candidates"].as_array().expect("candidates");
        assert!(!cands.is_empty() && cands.len() <= 5);
    }

    #[test]
    fn mcp_e2e_7step_ai_stress_workflow() {
        let _test_guard = mcp_test_lock();
        let tmp_dir = std::env::temp_dir().join("mechcore_stress");
        let _ = fs::create_dir_all(&tmp_dir);
        let step_out = tmp_dir.join("ai_e2e_final.step");
        let _ = fs::remove_file(&step_out);
        env::set_var("MECHCORE_WORKSPACE_DIR", &tmp_dir);

        let mut total_req_bytes: usize = 0;
        let mut total_resp_bytes: usize = 0;
        let mut rounds: usize = 0;
        let mut call_mcp = |req: Value| -> Value {
            let s = req.to_string();
            total_req_bytes += s.len();
            rounds += 1;
            let resp = handle_jsonrpc_line(&s).expect("mcp resp");
            total_resp_bytes += resp.to_string().len();
            resp
        };

        // Step 1: Initial eval in fast mode building flange + bore + housing
        let r1 = call_mcp(json!({
            "jsonrpc": "2.0",
            "id": 301,
            "method": "tools/call",
            "params": {
                "name": "eval_batch",
                "arguments": {
                    "reset": true,
                    "verify_mode": "fast",
                    "steps": [
                        { "name": "flange", "code": "asset(\"ai_e2e_spring_flange\")\ncyl(\"flange_raw\", r=50, h=12, segs=32)" },
                        { "name": "bore", "code": "cyl(\"bore\", r=15, h=20, segs=24)\nsub(\"flange\", \"flange_raw\", \"bore\")" },
                        { "name": "housing", "code": "cyl(\"housing_outer\", r=32, h=40, at=[0,0,26], segs=32)\ncyl(\"housing_inner\", r=24, h=44, at=[0,0,26], segs=24)\nsub(\"housing\", \"housing_outer\", \"housing_inner\")" }
                    ]
                }
            }
        }));
        assert_eq!(r1["result"]["isError"], json!(false));
        let p1: Value = serde_json::from_str(r1["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(p1["verify_mode_used"], json!("fast"));
        assert!(p1["verify_note"].as_str().map(|s| s.contains("fast mode")).unwrap_or(false));

        // Step 2: Save COW checkpoint
        let r2 = call_mcp(json!({
            "jsonrpc": "2.0",
            "id": 302,
            "method": "tools/call",
            "params": { "name": "tx", "arguments": { "action": "checkpoint", "name": "base_ok" } }
        }));
        assert_eq!(r2["result"]["isError"], json!(false));

        // Step 3: Deliberate SelectorMiss (top_rim_typo) -> top-5 candidates, zero cache pollution
        let bad_bevel_json = serde_json::to_string(&mechcore_kernel::schema::FeatureOp::MeshBevel {
            id: "bad_bevel".into(),
            source_id: "flange".into(),
            selector: mechcore_kernel::schema::SemanticSelector::NamedEdge { name: "top_rim_typo".into() },
            width: 1.5,
            segments: 2,
            consume_source: true,
        }).unwrap();
        let r3 = call_mcp(json!({
            "jsonrpc": "2.0",
            "id": 303,
            "method": "tools/call",
            "params": {
                "name": "eval",
                "arguments": { "code": format!("raw_op('{bad_bevel_json}')") }
            }
        }));
        assert_eq!(r3["result"]["isError"], json!(true));
        let p3: Value = serde_json::from_str(r3["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(p3["retryable"], json!(true));
        assert_eq!(p3["committed_changes"], json!([]));
        let cands3 = p3["candidates"].as_array().expect("candidates");
        assert!(!cands3.is_empty() && cands3.len() <= 5);

        // Step 4: Atomic eval_batch (commit_before_failure: false) fails at step 1 -> temp_boss rolled back
        let r4 = call_mcp(json!({
            "jsonrpc": "2.0",
            "id": 304,
            "method": "tools/call",
            "params": {
                "name": "eval_batch",
                "arguments": {
                    "commit_before_failure": false,
                    "steps": [
                        { "name": "temp_boss", "code": "cyl(\"temp_boss\", r=10, h=8, at=[35,0,10], segs=16)" },
                        { "name": "fail_bevel", "code": format!("raw_op('{bad_bevel_json}')") }
                    ]
                }
            }
        }));
        assert_eq!(r4["result"]["isError"], json!(true));
        let p4: Value = serde_json::from_str(r4["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(p4["committed_changes"], json!([]));
        assert_eq!(p4["batch_step"], json!(1));

        // Step 5: Long-script partial-commit eval_batch (commit_before_failure: true) -> step 0 & 1 committed, step 2 rolled back
        let r5 = call_mcp(json!({
            "jsonrpc": "2.0",
            "id": 305,
            "method": "tools/call",
            "params": {
                "name": "eval_batch",
                "arguments": {
                    "commit_before_failure": true,
                    "steps": [
                        { "name": "mount_boss", "code": "cyl(\"mount_boss\", r=10, h=8, at=[35,0,10], segs=20)" },
                        { "name": "cap_ring", "code": "cyl(\"cap_ring\", r=32, h=8, at=[0,0,50], segs=32)" },
                        { "name": "fail_bevel_last", "code": format!("raw_op('{bad_bevel_json}')") }
                    ]
                }
            }
        }));
        assert_eq!(r5["result"]["isError"], json!(true));
        let p5: Value = serde_json::from_str(r5["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(p5["batch_step"], json!(2));
        assert_eq!(p5["committed_changes"], json!(["mount_boss", "cap_ring"]));

        // Step 6: AI retries ONLY the fixed final step in fast mode (mount_boss + cap_ring preserved, cache reused)
        let r6 = call_mcp(json!({
            "jsonrpc": "2.0",
            "id": 306,
            "method": "tools/call",
            "params": {
                "name": "eval_batch",
                "arguments": {
                    "verify_mode": "fast",
                    "steps": [
                        { "name": "top_pin", "code": "cyl(\"top_pin\", r=6, h=14, at=[0,0,61], segs=24)" }
                    ]
                }
            }
        }));
        assert_eq!(r6["result"]["isError"], json!(false));
        let p6: Value = serde_json::from_str(r6["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(p6["verify_mode_used"], json!("fast"));
        assert_eq!(p6["changed_parts"], json!(["top_pin"]));

        // Step 7: Final export with verify_mode="fast" + out: ["ai_e2e_final.step"] -> MUST auto-promote to Full + STEP roundtrip gate
        let r7 = call_mcp(json!({
            "jsonrpc": "2.0",
            "id": 307,
            "method": "tools/call",
            "params": {
                "name": "eval_batch",
                "arguments": {
                    "verify_mode": "fast",
                    "out": ["ai_e2e_final.step"],
                    "steps": [
                        { "name": "final_washer", "code": "cyl(\"final_washer\", r=12, h=2, at=[35,0,15], segs=24)" }
                    ]
                }
            }
        }));
        assert_eq!(r7["result"]["isError"], json!(false));
        let p7: Value = serde_json::from_str(r7["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert!(p7.get("verify_mode_used").is_none(), "STEP export must auto-promote to Full");
        assert!(p7.get("verify_note").is_none(), "Full mode must omit fast verify_note");
        assert_eq!(p7["step_mode_used"], json!("flattened_brep"));
        assert!(p7["step_compat_note"].as_str().map(|s| s.contains("OCP/FreeCAD")).unwrap_or(false));
        assert!(step_out.exists(), "ai_e2e_final.step must exist on disk");

        let step_bytes = fs::metadata(&step_out).map(|m| m.len()).unwrap_or(0);
        let approx_tokens = (total_req_bytes + total_resp_bytes) / 4;
        eprintln!(
            "[SCENARIO2_MCP_E2E] rounds={} req_bytes={} resp_bytes={} approx_tokens={} step_bytes={}",
            rounds, total_req_bytes, total_resp_bytes, approx_tokens, step_bytes
        );
    }

    #[test]
    fn test_mcp_strict_topology_default_fail_closed_and_rollback() {
        let _guard = mcp_test_lock();
        let blocked_step = std::env::temp_dir().join("mechcore_strict_topo_blocked.step");
        let _ = fs::remove_file(&blocked_step);

        // 1) Seed valid base part in session
        let r1 = handle_jsonrpc_line(
            &json!({
                "jsonrpc": "2.0",
                "id": 901,
                "method": "tools/call",
                "params": {
                    "name": "eval",
                    "arguments": {
                        "reset": true,
                        "code": "box(\"base_block\", size=[20, 20, 20], at=[0, 0, 0])"
                    }
                }
            })
            .to_string(),
        )
        .unwrap();
        assert_eq!(r1["result"]["isError"], json!(false), "valid base_block must succeed: {r1}");

        // 2) Default strict_topology=true must fail closed, pinpoint offending_tool_id, rollback session, and write NO file
        let r2 = handle_jsonrpc_line(
            &json!({
                "jsonrpc": "2.0",
                "id": 902,
                "method": "tools/call",
                "params": {
                    "name": "eval",
                    "arguments": {
                        "code": "box(\"wipe\", size=[40, 40, 40], at=[0, 0, 0])\nsub(\"base_cut\", \"base_block\", \"wipe\")",
                        "out": [blocked_step.to_string_lossy().to_string()]
                    }
                }
            })
            .to_string(),
        )
        .unwrap();
        assert_eq!(r2["result"]["isError"], json!(true), "default strict_topology must reject empty boolean: {r2}");
        assert!(!blocked_step.exists(), "fail-closed strict_topology gate must not write STEP file");
        let err_json: Value = serde_json::from_str(
            r2["result"]["content"][0]["text"].as_str().unwrap(),
        )
        .unwrap();
        assert_eq!(err_json["offending_tool_id"], json!("wipe"));
        assert_eq!(err_json["empty_result"], json!(true));

        // 3) Verify COW rollback preserved base_block cleanly (adding a valid sibling succeeds)
        let r3 = handle_jsonrpc_line(
            &json!({
                "jsonrpc": "2.0",
                "id": 903,
                "method": "tools/call",
                "params": {
                    "name": "eval",
                    "arguments": {
                        "code": "cyl(\"pin\", r=3, h=10, at=[25, 0, 0], segs=24)"
                    }
                }
            })
            .to_string(),
        )
        .unwrap();
        assert_eq!(r3["result"]["isError"], json!(false), "session after rollback must stay clean: {r3}");

        // 4) Explicit strict_topology: false opt-out allows non-strict soft rollback for debugging
        let r4 = handle_jsonrpc_line(
            &json!({
                "jsonrpc": "2.0",
                "id": 904,
                "method": "tools/call",
                "params": {
                    "name": "eval",
                    "arguments": {
                        "strict_topology": false,
                        "code": "box(\"wipe_dbg\", size=[40, 40, 40], at=[0, 0, 0])\nsub(\"base_cut_dbg\", \"base_block\", \"wipe_dbg\")"
                    }
                }
            })
            .to_string(),
        )
        .unwrap();
        assert_eq!(r4["result"]["isError"], json!(false), "strict_topology=false opt-out must allow debug inspection: {r4}");
    }

    #[test]
    fn test_mcp_pose_fast_default_and_step_mode_auto_instanced() {
        let _guard = mcp_test_lock();
        let tmp_dir = std::env::temp_dir().join("mechcore_mcp_batch1_test");
        let _ = std::fs::create_dir_all(&tmp_dir);
        std::env::set_var("MECHCORE_WORKSPACE_DIR", &tmp_dir);

        let r1 = handle_jsonrpc_line(
            &json!({
                "jsonrpc": "2.0",
                "id": 951,
                "method": "tools/call",
                "params": {
                    "name": "eval",
                    "arguments": {
                        "reset": true,
                        "out": ["inst_auto.step"],
                        "code": "box(\"b\", size=[10, 10, 20], at=[0,0,0])\nnode(\"n0\", part=\"b\", at=[0,0,0])\nnode(\"n1\", part=\"b\", at=[30,0,0], joint=\"Z\", deg=0, lim=[0,90])"
                    }
                }
            })
            .to_string(),
        )
        .unwrap();
        assert_eq!(r1["result"]["isError"], json!(false), "auto instanced STEP must succeed: {r1}");
        let p1: Value = serde_json::from_str(r1["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(p1["step_mode_used"], json!("assembly_instanced"));

        // Pose without out[] defaults to fast verify_mode
        let r2 = handle_jsonrpc_line(
            &json!({
                "jsonrpc": "2.0",
                "id": 952,
                "method": "tools/call",
                "params": {
                    "name": "pose",
                    "arguments": {
                        "joint_values": {"n1": 45.0}
                    }
                }
            })
            .to_string(),
        )
        .unwrap();
        assert_eq!(r2["result"]["isError"], json!(false), "pose fast default must succeed: {r2}");
        let p2: Value = serde_json::from_str(r2["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(p2["verify_mode_used"], json!("fast"));

        // Explicit step_mode: "flattened" on pose promotes verify_mode to full and writes flattened STEP
        let r3 = handle_jsonrpc_line(
            &json!({
                "jsonrpc": "2.0",
                "id": 953,
                "method": "tools/call",
                "params": {
                    "name": "pose",
                    "arguments": {
                        "joint_values": {"n1": 30.0},
                        "step_mode": "flattened",
                        "out": ["flat_pose.step"]
                    }
                }
            })
            .to_string(),
        )
        .unwrap();
        assert_eq!(r3["result"]["isError"], json!(false), "flattened STEP on pose must succeed: {r3}");
        let p3: Value = serde_json::from_str(r3["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(p3["step_mode_used"], json!("flattened_brep"));
        assert!(p3.get("verify_mode_used").is_none(), "export must promote pose verify_mode to full");

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn batch3_pose_strict_collision_blocks_requested_pose_and_mcb_bytes_nonzero() {
        let _guard = mcp_test_lock();
        let tmp_dir = std::env::temp_dir().join(format!(
            "mechcore_mcp_batch3_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        std::env::set_var("MECHCORE_MCP_OUTPUT_DIR", &tmp_dir);

        // Build an assembly where arm hits obstacle at 28 deg (between 0..90 sweep samples 22.5 and 33.75)
        let r0 = handle_jsonrpc_line(
            &json!({
                "jsonrpc": "2.0",
                "id": 961,
                "method": "tools/call",
                "params": {
                    "name": "eval",
                    "arguments": {
                        "reset": true,
                        "compact": false,
                        "code": "box(\"base\", size=[10,10,10], at=[0,0,0])\nbox(\"arm\", size=[30,2,2], at=[25,0,0])\nbox(\"obs\", size=[2,2,10], at=[26.49,14.08,0])\nnode(\"n_base\", part=\"base\", at=[0,0,0])\nnode(\"arm\", part=\"arm\", parent=\"n_base\", at=[0,0,0], joint=\"Z\", deg=0, lim=[0,90])\nnode(\"n_obs\", part=\"obs\", at=[0,0,0])"
                    }
                }
            })
            .to_string(),
        )
        .unwrap();
        assert_eq!(r0["result"]["isError"], json!(false), "build must succeed: {r0}");
        let p0: Value = serde_json::from_str(r0["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert!(
            p0["mcb_bytes"].as_u64().unwrap_or(0) > 0,
            "mcb_bytes must be non-zero in full mode even without html/mcb export: {p0}"
        );

        // Requesting pose at 28 deg with strict_collision=true MUST block export and return isError=true
        let r1 = handle_jsonrpc_line(
            &json!({
                "jsonrpc": "2.0",
                "id": 962,
                "method": "tools/call",
                "params": {
                    "name": "pose",
                    "arguments": {
                        "joint_values": {"arm": 28.0},
                        "strict_collision": true,
                        "out": ["blocked_28deg.step"]
                    }
                }
            })
            .to_string(),
        )
        .unwrap();
        assert_eq!(
            r1["result"]["isError"],
            json!(true),
            "strict_collision must block colliding requested pose at 28 deg: {r1}"
        );
        assert!(
            !tmp_dir.join("blocked_28deg.step").exists(),
            "blocked STEP file must not be written to disk"
        );

        // Safe pose at 0 deg with strict_collision=true succeeds
        let r2 = handle_jsonrpc_line(
            &json!({
                "jsonrpc": "2.0",
                "id": 963,
                "method": "tools/call",
                "params": {
                    "name": "pose",
                    "arguments": {
                        "joint_values": {"arm": 0.0},
                        "strict_collision": true
                    }
                }
            })
            .to_string(),
        )
        .unwrap();
        assert_eq!(
            r2["result"]["isError"],
            json!(false),
            "non-colliding pose at 0 deg must pass strict_collision: {r2}"
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
