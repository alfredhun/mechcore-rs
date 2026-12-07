//! WebAssembly bridge for MechCore-RS v0.3 (Industrial Edition).
//!
//! Compiles a declarative JSON feature tree directly in the browser into
//! Three.js / WebGPU-ready TypedArrays (`Float32Array`, `Uint32Array`, `Uint8Array`)
//! with strictly zero UV channels and 1-byte per-vertex procedural `material_ids`.

use glam::{Mat4, Quat, Vec3};
use js_sys::{Float32Array, Uint32Array, Uint8Array};
use mechcore_kernel::jigs::{instantiate_jig, list_jigs};
use mechcore_kernel::schema::AssetDocument;
use mechcore_kernel::serializer::serialize_mcb;
use mechcore_kernel::cad_to_code::step_text_to_code;
use mechcore_kernel::sketch_to_code::{dxf_text_to_code, svg_text_to_code};
use mechcore_kernel::route_json_kernels;
use mechcore_kernel::image_to_code::image_rgb_to_code;
use mechcore_kernel::{compile_document, compile_document_with_pose, export_json_to_glb, export_json_to_html, export_json_to_stl, inspect_json};
use std::collections::HashMap;
use wasm_bindgen::prelude::*;

/// Zero-texture multi-material geometry buffers exported to JavaScript / Three.js / WebGPU.
#[wasm_bindgen]
pub struct CompiledBuffers {
    asset_id: String,
    material_preset: String,
    positions: Vec<f32>,
    normals: Vec<f32>,
    colors: Vec<f32>,
    curvatures: Vec<f32>,
    material_ids: Vec<f32>,
    indices: Vec<u32>,
    static_index_count: u32,
    prototype_slices: Vec<u32>,
    instance_matrices: Vec<f32>,
    instance_colors: Vec<f32>,
    instance_count: u32,
    mcb_bytes: Vec<u8>,
}

#[wasm_bindgen]
impl CompiledBuffers {
    #[wasm_bindgen(getter)]
    pub fn asset_id(&self) -> String {
        self.asset_id.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn material_preset(&self) -> String {
        self.material_preset.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn vertex_count(&self) -> u32 {
        (self.positions.len() / 3) as u32
    }

    #[wasm_bindgen(getter)]
    pub fn triangle_count(&self) -> u32 {
        (self.indices.len() / 3) as u32
    }

    #[wasm_bindgen(getter)]
    pub fn static_index_count(&self) -> u32 {
        self.static_index_count
    }

    #[wasm_bindgen(getter)]
    pub fn instance_count(&self) -> u32 {
        self.instance_count
    }

    #[wasm_bindgen(getter)]
    pub fn mcb_byte_length(&self) -> u32 {
        self.mcb_bytes.len() as u32
    }

    /// Always returns `0` per Zero-Texture Mandate.
    #[wasm_bindgen(getter)]
    pub fn uv_channel_count(&self) -> u32 {
        0
    }

    pub fn positions(&self) -> Float32Array {
        Float32Array::from(self.positions.as_slice())
    }

    pub fn normals(&self) -> Float32Array {
        Float32Array::from(self.normals.as_slice())
    }

    pub fn colors(&self) -> Float32Array {
        Float32Array::from(self.colors.as_slice())
    }

    pub fn curvatures(&self) -> Float32Array {
        Float32Array::from(self.curvatures.as_slice())
    }

    /// Per-vertex procedural material ID as `Float32Array` for WebGL/Three.js shader attributes.
    pub fn material_ids(&self) -> Float32Array {
        Float32Array::from(self.material_ids.as_slice())
    }

    pub fn indices(&self) -> Uint32Array {
        Uint32Array::from(self.indices.as_slice())
    }

    pub fn prototype_slices(&self) -> Uint32Array {
        Uint32Array::from(self.prototype_slices.as_slice())
    }

    pub fn instance_matrices(&self) -> Float32Array {
        Float32Array::from(self.instance_matrices.as_slice())
    }

    pub fn instance_colors(&self) -> Float32Array {
        Float32Array::from(self.instance_colors.as_slice())
    }

    pub fn mcb_bytes(&self) -> Uint8Array {
        Uint8Array::from(self.mcb_bytes.as_slice())
    }
}

/// Compiles a declarative MechCore-RS JSON string into JS TypedArrays in one shot.
#[wasm_bindgen]
pub fn compile_json_to_buffers(json_str: &str) -> Result<CompiledBuffers, JsValue> {
    let doc: AssetDocument = serde_json::from_str(json_str)
        .map_err(|e| JsValue::from_str(&format!("JSON parse error: {e}")))?;
    let scene = compile_document(&doc).map_err(|e| JsValue::from_str(&e))?;
    let mcb_bytes = serialize_mcb(&scene);

    let v_count = scene.mesh.vertex_count();
    let mut positions = Vec::with_capacity(v_count * 3);
    let mut normals = Vec::with_capacity(v_count * 3);
    let mut colors = Vec::with_capacity(v_count * 3);
    let mut material_ids = Vec::with_capacity(v_count);

    for p in &scene.mesh.positions {
        positions.extend_from_slice(p);
    }
    for n in &scene.mesh.normals {
        normals.extend_from_slice(n);
    }
    for c in &scene.mesh.colors {
        colors.push((c[0] as f32) / 255.0);
        colors.push((c[1] as f32) / 255.0);
        colors.push((c[2] as f32) / 255.0);
    }
    for i in 0..v_count {
        material_ids.push(scene.mesh.material_ids.get(i).copied().unwrap_or(0) as f32);
    }

    let mut prototype_slices = Vec::with_capacity(scene.prototype_slices.len() * 4);
    for s in &scene.prototype_slices {
        prototype_slices.push(s.vertex_offset);
        prototype_slices.push(s.vertex_count);
        prototype_slices.push(s.index_offset);
        prototype_slices.push(s.index_count);
    }

    let inst_count = scene.instances.len();
    let mut instance_matrices = Vec::with_capacity(inst_count * 16);
    let mut instance_colors = Vec::with_capacity(inst_count * 3);

    for inst in &scene.instances {
        let q = Quat::from_xyzw(
            inst.rotation[0],
            inst.rotation[1],
            inst.rotation[2],
            inst.rotation[3],
        )
        .normalize();
        let mat = Mat4::from_scale_rotation_translation(
            Vec3::from_array(inst.scale),
            q,
            Vec3::from_array(inst.position),
        );
        instance_matrices.extend_from_slice(&mat.to_cols_array());
        instance_colors.push((inst.color[0] as f32) / 255.0);
        instance_colors.push((inst.color[1] as f32) / 255.0);
        instance_colors.push((inst.color[2] as f32) / 255.0);
    }

    Ok(CompiledBuffers {
        asset_id: scene.asset_id,
        material_preset: scene.material_preset,
        positions,
        normals,
        colors,
        curvatures: scene.mesh.curvatures,
        material_ids,
        indices: scene.mesh.indices,
        static_index_count: scene.static_index_count,
        prototype_slices,
        instance_matrices,
        instance_colors,
        instance_count: inst_count as u32,
        mcb_bytes,
    })
}

/// Compiles JSON directly to a downloadable Binary STL `Uint8Array` in the browser.

/// Compiles a hierarchical assembly JSON with runtime FK joint overrides and exploded-view factor.
#[wasm_bindgen]
pub fn compile_assembly_with_pose(
    json_str: &str,
    joints_json: &str,
    explode_factor: f32,
) -> Result<CompiledBuffers, JsValue> {
    let doc: AssetDocument = serde_json::from_str(json_str)
        .map_err(|e| JsValue::from_str(&format!("JSON parse error: {e}")))?;
    let overrides: HashMap<String, f32> = if joints_json.trim().is_empty() {
        HashMap::new()
    } else {
        serde_json::from_str(joints_json)
            .map_err(|e| JsValue::from_str(&format!("joints_json parse error: {e}")))?
    };
    let scene = compile_document_with_pose(&doc, &overrides, Some(explode_factor))
        .map_err(|e| JsValue::from_str(&e))?;
    let mcb_bytes = serialize_mcb(&scene);

    let v_count = scene.mesh.vertex_count();
    let mut positions = Vec::with_capacity(v_count * 3);
    let mut normals = Vec::with_capacity(v_count * 3);
    let mut colors = Vec::with_capacity(v_count * 3);
    let mut material_ids = Vec::with_capacity(v_count);
    for p in &scene.mesh.positions { positions.extend_from_slice(p); }
    for n in &scene.mesh.normals { normals.extend_from_slice(n); }
    for c in &scene.mesh.colors {
        colors.push((c[0] as f32) / 255.0);
        colors.push((c[1] as f32) / 255.0);
        colors.push((c[2] as f32) / 255.0);
    }
    for i in 0..v_count {
        material_ids.push(scene.mesh.material_ids.get(i).copied().unwrap_or(0) as f32);
    }
    let mut prototype_slices = Vec::with_capacity(scene.prototype_slices.len() * 4);
    for s in &scene.prototype_slices {
        prototype_slices.push(s.vertex_offset);
        prototype_slices.push(s.vertex_count);
        prototype_slices.push(s.index_offset);
        prototype_slices.push(s.index_count);
    }
    let inst_count = scene.instances.len();
    let mut instance_matrices = Vec::with_capacity(inst_count * 16);
    let mut instance_colors = Vec::with_capacity(inst_count * 3);
    for inst in &scene.instances {
        let q = Quat::from_xyzw(inst.rotation[0], inst.rotation[1], inst.rotation[2], inst.rotation[3]).normalize();
        let mat = Mat4::from_scale_rotation_translation(Vec3::from_array(inst.scale), q, Vec3::from_array(inst.position));
        instance_matrices.extend_from_slice(&mat.to_cols_array());
        instance_colors.push((inst.color[0] as f32) / 255.0);
        instance_colors.push((inst.color[1] as f32) / 255.0);
        instance_colors.push((inst.color[2] as f32) / 255.0);
    }
    Ok(CompiledBuffers {
        asset_id: scene.asset_id,
        material_preset: scene.material_preset,
        positions,
        normals,
        colors,
        curvatures: scene.mesh.curvatures,
        material_ids,
        indices: scene.mesh.indices,
        static_index_count: scene.static_index_count,
        prototype_slices,
        instance_matrices,
        instance_colors,
        instance_count: inst_count as u32,
        mcb_bytes,
    })
}

#[wasm_bindgen]
pub fn compile_json_to_stl(json_str: &str) -> Result<Uint8Array, JsValue> {
    let stl = export_json_to_stl(json_str).map_err(|e| JsValue::from_str(&e))?;
    Ok(Uint8Array::from(stl.as_slice()))
}

/// Fast schema validator exposed to JS before triggering compilation.

/// Compiles JSON directly to a zero-UV multi-material glTF 2.0 `.glb` `Uint8Array` in the browser.
#[wasm_bindgen]
pub fn compile_json_to_glb(json_str: &str) -> Result<Uint8Array, JsValue> {
    let glb = export_json_to_glb(json_str).map_err(|e| JsValue::from_str(&e))?;
    Ok(Uint8Array::from(glb.as_slice()))
}

#[wasm_bindgen]
pub fn validate_json_schema(json_str: &str) -> Result<bool, JsValue> {
    let doc: AssetDocument = serde_json::from_str(json_str)
        .map_err(|e| JsValue::from_str(&format!("JSON parse error: {e}")))?;
    doc.validate().map_err(|e| JsValue::from_str(&e))?;
    Ok(true)
}

/// Runs full spatial & topological inspection and returns JSON report string.
#[wasm_bindgen]
pub fn inspect_json_scene(json_str: &str) -> Result<String, JsValue> {
    let report = inspect_json(json_str).map_err(|e| JsValue::from_str(&e))?;
    serde_json::to_string_pretty(&report).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Instantiates a built-in parametric Jig template into a declarative JSON string.
#[wasm_bindgen]
pub fn instantiate_jig_json(jig_name: &str, params_json: &str) -> Result<String, JsValue> {
    if jig_name == "list" {
        return serde_json::to_string_pretty(&list_jigs())
            .map_err(|e| JsValue::from_str(&e.to_string()));
    }
    let params: serde_json::Value = serde_json::from_str(params_json)
        .map_err(|e| JsValue::from_str(&format!("params JSON error: {e}")))?;
    let doc = instantiate_jig(jig_name, &params).map_err(|e| JsValue::from_str(&e))?;
    serde_json::to_string_pretty(&doc).map_err(|e| JsValue::from_str(&e.to_string()))
}

#[wasm_bindgen]
pub fn mechcore_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Compiles a declarative JSON feature tree directly into a self-contained interactive `.html` string.
#[wasm_bindgen]
pub fn compile_json_to_html(json_str: &str, lighting_preset: &str) -> Result<String, JsValue> {
    export_json_to_html(json_str, lighting_preset).map_err(|e| JsValue::from_str(&e))
}

/// Converts ISO 10303-21 `.step`/`.stp` text directly into editable MechCore-RS declarative JSON.
#[wasm_bindgen]
pub fn step_text_to_json(step_text: &str, asset_id: &str) -> Result<String, JsValue> {
    let res = step_text_to_code(step_text, asset_id, None).map_err(|e| JsValue::from_str(&e))?;
    serde_json::to_string_pretty(&res.document).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Converts raw RGB pixels (`width x height x 3`) from an HTML5 canvas into editable MechCore-RS JSON.
#[wasm_bindgen]
pub fn image_rgb_to_json(
    width: u32,
    height: u32,
    rgb_data: &[u8],
    asset_id: &str,
    mode: &str,
    height_mm: f32,
    depth_mm: f32,
) -> Result<String, JsValue> {
    let res = image_rgb_to_code(width, height, rgb_data, asset_id, mode, height_mm, depth_mm, None)
        .map_err(|e| JsValue::from_str(&e))?;
    serde_json::to_string_pretty(&res.document).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Converts ASCII AutoCAD `.dxf` text directly into editable MechCore-RS declarative JSON.
#[wasm_bindgen]
pub fn dxf_text_to_json(dxf_text: &str, asset_id: &str, extrude_height_mm: f32) -> Result<String, JsValue> {
    let res = dxf_text_to_code(dxf_text, asset_id, extrude_height_mm, None).map_err(|e| JsValue::from_str(&e))?;
    serde_json::to_string_pretty(&res.document).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Converts `.svg` vector drawing text directly into editable MechCore-RS declarative JSON.
#[wasm_bindgen]
pub fn svg_text_to_json(svg_text: &str, asset_id: &str, extrude_height_mm: f32) -> Result<String, JsValue> {
    let res = svg_text_to_code(svg_text, asset_id, extrude_height_mm, None).map_err(|e| JsValue::from_str(&e))?;
    serde_json::to_string_pretty(&res.document).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Runs the explicit Geometry Kernel Router on a JSON feature tree and returns the JSON routing plan.
#[wasm_bindgen]
pub fn route_json_kernels_str(json_str: &str) -> Result<String, JsValue> {
    let report = route_json_kernels(json_str).map_err(|e| JsValue::from_str(&e))?;
    serde_json::to_string_pretty(&report).map_err(|e| JsValue::from_str(&e.to_string()))
}
