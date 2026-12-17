//! Pure-Rust bidirectional industrial file I/O (v1.5.7):
//! - **Export `.glb` (glTF 2.0 Binary)**: Multi-material zero-UV PBR glTF 2.0 export
//!   (Clearcoat, Glass, Rubber, Chrome, Aluminum, Steel, Carbon, Emissive LED) readable
//!   by Windows 3D Viewer, Blender, Three.js, PowerPoint, and WebGPU — strictly 0 UV.
//! - **Import `.stl` (Binary & ASCII) and `.obj`**: Loads external standard parts into
//!   MechCore-RS's zero-texture `Mesh` (stripping any `vt` UVs per Zero-Texture Mandate)
//!   so imported parts participate in `attach_on`, `Boolean`, `Mirror`, `Assembly`, and `inspect`.

use crate::mesh::{CompiledScene, Mesh};
use crate::uv::{compute_triangle_uvs, UvMode};
use glam::{Mat4, Quat, Vec3};
use serde_json::json;
use std::collections::BTreeMap;

/// Maps our 1-byte `material_id` to glTF 2.0 `pbrMetallicRoughness` + `emissiveFactor`.
fn gltf_material_def(mat_id: u8) -> serde_json::Value {
    match mat_id {
        0 => json!({
            "name": "brushed_steel",
            "pbrMetallicRoughness": { "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.85, "roughnessFactor": 0.28 }
        }),
        1 => json!({
            "name": "car_paint_clearcoat",
            "pbrMetallicRoughness": { "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.35, "roughnessFactor": 0.12 }
        }),
        2 => json!({
            "name": "tinted_glass",
            "pbrMetallicRoughness": { "baseColorFactor": [1.0, 1.0, 1.0, 0.88], "metallicFactor": 0.15, "roughnessFactor": 0.06 },
            "alphaMode": "BLEND"
        }),
        3 => json!({
            "name": "matte_rubber",
            "pbrMetallicRoughness": { "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.88 }
        }),
        4 => json!({
            "name": "anodized_aluminum",
            "pbrMetallicRoughness": { "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.78, "roughnessFactor": 0.22 }
        }),
        5 => json!({
            "name": "chrome",
            "pbrMetallicRoughness": { "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.98, "roughnessFactor": 0.06 }
        }),
        6 => json!({
            "name": "dark_carbon",
            "pbrMetallicRoughness": { "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.25, "roughnessFactor": 0.35 }
        }),
        7 => json!({
            "name": "emissive_led",
            "pbrMetallicRoughness": { "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.2 },
            "emissiveFactor": [0.95, 0.92, 0.88]
        }),
        8 => json!({
            "name": "copper",
            "pbrMetallicRoughness": { "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.92, "roughnessFactor": 0.22 }
        }),
        9 => json!({
            "name": "brass",
            "pbrMetallicRoughness": { "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.88, "roughnessFactor": 0.25 }
        }),
        10 => json!({
            "name": "titanium",
            "pbrMetallicRoughness": { "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.82, "roughnessFactor": 0.30 }
        }),
        11 => json!({
            "name": "abs_plastic",
            "pbrMetallicRoughness": { "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.45 }
        }),
        12 => json!({
            "name": "cast_iron",
            "pbrMetallicRoughness": { "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.65, "roughnessFactor": 0.68 }
        }),
        13 => json!({
            "name": "ceramic",
            "pbrMetallicRoughness": { "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.14 }
        }),
        14 => json!({
            "name": "pcb_green",
            "pbrMetallicRoughness": { "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.1, "roughnessFactor": 0.32 }
        }),
        15 => json!({
            "name": "safety_yellow",
            "pbrMetallicRoughness": { "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.2, "roughnessFactor": 0.18 }
        }),
        16 => json!({
            "name": "wood_bark",
            "pbrMetallicRoughness": { "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.82 }
        }),
        17 => json!({
            "name": "foliage_leaf",
            "pbrMetallicRoughness": { "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.68 }
        }),
        18 => json!({
            "name": "pu_foam",
            "pbrMetallicRoughness": { "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.88 }
        }),
        _ => json!({
            "name": "default_metal",
            "pbrMetallicRoughness": { "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.7, "roughnessFactor": 0.3 }
        }),
    }
}

#[inline]
fn srgb_u8_to_linear_f32(c: u8) -> f32 {
    let s = (c as f32) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn srgb_rgb_to_linear(rgb: [u8; 3]) -> [f32; 3] {
    [
        srgb_u8_to_linear_f32(rgb[0]),
        srgb_u8_to_linear_f32(rgb[1]),
        srgb_u8_to_linear_f32(rgb[2]),
    ]
}

fn pad4(buf: &mut Vec<u8>, pad_byte: u8) {
    while buf.len() % 4 != 0 {
        buf.push(pad_byte);
    }
}

/// Exports a `CompiledScene` to a spec-compliant glTF 2.0 Binary (`.glb`) with multi-material
/// PBR attributes and strictly zero `TEXCOORD_0` UV channels.
/// Converts Z-up mm -> glTF standard Y-up meters (`[x, z, -y] * 0.001`).
pub fn export_glb(scene: &CompiledScene) -> Vec<u8> {
    export_glb_with_uv(scene, None)
}

/// Exports a `CompiledScene` to glTF 2.0 Binary (`.glb`), optionally writing `TEXCOORD_0` UVs.
/// When `uv_mode` is `None`, preserves strict Zero-Texture (0 UV) output.
pub fn export_glb_with_uv(scene: &CompiledScene, uv_mode: Option<UvMode>) -> Vec<u8> {
    // Group triangles by material_id so each glTF primitive binds its exact PBR material
    let mut buckets: BTreeMap<u8, (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>)> =
        BTreeMap::new();

    let to_gltf_pos = |p: [f32; 3]| -> [f32; 3] { [p[0] * 0.001, p[2] * 0.001, -p[1] * 0.001] };
    let to_gltf_nrm = |n: [f32; 3]| -> [f32; 3] {
        Vec3::new(n[0], n[2], -n[1]).normalize_or_zero().to_array()
    };

    let static_end = (scene.static_index_count as usize).min(scene.mesh.indices.len());
    for tri in scene.mesh.indices[..static_end].chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= scene.mesh.positions.len()
            || i1 >= scene.mesh.positions.len()
            || i2 >= scene.mesh.positions.len()
        {
            continue;
        }
        let mid = scene.mesh.material_ids.get(i0).copied().unwrap_or(0);
        let entry = buckets.entry(mid).or_default();
        let base = entry.0.len() as u32;
        for idx in [i0, i1, i2] {
            entry.0.push(to_gltf_pos(scene.mesh.positions[idx]));
            let n = scene.mesh.normals.get(idx).copied().unwrap_or([0.0, 0.0, 1.0]);
            entry.1.push(to_gltf_nrm(n));
            let c = scene.mesh.colors.get(idx).copied().unwrap_or([186, 192, 198]);
            entry.2.push(srgb_rgb_to_linear(c));
        }
        entry.3.extend_from_slice(&[base, base + 1, base + 2]);
    }

    // Expand GPU instances using their prototype's actual material IDs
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
        let flip_winding = inst.scale[0] * inst.scale[1] * inst.scale[2] < 0.0;
        let col = srgb_rgb_to_linear(inst.color);
        let i_start = (slice.index_offset as usize).min(scene.mesh.indices.len());
        let i_end = i_start
            .saturating_add(slice.index_count as usize)
            .min(scene.mesh.indices.len());
        let default_proto_mat = scene
            .mesh
            .material_ids
            .get(slice.vertex_offset as usize)
            .copied()
            .unwrap_or(17);
        for tri in scene.mesh.indices[i_start..i_end].chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= scene.mesh.positions.len()
                || i1 >= scene.mesh.positions.len()
                || i2 >= scene.mesh.positions.len()
            {
                continue;
            }
            let mid = scene.mesh.material_ids.get(i0).copied().unwrap_or(default_proto_mat);
            let entry = buckets.entry(mid).or_default();
            let base = entry.0.len() as u32;
            for idx in [i0, i1, i2] {
                let wp = mat.transform_point3(Vec3::from_array(scene.mesh.positions[idx]));
                let raw_n = scene.mesh.normals.get(idx).copied().unwrap_or([0.0, 0.0, 1.0]);
                let wn = (q * Vec3::from_array(raw_n)).normalize_or_zero();
                entry.0.push(to_gltf_pos(wp.to_array()));
                entry.1.push(to_gltf_nrm(wn.to_array()));
                entry.2.push(col);
            }
            if flip_winding {
                entry.3.extend_from_slice(&[base, base + 2, base + 1]);
            } else {
                entry.3.extend_from_slice(&[base, base + 1, base + 2]);
            }
        }
    }

    let mut bin_buf: Vec<u8> = Vec::new();
    let mut buffer_views = Vec::new();
    let mut accessors = Vec::new();
    let mut materials = Vec::new();
    let mut primitives = Vec::new();

    for (mat_id, (positions, normals, colors, indices)) in buckets {
        if positions.is_empty() || indices.is_empty() {
            continue;
        }
        let mat_idx = materials.len();
        materials.push(gltf_material_def(mat_id));

        // 1. POSITION
        let mut pmin = [f32::INFINITY; 3];
        let mut pmax = [f32::NEG_INFINITY; 3];
        pad4(&mut bin_buf, 0);
        let pos_off = bin_buf.len();
        for p in &positions {
            for k in 0..3 {
                pmin[k] = pmin[k].min(p[k]);
                pmax[k] = pmax[k].max(p[k]);
                bin_buf.extend_from_slice(&p[k].to_le_bytes());
            }
        }
        let pos_len = bin_buf.len() - pos_off;
        let pos_bv = buffer_views.len();
        buffer_views.push(json!({ "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len, "target": 34962 }));
        let pos_acc = accessors.len();
        accessors.push(json!({
            "bufferView": pos_bv, "componentType": 5126, "count": positions.len(), "type": "VEC3",
            "min": pmin, "max": pmax
        }));

        // 2. NORMAL
        pad4(&mut bin_buf, 0);
        let nrm_off = bin_buf.len();
        for n in &normals {
            for c in n {
                bin_buf.extend_from_slice(&c.to_le_bytes());
            }
        }
        let nrm_len = bin_buf.len() - nrm_off;
        let nrm_bv = buffer_views.len();
        buffer_views.push(json!({ "buffer": 0, "byteOffset": nrm_off, "byteLength": nrm_len, "target": 34962 }));
        let nrm_acc = accessors.len();
        accessors.push(json!({
            "bufferView": nrm_bv, "componentType": 5126, "count": normals.len(), "type": "VEC3"
        }));

        // 3. COLOR_0 (Linear RGB f32 per glTF 2.0 spec — zero UV!)
        pad4(&mut bin_buf, 0);
        let col_off = bin_buf.len();
        for c in &colors {
            for ch in c {
                bin_buf.extend_from_slice(&ch.to_le_bytes());
            }
        }
        let col_len = bin_buf.len() - col_off;
        let col_bv = buffer_views.len();
        buffer_views.push(json!({ "buffer": 0, "byteOffset": col_off, "byteLength": col_len, "target": 34962 }));
        let col_acc = accessors.len();
        accessors.push(json!({
            "bufferView": col_bv, "componentType": 5126, "count": colors.len(), "type": "VEC3"
        }));

        // 4. INDICES (u32)
        pad4(&mut bin_buf, 0);
        let idx_off = bin_buf.len();
        for &idx in &indices {
            bin_buf.extend_from_slice(&idx.to_le_bytes());
        }
        let idx_len = bin_buf.len() - idx_off;
        let idx_bv = buffer_views.len();
        buffer_views.push(json!({ "buffer": 0, "byteOffset": idx_off, "byteLength": idx_len, "target": 34963 }));
        let idx_acc = accessors.len();
        accessors.push(json!({
            "bufferView": idx_bv, "componentType": 5125, "count": indices.len(), "type": "SCALAR"
        }));

        let mut attrs = serde_json::Map::new();
        attrs.insert("POSITION".into(), json!(pos_acc));
        attrs.insert("NORMAL".into(), json!(nrm_acc));
        attrs.insert("COLOR_0".into(), json!(col_acc));

        if let Some(mode) = uv_mode {
            // glTF space is Y-up (vertical_axis = 1)
            let uvs = compute_triangle_uvs(&positions, &normals, &indices, mode, 1);
            pad4(&mut bin_buf, 0);
            let uv_off = bin_buf.len();
            for uv in &uvs {
                bin_buf.extend_from_slice(&uv[0].to_le_bytes());
                bin_buf.extend_from_slice(&uv[1].to_le_bytes());
            }
            let uv_len = bin_buf.len() - uv_off;
            let uv_bv = buffer_views.len();
            buffer_views.push(json!({ "buffer": 0, "byteOffset": uv_off, "byteLength": uv_len, "target": 34962 }));
            let uv_acc = accessors.len();
            accessors.push(json!({
                "bufferView": uv_bv, "componentType": 5126, "count": uvs.len(), "type": "VEC2"
            }));
            attrs.insert("TEXCOORD_0".into(), json!(uv_acc));
        }

        primitives.push(json!({
            "attributes": attrs,
            "indices": idx_acc,
            "material": mat_idx
        }));
    }

    let gltf_gen = if uv_mode.is_some() {
        "MechCore-RS v1.5.7 (Opt-In UV)"
    } else {
        "MechCore-RS v1.5.7 (Zero-Texture)"
    };
    let gltf_json = if primitives.is_empty() || bin_buf.is_empty() {
        bin_buf.clear();
        json!({
            "asset": { "version": "2.0", "generator": gltf_gen },
            "scene": 0,
            "scenes": [{}]
        })
    } else {
        pad4(&mut bin_buf, 0);
        json!({
            "asset": { "version": "2.0", "generator": gltf_gen },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "name": scene.asset_id, "mesh": 0 }],
            "meshes": [{ "name": scene.asset_id, "primitives": primitives }],
            "materials": materials,
            "buffers": [{ "byteLength": bin_buf.len() }],
            "bufferViews": buffer_views,
            "accessors": accessors
        })
    };

    let mut json_bytes = serde_json::to_vec(&gltf_json).unwrap_or_default();
    pad4(&mut json_bytes, b' ');

    let bin_chunk_len = if bin_buf.is_empty() { 0 } else { 8 + bin_buf.len() };
    let total_len = 12 + 8 + json_bytes.len() + bin_chunk_len;
    let mut glb = Vec::with_capacity(total_len);
    // GLB Header
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    // Chunk 0: JSON
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes()); // "JSON"
    glb.extend_from_slice(&json_bytes);
    // Chunk 1: BIN (omitted when empty per glTF 2.0 spec)
    if !bin_buf.is_empty() {
        glb.extend_from_slice(&(bin_buf.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E_4942u32.to_le_bytes()); // "BIN\0"
        glb.extend_from_slice(&bin_buf);
    }
    glb
}

/// Imports a Binary or ASCII STL byte buffer into a zero-texture `Mesh`.
pub fn import_stl_bytes(
    bytes: &[u8],
    scale: [f32; 3],
    center_offset: [f32; 3],
    color: [u8; 3],
    material_id: u8,
) -> Result<Mesh, String> {
    // Detect Binary STL: header (80) + u32 tri_count + tri_count * 50 == bytes.len()
    if bytes.len() >= 84 {
        let tri_count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        let expected_len = tri_count.checked_mul(50).and_then(|n| n.checked_add(84));
        if expected_len == Some(bytes.len()) {
            let cap = tri_count.saturating_mul(3);
            let mut mesh = Mesh::with_capacity(cap, cap);
            let mut off = 84;
            let read_f32 = |b: &[u8], o: &mut usize| -> f32 {
                let v = f32::from_le_bytes([b[*o], b[*o + 1], b[*o + 2], b[*o + 3]]);
                *o += 4;
                v
            };
            for _ in 0..tri_count {
                let nx = read_f32(bytes, &mut off);
                let ny = read_f32(bytes, &mut off);
                let nz = read_f32(bytes, &mut off);
                let mut pts = [[0.0f32; 3]; 3];
                for p in &mut pts {
                    p[0] = read_f32(bytes, &mut off) * scale[0] + center_offset[0];
                    p[1] = read_f32(bytes, &mut off) * scale[1] + center_offset[1];
                    p[2] = read_f32(bytes, &mut off) * scale[2] + center_offset[2];
                }
                off += 2; // attribute byte count
                let raw_n = Vec3::new(nx, ny, nz);
                let n = if raw_n.length_squared() > 1e-6 {
                    raw_n.normalize().to_array()
                } else {
                    (Vec3::from_array(pts[1]) - Vec3::from_array(pts[0]))
                        .cross(Vec3::from_array(pts[2]) - Vec3::from_array(pts[0]))
                        .normalize_or_zero()
                        .to_array()
                };
                let i0 = mesh.push_vertex_with_mat(pts[0], n, color, material_id);
                let i1 = mesh.push_vertex_with_mat(pts[1], n, color, material_id);
                let i2 = mesh.push_vertex_with_mat(pts[2], n, color, material_id);
                mesh.push_triangle(i0, i1, i2);
            }
            return Ok(mesh);
        }
    }

    // Fallback: ASCII STL
    let text = std::str::from_utf8(bytes).map_err(|_| "Invalid STL binary/UTF-8 data".to_string())?;
    let mut mesh = Mesh::new();
    let mut cur_verts: Vec<[f32; 3]> = Vec::with_capacity(3);
    for line in text.lines() {
        let mut parts = line.trim().split_whitespace();
        if parts.next() == Some("vertex") {
            let nums: Vec<f32> = parts.filter_map(|s| s.parse::<f32>().ok()).collect();
            if nums.len() >= 3 {
                cur_verts.push([
                    nums[0] * scale[0] + center_offset[0],
                    nums[1] * scale[1] + center_offset[1],
                    nums[2] * scale[2] + center_offset[2],
                ]);
            }
            if cur_verts.len() == 3 {
                let n = (Vec3::from_array(cur_verts[1]) - Vec3::from_array(cur_verts[0]))
                    .cross(Vec3::from_array(cur_verts[2]) - Vec3::from_array(cur_verts[0]))
                    .normalize_or_zero()
                    .to_array();
                let i0 = mesh.push_vertex_with_mat(cur_verts[0], n, color, material_id);
                let i1 = mesh.push_vertex_with_mat(cur_verts[1], n, color, material_id);
                let i2 = mesh.push_vertex_with_mat(cur_verts[2], n, color, material_id);
                mesh.push_triangle(i0, i1, i2);
                cur_verts.clear();
            }
        }
    }
    if mesh.triangle_count() == 0 {
        return Err("STL contained no valid triangles".to_string());
    }
    Ok(mesh)
}

/// Imports a Wavefront `.obj` string into a zero-texture `Mesh` (stripping all `vt` UVs).
pub fn import_obj_str(
    obj_text: &str,
    scale: [f32; 3],
    center_offset: [f32; 3],
    color: [u8; 3],
    material_id: u8,
) -> Result<Mesh, String> {
    let mut raw_pos: Vec<[f32; 3]> = Vec::new();
    let mut mesh = Mesh::new();

    for line in obj_text.lines() {
        let mut parts = line.trim().split_whitespace();
        let Some(kind) = parts.next() else {
            continue;
        };
        if kind == "v" {
            let nums: Vec<f32> = parts.filter_map(|s| s.parse::<f32>().ok()).collect();
            if nums.len() >= 3 {
                raw_pos.push([
                    nums[0] * scale[0] + center_offset[0],
                    nums[1] * scale[1] + center_offset[1],
                    nums[2] * scale[2] + center_offset[2],
                ]);
            }
        } else if kind == "f" {
            // Parse face vertex indices (ignoring any `/vt/vn` UV indices per Zero-Texture Mandate)
            let mut face_idx: Vec<usize> = Vec::new();
            for tok in parts {
                if let Some(first) = tok.split('/').next() {
                    if let Ok(raw_i) = first.parse::<isize>() {
                        if raw_i == 0 {
                            continue;
                        }
                        let resolved = if raw_i > 0 {
                            (raw_i - 1) as usize
                        } else {
                            let idx = raw_pos.len() as isize + raw_i;
                            if idx < 0 {
                                continue;
                            }
                            idx as usize
                        };
                        if resolved < raw_pos.len() {
                            face_idx.push(resolved);
                        }
                    }
                }
            }
            if face_idx.len() >= 3 {
                let p0 = raw_pos[face_idx[0]];
                for k in 1..(face_idx.len() - 1) {
                    let p1 = raw_pos[face_idx[k]];
                    let p2 = raw_pos[face_idx[k + 1]];
                    let n = (Vec3::from_array(p1) - Vec3::from_array(p0))
                        .cross(Vec3::from_array(p2) - Vec3::from_array(p0))
                        .normalize_or_zero()
                        .to_array();
                    let i0 = mesh.push_vertex_with_mat(p0, n, color, material_id);
                    let i1 = mesh.push_vertex_with_mat(p1, n, color, material_id);
                    let i2 = mesh.push_vertex_with_mat(p2, n, color, material_id);
                    mesh.push_triangle(i0, i1, i2);
                }
            }
        }
    }

    if mesh.triangle_count() == 0 {
        return Err("OBJ contained no valid faces".to_string());
    }
    Ok(mesh)
}

/// Exports an `AssemblyDag` to glTF 2.0 Binary (`.glb`) preserving shared `PartDefinition` meshes
/// and lightweight per-instance `nodes` with 4x4 column-major transforms (Z-up mm -> Y-up meters).
pub fn export_glb_from_dag(
    asset_id: &str,
    dag: &crate::assembly_dag::AssemblyDag,
    uv_mode: Option<UvMode>,
) -> Vec<u8> {
    let to_gltf_pos = |p: [f32; 3]| -> [f32; 3] { [p[0] * 0.001, p[2] * 0.001, -p[1] * 0.001] };
    let to_gltf_nrm = |n: [f32; 3]| -> [f32; 3] {
        Vec3::new(n[0], n[2], -n[1]).normalize_or_zero().to_array()
    };

    // Basis conversion: p_gltf = C * p_mc, where C = S(0.001) * R_x(-90deg).
    // For local vertices already converted by C, M_gltf = C * M_mc * C^{-1}.
    let c_mat = Mat4::from_cols_array(&[
        0.001, 0.0, 0.0, 0.0,
        0.0, 0.0, -0.001, 0.0,
        0.0, 0.001, 0.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]);
    let c_inv = Mat4::from_cols_array(&[
        1000.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 1000.0, 0.0,
        0.0, -1000.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]);

    let mut bin_buf: Vec<u8> = Vec::new();
    let mut buffer_views = Vec::new();
    let mut accessors = Vec::new();
    let mut materials = Vec::new();
    let mut mat_id_to_idx: BTreeMap<u8, usize> = BTreeMap::new();
    let mut gltf_meshes = Vec::new();
    let mut def_to_gltf_mesh: BTreeMap<u32, usize> = BTreeMap::new();

    for def in dag.part_defs() {
        let mesh = &def.compiled.mesh;
        if mesh.positions.is_empty() || mesh.indices.len() < 3 {
            continue;
        }
        let mut buckets: BTreeMap<u8, (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>)> =
            BTreeMap::new();
        for tri in mesh.indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= mesh.positions.len() || i1 >= mesh.positions.len() || i2 >= mesh.positions.len() {
                continue;
            }
            let mid = mesh.material_ids.get(i0).copied().unwrap_or(0);
            let entry = buckets.entry(mid).or_default();
            let base = entry.0.len() as u32;
            for idx in [i0, i1, i2] {
                entry.0.push(to_gltf_pos(mesh.positions[idx]));
                let n = mesh.normals.get(idx).copied().unwrap_or([0.0, 0.0, 1.0]);
                entry.1.push(to_gltf_nrm(n));
                let c = mesh.colors.get(idx).copied().unwrap_or([186, 192, 198]);
                entry.2.push(srgb_rgb_to_linear(c));
            }
            entry.3.extend_from_slice(&[base, base + 1, base + 2]);
        }

        let mut primitives = Vec::new();
        for (mid, (positions, normals, colors, indices)) in buckets {
            if positions.is_empty() || indices.is_empty() {
                continue;
            }
            let mat_idx = *mat_id_to_idx.entry(mid).or_insert_with(|| {
                let idx = materials.len();
                materials.push(gltf_material_def(mid));
                idx
            });

            let mut pmin = [f32::INFINITY; 3];
            let mut pmax = [f32::NEG_INFINITY; 3];
            for p in &positions {
                for k in 0..3 {
                    pmin[k] = pmin[k].min(p[k]);
                    pmax[k] = pmax[k].max(p[k]);
                }
            }

            pad4(&mut bin_buf, 0);
            let pos_off = bin_buf.len();
            for p in &positions {
                for v in p {
                    bin_buf.extend_from_slice(&v.to_le_bytes());
                }
            }
            let pos_bv = buffer_views.len();
            buffer_views.push(json!({ "buffer": 0, "byteOffset": pos_off, "byteLength": bin_buf.len() - pos_off, "target": 34962 }));
            let pos_acc = accessors.len();
            accessors.push(json!({ "bufferView": pos_bv, "componentType": 5126, "count": positions.len(), "type": "VEC3", "min": pmin, "max": pmax }));

            pad4(&mut bin_buf, 0);
            let nrm_off = bin_buf.len();
            for n in &normals {
                for v in n {
                    bin_buf.extend_from_slice(&v.to_le_bytes());
                }
            }
            let nrm_bv = buffer_views.len();
            buffer_views.push(json!({ "buffer": 0, "byteOffset": nrm_off, "byteLength": bin_buf.len() - nrm_off, "target": 34962 }));
            let nrm_acc = accessors.len();
            accessors.push(json!({ "bufferView": nrm_bv, "componentType": 5126, "count": normals.len(), "type": "VEC3" }));

            pad4(&mut bin_buf, 0);
            let col_off = bin_buf.len();
            for c in &colors {
                for v in c {
                    bin_buf.extend_from_slice(&v.to_le_bytes());
                }
            }
            let col_bv = buffer_views.len();
            buffer_views.push(json!({ "buffer": 0, "byteOffset": col_off, "byteLength": bin_buf.len() - col_off, "target": 34962 }));
            let col_acc = accessors.len();
            accessors.push(json!({ "bufferView": col_bv, "componentType": 5126, "count": colors.len(), "type": "VEC3" }));

            pad4(&mut bin_buf, 0);
            let idx_off = bin_buf.len();
            for i in &indices {
                bin_buf.extend_from_slice(&i.to_le_bytes());
            }
            let idx_bv = buffer_views.len();
            buffer_views.push(json!({ "buffer": 0, "byteOffset": idx_off, "byteLength": bin_buf.len() - idx_off, "target": 34963 }));
            let idx_acc = accessors.len();
            accessors.push(json!({ "bufferView": idx_bv, "componentType": 5125, "count": indices.len(), "type": "SCALAR" }));

            let mut attrs = serde_json::Map::new();
            attrs.insert("POSITION".into(), json!(pos_acc));
            attrs.insert("NORMAL".into(), json!(nrm_acc));
            attrs.insert("COLOR_0".into(), json!(col_acc));

            if let Some(mode) = uv_mode {
                let uvs = compute_triangle_uvs(&positions, &normals, &indices, mode, 1);
                pad4(&mut bin_buf, 0);
                let uv_off = bin_buf.len();
                for uv in &uvs {
                    bin_buf.extend_from_slice(&uv[0].to_le_bytes());
                    bin_buf.extend_from_slice(&uv[1].to_le_bytes());
                }
                let uv_bv = buffer_views.len();
                buffer_views.push(json!({ "buffer": 0, "byteOffset": uv_off, "byteLength": bin_buf.len() - uv_off, "target": 34962 }));
                let uv_acc = accessors.len();
                accessors.push(json!({ "bufferView": uv_bv, "componentType": 5126, "count": uvs.len(), "type": "VEC2" }));
                attrs.insert("TEXCOORD_0".into(), json!(uv_acc));
            }

            primitives.push(json!({
                "attributes": attrs,
                "indices": idx_acc,
                "material": mat_idx
            }));
        }

        if !primitives.is_empty() {
            let mesh_idx = gltf_meshes.len();
            gltf_meshes.push(json!({ "name": def.name, "primitives": primitives }));
            def_to_gltf_mesh.insert(def.id, mesh_idx);
        }
    }

    let mut gltf_nodes = Vec::new();
    let mut root_indices = Vec::new();
    for inst in dag.instances() {
        let Some(def_id) = inst.part_def else {
            continue;
        };
        let Some(&mesh_idx) = def_to_gltf_mesh.get(&def_id) else {
            continue;
        };
        let m_gltf = c_mat * inst.world_transform * c_inv;
        let cols = m_gltf.to_cols_array();
        let node_idx = gltf_nodes.len();
        gltf_nodes.push(json!({
            "name": inst.instance_path,
            "mesh": mesh_idx,
            "matrix": cols
        }));
        root_indices.push(node_idx);
    }

    pad4(&mut bin_buf, 0);
    let gltf_json = json!({
        "asset": { "version": "2.0", "generator": "MechCore-RS v1.5.7 (Instanced DAG)" },
        "scene": 0,
        "scenes": [{ "name": asset_id, "nodes": root_indices }],
        "nodes": gltf_nodes,
        "meshes": gltf_meshes,
        "materials": materials,
        "buffers": [{ "byteLength": bin_buf.len() }],
        "bufferViews": buffer_views,
        "accessors": accessors
    });

    let mut json_bytes = serde_json::to_vec(&gltf_json).unwrap_or_default();
    pad4(&mut json_bytes, b' ');

    let bin_chunk_len = if bin_buf.is_empty() { 0 } else { 8 + bin_buf.len() };
    let total_len = 12 + 8 + json_bytes.len() + bin_chunk_len;
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    if !bin_buf.is_empty() {
        glb.extend_from_slice(&(bin_buf.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        glb.extend_from_slice(&bin_buf);
    }
    glb
}
