//! Pure-Rust bidirectional industrial file I/O (v0.7):
//! - **Export `.glb` (glTF 2.0 Binary)**: Multi-material zero-UV PBR glTF 2.0 export
//!   (Clearcoat, Glass, Rubber, Chrome, Aluminum, Steel, Carbon, Emissive LED) readable
//!   by Windows 3D Viewer, Blender, Three.js, PowerPoint, and WebGPU — strictly 0 UV.
//! - **Import `.stl` (Binary & ASCII) and `.obj`**: Loads external standard parts into
//!   MechCore-RS's zero-texture `Mesh` (stripping any `vt` UVs per Zero-Texture Mandate)
//!   so imported parts participate in `attach_on`, `Boolean`, `Mirror`, `Assembly`, and `inspect`.

use crate::mesh::{CompiledScene, Mesh};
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

fn pad4(buf: &mut Vec<u8>, pad_byte: u8) {
    while buf.len() % 4 != 0 {
        buf.push(pad_byte);
    }
}

/// Exports a `CompiledScene` to a spec-compliant glTF 2.0 Binary (`.glb`) with multi-material
/// PBR attributes and strictly zero `TEXCOORD_0` UV channels.
/// Converts Z-up mm -> glTF standard Y-up meters (`[x, z, -y] * 0.001`).
pub fn export_glb(scene: &CompiledScene) -> Vec<u8> {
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
        let mid = scene.mesh.material_ids.get(i0).copied().unwrap_or(0);
        let entry = buckets.entry(mid).or_default();
        let base = entry.0.len() as u32;
        for idx in [i0, i1, i2] {
            entry.0.push(to_gltf_pos(scene.mesh.positions[idx]));
            entry.1.push(to_gltf_nrm(scene.mesh.normals[idx]));
            let c = scene.mesh.colors[idx];
            entry.2.push([c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0]);
        }
        entry.3.extend_from_slice(&[base, base + 1, base + 2]);
    }

    // Also expand GPU instances into bucket mat_id=3 (matte) if present
    for inst in &scene.instances {
        let Some(slice) = scene.prototype_slices.get(inst.prototype_index as usize) else {
            continue;
        };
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
        let col = [
            inst.color[0] as f32 / 255.0,
            inst.color[1] as f32 / 255.0,
            inst.color[2] as f32 / 255.0,
        ];
        let entry = buckets.entry(3).or_default();
        let i_start = slice.index_offset as usize;
        let i_end = (i_start + slice.index_count as usize).min(scene.mesh.indices.len());
        for tri in scene.mesh.indices[i_start..i_end].chunks_exact(3) {
            let base = entry.0.len() as u32;
            for &vi in tri {
                let idx = vi as usize;
                let wp = mat.transform_point3(Vec3::from_array(scene.mesh.positions[idx]));
                let wn = (q * Vec3::from_array(scene.mesh.normals[idx])).normalize_or_zero();
                entry.0.push(to_gltf_pos(wp.to_array()));
                entry.1.push(to_gltf_nrm(wn.to_array()));
                entry.2.push(col);
            }
            entry.3.extend_from_slice(&[base, base + 1, base + 2]);
        }
    }

    let mut bin_buf: Vec<u8> = Vec::new();
    let mut buffer_views = Vec::new();
    let mut accessors = Vec::new();
    let mut materials = Vec::new();
    let mut primitives = Vec::new();

    for (mat_idx, (mat_id, (positions, normals, colors, indices))) in buckets.into_iter().enumerate() {
        if positions.is_empty() || indices.is_empty() {
            continue;
        }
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

        // 3. COLOR_0 (RGB f32 — zero UV!)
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

        primitives.push(json!({
            "attributes": {
                "POSITION": pos_acc,
                "NORMAL": nrm_acc,
                "COLOR_0": col_acc
            },
            "indices": idx_acc,
            "material": mat_idx
        }));
    }

    pad4(&mut bin_buf, 0);
    let gltf_json = json!({
        "asset": { "version": "2.0", "generator": "MechCore-RS v0.7 (Zero-Texture)" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "name": scene.asset_id, "mesh": 0 }],
        "meshes": [{ "name": scene.asset_id, "primitives": primitives }],
        "materials": materials,
        "buffers": [{ "byteLength": bin_buf.len() }],
        "bufferViews": buffer_views,
        "accessors": accessors
    });

    let mut json_bytes = serde_json::to_vec(&gltf_json).unwrap_or_default();
    pad4(&mut json_bytes, b' ');

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin_buf.len();
    let mut glb = Vec::with_capacity(total_len);
    // GLB Header
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    // Chunk 0: JSON
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes()); // "JSON"
    glb.extend_from_slice(&json_bytes);
    // Chunk 1: BIN
    glb.extend_from_slice(&(bin_buf.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes()); // "BIN\0"
    glb.extend_from_slice(&bin_buf);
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
        if 84 + tri_count * 50 == bytes.len() {
            let mut mesh = Mesh::with_capacity(tri_count * 3, tri_count * 3);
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
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("vertex ") {
            let nums: Vec<f32> = rest
                .split_whitespace()
                .filter_map(|s| s.parse::<f32>().ok())
                .collect();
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
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("v ") {
            let nums: Vec<f32> = rest
                .split_whitespace()
                .filter_map(|s| s.parse::<f32>().ok())
                .collect();
            if nums.len() >= 3 {
                raw_pos.push([
                    nums[0] * scale[0] + center_offset[0],
                    nums[1] * scale[1] + center_offset[1],
                    nums[2] * scale[2] + center_offset[2],
                ]);
            }
        } else if let Some(rest) = trimmed.strip_prefix("f ") {
            // Parse face vertex indices (ignoring any `/vt/vn` UV indices per Zero-Texture Mandate)
            let mut face_idx: Vec<usize> = Vec::new();
            for tok in rest.split_whitespace() {
                if let Some(first) = tok.split('/').next() {
                    if let Ok(raw_i) = first.parse::<isize>() {
                        let resolved = if raw_i > 0 {
                            (raw_i - 1) as usize
                        } else {
                            (raw_pos.len() as isize + raw_i).max(0) as usize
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
