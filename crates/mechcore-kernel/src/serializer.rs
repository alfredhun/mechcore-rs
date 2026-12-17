//! Ultra-compact zero-texture binary format (`.mcb` / `MCB1`).
//!
//! Binary layout (little-endian):
//! - Header (48 bytes):
//!   - `magic`: `[u8; 4]` = `b"MCB1"`
//!   - `version`: `u16` = `1`
//!   - `flags`: `u16` (bit 0: `FLAG_INDEX_U16`, bit 1: `FLAG_HAS_PROTOTYPES`, bit 15: `FLAG_HAS_UV` ALWAYS 0)
//!   - `vertex_count`: `u32`
//!   - `index_count`: `u32`
//!   - `instance_count`: `u32`
//!   - `prototype_count`: `u32`
//!   - `aabb_min`: `[f32; 3]`
//!   - `aabb_max`: `[f32; 3]`
//! - Prototype Slice Table (`prototype_count * 16` bytes):
//!   - `vertex_offset: u32`, `vertex_count: u32`, `index_offset: u32`, `index_count: u32`
//! - Quantized Vertex Positions (`vertex_count * 6` bytes): `[i16; 3]` normalized to AABB
//! - Octahedral Normals (`vertex_count * 2` bytes): `[i8; 2]`
//! - Quantized Curvatures (`vertex_count * 1` byte): `u8`
//! - Vertex RGB Colors (`vertex_count * 3` bytes): `[u8; 3]`
//! - Triangle Indices (`index_count * 2` bytes if `FLAG_INDEX_U16`, else `index_count * 4` bytes)
//! - GPU Instances (`instance_count * 20` bytes):
//!   - `position`: `[i16; 3]` (6 bytes, quantized to global AABB)
//!   - `rotation`: `[i8; 4]` (4 bytes, unit quaternion scaled by 127)
//!   - `scale`: `[u16; 3]` (6 bytes, fixed-point `scale * 1024`)
//!   - `color`: `[u8; 3]` (3 bytes)
//!   - `prototype_index`: `u8` (1 byte)
//!
//! Zero-Texture Mandate: No UV coordinates (`TEXCOORD_0`) are ever written or permitted.

use crate::mesh::{CompiledScene, InstanceRecord, Mesh, PrototypeSlice};
use glam::{Quat, Vec3};

pub const MCB_MAGIC: [u8; 4] = *b"MCB1";
pub const MCB_VERSION: u16 = 1;
pub const MCB_HEADER_SIZE: usize = 48;

pub const FLAG_INDEX_U16: u16 = 1 << 0;
pub const FLAG_HAS_PROTOTYPES: u16 = 1 << 1;
pub const FLAG_HAS_MATERIAL_ID: u16 = 1 << 2;
/// Reserved UV bit — strictly forbidden by Zero-Texture Mandate.
pub const FLAG_HAS_UV: u16 = 1 << 15;

/// Parsed `.mcb` binary header metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct McbHeader {
    pub magic: [u8; 4],
    pub version: u16,
    pub flags: u16,
    pub vertex_count: u32,
    pub index_count: u32,
    pub instance_count: u32,
    pub prototype_count: u32,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
}

impl McbHeader {
    #[inline]
    pub fn has_uv(&self) -> bool {
        (self.flags & FLAG_HAS_UV) != 0
    }

    #[inline]
    pub fn uses_u16_indices(&self) -> bool {
        (self.flags & FLAG_INDEX_U16) != 0
    }
}

/// Quantizes a world-space coordinate into `[-32767, 32767]` relative to `[min_v, max_v]`.
#[inline]
pub fn quantize_pos_i16(pos: [f32; 3], min_v: [f32; 3], max_v: [f32; 3]) -> [i16; 3] {
    let mut out = [0i16; 3];
    for k in 0..3 {
        let span = max_v[k] - min_v[k];
        if span.abs() < 1e-6 {
            out[k] = 0;
        } else {
            let norm = ((pos[k] - min_v[k]) / span).clamp(0.0, 1.0);
            let signed = (norm * 2.0 - 1.0) * 32767.0;
            out[k] = signed.round().clamp(-32767.0, 32767.0) as i16;
        }
    }
    out
}

/// Dequantizes an `[i16; 3]` position back to world-space `[f32; 3]`.
#[inline]
pub fn dequantize_pos_i16(q: [i16; 3], min_v: [f32; 3], max_v: [f32; 3]) -> [f32; 3] {
    let mut out = [0.0f32; 3];
    for k in 0..3 {
        let span = max_v[k] - min_v[k];
        let norm = ((q[k] as f32) / 32767.0) * 0.5 + 0.5;
        out[k] = min_v[k] + norm * span;
    }
    out
}

/// Octahedral normal compression: maps a unit 3D normal into `[i8; 2]` (2 bytes/vertex).
#[inline]
pub fn encode_octahedral_normal(n: [f32; 3]) -> [i8; 2] {
    let v = Vec3::from_array(n).normalize_or_zero();
    let l1 = v.x.abs() + v.y.abs() + v.z.abs();
    if l1 < 1e-6 {
        return [0, 0];
    }
    let mut ox = v.x / l1;
    let mut oy = v.y / l1;
    if v.z < 0.0 {
        let old_x = ox;
        let old_y = oy;
        ox = (1.0 - old_y.abs()) * if old_x >= 0.0 { 1.0 } else { -1.0 };
        oy = (1.0 - old_x.abs()) * if old_y >= 0.0 { 1.0 } else { -1.0 };
    }
    [
        (ox * 127.0).round().clamp(-127.0, 127.0) as i8,
        (oy * 127.0).round().clamp(-127.0, 127.0) as i8,
    ]
}

/// Octahedral normal decompression: reconstructs a unit 3D normal from `[i8; 2]`.
#[inline]
pub fn decode_octahedral_normal(oct: [i8; 2]) -> [f32; 3] {
    let mut x = (oct[0] as f32) / 127.0;
    let mut y = (oct[1] as f32) / 127.0;
    let z = 1.0 - x.abs() - y.abs();
    if z < 0.0 {
        let old_x = x;
        let old_y = y;
        x = (1.0 - old_y.abs()) * if old_x >= 0.0 { 1.0 } else { -1.0 };
        y = (1.0 - old_x.abs()) * if old_y >= 0.0 { 1.0 } else { -1.0 };
    }
    Vec3::new(x, y, z).normalize_or_zero().to_array()
}

/// Returns the exact byte length that `serialize_mcb(scene)` produces, in O(1) without allocating.
pub fn serialized_mcb_size(scene: &CompiledScene) -> usize {
    let v_count = scene.mesh.vertex_count();
    let i_count = scene.mesh.index_count();
    let inst_count = scene.instances.len();
    let proto_count = scene.prototype_slices.len();
    let use_u16 = v_count <= u16::MAX as usize;
    let has_mat = scene.mesh.material_ids.len() == v_count
        && scene.mesh.material_ids.iter().any(|&m| m != 0);
    let idx_bytes = if use_u16 { i_count * 2 } else { i_count * 4 };
    MCB_HEADER_SIZE
        + proto_count * 16
        + v_count * 12
        + if has_mat { v_count } else { 0 }
        + idx_bytes
        + inst_count * 20
}

/// Packs a `CompiledScene` into the ultra-compact `.mcb` (`MCB1`) binary stream.
pub fn serialize_mcb(scene: &CompiledScene) -> Vec<u8> {
    let v_count = scene.mesh.vertex_count();
    let i_count = scene.mesh.index_count();
    let inst_count = scene.instances.len();
    let proto_count = scene.prototype_slices.len();

    let use_u16 = v_count <= u16::MAX as usize;
    let mut flags: u16 = 0;
    if use_u16 {
        flags |= FLAG_INDEX_U16;
    }
    if proto_count > 0 {
        flags |= FLAG_HAS_PROTOTYPES;
    }
    let has_mat = scene.mesh.material_ids.len() == v_count && scene.mesh.material_ids.iter().any(|&m| m != 0);
    if has_mat {
        flags |= FLAG_HAS_MATERIAL_ID;
    }

    // Zero-Texture Mandate hard assertion: UV flag must never be set.
    assert_eq!(
        flags & FLAG_HAS_UV,
        0,
        "Zero-Texture Mandate violation: UV data is strictly prohibited in .mcb format"
    );

    let (aabb_min, aabb_max) = scene.compute_global_aabb();
    let total_size = serialized_mcb_size(scene);

    let mut buf = Vec::with_capacity(total_size);

    // Header (48 bytes)
    buf.extend_from_slice(&MCB_MAGIC);
    buf.extend_from_slice(&MCB_VERSION.to_le_bytes());
    buf.extend_from_slice(&flags.to_le_bytes());
    buf.extend_from_slice(&(v_count as u32).to_le_bytes());
    buf.extend_from_slice(&(i_count as u32).to_le_bytes());
    buf.extend_from_slice(&(inst_count as u32).to_le_bytes());
    buf.extend_from_slice(&(proto_count as u32).to_le_bytes());
    for v in aabb_min {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for v in aabb_max {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    // Prototype slices
    for slice in &scene.prototype_slices {
        buf.extend_from_slice(&slice.vertex_offset.to_le_bytes());
        buf.extend_from_slice(&slice.vertex_count.to_le_bytes());
        buf.extend_from_slice(&slice.index_offset.to_le_bytes());
        buf.extend_from_slice(&slice.index_count.to_le_bytes());
    }

    // 1. Quantized i16 positions
    for &p in &scene.mesh.positions {
        let q = quantize_pos_i16(p, aabb_min, aabb_max);
        for c in q {
            buf.extend_from_slice(&c.to_le_bytes());
        }
    }

    // 2. Octahedral [i8; 2] normals (guarded against mismatched normals length)
    for i in 0..v_count {
        let n = scene.mesh.normals.get(i).copied().unwrap_or([0.0, 0.0, 1.0]);
        let oct = encode_octahedral_normal(n);
        buf.push(oct[0] as u8);
        buf.push(oct[1] as u8);
    }

    // 3. Quantized u8 curvatures
    for i in 0..v_count {
        let c = scene.mesh.curvatures.get(i).copied().unwrap_or(0.0);
        buf.push((c.clamp(0.0, 1.0) * 255.0).round() as u8);
    }

    // 4. Vertex RGB colors (guarded against mismatched colors length)
    for i in 0..v_count {
        let rgb = scene.mesh.colors.get(i).copied().unwrap_or([186, 192, 198]);
        buf.extend_from_slice(&rgb);
    }

    // 4b. Optional 1-byte per-vertex procedural material IDs
    if has_mat {
        buf.extend_from_slice(&scene.mesh.material_ids);
    }

    // 5. Indices (u16 or u32)
    if use_u16 {
        for &idx in &scene.mesh.indices {
            buf.extend_from_slice(&(idx as u16).to_le_bytes());
        }
    } else {
        for &idx in &scene.mesh.indices {
            buf.extend_from_slice(&idx.to_le_bytes());
        }
    }

    // 6. Compact GPU instances (20 bytes each)
    for inst in &scene.instances {
        let qpos = quantize_pos_i16(inst.position, aabb_min, aabb_max);
        for c in qpos {
            buf.extend_from_slice(&c.to_le_bytes());
        }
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
        for c in q.to_array() {
            buf.push((c * 127.0).round().clamp(-127.0, 127.0) as i8 as u8);
        }
        for s in inst.scale {
            let fixed = (s.clamp(0.0, 63.999) * 1024.0).round() as u16;
            buf.extend_from_slice(&fixed.to_le_bytes());
        }
        buf.extend_from_slice(&inst.color);
        buf.push(inst.prototype_index);
    }

    buf
}

fn read_u16(bytes: &[u8], off: &mut usize) -> Result<u16, String> {
    let end = *off + 2;
    let slice = bytes.get(*off..end).ok_or("unexpected EOF reading u16")?;
    *off = end;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_i16(bytes: &[u8], off: &mut usize) -> Result<i16, String> {
    let end = *off + 2;
    let slice = bytes.get(*off..end).ok_or("unexpected EOF reading i16")?;
    *off = end;
    Ok(i16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32(bytes: &[u8], off: &mut usize) -> Result<u32, String> {
    let end = *off + 4;
    let slice = bytes.get(*off..end).ok_or("unexpected EOF reading u32")?;
    *off = end;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_f32(bytes: &[u8], off: &mut usize) -> Result<f32, String> {
    let end = *off + 4;
    let slice = bytes.get(*off..end).ok_or("unexpected EOF reading f32")?;
    *off = end;
    Ok(f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Parses and validates the 48-byte `.mcb` header.
pub fn deserialize_mcb_header(bytes: &[u8]) -> Result<McbHeader, String> {
    if bytes.len() < MCB_HEADER_SIZE {
        return Err(format!("MCB buffer too short: {} bytes", bytes.len()));
    }
    let magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
    if magic != MCB_MAGIC {
        return Err(format!("Invalid MCB magic: {:?}", magic));
    }
    let mut off = 4;
    let version = read_u16(bytes, &mut off)?;
    if version != MCB_VERSION {
        return Err(format!(
            "Unsupported MCB version: {} (expected {})",
            version, MCB_VERSION
        ));
    }
    let flags = read_u16(bytes, &mut off)?;
    if (flags & FLAG_HAS_UV) != 0 {
        return Err("Zero-Texture Mandate violation: MCB header declares UV channel".to_string());
    }
    let vertex_count = read_u32(bytes, &mut off)?;
    let index_count = read_u32(bytes, &mut off)?;
    let instance_count = read_u32(bytes, &mut off)?;
    let prototype_count = read_u32(bytes, &mut off)?;
    let aabb_min = [
        read_f32(bytes, &mut off)?,
        read_f32(bytes, &mut off)?,
        read_f32(bytes, &mut off)?,
    ];
    let aabb_max = [
        read_f32(bytes, &mut off)?,
        read_f32(bytes, &mut off)?,
        read_f32(bytes, &mut off)?,
    ];
    Ok(McbHeader {
        magic,
        version,
        flags,
        vertex_count,
        index_count,
        instance_count,
        prototype_count,
        aabb_min,
        aabb_max,
    })
}

/// Full `.mcb` binary decoder for verification and host/WASM consumption.
pub fn deserialize_mcb(bytes: &[u8]) -> Result<(McbHeader, CompiledScene), String> {
    let header = deserialize_mcb_header(bytes)?;
    let proto_count = header.prototype_count as usize;
    let v_count = header.vertex_count as usize;
    let i_count = header.index_count as usize;
    let inst_count = header.instance_count as usize;

    // Validate exact payload byte length before any Vec::with_capacity to prevent OOM DoS.
    let has_mat = (header.flags & FLAG_HAS_MATERIAL_ID) != 0;
    let bytes_per_vertex: usize = if has_mat { 13 } else { 12 };
    let bytes_per_index: usize = if header.uses_u16_indices() { 2 } else { 4 };
    let expected_bytes = MCB_HEADER_SIZE
        .checked_add(
            proto_count
                .checked_mul(16)
                .ok_or_else(|| "MCB prototype_count size overflow".to_string())?,
        )
        .and_then(|n| n.checked_add(v_count.checked_mul(bytes_per_vertex)?))
        .and_then(|n| n.checked_add(i_count.checked_mul(bytes_per_index)?))
        .and_then(|n| n.checked_add(inst_count.checked_mul(20)?))
        .ok_or_else(|| "MCB payload size calculation overflow".to_string())?;

    if bytes.len() < expected_bytes {
        return Err(format!(
            "MCB buffer truncated: got {} bytes, expected at least {} bytes",
            bytes.len(),
            expected_bytes
        ));
    }

    let mut off = MCB_HEADER_SIZE;

    let mut prototype_slices = Vec::with_capacity(proto_count);
    for _ in 0..proto_count {
        prototype_slices.push(PrototypeSlice {
            vertex_offset: read_u32(bytes, &mut off)?,
            vertex_count: read_u32(bytes, &mut off)?,
            index_offset: read_u32(bytes, &mut off)?,
            index_count: read_u32(bytes, &mut off)?,
        });
    }

    let mut mesh = Mesh::with_capacity(v_count, i_count);

    for _ in 0..v_count {
        let q = [
            read_i16(bytes, &mut off)?,
            read_i16(bytes, &mut off)?,
            read_i16(bytes, &mut off)?,
        ];
        mesh.positions
            .push(dequantize_pos_i16(q, header.aabb_min, header.aabb_max));
    }

    for _ in 0..v_count {
        let b0 = *bytes.get(off).ok_or("EOF reading oct normal")? as i8;
        let b1 = *bytes.get(off + 1).ok_or("EOF reading oct normal")? as i8;
        off += 2;
        mesh.normals.push(decode_octahedral_normal([b0, b1]));
    }

    for _ in 0..v_count {
        let c = *bytes.get(off).ok_or("EOF reading curvature")?;
        off += 1;
        mesh.curvatures.push((c as f32) / 255.0);
    }

    for _ in 0..v_count {
        let slice = bytes.get(off..off + 3).ok_or("EOF reading rgb")?;
        off += 3;
        mesh.colors.push([slice[0], slice[1], slice[2]]);
    }

    if has_mat {
        let slice = bytes.get(off..off + v_count).ok_or("EOF reading material_ids")?;
        off += v_count;
        mesh.material_ids.extend_from_slice(slice);
    } else {
        mesh.material_ids.resize(v_count, 0);
    }

    if header.uses_u16_indices() {
        for _ in 0..i_count {
            mesh.indices.push(read_u16(bytes, &mut off)? as u32);
        }
    } else {
        for _ in 0..i_count {
            mesh.indices.push(read_u32(bytes, &mut off)?);
        }
    }

    let mut instances = Vec::with_capacity(inst_count);
    for _ in 0..inst_count {
        let qpos = [
            read_i16(bytes, &mut off)?,
            read_i16(bytes, &mut off)?,
            read_i16(bytes, &mut off)?,
        ];
        let position = dequantize_pos_i16(qpos, header.aabb_min, header.aabb_max);
        let q_bytes = bytes.get(off..off + 4).ok_or("EOF reading quat")?;
        off += 4;
        let raw_q = Quat::from_xyzw(
            (q_bytes[0] as i8 as f32) / 127.0,
            (q_bytes[1] as i8 as f32) / 127.0,
            (q_bytes[2] as i8 as f32) / 127.0,
            (q_bytes[3] as i8 as f32) / 127.0,
        );
        let rot = (if raw_q.length_squared() > 1e-8 {
            raw_q.normalize()
        } else {
            Quat::IDENTITY
        })
        .to_array();
        let scale = [
            (read_u16(bytes, &mut off)? as f32) / 1024.0,
            (read_u16(bytes, &mut off)? as f32) / 1024.0,
            (read_u16(bytes, &mut off)? as f32) / 1024.0,
        ];
        let col = bytes.get(off..off + 3).ok_or("EOF reading instance color")?;
        off += 3;
        let prototype_index = *bytes.get(off).ok_or("EOF reading prototype index")?;
        off += 1;

        instances.push(InstanceRecord {
            prototype_index,
            position,
            rotation: rot,
            scale,
            color: [col[0], col[1], col[2]],
        });
    }

    let static_index_count = prototype_slices
        .iter()
        .map(|s| s.index_offset)
        .min()
        .unwrap_or(header.index_count)
        .min(header.index_count);

    let scene = CompiledScene {
        asset_id: String::new(),
        material_preset: String::new(),
        mesh,
        static_index_count,
        prototype_slices,
        instances,
        parts: Vec::new(),
        bom: Vec::new(),
    };
    Ok((header, scene))
}
