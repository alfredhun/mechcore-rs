//! Pure-Rust Binary STL exporter for 3D printing and downstream CAD interoperability.
//!
//! Zero external crates; exports both static geometry and expanded GPU instances.

use crate::mesh::CompiledScene;
use glam::{Mat4, Quat, Vec3};

#[inline]
fn push_triangle_stl(buf: &mut Vec<u8>, p0: Vec3, p1: Vec3, p2: Vec3) {
    let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
    for v in [n, p0, p1, p2] {
        buf.extend_from_slice(&v.x.to_le_bytes());
        buf.extend_from_slice(&v.y.to_le_bytes());
        buf.extend_from_slice(&v.z.to_le_bytes());
    }
    buf.extend_from_slice(&0u16.to_le_bytes()); // attribute byte count
}

/// Serializes a `CompiledScene` into a standard Binary STL byte buffer.
pub fn export_binary_stl(scene: &CompiledScene) -> Vec<u8> {
    let static_end = (scene.static_index_count as usize).min(scene.mesh.indices.len());
    let static_tris = static_end / 3;

    let mut inst_tris = 0usize;
    for inst in &scene.instances {
        if let Some(slice) = scene.prototype_slices.get(inst.prototype_index as usize) {
            inst_tris += (slice.index_count as usize) / 3;
        }
    }

    let total_tris = static_tris + inst_tris;
    let mut buf = Vec::with_capacity(84 + total_tris * 50);

    // 80-byte STL header
    let mut header = [b' '; 80];
    let tag = format!("MechCore-RS v0.3 Binary STL | asset={} | uv=0", scene.asset_id);
    let tag_bytes = tag.as_bytes();
    let copy_len = tag_bytes.len().min(80);
    header[..copy_len].copy_from_slice(&tag_bytes[..copy_len]);
    buf.extend_from_slice(&header);
    buf.extend_from_slice(&(total_tris as u32).to_le_bytes());

    // Static triangles
    for tri in scene.mesh.indices[..static_end].chunks_exact(3) {
        let p0 = Vec3::from_array(scene.mesh.positions[tri[0] as usize]);
        let p1 = Vec3::from_array(scene.mesh.positions[tri[1] as usize]);
        let p2 = Vec3::from_array(scene.mesh.positions[tri[2] as usize]);
        push_triangle_stl(&mut buf, p0, p1, p2);
    }

    // Expanded GPU instances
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
        let i_start = slice.index_offset as usize;
        let i_end = (i_start + slice.index_count as usize).min(scene.mesh.indices.len());
        for tri in scene.mesh.indices[i_start..i_end].chunks_exact(3) {
            let p0 = mat.transform_point3(Vec3::from_array(scene.mesh.positions[tri[0] as usize]));
            let p1 = mat.transform_point3(Vec3::from_array(scene.mesh.positions[tri[1] as usize]));
            let p2 = mat.transform_point3(Vec3::from_array(scene.mesh.positions[tri[2] as usize]));
            push_triangle_stl(&mut buf, p0, p1, p2);
        }
    }

    buf
}
