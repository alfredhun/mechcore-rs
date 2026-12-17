//! Zero-texture mesh and scene data structures (v1.5.7).
//!
//! Zero-Texture Mandate: This module intentionally contains NO UV (`TEXCOORD_0`)
//! fields or texture references. Procedural shading relies exclusively on
//! positions, normals, vertex colors (RGB), discrete vertex curvature, 1-byte
//! procedural `material_ids`, and GPU instances.

use crate::assembly::BomEntry;
use crate::inspect::PartBounds;
use glam::{Quat, Vec3};

/// Pure procedural mesh container with strictly zero UV coordinates.
#[derive(Debug, Clone, Default)]
pub struct Mesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub colors: Vec<[u8; 3]>,
    pub curvatures: Vec<f32>,
    /// 1-byte per-vertex procedural material ID (0=steel, 1=clearcoat, 2=glass, 3=rubber,
    /// 4=aluminum, 5=chrome, 6=carbon, 7=emissive_led).
    pub material_ids: Vec<u8>,
    pub indices: Vec<u32>,
}

impl Mesh {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(vertex_cap: usize, index_cap: usize) -> Self {
        Self {
            positions: Vec::with_capacity(vertex_cap),
            normals: Vec::with_capacity(vertex_cap),
            colors: Vec::with_capacity(vertex_cap),
            curvatures: Vec::with_capacity(vertex_cap),
            material_ids: Vec::with_capacity(vertex_cap),
            indices: Vec::with_capacity(index_cap),
        }
    }

    #[inline]
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    #[inline]
    pub fn index_count(&self) -> usize {
        self.indices.len()
    }

    #[inline]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    #[inline]
    pub fn push_vertex(&mut self, pos: [f32; 3], normal: [f32; 3], color: [u8; 3]) -> u32 {
        self.push_vertex_with_mat(pos, normal, color, 0)
    }

    #[inline]
    pub fn push_vertex_with_mat(
        &mut self,
        pos: [f32; 3],
        normal: [f32; 3],
        color: [u8; 3],
        material_id: u8,
    ) -> u32 {
        let idx = u32::try_from(self.positions.len())
            .expect("Mesh vertex count exceeds u32::MAX");
        self.positions.push(pos);
        self.normals.push(normal);
        self.colors.push(color);
        self.curvatures.push(0.0);
        self.material_ids.push(material_id);
        idx
    }

    /// Assigns a uniform procedural `material_id` to all vertices in this mesh.
    pub fn set_material_id(&mut self, material_id: u8) {
        self.material_ids.clear();
        self.material_ids.resize(self.positions.len(), material_id);
    }

    #[inline]
    pub fn push_triangle(&mut self, a: u32, b: u32, c: u32) {
        self.indices.push(a);
        self.indices.push(b);
        self.indices.push(c);
    }

    /// Pre-allocates vertex and index capacity to avoid repeated reallocations
    /// when assembling large scenes.
    pub fn reserve(&mut self, additional_verts: usize, additional_indices: usize) {
        self.positions.reserve(additional_verts);
        self.normals.reserve(additional_verts);
        self.colors.reserve(additional_verts);
        self.curvatures.reserve(additional_verts);
        self.material_ids.reserve(additional_verts);
        self.indices.reserve(additional_indices);
    }

    /// Appends another mesh into `self`, rebasing triangle indices.
    pub fn append(&mut self, other: &Mesh) {
        let orig_len = self.positions.len();
        let new_len = orig_len
            .checked_add(other.positions.len())
            .expect("Mesh::append vertex count overflow");
        assert!(
            new_len <= u32::MAX as usize,
            "Mesh::append exceeds u32::MAX vertices ({new_len})"
        );
        let base = orig_len as u32;

        // Normalize existing attribute buffers to match `orig_len` before extending
        self.normals.resize(orig_len, [0.0, 0.0, 1.0]);
        self.colors.resize(orig_len, [186, 192, 198]);
        self.curvatures.resize(orig_len, 0.0);
        self.material_ids.resize(orig_len, 0);

        self.positions.extend_from_slice(&other.positions);
        if other.normals.len() == other.positions.len() {
            self.normals.extend_from_slice(&other.normals);
        } else {
            self.normals.resize(new_len, [0.0, 0.0, 1.0]);
        }
        if other.colors.len() == other.positions.len() {
            self.colors.extend_from_slice(&other.colors);
        } else {
            self.colors.resize(new_len, [186, 192, 198]);
        }
        if other.curvatures.len() == other.positions.len() {
            self.curvatures.extend_from_slice(&other.curvatures);
        } else {
            self.curvatures.resize(new_len, 0.0);
        }
        if other.material_ids.len() == other.positions.len() {
            self.material_ids.extend_from_slice(&other.material_ids);
        } else {
            self.material_ids.resize(new_len, 0);
        }
        self.indices.reserve(other.indices.len());
        for &idx in &other.indices {
            let rebased = base
                .checked_add(idx)
                .expect("Mesh::append u32 index overflow");
            self.indices.push(rebased);
        }
    }

    /// Computes axis-aligned bounding box `[min, max]`, skipping non-finite coordinates.
    pub fn compute_aabb(&self) -> ([f32; 3], [f32; 3]) {
        if self.positions.is_empty() {
            return ([0.0; 3], [0.0; 3]);
        }
        let mut min_v = Vec3::splat(f32::INFINITY);
        let mut max_v = Vec3::splat(f32::NEG_INFINITY);
        let mut any_finite = false;
        for &p in &self.positions {
            let v = Vec3::from_array(p);
            if !v.is_finite() {
                continue;
            }
            min_v = min_v.min(v);
            max_v = max_v.max(v);
            any_finite = true;
        }
        if !any_finite {
            return ([0.0; 3], [0.0; 3]);
        }
        (min_v.to_array(), max_v.to_array())
    }
}

/// GPU instance transform referencing a prototype mesh by index.
#[derive(Debug, Clone)]
pub struct InstanceRecord {
    pub prototype_index: u8,
    pub position: [f32; 3],
    /// Normalized quaternion `[x, y, z, w]`.
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
    pub color: [u8; 3],
}

/// Submesh slice descriptor for an instanced prototype stored in the unified vertex buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrototypeSlice {
    pub vertex_offset: u32,
    pub vertex_count: u32,
    pub index_offset: u32,
    pub index_count: u32,
}

/// Fully compiled zero-texture 3D asset ready for `.mcb` packing, `.stl` export, or WASM buffers.
#[derive(Debug, Clone)]
pub struct CompiledScene {
    pub asset_id: String,
    pub material_preset: String,
    /// Static geometry + appended prototype geometry (indexed by `prototype_slices`).
    pub mesh: Mesh,
    pub static_index_count: u32,
    pub prototype_slices: Vec<PrototypeSlice>,
    pub instances: Vec<InstanceRecord>,
    /// Per-part spatial bounds recorded during compilation for `inspect_scene`.
    pub parts: Vec<PartBounds>,
    pub bom: Vec<BomEntry>,
}

impl CompiledScene {
    /// Computes global AABB encompassing both mesh vertices and all transformed instanced prototypes.
    pub fn compute_global_aabb(&self) -> ([f32; 3], [f32; 3]) {
        let (mut min_arr, mut max_arr) = self.mesh.compute_aabb();
        if self.mesh.positions.is_empty() && !self.instances.is_empty() {
            min_arr = [f32::INFINITY; 3];
            max_arr = [f32::NEG_INFINITY; 3];
        }
        let mut min_v = Vec3::from_array(min_arr);
        let mut max_v = Vec3::from_array(max_arr);

        let proto_aabbs: Vec<Option<(Vec3, Vec3)>> = self
            .prototype_slices
            .iter()
            .map(|slice| {
                let start = slice.vertex_offset as usize;
                let end = start
                    .saturating_add(slice.vertex_count as usize)
                    .min(self.mesh.positions.len());
                if start >= end {
                    return None;
                }
                let mut pmin = Vec3::splat(f32::INFINITY);
                let mut pmax = Vec3::splat(f32::NEG_INFINITY);
                let mut any = false;
                for &p in &self.mesh.positions[start..end] {
                    let v = Vec3::from_array(p);
                    if v.is_finite() {
                        pmin = pmin.min(v);
                        pmax = pmax.max(v);
                        any = true;
                    }
                }
                if any {
                    Some((pmin, pmax))
                } else {
                    None
                }
            })
            .collect();

        for inst in &self.instances {
            let p = Vec3::from_array(inst.position);
            let s = Vec3::from_array(inst.scale);
            if !p.is_finite() || !s.is_finite() {
                continue;
            }
            if let Some(Some((pmin, pmax))) = proto_aabbs.get(inst.prototype_index as usize) {
                let q = Quat::from_xyzw(
                    inst.rotation[0],
                    inst.rotation[1],
                    inst.rotation[2],
                    inst.rotation[3],
                );
                let q = if q.is_finite() && q.length_squared() > 1e-12 {
                    q.normalize()
                } else {
                    Quat::IDENTITY
                };
                for &cx in &[pmin.x, pmax.x] {
                    for &cy in &[pmin.y, pmax.y] {
                        for &cz in &[pmin.z, pmax.z] {
                            let corner = p + q * (Vec3::new(cx, cy, cz) * s);
                            if corner.is_finite() {
                                min_v = min_v.min(corner);
                                max_v = max_v.max(corner);
                            }
                        }
                    }
                }
            } else {
                min_v = min_v.min(p);
                max_v = max_v.max(p);
            }
        }
        if !min_v.is_finite() || !max_v.is_finite() {
            return ([0.0; 3], [0.0; 3]);
        }
        (min_v.to_array(), max_v.to_array())
    }
}
