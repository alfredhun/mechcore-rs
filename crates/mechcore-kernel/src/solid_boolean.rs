//! Bridge hard-edged, attribute-split meshes to closed-solid `Manifold` booleans
//! using native `f64` (`MeshGL64`) double precision throughout — eliminating `f32`
//! coordinate truncation and tolerance floors — with persistent `CachedSolid` handles
//! and unified `batch_boolean` support across chained Boolean feature trees.

use crate::{geo_kernel::GeoMesh, schema::BooleanKind};
use glam::DVec3;
use manifold_rust::{
    manifold::Manifold,
    types::{BooleanEngine, Error, MeshGL64, OpType},
};

const STRIDE: usize = 10; // XYZ, normal, RGB, material (all in f64)

/// Persistent in-memory `f64` `Manifold` handle cached across chained `FeatureOp::Boolean` steps
/// so intermediate solids never pay `MeshGL64` packing + `gl.merge()` round-trip overhead.
pub(crate) struct CachedSolid(Manifold);

impl CachedSolid {
    pub(crate) fn from_geo(mesh: &GeoMesh) -> Option<Self> {
        import_geo(mesh).map(Self)
    }

    // Only cache a handle whose geometry matches the mesh returned to callers.
    pub(crate) fn boolean(
        &self,
        other: &Self,
        op: BooleanKind,
        retried: &mut bool,
    ) -> Option<(Option<Self>, GeoMesh)> {
        let mut contact: Option<GeoMesh> = None;
        for engine in [BooleanEngine::Auto, BooleanEngine::Robust] {
            if matches!(engine, BooleanEngine::Robust) {
                *retried = true;
            }
            let solid = self.0.boolean_with_engine(&other.0, to_op_type(op), engine);
            if let Some((geo, modified, pinched)) = export_geo_ref(&solid) {
                if pinched {
                    // A tangency can leave several sheets sharing an exact
                    // edge. Keep it only if both engines agree on the volume.
                    // Never cache it or claim a two-manifold in strict mode.
                    if let Some(prev) = contact.as_ref() {
                        let v = prev.signed_volume();
                        if v > 0. && (v - geo.signed_volume()).abs() <= v * 1e-9 {
                            return Some((None, geo));
                        }
                    }
                    contact = Some(geo);
                    continue;
                }
                return Some(((!modified).then_some(Self(solid)), geo));
            }
        }
        None
    }

    /// Unifies a slice of solids via `Manifold::batch_boolean(..., OpType::Add)` so
    /// multi-hole arrays and consecutive cuts pay only a single boolean pass against the target.
    pub(crate) fn batch_union(solids: &[&Self]) -> Option<Self> {
        if solids.is_empty() {
            return None;
        }
        if solids.len() == 1 {
            return Some(Self(solids[0].0.clone()));
        }
        let cloned: Vec<Manifold> = solids.iter().map(|s| s.0.clone()).collect();
        let unified = Manifold::batch_boolean(&cloned, OpType::Add);
        (unified.status() == Error::NoError && !unified.is_empty()).then_some(Self(unified))
    }
}

#[inline]
fn to_op_type(op: BooleanKind) -> OpType {
    match op {
        BooleanKind::Union => OpType::Add,
        BooleanKind::Subtract => OpType::Subtract,
        BooleanKind::Intersect => OpType::Intersect,
    }
}

fn import_geo(mesh: &GeoMesh) -> Option<Manifold> {
    if mesh.indices.len() % 3 != 0
        || mesh
            .indices
            .iter()
            .any(|&i| i as usize >= mesh.positions.len())
        || mesh.positions.iter().flatten().any(|v| !v.is_finite())
    {
        return None;
    }
    let mut gl = MeshGL64 {
        num_prop: STRIDE as u64,
        vert_properties: Vec::with_capacity(STRIDE * mesh.vertex_count()),
        tri_verts: mesh.indices.iter().map(|&i| i as u64).collect(),
        ..Default::default()
    };
    for (i, p) in mesh.positions.iter().enumerate() {
        let n = mesh.normals.get(i).copied().unwrap_or([0.0, 0.0, 1.0]);
        let rgb = mesh.colors.get(i).copied().unwrap_or([186, 192, 198]);
        gl.vert_properties.push(p[0]);
        gl.vert_properties.push(p[1]);
        gl.vert_properties.push(p[2]);
        let nv = DVec3::from_array(n).normalize_or_zero();
        gl.vert_properties.push(nv.x);
        gl.vert_properties.push(nv.y);
        gl.vert_properties.push(nv.z);
        gl.vert_properties.extend(rgb.map(f64::from));
        gl.vert_properties
            .push(f64::from(mesh.material_ids.get(i).copied().unwrap_or(0)));
    }
    // A closed indexed mesh needs no boundary search. Bind hard-edge
    // attribute splits with identical coordinates in a single linear pass.
    let mut ids = std::collections::HashMap::with_capacity(mesh.vertex_count());
    for (i, p) in mesh.positions.iter().enumerate() {
        let key = p.map(|x| (x + 0.).to_bits());
        let id = *ids.entry(key).or_insert(i as u64);
        if id != i as u64 {
            gl.merge_from_vert.push(i as u64);
            gl.merge_to_vert.push(id);
        }
    }
    let mut solid = Manifold::from_mesh_gl64(&gl);
    if solid.status() != Error::NoError {
        gl.merge_from_vert.clear();
        gl.merge_to_vert.clear();
        // Rounded primitives may have independently sampled f32 seams.
        // Apply the old single-precision weld radius only to f32 inputs
        // that failed exact import. Preserve native f64 coordinates.
        if mesh
            .positions
            .iter()
            .flatten()
            .all(|&x| (x as f32) as f64 == x)
        {
            let scale = mesh
                .positions
                .iter()
                .flatten()
                .fold(0.0_f64, |s, x| s.max(x.abs()));
            gl.tolerance = scale * f32::EPSILON as f64;
        }
        gl.merge();
        solid = Manifold::from_mesh_gl64_robust(&gl);
    }
    (solid.status() == Error::NoError && !solid.is_empty()).then_some(solid)
}

// Verify a closed oriented boundary with edge contact. A near miss, a
// geometric crack, a winding conflict, or any new f32 coincidence fails.
fn balanced_contact(mesh: &GeoMesh) -> bool {
    use std::collections::HashMap;
    let mut positions = HashMap::new();
    let mut ids = Vec::with_capacity(mesh.positions.len());
    for &p in &mesh.positions {
        let key = p.map(|v| ((v as f32) + 0.).to_bits());
        let (q, id) = *positions.entry(key).or_insert((p, ids.len() as u32));
        if p != q {
            return false;
        }
        ids.push(id);
    }
    let mut counts: HashMap<(u32, u32), [usize; 2]> = HashMap::new();
    for t in mesh.indices.chunks_exact(3) {
        let [a, b, c] = [t[0], t[1], t[2]].map(|i| ids[i as usize]);
        for (u, v) in [(a, b), (b, c), (c, a)] {
            counts.entry((u.min(v), u.max(v))).or_default()[usize::from(u > v)] += 1;
        }
    }
    counts.values().any(|&v| v == [2, 2])
        && counts.values().all(|&v| matches!(v, [1, 1] | [2, 2]))
        && mesh.rounding_preserves_faces()
}

fn export_geo_ref(solid: &Manifold) -> Option<(GeoMesh, bool, bool)> {
    if solid.status() != Error::NoError {
        return None;
    }
    if solid.is_empty() {
        return Some((GeoMesh::new(), false, false));
    }
    let gl = solid.get_mesh_gl64(0);
    if gl.num_prop as usize != STRIDE
        || gl.vert_properties.iter().any(|x| !x.is_finite())
        || gl.num_vert() > u32::MAX as usize
    {
        return None;
    }
    let mut mesh = GeoMesh::with_capacity(gl.num_vert(), gl.tri_verts.len());
    mesh.indices.reserve(gl.tri_verts.len());
    for &idx in &gl.tri_verts {
        mesh.indices.push(u32::try_from(idx).ok()?);
    }
    for v in gl.vert_properties.chunks_exact(STRIDE) {
        mesh.push_vertex_with_mat(
            [v[0], v[1], v[2]],
            [v[3], v[4], v[5]],
            [v[6], v[7], v[8]].map(|x| x.round().clamp(0.0, 255.0) as u8),
            v[9].round().clamp(0.0, 255.0) as u8,
        );
    }
    // Preserve valid small features. Only attempt a local repair after
    // a failed double-precision or actual f32 output check.
    let audit = mesh.audit_topology();
    let pinched = audit.non_manifold_edges > 0
        && audit.degenerate_triangles == 0
        && audit.boundary_edges == 0
        && balanced_contact(&mesh);
    let modified = !pinched && (!audit.is_watertight || !mesh.renderable());
    if modified {
        let volume = mesh.signed_volume();
        if mesh.cleanup_micro_slivers() == 0
            || !mesh.audit_topology().is_watertight
            || !mesh.renderable()
            || (mesh.signed_volume() - volume).abs() > volume.abs() * 1e-6
        {
            return None;
        }
    }
    for face in mesh.indices.chunks_exact(3) {
        let [i, j, k] = [face[0], face[1], face[2]].map(|id| id as usize);
        let [a, b, c] = [i, j, k].map(|id| DVec3::from_array(mesh.positions[id]));
        let n = (b - a).cross(c - a);
        for id in [i, j, k] {
            let normal = DVec3::from_array(mesh.normals[id]);
            if normal.length_squared() < 1e-20 {
                mesh.normals[id] = n.normalize_or_zero().to_array();
            } else if normal.dot(n) < 0.0 {
                mesh.normals[id] = (-normal).to_array();
            }
        }
    }
    Some((mesh, modified, pinched))
}

pub(super) fn evaluate_geo(
    a: &GeoMesh,
    b: &GeoMesh,
    op: BooleanKind,
    retried: &mut bool,
) -> Option<GeoMesh> {
    let left = CachedSolid::from_geo(a)?;
    let right = CachedSolid::from_geo(b)?;
    left.boolean(&right, op, retried).map(|(_, geo)| geo)
}

pub(super) fn evaluate_batch_subtract_geo(
    target: &GeoMesh,
    tools: &[&GeoMesh],
    retried: &mut bool,
) -> Option<GeoMesh> {
    if tools.is_empty() {
        return Some(target.clone());
    }
    if tools.len() == 1 {
        return evaluate_geo(target, tools[0], BooleanKind::Subtract, retried);
    }
    let left = import_geo(target)?;
    let mut tool_solids = Vec::with_capacity(tools.len());
    for t in tools {
        tool_solids.push(import_geo(t)?);
    }
    let unified = Manifold::batch_boolean(&tool_solids, OpType::Add);
    if unified.status() != Error::NoError || unified.is_empty() {
        return None;
    }
    CachedSolid(left)
        .boolean(&CachedSolid(unified), BooleanKind::Subtract, retried)
        .map(|(_, geo)| geo)
}
