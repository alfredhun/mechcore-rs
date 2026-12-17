//! MechCore-RS v1.5.7 All-Category Industrial Core Geometry Compilation Kernel.
//!
//! One-shot declarative JSON -> Universal Industrial Operators (Loft/NACA, Revolve, Extrude,
//! RoundedBox, HollowBox, InvoluteGear, HelixCoil, 3D CSG Boolean, Mirror, Arrays, Primitives)
//! -> zero-texture multi-material mesh -> machine inspection -> CPU 4-view PNG -> `.mcb` / `.stl`.

mod aabb_boolean;
pub mod assembly;
pub mod assembly_bvh;
pub mod assembly_dag;
pub mod boolean;
pub mod botanical;
pub mod cad_export;
pub mod cad_to_code;
pub mod compile_cache;
pub mod curvature;
mod curved_drill;
pub mod drawing;
pub mod geo_kernel;
pub mod html_exporter;
pub mod image_to_code;
pub mod implicit_predicates;
pub mod industrial;
pub mod inspect;
pub mod io_formats;
pub mod jigs;
pub mod marching_tets;
pub mod mechanical_ext;
pub mod mesh;
pub mod mesh_ops;
pub mod octree_sdf;
pub mod predicates;
pub mod preview;
pub mod primitives;
mod profile_cdt;
pub mod qem_simplify;
pub mod router;
pub mod schema;
pub mod script;
pub mod section;
pub mod uv;
pub mod sdf;
pub mod serializer;
pub mod sketch_to_code;
mod solid_boolean;
pub mod stl;
pub mod surface_recovery;
pub mod topo_lineage;
pub mod winding;
mod winding_tree;

use crate::assembly::{evaluate_assembly_with_axes, BomEntry};
use crate::botanical::{
    build_leaf_prototype, build_spline_tube_sweep, generate_procedural_scatter, SplineSample,
};
use crate::cad_export::{export_3mf, export_step_ap214};
use crate::curvature::compute_vertex_curvatures;
use crate::drawing::export_svg_drawing;
use crate::html_exporter::export_standalone_html;
use crate::industrial::{
    build_extrude, build_loft, build_profile_sweep, build_revolve, default_color_for_material,
    material_id_from_name, mirror_mesh, translate_mesh,
};
use crate::inspect::{inspect_scene, InspectionReport, PartBounds};
use crate::io_formats::{export_glb, import_obj_str, import_stl_bytes};
use crate::mechanical_ext::{
    build_helix_coil, build_hollow_box, build_involute_gear, build_rounded_box,
};
use crate::mesh::{CompiledScene, InstanceRecord, Mesh, PrototypeSlice};
use crate::compile_cache::{
    derive_semantic_regions, fnv1a_bytes, fnv1a_combine, op_kind_tag, rank_selector_candidates,
    selector_display_name, single_op_cache_descriptor, CompileCache, CompileCacheKey,
    CompiledNode, SemanticKind, SemanticRegion, SelectorMiss,
};
use crate::mesh_ops::{bevel_mesh_checked, shell_mesh_checked};
use crate::preview::render_four_view_png;
use crate::primitives::{
    build_box_geo, build_cone, build_cylinder_geo, build_cylinder_with_polar_holes,
    build_torus_geo, preset_color,
};
use crate::router::{route_document_kernels, KernelRoutingReport};
use crate::schema::ImportFormat;
use crate::schema::{AssetDocument, AttachConstraint, AttachFace, FeatureOp};
use crate::sdf::build_sdf_mesh;
use crate::serializer::serialize_mcb;
use crate::stl::export_binary_stl;
use crate::winding::winding_repair_mesh;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use std::path::{Component, Path, PathBuf};

/// Compilation metadata returned alongside the compiled scene or `.mcb` payload.
#[derive(Debug, Clone)]
pub struct CompileStats {
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub instance_count: usize,
    pub mcb_bytes: usize,
}

/// Map of part IDs to their `(CompileCacheKey, Arc<CompiledNode>)` COW handles.
pub type CompiledNodeMap = HashMap<String, (CompileCacheKey, Arc<CompiledNode>)>;

/// Structured topological integrity error returned before state commit in `strict_topology` mode.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TopologyViolation {
    pub op_id: String,
    pub target_id: String,
    pub offending_tool_id: Option<String>,
    pub empty_result: bool,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub degenerate_triangles: usize,
    pub perturbed_eps_mm: f32,
    pub hint: String,
}

impl TopologyViolation {
    pub fn format_actionable(&self) -> String {
        let tool_clause = self
            .offending_tool_id
            .as_deref()
            .map(|t| format!(" (offending tool '{t}' against '{}')", self.target_id))
            .unwrap_or_else(|| format!(" (target '{}')", self.target_id));
        if self.empty_result {
            format!(
                "Boolean '{}' aborted in strict_topology mode before state commit{tool_clause}: result became empty (eps={} mm). Hint: {}",
                self.op_id, self.perturbed_eps_mm, self.hint
            )
        } else {
            format!(
                "Boolean '{}' aborted in strict_topology mode before state commit{tool_clause}: {} open edges, {} non-manifold edges, {} degenerate triangles. Hint: {}",
                self.op_id,
                self.boundary_edges,
                self.non_manifold_edges,
                self.degenerate_triangles,
                self.hint
            )
        }
    }
}

/// Structured compilation error preserving actionable `SelectorMiss` and `TopologyViolation` diagnostics.
#[derive(Debug, Clone)]
pub enum CompileError {
    Message(String),
    SelectorMiss(SelectorMiss),
    TopologyViolation(TopologyViolation),
}

impl CompileError {
    pub fn into_string(self) -> String {
        match self {
            CompileError::Message(m) => m,
            CompileError::SelectorMiss(miss) => miss.format_actionable(),
            CompileError::TopologyViolation(v) => v.format_actionable(),
        }
    }
}

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CompileError::Message(m) => f.write_str(m),
            CompileError::SelectorMiss(miss) => f.write_str(&miss.format_actionable()),
            CompileError::TopologyViolation(v) => f.write_str(&v.format_actionable()),
        }
    }
}

impl From<String> for CompileError {
    fn from(s: String) -> Self {
        CompileError::Message(s)
    }
}

struct HolePatternSpec {
    count: u32,
    bolt_circle_radius: f32,
    hole_radius: f32,
    hole_segments: u32,
    center_bore_radius: Option<f32>,
}

fn validate_sandboxed_import_path(id: &str, raw_path: &str) -> Result<PathBuf, String> {
    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        return Err(format!("ImportMesh '{id}' rejected empty path"));
    }
    let root = std::env::var_os("MECHCORE_WORKSPACE_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    let canon_root = root
        .canonicalize()
        .map_err(|e| format!("ImportMesh '{id}' workspace root error: {e}"))?;
    let p = Path::new(trimmed);
    if p.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(format!(
            "ImportMesh '{id}' rejected path traversal component in '{raw_path}'"
        ));
    }
    let candidate = if p.is_absolute() {
        p.to_path_buf()
    } else {
        canon_root.join(p)
    };
    let canon_target = candidate
        .canonicalize()
        .map_err(|e| format!("ImportMesh '{id}' failed to resolve '{raw_path}': {e}"))?;
    if !canon_target.starts_with(&canon_root) {
        return Err(format!(
            "ImportMesh '{id}' rejected path escaping workspace root: '{raw_path}'"
        ));
    }
    Ok(canon_target)
}

fn mark_consumed(
    id: &str,
    consumed_ids: &mut HashSet<String>,
    array_members: &HashMap<String, Vec<String>>,
) {
    if consumed_ids.insert(id.to_string()) {
        if let Some(members) = array_members.get(id) {
            for m in members {
                mark_consumed(m, consumed_ids, array_members);
            }
        }
    }
}

fn resolve_center(
    explicit_center: [f32; 3],
    attach: &Option<AttachConstraint>,
    self_half_extents: [f32; 3],
    part_map: &HashMap<String, PartBounds>,
) -> Result<[f32; 3], String> {
    let Some(c) = attach else {
        return Ok(explicit_center);
    };
    let target = part_map.get(&c.target_id).ok_or_else(|| {
        format!(
            "attach_on references unknown or not-yet-built target_id '{}'",
            c.target_id
        )
    })?;

    let t_mid = [
        (target.min[0] + target.max[0]) * 0.5,
        (target.min[1] + target.max[1]) * 0.5,
        (target.min[2] + target.max[2]) * 0.5,
    ];

    let base = match c.face {
        AttachFace::Top => [t_mid[0], t_mid[1], target.max[2] + self_half_extents[2]],
        AttachFace::Bottom => [t_mid[0], t_mid[1], target.min[2] - self_half_extents[2]],
        AttachFace::Right => [target.max[0] + self_half_extents[0], t_mid[1], t_mid[2]],
        AttachFace::Left => [target.min[0] - self_half_extents[0], t_mid[1], t_mid[2]],
        AttachFace::Front => [t_mid[0], target.min[1] - self_half_extents[1], t_mid[2]],
        AttachFace::Back => [t_mid[0], target.max[1] + self_half_extents[1], t_mid[2]],
        AttachFace::Center => t_mid,
    };

    Ok([
        base[0] + c.offset[0],
        base[1] + c.offset[1],
        base[2] + c.offset[2],
    ])
}

fn resolve_mat_and_color(
    op_mat: &Option<String>,
    op_color: &Option<[u8; 3]>,
    default_mat_id: u8,
    default_rgb: [u8; 3],
) -> (u8, [u8; 3]) {
    let mat_id = op_mat
        .as_deref()
        .map(material_id_from_name)
        .unwrap_or(default_mat_id);
    let rgb = match (op_color, op_mat) {
        (Some(c), _) => *c,
        (None, Some(_)) => default_color_for_material(mat_id),
        (None, None) => default_rgb,
    };
    (mat_id, rgb)
}

fn register_part_arc(
    id: &str,
    shared: Arc<Mesh>,
    ordered_parts: &mut Vec<(String, Arc<Mesh>)>,
    part_map: &mut HashMap<String, PartBounds>,
    part_meshes: &mut HashMap<String, Arc<Mesh>>,
) -> Arc<Mesh> {
    let (min, max) = shared.compute_aabb();
    let pb = PartBounds {
        id: id.to_string(),
        min,
        max,
        size: [max[0] - min[0], max[1] - min[1], max[2] - min[2]],
        vertex_count: shared.vertex_count(),
        triangle_count: shared.triangle_count(),
        index_offset: 0,
        index_count: shared.index_count(),
        custom_density_g_cm3: None,
    };
    part_map.insert(id.to_string(), pb);
    part_meshes.insert(id.to_string(), Arc::clone(&shared));
    ordered_parts.push((id.to_string(), Arc::clone(&shared)));
    shared
}

fn register_part(
    id: &str,
    mut sub_mesh: Mesh,
    ordered_parts: &mut Vec<(String, Arc<Mesh>)>,
    part_map: &mut HashMap<String, PartBounds>,
    part_meshes: &mut HashMap<String, Arc<Mesh>>,
) -> Arc<Mesh> {
    if !sub_mesh.positions.is_empty()
        && sub_mesh.curvatures.len() != sub_mesh.positions.len()
    {
        compute_vertex_curvatures(&mut sub_mesh);
    }
    register_part_arc(id, Arc::new(sub_mesh), ordered_parts, part_map, part_meshes)
}

fn canonical_op_params_hash(op: &FeatureOp, extra_salt: u64) -> u64 {
    let bytes = serde_json::to_vec(op).unwrap_or_default();
    let h = fnv1a_bytes(&bytes);
    if extra_salt == 0 {
        h
    } else {
        fnv1a_combine(h, extra_salt)
    }
}

fn hole_pattern_hash(hp: &HolePatternSpec) -> u64 {
    let mut h = fnv1a_combine(0xcbf29ce484222325, hp.count as u64);
    h = fnv1a_combine(h, hp.bolt_circle_radius.to_bits() as u64);
    h = fnv1a_combine(h, hp.hole_radius.to_bits() as u64);
    h = fnv1a_combine(h, hp.hole_segments as u64);
    h = fnv1a_combine(
        h,
        hp.center_bore_radius.map(|r| r.to_bits() as u64).unwrap_or(u64::MAX),
    );
    h
}

fn doc_relevant_flags(doc: &AssetDocument) -> u32 {
    let preset_h = fnv1a_bytes(doc.material_preset.as_bytes());
    let folded = ((preset_h ^ (preset_h >> 32)) as u32) & 0x7FFF_FFFF;
    if doc.strict_topology {
        folded | 0x8000_0000
    } else {
        folded
    }
}

/// Compiles a validated `AssetDocument` using its default joint angles and explode factor.

fn assembly_references_part(nodes: &[schema::AssemblyNode], target_id: &str) -> bool {
    nodes
        .iter()
        .any(|n| n.part_id.as_deref() == Some(target_id))
}

fn ops_reference_id(ops: &[FeatureOp], target_id: &str) -> bool {
    for op in ops {
        let hit = match op {
            FeatureOp::Boolean {
                target_id: a,
                tool_id: b,
                ..
            } => a == target_id || b == target_id,
            FeatureOp::Mirror { source_id, .. }
            | FeatureOp::Subdivide { source_id, .. }
            | FeatureOp::MeshBevel { source_id, .. }
            | FeatureOp::MeshShell { source_id, .. }
            | FeatureOp::MeshSimplify { source_id, .. }
            | FeatureOp::LinearArray { source_id, .. }
            | FeatureOp::PolarArray { source_id, .. }
            | FeatureOp::WindingRepair { source_id, .. } => source_id == target_id,
            FeatureOp::PolarHolePattern { target_id: t, .. } => t == target_id,
            FeatureOp::InstancedScatter { prototype_id, .. } => prototype_id == target_id,
            FeatureOp::Cylinder { attach_on, .. }
            | FeatureOp::Box { attach_on, .. }
            | FeatureOp::Cone { attach_on, .. }
            | FeatureOp::Torus { attach_on, .. }
            | FeatureOp::RoundedBox { attach_on, .. }
            | FeatureOp::HollowBox { attach_on, .. }
            | FeatureOp::InvoluteGear { attach_on, .. }
            | FeatureOp::Extrude { attach_on, .. } => attach_on
                .as_ref()
                .map(|a| a.target_id.as_str() == target_id)
                .unwrap_or(false),
            _ => false,
        };
        if hit {
            return true;
        }
    }
    false
}

pub fn compile_document(doc: &AssetDocument) -> Result<CompiledScene, String> {
    compile_document_with_pose(doc, &HashMap::new(), None)
}

/// Compiles a validated `AssetDocument` with optional runtime FK joint overrides and explode factor.
pub fn compile_document_with_pose(
    doc: &AssetDocument,
    joint_overrides: &HashMap<String, f32>,
    explode_override: Option<f32>,
) -> Result<CompiledScene, String> {
    compile_geometry(doc, joint_overrides, explode_override, true)
}

/// Compiles a validated `AssetDocument` using a transactional `CompileCache`, returning
/// both the `CompiledScene` and lightweight `Arc<CompiledNode>` handles for COW snapshots.
pub fn compile_document_cached(
    doc: &AssetDocument,
    cache: &mut CompileCache,
) -> Result<(CompiledScene, CompiledNodeMap), CompileError> {
    compile_document_with_pose_cached(doc, &HashMap::new(), None, Some(cache))
}

/// Compiles a validated `AssetDocument` with pose overrides and an optional transactional `CompileCache`.
pub fn compile_document_with_pose_cached(
    doc: &AssetDocument,
    joint_overrides: &HashMap<String, f32>,
    explode_override: Option<f32>,
    cache: Option<&mut CompileCache>,
) -> Result<(CompiledScene, CompiledNodeMap), CompileError> {
    compile_geometry_inner(doc, joint_overrides, explode_override, true, cache)
}

struct CompiledPrototypes {
    part_meshes: HashMap<String, Arc<Mesh>>,
    ordered_parts: Vec<(String, Arc<Mesh>)>,
    consumed_ids: HashSet<String>,
    prototype_ids: HashMap<String, u8>,
    prototype_meshes: Vec<Mesh>,
    branch_samples: HashMap<String, Vec<SplineSample>>,
    compiled_nodes: CompiledNodeMap,
}

fn compile_part_prototypes_inner(
    doc: &AssetDocument,
    mut cache: Option<&mut CompileCache>,
) -> Result<CompiledPrototypes, CompileError> {
    doc.validate()?;

    let default_mat_id = material_id_from_name(&doc.material_preset);
    let default_rgb = preset_color(&doc.material_preset);

    // Pass 1: Pre-scan PolarHolePattern ops targeting Cylinders.
    let mut hole_patterns: HashMap<String, HolePatternSpec> = HashMap::new();
    let mut cylinder_dims: HashMap<String, (f32, f32)> = HashMap::new();
    for op in &doc.ops {
        if let FeatureOp::Cylinder {
            id, radius, height, ..
        } = op
        {
            cylinder_dims.insert(id.clone(), (*radius, *height));
        }
    }
    for op in &doc.ops {
        if let FeatureOp::PolarHolePattern {
            target_id,
            count,
            bolt_circle_radius,
            hole_radius,
            height,
            hole_segments,
            center_bore_radius,
        } = op
        {
            let &(cyl_r, cyl_h) = cylinder_dims.get(target_id).ok_or_else(|| {
                format!("PolarHolePattern references unknown Cylinder target_id '{target_id}'")
            })?;
            if hole_patterns.contains_key(target_id) {
                return Err(CompileError::Message(format!(
                    "Duplicate PolarHolePattern targeting Cylinder '{target_id}'"
                )));
            }
            if *bolt_circle_radius + *hole_radius >= cyl_r {
                return Err(CompileError::Message(format!(
                    "PolarHolePattern on '{target_id}' exceeds cylinder outer radius ({cyl_r})"
                )));
            }
            if *height < cyl_h - 1e-3 {
                return Err(CompileError::Message(format!(
                    "PolarHolePattern on '{target_id}' height ({height}) is less than cylinder height ({cyl_h}); only through-holes are supported"
                )));
            }
            hole_patterns.insert(
                target_id.clone(),
                HolePatternSpec {
                    count: *count,
                    bolt_circle_radius: *bolt_circle_radius,
                    hole_radius: *hole_radius,
                    hole_segments: *hole_segments,
                    center_bore_radius: *center_bore_radius,
                },
            );
        }
    }

    // Pass 2: Evaluate all geometry ops into named part buffers (supporting clean Boolean operand consumption).
    let mut ordered_parts: Vec<(String, Arc<Mesh>)> = Vec::new();
    let mut consumed_ids: HashSet<String> = HashSet::new();
    let mut array_members: HashMap<String, Vec<String>> = HashMap::new();
    let mut part_map: HashMap<String, PartBounds> = HashMap::new();
    let mut part_meshes: HashMap<String, Arc<Mesh>> = HashMap::new();
    let mut bool_session = boolean::BooleanSession::new();
    let mut branch_samples: HashMap<String, Vec<SplineSample>> = HashMap::new();
    let mut prototype_ids: HashMap<String, u8> = HashMap::new();
    let mut prototype_meshes: Vec<Mesh> = Vec::new();
    let mut compiled_nodes: CompiledNodeMap = HashMap::new();
    let mut staged_cache: Vec<(CompileCacheKey, Arc<CompiledNode>)> = Vec::new();
    let relevant_flags = doc_relevant_flags(doc);

    let mut op_idx = 0usize;
    while op_idx < doc.ops.len() {
        let cur_step = op_idx;
        let op = &doc.ops[op_idx];
        op_idx += 1;

        // Transactional CompileCache lookup for single-output non-batchable ops
        let mut single_cache_key: Option<(String, CompileCacheKey, Vec<String>, Vec<SemanticRegion>)> = None;
        if !matches!(op, FeatureOp::Boolean { .. }) {
            if let Some((out_id, upstreams, consumed_inputs)) = single_op_cache_descriptor(op) {
                let mut upstream_hashes = Vec::with_capacity(upstreams.len());
                let mut all_upstreams_hashed = true;
                for uid in &upstreams {
                    if let Some((ukey, _)) = compiled_nodes.get(*uid) {
                        upstream_hashes.push(ukey.digest());
                    } else {
                        all_upstreams_hashed = false;
                        break;
                    }
                }
                if all_upstreams_hashed {
                    let extra_salt = if matches!(op, FeatureOp::Cylinder { .. }) {
                        hole_patterns.get(out_id).map(hole_pattern_hash).unwrap_or(0)
                    } else {
                        0
                    };
                    let key = CompileCacheKey::new(
                        op_kind_tag(op),
                        canonical_op_params_hash(op, extra_salt),
                        upstream_hashes,
                        relevant_flags,
                    );
                    if let Some(ref mut c) = cache {
                        if let Some(hit_node) = c.get(&key) {
                            if let Some(ref geo) = hit_node.geo {
                                bool_session.seed_geo(out_id, &hit_node.mesh, (**geo).clone());
                            } else {
                                bool_session.invalidate(out_id);
                            }
                            for cid in &consumed_inputs {
                                mark_consumed(cid, &mut consumed_ids, &array_members);
                            }
                            consumed_ids.remove(out_id);
                            ordered_parts.retain(|(k, _)| k != out_id);
                            register_part_arc(
                                out_id,
                                Arc::clone(&hit_node.mesh),
                                &mut ordered_parts,
                                &mut part_map,
                                &mut part_meshes,
                            );
                            compiled_nodes.insert(out_id.to_string(), (key, hit_node));
                            continue;
                        }
                    }
                    // Collect inherited provenance & semantic labels from upstreams
                    let mut src_feats = vec![out_id.to_string()];
                    let mut extra_lbls = Vec::new();
                    for uid in &upstreams {
                        if let Some((_, unode)) = compiled_nodes.get(*uid) {
                            for sf in &unode.source_features {
                                if !src_feats.contains(sf) {
                                    src_feats.push(sf.clone());
                                }
                            }
                            for sl in &unode.semantic_labels {
                                if matches!(sl.name.as_str(), "wire_surface" | "end_face" | "hole_wall" | "hole_rim") {
                                    extra_lbls.push(sl.clone());
                                }
                            }
                        }
                    }
                    single_cache_key = Some((out_id.to_string(), key, src_feats, extra_lbls));
                }
            }
        }

        match op {
            FeatureOp::Cylinder {
                id,
                radius,
                height,
                segments,
                center,
                attach_on,
                color,
                material,
            } => {
                let c = resolve_center(
                    *center,
                    attach_on,
                    [*radius, *radius, *height * 0.5],
                    &part_map,
                )?;
                let (mat_id, rgb) =
                    resolve_mat_and_color(material, color, default_mat_id, default_rgb);
                let sub = if let Some(hp) = hole_patterns.get(id) {
                    let mut m = build_cylinder_with_polar_holes(
                        *radius,
                        *height,
                        c,
                        rgb,
                        hp.count,
                        hp.bolt_circle_radius,
                        hp.hole_radius,
                        hp.hole_segments,
                        hp.center_bore_radius,
                    );
                    m.set_material_id(mat_id);
                    bool_session.invalidate(id);
                    m
                } else {
                    let mut geo = build_cylinder_geo(
                        *radius as f64,
                        *height as f64,
                        *segments,
                        [c[0] as f64, c[1] as f64, c[2] as f64],
                        rgb,
                    );
                    geo.set_material_id(mat_id);
                    let m = geo.to_mesh();
                    bool_session.seed_geo(id, &m, geo);
                    m
                };
                register_part(id, sub, &mut ordered_parts, &mut part_map, &mut part_meshes);
            }
            FeatureOp::Box {
                id,
                size,
                center,
                attach_on,
                color,
                material,
            } => {
                let half = [size[0] * 0.5, size[1] * 0.5, size[2] * 0.5];
                let c = resolve_center(*center, attach_on, half, &part_map)?;
                let (mat_id, rgb) =
                    resolve_mat_and_color(material, color, default_mat_id, default_rgb);
                let mut geo = build_box_geo(
                    [size[0] as f64, size[1] as f64, size[2] as f64],
                    [c[0] as f64, c[1] as f64, c[2] as f64],
                    rgb,
                );
                geo.set_material_id(mat_id);
                let sub = geo.to_mesh();
                bool_session.seed_geo(id, &sub, geo);
                register_part(id, sub, &mut ordered_parts, &mut part_map, &mut part_meshes);
            }
            FeatureOp::Cone {
                id,
                bottom_radius,
                top_radius,
                height,
                segments,
                center,
                attach_on,
                color,
                material,
            } => {
                let max_r = bottom_radius.max(*top_radius);
                let c =
                    resolve_center(*center, attach_on, [max_r, max_r, *height * 0.5], &part_map)?;
                let (mat_id, rgb) =
                    resolve_mat_and_color(material, color, default_mat_id, default_rgb);
                let mut sub = build_cone(*bottom_radius, *top_radius, *height, *segments, c, rgb);
                sub.set_material_id(mat_id);
                register_part(id, sub, &mut ordered_parts, &mut part_map, &mut part_meshes);
            }
            FeatureOp::Torus {
                id,
                major_radius,
                minor_radius,
                major_segments,
                minor_segments,
                center,
                attach_on,
                color,
                material,
            } => {
                let outer = *major_radius + *minor_radius;
                let c =
                    resolve_center(*center, attach_on, [outer, outer, *minor_radius], &part_map)?;
                let (mat_id, rgb) =
                    resolve_mat_and_color(material, color, default_mat_id, default_rgb);
                let mut geo = build_torus_geo(
                    *major_radius as f64,
                    *minor_radius as f64,
                    *major_segments,
                    *minor_segments,
                    [c[0] as f64, c[1] as f64, c[2] as f64],
                    rgb,
                );
                geo.set_material_id(mat_id);
                let sub = geo.to_mesh();
                bool_session.seed_geo(id, &sub, geo);
                register_part(id, sub, &mut ordered_parts, &mut part_map, &mut part_meshes);
            }
            FeatureOp::Loft {
                id,
                sections,
                radial_segments,
                closed_caps,
                color,
                material,
            } => {
                let (mat_id, rgb) =
                    resolve_mat_and_color(material, color, default_mat_id, default_rgb);
                let sub = build_loft(sections, *radial_segments, *closed_caps, rgb, mat_id);
                register_part(id, sub, &mut ordered_parts, &mut part_map, &mut part_meshes);
            }
            FeatureOp::Revolve {
                id,
                profile,
                segments,
                axis,
                center,
                color,
                material,
            } => {
                let (mat_id, rgb) =
                    resolve_mat_and_color(material, color, default_mat_id, default_rgb);
                let sub = build_revolve(profile, *segments, *axis, *center, rgb, mat_id);
                register_part(id, sub, &mut ordered_parts, &mut part_map, &mut part_meshes);
            }
            FeatureOp::ProfileSweep {
                id,
                profile,
                path,
                closed_caps,
                color,
                material,
            } => {
                let (mat_id, rgb) =
                    resolve_mat_and_color(material, color, default_mat_id, default_rgb);
                let sub = build_profile_sweep(profile, path, *closed_caps, rgb, mat_id);
                register_part(id, sub, &mut ordered_parts, &mut part_map, &mut part_meshes);
            }
            FeatureOp::Extrude {
                id,
                polygon,
                height,
                center,
                attach_on,
                color,
                material,
            } => {
                let mut max_x = 0.0f32;
                let mut max_y = 0.0f32;
                for p in polygon {
                    max_x = max_x.max(p[0].abs());
                    max_y = max_y.max(p[1].abs());
                }
                let c =
                    resolve_center(*center, attach_on, [max_x, max_y, *height * 0.5], &part_map)?;
                let (mat_id, rgb) =
                    resolve_mat_and_color(material, color, default_mat_id, default_rgb);
                let sub = build_extrude(polygon, *height, c, rgb, mat_id);
                register_part(id, sub, &mut ordered_parts, &mut part_map, &mut part_meshes);
            }
            FeatureOp::RoundedBox {
                id,
                size,
                fillet_radius,
                bevel_segments,
                center,
                attach_on,
                color,
                material,
            } => {
                let half = [size[0] * 0.5, size[1] * 0.5, size[2] * 0.5];
                let c = resolve_center(*center, attach_on, half, &part_map)?;
                let (mat_id, rgb) =
                    resolve_mat_and_color(material, color, default_mat_id, default_rgb);
                let sub = build_rounded_box(*size, *fillet_radius, *bevel_segments, c, rgb, mat_id);
                register_part(id, sub, &mut ordered_parts, &mut part_map, &mut part_meshes);
            }
            FeatureOp::HollowBox {
                id,
                size,
                wall_thickness,
                open_face,
                center,
                attach_on,
                color,
                material,
            } => {
                let half = [size[0] * 0.5, size[1] * 0.5, size[2] * 0.5];
                let c = resolve_center(*center, attach_on, half, &part_map)?;
                let (mat_id, rgb) =
                    resolve_mat_and_color(material, color, default_mat_id, default_rgb);
                let sub = build_hollow_box(*size, *wall_thickness, *open_face, c, rgb, mat_id);
                register_part(id, sub, &mut ordered_parts, &mut part_map, &mut part_meshes);
            }
            FeatureOp::InvoluteGear {
                id,
                module,
                teeth,
                thickness,
                pressure_angle_deg,
                center,
                attach_on,
                color,
                material,
            } => {
                let outer_r = 0.5 * *module * (*teeth as f32) + *module;
                let c = resolve_center(
                    *center,
                    attach_on,
                    [outer_r, outer_r, *thickness * 0.5],
                    &part_map,
                )?;
                let (mat_id, rgb) =
                    resolve_mat_and_color(material, color, default_mat_id, default_rgb);
                let sub = build_involute_gear(
                    *module,
                    *teeth,
                    *thickness,
                    *pressure_angle_deg,
                    c,
                    rgb,
                    mat_id,
                );
                register_part(id, sub, &mut ordered_parts, &mut part_map, &mut part_meshes);
            }
            FeatureOp::HelixCoil {
                id,
                major_radius,
                wire_radius,
                turns,
                pitch,
                radial_segments,
                center,
                color,
                material,
            } => {
                let (mat_id, rgb) =
                    resolve_mat_and_color(material, color, default_mat_id, default_rgb);
                let sub = build_helix_coil(
                    *major_radius,
                    *wire_radius,
                    *turns,
                    *pitch,
                    *radial_segments,
                    *center,
                    rgb,
                    mat_id,
                );
                register_part(id, sub, &mut ordered_parts, &mut part_map, &mut part_meshes);
            }
            FeatureOp::ImportMesh {
                id,
                format,
                path,
                inline_text,
                scale,
                center,
                color,
                material,
            } => {
                let (mat_id, rgb) =
                    resolve_mat_and_color(material, color, default_mat_id, default_rgb);
                let sub = match format {
                    ImportFormat::Stl => {
                        let raw_bytes: Vec<u8> = if let Some(ref txt) = inline_text {
                            txt.as_bytes().to_vec()
                        } else if let Some(ref p) = path {
                            let safe_path = validate_sandboxed_import_path(id, p)?;
                            std::fs::read(&safe_path).map_err(|e| {
                                format!("ImportMesh '{id}' failed to read '{p}': {e}")
                            })?
                        } else {
                            return Err(CompileError::Message(format!("ImportMesh '{id}' missing path or inline_text")));
                        };
                        import_stl_bytes(&raw_bytes, *scale, *center, rgb, mat_id)?
                    }
                    ImportFormat::Obj => {
                        let obj_txt: String = if let Some(ref txt) = inline_text {
                            txt.clone()
                        } else if let Some(ref p) = path {
                            let safe_path = validate_sandboxed_import_path(id, p)?;
                            std::fs::read_to_string(&safe_path).map_err(|e| {
                                format!("ImportMesh '{id}' failed to read '{p}': {e}")
                            })?
                        } else {
                            return Err(CompileError::Message(format!("ImportMesh '{id}' missing path or inline_text")));
                        };
                        import_obj_str(&obj_txt, *scale, *center, rgb, mat_id)?
                    }
                };
                register_part(id, sub, &mut ordered_parts, &mut part_map, &mut part_meshes);
            }
            FeatureOp::SdfField {
                id,
                field,
                bounds_min,
                bounds_max,
                resolution,
                color,
                material,
            } => {
                let (mat_id, rgb) =
                    resolve_mat_and_color(material, color, default_mat_id, default_rgb);
                let sub = build_sdf_mesh(field, *bounds_min, *bounds_max, *resolution, rgb, mat_id);
                register_part(id, sub, &mut ordered_parts, &mut part_map, &mut part_meshes);
            }
            FeatureOp::WindingRepair {
                id,
                source_id,
                resolution,
                threshold,
                consume_source,
                color,
                material,
            } => {
                let src = Arc::clone(part_meshes.get(source_id).ok_or_else(|| {
                    format!("WindingRepair '{id}' references unknown source_id '{source_id}'")
                })?);
                let mat_override = material.as_deref().map(material_id_from_name);
                let sub = winding_repair_mesh(&src, *resolution, *threshold, *color, mat_override);
                bool_session.invalidate(id);
                if *consume_source {
                    mark_consumed(source_id, &mut consumed_ids, &array_members);
                }
                consumed_ids.remove(id);
                ordered_parts.retain(|(k, _)| k != id);
                register_part(id, sub, &mut ordered_parts, &mut part_map, &mut part_meshes);
            }
            FeatureOp::Boolean {
                id,
                op: bool_op,
                target_id,
                tool_id,
                consume_operands,
            } => {
                // Atomic pre-commit Boolean evaluation: state is only mutated after topology audit passes.
                let target_m = Arc::clone(part_meshes.get(target_id).ok_or_else(|| {
                    format!("Boolean '{id}' references unknown target_id '{target_id}'")
                })?);
                let tool_m = Arc::clone(part_meshes.get(tool_id).ok_or_else(|| {
                    format!("Boolean '{id}' references unknown tool_id '{tool_id}'")
                })?);

                // Fuse consecutive chained Subtract OR Union ops on the same evolving solid into one batch pass
                // when intermediate IDs are consumed and all tools are already materialized.
                let mut chain_end = op_idx;
                let mut final_id: &str = id;
                let mut batch_tools: Vec<(&str, Arc<Mesh>)> =
                    vec![(tool_id.as_str(), Arc::clone(&tool_m))];
                let mut intermediate_ids: Vec<&str> = Vec::new();
                let batchable_kind = matches!(
                    bool_op,
                    schema::BooleanKind::Subtract | schema::BooleanKind::Union
                );
                if batchable_kind && *consume_operands {
                    while chain_end < doc.ops.len() {
                        if let FeatureOp::Boolean {
                            id: next_id,
                            op: next_op,
                            target_id: next_target,
                            tool_id: next_tool,
                            consume_operands: true,
                        } = &doc.ops[chain_end]
                        {
                            if next_op == bool_op
                                && next_target == final_id
                                && next_tool != final_id
                                && next_tool != target_id
                                && !intermediate_ids.contains(&next_tool.as_str())
                                && !ops_reference_id(&doc.ops[chain_end + 1..], final_id)
                                && !assembly_references_part(&doc.assembly, final_id)
                            {
                                if let Some(tm) = part_meshes.get(next_tool) {
                                    intermediate_ids.push(final_id);
                                    batch_tools.push((next_tool.as_str(), Arc::clone(tm)));
                                    final_id = next_id.as_str();
                                    chain_end += 1;
                                    continue;
                                }
                            }
                        }
                        break;
                    }
                }

                // Compute structured CompileCacheKey for this single or batched Boolean
                let bool_cache_key: Option<CompileCacheKey> = {
                    let mut up_hashes = Vec::with_capacity(1 + batch_tools.len());
                    let mut ok = true;
                    if let Some((tk, _)) = compiled_nodes.get(target_id.as_str()) {
                        up_hashes.push(tk.digest());
                    } else {
                        ok = false;
                    }
                    if ok {
                        for (tid, _) in &batch_tools {
                            if let Some((tk, _)) = compiled_nodes.get(*tid) {
                                up_hashes.push(tk.digest());
                            } else {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        let mut ph = canonical_op_params_hash(op, 0);
                        for extra_op in &doc.ops[op_idx..chain_end] {
                            ph = fnv1a_combine(ph, canonical_op_params_hash(extra_op, 0));
                        }
                        let tag = if batch_tools.len() > 1 {
                            match bool_op {
                                schema::BooleanKind::Subtract => "BatchSubtract",
                                schema::BooleanKind::Union => "BatchUnion",
                                _ => "Boolean",
                            }
                        } else {
                            "Boolean"
                        };
                        Some(CompileCacheKey::new(tag, ph, up_hashes, relevant_flags))
                    } else {
                        None
                    }
                };

                if let (Some(ref bkey), Some(ref mut c)) = (&bool_cache_key, &mut cache) {
                    if let Some(hit_node) = c.get(bkey) {
                        if let Some(ref geo) = hit_node.geo {
                            bool_session.seed_geo(final_id, &hit_node.mesh, (**geo).clone());
                        } else {
                            bool_session.invalidate(final_id);
                        }
                        if *consume_operands {
                            mark_consumed(target_id, &mut consumed_ids, &array_members);
                            for (tid, _) in &batch_tools {
                                mark_consumed(tid, &mut consumed_ids, &array_members);
                            }
                            for mid in &intermediate_ids {
                                mark_consumed(mid, &mut consumed_ids, &array_members);
                            }
                        }
                        op_idx = chain_end;
                        consumed_ids.remove(final_id);
                        ordered_parts.retain(|(k, _)| k != final_id);
                        register_part_arc(
                            final_id,
                            Arc::clone(&hit_node.mesh),
                            &mut ordered_parts,
                            &mut part_map,
                            &mut part_meshes,
                        );
                        compiled_nodes.insert(final_id.to_string(), (bkey.clone(), hit_node));
                        continue;
                    }
                }

                let (result_m, audit) = if batch_tools.len() > 1 {
                    let tool_refs: Vec<(&str, &Mesh)> = batch_tools
                        .iter()
                        .map(|(tid, arc_m)| (*tid, arc_m.as_ref()))
                        .collect();
                    let batch = match bool_op {
                        schema::BooleanKind::Subtract => bool_session
                            .evaluate_batch_subtract(final_id, target_id, &target_m, &tool_refs),
                        schema::BooleanKind::Union => bool_session
                            .evaluate_batch_union(final_id, target_id, &target_m, &tool_refs),
                        _ => unreachable!(),
                    };
                    if batch.1.output_triangles == 0 && !doc.strict_topology {
                        // Reproduce per-step soft rollback. If only the last cut
                        // emptied the stock, earlier successful cuts must survive.
                        bool_session.invalidate(final_id);
                        final_id = id;
                        intermediate_ids.clear();
                        batch_tools.truncate(1);
                        bool_session
                            .evaluate_op(id, target_id, &target_m, tool_id, &tool_m, *bool_op)
                    } else {
                        op_idx = chain_end;
                        batch
                    }
                } else {
                    bool_session.evaluate_op(id, target_id, &target_m, tool_id, &tool_m, *bool_op)
                };

                if audit.output_triangles == 0 && target_m.triangle_count() > 0 {
                    if doc.strict_topology {
                        let mut offending_tool = Some(tool_id.to_string());
                        if batch_tools.len() > 1 {
                            let mut cur = (*target_m).clone();
                            for (tid, tmesh) in &batch_tools {
                                let (next_m, step_audit) =
                                    boolean::boolean_meshes_robust(&cur, tmesh.as_ref(), *bool_op);
                                if step_audit.output_triangles == 0 {
                                    offending_tool = Some((*tid).to_string());
                                    break;
                                }
                                cur = next_m;
                            }
                        }
                        return Err(CompileError::TopologyViolation(TopologyViolation {
                            op_id: final_id.to_string(),
                            target_id: target_id.to_string(),
                            offending_tool_id: offending_tool,
                            empty_result: true,
                            boundary_edges: 0,
                            non_manifold_edges: 0,
                            degenerate_triangles: 0,
                            perturbed_eps_mm: audit.perturbed_eps_mm,
                            hint: "Tool completely consumed target or failed intersection; check tool size/position, offset coplanar faces by >= 0.05 mm, or pass strict_topology: false to inspect.".to_string(),
                        }));
                    }
                    // Non-strict soft rollback: preserve target_m unchanged without consuming operands
                    bool_session.invalidate(final_id);
                    register_part(
                        final_id,
                        (*target_m).clone(),
                        &mut ordered_parts,
                        &mut part_map,
                        &mut part_meshes,
                    );
                    continue;
                }
                if doc.strict_topology && !result_m.indices.is_empty() {
                    let topology =
                        inspect::audit_mesh_topology(&result_m, result_m.index_count(), 0, &[]);
                    if !topology.is_watertight {
                        let mut offending_tool = Some(tool_id.to_string());
                        let mut bad_bnd = topology.boundary_edges;
                        let mut bad_nm = topology.non_manifold_edges;
                        let mut bad_deg = topology.degenerate_triangles;
                        if batch_tools.len() > 1 {
                            let mut cur = (*target_m).clone();
                            for (tid, tmesh) in &batch_tools {
                                let (next_m, _) =
                                    boolean::boolean_meshes_robust(&cur, tmesh.as_ref(), *bool_op);
                                let step_topo = inspect::audit_mesh_topology(
                                    &next_m,
                                    next_m.index_count(),
                                    0,
                                    &[],
                                );
                                if !step_topo.is_watertight {
                                    offending_tool = Some((*tid).to_string());
                                    bad_bnd = step_topo.boundary_edges;
                                    bad_nm = step_topo.non_manifold_edges;
                                    bad_deg = step_topo.degenerate_triangles;
                                    break;
                                }
                                cur = next_m;
                            }
                        }
                        return Err(CompileError::TopologyViolation(TopologyViolation {
                            op_id: final_id.to_string(),
                            target_id: target_id.to_string(),
                            offending_tool_id: offending_tool,
                            empty_result: false,
                            boundary_edges: bad_bnd,
                            non_manifold_edges: bad_nm,
                            degenerate_triangles: bad_deg,
                            perturbed_eps_mm: audit.perturbed_eps_mm,
                            hint: "Offset flush/coplanar tool faces by >= 0.05 mm, avoid zero-radius cusps, or keep touching parts separate in assembly. Pass strict_topology: false only to inspect broken geometry.".to_string(),
                        }));
                    }
                }
                if *consume_operands {
                    mark_consumed(target_id, &mut consumed_ids, &array_members);
                    for (tid, _) in &batch_tools {
                        mark_consumed(tid, &mut consumed_ids, &array_members);
                    }
                    for mid in &intermediate_ids {
                        mark_consumed(mid, &mut consumed_ids, &array_members);
                    }
                }
                consumed_ids.remove(final_id);
                ordered_parts.retain(|(k, _)| k != final_id);
                let shared_m = register_part(
                    final_id,
                    result_m,
                    &mut ordered_parts,
                    &mut part_map,
                    &mut part_meshes,
                );

                // Preserve full source provenance & semantic labels across single/batch Booleans
                let mut src_feats = vec![final_id.to_string()];
                let mut inherited_labels: Vec<SemanticRegion> = Vec::new();
                if let Some((_, tnode)) = compiled_nodes.get(target_id.as_str()) {
                    for sf in &tnode.source_features {
                        if !src_feats.contains(sf) {
                            src_feats.push(sf.clone());
                        }
                    }
                    for sl in &tnode.semantic_labels {
                        if matches!(
                            sl.name.as_str(),
                            "wire_surface" | "end_face" | "hole_wall" | "hole_rim"
                        ) {
                            inherited_labels.push(sl.clone());
                        }
                    }
                }
                for (tid, _) in &batch_tools {
                    if !src_feats.iter().any(|x| x == *tid) {
                        src_feats.push((*tid).to_string());
                    }
                    if let Some((_, unode)) = compiled_nodes.get(*tid) {
                        for sf in &unode.source_features {
                            if !src_feats.contains(sf) {
                                src_feats.push(sf.clone());
                            }
                        }
                        for sl in &unode.semantic_labels {
                            if *bool_op == schema::BooleanKind::Union
                                && matches!(
                                    sl.name.as_str(),
                                    "wire_surface" | "end_face" | "hole_wall" | "hole_rim" | "top_rim" | "outer_top_rim"
                                )
                            {
                                inherited_labels.push(sl.clone());
                            }
                        }
                    }
                }
                if *bool_op == schema::BooleanKind::Subtract {
                    let bbox = compile_cache::compute_mesh_bbox(&shared_m);
                    inherited_labels.push(SemanticRegion {
                        name: "hole_wall".to_string(),
                        kind: SemanticKind::Face,
                        source_feature: batch_tools[0].0.to_string(),
                        count: batch_tools.len(),
                        normal: [0.0, 0.0, 0.0],
                        centroid: [
                            0.5 * (bbox[0] + bbox[3]),
                            0.5 * (bbox[1] + bbox[4]),
                            0.5 * (bbox[2] + bbox[5]),
                        ],
                    });
                }
                let geo_arc = bool_session.get_geo(final_id).cloned().map(Arc::new);
                let cnode = Arc::new(CompiledNode::from_mesh(
                    shared_m,
                    geo_arc,
                    if batch_tools.len() > 1 { "BatchBoolean" } else { "Boolean" },
                    src_feats,
                    inherited_labels,
                ));
                if let Some(bkey) = bool_cache_key {
                    compiled_nodes.insert(final_id.to_string(), (bkey.clone(), Arc::clone(&cnode)));
                    staged_cache.push((bkey, cnode));
                }
            }
            FeatureOp::Mirror {
                id,
                source_id,
                plane,
            } => {
                let src = part_meshes.get(source_id).ok_or_else(|| {
                    format!(
                        "Mirror '{id}' references unknown or not-yet-built source_id '{source_id}'"
                    )
                })?;
                let sub = mirror_mesh(src, *plane);
                register_part(id, sub, &mut ordered_parts, &mut part_map, &mut part_meshes);
            }
            FeatureOp::Subdivide {
                id,
                source_id,
                levels,
                crease_angle_deg,
            } => {
                let src = part_meshes.get(source_id).ok_or_else(|| {
                    format!("Subdivide '{id}' references unknown or not-yet-built source_id '{source_id}'")
                })?;
                let sub = industrial::subdivide_mesh_loop(src, *levels, *crease_angle_deg);
                register_part(id, sub, &mut ordered_parts, &mut part_map, &mut part_meshes);
            }
            FeatureOp::MeshBevel {
                id,
                source_id,
                selector,
                width,
                segments,
                consume_source,
            } => {
                let src = Arc::clone(part_meshes.get(source_id).ok_or_else(|| {
                    format!("MeshBevel '{id}' references unknown source_id '{source_id}'")
                })?);
                let sub = match bevel_mesh_checked(&src, selector, *width, *segments) {
                    Ok(m) => m,
                    Err(_) => {
                        let requested = selector_display_name(selector);
                        let regions = compiled_nodes
                            .get(source_id.as_str())
                            .map(|(_, n)| n.semantic_labels.clone())
                            .unwrap_or_else(|| {
                                let bb = compile_cache::compute_mesh_bbox(&src);
                                derive_semantic_regions(&src, None, "Mesh", &[source_id.clone()], bb)
                            });
                        let candidates = rank_selector_candidates(&requested, SemanticKind::Edge, &regions);
                        let hint = if let Some(top) = candidates.first() {
                            format!("Try selector '{}' or inspect available edge regions on '{}'", top.name, source_id)
                        } else {
                            format!("No sharp/matching edges found on '{}' for selector '{}'", source_id, requested)
                        };
                        return Err(CompileError::SelectorMiss(SelectorMiss {
                            step_index: cur_step,
                            op_id: id.clone(),
                            op_kind: "MeshBevel".to_string(),
                            requested,
                            candidates,
                            hint,
                        }));
                    }
                };
                bool_session.invalidate(id);
                if *consume_source {
                    mark_consumed(source_id, &mut consumed_ids, &array_members);
                }
                consumed_ids.remove(id);
                ordered_parts.retain(|(k, _)| k != id);
                register_part(id, sub, &mut ordered_parts, &mut part_map, &mut part_meshes);
            }
            FeatureOp::MeshShell {
                id,
                source_id,
                open_selector,
                wall_thickness,
                consume_source,
            } => {
                let src = Arc::clone(part_meshes.get(source_id).ok_or_else(|| {
                    format!("MeshShell '{id}' references unknown source_id '{source_id}'")
                })?);
                let sub = match shell_mesh_checked(&src, open_selector, *wall_thickness) {
                    Ok(m) => m,
                    Err(_) => {
                        let requested = selector_display_name(open_selector);
                        let regions = compiled_nodes
                            .get(source_id.as_str())
                            .map(|(_, n)| n.semantic_labels.clone())
                            .unwrap_or_else(|| {
                                let bb = compile_cache::compute_mesh_bbox(&src);
                                derive_semantic_regions(&src, None, "Mesh", &[source_id.clone()], bb)
                            });
                        let candidates = rank_selector_candidates(&requested, SemanticKind::Face, &regions);
                        let hint = if let Some(top) = candidates.first() {
                            format!("Try open_selector '{}' or inspect available face regions on '{}'", top.name, source_id)
                        } else {
                            format!("No matching faces found on '{}' for open_selector '{}'", source_id, requested)
                        };
                        return Err(CompileError::SelectorMiss(SelectorMiss {
                            step_index: cur_step,
                            op_id: id.clone(),
                            op_kind: "MeshShell".to_string(),
                            requested,
                            candidates,
                            hint,
                        }));
                    }
                };
                bool_session.invalidate(id);
                if *consume_source {
                    mark_consumed(source_id, &mut consumed_ids, &array_members);
                }
                consumed_ids.remove(id);
                ordered_parts.retain(|(k, _)| k != id);
                register_part(id, sub, &mut ordered_parts, &mut part_map, &mut part_meshes);
            }
            FeatureOp::MeshSimplify {
                id,
                source_id,
                target_ratio,
                max_error,
                preserve_boundaries,
                crease_angle_deg,
                consume_source,
            } => {
                let src = Arc::clone(part_meshes.get(source_id).ok_or_else(|| {
                    format!("MeshSimplify '{id}' references unknown source_id '{source_id}'")
                })?);
                let opts = qem_simplify::SimplifyOptions {
                    target_ratio: *target_ratio as f64,
                    max_error: *max_error as f64,
                    preserve_boundaries: *preserve_boundaries,
                    crease_angle_deg: *crease_angle_deg as f64,
                    ..qem_simplify::SimplifyOptions::default()
                };
                let (sub, _report) = qem_simplify::simplify_mesh(&src, &opts);
                bool_session.invalidate(id);
                if *consume_source {
                    mark_consumed(source_id, &mut consumed_ids, &array_members);
                }
                consumed_ids.remove(id);
                ordered_parts.retain(|(k, _)| k != id);
                register_part(id, sub, &mut ordered_parts, &mut part_map, &mut part_meshes);
            }
            FeatureOp::LinearArray {
                id,
                source_id,
                count,
                step,
            } => {
                let src = part_meshes
                    .get(source_id)
                    .ok_or_else(|| {
                        format!("LinearArray '{id}' references unknown source_id '{source_id}'")
                    })?
                    .clone();
                let mut combined = (*src).clone();
                let mut member_ids = vec![source_id.clone()];
                for k in 1..*count {
                    let delta = [step[0] * k as f32, step[1] * k as f32, step[2] * k as f32];
                    let copy = translate_mesh(&src, delta);
                    let copy_id = format!("{id}_{k}");
                    combined.append(&copy);
                    member_ids.push(copy_id.clone());
                    register_part(
                        &copy_id,
                        copy,
                        &mut ordered_parts,
                        &mut part_map,
                        &mut part_meshes,
                    );
                }
                let (min, max) = combined.compute_aabb();
                part_map.insert(
                    id.clone(),
                    PartBounds {
                        id: id.clone(),
                        min,
                        max,
                        size: [max[0] - min[0], max[1] - min[1], max[2] - min[2]],
                        vertex_count: combined.vertex_count(),
                        triangle_count: combined.triangle_count(),
                        index_offset: 0,
                        index_count: combined.index_count(),
                        custom_density_g_cm3: None,
                    },
                );
                part_meshes.insert(id.clone(), Arc::new(combined));
                array_members.insert(id.clone(), member_ids);
            }
            FeatureOp::PolarArray {
                id,
                source_id,
                count,
                axis,
                center,
            } => {
                let src = part_meshes
                    .get(source_id)
                    .ok_or_else(|| {
                        format!("PolarArray '{id}' references unknown source_id '{source_id}'")
                    })?
                    .clone();
                let mut combined = (*src).clone();
                let mut member_ids = vec![source_id.clone()];
                for k in 1..*count {
                    let copy = industrial::polar_copy(&src, *axis, *center, k, *count);
                    let copy_id = format!("{id}_{k}");
                    combined.append(&copy);
                    member_ids.push(copy_id.clone());
                    register_part(
                        &copy_id,
                        copy,
                        &mut ordered_parts,
                        &mut part_map,
                        &mut part_meshes,
                    );
                }
                let (min, max) = combined.compute_aabb();
                part_map.insert(
                    id.clone(),
                    PartBounds {
                        id: id.clone(),
                        min,
                        max,
                        size: [max[0] - min[0], max[1] - min[1], max[2] - min[2]],
                        vertex_count: combined.vertex_count(),
                        triangle_count: combined.triangle_count(),
                        index_offset: 0,
                        index_count: combined.index_count(),
                        custom_density_g_cm3: None,
                    },
                );
                part_meshes.insert(id.clone(), Arc::new(combined));
                array_members.insert(id.clone(), member_ids);
            }
            FeatureOp::PolarHolePattern { .. } => {}
            FeatureOp::SplineTubeSweep {
                id,
                control_points,
                radii,
                radial_segments,
                subdivisions,
                color,
                material,
            } => {
                let (mat_id, rgb) =
                    resolve_mat_and_color(material, color, default_mat_id, default_rgb);
                let (mut branch_mesh, samples) = build_spline_tube_sweep(
                    control_points,
                    radii,
                    *radial_segments,
                    *subdivisions,
                    rgb,
                );
                branch_mesh.set_material_id(mat_id);
                register_part(
                    id,
                    branch_mesh,
                    &mut ordered_parts,
                    &mut part_map,
                    &mut part_meshes,
                );
                branch_samples.insert(id.clone(), samples);
            }
            FeatureOp::BotanicalLeafPrototype {
                id,
                length,
                width,
                serration_freq,
                fold_angle_deg,
                curl_deg,
                length_segments,
                color,
            } => {
                if prototype_meshes.len() >= u8::MAX as usize {
                    return Err(CompileError::Message(format!(
                        "BotanicalLeafPrototype '{id}' exceeds maximum prototype limit ({})",
                        u8::MAX
                    )));
                }
                let leaf_mesh = build_leaf_prototype(
                    *length,
                    *width,
                    *serration_freq,
                    *fold_angle_deg,
                    *curl_deg,
                    *length_segments,
                    color.unwrap_or([64, 138, 56]),
                );
                let idx = prototype_meshes.len() as u8;
                prototype_ids.insert(id.clone(), idx);
                prototype_meshes.push(leaf_mesh);
            }
            FeatureOp::InstancedScatter { .. } => {}
        }

        // Stage compiled artifact for transactional commit (never written to cache on failure)
        if let Some((out_id, key, src_feats, extra_lbls)) = single_cache_key {
            if let Some(mesh_arc) = part_meshes.get(&out_id).cloned() {
                let geo_arc = bool_session.get_geo(&out_id).cloned().map(Arc::new);
                let cnode = Arc::new(CompiledNode::from_mesh(
                    mesh_arc,
                    geo_arc,
                    op_kind_tag(op),
                    src_feats,
                    extra_lbls,
                ));
                compiled_nodes.insert(out_id, (key.clone(), Arc::clone(&cnode)));
                staged_cache.push((key, cnode));
            }
        }
    }

    // Transactional commit: only reached when every op in the document succeeded.
    if let Some(c) = cache {
        c.commit_batch(staged_cache);
    }

    Ok(CompiledPrototypes {
        part_meshes,
        ordered_parts,
        consumed_ids,
        prototype_ids,
        prototype_meshes,
        branch_samples,
        compiled_nodes,
    })
}

fn compile_geometry(
    doc: &AssetDocument,
    joint_overrides: &HashMap<String, f32>,
    explode_override: Option<f32>,
    render_attributes: bool,
) -> Result<CompiledScene, String> {
    compile_geometry_inner(doc, joint_overrides, explode_override, render_attributes, None)
        .map(|(scene, _)| scene)
        .map_err(CompileError::into_string)
}

fn compile_geometry_inner(
    doc: &AssetDocument,
    joint_overrides: &HashMap<String, f32>,
    explode_override: Option<f32>,
    render_attributes: bool,
    cache: Option<&mut CompileCache>,
) -> Result<(CompiledScene, CompiledNodeMap), CompileError> {
    let CompiledPrototypes {
        part_meshes,
        ordered_parts,
        consumed_ids,
        prototype_ids,
        prototype_meshes,
        branch_samples,
        compiled_nodes,
    } = compile_part_prototypes_inner(doc, cache)?;

    // Assemble final static mesh: either via hierarchical FK Assembly tree or flat non-consumed ops
    let mut static_mesh = Mesh::new();
    let mut parts: Vec<PartBounds> = Vec::new();
    let bom: Vec<BomEntry>;

    if !doc.assembly.is_empty() {
        let ef = explode_override.unwrap_or(doc.explode_factor);
        let (instantiated, computed_bom) = evaluate_assembly_with_axes(
            &doc.assembly,
            &part_meshes,
            &doc.part_anchors,
            &doc.part_anchor_axes,
            joint_overrides,
            ef,
        )?;
        bom = computed_bom;
        let (total_v, total_i) = instantiated.iter().fold((0usize, 0usize), |(v, i), (_, m)| {
            (v + m.vertex_count(), i + m.index_count())
        });
        static_mesh.reserve(total_v, total_i);
        parts.reserve(instantiated.len());
        for (node_id, sub) in instantiated {
            let (min, max) = sub.compute_aabb();
            let custom_density = doc.part_densities.get(&node_id).copied();
            parts.push(PartBounds {
                id: node_id,
                min,
                max,
                size: [max[0] - min[0], max[1] - min[1], max[2] - min[2]],
                vertex_count: sub.vertex_count(),
                triangle_count: sub.triangle_count(),
                index_offset: static_mesh.index_count(),
                index_count: sub.index_count(),
                custom_density_g_cm3: custom_density,
            });
            static_mesh.append(&sub);
        }
    } else {
        bom = ordered_parts
            .iter()
            .filter(|(id, _)| !consumed_ids.contains(id))
            .map(|(id, _)| BomEntry {
                part_id: id.clone(),
                quantity: 1,
                node_ids: vec![id.clone()],
            })
            .collect();
        let (total_v, total_i, active_cnt) = ordered_parts
            .iter()
            .filter(|(id, _)| !consumed_ids.contains(id))
            .fold((0usize, 0usize, 0usize), |(v, i, c), (_, m)| {
                (v + m.vertex_count(), i + m.index_count(), c + 1)
            });
        static_mesh.reserve(total_v, total_i);
        parts.reserve(active_cnt);
        for (id, sub) in ordered_parts {
            if consumed_ids.contains(&id) {
                continue;
            }
            let (min, max) = sub.compute_aabb();
            let custom_density = doc.part_densities.get(&id).copied();
            parts.push(PartBounds {
                id,
                min,
                max,
                size: [max[0] - min[0], max[1] - min[1], max[2] - min[2]],
                vertex_count: sub.vertex_count(),
                triangle_count: sub.triangle_count(),
                index_offset: static_mesh.index_count(),
                index_count: sub.index_count(),
                custom_density_g_cm3: custom_density,
            });
            static_mesh.append(&sub);
        }
    }

    // Pass 3: Expand GPU instances referencing defined prototypes.
    let mut instances: Vec<InstanceRecord> = Vec::new();
    for op in &doc.ops {
        if let FeatureOp::InstancedScatter {
            prototype_id,
            transforms,
            procedural,
        } = op
        {
            let &proto_idx = prototype_ids.get(prototype_id).ok_or_else(|| {
                format!("InstancedScatter references unknown prototype_id '{prototype_id}'")
            })?;

            for tr in transforms {
                instances.push(InstanceRecord {
                    prototype_index: proto_idx,
                    position: tr.position,
                    rotation: tr.rotation,
                    scale: tr.scale,
                    color: tr.color,
                });
            }

            if let Some(proc_cfg) = procedural {
                let generated = generate_procedural_scatter(proc_cfg, &branch_samples, proto_idx)?;
                instances.extend(generated);
            }
        }
    }

    // Pass 4: Compute vertex curvature only if not already computed per-prototype.
    if render_attributes && static_mesh.curvatures.len() != static_mesh.positions.len() {
        compute_vertex_curvatures(&mut static_mesh);
    }
    let static_index_count = static_mesh.index_count() as u32;

    let mut prototype_slices = Vec::with_capacity(prototype_meshes.len());
    for mut p_mesh in prototype_meshes {
        if render_attributes {
            compute_vertex_curvatures(&mut p_mesh);
        }
        let vertex_offset = static_mesh.vertex_count() as u32;
        let vertex_count = p_mesh.vertex_count() as u32;
        let index_offset = static_mesh.index_count() as u32;
        let index_count = p_mesh.index_count() as u32;
        static_mesh.append(&p_mesh);
        prototype_slices.push(PrototypeSlice {
            vertex_offset,
            vertex_count,
            index_offset,
            index_count,
        });
    }

    Ok((
        CompiledScene {
            asset_id: doc.asset_id.clone(),
            material_preset: doc.material_preset.clone(),
            mesh: static_mesh,
            static_index_count,
            prototype_slices,
            instances,
            parts,
            bom,
        },
        compiled_nodes,
    ))
}

/// Parses a declarative JSON string, compiles it, and returns the `.mcb` binary stream + stats.
pub fn compile_json_to_mcb(json_str: &str) -> Result<(Vec<u8>, CompileStats), String> {
    let doc: AssetDocument =
        serde_json::from_str(json_str).map_err(|e| format!("JSON parse error: {e}"))?;
    let scene = compile_document(&doc)?;
    let bytes = serialize_mcb(&scene);
    let stats = CompileStats {
        vertex_count: scene.mesh.vertex_count(),
        triangle_count: scene.mesh.triangle_count(),
        instance_count: scene.instances.len(),
        mcb_bytes: bytes.len(),
    };
    Ok((bytes, stats))
}

/// Parses and compiles a JSON feature tree and runs full spatial & topological inspection.
pub fn inspect_json(json_str: &str) -> Result<InspectionReport, String> {
    let doc: AssetDocument =
        serde_json::from_str(json_str).map_err(|e| format!("JSON parse error: {e}"))?;
    let scene = compile_document(&doc)?;
    Ok(inspect_scene(&scene))
}

/// Parses, compiles, and renders a zero-GPU 4-view studio PNG preview in memory.
pub fn render_json_preview_png(json_str: &str, size_px: u32) -> Result<Vec<u8>, String> {
    let doc: AssetDocument =
        serde_json::from_str(json_str).map_err(|e| format!("JSON parse error: {e}"))?;
    let scene = compile_document(&doc)?;
    Ok(render_four_view_png(&scene, size_px))
}

/// Parses, compiles, and exports a JSON feature tree to standard Binary STL.
pub fn export_json_to_stl(json_str: &str) -> Result<Vec<u8>, String> {
    let doc: AssetDocument =
        serde_json::from_str(json_str).map_err(|e| format!("JSON parse error: {e}"))?;
    let scene = compile_document(&doc)?;
    Ok(export_binary_stl(&scene))
}

/// Parses, compiles, and exports a JSON feature tree to multi-material zero-UV glTF 2.0 (`.glb`).
pub fn export_json_to_glb(json_str: &str) -> Result<Vec<u8>, String> {
    let doc: AssetDocument =
        serde_json::from_str(json_str).map_err(|e| format!("JSON parse error: {e}"))?;
    let scene = compile_document(&doc)?;
    Ok(export_glb(&scene))
}

/// Parses, compiles, and exports a JSON feature tree to `.glb` with optional opt-in UV coordinates.
pub fn export_json_to_glb_with_uv(json_str: &str, uv_mode: &str) -> Result<Vec<u8>, String> {
    let mode = uv::UvMode::parse(uv_mode)?;
    let doc: AssetDocument =
        serde_json::from_str(json_str).map_err(|e| format!("JSON parse error: {e}"))?;
    let scene = compile_document(&doc)?;
    Ok(io_formats::export_glb_with_uv(&scene, mode))
}

/// Parses, compiles, and slices a 2D orthogonal cross-section of a single part or whole assembly.
pub fn slice_json_section(
    json_str: &str,
    axis: &str,
    pos_mm: f32,
    part_id: Option<&str>,
) -> Result<section::SectionReport, String> {
    let ax = match axis.trim().to_ascii_uppercase().as_str() {
        "X" => schema::Axis3::X,
        "Y" => schema::Axis3::Y,
        "Z" => schema::Axis3::Z,
        other => return Err(format!("invalid section axis '{other}' (expected X|Y|Z)")),
    };
    let doc: AssetDocument =
        serde_json::from_str(json_str).map_err(|e| format!("JSON parse error: {e}"))?;
    let scene = compile_geometry(&doc, &HashMap::new(), None, false)?;
    section::slice_section(&scene, part_id.filter(|s| !s.trim().is_empty()), ax, pos_mm)
}

/// Parses, compiles, inspects, and exports a JSON feature tree to a standalone interactive `.html` file.
pub fn export_json_to_html(json_str: &str, lighting_preset: &str) -> Result<String, String> {
    let doc: AssetDocument =
        serde_json::from_str(json_str).map_err(|e| format!("JSON parse error: {e}"))?;
    let scene = compile_document(&doc)?;
    let report = inspect_scene(&scene);
    Ok(export_standalone_html(&scene, &report, lighting_preset))
}

/// Parses, compiles, and exports a JSON feature tree to a 3MF (`.3mf`) package.
pub fn compile_json_to_3mf(json_str: &str) -> Result<Vec<u8>, String> {
    let doc: AssetDocument =
        serde_json::from_str(json_str).map_err(|e| format!("JSON parse error: {e}"))?;
    let scene = compile_document(&doc)?;
    Ok(export_3mf(&scene))
}

/// Parses, compiles, and exports a JSON feature tree to ISO 10303-21 STEP AP214 text.
pub fn export_json_to_step(json_str: &str) -> Result<String, String> {
    let doc: AssetDocument =
        serde_json::from_str(json_str).map_err(|e| format!("JSON parse error: {e}"))?;
    // STEP needs positions and topology, not procedural render curvature.
    let scene = compile_geometry(&doc, &HashMap::new(), None, false)?;
    Ok(export_step_ap214(&doc, &scene))
}

/// Parses, compiles, and exports a JSON feature tree to a 2D SVG engineering drawing.
pub fn compile_json_to_svg_drawing(json_str: &str) -> Result<String, String> {
    let doc: AssetDocument =
        serde_json::from_str(json_str).map_err(|e| format!("JSON parse error: {e}"))?;
    let scene = compile_document(&doc)?;
    Ok(export_svg_drawing(&scene, &doc.asset_id))
}

/// Runs the explicit Geometry Kernel Router on a JSON feature tree (Geometry IR).
pub fn route_json_kernels(json_str: &str) -> Result<KernelRoutingReport, String> {
    let doc: AssetDocument =
        serde_json::from_str(json_str).map_err(|e| format!("JSON parse error: {e}"))?;
    doc.validate()?;
    Ok(route_document_kernels(&doc))
}

/// Structured violation produced during full motion-envelope verification.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct MotionViolation {
    pub pose_label: String,
    pub kind: String,
    pub part_a: String,
    pub part_b: String,
    pub measured_mm: f32,
    pub fix_delta_mm: [f32; 3],
}

/// Complete motion-envelope verification report across all sampled joint poses.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SweptMotionReport {
    pub passed: bool,
    pub poses_checked: usize,
    pub violations: Vec<MotionViolation>,
}

impl SweptMotionReport {
    pub fn summary_warnings(&self) -> Vec<String> {
        self.violations
            .iter()
            .map(|v| {
                format!(
                    "{} at [{}]: {} <-> {} (measured={:.2}mm, fix_delta={:?})",
                    v.kind, v.pose_label, v.part_a, v.part_b, v.measured_mm, v.fix_delta_mm
                )
            })
            .collect()
    }
}

fn is_allowed_pair(allow: &[[String; 2]], a: &str, b: &str) -> bool {
    allow
        .iter()
        .any(|p| (p[0] == a && p[1] == b) || (p[0] == b && p[1] == a))
}

/// Compile-once, transform-many full motion-envelope verification across all independent driver
/// joints (coupled gears/racks/screws move in lockstep automatically).
///
/// - Checks ALL part pairs (including sibling moving parts and moving parts vs housing/base),
///   distinguishing flush `CONTACT` from real `INTERSECTING` penetration (> margin_mm) and
///   completely swallowed/contained parts.
/// - Samples adaptive steps per joint (<= 30 deg for revolute, 9 steps for prismatic) plus
///   multi-joint limit-corner combinations (up to 4 independent drivers).
/// - Verifies declarative `MotionAssertion::NoCollision` and `MotionAssertion::MinClearance`.
pub fn audit_swept_motion(doc: &AssetDocument) -> Result<SweptMotionReport, String> {
    audit_swept_motion_cached(doc, None)
}

/// Cache-aware swept-motion envelope auditor reusing session `CompileCache` prototypes.
pub fn audit_swept_motion_cached(
    doc: &AssetDocument,
    cache: Option<&mut CompileCache>,
) -> Result<SweptMotionReport, String> {
    audit_swept_motion_with_pose_cached(doc, cache, None)
}

/// Cache-aware swept-motion envelope auditor that also verifies an optional caller-requested
/// joint pose (at assembled `explode_factor = 0.0`) so intermediate non-sample angles cannot
/// bypass `strict_collision` gates.
pub fn audit_swept_motion_with_pose_cached(
    doc: &AssetDocument,
    cache: Option<&mut CompileCache>,
    requested_joints: Option<&HashMap<String, f32>>,
) -> Result<SweptMotionReport, String> {
    if doc.assembly.is_empty() {
        return Ok(SweptMotionReport {
            passed: true,
            poses_checked: 0,
            violations: Vec::new(),
        });
    }

    let protos = compile_part_prototypes_inner(doc, cache).map_err(CompileError::into_string)?;

    // Validate MinClearance assertion targets upfront (fail-closed on typos)
    // and determine collision penetration margin (smallest declared NoCollision margin, default 0.05 mm).
    let assembly_part_nodes: HashSet<&str> = doc
        .assembly
        .iter()
        .filter(|n| n.part_id.is_some())
        .map(|n| n.id.as_str())
        .collect();
    let mut collision_margin = 0.05f32;
    for a in &doc.assertions {
        match a {
            schema::MotionAssertion::NoCollision { margin_mm } => {
                if !margin_mm.is_finite() || *margin_mm < 0.0 {
                    return Err(format!("NoCollision margin_mm must be finite and >= 0 (got {margin_mm})"));
                }
                collision_margin = collision_margin.min(*margin_mm);
            }
            schema::MotionAssertion::MinClearance {
                part_a,
                part_b,
                min_mm,
            } => {
                if !min_mm.is_finite() || *min_mm < 0.0 {
                    return Err(format!("MinClearance min_mm must be finite and >= 0 (got {min_mm})"));
                }
                if !assembly_part_nodes.contains(part_a.as_str()) {
                    return Err(format!(
                        "MinClearance assertion references unknown assembly node '{part_a}'"
                    ));
                }
                if !assembly_part_nodes.contains(part_b.as_str()) {
                    return Err(format!(
                        "MinClearance assertion references unknown assembly node '{part_b}'"
                    ));
                }
            }
            schema::MotionAssertion::Connected { max_gap_mm } => {
                if !max_gap_mm.is_finite() || *max_gap_mm < 0.0 {
                    return Err(format!("Connected max_gap_mm must be finite and >= 0 (got {max_gap_mm})"));
                }
            }
        }
    }

    // Collect independent driver joints (coupled joints are driven automatically by their driver).
    struct DriverSpec {
        id: String,
        lo: f32,
        hi: f32,
        unit: &'static str,
        steps: usize,
    }
    let mut drivers: Vec<DriverSpec> = Vec::new();
    for n in &doc.assembly {
        if n.coupling.is_some() {
            continue;
        }
        let Some(ref joint) = n.joint else {
            continue;
        };
        match joint {
            schema::JointSpec::Revolute { limits_deg, .. } => {
                let [lo, hi] = limits_deg.unwrap_or([-180.0, 180.0]);
                if lo.is_finite() && hi.is_finite() && hi > lo + 1e-6 {
                    let steps = (((hi - lo) / 30.0).ceil() as usize + 1).clamp(9, 13);
                    drivers.push(DriverSpec {
                        id: n.id.clone(),
                        lo,
                        hi,
                        unit: "deg",
                        steps,
                    });
                }
            }
            schema::JointSpec::Prismatic { travel, limits, .. } => {
                let [lo, hi] = limits.unwrap_or([0.0f32.min(*travel), 0.0f32.max(*travel)]);
                if lo.is_finite() && hi.is_finite() && hi > lo + 1e-6 {
                    drivers.push(DriverSpec {
                        id: n.id.clone(),
                        lo,
                        hi,
                        unit: "mm",
                        steps: 9,
                    });
                }
            }
            schema::JointSpec::Fixed => {}
        }
    }

    // Build pose sample list: rest pose + optional requested pose + per-driver sweeps + multi-driver limit corners.
    let mut poses: Vec<(String, HashMap<String, f32>)> = Vec::new();
    poses.push(("rest".to_string(), HashMap::new()));
    if let Some(req) = requested_joints {
        if !req.is_empty() {
            poses.push(("requested_pose".to_string(), req.clone()));
        }
    }

    for d in &drivers {
        for k in 0..d.steps {
            let frac = k as f32 / (d.steps - 1) as f32;
            let val = d.lo + (d.hi - d.lo) * frac;
            let mut ov = HashMap::new();
            ov.insert(d.id.clone(), val);
            poses.push((format!("{}={:.1}{}", d.id, val, d.unit), ov));
        }
    }

    // Multi-joint corner poses:
    // - 2..=4 independent drivers => exhaustive 2^k limit corners (4..=16 poses).
    // - >=5 independent drivers (e.g. 6-DOF robot arm) => 6 deterministic extreme combinations.
    if drivers.len() >= 2 && drivers.len() <= 4 {
        let combos = 1usize << drivers.len();
        for mask in 0..combos {
            let mut ov = HashMap::with_capacity(drivers.len());
            let mut parts_lbl = Vec::with_capacity(drivers.len());
            for (bit, d) in drivers.iter().enumerate() {
                let val = if (mask >> bit) & 1 == 0 { d.lo } else { d.hi };
                ov.insert(d.id.clone(), val);
                parts_lbl.push(format!("{}={:.1}{}", d.id, val, d.unit));
            }
            poses.push((parts_lbl.join(","), ov));
        }
    } else if drivers.len() >= 5 {
        let half = drivers.len() / 2;
        let patterns: [(&str, fn(usize, usize) -> bool); 6] = [
            ("all_lo", |_, _| false),
            ("all_hi", |_, _| true),
            ("alt_even_hi", |i, _| i % 2 == 0),
            ("alt_odd_hi", |i, _| i % 2 == 1),
            ("first_half_hi", |i, h| i < h),
            ("second_half_hi", |i, h| i >= h),
        ];
        for (pname, pred) in patterns {
            let mut ov = HashMap::with_capacity(drivers.len());
            for (i, d) in drivers.iter().enumerate() {
                ov.insert(d.id.clone(), if pred(i, half) { d.hi } else { d.lo });
            }
            poses.push((format!("multi_{pname}"), ov));
        }
    }

    #[cfg(feature = "parallel")]
    use rayon::prelude::*;

    let eval_pose = |(label, overrides): &(String, HashMap<String, f32>)| -> Result<Vec<(String, MotionViolation)>, String> {
        let (instantiated, _bom) = evaluate_assembly_with_axes(
            &doc.assembly,
            &protos.part_meshes,
            &doc.part_anchors,
            &doc.part_anchor_axes,
            overrides,
            0.0,
        )?;

        let (total_v, total_i) = instantiated.iter().fold((0usize, 0usize), |(v, i), (_, m)| {
            (v + m.vertex_count(), i + m.index_count())
        });
        let mut pose_mesh = Mesh::new();
        pose_mesh.reserve(total_v, total_i);
        let mut parts: Vec<PartBounds> = Vec::with_capacity(instantiated.len());
        for (node_id, sub) in instantiated {
            let (min, max) = sub.compute_aabb();
            parts.push(PartBounds {
                id: node_id,
                min,
                max,
                size: [max[0] - min[0], max[1] - min[1], max[2] - min[2]],
                vertex_count: sub.vertex_count(),
                triangle_count: sub.triangle_count(),
                index_offset: pose_mesh.index_count(),
                index_count: sub.index_count(),
                custom_density_g_cm3: None,
            });
            pose_mesh.append(&sub);
        }

        let mut local: Vec<(String, MotionViolation)> = Vec::new();

        // 1. Check ALL part pairs for true penetration (> collision_margin) or containment.
        for i in 0..parts.len() {
            for j in (i + 1)..parts.len() {
                let a = &parts[i];
                let b = &parts[j];
                if is_allowed_pair(&doc.allow_contact, &a.id, &b.id) {
                    continue;
                }
                if inspect::exact_part_penetration(&pose_mesh, a, b, collision_margin) {
                    let delta = inspect::aabb_separation_delta(a, b);
                    let clr = inspect::part_aabb_clearance(a, b);
                    let key = format!("col:{}:{}", a.id, b.id);
                    local.push((
                        key,
                        MotionViolation {
                            pose_label: label.clone(),
                            kind: "INTERSECTING".to_string(),
                            part_a: a.id.clone(),
                            part_b: b.id.clone(),
                            measured_mm: (clr * 1000.0).round() / 1000.0,
                            fix_delta_mm: delta,
                        },
                    ));
                }
            }
        }

        // 2. Check explicit MinClearance assertions across this pose.
        for assertion in &doc.assertions {
            if let schema::MotionAssertion::MinClearance {
                part_a,
                part_b,
                min_mm,
            } = assertion
            {
                if let (Some(a), Some(b)) = (
                    parts.iter().find(|p| p.id == *part_a),
                    parts.iter().find(|p| p.id == *part_b),
                ) {
                    let clr = inspect::exact_part_clearance(&pose_mesh, a, b, *min_mm);
                    if clr < *min_mm - 1e-4 {
                        let delta = inspect::aabb_clearance_fix_delta(a, b, *min_mm);
                        let key = format!("clr:{}:{}", a.id, b.id);
                        local.push((
                            key,
                            MotionViolation {
                                pose_label: label.clone(),
                                kind: format!("MIN_CLEARANCE(<{:.2}mm)", min_mm),
                                part_a: a.id.clone(),
                                part_b: b.id.clone(),
                                measured_mm: (clr * 1000.0).round() / 1000.0,
                                fix_delta_mm: delta,
                            },
                        ));
                    }
                }
            }
        }

        // 3. Check assembly connectedness (floating/DISJOINT part detection) if declared.
        for assertion in &doc.assertions {
            if let schema::MotionAssertion::Connected { max_gap_mm } = assertion {
                if parts.len() >= 2 {
                    let n = parts.len();
                    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
                    for i in 0..n {
                        for j in (i + 1)..n {
                            let clr = inspect::exact_part_clearance(
                                &pose_mesh,
                                &parts[i],
                                &parts[j],
                                *max_gap_mm + 1e-3,
                            );
                            if clr <= *max_gap_mm + 1e-3 {
                                adj[i].push(j);
                                adj[j].push(i);
                            }
                        }
                    }
                    // Find connected components; largest component is treated as the main assembly.
                    let mut comp_id = vec![usize::MAX; n];
                    let mut comps: Vec<Vec<usize>> = Vec::new();
                    for start in 0..n {
                        if comp_id[start] != usize::MAX {
                            continue;
                        }
                        let cid = comps.len();
                        let mut queue = std::collections::VecDeque::new();
                        let mut members = Vec::new();
                        comp_id[start] = cid;
                        queue.push_back(start);
                        while let Some(u) = queue.pop_front() {
                            members.push(u);
                            for &v in &adj[u] {
                                if comp_id[v] == usize::MAX {
                                    comp_id[v] = cid;
                                    queue.push_back(v);
                                }
                            }
                        }
                        comps.push(members);
                    }
                    if comps.len() > 1 {
                        let main_cid = comps
                            .iter()
                            .enumerate()
                            .max_by_key(|(_, m)| m.len())
                            .map(|(i, _)| i)
                            .unwrap_or(0);
                        let main_members = &comps[main_cid];
                        for (cid, members) in comps.iter().enumerate() {
                            if cid == main_cid {
                                continue;
                            }
                            for &u in members {
                                // Find nearest part in main component
                                let mut best_j = main_members[0];
                                let mut best_gap = f32::INFINITY;
                                for &m in main_members {
                                    let g = inspect::part_aabb_clearance(&parts[u], &parts[m]);
                                    if g < best_gap {
                                        best_gap = g;
                                        best_j = m;
                                    }
                                }
                                let delta = inspect::aabb_approach_delta(&parts[u], &parts[best_j]);
                                let key = format!("disc:{}", parts[u].id);
                                local.push((
                                    key,
                                    MotionViolation {
                                        pose_label: label.clone(),
                                        kind: format!("DISCONNECTED(>{:.2}mm)", max_gap_mm),
                                        part_a: parts[u].id.clone(),
                                        part_b: parts[best_j].id.clone(),
                                        measured_mm: (best_gap * 1000.0).round() / 1000.0,
                                        fix_delta_mm: delta,
                                    },
                                ));
                            }
                        }
                    }
                }
            }
        }

        Ok(local)
    };

    #[cfg(feature = "parallel")]
    let per_pose: Result<Vec<Vec<(String, MotionViolation)>>, String> =
        poses.par_iter().map(eval_pose).collect();
    #[cfg(not(feature = "parallel"))]
    let per_pose: Result<Vec<Vec<(String, MotionViolation)>>, String> =
        poses.iter().map(eval_pose).collect();

    let mut order: Vec<String> = Vec::new();
    let mut worst: HashMap<String, MotionViolation> = HashMap::new();
    for list in per_pose? {
        for (key, v) in list {
            match worst.get_mut(&key) {
                Some(existing) => {
                    let is_worse = if key.starts_with("disc:") {
                        v.measured_mm > existing.measured_mm
                    } else {
                        v.measured_mm < existing.measured_mm
                    };
                    if is_worse {
                        *existing = v;
                    }
                }
                None => {
                    order.push(key.clone());
                    worst.insert(key, v);
                }
            }
        }
    }
    let violations: Vec<MotionViolation> = order
        .into_iter()
        .filter_map(|k| worst.remove(&k))
        .collect();

    Ok(SweptMotionReport {
        passed: violations.is_empty(),
        poses_checked: poses.len(),
        violations,
    })
}

/// Swept self-collision audit across kinematic joint stroke/angle ranges.
/// Wraps `audit_swept_motion` into concise diagnostic strings for legacy callers.
pub fn audit_swept_self_collisions(doc: &AssetDocument) -> Result<Vec<String>, String> {
    let report = audit_swept_motion(doc)?;
    Ok(report.summary_warnings())
}
