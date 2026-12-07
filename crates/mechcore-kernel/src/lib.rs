//! MechCore-RS v0.4 All-Category Industrial Core Geometry Compilation Kernel.
//!
//! One-shot declarative JSON -> Universal Industrial Operators (Loft/NACA, Revolve, Extrude,
//! RoundedBox, HollowBox, InvoluteGear, HelixCoil, 3D CSG Boolean, Mirror, Arrays, Primitives)
//! -> zero-texture multi-material mesh -> machine inspection -> CPU 4-view PNG -> `.mcb` / `.stl`.

pub mod assembly;
pub mod boolean;
pub mod botanical;
pub mod cad_to_code;
pub mod curvature;
pub mod html_exporter;
pub mod image_to_code;
pub mod industrial;
pub mod inspect;
pub mod io_formats;
pub mod jigs;
pub mod mechanical_ext;
pub mod mesh;
pub mod preview;
pub mod primitives;
pub mod schema;
pub mod router;
pub mod marching_tets;
pub mod sdf;
pub mod sketch_to_code;
pub mod winding;
pub mod serializer;
pub mod stl;

use crate::assembly::{evaluate_assembly, BomEntry};
use crate::boolean::boolean_meshes_robust;
use std::sync::Arc;
use crate::botanical::{
    build_leaf_prototype, build_spline_tube_sweep, generate_procedural_scatter, SplineSample,
};
use crate::curvature::compute_vertex_curvatures;
use crate::html_exporter::export_standalone_html;
use crate::industrial::{
    build_extrude, build_loft, build_profile_sweep, build_revolve, default_color_for_material, material_id_from_name,
    mirror_mesh, rotate_mesh_around_axis, translate_mesh,
};
use crate::inspect::{inspect_scene, InspectionReport, PartBounds};
use crate::mechanical_ext::{
    build_helix_coil, build_hollow_box, build_involute_gear, build_rounded_box,
};
use crate::mesh::{CompiledScene, InstanceRecord, Mesh, PrototypeSlice};
use crate::preview::render_four_view_png;
use crate::primitives::{
    build_box, build_cone, build_cylinder, build_cylinder_with_polar_holes, build_torus,
    preset_color,
};
use crate::router::{route_document_kernels, KernelRoutingReport};
use crate::sdf::build_sdf_mesh;
use crate::winding::winding_repair_mesh;
use crate::schema::{AssetDocument, AttachConstraint, AttachFace, FeatureOp};
use crate::serializer::serialize_mcb;
use crate::io_formats::{export_glb, import_obj_str, import_stl_bytes};
use crate::schema::ImportFormat;
use crate::stl::export_binary_stl;
use std::collections::{HashMap, HashSet};
use std::f32::consts::TAU;

/// Compilation metadata returned alongside the compiled scene or `.mcb` payload.
#[derive(Debug, Clone)]
pub struct CompileStats {
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub instance_count: usize,
    pub mcb_bytes: usize,
}

struct HolePatternSpec {
    count: u32,
    bolt_circle_radius: f32,
    hole_radius: f32,
    height: f32,
    hole_segments: u32,
    center_bore_radius: Option<f32>,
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

fn register_part(
    id: &str,
    sub_mesh: Mesh,
    ordered_parts: &mut Vec<(String, Arc<Mesh>)>,
    part_map: &mut HashMap<String, PartBounds>,
    part_meshes: &mut HashMap<String, Arc<Mesh>>,
) {
    let (min, max) = sub_mesh.compute_aabb();
    let pb = PartBounds {
        id: id.to_string(),
        min,
        max,
        size: [max[0] - min[0], max[1] - min[1], max[2] - min[2]],
        vertex_count: sub_mesh.vertex_count(),
        triangle_count: sub_mesh.triangle_count(),
        index_offset: 0,
        index_count: sub_mesh.index_count(),
        custom_density_g_cm3: None,
    };
    let shared = Arc::new(sub_mesh);
    part_map.insert(id.to_string(), pb);
    part_meshes.insert(id.to_string(), Arc::clone(&shared));
    ordered_parts.push((id.to_string(), shared));
}

/// Compiles a validated `AssetDocument` into a zero-texture multi-material `CompiledScene`.
/// Compiles a validated `AssetDocument` using its default joint angles and explode factor.
pub fn compile_document(doc: &AssetDocument) -> Result<CompiledScene, String> {
    compile_document_with_pose(doc, &HashMap::new(), None)
}

/// Compiles a validated `AssetDocument` with optional runtime FK joint overrides and explode factor.
pub fn compile_document_with_pose(
    doc: &AssetDocument,
    joint_overrides: &HashMap<String, f32>,
    explode_override: Option<f32>,
) -> Result<CompiledScene, String> {
    doc.validate()?;

    let default_mat_id = material_id_from_name(&doc.material_preset);
    let default_rgb = preset_color(&doc.material_preset);

    // Pass 1: Pre-scan PolarHolePattern ops targeting Cylinders.
    let mut hole_patterns: HashMap<String, HolePatternSpec> = HashMap::new();
    let mut cylinder_ids: HashMap<String, f32> = HashMap::new();
    for op in &doc.ops {
        if let FeatureOp::Cylinder { id, radius, .. } = op {
            cylinder_ids.insert(id.clone(), *radius);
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
            let cyl_r = cylinder_ids.get(target_id).ok_or_else(|| {
                format!("PolarHolePattern references unknown Cylinder target_id '{target_id}'")
            })?;
            if *bolt_circle_radius + *hole_radius >= *cyl_r {
                return Err(format!(
                    "PolarHolePattern on '{target_id}' exceeds cylinder outer radius ({cyl_r})"
                ));
            }
            hole_patterns.insert(
                target_id.clone(),
                HolePatternSpec {
                    count: *count,
                    bolt_circle_radius: *bolt_circle_radius,
                    hole_radius: *hole_radius,
                    height: *height,
                    hole_segments: *hole_segments,
                    center_bore_radius: *center_bore_radius,
                },
            );
        }
    }

    // Pass 2: Evaluate all geometry ops into named part buffers (supporting clean Boolean operand consumption).
    let mut ordered_parts: Vec<(String, Arc<Mesh>)> = Vec::new();
    let mut consumed_ids: HashSet<String> = HashSet::new();
    let mut part_map: HashMap<String, PartBounds> = HashMap::new();
    let mut part_meshes: HashMap<String, Arc<Mesh>> = HashMap::new();
    let mut branch_samples: HashMap<String, Vec<SplineSample>> = HashMap::new();
    let mut prototype_ids: HashMap<String, u8> = HashMap::new();
    let mut prototype_meshes: Vec<Mesh> = Vec::new();

    for op in &doc.ops {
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
                let c = resolve_center(*center, attach_on, [*radius, *radius, *height * 0.5], &part_map)?;
                let (mat_id, rgb) = resolve_mat_and_color(material, color, default_mat_id, default_rgb);
                let mut sub = if let Some(hp) = hole_patterns.get(id) {
                    build_cylinder_with_polar_holes(
                        *radius,
                        hp.height.min(*height),
                        c,
                        rgb,
                        hp.count,
                        hp.bolt_circle_radius,
                        hp.hole_radius,
                        hp.hole_segments,
                        hp.center_bore_radius,
                    )
                } else {
                    build_cylinder(*radius, *height, *segments, c, rgb)
                };
                sub.set_material_id(mat_id);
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
                let (mat_id, rgb) = resolve_mat_and_color(material, color, default_mat_id, default_rgb);
                let mut sub = build_box(*size, c, rgb);
                sub.set_material_id(mat_id);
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
                let c = resolve_center(*center, attach_on, [max_r, max_r, *height * 0.5], &part_map)?;
                let (mat_id, rgb) = resolve_mat_and_color(material, color, default_mat_id, default_rgb);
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
                let c = resolve_center(*center, attach_on, [outer, outer, *minor_radius], &part_map)?;
                let (mat_id, rgb) = resolve_mat_and_color(material, color, default_mat_id, default_rgb);
                let mut sub = build_torus(*major_radius, *minor_radius, *major_segments, *minor_segments, c, rgb);
                sub.set_material_id(mat_id);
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
                let (mat_id, rgb) = resolve_mat_and_color(material, color, default_mat_id, default_rgb);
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
                let (mat_id, rgb) = resolve_mat_and_color(material, color, default_mat_id, default_rgb);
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
                let (mat_id, rgb) = resolve_mat_and_color(material, color, default_mat_id, default_rgb);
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
                let c = resolve_center(*center, attach_on, [max_x, max_y, *height * 0.5], &part_map)?;
                let (mat_id, rgb) = resolve_mat_and_color(material, color, default_mat_id, default_rgb);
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
                let (mat_id, rgb) = resolve_mat_and_color(material, color, default_mat_id, default_rgb);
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
                let (mat_id, rgb) = resolve_mat_and_color(material, color, default_mat_id, default_rgb);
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
                let c = resolve_center(*center, attach_on, [outer_r, outer_r, *thickness * 0.5], &part_map)?;
                let (mat_id, rgb) = resolve_mat_and_color(material, color, default_mat_id, default_rgb);
                let sub = build_involute_gear(*module, *teeth, *thickness, *pressure_angle_deg, c, rgb, mat_id);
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
                let (mat_id, rgb) = resolve_mat_and_color(material, color, default_mat_id, default_rgb);
                let sub = build_helix_coil(*major_radius, *wire_radius, *turns, *pitch, *radial_segments, *center, rgb, mat_id);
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
                let (mat_id, rgb) = resolve_mat_and_color(material, color, default_mat_id, default_rgb);
                let sub = match format {
                    ImportFormat::Stl => {
                        let raw_bytes: Vec<u8> = if let Some(ref txt) = inline_text {
                            txt.as_bytes().to_vec()
                        } else if let Some(ref p) = path {
                            std::fs::read(p).map_err(|e| format!("ImportMesh '{id}' failed to read '{p}': {e}"))?
                        } else {
                            return Err(format!("ImportMesh '{id}' missing path or inline_text"));
                        };
                        import_stl_bytes(&raw_bytes, *scale, *center, rgb, mat_id)?
                    }
                    ImportFormat::Obj => {
                        let obj_txt: String = if let Some(ref txt) = inline_text {
                            txt.clone()
                        } else if let Some(ref p) = path {
                            std::fs::read_to_string(p).map_err(|e| format!("ImportMesh '{id}' failed to read '{p}': {e}"))?
                        } else {
                            return Err(format!("ImportMesh '{id}' missing path or inline_text"));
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
                let (mat_id, rgb) = resolve_mat_and_color(material, color, default_mat_id, default_rgb);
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
                if *consume_source {
                    consumed_ids.insert(source_id.clone());
                }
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

                let (result_m, audit) = boolean_meshes_robust(&target_m, &tool_m, *bool_op);
                if audit.output_triangles == 0 && target_m.triangle_count() > 0 {
                    if doc.strict_topology {
                        return Err(format!(
                            "Boolean '{id}' aborted in strict_topology mode before state commit: result became empty (eps={} mm, retried={})",
                            audit.perturbed_eps_mm, audit.retried
                        ));
                    }
                    // Non-strict soft rollback: preserve target_m unchanged without consuming operands
                    register_part(
                        id,
                        (*target_m).clone(),
                        &mut ordered_parts,
                        &mut part_map,
                        &mut part_meshes,
                    );
                    continue;
                }
                if *consume_operands {
                    consumed_ids.insert(target_id.clone());
                    consumed_ids.insert(tool_id.clone());
                }
                register_part(id, result_m, &mut ordered_parts, &mut part_map, &mut part_meshes);
            }
            FeatureOp::Mirror { id, source_id, plane } => {
                let src = part_meshes.get(source_id).ok_or_else(|| {
                    format!("Mirror '{id}' references unknown or not-yet-built source_id '{source_id}'")
                })?;
                let sub = mirror_mesh(src, *plane);
                register_part(id, sub, &mut ordered_parts, &mut part_map, &mut part_meshes);
            }
            FeatureOp::LinearArray { id, source_id, count, step } => {
                let src = part_meshes
                    .get(source_id)
                    .ok_or_else(|| {
                        format!("LinearArray '{id}' references unknown source_id '{source_id}'")
                    })?
                    .clone();
                let mut combined = Mesh::new();
                for k in 1..*count {
                    let delta = [step[0] * k as f32, step[1] * k as f32, step[2] * k as f32];
                    let copy = translate_mesh(&src, delta);
                    let copy_id = format!("{id}_{k}");
                    combined.append(&copy);
                    register_part(&copy_id, copy, &mut ordered_parts, &mut part_map, &mut part_meshes);
                }
                part_meshes.insert(id.clone(), Arc::new(combined));
            }
            FeatureOp::PolarArray { id, source_id, count, axis, center } => {
                let src = part_meshes
                    .get(source_id)
                    .ok_or_else(|| {
                        format!("PolarArray '{id}' references unknown source_id '{source_id}'")
                    })?
                    .clone();
                let mut combined = Mesh::new();
                for k in 1..*count {
                    let ang = TAU * (k as f32) / (*count as f32);
                    let copy = rotate_mesh_around_axis(&src, *axis, *center, ang);
                    let copy_id = format!("{id}_{k}");
                    combined.append(&copy);
                    register_part(&copy_id, copy, &mut ordered_parts, &mut part_map, &mut part_meshes);
                }
                part_meshes.insert(id.clone(), Arc::new(combined));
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
                let (mat_id, rgb) = resolve_mat_and_color(material, color, default_mat_id, default_rgb);
                let (mut branch_mesh, samples) = build_spline_tube_sweep(
                    control_points,
                    radii,
                    *radial_segments,
                    *subdivisions,
                    rgb,
                );
                branch_mesh.set_material_id(mat_id);
                register_part(id, branch_mesh, &mut ordered_parts, &mut part_map, &mut part_meshes);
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
    }

    // Assemble final static mesh: either via hierarchical FK Assembly tree or flat non-consumed ops
    let mut static_mesh = Mesh::new();
    let mut parts: Vec<PartBounds> = Vec::new();
    let bom: Vec<BomEntry>;

    if !doc.assembly.is_empty() {
        let ef = explode_override.unwrap_or(doc.explode_factor);
        let (instantiated, computed_bom) =
            evaluate_assembly(&doc.assembly, &part_meshes, &doc.part_anchors, joint_overrides, ef)?;
        bom = computed_bom;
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

    // Pass 4: Compute vertex curvature on static mesh and each prototype, then assemble unified buffer.
    compute_vertex_curvatures(&mut static_mesh);
    let static_index_count = static_mesh.index_count() as u32;

    let mut prototype_slices = Vec::with_capacity(prototype_meshes.len());
    for mut p_mesh in prototype_meshes {
        compute_vertex_curvatures(&mut p_mesh);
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

    Ok(CompiledScene {
        asset_id: doc.asset_id.clone(),
        material_preset: doc.material_preset.clone(),
        mesh: static_mesh,
        static_index_count,
        prototype_slices,
        instances,
        parts,
        bom,
    })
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

/// Parses, compiles, inspects, and exports a JSON feature tree to a standalone interactive `.html` file.
pub fn export_json_to_html(json_str: &str, lighting_preset: &str) -> Result<String, String> {
    let doc: AssetDocument =
        serde_json::from_str(json_str).map_err(|e| format!("JSON parse error: {e}"))?;
    let scene = compile_document(&doc)?;
    let report = inspect_scene(&scene);
    Ok(export_standalone_html(&scene, &report, lighting_preset))
}

/// Runs the explicit Geometry Kernel Router on a JSON feature tree (Geometry IR).
pub fn route_json_kernels(json_str: &str) -> Result<KernelRoutingReport, String> {
    let doc: AssetDocument =
        serde_json::from_str(json_str).map_err(|e| format!("JSON parse error: {e}"))?;
    doc.validate()?;
    Ok(route_document_kernels(&doc))
}
