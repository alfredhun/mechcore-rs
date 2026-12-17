//! Multi-level industrial assembly hierarchy, Forward Kinematics (FK) joint solver,
//! Exploded View generator, and Bill of Materials (BOM) extractor (v1.5.7).
//!
//! Pure Rust using `glam::Mat4` — zero external dependencies, native + WASM identical.

use crate::mesh::Mesh;
use crate::schema::{AssetDocument, AssemblyNode, Axis3, JointSpec, MateKind};
use glam::{EulerRot, Mat3, Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Structured Bill of Materials entry aggregated across all assembly nodes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BomEntry {
    pub part_id: String,
    pub quantity: usize,
    pub node_ids: Vec<String>,
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Evaluates local joint transform for Revolute, Prismatic, or Fixed joints,
/// validating against optional mechanical stroke/angle limits.
fn eval_joint_matrix(
    node_id: &str,
    joint: &Option<JointSpec>,
    override_val: Option<f32>,
) -> Result<Mat4, String> {
    let Some(j) = joint else {
        return Ok(Mat4::IDENTITY);
    };
    match j {
        JointSpec::Fixed => Ok(Mat4::IDENTITY),
        JointSpec::Revolute {
            axis,
            pivot,
            angle_deg,
            limits_deg,
        } => {
            let deg = override_val.unwrap_or(*angle_deg);
            if !deg.is_finite() {
                return Err(format!(
                    "Revolute joint '{node_id}' angle is non-finite ({deg})"
                ));
            }
            if let Some([lo, hi]) = limits_deg {
                if !lo.is_finite() || !hi.is_finite() || deg < *lo - 1e-3 || deg > *hi + 1e-3 {
                    return Err(format!(
                        "Revolute joint '{node_id}' angle {deg:.2} deg outside limits [{lo:.2}, {hi:.2}]"
                    ));
                }
            }
            let rad = deg.to_radians();
            let rot = match axis {
                Axis3::X => Mat4::from_rotation_x(rad),
                Axis3::Y => Mat4::from_rotation_y(rad),
                Axis3::Z => Mat4::from_rotation_z(rad),
            };
            let p = Vec3::from_array(*pivot);
            Ok(Mat4::from_translation(p) * rot * Mat4::from_translation(-p))
        }
        JointSpec::Prismatic {
            axis,
            travel,
            limits,
        } => {
            let dist = override_val.unwrap_or(*travel);
            if !dist.is_finite() {
                return Err(format!(
                    "Prismatic joint '{node_id}' travel is non-finite ({dist})"
                ));
            }
            if let Some([lo, hi]) = limits {
                if !lo.is_finite() || !hi.is_finite() || dist < *lo - 1e-3 || dist > *hi + 1e-3 {
                    return Err(format!(
                        "Prismatic joint '{node_id}' travel {dist:.2} mm outside limits [{lo:.2}, {hi:.2}]"
                    ));
                }
            }
            let dir = match axis {
                Axis3::X => Vec3::X,
                Axis3::Y => Vec3::Y,
                Axis3::Z => Vec3::Z,
            };
            Ok(Mat4::from_translation(dir * dist))
        }
    }
}

/// Applies a 4x4 affine transform to a mesh (positions + normal matrix).
pub fn transform_mesh(src: &Mesh, mat: Mat4) -> Mesh {
    let mut out = src.clone();
    let lin = Mat3::from_mat4(mat);
    let det = lin.determinant();
    for p in &mut out.positions {
        *p = mat.transform_point3(Vec3::from_array(*p)).to_array();
    }
    if det.abs() > 1e-8 {
        let normal_mat = lin.inverse().transpose();
        for n in &mut out.normals {
            let v = (normal_mat * Vec3::from_array(*n)).normalize_or_zero();
            *n = if v.is_finite() && v.length_squared() > 1e-12 {
                v.to_array()
            } else {
                [0.0, 0.0, 1.0]
            };
        }
        if det < 0.0 {
            for tri in out.indices.chunks_exact_mut(3) {
                tri.swap(1, 2);
            }
        }
    } else {
        for n in &mut out.normals {
            *n = [0.0, 0.0, 1.0];
        }
    }
    out
}

/// Computes a deterministic minimal rotation quaternion aligning unit vector `from` to `to`.
/// Handles 180-degree anti-parallel axes deterministically using a canonical orthogonal axis.
fn quat_from_axes(from: Vec3, to: Vec3) -> Quat {
    let f = from.normalize_or_zero();
    let t = to.normalize_or_zero();
    if f.length_squared() < 1e-8 || t.length_squared() < 1e-8 {
        return Quat::IDENTITY;
    }
    let dot = f.dot(t).clamp(-1.0, 1.0);
    if dot > 0.999999 {
        return Quat::IDENTITY;
    }
    if dot < -0.999999 {
        let ref_axis = if f.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
        let ortho = f.cross(ref_axis).normalize();
        return Quat::from_axis_angle(ortho, std::f32::consts::PI);
    }
    Quat::from_rotation_arc(f, t)
}

fn default_joint_value(joint: &Option<JointSpec>) -> f32 {
    match joint {
        Some(JointSpec::Revolute { angle_deg, .. }) => *angle_deg,
        Some(JointSpec::Prismatic { travel, .. }) => *travel,
        _ => 0.0,
    }
}

/// Resolves effective joint values for all nodes, propagating `JointCoupling` chains
/// (gears, rack-and-pinion, screws) with cycle detection.
fn resolve_effective_joint_values(
    nodes: &[AssemblyNode],
    node_map: &HashMap<&str, &AssemblyNode>,
    joint_overrides: &HashMap<String, f32>,
) -> Result<HashMap<String, f32>, String> {
    let mut resolved: HashMap<String, f32> = HashMap::with_capacity(nodes.len());
    let mut visiting: HashSet<&str> = HashSet::new();

    fn solve_one<'a>(
        id: &'a str,
        node_map: &HashMap<&'a str, &'a AssemblyNode>,
        joint_overrides: &HashMap<String, f32>,
        resolved: &mut HashMap<String, f32>,
        visiting: &mut HashSet<&'a str>,
    ) -> Result<f32, String> {
        if let Some(&v) = resolved.get(id) {
            return Ok(v);
        }
        if !visiting.insert(id) {
            return Err(format!("Cycle detected in joint coupling at node '{id}'"));
        }
        let node = node_map
            .get(id)
            .ok_or_else(|| format!("Joint coupling references unknown node '{id}'"))?;
        let val = if let Some(&ov) = joint_overrides.get(id) {
            ov
        } else if let Some(ref c) = node.coupling {
            let driver_val = solve_one(
                c.driver_node_id.as_str(),
                node_map,
                joint_overrides,
                resolved,
                visiting,
            )?;
            driver_val * c.ratio + c.offset
        } else {
            default_joint_value(&node.joint)
        };
        visiting.remove(id);
        resolved.insert(id.to_string(), val);
        Ok(val)
    }

    for n in nodes {
        if n.joint.is_some() || n.coupling.is_some() {
            solve_one(n.id.as_str(), node_map, joint_overrides, &mut resolved, &mut visiting)?;
        }
    }
    Ok(resolved)
}

/// Solves a hierarchical assembly graph using Forward Kinematics, applies optional
/// `joint_overrides` and `explode_factor`, and returns instantiated `(node_id, Mesh)` pairs + BOM.
pub fn evaluate_assembly(
    nodes: &[AssemblyNode],
    part_meshes: &HashMap<String, Arc<Mesh>>,
    part_anchors: &HashMap<String, HashMap<String, [f32; 3]>>,
    joint_overrides: &HashMap<String, f32>,
    explode_factor: f32,
) -> Result<(Vec<(String, Mesh)>, Vec<BomEntry>), String> {
    let empty_axes = HashMap::new();
    evaluate_assembly_with_axes(
        nodes,
        part_meshes,
        part_anchors,
        &empty_axes,
        joint_overrides,
        explode_factor,
    )
}

/// Returns `true` if `mat` is a proper rigid Euclidean transform (orthonormal 3x3 basis,
/// det ≈ +1), which can be represented losslessly as a STEP `AXIS2_PLACEMENT_3D`.
pub fn is_rigid_transform(mat: Mat4) -> bool {
    let x = mat.x_axis.truncate();
    let y = mat.y_axis.truncate();
    let z = mat.z_axis.truncate();
    if !x.is_finite() || !y.is_finite() || !z.is_finite() || !mat.w_axis.is_finite() {
        return false;
    }
    let eps = 1e-3_f32;
    if (x.length_squared() - 1.0).abs() > eps
        || (y.length_squared() - 1.0).abs() > eps
        || (z.length_squared() - 1.0).abs() > eps
    {
        return false;
    }
    if x.dot(y).abs() > eps || y.dot(z).abs() > eps || z.dot(x).abs() > eps {
        return false;
    }
    (x.cross(y).dot(z) - 1.0).abs() <= eps
}

/// Full FK + Face/Axis Mate + Kinematic Coupling assembly evaluator.
pub fn evaluate_assembly_with_axes(
    nodes: &[AssemblyNode],
    part_meshes: &HashMap<String, Arc<Mesh>>,
    part_anchors: &HashMap<String, HashMap<String, [f32; 3]>>,
    part_anchor_axes: &HashMap<String, HashMap<String, [f32; 3]>>,
    joint_overrides: &HashMap<String, f32>,
    explode_factor: f32,
) -> Result<(Vec<(String, Mesh)>, Vec<BomEntry>), String> {
    let (full, bom) = evaluate_assembly_full_with_axes(
        nodes,
        part_meshes,
        part_anchors,
        part_anchor_axes,
        joint_overrides,
        explode_factor,
    )?;
    let stripped = full.into_iter().map(|(id, _, _, m)| (id, m)).collect();
    Ok((stripped, bom))
}

/// Full FK + Face/Axis Mate + Kinematic Coupling assembly evaluator returning
/// `(node_id, part_id, world_matrix, world_mesh)` per placed part.
pub fn evaluate_assembly_full_with_axes(
    nodes: &[AssemblyNode],
    part_meshes: &HashMap<String, Arc<Mesh>>,
    part_anchors: &HashMap<String, HashMap<String, [f32; 3]>>,
    part_anchor_axes: &HashMap<String, HashMap<String, [f32; 3]>>,
    joint_overrides: &HashMap<String, f32>,
    explode_factor: f32,
) -> Result<(Vec<(String, String, Mat4, Mesh)>, Vec<BomEntry>), String> {
    let mut node_map: HashMap<&str, &AssemblyNode> = HashMap::with_capacity(nodes.len());
    for n in nodes {
        if node_map.insert(n.id.as_str(), n).is_some() {
            return Err(format!("Duplicate assembly node id '{}'", n.id));
        }
    }

    // Topological sort (parents before children) with cycle detection
    let mut order: Vec<&AssemblyNode> = Vec::with_capacity(nodes.len());
    let mut visited: HashSet<&str> = HashSet::with_capacity(nodes.len());
    let mut visiting: HashSet<&str> = HashSet::new();

    fn dfs<'a>(
        id: &'a str,
        node_map: &HashMap<&'a str, &'a AssemblyNode>,
        visited: &mut HashSet<&'a str>,
        visiting: &mut HashSet<&'a str>,
        order: &mut Vec<&'a AssemblyNode>,
    ) -> Result<(), String> {
        if visited.contains(id) {
            return Ok(());
        }
        if !visiting.insert(id) {
            return Err(format!("Cycle detected in assembly hierarchy at node '{id}'"));
        }
        let node = node_map
            .get(id)
            .ok_or_else(|| format!("Assembly references unknown parent_id '{id}'"))?;
        if let Some(ref pid) = node.parent_id {
            dfs(pid.as_str(), node_map, visited, visiting, order)?;
        }
        if let Some(ref rel) = node.relational {
            if let Some(ref tid) = rel.target_node_id {
                dfs(tid.as_str(), node_map, visited, visiting, order)?;
            }
        }
        visiting.remove(id);
        visited.insert(id);
        order.push(node);
        Ok(())
    }

    for n in nodes {
        dfs(
            n.id.as_str(),
            &node_map,
            &mut visited,
            &mut visiting,
            &mut order,
        )?;
    }

    // Resolve kinematic couplings (gears, rack-and-pinion, screws) before FK pass
    let effective_joints = resolve_effective_joint_values(nodes, &node_map, joint_overrides)?;

    // Forward Kinematics pass
    let ef = explode_factor.clamp(0.0, 5.0);
    let mut world_mats: HashMap<&str, Mat4> = HashMap::with_capacity(nodes.len());
    let mut world_aabbs: HashMap<&str, ([f32; 3], [f32; 3])> = HashMap::with_capacity(nodes.len());
    let mut out_parts: Vec<(String, String, Mat4, Mesh)> = Vec::with_capacity(nodes.len());
    let mut bom_order: Vec<String> = Vec::new();
    let mut bom_map: HashMap<String, Vec<String>> = HashMap::new();

    for (depth_idx, node) in order.iter().enumerate() {
        let parent_mat = if let Some(ref pid) = node.parent_id {
            *world_mats
                .get(pid.as_str())
                .ok_or_else(|| format!("Missing solved parent matrix for '{pid}'"))?
        } else {
            Mat4::IDENTITY
        };

        let mut local_t = Vec3::from_array(node.translation);
        let mut mate_rot_mat = Mat4::IDENTITY;
        let mut child_anchor_mat = Mat4::IDENTITY;
        if let Some(ref mate) = node.mate {
            let parent_node = node
                .parent_id
                .as_deref()
                .and_then(|pid| node_map.get(pid).copied())
                .ok_or_else(|| format!("Node '{}' mate requires valid parent_id", node.id))?;
            let p_part = parent_node
                .part_id
                .as_deref()
                .ok_or_else(|| format!("Parent '{}' has no part_id for mate", parent_node.id))?;
            let c_part = node
                .part_id
                .as_deref()
                .ok_or_else(|| format!("Node '{}' has no part_id for mate", node.id))?;
            let p_anchor = part_anchors
                .get(p_part)
                .and_then(|m| m.get(&mate.parent_anchor))
                .ok_or_else(|| format!("Unknown parent_anchor '{}.{}'", p_part, mate.parent_anchor))?;
            let c_anchor = part_anchors
                .get(c_part)
                .and_then(|m| m.get(&mate.child_anchor))
                .ok_or_else(|| format!("Unknown child_anchor '{}.{}'", c_part, mate.child_anchor))?;

            let p_axis = part_anchor_axes
                .get(p_part)
                .and_then(|m| m.get(&mate.parent_anchor))
                .map(|a| Vec3::from_array(*a).normalize_or_zero())
                .filter(|v| v.length_squared() > 1e-8)
                .unwrap_or(Vec3::Z);
            let c_axis = part_anchor_axes
                .get(c_part)
                .and_then(|m| m.get(&mate.child_anchor))
                .map(|a| Vec3::from_array(*a).normalize_or_zero())
                .filter(|v| v.length_squared() > 1e-8)
                .unwrap_or(Vec3::Z);

            let q_mate = match mate.kind {
                MateKind::Point => Quat::IDENTITY,
                MateKind::Coaxial | MateKind::Flush => quat_from_axes(c_axis, p_axis),
                MateKind::Coplanar | MateKind::ConcentricSeat => quat_from_axes(c_axis, -p_axis),
            };
            let offset_vec = if mate.offset_mm.abs() > 1e-6 {
                p_axis * mate.offset_mm
            } else {
                Vec3::ZERO
            };
            local_t += Vec3::from_array(*p_anchor) + offset_vec;
            mate_rot_mat = Mat4::from_quat(q_mate);
            child_anchor_mat = Mat4::from_translation(-Vec3::from_array(*c_anchor));
        }
        let t_mat = Mat4::from_translation(local_t);
        let r_mat = Mat4::from_euler(
            EulerRot::XYZ,
            node.rotation_deg[0].to_radians(),
            node.rotation_deg[1].to_radians(),
            node.rotation_deg[2].to_radians(),
        );
        let j_override = effective_joints.get(&node.id).copied();
        let j_mat = eval_joint_matrix(&node.id, &node.joint, j_override)?;

        // Exploded-view offset (explicit explode_dir or automatic stepped Z/radial spread)
        let exp_vec = if ef > 1e-4 {
            let v = Vec3::from_array(node.explode_dir);
            if v.length_squared() > 1e-6 {
                v * ef
            } else if node.parent_id.is_some() {
                Vec3::new(0.0, 0.0, 45.0 * ef * ((depth_idx % 4 + 1) as f32))
            } else {
                Vec3::ZERO
            }
        } else {
            Vec3::ZERO
        };
        let exp_mat = Mat4::from_translation(exp_vec);
        let s_mat = Mat4::from_scale(Vec3::from_array(node.scale));

        let mut world_m = parent_mat * t_mat * exp_mat * mate_rot_mat * r_mat * j_mat * s_mat * child_anchor_mat;

        if let Some(ref part_id) = node.part_id {
            let proto = part_meshes.get(part_id).ok_or_else(|| {
                format!(
                    "Assembly node '{}' references unknown part_id '{}'",
                    node.id, part_id
                )
            })?;
            let mut transformed = transform_mesh(proto, world_m);
            if let Some(ref rel) = node.relational {
                let target_id = rel
                    .target_node_id
                    .as_deref()
                    .or(node.parent_id.as_deref())
                    .ok_or_else(|| format!("Relational placement on '{}' requires target node or parent_id", node.id))?;
                let &(tmin, tmax) = world_aabbs.get(target_id).ok_or_else(|| {
                    format!("Relational placement on '{}' references unknown/empty target '{}'", node.id, target_id)
                })?;
                let (cmin, cmax) = transformed.compute_aabb();
                let mut shift = Vec3::ZERO;
                if let Some(ref face) = rel.on_face {
                    match face.to_ascii_lowercase().as_str() {
                        "top" | "+z" => shift.z = (tmax[2] + rel.gap_mm) - cmin[2],
                        "bottom" | "-z" => shift.z = (tmin[2] - rel.gap_mm) - cmax[2],
                        "right" | "+x" => shift.x = (tmax[0] + rel.gap_mm) - cmin[0],
                        "left" | "-x" => shift.x = (tmin[0] - rel.gap_mm) - cmax[0],
                        "back" | "+y" => shift.y = (tmax[1] + rel.gap_mm) - cmin[1],
                        "front" | "-y" => shift.y = (tmin[1] - rel.gap_mm) - cmax[1],
                        other => return Err(format!("Unknown relational face '{other}' on node '{}'", node.id)),
                    }
                }
                for al in &rel.aligns {
                    let ax = al.axis as usize;
                    if ax < 3 {
                        let d = match al.mode.to_ascii_lowercase().as_str() {
                            "min" => (tmin[ax] + al.offset_mm) - cmin[ax],
                            "max" => (tmax[ax] + al.offset_mm) - cmax[ax],
                            "center" | "mid" => {
                                (0.5 * (tmin[ax] + tmax[ax]) + al.offset_mm)
                                    - 0.5 * (cmin[ax] + cmax[ax])
                            }
                            other => return Err(format!("Unknown align mode '{other}' on node '{}' (expected min|center|max)", node.id)),
                        };
                        match ax {
                            0 => shift.x = d,
                            1 => shift.y = d,
                            _ => shift.z = d,
                        }
                    }
                }
                if shift.length_squared() > 1e-12 {
                    let s_arr = shift.to_array();
                    for p in &mut transformed.positions {
                        p[0] += s_arr[0];
                        p[1] += s_arr[1];
                        p[2] += s_arr[2];
                    }
                    world_m = Mat4::from_translation(shift) * world_m;
                }
            }
            let aabb = transformed.compute_aabb();
            world_aabbs.insert(node.id.as_str(), aabb);
            world_mats.insert(node.id.as_str(), world_m);
            out_parts.push((node.id.clone(), part_id.clone(), world_m, transformed));

            if !bom_map.contains_key(part_id) {
                bom_order.push(part_id.clone());
            }
            bom_map
                .entry(part_id.clone())
                .or_default()
                .push(node.id.clone());
        } else {
            world_mats.insert(node.id.as_str(), world_m);
        }
    }

    let bom: Vec<BomEntry> = bom_order
        .into_iter()
        .map(|pid| {
            let ids = bom_map.remove(&pid).unwrap_or_default();
            BomEntry {
                part_id: pid,
                quantity: ids.len(),
                node_ids: ids,
            }
        })
        .collect();

    Ok((out_parts, bom))
}

/// Exports a hierarchical `AssetDocument` kinematic tree to standard ROS/Gazebo/Isaac Sim URDF XML.
pub fn export_urdf_xml(doc: &AssetDocument) -> Result<String, String> {
    if doc.assembly.is_empty() {
        return Err("URDF export requires at least one node in `assembly`".to_string());
    }
    let mut xml = String::new();
    xml.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    xml.push_str(&format!("<robot name=\"{}\">\n", xml_escape(&doc.asset_id)));

    for node in &doc.assembly {
        let node_id_esc = xml_escape(&node.id);
        xml.push_str(&format!("  <link name=\"{node_id_esc}\">\n"));
        if let Some(ref pid) = node.part_id {
            let pid_esc = xml_escape(pid);
            let [sx, sy, sz] = node.scale;
            xml.push_str(&format!(
                "    <visual><geometry><mesh filename=\"meshes/{pid_esc}.stl\" scale=\"{:.6} {:.6} {:.6}\"/></geometry></visual>\n",
                sx * 0.001,
                sy * 0.001,
                sz * 0.001
            ));
        }
        xml.push_str("  </link>\n");
    }

    let node_lookup: HashMap<&str, &AssemblyNode> =
        doc.assembly.iter().map(|n| (n.id.as_str(), n)).collect();

    for node in &doc.assembly {
        let Some(ref parent) = node.parent_id else {
            continue;
        };
        let r_mat = Mat4::from_euler(
            EulerRot::XYZ,
            node.rotation_deg[0].to_radians(),
            node.rotation_deg[1].to_radians(),
            node.rotation_deg[2].to_radians(),
        );
        let (yaw, pitch, roll) = Quat::from_mat4(&r_mat).to_euler(EulerRot::ZYX);

        let mut t_vec = Vec3::from_array(node.translation);
        if let Some(ref mate) = node.mate {
            if let Some(p_node) = node_lookup.get(parent.as_str()).copied() {
                if let (Some(ref p_part), Some(ref c_part)) = (&p_node.part_id, &node.part_id) {
                    if let (Some(pa), Some(ca)) = (
                        doc.part_anchors.get(p_part).and_then(|m| m.get(&mate.parent_anchor)),
                        doc.part_anchors.get(c_part).and_then(|m| m.get(&mate.child_anchor)),
                    ) {
                        let scaled_ca = Vec3::from_array(*ca) * Vec3::from_array(node.scale);
                        let rotated_ca = r_mat.transform_vector3(scaled_ca);
                        t_vec += Vec3::from_array(*pa) - rotated_ca;
                    }
                }
            }
        }
        let [tx, ty, tz] = t_vec.to_array();
        let (jtype, axis_str, limit_str) = match &node.joint {
            Some(JointSpec::Revolute { axis, limits_deg, .. }) => {
                let ax = match axis {
                    Axis3::X => "1 0 0",
                    Axis3::Y => "0 1 0",
                    Axis3::Z => "0 0 1",
                };
                if let Some([lo, hi]) = limits_deg {
                    let lim = format!(
                        "    <limit lower=\"{:.4}\" upper=\"{:.4}\" effort=\"100.0\" velocity=\"2.0\"/>\n",
                        lo.to_radians(),
                        hi.to_radians()
                    );
                    ("revolute", Some(ax), lim)
                } else {
                    ("continuous", Some(ax), String::new())
                }
            }
            Some(JointSpec::Prismatic { axis, limits, .. }) => {
                let ax = match axis {
                    Axis3::X => "1 0 0",
                    Axis3::Y => "0 1 0",
                    Axis3::Z => "0 0 1",
                };
                let lim = if let Some([lo, hi]) = limits {
                    format!(
                        "    <limit lower=\"{:.4}\" upper=\"{:.4}\" effort=\"50.0\" velocity=\"0.5\"/>\n",
                        lo * 0.001,
                        hi * 0.001
                    )
                } else {
                    String::new()
                };
                ("prismatic", Some(ax), lim)
            }
            _ => ("fixed", None, String::new()),
        };

        let node_id_esc = xml_escape(&node.id);
        let parent_esc = xml_escape(parent);
        xml.push_str(&format!("  <joint name=\"joint_{node_id_esc}\" type=\"{jtype}\">\n"));
        xml.push_str(&format!("    <parent link=\"{parent_esc}\"/>\n"));
        xml.push_str(&format!("    <child link=\"{node_id_esc}\"/>\n"));
        xml.push_str(&format!(
            "    <origin xyz=\"{:.4} {:.4} {:.4}\" rpy=\"{:.4} {:.4} {:.4}\"/>\n",
            tx * 0.001,
            ty * 0.001,
            tz * 0.001,
            roll,
            pitch,
            yaw
        ));
        if let Some(ax) = axis_str {
            xml.push_str(&format!("    <axis xyz=\"{ax}\"/>\n"));
        }
        xml.push_str(&limit_str);
        xml.push_str("  </joint>\n");
    }

    xml.push_str("</robot>\n");
    Ok(xml)
}
