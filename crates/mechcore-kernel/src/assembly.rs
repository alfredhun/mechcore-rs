//! Multi-level industrial assembly hierarchy, Forward Kinematics (FK) joint solver,
//! Exploded View generator, and Bill of Materials (BOM) extractor (v0.5).
//!
//! Pure Rust using `glam::Mat4` — zero external dependencies, native + WASM identical.

use crate::mesh::Mesh;
use crate::schema::{AssetDocument, AssemblyNode, Axis3, JointSpec};
use glam::{EulerRot, Mat3, Mat4, Vec3};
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
            if let Some([lo, hi]) = limits_deg {
                if deg < *lo - 1e-3 || deg > *hi + 1e-3 {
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
            if let Some([lo, hi]) = limits {
                if dist < *lo - 1e-3 || dist > *hi + 1e-3 {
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
    let normal_mat = Mat3::from_mat4(mat).inverse().transpose();
    for p in &mut out.positions {
        *p = mat.transform_point3(Vec3::from_array(*p)).to_array();
    }
    for n in &mut out.normals {
        *n = (normal_mat * Vec3::from_array(*n))
            .normalize_or_zero()
            .to_array();
    }
    out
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

    // Forward Kinematics pass
    let ef = explode_factor.clamp(0.0, 5.0);
    let mut world_mats: HashMap<&str, Mat4> = HashMap::with_capacity(nodes.len());
    let mut out_parts: Vec<(String, Mesh)> = Vec::new();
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
            local_t += Vec3::from_array(*p_anchor) - Vec3::from_array(*c_anchor);
        }
        let t_mat = Mat4::from_translation(local_t);
        let r_mat = Mat4::from_euler(
            EulerRot::XYZ,
            node.rotation_deg[0].to_radians(),
            node.rotation_deg[1].to_radians(),
            node.rotation_deg[2].to_radians(),
        );
        let j_mat = eval_joint_matrix(&node.id, &node.joint, joint_overrides.get(&node.id).copied())?;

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

        let world_m = parent_mat * t_mat * r_mat * j_mat * exp_mat * s_mat;
        world_mats.insert(node.id.as_str(), world_m);

        if let Some(ref part_id) = node.part_id {
            let proto = part_meshes.get(part_id).ok_or_else(|| {
                format!(
                    "Assembly node '{}' references unknown part_id '{}'",
                    node.id, part_id
                )
            })?;
            let transformed = transform_mesh(proto, world_m);
            out_parts.push((node.id.clone(), transformed));

            if !bom_map.contains_key(part_id) {
                bom_order.push(part_id.clone());
            }
            bom_map
                .entry(part_id.clone())
                .or_default()
                .push(node.id.clone());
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
    xml.push_str(&format!("<robot name=\"{}\">\n", doc.asset_id));

    for node in &doc.assembly {
        xml.push_str(&format!("  <link name=\"{}\">\n", node.id));
        if let Some(ref pid) = node.part_id {
            xml.push_str(&format!(
                "    <visual><geometry><mesh filename=\"meshes/{pid}.stl\" scale=\"0.001 0.001 0.001\"/></geometry></visual>\n"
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
        let mut t_vec = Vec3::from_array(node.translation);
        if let Some(ref mate) = node.mate {
            if let Some(p_node) = node_lookup.get(parent.as_str()).copied() {
                if let (Some(ref p_part), Some(ref c_part)) = (&p_node.part_id, &node.part_id) {
                    if let (Some(pa), Some(ca)) = (
                        doc.part_anchors.get(p_part).and_then(|m| m.get(&mate.parent_anchor)),
                        doc.part_anchors.get(c_part).and_then(|m| m.get(&mate.child_anchor)),
                    ) {
                        t_vec += Vec3::from_array(*pa) - Vec3::from_array(*ca);
                    }
                }
            }
        }
        let [tx, ty, tz] = t_vec.to_array();
        let [rx, ry, rz] = [
            node.rotation_deg[0].to_radians(),
            node.rotation_deg[1].to_radians(),
            node.rotation_deg[2].to_radians(),
        ];
        let (jtype, axis_str, limit_str) = match &node.joint {
            Some(JointSpec::Revolute { axis, limits_deg, .. }) => {
                let ax = match axis { Axis3::X => "1 0 0", Axis3::Y => "0 1 0", Axis3::Z => "0 0 1" };
                let lim = if let Some([lo, hi]) = limits_deg {
                    format!("    <limit lower=\"{:.4}\" upper=\"{:.4}\" effort=\"100.0\" velocity=\"2.0\"/>\n", lo.to_radians(), hi.to_radians())
                } else {
                    String::new()
                };
                ("revolute", Some(ax), lim)
            }
            Some(JointSpec::Prismatic { axis, limits, .. }) => {
                let ax = match axis { Axis3::X => "1 0 0", Axis3::Y => "0 1 0", Axis3::Z => "0 0 1" };
                let lim = if let Some([lo, hi]) = limits {
                    format!("    <limit lower=\"{:.4}\" upper=\"{:.4}\" effort=\"50.0\" velocity=\"0.5\"/>\n", lo * 0.001, hi * 0.001)
                } else {
                    String::new()
                };
                ("prismatic", Some(ax), lim)
            }
            _ => ("fixed", None, String::new()),
        };

        xml.push_str(&format!("  <joint name=\"joint_{}\" type=\"{jtype}\">\n", node.id));
        xml.push_str(&format!("    <parent link=\"{parent}\"/>\n"));
        xml.push_str(&format!("    <child link=\"{}\"/>\n", node.id));
        xml.push_str(&format!(
            "    <origin xyz=\"{:.4} {:.4} {:.4}\" rpy=\"{:.4} {:.4} {:.4}\"/>\n",
            tx * 0.001, ty * 0.001, tz * 0.001, rx, ry, rz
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
