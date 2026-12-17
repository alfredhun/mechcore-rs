//! Built-in parametric Jig templates (inspired by 3DCraft Jigs).
//!
//! Lets AI Agents instantiate verified mechanical parts or botanical assets with a few
//! numeric parameters instead of rebuilding feature trees from scratch every turn.

use crate::schema::{
    AssetDocument, AttachConstraint, AttachFace, Axis3, BooleanKind, FeatureOp, LoftSection,
    MirrorPlane, ProceduralScatter,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JigDescriptor {
    pub name: String,
    pub description: String,
    pub default_params: Value,
}

/// Lists all built-in parametric Jig templates.
pub fn list_jigs() -> Vec<JigDescriptor> {
    vec![
        JigDescriptor {
            name: "pipe_flange".to_string(),
            description: "DIN/EN circular pipe flange with polar bolt-hole pattern, central bore, and optional raised-face bevel attached on top.".to_string(),
            default_params: serde_json::json!({
                "asset_id": "flange_dn50_jig",
                "outer_radius": 82.5,
                "bore_radius": 25.0,
                "thickness": 18.0,
                "bolt_count": 4,
                "bolt_circle_radius": 62.5,
                "bolt_hole_radius": 9.0,
                "with_raised_face": true,
                "material_preset": "brushed_steel"
            }),
        },
        JigDescriptor {
            name: "mounting_bracket".to_string(),
            description: "L-shaped machined mounting bracket using relative attach_on placement for zero-overlap vertical rib and boss.".to_string(),
            default_params: serde_json::json!({
                "asset_id": "l_bracket_jig",
                "width": 80.0,
                "depth": 60.0,
                "base_thickness": 10.0,
                "wall_height": 55.0,
                "wall_thickness": 10.0,
                "boss_radius": 14.0,
                "boss_height": 12.0,
                "material_preset": "anodized_aluminum"
            }),
        },
        JigDescriptor {
            name: "electric_motor".to_string(),
            description: "Industrial AC/servo motor with radial cooling fins (PolarArray), end bell, output shaft, and top terminal box.".to_string(),
            default_params: serde_json::json!({
                "asset_id": "ac_motor_jig",
                "body_radius": 65.0,
                "body_length": 150.0,
                "fin_count": 16,
                "shaft_radius": 14.0,
                "shaft_length": 48.0
            }),
        },
        JigDescriptor {
            name: "industrial_enclosure".to_string(),
            description: "Thin-walled hollow electronics/energy cabinet with beveled lid, front tinted glass window, cooling fins, and status LED.".to_string(),
            default_params: serde_json::json!({
                "asset_id": "enclosure_jig",
                "width": 220.0,
                "depth": 160.0,
                "height": 120.0,
                "wall_thickness": 6.0
            }),
        },
        JigDescriptor {
            name: "spur_gear".to_string(),
            description: "Standard involute spur gear with CSG-subtracted center bore.".to_string(),
            default_params: serde_json::json!({
                "asset_id": "spur_gear_m3_z20",
                "module": 3.0,
                "teeth": 20,
                "thickness": 18.0,
                "bore_radius": 10.0
            }),
        },
        JigDescriptor {
            name: "robot_arm_link".to_string(),
            description: "Industrial 6-axis robot arm link with dual joint housings and super-ellipse lofted structural arm.".to_string(),
            default_params: serde_json::json!({
                "asset_id": "robot_link_jig",
                "length": 320.0,
                "joint_radius": 42.0,
                "joint_width": 64.0
            }),
        },
        JigDescriptor {
            name: "bonsai_tree".to_string(),
            description: "Multi-level Catmull-Rom spline bonsai trunk & branches with serrated V-folded leaf prototype and GPU instanced canopy.".to_string(),
            default_params: serde_json::json!({
                "asset_id": "bonsai_jig",
                "scale": 1.0,
                "leaf_count": 2000,
                "seed": 42026,
                "leaf_color": [174, 58, 44],
                "bark_color": [104, 76, 54]
            }),
        },
    ]
}

fn f32_param(params: &Value, key: &str, default: f32) -> f32 {
    params
        .get(key)
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .unwrap_or(default)
}

fn u32_param(params: &Value, key: &str, default: u32) -> u32 {
    params
        .get(key)
        .and_then(Value::as_u64)
        .map(|v| v as u32)
        .unwrap_or(default)
}

fn u64_param(params: &Value, key: &str, default: u64) -> u64 {
    params.get(key).and_then(Value::as_u64).unwrap_or(default)
}

fn bool_param(params: &Value, key: &str, default: bool) -> bool {
    params.get(key).and_then(Value::as_bool).unwrap_or(default)
}

fn str_param(params: &Value, key: &str, default: &str) -> String {
    params
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or(default)
        .to_string()
}

fn rgb_param(params: &Value, key: &str, default: [u8; 3]) -> [u8; 3] {
    if let Some(arr) = params.get(key).and_then(Value::as_array) {
        if arr.len() == 3 {
            let r = arr[0].as_u64().unwrap_or(default[0] as u64).min(255) as u8;
            let g = arr[1].as_u64().unwrap_or(default[1] as u64).min(255) as u8;
            let b = arr[2].as_u64().unwrap_or(default[2] as u64).min(255) as u8;
            return [r, g, b];
        }
    }
    default
}

/// Instantiates a validated `AssetDocument` from a named Jig template and parameter overrides.
pub fn instantiate_jig(name: &str, params: &Value) -> Result<AssetDocument, String> {
    let doc = match name {
        "pipe_flange" => {
            let asset_id = str_param(params, "asset_id", "flange_dn50_jig");
            let outer_r = f32_param(params, "outer_radius", 82.5);
            let bore_r = f32_param(params, "bore_radius", 25.0);
            let thickness = f32_param(params, "thickness", 18.0);
            let bolt_count = u32_param(params, "bolt_count", 4);
            let default_bcr = if (outer_r - 82.5).abs() < 1e-3 {
                62.5
            } else {
                outer_r * (62.5 / 82.5)
            };
            let bcr = f32_param(params, "bolt_circle_radius", default_bcr);
            let hole_r = f32_param(params, "bolt_hole_radius", 9.0);
            let with_rf = bool_param(params, "with_raised_face", true);
            let preset = str_param(params, "material_preset", "brushed_steel");

            let mut ops = vec![
                FeatureOp::Cylinder {
                    id: "flange_disc".to_string(),
                    radius: outer_r,
                    height: thickness,
                    segments: 48,
                    center: [0.0, 0.0, thickness * 0.5],
                    attach_on: None,
                    color: None,
                    material: None,
                },
                FeatureOp::PolarHolePattern {
                    target_id: "flange_disc".to_string(),
                    count: bolt_count,
                    bolt_circle_radius: bcr,
                    hole_radius: hole_r,
                    height: thickness,
                    hole_segments: 10,
                    center_bore_radius: if bore_r > 0.0 { Some(bore_r) } else { None },
                },
            ];

            if with_rf {
                let rf_height = 2.0;
                let rf_r = (bcr - hole_r - 2.0).max(bore_r + 3.0);
                if bore_r > 0.0 && rf_r > bore_r {
                    ops.push(FeatureOp::Revolve {
                        id: "raised_face".to_string(),
                        profile: vec![
                            [bore_r, 0.0],
                            [rf_r, 0.0],
                            [rf_r, rf_height],
                            [bore_r, rf_height],
                        ],
                        segments: 48,
                        axis: Axis3::Z,
                        center: [0.0, 0.0, thickness],
                        color: None,
                        material: None,
                    });
                } else {
                    ops.push(FeatureOp::Cylinder {
                        id: "raised_face".to_string(),
                        radius: rf_r,
                        height: rf_height,
                        segments: 48,
                        center: [0.0, 0.0, 0.0],
                        attach_on: Some(AttachConstraint {
                            target_id: "flange_disc".to_string(),
                            face: AttachFace::Top,
                            offset: [0.0, 0.0, 0.0],
                        }),
                        color: None,
                        material: None,
                    });
                }
            }

            AssetDocument {
                asset_id,
                units: "mm".to_string(),
                coordinate_system: "right_handed_z_up".to_string(),
                material_preset: preset,
                ops,
                assembly: Vec::new(),
                explode_factor: 0.0,
                strict_topology: false,
                part_anchors: std::collections::HashMap::new(),
                part_anchor_axes: std::collections::HashMap::new(),
                assertions: Vec::new(),
                allow_contact: Vec::new(),
                part_densities: std::collections::HashMap::new(),
            }
        }
        "mounting_bracket" => {
            let asset_id = str_param(params, "asset_id", "l_bracket_jig");
            let w = f32_param(params, "width", 80.0);
            let d = f32_param(params, "depth", 60.0);
            let base_t = f32_param(params, "base_thickness", 10.0);
            let wall_h = f32_param(params, "wall_height", 55.0);
            let wall_t = f32_param(params, "wall_thickness", 10.0);
            let boss_r = f32_param(params, "boss_radius", 14.0);
            let boss_h = f32_param(params, "boss_height", 12.0);
            let preset = str_param(params, "material_preset", "anodized_aluminum");

            AssetDocument {
                asset_id,
                units: "mm".to_string(),
                coordinate_system: "right_handed_z_up".to_string(),
                material_preset: preset,
                ops: vec![
                    FeatureOp::Box {
                        id: "base_plate".to_string(),
                        size: [w, d, base_t],
                        center: [0.0, 0.0, base_t * 0.5],
                        attach_on: None,
                        color: None,
                        material: None,
                    },
                    FeatureOp::Box {
                        id: "vertical_wall".to_string(),
                        size: [w, wall_t, wall_h],
                        center: [0.0, 0.0, 0.0],
                        attach_on: Some(AttachConstraint {
                            target_id: "base_plate".to_string(),
                            face: AttachFace::Top,
                            offset: [0.0, (d - wall_t) * 0.5, 0.0],
                        }),
                        color: None,
                        material: None,
                    },
                    FeatureOp::Cylinder {
                        id: "mounting_boss".to_string(),
                        radius: boss_r,
                        height: boss_h,
                        segments: 24,
                        center: [0.0, 0.0, 0.0],
                        attach_on: Some(AttachConstraint {
                            target_id: "base_plate".to_string(),
                            face: AttachFace::Top,
                            offset: [0.0, -d * 0.15, 0.0],
                        }),
                        color: None,
                        material: None,
                    },
                ],
                assembly: Vec::new(),
                explode_factor: 0.0,
                strict_topology: false,
                part_anchors: std::collections::HashMap::new(),
                part_anchor_axes: std::collections::HashMap::new(),
                assertions: Vec::new(),
                allow_contact: Vec::new(),
                part_densities: std::collections::HashMap::new(),
            }
        }
        "electric_motor" => {
            let asset_id = str_param(params, "asset_id", "ac_motor_jig");
            let r = f32_param(params, "body_radius", 65.0);
            let l = f32_param(params, "body_length", 150.0);
            let fins = u32_param(params, "fin_count", 16).max(4);
            let sr = f32_param(params, "shaft_radius", 14.0);
            let sl = f32_param(params, "shaft_length", 48.0);
            let end_bell_h = (l * 0.14).clamp(12.0, 28.0);
            // cooling_fin_0 extends radially to r + 5.0 + 7.0 = r + 12.0; place terminal_box outside it
            let terminal_box_clearance = 12.5;
            AssetDocument {
                asset_id,
                units: "mm".to_string(),
                coordinate_system: "right_handed_z_up".to_string(),
                material_preset: "dark_carbon".to_string(),
                ops: vec![
                    FeatureOp::Cylinder {
                        id: "stator_body".to_string(),
                        radius: r,
                        height: l,
                        segments: 32,
                        center: [0.0, 0.0, l * 0.5],
                        attach_on: None,
                        color: Some([56, 66, 78]),
                        material: Some("dark_carbon".to_string()),
                    },
                    FeatureOp::Cylinder {
                        id: "rear_end_bell".to_string(),
                        radius: r * 0.94,
                        height: end_bell_h,
                        segments: 32,
                        center: [0.0, 0.0, 0.0],
                        attach_on: Some(AttachConstraint {
                            target_id: "stator_body".to_string(),
                            face: AttachFace::Bottom,
                            offset: [0.0, 0.0, 0.0],
                        }),
                        color: Some([50, 58, 70]),
                        material: Some("dark_carbon".to_string()),
                    },
                    FeatureOp::Box {
                        id: "cooling_fin_0".to_string(),
                        size: [14.0, 4.0, l * 0.78],
                        center: [r + 5.0, 0.0, l * 0.5],
                        attach_on: None,
                        color: Some([64, 74, 86]),
                        material: Some("dark_carbon".to_string()),
                    },
                    FeatureOp::PolarArray {
                        id: "cooling_fins".to_string(),
                        source_id: "cooling_fin_0".to_string(),
                        count: fins,
                        axis: Axis3::Z,
                        center: [0.0, 0.0, l * 0.5],
                    },
                    FeatureOp::Cylinder {
                        id: "output_shaft".to_string(),
                        radius: sr,
                        height: sl,
                        segments: 24,
                        center: [0.0, 0.0, 0.0],
                        attach_on: Some(AttachConstraint {
                            target_id: "stator_body".to_string(),
                            face: AttachFace::Top,
                            offset: [0.0, 0.0, 0.0],
                        }),
                        color: Some([220, 224, 230]),
                        material: Some("chrome".to_string()),
                    },
                    FeatureOp::RoundedBox {
                        id: "terminal_box".to_string(),
                        size: [56.0, 48.0, 34.0],
                        fillet_radius: 4.0,
                        bevel_segments: 2,
                        center: [0.0, 0.0, 0.0],
                        attach_on: Some(AttachConstraint {
                            target_id: "stator_body".to_string(),
                            face: AttachFace::Right,
                            offset: [terminal_box_clearance, 0.0, 0.0],
                        }),
                        color: Some([48, 56, 66]),
                        material: Some("anodized_aluminum".to_string()),
                    },
                ],
                assembly: Vec::new(),
                explode_factor: 0.0,
                strict_topology: false,
                part_anchors: std::collections::HashMap::new(),
                part_anchor_axes: std::collections::HashMap::new(),
                assertions: Vec::new(),
                allow_contact: Vec::new(),
                part_densities: std::collections::HashMap::new(),
            }
        }
        "industrial_enclosure" => {
            let asset_id = str_param(params, "asset_id", "enclosure_jig");
            let w = f32_param(params, "width", 220.0);
            let d = f32_param(params, "depth", 160.0);
            let h = f32_param(params, "height", 120.0);
            let wt = f32_param(params, "wall_thickness", 6.0);
            let glass_w = w * 0.52;
            let led_w = (w * 0.08).clamp(6.0, 18.0);
            let led_clearance = (w * 0.03).clamp(4.0, 12.0);
            let led_x = glass_w * 0.5 + led_clearance + led_w * 0.5;

            let fin_depth = 8.0;
            let fin_thick = 4.0;
            let fin_h = h * 0.65;
            let fin_count = 5u32;
            let fin_span = d * 0.65;
            let fin_step = fin_span / ((fin_count - 1) as f32);

            AssetDocument {
                asset_id,
                units: "mm".to_string(),
                coordinate_system: "right_handed_z_up".to_string(),
                material_preset: "anodized_aluminum".to_string(),
                ops: vec![
                    FeatureOp::HollowBox {
                        id: "cabinet_shell".to_string(),
                        size: [w, d, h],
                        wall_thickness: wt,
                        open_face: AttachFace::Top,
                        center: [0.0, 0.0, h * 0.5],
                        attach_on: None,
                        color: Some([198, 206, 214]),
                        material: Some("anodized_aluminum".to_string()),
                    },
                    FeatureOp::RoundedBox {
                        id: "top_lid".to_string(),
                        size: [w + 6.0, d + 6.0, 12.0],
                        fillet_radius: 3.0,
                        bevel_segments: 2,
                        center: [0.0, 0.0, 0.0],
                        attach_on: Some(AttachConstraint {
                            target_id: "cabinet_shell".to_string(),
                            face: AttachFace::Top,
                            offset: [0.0, 0.0, 0.0],
                        }),
                        color: Some([62, 72, 84]),
                        material: Some("dark_carbon".to_string()),
                    },
                    FeatureOp::Box {
                        id: "display_glass".to_string(),
                        size: [glass_w, 4.0, h * 0.45],
                        center: [0.0, -d * 0.5 - 2.0, h * 0.55],
                        attach_on: None,
                        color: Some([18, 28, 40]),
                        material: Some("tinted_glass".to_string()),
                    },
                    FeatureOp::Box {
                        id: "status_led".to_string(),
                        size: [led_w, 4.0, 6.0],
                        center: [led_x, -d * 0.5 - 2.0, h * 0.72],
                        attach_on: None,
                        color: Some([48, 240, 110]),
                        material: Some("emissive_led".to_string()),
                    },
                    FeatureOp::Box {
                        id: "side_fin_0".to_string(),
                        size: [fin_depth, fin_thick, fin_h],
                        center: [w * 0.5 + fin_depth * 0.5, -fin_span * 0.5, h * 0.5],
                        attach_on: None,
                        color: Some([158, 166, 176]),
                        material: Some("anodized_aluminum".to_string()),
                    },
                    FeatureOp::LinearArray {
                        id: "cooling_fins_right".to_string(),
                        source_id: "side_fin_0".to_string(),
                        count: fin_count,
                        step: [0.0, fin_step, 0.0],
                    },
                    FeatureOp::Mirror {
                        id: "cooling_fins_left".to_string(),
                        source_id: "cooling_fins_right".to_string(),
                        plane: MirrorPlane::YZ,
                    },
                ],
                assembly: Vec::new(),
                explode_factor: 0.0,
                strict_topology: false,
                part_anchors: std::collections::HashMap::new(),
                part_anchor_axes: std::collections::HashMap::new(),
                assertions: Vec::new(),
                allow_contact: Vec::new(),
                part_densities: std::collections::HashMap::new(),
            }
        }
        "spur_gear" => {
            let asset_id = str_param(params, "asset_id", "spur_gear_m3_z20");
            let m = f32_param(params, "module", 3.0);
            let z = u32_param(params, "teeth", 20);
            let th = f32_param(params, "thickness", 18.0);
            let bore = f32_param(params, "bore_radius", 10.0);
            if m <= 0.0 || z < 6 || th <= 0.0 {
                return Err(format!(
                    "spur_gear requires module > 0, teeth >= 6, thickness > 0 (got m={m}, z={z}, h={th})"
                ));
            }
            let pitch_r = 0.5 * m * (z as f32);
            let root_r = (pitch_r - 1.25 * m).max(0.2 * pitch_r);
            if bore > 0.0 && bore >= root_r - 1.0 {
                return Err(format!(
                    "spur_gear bore_radius ({bore:.2}) must be < root_r - 1.0 ({:.2})",
                    root_r - 1.0
                ));
            }

            let mut ops = vec![FeatureOp::InvoluteGear {
                id: "gear_blank".to_string(),
                module: m,
                teeth: z,
                thickness: th,
                pressure_angle_deg: 20.0,
                center: [0.0, 0.0, th * 0.5],
                attach_on: None,
                color: Some([188, 194, 200]),
                material: Some("brushed_steel".to_string()),
            }];
            if bore > 0.0 {
                ops.push(FeatureOp::Cylinder {
                    id: "bore_cutter".to_string(),
                    radius: bore,
                    height: th + 8.0,
                    segments: 20,
                    center: [0.0, 0.0, th * 0.5],
                    attach_on: None,
                    color: None,
                    material: None,
                });
                ops.push(FeatureOp::Boolean {
                    id: "spur_gear_final".to_string(),
                    op: BooleanKind::Subtract,
                    target_id: "gear_blank".to_string(),
                    tool_id: "bore_cutter".to_string(),
                    consume_operands: true,
                });
            }

            AssetDocument {
                asset_id,
                units: "mm".to_string(),
                coordinate_system: "right_handed_z_up".to_string(),
                material_preset: "brushed_steel".to_string(),
                ops,
                assembly: Vec::new(),
                explode_factor: 0.0,
                strict_topology: false,
                part_anchors: std::collections::HashMap::new(),
                part_anchor_axes: std::collections::HashMap::new(),
                assertions: Vec::new(),
                allow_contact: Vec::new(),
                part_densities: std::collections::HashMap::new(),
            }
        }
        "robot_arm_link" => {
            let asset_id = str_param(params, "asset_id", "robot_link_jig");
            let len = f32_param(params, "length", 320.0);
            let jr = f32_param(params, "joint_radius", 42.0);
            let jw = f32_param(params, "joint_width", 64.0);
            if jr <= 0.0 || jw <= 0.0 || len <= 0.0 {
                return Err(
                    "robot_arm_link requires positive length, joint_radius, and joint_width"
                        .to_string(),
                );
            }
            let min_len = jr * 1.8 + 1.0;
            if len <= min_len {
                return Err(format!(
                    "robot_arm_link length ({len:.2}) must exceed joint clearance minimum ({min_len:.2})"
                ));
            }
            AssetDocument {
                asset_id,
                units: "mm".to_string(),
                coordinate_system: "right_handed_z_up".to_string(),
                material_preset: "car_paint_clearcoat".to_string(),
                ops: vec![
                    FeatureOp::Cylinder {
                        id: "joint_base".to_string(),
                        radius: jr,
                        height: jw,
                        segments: 24,
                        center: [0.0, 0.0, jw * 0.5],
                        attach_on: None,
                        color: Some([232, 118, 28]),
                        material: Some("car_paint_clearcoat".to_string()),
                    },
                    FeatureOp::Cylinder {
                        id: "joint_tip".to_string(),
                        radius: jr * 0.8,
                        height: jw * 0.85,
                        segments: 24,
                        center: [len, 0.0, jw * 0.5],
                        attach_on: None,
                        color: Some([232, 118, 28]),
                        material: Some("car_paint_clearcoat".to_string()),
                    },
                    FeatureOp::Loft {
                        id: "arm_beam".to_string(),
                        radial_segments: 20,
                        closed_caps: true,
                        color: Some([238, 128, 32]),
                        material: Some("car_paint_clearcoat".to_string()),
                        sections: vec![
                            LoftSection::SuperEllipse {
                                center: [jr * 0.6, 0.0, jw * 0.5],
                                rx: jr * 0.72,
                                ry: jw * 0.42,
                                exponent: 3.2,
                                axis: Axis3::X,
                            },
                            LoftSection::SuperEllipse {
                                center: [len * 0.5, 0.0, jw * 0.5],
                                rx: jr * 0.56,
                                ry: jw * 0.34,
                                exponent: 3.4,
                                axis: Axis3::X,
                            },
                            LoftSection::SuperEllipse {
                                center: [len - jr * 0.5, 0.0, jw * 0.5],
                                rx: jr * 0.60,
                                ry: jw * 0.36,
                                exponent: 3.2,
                                axis: Axis3::X,
                            },
                        ],
                    },
                ],
                assembly: Vec::new(),
                explode_factor: 0.0,
                strict_topology: false,
                part_anchors: std::collections::HashMap::new(),
                part_anchor_axes: std::collections::HashMap::new(),
                assertions: Vec::new(),
                allow_contact: Vec::new(),
                part_densities: std::collections::HashMap::new(),
            }
        }
        "bonsai_tree" => {
            let asset_id = str_param(params, "asset_id", "bonsai_jig");
            let s = f32_param(params, "scale", 1.0).max(0.1);
            let leaf_count = u32_param(params, "leaf_count", 2000);
            let seed = u64_param(params, "seed", 42026);
            let leaf_color = rgb_param(params, "leaf_color", [174, 58, 44]);
            let bark_color = rgb_param(params, "bark_color", [104, 76, 54]);
            let sc = |pts: &[[f32; 3]]| -> Vec<[f32; 3]> {
                pts.iter().map(|p| [p[0] * s, p[1] * s, p[2] * s]).collect()
            };
            let sr = |rs: &[f32]| -> Vec<f32> { rs.iter().map(|r| r * s).collect() };

            AssetDocument {
                asset_id,
                units: "mm".to_string(),
                coordinate_system: "right_handed_z_up".to_string(),
                material_preset: "bonsai_organic".to_string(),
                ops: vec![
                    FeatureOp::SplineTubeSweep {
                        id: "trunk".to_string(),
                        control_points: sc(&[[0.0, 0.0, 0.0], [8.0, -4.0, 35.0], [-12.0, 10.0, 75.0], [6.0, 16.0, 115.0], [-4.0, 8.0, 150.0]]),
                        radii: sr(&[14.0, 10.5, 7.8, 5.2, 2.8]),
                        radial_segments: 8,
                        subdivisions: 6,
                        color: Some(bark_color),
                        material: None,
                    },
                    FeatureOp::SplineTubeSweep {
                        id: "branch_left".to_string(),
                        control_points: sc(&[[-8.0, 7.0, 68.0], [-34.0, 18.0, 86.0], [-62.0, 22.0, 94.0], [-84.0, 16.0, 102.0]]),
                        radii: sr(&[5.5, 3.8, 2.4, 1.1]),
                        radial_segments: 6,
                        subdivisions: 4,
                        color: Some(bark_color),
                        material: None,
                    },
                    FeatureOp::SplineTubeSweep {
                        id: "branch_right".to_string(),
                        control_points: sc(&[[4.0, 12.0, 96.0], [32.0, -6.0, 112.0], [60.0, -18.0, 120.0], [82.0, -12.0, 126.0]]),
                        radii: sr(&[4.6, 3.2, 2.0, 1.0]),
                        radial_segments: 6,
                        subdivisions: 4,
                        color: Some(bark_color),
                        material: None,
                    },
                    FeatureOp::SplineTubeSweep {
                        id: "branch_crown".to_string(),
                        control_points: sc(&[[-4.0, 8.0, 142.0], [-18.0, -14.0, 164.0], [6.0, -22.0, 182.0], [24.0, -8.0, 194.0]]),
                        radii: sr(&[3.2, 2.2, 1.5, 0.8]),
                        radial_segments: 6,
                        subdivisions: 4,
                        color: Some(bark_color),
                        material: None,
                    },
                    FeatureOp::BotanicalLeafPrototype {
                        id: "maple_leaf".to_string(),
                        length: 14.0 * s,
                        width: 9.5 * s,
                        serration_freq: 6.0,
                        fold_angle_deg: 24.0,
                        curl_deg: 18.0,
                        length_segments: 16,
                        color: Some(leaf_color),
                    },
                    FeatureOp::InstancedScatter {
                        prototype_id: "maple_leaf".to_string(),
                        transforms: Vec::new(),
                        procedural: Some(ProceduralScatter {
                            count: leaf_count,
                            seed,
                            branch_ids: vec![
                                "branch_left".to_string(),
                                "branch_right".to_string(),
                                "branch_crown".to_string(),
                                "trunk".to_string(),
                            ],
                            t_min: 0.35,
                            t_max: 1.0,
                            radial_offset: 14.0 * s,
                            scale_range: [0.72, 1.28],
                            base_color: leaf_color,
                            color_jitter: 22,
                        }),
                    },
                ],
                assembly: Vec::new(),
                explode_factor: 0.0,
                strict_topology: false,
                part_anchors: std::collections::HashMap::new(),
                part_anchor_axes: std::collections::HashMap::new(),
                assertions: Vec::new(),
                allow_contact: Vec::new(),
                part_densities: std::collections::HashMap::new(),
            }
        }
        other => {
            return Err(format!(
                "Unknown jig '{other}'. Available jigs: pipe_flange, mounting_bracket, electric_motor, industrial_enclosure, spur_gear, robot_arm_link, bonsai_tree"
            ));
        }
    };

    doc.validate()?;
    Ok(doc)
}
