//! Declarative feature-tree schema for MechCore-RS v0.3 (Industrial Edition).
//!
//! Strictly zero-texture: no UV coordinates, texture paths, or image samplers exist in the schema.
//! Supports industrial Loft (SuperEllipse / NACA 4-digit Airfoil / Polygon), Revolve, Extrude,
//! Mirror, LinearArray, PolarArray, relative `attach_on` placement, and per-op procedural materials.

use serde::{Deserialize, Serialize};

fn default_units() -> String {
    "mm".to_string()
}

fn default_coordinate_system() -> String {
    "right_handed_z_up".to_string()
}

fn default_material_preset() -> String {
    "brushed_steel".to_string()
}

fn default_hole_segments() -> u32 {
    12
}

fn default_subdivisions() -> u32 {
    8
}

fn default_leaf_segments() -> u32 {
    8
}

fn default_loft_segments() -> u32 {
    24
}

fn default_revolve_segments() -> u32 {
    24
}

fn default_true() -> bool {
    true
}

fn default_exponent() -> f32 {
    2.0
}

fn default_camber_pos() -> f32 {
    40.0
}

fn default_t_min() -> f32 {
    0.25
}

fn default_t_max() -> f32 {
    1.0
}

fn default_radial_offset() -> f32 {
    3.5
}

fn default_scale_range() -> [f32; 2] {
    [0.75, 1.25]
}

fn default_color_jitter() -> u8 {
    18
}

fn default_bevel_segments() -> u32 {
    2
}

fn default_pressure_angle() -> f32 {
    20.0
}

fn default_coil_segments() -> u32 {
    10
}

fn default_open_top() -> AttachFace {
    AttachFace::Top
}

/// External mesh format supported for bidirectional import (UVs stripped on load).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ImportFormat {
    Stl,
    Obj,
}

/// 3D CSG Boolean operation kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BooleanKind {
    Union,
    Subtract,
    Intersect,
}

/// Principal 3D coordinate axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Axis3 {
    X,
    Y,
    Z,
}

fn default_axis_x() -> Axis3 {
    Axis3::X
}

fn default_axis_y() -> Axis3 {
    Axis3::Y
}

fn default_axis_z() -> Axis3 {
    Axis3::Z
}

/// Symmetry reflection plane for `Mirror`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirrorPlane {
    /// Reflect across X=0 (left/right symmetry when X is lateral)
    YZ,
    /// Reflect across Y=0 (left/right symmetry when X is longitudinal forward, e.g. aircraft/car)
    XZ,
    /// Reflect across Z=0 (top/bottom symmetry)
    XY,
}

/// Cross-section station definition for multi-section `Loft` (inspired by NASA OpenVSP & DrivAerNet++).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "shape")]
pub enum LoftSection {
    /// Super-ellipse `|u/rx|^n + |v/ry|^n = 1` (`n=2` ellipse/fuselage, `n=3.5..6` squircle/car body).
    SuperEllipse {
        center: [f32; 3],
        rx: f32,
        ry: f32,
        #[serde(default = "default_exponent")]
        exponent: f32,
        #[serde(default = "default_axis_x")]
        axis: Axis3,
    },
    /// Analytical NASA NACA 4-digit airfoil section for aircraft wings, stabilizers, and UAVs.
    NacaAirfoil {
        origin: [f32; 3],
        chord: f32,
        thickness_pct: f32,
        #[serde(default)]
        camber_pct: f32,
        #[serde(default = "default_camber_pos")]
        camber_pos_pct: f32,
        #[serde(default)]
        twist_deg: f32,
        #[serde(default = "default_axis_y")]
        span_axis: Axis3,
    },
    /// Custom closed 3D polygon ring resampled uniformly during lofting.
    Polygon { points: Vec<[f32; 3]> },
}

/// Face on an existing target part for relative spatial attachment (Z-up right-handed).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AttachFace {
    Top,
    Bottom,
    Left,
    Right,
    Front,
    Back,
    Center,
}

/// Relative placement constraint attaching a primitive flush against a named target part's face.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttachConstraint {
    pub target_id: String,
    pub face: AttachFace,
    #[serde(default)]
    pub offset: [f32; 3],
}

fn default_scale_one() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

fn default_sdf_resolution() -> u32 {
    48
}

fn default_winding_resolution() -> u32 {
    32
}

fn default_winding_threshold() -> f32 {
    0.45
}

/// Signed-distance-field primitive tree consumed by the QEF dual-contouring kernel.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "node")]
pub enum SdfNode {
    Sphere {
        center: [f32; 3],
        radius: f32,
    },
    Box {
        center: [f32; 3],
        size: [f32; 3],
        #[serde(default)]
        radius: f32,
    },
    Cylinder {
        center: [f32; 3],
        radius: f32,
        height: f32,
    },
    Capsule {
        a: [f32; 3],
        b: [f32; 3],
        radius: f32,
    },
    Torus {
        center: [f32; 3],
        major_radius: f32,
        minor_radius: f32,
    },
    GyroidLattice {
        period: f32,
        thickness: f32,
    },
    Union {
        a: Box<SdfNode>,
        b: Box<SdfNode>,
    },
    Subtract {
        a: Box<SdfNode>,
        b: Box<SdfNode>,
    },
    Intersect {
        a: Box<SdfNode>,
        b: Box<SdfNode>,
    },
    SmoothUnion {
        a: Box<SdfNode>,
        b: Box<SdfNode>,
        radius: f32,
    },
    SmoothSubtract {
        a: Box<SdfNode>,
        b: Box<SdfNode>,
        radius: f32,
    },
    SmoothIntersect {
        a: Box<SdfNode>,
        b: Box<SdfNode>,
        radius: f32,
    },
    Shell {
        child: Box<SdfNode>,
        thickness: f32,
    },
    Translate {
        child: Box<SdfNode>,
        offset: [f32; 3],
    },
}

fn deserialize_feature_ops<'de, D>(deserializer: D) -> Result<Vec<FeatureOp>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let mut values = Vec::<serde_json::Value>::deserialize(deserializer)?;
    for value in &mut values {
        let Some(map) = value.as_object_mut() else {
            continue;
        };
        if !map.contains_key("type") {
            if let Some(tag) = map.get("op").cloned() {
                map.insert("type".to_string(), tag);
            }
        }
    }
    values
        .into_iter()
        .map(serde_json::from_value::<FeatureOp>)
        .collect::<Result<Vec<_>, _>>()
        .map_err(serde::de::Error::custom)
}

/// Kinematic joint specification for multi-level industrial assemblies.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum JointSpec {
    Fixed,
    Revolute {
        axis: Axis3,
        #[serde(default)]
        pivot: [f32; 3],
        #[serde(default)]
        angle_deg: f32,
        #[serde(default)]
        limits_deg: Option<[f32; 2]>,
    },
    Prismatic {
        axis: Axis3,
        #[serde(default)]
        travel: f32,
        #[serde(default)]
        limits: Option<[f32; 2]>,
    },
}

/// Named Mate Connector alignment (inspired by Onshape / FreeCAD Assembly4 / OndselSolver).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MateConstraint {
    pub parent_anchor: String,
    pub child_anchor: String,
}

/// Hierarchical assembly node supporting sub-assemblies, part reuse, FK joints, and exploded views.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssemblyNode {
    pub id: String,
    #[serde(default)]
    pub parent_id: Option<String>,
    #[serde(default)]
    pub part_id: Option<String>,
    #[serde(default)]
    pub translation: [f32; 3],
    #[serde(default)]
    pub rotation_deg: [f32; 3],
    #[serde(default = "default_scale_one")]
    pub scale: [f32; 3],
    #[serde(default)]
    pub joint: Option<JointSpec>,
    #[serde(default)]
    pub explode_dir: [f32; 3],
    /// Optional named mate connector snapping child_anchor onto parent_anchor.
    #[serde(default)]
    pub mate: Option<MateConstraint>,
}

/// Top-level declarative asset document compiled in one shot by `mechcore-kernel`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssetDocument {
    pub asset_id: String,
    #[serde(default = "default_units")]
    pub units: String,
    #[serde(default = "default_coordinate_system")]
    pub coordinate_system: String,
    #[serde(default = "default_material_preset")]
    pub material_preset: String,
    #[serde(deserialize_with = "deserialize_feature_ops")]
    pub ops: Vec<FeatureOp>,
    /// Optional hierarchical assembly tree with FK joints, part reuse, and exploded-view offsets.
    #[serde(default)]
    pub assembly: Vec<AssemblyNode>,
    /// Exploded-view factor (`0.0` = assembled, `1.0` = exploded).
    #[serde(default)]
    pub explode_factor: f32,
    /// When true, transactional Arc rollback aborts compilation if a Boolean produces invalid geometry.
    #[serde(default)]
    pub strict_topology: bool,
    /// Optional named mate anchor points per part (`part_id -> { anchor_name -> [x,y,z] }`).
    #[serde(default)]
    pub part_anchors: std::collections::HashMap<String, std::collections::HashMap<String, [f32; 3]>>,
    /// Optional per-part custom density overrides in g/cm^3 (`part_id -> density`).
    #[serde(default)]
    pub part_densities: std::collections::HashMap<String, f32>,
}

/// Individual GPU instance transform + vertex color tint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstanceTransform {
    pub position: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
    pub color: [u8; 3],
}

/// Deterministic procedural scatter descriptor for GPU instancing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProceduralScatter {
    pub count: u32,
    pub seed: u64,
    pub branch_ids: Vec<String>,
    #[serde(default = "default_t_min")]
    pub t_min: f32,
    #[serde(default = "default_t_max")]
    pub t_max: f32,
    #[serde(default = "default_radial_offset")]
    pub radial_offset: f32,
    #[serde(default = "default_scale_range")]
    pub scale_range: [f32; 2],
    pub base_color: [u8; 3],
    #[serde(default = "default_color_jitter")]
    pub color_jitter: u8,
}

/// Declarative geometric operations supported by MechCore-RS v0.3.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum FeatureOp {
    Cylinder {
        id: String,
        radius: f32,
        height: f32,
        segments: u32,
        #[serde(default)]
        center: [f32; 3],
        #[serde(default)]
        attach_on: Option<AttachConstraint>,
        #[serde(default)]
        color: Option<[u8; 3]>,
        #[serde(default)]
        material: Option<String>,
    },
    Box {
        id: String,
        size: [f32; 3],
        #[serde(default)]
        center: [f32; 3],
        #[serde(default)]
        attach_on: Option<AttachConstraint>,
        #[serde(default)]
        color: Option<[u8; 3]>,
        #[serde(default)]
        material: Option<String>,
    },
    Cone {
        id: String,
        bottom_radius: f32,
        #[serde(default)]
        top_radius: f32,
        height: f32,
        segments: u32,
        #[serde(default)]
        center: [f32; 3],
        #[serde(default)]
        attach_on: Option<AttachConstraint>,
        #[serde(default)]
        color: Option<[u8; 3]>,
        #[serde(default)]
        material: Option<String>,
    },
    Torus {
        id: String,
        major_radius: f32,
        minor_radius: f32,
        major_segments: u32,
        minor_segments: u32,
        #[serde(default)]
        center: [f32; 3],
        #[serde(default)]
        attach_on: Option<AttachConstraint>,
        #[serde(default)]
        color: Option<[u8; 3]>,
        #[serde(default)]
        material: Option<String>,
    },
    PolarHolePattern {
        target_id: String,
        count: u32,
        bolt_circle_radius: f32,
        hole_radius: f32,
        height: f32,
        #[serde(default = "default_hole_segments")]
        hole_segments: u32,
        #[serde(default)]
        center_bore_radius: Option<f32>,
    },
    /// Multi-section aerodynamic/industrial loft (fuselage, wings, car body, ducts).
    Loft {
        id: String,
        sections: Vec<LoftSection>,
        #[serde(default = "default_loft_segments")]
        radial_segments: u32,
        #[serde(default = "default_true")]
        closed_caps: bool,
        #[serde(default)]
        color: Option<[u8; 3]>,
        #[serde(default)]
        material: Option<String>,
    },
    /// 360-degree revolution of a 2D `[radius, axial]` profile around `axis` (tires, rims, nacelles).
    Revolve {
        id: String,
        profile: Vec<[f32; 2]>,
        #[serde(default = "default_revolve_segments")]
        segments: u32,
        #[serde(default = "default_axis_y")]
        axis: Axis3,
        #[serde(default)]
        center: [f32; 3],
        #[serde(default)]
        color: Option<[u8; 3]>,
        #[serde(default)]
        material: Option<String>,
    },
    /// Extrusion of a closed 2D polygon along Z (spoilers, brackets, chassis profiles).
    /// Sweeps an arbitrary 2D closed profile (square tube, I-beam, T-slot, seal) along a 3D path.
    ProfileSweep {
        id: String,
        profile: Vec<[f32; 2]>,
        path: Vec<[f32; 3]>,
        #[serde(default = "default_true")]
        closed_caps: bool,
        #[serde(default)]
        color: Option<[u8; 3]>,
        #[serde(default)]
        material: Option<String>,
    },
    Extrude {
        id: String,
        polygon: Vec<[f32; 2]>,
        height: f32,
        #[serde(default)]
        center: [f32; 3],
        #[serde(default)]
        attach_on: Option<AttachConstraint>,
        #[serde(default)]
        color: Option<[u8; 3]>,
        #[serde(default)]
        material: Option<String>,
    },
    /// Symmetric mirror of an already-built named part across `plane` (wings, wheels, headlights).
    Mirror {
        id: String,
        source_id: String,
        plane: MirrorPlane,
    },
    /// Linear pattern duplicating an already-built part `count` times (including original = index 0).
    LinearArray {
        id: String,
        source_id: String,
        count: u32,
        step: [f32; 3],
    },
    /// Circular pattern duplicating an already-built part around `axis` through `center`.
    PolarArray {
        id: String,
        source_id: String,
        count: u32,
        #[serde(default = "default_axis_z")]
        axis: Axis3,
        #[serde(default)]
        center: [f32; 3],
    },
    /// Chamfered (`bevel_segments=1`) or filleted (`bevel_segments>=2`) industrial box.
    RoundedBox {
        id: String,
        size: [f32; 3],
        fillet_radius: f32,
        #[serde(default = "default_bevel_segments")]
        bevel_segments: u32,
        #[serde(default)]
        center: [f32; 3],
        #[serde(default)]
        attach_on: Option<AttachConstraint>,
        #[serde(default)]
        color: Option<[u8; 3]>,
        #[serde(default)]
        material: Option<String>,
    },
    /// Thin-walled hollow industrial enclosure (5 walls + 1 open access face).
    HollowBox {
        id: String,
        size: [f32; 3],
        wall_thickness: f32,
        #[serde(default = "default_open_top")]
        open_face: AttachFace,
        #[serde(default)]
        center: [f32; 3],
        #[serde(default)]
        attach_on: Option<AttachConstraint>,
        #[serde(default)]
        color: Option<[u8; 3]>,
        #[serde(default)]
        material: Option<String>,
    },
    /// Analytical standard involute spur gear extruded along Z.
    InvoluteGear {
        id: String,
        module: f32,
        teeth: u32,
        thickness: f32,
        #[serde(default = "default_pressure_angle")]
        pressure_angle_deg: f32,
        #[serde(default)]
        center: [f32; 3],
        #[serde(default)]
        attach_on: Option<AttachConstraint>,
        #[serde(default)]
        color: Option<[u8; 3]>,
        #[serde(default)]
        material: Option<String>,
    },
    /// 3D helical spring, screw coil, or heat-exchanger tube along Z.
    HelixCoil {
        id: String,
        major_radius: f32,
        wire_radius: f32,
        turns: f32,
        pitch: f32,
        #[serde(default = "default_coil_segments")]
        radial_segments: u32,
        #[serde(default)]
        center: [f32; 3],
        #[serde(default)]
        color: Option<[u8; 3]>,
        #[serde(default)]
        material: Option<String>,
    },
    /// Pure-Rust 3D CSG Boolean (`Union`, `Subtract`, `Intersect`) between two previously built parts.
    /// Bidirectional import of external `.stl` (binary/ASCII) or `.obj` mesh (0 UV enforced).
    ImportMesh {
        id: String,
        format: ImportFormat,
        #[serde(default)]
        path: Option<String>,
        #[serde(default)]
        inline_text: Option<String>,
        #[serde(default = "default_scale_one")]
        scale: [f32; 3],
        #[serde(default)]
        center: [f32; 3],
        #[serde(default)]
        color: Option<[u8; 3]>,
        #[serde(default)]
        material: Option<String>,
    },
    /// Implicit Signed Distance Field (SDF) + QEF Dual Contouring for smooth fillets & Gyroid lattices.
    SdfField {
        id: String,
        field: SdfNode,
        bounds_min: [f32; 3],
        bounds_max: [f32; 3],
        #[serde(default = "default_sdf_resolution")]
        resolution: u32,
        #[serde(default)]
        color: Option<[u8; 3]>,
        #[serde(default)]
        material: Option<String>,
    },
    /// Fault-tolerant Generalized Winding Number (GWN) watertight reconstruction for dirty/open meshes.
    WindingRepair {
        id: String,
        source_id: String,
        #[serde(default = "default_winding_resolution")]
        resolution: u32,
        #[serde(default = "default_winding_threshold")]
        threshold: f32,
        #[serde(default = "default_true")]
        consume_source: bool,
        #[serde(default)]
        color: Option<[u8; 3]>,
        #[serde(default)]
        material: Option<String>,
    },
    Boolean {
        id: String,
        op: BooleanKind,
        target_id: String,
        tool_id: String,
        #[serde(default = "default_true")]
        consume_operands: bool,
    },
    SplineTubeSweep {
        id: String,
        control_points: Vec<[f32; 3]>,
        radii: Vec<f32>,
        radial_segments: u32,
        #[serde(default = "default_subdivisions")]
        subdivisions: u32,
        #[serde(default)]
        color: Option<[u8; 3]>,
        #[serde(default)]
        material: Option<String>,
    },
    BotanicalLeafPrototype {
        id: String,
        length: f32,
        width: f32,
        serration_freq: f32,
        fold_angle_deg: f32,
        curl_deg: f32,
        #[serde(default = "default_leaf_segments")]
        length_segments: u32,
        #[serde(default)]
        color: Option<[u8; 3]>,
    },
    InstancedScatter {
        prototype_id: String,
        #[serde(default)]
        transforms: Vec<InstanceTransform>,
        #[serde(default)]
        procedural: Option<ProceduralScatter>,
    },
}

impl AssetDocument {
    /// Validates semantic and geometric invariants before compilation.
    pub fn validate(&self) -> Result<(), String> {
        if self.asset_id.trim().is_empty() {
            return Err("asset_id must not be empty".to_string());
        }
        if self.ops.is_empty() {
            return Err("ops must contain at least one FeatureOp".to_string());
        }
        for (idx, op) in self.ops.iter().enumerate() {
            match op {
                FeatureOp::Cylinder { id, radius, height, segments, .. } => {
                    if id.is_empty() || *radius <= 0.0 || *height <= 0.0 || *segments < 3 {
                        return Err(format!("op[{idx}] invalid Cylinder '{id}'"));
                    }
                }
                FeatureOp::Box { id, size, .. } => {
                    if id.is_empty() || size[0] <= 0.0 || size[1] <= 0.0 || size[2] <= 0.0 {
                        return Err(format!("op[{idx}] invalid Box '{id}'"));
                    }
                }
                FeatureOp::Cone { id, bottom_radius, top_radius, height, segments, .. } => {
                    if id.is_empty()
                        || *bottom_radius < 0.0
                        || *top_radius < 0.0
                        || (*bottom_radius + *top_radius) <= 0.0
                        || *height <= 0.0
                        || *segments < 3
                    {
                        return Err(format!("op[{idx}] invalid Cone '{id}'"));
                    }
                }
                FeatureOp::Torus { id, major_radius, minor_radius, major_segments, minor_segments, .. } => {
                    if id.is_empty() || *major_radius <= 0.0 || *minor_radius <= 0.0 || *major_segments < 3 || *minor_segments < 3 {
                        return Err(format!("op[{idx}] invalid Torus '{id}'"));
                    }
                }
                FeatureOp::PolarHolePattern { target_id, count, bolt_circle_radius, hole_radius, height, hole_segments, center_bore_radius } => {
                    if target_id.is_empty() || *count == 0 || *bolt_circle_radius <= 0.0 || *hole_radius <= 0.0 || *height <= 0.0 || *hole_segments < 4 {
                        return Err(format!("op[{idx}] invalid PolarHolePattern"));
                    }
                    if let Some(bore) = center_bore_radius {
                        if *bore < 0.0 || *bore + *hole_radius >= *bolt_circle_radius {
                            return Err(format!("op[{idx}] PolarHolePattern center_bore_radius overlaps bolt holes"));
                        }
                    }
                }
                FeatureOp::Loft { id, sections, radial_segments, .. } => {
                    if id.is_empty() || sections.len() < 2 || *radial_segments < 6 {
                        return Err(format!("op[{idx}] Loft '{id}' requires >= 2 sections and radial_segments >= 6"));
                    }
                }
                FeatureOp::Revolve { id, profile, segments, .. } => {
                    if id.is_empty() || profile.len() < 2 || *segments < 6 {
                        return Err(format!("op[{idx}] Revolve '{id}' requires >= 2 profile points and segments >= 6"));
                    }
                }
                FeatureOp::ProfileSweep { id, profile, path, .. } => {
                    if id.is_empty() || profile.len() < 3 || path.len() < 2 {
                        return Err(format!("op[{idx}] ProfileSweep '{id}' requires >= 3 profile points and >= 2 path points"));
                    }
                }
                FeatureOp::Extrude { id, polygon, height, .. } => {
                    if id.is_empty() || polygon.len() < 3 || *height <= 0.0 {
                        return Err(format!("op[{idx}] Extrude '{id}' requires >= 3 polygon vertices and positive height"));
                    }
                }
                FeatureOp::Mirror { id, source_id, .. } => {
                    if id.is_empty() || source_id.is_empty() {
                        return Err(format!("op[{idx}] Mirror requires id and source_id"));
                    }
                }
                FeatureOp::LinearArray { id, source_id, count, .. } => {
                    if id.is_empty() || source_id.is_empty() || *count < 2 {
                        return Err(format!("op[{idx}] LinearArray '{id}' requires count >= 2"));
                    }
                }
                FeatureOp::PolarArray { id, source_id, count, .. } => {
                    if id.is_empty() || source_id.is_empty() || *count < 2 {
                        return Err(format!("op[{idx}] PolarArray '{id}' requires count >= 2"));
                    }
                }
                FeatureOp::RoundedBox { id, size, fillet_radius, .. } => {
                    if id.is_empty() || size[0] <= 0.0 || size[1] <= 0.0 || size[2] <= 0.0 || *fillet_radius <= 0.0 {
                        return Err(format!("op[{idx}] invalid RoundedBox '{id}'"));
                    }
                }
                FeatureOp::HollowBox { id, size, wall_thickness, .. } => {
                    if id.is_empty() || size[0] <= 0.0 || size[1] <= 0.0 || size[2] <= 0.0 || *wall_thickness <= 0.0 {
                        return Err(format!("op[{idx}] invalid HollowBox '{id}'"));
                    }
                }
                FeatureOp::InvoluteGear { id, module, teeth, thickness, .. } => {
                    if id.is_empty() || *module <= 0.0 || *teeth < 6 || *thickness <= 0.0 {
                        return Err(format!("op[{idx}] invalid InvoluteGear '{id}'"));
                    }
                }
                FeatureOp::HelixCoil { id, major_radius, wire_radius, turns, pitch, .. } => {
                    if id.is_empty() || *major_radius <= 0.0 || *wire_radius <= 0.0 || *turns <= 0.0 || *pitch <= 0.0 {
                        return Err(format!("op[{idx}] invalid HelixCoil '{id}'"));
                    }
                }
                FeatureOp::ImportMesh { id, path, inline_text, .. } => {
                    if id.is_empty() || (path.is_none() && inline_text.is_none()) {
                        return Err(format!("op[{idx}] ImportMesh '{id}' requires path or inline_text"));
                    }
                }
                FeatureOp::SdfField { id, bounds_min, bounds_max, resolution, .. } => {
                    if id.is_empty()
                        || bounds_max[0] <= bounds_min[0]
                        || bounds_max[1] <= bounds_min[1]
                        || bounds_max[2] <= bounds_min[2]
                        || *resolution < 12
                    {
                        return Err(format!("op[{idx}] invalid SdfField '{id}'"));
                    }
                }
                FeatureOp::WindingRepair { id, source_id, resolution, threshold, .. } => {
                    if id.is_empty() || source_id.is_empty() || *resolution < 12 || *threshold <= 0.05 || *threshold >= 0.95 {
                        return Err(format!("op[{idx}] invalid WindingRepair '{id}'"));
                    }
                }
                FeatureOp::Boolean { id, target_id, tool_id, .. } => {
                    if id.is_empty() || target_id.is_empty() || tool_id.is_empty() {
                        return Err(format!("op[{idx}] Boolean '{id}' requires id, target_id, and tool_id"));
                    }
                }
                FeatureOp::SplineTubeSweep { id, control_points, radii, radial_segments, .. } => {
                    if id.is_empty() || control_points.len() < 2 || control_points.len() != radii.len() || *radial_segments < 3 {
                        return Err(format!("op[{idx}] invalid SplineTubeSweep '{id}'"));
                    }
                }
                FeatureOp::BotanicalLeafPrototype { id, length, width, length_segments, .. } => {
                    if id.is_empty() || *length <= 0.0 || *width <= 0.0 || *length_segments < 2 {
                        return Err(format!("op[{idx}] invalid BotanicalLeafPrototype '{id}'"));
                    }
                }
                FeatureOp::InstancedScatter { prototype_id, transforms, procedural } => {
                    if prototype_id.is_empty() || (transforms.is_empty() && procedural.is_none()) {
                        return Err(format!("op[{idx}] invalid InstancedScatter '{prototype_id}'"));
                    }
                }
            }
        }
        Ok(())
    }
}
