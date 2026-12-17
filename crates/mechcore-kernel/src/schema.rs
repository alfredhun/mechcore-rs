//! Declarative feature-tree schema for MechCore-RS v1.5.7 (Industrial Edition).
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

fn default_sharp_angle() -> f32 {
    30.0
}

fn default_normal_tol() -> f32 {
    25.0
}

fn default_selector_top_rim() -> SemanticSelector {
    SemanticSelector::TopRim
}

fn default_selector_top() -> SemanticSelector {
    SemanticSelector::Top
}

/// Topological semantic selector for edges and faces in mesh bevel/shell operators.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SemanticSelector {
    All,
    Top,
    Bottom,
    Sides,
    TopRim,
    BottomRim,
    OuterRim,
    Vertical,
    Horizontal,
    SharpEdges {
        #[serde(default = "default_sharp_angle")]
        min_angle_deg: f32,
    },
    ByNormal {
        dir: [f32; 3],
        #[serde(default = "default_normal_tol")]
        tolerance_deg: f32,
    },
    ZRange {
        min_z: f32,
        max_z: f32,
    },
    /// Deterministic topological edge selector matching canonical `"faceA|faceB"` names
    /// (supports `*` wildcards such as `"*.bore_cyl|*.top"` or `"part.cyl|part.top"`).
    NamedEdge {
        name: String,
    },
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

/// Signed-distance-field primitive tree consumed by the marching-tetrahedra SDF kernel.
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

fn default_collision_margin() -> f32 {
    0.05
}

/// Geometric alignment mode for a named Mate Connector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum MateKind {
    /// Legacy point-to-point translation alignment only (no automatic rotation).
    #[default]
    Point,
    /// Align child anchor axis parallel (+p_axis) to parent anchor axis + offset along p_axis.
    Coaxial,
    /// Align child anchor axis anti-parallel (-p_axis) for face-to-face mating + gap along p_axis.
    Coplanar,
    /// Align child anchor axis parallel (+p_axis) for flush coplanar alignment + offset along p_axis.
    Flush,
    /// Align child anchor axis anti-parallel (-p_axis) and seat concentric faces with optional gap.
    ConcentricSeat,
}

/// Named Mate Connector alignment (supports point, coaxial, coplanar, flush, and concentric seat).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MateConstraint {
    pub parent_anchor: String,
    pub child_anchor: String,
    #[serde(default)]
    pub kind: MateKind,
    #[serde(default)]
    pub offset_mm: f32,
}

/// Linear kinematic coupling: `driven_value = driver_value * ratio + offset`.
/// Covers gear ratios (deg->deg), rack-and-pinion (deg->mm), and leadscrews (deg->mm).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JointCoupling {
    pub driver_node_id: String,
    pub ratio: f32,
    #[serde(default)]
    pub offset: f32,
}

/// Declarative motion-envelope assertion verified across all sampled joint poses.
fn default_connected_gap() -> f32 {
    0.2
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AxisAlign {
    /// Axis index: 0 = X, 1 = Y, 2 = Z.
    pub axis: u8,
    /// Alignment anchor mode: "min", "center", or "max".
    pub mode: String,
    #[serde(default)]
    pub offset_mm: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RelationalPlacement {
    #[serde(default)]
    pub target_node_id: Option<String>,
    #[serde(default)]
    pub on_face: Option<String>,
    #[serde(default)]
    pub gap_mm: f32,
    #[serde(default)]
    pub aligns: Vec<AxisAlign>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum MotionAssertion {
    NoCollision {
        #[serde(default = "default_collision_margin")]
        margin_mm: f32,
    },
    MinClearance {
        part_a: String,
        part_b: String,
        min_mm: f32,
    },
    Connected {
        #[serde(default = "default_connected_gap")]
        max_gap_mm: f32,
    },
}

/// Hierarchical assembly node supporting sub-assemblies, part reuse, FK joints, couplings, and exploded views.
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
    /// Optional kinematic coupling driven by another joint node (gear, rack-pinion, screw).
    #[serde(default)]
    pub coupling: Option<JointCoupling>,
    /// Optional zero-anchor relational placement (`on` face stacking / `align` axis bounds).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relational: Option<RelationalPlacement>,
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
    /// Optional unit axis/normal vectors per named anchor (`part_id -> { anchor_name -> [nx,ny,nz] }`).
    #[serde(default)]
    pub part_anchor_axes: std::collections::HashMap<String, std::collections::HashMap<String, [f32; 3]>>,
    /// Optional per-part custom density overrides in g/cm^3 (`part_id -> density`).
    #[serde(default)]
    pub part_densities: std::collections::HashMap<String, f32>,
    /// Declarative motion-envelope assertions checked across joint travel ranges.
    #[serde(default)]
    pub assertions: Vec<MotionAssertion>,
    /// Optional list of part pairs explicitly permitted to overlap (e.g., press-fits or threaded fasteners).
    #[serde(default)]
    pub allow_contact: Vec<[String; 2]>,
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

/// Declarative geometric operations supported by MechCore-RS v1.5.7.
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
    /// Extrusion of a closed 2D polygon along Z (spoilers, brackets, chassis profiles).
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
    /// Implicit Signed Distance Field (SDF) + Marching Tetrahedra for smooth fillets & Gyroid lattices.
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
    /// Pure-Rust 3D CSG Boolean (`Union`, `Subtract`, `Intersect`) between two previously built parts.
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
    /// Loop subdivision surface smoothing with crease-angle preservation.
    Subdivide {
        id: String,
        source_id: String,
        #[serde(default = "default_subdiv_levels")]
        levels: u32,
        #[serde(default = "default_crease_deg")]
        crease_angle_deg: f32,
    },
    /// General mesh edge bevel / chamfer operator driven by a semantic selector.
    MeshBevel {
        id: String,
        source_id: String,
        #[serde(default = "default_selector_top_rim")]
        selector: SemanticSelector,
        width: f32,
        #[serde(default = "default_bevel_segments")]
        segments: u32,
        #[serde(default = "default_true")]
        consume_source: bool,
    },
    /// General mesh shelling / hollowing operator with an open-face semantic selector.
    MeshShell {
        id: String,
        source_id: String,
        #[serde(default = "default_selector_top")]
        open_selector: SemanticSelector,
        wall_thickness: f32,
        #[serde(default = "default_true")]
        consume_source: bool,
    },
    /// Topology-preserving QEM (Quadric Error Metrics) mesh simplification / decimation operator.
    MeshSimplify {
        id: String,
        source_id: String,
        #[serde(default = "default_simplify_ratio")]
        target_ratio: f32,
        #[serde(default = "default_simplify_max_error")]
        max_error: f32,
        #[serde(default = "default_true")]
        preserve_boundaries: bool,
        #[serde(default = "default_crease_deg")]
        crease_angle_deg: f32,
        #[serde(default = "default_true")]
        consume_source: bool,
    },
}

fn default_simplify_ratio() -> f32 {
    0.5
}

fn default_simplify_max_error() -> f32 {
    0.1
}

fn default_subdiv_levels() -> u32 {
    1
}

fn default_crease_deg() -> f32 {
    42.0
}

const MAX_SEGMENTS: u32 = 2048;
const MAX_TORUS_QUADS: u64 = 262_144;
const MAX_ARRAY_COUNT: u32 = 10_000;

#[inline]
fn is_pos_finite(v: f32) -> bool {
    v.is_finite() && v > 0.0
}

#[inline]
fn is_nonneg_finite(v: f32) -> bool {
    v.is_finite() && v >= 0.0
}

#[inline]
fn is_finite_vec3(v: [f32; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
fn is_finite_vec2(v: [f32; 2]) -> bool {
    v[0].is_finite() && v[1].is_finite()
}

#[inline]
fn attach_offset_finite(attach: &Option<AttachConstraint>) -> bool {
    attach.as_ref().map_or(true, |a| is_finite_vec3(a.offset))
}

fn is_valid_semantic_selector(selector: &SemanticSelector) -> bool {
    match selector {
        SemanticSelector::All
        | SemanticSelector::Top
        | SemanticSelector::Bottom
        | SemanticSelector::Sides
        | SemanticSelector::TopRim
        | SemanticSelector::BottomRim
        | SemanticSelector::OuterRim
        | SemanticSelector::Vertical
        | SemanticSelector::Horizontal => true,
        SemanticSelector::SharpEdges { min_angle_deg } => {
            min_angle_deg.is_finite() && *min_angle_deg > 0.0 && *min_angle_deg < 180.0
        }
        SemanticSelector::ByNormal { dir, tolerance_deg } => {
            let len_sq = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
            is_finite_vec3(*dir)
                && len_sq > 1e-12
                && tolerance_deg.is_finite()
                && *tolerance_deg > 0.0
                && *tolerance_deg <= 180.0
        }
        SemanticSelector::ZRange { min_z, max_z } => {
            min_z.is_finite() && max_z.is_finite() && *min_z <= *max_z
        }
        SemanticSelector::NamedEdge { name } => !name.trim().is_empty(),
    }
}

impl AssetDocument {
    /// Validates semantic and geometric invariants before compilation.
    pub fn validate(&self) -> Result<(), String> {
        if self.asset_id.trim().is_empty() {
            return Err("asset_id must not be empty".to_string());
        }
        if self.units != "mm" {
            return Err(format!(
                "unsupported units '{}': only 'mm' is supported",
                self.units
            ));
        }
        if self.coordinate_system != "right_handed_z_up" {
            return Err(format!(
                "unsupported coordinate_system '{}': only 'right_handed_z_up' is supported",
                self.coordinate_system
            ));
        }
        if !self.explode_factor.is_finite() {
            return Err("explode_factor must be finite".to_string());
        }
        if self.ops.is_empty() {
            return Err("ops must contain at least one FeatureOp".to_string());
        }
        for (idx, op) in self.ops.iter().enumerate() {
            match op {
                FeatureOp::Cylinder {
                    id,
                    radius,
                    height,
                    segments,
                    center,
                    attach_on,
                    ..
                } => {
                    if id.is_empty()
                        || !is_pos_finite(*radius)
                        || !is_pos_finite(*height)
                        || *segments < 3
                        || *segments > MAX_SEGMENTS
                        || !is_finite_vec3(*center)
                        || !attach_offset_finite(attach_on)
                    {
                        return Err(format!("op[{idx}] invalid Cylinder '{id}'"));
                    }
                }
                FeatureOp::Box {
                    id,
                    size,
                    center,
                    attach_on,
                    ..
                } => {
                    if id.is_empty()
                        || !is_pos_finite(size[0])
                        || !is_pos_finite(size[1])
                        || !is_pos_finite(size[2])
                        || !is_finite_vec3(*center)
                        || !attach_offset_finite(attach_on)
                    {
                        return Err(format!("op[{idx}] invalid Box '{id}'"));
                    }
                }
                FeatureOp::Cone {
                    id,
                    bottom_radius,
                    top_radius,
                    height,
                    segments,
                    center,
                    attach_on,
                    ..
                } => {
                    if id.is_empty()
                        || !is_nonneg_finite(*bottom_radius)
                        || !is_nonneg_finite(*top_radius)
                        || (*bottom_radius + *top_radius) <= 0.0
                        || !is_pos_finite(*height)
                        || *segments < 3
                        || *segments > MAX_SEGMENTS
                        || !is_finite_vec3(*center)
                        || !attach_offset_finite(attach_on)
                    {
                        return Err(format!("op[{idx}] invalid Cone '{id}'"));
                    }
                }
                FeatureOp::Torus {
                    id,
                    major_radius,
                    minor_radius,
                    major_segments,
                    minor_segments,
                    center,
                    attach_on,
                    ..
                } => {
                    if id.is_empty()
                        || !is_pos_finite(*major_radius)
                        || !is_pos_finite(*minor_radius)
                        || *minor_radius >= *major_radius
                        || *major_segments < 3
                        || *minor_segments < 3
                        || *major_segments > MAX_SEGMENTS
                        || *minor_segments > MAX_SEGMENTS
                        || (*major_segments as u64) * (*minor_segments as u64) > MAX_TORUS_QUADS
                        || !is_finite_vec3(*center)
                        || !attach_offset_finite(attach_on)
                    {
                        return Err(format!("op[{idx}] invalid Torus '{id}'"));
                    }
                }
                FeatureOp::PolarHolePattern {
                    target_id,
                    count,
                    bolt_circle_radius,
                    hole_radius,
                    height,
                    hole_segments,
                    center_bore_radius,
                } => {
                    if target_id.is_empty()
                        || *count == 0
                        || *count > MAX_ARRAY_COUNT
                        || !is_pos_finite(*bolt_circle_radius)
                        || !is_pos_finite(*hole_radius)
                        || !is_pos_finite(*height)
                        || *hole_segments < 4
                        || *hole_segments > MAX_SEGMENTS
                    {
                        return Err(format!("op[{idx}] invalid PolarHolePattern"));
                    }
                    if *count >= 2 {
                        let max_hole_r =
                            *bolt_circle_radius * (std::f32::consts::PI / (*count as f32)).sin();
                        if *hole_radius >= max_hole_r {
                            return Err(format!(
                                "op[{idx}] PolarHolePattern adjacent holes overlap (hole_radius={hole_radius} >= {max_hole_r})"
                            ));
                        }
                    }
                    if let Some(bore) = center_bore_radius {
                        if !is_nonneg_finite(*bore) || *bore + *hole_radius >= *bolt_circle_radius {
                            return Err(format!(
                                "op[{idx}] PolarHolePattern center_bore_radius overlaps bolt holes"
                            ));
                        }
                    }
                }
                FeatureOp::Loft {
                    id,
                    sections,
                    radial_segments,
                    ..
                } => {
                    if id.is_empty()
                        || sections.len() < 2
                        || *radial_segments < 6
                        || *radial_segments > MAX_SEGMENTS
                    {
                        return Err(format!(
                            "op[{idx}] Loft '{id}' requires >= 2 sections and radial_segments in 6..={MAX_SEGMENTS}"
                        ));
                    }
                    for sec in sections {
                        let valid_sec = match sec {
                            LoftSection::SuperEllipse {
                                center,
                                rx,
                                ry,
                                exponent,
                                ..
                            } => {
                                is_finite_vec3(*center)
                                    && is_pos_finite(*rx)
                                    && is_pos_finite(*ry)
                                    && is_pos_finite(*exponent)
                            }
                            LoftSection::NacaAirfoil {
                                origin,
                                chord,
                                thickness_pct,
                                camber_pct,
                                camber_pos_pct,
                                twist_deg,
                                ..
                            } => {
                                is_finite_vec3(*origin)
                                    && is_pos_finite(*chord)
                                    && is_pos_finite(*thickness_pct)
                                    && camber_pct.is_finite()
                                    && camber_pos_pct.is_finite()
                                    && twist_deg.is_finite()
                            }
                            LoftSection::Polygon { points } => {
                                points.len() >= 3 && points.iter().all(|&p| is_finite_vec3(p))
                            }
                        };
                        if !valid_sec {
                            return Err(format!("op[{idx}] Loft '{id}' contains invalid section parameters"));
                        }
                    }
                }
                FeatureOp::Revolve {
                    id,
                    profile,
                    segments,
                    center,
                    ..
                } => {
                    if id.is_empty()
                        || profile.len() < 2
                        || *segments < 6
                        || *segments > MAX_SEGMENTS
                        || !is_finite_vec3(*center)
                        || !profile.iter().all(|&p| is_finite_vec2(p))
                    {
                        return Err(format!(
                            "op[{idx}] Revolve '{id}' requires >= 2 finite profile points and segments in 6..={MAX_SEGMENTS}"
                        ));
                    }
                }
                FeatureOp::ProfileSweep {
                    id, profile, path, ..
                } => {
                    if id.is_empty()
                        || profile.len() < 3
                        || path.len() < 2
                        || !profile.iter().all(|&p| is_finite_vec2(p))
                        || !path.iter().all(|&p| is_finite_vec3(p))
                    {
                        return Err(format!(
                            "op[{idx}] ProfileSweep '{id}' requires >= 3 finite profile points and >= 2 finite path points"
                        ));
                    }
                }
                FeatureOp::Extrude {
                    id,
                    polygon,
                    height,
                    center,
                    attach_on,
                    ..
                } => {
                    if id.is_empty()
                        || polygon.len() < 3
                        || !is_pos_finite(*height)
                        || !is_finite_vec3(*center)
                        || !attach_offset_finite(attach_on)
                        || !polygon.iter().all(|&p| is_finite_vec2(p))
                    {
                        return Err(format!(
                            "op[{idx}] Extrude '{id}' requires >= 3 finite polygon vertices and positive finite height"
                        ));
                    }
                }
                FeatureOp::Mirror { id, source_id, .. } => {
                    if id.is_empty() || source_id.is_empty() {
                        return Err(format!("op[{idx}] Mirror requires id and source_id"));
                    }
                }
                FeatureOp::LinearArray {
                    id,
                    source_id,
                    count,
                    step,
                } => {
                    if id.is_empty()
                        || source_id.is_empty()
                        || *count < 2
                        || *count > MAX_ARRAY_COUNT
                        || !is_finite_vec3(*step)
                    {
                        return Err(format!(
                            "op[{idx}] LinearArray '{id}' requires count in 2..={MAX_ARRAY_COUNT} and finite step"
                        ));
                    }
                }
                FeatureOp::PolarArray {
                    id,
                    source_id,
                    count,
                    center,
                    ..
                } => {
                    if id.is_empty()
                        || source_id.is_empty()
                        || *count < 2
                        || *count > MAX_ARRAY_COUNT
                        || !is_finite_vec3(*center)
                    {
                        return Err(format!(
                            "op[{idx}] PolarArray '{id}' requires count in 2..={MAX_ARRAY_COUNT} and finite center"
                        ));
                    }
                }
                FeatureOp::Subdivide {
                    id,
                    source_id,
                    levels,
                    crease_angle_deg,
                } => {
                    if id.is_empty()
                        || source_id.is_empty()
                        || *levels == 0
                        || *levels > 3
                        || !crease_angle_deg.is_finite()
                    {
                        return Err(format!(
                            "op[{idx}] Subdivide '{id}' requires source_id, finite crease_angle_deg, and levels in 1..=3"
                        ));
                    }
                }
                FeatureOp::MeshBevel {
                    id,
                    source_id,
                    selector,
                    width,
                    segments,
                    ..
                } => {
                    if id.is_empty()
                        || source_id.is_empty()
                        || !is_pos_finite(*width)
                        || *segments < 1
                        || *segments > 8
                        || !is_valid_semantic_selector(selector)
                    {
                        return Err(format!(
                            "op[{idx}] invalid MeshBevel '{id}': requires source_id, positive finite width, segments in 1..=8, and valid selector"
                        ));
                    }
                }
                FeatureOp::MeshShell {
                    id,
                    source_id,
                    open_selector,
                    wall_thickness,
                    ..
                } => {
                    if id.is_empty()
                        || source_id.is_empty()
                        || !is_pos_finite(*wall_thickness)
                        || !is_valid_semantic_selector(open_selector)
                    {
                        return Err(format!(
                            "op[{idx}] invalid MeshShell '{id}': requires source_id, positive finite wall_thickness, and valid open_selector"
                        ));
                    }
                }
                FeatureOp::MeshSimplify {
                    id,
                    source_id,
                    target_ratio,
                    max_error,
                    crease_angle_deg,
                    ..
                } => {
                    if id.is_empty()
                        || source_id.is_empty()
                        || !target_ratio.is_finite()
                        || *target_ratio <= 0.0
                        || *target_ratio > 1.0
                        || !max_error.is_finite()
                        || *max_error < 0.0
                        || !crease_angle_deg.is_finite()
                        || *crease_angle_deg < 0.0
                        || *crease_angle_deg > 180.0
                    {
                        return Err(format!(
                            "op[{idx}] invalid MeshSimplify '{id}': requires source_id, target_ratio in (0, 1], non-negative max_error, and crease_angle_deg in 0..=180"
                        ));
                    }
                }
                FeatureOp::RoundedBox {
                    id,
                    size,
                    fillet_radius,
                    bevel_segments,
                    center,
                    attach_on,
                    ..
                } => {
                    if id.is_empty()
                        || !is_pos_finite(size[0])
                        || !is_pos_finite(size[1])
                        || !is_pos_finite(size[2])
                        || !is_pos_finite(*fillet_radius)
                        || *bevel_segments < 1
                        || *bevel_segments > MAX_SEGMENTS
                        || !is_finite_vec3(*center)
                        || !attach_offset_finite(attach_on)
                    {
                        return Err(format!("op[{idx}] invalid RoundedBox '{id}'"));
                    }
                }
                FeatureOp::HollowBox {
                    id,
                    size,
                    wall_thickness,
                    center,
                    attach_on,
                    ..
                } => {
                    let min_dim = size[0].min(size[1]).min(size[2]);
                    if id.is_empty()
                        || !is_pos_finite(size[0])
                        || !is_pos_finite(size[1])
                        || !is_pos_finite(size[2])
                        || !is_pos_finite(*wall_thickness)
                        || 2.0 * *wall_thickness >= min_dim
                        || !is_finite_vec3(*center)
                        || !attach_offset_finite(attach_on)
                    {
                        return Err(format!("op[{idx}] invalid HollowBox '{id}'"));
                    }
                }
                FeatureOp::InvoluteGear {
                    id,
                    module,
                    teeth,
                    thickness,
                    pressure_angle_deg,
                    center,
                    attach_on,
                    ..
                } => {
                    if id.is_empty()
                        || !is_pos_finite(*module)
                        || *teeth < 6
                        || *teeth > MAX_SEGMENTS
                        || !is_pos_finite(*thickness)
                        || !is_pos_finite(*pressure_angle_deg)
                        || !is_finite_vec3(*center)
                        || !attach_offset_finite(attach_on)
                    {
                        return Err(format!("op[{idx}] invalid InvoluteGear '{id}'"));
                    }
                }
                FeatureOp::HelixCoil {
                    id,
                    major_radius,
                    wire_radius,
                    turns,
                    pitch,
                    radial_segments,
                    center,
                    ..
                } => {
                    if id.is_empty()
                        || !is_pos_finite(*major_radius)
                        || !is_pos_finite(*wire_radius)
                        || !is_pos_finite(*turns)
                        || !is_pos_finite(*pitch)
                        || *radial_segments < 3
                        || *radial_segments > MAX_SEGMENTS
                        || !is_finite_vec3(*center)
                    {
                        return Err(format!("op[{idx}] invalid HelixCoil '{id}'"));
                    }
                }
                FeatureOp::ImportMesh {
                    id,
                    path,
                    inline_text,
                    scale,
                    center,
                    ..
                } => {
                    if id.is_empty()
                        || (path.is_none() && inline_text.is_none())
                        || !is_finite_vec3(*scale)
                        || !is_finite_vec3(*center)
                    {
                        return Err(format!(
                            "op[{idx}] ImportMesh '{id}' requires path or inline_text and finite scale/center"
                        ));
                    }
                }
                FeatureOp::SdfField {
                    id,
                    bounds_min,
                    bounds_max,
                    resolution,
                    ..
                } => {
                    if id.is_empty()
                        || !is_finite_vec3(*bounds_min)
                        || !is_finite_vec3(*bounds_max)
                        || bounds_max[0] <= bounds_min[0]
                        || bounds_max[1] <= bounds_min[1]
                        || bounds_max[2] <= bounds_min[2]
                        || *resolution < 12
                        || *resolution > MAX_SEGMENTS
                    {
                        return Err(format!("op[{idx}] invalid SdfField '{id}'"));
                    }
                }
                FeatureOp::WindingRepair {
                    id,
                    source_id,
                    resolution,
                    threshold,
                    ..
                } => {
                    if id.is_empty()
                        || source_id.is_empty()
                        || *resolution < 12
                        || *resolution > MAX_SEGMENTS
                        || !threshold.is_finite()
                        || *threshold <= 0.05
                        || *threshold >= 0.95
                    {
                        return Err(format!("op[{idx}] invalid WindingRepair '{id}'"));
                    }
                }
                FeatureOp::Boolean {
                    id,
                    target_id,
                    tool_id,
                    ..
                } => {
                    if id.is_empty() || target_id.is_empty() || tool_id.is_empty() {
                        return Err(format!(
                            "op[{idx}] Boolean '{id}' requires id, target_id, and tool_id"
                        ));
                    }
                }
                FeatureOp::SplineTubeSweep {
                    id,
                    control_points,
                    radii,
                    radial_segments,
                    subdivisions,
                    ..
                } => {
                    if id.is_empty()
                        || control_points.len() < 2
                        || control_points.len() != radii.len()
                        || *radial_segments < 3
                        || *radial_segments > MAX_SEGMENTS
                        || *subdivisions > MAX_SEGMENTS
                        || !control_points.iter().all(|&p| is_finite_vec3(p))
                        || !radii.iter().all(|&r| is_pos_finite(r))
                    {
                        return Err(format!("op[{idx}] invalid SplineTubeSweep '{id}'"));
                    }
                }
                FeatureOp::BotanicalLeafPrototype {
                    id,
                    length,
                    width,
                    serration_freq,
                    fold_angle_deg,
                    curl_deg,
                    length_segments,
                    ..
                } => {
                    if id.is_empty()
                        || !is_pos_finite(*length)
                        || !is_pos_finite(*width)
                        || !serration_freq.is_finite()
                        || !fold_angle_deg.is_finite()
                        || !curl_deg.is_finite()
                        || *length_segments < 2
                        || *length_segments > MAX_SEGMENTS
                    {
                        return Err(format!("op[{idx}] invalid BotanicalLeafPrototype '{id}'"));
                    }
                }
                FeatureOp::InstancedScatter {
                    prototype_id,
                    transforms,
                    procedural,
                } => {
                    if prototype_id.is_empty()
                        || (transforms.is_empty() && procedural.is_none())
                        || transforms.len() > MAX_ARRAY_COUNT as usize
                    {
                        return Err(format!("op[{idx}] invalid InstancedScatter '{prototype_id}'"));
                    }
                    for tr in transforms {
                        if !is_finite_vec3(tr.position)
                            || !is_finite_vec3(tr.scale)
                            || !tr.rotation.iter().all(|v| v.is_finite())
                        {
                            return Err(format!(
                                "op[{idx}] InstancedScatter '{prototype_id}' contains non-finite transform"
                            ));
                        }
                    }
                    if let Some(p) = procedural {
                        if p.count > MAX_ARRAY_COUNT
                            || !p.t_min.is_finite()
                            || !p.t_max.is_finite()
                            || !p.radial_offset.is_finite()
                            || !is_finite_vec2(p.scale_range)
                        {
                            return Err(format!(
                                "op[{idx}] InstancedScatter '{prototype_id}' contains invalid procedural scatter"
                            ));
                        }
                    }
                }
            }
        }
        for node in &self.assembly {
            if let Some(ref m) = node.mate {
                if !m.offset_mm.is_finite() {
                    return Err(format!("assembly node '{}' has non-finite mate offset_mm", node.id));
                }
            }
            if let Some(ref c) = node.coupling {
                if c.driver_node_id.trim().is_empty() || !c.ratio.is_finite() || !c.offset.is_finite() {
                    return Err(format!("assembly node '{}' has invalid joint coupling", node.id));
                }
            }
            if let Some(ref rel) = node.relational {
                if !rel.gap_mm.is_finite() {
                    return Err(format!("assembly node '{}' has non-finite relational gap_mm", node.id));
                }
                for al in &rel.aligns {
                    if al.axis > 2 || !al.offset_mm.is_finite() {
                        return Err(format!("assembly node '{}' has invalid relational align", node.id));
                    }
                }
            }
        }
        for a in &self.assertions {
            match a {
                MotionAssertion::NoCollision { margin_mm } => {
                    if !margin_mm.is_finite() || *margin_mm < 0.0 {
                        return Err(format!("NoCollision assertion has invalid margin_mm ({margin_mm})"));
                    }
                }
                MotionAssertion::MinClearance { part_a, part_b, min_mm } => {
                    if part_a.trim().is_empty() || part_b.trim().is_empty() || !min_mm.is_finite() || *min_mm < 0.0 {
                        return Err(format!("MinClearance assertion has invalid parameters"));
                    }
                }
                MotionAssertion::Connected { max_gap_mm } => {
                    if !max_gap_mm.is_finite() || *max_gap_mm < 0.0 {
                        return Err(format!("Connected assertion has invalid max_gap_mm ({max_gap_mm})"));
                    }
                }
            }
        }
        Ok(())
    }
}
