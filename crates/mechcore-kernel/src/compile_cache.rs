//! Transactional compilation subgraph cache (`CompileCache`), full compiled artifacts
//! (`CompiledNode` with `Arc<Mesh>`, `Option<Arc<GeoMesh>>` / `TopoMap`, semantic regions,
//! source lineage, and AABB), and structured selector-miss candidate diagnostics (`SelectorMiss`).

use crate::geo_kernel::GeoMesh;
use crate::mesh::Mesh;
use crate::schema::{FeatureOp, SemanticSelector};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

/// Bumped whenever compilation semantics, cache layout, or topological labeling changes.
pub const COMPILE_CACHE_SCHEMA_VERSION: u32 = 1;

/// Default maximum cached nodes per session cache.
pub const DEFAULT_MAX_CACHE_ENTRIES: usize = 4096;

/// Default maximum cached heap bytes per session cache (256 MiB).
pub const DEFAULT_MAX_CACHE_BYTES: usize = 256 * 1024 * 1024;

#[inline]
pub fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[inline]
pub fn fnv1a_combine(seed: u64, value: u64) -> u64 {
    let mut h = seed;
    for b in value.to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Structured, versioned cache key. Automatically invalidates on kernel or schema upgrades.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CompileCacheKey {
    pub kernel_version: &'static str,
    pub schema_version: u32,
    pub op_kind: &'static str,
    pub canonical_params_hash: u64,
    pub upstream_hashes: Vec<u64>,
    pub relevant_flags: u32,
}

impl CompileCacheKey {
    pub fn new(
        op_kind: &'static str,
        canonical_params_hash: u64,
        upstream_hashes: Vec<u64>,
        relevant_flags: u32,
    ) -> Self {
        Self {
            kernel_version: env!("CARGO_PKG_VERSION"),
            schema_version: COMPILE_CACHE_SCHEMA_VERSION,
            op_kind,
            canonical_params_hash,
            upstream_hashes,
            relevant_flags,
        }
    }

    /// Deterministic 64-bit digest used by downstream ops to reference this key in `upstream_hashes`.
    pub fn digest(&self) -> u64 {
        let mut h = fnv1a_bytes(self.kernel_version.as_bytes());
        h = fnv1a_combine(h, self.schema_version as u64);
        h = fnv1a_combine(h, fnv1a_bytes(self.op_kind.as_bytes()));
        h = fnv1a_combine(h, self.canonical_params_hash);
        h = fnv1a_combine(h, self.relevant_flags as u64);
        h = fnv1a_combine(h, self.upstream_hashes.len() as u64);
        for &u in &self.upstream_hashes {
            h = fnv1a_combine(h, u);
        }
        h
    }
}

/// Returns a stable static tag for a `FeatureOp` variant.
pub fn op_kind_tag(op: &FeatureOp) -> &'static str {
    match op {
        FeatureOp::Cylinder { .. } => "Cylinder",
        FeatureOp::Box { .. } => "Box",
        FeatureOp::Cone { .. } => "Cone",
        FeatureOp::Torus { .. } => "Torus",
        FeatureOp::PolarHolePattern { .. } => "PolarHolePattern",
        FeatureOp::Loft { .. } => "Loft",
        FeatureOp::Revolve { .. } => "Revolve",
        FeatureOp::ProfileSweep { .. } => "ProfileSweep",
        FeatureOp::Extrude { .. } => "Extrude",
        FeatureOp::Mirror { .. } => "Mirror",
        FeatureOp::LinearArray { .. } => "LinearArray",
        FeatureOp::PolarArray { .. } => "PolarArray",
        FeatureOp::RoundedBox { .. } => "RoundedBox",
        FeatureOp::HollowBox { .. } => "HollowBox",
        FeatureOp::InvoluteGear { .. } => "InvoluteGear",
        FeatureOp::HelixCoil { .. } => "HelixCoil",
        FeatureOp::ImportMesh { .. } => "ImportMesh",
        FeatureOp::SdfField { .. } => "SdfField",
        FeatureOp::WindingRepair { .. } => "WindingRepair",
        FeatureOp::Boolean { .. } => "Boolean",
        FeatureOp::SplineTubeSweep { .. } => "SplineTubeSweep",
        FeatureOp::BotanicalLeafPrototype { .. } => "BotanicalLeafPrototype",
        FeatureOp::InstancedScatter { .. } => "InstancedScatter",
        FeatureOp::Subdivide { .. } => "Subdivide",
        FeatureOp::MeshBevel { .. } => "MeshBevel",
        FeatureOp::MeshShell { .. } => "MeshShell",
        FeatureOp::MeshSimplify { .. } => "MeshSimplify",
    }
}

/// Extracts `(output_id, upstream_part_ids, consumed_input_ids)` for single-output cacheable ops.
/// Returns `None` for non-single-output or side-effect ops (`PolarHolePattern`, arrays, scatter, etc.).
pub fn single_op_cache_descriptor(op: &FeatureOp) -> Option<(&str, Vec<&str>, Vec<&str>)> {
    match op {
        FeatureOp::Cylinder { id, attach_on, .. }
        | FeatureOp::Box { id, attach_on, .. }
        | FeatureOp::Cone { id, attach_on, .. }
        | FeatureOp::Torus { id, attach_on, .. }
        | FeatureOp::RoundedBox { id, attach_on, .. }
        | FeatureOp::HollowBox { id, attach_on, .. }
        | FeatureOp::InvoluteGear { id, attach_on, .. }
        | FeatureOp::Extrude { id, attach_on, .. } => {
            let mut deps = Vec::new();
            if let Some(a) = attach_on {
                deps.push(a.target_id.as_str());
            }
            Some((id.as_str(), deps, Vec::new()))
        }
        FeatureOp::HelixCoil { id, .. }
        | FeatureOp::Revolve { id, .. }
        | FeatureOp::Loft { id, .. }
        | FeatureOp::ProfileSweep { id, .. }
        | FeatureOp::SdfField { id, .. }
        | FeatureOp::ImportMesh { id, .. } => Some((id.as_str(), Vec::new(), Vec::new())),
        FeatureOp::Mirror { id, source_id, .. }
        | FeatureOp::Subdivide { id, source_id, .. } => {
            Some((id.as_str(), vec![source_id.as_str()], Vec::new()))
        }
        FeatureOp::WindingRepair { id, source_id, consume_source, .. } => {
            let consumed = if *consume_source { vec![source_id.as_str()] } else { Vec::new() };
            Some((id.as_str(), vec![source_id.as_str()], consumed))
        }
        FeatureOp::MeshBevel { id, source_id, consume_source, .. }
        | FeatureOp::MeshShell { id, source_id, consume_source, .. }
        | FeatureOp::MeshSimplify { id, source_id, consume_source, .. } => {
            let consumed = if *consume_source { vec![source_id.as_str()] } else { Vec::new() };
            Some((id.as_str(), vec![source_id.as_str()], consumed))
        }
        FeatureOp::Boolean { id, target_id, tool_id, consume_operands, .. } => {
            let consumed = if *consume_operands {
                vec![target_id.as_str(), tool_id.as_str()]
            } else {
                Vec::new()
            };
            Some((id.as_str(), vec![target_id.as_str(), tool_id.as_str()], consumed))
        }
        FeatureOp::PolarHolePattern { .. }
        | FeatureOp::LinearArray { .. }
        | FeatureOp::PolarArray { .. }
        | FeatureOp::SplineTubeSweep { .. }
        | FeatureOp::BotanicalLeafPrototype { .. }
        | FeatureOp::InstancedScatter { .. } => None,
    }
}

/// Kind of semantic topological region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SemanticKind {
    Face,
    Edge,
}

/// Stable semantic topological region attached to a compiled node.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticRegion {
    pub name: String,
    pub kind: SemanticKind,
    pub source_feature: String,
    pub count: usize,
    pub normal: [f32; 3],
    pub centroid: [f32; 3],
}

/// Ranked candidate returned when a semantic selector misses (never auto-applied unless opted in).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelectorCandidate {
    pub name: String,
    pub score: f32,
    pub reason: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instance_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feature_id: Option<String>,
}

/// Structured, actionable selector-miss diagnostic.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelectorMiss {
    pub step_index: usize,
    pub op_id: String,
    pub op_kind: String,
    pub requested: String,
    pub candidates: Vec<SelectorCandidate>,
    pub hint: String,
}

impl SelectorMiss {
    /// Formats a concise, actionable single-line error message for AI/CLI consumption.
    pub fn format_actionable(&self) -> String {
        if self.candidates.is_empty() {
            format!(
                "step {} ({} '{}'): selector '{}' matched 0 targets; {}",
                self.step_index, self.op_kind, self.op_id, self.requested, self.hint
            )
        } else {
            let cands = self
                .candidates
                .iter()
                .take(4)
                .map(|c| format!("{}({:.2})", c.name, c.score))
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "step {} ({} '{}'): selector '{}' matched 0 targets; candidates: {}",
                self.step_index, self.op_kind, self.op_id, self.requested, cands
            )
        }
    }
}

/// Full compiled artifact stored in `CompileCache` and shared via `Arc` across COW snapshots.
#[derive(Debug, Clone)]
pub struct CompiledNode {
    pub mesh: Arc<Mesh>,
    /// High-precision `GeoMesh` carrying `TopoMap`, analytical surfaces/curves, and Boolean lineage.
    pub geo: Option<Arc<GeoMesh>>,
    pub semantic_labels: Vec<SemanticRegion>,
    /// All constituent feature IDs contributing to this node (preserved across batch Union/Subtract).
    pub source_features: Vec<String>,
    pub bbox: [f32; 6],
    pub approx_bytes: usize,
}

impl CompiledNode {
    pub fn from_mesh(
        mesh: Arc<Mesh>,
        geo: Option<Arc<GeoMesh>>,
        op_kind: &str,
        source_features: Vec<String>,
        extra_labels: Vec<SemanticRegion>,
    ) -> Self {
        let bbox = compute_mesh_bbox(&mesh);
        let mut semantic_labels =
            derive_semantic_regions(&mesh, geo.as_deref(), op_kind, &source_features, bbox);
        for extra in extra_labels {
            if !semantic_labels
                .iter()
                .any(|s| s.name == extra.name && s.source_feature == extra.source_feature)
            {
                semantic_labels.push(extra);
            }
        }
        let approx_bytes = estimate_node_bytes(&mesh, geo.as_deref(), &semantic_labels);
        Self {
            mesh,
            geo,
            semantic_labels,
            source_features,
            bbox,
            approx_bytes,
        }
    }

    /// Checks whether a given semantic label (or wildcard pattern) exists on this compiled node.
    pub fn has_semantic(&self, name: &str) -> bool {
        let low = name.trim().to_ascii_lowercase();
        self.semantic_labels
            .iter()
            .any(|r| r.name.to_ascii_lowercase() == low || crate::topo_lineage::pattern_matches(&low, &r.name.to_ascii_lowercase()))
    }
}

pub fn compute_mesh_bbox(mesh: &Mesh) -> [f32; 6] {
    if mesh.positions.is_empty() {
        return [0.0; 6];
    }
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    for p in &mesh.positions {
        for k in 0..3 {
            bmin[k] = bmin[k].min(p[k]);
            bmax[k] = bmax[k].max(p[k]);
        }
    }
    [bmin[0], bmin[1], bmin[2], bmax[0], bmax[1], bmax[2]]
}

fn estimate_node_bytes(
    mesh: &Mesh,
    geo: Option<&GeoMesh>,
    labels: &[SemanticRegion],
) -> usize {
    let mesh_bytes = mesh.positions.len() * 12
        + mesh.normals.len() * 12
        + mesh.colors.len() * 3
        + mesh.curvatures.len() * 4
        + mesh.material_ids.len()
        + mesh.indices.len() * 4;
    let geo_bytes = geo.map_or(0, |g| {
        g.positions.len() * 24
            + g.normals.len() * 24
            + g.colors.len() * 3
            + g.material_ids.len()
            + g.indices.len() * 4
            + g.topo.tri_face_ids.len() * 8
            + g.topo.edges.len() * 96
            + g.topo.faces.len() * 64
    });
    let label_bytes = labels.len() * 96;
    mesh_bytes + geo_bytes + label_bytes + 128
}

/// Derives stable face and edge semantic regions from mesh geometry, `TopoMap` lineage, and op kind.
pub fn derive_semantic_regions(
    mesh: &Mesh,
    geo: Option<&GeoMesh>,
    op_kind: &str,
    source_features: &[String],
    bbox: [f32; 6],
) -> Vec<SemanticRegion> {
    let mut regions = Vec::new();
    if mesh.positions.is_empty() || mesh.indices.len() < 3 {
        return regions;
    }

    let primary_src = source_features
        .first()
        .cloned()
        .unwrap_or_else(|| op_kind.to_ascii_lowercase());
    let z_min = bbox[2];
    let z_max = bbox[5];
    let z_tol = ((z_max - z_min) * 0.02).clamp(1e-3, 0.25);
    let cx = 0.5 * (bbox[0] + bbox[3]);
    let cy = 0.5 * (bbox[1] + bbox[4]);
    let rx_max = 0.5 * (bbox[3] - bbox[0]);
    let ry_max = 0.5 * (bbox[4] - bbox[1]);
    let r_outer = rx_max.max(ry_max).max(1e-4);

    let mut top_cnt = 0usize;
    let mut top_c = Vec3::ZERO;
    let mut bot_cnt = 0usize;
    let mut bot_c = Vec3::ZERO;
    let mut side_cnt = 0usize;
    let mut side_c = Vec3::ZERO;
    let mut hole_wall_cnt = 0usize;
    let mut hole_wall_c = Vec3::ZERO;
    let mut outer_top_cnt = 0usize;
    let mut inner_top_cnt = 0usize;
    let mut outer_bot_cnt = 0usize;
    let mut inner_bot_cnt = 0usize;

    for tri in mesh.indices.chunks_exact(3) {
        let (Some(&p0), Some(&p1), Some(&p2)) = (
            mesh.positions.get(tri[0] as usize),
            mesh.positions.get(tri[1] as usize),
            mesh.positions.get(tri[2] as usize),
        ) else {
            continue;
        };
        let v0 = Vec3::from_array(p0);
        let v1 = Vec3::from_array(p1);
        let v2 = Vec3::from_array(p2);
        let n = (v1 - v0).cross(v2 - v0).normalize_or_zero();
        let c = (v0 + v1 + v2) / 3.0;
        let radial = Vec3::new(c.x - cx, c.y - cy, 0.0);
        let r_dist = radial.length();

        if n.z > 0.85 && (c.z - z_max).abs() <= z_tol {
            top_cnt += 1;
            top_c += c;
        } else if n.z < -0.85 && (c.z - z_min).abs() <= z_tol {
            bot_cnt += 1;
            bot_c += c;
        } else if n.z.abs() < 0.35 {
            side_cnt += 1;
            side_c += c;
            // Inward-facing vertical/cylindrical wall indicates a bore or hole wall
            if r_dist > 1e-3 && radial.normalize_or_zero().dot(Vec3::new(n.x, n.y, 0.0)) < -0.5 {
                hole_wall_cnt += 1;
                hole_wall_c += c;
            }
        }

        // Check rim proximity for outer vs inner top/bottom rims
        let on_top = (v0.z - z_max).abs() <= z_tol
            || (v1.z - z_max).abs() <= z_tol
            || (v2.z - z_max).abs() <= z_tol;
        let on_bot = (v0.z - z_min).abs() <= z_tol
            || (v1.z - z_min).abs() <= z_tol
            || (v2.z - z_min).abs() <= z_tol;
        if on_top && n.z.abs() < 0.35 {
            if r_dist > 0.72 * r_outer {
                outer_top_cnt += 1;
            } else {
                inner_top_cnt += 1;
            }
        }
        if on_bot && n.z.abs() < 0.35 {
            if r_dist > 0.72 * r_outer {
                outer_bot_cnt += 1;
            } else {
                inner_bot_cnt += 1;
            }
        }
    }

    if top_cnt > 0 {
        regions.push(SemanticRegion {
            name: "top".to_string(),
            kind: SemanticKind::Face,
            source_feature: primary_src.clone(),
            count: top_cnt,
            normal: [0.0, 0.0, 1.0],
            centroid: (top_c / top_cnt as f32).to_array(),
        });
    }
    if bot_cnt > 0 {
        regions.push(SemanticRegion {
            name: "bottom".to_string(),
            kind: SemanticKind::Face,
            source_feature: primary_src.clone(),
            count: bot_cnt,
            normal: [0.0, 0.0, -1.0],
            centroid: (bot_c / bot_cnt as f32).to_array(),
        });
    }
    if side_cnt > 0 {
        regions.push(SemanticRegion {
            name: "sides".to_string(),
            kind: SemanticKind::Face,
            source_feature: primary_src.clone(),
            count: side_cnt,
            normal: [1.0, 0.0, 0.0],
            centroid: (side_c / side_cnt as f32).to_array(),
        });
    }
    if outer_top_cnt + inner_top_cnt > 0 {
        regions.push(SemanticRegion {
            name: "top_rim".to_string(),
            kind: SemanticKind::Edge,
            source_feature: primary_src.clone(),
            count: outer_top_cnt + inner_top_cnt,
            normal: [0.0, 0.0, 1.0],
            centroid: [cx, cy, z_max],
        });
    }
    if outer_top_cnt > 0 {
        regions.push(SemanticRegion {
            name: "outer_top_rim".to_string(),
            kind: SemanticKind::Edge,
            source_feature: primary_src.clone(),
            count: outer_top_cnt,
            normal: [0.0, 0.0, 1.0],
            centroid: [cx, cy, z_max],
        });
    }
    if inner_top_cnt > 0 {
        regions.push(SemanticRegion {
            name: "inner_top_rim".to_string(),
            kind: SemanticKind::Edge,
            source_feature: primary_src.clone(),
            count: inner_top_cnt,
            normal: [0.0, 0.0, 1.0],
            centroid: [cx, cy, z_max],
        });
    }
    if outer_bot_cnt + inner_bot_cnt > 0 {
        regions.push(SemanticRegion {
            name: "bottom_rim".to_string(),
            kind: SemanticKind::Edge,
            source_feature: primary_src.clone(),
            count: outer_bot_cnt + inner_bot_cnt,
            normal: [0.0, 0.0, -1.0],
            centroid: [cx, cy, z_min],
        });
    }
    if outer_bot_cnt > 0 {
        regions.push(SemanticRegion {
            name: "outer_bottom_rim".to_string(),
            kind: SemanticKind::Edge,
            source_feature: primary_src.clone(),
            count: outer_bot_cnt,
            normal: [0.0, 0.0, -1.0],
            centroid: [cx, cy, z_min],
        });
    }
    if inner_bot_cnt > 0 {
        regions.push(SemanticRegion {
            name: "inner_bottom_rim".to_string(),
            kind: SemanticKind::Edge,
            source_feature: primary_src.clone(),
            count: inner_bot_cnt,
            normal: [0.0, 0.0, -1.0],
            centroid: [cx, cy, z_min],
        });
    }
    if hole_wall_cnt > 0 {
        regions.push(SemanticRegion {
            name: "hole_wall".to_string(),
            kind: SemanticKind::Face,
            source_feature: primary_src.clone(),
            count: hole_wall_cnt,
            normal: [0.0, 0.0, 0.0],
            centroid: (hole_wall_c / hole_wall_cnt as f32).to_array(),
        });
        regions.push(SemanticRegion {
            name: "hole_rim".to_string(),
            kind: SemanticKind::Edge,
            source_feature: primary_src.clone(),
            count: inner_top_cnt.max(inner_bot_cnt).max(1),
            normal: [0.0, 0.0, 1.0],
            centroid: (hole_wall_c / hole_wall_cnt as f32).to_array(),
        });
    }
    if matches!(op_kind, "HelixCoil" | "SplineTubeSweep" | "ProfileSweep") {
        regions.push(SemanticRegion {
            name: "wire_surface".to_string(),
            kind: SemanticKind::Face,
            source_feature: primary_src.clone(),
            count: mesh.triangle_count(),
            normal: [0.0, 0.0, 1.0],
            centroid: [cx, cy, 0.5 * (z_min + z_max)],
        });
        regions.push(SemanticRegion {
            name: "end_face".to_string(),
            kind: SemanticKind::Face,
            source_feature: primary_src.clone(),
            count: 2,
            normal: [0.0, 0.0, 1.0],
            centroid: [cx, cy, z_max],
        });
    }

    // Surface canonical topological edges from GeoMesh.topo if present
    if let Some(g) = geo {
        let mut seen_names = std::collections::HashSet::new();
        for edge in &g.topo.edges {
            if !edge.semantic_name.is_empty() && seen_names.insert(edge.semantic_name.clone()) {
                regions.push(SemanticRegion {
                    name: edge.semantic_name.clone(),
                    kind: SemanticKind::Edge,
                    source_feature: primary_src.clone(),
                    count: 1,
                    normal: [0.0, 0.0, 1.0],
                    centroid: [cx, cy, 0.5 * (z_min + z_max)],
                });
            }
        }
    }

    regions
}

/// Formats a `SemanticSelector` into its concise canonical label.
pub fn selector_display_name(sel: &SemanticSelector) -> String {
    match sel {
        SemanticSelector::All => "all".to_string(),
        SemanticSelector::Top => "top".to_string(),
        SemanticSelector::Bottom => "bottom".to_string(),
        SemanticSelector::Sides => "sides".to_string(),
        SemanticSelector::TopRim => "top_rim".to_string(),
        SemanticSelector::BottomRim => "bottom_rim".to_string(),
        SemanticSelector::OuterRim => "outer_rim".to_string(),
        SemanticSelector::Vertical => "vertical".to_string(),
        SemanticSelector::Horizontal => "horizontal".to_string(),
        SemanticSelector::SharpEdges { min_angle_deg } => format!("sharp({min_angle_deg:.0}deg)"),
        SemanticSelector::ByNormal { dir, .. } => {
            format!("by_normal([{:.2},{:.2},{:.2}])", dir[0], dir[1], dir[2])
        }
        SemanticSelector::ZRange { min_z, max_z } => format!("z_range({min_z:.1}..{max_z:.1})"),
        SemanticSelector::NamedEdge { name } => name.clone(),
    }
}

fn similarity_score(a: &str, b: &str) -> f32 {
    let la = a.to_ascii_lowercase();
    let lb = b.to_ascii_lowercase();
    if la == lb {
        return 1.0;
    }
    if lb.contains(&la) || la.contains(&lb) {
        let ratio = (la.len().min(lb.len()) as f32) / (la.len().max(lb.len()).max(1) as f32);
        return (0.78 + 0.20 * ratio).min(0.98);
    }
    let ta: Vec<&str> = la.split(|c: char| !c.is_ascii_alphanumeric()).filter(|s| !s.is_empty()).collect();
    let tb: Vec<&str> = lb.split(|c: char| !c.is_ascii_alphanumeric()).filter(|s| !s.is_empty()).collect();
    if ta.is_empty() || tb.is_empty() {
        return 0.1;
    }
    let overlap = ta.iter().filter(|t| tb.iter().any(|u| u == *t || u.contains(*t) || t.contains(*u))).count();
    let denom = ta.len().max(tb.len()) as f32;
    (0.25 + 0.65 * (overlap as f32 / denom)).min(0.95)
}

/// Ranks top semantic candidates on `node` for a missed selector (never mutates geometry).
pub fn rank_selector_candidates(
    requested: &str,
    want_kind: SemanticKind,
    regions: &[SemanticRegion],
) -> Vec<SelectorCandidate> {
    let mut scored: Vec<SelectorCandidate> = Vec::new();
    let mut seen = std::collections::HashSet::new();

    for r in regions {
        if !seen.insert(r.name.clone()) {
            continue;
        }
        let kind_bonus = if r.kind == want_kind { 0.08 } else { -0.10 };
        let base = similarity_score(requested, &r.name);
        let score = ((base + kind_bonus).clamp(0.05, 0.99) * 100.0).round() / 100.0;
        let reason = format!(
            "{:?} region from '{}' ({} elements)",
            r.kind, r.source_feature, r.count
        );
        scored.push(SelectorCandidate {
            name: r.name.clone(),
            score,
            reason,
            instance_path: None,
            feature_id: Some(r.source_feature.clone()),
        });
    }

    scored.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.name.cmp(&b.name))
    });
    scored.truncate(5);
    scored
}

#[derive(Debug, Clone)]
struct CacheSlot {
    node: Arc<CompiledNode>,
    last_tick: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CompileCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub entries: usize,
    pub total_bytes: usize,
    pub hit_rate: f32,
}

/// Session-scoped transactional LRU compilation cache with both entry and byte ceilings.
#[derive(Debug, Clone)]
pub struct CompileCache {
    entries: HashMap<CompileCacheKey, CacheSlot>,
    tick: u64,
    total_bytes: usize,
    max_entries: usize,
    max_bytes: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

impl Default for CompileCache {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_CACHE_ENTRIES, DEFAULT_MAX_CACHE_BYTES)
    }
}

impl CompileCache {
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            tick: 0,
            total_bytes: 0,
            max_entries: max_entries.max(1),
            max_bytes: max_bytes.max(1024),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    pub fn get(&mut self, key: &CompileCacheKey) -> Option<Arc<CompiledNode>> {
        if let Some(slot) = self.entries.get_mut(key) {
            self.tick = self.tick.wrapping_add(1);
            slot.last_tick = self.tick;
            self.hits += 1;
            Some(Arc::clone(&slot.node))
        } else {
            self.misses += 1;
            None
        }
    }

    /// Commits a batch of staged compiled nodes atomically after a successful compilation.
    /// Failed compilations drop their staged vector without ever calling `commit_batch`.
    pub fn commit_batch(&mut self, staged: Vec<(CompileCacheKey, Arc<CompiledNode>)>) {
        for (key, node) in staged {
            self.insert_one(key, node);
        }
    }

    fn insert_one(&mut self, key: CompileCacheKey, node: Arc<CompiledNode>) {
        let bytes = node.approx_bytes;
        if bytes > self.max_bytes {
            // Single artifact exceeds the entire cache budget; skip caching instead of thrashing.
            return;
        }
        self.tick = self.tick.wrapping_add(1);
        if let Some(prev) = self.entries.insert(
            key,
            CacheSlot {
                node,
                last_tick: self.tick,
            },
        ) {
            self.total_bytes = self.total_bytes.saturating_sub(prev.node.approx_bytes);
        }
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.evict_if_needed();
    }

    fn evict_if_needed(&mut self) {
        while self.entries.len() > self.max_entries || self.total_bytes > self.max_bytes {
            let Some(victim_key) = self
                .entries
                .iter()
                .min_by_key(|(_, slot)| slot.last_tick)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            if let Some(removed) = self.entries.remove(&victim_key) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.node.approx_bytes);
                self.evictions += 1;
            } else {
                break;
            }
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
        self.tick = 0;
    }

    pub fn stats(&self) -> CompileCacheStats {
        let total = self.hits + self.misses;
        let hit_rate = if total > 0 {
            ((self.hits as f32 / total as f32) * 1000.0).round() / 1000.0
        } else {
            0.0
        };
        CompileCacheStats {
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            entries: self.entries.len(),
            total_bytes: self.total_bytes,
            hit_rate,
        }
    }
}
