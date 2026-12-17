//! Persistent topological identity (`FaceId`, `EdgeId`), semantic history names (`faceA|faceB`),
//! geometric tie-breaker signatures (`GeoSignature`), per-entity tolerances, analytical
//! surface/curve parameters (`SurfaceParam`, `CurveParam`), and Boolean provenance tracking.

use crate::schema::BooleanKind;
use glam::DVec3;
use serde::{Deserialize, Serialize};

/// Persistent logical CAD face identifier (`0` denotes untagged).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize)]
pub struct FaceId(pub u64);

/// Persistent logical CAD edge identifier (`0` denotes untagged).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize)]
pub struct EdgeId(pub u64);

/// Geometric tie-breaker signature used when a parametric edit splits a named face into pieces.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct GeoSignature {
    pub normal: [f64; 3],
    pub centroid: [f64; 3],
    pub area: f64,
}

impl GeoSignature {
    /// Lower score means closer match (combines normal alignment and centroid proximity).
    pub fn match_distance(&self, other: &GeoSignature) -> f64 {
        let na = DVec3::from_array(self.normal).normalize_or_zero();
        let nb = DVec3::from_array(other.normal).normalize_or_zero();
        let normal_pen = (1.0 - na.dot(nb)).max(0.0) * 100.0;
        let ca = DVec3::from_array(self.centroid);
        let cb = DVec3::from_array(other.centroid);
        normal_pen + (ca - cb).length()
    }
}

/// Builds a canonical order-independent edge semantic name (`"faceA|faceB"`).
pub fn canonical_edge_name(face_a: &str, face_b: Option<&str>) -> String {
    match face_b {
        Some(b) if !b.is_empty() => {
            if face_a <= b {
                format!("{face_a}|{b}")
            } else {
                format!("{b}|{face_a}")
            }
        }
        _ => format!("{face_a}|boundary"),
    }
}

/// Simple glob-like pattern match supporting `*` wildcards (e.g. `"*.cyl|*.top"`, `"*|plate.top"`).
pub fn pattern_matches(pattern: &str, text: &str) -> bool {
    let p_parts: Vec<&str> = pattern.split('*').collect();
    if p_parts.len() == 1 {
        return text == pattern;
    }
    let mut rest = text;
    for (idx, part) in p_parts.iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        if idx == 0 {
            if let Some(after) = rest.strip_prefix(part) {
                rest = after;
            } else {
                return false;
            }
        } else if idx == p_parts.len() - 1 {
            if !rest.ends_with(part) {
                return false;
            }
            return true;
        } else if let Some(pos) = rest.find(part) {
            rest = &rest[pos + part.len()..];
        } else {
            return false;
        }
    }
    true
}

/// Provenance / lineage record describing how a face or edge was created or derived.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum BooleanOrigin {
    /// Originated directly from a primitive or feature generator.
    Primitive {
        op_id: String,
        local_index: u32,
    },
    /// Derived from a parent face/edge during a Boolean operation.
    BooleanDerived {
        op_id: String,
        op: BooleanKind,
        from_tool: bool,
        inverted: bool,
        parent_face: FaceId,
    },
    /// Merged from multiple coplanar faces sharing identical attributes.
    MergedCoplanar {
        op_id: String,
        parents: Vec<FaceId>,
    },
    /// Recovered analytically from a mesh region via `surface_recovery`.
    Recovered {
        source_part: String,
        cluster_idx: u32,
    },
}

/// Exact `f64` analytical CAD surface parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SurfaceParam {
    Plane {
        origin: [f64; 3],
        normal: [f64; 3],
        ref_dir: [f64; 3],
    },
    Cylinder {
        origin: [f64; 3],
        axis: [f64; 3],
        radius: f64,
        /// `true` for external boss cylinder, `false` for internal bore.
        outward: bool,
    },
    Cone {
        /// Point on axis at the smallest axial slice (`z_min` along `axis`).
        origin: [f64; 3],
        /// Unit axis pointing from smaller radius toward larger radius.
        axis: [f64; 3],
        /// Radius at `origin` (`>= 0.0`).
        base_radius: f64,
        /// Half-apex angle in radians (`0 < semi_angle_rad < PI/2`).
        semi_angle_rad: f64,
        /// `true` for external cone, `false` for internal countersunk bore.
        outward: bool,
    },
    Sphere {
        center: [f64; 3],
        radius: f64,
        outward: bool,
    },
    Torus {
        center: [f64; 3],
        axis: [f64; 3],
        major_radius: f64,
        minor_radius: f64,
        outward: bool,
    },
    Freeform,
}

impl SurfaceParam {
    pub fn kind_name(&self) -> &'static str {
        match self {
            SurfaceParam::Plane { .. } => "Plane",
            SurfaceParam::Cylinder { .. } => "Cylinder",
            SurfaceParam::Cone { .. } => "Cone",
            SurfaceParam::Sphere { .. } => "Sphere",
            SurfaceParam::Torus { .. } => "Torus",
            SurfaceParam::Freeform => "Freeform",
        }
    }

    pub fn is_analytical(&self) -> bool {
        !matches!(self, SurfaceParam::Freeform)
    }

    /// Semantic role tag used to construct deterministic face names (e.g. `top`, `cyl`, `cone`).
    pub fn semantic_role(&self) -> &'static str {
        match self {
            SurfaceParam::Plane { normal, .. } => {
                let n = DVec3::from_array(*normal).normalize_or_zero();
                if n.z > 0.85 {
                    "top"
                } else if n.z < -0.85 {
                    "bottom"
                } else if n.x > 0.85 {
                    "side_px"
                } else if n.x < -0.85 {
                    "side_nx"
                } else if n.y > 0.85 {
                    "side_py"
                } else if n.y < -0.85 {
                    "side_ny"
                } else {
                    "plane"
                }
            }
            SurfaceParam::Cylinder { outward, .. } => {
                if *outward {
                    "cyl"
                } else {
                    "bore_cyl"
                }
            }
            SurfaceParam::Cone { outward, .. } => {
                if *outward {
                    "cone"
                } else {
                    "bore_cone"
                }
            }
            SurfaceParam::Sphere { .. } => "sphere",
            SurfaceParam::Torus { .. } => "torus",
            SurfaceParam::Freeform => "freeform",
        }
    }

    /// Returns an orientation-flipped copy of this surface (e.g. when a tool is subtracted).
    pub fn flipped(&self) -> Self {
        match self {
            SurfaceParam::Plane {
                origin,
                normal,
                ref_dir,
            } => SurfaceParam::Plane {
                origin: *origin,
                normal: [-normal[0], -normal[1], -normal[2]],
                ref_dir: *ref_dir,
            },
            SurfaceParam::Cylinder {
                origin,
                axis,
                radius,
                outward,
            } => SurfaceParam::Cylinder {
                origin: *origin,
                axis: *axis,
                radius: *radius,
                outward: !outward,
            },
            SurfaceParam::Cone {
                origin,
                axis,
                base_radius,
                semi_angle_rad,
                outward,
            } => SurfaceParam::Cone {
                origin: *origin,
                axis: *axis,
                base_radius: *base_radius,
                semi_angle_rad: *semi_angle_rad,
                outward: !outward,
            },
            SurfaceParam::Sphere {
                center,
                radius,
                outward,
            } => SurfaceParam::Sphere {
                center: *center,
                radius: *radius,
                outward: !outward,
            },
            SurfaceParam::Torus {
                center,
                axis,
                major_radius,
                minor_radius,
                outward,
            } => SurfaceParam::Torus {
                center: *center,
                axis: *axis,
                major_radius: *major_radius,
                minor_radius: *minor_radius,
                outward: !outward,
            },
            SurfaceParam::Freeform => SurfaceParam::Freeform,
        }
    }
}

/// Exact `f64` analytical 3D boundary curve parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CurveParam {
    Line {
        start: [f64; 3],
        end: [f64; 3],
        dir: [f64; 3],
    },
    Circle {
        center: [f64; 3],
        axis: [f64; 3],
        ref_dir: [f64; 3],
        radius: f64,
        closed: bool,
        start: [f64; 3],
        end: [f64; 3],
    },
    Polyline {
        points: Vec<[f64; 3]>,
        closed: bool,
    },
}

impl CurveParam {
    pub fn kind_name(&self) -> &'static str {
        match self {
            CurveParam::Line { .. } => "Line",
            CurveParam::Circle { .. } => "Circle",
            CurveParam::Polyline { .. } => "Polyline",
        }
    }

    /// Computes minimum Euclidean distance from point `p` to this 3D curve (for semantic edge picking).
    pub fn distance_to_point(&self, p: DVec3) -> f64 {
        match self {
            CurveParam::Line { start, end, .. } => {
                let a = DVec3::from_array(*start);
                let b = DVec3::from_array(*end);
                let ab = b - a;
                let len2 = ab.length_squared();
                if len2 <= 1e-24 {
                    return (p - a).length();
                }
                let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
                (p - (a + ab * t)).length()
            }
            CurveParam::Circle {
                center,
                axis,
                radius,
                ..
            } => {
                let c = DVec3::from_array(*center);
                let ax = DVec3::from_array(*axis).normalize_or_zero();
                let rel = p - c;
                let h = rel.dot(ax);
                let radial = (rel - ax * h).length();
                (radial - *radius).hypot(h)
            }
            CurveParam::Polyline { points, closed } => {
                if points.is_empty() {
                    return f64::INFINITY;
                }
                let mut best = f64::INFINITY;
                let seg_end = if *closed {
                    points.len()
                } else {
                    points.len().saturating_sub(1)
                };
                for i in 0..seg_end {
                    let a = DVec3::from_array(points[i]);
                    let b = DVec3::from_array(points[(i + 1) % points.len()]);
                    let ab = b - a;
                    let len2 = ab.length_squared();
                    let d = if len2 <= 1e-24 {
                        (p - a).length()
                    } else {
                        let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
                        (p - (a + ab * t)).length()
                    };
                    if d < best {
                        best = d;
                    }
                }
                best
            }
        }
    }
}

/// Persistent logical CAD face with semantic name, geometric signature, per-entity tolerance,
/// surface geometry, lineage, and boundary loops.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaceRecord {
    pub id: FaceId,
    pub semantic_name: String,
    pub signature: GeoSignature,
    /// Per-entity maximum geometric fitting residual (mm).
    pub fit_tolerance: f64,
    pub surface: SurfaceParam,
    pub origin: BooleanOrigin,
    /// Triangle indices in the associated `GeoMesh` belonging to this face.
    pub triangle_indices: Vec<usize>,
    /// Ordered boundary loops; each loop is a sequence of `(EdgeId, forward_sense)`.
    pub loops: Vec<Vec<(EdgeId, bool)>>,
}

/// Persistent logical CAD edge with canonical `"faceA|faceB"` name, per-entity tolerance,
/// analytical 3D curve, and adjacent faces.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EdgeRecord {
    pub id: EdgeId,
    pub semantic_name: String,
    /// Per-entity maximum curve fitting residual (mm).
    pub fit_tolerance: f64,
    pub curve: CurveParam,
    pub adjacent_faces: (FaceId, Option<FaceId>),
    pub origin: BooleanOrigin,
}

/// Compact summary counts of recovered/tracked analytical entities.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TopoSummary {
    pub total_faces: usize,
    pub plane_faces: usize,
    pub cylinder_faces: usize,
    pub cone_faces: usize,
    pub sphere_faces: usize,
    pub torus_faces: usize,
    pub freeform_faces: usize,
    pub total_edges: usize,
    pub line_edges: usize,
    pub circle_edges: usize,
    pub polyline_edges: usize,
}

/// Persistent topological map attached to a `GeoMesh` or recovered from a solid.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TopoMap {
    pub faces: Vec<FaceRecord>,
    pub edges: Vec<EdgeRecord>,
    /// Per-triangle `FaceId` tag aligned 1:1 with `GeoMesh::triangle_count()`.
    pub tri_face_ids: Vec<FaceId>,
    next_face_id: u64,
    next_edge_id: u64,
}

impl TopoMap {
    pub fn new() -> Self {
        Self {
            faces: Vec::new(),
            edges: Vec::new(),
            tri_face_ids: Vec::new(),
            next_face_id: 1,
            next_edge_id: 1,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.faces.is_empty() && self.tri_face_ids.is_empty()
    }

    #[inline]
    pub fn alloc_face_id(&mut self) -> FaceId {
        let id = FaceId(self.next_face_id.max(1));
        self.next_face_id = id.0 + 1;
        id
    }

    #[inline]
    pub fn alloc_edge_id(&mut self) -> EdgeId {
        let id = EdgeId(self.next_edge_id.max(1));
        self.next_edge_id = id.0 + 1;
        id
    }

    pub fn register_face(
        &mut self,
        surface: SurfaceParam,
        origin: BooleanOrigin,
        triangle_indices: Vec<usize>,
    ) -> FaceId {
        let role = surface.semantic_role();
        let prefix = match &origin {
            BooleanOrigin::Primitive { op_id, .. }
            | BooleanOrigin::BooleanDerived { op_id, .. }
            | BooleanOrigin::MergedCoplanar { op_id, .. } => op_id.as_str(),
            BooleanOrigin::Recovered { source_part, .. } => source_part.as_str(),
        };
        let name = format!("{prefix}.{role}");
        self.register_face_detailed(name, GeoSignature::default(), 0.0, surface, origin, triangle_indices)
    }

    pub fn register_face_detailed(
        &mut self,
        semantic_name: String,
        signature: GeoSignature,
        fit_tolerance: f64,
        surface: SurfaceParam,
        origin: BooleanOrigin,
        triangle_indices: Vec<usize>,
    ) -> FaceId {
        let id = self.alloc_face_id();
        for &ti in &triangle_indices {
            if ti >= self.tri_face_ids.len() {
                self.tri_face_ids.resize(ti + 1, FaceId(0));
            }
            self.tri_face_ids[ti] = id;
        }
        self.faces.push(FaceRecord {
            id,
            semantic_name,
            signature,
            fit_tolerance,
            surface,
            origin,
            triangle_indices,
            loops: Vec::new(),
        });
        id
    }

    pub fn register_edge(
        &mut self,
        curve: CurveParam,
        adjacent_faces: (FaceId, Option<FaceId>),
        origin: BooleanOrigin,
    ) -> EdgeId {
        let fa_name = self
            .find_face(adjacent_faces.0)
            .map(|f| f.semantic_name.clone())
            .unwrap_or_else(|| format!("face_{}", adjacent_faces.0 .0));
        let fb_name = adjacent_faces
            .1
            .and_then(|fid| self.find_face(fid).map(|f| f.semantic_name.clone()));
        let semantic_name = canonical_edge_name(&fa_name, fb_name.as_deref());
        self.register_edge_detailed(semantic_name, 0.0, curve, adjacent_faces, origin)
    }

    pub fn register_edge_detailed(
        &mut self,
        semantic_name: String,
        fit_tolerance: f64,
        curve: CurveParam,
        adjacent_faces: (FaceId, Option<FaceId>),
        origin: BooleanOrigin,
    ) -> EdgeId {
        let id = self.alloc_edge_id();
        self.edges.push(EdgeRecord {
            id,
            semantic_name,
            fit_tolerance,
            curve,
            adjacent_faces,
            origin,
        });
        id
    }

    pub fn find_face(&self, id: FaceId) -> Option<&FaceRecord> {
        self.faces.get(id.0.wrapping_sub(1) as usize).filter(|f| f.id == id)
            .or_else(|| self.faces.iter().find(|f| f.id == id))
    }

    pub fn find_edge(&self, id: EdgeId) -> Option<&EdgeRecord> {
        self.edges.get(id.0.wrapping_sub(1) as usize).filter(|e| e.id == id)
            .or_else(|| self.edges.iter().find(|e| e.id == id))
    }

    pub fn find_face_by_name(&self, name: &str) -> Option<&FaceRecord> {
        self.faces.iter().find(|f| f.semantic_name == name)
    }

    pub fn find_edge_by_name(&self, name: &str) -> Option<&EdgeRecord> {
        // Support either order of `a|b` vs `b|a` transparently.
        let canonical = if let Some((a, b)) = name.split_once('|') {
            canonical_edge_name(a.trim(), Some(b.trim()))
        } else {
            name.to_string()
        };
        self.edges.iter().find(|e| e.semantic_name == canonical)
    }

    /// Selects all edges whose canonical `"faceA|faceB"` semantic name matches `pattern`
    /// (supports exact match, reversed `"faceB|faceA"`, or `*` wildcards such as `"*.bore_cyl|*.top"`).
    pub fn select_edges_matching(&self, pattern: &str) -> Vec<&EdgeRecord> {
        let pat = pattern.trim();
        let rev_pat = pat
            .split_once('|')
            .map(|(a, b)| format!("{}|{}", b.trim(), a.trim()));
        self.edges
            .iter()
            .filter(|e| {
                pattern_matches(pat, &e.semantic_name)
                    || rev_pat
                        .as_deref()
                        .is_some_and(|rp| pattern_matches(rp, &e.semantic_name))
            })
            .collect()
    }

    /// Disambiguates among faces sharing `base_name` (e.g. split pieces `plate.top.1`, `plate.top.2`)
    /// using geometric signature (`normal` + `centroid`) as tie-breaker.
    pub fn disambiguate_face(&self, base_name: &str, hint: &GeoSignature) -> Option<&FaceRecord> {
        let mut best: Option<(&FaceRecord, f64)> = None;
        for f in &self.faces {
            if f.semantic_name == base_name
                || f.semantic_name
                    .strip_prefix(base_name)
                    .is_some_and(|s| s.starts_with('.'))
            {
                let d = f.signature.match_distance(hint);
                if best.map_or(true, |(_, bd)| d < bd) {
                    best = Some((f, d));
                }
            }
        }
        best.map(|(f, _)| f)
    }

    pub fn summary(&self) -> TopoSummary {
        let mut s = TopoSummary {
            total_faces: self.faces.len(),
            total_edges: self.edges.len(),
            ..Default::default()
        };
        for f in &self.faces {
            match f.surface {
                SurfaceParam::Plane { .. } => s.plane_faces += 1,
                SurfaceParam::Cylinder { .. } => s.cylinder_faces += 1,
                SurfaceParam::Cone { .. } => s.cone_faces += 1,
                SurfaceParam::Sphere { .. } => s.sphere_faces += 1,
                SurfaceParam::Torus { .. } => s.torus_faces += 1,
                SurfaceParam::Freeform => s.freeform_faces += 1,
            }
        }
        for e in &self.edges {
            match e.curve {
                CurveParam::Line { .. } => s.line_edges += 1,
                CurveParam::Circle { .. } => s.circle_edges += 1,
                CurveParam::Polyline { .. } => s.polyline_edges += 1,
            }
        }
        s
    }
}
