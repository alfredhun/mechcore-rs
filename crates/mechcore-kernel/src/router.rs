//! Explicit Geometry Kernel Router (v1.1).
//!
//! Routes each feature in the unified `AssetDocument` Geometry IR to its optimal pure-Rust kernel:
//! - `AnalyticalParametric`: standard industrial features (Cylinder, PolarHolePattern, InvoluteGear, Loft, HollowBox)
//! - `ImplicitSdf`: continuous curved blends, smooth fillets (`smin`), and TPMS Gyroid lattices (`SdfField`)
//! - `RobustBoolean`: profile CDT, manifold, rational arrangement or BVH/GWN by input geometry
//! - `WindingNumberRepair`: local shell repair or hierarchical winding reconstruction

use crate::schema::{AssetDocument, FeatureOp};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KernelTier {
    AnalyticalParametric,
    ImplicitSdf,
    RobustBoolean,
    WindingNumberRepair,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KernelRouteEntry {
    pub op_index: usize,
    pub part_id: String,
    pub tier: KernelTier,
    pub precision_hint: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KernelRoutingReport {
    pub asset_id: String,
    pub total_ops: usize,
    pub analytical_count: usize,
    pub sdf_count: usize,
    pub boolean_count: usize,
    pub winding_repair_count: usize,
    pub routes: Vec<KernelRouteEntry>,
}

/// Inspects a declarative `AssetDocument` (Geometry IR) and produces a deterministic routing plan.
pub fn route_document_kernels(doc: &AssetDocument) -> KernelRoutingReport {
    let mut routes = Vec::with_capacity(doc.ops.len());
    let mut analytical_count = 0usize;
    let mut sdf_count = 0usize;
    let mut boolean_count = 0usize;
    let mut winding_repair_count = 0usize;

    for (idx, op) in doc.ops.iter().enumerate() {
        let (part_id, tier, precision_hint, reason) = match op {
            FeatureOp::SdfField { id, resolution, .. } => {
                sdf_count += 1;
                (
                    id.clone(),
                    KernelTier::ImplicitSdf,
                    format!("narrow-band Marching Tetrahedra (res={resolution})"),
                    "Smooth fillets (smin), curved blends, or TPMS Gyroid lattice routed to Implicit SDF",
                )
            }
            FeatureOp::Boolean { id, .. } => {
                boolean_count += 1;
                (
                    id.clone(),
                    KernelTier::RobustBoolean,
                    // Stable v1.3 precision hint describes the legacy fallback.
                    "Shewchuk exact orient3d + BVH local arrangement + GWN classification (rayon)".to_string(),
                    "Runtime selection: profile CDT, manifold or rational arrangement, then BVH/GWN fallback",
                )
            }
            FeatureOp::WindingRepair { id, resolution, .. } => {
                winding_repair_count += 1;
                (
                    id.clone(),
                    KernelTier::WindingNumberRepair,
                    format!("local repair or hierarchical f64 GWN (requested res={resolution})"),
                    "Validate a local shell repair before falling back to winding reconstruction",
                )
            }
            FeatureOp::ImportMesh { id, .. } => (
                id.clone(),
                KernelTier::WindingNumberRepair,
                "external triangle mesh (unverified topology; WindingNumberRepair / mesh audit recommended)".to_string(),
                "External imported mesh may contain open boundaries, non-manifold edges, or inverted normals; recommend WindingNumberRepair and mesh audit",
            ),
            FeatureOp::Cylinder { id, .. }
            | FeatureOp::Box { id, .. }
            | FeatureOp::Cone { id, .. }
            | FeatureOp::Torus { id, .. }
            | FeatureOp::Loft { id, .. }
            | FeatureOp::Revolve { id, .. }
            | FeatureOp::ProfileSweep { id, .. }
            | FeatureOp::Extrude { id, .. }
            | FeatureOp::RoundedBox { id, .. }
            | FeatureOp::HollowBox { id, .. }
            | FeatureOp::InvoluteGear { id, .. }
            | FeatureOp::HelixCoil { id, .. }
            | FeatureOp::Mirror { id, .. }
            | FeatureOp::LinearArray { id, .. }
            | FeatureOp::PolarArray { id, .. }
            | FeatureOp::Subdivide { id, .. }
            | FeatureOp::MeshBevel { id, .. }
            | FeatureOp::MeshShell { id, .. }
            | FeatureOp::MeshSimplify { id, .. }
            | FeatureOp::SplineTubeSweep { id, .. }
            | FeatureOp::BotanicalLeafPrototype { id, .. } => {
                analytical_count += 1;
                (
                    id.clone(),
                    KernelTier::AnalyticalParametric,
                    "exact analytical mesh topology (0 slivers)".to_string(),
                    "Standard industrial/botanical feature routed to direct analytical generator",
                )
            }
            FeatureOp::PolarHolePattern { target_id, .. } => {
                analytical_count += 1;
                (
                    target_id.clone(),
                    KernelTier::AnalyticalParametric,
                    "exact analytical polar bore topology".to_string(),
                    "Bolt-circle hole array fused analytically without polygonal CSG",
                )
            }
            FeatureOp::InstancedScatter { prototype_id, .. } => {
                analytical_count += 1;
                (
                    prototype_id.clone(),
                    KernelTier::AnalyticalParametric,
                    "GPU instanced transform stream".to_string(),
                    "Repeated geometry emitted as compact 20-byte GPU instances",
                )
            }
        };

        routes.push(KernelRouteEntry {
            op_index: idx,
            part_id,
            tier,
            precision_hint,
            reason: reason.to_string(),
        });
    }

    KernelRoutingReport {
        asset_id: doc.asset_id.clone(),
        total_ops: doc.ops.len(),
        analytical_count,
        sdf_count,
        boolean_count,
        winding_repair_count,
        routes,
    }
}
