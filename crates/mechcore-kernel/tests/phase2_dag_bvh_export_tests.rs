use glam::{Mat4, Vec3};
use mechcore_kernel::assembly_bvh::{aabb_overlaps, AssemblyBvh};
use mechcore_kernel::assembly_dag::AssemblyDag;
use mechcore_kernel::cad_export::{export_step_from_dag, validate_step_ap214_text, StepExportMode};
use mechcore_kernel::compile_cache::{CompileCache, CompiledNode, SemanticKind};
use mechcore_kernel::inspect::{inspect_scene, PartBounds};
use mechcore_kernel::io_formats::export_glb_from_dag;
use mechcore_kernel::mesh::{CompiledScene, Mesh};
use mechcore_kernel::schema::{AssetDocument, FeatureOp};
use mechcore_kernel::compile_document_cached;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

fn make_part_node(id: &str, radius: f32, height: f32) -> (mechcore_kernel::compile_cache::CompileCacheKey, Arc<CompiledNode>) {
    let mut cache = CompileCache::default();
    let doc = AssetDocument {
        asset_id: format!("def_{id}"),
        units: "mm".into(),
        coordinate_system: "right_handed_z_up".into(),
        material_preset: "brushed_steel".into(),
        explode_factor: 0.0,
        strict_topology: false,
        part_anchors: HashMap::new(),
        part_anchor_axes: HashMap::new(),
        assertions: Vec::new(),
        allow_contact: Vec::new(),
        part_densities: HashMap::new(),
        ops: vec![FeatureOp::Cylinder {
            id: id.into(),
            radius,
            height,
            segments: 24,
            center: [0.0, 0.0, 0.0],
            attach_on: None,
            color: None,
            material: None,
        }],
        assembly: Vec::new(),
    };
    let (_, nodes) = compile_document_cached(&doc, &mut cache).expect("compile part def");
    nodes.get(id).expect("part node").clone()
}

fn build_grid_dag(n: usize) -> AssemblyDag {
    let (key_bolt, node_bolt) = make_part_node("bolt_m6", 4.0, 14.0);
    let (key_washer, node_washer) = make_part_node("washer_m6", 7.0, 2.0);
    let mut dag = AssemblyDag::new();
    let def_bolt = dag.register_part_def("bolt_m6", key_bolt, node_bolt);
    let def_washer = dag.register_part_def("washer_m6", key_washer, node_washer);

    let root = dag
        .add_instance("frame", None, None, Mat4::IDENTITY)
        .expect("root");
    let bank_a = dag
        .add_instance("bank_a", Some(root), None, Mat4::from_translation(Vec3::new(0.0, 0.0, 0.0)))
        .expect("bank_a");
    let bank_b = dag
        .add_instance("bank_b", Some(root), None, Mat4::from_translation(Vec3::new(0.0, 200.0, 0.0)))
        .expect("bank_b");

    let cols = 10usize;
    for i in 0..n {
        let parent = if i < n / 2 { bank_a } else { bank_b };
        let local_i = if i < n / 2 { i } else { i - n / 2 };
        let row = local_i / cols;
        let col = local_i % cols;
        let pos = Vec3::new(col as f32 * 25.0, row as f32 * 25.0, 0.0);
        let def = if i % 2 == 0 { def_bolt } else { def_washer };
        let name = if i % 2 == 0 {
            format!("bolt_{i}")
        } else {
            format!("washer_{i}")
        };
        dag.add_instance(name, Some(parent), Some(def), Mat4::from_translation(pos))
            .expect("add inst");
    }
    dag.sync_transforms_and_bvh();
    dag
}

#[test]
fn test_dag_instancing_cow_detach_and_two_class_dirty_propagation() {
    let mut dag = build_grid_dag(50);

    // 1. Verify all bolt instances share the exact same Arc<CompiledNode>
    let b0 = dag.instance_by_name("bolt_0").unwrap().part_def.unwrap();
    let b2 = dag.instance_by_name("bolt_2").unwrap().part_def.unwrap();
    let b14 = dag.instance_by_name("bolt_14").unwrap().part_def.unwrap();
    assert_eq!(b0, b2);
    assert_eq!(b0, b14);
    assert!(Arc::ptr_eq(&dag.part_def(b0).unwrap().compiled, &dag.part_def(b14).unwrap().compiled));

    // 2. Transform-only update (pose/joint move): geometry_update_count MUST stay 0, BVH MUST refit (not rebuild)
    let geom_before = dag.geometry_update_count;
    let xform_before = dag.transform_update_count;
    let id14 = dag.instance_by_name("bolt_14").unwrap().id;
    dag.set_local_transform(id14, Mat4::from_translation(Vec3::new(300.0, 10.0, 5.0)))
        .unwrap();
    let (updated, rebuilt) = dag.sync_transforms_and_bvh();
    assert_eq!(updated, 1, "only 1 dirty instance should update");
    assert!(!rebuilt, "1/50 dirty must trigger incremental refit, not full rebuild");
    assert_eq!(dag.geometry_update_count, geom_before, "pose update must NEVER trigger geometry recompute");
    assert!(dag.transform_update_count > xform_before);
    assert_eq!(dag.bvh.refit_count, 1);

    // 3. COW detach on bolt_14 -> creates independent PartDefinition with updated provenance & CompileCacheKey
    let (_, edited_arc) = make_part_node("bolt_14_chamfer", 4.2, 14.0);
    let new_def_id = dag
        .detach_instance_cow(id14, "MeshBevel", 0xCAFE_BABE, (*edited_arc).clone())
        .expect("cow detach");
    assert_ne!(new_def_id, b0, "detached instance must bind to a new PartDefId");
    assert_eq!(dag.instance(id14).unwrap().part_def, Some(new_def_id));
    assert_eq!(dag.instance_by_name("bolt_0").unwrap().part_def, Some(b0), "siblings remain shared");
    assert_eq!(dag.instance_by_name("bolt_2").unwrap().part_def, Some(b0), "siblings remain shared");

    let new_def = dag.part_def(new_def_id).unwrap();
    assert_eq!(new_def.cache_key.op_kind, "CowDetach");
    assert!(
        new_def.compiled.source_features.iter().any(|s| s.contains("cow_detach:") && s.contains("bolt_14")),
        "provenance must record COW detach lineage: {:?}",
        new_def.compiled.source_features
    );
    assert!(dag.geometry_update_count == geom_before + 1);
}

#[test]
fn test_bvh_incremental_refit_equals_full_rebuild_and_threshold_trigger() {
    let mut dag = build_grid_dag(200);
    let base_rebuilds = dag.bvh.rebuild_count;

    // Move 5 instances (2.5% <= 25% threshold) so 3 of them deliberately overlap neighbors
    let ids: Vec<u32> = (0..5)
        .map(|k| {
            let name = if (k * 2) % 2 == 0 {
                format!("bolt_{}", k * 2)
            } else {
                format!("washer_{}", k * 2)
            };
            dag.instance_by_name(&name).unwrap().id
        })
        .collect();
    // Place bolt_0 directly on top of washer_1, bolt_2 on washer_3, bolt_4 on washer_5
    let p1 = dag.instance_by_name("washer_1").unwrap().local_transform;
    let p3 = dag.instance_by_name("washer_3").unwrap().local_transform;
    let p5 = dag.instance_by_name("washer_5").unwrap().local_transform;
    dag.set_local_transform(ids[0], p1).unwrap();
    dag.set_local_transform(ids[1], p3).unwrap();
    dag.set_local_transform(ids[2], p5).unwrap();
    dag.set_local_transform(ids[3], Mat4::from_translation(Vec3::new(500.0, 500.0, 0.0))).unwrap();
    dag.set_local_transform(ids[4], Mat4::from_translation(Vec3::new(600.0, 500.0, 0.0))).unwrap();

    let (_, rebuilt_small) = dag.sync_transforms_and_bvh();
    assert!(!rebuilt_small, "5/200 dirty must use incremental refit");
    assert_eq!(dag.bvh.rebuild_count, base_rebuilds);
    assert_eq!(dag.bvh.refit_count, 1);

    // Correctness check: refitted BVH pairs == fresh full-rebuild BVH pairs == brute-force pairs
    let refit_pairs = dag.broad_phase_pairs(0.5);
    let all_leaves: Vec<(u32, [f32; 6])> = dag
        .instances()
        .iter()
        .filter(|n| n.part_def.is_some())
        .map(|n| (n.id, n.world_aabb))
        .collect();
    let fresh_bvh = AssemblyBvh::build(&all_leaves);
    let fresh_pairs = fresh_bvh.query_overlapping_pairs(0.5);

    let mut brute_pairs = Vec::new();
    for i in 0..all_leaves.len() {
        for j in (i + 1)..all_leaves.len() {
            if aabb_overlaps(all_leaves[i].1, all_leaves[j].1, 0.5) {
                let (a, b) = (all_leaves[i].0, all_leaves[j].0);
                brute_pairs.push(if a < b { (a, b) } else { (b, a) });
            }
        }
    }
    brute_pairs.sort_unstable();
    assert_eq!(refit_pairs, fresh_pairs, "refitted BVH must match full rebuild exactly");
    assert_eq!(refit_pairs, brute_pairs, "BVH must match O(N^2) brute-force exactly");
    assert!(refit_pairs.len() >= 3, "must detect our 3 deliberate overlaps");

    // Now move 80 instances (40% > 25% threshold) -> MUST trigger threshold full rebuild
    let mut moved = 0usize;
    let target_ids: Vec<u32> = dag
        .instances()
        .iter()
        .filter(|n| n.part_def.is_some())
        .take(80)
        .map(|n| n.id)
        .collect();
    for id in target_ids {
        let cur = dag.instance(id).unwrap().local_transform;
        dag.set_local_transform(id, cur * Mat4::from_translation(Vec3::new(0.0, 0.0, 5.0)))
            .unwrap();
        moved += 1;
    }
    assert_eq!(moved, 80);
    let (_, rebuilt_xform_sweep) = dag.sync_transforms_and_bvh();
    assert!(!rebuilt_xform_sweep, "pure transform sweep must stay on fast refit (no thrashing rebuild)");
    assert_eq!(dag.bvh.rebuild_count, base_rebuilds);

    // Now mark a shared PartDefinition geometry-dirty (100/200 = 50% > 25% threshold) -> MUST trigger structural rebuild
    let def_bolt = dag.instance_by_name("bolt_0").unwrap().part_def.unwrap();
    let (k_new, n_new) = make_part_node("bolt_m6_v2", 4.5, 16.0);
    dag.update_part_definition(def_bolt, k_new, n_new).unwrap();
    let (_, rebuilt_geom) = dag.sync_transforms_and_bvh();
    assert!(rebuilt_geom, "geometry-dirty 100/200 (50%) must trigger threshold full rebuild");
    assert_eq!(dag.bvh.rebuild_count, base_rebuilds + 1);
}

#[test]
fn test_cross_part_selector_disambiguation_50_instances() {
    let dag = build_grid_dag(50);
    // Unfiltered: returns top candidates with distinct instance_path + semantic + feature_id
    let cands = dag.rank_cross_part_candidates("top_rim", SemanticKind::Edge, None, 10);
    assert_eq!(cands.len(), 10);
    for c in &cands {
        assert!(c.instance_path.is_some(), "must include instance_path");
        assert!(c.feature_id.is_some(), "must include feature_id");
        assert!(c.name.contains("top_rim"));
    }

    // Filtered to a specific instance path: disambiguates cleanly out of 50 identical parts
    let specific = dag.rank_cross_part_candidates("top_rim", SemanticKind::Edge, Some("bank_b/bolt_26"), 5);
    assert!(!specific.is_empty());
    assert!(specific.iter().all(|c| c.instance_path.as_deref() == Some("frame/bank_b/bolt_26")));
}

#[test]
fn test_inspect_scene_bvh_broadphase_large_assembly_compatibility() {
    // Build a 50-part CompiledScene where parts 0 & 1 collide, and parts 2..50 are well separated
    let (_, bolt_node) = make_part_node("unit_box", 4.0, 10.0);
    let mut big_mesh = Mesh::new();
    let mut parts = Vec::new();
    for i in 0..50usize {
        let offset = if i == 1 {
            Vec3::new(2.0, 0.0, 0.0) // overlaps part 0 at origin
        } else {
            Vec3::new((i as f32) * 30.0, 0.0, 0.0)
        };
        let mut m = (*bolt_node.mesh).clone();
        for p in &mut m.positions {
            p[0] += offset.x;
            p[1] += offset.y;
            p[2] += offset.z;
        }
        let (min, max) = m.compute_aabb();
        let idx_off = big_mesh.index_count();
        let idx_cnt = m.index_count();
        let v_cnt = m.vertex_count();
        let t_cnt = m.triangle_count();
        big_mesh.append(&m);
        parts.push(PartBounds {
            id: format!("part_{i}"),
            min,
            max,
            size: [max[0] - min[0], max[1] - min[1], max[2] - min[2]],
            vertex_count: v_cnt,
            triangle_count: t_cnt,
            index_offset: idx_off,
            index_count: idx_cnt,
            custom_density_g_cm3: None,
        });
    }
    let scene = CompiledScene {
        asset_id: "bvh_inspect_50".into(),
        material_preset: "brushed_steel".into(),
        static_index_count: big_mesh.index_count() as u32,
        mesh: big_mesh,
        prototype_slices: Vec::new(),
        instances: Vec::new(),
        parts,
        bom: Vec::new(),
    };
    let report = inspect_scene(&scene);
    assert_eq!(report.clearances.len(), 1, "BVH broad-phase must prune 1224 non-overlapping pairs");
    assert!(report.clearances[0].exact_collision, "must catch exact collision between part_0 and part_1");
    assert!(report.clearances[0].fix_hint.is_some());
    assert!(report.warnings.iter().any(|w| w.contains("exact part-to-part collision")));
}

#[test]
fn test_phase2_10_50_200_parts_benchmark_and_glb_step_export() {
    for &n in &[10usize, 50, 200] {
        let t_build = Instant::now();
        let mut dag = build_grid_dag(n);
        let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;

        // 1-instance pose update + incremental BVH refit
        let id0 = dag.instance_by_name("bolt_0").unwrap().id;
        let t_pose = Instant::now();
        dag.set_local_transform(id0, Mat4::from_translation(Vec3::new(1.0, 1.0, 2.0)))
            .unwrap();
        let (_, rebuilt) = dag.sync_transforms_and_bvh();
        let pose_refit_ms = t_pose.elapsed().as_secs_f64() * 1000.0;
        assert!(!rebuilt);

        // BVH broad-phase query time
        let t_bvh = Instant::now();
        let _pairs = dag.broad_phase_pairs(1.0);
        let bvh_query_ms = t_bvh.elapsed().as_secs_f64() * 1000.0;

        // Instanced GLB export
        let t_glb = Instant::now();
        let glb = export_glb_from_dag(&format!("asm_{n}"), &dag, None);
        let glb_ms = t_glb.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(&glb[0..4], b"glTF");
        let glb_kb = glb.len() as f64 / 1024.0;

        // STEP AP214 AssemblyInstanced export + structural validation
        let t_step_inst = Instant::now();
        let step_inst = export_step_from_dag(&format!("asm_{n}"), &dag, StepExportMode::AssemblyInstanced);
        let step_inst_ms = t_step_inst.elapsed().as_secs_f64() * 1000.0;
        let val_inst = validate_step_ap214_text(&step_inst);
        assert!(val_inst.valid_envelope, "instanced STEP envelope invalid");
        assert_eq!(val_inst.dangling_refs, 0, "instanced STEP has dangling refs");
        assert_eq!(val_inst.assembly_occurrence_count, n, "expected {n} NEXT_ASSEMBLY_USAGE_OCCURRENCE");
        assert_eq!(val_inst.solid_count, 2, "only 2 unique PartDefinition solids should be emitted");

        // STEP AP214 Flattened export + structural validation
        let t_step_flat = Instant::now();
        let step_flat = export_step_from_dag(&format!("asm_{n}_flat"), &dag, StepExportMode::Flattened);
        let step_flat_ms = t_step_flat.elapsed().as_secs_f64() * 1000.0;
        let val_flat = validate_step_ap214_text(&step_flat);
        assert!(val_flat.valid_envelope, "flattened STEP envelope invalid");
        assert_eq!(val_flat.dangling_refs, 0, "flattened STEP has dangling refs");
        assert_eq!(val_flat.solid_count, n, "flattened STEP must emit {n} solids");

        println!(
            "[PHASE2 BENCH N={n:3}] build={build_ms:.2}ms | pose+refit={pose_refit_ms:.3}ms | bvh_query={bvh_query_ms:.3}ms | GLB_inst={glb_kb:.1}KB ({glb_ms:.2}ms) | STEP_inst={:.1}KB ({step_inst_ms:.2}ms, occ={}) | STEP_flat={:.1}KB ({step_flat_ms:.2}ms, solids={})",
            val_inst.bytes as f64 / 1024.0,
            val_inst.assembly_occurrence_count,
            val_flat.bytes as f64 / 1024.0,
            val_flat.solid_count,
        );
    }
}
