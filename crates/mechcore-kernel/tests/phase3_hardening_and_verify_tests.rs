use glam::{Mat4, Vec3};
use mechcore_kernel::assembly_bvh::AssemblyBvh;
use mechcore_kernel::assembly_dag::AssemblyDag;
use mechcore_kernel::cad_export::{
    export_step_from_dag, verify_step_roundtrip, StepExportMode, StepTargetProfile,
};
use mechcore_kernel::compile_cache::{CompileCache, CompiledNode, SemanticKind};
use mechcore_kernel::inspect::{inspect_scene, inspect_scene_with_mode, PartBounds, VerifyMode};
use mechcore_kernel::mesh::{CompiledScene, Mesh};
use mechcore_kernel::schema::{AssetDocument, FeatureOp};
use mechcore_kernel::compile_document_cached;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

fn make_part_node(
    id: &str,
    radius: f32,
    height: f32,
    cache: &mut CompileCache,
) -> (mechcore_kernel::compile_cache::CompileCacheKey, Arc<CompiledNode>) {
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
    let (_, nodes) = compile_document_cached(&doc, cache).expect("compile part def");
    nodes.get(id).expect("part node").clone()
}

fn build_n_part_scene(n: usize) -> CompiledScene {
    let mut cache = CompileCache::default();
    let (_, unit) = make_part_node("unit_cyl", 4.0, 10.0, &mut cache);
    let mut big_mesh = Mesh::new();
    let mut parts = Vec::with_capacity(n);
    for i in 0..n {
        let offset = if i == 1 {
            Vec3::new(2.0, 0.0, 0.0) // deliberate collision with part_0
        } else if i == 3 {
            Vec3::new(62.0, 0.0, 0.0) // deliberate collision with part_2 (at x=60)
        } else {
            Vec3::new((i as f32) * 30.0, 0.0, 0.0)
        };
        let mut m = (*unit.mesh).clone();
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
    CompiledScene {
        asset_id: format!("scene_{n}"),
        material_preset: "brushed_steel".into(),
        static_index_count: big_mesh.index_count() as u32,
        mesh: big_mesh,
        prototype_slices: Vec::new(),
        instances: Vec::new(),
        parts,
        bom: Vec::new(),
    }
}

#[test]
fn test_bvh_32_vs_33_boundary_exact_equivalence() {
    let scene_32 = build_n_part_scene(32);
    let scene_33 = build_n_part_scene(33);

    let rep_32 = inspect_scene(&scene_32);
    let rep_33 = inspect_scene(&scene_33);

    let cols_32: Vec<(String, String, Option<[f32; 3]>)> = rep_32
        .clearances
        .iter()
        .filter(|c| c.exact_collision)
        .map(|c| {
            (
                c.part_a.clone(),
                c.part_b.clone(),
                c.fix_hint.as_ref().map(|h| h.delta_mm),
            )
        })
        .collect();
    let cols_33: Vec<(String, String, Option<[f32; 3]>)> = rep_33
        .clearances
        .iter()
        .filter(|c| c.exact_collision)
        .map(|c| {
            (
                c.part_a.clone(),
                c.part_b.clone(),
                c.fix_hint.as_ref().map(|h| h.delta_mm),
            )
        })
        .collect();

    assert_eq!(cols_32.len(), 2, "must detect both colliding pairs at N=32");
    assert_eq!(
        cols_32, cols_33,
        "collision pairs & MTV fix hints must be 100% identical across <=32 / >32 BVH boundary"
    );
    assert_eq!(rep_32.warnings, rep_33.warnings);
}

#[test]
fn test_transform_sweep_200_parts_zero_rebuild_thrashing() {
    let mut cache = CompileCache::default();
    let (k_bolt, n_bolt) = make_part_node("bolt_m6", 4.0, 14.0, &mut cache);
    let mut dag = AssemblyDag::new();
    let def_id = dag.register_part_def("bolt_m6", k_bolt, n_bolt);
    let root = dag.add_instance("root", None, None, Mat4::IDENTITY).unwrap();

    let mut inst_ids = Vec::with_capacity(200);
    for i in 0..200usize {
        let pos = Vec3::new((i % 20) as f32 * 25.0, (i / 20) as f32 * 25.0, 0.0);
        let id = dag
            .add_instance(format!("bolt_{i}"), Some(root), Some(def_id), Mat4::from_translation(pos))
            .unwrap();
        inst_ids.push(id);
    }
    dag.sync_transforms_and_bvh();
    let initial_rebuilds = dag.bvh.rebuild_count;

    // Sweep 10 animation frames where 50% (100/200) of instances move every frame!
    let t0 = Instant::now();
    for frame in 1..=10 {
        for &id in &inst_ids[0..100] {
            let cur = dag.instance(id).unwrap().local_transform;
            let next = cur * Mat4::from_translation(Vec3::new(0.5, 0.0, 0.2 * frame as f32));
            dag.set_local_transform(id, next).unwrap();
        }
        let (_, rebuilt) = dag.sync_transforms_and_bvh();
        assert!(!rebuilt, "pure transform sweep must NOT trigger full BVH rebuild");
    }
    let sweep_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(dag.bvh.rebuild_count, initial_rebuilds, "zero thrashing rebuilds during motion sweep");
    assert_eq!(dag.bvh.transform_refit_count, 10);
    assert_eq!(dag.geometry_update_count, 0, "zero geometry recomputes during motion sweep");

    // Verify refitted BVH still matches fresh full rebuild 100%
    let refit_pairs = dag.broad_phase_pairs(1.0);
    let leaves: Vec<(u32, [f32; 6])> = dag
        .instances()
        .iter()
        .filter(|n| n.part_def.is_some())
        .map(|n| (n.id, n.world_aabb))
        .collect();
    let fresh_pairs = AssemblyBvh::build(&leaves).query_overlapping_pairs(1.0);
    assert_eq!(refit_pairs, fresh_pairs);

    println!(
        "[PHASE2 HARDENING] 200-part 10-frame 50%-moving motion sweep: total={sweep_ms:.3}ms ({:.3}ms/frame) | rebuilds={} | transform_refits={}",
        sweep_ms / 10.0,
        dag.bvh.rebuild_count - initial_rebuilds,
        dag.bvh.transform_refit_count
    );
}

#[test]
fn test_cow_detach_instance_path_stability_and_candidate_migration() {
    let mut cache = CompileCache::default();
    let (k_bolt, n_bolt) = make_part_node("bolt_m6", 4.0, 14.0, &mut cache);
    let (_, n_edited) = make_part_node("bolt_m6_bevel", 4.1, 14.0, &mut cache);
    let mut dag = AssemblyDag::new();
    let def_id = dag.register_part_def("bolt_m6", k_bolt, n_bolt);
    let root = dag.add_instance("frame", None, None, Mat4::IDENTITY).unwrap();
    let bank = dag.add_instance("bank_a", Some(root), None, Mat4::IDENTITY).unwrap();
    let inst_id = dag
        .add_instance("bolt_4", Some(bank), Some(def_id), Mat4::IDENTITY)
        .unwrap();
    dag.sync_transforms_and_bvh();

    let path_before = dag.instance(inst_id).unwrap().instance_path.clone();
    dag.detach_instance_cow(inst_id, "MeshBevel", 0x1234, (*n_edited).clone())
        .unwrap();
    let path_after = dag.instance(inst_id).unwrap().instance_path.clone();

    // instance_path remains stable after COW detach, and detach_history + candidate reason record migration
    assert_eq!(path_before, path_after);
    assert_eq!(dag.detach_history().len(), 1);
    let cands = dag.rank_cross_part_candidates("top_rim", SemanticKind::Edge, Some("bolt_4"), 5);
    assert!(!cands.is_empty());
    assert!(
        cands[0].reason.contains("detached from 'bolt_m6' via MeshBevel"),
        "candidate reason should disclose COW detachment: {}",
        cands[0].reason
    );
}

#[test]
fn test_step_target_profile_and_roundtrip_verification() {
    assert_eq!(StepTargetProfile::ExternalCam.default_mode(), StepExportMode::Flattened);
    assert_eq!(StepTargetProfile::CadAssembly.default_mode(), StepExportMode::AssemblyInstanced);

    let mut cache = CompileCache::default();
    let (k_bolt, n_bolt) = make_part_node("bolt_m6", 4.0, 14.0, &mut cache);
    let mut dag = AssemblyDag::new();
    let def_id = dag.register_part_def("bolt_m6", k_bolt, n_bolt);
    for i in 0..20usize {
        dag.add_instance(
            format!("b_{i}"),
            None,
            Some(def_id),
            Mat4::from_translation(Vec3::new(i as f32 * 20.0, 0.0, 0.0)),
        )
        .unwrap();
    }
    dag.sync_transforms_and_bvh();

    let step_inst = export_step_from_dag("rt_inst", &dag, StepTargetProfile::CadAssembly.default_mode());
    let rt_inst = verify_step_roundtrip(&step_inst);
    assert!(rt_inst.passed, "instanced STEP roundtrip must pass: {:?}", rt_inst);
    assert_eq!(rt_inst.structural.assembly_occurrence_count, 20);
    assert!(rt_inst.placement_count >= 21);

    let step_flat = export_step_from_dag("rt_flat", &dag, StepTargetProfile::ExternalCam.default_mode());
    let rt_flat = verify_step_roundtrip(&step_flat);
    assert!(rt_flat.passed, "flattened STEP roundtrip must pass: {:?}", rt_flat);
    assert_eq!(rt_flat.structural.solid_count, 20);
    assert!(rt_flat.bbox_volume_cm3 > 40.0);
}

#[test]
fn test_verify_mode_fast_vs_full_collision_equivalence_and_200_part_narrowphase_memory_bench() {
    // 1. 200-part Fast vs Full validation + narrow-phase collision benchmark
    let scene_200 = build_n_part_scene(200);
    let t_fast = Instant::now();
    let rep_fast = inspect_scene_with_mode(&scene_200, VerifyMode::Fast);
    let fast_ms = t_fast.elapsed().as_secs_f64() * 1000.0;

    let t_full = Instant::now();
    let rep_full = inspect_scene_with_mode(&scene_200, VerifyMode::Full);
    let full_ms = t_full.elapsed().as_secs_f64() * 1000.0;

    let fast_cols: Vec<_> = rep_fast.clearances.iter().filter(|c| c.exact_collision).map(|c| (&c.part_a, &c.part_b)).collect();
    let full_cols: Vec<_> = rep_full.clearances.iter().filter(|c| c.exact_collision).map(|c| (&c.part_a, &c.part_b)).collect();
    assert_eq!(fast_cols.len(), 2, "must detect both exact collisions in 200-part scene");
    assert_eq!(fast_cols, full_cols, "VerifyMode::Fast and VerifyMode::Full must yield identical collisions");
    assert_eq!(rep_fast.topology.is_watertight, rep_full.topology.is_watertight);
    assert_eq!(rep_fast.topology.degenerate_triangles, rep_full.topology.degenerate_triangles);

    // 2. Total memory footprint at 200 parts + 10x COW detach
    let mut cache = CompileCache::default();
    let (k_bolt, n_bolt) = make_part_node("bolt_m6", 4.0, 14.0, &mut cache);
    let mut dag = AssemblyDag::new();
    let def_id = dag.register_part_def("bolt_m6", k_bolt, n_bolt);
    let mut ids = Vec::new();
    for i in 0..200usize {
        ids.push(
            dag.add_instance(
                format!("b_{i}"),
                None,
                Some(def_id),
                Mat4::from_translation(Vec3::new((i % 20) as f32 * 25.0, (i / 20) as f32 * 25.0, 0.0)),
            )
            .unwrap(),
        );
    }
    dag.sync_transforms_and_bvh();
    let mem_shared_kb = (dag.approx_bytes() + cache.total_bytes()) as f64 / 1024.0;

    for i in 0..10usize {
        let (_, edited) = make_part_node(&format!("bolt_mod_{i}"), 4.0 + 0.05 * (i as f32), 14.0, &mut cache);
        dag.detach_instance_cow(ids[i], "MeshBevel", i as u64, (*edited).clone())
            .unwrap();
    }
    dag.sync_transforms_and_bvh();
    let mem_after_10_detach_kb = (dag.approx_bytes() + cache.total_bytes()) as f64 / 1024.0;

    println!(
        "[PHASE3 BENCH N=200] VerifyMode::Fast={fast_ms:.2}ms vs Full={full_ms:.2}ms ({:.1}x faster) | exact_collisions={} | mem(200 shared)={mem_shared_kb:.1}KB -> mem(+10 COW detach)={mem_after_10_detach_kb:.1}KB",
        full_ms / fast_ms.max(1e-3),
        fast_cols.len()
    );
}

fn empty_doc(name: &str) -> AssetDocument {
    AssetDocument {
        asset_id: name.into(),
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
        ops: Vec::new(),
        assembly: Vec::new(),
    }
}

#[test]
fn test_strict_topology_batch_boolean_attribution_and_step_degenerate_loop_gate() {
    let mut doc = empty_doc("strict_topo_batch_attr");
    doc.strict_topology = true;
    let script = r#"
box("stock", size=[20, 20, 20], at=[0, 0, 0])
cyl("hole_ok", r=3, h=24, at=[5, 0, 0], segs=24)
box("tool_wipeout", size=[40, 40, 40], at=[0, 0, 0])
cyl("hole_after", r=2, h=24, at=[-5, 0, 0], segs=24)
sub("cut1", "stock", "hole_ok")
sub("cut2", "cut1", "tool_wipeout")
sub("cut3", "cut2", "hole_after")
"#;
    let mut env = mechcore_kernel::script::ScriptEnv::default();
    mechcore_kernel::script::eval_mechscript_env(script, &mut doc, &mut env).unwrap();

    let err = mechcore_kernel::compile_document_with_pose_cached(
        &doc,
        &std::collections::HashMap::new(),
        None,
        None,
    )
    .expect_err("strict_topology must reject batch boolean that empties stock");

    match err {
        mechcore_kernel::CompileError::TopologyViolation(v) => {
            assert!(v.empty_result, "expected empty_result=true, got {v:?}");
            assert_eq!(
                v.offending_tool_id.as_deref(),
                Some("tool_wipeout"),
                "batch replay must pinpoint exact offending tool: {v:?}"
            );
            assert!(v.format_actionable().contains("tool_wipeout"));
        }
        other => panic!("expected CompileError::TopologyViolation, got {other:?}"),
    }

    // Verify STEP roundtrip gate catches degenerate VERTEX_LOOP / empty EDGE_LOOP
    let mut torus_doc = empty_doc("torus_step_gate");
    let mut torus_env = mechcore_kernel::script::ScriptEnv::default();
    mechcore_kernel::script::eval_mechscript_env(
        r#"torus("ring", R=30, r=6, at=[0,0,0])"#,
        &mut torus_doc,
        &mut torus_env,
    )
    .unwrap();
    let torus_scene = mechcore_kernel::compile_document(&torus_doc).unwrap();
    let good_step = mechcore_kernel::cad_export::export_step_ap214(&torus_doc, &torus_scene);
    let good_rt = mechcore_kernel::cad_export::verify_step_roundtrip(&good_step);
    assert!(good_rt.passed, "patched torus STEP must pass roundtrip: {good_rt:?}");
    assert_eq!(good_rt.degenerate_loops, 0);

    let bad_step = good_step.replace("EDGE_LOOP(", "VERTEX_LOOP(");
    let bad_rt = mechcore_kernel::cad_export::verify_step_roundtrip(&bad_step);
    assert!(!bad_rt.passed, "STEP containing VERTEX_LOOP must fail roundtrip");
    assert!(bad_rt.degenerate_loops > 0);
}

#[test]
fn test_instanced_step_non_rigid_mirror_cached_swept_and_large_cache() {
    use mechcore_kernel::cad_export::{export_step_ap214_instanced, verify_step_roundtrip};
    use mechcore_kernel::compile_cache::CompileCache;
    use mechcore_kernel::schema::AssemblyNode;
    use mechcore_kernel::{audit_swept_motion_cached, compile_document_with_pose_cached};
    use std::collections::HashMap;

    // 1) Reused assembly with 10 rigid instances + 1 mirrored (non-rigid) instance
    let mut doc = empty_doc("instanced_mirror_test");
    let mut env = mechcore_kernel::script::ScriptEnv::default();
    mechcore_kernel::script::eval_mechscript_env(
        r#"
box("bolt", size=[8, 8, 20], at=[0, 0, 0])
for i in 0..10:
    node("b_" + i, part="bolt", at=[i * 25, 0, 0])
"#,
        &mut doc,
        &mut env,
    )
    .unwrap();
    // Add one mirrored node (scale X = -1, det = -1 => non-rigid => must bake separately)
    doc.assembly.push(AssemblyNode {
        id: "b_mirror".to_string(),
        parent_id: None,
        part_id: Some("bolt".to_string()),
        translation: [0.0, 40.0, 0.0],
        rotation_deg: [0.0, 0.0, 0.0],
        scale: [-1.0, 1.0, 1.0],
        joint: None,
        explode_dir: [0.0, 0.0, 0.0],
        mate: None,
        coupling: None,
        relational: None,
    });

    let mut cache = CompileCache::default();
    let empty_ov = HashMap::new();
    let (scene, compiled_nodes) =
        compile_document_with_pose_cached(&doc, &empty_ov, None, Some(&mut cache)).unwrap();

    let step = export_step_ap214_instanced(&doc, &scene, &compiled_nodes, &empty_ov, None);
    let rt = verify_step_roundtrip(&step);
    assert!(rt.passed, "instanced STEP with mirror must pass roundtrip: {rt:?}");
    assert_eq!(rt.structural.assembly_occurrence_count, 11, "expected 11 NAUO occurrences");
    // 1 prototype solid ("bolt") + 1 baked non-rigid solid ("b_mirror") = 2 solids total
    assert_eq!(rt.structural.solid_count, 2, "rigid instances must share 1 solid + 1 baked mirror solid");

    // 2) audit_swept_motion_cached reuses CompileCache without evicting/recompiling
    let hits_before = cache.hits;
    let swept = audit_swept_motion_cached(&doc, Some(&mut cache)).unwrap();
    assert!(swept.passed, "spaced bolts must pass swept motion audit");
    assert!(cache.hits > hits_before, "audit_swept_motion_cached must hit CompileCache");

    // 3) Cache capacity > 512: 600 unique parts all stay resident and hit on second compile
    let mut big_doc = empty_doc("cache_600_unique");
    let mut big_env = mechcore_kernel::script::ScriptEnv::default();
    mechcore_kernel::script::eval_mechscript_env(
        r#"
for i in 0..600:
    box("u_" + i, size=[10, 10, 10], at=[i * 15, 0, 0])
"#,
        &mut big_doc,
        &mut big_env,
    )
    .unwrap();
    let mut big_cache = CompileCache::default();
    let _ = compile_document_with_pose_cached(&big_doc, &empty_ov, None, Some(&mut big_cache)).unwrap();
    assert_eq!(big_cache.len(), 600, "all 600 unique parts must remain cached");
    let misses_before = big_cache.misses;
    let _ = compile_document_with_pose_cached(&big_doc, &empty_ov, None, Some(&mut big_cache)).unwrap();
    assert_eq!(big_cache.misses, misses_before, "second compile of 600 unique parts must have 0 cache misses");
    assert!(big_cache.hits >= 600, "expected >= 600 cache hits, got {}", big_cache.hits);
}

#[test]
fn test_batch2_gear_earclip_polar_holes_winding_and_piped_overwrite() {
    use mechcore_kernel::inspect::inspect_scene;

    // 1) InvoluteGear watertightness sweep including m=1.612/1.628, z=16
    for &m in &[1.5_f32, 1.612, 1.628, 2.0] {
        for z in 8..=36u32 {
            let mut doc = empty_doc("gear_sweep");
            let mut env = mechcore_kernel::script::ScriptEnv::default();
            let code = format!(r#"gear("g", m={m}, z={z}, h=10, at=[0,0,0])"#);
            mechcore_kernel::script::eval_mechscript_env(&code, &mut doc, &mut env).unwrap();
            let scene = mechcore_kernel::compile_document(&doc).unwrap();
            let rep = inspect_scene(&scene);
            assert!(
                rep.topology.is_watertight
                    && rep.topology.boundary_edges == 0
                    && rep.topology.non_manifold_edges == 0,
                "gear(m={m}, z={z}) must be watertight: {:?}",
                rep.topology
            );
        }
    }

    // 2) PolarHolePattern watertightness sweep with & without center bore across n=3,4,6,8,12
    for &n in &[3u32, 4, 6, 8, 12] {
        for &bore_opt in &[None, Some(10.0_f32)] {
            let mut doc = empty_doc("holes_sweep");
            let mut env = mechcore_kernel::script::ScriptEnv::default();
            let code = match bore_opt {
                Some(b) => format!(
                    "cyl(\"fl\", r=45, h=12, at=[0,0,0])\nholes(\"fl\", n={n}, bcr=32, r=3.5, h=16, bore={b})"
                ),
                None => format!(
                    "cyl(\"fl\", r=45, h=12, at=[0,0,0])\nholes(\"fl\", n={n}, bcr=32, r=3.5, h=16)"
                ),
            };
            mechcore_kernel::script::eval_mechscript_env(&code, &mut doc, &mut env).unwrap();
            let scene = mechcore_kernel::compile_document(&doc).unwrap();
            let rep = inspect_scene(&scene);
            assert!(
                rep.topology.is_watertight
                    && rep.topology.boundary_edges == 0
                    && rep.topology.non_manifold_edges == 0,
                "holes(n={n}, bore={bore_opt:?}) must be watertight: {:?}",
                rep.topology
            );
        }
    }

    // 3) Incremental piped overwrite: re-declaring `box("b1", ...) | bevel(...)` must not double-bevel
    let mut doc = empty_doc("piped_overwrite");
    let mut env = mechcore_kernel::script::ScriptEnv::default();
    mechcore_kernel::script::eval_mechscript_env(
        r#"box("b1", size=[40, 30, 20], at=[0,0,0]) | bevel(r=2.0, sel="top")"#,
        &mut doc,
        &mut env,
    )
    .unwrap();
    let s1 = mechcore_kernel::compile_document(&doc).unwrap();
    assert!(inspect_scene(&s1).topology.is_watertight);

    mechcore_kernel::script::eval_mechscript_env(
        r#"box("b1", size=[50, 30, 20], at=[0,0,0]) | bevel(r=2.0, sel="top")"#,
        &mut doc,
        &mut env,
    )
    .unwrap();
    assert_eq!(doc.ops.len(), 2, "stale self-referencing bevel must be pruned on piped overwrite");
    let s2 = mechcore_kernel::compile_document(&doc).unwrap();
    let rep2 = inspect_scene(&s2);
    assert!(rep2.topology.is_watertight, "overwritten piped part must stay watertight");
    assert!((rep2.global_size[0] - 50.0).abs() < 0.1, "expected updated X size 50.0, got {:?}", rep2.global_size);
}


#[test]
fn batch3_polar_holes_all_bore_ratios_and_thin_web_watertight() {
    // Exhaustive sweep covering previously failing regimes where bore_r >= bcr * cos(PI / n)
    let r = 30.0_f32;
    let h = 10.0_f32;
    let bcr = 20.0_f32;
    let hr = 3.0_f32;
    for &n in &[1u32, 2, 3, 4, 6, 8] {
        for &bore in &[0.0_f32, 4.0, 8.0, 10.0, 14.0, 16.0] {
            let mut doc = empty_doc("holes_batch3");
            let mut env = mechcore_kernel::script::ScriptEnv::default();
            let code = if bore > 0.0 {
                format!(
                    "cyl(\"fl\", r={r}, h={h}, at=[0,0,0])\nholes(\"fl\", n={n}, bcr={bcr}, r={hr}, h=14, bore={bore})"
                )
            } else {
                format!(
                    "cyl(\"fl\", r={r}, h={h}, at=[0,0,0])\nholes(\"fl\", n={n}, bcr={bcr}, r={hr}, h=14)"
                )
            };
            mechcore_kernel::script::eval_mechscript_env(&code, &mut doc, &mut env).unwrap();
            let scene = mechcore_kernel::compile_document(&doc).unwrap();
            let rep = inspect_scene(&scene);
            assert!(
                rep.topology.is_watertight
                    && rep.topology.boundary_edges == 0
                    && rep.topology.non_manifold_edges == 0
                    && rep.topology.degenerate_triangles == 0,
                "holes(n={n}, bore={bore}) failed topology: {:?}",
                rep.topology
            );
        }
    }

    // Thin-web extreme sagitta test: outer_r=30, bcr=25, hr=4.9 (0.1mm web)
    let mut doc = empty_doc("holes_thin_web");
    let mut env = mechcore_kernel::script::ScriptEnv::default();
    mechcore_kernel::script::eval_mechscript_env(
        "cyl(\"fl\", r=30, h=10, at=[0,0,0])\nholes(\"fl\", n=2, bcr=25, r=4.9, h=14, bore=15)",
        &mut doc,
        &mut env,
    )
    .unwrap();
    let scene = mechcore_kernel::compile_document(&doc).unwrap();
    let rep = inspect_scene(&scene);
    assert!(
        rep.topology.is_watertight
            && rep.topology.boundary_edges == 0
            && rep.topology.non_manifold_edges == 0
            && rep.topology.degenerate_triangles == 0,
        "thin-web holes failed topology: {:?}",
        rep.topology
    );
}

#[test]
fn batch3_script_pipe_and_cross_type_overwrite_semantics() {
    // #1a: Self-referencing stage 0 in pipe (`bevel | shell`) must keep bevel
    let mut doc = empty_doc("pipe_1a");
    let mut env = mechcore_kernel::script::ScriptEnv::default();
    mechcore_kernel::script::eval_mechscript_env(
        "box(\"b1\", size=[20,20,20], at=[0,0,0])\nbevel(\"b1\", src=\"b1\", r=2.0, sel=\"top\") | shell(t=1.5)",
        &mut doc,
        &mut env,
    )
    .unwrap();
    assert_eq!(doc.ops.len(), 3, "bevel | shell must preserve all 3 ops (box, bevel, shell)");
    let s1a = mechcore_kernel::compile_document(&doc).unwrap();
    assert!(inspect_scene(&s1a).topology.is_watertight);

    // #1b: Overwriting piped base `box("b1") | bevel(r=3.0)` before downstream `sub("final", "b1", "c1")`
    let mut doc = empty_doc("pipe_1b");
    let mut env = mechcore_kernel::script::ScriptEnv::default();
    mechcore_kernel::script::eval_mechscript_env(
        "box(\"b1\", size=[30,30,30], at=[0,0,0])\ncyl(\"c1\", r=8, h=40, at=[0,0,0])\nsub(\"final\", \"b1\", \"c1\")",
        &mut doc,
        &mut env,
    )
    .unwrap();
    mechcore_kernel::script::eval_mechscript_env(
        "box(\"b1\", size=[30,30,30], at=[0,0,0]) | bevel(r=3.0)",
        &mut doc,
        &mut env,
    )
    .unwrap();
    let s1b = mechcore_kernel::compile_document(&doc).unwrap();
    assert_eq!(s1b.parts.len(), 1, "b1 must be consumed by sub(final), no ghost duplicate");
    assert_eq!(s1b.parts[0].id, "final");

    // #1c: Cross-type overwrite `box("b1") | bevel` -> `cyl("b1")` must prune stale bevel
    let mut doc = empty_doc("pipe_1c");
    let mut env = mechcore_kernel::script::ScriptEnv::default();
    mechcore_kernel::script::eval_mechscript_env(
        "box(\"b1\", size=[20,20,20], at=[0,0,0]) | bevel(r=1.0)",
        &mut doc,
        &mut env,
    )
    .unwrap();
    mechcore_kernel::script::eval_mechscript_env(
        "cyl(\"b1\", r=15, h=20, at=[0,0,0])",
        &mut doc,
        &mut env,
    )
    .unwrap();
    assert_eq!(doc.ops.len(), 1, "cross-type overwrite box->cyl must prune stale bevel");

    // #1d: Cross-type overwrite `cyl("f") + holes("f")` -> `box("f")` must prune stale holes and compile cleanly
    let mut doc = empty_doc("pipe_1d");
    let mut env = mechcore_kernel::script::ScriptEnv::default();
    mechcore_kernel::script::eval_mechscript_env(
        "cyl(\"f\", r=30, h=10, at=[0,0,0])\nholes(\"f\", n=4, bcr=20, r=3, h=14)",
        &mut doc,
        &mut env,
    )
    .unwrap();
    mechcore_kernel::script::eval_mechscript_env(
        "box(\"f\", size=[20,20,10], at=[0,0,0])",
        &mut doc,
        &mut env,
    )
    .unwrap();
    assert_eq!(doc.ops.len(), 1, "cross-type overwrite cyl->box must prune stale PolarHolePattern");
    let s1d = mechcore_kernel::compile_document(&doc).unwrap();
    assert!(inspect_scene(&s1d).topology.is_watertight);

    // Same-type parametric tweak `cyl("f") + holes("f")` -> `cyl("f", r=35)` MUST preserve holes
    let mut doc = empty_doc("same_type_preserve");
    let mut env = mechcore_kernel::script::ScriptEnv::default();
    mechcore_kernel::script::eval_mechscript_env(
        "cyl(\"f\", r=30, h=10, at=[0,0,0])\nholes(\"f\", n=4, bcr=20, r=3, h=14)",
        &mut doc,
        &mut env,
    )
    .unwrap();
    mechcore_kernel::script::eval_mechscript_env(
        "cyl(\"f\", r=35, h=10, at=[0,0,0])",
        &mut doc,
        &mut env,
    )
    .unwrap();
    assert_eq!(doc.ops.len(), 2, "same-type cyl tweak must preserve PolarHolePattern");
    let s_keep = mechcore_kernel::compile_document(&doc).unwrap();
    assert!(inspect_scene(&s_keep).topology.is_watertight);

    // Pipe stage referencing external tool defined AFTER base: must insert after tool
    let mut doc = empty_doc("pipe_ext_dep");
    let mut env = mechcore_kernel::script::ScriptEnv::default();
    mechcore_kernel::script::eval_mechscript_env(
        "box(\"b1\", size=[30,30,30], at=[0,0,0])\ncyl(\"cut\", r=6, h=40, at=[0,0,0])",
        &mut doc,
        &mut env,
    )
    .unwrap();
    mechcore_kernel::script::eval_mechscript_env(
        "box(\"b1\", size=[30,30,30], at=[0,0,0]) | sub(\"b1\", \"cut\")",
        &mut doc,
        &mut env,
    )
    .unwrap();
    let s_ext = mechcore_kernel::compile_document(&doc).unwrap();
    assert!(inspect_scene(&s_ext).topology.is_watertight);
}

#[test]
fn batch3_serialized_mcb_size_matches_serialize_mcb() {
    let mut doc = empty_doc("mcb_size_check");
    let mut env = mechcore_kernel::script::ScriptEnv::default();
    mechcore_kernel::script::eval_mechscript_env(
        "box(\"b\", size=[20,20,20], at=[0,0,0])\ncyl(\"c\", r=10, h=30, at=[30,0,0])",
        &mut doc,
        &mut env,
    )
    .unwrap();
    let scene = mechcore_kernel::compile_document(&doc).unwrap();
    let bytes = mechcore_kernel::serializer::serialize_mcb(&scene);
    assert_eq!(
        mechcore_kernel::serializer::serialized_mcb_size(&scene),
        bytes.len()
    );
}
