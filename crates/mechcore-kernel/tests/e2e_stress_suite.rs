use glam::{Mat4, Vec3};
use mechcore_kernel::assembly_bvh::AssemblyBvh;
use mechcore_kernel::assembly_dag::AssemblyDag;
use mechcore_kernel::cad_export::{
    export_step_ap214, export_step_from_dag, verify_step_roundtrip, StepExportMode,
};
use mechcore_kernel::compile_cache::{CompileCache, CompiledNode, SemanticKind};
use mechcore_kernel::inspect::{inspect_scene_with_mode, PartBounds, VerifyMode};
use mechcore_kernel::io_formats::export_glb_from_dag;
use mechcore_kernel::mesh::{CompiledScene, Mesh};
use mechcore_kernel::schema::{AssetDocument, BooleanKind, FeatureOp};
use mechcore_kernel::{compile_document, compile_document_cached};
use std::collections::HashMap;
use std::fs;
use std::sync::Arc;
use std::time::Instant;

fn doc_with_ops(asset_id: &str, ops: Vec<FeatureOp>) -> AssetDocument {
    AssetDocument {
        asset_id: asset_id.to_string(),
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
        ops,
        assembly: Vec::new(),
    }
}

fn read_process_rss_kb() -> Option<usize> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb_str = rest.split_whitespace().next()?;
            return kb_str.parse::<usize>().ok();
        }
    }
    None
}

#[test]
fn e2e_scenario1_complex_spring_flange_assembly_and_step_export() {
    let out_dir = "/tmp/mechcore_stress";
    let _ = fs::create_dir_all(out_dir);
    let mut cache = CompileCache::default();

    // 1. Single-part variable-density / ground-end spring (HelixCoil + bottom/top end seats via BatchUnion)
    let spring_doc = doc_with_ops(
        "spring_ground_ends",
        vec![
            FeatureOp::HelixCoil {
                id: "wire_coil".into(),
                major_radius: 16.0,
                wire_radius: 2.5,
                turns: 5.0,
                pitch: 8.0,
                radial_segments: 24,
                center: [0.0, 0.0, 0.0],
                color: None,
                material: None,
            },
            FeatureOp::Cylinder {
                id: "seat_bot".into(),
                radius: 20.0,
                height: 3.0,
                segments: 32,
                center: [0.0, 0.0, -21.0],
                attach_on: None,
                color: None,
                material: None,
            },
            FeatureOp::Cylinder {
                id: "seat_top".into(),
                radius: 20.0,
                height: 3.0,
                segments: 32,
                center: [0.0, 0.0, 21.0],
                attach_on: None,
                color: None,
                material: None,
            },
            FeatureOp::Boolean {
                id: "spring_u1".into(),
                op: BooleanKind::Union,
                target_id: "wire_coil".into(),
                tool_id: "seat_bot".into(),
                consume_operands: true,
            },
            FeatureOp::Boolean {
                id: "spring_full".into(),
                op: BooleanKind::Union,
                target_id: "spring_u1".into(),
                tool_id: "seat_top".into(),
                consume_operands: true,
            },
        ],
    );
    let t_sp = Instant::now();
    let (spring_scene, spring_nodes) = compile_document_cached(&spring_doc, &mut cache).expect("spring");
    let spring_ms = t_sp.elapsed().as_secs_f64() * 1000.0;
    let (spring_key, spring_node) = spring_nodes["spring_full"].clone();
    assert!(spring_node.has_semantic("wire_surface"));
    assert!(spring_node.has_semantic("end_face"));

    // Export standalone spring STEP for OCP check
    let spring_step = export_step_ap214(&spring_doc, &spring_scene);
    fs::write(format!("{out_dir}/spring_only.step"), &spring_step).unwrap();

    // 2. Multi-hole flange (8 bolt holes + center bore)
    let flange_doc = doc_with_ops(
        "multi_hole_flange",
        vec![
            FeatureOp::Cylinder {
                id: "flange".into(),
                radius: 50.0,
                height: 12.0,
                segments: 64,
                center: [0.0, 0.0, 0.0],
                attach_on: None,
                color: None,
                material: None,
            },
            FeatureOp::PolarHolePattern {
                target_id: "flange".into(),
                count: 8,
                bolt_circle_radius: 36.0,
                hole_radius: 4.5,
                height: 16.0,
                hole_segments: 24,
                center_bore_radius: Some(15.0),
            },
        ],
    );
    let t_fl = Instant::now();
    let (flange_scene, flange_nodes) = compile_document_cached(&flange_doc, &mut cache).expect("flange");
    let flange_ms = t_fl.elapsed().as_secs_f64() * 1000.0;
    let (flange_key, flange_node) = flange_nodes["flange"].clone();
    let flange_step = export_step_ap214(&flange_doc, &flange_scene);
    fs::write(format!("{out_dir}/flange_holes.step"), &flange_step).unwrap();

    // 3. Housing sleeve, end cap, bolt, washer
    let housing_doc = doc_with_ops(
        "housing",
        vec![FeatureOp::Cylinder {
            id: "housing".into(),
            radius: 52.0,
            height: 60.0,
            segments: 48,
            center: [0.0, 0.0, 0.0],
            attach_on: None,
            color: None,
            material: None,
        }],
    );
    let (_, housing_nodes) = compile_document_cached(&housing_doc, &mut cache).unwrap();
    let (housing_key, housing_node) = housing_nodes["housing"].clone();

    let bolt_doc = doc_with_ops(
        "bolt_m8",
        vec![FeatureOp::Cylinder {
            id: "bolt_m8".into(),
            radius: 4.0,
            height: 22.0,
            segments: 24,
            center: [0.0, 0.0, 0.0],
            attach_on: None,
            color: None,
            material: None,
        }],
    );
    let (_, bolt_nodes) = compile_document_cached(&bolt_doc, &mut cache).unwrap();
    let (bolt_key, bolt_node) = bolt_nodes["bolt_m8"].clone();

    let washer_doc = doc_with_ops(
        "washer_m8",
        vec![FeatureOp::Cylinder {
            id: "washer_m8".into(),
            radius: 7.5,
            height: 2.0,
            segments: 24,
            center: [0.0, 0.0, 0.0],
            attach_on: None,
            color: None,
            material: None,
        }],
    );
    let (_, washer_nodes) = compile_document_cached(&washer_doc, &mut cache).unwrap();
    let (washer_key, washer_node) = washer_nodes["washer_m8"].clone();

    // 4. Assemble 36-instance Spring-Flange AssemblyDag
    let mut dag = AssemblyDag::new();
    let d_spring = dag.register_part_def("spring_full", spring_key, spring_node);
    let d_flange = dag.register_part_def("flange", flange_key, flange_node);
    let d_housing = dag.register_part_def("housing", housing_key, housing_node);
    let d_bolt = dag.register_part_def("bolt_m8", bolt_key, bolt_node);
    let d_washer = dag.register_part_def("washer_m8", washer_key, washer_node);

    let root = dag.add_instance("spring_flange_asm", None, None, Mat4::IDENTITY).unwrap();
    dag.add_instance("housing_body", Some(root), Some(d_housing), Mat4::from_translation(Vec3::new(0.0, 0.0, 0.0))).unwrap();
    dag.add_instance("spring_core", Some(root), Some(d_spring), Mat4::from_translation(Vec3::new(0.0, 0.0, 0.0))).unwrap();
    dag.add_instance("flange_bottom", Some(root), Some(d_flange), Mat4::from_translation(Vec3::new(0.0, 0.0, -38.0))).unwrap();
    let cap_id = dag.add_instance("flange_top_cap", Some(root), Some(d_flange), Mat4::from_translation(Vec3::new(0.0, 0.0, 38.0))).unwrap();

    // 16 bolts + 16 washers arranged on top & bottom bolt circles (r=36mm) -> 4 + 32 = 36 part instances
    for ring_idx in 0..2 {
        let z_bolt = if ring_idx == 0 { -40.0 } else { 40.0 };
        let z_wash = if ring_idx == 0 { -45.5 } else { 45.5 };
        for k in 0..8 {
            let ang = (k as f32) * std::f32::consts::TAU / 8.0;
            let x = 36.0 * ang.cos();
            let y = 36.0 * ang.sin();
            dag.add_instance(
                format!("bolt_{ring_idx}_{k}"),
                Some(root),
                Some(d_bolt),
                Mat4::from_translation(Vec3::new(x, y, z_bolt)),
            )
            .unwrap();
            dag.add_instance(
                format!("washer_{ring_idx}_{k}"),
                Some(root),
                Some(d_washer),
                Mat4::from_translation(Vec3::new(x, y, z_wash)),
            )
            .unwrap();
        }
    }
    dag.sync_transforms_and_bvh();

    // Kinematic cap lift motion (5 frames) -> verify 0 rebuilds, 5 transform refits
    for f in 1..=5 {
        dag.set_local_transform(cap_id, Mat4::from_translation(Vec3::new(0.0, 0.0, 38.0 + f as f32 * 4.0)))
            .unwrap();
        let (_, rebuilt) = dag.sync_transforms_and_bvh();
        assert!(!rebuilt);
    }
    // Reset cap back to assembled position for export
    dag.set_local_transform(cap_id, Mat4::from_translation(Vec3::new(0.0, 0.0, 38.0))).unwrap();
    dag.sync_transforms_and_bvh();

    // Export GLB + STEP (Instanced vs Flattened)
    let t_glb = Instant::now();
    let glb = export_glb_from_dag("spring_flange_36", &dag, None);
    let glb_ms = t_glb.elapsed().as_secs_f64() * 1000.0;

    let t_si = Instant::now();
    let step_inst = export_step_from_dag("spring_flange_36", &dag, StepExportMode::AssemblyInstanced);
    let step_inst_ms = t_si.elapsed().as_secs_f64() * 1000.0;
    let rt_inst = verify_step_roundtrip(&step_inst);
    assert!(rt_inst.passed);
    fs::write(format!("{out_dir}/spring_flange_instanced.step"), &step_inst).unwrap();

    let t_sf = Instant::now();
    let step_flat = export_step_from_dag("spring_flange_36_flat", &dag, StepExportMode::Flattened);
    let step_flat_ms = t_sf.elapsed().as_secs_f64() * 1000.0;
    let rt_flat = verify_step_roundtrip(&step_flat);
    assert!(rt_flat.passed);
    fs::write(format!("{out_dir}/spring_flange_flattened.step"), &step_flat).unwrap();

    // Build flat CompiledScene to verify Fast vs Full collision equivalence on this 36-part assembly
    let mut big_mesh = Mesh::new();
    let mut parts = Vec::new();
    for inst in dag.instances() {
        let Some(def_id) = inst.part_def else { continue };
        let def = dag.part_def(def_id).unwrap();
        let m = mechcore_kernel::assembly::transform_mesh(&def.compiled.mesh, inst.world_transform);
        let (min, max) = m.compute_aabb();
        let idx_off = big_mesh.index_count();
        let idx_cnt = m.index_count();
        let v_cnt = m.vertex_count();
        let t_cnt = m.triangle_count();
        big_mesh.append(&m);
        parts.push(PartBounds {
            id: inst.node_id.clone(),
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
        asset_id: "spring_flange_36".into(),
        material_preset: "brushed_steel".into(),
        static_index_count: big_mesh.index_count() as u32,
        mesh: big_mesh,
        prototype_slices: Vec::new(),
        instances: Vec::new(),
        parts,
        bom: Vec::new(),
    };
    let t_fast = Instant::now();
    let rep_fast = inspect_scene_with_mode(&scene, VerifyMode::Fast);
    let fast_ms = t_fast.elapsed().as_secs_f64() * 1000.0;
    let t_full = Instant::now();
    let rep_full = inspect_scene_with_mode(&scene, VerifyMode::Full);
    let full_ms = t_full.elapsed().as_secs_f64() * 1000.0;
    let fast_cols: Vec<_> = rep_fast.clearances.iter().filter(|c| c.exact_collision).map(|c| (&c.part_a, &c.part_b)).collect();
    let full_cols: Vec<_> = rep_full.clearances.iter().filter(|c| c.exact_collision).map(|c| (&c.part_a, &c.part_b)).collect();
    assert_eq!(fast_cols, full_cols, "Fast and Full must produce identical collision sets");

    println!(
        "[STRESS S1: 36-part Spring-Flange] spring={spring_ms:.2}ms ({} tris) | flange_8holes={flange_ms:.2}ms ({} tris) | GLB={:.1}KB ({glb_ms:.2}ms) | STEP_inst={:.1}KB ({step_inst_ms:.2}ms, occ={}) | STEP_flat={:.1}KB ({step_flat_ms:.2}ms, solids={}) | Fast={fast_ms:.2}ms vs Full={full_ms:.2}ms (cols={})",
        spring_scene.mesh.triangle_count(),
        flange_scene.mesh.triangle_count(),
        glb.len() as f64 / 1024.0,
        step_inst.len() as f64 / 1024.0,
        rt_inst.structural.assembly_occurrence_count,
        step_flat.len() as f64 / 1024.0,
        rt_flat.structural.solid_count,
        fast_cols.len()
    );
}

#[test]
fn e2e_scenario3_high_poly_200_500_memory_cow_lru_stress() {
    let out_dir = "/tmp/mechcore_stress";
    let _ = fs::create_dir_all(out_dir);

    // High-triangle-count definitions: 6-turn high-res coil + 64-seg 8-hole flange
    let high_coil_doc = doc_with_ops(
        "hp_coil",
        vec![FeatureOp::HelixCoil {
            id: "hp_coil".into(),
            major_radius: 16.0,
            wire_radius: 2.2,
            turns: 6.0,
            pitch: 7.5,
            radial_segments: 32,
            center: [0.0, 0.0, 0.0],
            color: None,
            material: None,
        }],
    );
    let high_flange_doc = doc_with_ops(
        "hp_flange",
        vec![
            FeatureOp::Cylinder {
                id: "hp_flange".into(),
                radius: 45.0,
                height: 12.0,
                segments: 64,
                center: [0.0, 0.0, 0.0],
                attach_on: None,
                color: None,
                material: None,
            },
            FeatureOp::PolarHolePattern {
                target_id: "hp_flange".into(),
                count: 12,
                bolt_circle_radius: 34.0,
                hole_radius: 3.5,
                height: 16.0,
                hole_segments: 24,
                center_bore_radius: Some(14.0),
            },
        ],
    );

    // Tight byte-capped CompileCache (512 KB) to stress LRU eviction under high-poly churn
    let mut cache = CompileCache::new(64, 512 * 1024);
    let (_, coil_nodes) = compile_document_cached(&high_coil_doc, &mut cache).unwrap();
    let (_, flange_nodes) = compile_document_cached(&high_flange_doc, &mut cache).unwrap();
    let (coil_key, coil_node) = coil_nodes["hp_coil"].clone();
    let (flange_key, flange_node) = flange_nodes["hp_flange"].clone();
    let coil_tris = coil_node.mesh.triangle_count();
    let flange_tris = flange_node.mesh.triangle_count();

    // Generate 12 distinct high-poly variants to verify LRU byte-cap eviction strictly holds
    for v in 0..12u32 {
        let var_doc = doc_with_ops(
            &format!("hp_var_{v}"),
            vec![FeatureOp::HelixCoil {
                id: format!("hp_var_{v}"),
                major_radius: 14.0 + v as f32 * 0.5,
                wire_radius: 2.0,
                turns: 5.0,
                pitch: 7.0,
                radial_segments: 28,
                center: [0.0, 0.0, 0.0],
                color: None,
                material: None,
            }],
        );
        compile_document_cached(&var_doc, &mut cache).unwrap();
    }
    assert!(
        cache.total_bytes() <= 512 * 1024,
        "LRU byte cap violated: {}",
        cache.total_bytes()
    );
    assert!(cache.evictions > 0, "expected LRU byte-cap evictions under high-poly churn");

    for &n in &[200usize, 500] {
        let rss_before = read_process_rss_kb().unwrap_or(0);
        let mut dag = AssemblyDag::new();
        let d_coil = dag.register_part_def("hp_coil", coil_key.clone(), Arc::clone(&coil_node));
        let d_flange = dag.register_part_def("hp_flange", flange_key.clone(), Arc::clone(&flange_node));
        let root = dag.add_instance("root", None, None, Mat4::IDENTITY).unwrap();

        let mut ids = Vec::with_capacity(n);
        for i in 0..n {
            let def = if i % 2 == 0 { d_coil } else { d_flange };
            let pos = Vec3::new((i % 25) as f32 * 120.0, (i / 25) as f32 * 120.0, 0.0);
            ids.push(
                dag.add_instance(format!("hp_{i}"), Some(root), Some(def), Mat4::from_translation(pos))
                    .unwrap(),
            );
        }
        let t_build = Instant::now();
        dag.sync_transforms_and_bvh();
        let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;
        let mem_shared_kb = dag.approx_bytes() as f64 / 1024.0;
        let logical_tris = (n / 2) * coil_tris + (n - n / 2) * flange_tris;

        // 20x COW detaches
        let t_cow = Instant::now();
        for k in 0..20usize {
            let edited = CompiledNode::from_mesh(
                Arc::clone(&coil_node.mesh),
                coil_node.geo.clone(),
                "MeshBevel",
                vec![format!("hp_cow_{k}")],
                Vec::new(),
            );
            dag.detach_instance_cow(ids[k], "MeshBevel", k as u64, edited)
                .unwrap();
        }
        dag.sync_transforms_and_bvh();
        let cow_ms = t_cow.elapsed().as_secs_f64() * 1000.0;
        let mem_after_cow_kb = dag.approx_bytes() as f64 / 1024.0;

        // 20-frame motion sweep moving 50% of instances every frame
        let base_rebuilds = dag.bvh.rebuild_count;
        let t_sweep = Instant::now();
        for f in 1..=20 {
            for &id in &ids[0..(n / 2)] {
                let cur = dag.instance(id).unwrap().local_transform;
                dag.set_local_transform(id, cur * Mat4::from_translation(Vec3::new(0.25, 0.0, 0.1 * f as f32)))
                    .unwrap();
            }
            let (_, rebuilt) = dag.sync_transforms_and_bvh();
            assert!(!rebuilt);
        }
        let sweep_ms = t_sweep.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(dag.bvh.rebuild_count, base_rebuilds);

        // Verify BVH refit matches full rebuild
        let refit_pairs = dag.broad_phase_pairs(1.0);
        let leaves: Vec<(u32, [f32; 6])> = dag
            .instances()
            .iter()
            .filter(|x| x.part_def.is_some())
            .map(|x| (x.id, x.world_aabb))
            .collect();
        assert_eq!(refit_pairs, AssemblyBvh::build(&leaves).query_overlapping_pairs(1.0));

        // Instanced GLB + Instanced STEP timing
        let t_glb = Instant::now();
        let glb = export_glb_from_dag(&format!("hp_{n}"), &dag, None);
        let glb_ms = t_glb.elapsed().as_secs_f64() * 1000.0;

        let t_step = Instant::now();
        let step_inst = export_step_from_dag(&format!("hp_{n}"), &dag, StepExportMode::AssemblyInstanced);
        let step_ms = t_step.elapsed().as_secs_f64() * 1000.0;
        let rt = verify_step_roundtrip(&step_inst);
        assert!(rt.passed);
        if n == 200 {
            fs::write(format!("{out_dir}/highpoly_200_instanced.step"), &step_inst).unwrap();
        }
        let rss_after = read_process_rss_kb().unwrap_or(0);

        // Verify cross-part candidate disambiguation still sees detached history
        let cands = dag.rank_cross_part_candidates("wire_surface", SemanticKind::Face, Some("hp_0"), 5);
        assert!(!cands.is_empty());

        println!(
            "[STRESS S3 N={n:3}, {logical_tris} logical tris] build={build_ms:.2}ms | 20xCOW={cow_ms:.2}ms | 20-frame 50%-sweep={sweep_ms:.2}ms ({:.3}ms/f, rebuilds=0) | mem={mem_shared_kb:.1}KB->{mem_after_cow_kb:.1}KB (RSS {rss_before}->{rss_after}KB) | GLB={:.1}KB ({glb_ms:.2}ms) | STEP_inst={:.1}KB ({step_ms:.2}ms) | cache_evictions={}",
            sweep_ms / 20.0,
            glb.len() as f64 / 1024.0,
            step_inst.len() as f64 / 1024.0,
            cache.evictions
        );
    }

    // Touch compile_document to keep unused_imports clean if needed
    let _ = compile_document(&high_flange_doc).unwrap();
}
