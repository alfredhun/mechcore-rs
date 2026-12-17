use mechcore_kernel::compile_cache::{CompileCache, CompileCacheKey, CompiledNode};
use mechcore_kernel::schema::{AssetDocument, BooleanKind, FeatureOp, SemanticSelector};
use mechcore_kernel::{compile_document, compile_document_cached, CompileError};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

fn base_doc(asset_id: &str, ops: Vec<FeatureOp>) -> AssetDocument {
    AssetDocument {
        asset_id: asset_id.to_string(),
        units: "mm".to_string(),
        coordinate_system: "right_handed_z_up".to_string(),
        material_preset: "brushed_steel".to_string(),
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

#[test]
fn test_dirty_subgraph_partial_recompute_and_hit_rate() {
    let mut cache = CompileCache::default();

    let doc_v1 = base_doc(
        "dirty_sub_v1",
        vec![
            FeatureOp::Cylinder {
                id: "base".into(),
                radius: 40.0,
                height: 12.0,
                segments: 48,
                center: [0.0, 0.0, 0.0],
                attach_on: None,
                color: None,
                material: None,
            },
            FeatureOp::Box {
                id: "boss".into(),
                size: [18.0, 18.0, 14.0],
                center: [0.0, 0.0, 12.0],
                attach_on: None,
                color: None,
                material: None,
            },
            FeatureOp::Cylinder {
                id: "bore".into(),
                radius: 8.0,
                height: 40.0,
                segments: 32,
                center: [0.0, 0.0, 5.0],
                attach_on: None,
                color: None,
                material: None,
            },
            FeatureOp::Boolean {
                id: "body_cut".into(),
                op: BooleanKind::Subtract,
                target_id: "base".into(),
                tool_id: "bore".into(),
                consume_operands: true,
            },
            FeatureOp::HelixCoil {
                id: "spring".into(),
                major_radius: 14.0,
                wire_radius: 2.0,
                turns: 3.0,
                pitch: 6.0,
                radial_segments: 16,
                center: [60.0, 0.0, 0.0],
                color: None,
                material: None,
            },
        ],
    );

    let (_, nodes_v1) = compile_document_cached(&doc_v1, &mut cache).expect("v1 compile");
    assert_eq!(cache.hits, 0);
    assert_eq!(cache.misses, 5);
    assert!(nodes_v1["base"].1.geo.is_some(), "full GeoMesh must be cached");
    assert!(nodes_v1["spring"].1.has_semantic("wire_surface"));

    // Tweak ONLY 'boss' height; 'base', 'bore', 'body_cut', and 'spring' must all hit cache!
    let mut doc_v2 = doc_v1.clone();
    if let FeatureOp::Box { size, .. } = &mut doc_v2.ops[1] {
        size[2] = 22.0;
    }
    let (_, nodes_v2) = compile_document_cached(&doc_v2, &mut cache).expect("v2 compile");

    // 4 out of 5 ops hit cache; only 'boss' recomputed
    assert_eq!(cache.hits, 4, "expected 4 cache hits on unchanged subgraph");
    assert_eq!(cache.misses, 6, "expected only 1 new miss for dirty 'boss'");
    assert!(
        Arc::ptr_eq(&nodes_v1["body_cut"].1.mesh, &nodes_v2["body_cut"].1.mesh),
        "unchanged boolean result must share identical Arc<Mesh>"
    );
    assert!(
        Arc::ptr_eq(&nodes_v1["spring"].1, &nodes_v2["spring"].1),
        "unchanged coil must share identical Arc<CompiledNode>"
    );
    assert!(
        !Arc::ptr_eq(&nodes_v1["boss"].1.mesh, &nodes_v2["boss"].1.mesh),
        "dirty 'boss' must be recomputed"
    );
    let stats = cache.stats();
    assert!(stats.hit_rate >= 0.4, "hit rate should reflect reuse: {:?}", stats);
}

#[test]
fn test_failed_op_does_not_pollute_cache() {
    let mut cache = CompileCache::default();
    let valid_doc = base_doc(
        "tx_valid",
        vec![FeatureOp::Box {
            id: "plate".into(),
            size: [40.0, 40.0, 10.0],
            center: [0.0, 0.0, 0.0],
            attach_on: None,
            color: None,
            material: None,
        }],
    );
    compile_document_cached(&valid_doc, &mut cache).expect("valid compile");
    let entries_before = cache.len();
    let bytes_before = cache.total_bytes();
    assert_eq!(entries_before, 1);

    // Build a failing document: adds a brand new valid cylinder 'temp_pin', then fails on MeshBevel SelectorMiss
    let failing_doc = base_doc(
        "tx_fail",
        vec![
            FeatureOp::Box {
                id: "plate".into(),
                size: [40.0, 40.0, 10.0],
                center: [0.0, 0.0, 0.0],
                attach_on: None,
                color: None,
                material: None,
            },
            FeatureOp::Cylinder {
                id: "temp_pin".into(),
                radius: 5.0,
                height: 20.0,
                segments: 24,
                center: [10.0, 0.0, 10.0],
                attach_on: None,
                color: None,
                material: None,
            },
            FeatureOp::MeshBevel {
                id: "bad_bevel".into(),
                source_id: "plate".into(),
                selector: SemanticSelector::ZRange {
                    min_z: 999.0,
                    max_z: 1000.0,
                },
                width: 1.0,
                segments: 2,
                consume_source: true,
            },
        ],
    );

    let err = compile_document_cached(&failing_doc, &mut cache).expect_err("must fail on SelectorMiss");
    assert!(matches!(err, CompileError::SelectorMiss(_)));
    assert_eq!(
        cache.len(),
        entries_before,
        "failed compile must NOT commit 'temp_pin' into CompileCache"
    );
    assert_eq!(
        cache.total_bytes(),
        bytes_before,
        "cache byte count must remain identical after failed compile"
    );
}

#[test]
fn test_lru_entry_and_byte_caps_and_1000x_cow_rollback_no_leak() {
    // 1. Entry cap + byte cap LRU eviction test
    let mut small_cache = CompileCache::new(3, 256 * 1024);
    for i in 0..8 {
        let doc = base_doc(
            &format!("lru_{i}"),
            vec![FeatureOp::Cylinder {
                id: format!("c_{i}"),
                radius: 10.0 + i as f32,
                height: 15.0,
                segments: 32,
                center: [0.0, 0.0, 0.0],
                attach_on: None,
                color: None,
                material: None,
            }],
        );
        compile_document_cached(&doc, &mut small_cache).expect("compile");
    }
    assert!(small_cache.len() <= 3, "entry cap violated: {}", small_cache.len());
    assert!(
        small_cache.total_bytes() <= 256 * 1024,
        "byte cap violated: {}",
        small_cache.total_bytes()
    );
    assert!(small_cache.evictions >= 5, "expected LRU evictions");

    // Tight byte cap test (forces eviction purely on bytes even when max_entries is huge)
    let mut byte_capped = CompileCache::new(100, 24 * 1024);
    for i in 0..5 {
        let doc = base_doc(
            &format!("bcap_{i}"),
            vec![FeatureOp::Box {
                id: format!("b_{i}"),
                size: [10.0 + i as f32, 10.0, 10.0],
                center: [0.0, 0.0, 0.0],
                attach_on: None,
                color: None,
                material: None,
            }],
        );
        compile_document_cached(&doc, &mut byte_capped).expect("compile");
    }
    assert!(byte_capped.total_bytes() <= 24 * 1024);

    // 2. 1000x COW snapshot + rollback zero-leak test
    let mut sess_cache = CompileCache::default();
    let doc = base_doc(
        "cow_bench",
        vec![
            FeatureOp::HelixCoil {
                id: "coil".into(),
                major_radius: 16.0,
                wire_radius: 2.5,
                turns: 4.0,
                pitch: 7.0,
                radial_segments: 20,
                center: [0.0, 0.0, 0.0],
                color: None,
                material: None,
            },
            FeatureOp::Cylinder {
                id: "hub".into(),
                radius: 25.0,
                height: 10.0,
                segments: 48,
                center: [0.0, 0.0, -5.0],
                attach_on: None,
                color: None,
                material: None,
            },
        ],
    );
    let (_, base_nodes) = compile_document_cached(&doc, &mut sess_cache).expect("base compile");
    let baseline_strong = Arc::strong_count(&base_nodes["coil"].1);

    let t0 = Instant::now();
    let mut undo_stack: Vec<HashMap<String, (CompileCacheKey, Arc<CompiledNode>)>> = Vec::new();
    let mut active = base_nodes.clone();
    for _ in 0..1000 {
        // Push lightweight COW snapshot (clones Arc handles only, zero mesh copy)
        undo_stack.push(active.clone());
        // Simulate rollback
        active = undo_stack.pop().expect("pop");
    }
    let cow_ms = t0.elapsed().as_secs_f64() * 1000.0;
    drop(active);
    drop(undo_stack);
    assert_eq!(
        Arc::strong_count(&base_nodes["coil"].1),
        baseline_strong,
        "Arc strong_count must return to exact baseline (zero leak after 1000x undo/rollback)"
    );
    assert!(
        cow_ms < 50.0,
        "1000x COW snapshot+rollback should be fast, took {cow_ms:.2} ms"
    );
}

#[test]
fn test_selector_miss_candidates_only_no_silent_fallback() {
    let mut cache = CompileCache::default();
    let doc = base_doc(
        "sel_miss_test",
        vec![
            FeatureOp::Cylinder {
                id: "flange".into(),
                radius: 40.0,
                height: 12.0,
                segments: 48,
                center: [0.0, 0.0, 0.0],
                attach_on: None,
                color: None,
                material: None,
            },
            FeatureOp::MeshBevel {
                id: "bevel_miss".into(),
                source_id: "flange".into(),
                selector: SemanticSelector::NamedEdge {
                    name: "top_rim_nonexistent".into(),
                },
                width: 1.5,
                segments: 2,
                consume_source: true,
            },
        ],
    );

    let err = compile_document_cached(&doc, &mut cache).expect_err("must NOT silently auto-fallback");
    match err {
        CompileError::SelectorMiss(miss) => {
            assert_eq!(miss.step_index, 1);
            assert_eq!(miss.op_id, "bevel_miss");
            assert_eq!(miss.requested, "top_rim_nonexistent");
            assert!(!miss.candidates.is_empty(), "must provide ranked candidates");
            // Verify descending score order
            for w in miss.candidates.windows(2) {
                assert!(w[0].score >= w[1].score, "candidates must be sorted descending");
            }
            assert!(
                miss.candidates.iter().any(|c| c.name.contains("top_rim")),
                "expected top_rim/outer_top_rim candidate, got {:?}",
                miss.candidates
            );
            let msg = miss.format_actionable();
            assert!(msg.contains("top_rim_nonexistent") && msg.contains("candidates:"));
        }
        other => panic!("expected CompileError::SelectorMiss, got {other:?}"),
    }
}

#[test]
fn test_batch_union_preserves_semantic_labels_and_provenance() {
    let mut cache = CompileCache::default();
    let doc = base_doc(
        "batch_union_provenance",
        vec![
            FeatureOp::HelixCoil {
                id: "wire_coil".into(),
                major_radius: 12.0,
                wire_radius: 2.0,
                turns: 2.0,
                pitch: 6.0,
                radial_segments: 14,
                center: [0.0, 0.0, 0.0],
                color: None,
                material: None,
            },
            FeatureOp::Cylinder {
                id: "bottom_pad".into(),
                radius: 16.0,
                height: 4.0,
                segments: 24,
                center: [0.0, 0.0, -7.0],
                attach_on: None,
                color: None,
                material: None,
            },
            FeatureOp::Cylinder {
                id: "top_pad".into(),
                radius: 16.0,
                height: 4.0,
                segments: 24,
                center: [0.0, 0.0, 7.0],
                attach_on: None,
                color: None,
                material: None,
            },
            // Consecutive chained Union ops -> triggers BatchUnion
            FeatureOp::Boolean {
                id: "u1".into(),
                op: BooleanKind::Union,
                target_id: "wire_coil".into(),
                tool_id: "bottom_pad".into(),
                consume_operands: true,
            },
            FeatureOp::Boolean {
                id: "spring_assembly".into(),
                op: BooleanKind::Union,
                target_id: "u1".into(),
                tool_id: "top_pad".into(),
                consume_operands: true,
            },
        ],
    );

    let (scene, nodes) = compile_document_cached(&doc, &mut cache).expect("batch union compile");
    assert!(scene.mesh.triangle_count() > 0);
    let (key, fused_node) = nodes
        .get("spring_assembly")
        .expect("spring_assembly node must exist");
    assert_eq!(key.op_kind, "BatchUnion", "consecutive Union chain must fuse into BatchUnion");
    assert!(
        fused_node.source_features.iter().any(|s| s == "wire_coil")
            && fused_node.source_features.iter().any(|s| s == "bottom_pad")
            && fused_node.source_features.iter().any(|s| s == "top_pad"),
        "source_features must retain all merged bodies: {:?}",
        fused_node.source_features
    );
    assert!(
        fused_node.has_semantic("wire_surface"),
        "wire_surface semantic label must survive BatchUnion"
    );
    assert!(
        fused_node.has_semantic("end_face"),
        "end_face semantic label must survive BatchUnion"
    );
    assert!(
        fused_node.has_semantic("outer_top_rim") || fused_node.has_semantic("top_rim"),
        "rim semantic labels must survive BatchUnion"
    );
}

#[test]
fn test_phase1_release_baseline_coil_and_hole_array_benchmark() {
    let coil_doc = base_doc(
        "bench_coil",
        vec![FeatureOp::HelixCoil {
            id: "coil".into(),
            major_radius: 18.0,
            wire_radius: 2.5,
            turns: 6.0,
            pitch: 8.0,
            radial_segments: 24,
            center: [0.0, 0.0, 0.0],
            color: None,
            material: None,
        }],
    );

    let flange_doc = base_doc(
        "bench_flange_holes",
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

    // Warmup
    let _ = compile_document(&coil_doc).unwrap();
    let _ = compile_document(&flange_doc).unwrap();

    let iters = 10u32;
    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = compile_document(&coil_doc).unwrap();
    }
    let coil_uncached_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    let mut cache = CompileCache::default();
    let t1 = Instant::now();
    let _ = compile_document_cached(&coil_doc, &mut cache).unwrap();
    let coil_cold_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let t2 = Instant::now();
    for _ in 0..iters {
        let _ = compile_document_cached(&coil_doc, &mut cache).unwrap();
    }
    let coil_warm_ms = t2.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    let t3 = Instant::now();
    for _ in 0..iters {
        let _ = compile_document(&flange_doc).unwrap();
    }
    let flange_uncached_ms = t3.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    let t4 = Instant::now();
    let _ = compile_document_cached(&flange_doc, &mut cache).unwrap();
    let flange_cold_ms = t4.elapsed().as_secs_f64() * 1000.0;

    let t5 = Instant::now();
    for _ in 0..iters {
        let _ = compile_document_cached(&flange_doc, &mut cache).unwrap();
    }
    let flange_warm_ms = t5.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    let stats = cache.stats();
    println!(
        "[PHASE1 BENCH] coil: uncached={coil_uncached_ms:.3}ms cold={coil_cold_ms:.3}ms warm={coil_warm_ms:.3}ms | flange_holes: uncached={flange_uncached_ms:.3}ms cold={flange_cold_ms:.3}ms warm={flange_warm_ms:.3}ms | cache hits={} misses={} hit_rate={:.1}% bytes={}",
        stats.hits,
        stats.misses,
        stats.hit_rate * 100.0,
        stats.total_bytes
    );
    assert!(stats.hits >= (iters as u64) * 2);
}
