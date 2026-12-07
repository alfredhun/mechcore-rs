use mechcore_kernel::inspect::inspect_scene;
use mechcore_kernel::jigs::instantiate_jig;
use mechcore_kernel::serializer::{
    decode_octahedral_normal, deserialize_mcb, deserialize_mcb_header, encode_octahedral_normal,
    FLAG_HAS_UV, MCB_MAGIC,
};
use mechcore_kernel::{
    compile_document, compile_document_with_pose, compile_json_to_mcb, export_json_to_glb, export_json_to_stl, inspect_json,
    render_json_preview_png,
};
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

fn example_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples")
        .join(name)
}

#[test]
fn test_flange_dn50_compile_size_and_speed() {
    let json_path = example_path("flange_dn50.json");
    let json_str = fs::read_to_string(&json_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", json_path.display()));

    assert!(
        json_str.len() < 1024,
        "flange_dn50.json size {} bytes exceeds 1 KB limit",
        json_str.len()
    );

    let t0 = Instant::now();
    let (mcb, stats) = compile_json_to_mcb(&json_str).expect("flange_dn50 compile failed");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let header = deserialize_mcb_header(&mcb).expect("invalid MCB header");
    assert_eq!(header.magic, MCB_MAGIC);
    assert!(!header.has_uv(), "Zero-Texture Mandate violated: UV flag set");
    assert!(stats.vertex_count > 100);
    assert!(stats.triangle_count > 100);

    assert!(
        mcb.len() < 15 * 1024,
        "flange_dn50.mcb size {} bytes exceeds 15 KB gate",
        mcb.len()
    );

    println!(
        "[flange_dn50] JSON={} B | MCB={} B | verts={} | tris={} | time={:.3} ms",
        json_str.len(),
        mcb.len(),
        stats.vertex_count,
        stats.triangle_count,
        elapsed_ms
    );
    #[cfg(not(debug_assertions))]
    assert!(
        elapsed_ms < 10.0,
        "flange_dn50 compile took {:.3} ms (gate < 10 ms)",
        elapsed_ms
    );

    let (_hdr, decoded) = deserialize_mcb(&mcb).expect("MCB roundtrip failed");
    let max_curv = decoded
        .mesh
        .curvatures
        .iter()
        .copied()
        .fold(0.0f32, f32::max);
    assert!(max_curv > 0.5, "expected sharp flange rim curvature > 0.5, got {max_curv}");
}

#[test]
fn test_bonsai_tree_compile_size_and_speed() {
    let json_path = example_path("bonsai_tree.json");
    let json_str = fs::read_to_string(&json_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", json_path.display()));

    assert!(
        json_str.len() < 2048,
        "bonsai_tree.json size {} bytes exceeds 2 KB limit",
        json_str.len()
    );

    let t0 = Instant::now();
    let (mcb, stats) = compile_json_to_mcb(&json_str).expect("bonsai_tree compile failed");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let header = deserialize_mcb_header(&mcb).expect("invalid MCB header");
    assert_eq!(header.magic, MCB_MAGIC);
    assert!(!header.has_uv(), "Zero-Texture Mandate violated: UV flag set");
    assert_eq!(stats.instance_count, 2000, "expected 2,000 leaf instances");
    assert_eq!(header.prototype_count, 1, "expected 1 serrated leaf prototype");

    assert!(
        mcb.len() < 60 * 1024,
        "bonsai_tree.mcb size {} bytes exceeds 60 KB gate",
        mcb.len()
    );

    println!(
        "[bonsai_tree] JSON={} B | MCB={} B | verts={} | tris={} | instances={} | time={:.3} ms",
        json_str.len(),
        mcb.len(),
        stats.vertex_count,
        stats.triangle_count,
        stats.instance_count,
        elapsed_ms
    );
    #[cfg(not(debug_assertions))]
    assert!(
        elapsed_ms < 30.0,
        "bonsai_tree compile took {:.3} ms (gate < 30 ms)",
        elapsed_ms
    );

    let (_hdr, decoded) = deserialize_mcb(&mcb).expect("bonsai MCB roundtrip failed");
    assert_eq!(decoded.instances.len(), 2000);
}

#[test]
fn test_zero_uv_mandate_and_octahedral_accuracy() {
    let samples = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [0.577_350_3, 0.577_350_3, 0.577_350_3],
        [-0.577_350_3, 0.577_350_3, -0.577_350_3],
    ];
    for n in samples {
        let enc = encode_octahedral_normal(n);
        let dec = decode_octahedral_normal(enc);
        let dot = n[0] * dec[0] + n[1] * dec[1] + n[2] * dec[2];
        assert!(dot > 0.995, "octahedral normal error too high for {n:?}: dot={dot}");
    }

    let json_str = fs::read_to_string(example_path("flange_dn50.json")).unwrap();
    let (mut mcb, _) = compile_json_to_mcb(&json_str).unwrap();
    let bad_flags = u16::from_le_bytes([mcb[6], mcb[7]]) | FLAG_HAS_UV;
    let flag_bytes = bad_flags.to_le_bytes();
    mcb[6] = flag_bytes[0];
    mcb[7] = flag_bytes[1];
    assert!(
        deserialize_mcb_header(&mcb).is_err(),
        "MCB parser must reject buffers with UV flag set"
    );
}

#[test]
fn test_inspect_scene_jigs_and_attach_on() {
    // 1. Inspect mounting_bracket Jig (uses attach_on Top placement)
    let doc = instantiate_jig("mounting_bracket", &json!({ "width": 90.0 })).unwrap();
    let scene = compile_document(&doc).unwrap();
    let report = inspect_scene(&scene);

    assert!(report.checks_passed, "mounting_bracket inspection failed: {:?}", report.warnings);
    assert!(report.topology.is_watertight, "mounting_bracket should be watertight");
    assert_eq!(report.parts.len(), 3);
    assert!(!report.topology.has_uv);

    // base_plate (top at z=10) and vertical_wall (attached on Top) should touch cleanly (clearance ~0.0, not overlapping)
    let base_wall = report
        .clearances
        .iter()
        .find(|c| c.part_a == "base_plate" && c.part_b == "vertical_wall")
        .expect("missing base_plate/vertical_wall clearance");
    assert!(
        !base_wall.overlapping && base_wall.signed_clearance.abs() < 1e-2,
        "expected flush attach_on contact, got {:?}",
        base_wall
    );

    // 2. Inspect flange_dn50.json
    let flange_str = fs::read_to_string(example_path("flange_dn50.json")).unwrap();
    let flange_report = inspect_json(&flange_str).unwrap();
    assert!(flange_report.checks_passed);
    assert_eq!(flange_report.topology.degenerate_triangles, 0);
}

#[test]
fn test_zero_gpu_four_view_png_preview() {
    let json_str = fs::read_to_string(example_path("flange_dn50.json")).unwrap();
    let t0 = Instant::now();
    let png = render_json_preview_png(&json_str, 256).expect("PNG render failed");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    assert!(png.len() > 1000, "PNG unexpectedly small");
    assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10], "Invalid PNG magic");
    assert_eq!(&png[12..16], b"IHDR");
    let width = u32::from_be_bytes([png[16], png[17], png[18], png[19]]);
    let height = u32::from_be_bytes([png[20], png[21], png[22], png[23]]);
    assert_eq!((width, height), (256, 256));
    println!("[preview] flange_dn50 4-view PNG={} B | time={:.3} ms", png.len(), elapsed_ms);
}

#[test]
fn test_industrial_ev_coupe_and_jetliner_v03() {
    for name in ["ev_coupe.json", "jetliner_a320.json"] {
        let json_str = fs::read_to_string(example_path(name)).unwrap();
        let t0 = Instant::now();
        let (mcb, stats) = compile_json_to_mcb(&json_str)
            .unwrap_or_else(|e| panic!("{name} compile failed: {e}"));
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let (hdr, decoded) = deserialize_mcb(&mcb).expect("MCB roundtrip failed");
        assert_eq!(hdr.magic, MCB_MAGIC);
        assert!(!hdr.has_uv(), "Zero-Texture Mandate violated in {name}");
        assert!(
            decoded.mesh.material_ids.iter().any(|&m| m != 0),
            "expected multi-material IDs in {name}"
        );

        let report = inspect_json(&json_str).expect("inspect_json failed");
        assert!(report.checks_passed, "{name} inspection failed: {:?}", report.warnings);

        let stl = export_json_to_stl(&json_str).expect("STL export failed");
        assert!(stl.len() >= 84);
        let stl_tris = u32::from_le_bytes([stl[80], stl[81], stl[82], stl[83]]) as usize;
        assert_eq!(stl.len(), 84 + stl_tris * 50);
        assert_eq!(stl_tris, stats.triangle_count);

        println!(
            "[{name}] JSON={} B | MCB={} B ({:.2} KB) | STL={} B | verts={} | tris={} | time={:.3} ms",
            json_str.len(),
            mcb.len(),
            mcb.len() as f64 / 1024.0,
            stl.len(),
            stats.vertex_count,
            stats.triangle_count,
            elapsed_ms
        );
    }
}

#[test]
fn test_all_category_industrial_v04_jigs_boolean_gear_coil() {
    for jig in ["electric_motor", "industrial_enclosure", "spur_gear", "robot_arm_link"] {
        let doc = instantiate_jig(jig, &json!({})).unwrap_or_else(|e| panic!("jig {jig} failed: {e}"));
        let scene = compile_document(&doc).unwrap_or_else(|e| panic!("compile {jig} failed: {e}"));
        let report = inspect_scene(&scene);
        assert!(report.checks_passed, "jig {jig} inspection failed: {:?}", report.warnings);
        assert!(scene.mesh.vertex_count() > 50);
        assert!(scene.mesh.triangle_count() > 50);
        println!(
            "[jig:{jig}] verts={} | tris={} | parts={} | watertight={}",
            scene.mesh.vertex_count(),
            scene.mesh.triangle_count(),
            report.parts.len(),
            report.topology.is_watertight
        );
    }

    // Verify HelixCoil compiles cleanly
    let coil_json = r#"{
        "asset_id": "suspension_spring",
        "material_preset": "brushed_steel",
        "ops": [{
            "type": "HelixCoil",
            "id": "spring",
            "major_radius": 28.0,
            "wire_radius": 4.5,
            "turns": 5.0,
            "pitch": 18.0,
            "radial_segments": 8
        }]
    }"#;
    let (mcb, stats) = compile_json_to_mcb(coil_json).expect("HelixCoil compile failed");
    assert!(stats.triangle_count > 200 && mcb.len() < 40 * 1024);
}

#[test]
fn test_multilevel_assembly_fk_joints_explode_and_bom() {
    use mechcore_kernel::schema::AssetDocument;
    use std::collections::HashMap;

    let json_str = fs::read_to_string(example_path("robot_arm_6dof.json")).unwrap();
    let doc: AssetDocument = serde_json::from_str(&json_str).unwrap();

    // 1. Default assembled pose + BOM part reuse check (gripper_finger x 2)
    let scene0 = compile_document(&doc).expect("robot_arm_6dof compile failed");
    let rep0 = inspect_scene(&scene0);
    assert!(rep0.checks_passed, "assembly inspection failed: {:?}", rep0.warnings);
    assert_eq!(rep0.parts.len(), 7);
    let finger_bom = rep0
        .bom
        .iter()
        .find(|b| b.part_id == "gripper_finger")
        .expect("missing gripper_finger in BOM");
    assert_eq!(finger_bom.quantity, 2, "expected gripper_finger reused twice in BOM");

    // 2. Runtime FK joint override (shoulder=45 deg, elbow=-60 deg)
    let mut joints = HashMap::new();
    joints.insert("joint_shoulder".to_string(), 45.0);
    joints.insert("joint_elbow".to_string(), -60.0);
    let scene_posed = compile_document_with_pose(&doc, &joints, Some(0.0)).expect("FK pose failed");
    let rep_posed = inspect_scene(&scene_posed);
    assert_ne!(rep0.global_aabb_max, rep_posed.global_aabb_max, "FK pose should move robot arm");

    // 3. Mechanical joint limit rejection (shoulder limit is [-90, 90])
    let mut bad_joints = HashMap::new();
    bad_joints.insert("joint_shoulder".to_string(), 140.0);
    assert!(
        compile_document_with_pose(&doc, &bad_joints, None).is_err(),
        "expected joint limit violation error"
    );

    // 4. Exploded view expands bounding box along Z
    let scene_exp = compile_document_with_pose(&doc, &HashMap::new(), Some(1.0)).expect("explode failed");
    let rep_exp = inspect_scene(&scene_exp);
    assert!(
        rep_exp.global_size[2] > rep0.global_size[2] + 50.0,
        "exploded view should expand Z height"
    );
    println!(
        "[robot_arm_6dof] parts={} | bom_types={} | assembled_Z={:.1} mm | exploded_Z={:.1} mm",
        rep0.parts.len(),
        rep0.bom.len(),
        rep0.global_size[2],
        rep_exp.global_size[2]
    );
}

#[test]
fn test_urdf_export_and_mate_connectors() {
    use mechcore_kernel::assembly::export_urdf_xml;
    use mechcore_kernel::schema::AssetDocument;

    let json_str = fs::read_to_string(example_path("robot_arm_6dof.json")).unwrap();
    let doc: AssetDocument = serde_json::from_str(&json_str).unwrap();
    let urdf = export_urdf_xml(&doc).expect("URDF export failed");
    assert!(urdf.contains("<robot name=\"industrial_robot_6dof\">"));
    assert!(urdf.contains("type=\"revolute\""));
    assert!(urdf.contains("type=\"prismatic\""));

    // Test named Mate Connector snapping (part_anchors + mate)
    let mate_json = r#"{
        "asset_id": "mated_stack",
        "ops": [
            {"type": "Box", "id": "block_a", "size": [40, 40, 20], "center": [0, 0, 10]},
            {"type": "Box", "id": "block_b", "size": [20, 20, 30], "center": [0, 0, 15]}
        ],
        "part_anchors": {
            "block_a": { "top_socket": [0, 0, 20] },
            "block_b": { "bottom_plug": [0, 0, 0] }
        },
        "assembly": [
            {"id": "n_a", "part_id": "block_a"},
            {"id": "n_b", "parent_id": "n_a", "part_id": "block_b", "mate": {"parent_anchor": "top_socket", "child_anchor": "bottom_plug"}}
        ]
    }"#;
    let mdoc: AssetDocument = serde_json::from_str(mate_json).unwrap();
    let mscene = compile_document(&mdoc).expect("mated assembly compile failed");
    let mrep = inspect_scene(&mscene);
    assert!((mrep.global_size[2] - 50.0).abs() < 1e-2, "expected mated Z height 50mm, got {}", mrep.global_size[2]);
    assert!(!mrep.clearances[0].exact_collision, "flush mated blocks must not report exact collision");
}

#[test]
fn test_concave_u_channel_extrude_and_urdf_mate_origin() {
    use mechcore_kernel::assembly::export_urdf_xml;
    use mechcore_kernel::schema::AssetDocument;

    // Deep concave U-channel steel beam (centroid lies outside the polygon!)
    let u_channel = r#"{
        "asset_id": "u_channel_beam",
        "ops": [{
            "type": "Extrude",
            "id": "beam",
            "height": 120.0,
            "polygon": [[0,0],[60,0],[60,50],[50,50],[50,10],[10,10],[10,50],[0,50]]
        }]
    }"#;
    let rep = inspect_json(u_channel).expect("U-channel inspect failed");
    assert!(rep.checks_passed && rep.topology.is_watertight, "U-channel should be watertight: {:?}", rep.warnings);

    // Verify URDF export includes mate anchor offset (0, 0, 20mm -> 0.0200 m)
    let mate_json = r#"{
        "asset_id": "urdf_mated",
        "ops": [
            {"type": "Box", "id": "a", "size": [20,20,20], "center": [0,0,10]},
            {"type": "Box", "id": "b", "size": [10,10,10], "center": [0,0,5]}
        ],
        "part_anchors": { "a": {"top": [0,0,20]}, "b": {"bot": [0,0,0]} },
        "assembly": [
            {"id": "na", "part_id": "a"},
            {"id": "nb", "parent_id": "na", "part_id": "b", "mate": {"parent_anchor": "top", "child_anchor": "bot"}}
        ]
    }"#;
    let doc: AssetDocument = serde_json::from_str(mate_json).unwrap();
    let urdf = export_urdf_xml(&doc).unwrap();
    assert!(urdf.contains("xyz=\"0.0000 0.0000 0.0200\""), "URDF missing mate offset: {urdf}");
}

#[test]
fn test_v06_physical_mass_com_mtv_and_cutaway_preview() {
    use mechcore_kernel::preview::{render_four_view_png_with_clip, ClipPlane};
    use mechcore_kernel::schema::{AssetDocument, Axis3};

    // 1. Exact analytical volume & mass check: 100x100x100 mm aluminum cube = 1000 cm^3 = 2.70 kg, CoM = (0,0,50)
    let cube_json = r#"{
        "asset_id": "alu_cube_100",
        "material_preset": "anodized_aluminum",
        "ops": [{ "type": "Box", "id": "cube", "size": [100, 100, 100], "center": [0, 0, 50] }]
    }"#;
    let rep = inspect_json(cube_json).unwrap();
    assert!(!rep.physical.approximate, "watertight cube should have exact mass");
    assert!((rep.physical.total_volume_cm3 - 1000.0).abs() < 1.0, "vol={}", rep.physical.total_volume_cm3);
    assert!((rep.physical.total_mass_kg - 2.70).abs() < 0.01, "mass={}", rep.physical.total_mass_kg);
    assert!((rep.physical.center_of_mass_mm[2] - 50.0).abs() < 0.5);

    // 2. Self-healing MTV fix_hint check on two overlapping boxes (overlap 4mm in Z)
    let collide_json = r#"{
        "asset_id": "colliding_pair",
        "ops": [
            { "type": "Box", "id": "lower", "size": [40, 40, 20], "center": [0, 0, 10] },
            { "type": "Box", "id": "upper", "size": [40, 40, 20], "center": [0, 0, 26] }
        ]
    }"#;
    let crep = inspect_json(collide_json).unwrap();
    let cl = &crep.clearances[0];
    assert!(cl.exact_collision, "expected exact collision");
    let hint = cl.fix_hint.as_ref().expect("expected MTV fix_hint");
    assert_eq!(hint.move_part, "upper");
    assert!(hint.delta_mm[2] > 3.9 && hint.delta_mm[2] < 4.3, "expected +4.1mm Z MTV, got {:?}", hint.delta_mm);

    // 3. Cutaway cross-section PNG preview on hollow enclosure
    let enc_doc: AssetDocument = instantiate_jig("industrial_enclosure", &json!({})).unwrap();
    let enc_scene = compile_document(&enc_doc).unwrap();
    let png = render_four_view_png_with_clip(
        &enc_scene,
        256,
        Some(ClipPlane { axis: Axis3::Y, pos: 0.0, keep_negative: true }),
    );
    assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
}

#[test]
fn test_v07_chained_booleans_glb_export_and_obj_stl_import() {
    // 1. 3-step chained Boolean subtraction on an industrial manifold block (A - B - C - D)
    let chained_json = r#"{
        "asset_id": "valve_manifold_chained",
        "material_preset": "brushed_steel",
        "ops": [
            {"type": "Box", "id": "block", "size": [120, 60, 50], "center": [0, 0, 25]},
            {"type": "Cylinder", "id": "bore1", "radius": 10, "height": 60, "segments": 16, "center": [-35, 0, 25]},
            {"type": "Boolean", "id": "step1", "op": "Subtract", "target_id": "block", "tool_id": "bore1"},
            {"type": "Cylinder", "id": "bore2", "radius": 10, "height": 60, "segments": 16, "center": [0, 0, 25]},
            {"type": "Boolean", "id": "step2", "op": "Subtract", "target_id": "step1", "tool_id": "bore2"},
            {"type": "Cylinder", "id": "bore3", "radius": 10, "height": 60, "segments": 16, "center": [35, 0, 25]},
            {"type": "Boolean", "id": "final_manifold", "op": "Subtract", "target_id": "step2", "tool_id": "bore3"}
        ]
    }"#;
    let t0 = Instant::now();
    let (mcb, stats) = compile_json_to_mcb(chained_json).expect("chained boolean compile failed");
    let dt = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(stats.triangle_count > 100 && mcb.len() < 40 * 1024);
    println!("[chained_bool] 3-bore manifold: tris={} | MCB={} B | time={:.3} ms", stats.triangle_count, mcb.len(), dt);

    // 2. Zero-UV multi-material glTF 2.0 .glb export on ev_coupe.json
    let ev_str = fs::read_to_string(example_path("ev_coupe.json")).unwrap();
    let glb = export_json_to_glb(&ev_str).expect("GLB export failed");
    assert_eq!(&glb[0..4], b"glTF", "invalid GLB magic");
    let ver = u32::from_le_bytes([glb[4], glb[5], glb[6], glb[7]]);
    assert_eq!(ver, 2);
    let json_len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
    let gltf_json_str = std::str::from_utf8(&glb[20..20 + json_len]).unwrap();
    assert!(!gltf_json_str.contains("TEXCOORD_0"), "Zero-Texture Mandate violated in GLB export!");
    assert!(gltf_json_str.contains("car_paint_clearcoat") && gltf_json_str.contains("tinted_glass"));

    // 3. Bidirectional OBJ import (with UV tokens stripped) + ASCII STL import
    let import_json = r#"{
        "asset_id": "imported_standard_parts",
        "ops": [
            {
                "type": "ImportMesh",
                "id": "obj_wedge",
                "format": "Obj",
                "inline_text": "v 0 0 0\nv 20 0 0\nv 0 20 0\nv 0 0 20\nvt 0.5 0.5\nf 1/1 2/1 3/1\nf 1/1 2/1 4/1\nf 2/1 3/1 4/1\nf 3/1 1/1 4/1\n"
            },
            {
                "type": "ImportMesh",
                "id": "stl_tri",
                "format": "Stl",
                "center": [30, 0, 0],
                "inline_text": "solid s\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 10 0 0\nvertex 0 10 0\nendloop\nendfacet\nendsolid s\n"
            }
        ]
    }"#;
    let imp_rep = inspect_json(import_json).expect("ImportMesh compile failed");
    assert!(imp_rep.checks_passed && !imp_rep.topology.has_uv);
    assert_eq!(imp_rep.parts.len(), 2);
}

#[test]
fn test_v08_profile_sweep_and_16_materials() {
    // Bent square-tube copper busbar swept along a 3D L-path
    let busbar = r#"{
        "asset_id": "copper_busbar_sweep",
        "material_preset": "copper",
        "ops": [{
            "type": "ProfileSweep",
            "id": "busbar",
            "material": "copper",
            "profile": [[-10,-5],[10,-5],[10,5],[-10,5]],
            "path": [[0,0,0],[100,0,0],[120,0,20],[120,0,100]]
        }]
    }"#;
    let rep = inspect_json(busbar).expect("ProfileSweep inspect failed");
    assert!(rep.checks_passed && rep.topology.is_watertight);
    assert_eq!(rep.physical.parts[0].material_id, 8);
    assert!((rep.physical.parts[0].density_g_cm3 - 8.96).abs() < 1e-2);

    let glb = export_json_to_glb(busbar).expect("ProfileSweep GLB failed");
    let json_len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
    let gltf_txt = std::str::from_utf8(&glb[20..20 + json_len]).unwrap();
    assert!(gltf_txt.contains("\"copper\""));
}

#[test]
fn test_v09_coplanar_tangent_symbolic_perturbation_and_rollback() {
    // 1. Equal-height coplanar through-hole (plate z=[0,20] minus cylinder z=[0,20])
    let coplanar_hole = r#"{
        "asset_id": "coplanar_through_hole",
        "strict_topology": true,
        "ops": [
            {"type": "Box", "id": "plate", "size": [60, 60, 20], "center": [0, 0, 10]},
            {"type": "Cylinder", "id": "equal_pin", "radius": 12, "height": 20, "segments": 16, "center": [0, 0, 10]},
            {"type": "Boolean", "id": "drilled", "op": "Subtract", "target_id": "plate", "tool_id": "equal_pin"}
        ]
    }"#;
    let rep_h = inspect_json(coplanar_hole).expect("coplanar through-hole failed");
    assert!(rep_h.checks_passed && rep_h.topology.triangle_count > 40);

    // 2. Flush-touching coplanar Union (two 20mm cubes touching at x=20)
    let flush_union = r#"{
        "asset_id": "flush_coplanar_union",
        "strict_topology": true,
        "ops": [
            {"type": "Box", "id": "left", "size": [20, 20, 20], "center": [10, 0, 10]},
            {"type": "Box", "id": "right", "size": [20, 20, 20], "center": [30, 0, 10]},
            {"type": "Boolean", "id": "merged", "op": "Union", "target_id": "left", "tool_id": "right"}
        ]
    }"#;
    let rep_u = inspect_json(flush_union).expect("flush coplanar union failed");
    assert!(rep_u.checks_passed && (rep_u.global_size[0] - 40.0).abs() < 0.1);

    // 3. Strict transactional rollback when subtracting a completely enveloping cutter
    let bad_cut = r#"{
        "asset_id": "strict_rollback_check",
        "strict_topology": true,
        "ops": [
            {"type": "Box", "id": "small", "size": [10, 10, 10], "center": [0, 0, 5]},
            {"type": "Box", "id": "huge", "size": [100, 100, 100], "center": [0, 0, 5]},
            {"type": "Boolean", "id": "wiped", "op": "Subtract", "target_id": "small", "tool_id": "huge"}
        ]
    }"#;
    assert!(inspect_json(bad_cut).is_err(), "strict_topology should rollback empty boolean result");
}

#[test]
fn test_v10_html_export_image_to_code_and_step_to_code() {
    // 1. Standalone interactive HTML export with embedded MCB1 & HUD
    let flange_json = include_str!("../examples/flange_dn50.json");
    let html = mechcore_kernel::export_json_to_html(flange_json, "automotive_showroom")
        .expect("export_json_to_html should succeed");
    assert!(html.contains("<!DOCTYPE html>"), "HTML must have doctype");
    assert!(html.contains("mechcore-mcb") && html.contains("MCB_B64"), "HTML must embed MCB1 payload");
    assert!(html.contains("automotive_showroom"), "HTML must embed lighting preset");
    assert!(html.contains("cutaway") || html.contains("clip"), "HTML must include cutaway slider");

    // 2. Ordinary image-to-code (synthetic 64x64 bottle silhouette on white background)
    let (w, h) = (64usize, 64usize);
    let mut rgb = vec![245u8; w * h * 3];
    for y in 8..56 {
        let half_w = if y < 22 { 6usize } else { 14usize };
        for x in (32 - half_w)..(32 + half_w) {
            let idx = (y * w + x) * 3;
            rgb[idx] = 48;
            rgb[idx + 1] = 110;
            rgb[idx + 2] = 185;
        }
    }
    for mode in ["revolve", "extrude", "loft"] {
        let res = mechcore_kernel::image_to_code::image_rgb_to_code(
            w as u32,
            h as u32,
            &rgb,
            &format!("bottle_{mode}"),
            mode,
            180.0,
            40.0,
            None,
        )
        .expect("image_rgb_to_code should succeed");
        assert!(res.foreground_ratio > 0.05);
        let scene = mechcore_kernel::compile_document(&res.document)
            .expect("generated image_to_code JSON should compile cleanly");
        assert!(scene.mesh.triangle_count() > 20, "mode {mode} should emit triangles");
    }

    // 3. Pure-text ISO 10303-21 STEP to editable MechCore-RS JSON code
    let sample_step = r#"
ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('DN50 Flange'),'2;1');
ENDSEC;
DATA;
#10 = CARTESIAN_POINT('',(0.0,0.0,0.0));
#11 = CARTESIAN_POINT('',(100.0,100.0,22.0));
#12 = CARTESIAN_POINT('',(-100.0,-100.0,0.0));
#20 = CYLINDRICAL_SURFACE('',#10,82.5);
#21 = CIRCLE('',#10,25.0);
#22 = CIRCLE('',#10,9.0);
#23 = CIRCLE('',#10,9.0);
#24 = CIRCLE('',#10,9.0);
#25 = CIRCLE('',#10,9.0);
ENDSEC;
END-ISO-10303-21;
"#;
    let cad_res = mechcore_kernel::cad_to_code::step_text_to_code(sample_step, "step_flange", None)
        .expect("step_text_to_code should parse ISO 10303-21");
    assert!(cad_res.detected_entities >= 8);
    assert!(cad_res.detected_cylinders >= 1);
    assert!(cad_res.detected_circles >= 4);
    let cad_scene = mechcore_kernel::compile_document(&cad_res.document)
        .expect("reverse-engineered STEP JSON should compile cleanly");
    assert!(cad_scene.mesh.triangle_count() > 100);
}

#[test]
fn test_v10_sdf_smooth_fillet_and_gyroid_lattice() {
    // 1. Smooth-filleted casting bracket (examples/sdf_cast_bracket.json)
    let bracket_json = include_str!("../examples/sdf_cast_bracket.json");
    let report = mechcore_kernel::inspect_json(bracket_json)
        .expect("SDF cast bracket should compile & inspect cleanly");
    assert!(report.topology.is_watertight, "SDF Dual Contouring mesh must be 100% watertight");
    assert_eq!(report.topology.non_manifold_edges, 0);
    assert!(report.physical.total_volume_cm3 > 50.0);

    // 2. TPMS Gyroid lightweight lattice intersected with a rounded box
    let gyroid_json = r#"{
        "asset_id": "gyroid_core_test",
        "units": "mm",
        "material_preset": "titanium_ti6al4v",
        "ops": [{
            "op": "SdfField",
            "id": "lattice_block",
            "bounds_min": [-22.0, -22.0, -22.0],
            "bounds_max": [22.0, 22.0, 22.0],
            "resolution": 32,
            "field": {
                "node": "Intersect",
                "a": { "node": "Box", "center": [0.0, 0.0, 0.0], "size": [36.0, 36.0, 36.0], "radius": 2.0 },
                "b": { "node": "GyroidLattice", "period": 14.0, "thickness": 2.4 }
            }
        }]
    }"#;
    let g_report = mechcore_kernel::inspect_json(gyroid_json)
        .expect("Gyroid lattice SDF should compile cleanly");
    assert!(g_report.topology.is_watertight, "Gyroid SDF mesh must be watertight");
    assert!(g_report.parts[0].triangle_count > 200);
}

#[test]
fn test_v10_wood_bark_density_and_material_mapping() {
    // 100x100x100 mm = 1000 cm^3 block of wood_bark -> expected mass = 0.72 kg (NOT steel 7.85 kg!)
    let wood_json = r#"{
        "asset_id": "wood_density_check",
        "units": "mm",
        "material_preset": "wood_bark",
        "ops": [{
            "op": "Box",
            "id": "timber_cube",
            "size": [100.0, 100.0, 100.0],
            "center": [0.0, 0.0, 50.0],
            "material": "wood_bark"
        }]
    }"#;
    let report = mechcore_kernel::inspect_json(wood_json)
        .expect("wood_bark block should compile and inspect");
    assert_eq!(report.physical.parts[0].material_id, 16);
    assert!((report.physical.parts[0].density_g_cm3 - 0.72).abs() < 1e-4);
    assert!((report.physical.total_mass_kg - 0.72).abs() < 0.01);
}

#[test]
fn test_v11_winding_repair_router_dxf_svg_and_offline_html() {
    // 1. Deliberately punctured open box (missing top face = 10 tris instead of 12) -> WindingRepair -> 100% watertight!
    let open_box_obj = "\
v 0 0 0
v 20 0 0
v 20 20 0
v 0 20 0
v 0 0 20
v 20 0 20
v 20 20 20
v 0 20 20
f 1 3 2
f 1 4 3
f 1 2 6
f 1 6 5
f 2 3 7
f 2 7 6
f 3 4 8
f 3 8 7
f 4 1 5
f 4 5 8
";
    let repair_doc = serde_json::json!({
        "asset_id": "gwn_repaired_cube",
        "units": "mm",
        "material_preset": "anodized_aluminum",
        "ops": [
            {
                "op": "ImportMesh",
                "id": "dirty_open_cube",
                "format": "Obj",
                "inline_text": open_box_obj
            },
            {
                "op": "WindingRepair",
                "id": "watertight_cube",
                "source_id": "dirty_open_cube",
                "resolution": 24,
                "threshold": 0.45,
                "consume_source": true
            }
        ]
    });
    let repair_json = serde_json::to_string(&repair_doc).expect("serialize repair doc");
    let route = mechcore_kernel::route_json_kernels(&repair_json).expect("router should succeed");
    assert_eq!(route.winding_repair_count, 1);
    let rep = mechcore_kernel::inspect_json(&repair_json).expect("WindingRepair should compile");
    assert!(rep.topology.is_watertight, "WindingRepair must turn open dirty mesh into 100% watertight solid");
    assert_eq!(rep.topology.non_manifold_edges, 0);

    // 2. Pure-Rust DXF & SVG 2D sketch-to-code
    let sample_dxf = "0\nSECTION\n2\nENTITIES\n0\nLWPOLYLINE\n10\n0.0\n20\n0.0\n10\n60.0\n20\n0.0\n10\n60.0\n20\n30.0\n10\n0.0\n20\n30.0\n0\nCIRCLE\n10\n30.0\n20\n15.0\n40\n6.0\n0\nENDSEC\n0\nEOF\n";
    let dxf_res = mechcore_kernel::sketch_to_code::dxf_text_to_code(sample_dxf, "dxf_plate", 8.0, None)
        .expect("DXF parse should succeed");
    assert_eq!(dxf_res.source_format, "DXF");
    let dxf_scene = mechcore_kernel::compile_document(&dxf_res.document).expect("DXF JSON should compile");
    assert!(dxf_scene.mesh.triangle_count() > 20);

    let sample_svg = r#"<svg xmlns="http://www.w3.org/2000/svg"><path d="M 0 0 L 50 0 L 50 25 L 0 25 Z"/><circle cx="25" cy="12.5" r="5"/></svg>"#;
    let svg_res = mechcore_kernel::sketch_to_code::svg_text_to_code(sample_svg, "svg_plate", 6.0, None)
        .expect("SVG parse should succeed");
    assert_eq!(svg_res.source_format, "SVG");
    let svg_scene = mechcore_kernel::compile_document(&svg_res.document).expect("SVG JSON should compile");
    assert!(svg_scene.mesh.triangle_count() > 20);

    // 3. Standalone HTML includes Offline WebGL2 fallback + Live Explode slider
    let html = mechcore_kernel::export_json_to_html(include_str!("../examples/flange_dn50.json"), "industrial_studio")
        .expect("HTML export should succeed");
    assert!(html.contains("Zero-CDN Pure Offline WebGL2 Fallback Renderer"), "HTML must include zero-CDN offline WebGL2 fallback");
    assert!(html.contains("rng-exp") && html.contains("applyExplodeToArray"), "HTML must include live Explode slider");
}
