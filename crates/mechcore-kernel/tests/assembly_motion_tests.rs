use mechcore_kernel::inspect::inspect_scene;
use mechcore_kernel::script::{eval_mechscript_env, ScriptEnv};
use mechcore_kernel::{audit_swept_motion, compile_document, compile_document_with_pose};
use std::collections::HashMap;

fn parse_script(code: &str) -> mechcore_kernel::schema::AssetDocument {
    let mut doc = mechcore_kernel::schema::AssetDocument {
        asset_id: "test_asm".to_string(),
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
        ops: Vec::new(),
        assembly: Vec::new(),
    };
    let mut env = ScriptEnv::default();
    eval_mechscript_env(code, &mut doc, &mut env).expect("script should parse cleanly");
    doc
}

#[test]
fn test_face_axis_mates_coaxial_coplanar_180deg_and_gap() {
    // Base block centered at [0,0,0], height 20 -> top face at Z=+10, normal +Z.
    // Peg cylinder height 20 -> bottom face at Z=-10 with outward normal -Z,
    // and top face at Z=+10 with outward normal +Z.
    // 1) Coplanar mate: base top (+Z) against peg bottom (-Z) -> peg bottom sits at Z=+10,
    //    so peg center is at Z=+20 (no rotation needed since -(-Z) == +Z).
    // 2) Coplanar mate with gap=2.0: peg2 bottom sits at Z=+12 -> peg2 center at Z=+22.
    // 3) 180-deg anti-parallel Coaxial mate: child axis is -Z, parent axis is +Z ->
    //    Coaxial aligns child axis to +Z (180° flip), placing child's anchor at Z=+10
    //    and flipping its local +Z to -Z.
    let script = r#"
        asset("mate_test")
        box("base", size=[60, 40, 20])
        cyl("peg", r=8, h=20)
        cyl("cap", r=8, h=20)
        anchor("base", "top", [0, 0, 10], axis=[0, 0, 1])
        anchor("base", "top_side", [20, 0, 10], axis=[0, 0, 1])
        anchor("peg", "bot", [0, 0, -10], axis=[0, 0, -1])
        anchor("cap", "top_flip", [0, 0, 10], axis=[0, 0, -1])
        node("n_base", part="base")
        node("n_peg", parent="n_base", part="peg", mate=["top", "bot", "coplanar"])
        node("n_peg_gap", parent="n_base", part="peg", mate=["top_side", "bot", "coplanar"], gap=2.0)
        node("n_cap", parent="n_base", part="cap", at=[-20, 0, 0], mate=["top", "top_flip", "coaxial"])
    "#;
    let doc = parse_script(script);
    let scene = compile_document(&doc).expect("compile_document");
    let report = inspect_scene(&scene);

    let peg = report
        .parts
        .iter()
        .find(|p| p.id == "n_peg")
        .expect("n_peg");
    // Base top is Z=+10; peg sits from Z=10 to Z=30.
    assert!(
        (peg.min[2] - 10.0).abs() < 0.1 && (peg.max[2] - 30.0).abs() < 0.1,
        "coplanar peg Z bounds expected [10, 30], got [{:.2}, {:.2}]",
        peg.min[2],
        peg.max[2]
    );

    let peg_gap = report
        .parts
        .iter()
        .find(|p| p.id == "n_peg_gap")
        .expect("n_peg_gap");
    // With gap=2.0 along parent axis +Z: Z bounds [12, 32].
    assert!(
        (peg_gap.min[2] - 12.0).abs() < 0.1 && (peg_gap.max[2] - 32.0).abs() < 0.1,
        "coplanar+gap peg Z bounds expected [12, 32], got [{:.2}, {:.2}]",
        peg_gap.min[2],
        peg_gap.max[2]
    );

    let cap = report
        .parts
        .iter()
        .find(|p| p.id == "n_cap")
        .expect("n_cap");
    // 180-deg flip aligns child's -Z axis to +Z, so child's [0,0,+10] anchor sits at Z=+10
    // and its body extends from Z=+10 to Z=+30.
    assert!(
        (cap.min[2] - 10.0).abs() < 0.1 && (cap.max[2] - 30.0).abs() < 0.1,
        "180-deg coaxial cap Z bounds expected [10, 30], got [{:.2}, {:.2}]",
        cap.min[2],
        cap.max[2]
    );

    // Flush contact at Z=10 must have zero false-positive collisions!
    let motion = audit_swept_motion(&doc).expect("audit_swept_motion");
    assert!(
        motion.passed,
        "flush mated assembly should pass without false positives, got: {:?}",
        motion.violations
    );
}

#[test]
fn test_kinematic_couplings_gear_rack_screw() {
    // 1) Driver shaft rotates 90 deg around Z.
    // 2) Driven gear coupled with ratio=-0.5 -> rotates -45 deg around Z.
    // 3) Rack coupled with kind="rack_pinion", r=20 -> translates 20 * pi/2 = 31.4159 mm along X.
    // 4) Leadscrew nut coupled with kind="screw", pitch=4 -> translates 4 * (90/360) = 1.0 mm along Z.
    let script = r#"
        asset("coupling_test")
        box("marker", size=[4, 4, 4])
        node("drv", part="marker", joint="Z", deg=0, lim=[0, 90])
        node("driven_gear", part="marker", at=[50, 0, 0], joint="Z", deg=0)
        node("rack", part="marker", at=[0, 50, 0], slide="X", travel=0)
        node("nut", part="marker", at=[0, -50, 0], slide="Z", travel=0)
        couple("driven_gear", driver="drv", ratio=-0.5)
        couple("rack", driver="drv", kind="rack_pinion", r=20)
        couple("nut", driver="drv", kind="screw", pitch=4)
    "#;
    let doc = parse_script(script);

    let mut ov = HashMap::new();
    ov.insert("drv".to_string(), 90.0f32);
    let scene = compile_document_with_pose(&doc, &ov, None).expect("pose compile");
    let report = inspect_scene(&scene);

    let rack = report.parts.iter().find(|p| p.id == "rack").unwrap();
    let expected_rack_x = 20.0 * std::f32::consts::FRAC_PI_2;
    let rack_cx = 0.5 * (rack.min[0] + rack.max[0]);
    assert!(
        (rack_cx - expected_rack_x).abs() < 0.05,
        "rack expected center X={expected_rack_x:.3}, got {rack_cx:.3}"
    );

    let nut = report.parts.iter().find(|p| p.id == "nut").unwrap();
    let nut_cz = 0.5 * (nut.min[2] + nut.max[2]);
    assert!(
        (nut_cz - 1.0).abs() < 0.05,
        "leadscrew nut expected center Z=1.0, got {nut_cz:.3}"
    );

    // Driven gear rotated -45 deg: 4x4 square rotated 45 deg has X width 4*sqrt(2) ≈ 5.657 mm
    let gear = report
        .parts
        .iter()
        .find(|p| p.id == "driven_gear")
        .unwrap();
    let gear_wx = gear.max[0] - gear.min[0];
    let expected_w = 4.0 * 2.0f32.sqrt();
    assert!(
        (gear_wx - expected_w).abs() < 0.1,
        "driven_gear rotated -45deg expected width {expected_w:.3}, got {gear_wx:.3}"
    );
}

#[test]
fn test_moving_arm_hits_housing_wall_mid_stroke() {
    // Previously missed by the `da.abs_diff(db) < 2` blind spot (arm depth=1, housing depth=0)!
    // Arm starts at 0 deg (pointing +X, clear of wall at Y=+20), sweeps 0..90 deg around Z,
    // and collides with wall at Y=+20 around mid-stroke.
    let script = r#"
        asset("arm_wall_hit")
        box("housing_wall", size=[10, 10, 20], at=[0, 20, 0])
        box("arm", size=[30, 6, 6], at=[15, 0, 0])
        node("base", part="housing_wall")
        node("swing_arm", parent="base", part="arm", joint="Z", deg=0, lim=[0, 90])
        assert_no_collision(margin=0.05)
    "#;
    let doc = parse_script(script);

    // Static pose at deg=0 is completely collision-free.
    let static_scene = compile_document(&doc).expect("static compile");
    let static_rep = inspect_scene(&static_scene);
    assert!(
        static_rep.clearances.iter().all(|c| !c.exact_collision),
        "static pose at 0 deg should be clear"
    );

    // Full motion-envelope audit MUST catch the mid-stroke collision with housing_wall!
    let motion = audit_swept_motion(&doc).expect("audit_swept_motion");
    assert!(
        !motion.passed,
        "expected mid-stroke collision between swing_arm and base housing_wall"
    );
    assert!(
        motion
            .violations
            .iter()
            .any(|v| v.kind == "INTERSECTING"
                && ((v.part_a == "base" && v.part_b == "swing_arm")
                    || (v.part_a == "swing_arm" && v.part_b == "base"))),
        "expected INTERSECTING violation between base and swing_arm, got: {:?}",
        motion.violations
    );
}

#[test]
fn test_sibling_links_collide_only_at_multi_joint_corner() {
    // Two independent sliders (depth 1 each) moving toward each other from opposite sides.
    // When only slider_a moves (0..20) and slider_b stays at 0, gap stays >= 5mm (no collision).
    // When only slider_b moves (0..-20) and slider_a stays at 0, gap stays >= 5mm (no collision).
    // ONLY when BOTH reach their limit corner (slider_a=20, slider_b=-20) do they overlap!
    let script = r#"
        asset("corner_hit")
        box("base_plate", size=[100, 20, 4], at=[0, 0, -10])
        box("blk", size=[10, 10, 10])
        node("base", part="base_plate")
        node("slider_a", parent="base", part="blk", at=[-20, 0, 0], slide="X", travel=0, lim=[0, 20])
        node("slider_b", parent="base", part="blk", at=[20, 0, 0], slide="X", travel=0, lim=[-20, 0])
    "#;
    let doc = parse_script(script);
    let motion = audit_swept_motion(&doc).expect("audit_swept_motion");
    assert!(
        !motion.passed,
        "multi-joint corner sampling must catch collision when slider_a=20 & slider_b=-20"
    );
    assert!(
        motion
            .violations
            .iter()
            .any(|v| (v.pose_label.contains("slider_a=20.0mm") && v.pose_label.contains("slider_b=-20.0mm"))
                && ((v.part_a == "slider_a" && v.part_b == "slider_b")
                    || (v.part_a == "slider_b" && v.part_b == "slider_a"))),
        "expected corner violation between slider_a and slider_b, got: {:?}",
        motion.violations
    );
}

#[test]
fn test_swallowed_internal_part_containment_detection() {
    // A small cube (size 10) completely enclosed inside a large solid block (size 50)
    // has ZERO triangle-triangle intersections, yet is 100% physically overlapping!
    let script = r#"
        asset("swallowed_part")
        box("outer", size=[50, 50, 50])
        box("inner", size=[10, 10, 10])
        node("n_outer", part="outer")
        node("n_inner", part="inner")
    "#;
    let doc = parse_script(script);
    let motion = audit_swept_motion(&doc).expect("audit_swept_motion");
    assert!(
        !motion.passed,
        "completely swallowed inner part must be detected as INTERSECTING"
    );
    assert!(
        motion.violations.iter().any(|v| v.kind == "INTERSECTING"),
        "expected INTERSECTING violation, got: {:?}",
        motion.violations
    );
}

#[test]
fn test_min_clearance_assertion_and_allow_contact() {
    // Slider approaches stationary stop from 10mm gap down to 0.5mm gap (no physical overlap,
    // but violates assert_clearance(min=2.0)).
    let script_fail = r#"
        asset("clearance_test")
        box("stop", size=[10, 10, 10], at=[20, 0, 0])
        box("carriage", size=[10, 10, 10], at=[0, 0, 0])
        node("n_stop", part="stop")
        node("n_carriage", part="carriage", slide="X", travel=0, lim=[0, 9.5])
        assert_clearance("n_stop", "n_carriage", min=2.0)
    "#;
    let doc_fail = parse_script(script_fail);
    let rep_fail = audit_swept_motion(&doc_fail).expect("audit_swept_motion");
    assert!(
        !rep_fail.passed,
        "expected MIN_CLEARANCE violation when gap drops to 0.5mm < 2.0mm"
    );
    assert!(
        rep_fail.violations.iter().any(|v| v.kind.starts_with("MIN_CLEARANCE")),
        "expected MIN_CLEARANCE violation kind, got: {:?}",
        rep_fail.violations
    );

    // Intentional press-fit overlap exempted via allow_contact("n_a", "n_b")
    let script_allow = r#"
        asset("allow_contact_test")
        box("b1", size=[20, 20, 20])
        box("b2", size=[10, 10, 10])
        node("n_a", part="b1")
        node("n_b", part="b2")
        allow_contact("n_a", "n_b")
    "#;
    let doc_allow = parse_script(script_allow);
    let rep_allow = audit_swept_motion(&doc_allow).expect("audit_swept_motion");
    assert!(
        rep_allow.passed,
        "allow_contact pair should be exempted, got: {:?}",
        rep_allow.violations
    );
}


#[test]
fn test_coaxial_mate_with_horizontal_axis_joint_rotation() {
    // Parent bore face lies on X=+10 with axis=+X.
    // Child L-flag has anchor at [0,0,0] with axis=+Z, and a tab offset along child's +X (to X=+20, Z=+5).
    // Coaxial mate rotates child's +Z to parent's +X (so child's local Z runs along world +X,
    // and child's joint="Z" MUST spin around world +X!).
    // Rotating joint="Z" by 90 deg must swing the tab in the world Y-Z plane while keeping its X range constant!
    let script = r#"
        asset("horiz_coaxial")
        box("housing", size=[20, 20, 20])
        box("flag", size=[20, 4, 4], at=[10, 0, 5])
        anchor("housing", "side_bore", [10, 0, 0], axis=[1, 0, 0])
        anchor("flag", "stem", [0, 0, 0], axis=[0, 0, 1])
        node("n_housing", part="housing")
        node("n_flag", parent="n_housing", part="flag", mate=["side_bore", "stem", "coaxial"], joint="Z", deg=0, lim=[0, 90])
    "#;
    let doc = parse_script(script);

    let s0 = compile_document_with_pose(&doc, &HashMap::new(), None).expect("pose 0");
    let r0 = inspect_scene(&s0);
    let f0 = r0.parts.iter().find(|p| p.id == "n_flag").unwrap();

    let mut ov90 = HashMap::new();
    ov90.insert("n_flag".to_string(), 90.0f32);
    let s90 = compile_document_with_pose(&doc, &ov90, None).expect("pose 90");
    let r90 = inspect_scene(&s90);
    let f90 = r90.parts.iter().find(|p| p.id == "n_flag").unwrap();

    // Since joint="Z" spins around the mated world +X axis, the flag's X bounds [13, 17] must NOT change!
    assert!(
        (f0.min[0] - f90.min[0]).abs() < 0.05 && (f0.max[0] - f90.max[0]).abs() < 0.05,
        "mated coaxial joint should spin around world X keeping X bounds invariant: deg=0 [{:.2},{:.2}] vs deg=90 [{:.2},{:.2}]",
        f0.min[0], f0.max[0], f90.min[0], f90.max[0]
    );
    // And its Y/Z extent must swap (20mm arm swings from Z into Y or vice versa)
    let dy0 = f0.max[1] - f0.min[1];
    let dy90 = f90.max[1] - f90.min[1];
    assert!(
        (dy0 - dy90).abs() > 10.0,
        "flag should swing in Y-Z plane on 90 deg rotation: dy0={dy0:.2}, dy90={dy90:.2}"
    );
}

#[test]
fn test_worst_case_violation_and_min_clearance_fix_delta() {
    // Carriage sweeps X from 0 to 9.5mm -> gap shrinks from 10.0mm down to 0.5mm.
    // Must report the WORST pose (n_carriage=9.5mm, measured_mm=0.5) and a non-zero fix_delta_mm!
    let script = r#"
        asset("worst_case_clr")
        box("stop", size=[10, 10, 10], at=[20, 0, 0])
        box("carriage", size=[10, 10, 10], at=[0, 0, 0])
        node("n_stop", part="stop")
        node("n_carriage", part="carriage", slide="X", travel=0, lim=[0, 9.5])
        assert_clearance("n_stop", "n_carriage", min=2.0)
    "#;
    let doc = parse_script(script);
    let rep = audit_swept_motion(&doc).expect("audit_swept_motion");
    assert!(!rep.passed);
    let v = rep
        .violations
        .iter()
        .find(|v| v.kind.starts_with("MIN_CLEARANCE"))
        .expect("MIN_CLEARANCE violation");
    assert!(
        (v.measured_mm - 0.5).abs() < 0.01,
        "expected worst-case measured_mm=0.500, got {:.3} at {}",
        v.measured_mm,
        v.pose_label
    );
    assert!(
        v.fix_delta_mm[0].abs() >= 1.5,
        "expected non-zero X fix_delta_mm >= 1.5mm to restore 2.0mm clearance, got {:?}",
        v.fix_delta_mm
    );
}

#[test]
fn test_min_clearance_unknown_node_fails_closed() {
    let script = r#"
        asset("typo_test")
        box("a", size=[10, 10, 10])
        node("n_a", part="a")
        assert_clearance("n_a", "n_typo", min=1.0)
    "#;
    let doc = parse_script(script);
    let res = audit_swept_motion(&doc);
    assert!(
        res.is_err(),
        "unknown node in assert_clearance must return Err (fail-closed)"
    );
}

#[test]
fn test_thin_shim_flush_contact_zero_false_positive() {
    // Ultra-thin 0.04mm shim seated flush on top of a 20mm base block.
    // Clamped interior_sample_point must NOT poke through the 0.04mm shim into the base!
    let script = r#"
        asset("thin_shim")
        box("base", size=[40, 40, 20])
        box("shim", size=[20, 20, 0.04])
        anchor("base", "top", [0, 0, 10], axis=[0, 0, 1])
        anchor("shim", "bot", [0, 0, -0.02], axis=[0, 0, -1])
        node("n_base", part="base")
        node("n_shim", parent="n_base", part="shim", mate=["top", "bot", "coplanar"])
    "#;
    let doc = parse_script(script);
    let rep = audit_swept_motion(&doc).expect("audit_swept_motion");
    assert!(
        rep.passed,
        "0.04mm flush shim must have zero false positives, got: {:?}",
        rep.violations
    );
}


#[test]
fn test_non_convex_shaft_inside_hollow_bore_clearance() {
    // Hollow housing block (40x40x20) with a through-bore of r=10mm along Z.
    // Concentric shaft (r=8.5mm, h=30mm) runs right through the bore.
    // AABB clearance is deeply negative (-17mm), yet true radial surface clearance is 1.5mm!
    let base_script = r#"
        asset("shaft_in_bore")
        cyl("bore", r=10, h=30, segs=48)
        box("housing", size=[40, 40, 20]) | sub("bore")
        cyl("shaft", r=8.5, h=30, segs=48)
        node("n_housing", part="housing")
        node("n_shaft", part="shaft")
    "#;

    // 1) min=1.0mm MUST PASS because actual radial gap is ~1.5mm
    let doc_pass = parse_script(&format!("{base_script}\nassert_clearance(\"n_housing\", \"n_shaft\", min=1.0)"));
    let rep_pass = audit_swept_motion(&doc_pass).expect("audit pass");
    assert!(
        rep_pass.passed,
        "shaft (r=8.5) inside bore (r=10) has ~1.5mm true clearance and must pass min=1.0mm, got: {:?}",
        rep_pass.violations
    );

    // 2) min=2.0mm MUST FAIL with measured_mm ~= 1.5mm (not -17mm!)
    let doc_fail = parse_script(&format!("{base_script}\nassert_clearance(\"n_housing\", \"n_shaft\", min=2.0)"));
    let rep_fail = audit_swept_motion(&doc_fail).expect("audit fail");
    assert!(!rep_fail.passed, "min=2.0mm must fail when radial gap is ~1.5mm");
    let v = rep_fail
        .violations
        .iter()
        .find(|v| v.kind.starts_with("MIN_CLEARANCE"))
        .expect("MIN_CLEARANCE violation");
    assert!(
        v.measured_mm > 1.3 && v.measured_mm < 1.65,
        "expected exact non-convex radial clearance ~1.5mm, got {:.3}mm",
        v.measured_mm
    );
}

#[test]
fn test_six_dof_multi_joint_extreme_sampling() {
    let script = r#"
        asset("six_dof")
        box("lnk", size=[4, 4, 4])
        node("j1", part="lnk", at=[0, 0, 0], joint="Z", lim=[-30, 30])
        node("j2", part="lnk", at=[20, 0, 0], joint="Z", lim=[-30, 30])
        node("j3", part="lnk", at=[40, 0, 0], joint="Z", lim=[-30, 30])
        node("j4", part="lnk", at=[60, 0, 0], joint="Z", lim=[-30, 30])
        node("j5", part="lnk", at=[80, 0, 0], joint="Z", lim=[-30, 30])
        node("j6", part="lnk", at=[100, 0, 0], joint="Z", lim=[-30, 30])
    "#;
    let doc = parse_script(script);
    let rep = audit_swept_motion(&doc).expect("6-dof audit");
    assert!(rep.passed);
    // 1 rest + 6 * 9 per-driver + 6 multi-joint extreme combinations = 61 poses
    assert_eq!(rep.poses_checked, 61, "expected 61 poses for 6-DOF arm");
}

#[test]
fn test_incremental_eval_assertion_upsert_and_del_pruning() {
    let mut doc = parse_script(r#"
        asset("inc_upsert")
        box("stop", size=[10, 10, 10], at=[20, 0, 0])
        box("carriage", size=[10, 10, 10], at=[0, 0, 0])
        node("n_stop", part="stop")
        node("n_carriage", part="carriage", slide="X", travel=0, lim=[0, 9.5])
        assert_clearance("n_stop", "n_carriage", min=2.0)
    "#);
    assert!(!audit_swept_motion(&doc).unwrap().passed);

    // Incremental eval relaxes min clearance to 0.2mm -> must replace (upsert) the old 2.0mm assertion!
    let mut env = ScriptEnv::default();
    eval_mechscript_env("assert_clearance(\"n_carriage\", \"n_stop\", min=0.2)", &mut doc, &mut env)
        .expect("incremental upsert");
    assert_eq!(doc.assertions.len(), 1, "upsert should not duplicate MinClearance");
    assert!(
        audit_swept_motion(&doc).unwrap().passed,
        "relaxed 0.2mm clearance assertion should pass when min gap is 0.5mm"
    );

    // Deleting n_carriage must also prune its MinClearance assertion so audit does not error!
    eval_mechscript_env("del(\"n_carriage\")", &mut doc, &mut env).expect("del node");
    assert!(doc.assertions.is_empty(), "del(node) must prune referencing assertions");
    assert!(audit_swept_motion(&doc).unwrap().passed);
}


#[test]
fn test_relational_on_and_align_zero_anchor_stacking() {
    // Zero-anchor placement: stack a PCB on top of a chassis base with 0mm gap,
    // align X to "min" + 5mm offset and Y to "center", then stack a heatsink on top of the PCB!
    let script = r#"
        asset("rel_stack")
        box("chassis", size=[100, 60, 10])
        box("pcb", size=[40, 30, 2])
        box("heatsink", size=[20, 20, 12])
        node("n_chassis", part="chassis")
        node("n_pcb", part="pcb")
        node("n_sink", part="heatsink")
        on("n_pcb", "n_chassis", face="top", gap=0)
        align("n_pcb", "n_chassis", axis="X", mode="min", offset=5)
        align("n_pcb", "n_chassis", axis="Y", mode="center")
        on("n_sink", "n_pcb", face="top", gap=0)
        align("n_sink", "n_pcb", axis="XY", mode="center")
        assert_no_collision(margin=0.05)
        assert_connected(gap=0.2)
    "#;
    let doc = parse_script(script);
    let scene = compile_document(&doc).expect("compile");
    let rep = inspect_scene(&scene);

    let pcb = rep.parts.iter().find(|p| p.id == "n_pcb").unwrap();
    // Chassis is X:[-50,50], Y:[-30,30], Z:[-5,5].
    // PCB on top -> Z:[5,7]; X min+5 -> X:[-45,-5]; Y center -> Y:[-15,15].
    assert!((pcb.min[2] - 5.0).abs() < 0.05 && (pcb.max[2] - 7.0).abs() < 0.05, "pcb Z={:?}..{:?}", pcb.min[2], pcb.max[2]);
    assert!((pcb.min[0] - (-45.0)).abs() < 0.05 && (pcb.max[0] - (-5.0)).abs() < 0.05, "pcb X={:?}..{:?}", pcb.min[0], pcb.max[0]);

    let sink = rep.parts.iter().find(|p| p.id == "n_sink").unwrap();
    // Heatsink on top of PCB -> Z:[7,19], centered on PCB X=-25 -> X:[-35,-15].
    assert!((sink.min[2] - 7.0).abs() < 0.05 && (sink.max[2] - 19.0).abs() < 0.05, "sink Z={:?}..{:?}", sink.min[2], sink.max[2]);
    assert!((sink.min[0] - (-35.0)).abs() < 0.05 && (sink.max[0] - (-15.0)).abs() < 0.05, "sink X={:?}..{:?}", sink.min[0], sink.max[0]);

    // Both NoCollision and Connected assertions MUST pass!
    let motion = audit_swept_motion(&doc).expect("motion");
    assert!(motion.passed, "stacked assembly must pass NoCollision + Connected, got: {:?}", motion.violations);
}

#[test]
fn test_assert_connected_catches_floating_part() {
    // Base + seated cover are connected, while sensor floats 5mm above the cover -> DISCONNECTED!
    let script = r#"
        asset("floating_sensor")
        box("base", size=[40, 40, 10])
        box("cover", size=[40, 40, 4])
        box("sensor", size=[8, 8, 4])
        node("n_base", part="base")
        node("n_cover", part="cover")
        node("n_sensor", part="sensor")
        on("n_cover", "n_base", face="top", gap=0)
        on("n_sensor", "n_cover", face="top", gap=5.0)
        assert_connected(gap=0.2)
    "#;
    let doc = parse_script(script);
    let motion = audit_swept_motion(&doc).expect("motion");
    assert!(!motion.passed, "floating sensor 5mm away must fail assert_connected");
    let v = motion
        .violations
        .iter()
        .find(|v| v.kind.starts_with("DISCONNECTED"))
        .expect("DISCONNECTED violation");
    assert_eq!(v.part_a, "n_sensor");
    assert!((v.measured_mm - 5.0).abs() < 0.05, "expected gap 5.0mm, got {:.3}", v.measured_mm);
    assert!((v.fix_delta_mm[2] - (-5.0)).abs() < 0.05, "expected Z fix_delta -5.0mm, got {:?}", v.fix_delta_mm);
}


#[test]
fn test_section_2d_hollow_flange_area_loops_and_min_wall() {
    use mechcore_kernel::schema::Axis3;
    use mechcore_kernel::section::slice_section;

    let script = r#"
        asset("sec_flange")
        cyl("bore", r=10, h=30, segs=64)
        box("block", size=[40, 40, 20]) | sub("bore")
    "#;
    let doc = parse_script(script);
    let scene = compile_document(&doc).expect("compile");

    let rep = slice_section(&scene, None, Axis3::Z, 0.0).expect("slice Z=0");
    assert_eq!(rep.total_outer_loops, 1, "expected 1 outer loop");
    assert_eq!(rep.total_hole_loops, 1, "expected 1 hole loop");
    assert_eq!(rep.parts.len(), 1);
    assert_eq!(rep.parts[0].open_segments, 0, "watertight slice must have 0 open segments");

    let expected_area = 40.0 * 40.0 - std::f32::consts::PI * 100.0; // ~1285.84 mm^2
    assert!(
        (rep.total_net_area_mm2 - expected_area).abs() < 8.0,
        "expected net area ~{expected_area:.2} mm^2, got {:.2} mm^2",
        rep.total_net_area_mm2
    );
    let min_wall = rep.parts[0].min_wall_2d_mm.expect("min_wall_2d_mm");
    assert!(
        (min_wall - 10.0).abs() < 0.25,
        "expected 2D min wall ~10.0mm (20 - 10), got {min_wall:.3}mm"
    );

    // SoS boundary check: slicing right at top face Z=10.0 must not panic or produce open segments
    let rep_top = slice_section(&scene, None, Axis3::Z, 10.0).expect("slice Z=10");
    for ps in &rep_top.parts {
        assert_eq!(ps.open_segments, 0, "SoS top-face slice must stay closed");
    }
}

#[test]
fn test_opt_in_uv_glb_export_box_and_cylindrical() {
    use mechcore_kernel::io_formats::{export_glb, export_glb_with_uv};
    use mechcore_kernel::uv::{compute_triangle_uvs, UvMode};

    let script = r#"
        asset("uv_cyl")
        cyl("shaft", r=15, h=40, segs=32)
    "#;
    let doc = parse_script(script);
    let scene = compile_document(&doc).expect("compile");

    // 1) Default export_glb MUST preserve strict Zero-Texture (no TEXCOORD_0)
    let glb_none = export_glb(&scene);
    let glb_none_str = String::from_utf8_lossy(&glb_none);
    assert!(
        !glb_none_str.contains("TEXCOORD_0"),
        "default export_glb must omit TEXCOORD_0 per Zero-Texture default"
    );

    // 2) Opt-in Box UV export MUST write valid TEXCOORD_0 into GLB
    let glb_box = export_glb_with_uv(&scene, Some(UvMode::Box));
    let glb_box_str = String::from_utf8_lossy(&glb_box);
    assert!(
        glb_box_str.contains("TEXCOORD_0"),
        "export_glb_with_uv(Box) must include TEXCOORD_0"
    );
    assert!(glb_box.len() > glb_none.len(), "UV buffer should expand GLB payload");

    // 3) Cylindrical UV seam-safety: no triangle may straddle the 0/1 seam (u_max - u_min > 0.5)
    let mut exp_pos = Vec::new();
    let mut exp_nrm = Vec::new();
    let mut exp_idx = Vec::new();
    for tri in scene.mesh.indices.chunks_exact(3) {
        let base = exp_pos.len() as u32;
        for &i in tri {
            exp_pos.push(scene.mesh.positions[i as usize]);
            exp_nrm.push(scene.mesh.normals[i as usize]);
        }
        exp_idx.extend_from_slice(&[base, base + 1, base + 2]);
    }
    let uvs_cyl = compute_triangle_uvs(&exp_pos, &exp_nrm, &exp_idx, UvMode::Cylindrical, 2);
    for tri in exp_idx.chunks_exact(3) {
        let u0 = uvs_cyl[tri[0] as usize][0];
        let u1 = uvs_cyl[tri[1] as usize][0];
        let u2 = uvs_cyl[tri[2] as usize][0];
        assert!(u0.is_finite() && u1.is_finite() && u2.is_finite());
        let span = u0.max(u1).max(u2) - u0.min(u1).min(u2);
        assert!(
            span <= 0.5001,
            "cylindrical UV triangle must not tear across +-pi seam, got u-span={span:.3}"
        );
    }
}
