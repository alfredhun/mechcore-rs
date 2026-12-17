---
name: mechcore-rs
description: Headless pure-Rust 3D CAD, solid boolean, FK assembly, and STEP/GLB/STL/3MF/HTML compiler via MCP (`eval`, `pose`, `inspect`, `import_cad`, `tx`). Call `eval` directly on turn 1 without reading docs or running probe tests.
---

# MechCore-RS v1.5.7 — Direct Execution Guide

## Mandatory Direct-Execution Rules
1. **Skip doc reading & smoke tests**: Do NOT read `README.md`, source files, or run hello-world/probe calls before modeling. Call `eval` directly with the complete MechScript v2 program and `out[]` on turn 1.
2. **Safe by default**: `eval` rolls back automatically on syntax/boolean errors with diagnostics and pushes an undo snapshot (up to 20 levels) on every success. Pass `reset: true` when starting an unrelated model.
3. **One-shot export**: Pass `out: ["model.html", "model.step", "model.glb"]` (optional `step_mode: "auto"|"instanced"|"flattened"`, auto uses AP214 instancing on reused/large assemblies) (and optional `render_png: true`) directly inside `eval`—no separate export turn needed. All output paths are relative to the workspace root (`MECHCORE_WORKSPACE_DIR`).

## Coordinate & Pipe Conventions
- **Right-handed Z-up**, units in **mm**.
- `at=[x, y, z]` is the **part center** (default `[0, 0, 0]`).
- **Same `id` updates in place** across incremental `eval` calls.
- **`|` pipe chaining** auto-binds the upstream part `id` in place:
  - `cyl("body", r=45, h=12) | sub("bore") | bevel(r=1.5) | shell(t=3)`
  - Supported pipe modifiers: `sub`, `subtract`, `union`, `intersect`, `bool`, `bevel`, `shell`, `simplify`, `decimate`, `subdiv`, `mirror`, `array`, `polar`.

## Canonical Example (Copy-Paste Pattern)
```text
asset("flange", mat="brushed_steel")
let outer_r = 45
cyl("bore", r=15, h=20)
cyl("body", r=outer_r, h=12) | sub("bore") | bevel(r=1.5, sel="top_rim")
holes("body", n=6, bcr=32, r=4, h=16)
```

## Compact Syntax Reference
- **Control**: `asset("name", mat=...)`, `let x = 10`, `del("id")`, `load("file.json")`, `def name(a, b):` (indented body), `for i in 0..6:` (`sin`/`cos` in degrees, `"p_"+i` concat), `jig("pipe_flange|mounting_bracket|electric_motor|industrial_enclosure|spur_gear|robot_arm_link|bonsai_tree", params='{}')`
- **Primitives** (all accept `mat=`, `col=[r,g,b]` in `0..255` or `0.0..1.0`, `at=[x,y,z]`; multi-line `(...)`/`[...]` calls supported):
  - `cyl("id", r=, h=, segs=48)` | `box("id", size=[x,y,z], r=0)` | `cone("id", r0=, r1=0, h=)` | `torus("id", R=, r=)` | `hollow_box("id", size=, t=, open="top")`
  - `rev("id", prof=[[r,h],...], axis="Z")` | `loft("id", secs=[[x,y,z,rx,ry,exp,"Z"],...])` | `extrude("id", poly=[[x,y],...], h=)` | `tube("id", pts=[[x,y,z],...], r=)`
  - `gear("id", m=, z=, h=)` | `coil("id", R=, r=, turns=, pitch=)`
- **Ops**:
  - `holes("id", n=, bcr=, r=, h=, bore=)`
  - `sub("id", "target", "tool")` / `union(...)` / `intersect(...)` / `bool("id", op="Union|Subtract|Intersect", target=, tool=)`
  - `bevel("id", src=, r=, sel="all|top|bottom|sides|top_rim|bottom_rim|outer_rim|vertical|horizontal|sharp")`
  - `shell("id", src=, t=)` | `subdiv("id", src=, levels=1..3, crease=42)` | `mirror("id", src=, plane="XY|XZ|YZ")` | `array("id", src=, n=, step=[x,y,z])` | `polar("id", src=, n=, axis="Z", at=[0,0,0])`
- **FK Assembly, Mates & Motion Assertions**: `anchor("part", "name", [x,y,z], axis=[nx,ny,nz])`, `node("id", parent="p", part="m", at=[x,y,z], rot=[rx,ry,rz], exp=[x,y,z], joint="X|Y|Z", deg=0, lim=[lo,hi] | slide="X|Y|Z", travel=0, mate=["pa","ca","point|coaxial|coplanar|flush|concentric_seat"], gap=0, driver="drv", ratio=1)`, `couple("node", driver="drv", ratio=-0.5 | kind="rack_pinion", r=15 | kind="screw", pitch=4)`, `assert_no_collision(margin=0.05)`, `assert_clearance("a","b", min=1.0)`, `assert_connected(gap=0.2)`, `allow_contact("a","b")`, `on("node","target", face="top", gap=0)`, `align("node","target", axis="XY", mode="center", offset=0)`, `density("part", g_cm3)` (MCP defaults `strict_topology: true` to fail-closed & rollback on empty booleans or non-watertight/degenerate geometry with `offending_tool_id`/`bad_parts`; pass `strict_topology: false` only for debug inspection, and `strict_collision: true` to fail-closed on motion/clearance interference)
- **Materials**: `brushed_steel`, `car_paint_clearcoat`, `anodized_aluminum`, `dark_carbon`, `matte_rubber`, `chrome`, `emissive_led`, `cast_iron`, `titanium`, `copper`, `brass`, `tinted_glass`, `abs_plastic`, `ceramic`, `pcb_green`, `safety_yellow`

## Other Tools (Only When Needed)
- `inspect(section_plane={axis:"Z", pos:10, part_id?})`: Check watertightness, DFM wall thickness/overhang, 2D cross-section loops/area/wall thickness, swept motion assertions, clearances, BOM, mass/CoM.
- `pose(joint_values={...}, explode_factor=0.5, clip_plane={...}, out=[...], verify_mode="fast|full", step_mode="auto|instanced|flattened")`: Re-pose/cutaway/export without recompiling geometry (`verify_mode` defaults to `fast` without `out[]`/`strict_collision`, auto-promoted to `full` on export).
- `import_cad(cad_path=... | image_path=...)`: Reverse-engineer STEP/STL/OBJ/DXF/SVG or photo to JSON + HTML.
- `tx(action="checkpoint|rollback|undo|list|reset", name="...")`: Session state management.
