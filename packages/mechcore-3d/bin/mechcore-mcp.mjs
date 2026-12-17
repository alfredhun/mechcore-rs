#!/usr/bin/env node
/**
 * Standard JSON-RPC 2.0 stdio MCP Server for MechCore-3D v1.5.7 (Zero-Compile Node.js WASM).
 *
 * Exposes all 5 v1.5.7 Agent tools backed by `../pkg/mechcore_wasm.js`:
 * - `eval`       : Stateful incremental MechScript v2 compiler + auto-undo + out[] export
 * - `pose`       : FK pose/explode/export on active session or local JSON
 * - `inspect`    : Watertight topology, DFM wall-thickness/overhang, swept collisions, BOM, mass/CoM
 * - `import_cad` : Reverse-engineer STEP/DXF/SVG into editable MechCore JSON + interactive HTML
 * - `tx`         : Session transactions (checkpoint, rollback, undo, list, reset)
 */

import fs from "node:fs";
import path from "node:path";
import readline from "node:readline";
import {
  auditSweptCollisions,
  auditSweptMotion,
  compileAssemblyWithPose,
  compileBuffers,
  compileTo3mf,
  compileToGlb,
  compileToGlbWithUv,
  compileToHtml,
  compileToStl,
  compileToSvgDrawing,
  dxfTextToJson,
  evalMechScript,
  exportToStep,
  exportToUrdf,
  inspectScene,
  routeKernels,
  sliceSection,
  stepTextToJson,
  svgTextToJson,
  version as wasmVersion,
} from "../src/index.mjs";

const SERVER_NAME = "mechcore-3d";
const PROTOCOL_VERSION = "2024-11-05";
const MAX_RPC_LINE_BYTES = 16 * 1024 * 1024;
const MAX_UNDO_DEPTH = 20;

const SERVER_INSTRUCTIONS =
  "MechCore-3D v1.5.7 Zero-Compile WASM CAD/Assembly Engine (Z-up, units: mm, at=[x,y,z] is part center).\n" +
  "DIRECT EXECUTION: Call `eval` directly with the complete model script and `out[]` on turn 1. Do NOT read README/source docs or run hello-world/smoke tests first—syntax errors auto-rollback with line diagnostics, and every success pushes an undo snapshot (20 levels).\n" +
  "TOOLS: `eval` (stateful MechScript v2 + one-shot `out[]` export), `pose` (FK pose/explode/export), `inspect` (watertight/DFM/swept-collision/BOM/mass), `import_cad` (STEP/DXF/SVG -> JSON+HTML), `tx` (checkpoint/rollback/undo/list/reset).\n" +
  "CANONICAL EXAMPLE:\n" +
  '  asset("flange", mat="brushed_steel")\n' +
  '  cyl("bore", r=15, h=20)\n' +
  '  cyl("body", r=45, h=12) | sub("bore") | bevel(r=1.5)\n' +
  '  holes("body", n=6, bcr=32, r=4, h=16)\n' +
  'PIPE RULE: `|` auto-binds upstream part id in place (`part | sub("tool") | bevel(r=2) | shell(t=3)`). Same id updates in place; pass `reset:true` to start fresh.';

function defaultAssetDoc() {
  return {
    asset_id: "mechscript_asset",
    units: "mm",
    coordinate_system: "right_handed_z_up",
    material_preset: "car_paint_clearcoat",
    explode_factor: 0.0,
    strict_topology: false,
    part_anchors: {},
    part_anchor_axes: {},
    assertions: [],
    allow_contact: [],
    part_densities: {},
    ops: [],
    assembly: [],
  };
}

const session = {
  scriptLines: [],
  doc: defaultAssetDoc(),
  checkpoints: new Map(),
  undoStack: [],
};

function cloneSnapshot() {
  return {
    scriptLines: [...session.scriptLines],
    doc: structuredClone(session.doc),
  };
}

function pushUndo(snap) {
  session.undoStack.push(snap);
  if (session.undoStack.length > MAX_UNDO_DEPTH) {
    session.undoStack.splice(0, session.undoStack.length - MAX_UNDO_DEPTH);
  }
}

function getWorkspaceRoot() {
  const raw =
    process.env.MECHCORE_WORKSPACE_DIR && process.env.MECHCORE_WORKSPACE_DIR.trim().length > 0
      ? process.env.MECHCORE_WORKSPACE_DIR.trim()
      : process.cwd();
  return fs.realpathSync(raw);
}

function isWithinRoot(root, target) {
  const rel = path.relative(root, target);
  return rel === "" || (!rel.startsWith("..") && !path.isAbsolute(rel));
}

function resolveSandboxedPath(raw, mustExist) {
  if (typeof raw !== "string" || raw.trim().length === 0) {
    throw new Error("file path cannot be empty");
  }
  if (raw.includes("\0")) {
    throw new Error("file path cannot contain null bytes");
  }
  const root = getWorkspaceRoot();
  const trimmed = raw.trim();
  const candidate = path.isAbsolute(trimmed)
    ? path.normalize(trimmed)
    : path.resolve(root, trimmed);

  if (mustExist) {
    const resolved = fs.realpathSync(candidate);
    if (!isWithinRoot(root, resolved)) {
      throw new Error(`path '${raw}' resolves outside workspace root '${root}'`);
    }
    return resolved;
  }

  let ancestor = candidate;
  const tail = [];
  while (!fs.existsSync(ancestor)) {
    const parent = path.dirname(ancestor);
    if (parent === ancestor) {
      throw new Error(`path '${raw}' has no existing ancestor within workspace root '${root}'`);
    }
    tail.unshift(path.basename(ancestor));
    ancestor = parent;
  }
  const canonAncestor = fs.realpathSync(ancestor);
  if (!isWithinRoot(root, canonAncestor)) {
    throw new Error(`path '${raw}' resolves outside workspace root '${root}'`);
  }
  const finalPath = path.join(canonAncestor, ...tail);
  if (!isWithinRoot(root, finalPath)) {
    throw new Error(`path '${raw}' escapes workspace root '${root}'`);
  }
  return finalPath;
}

function sanitizeStem(name) {
  const cleaned = String(name || "").replace(/[^A-Za-z0-9_-]/g, "_");
  return cleaned.length > 0 ? cleaned : "mechcore_asset";
}

function invalidRequest(id, message) {
  return {
    jsonrpc: "2.0",
    id,
    error: { code: -32600, message },
  };
}

function toolOk(reqId, payload) {
  return {
    jsonrpc: "2.0",
    id: reqId,
    result: {
      content: [{ type: "text", text: JSON.stringify(payload, null, 2) }],
      isError: false,
    },
  };
}

function toolErr(reqId, message) {
  return {
    jsonrpc: "2.0",
    id: reqId,
    result: {
      content: [{ type: "text", text: JSON.stringify({ error: message }, null, 2) }],
      isError: true,
    },
  };
}

function extractFeatureTreeJson(args) {
  if (typeof args.feature_tree_path === "string" && args.feature_tree_path.length > 0) {
    const safePath = resolveSandboxedPath(args.feature_tree_path, true);
    return fs.readFileSync(safePath, "utf8");
  }
  if (args.feature_tree === undefined || args.feature_tree === null) {
    throw new Error("missing required argument 'feature_tree' or 'feature_tree_path'");
  }
  if (typeof args.feature_tree === "string") {
    return args.feature_tree;
  }
  if (typeof args.feature_tree === "object") {
    return JSON.stringify(args.feature_tree);
  }
  throw new Error("'feature_tree' must be a JSON object or JSON string");
}

function applyPoseOverridesToDoc(doc, jointValues, explodeFactor) {
  const posed = structuredClone(doc);
  if (typeof explodeFactor === "number" && Number.isFinite(explodeFactor)) {
    posed.explode_factor = explodeFactor;
  }
  if (jointValues && typeof jointValues === "object" && Array.isArray(posed.assembly)) {
    for (const node of posed.assembly) {
      if (node && typeof node.id === "string" && Object.hasOwn(jointValues, node.id)) {
        const val = Number(jointValues[node.id]);
        if (Number.isFinite(val) && node.joint && typeof node.joint === "object") {
          if (node.joint.kind === "Revolute" || "angle_deg" in node.joint) {
            node.joint.angle_deg = val;
          } else if (node.joint.kind === "Prismatic" || "travel" in node.joint) {
            node.joint.travel = val;
          }
        }
      }
    }
  }
  return posed;
}

function evalDocAndRespond(reqId, doc, args) {
  const t0 = performance.now();
  const jointValues =
    args.joint_values && typeof args.joint_values === "object" ? args.joint_values : {};
  const explodeFactor =
    typeof args.explode_factor === "number" ? args.explode_factor : doc.explode_factor ?? 0.0;

  let outputHtml = typeof args.output_html === "string" ? args.output_html : null;
  let outputMcb = typeof args.output_mcb === "string" ? args.output_mcb : null;
  let outputGlb = typeof args.output_glb === "string" ? args.output_glb : null;
  let outputStl = typeof args.output_stl === "string" ? args.output_stl : null;
  let output3mf = typeof args.output_3mf === "string" ? args.output_3mf : null;
  let outputStep = typeof args.output_step === "string" ? args.output_step : null;
  let outputSvg = typeof args.output_svg === "string" ? args.output_svg : null;
  let outputPng = typeof args.output_png === "string" ? args.output_png : null;
  let outputJson = typeof args.output_json === "string" ? args.output_json : null;
  let outputUrdf = typeof args.output_urdf === "string" ? args.output_urdf : null;

  if (Array.isArray(args.out)) {
    for (const item of args.out) {
      if (typeof item !== "string") {
        return toolErr(reqId, "all entries in 'out' must be file path strings");
      }
      const low = item.toLowerCase();
      if (low.endsWith(".html") || low.endsWith(".htm")) {
        outputHtml = item;
      } else if (low.endsWith(".glb")) {
        outputGlb = item;
      } else if (low.endsWith(".stl")) {
        outputStl = item;
      } else if (low.endsWith(".3mf")) {
        output3mf = item;
      } else if (low.endsWith(".step") || low.endsWith(".stp")) {
        outputStep = item;
      } else if (low.endsWith(".svg")) {
        outputSvg = item;
      } else if (low.endsWith(".mcb")) {
        outputMcb = item;
      } else if (low.endsWith(".png")) {
        outputPng = item;
      } else if (low.endsWith(".json")) {
        outputJson = item;
      } else if (low.endsWith(".urdf") || low.endsWith(".xml")) {
        outputUrdf = item;
      } else {
        return toolErr(
          reqId,
          `Unsupported extension in 'out': '${item}' (expected .html, .glb, .stl, .3mf, .step/.stp, .svg, .mcb, .json, or .urdf)`
        );
      }
    }
  }

  if (outputPng) {
    return toolErr(
      reqId,
      "PNG software rasterization is only available in the native Rust `mechcore` binary; omit .png in WASM mode."
    );
  }

  const compact = typeof args.compact === "boolean" ? args.compact : true;
  const includeAllClearances = args.include_all_clearances === true;

  const posedDoc = applyPoseOverridesToDoc(doc, jointValues, explodeFactor);
  const posedJson = JSON.stringify(posedDoc);

  let buffers;
  try {
    buffers = compileAssemblyWithPose(doc, jointValues, explodeFactor);
  } catch (err) {
    return toolErr(reqId, `Assembly FK / compile failed: ${err}`);
  }
  const mcbBytes = Buffer.from(buffers.mcb_bytes());
  const assetId = buffers.asset_id;
  buffers.free();

  let uvMode = "none";
  if (args.uv_mode !== undefined && args.uv_mode !== null) {
    if (typeof args.uv_mode !== "string") {
      return toolErr(reqId, "Invalid 'uv_mode' (expected string: none|box|cylindrical)");
    }
    const normUv = args.uv_mode.trim().toLowerCase();
    if (!["", "none", "off", "false", "box", "triplanar", "atlas", "cylindrical", "cyl", "cylinder"].includes(normUv)) {
      return toolErr(reqId, `unknown uv_mode '${args.uv_mode}' (expected none|box|cylindrical)`);
    }
    uvMode = normUv === "" ? "none" : normUv;
  }

  const report = inspectScene(posedJson);
  const strictCollision = args.strict_collision === true;
  const sweptReport = auditSweptMotion(posedJson);
  const sweptCollisions = auditSweptCollisions(posedJson);
  if (strictCollision && sweptReport && sweptReport.passed === false) {
    return toolErr(
      reqId,
      JSON.stringify({
        error: "strict_collision gate failed: assembly has interference or clearance violations across motion envelope",
        swept_motion: sweptReport,
        swept_collisions: sweptCollisions,
      }, null, 2)
    );
  }

  let htmlBytes = 0;
  if (outputHtml) {
    const safePath = resolveSandboxedPath(outputHtml, false);
    const html = compileToHtml(posedJson, "industrial_studio");
    htmlBytes = Buffer.byteLength(html, "utf8");
    fs.writeFileSync(safePath, html, "utf8");
  }
  if (outputMcb) {
    const safePath = resolveSandboxedPath(outputMcb, false);
    fs.writeFileSync(safePath, mcbBytes);
  }
  if (outputGlb) {
    const safePath = resolveSandboxedPath(outputGlb, false);
    const glbBytes =
      uvMode === "none" || uvMode === "off" || uvMode === "false"
        ? compileToGlb(posedJson)
        : compileToGlbWithUv(posedJson, uvMode);
    fs.writeFileSync(safePath, Buffer.from(glbBytes));
  }
  if (outputStl) {
    const safePath = resolveSandboxedPath(outputStl, false);
    fs.writeFileSync(safePath, Buffer.from(compileToStl(posedJson)));
  }
  if (output3mf) {
    const safePath = resolveSandboxedPath(output3mf, false);
    fs.writeFileSync(safePath, Buffer.from(compileTo3mf(posedJson)));
  }
  if (outputStep) {
    const safePath = resolveSandboxedPath(outputStep, false);
    fs.writeFileSync(safePath, exportToStep(posedJson), "utf8");
  }
  if (outputSvg) {
    const safePath = resolveSandboxedPath(outputSvg, false);
    fs.writeFileSync(safePath, compileToSvgDrawing(posedJson), "utf8");
  }
  if (outputJson) {
    const safePath = resolveSandboxedPath(outputJson, false);
    fs.writeFileSync(safePath, JSON.stringify(posedDoc, null, 2), "utf8");
  }
  if (outputUrdf) {
    const safePath = resolveSandboxedPath(outputUrdf, false);
    fs.writeFileSync(safePath, exportToUrdf(posedJson), "utf8");
  }

  const elapsedMs = Math.round((performance.now() - t0) * 1000) / 1000;
  const clearances = Array.isArray(report.clearances) ? report.clearances : [];
  const totalClearancePairs = clearances.length;

  if (compact) {
    const exactCollisionPairs = clearances.filter((c) => c.exact_collision).length;
    const summary = {
      status: "ok",
      asset_id: assetId,
      ops_count: Array.isArray(posedDoc.ops) ? posedDoc.ops.length : 0,
      assembly_nodes: Array.isArray(posedDoc.assembly) ? posedDoc.assembly.length : 0,
      part_count: Array.isArray(report.parts) ? report.parts.length : 0,
      bom_types: Array.isArray(report.bom) ? report.bom.length : 0,
      global_size_mm: report.global_size,
      topology: report.topology,
      total_mass_kg: report.physical?.total_mass_kg ?? 0,
      total_volume_cm3: report.physical?.total_volume_cm3 ?? 0,
      center_of_mass_mm: report.physical?.center_of_mass_mm ?? [0, 0, 0],
      exact_collision_pairs: exactCollisionPairs,
      total_clearance_pairs: totalClearancePairs,
      checks_passed: sweptReport?.passed ?? true,
    };
    if ((sweptReport?.poses_checked ?? 0) > 0) {
      summary.poses_checked = sweptReport.poses_checked;
    }
    if (sweptReport && sweptReport.passed === false) {
      summary.swept_motion = sweptReport;
      summary.swept_collisions = sweptCollisions;
    }
    if (Array.isArray(report.warnings) && report.warnings.length > 0) {
      summary.warnings = report.warnings;
    }
    for (const [k, v] of [
      ["output_html", outputHtml],
      ["output_mcb", outputMcb],
      ["output_glb", outputGlb],
      ["output_stl", outputStl],
      ["output_3mf", output3mf],
      ["output_step", outputStep],
      ["output_svg", outputSvg],
      ["output_png", outputPng],
      ["output_json", outputJson],
      ["output_urdf", outputUrdf],
    ]) {
      if (v) summary[k] = v;
    }
    summary.elapsed_ms = elapsedMs;
    return toolOk(reqId, summary);
  }

  if (!includeAllClearances && Array.isArray(report.clearances)) {
    report.clearances = report.clearances.filter((c) => c.overlapping || c.exact_collision);
  }
  return toolOk(reqId, {
    status: "ok",
    asset_id: assetId,
    mcb_bytes: mcbBytes.length,
    html_bytes: htmlBytes,
    output_html: outputHtml,
    output_mcb: outputMcb,
    output_glb: outputGlb,
    output_stl: outputStl,
    output_3mf: output3mf,
    output_step: outputStep,
    output_svg: outputSvg,
    output_png: outputPng,
    output_json: outputJson,
    output_urdf: outputUrdf,
    total_clearance_pairs: totalClearancePairs,
    swept_collisions: sweptCollisions,
    elapsed_ms: elapsedMs,
    inspection: report,
  });
}

function getToolsList() {
  return [
    {
      name: "eval",
      description:
        "Stateful MechScript v2 CAD/Assembly compiler (Z-up, mm; at=[x,y,z] is center; auto-rollback on error; auto-undo; one-shot out[] export to .html/.glb/.stl/.3mf/.step/.svg/.mcb/.json/.urdf). DIRECT EXECUTION: Call eval directly with the complete script on turn 1—do NOT read docs or run smoke/probe tests first.\n" +
        "Example:\n" +
        '  asset("flange", mat="brushed_steel")\n' +
        '  cyl("bore", r=15, h=20)\n' +
        '  cyl("body", r=45, h=12) | sub("bore") | bevel(r=1.5)\n' +
        '  holes("body", n=6, bcr=32, r=4, h=16)\n' +
        "Flow: asset(\"name\", mat=) | let r=82 | del(\"id\") | load(\"a.json\") | jig(\"pipe_flange|mounting_bracket|electric_motor|industrial_enclosure|spur_gear|robot_arm_link|bonsai_tree\", params='{}') | def f(a): | for i in 0..6: | pipe `|` auto-binds upstream id in place (`| sub(\"t\") | union(\"t\") | bevel(r=2) | shell(t=3)`).\n" +
        "Prims (mat=, col=[r,g,b], at=[x,y,z]): cyl(\"id\", r=, h=, segs=48), box(\"id\", size=[x,y,z], r=0), cone(\"id\", r0=, r1=0, h=), torus(\"id\", R=, r=), hollow_box(\"id\", size=, t=, open=\"top\"), rev(\"id\", prof=[[r,h],...], axis=\"Z\"), loft(\"id\", secs=[[x,y,z,rx,ry,exp,\"Z\"],...]), extrude(\"id\", poly=[[x,y],...], h=), tube(\"id\", pts=[[x,y,z],...], r=), gear(\"id\", m=, z=, h=), coil(\"id\", R=, r=, turns=, pitch=).\n" +
        "Ops: holes(\"id\", n=, bcr=, r=, h=, bore=), sub/union/intersect(\"id\", \"target\", \"tool\"), bool(\"id\", op=\"Union|Subtract|Intersect\", target=, tool=), bevel(\"id\", src=, r=, sel=\"all|top|bottom|sides|top_rim|bottom_rim|outer_rim|vertical|horizontal|sharp\"), shell(\"id\", src=, t=), subdiv(\"id\", src=, levels=1..3, crease=42), mirror(\"id\", src=, plane=\"XY|XZ|YZ\"), array(\"id\", src=, n=, step=[x,y,z]), polar(\"id\", src=, n=, axis=\"Z\"), raw_op('{\"type\":...}').\n" +
        "FK/Mates/Motion: anchor(\"part\", \"name\", [x,y,z], axis=[nx,ny,nz]), node(\"id\", parent=\"p\", part=\"m\", at=[x,y,z], rot=[rx,ry,rz], exp=[x,y,z], joint=\"X|Y|Z\", deg=0, lim=[lo,hi] | slide=\"X|Y|Z\", travel=0, mate=[\"pa\",\"ca\",\"point|coaxial|coplanar|flush|concentric_seat\"], gap=0, driver=\"drv\", ratio=1), couple(\"node\", driver=\"drv\", ratio=-0.5 | kind=\"rack_pinion\", r=15 | kind=\"screw\", pitch=4), assert_no_collision(margin=0.05), assert_clearance(\"a\", \"b\", min=1.0), assert_connected(gap=0.2), allow_contact(\"a\", \"b\"), on(\"node\", \"target\", face=\"top\", gap=0), align(\"node\", \"target\", axis=\"XY\", mode=\"center\", offset=0), density(\"part\", g_cm3).\n" +
        "Materials: brushed_steel, car_paint_clearcoat, anodized_aluminum, dark_carbon, matte_rubber, chrome, emissive_led, cast_iron, titanium, copper, brass, tinted_glass, abs_plastic, ceramic, pcb_green, safety_yellow.",
      inputSchema: {
        type: "object",
        properties: {
          code: { type: "string", description: "MechScript v2 lines (incremental by default)." },
          reset: { type: "boolean", description: "If true, clear session before running code." },
          out: {
            type: "array",
            items: { type: "string" },
            description: "Output paths (.html/.glb/.stl/.3mf/.step/.stp/.svg/.mcb/.json/.urdf).",
          },
          uv_mode: { type: "string", enum: ["none", "box", "cylindrical"], description: "Optional opt-in UV unwrap mode for .glb export (default: none)." },
          strict_collision: { type: "boolean", description: "If true, fail without writing files when any static or motion-envelope collision fails." },
          compact: { type: "boolean", description: "Default true (<2KB summary)." },
        },
        required: ["code"],
      },
    },
    {
      name: "pose",
      description:
        "Pose, explode, or export the active session (or a local feature_tree_path JSON) without re-running script geometry. Supports joint_values, explode_factor, and out[] (.html/.glb/.stl/.3mf/.step/.stp/.svg/.mcb/.json/.urdf).",
      inputSchema: {
        type: "object",
        properties: {
          feature_tree_path: {
            type: "string",
            description: "Optional local .json path (defaults to active eval session).",
          },
          feature_tree: { description: "Optional inline AssetDocument JSON." },
          joint_values: {
            type: "object",
            description: "Map of node_id -> angle_deg or slide_mm.",
          },
          explode_factor: { type: "number", description: "0.0 = assembled, 1.0 = exploded." },
          out: {
            type: "array",
            items: { type: "string" },
            description: "Output paths (.html/.glb/.stl/.3mf/.step/.stp/.svg/.mcb/.json/.urdf).",
          },
          uv_mode: { type: "string", enum: ["none", "box", "cylindrical"], description: "Optional opt-in UV unwrap mode for .glb export (default: none)." },
          strict_collision: { type: "boolean", description: "If true, fail without writing files when any static or motion-envelope collision fails." },
          compact: { type: "boolean", description: "Default true." },
        },
      },
    },
    {
      name: "inspect",
      description:
        "Audit active session (or feature_tree_path JSON): watertight topology, DFM wall-thickness & overhang metrics, swept self-collisions across joint ranges, exact clearance pairs, BOM, physical mass/CoM.",
      inputSchema: {
        type: "object",
        properties: {
          feature_tree_path: {
            type: "string",
            description: "Optional local .json path (defaults to active eval session).",
          },
          feature_tree: { description: "Optional inline AssetDocument JSON." },
          compact: { type: "boolean", description: "Default false for full inspect report." },
          include_all_clearances: {
            type: "boolean",
            description: "If true, include full O(N^2) clearance matrix (default false).",
          },
          section_plane: {
            type: "object",
            description: 'Optional 2D cross-section slice: {axis:"X"|"Y"|"Z", pos:0.0, part_id?:"..."}.',
          },
        },
      },
    },
    {
      name: "import_cad",
      description:
        "Reverse-engineer external CAD (.step/.stp/.dxf/.svg file or raw text) into editable MechCore JSON + interactive .html.",
      inputSchema: {
        type: "object",
        properties: {
          cad_path: { type: "string", description: "Local .step/.stp/.dxf/.svg path." },
          step_text: { type: "string" },
          dxf_text: { type: "string" },
          svg_text: { type: "string" },
          extrude_height_mm: { type: "number" },
          asset_id: { type: "string" },
          output_html: { type: "string" },
          output_json: { type: "string" },
        },
      },
    },
    {
      name: "tx",
      description:
        "Session transaction manager for the active eval session: save named checkpoints, rollback to a checkpoint, undo the latest mutation (up to 20 levels), list checkpoints/undo depth, or reset the session.",
      inputSchema: {
        type: "object",
        properties: {
          action: {
            type: "string",
            enum: ["checkpoint", "rollback", "undo", "list", "reset"],
            description: "Transaction action to perform on the active session.",
          },
          name: {
            type: "string",
            description: 'Optional checkpoint name for checkpoint or rollback (default: "default").',
          },
        },
        required: ["action"],
      },
    },
  ];
}

function handleToolsCall(reqId, params) {
  const toolName = typeof params?.name === "string" ? params.name : "";
  const args = params?.arguments && typeof params.arguments === "object" ? params.arguments : {};

  try {
    if (toolName === "eval" || toolName === "eval_script") {
      if (typeof args.code !== "string") {
        return toolErr(reqId, "missing required argument 'code'");
      }
      const prevSnap = cloneSnapshot();
      const nextLines = args.reset === true ? [args.code] : [...session.scriptLines, args.code];
      let nextDoc;
      try {
        const docJson = evalMechScript(nextLines.join("\n"));
        nextDoc = JSON.parse(docJson);
      } catch (err) {
        return toolErr(reqId, `MechScript error (rolled back): ${err}`);
      }
      const reply = evalDocAndRespond(reqId, nextDoc, args);
      if (reply.error || reply.result?.isError) return reply;
      pushUndo(prevSnap);
      session.scriptLines = nextLines;
      session.doc = nextDoc;
      return reply;
    }

    if (toolName === "pose") {
      const doc =
        args.feature_tree !== undefined || args.feature_tree_path !== undefined
          ? JSON.parse(extractFeatureTreeJson(args))
          : session.doc;
      return evalDocAndRespond(reqId, doc, args);
    }

    if (toolName === "inspect") {
      const doc =
        args.feature_tree !== undefined || args.feature_tree_path !== undefined
          ? JSON.parse(extractFeatureTreeJson(args))
          : session.doc;
      const docJson = JSON.stringify(doc);
      const compact = args.compact === true;
      const includeAll = args.include_all_clearances === true;
      const report = inspectScene(docJson);
      const sweptReport = auditSweptMotion(docJson);
      const swept = auditSweptCollisions(docJson);
      let sectionOpt = null;
      if (args.section_plane !== undefined && args.section_plane !== null) {
        if (typeof args.section_plane !== "object" || Array.isArray(args.section_plane)) {
          return toolErr(reqId, "Invalid 'section_plane' (expected object {axis, pos|pos_mm, part_id?})");
        }
        const sp = args.section_plane;
        const axis = typeof sp.axis === "string" ? sp.axis : "Z";
        const pos = typeof sp.pos === "number" ? sp.pos : typeof sp.pos_mm === "number" ? sp.pos_mm : 0.0;
        const partId = typeof sp.part_id === "string" ? sp.part_id : "";
        sectionOpt = sliceSection(docJson, axis, pos, partId);
      }
      const clearances = Array.isArray(report.clearances) ? report.clearances : [];
      const totalPairs = clearances.length;
      if (compact) {
        const exactCnt = clearances.filter((c) => c.exact_collision).length;
        const dfm = report.dfm ?? {};
        const payload = {
          status: "ok",
          asset_id: report.asset_id ?? doc.asset_id,
          part_count: Array.isArray(report.parts) ? report.parts.length : 0,
          bom_types: Array.isArray(report.bom) ? report.bom.length : 0,
          topology: report.topology,
          dfm: {
            total_surface_area_cm2: dfm.total_surface_area_cm2 ?? 0,
            min_wall_thickness_mm: dfm.min_wall_thickness_mm ?? 0,
            median_wall_thickness_mm: dfm.median_wall_thickness_mm ?? 0,
            thin_wall_count: dfm.thin_wall_count ?? 0,
            overhang_face_count: dfm.overhang_face_count ?? 0,
            overhang_area_ratio: dfm.overhang_area_ratio ?? 0,
            max_overhang_angle_deg: dfm.max_overhang_angle_deg ?? 0,
          },
          total_mass_kg: report.physical?.total_mass_kg ?? 0,
          center_of_mass_mm: report.physical?.center_of_mass_mm ?? [0, 0, 0],
          exact_collision_pairs: exactCnt,
          total_clearance_pairs: totalPairs,
          checks_passed: sweptReport?.passed ?? true,
          swept_motion: sweptReport,
          swept_collisions: swept,
          warnings: report.warnings ?? [],
        };
        if (sectionOpt) payload.section = sectionOpt;
        return toolOk(reqId, payload);
      }
      if (!includeAll && Array.isArray(report.clearances)) {
        report.clearances = report.clearances.filter((c) => c.overlapping || c.exact_collision);
      }
      const payload = {
        status: "ok",
        total_clearance_pairs: totalPairs,
        checks_passed: sweptReport?.passed ?? true,
        swept_motion: sweptReport,
        swept_collisions: swept,
        inspection: report,
      };
      if (sectionOpt) payload.section = sectionOpt;
      return toolOk(reqId, payload);
    }

    if (toolName === "import_cad" || toolName === "cad_to_code") {
      const t0 = performance.now();
      const extrudeH = typeof args.extrude_height_mm === "number" ? args.extrude_height_mm : 10.0;
      let docJson;
      let sourceFormat;

      if (typeof args.step_text === "string") {
        docJson = stepTextToJson(args.step_text, args.asset_id || "step_part");
        sourceFormat = "STEP";
      } else if (typeof args.dxf_text === "string") {
        docJson = dxfTextToJson(args.dxf_text, args.asset_id || "dxf_part", extrudeH);
        sourceFormat = "DXF";
      } else if (typeof args.svg_text === "string") {
        docJson = svgTextToJson(args.svg_text, args.asset_id || "svg_part", extrudeH);
        sourceFormat = "SVG";
      } else if (typeof args.cad_path === "string" && args.cad_path.length > 0) {
        const safeCad = resolveSandboxedPath(args.cad_path, true);
        const text = fs.readFileSync(safeCad, "utf8");
        const low = safeCad.toLowerCase();
        const defaultId = args.asset_id || sanitizeStem(path.parse(safeCad).name);
        if (low.endsWith(".step") || low.endsWith(".stp")) {
          docJson = stepTextToJson(text, defaultId);
          sourceFormat = "STEP";
        } else if (low.endsWith(".dxf")) {
          docJson = dxfTextToJson(text, defaultId, extrudeH);
          sourceFormat = "DXF";
        } else if (low.endsWith(".svg")) {
          docJson = svgTextToJson(text, defaultId, extrudeH);
          sourceFormat = "SVG";
        } else {
          return toolErr(
            reqId,
            `Unsupported cad_path extension in WASM mode: '${args.cad_path}' (supported: .step, .stp, .dxf, .svg)`
          );
        }
      } else {
        return toolErr(
          reqId,
          "provide 'cad_path' (.step/.stp/.dxf/.svg) or 'step_text'/'dxf_text'/'svg_text'"
        );
      }

      const doc = JSON.parse(docJson);
      const buffers = compileBuffers(docJson);
      buffers.free();
      const routing = routeKernels(docJson);
      const report = inspectScene(docJson);
      const html = compileToHtml(docJson, "industrial_studio");
      const elapsedMs = Math.round((performance.now() - t0) * 1000) / 1000;

      const htmlPath =
        typeof args.output_html === "string" && args.output_html.length > 0
          ? args.output_html
          : `${sanitizeStem(doc.asset_id)}.html`;
      fs.writeFileSync(resolveSandboxedPath(htmlPath, false), html, "utf8");

      const outputJson = typeof args.output_json === "string" ? args.output_json : null;
      if (outputJson) {
        fs.writeFileSync(resolveSandboxedPath(outputJson, false), docJson, "utf8");
      }

      return toolOk(reqId, {
        status: "ok",
        source_format: sourceFormat,
        asset_id: doc.asset_id,
        output_html: htmlPath,
        output_json: outputJson,
        html_bytes: Buffer.byteLength(html, "utf8"),
        elapsed_ms: elapsedMs,
        kernel_routing: routing,
        feature_tree: doc,
        inspection: report,
      });
    }

    if (toolName === "tx") {
      const action = typeof args.action === "string" ? args.action : null;
      if (!action) {
        return toolErr(reqId, "missing required argument 'action'");
      }
      const name =
        typeof args.name === "string" && args.name.trim().length > 0 ? args.name.trim() : "default";

      if (action === "checkpoint") {
        session.checkpoints.set(name, cloneSnapshot());
        const names = [...session.checkpoints.keys()].sort();
        return toolOk(reqId, {
          status: "ok",
          action: "checkpoint",
          name,
          asset_id: session.doc.asset_id,
          ops_count: session.doc.ops.length,
          assembly_nodes: session.doc.assembly.length,
          checkpoints: names,
          undo_depth: session.undoStack.length,
        });
      }

      if (action === "rollback") {
        const snap = session.checkpoints.get(name);
        if (!snap) {
          return toolErr(reqId, `Checkpoint '${name}' not found`);
        }
        pushUndo(cloneSnapshot());
        session.scriptLines = [...snap.scriptLines];
        session.doc = structuredClone(snap.doc);
        return toolOk(reqId, {
          status: "ok",
          action: "rollback",
          name,
          asset_id: session.doc.asset_id,
          ops_count: session.doc.ops.length,
          assembly_nodes: session.doc.assembly.length,
          undo_depth: session.undoStack.length,
        });
      }

      if (action === "undo") {
        const snap = session.undoStack.pop();
        if (!snap) {
          return toolErr(reqId, "Undo stack is empty; nothing to undo");
        }
        session.scriptLines = [...snap.scriptLines];
        session.doc = structuredClone(snap.doc);
        return toolOk(reqId, {
          status: "ok",
          action: "undo",
          asset_id: session.doc.asset_id,
          ops_count: session.doc.ops.length,
          assembly_nodes: session.doc.assembly.length,
          undo_depth: session.undoStack.length,
        });
      }

      if (action === "list") {
        const names = [...session.checkpoints.keys()].sort();
        return toolOk(reqId, {
          status: "ok",
          action: "list",
          asset_id: session.doc.asset_id,
          ops_count: session.doc.ops.length,
          assembly_nodes: session.doc.assembly.length,
          checkpoints: names,
          undo_depth: session.undoStack.length,
        });
      }

      if (action === "reset") {
        session.scriptLines = [];
        session.doc = defaultAssetDoc();
        session.undoStack = [];
        session.checkpoints.clear();
        return toolOk(reqId, {
          status: "ok",
          action: "reset",
          asset_id: session.doc.asset_id,
          ops_count: 0,
          assembly_nodes: 0,
          checkpoints: [],
          undo_depth: 0,
        });
      }

      return toolErr(
        reqId,
        `Unknown tx action '${action}' (expected checkpoint, rollback, undo, list, or reset)`
      );
    }

    return {
      jsonrpc: "2.0",
      id: reqId,
      error: { code: -32602, message: `Unknown tool: ${toolName}` },
    };
  } catch (err) {
    return toolErr(reqId, err instanceof Error ? err.message : String(err));
  }
}

function handleJsonRpcLine(raw) {
  if (Buffer.byteLength(raw, "utf8") > MAX_RPC_LINE_BYTES) {
    return invalidRequest(null, `Invalid Request: line exceeds ${MAX_RPC_LINE_BYTES} byte limit`);
  }
  let req;
  try {
    req = JSON.parse(raw);
  } catch (err) {
    return {
      jsonrpc: "2.0",
      id: null,
      error: { code: -32700, message: `Parse error: ${err instanceof Error ? err.message : err}` },
    };
  }

  if (!req || typeof req !== "object" || Array.isArray(req)) {
    return invalidRequest(null, "Invalid Request: payload must be a JSON object");
  }

  const rawId = req.id;
  const respId = typeof rawId === "string" || typeof rawId === "number" ? rawId : null;

  if (req.jsonrpc !== "2.0") {
    return invalidRequest(respId, 'Invalid Request: \'jsonrpc\' must be "2.0"');
  }
  if (typeof req.method !== "string" || req.method.length === 0) {
    return invalidRequest(respId, "Invalid Request: 'method' must be a non-empty string");
  }
  if (req.method.startsWith("notifications/")) {
    return null;
  }
  if (rawId === undefined || rawId === null) {
    return null;
  }
  if (typeof rawId !== "string" && typeof rawId !== "number") {
    return invalidRequest(null, "Invalid Request: 'id' must be a string, number, or null");
  }

  const reqId = rawId;
  const params = req.params ?? null;

  if (req.method === "initialize") {
    let ver = "1.5.7";
    try {
      ver = wasmVersion();
    } catch {
      // Allow initialize even if WASM hasn't been compiled yet
    }
    return {
      jsonrpc: "2.0",
      id: reqId,
      result: {
        protocolVersion: PROTOCOL_VERSION,
        capabilities: { tools: {} },
        serverInfo: { name: SERVER_NAME, version: ver },
        instructions: SERVER_INSTRUCTIONS,
      },
    };
  }
  if (req.method === "ping") {
    return { jsonrpc: "2.0", id: reqId, result: {} };
  }
  if (req.method === "resources/list") {
    return { jsonrpc: "2.0", id: reqId, result: { resources: [] } };
  }
  if (req.method === "prompts/list") {
    return { jsonrpc: "2.0", id: reqId, result: { prompts: [] } };
  }
  if (req.method === "tools/list") {
    return { jsonrpc: "2.0", id: reqId, result: { tools: getToolsList() } };
  }
  if (req.method === "tools/call") {
    return handleToolsCall(reqId, params);
  }

  return {
    jsonrpc: "2.0",
    id: reqId,
    error: { code: -32601, message: `Method not found: ${req.method}` },
  };
}

const rl = readline.createInterface({
  input: process.stdin,
  crlfDelay: Infinity,
});

rl.on("line", (line) => {
  const trimmed = line.trim();
  if (trimmed.length === 0) {
    return;
  }
  const resp = handleJsonRpcLine(trimmed);
  if (resp !== null) {
    process.stdout.write(`${JSON.stringify(resp)}\n`);
  }
});
