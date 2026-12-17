import { createRequire } from "node:module";
import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);

let cachedWasm = null;

/**
 * Loads the wasm-pack nodejs target module (`../pkg/mechcore_wasm.js`).
 */
export function loadWasm() {
  if (cachedWasm) {
    return cachedWasm;
  }
  const pkgEntry = path.resolve(__dirname, "../pkg/mechcore_wasm.js");
  if (!existsSync(pkgEntry)) {
    throw new Error(
      `MechCore WASM bundle not found at '${pkgEntry}'. ` +
        "Build it first with `scripts/build_npm_wasm.sh` (Linux/macOS) or `scripts/build_npm_wasm.ps1` (Windows)."
    );
  }
  cachedWasm = require(pkgEntry);
  return cachedWasm;
}

function toJsonString(input) {
  if (typeof input === "string") {
    return input;
  }
  if (input && typeof input === "object") {
    return JSON.stringify(input);
  }
  throw new TypeError("Expected an AssetDocument JSON string or plain object.");
}

export function version() {
  return loadWasm().mechcore_version();
}

export function evalMechScript(code) {
  return loadWasm().eval_mechscript_to_json(String(code));
}

export function validateSchema(jsonOrObj) {
  return loadWasm().validate_json_schema(toJsonString(jsonOrObj));
}

export function compileBuffers(jsonOrObj) {
  return loadWasm().compile_json_to_buffers(toJsonString(jsonOrObj));
}

export function compileAssemblyWithPose(jsonOrObj, joints = {}, explodeFactor = 0.0) {
  const jointsStr = typeof joints === "string" ? joints : JSON.stringify(joints ?? {});
  return loadWasm().compile_assembly_with_pose(
    toJsonString(jsonOrObj),
    jointsStr,
    Number(explodeFactor) || 0.0
  );
}

export function compileToHtml(jsonOrObj, lightingPreset = "industrial_studio") {
  return loadWasm().compile_json_to_html(toJsonString(jsonOrObj), String(lightingPreset));
}

export function compileToGlb(jsonOrObj) {
  return loadWasm().compile_json_to_glb(toJsonString(jsonOrObj));
}

export function compileToGlbWithUv(jsonOrObj, uvMode = "box") {
  return loadWasm().compile_json_to_glb_with_uv(toJsonString(jsonOrObj), String(uvMode));
}

export function compileToStl(jsonOrObj) {
  return loadWasm().compile_json_to_stl(toJsonString(jsonOrObj));
}

export function compileTo3mf(jsonOrObj) {
  return loadWasm().compile_json_to_3mf(toJsonString(jsonOrObj));
}

export function exportToStep(jsonOrObj) {
  return loadWasm().export_json_to_step(toJsonString(jsonOrObj));
}

export function compileToSvgDrawing(jsonOrObj) {
  return loadWasm().compile_json_to_svg_drawing(toJsonString(jsonOrObj));
}

export function exportToUrdf(jsonOrObj) {
  return loadWasm().export_json_to_urdf(toJsonString(jsonOrObj));
}

export function inspectScene(jsonOrObj) {
  return JSON.parse(loadWasm().inspect_json_scene(toJsonString(jsonOrObj)));
}

export function auditSweptCollisions(jsonOrObj) {
  return JSON.parse(loadWasm().audit_swept_collisions_json(toJsonString(jsonOrObj)));
}

export function auditSweptMotion(jsonOrObj) {
  return JSON.parse(loadWasm().audit_swept_motion_json(toJsonString(jsonOrObj)));
}

export function sliceSection(jsonOrObj, axis = "Z", posMm = 0.0, partId = "") {
  return JSON.parse(loadWasm().slice_section_json(toJsonString(jsonOrObj), String(axis), Number(posMm) || 0.0, String(partId ?? "")));
}

export function instantiateJig(jigName, params = {}) {
  const paramsStr = typeof params === "string" ? params : JSON.stringify(params ?? {});
  return loadWasm().instantiate_jig_json(String(jigName), paramsStr);
}

export function stepTextToJson(stepText, assetId = "step_part") {
  return loadWasm().step_text_to_json(String(stepText), String(assetId));
}

export function dxfTextToJson(dxfText, assetId = "dxf_part", extrudeHeightMm = 10.0) {
  return loadWasm().dxf_text_to_json(String(dxfText), String(assetId), Number(extrudeHeightMm));
}

export function svgTextToJson(svgText, assetId = "svg_part", extrudeHeightMm = 10.0) {
  return loadWasm().svg_text_to_json(String(svgText), String(assetId), Number(extrudeHeightMm));
}

export function routeKernels(jsonOrObj) {
  return JSON.parse(loadWasm().route_json_kernels_str(toJsonString(jsonOrObj)));
}
