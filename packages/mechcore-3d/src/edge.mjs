/**
 * Stateless Edge / Browser / Web Worker WebAssembly entry point for MechCore-3D v1.5.7.
 *
 * Strictly ZERO `node:*` imports and ZERO WASI/filesystem dependencies.
 * Works on Cloudflare Workers, Vercel Edge, Netlify Edge, Deno, Bun, Fastly Compute,
 * and modern browsers / Web Workers.
 *
 * Example (Cloudflare Workers / Vercel Edge):
 *   import wasmModule from "mechcore-3d/mechcore.wasm";
 *   import { initEdge, evalMechScript, exportToStep } from "mechcore-3d/edge";
 *   await initEdge(wasmModule);
 *   const docJson = evalMechScript('cyl("flange", r=45, h=12)');
 *   const step = exportToStep(docJson);
 */

import initWasm, {
  audit_swept_collisions_json,
  audit_swept_motion_json,
  compile_assembly_with_pose,
  compile_json_to_3mf,
  compile_json_to_buffers,
  compile_json_to_glb,
  compile_json_to_glb_with_uv,
  compile_json_to_html,
  compile_json_to_stl,
  compile_json_to_svg_drawing,
  dxf_text_to_json,
  eval_mechscript_to_json,
  export_json_to_step,
  export_json_to_urdf,
  initSync,
  inspect_json_scene,
  instantiate_jig_json,
  mechcore_version,
  route_json_kernels_str,
  slice_section_json,
  step_text_to_json,
  svg_text_to_json,
  validate_json_schema,
} from "../pkg-edge/mechcore_wasm.js";

let initialized = false;

/**
 * Initializes the WebAssembly module once per isolate/worker.
 * Accepts a precompiled `WebAssembly.Module`, `BufferSource` (`ArrayBuffer`/`Uint8Array`),
 * `Response`, `URL`, or `string` URL. If omitted, falls back to wasm-bindgen's default fetch.
 */
export async function initEdge(wasmSource) {
  if (initialized) {
    return;
  }
  if (
    wasmSource instanceof WebAssembly.Module ||
    wasmSource instanceof ArrayBuffer ||
    ArrayBuffer.isView(wasmSource)
  ) {
    initSync({ module: wasmSource });
  } else if (wasmSource !== undefined) {
    await initWasm({ module_or_path: wasmSource });
  } else {
    await initWasm();
  }
  initialized = true;
}

function ensureReady() {
  if (!initialized) {
    throw new Error(
      "MechCore Edge WASM is not initialized. Call `await initEdge(wasmSource)` once before invoking APIs."
    );
  }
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
  ensureReady();
  return mechcore_version();
}

export function evalMechScript(code) {
  ensureReady();
  return eval_mechscript_to_json(String(code));
}

export function validateSchema(jsonOrObj) {
  ensureReady();
  return validate_json_schema(toJsonString(jsonOrObj));
}

export function compileBuffers(jsonOrObj) {
  ensureReady();
  return compile_json_to_buffers(toJsonString(jsonOrObj));
}

export function compileAssemblyWithPose(jsonOrObj, joints = {}, explodeFactor = 0.0) {
  ensureReady();
  const jointsStr = typeof joints === "string" ? joints : JSON.stringify(joints ?? {});
  return compile_assembly_with_pose(
    toJsonString(jsonOrObj),
    jointsStr,
    Number(explodeFactor) || 0.0
  );
}

export function compileToHtml(jsonOrObj, lightingPreset = "industrial_studio") {
  ensureReady();
  return compile_json_to_html(toJsonString(jsonOrObj), String(lightingPreset));
}

export function compileToGlb(jsonOrObj) {
  ensureReady();
  return compile_json_to_glb(toJsonString(jsonOrObj));
}

export function compileToGlbWithUv(jsonOrObj, uvMode = "box") {
  ensureReady();
  return compile_json_to_glb_with_uv(toJsonString(jsonOrObj), String(uvMode));
}

export function compileToStl(jsonOrObj) {
  ensureReady();
  return compile_json_to_stl(toJsonString(jsonOrObj));
}

export function compileTo3mf(jsonOrObj) {
  ensureReady();
  return compile_json_to_3mf(toJsonString(jsonOrObj));
}

export function exportToStep(jsonOrObj) {
  ensureReady();
  return export_json_to_step(toJsonString(jsonOrObj));
}

export function compileToSvgDrawing(jsonOrObj) {
  ensureReady();
  return compile_json_to_svg_drawing(toJsonString(jsonOrObj));
}

export function exportToUrdf(jsonOrObj) {
  ensureReady();
  return export_json_to_urdf(toJsonString(jsonOrObj));
}

export function inspectScene(jsonOrObj) {
  ensureReady();
  return JSON.parse(inspect_json_scene(toJsonString(jsonOrObj)));
}

export function auditSweptCollisions(jsonOrObj) {
  ensureReady();
  return JSON.parse(audit_swept_collisions_json(toJsonString(jsonOrObj)));
}

export function auditSweptMotion(jsonOrObj) {
  ensureReady();
  return JSON.parse(audit_swept_motion_json(toJsonString(jsonOrObj)));
}

export function sliceSection(jsonOrObj, axis = "Z", posMm = 0.0, partId = "") {
  ensureReady();
  return JSON.parse(
    slice_section_json(toJsonString(jsonOrObj), String(axis), Number(posMm) || 0.0, String(partId ?? ""))
  );
}

export function instantiateJig(jigName, params = {}) {
  ensureReady();
  const paramsStr = typeof params === "string" ? params : JSON.stringify(params ?? {});
  return instantiate_jig_json(String(jigName), paramsStr);
}

export function stepTextToJson(stepText, assetId = "step_part") {
  ensureReady();
  return step_text_to_json(String(stepText), String(assetId));
}

export function dxfTextToJson(dxfText, assetId = "dxf_part", extrudeHeightMm = 10.0) {
  ensureReady();
  return dxf_text_to_json(String(dxfText), String(assetId), Number(extrudeHeightMm));
}

export function svgTextToJson(svgText, assetId = "svg_part", extrudeHeightMm = 10.0) {
  ensureReady();
  return svg_text_to_json(String(svgText), String(assetId), Number(extrudeHeightMm));
}

export function routeKernels(jsonOrObj) {
  ensureReady();
  return JSON.parse(route_json_kernels_str(toJsonString(jsonOrObj)));
}
