export type JsonInput = string | Record<string, unknown>;
export type UvMode = "none" | "box" | "cylindrical";
export type SectionAxis = "X" | "Y" | "Z";

export function initEdge(
  wasmSource?: WebAssembly.Module | BufferSource | Response | URL | string
): Promise<void>;

export function version(): string;
export function evalMechScript(code: string): string;
export function validateSchema(jsonOrObj: JsonInput): boolean;
export function compileBuffers(jsonOrObj: JsonInput): unknown;
export function compileAssemblyWithPose(
  jsonOrObj: JsonInput,
  joints?: Record<string, number> | string,
  explodeFactor?: number
): unknown;
export function compileToHtml(jsonOrObj: JsonInput, lightingPreset?: string): string;
export function compileToGlb(jsonOrObj: JsonInput): Uint8Array;
export function compileToGlbWithUv(jsonOrObj: JsonInput, uvMode?: UvMode): Uint8Array;
export function compileToStl(jsonOrObj: JsonInput): Uint8Array;
export function compileTo3mf(jsonOrObj: JsonInput): Uint8Array;
export function exportToStep(jsonOrObj: JsonInput): string;
export function compileToSvgDrawing(jsonOrObj: JsonInput): string;
export function exportToUrdf(jsonOrObj: JsonInput): string;
export function inspectScene(jsonOrObj: JsonInput): Record<string, unknown>;
export function auditSweptCollisions(jsonOrObj: JsonInput): string[];
export function auditSweptMotion(jsonOrObj: JsonInput): {
  passed: boolean;
  poses_checked: number;
  violations: Array<{
    pose_label: string;
    kind: string;
    part_a: string;
    part_b: string;
    measured_mm: number;
    fix_delta_mm: [number, number, number];
  }>;
};
export function sliceSection(
  jsonOrObj: JsonInput,
  axis?: SectionAxis,
  posMm?: number,
  partId?: string
): Record<string, unknown>;
export function instantiateJig(jigName: string, params?: Record<string, unknown> | string): string;
export function stepTextToJson(stepText: string, assetId?: string): string;
export function dxfTextToJson(dxfText: string, assetId?: string, extrudeHeightMm?: number): string;
export function svgTextToJson(svgText: string, assetId?: string, extrudeHeightMm?: number): string;
export function routeKernels(jsonOrObj: JsonInput): Record<string, unknown>;
