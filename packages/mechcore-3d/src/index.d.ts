export type AssetDocumentInput = string | Record<string, unknown>;
export type UvMode = "none" | "box" | "cylindrical";
export type SectionAxis = "X" | "Y" | "Z";

export interface DfmReport {
  total_surface_area_cm2: number;
  min_wall_thickness_mm: number;
  median_wall_thickness_mm: number;
  thin_wall_count: number;
  overhang_face_count: number;
  overhang_area_ratio: number;
  max_overhang_angle_deg: number;
}

export interface InspectionReport {
  asset_id: string;
  checks_passed: boolean;
  global_size: [number, number, number];
  topology: Record<string, unknown>;
  physical: {
    total_mass_kg: number;
    total_volume_cm3: number;
    center_of_mass_mm: [number, number, number];
    [key: string]: unknown;
  };
  dfm: DfmReport;
  parts: Array<Record<string, unknown>>;
  bom: Array<Record<string, unknown>>;
  clearances: Array<{
    overlapping?: boolean;
    exact_collision?: boolean;
    [key: string]: unknown;
  }>;
  warnings: string[];
}

export interface CompiledBuffers {
  readonly asset_id: string;
  readonly material_preset: string;
  readonly vertex_count: number;
  readonly triangle_count: number;
  readonly static_index_count: number;
  readonly instance_count: number;
  readonly mcb_byte_length: number;
  readonly uv_channel_count: number;
  positions(): Float32Array;
  normals(): Float32Array;
  colors(): Float32Array;
  curvatures(): Float32Array;
  material_ids(): Float32Array;
  indices(): Uint32Array;
  prototype_slices(): Uint32Array;
  instance_matrices(): Float32Array;
  instance_colors(): Float32Array;
  mcb_bytes(): Uint8Array;
  free(): void;
}

export function loadWasm(): Record<string, unknown>;
export function version(): string;
export function evalMechScript(code: string): string;
export function validateSchema(jsonOrObj: AssetDocumentInput): boolean;
export function compileBuffers(jsonOrObj: AssetDocumentInput): CompiledBuffers;
export function compileAssemblyWithPose(
  jsonOrObj: AssetDocumentInput,
  joints?: Record<string, number> | string,
  explodeFactor?: number
): CompiledBuffers;
export function compileToHtml(
  jsonOrObj: AssetDocumentInput,
  lightingPreset?: string
): string;
export function compileToGlb(jsonOrObj: AssetDocumentInput): Uint8Array;
export function compileToGlbWithUv(jsonOrObj: AssetDocumentInput, uvMode?: UvMode): Uint8Array;
export function compileToStl(jsonOrObj: AssetDocumentInput): Uint8Array;
export function compileTo3mf(jsonOrObj: AssetDocumentInput): Uint8Array;
export function exportToStep(jsonOrObj: AssetDocumentInput): string;
export function compileToSvgDrawing(jsonOrObj: AssetDocumentInput): string;
export function exportToUrdf(jsonOrObj: AssetDocumentInput): string;
export function inspectScene(jsonOrObj: AssetDocumentInput): InspectionReport;
export function auditSweptCollisions(jsonOrObj: AssetDocumentInput): string[];
export function auditSweptMotion(jsonOrObj: AssetDocumentInput): {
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
  jsonOrObj: AssetDocumentInput,
  axis?: SectionAxis,
  posMm?: number,
  partId?: string
): Record<string, unknown>;
export function instantiateJig(
  jigName: string,
  params?: Record<string, unknown> | string
): string;
export function stepTextToJson(stepText: string, assetId?: string): string;
export function dxfTextToJson(
  dxfText: string,
  assetId?: string,
  extrudeHeightMm?: number
): string;
export function svgTextToJson(
  svgText: string,
  assetId?: string,
  extrudeHeightMm?: number
): string;
export function routeKernels(jsonOrObj: AssetDocumentInput): Record<string, unknown>;
