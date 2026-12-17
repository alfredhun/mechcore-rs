//! CAD interoperability exporters:
//! - Pure-Rust 3MF Core Spec 1.2.3 OPC package (`export_3mf`, Store + IEEE 802.3 CRC-32)
//! - ISO-10303-21 STEP AP214 exporter (`export_step_ap214`) with analytical B-Rep for
//!   `Box`, `Cylinder` (including `PolarHolePattern` inner loops/bores), `Cone`, and `Torus`,
//!   plus a sampled `FACETED_BREP` fallback for arbitrary meshes.

mod torus_cut;

use crate::industrial::default_color_for_material;
use crate::inspect::PartBounds;
use crate::geo_kernel::GeoMesh;
use crate::mesh::{CompiledScene, Mesh};
use crate::surface_recovery::{ortho_ref_dir, recover_for_step};
use crate::topo_lineage::{CurveParam, EdgeId, SurfaceParam, TopoMap};
use crate::schema::{AssetDocument, FeatureOp};
use glam::{Mat4, Quat, Vec3};
use std::collections::{BTreeSet, HashMap};
use std::f32::consts::TAU;
use std::fmt::Write as _;

/// Maps a 1-byte procedural `material_id` back to a human-readable material name.
fn material_name_from_id(mat_id: u8) -> &'static str {
    match mat_id {
        0 => "brushed_steel",
        1 => "car_paint_clearcoat",
        2 => "tinted_glass",
        3 => "matte_rubber",
        4 => "anodized_aluminum",
        5 => "chrome",
        6 => "dark_carbon",
        7 => "emissive_led",
        8 => "copper",
        9 => "brass",
        10 => "titanium",
        11 => "abs_plastic",
        12 => "cast_iron",
        13 => "ceramic",
        14 => "pcb_green",
        15 => "safety_yellow",
        16 => "wood_bark",
        17 => "foliage_leaf",
        18 => "pu_foam",
        _ => "brushed_steel",
    }
}

/// Escapes special XML characters in text and attribute values.
fn xml_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Standard IEEE 802.3 CRC-32 (polynomial 0xEDB88320).
fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

/// Writes an uncompressed (Method 0 Store) ZIP archive from `(path, bytes)` entries.
fn build_zip_store(entries: &[(&str, &[u8])]) -> Vec<u8> {
    struct CdRecord<'a> {
        name: &'a [u8],
        crc: u32,
        size: u32,
        local_offset: u32,
    }

    let total_payload: usize = entries.iter().map(|(n, d)| n.len() * 2 + d.len() + 96).sum();
    let mut out = Vec::with_capacity(total_payload + 64);
    let mut records = Vec::with_capacity(entries.len());

    for &(name, data) in entries {
        let name_bytes = name.as_bytes();
        let crc = crc32_ieee(data);
        let size = data.len() as u32;
        let local_offset = out.len() as u32;

        // Local File Header (PK\x03\x04)
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed: 2.0
        out.extend_from_slice(&0u16.to_le_bytes()); // general purpose flags
        out.extend_from_slice(&0u16.to_le_bytes()); // compression method: 0 (Store)
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0x0021u16.to_le_bytes()); // mod date (1980-01-01)
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes()); // compressed size
        out.extend_from_slice(&size.to_le_bytes()); // uncompressed size
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra field len
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(data);

        records.push(CdRecord {
            name: name_bytes,
            crc,
            size,
            local_offset,
        });
    }

    let cd_offset = out.len() as u32;
    for rec in &records {
        // Central Directory Header (PK\x01\x02)
        out.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version made by
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&0u16.to_le_bytes()); // compression: Store
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0x0021u16.to_le_bytes()); // mod date
        out.extend_from_slice(&rec.crc.to_le_bytes());
        out.extend_from_slice(&rec.size.to_le_bytes());
        out.extend_from_slice(&rec.size.to_le_bytes());
        out.extend_from_slice(&(rec.name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(&0u16.to_le_bytes()); // comment len
        out.extend_from_slice(&0u16.to_le_bytes()); // disk number start
        out.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        out.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        out.extend_from_slice(&rec.local_offset.to_le_bytes());
        out.extend_from_slice(rec.name);
    }
    let cd_size = (out.len() as u32).saturating_sub(cd_offset);

    // End of Central Directory Record (PK\x05\x06)
    let entry_count = records.len() as u16;
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // disk number
    out.extend_from_slice(&0u16.to_le_bytes()); // disk with CD
    out.extend_from_slice(&entry_count.to_le_bytes());
    out.extend_from_slice(&entry_count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment len

    out
}

#[inline]
fn weld_key_mm(p: [f32; 3]) -> (i64, i64, i64) {
    (
        (p[0] * 1000.0).round() as i64,
        (p[1] * 1000.0).round() as i64,
        (p[2] * 1000.0).round() as i64,
    )
}

fn write_3mf_object(
    xml: &mut String,
    object_id: usize,
    name: &str,
    pindex: usize,
    vertices: &[[f32; 3]],
    triangles: &[[usize; 3]],
) {
    let _ = writeln!(
        xml,
        "    <object id=\"{object_id}\" name=\"{}\" type=\"model\" pid=\"1\" pindex=\"{pindex}\">",
        xml_escape(name)
    );
    xml.push_str("      <mesh>\n");
    xml.push_str("        <vertices>\n");
    for v in vertices {
        let _ = writeln!(
            xml,
            "          <vertex x=\"{:.5}\" y=\"{:.5}\" z=\"{:.5}\"/>",
            v[0], v[1], v[2]
        );
    }
    xml.push_str("        </vertices>\n");
    xml.push_str("        <triangles>\n");
    for t in triangles {
        let _ = writeln!(
            xml,
            "          <triangle v1=\"{}\" v2=\"{}\" v3=\"{}\"/>",
            t[0], t[1], t[2]
        );
    }
    xml.push_str("        </triangles>\n");
    xml.push_str("      </mesh>\n");
    xml.push_str("    </object>\n");
}

fn collect_welded_slice(
    positions: &[[f32; 3]],
    indices: &[u32],
) -> (Vec<[f32; 3]>, Vec<[usize; 3]>) {
    let mut key_to_idx: HashMap<(i64, i64, i64), usize> = HashMap::new();
    let mut verts: Vec<[f32; 3]> = Vec::new();
    let mut tris: Vec<[usize; 3]> = Vec::with_capacity(indices.len() / 3);

    for tri in indices.chunks_exact(3) {
        let (Some(&p0), Some(&p1), Some(&p2)) = (
            positions.get(tri[0] as usize),
            positions.get(tri[1] as usize),
            positions.get(tri[2] as usize),
        ) else {
            continue;
        };
        if !p0.iter().all(|v| v.is_finite())
            || !p1.iter().all(|v| v.is_finite())
            || !p2.iter().all(|v| v.is_finite())
        {
            continue;
        }
        let mut get_v = |p: [f32; 3]| -> usize {
            let k = weld_key_mm(p);
            if let Some(&idx) = key_to_idx.get(&k) {
                idx
            } else {
                let idx = verts.len();
                verts.push(p);
                key_to_idx.insert(k, idx);
                idx
            }
        };
        let i0 = get_v(p0);
        let i1 = get_v(p1);
        let i2 = get_v(p2);
        if i0 != i1 && i1 != i2 && i2 != i0 {
            tris.push([i0, i1, i2]);
        }
    }

    (verts, tris)
}

/// Exports a `CompiledScene` as a valid 3MF Core Spec 1.2.3 OPC ZIP package (`.3mf`).
pub fn export_3mf(scene: &CompiledScene) -> Vec<u8> {
    let idx_len = scene.mesh.indices.len();
    let static_end = (scene.static_index_count as usize).min(idx_len);

    // Collect all material IDs referenced in the scene.
    let mut used_mats: BTreeSet<u8> = BTreeSet::new();
    let has_part_slices = !scene.parts.is_empty() && scene.parts.iter().any(|p| p.index_count > 0);
    if has_part_slices {
        for part in &scene.parts {
            let start = part.index_offset.min(static_end);
            let end = part.index_offset.saturating_add(part.index_count).min(static_end);
            if start < end {
                let mat_id = scene.mesh.indices[start..end]
                    .first()
                    .and_then(|&vi| scene.mesh.material_ids.get(vi as usize).copied())
                    .unwrap_or(0);
                used_mats.insert(mat_id);
            }
        }
    } else if static_end > 0 {
        let mat_id = scene.mesh.indices[..static_end]
            .first()
            .and_then(|&vi| scene.mesh.material_ids.get(vi as usize).copied())
            .unwrap_or(0);
        used_mats.insert(mat_id);
    }

    let inst_mat_id = scene
        .instances
        .first()
        .and_then(|inst| scene.prototype_slices.get(inst.prototype_index as usize))
        .and_then(|sl| scene.mesh.material_ids.get(sl.vertex_offset as usize).copied())
        .unwrap_or(17);
    if !scene.instances.is_empty() {
        used_mats.insert(inst_mat_id);
    }
    if used_mats.is_empty() {
        used_mats.insert(0);
    }

    let mut mat_to_pindex: HashMap<u8, usize> = HashMap::new();
    let mut model_xml = String::with_capacity(16384);
    model_xml.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    model_xml.push_str(
        "<model unit=\"millimeter\" xml:lang=\"en-US\" xmlns=\"http://schemas.microsoft.com/3dmanufacturing/core/2015/02\">\n",
    );
    model_xml.push_str("  <metadata name=\"Application\">MechCore-RS v1.5.7</metadata>\n");
    let _ = writeln!(
        model_xml,
        "  <metadata name=\"Title\">{}</metadata>",
        xml_escape(&scene.asset_id)
    );
    model_xml.push_str("  <resources>\n");
    model_xml.push_str("    <basematerials id=\"1\">\n");
    for (pidx, &mat_id) in used_mats.iter().enumerate() {
        mat_to_pindex.insert(mat_id, pidx);
        let name = material_name_from_id(mat_id);
        let [r, g, b] = default_color_for_material(mat_id);
        let _ = writeln!(
            model_xml,
            "      <base name=\"{}\" displaycolor=\"#{:02X}{:02X}{:02X}\"/>",
            xml_escape(name),
            r,
            g,
            b
        );
    }
    model_xml.push_str("    </basematerials>\n");

    let mut next_object_id = 2usize;
    let mut build_ids: Vec<usize> = Vec::new();

    if has_part_slices {
        for part in &scene.parts {
            let start = part.index_offset.min(static_end);
            let end = part.index_offset.saturating_add(part.index_count).min(static_end);
            if start >= end {
                continue;
            }
            let slice = &scene.mesh.indices[start..end];
            let (verts, tris) = collect_welded_slice(&scene.mesh.positions, slice);
            if tris.is_empty() {
                continue;
            }
            let mat_id = slice
                .first()
                .and_then(|&vi| scene.mesh.material_ids.get(vi as usize).copied())
                .unwrap_or(0);
            let pindex = *mat_to_pindex.get(&mat_id).unwrap_or(&0);
            let oid = next_object_id;
            next_object_id += 1;
            write_3mf_object(&mut model_xml, oid, &part.id, pindex, &verts, &tris);
            build_ids.push(oid);
        }
    } else if static_end > 0 {
        let slice = &scene.mesh.indices[..static_end];
        let (verts, tris) = collect_welded_slice(&scene.mesh.positions, slice);
        if !tris.is_empty() {
            let mat_id = slice
                .first()
                .and_then(|&vi| scene.mesh.material_ids.get(vi as usize).copied())
                .unwrap_or(0);
            let pindex = *mat_to_pindex.get(&mat_id).unwrap_or(&0);
            let oid = next_object_id;
            next_object_id += 1;
            write_3mf_object(&mut model_xml, oid, &scene.asset_id, pindex, &verts, &tris);
            build_ids.push(oid);
        }
    }

    // Expand GPU instances into a dedicated model object if present.
    if !scene.instances.is_empty() {
        let mut inst_verts: Vec<[f32; 3]> = Vec::new();
        let mut inst_tris: Vec<[usize; 3]> = Vec::new();

        for inst in &scene.instances {
            let Some(slice) = scene.prototype_slices.get(inst.prototype_index as usize) else {
                continue;
            };
            let raw_q = Quat::from_xyzw(
                inst.rotation[0],
                inst.rotation[1],
                inst.rotation[2],
                inst.rotation[3],
            );
            let q = if raw_q.is_finite() && raw_q.length_squared() > 1e-8 {
                raw_q.normalize()
            } else {
                Quat::IDENTITY
            };
            let mat = Mat4::from_scale_rotation_translation(
                Vec3::from_array(inst.scale),
                q,
                Vec3::from_array(inst.position),
            );
            let flip_winding = inst.scale[0] * inst.scale[1] * inst.scale[2] < 0.0;
            let i_start = (slice.index_offset as usize).min(idx_len);
            let i_end = i_start.saturating_add(slice.index_count as usize).min(idx_len);

            let mut local_map: HashMap<u32, usize> = HashMap::new();
            for tri in scene.mesh.indices[i_start..i_end].chunks_exact(3) {
                let mut mapped = [0usize; 3];
                let mut valid = true;
                for (slot, &vi) in tri.iter().enumerate() {
                    if let Some(&idx) = local_map.get(&vi) {
                        mapped[slot] = idx;
                    } else if let Some(&raw_p) = scene.mesh.positions.get(vi as usize) {
                        let p = mat.transform_point3(Vec3::from_array(raw_p));
                        if !p.is_finite() {
                            valid = false;
                            break;
                        }
                        let idx = inst_verts.len();
                        inst_verts.push(p.to_array());
                        local_map.insert(vi, idx);
                        mapped[slot] = idx;
                    } else {
                        valid = false;
                        break;
                    }
                }
                if valid && mapped[0] != mapped[1] && mapped[1] != mapped[2] && mapped[2] != mapped[0] {
                    if flip_winding {
                        inst_tris.push([mapped[0], mapped[2], mapped[1]]);
                    } else {
                        inst_tris.push(mapped);
                    }
                }
            }
        }

        if !inst_tris.is_empty() {
            let pindex = *mat_to_pindex.get(&inst_mat_id).unwrap_or(&0);
            let oid = next_object_id;
            let inst_name = format!("{}_instances", scene.asset_id);
            write_3mf_object(&mut model_xml, oid, &inst_name, pindex, &inst_verts, &inst_tris);
            build_ids.push(oid);
        }
    }

    model_xml.push_str("  </resources>\n");
    model_xml.push_str("  <build>\n");
    for oid in build_ids {
        let _ = writeln!(model_xml, "    <item objectid=\"{oid}\"/>");
    }
    model_xml.push_str("  </build>\n");
    model_xml.push_str("</model>\n");

    let content_types = concat!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n",
        "<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">\n",
        "  <Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>\n",
        "  <Default Extension=\"model\" ContentType=\"application/vnd.ms-package.3dmanufacturing-3dmodel+xml\"/>\n",
        "</Types>\n"
    );

    let rels = concat!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n",
        "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\n",
        "  <Relationship Target=\"/3D/3dmodel.model\" Id=\"rel0\" Type=\"http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel\"/>\n",
        "</Relationships>\n"
    );

    build_zip_store(&[
        ("[Content_Types].xml", content_types.as_bytes()),
        ("_rels/.rels", rels.as_bytes()),
        ("3D/3dmodel.model", model_xml.as_bytes()),
    ])
}

// ---------------------------------------------------------------------------
// ISO-10303-21 STEP AP214 Analytical + Faceted B-Rep Exporter
// ---------------------------------------------------------------------------

fn step_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        if ch == '\'' {
            out.push_str("''");
        } else if ch.is_ascii() && !ch.is_ascii_control() {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    out
}

#[inline]
fn fmt_f(v: f32) -> String {
    let clean = if v.abs() < 1e-7 || !v.is_finite() { 0.0 } else { v };
    format!("{:.6}", clean)
}

#[inline]
fn fmt_id_list(ids: &[usize]) -> String {
    let mut s = String::new();
    for (i, id) in ids.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "#{id}");
    }
    s
}

struct StepWriter {
    next_id: usize,
    body: String,
}

impl StepWriter {
    fn new() -> Self {
        Self {
            next_id: 1,
            body: String::with_capacity(32768),
        }
    }

    fn emit(&mut self, expr: &str) -> usize {
        let id = self.next_id;
        self.next_id += 1;
        let _ = writeln!(self.body, "#{id} = {expr};");
        id
    }

    fn point(&mut self, p: [f32; 3]) -> usize {
        self.emit(&format!(
            "CARTESIAN_POINT('',({},{},{}))",
            fmt_f(p[0]),
            fmt_f(p[1]),
            fmt_f(p[2])
        ))
    }

    fn direction(&mut self, d: [f32; 3]) -> usize {
        let v = Vec3::from_array(d).normalize_or_zero();
        let arr = if v.length_squared() < 1e-10 {
            [0.0, 0.0, 1.0]
        } else {
            v.to_array()
        };
        self.emit(&format!(
            "DIRECTION('',({},{},{}))",
            fmt_f(arr[0]),
            fmt_f(arr[1]),
            fmt_f(arr[2])
        ))
    }

    fn axis2(&mut self, origin: [f32; 3], axis: [f32; 3], ref_dir: [f32; 3]) -> usize {
        let p = self.point(origin);
        let a = self.direction(axis);
        let r = self.direction(ref_dir);
        self.emit(&format!("AXIS2_PLACEMENT_3D('',#{p},#{a},#{r})"))
    }

    fn vertex(&mut self, p: [f32; 3]) -> usize {
        let pt = self.point(p);
        self.emit(&format!("VERTEX_POINT('',#{pt})"))
    }

    fn line_edge(&mut self, v_start: usize, v_end: usize, p_start: [f32; 3], p_end: [f32; 3]) -> usize {
        let dir = Vec3::from_array(p_end) - Vec3::from_array(p_start);
        let pt = self.point(p_start);
        let d_id = self.direction(dir.to_array());
        let vec_id = self.emit(&format!("VECTOR('',#{d_id},1.)"));
        let line_id = self.emit(&format!("LINE('',#{pt},#{vec_id})"));
        self.emit(&format!("EDGE_CURVE('',#{v_start},#{v_end},#{line_id},.T.)"))
    }

    fn circle_edge(&mut self, center: [f32; 3], radius: f32, axis: [f32; 3], ref_dir: [f32; 3]) -> usize {
        let ax = self.axis2(center, axis, ref_dir);
        let circ = self.emit(&format!("CIRCLE('',#{ax},{})", fmt_f(radius)));
        let r_vec = Vec3::from_array(ref_dir).normalize_or_zero();
        let seam_pt = [
            center[0] + r_vec.x * radius,
            center[1] + r_vec.y * radius,
            center[2] + r_vec.z * radius,
        ];
        let v_seam = self.vertex(seam_pt);
        self.emit(&format!("EDGE_CURVE('',#{v_seam},#{v_seam},#{circ},.T.)"))
    }

    fn oriented_edge(&mut self, edge: usize, sense: bool) -> usize {
        let flag = if sense { ".T." } else { ".F." };
        self.emit(&format!("ORIENTED_EDGE('',*,*,#{edge},{flag})"))
    }

    fn edge_loop(&mut self, oriented_edges: &[usize]) -> usize {
        self.emit(&format!("EDGE_LOOP('',({}))", fmt_id_list(oriented_edges)))
    }

    fn face_outer_bound(&mut self, loop_id: usize, sense: bool) -> usize {
        let flag = if sense { ".T." } else { ".F." };
        self.emit(&format!("FACE_OUTER_BOUND('',#{loop_id},{flag})"))
    }

    fn face_bound(&mut self, loop_id: usize, sense: bool) -> usize {
        let flag = if sense { ".T." } else { ".F." };
        self.emit(&format!("FACE_BOUND('',#{loop_id},{flag})"))
    }

    fn plane(&mut self, origin: [f32; 3], normal: [f32; 3], ref_dir: [f32; 3]) -> usize {
        let ax = self.axis2(origin, normal, ref_dir);
        self.emit(&format!("PLANE('',#{ax})"))
    }

    fn advanced_face(&mut self, bounds: &[usize], surface: usize, same_sense: bool) -> usize {
        let flag = if same_sense { ".T." } else { ".F." };
        self.emit(&format!(
            "ADVANCED_FACE('',({}),#{surface},{flag})",
            fmt_id_list(bounds)
        ))
    }

    fn emit_analytical_box(&mut self, name: &str, min: [f32; 3], max: [f32; 3], holes: &[Bore]) -> usize {
        let [x0, y0, z0] = min;
        let [x1, y1, z1] = max;
        let pts = [
            [x0, y0, z0], // 0
            [x1, y0, z0], // 1
            [x1, y1, z0], // 2
            [x0, y1, z0], // 3
            [x0, y0, z1], // 4
            [x1, y0, z1], // 5
            [x1, y1, z1], // 6
            [x0, y1, z1], // 7
        ];
        let mut v = [0usize; 8];
        for i in 0..8 {
            v[i] = self.vertex(pts[i]);
        }

        // 12 edges
        let e_pairs: [(usize, usize); 12] = [
            (0, 1), (1, 2), (2, 3), (3, 0), // bottom 0..3
            (4, 5), (5, 6), (6, 7), (7, 4), // top 4..7
            (0, 4), (1, 5), (2, 6), (3, 7), // vertical 8..11
        ];
        let mut e = [0usize; 12];
        for (idx, &(a, b)) in e_pairs.iter().enumerate() {
            e[idx] = self.line_edge(v[a], v[b], pts[a], pts[b]);
        }

        // 6 planar faces with outward normals and CCW loops
        let face_specs: [([f32; 3], [f32; 3], [f32; 3], [(usize, bool); 4]); 6] = [
            // Bottom (-Z)
            (pts[0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [(3, false), (2, false), (1, false), (0, false)]),
            // Top (+Z)
            (pts[4], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [(4, true), (5, true), (6, true), (7, true)]),
            // Front (-Y)
            (pts[0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [(0, true), (9, true), (4, false), (8, false)]),
            // Right (+X)
            (pts[1], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [(1, true), (10, true), (5, false), (9, false)]),
            // Back (+Y)
            (pts[2], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [(2, true), (11, true), (6, false), (10, false)]),
            // Left (-X)
            (pts[3], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [(3, true), (8, true), (7, false), (11, false)]),
        ];

        let mut faces = Vec::with_capacity(6 + holes.len() * 2);
        let mut caps = [Vec::new(), Vec::new()];
        for h in holes {
            let mut wall = Vec::with_capacity(2);
            for (i, z) in [h.lo, h.hi].into_iter().enumerate() {
                let c = [h.x, h.y, z];
                let edge = self.circle_edge(c, h.radius, [0., 0., 1.], [1., 0., 0.]);
                let wall_use = self.oriented_edge(edge, i == 1);
                let lp = self.edge_loop(&[wall_use]);
                wall.push(if i == 0 { self.face_outer_bound(lp, true) } else { self.face_bound(lp, true) });
                let cap_use = self.oriented_edge(edge, i == 0);
                let cap_lp = self.edge_loop(&[cap_use]);
                if z == [z0, z1][i] {
                    caps[i].push(self.face_bound(cap_lp, true));
                } else {
                    // The blind floor faces the opening, unlike the outer cap.
                    let b = self.face_outer_bound(cap_lp, true);
                    let n = if i == 0 { 1. } else { -1. };
                    let pl = self.plane(c, [0., 0., n], [1., 0., 0.]);
                    faces.push(self.advanced_face(&[b], pl, true));
                }
            }
            let ax = self.axis2([h.x,h.y,h.lo], [0.,0.,1.], [1.,0.,0.]);
            let surf = self.emit(&format!("CYLINDRICAL_SURFACE('',#{ax},{})", fmt_f(h.radius)));
            faces.push(self.advanced_face(&wall, surf, false));
        }
        for (side, (orig, norm, ref_d, loop_spec)) in face_specs.into_iter().enumerate() {
            let mut oe = Vec::with_capacity(4);
            for (ei, sense) in loop_spec {
                oe.push(self.oriented_edge(e[ei], sense));
            }
            let lp = self.edge_loop(&oe);
            let bnd = self.face_outer_bound(lp, true);
            let pln = self.plane(orig, norm, ref_d);
            let mut bounds = vec![bnd];
            if side < 2 {
                bounds.append(&mut caps[side]);
            }
            faces.push(self.advanced_face(&bounds, pln, true));
        }

        let shell = self.emit(&format!("CLOSED_SHELL('',({}))", fmt_id_list(&faces)));
        self.emit(&format!(
            "MANIFOLD_SOLID_BREP('{}',#{shell})",
            step_escape(name)
        ))
    }

    fn emit_analytical_cylinder(
        &mut self,
        name: &str,
        center: [f32; 3],
        radius: f32,
        height: f32,
        holes: Option<&PolarHoleSpec>,
    ) -> usize {
        let z0 = center[2] - height * 0.5;
        let z1 = center[2] + height * 0.5;
        let bot_c = [center[0], center[1], z0];
        let top_c = [center[0], center[1], z1];

        let cyl_ax = self.axis2(bot_c, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
        let cyl_surf = self.emit(&format!("CYLINDRICAL_SURFACE('',#{cyl_ax},{})", fmt_f(radius)));

        let bot_edge = self.circle_edge(bot_c, radius, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
        let top_edge = self.circle_edge(top_c, radius, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);

        let cyl_oe_bot = self.oriented_edge(bot_edge, true);
        let cyl_lp_bot = self.edge_loop(&[cyl_oe_bot]);
        let cyl_bnd_bot = self.face_outer_bound(cyl_lp_bot, true);

        let cyl_oe_top = self.oriented_edge(top_edge, false);
        let cyl_lp_top = self.edge_loop(&[cyl_oe_top]);
        let cyl_bnd_top = self.face_bound(cyl_lp_top, true);

        let mut faces = Vec::new();
        faces.push(self.advanced_face(&[cyl_bnd_bot, cyl_bnd_top], cyl_surf, true));

        // Top & bottom cap outer bounds
        let top_oe = self.oriented_edge(top_edge, true);
        let top_lp = self.edge_loop(&[top_oe]);
        let mut top_bounds = vec![self.face_outer_bound(top_lp, true)];

        let bot_oe = self.oriented_edge(bot_edge, false);
        let bot_lp = self.edge_loop(&[bot_oe]);
        let mut bot_bounds = vec![self.face_outer_bound(bot_lp, true)];

        // Optional PolarHolePattern inner loops + cylindrical bores
        if let Some(hp) = holes {
            let mut bore_specs: Vec<([f32; 2], f32)> = Vec::new();
            for k in 0..hp.count {
                let theta = TAU * (k as f32) / (hp.count.max(1) as f32);
                let hx = center[0] + hp.bolt_circle_radius * theta.cos();
                let hy = center[1] + hp.bolt_circle_radius * theta.sin();
                if hp.hole_radius > 1e-4 {
                    bore_specs.push(([hx, hy], hp.hole_radius));
                }
            }
            if let Some(cbr) = hp.center_bore_radius {
                if cbr > 1e-4 {
                    bore_specs.push(([center[0], center[1]], cbr));
                }
            }

            for ([hx, hy], hr) in bore_specs {
                let hb = [hx, hy, z0];
                let ht = [hx, hy, z1];
                let h_ax = self.axis2(hb, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
                let h_surf = self.emit(&format!("CYLINDRICAL_SURFACE('',#{h_ax},{})", fmt_f(hr)));
                let h_bot_edge = self.circle_edge(hb, hr, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
                let h_top_edge = self.circle_edge(ht, hr, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);

                // Inner loops on top and bottom caps
                let ht_oe = self.oriented_edge(h_top_edge, false);
                let ht_lp = self.edge_loop(&[ht_oe]);
                top_bounds.push(self.face_bound(ht_lp, true));

                let hb_oe = self.oriented_edge(h_bot_edge, true);
                let hb_lp = self.edge_loop(&[hb_oe]);
                bot_bounds.push(self.face_bound(hb_lp, true));

                // Inward-facing cylindrical bore wall (same_sense = .F.)
                let w_bot_oe = self.oriented_edge(h_bot_edge, false);
                let w_bot_lp = self.edge_loop(&[w_bot_oe]);
                let w_bot_bnd = self.face_outer_bound(w_bot_lp, true);

                let w_top_oe = self.oriented_edge(h_top_edge, true);
                let w_top_lp = self.edge_loop(&[w_top_oe]);
                let w_top_bnd = self.face_bound(w_top_lp, true);

                faces.push(self.advanced_face(&[w_bot_bnd, w_top_bnd], h_surf, false));
            }
        }

        let top_plane = self.plane(top_c, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
        faces.push(self.advanced_face(&top_bounds, top_plane, true));

        let bot_plane = self.plane(bot_c, [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]);
        faces.push(self.advanced_face(&bot_bounds, bot_plane, true));

        let shell = self.emit(&format!("CLOSED_SHELL('',({}))", fmt_id_list(&faces)));
        self.emit(&format!(
            "MANIFOLD_SOLID_BREP('{}',#{shell})",
            step_escape(name)
        ))
    }

    fn emit_analytical_cone(
        &mut self,
        name: &str,
        center: [f32; 3],
        bottom_radius: f32,
        top_radius: f32,
        height: f32,
    ) -> usize {
        if (bottom_radius - top_radius).abs() < 1e-5 {
            return self.emit_analytical_cylinder(name, center, bottom_radius.max(1e-4), height, None);
        }

        let z0 = center[2] - height * 0.5;
        let z1 = center[2] + height * 0.5;
        let bot_c = [center[0], center[1], z0];
        let top_c = [center[0], center[1], z1];
        let h = height.max(1e-5);

        let (cone_ax, base_r, semi_angle) = if bottom_radius > top_radius {
            let ax = self.axis2(top_c, [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]);
            let ang = ((bottom_radius - top_radius) / h).atan();
            (ax, top_radius.max(0.0), ang)
        } else {
            let ax = self.axis2(bot_c, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
            let ang = ((top_radius - bottom_radius) / h).atan();
            (ax, bottom_radius.max(0.0), ang)
        };

        let cone_surf = self.emit(&format!(
            "CONICAL_SURFACE('',#{cone_ax},{},{})",
            fmt_f(base_r),
            fmt_f(semi_angle)
        ));

        let mut cone_bounds = Vec::new();
        let mut faces = Vec::new();

        if bottom_radius > 1e-5 {
            let bot_edge = self.circle_edge(bot_c, bottom_radius, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
            let c_oe = self.oriented_edge(bot_edge, true);
            let c_lp = self.edge_loop(&[c_oe]);
            cone_bounds.push(self.face_outer_bound(c_lp, true));

            let cap_oe = self.oriented_edge(bot_edge, false);
            let cap_lp = self.edge_loop(&[cap_oe]);
            let cap_bnd = self.face_outer_bound(cap_lp, true);
            let bot_pln = self.plane(bot_c, [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]);
            faces.push(self.advanced_face(&[cap_bnd], bot_pln, true));
        }

        if top_radius > 1e-5 {
            let top_edge = self.circle_edge(top_c, top_radius, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
            let c_oe = self.oriented_edge(top_edge, false);
            let c_lp = self.edge_loop(&[c_oe]);
            if cone_bounds.is_empty() {
                cone_bounds.push(self.face_outer_bound(c_lp, true));
            } else {
                cone_bounds.push(self.face_bound(c_lp, true));
            }

            let cap_oe = self.oriented_edge(top_edge, true);
            let cap_lp = self.edge_loop(&[cap_oe]);
            let cap_bnd = self.face_outer_bound(cap_lp, true);
            let top_pln = self.plane(top_c, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
            faces.push(self.advanced_face(&[cap_bnd], top_pln, true));
        }

        faces.insert(0, self.advanced_face(&cone_bounds, cone_surf, true));

        let shell = self.emit(&format!("CLOSED_SHELL('',({}))", fmt_id_list(&faces)));
        self.emit(&format!(
            "MANIFOLD_SOLID_BREP('{}',#{shell})",
            step_escape(name)
        ))
    }

    fn point_f64(&mut self, p: [f64; 3]) -> usize {
        self.point([p[0] as f32, p[1] as f32, p[2] as f32])
    }

    fn axis2_f64(&mut self, origin: [f64; 3], axis: [f64; 3], ref_dir: [f64; 3]) -> usize {
        self.axis2(
            [origin[0] as f32, origin[1] as f32, origin[2] as f32],
            [axis[0] as f32, axis[1] as f32, axis[2] as f32],
            [ref_dir[0] as f32, ref_dir[1] as f32, ref_dir[2] as f32],
        )
    }

    fn emit_curve_edge(
        &mut self,
        curve: &CurveParam,
        vertex_cache: &mut HashMap<[i64; 3], usize>,
    ) -> Option<usize> {
        let mut get_vertex = |w: &mut Self, p: [f64; 3]| -> usize {
            let key = [
                (p[0] * 1e5).round() as i64,
                (p[1] * 1e5).round() as i64,
                (p[2] * 1e5).round() as i64,
            ];
            *vertex_cache.entry(key).or_insert_with(|| w.vertex([p[0] as f32, p[1] as f32, p[2] as f32]))
        };
        match curve {
            CurveParam::Line { start, end, dir } => {
                let v0 = get_vertex(self, *start);
                let v1 = get_vertex(self, *end);
                let p0 = self.point_f64(*start);
                let d = self.direction([dir[0] as f32, dir[1] as f32, dir[2] as f32]);
                let vec = self.emit(&format!("VECTOR('',#{d},1.0)"));
                let line = self.emit(&format!("LINE('',#{p0},#{vec})"));
                Some(self.emit(&format!("EDGE_CURVE('',#{v0},#{v1},#{line},.T.)")))
            }
            CurveParam::Circle {
                center,
                axis,
                ref_dir,
                radius,
                closed,
                start,
                end,
            } => {
                let ax = self.axis2_f64(*center, *axis, *ref_dir);
                let circ = self.emit(&format!("CIRCLE('',#{ax},{})", fmt_f(*radius as f32)));
                let v0 = get_vertex(self, *start);
                let v1 = if *closed { v0 } else { get_vertex(self, *end) };
                Some(self.emit(&format!("EDGE_CURVE('',#{v0},#{v1},#{circ},.T.)")))
            }
            CurveParam::Polyline { points, closed } => {
                if points.len() < 2 {
                    return None;
                }
                let mut pt_ids = Vec::with_capacity(points.len());
                for &p in points {
                    pt_ids.push(self.point_f64(p));
                }
                let poly = self.emit(&format!("POLYLINE('',({}))", fmt_id_list(&pt_ids)));
                let v0 = get_vertex(self, points[0]);
                let v1 = if *closed {
                    v0
                } else {
                    get_vertex(self, *points.last().unwrap())
                };
                Some(self.emit(&format!("EDGE_CURVE('',#{v0},#{v1},#{poly},.T.)")))
            }
        }
    }

    /// Emits a valid ISO 10303-21 `MANIFOLD_SOLID_BREP` from a recovered analytical `TopoMap`.
    /// Supports `PLANE`, `CYLINDRICAL_SURFACE`, `CONICAL_SURFACE`, `SPHERICAL_SURFACE`,
    /// and `TOROIDAL_SURFACE` with `LINE` / `CIRCLE` / `POLYLINE` `EDGE_CURVE` bounds.
    /// Returns `None` if any face is `Freeform` or lacks valid closed bounds.
    fn emit_recovered_analytical_brep(&mut self, name: &str, topo: &TopoMap) -> Option<usize> {
        if topo.faces.is_empty() || topo.faces.iter().any(|f| !f.surface.is_analytical()) {
            return None;
        }

        // Check the entire incidence graph before writing any STEP entity.
        // A missing bound must not leave orphan entities in the fallback.
        for e in &topo.edges {
            let (a, Some(b)) = e.adjacent_faces else { return None };
            // A spatial polyline is not a valid analytic trim on a curved
            // support. Preserve the sampled geometry instead of inventing a
            // conic intersection (e.g. an offset bore crossing a torus).
            if matches!(e.curve, CurveParam::Polyline { .. })
                && [a,b].iter().any(|&id| !matches!(topo.find_face(id).map(|f| &f.surface), Some(SurfaceParam::Plane { .. })))
            { return None; }
        }
        let mut uses = HashMap::with_capacity(topo.edges.len());
        for f in &topo.faces {
            if f.loops.is_empty() && !matches!(f.surface, SurfaceParam::Sphere { .. } | SurfaceParam::Torus { .. }) {
                return None;
            }
            for lp in &f.loops {
                if lp.is_empty() { return None; }
                for &(eid, forward) in lp {
                    let entry = uses.entry(eid).or_insert([0usize;2]);
                    entry[forward as usize] += 1;
                }
            }
        }
        if uses.len() != topo.edges.len() || topo.edges.iter().any(|e| uses.get(&e.id) != Some(&[1,1])) {
            return None;
        }
        let mut vertex_cache: HashMap<[i64; 3], usize> = HashMap::new();
        let mut edge_step_ids: HashMap<EdgeId, usize> = HashMap::with_capacity(topo.edges.len());
        for edge in &topo.edges {
            let sid = self.emit_curve_edge(&edge.curve, &mut vertex_cache)?;
            edge_step_ids.insert(edge.id, sid);
        }

        let mut face_ids = Vec::with_capacity(topo.faces.len());
        for face in &topo.faces {
            let (surf_id, same_sense) = match &face.surface {
                SurfaceParam::Plane {
                    origin,
                    normal,
                    ref_dir,
                } => {
                    let ax = self.axis2_f64(*origin, *normal, *ref_dir);
                    (self.emit(&format!("PLANE('',#{ax})")), true)
                }
                SurfaceParam::Cylinder {
                    origin,
                    axis,
                    radius,
                    outward,
                } => {
                    let ref_d = ortho_ref_dir(glam::DVec3::from_array(*axis)).to_array();
                    let ax = self.axis2_f64(*origin, *axis, ref_d);
                    (
                        self.emit(&format!("CYLINDRICAL_SURFACE('',#{ax},{})", fmt_f(*radius as f32))),
                        *outward,
                    )
                }
                SurfaceParam::Cone {
                    origin,
                    axis,
                    base_radius,
                    semi_angle_rad,
                    outward,
                } => {
                    let ref_d = ortho_ref_dir(glam::DVec3::from_array(*axis)).to_array();
                    let ax = self.axis2_f64(*origin, *axis, ref_d);
                    (
                        self.emit(&format!(
                            "CONICAL_SURFACE('',#{ax},{},{})",
                            fmt_f(*base_radius as f32),
                            fmt_f(*semi_angle_rad as f32)
                        )),
                        *outward,
                    )
                }
                SurfaceParam::Sphere {
                    center,
                    radius,
                    outward,
                } => {
                    let ax = self.axis2_f64(*center, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
                    (
                        self.emit(&format!("SPHERICAL_SURFACE('',#{ax},{})", fmt_f(*radius as f32))),
                        *outward,
                    )
                }
                SurfaceParam::Torus {
                    center,
                    axis,
                    major_radius,
                    minor_radius,
                    outward,
                } => {
                    let ref_d = ortho_ref_dir(glam::DVec3::from_array(*axis)).to_array();
                    let ax = self.axis2_f64(*center, *axis, ref_d);
                    (
                        self.emit(&format!(
                            "TOROIDAL_SURFACE('',#{ax},{},{})",
                            fmt_f(*major_radius as f32),
                            fmt_f(*minor_radius as f32)
                        )),
                        *outward,
                    )
                }
                SurfaceParam::Freeform => return None,
            };

            let mut bounds = Vec::new();
            for (loop_idx, lp) in face.loops.iter().enumerate() {
                if lp.is_empty() {
                    continue;
                }
                let mut oes = Vec::with_capacity(lp.len());
                for &(eid, sense) in lp {
                    let ec = *edge_step_ids.get(&eid)?;
                    oes.push(self.oriented_edge(ec, sense));
                }
                let eloop = self.edge_loop(&oes);
                if loop_idx == 0 {
                    bounds.push(self.face_outer_bound(eloop, true));
                } else {
                    bounds.push(self.face_bound(eloop, true));
                }
            }

            // Closed periodic surfaces (full sphere / full torus) have 0 inter-face boundaries;
            // split cleanly into 2 analytic ADVANCED_FACE halves sharing closed CIRCLE edges with
            // opposite orientations so CLOSED_SHELL satisfies strict OpenCASCADE BRepCheck_Analyzer.
            if bounds.is_empty() {
                match &face.surface {
                    SurfaceParam::Sphere { center, radius, .. } => {
                        let e_eq = self.circle_edge(
                            [center[0] as f32, center[1] as f32, center[2] as f32],
                            *radius as f32,
                            [0.0, 0.0, 1.0],
                            [1.0, 0.0, 0.0],
                        );
                        let oe_n = self.oriented_edge(e_eq, true);
                        let eloop_n = self.edge_loop(&[oe_n]);
                        let fb_n = self.face_outer_bound(eloop_n, true);
                        face_ids.push(self.advanced_face(&[fb_n], surf_id, same_sense));

                        let oe_s = self.oriented_edge(e_eq, false);
                        let eloop_s = self.edge_loop(&[oe_s]);
                        let fb_s = self.face_outer_bound(eloop_s, true);
                        face_ids.push(self.advanced_face(&[fb_s], surf_id, same_sense));
                        continue;
                    }
                    SurfaceParam::Torus {
                        center,
                        axis,
                        major_radius,
                        minor_radius,
                        ..
                    } => {
                        let ax_v = glam::DVec3::from_array(*axis).normalize_or_zero();
                        let ref_v = ortho_ref_dir(ax_v);
                        let c_v = glam::DVec3::from_array(*center);
                        let tangent = ax_v.cross(ref_v).normalize_or_zero();

                        // Meridian circle C0 at u = 0 (+ref_v * R), normal = +tangent (v decreasing)
                        let c0 = c_v + ref_v * *major_radius;
                        let e_c0 = self.circle_edge(
                            [c0.x as f32, c0.y as f32, c0.z as f32],
                            *minor_radius as f32,
                            [tangent.x as f32, tangent.y as f32, tangent.z as f32],
                            [ref_v.x as f32, ref_v.y as f32, ref_v.z as f32],
                        );
                        // Meridian circle C1 at u = pi (-ref_v * R), normal = +tangent, ref = -ref_v (v increasing)
                        let c1 = c_v - ref_v * *major_radius;
                        let e_c1 = self.circle_edge(
                            [c1.x as f32, c1.y as f32, c1.z as f32],
                            *minor_radius as f32,
                            [tangent.x as f32, tangent.y as f32, tangent.z as f32],
                            [-ref_v.x as f32, -ref_v.y as f32, -ref_v.z as f32],
                        );

                        // Half-torus A (u in [0, pi]): C0 (+) and C1 (+)
                        let oe_a0 = self.oriented_edge(e_c0, true);
                        let oe_a1 = self.oriented_edge(e_c1, true);
                        let l_a0 = self.edge_loop(&[oe_a0]);
                        let l_a1 = self.edge_loop(&[oe_a1]);
                        let b_a0 = self.face_outer_bound(l_a0, true);
                        let b_a1 = self.face_bound(l_a1, true);
                        face_ids.push(self.advanced_face(&[b_a0, b_a1], surf_id, same_sense));

                        // Half-torus B (u in [pi, 2*pi]): C1 (-) and C0 (-)
                        let oe_b0 = self.oriented_edge(e_c1, false);
                        let oe_b1 = self.oriented_edge(e_c0, false);
                        let l_b0 = self.edge_loop(&[oe_b0]);
                        let l_b1 = self.edge_loop(&[oe_b1]);
                        let b_b0 = self.face_outer_bound(l_b0, true);
                        let b_b1 = self.face_bound(l_b1, true);
                        face_ids.push(self.advanced_face(&[b_b0, b_b1], surf_id, same_sense));
                        continue;
                    }
                    _ => return None,
                }
            }

            face_ids.push(self.advanced_face(&bounds, surf_id, same_sense));
        }

        let shell = self.emit(&format!("CLOSED_SHELL('',({}))", fmt_id_list(&face_ids)));
        Some(self.emit(&format!(
            "MANIFOLD_SOLID_BREP('{}',#{shell})",
            step_escape(name)
        )))
    }

    fn emit_faceted_brep(
        &mut self,
        name: &str,
        positions: &[[f32; 3]],
        indices: &[u32],
    ) -> Option<usize> {
        let (verts, tris) = collect_welded_slice(positions, indices);
        if tris.is_empty() {
            return None;
        }
        let mut pt_ids = Vec::with_capacity(verts.len());
        for &v in &verts {
            pt_ids.push(self.point(v));
        }

        // Compact the conservative faceted fallback by removing a shared
        // diagonal only for convex, coplanar, consistently wound pairs.
        let mut paired = vec![false; tris.len()];
        let mut opposite = HashMap::with_capacity(tris.len()*3);
        for (i,&[a,b,c]) in tris.iter().enumerate() {
            for (u,v,w) in [(a,b,c),(b,c,a),(c,a,b)] {
                opposite.insert((u,v),(i,w));
            }
        }
        let mut faces = Vec::with_capacity(tris.len());
        for (idx,&[i0,i1,i2]) in tris.iter().enumerate() {
            if paired[idx] { continue; }
            paired[idx] = true;
            let p0 = Vec3::from_array(verts[i0]);
            let p1 = Vec3::from_array(verts[i1]);
            let p2 = Vec3::from_array(verts[i2]);
            let e1 = p1 - p0;
            let n = e1.cross(p2 - p0);
            if n.length_squared() < 1e-12 {
                continue;
            }
            let mut quad = None;
            for (u,v,w) in [(i0,i1,i2),(i1,i2,i0),(i2,i0,i1)] {
                let Some(&(j,x)) = opposite.get(&(v,u)) else { continue };
                if paired[j] || w == x { continue; }
                let ids = [u,x,v,w];
                let ps = ids.map(|id| Vec3::from_array(verts[id]).as_dvec3());
                let normal = (ps[2]-ps[0]).cross(ps[3]-ps[0]).normalize_or_zero();
                if (ps[1]-ps[0]).dot(normal).abs() > 2e-6 { continue; }
                if (0..4).all(|k| {
                    let a=ps[k];
                    let b=ps[(k+1)%4];
                    let c=ps[(k+2)%4];
                    (b-a).cross(c-b).dot(normal) > 1e-10
                }) {
                    paired[j]=true;
                    quad=Some(ids.map(|id| pt_ids[id]));
                    break;
                }
            }
            let pl = if let Some(ids) = quad {
                self.emit(&format!("POLY_LOOP('',({}))", fmt_id_list(&ids)))
            } else {
                self.emit(&format!("POLY_LOOP('',(#{},#{},#{}))", pt_ids[i0], pt_ids[i1], pt_ids[i2]))
            };
            let bnd = self.face_outer_bound(pl, true);
            let pln = self.plane(verts[i0], n.to_array(), e1.to_array());
            faces.push(self.advanced_face(&[bnd], pln, true));
        }

        if faces.is_empty() {
            return None;
        }
        let shell = self.emit(&format!("CLOSED_SHELL('',({}))", fmt_id_list(&faces)));
        Some(self.emit(&format!(
            "FACETED_BREP('{}',#{shell})",
            step_escape(name)
        )))
    }
}

// Recover the tangent planes, quarter cylinders and spherical corners
// using the source fillet radius. Never label a cutter triangle by proximity
// alone: all three samples and the outward orientation must agree.
fn tag_rounded_stock(doc: &AssetDocument, part: &PartBounds, mesh: &mut GeoMesh) {
    use crate::topo_lineage::BooleanOrigin;
    use glam::DVec3;
    let mut id = part.id.as_str();
    let mut before = doc.ops.len();
    let (size,r) = loop {
        let Some(i) = doc.ops[..before].iter().rposition(|op| feature_op_id(op) == Some(id)) else { return };
        match &doc.ops[i] {
            FeatureOp::Boolean { op: crate::schema::BooleanKind::Subtract, target_id, .. } => {
                id = target_id;
                before = i;
            }
            FeatureOp::RoundedBox { size, fillet_radius, bevel_segments, .. } if *bevel_segments >= 2 =>
                break (*size, *fillet_radius as f64),
            _ => return,
        }
    };
    let half = DVec3::from_array(size.map(f64::from)) * 0.5;
    let center = DVec3::from_array(part_center(part).map(f64::from));
    let inner = half - DVec3::splat(r);
    let eps = 1e-5_f64.max((center.abs()+half).max_element() * 4.0 * f32::EPSILON as f64);
    if r <= eps || r > half.min_element()*0.9
        || (0..3).any(|i| (size[i]-part.size[i]).abs() as f64 > eps) { return; }
    let mut groups: [Vec<usize>;27] = std::array::from_fn(|_| Vec::new());
    let mut surfaces: [Option<SurfaceParam>;27] = std::array::from_fn(|_| None);
    for (ti, tri) in mesh.indices.chunks_exact(3).enumerate() {
        let pts = [tri[0],tri[1],tri[2]].map(|i| DVec3::from_array(mesh.positions[i as usize])-center);
        let mid = (pts[0]+pts[1]+pts[2])/3.;
        let mut key = 0;
        let mut offset = DVec3::ZERO;
        let mut active = 0;
        let mut axis = DVec3::ZERO;
        for i in 0..3 {
            key *= 3;
            if mid[i].abs() > inner[i] + eps {
                key += if mid[i] > 0. { 1 } else { 2 };
                offset[i] = mid[i].signum()*inner[i];
                active += 1;
            } else {
                axis[i] = 1.;
            }
        }
        if active == 0 { continue; }
        let mask = DVec3::ONE-axis;
        if !pts.iter().all(|&p| {
            let d = (p-offset)*mask;
            (d.length()-r).abs() <= eps && (0..3).all(|i| {
                if mask[i] == 0. { p[i].abs() <= inner[i]+eps }
                else { d[i]*offset[i].signum() >= -eps }
            })
        }) { continue; }
        let normal = ((mid-offset)*mask).normalize_or_zero();
        let actual = (pts[1]-pts[0]).cross(pts[2]-pts[0]).normalize_or_zero();
        if normal.dot(actual) < 0.95 { continue; }
        groups[key].push(ti);
        surfaces[key].get_or_insert_with(|| match active {
            1 => SurfaceParam::Plane {
                origin: (center+offset+normal*r).to_array(),
                normal: normal.to_array(), ref_dir: ortho_ref_dir(normal).to_array(),
            },
            2 => SurfaceParam::Cylinder {
                origin: (center+offset).to_array(), axis: axis.to_array(), radius:r, outward:true,
            },
            _ => SurfaceParam::Sphere { center:(center+offset).to_array(), radius:r, outward:true },
        });
    }
    if surfaces.iter().flatten().count() != 26 { return; }
    for (i, (surface, triangles)) in surfaces.into_iter().zip(groups).enumerate() {
        if let Some(s) = surface {
            mesh.topo.register_face(s, BooleanOrigin::Primitive {
                op_id:id.to_owned(), local_index:i as u32,
            }, triangles);
        }
    }
    mesh.topo.tri_face_ids.resize(mesh.indices.len()/3, crate::topo_lineage::FaceId(0));
}

struct Bore {
    x: f32, y: f32, lo: f32, hi: f32, radius: f32, segments: usize,
}

// Resolve historical operands, not the last definition of a reused part ID.
// Only promote separated, fully enclosed cylindrical cuts. Check the resulting
// mesh as well: a rejected/rolled-back Boolean must never invent a STEP hole.
fn verify_plate_bores(
    doc: &AssetDocument, result: &FeatureOp, part: &PartBounds, mesh: &Mesh,
) -> Option<Vec<Bore>> {
    use crate::schema::BooleanKind;
    let mut before = doc.ops.iter().position(|op| std::ptr::eq(op, result))?;
    let mut current = result;
    let mut holes = Vec::<Bore>::new();
    let [x0,y0,z0] = part.min;
    let [x1,y1,z1] = part.max;
    let eps = 1e-5_f32.max(4.0 * f32::EPSILON *
        Vec3::from_array(part.min).abs().max(Vec3::from_array(part.max).abs()).max_element());
    let lookup = |end: usize, id: &str| doc.ops[..end].iter().rposition(|op| feature_op_id(op) == Some(id));
    loop {
        let FeatureOp::Boolean { target_id, tool_id, op: BooleanKind::Subtract, .. } = current else {
            let FeatureOp::Box { size, .. } = current else { return None };
            if (0..3).any(|i| (size[i]-part.size[i]).abs() > eps) { return None; }
            break;
        };
        let ti = lookup(before, tool_id)?;
        let (tool, count, offset) = match &doc.ops[ti] {
            FeatureOp::LinearArray { source_id, count, step, .. } =>
                (&doc.ops[lookup(ti, source_id)?], *count as usize, *step),
            tool => (tool, 1, [0.;3]),
        };
        let FeatureOp::Cylinder { radius: r, center, height, segments, attach_on: None, .. } = tool
            else { return None };
        if count == 0 || count > 256 - holes.len() || *segments < 8 || *r <= eps { return None; }
        for i in 0..count {
            let [x,y,z] = (Vec3::from_array(*center) + Vec3::from_array(offset) * i as f32).to_array();
            let lo = (z - height * 0.5).max(z0);
            let hi = (z + height * 0.5).min(z1);
            if hi-lo <= eps || (lo != z0 && hi != z1)
                || x-r <= x0+eps || x+r >= x1-eps || y-r <= y0+eps || y+r >= y1-eps
                || holes.iter().any(|h| (x-h.x).hypot(y-h.y) <= r+h.radius+eps)
            {
                return None;
            }
            holes.push(Bore { x, y, lo, hi, radius: *r, segments: *segments as usize });
        }
        before = lookup(before, target_id)?;
        current = &doc.ops[before];
    }
    if holes.is_empty() { return None; }
    let indices = mesh.indices.get(part.index_offset..part.index_offset.checked_add(part.index_count)?)?;
    let mut counts = vec![[0usize; 2]; holes.len()];
    let mut volume6 = 0.0;
    let origin = Vec3::from_array(part.min).as_dvec3();
    for tri in indices.chunks_exact(3) {
        let [a,b,c] = [tri[0],tri[1],tri[2]].map(|j| Vec3::from_array(mesh.positions[j as usize]));
        volume6 += (a.as_dvec3()-origin).dot((b.as_dvec3()-origin).cross(c.as_dvec3()-origin));
        if a.z == b.z && b.z == c.z { continue; }
        if (a.x == b.x && b.x == c.x && (a.x == x0 || a.x == x1))
            || (a.y == b.y && b.y == c.y && (a.y == y0 || a.y == y1)) { continue; }
        let idx = holes.iter().position(|h| {
            (a.x-h.x).abs() <= h.radius+eps && (a.y-h.y).abs() <= h.radius+eps
                && [a,b,c].iter().all(|p| {
                    ((p.z-h.lo).abs() <= eps || (p.z-h.hi).abs() <= eps)
                        && ((p.x-h.x).hypot(p.y-h.y)-h.radius).abs() <= eps
                })
        })?;
        let low = [a,b,c].iter().filter(|p| (p.z-holes[idx].lo).abs() <= eps).count();
        if !(1..=2).contains(&low) { return None; }
        counts[idx][low-1] += 1;
    }
    let mut expected = part.size.iter().map(|&v| v as f64).product::<f64>();
    for (h, counts) in holes.iter().zip(counts) {
        if counts != [h.segments;2] { return None; }
        let n = h.segments as f64;
        expected -= 0.5*n*(std::f64::consts::TAU/n).sin() * (h.radius as f64).powi(2) * (h.hi-h.lo) as f64;
    }
    let err = (volume6/6.0 - expected).abs();
    (err <= (expected.abs() * 2e-6).max(1e-6)).then_some(holes)
}

struct PolarHoleSpec {
    count: u32,
    bolt_circle_radius: f32,
    hole_radius: f32,
    center_bore_radius: Option<f32>,
}

fn feature_op_id(op: &FeatureOp) -> Option<&str> {
    match op {
        FeatureOp::Cylinder { id, .. }
        | FeatureOp::Box { id, .. }
        | FeatureOp::Cone { id, .. }
        | FeatureOp::Torus { id, .. }
        | FeatureOp::Loft { id, .. }
        | FeatureOp::Revolve { id, .. }
        | FeatureOp::ProfileSweep { id, .. }
        | FeatureOp::Extrude { id, .. }
        | FeatureOp::RoundedBox { id, .. }
        | FeatureOp::HollowBox { id, .. }
        | FeatureOp::InvoluteGear { id, .. }
        | FeatureOp::HelixCoil { id, .. }
        | FeatureOp::ImportMesh { id, .. }
        | FeatureOp::SdfField { id, .. }
        | FeatureOp::WindingRepair { id, .. }
        | FeatureOp::Boolean { id, .. }
        | FeatureOp::Mirror { id, .. }
        | FeatureOp::Subdivide { id, .. }
        | FeatureOp::MeshBevel { id, .. }
        | FeatureOp::MeshShell { id, .. }
        | FeatureOp::MeshSimplify { id, .. }
        | FeatureOp::LinearArray { id, .. }
        | FeatureOp::PolarArray { id, .. }
        | FeatureOp::SplineTubeSweep { id, .. }
        | FeatureOp::BotanicalLeafPrototype { id, .. } => Some(id.as_str()),
        FeatureOp::PolarHolePattern { .. } | FeatureOp::InstancedScatter { .. } => None,
    }
}

fn part_center(part: &PartBounds) -> [f32; 3] {
    [
        (part.min[0] + part.max[0]) * 0.5,
        (part.min[1] + part.max[1]) * 0.5,
        (part.min[2] + part.max[2]) * 0.5,
    ]
}

/// Exports an `AssetDocument` + `CompiledScene` to ISO-10303-21 STEP AP214 (`AUTOMOTIVE_DESIGN`).
///
/// Verified cuts retain analytic supports, including torus/cylinder trims
/// approximated with tolerance-tested quintic splines. Other parts use
/// surface recovery or the sampled faceted representation.
pub fn export_step_ap214(doc: &AssetDocument, scene: &CompiledScene) -> String {
    let mut w = StepWriter::new();
    let asset_name = step_escape(&doc.asset_id);

    // AP214 product & representation boilerplate
    let app_ctx = w.emit("APPLICATION_CONTEXT('automotive design')");
    let _app_proto = w.emit(&format!(
        "APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#{app_ctx})"
    ));
    let prod_ctx = w.emit(&format!("PRODUCT_CONTEXT('',#{app_ctx},'mechanical')"));
    let product = w.emit(&format!(
        "PRODUCT('{asset_name}','{asset_name}','',(#{prod_ctx}))"
    ));
    let pdf = w.emit(&format!(
        "PRODUCT_DEFINITION_FORMATION('','',#{product})"
    ));
    let pdc = w.emit(&format!(
        "PRODUCT_DEFINITION_CONTEXT('part definition',#{app_ctx},'design')"
    ));
    let pd = w.emit(&format!(
        "PRODUCT_DEFINITION('design','',#{pdf},#{pdc})"
    ));
    let pds = w.emit(&format!("PRODUCT_DEFINITION_SHAPE('','',#{pd})"));

    let len_unit = w.emit("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))");
    let ang_unit = w.emit("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))");
    let sol_unit = w.emit("(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT())");
    let unc = w.emit(&format!(
        "UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-05),#{len_unit},'distance_accuracy_value','confusion accuracy')"
    ));
    let geom_ctx = w.emit(&format!(
        "(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{unc}))GLOBAL_UNIT_ASSIGNED_CONTEXT((#{len_unit},#{ang_unit},#{sol_unit}))REPRESENTATION_CONTEXT('Context3D','3D Context with UNIT and UNCERTAINTY'))"
    ));
    let world_axis = w.axis2([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);

    // Map op IDs to their latest FeatureOp and pre-scan PolarHolePattern specs.
    let mut op_by_id: HashMap<&str, &FeatureOp> = HashMap::new();
    let mut hole_patterns: HashMap<&str, PolarHoleSpec> = HashMap::new();
    for op in &doc.ops {
        if let Some(id) = feature_op_id(op) {
            op_by_id.insert(id, op);
        }
        if let FeatureOp::PolarHolePattern {
            target_id,
            count,
            bolt_circle_radius,
            hole_radius,
            center_bore_radius,
            ..
        } = op
        {
            hole_patterns.insert(
                target_id.as_str(),
                PolarHoleSpec {
                    count: *count,
                    bolt_circle_radius: *bolt_circle_radius,
                    hole_radius: *hole_radius,
                    center_bore_radius: *center_bore_radius,
                },
            );
        }
    }

    let allow_analytical = doc.assembly.is_empty();
    let idx_len = scene.mesh.indices.len();
    let static_end = (scene.static_index_count as usize).min(idx_len);

    let mut rep_items = vec![world_axis];
    let mut all_manifold = true;

    if !scene.parts.is_empty() {
        for part in &scene.parts {
            let emitted_analytical = if allow_analytical {
                match op_by_id.get(part.id.as_str()) {
                    Some(FeatureOp::Box { .. }) => {
                        let solid = w.emit_analytical_box(&part.id, part.min, part.max, &[]);
                        rep_items.push(solid);
                        true
                    }
                    Some(op @ FeatureOp::Boolean { .. }) => {
                        if let Some(body) = torus_cut::export(&mut w, doc, op, part, &scene.mesh) {
                            rep_items.push(body);
                            true
                        } else if let Some(holes) = verify_plate_bores(doc, op, part, &scene.mesh) {
                            rep_items.push(w.emit_analytical_box(&part.id, part.min, part.max, &holes));
                            true
                        } else {
                            false
                        }
                    }
                    Some(FeatureOp::Cylinder { radius, height, .. }) => {
                        let c = part_center(part);
                        let holes = hole_patterns.get(part.id.as_str());
                        let solid = w.emit_analytical_cylinder(&part.id, c, *radius, *height, holes);
                        rep_items.push(solid);
                        true
                    }
                    Some(FeatureOp::Cone {
                        bottom_radius,
                        top_radius,
                        height,
                        ..
                    }) => {
                        let c = part_center(part);
                        let solid = w.emit_analytical_cone(&part.id, c, *bottom_radius, *top_radius, *height);
                        rep_items.push(solid);
                        true
                    }
                    _ => false,
                }
            } else {
                false
            };

            if !emitted_analytical {
                let start = part.index_offset.min(static_end);
                let end = part.index_offset.saturating_add(part.index_count).min(static_end);
                if start < end {
                    let mut sub_geo = extract_sub_geo_mesh(&scene.mesh, &scene.mesh.indices[start..end]);
                    if allow_analytical {
                        tag_rounded_stock(doc, part, &mut sub_geo);
                    }
                    let topo = recover_for_step(&sub_geo, &part.id);
                    if let Some(solid) = w.emit_recovered_analytical_brep(&part.id, &topo) {
                        rep_items.push(solid);
                    } else if let Some(solid) =
                        w.emit_faceted_brep(&part.id, &scene.mesh.positions, &scene.mesh.indices[start..end])
                    {
                        rep_items.push(solid);
                        all_manifold = false;
                    }
                }
            }
        }
    } else if static_end > 0 {
        if let Some(solid) =
            w.emit_faceted_brep(&doc.asset_id, &scene.mesh.positions, &scene.mesh.indices[..static_end])
        {
            rep_items.push(solid);
            all_manifold = false;
        }
    }

    let rep_entity = if all_manifold && rep_items.len() > 1 {
        "ADVANCED_BREP_SHAPE_REPRESENTATION"
    } else {
        "SHAPE_REPRESENTATION"
    };
    let shape_rep = w.emit(&format!(
        "{rep_entity}('{asset_name}',({}),#{geom_ctx})",
        fmt_id_list(&rep_items)
    ));
    let _sdr = w.emit(&format!(
        "SHAPE_DEFINITION_REPRESENTATION(#{pds},#{shape_rep})"
    ));

    let mut out = String::with_capacity(w.body.len() + 512);
    out.push_str("ISO-10303-21;\n");
    out.push_str("HEADER;\n");
    out.push_str("FILE_DESCRIPTION(('MechCore-RS Analytical & Faceted B-Rep Export'),'2;1');\n");
    let _ = writeln!(
        out,
        "FILE_NAME('{asset_name}.step','2026-01-01T00:00:00',('MechCore-RS'),('MechCore-RS'),'MechCore-RS v1.5.7','MechCore-RS v1.5.7','');"
    );
    out.push_str("FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\n");
    out.push_str("ENDSEC;\n");
    out.push_str("DATA;\n");
    out.push_str(&w.body);
    out.push_str("ENDSEC;\n");
    out.push_str("END-ISO-10303-21;\n");
    out
}

fn extract_sub_geo_mesh(mesh: &Mesh, indices: &[u32]) -> GeoMesh {
    // Compiled parts occupy contiguous vertex ranges. Avoid a hash lookup
    // per index and oversized colour/normal arrays in geometry-only export.
    let Some(&first) = indices.iter().min() else { return GeoMesh::new() };
    let last = *indices.iter().max().unwrap() as usize;
    if last >= mesh.positions.len() { return GeoMesh::new(); }
    let mut out = GeoMesh::new();
    if last - first as usize <= indices.len() {
        out.positions = mesh.positions[first as usize..=last].iter().map(|p| p.map(f64::from)).collect();
        out.indices = indices.iter().map(|i| i-first).collect();
        return out;
    }
    let mut remap: HashMap<u32, u32> = HashMap::with_capacity(indices.len());
    for &idx in indices {
        let i = idx as usize;
        if i >= mesh.positions.len() {
            continue;
        }
        let new_id = *remap.entry(idx).or_insert_with(|| {
            let p = mesh.positions[i];
            let n = mesh.normals.get(i).copied().unwrap_or([0.0, 0.0, 1.0]);
            let c = mesh.colors.get(i).copied().unwrap_or([186, 192, 198]);
            let m = mesh.material_ids.get(i).copied().unwrap_or(0);
            out.push_vertex_with_mat(
                [p[0] as f64, p[1] as f64, p[2] as f64],
                [n[0] as f64, n[1] as f64, n[2] as f64],
                c,
                m,
            )
        });
        out.indices.push(new_id);
    }
    out
}

/// Directly exports a `f64` `GeoMesh` (e.g. a post-Boolean solid) to ISO 10303-21 STEP AP214,
/// automatically recovering analytical surfaces (`PLANE`, `CYLINDRICAL_SURFACE`, `CONICAL_SURFACE`,
/// `SPHERICAL_SURFACE`, `TOROIDAL_SURFACE`) and boundary curves (`LINE`, `CIRCLE`) whenever possible.
pub fn export_geo_to_step_ap214(name: &str, geo: &GeoMesh) -> String {
    let asset_name = step_escape(if name.is_empty() { "mechcore_part" } else { name });
    let mut w = StepWriter::new();

    let app_ctx = w.emit("APPLICATION_CONTEXT('automotive design')");
    let _app_proto = w.emit(&format!(
        "APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#{app_ctx})"
    ));
    let prod_ctx = w.emit(&format!("PRODUCT_CONTEXT('',# {app_ctx},'mechanical')").replace("# ", "#"));
    let product = w.emit(&format!("PRODUCT('{asset_name}','{asset_name}','',(#{prod_ctx}))"));
    let pdf = w.emit(&format!("PRODUCT_DEFINITION_FORMATION('','',#{product})"));
    let pdc = w.emit(&format!("PRODUCT_DEFINITION_CONTEXT('part definition',#{app_ctx},'design')"));
    let pd = w.emit(&format!("PRODUCT_DEFINITION('design','',#{pdf},#{pdc})"));
    let pds = w.emit(&format!("PRODUCT_DEFINITION_SHAPE('','',#{pd})"));

    let len_unit = w.emit("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))");
    let ang_unit = w.emit("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))");
    let sol_unit = w.emit("(NAMED_UNIT(*)SOLID_ANGLE_UNIT()SI_UNIT($,.STERADIAN.))");
    let unc = w.emit(&format!(
        "UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-06),#{len_unit},'distance_accuracy_value','confusion accuracy')"
    ));
    let geom_ctx = w.emit(&format!(
        "(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{unc}))GLOBAL_UNIT_ASSIGNED_CONTEXT((#{len_unit},#{ang_unit},#{sol_unit}))REPRESENTATION_CONTEXT('Context3D','3D Context'))"
    ));
    let world_axis = w.axis2([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);

    let mut rep_items = vec![world_axis];
    let topo = if geo.topo.is_empty() || geo.topo.edges.is_empty() || geo.topo.faces.iter().any(|f| !f.surface.is_analytical()) {
        recover_for_step(geo, name)
    } else {
        geo.topo.clone()
    };

    let mut is_manifold = true;
    if let Some(solid) = w.emit_recovered_analytical_brep(name, &topo) {
        rep_items.push(solid);
    } else {
        let f32_mesh = geo.to_mesh();
        if let Some(solid) = w.emit_faceted_brep(name, &f32_mesh.positions, &f32_mesh.indices) {
            rep_items.push(solid);
            is_manifold = false;
        }
    }

    let rep_entity = if is_manifold && rep_items.len() > 1 {
        "ADVANCED_BREP_SHAPE_REPRESENTATION"
    } else {
        "SHAPE_REPRESENTATION"
    };
    let shape_rep = w.emit(&format!(
        "{rep_entity}('{asset_name}',({}),#{geom_ctx})",
        fmt_id_list(&rep_items)
    ));
    let _sdr = w.emit(&format!(
        "SHAPE_DEFINITION_REPRESENTATION(#{pds},#{shape_rep})"
    ));

    let mut out = String::with_capacity(w.body.len() + 512);
    out.push_str("ISO-10303-21;
");
    out.push_str("HEADER;
");
    out.push_str("FILE_DESCRIPTION(('MechCore-RS Analytical B-Rep Export'),'2;1');
");
    let _ = writeln!(
        out,
        "FILE_NAME('{asset_name}.step','2026-01-01T00:00:00',('MechCore-RS'),('MechCore-RS'),'MechCore-RS v1.5.7','MechCore-RS v1.5.7','');"
    );
    out.push_str("FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));
");
    out.push_str("ENDSEC;
");
    out.push_str("DATA;
");
    out.push_str(&w.body);
    out.push_str("ENDSEC;
");
    out.push_str("END-ISO-10303-21;
");
    out
}

/// STEP AP214 export strategy for an `AssemblyDag`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepExportMode {
    /// Emits each unique `PartDefinition` solid ONCE and places every `InstanceNode` via
    /// `NEXT_ASSEMBLY_USAGE_OCCURRENCE` + `ITEM_DEFINED_TRANSFORMATION` + `AXIS2_PLACEMENT_3D`.
    AssemblyInstanced,
    /// Expands every `InstanceNode` into world coordinates as independent solids for legacy CAM tools.
    Flattened,
}

/// Structural integrity summary for ISO-10303-21 STEP AP214 text.
#[derive(Debug, Clone)]
pub struct StepValidationSummary {
    pub valid_envelope: bool,
    pub entity_count: usize,
    pub solid_count: usize,
    pub assembly_occurrence_count: usize,
    pub dangling_refs: usize,
    pub bytes: usize,
}

/// Validates STEP AP214 envelope, entity definitions, and `#id` referential integrity.
pub fn validate_step_ap214_text(step: &str) -> StepValidationSummary {
    let trimmed = step.trim();
    let valid_envelope = trimmed.starts_with("ISO-10303-21;")
        && trimmed.contains("HEADER;")
        && trimmed.contains("DATA;")
        && trimmed.ends_with("END-ISO-10303-21;");
    let mut defined_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut solid_count = 0usize;
    let mut assembly_occurrence_count = 0usize;

    for line in trimmed.lines() {
        let l = line.trim();
        if let Some(rest) = l.strip_prefix('#') {
            if let Some((num_str, rhs)) = rest.split_once('=') {
                if let Ok(id) = num_str.trim().parse::<u32>() {
                    defined_ids.insert(id);
                }
                if rhs.contains("MANIFOLD_SOLID_BREP") || rhs.contains("FACETED_BREP") {
                    solid_count += 1;
                }
                if rhs.contains("NEXT_ASSEMBLY_USAGE_OCCURRENCE") {
                    assembly_occurrence_count += 1;
                }
            }
        }
    }

    let mut dangling_refs = 0usize;
    for line in trimmed.lines() {
        let l = line.trim();
        if let Some((_, rhs)) = l.split_once('=') {
            let bytes = rhs.as_bytes();
            let mut i = 0;
            while i < bytes.len() {
                if bytes[i] == b'#' {
                    i += 1;
                    let start = i;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    if i > start {
                        if let Ok(ref_id) = rhs[start..i].parse::<u32>() {
                            if !defined_ids.contains(&ref_id) {
                                dangling_refs += 1;
                            }
                        }
                    }
                } else {
                    i += 1;
                }
            }
        }
    }

    StepValidationSummary {
        valid_envelope,
        entity_count: defined_ids.len(),
        solid_count,
        assembly_occurrence_count,
        dangling_refs,
        bytes: step.len(),
    }
}


/// Exports an `AssetDocument` assembly as ISO-10303-21 STEP AP214 using instanced
/// `NEXT_ASSEMBLY_USAGE_OCCURRENCE` + `AXIS2_PLACEMENT_3D` placements.
///
/// - Each unique prototype `part_id` referenced by rigid instances is emitted ONCE
///   (with analytic fast-paths for primitives, recovered analytical B-Rep, or faceted B-Rep).
/// - Non-rigid instances (scaled or mirrored, where `det != +1`) are baked in world space
///   as dedicated child products placed at identity so OpenCASCADE geometry stays exact.
/// - Falls back to `export_step_ap214` if the document has no assembly or any referenced
///   prototype is missing from `compiled_nodes`.
pub fn export_step_ap214_instanced(
    doc: &AssetDocument,
    scene: &CompiledScene,
    compiled_nodes: &crate::CompiledNodeMap,
    joint_overrides: &HashMap<String, f32>,
    explode_override: Option<f32>,
) -> String {
    if doc.assembly.is_empty() {
        return export_step_ap214(doc, scene);
    }

    let mut part_meshes: HashMap<String, std::sync::Arc<crate::mesh::Mesh>> =
        HashMap::with_capacity(compiled_nodes.len());
    for (id, (_, cnode)) in compiled_nodes {
        part_meshes.insert(id.clone(), std::sync::Arc::clone(&cnode.mesh));
    }
    for node in &doc.assembly {
        if let Some(ref pid) = node.part_id {
            if !part_meshes.contains_key(pid) {
                return export_step_ap214(doc, scene);
            }
        }
    }

    let ef = explode_override.unwrap_or(doc.explode_factor);
    let Ok((instances, _bom)) = crate::assembly::evaluate_assembly_full_with_axes(
        &doc.assembly,
        &part_meshes,
        &doc.part_anchors,
        &doc.part_anchor_axes,
        joint_overrides,
        ef,
    ) else {
        return export_step_ap214(doc, scene);
    };

    if instances.is_empty() {
        return export_step_ap214(doc, scene);
    }

    let mut op_by_id: HashMap<&str, &FeatureOp> = HashMap::new();
    let mut hole_patterns: HashMap<&str, PolarHoleSpec> = HashMap::new();
    for op in &doc.ops {
        if let Some(id) = feature_op_id(op) {
            op_by_id.insert(id, op);
        }
        if let FeatureOp::PolarHolePattern {
            target_id,
            count,
            bolt_circle_radius,
            hole_radius,
            center_bore_radius,
            ..
        } = op
        {
            hole_patterns.insert(
                target_id.as_str(),
                PolarHoleSpec {
                    count: *count,
                    bolt_circle_radius: *bolt_circle_radius,
                    hole_radius: *hole_radius,
                    center_bore_radius: *center_bore_radius,
                },
            );
        }
    }

    let asset_name = step_escape(if doc.asset_id.is_empty() {
        "mechcore_assembly"
    } else {
        &doc.asset_id
    });
    let mut w = StepWriter::new();

    let app_ctx = w.emit("APPLICATION_CONTEXT('automotive design')");
    let _app_proto = w.emit(&format!(
        "APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#{app_ctx})"
    ));
    let prod_ctx = w.emit(&format!("PRODUCT_CONTEXT('',#{app_ctx},'mechanical')"));
    let pdc = w.emit(&format!(
        "PRODUCT_DEFINITION_CONTEXT('part definition',#{app_ctx},'design')"
    ));

    let len_unit = w.emit("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))");
    let ang_unit = w.emit("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))");
    let sol_unit = w.emit("(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT())");
    let unc = w.emit(&format!(
        "UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-05),#{len_unit},'distance_accuracy_value','confusion accuracy')"
    ));
    let geom_ctx = w.emit(&format!(
        "(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{unc}))GLOBAL_UNIT_ASSIGNED_CONTEXT((#{len_unit},#{ang_unit},#{sol_unit}))REPRESENTATION_CONTEXT('Context3D','3D Context with UNIT and UNCERTAINTY'))"
    ));
    let world_axis = w.axis2([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);

    let root_prod = w.emit(&format!(
        "PRODUCT('{asset_name}','{asset_name}','',(#{prod_ctx}))"
    ));
    let root_pdf = w.emit(&format!("PRODUCT_DEFINITION_FORMATION('','',#{root_prod})"));
    let root_pd = w.emit(&format!(
        "PRODUCT_DEFINITION('design','',#{root_pdf},#{pdc})"
    ));
    let root_pds = w.emit(&format!("PRODUCT_DEFINITION_SHAPE('','',#{root_pd})"));
    let root_rep = w.emit(&format!(
        "SHAPE_REPRESENTATION('{asset_name}',(#{world_axis}),#{geom_ctx})"
    ));
    let _root_sdr = w.emit(&format!(
        "SHAPE_DEFINITION_REPRESENTATION(#{root_pds},#{root_rep})"
    ));

    // Helper closure to emit one child product + representation from a mesh & optional prototype metadata.
    let emit_child_product = |w: &mut StepWriter,
                              raw_name: &str,
                              mesh: &crate::mesh::Mesh,
                              geo_opt: Option<&crate::geo_kernel::GeoMesh>,
                              allow_op_analytical: bool|
     -> Option<(usize, usize)> {
        if mesh.indices.is_empty() || mesh.positions.is_empty() {
            return None;
        }
        let dname = step_escape(raw_name);
        let prod = w.emit(&format!("PRODUCT('{dname}','{dname}','',(#{prod_ctx}))"));
        let pdf = w.emit(&format!("PRODUCT_DEFINITION_FORMATION('','',#{prod})"));
        let pd = w.emit(&format!("PRODUCT_DEFINITION('design','',#{pdf},#{pdc})"));
        let pds = w.emit(&format!("PRODUCT_DEFINITION_SHAPE('','',#{pd})"));

        let mut items = vec![world_axis];
        let mut is_analytical = false;

        if allow_op_analytical {
            let (pmin, pmax) = mesh.compute_aabb();
            let pb = PartBounds {
                id: raw_name.to_string(),
                min: pmin,
                max: pmax,
                size: [pmax[0] - pmin[0], pmax[1] - pmin[1], pmax[2] - pmin[2]],
                vertex_count: mesh.vertex_count(),
                triangle_count: mesh.triangle_count(),
                index_offset: 0,
                index_count: mesh.index_count(),
                custom_density_g_cm3: None,
            };
            match op_by_id.get(raw_name) {
                Some(FeatureOp::Box { .. }) => {
                    items.push(w.emit_analytical_box(raw_name, pb.min, pb.max, &[]));
                    is_analytical = true;
                }
                Some(op @ FeatureOp::Boolean { .. }) => {
                    if let Some(body) = torus_cut::export(w, doc, op, &pb, mesh) {
                        items.push(body);
                        is_analytical = true;
                    } else if let Some(holes) = verify_plate_bores(doc, op, &pb, mesh) {
                        items.push(w.emit_analytical_box(raw_name, pb.min, pb.max, &holes));
                        is_analytical = true;
                    }
                }
                Some(FeatureOp::Cylinder { radius, height, .. }) => {
                    let c = part_center(&pb);
                    let holes = hole_patterns.get(raw_name);
                    items.push(w.emit_analytical_cylinder(raw_name, c, *radius, *height, holes));
                    is_analytical = true;
                }
                Some(FeatureOp::Cone {
                    bottom_radius,
                    top_radius,
                    height,
                    ..
                }) => {
                    let c = part_center(&pb);
                    items.push(w.emit_analytical_cone(raw_name, c, *bottom_radius, *top_radius, *height));
                    is_analytical = true;
                }
                _ => {}
            }
        }

        if !is_analytical {
            if let Some(geo) = geo_opt {
                if !geo.topo.is_empty() && !geo.topo.edges.is_empty() {
                    if let Some(solid) = w.emit_recovered_analytical_brep(&dname, &geo.topo) {
                        items.push(solid);
                        is_analytical = true;
                    }
                }
            }
        }
        if !is_analytical {
            let mut sub_geo = extract_sub_geo_mesh(mesh, &mesh.indices);
            if allow_op_analytical {
                let (pmin, pmax) = mesh.compute_aabb();
                let pb = PartBounds {
                    id: raw_name.to_string(),
                    min: pmin,
                    max: pmax,
                    size: [pmax[0] - pmin[0], pmax[1] - pmin[1], pmax[2] - pmin[2]],
                    vertex_count: mesh.vertex_count(),
                    triangle_count: mesh.triangle_count(),
                    index_offset: 0,
                    index_count: mesh.index_count(),
                    custom_density_g_cm3: None,
                };
                tag_rounded_stock(doc, &pb, &mut sub_geo);
            }
            let topo = recover_for_step(&sub_geo, raw_name);
            if let Some(solid) = w.emit_recovered_analytical_brep(&dname, &topo) {
                items.push(solid);
                is_analytical = true;
            }
        }
        if !is_analytical {
            if let Some(solid) = w.emit_faceted_brep(&dname, &mesh.positions, &mesh.indices) {
                items.push(solid);
            } else {
                return None;
            }
        }

        let rep_kind = if is_analytical {
            "ADVANCED_BREP_SHAPE_REPRESENTATION"
        } else {
            "SHAPE_REPRESENTATION"
        };
        let rep = w.emit(&format!(
            "{rep_kind}('{dname}',({}),#{geom_ctx})",
            fmt_id_list(&items)
        ));
        let _sdr = w.emit(&format!("SHAPE_DEFINITION_REPRESENTATION(#{pds},#{rep})"));
        Some((pd, rep))
    };

    // Emit each unique prototype ONCE (lazily for rigid instances).
    let mut proto_step_map: HashMap<String, Option<(usize, usize)>> = HashMap::new();

    for (node_id, part_id, world_m, world_mesh) in &instances {
        let iname = step_escape(node_id);
        let rigid = crate::assembly::is_rigid_transform(*world_m);
        let (child_pd, child_rep, inst_axis) = if rigid {
            let entry = proto_step_map.entry(part_id.clone()).or_insert_with(|| {
                let (_, cnode) = compiled_nodes.get(part_id)?;
                emit_child_product(&mut w, part_id, &cnode.mesh, cnode.geo.as_deref(), true)
            });
            let Some(&(pd, rep)) = entry.as_ref() else {
                continue;
            };
            let origin = [world_m.w_axis.x, world_m.w_axis.y, world_m.w_axis.z];
            let x_dir = world_m.x_axis.truncate().normalize_or_zero();
            let z_dir = world_m.z_axis.truncate().normalize_or_zero();
            let x_arr = if x_dir.length_squared() > 1e-6 {
                [x_dir.x, x_dir.y, x_dir.z]
            } else {
                [1.0, 0.0, 0.0]
            };
            let z_arr = if z_dir.length_squared() > 1e-6 {
                [z_dir.x, z_dir.y, z_dir.z]
            } else {
                [0.0, 0.0, 1.0]
            };
            let ax = w.axis2(origin, z_arr, x_arr);
            (pd, rep, ax)
        } else {
            // Non-rigid (mirrored or scaled): bake world-space mesh as a dedicated child product
            let Some((pd, rep)) = emit_child_product(&mut w, node_id, world_mesh, None, false) else {
                continue;
            };
            (pd, rep, world_axis)
        };

        let xform = w.emit(&format!(
            "ITEM_DEFINED_TRANSFORMATION('{iname}','',#{world_axis},#{inst_axis})"
        ));
        let srr = w.emit(&format!(
            "(REPRESENTATION_RELATIONSHIP('','',#{child_rep},#{root_rep})REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#{xform})SHAPE_REPRESENTATION_RELATIONSHIP())"
        ));
        let nauo = w.emit(&format!(
            "NEXT_ASSEMBLY_USAGE_OCCURRENCE('{iname}','{iname}','',#{root_pd},#{child_pd},$)"
        ));
        let pds_inst = w.emit(&format!("PRODUCT_DEFINITION_SHAPE('','',#{nauo})"));
        let _cdsr = w.emit(&format!(
            "CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#{srr},#{pds_inst})"
        ));
    }

    let mut out = String::with_capacity(w.body.len() + 512);
    out.push_str("ISO-10303-21;\n");
    out.push_str("HEADER;\n");
    out.push_str("FILE_DESCRIPTION(('MechCore-RS Instanced Assembly AP214 Export'),'2;1');\n");
    let _ = writeln!(
        out,
        "FILE_NAME('{asset_name}.step','2026-01-01T00:00:00',('MechCore-RS'),('MechCore-RS'),'MechCore-RS v1.5.7','MechCore-RS v1.5.7','');"
    );
    out.push_str("FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\n");
    out.push_str("ENDSEC;\n");
    out.push_str("DATA;\n");
    out.push_str(&w.body);
    out.push_str("ENDSEC;\n");
    out.push_str("END-ISO-10303-21;\n");
    out
}

/// Exports an `AssemblyDag` to ISO-10303-21 STEP AP214 using either instanced assembly structure
/// (`NEXT_ASSEMBLY_USAGE_OCCURRENCE`) or flattened world-space solids.
pub fn export_step_from_dag(
    name: &str,
    dag: &crate::assembly_dag::AssemblyDag,
    mode: StepExportMode,
) -> String {
    let asset_name = step_escape(if name.is_empty() { "mechcore_assembly" } else { name });
    let mut w = StepWriter::new();

    let app_ctx = w.emit("APPLICATION_CONTEXT('automotive design')");
    let _app_proto = w.emit(&format!(
        "APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#{app_ctx})"
    ));
    let prod_ctx = w.emit(&format!("PRODUCT_CONTEXT('',#{app_ctx},'mechanical')"));
    let pdc = w.emit(&format!(
        "PRODUCT_DEFINITION_CONTEXT('part definition',#{app_ctx},'design')"
    ));

    let len_unit = w.emit("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))");
    let ang_unit = w.emit("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))");
    let sol_unit = w.emit("(NAMED_UNIT(*)SOLID_ANGLE_UNIT()SI_UNIT($,.STERADIAN.))");
    let unc = w.emit(&format!(
        "UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-06),#{len_unit},'distance_accuracy_value','confusion accuracy')"
    ));
    let geom_ctx = w.emit(&format!(
        "(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{unc}))GLOBAL_UNIT_ASSIGNED_CONTEXT((#{len_unit},#{ang_unit},#{sol_unit}))REPRESENTATION_CONTEXT('Context3D','3D Context'))"
    ));
    let world_axis = w.axis2([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);

    let root_prod = w.emit(&format!(
        "PRODUCT('{asset_name}','{asset_name}','',(#{prod_ctx}))"
    ));
    let root_pdf = w.emit(&format!("PRODUCT_DEFINITION_FORMATION('','',#{root_prod})"));
    let root_pd = w.emit(&format!(
        "PRODUCT_DEFINITION('design','',#{root_pdf},#{pdc})"
    ));
    let root_pds = w.emit(&format!("PRODUCT_DEFINITION_SHAPE('','',#{root_pd})"));

    match mode {
        StepExportMode::AssemblyInstanced => {
            let root_rep = w.emit(&format!(
                "SHAPE_REPRESENTATION('{asset_name}',(#{world_axis}),#{geom_ctx})"
            ));
            let _root_sdr = w.emit(&format!(
                "SHAPE_DEFINITION_REPRESENTATION(#{root_pds},#{root_rep})"
            ));

            // Emit each unique PartDefinition ONCE
            let mut def_step_map: HashMap<u32, (usize, usize)> = HashMap::new();
            for def in dag.part_defs() {
                let dname = step_escape(&def.name);
                let prod = w.emit(&format!("PRODUCT('{dname}','{dname}','',(#{prod_ctx}))"));
                let pdf = w.emit(&format!("PRODUCT_DEFINITION_FORMATION('','',#{prod})"));
                let pd = w.emit(&format!("PRODUCT_DEFINITION('design','',#{pdf},#{pdc})"));
                let pds = w.emit(&format!("PRODUCT_DEFINITION_SHAPE('','',#{pd})"));

                let mut items = vec![world_axis];
                let mut is_analytical = false;
                if let Some(ref geo) = def.compiled.geo {
                    if !geo.topo.is_empty() && !geo.topo.edges.is_empty() {
                        if let Some(solid) = w.emit_recovered_analytical_brep(&dname, &geo.topo) {
                            items.push(solid);
                            is_analytical = true;
                        }
                    }
                }
                if !is_analytical {
                    let m = &def.compiled.mesh;
                    if !m.indices.is_empty() {
                        let sub_geo = extract_sub_geo_mesh(m, &m.indices);
                        let topo = recover_for_step(&sub_geo, &def.name);
                        if let Some(solid) = w.emit_recovered_analytical_brep(&dname, &topo) {
                            items.push(solid);
                            is_analytical = true;
                        }
                    }
                }
                if !is_analytical {
                    let m = &def.compiled.mesh;
                    if let Some(solid) = w.emit_faceted_brep(&dname, &m.positions, &m.indices) {
                        items.push(solid);
                    }
                }
                let rep_kind = if is_analytical {
                    "ADVANCED_BREP_SHAPE_REPRESENTATION"
                } else {
                    "SHAPE_REPRESENTATION"
                };
                let rep = w.emit(&format!(
                    "{rep_kind}('{dname}',({}),#{geom_ctx})",
                    fmt_id_list(&items)
                ));
                let _sdr = w.emit(&format!("SHAPE_DEFINITION_REPRESENTATION(#{pds},#{rep})"));
                def_step_map.insert(def.id, (pd, rep));
            }

            // Place each InstanceNode via NEXT_ASSEMBLY_USAGE_OCCURRENCE + AXIS2_PLACEMENT_3D
            for inst in dag.instances() {
                let Some(def_id) = inst.part_def else {
                    continue;
                };
                let Some(&(child_pd, child_rep)) = def_step_map.get(&def_id) else {
                    continue;
                };
                let iname = step_escape(&inst.instance_path);
                let mat = inst.world_transform;
                let origin = [mat.w_axis.x, mat.w_axis.y, mat.w_axis.z];
                let x_dir = mat.x_axis.truncate().normalize_or_zero();
                let z_dir = mat.z_axis.truncate().normalize_or_zero();
                let x_arr = if x_dir.length_squared() > 1e-6 {
                    [x_dir.x, x_dir.y, x_dir.z]
                } else {
                    [1.0, 0.0, 0.0]
                };
                let z_arr = if z_dir.length_squared() > 1e-6 {
                    [z_dir.x, z_dir.y, z_dir.z]
                } else {
                    [0.0, 0.0, 1.0]
                };
                let inst_axis = w.axis2(origin, z_arr, x_arr);
                let xform = w.emit(&format!(
                    "ITEM_DEFINED_TRANSFORMATION('{iname}','',#{world_axis},#{inst_axis})"
                ));
                let srr = w.emit(&format!(
                    "(REPRESENTATION_RELATIONSHIP('','',#{child_rep},#{root_rep})REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#{xform})SHAPE_REPRESENTATION_RELATIONSHIP())"
                ));
                let nauo = w.emit(&format!(
                    "NEXT_ASSEMBLY_USAGE_OCCURRENCE('{iname}','{iname}','',#{root_pd},#{child_pd},$)"
                ));
                let pds_inst = w.emit(&format!("PRODUCT_DEFINITION_SHAPE('','',#{nauo})"));
                let _cdsr = w.emit(&format!(
                    "CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#{srr},#{pds_inst})"
                ));
            }
        }
        StepExportMode::Flattened => {
            let mut rep_items = vec![world_axis];
            for inst in dag.instances() {
                let Some(def_id) = inst.part_def else {
                    continue;
                };
                let Some(def) = dag.part_def(def_id) else {
                    continue;
                };
                let world_mesh = crate::assembly::transform_mesh(
                    &def.compiled.mesh,
                    inst.world_transform,
                );
                let iname = step_escape(&inst.instance_path);
                if let Some(solid) =
                    w.emit_faceted_brep(&iname, &world_mesh.positions, &world_mesh.indices)
                {
                    rep_items.push(solid);
                }
            }
            let shape_rep = w.emit(&format!(
                "SHAPE_REPRESENTATION('{asset_name}',({}),#{geom_ctx})",
                fmt_id_list(&rep_items)
            ));
            let _sdr = w.emit(&format!(
                "SHAPE_DEFINITION_REPRESENTATION(#{root_pds},#{shape_rep})"
            ));
        }
    }

    let mut out = String::with_capacity(w.body.len() + 512);
    out.push_str("ISO-10303-21;
");
    out.push_str("HEADER;
");
    out.push_str("FILE_DESCRIPTION(('MechCore-RS Assembly DAG STEP AP214 Export'),'2;1');
");
    let _ = writeln!(
        out,
        "FILE_NAME('{asset_name}.step','2026-01-01T00:00:00',('MechCore-RS'),('MechCore-RS'),'MechCore-RS v1.5.7','MechCore-RS v1.5.7','');"
    );
    out.push_str("FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));
");
    out.push_str("ENDSEC;
");
    out.push_str("DATA;
");
    out.push_str(&w.body);
    out.push_str("ENDSEC;
");
    out.push_str("END-ISO-10303-21;
");
    out
}

/// Downstream target profile guiding safe default STEP export mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepTargetProfile {
    /// External CAM, slicers, and legacy viewers: defaults to `Flattened` for maximum compatibility.
    ExternalCam,
    /// Modern assembly-aware CAD tools & AI internal workflows: defaults to `AssemblyInstanced`.
    CadAssembly,
}

impl StepTargetProfile {
    pub fn default_mode(self) -> StepExportMode {
        match self {
            StepTargetProfile::ExternalCam => StepExportMode::Flattened,
            StepTargetProfile::CadAssembly => StepExportMode::AssemblyInstanced,
        }
    }
}

/// Roundtrip geometric + structural verification summary parsed back from emitted STEP AP214 text.
#[derive(Debug, Clone)]
pub struct StepRoundtripReport {
    pub structural: StepValidationSummary,
    pub placement_count: usize,
    pub cartesian_point_count: usize,
    pub degenerate_loops: usize,
    pub bbox_min_mm: [f64; 3],
    pub bbox_max_mm: [f64; 3],
    pub bbox_volume_cm3: f64,
    pub passed: bool,
}

/// Parses back emitted STEP AP214 text to verify ISO-10303-21 structural envelope, zero dangling `#id`
/// references, solid/occurrence counts, `AXIS2_PLACEMENT_3D` placements, and finite non-zero 3D bounding
/// volume. Note: this structural pre-write gate does NOT replace full B-Rep geometric validity checks
/// (self-intersections, degenerate faces, tolerance healing) performed by an external CAD kernel such as OCP/FreeCAD.
pub fn verify_step_roundtrip(step: &str) -> StepRoundtripReport {
    let structural = validate_step_ap214_text(step);
    let mut placement_count = 0usize;
    let mut cartesian_point_count = 0usize;
    let mut degenerate_loops = 0usize;
    let mut analytic_surfaces = 0usize;
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];

    for line in step.lines() {
        let l = line.trim();
        if l.contains("AXIS2_PLACEMENT_3D(") {
            placement_count += 1;
        }
        if l.contains("TOROIDAL_SURFACE(")
            || l.contains("SPHERICAL_SURFACE(")
            || l.contains("CYLINDRICAL_SURFACE(")
            || l.contains("CONICAL_SURFACE(")
        {
            analytic_surfaces += 1;
        }
        if l.contains("VERTEX_LOOP(") || l.contains("EDGE_LOOP('',())") || l.contains("EDGE_LOOP('', ())") {
            degenerate_loops += 1;
        }
        if let Some(pos) = l.find("CARTESIAN_POINT(") {
            let sub = &l[pos..];
            if let Some(open_p) = sub.find(",(") {
                let coords = &sub[open_p + 2..];
                if let Some(close_p) = coords.find(')') {
                    let parts: Vec<&str> = coords[..close_p].split(',').collect();
                    if parts.len() == 3 {
                        if let (Ok(x), Ok(y), Ok(z)) = (
                            parts[0].trim().parse::<f64>(),
                            parts[1].trim().parse::<f64>(),
                            parts[2].trim().parse::<f64>(),
                        ) {
                            if x.is_finite() && y.is_finite() && z.is_finite() {
                                cartesian_point_count += 1;
                                bmin[0] = bmin[0].min(x);
                                bmin[1] = bmin[1].min(y);
                                bmin[2] = bmin[2].min(z);
                                bmax[0] = bmax[0].max(x);
                                bmax[1] = bmax[1].max(y);
                                bmax[2] = bmax[2].max(z);
                            }
                        }
                    }
                }
            }
        }
    }

    let bbox_volume_cm3 = if cartesian_point_count > 0 {
        let dx = (bmax[0] - bmin[0]).max(0.0);
        let dy = (bmax[1] - bmin[1]).max(0.0);
        let dz = (bmax[2] - bmin[2]).max(0.0);
        (dx * dy * dz) / 1000.0
    } else {
        0.0
    };
    let passed = structural.valid_envelope
        && structural.dangling_refs == 0
        && structural.solid_count > 0
        && placement_count > 0
        && cartesian_point_count > 0
        && degenerate_loops == 0
        && (bbox_volume_cm3 > 0.0 || analytic_surfaces > 0);

    StepRoundtripReport {
        structural,
        placement_count,
        cartesian_point_count,
        degenerate_loops,
        bbox_min_mm: if cartesian_point_count > 0 { bmin } else { [0.0; 3] },
        bbox_max_mm: if cartesian_point_count > 0 { bmax } else { [0.0; 3] },
        bbox_volume_cm3,
        passed,
    }
}
