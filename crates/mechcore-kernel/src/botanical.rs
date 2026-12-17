//! High-precision procedural botanical geometry:
//! - Catmull-Rom variable-radius spline tube sweep with Bishop parallel transport frames
//! - Analytical serrated & V-folded botanical leaf prototype
//! - Deterministic phyllotaxis-inspired GPU instance scatter (zero external RNG crate)

use crate::mesh::{InstanceRecord, Mesh};
use crate::schema::ProceduralScatter;
use glam::{Quat, Vec3};
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};

const MAX_SCATTER_COUNT: u32 = 200_000;

/// Sampled point along a swept branch centerline used for leaf instancing.
#[derive(Debug, Clone)]
pub struct SplineSample {
    pub position: Vec3,
    pub tangent: Vec3,
    pub normal: Vec3,
    pub binormal: Vec3,
    pub radius: f32,
    /// Normalized parameter along the branch in `[0.0, 1.0]`.
    pub t: f32,
}

#[inline]
fn catmull_rom_vec3(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32) -> Vec3 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

#[inline]
fn catmull_rom_f32(r0: f32, r1: f32, r2: f32, r3: f32, t: f32) -> f32 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * r1)
        + (-r0 + r2) * t
        + (2.0 * r0 - 5.0 * r1 + 4.0 * r2 - r3) * t2
        + (-r0 + 3.0 * r1 - 3.0 * r2 + r3) * t3)
}

/// Sweeps a variable-radius circular cross-section along a Catmull-Rom spline using
/// rotation-minimizing (Bishop) frames to prevent unnatural twisting.
pub fn build_spline_tube_sweep(
    control_points: &[[f32; 3]],
    radii: &[f32],
    radial_segments: u32,
    subdivisions: u32,
    color: [u8; 3],
) -> (Mesh, Vec<SplineSample>) {
    let n_cp = control_points.len();
    if n_cp < 2 || radii.len() < n_cp {
        return (Mesh::new(), Vec::new());
    }
    let rad_seg = radial_segments.max(3) as usize;
    let sub = subdivisions.max(2) as usize;

    let pts: Vec<Vec3> = control_points.iter().map(|&p| Vec3::from_array(p)).collect();
    let seg_count = n_cp - 1;
    let total_rings = seg_count * sub + 1;

    // 1. Sample centerline positions & radii
    let mut ring_pos: Vec<Vec3> = Vec::with_capacity(total_rings);
    let mut ring_rad: Vec<f32> = Vec::with_capacity(total_rings);
    let mut ring_t: Vec<f32> = Vec::with_capacity(total_rings);

    for seg in 0..seg_count {
        let p1 = pts[seg];
        let p2 = pts[seg + 1];
        let p0 = if seg == 0 { p1 + (p1 - p2) } else { pts[seg - 1] };
        let p3 = if seg + 2 >= n_cp { p2 + (p2 - p1) } else { pts[seg + 2] };

        let r1 = radii[seg];
        let r2 = radii[seg + 1];
        let r0 = if seg == 0 { r1 } else { radii[seg - 1] };
        let r3 = if seg + 2 >= n_cp { r2 } else { radii[seg + 2] };

        let step_end = if seg + 1 == seg_count { sub + 1 } else { sub };
        for s in 0..step_end {
            let local_t = (s as f32) / (sub as f32);
            let global_t = ((seg * sub + s) as f32) / ((seg_count * sub) as f32);
            ring_pos.push(catmull_rom_vec3(p0, p1, p2, p3, local_t));
            ring_rad.push(catmull_rom_f32(r0, r1, r2, r3, local_t).max(0.15));
            ring_t.push(global_t);
        }
    }

    // 2. Compute tangents and parallel-transport (Bishop) frames
    let mut samples: Vec<SplineSample> = Vec::with_capacity(ring_pos.len());
    let mut prev_tangent = Vec3::Z;
    let mut prev_normal = Vec3::X;

    for i in 0..ring_pos.len() {
        let tangent = if i == 0 {
            (ring_pos[1] - ring_pos[0]).normalize_or_zero()
        } else if i + 1 == ring_pos.len() {
            (ring_pos[i] - ring_pos[i - 1]).normalize_or_zero()
        } else {
            (ring_pos[i + 1] - ring_pos[i - 1]).normalize_or_zero()
        };
        let tangent = if tangent.length_squared() < 1e-6 { Vec3::Z } else { tangent };

        let normal = if i == 0 {
            let up = if tangent.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
            up.cross(tangent).normalize_or_zero()
        } else {
            let q = Quat::from_rotation_arc(prev_tangent, tangent);
            let transported = q * prev_normal;
            // Re-orthogonalize against current tangent
            (transported - tangent * transported.dot(tangent)).normalize_or_zero()
        };
        let binormal = tangent.cross(normal).normalize_or_zero();

        samples.push(SplineSample {
            position: ring_pos[i],
            tangent,
            normal,
            binormal,
            radius: ring_rad[i],
            t: ring_t[i],
        });
        prev_tangent = tangent;
        prev_normal = normal;
    }

    // 3. Emit tube mesh with subtle bark color darkening at root and lightening at tips
    let n_rings = samples.len();
    let mut mesh = Mesh::with_capacity(n_rings * rad_seg + 2, (n_rings - 1) * rad_seg * 6 + rad_seg * 6);

    for sample in &samples {
        let shade = 0.85 + 0.25 * sample.t;
        let ring_color = [
            ((color[0] as f32) * shade).clamp(0.0, 255.0) as u8,
            ((color[1] as f32) * shade).clamp(0.0, 255.0) as u8,
            ((color[2] as f32) * shade).clamp(0.0, 255.0) as u8,
        ];
        for j in 0..rad_seg {
            let theta = TAU * (j as f32) / (rad_seg as f32);
            let (sin_t, cos_t) = theta.sin_cos();
            let n = (sample.normal * cos_t + sample.binormal * sin_t).normalize_or_zero();
            let p = sample.position + n * sample.radius;
            mesh.push_vertex(p.to_array(), n.to_array(), ring_color);
        }
    }

    for r in 0..(n_rings - 1) {
        let base0 = (r * rad_seg) as u32;
        let base1 = ((r + 1) * rad_seg) as u32;
        for j in 0..rad_seg {
            let next = (j + 1) % rad_seg;
            let a = base0 + j as u32;
            let b = base0 + next as u32;
            let c = base1 + next as u32;
            let d = base1 + j as u32;
            mesh.push_triangle(a, b, c);
            mesh.push_triangle(a, c, d);
        }
    }

    // End caps (base & tip)
    let first = &samples[0];
    let base_center = mesh.push_vertex(
        first.position.to_array(),
        (-first.tangent).to_array(),
        color,
    );
    for j in 0..rad_seg {
        let next = (j + 1) % rad_seg;
        mesh.push_triangle(base_center, next as u32, j as u32);
    }

    let last = &samples[n_rings - 1];
    let tip_ring_base = ((n_rings - 1) * rad_seg) as u32;
    let tip_center = mesh.push_vertex(last.position.to_array(), last.tangent.to_array(), color);
    for j in 0..rad_seg {
        let next = (j + 1) % rad_seg;
        mesh.push_triangle(tip_center, tip_ring_base + j as u32, tip_ring_base + next as u32);
    }

    (mesh, samples)
}

/// Generates an analytical single-leaf mesh prototype with:
/// - Ovate-lanceolate profile modulated by marginal serration (`serration_freq`)
/// - V-shaped midrib fold (`fold_angle_deg`)
/// - Longitudinal arch/curl (`curl_deg`)
/// - Midrib-to-margin RGB gradient (zero textures)
pub fn build_leaf_prototype(
    length: f32,
    width: f32,
    serration_freq: f32,
    fold_angle_deg: f32,
    curl_deg: f32,
    length_segments: u32,
    color: [u8; 3],
) -> Mesh {
    let min_serr_segs = if serration_freq > 0.0 && serration_freq.is_finite() {
        (serration_freq * 2.5).ceil().clamp(0.0, 1024.0) as u32
    } else {
        0
    };
    let segs = length_segments.max(3).max(min_serr_segs) as usize;
    let fold_rad = fold_angle_deg.to_radians();
    let curl_rad = curl_deg.to_radians();

    // Layout: base petiole point (0), then for i in 1..segs: (left, midrib, right), then tip point.
    let vtx_count = 2 + (segs - 1) * 3;
    let tri_count = 2 + (segs - 2) * 4 + 2;
    let mut mesh = Mesh::with_capacity(vtx_count, tri_count * 3);

    // Helper: longitudinal curve along +X with curl droop in -Z
    let spine_point = |u: f32| -> (f32, f32) {
        let x = length * u;
        let z = -0.35 * length * curl_rad.sin() * (u * u);
        (x, z)
    };

    let base_color = [
        ((color[0] as f32) * 0.78) as u8,
        ((color[1] as f32) * 0.82) as u8,
        ((color[2] as f32) * 0.75) as u8,
    ];
    let tip_color = [
        ((color[0] as f32) * 1.15).min(255.0) as u8,
        ((color[1] as f32) * 1.12).min(255.0) as u8,
        ((color[2] as f32) * 1.05).min(255.0) as u8,
    ];

    // Base vertex (index 0)
    let base_idx = mesh.push_vertex([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], base_color);

    // Intermediate rows: left, midrib, right
    let mut rows: Vec<(u32, u32, u32)> = Vec::with_capacity(segs - 1);
    for i in 1..segs {
        let u = (i as f32) / (segs as f32);
        let (x, z_spine) = spine_point(u);

        // Ovate profile * sawtooth/sinusoidal marginal serration
        let base_profile = (PI * u).sin().powf(0.75) * (1.0 - 0.12 * u);
        let serration = if serration_freq > 0.0 && u > 0.1 && u < 0.95 {
            1.0 + 0.16 * (serration_freq * PI * u).sin().abs()
        } else {
            1.0
        };
        let half_w = 0.5 * width * base_profile * serration;
        let y_out = half_w * fold_rad.cos();
        let z_lift = half_w * fold_rad.sin();

        let blend = u;
        let margin_c = [
            ((base_color[0] as f32) * (1.0 - blend) + (tip_color[0] as f32) * blend) as u8,
            ((base_color[1] as f32) * (1.0 - blend) + (tip_color[1] as f32) * blend) as u8,
            ((base_color[2] as f32) * (1.0 - blend) + (tip_color[2] as f32) * blend) as u8,
        ];
        let mid_c = [
            ((margin_c[0] as f32) * 0.88) as u8,
            ((margin_c[1] as f32) * 0.92) as u8,
            ((margin_c[2] as f32) * 0.85) as u8,
        ];

        let left_idx = mesh.push_vertex([x, y_out, z_spine + z_lift], [0.0, 0.0, 1.0], margin_c);
        let mid_idx = mesh.push_vertex([x, 0.0, z_spine], [0.0, 0.0, 1.0], mid_c);
        let right_idx = mesh.push_vertex([x, -y_out, z_spine + z_lift], [0.0, 0.0, 1.0], margin_c);
        rows.push((left_idx, mid_idx, right_idx));
    }

    // Tip vertex
    let (tx, tz) = spine_point(1.0);
    let tip_idx = mesh.push_vertex([tx, 0.0, tz], [0.0, 0.0, 1.0], tip_color);

    // Base triangles
    let (l0, m0, r0) = rows[0];
    mesh.push_triangle(base_idx, m0, l0);
    mesh.push_triangle(base_idx, r0, m0);

    // Strip quads along left and right halves of the V-folded blade
    for i in 0..(rows.len() - 1) {
        let (la, ma, ra) = rows[i];
        let (lb, mb, rb) = rows[i + 1];
        // Left half
        mesh.push_triangle(ma, mb, lb);
        mesh.push_triangle(ma, lb, la);
        // Right half
        mesh.push_triangle(ra, rb, mb);
        mesh.push_triangle(ra, mb, ma);
    }

    // Tip triangles
    let (ll, ml, rl) = rows[rows.len() - 1];
    mesh.push_triangle(ml, tip_idx, ll);
    mesh.push_triangle(rl, tip_idx, ml);

    // Recompute exact smooth area-weighted vertex normals from triangle geometry
    let mut accum = vec![Vec3::ZERO; mesh.vertex_count()];
    for tri in mesh.indices.chunks_exact(3) {
        let p0 = Vec3::from_array(mesh.positions[tri[0] as usize]);
        let p1 = Vec3::from_array(mesh.positions[tri[1] as usize]);
        let p2 = Vec3::from_array(mesh.positions[tri[2] as usize]);
        let fn_vec = (p1 - p0).cross(p2 - p0);
        accum[tri[0] as usize] += fn_vec;
        accum[tri[1] as usize] += fn_vec;
        accum[tri[2] as usize] += fn_vec;
    }
    for (i, n) in accum.into_iter().enumerate() {
        let unit = n.normalize_or_zero();
        mesh.normals[i] = if unit.length_squared() > 1e-6 {
            unit.to_array()
        } else {
            [0.0, 0.0, 1.0]
        };
    }

    mesh
}

/// Fast deterministic SplitMix64 PRNG (zero external crates).
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15) }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    #[inline]
    fn range_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }
}

/// Deterministically scatters GPU leaf instances around specified spline branches.
pub fn generate_procedural_scatter(
    scatter: &ProceduralScatter,
    branch_map: &HashMap<String, Vec<SplineSample>>,
    prototype_index: u8,
) -> Result<Vec<InstanceRecord>, String> {
    let mut pool: Vec<&SplineSample> = Vec::new();
    for id in &scatter.branch_ids {
        let samples = branch_map
            .get(id)
            .ok_or_else(|| format!("InstancedScatter references unknown branch_id '{id}'"))?;
        for s in samples {
            if s.t >= scatter.t_min && s.t <= scatter.t_max {
                pool.push(s);
            }
        }
    }
    if pool.is_empty() {
        return Err("InstancedScatter branch pool is empty for given t_min/t_max".to_string());
    }

    let count = scatter.count.min(MAX_SCATTER_COUNT);
    let mut rng = SplitMix64::new(scatter.seed);
    let mut instances = Vec::with_capacity(count as usize);
    let golden_angle: f32 = 2.399_963_2; // ~137.508 deg phyllotaxis
    let along_span = scatter.radial_offset.abs() * 0.2;

    for idx in 0..count {
        let sample = pool[(rng.next_u64() as usize) % pool.len()];
        let az = (idx as f32) * golden_angle + rng.range_f32(-0.35, 0.35);
        let (sin_a, cos_a) = az.sin_cos();
        let radial_dir = (sample.normal * cos_a + sample.binormal * sin_a).normalize_or_zero();

        let dist = sample.radius + rng.range_f32(0.0, scatter.radial_offset);
        let along_jitter = rng.range_f32(-along_span, along_span);
        let pos = sample.position + radial_dir * dist + sample.tangent * along_jitter;

        // Orient leaf +X outward along canopy direction with natural upward/outward tilt
        let raw_aim = (radial_dir * 0.72 + sample.tangent * 0.45 + Vec3::Z * 0.35).normalize_or_zero();
        let aim = if raw_aim.length_squared() < 1e-6 { Vec3::X } else { raw_aim };
        let q_aim = Quat::from_rotation_arc(Vec3::X, aim);
        let q_roll = Quat::from_axis_angle(aim, rng.range_f32(-0.6, 0.6));
        let rot = (q_roll * q_aim).normalize();

        let s_uni = rng.range_f32(scatter.scale_range[0], scatter.scale_range[1]);
        let scale = [s_uni, s_uni * rng.range_f32(0.9, 1.1), s_uni];

        let j = scatter.color_jitter as f32;
        let color = [
            ((scatter.base_color[0] as f32) + rng.range_f32(-j, j)).clamp(0.0, 255.0) as u8,
            ((scatter.base_color[1] as f32) + rng.range_f32(-j, j)).clamp(0.0, 255.0) as u8,
            ((scatter.base_color[2] as f32) + rng.range_f32(-j, j)).clamp(0.0, 255.0) as u8,
        ];

        instances.push(InstanceRecord {
            prototype_index,
            position: pos.to_array(),
            rotation: rot.to_array(),
            scale,
            color,
        });
    }

    Ok(instances)
}
