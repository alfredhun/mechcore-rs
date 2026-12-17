//! Ring tori drilled parallel to their axis. The supports are analytic.
//! Each intersection is one shared 3D spline, tested against BOTH supports.
use super::{
    feature_op_id, fmt_id_list, step_escape, AssetDocument, FeatureOp, Mesh, PartBounds, StepWriter,
};
use crate::schema::{Axis3, BooleanKind};
use glam::{DVec2, DVec3};
use std::f64::consts::TAU;

const TOL: f64 = 1e-7; // mm, before STEP serialization
const LIMIT: usize = 512;

#[derive(Clone, Copy)]
struct Ring {
    center: DVec3,
    major: f64,
    minor: f64,
}

#[derive(Clone, Copy)]
struct Drill {
    xy: DVec2, // local to ring center
    radius: f64,
    segments: usize,
    cut: Cut,
}

#[derive(Clone, Copy)]
enum Cut {
    Through,
    Blind { upper: bool, floor: f64 },
    // One rim is cut open, the other remains a complete circle.
    Notch { outer: bool, half: f64 },
}

impl Drill {
    fn middle(self) -> f64 {
        let phi = self.xy.y.atan2(self.xy.x);
        if matches!(self.cut, Cut::Notch { outer: true, .. }) {
            phi + std::f64::consts::PI
        } else {
            phi
        }
    }
}

type Span = [DVec3; 6];

// The product of two degree-n Bernstein polynomials has degree 2n.
// Bounding all its coefficients bounds the entire interval, not just samples.
fn square<const N: usize, const M: usize>(v: [f64; N]) -> [f64; M] {
    debug_assert_eq!(M, 2 * N - 1);
    let mut c = [1.; M];
    for i in 1..M {
        c[i] = c[i - 1] * (M - i) as f64 / i as f64;
    }
    let mut b = [1.; N];
    for i in 1..N {
        b[i] = b[i - 1] * (N - i) as f64 / i as f64;
    }
    let mut out = [0.; M];
    for i in 0..N {
        for j in 0..N {
            out[i + j] += v[i] * v[j] * b[i] * b[j];
        }
    }
    for i in 0..M {
        out[i] /= c[i];
    }
    out
}

impl Ring {
    // Position, first and second derivatives of the upper intersection.
    // x,y follow the cutter. z^2 = r^2 - (hypot(x,y)-R)^2.
    fn jet(self, h: Drill, t: f64) -> [DVec3; 3] {
        // At a rim crossing z as a function of cutter angle has a square
        // root endpoint. Use theta=middle-half*cos(t), t in [0,pi], so z
        // is regular and its one-sided tangent is available analytically.
        let (angle, speed, accel) = match h.cut {
            Cut::Notch { half, .. } => {
                (h.middle() - half * t.cos(), half * t.sin(), half * t.cos())
            }
            _ => (t, 1., 0.),
        };
        let (s, c) = angle.sin_cos();
        let offset = DVec2::new(c, s) * h.radius;
        let xy = h.xy + offset;
        let dv = DVec2::new(-offset.y, offset.x);
        let rho = xy.length();
        let d = rho - self.major;
        let dr = xy.dot(dv) / rho;
        let ddr = (dv.length_squared() - xy.dot(offset) - dr * dr) / rho;
        if matches!(h.cut, Cut::Notch { .. }) && (t == 0. || t == TAU * 0.5) {
            let dz = (-d * dr * accel).sqrt().copysign(accel);
            return [xy.extend(0.), DVec3::Z * dz, (dv * accel).extend(0.)];
        }
        let z = ((self.minor - d) * (self.minor + d)).sqrt();
        let dz = -d * dr / z;
        let ddz = -(dr * dr + d * ddr + dz * dz) / z;
        [
            xy.extend(z),
            dv.extend(dz) * speed,
            (-offset).extend(ddz) * speed * speed + dv.extend(dz) * accel,
        ]
    }

    fn within_tolerance(self, h: Drill, p: Span) -> bool {
        if !p.iter().all(|q| q.is_finite() && q.z >= 0.) {
            return false;
        }
        let x2 = square::<6, 11>(p.map(|q| q.x - h.xy.x));
        let y2 = square::<6, 11>(p.map(|q| q.y - h.xy.y));
        if (0..11).any(|i| (x2[i] + y2[i] - h.radius * h.radius).abs() > TOL * h.radius) {
            return false;
        }
        let x2 = square::<6, 11>(p.map(|q| q.x));
        let y2 = square::<6, 11>(p.map(|q| q.y));
        let z2 = square::<6, 11>(p.map(|q| q.z));
        let r = self.major;
        let a = self.minor;
        // Q = ((rho^2 + z^2 - R^2 - r^2)/(2R))^2 + z^2 - r^2
        //   = ((rho-R)^2 + z^2 - r^2) * ((rho+R)^2 + z^2 - r^2)/(4R^2).
        // The second factor is at least (1-(r/R)^2)/4 for any rho>=0.
        let q2 = square::<11, 21>(std::array::from_fn(|i| {
            (x2[i] + y2[i] + z2[i] - r * r - a * a) / (2. * r)
        }));
        // Elevate z^2 from degree 10 to degree 20 using z(t) of degree 10.
        let mut z = [0.; 11];
        for i in 0..6 {
            z[i] = p[i].z;
        }
        for n in 6..=10 {
            for i in (1..=n).rev() {
                let t = i as f64 / n as f64;
                z[i] = t * z[i - 1] + (1. - t) * z[i];
            }
        }
        let zz = square::<11, 21>(z);
        let bound = TOL * a * (1. - (a / r).powi(2)) * 0.25;
        (0..21).all(|i| (q2[i] + zz[i] - a * a).abs() <= bound)
    }

    fn spans(self, h: Drill) -> Option<Vec<(f64, Span)>> {
        let mut out = Vec::new();
        let end = if matches!(h.cut, Cut::Notch { .. }) {
            TAU * 0.5
        } else {
            TAU
        };
        let mut stack = vec![(0., end, 0u32)];
        while let Some((t0, t1, depth)) = stack.pop() {
            let dt = t1 - t0;
            let [p, v, a] = self.jet(h, t0);
            let [q, w, b] = self.jet(h, if t1 == TAU { 0. } else { t1 });
            let span = [
                p,
                p + v * (dt / 5.),
                p + v * (2. * dt / 5.) + a * (dt * dt / 20.),
                q - w * (2. * dt / 5.) + b * (dt * dt / 20.),
                q - w * (dt / 5.),
                q,
            ];
            if depth >= 3 && self.within_tolerance(h, span) {
                out.push((t1, span));
                if out.len() > LIMIT {
                    return None;
                }
            } else {
                if depth >= 16 {
                    return None;
                }
                let m = (t0 + t1) * 0.5;
                stack.push((m, t1, depth + 1));
                stack.push((t0, m, depth + 1));
            }
        }
        Some(out)
    }
}

fn point(w: &mut StepWriter, p: DVec3) -> usize {
    w.emit(&format!(
        "CARTESIAN_POINT('',({:.12},{:.12},{:.12}))",
        p.x, p.y, p.z
    ))
}

fn axis(w: &mut StepWriter, p: DVec3, reference: DVec2) -> usize {
    let origin = point(w, p);
    let z = w.emit("DIRECTION('',(0.,0.,1.))");
    let x = w.emit(&format!(
        "DIRECTION('',({:.12},{:.12},0.))",
        reference.x, reference.y
    ));
    w.emit(&format!("AXIS2_PLACEMENT_3D('',#{origin},#{z},#{x})"))
}

fn closed_edge(w: &mut StepWriter, start: usize, curve: usize) -> usize {
    let vertex = w.emit(&format!("VERTEX_POINT('',#{start})"));
    w.emit(&format!("EDGE_CURVE('',#{vertex},#{vertex},#{curve},.T.)"))
}

fn boundary(w: &mut StepWriter, edge: usize, forward: bool, outer: bool) -> usize {
    let use_id = w.oriented_edge(edge, forward);
    let lp = w.edge_loop(&[use_id]);
    if outer {
        w.face_outer_bound(lp, true)
    } else {
        w.face_bound(lp, true)
    }
}

fn spline(
    w: &mut StepWriter,
    center: DVec3,
    spans: &[(f64, Span)],
    sign: f64,
    ends: Option<[usize; 2]>,
) -> usize {
    let mut poles = Vec::with_capacity(spans.len() * 5 + 1);
    let mut knots = vec!["0.".to_owned()];
    let mut mult = vec!["6"];
    for (i, &(t, span)) in spans.iter().enumerate() {
        for p in &span[usize::from(!poles.is_empty())..] {
            poles.push(point(w, center + DVec3::new(p.x, p.y, sign * p.z)));
        }
        knots.push(format!("{t:.14}"));
        mult.push(if i + 1 == spans.len() { "6" } else { "5" });
    }
    let closed = if ends.is_some() { ".F." } else { ".T." };
    let curve =
        w.emit(&format!(
        "B_SPLINE_CURVE_WITH_KNOTS('',5,({}),.UNSPECIFIED.,{closed},.F.,({}),({}),.UNSPECIFIED.)",
        fmt_id_list(&poles),mult.join(","),knots.join(",")
    ));
    if let Some([v0, v1]) = ends {
        w.emit(&format!("EDGE_CURVE('',#{v0},#{v1},#{curve},.T.)"))
    } else {
        closed_edge(w, poles[0], curve)
    }
}

fn pair_bound(w: &mut StepWriter, e1: (usize, bool), e2: (usize, bool), outer: bool) -> usize {
    let a = w.oriented_edge(e1.0, e1.1);
    let b = w.oriented_edge(e2.0, e2.1);
    let wire = w.edge_loop(&[a, b]);
    if outer {
        w.face_outer_bound(wire, true)
    } else {
        w.face_bound(wire, true)
    }
}

// A side breakthrough has two open trims meeting at the equator. Keep
// the long arc of that equator and share its endpoints across all faces.
fn write_notch(
    w: &mut StepWriter,
    name: &str,
    ring: Ring,
    h: Drill,
    spans: &[(f64, Span)],
    outer: bool,
) -> usize {
    let reference = -h.xy.normalize();
    let ax = axis(w, ring.center, reference);
    let torus = w.emit(&format!(
        "TOROIDAL_SURFACE('',#{ax},{:.12},{:.12})",
        ring.major, ring.minor
    ));
    let (s, c) = h.middle().sin_cos();
    let cx = axis(w, ring.center + h.xy.extend(0.), DVec2::new(-c, -s));
    let cyl = w.emit(&format!("CYLINDRICAL_SURFACE('',#{cx},{:.12})", h.radius));
    let ends = [spans[0].1[0], spans.last().unwrap().1[5]].map(|p| {
        let pt = point(w, ring.center + p);
        w.emit(&format!("VERTEX_POINT('',#{pt})"))
    });
    let top = spline(w, ring.center, spans, 1., Some(ends));
    let bot = spline(w, ring.center, spans, -1., Some(ends));
    let [v0, v1] = if outer { ends } else { [ends[1], ends[0]] };
    let delta = if outer { ring.minor } else { -ring.minor };
    let arc = w.emit(&format!("CIRCLE('',#{ax},{:.12})", ring.major + delta));
    let arc_edge = w.emit(&format!("EDGE_CURVE('',#{v0},#{v1},#{arc},.T.)"));
    let full = w.emit(&format!("CIRCLE('',#{ax},{:.12})", ring.major - delta));
    let pt = point(w, ring.center + reference.extend(0.) * (ring.major - delta));
    let other = closed_edge(w, pt, full);
    let mut upper = [
        pair_bound(w, (arc_edge, outer), (top, false), outer),
        boundary(w, other, !outer, !outer),
    ];
    let mut lower = [
        pair_bound(w, (arc_edge, !outer), (bot, true), outer),
        boundary(w, other, outer, !outer),
    ];
    if !outer {
        upper.swap(0, 1);
        lower.swap(0, 1);
    }
    let wall = pair_bound(w, (top, true), (bot, false), true);
    let faces = [
        w.advanced_face(&upper, torus, true),
        w.advanced_face(&lower, torus, true),
        w.advanced_face(&[wall], cyl, false),
    ];
    solid(w, name, &faces)
}

fn write_body(
    w: &mut StepWriter,
    name: &str,
    ring: Ring,
    bores: &[(Drill, Vec<(f64, Span)>)],
) -> usize {
    if let Cut::Notch { outer, .. } = bores[0].0.cut {
        return write_notch(w, name, ring, bores[0].0, &bores[0].1, outer);
    }
    let reference = -bores[0].0.xy.normalize();
    let ax = axis(w, ring.center, reference);
    let torus = w.emit(&format!(
        "TOROIDAL_SURFACE('',#{ax},{:.12},{:.12})",
        ring.major, ring.minor
    ));
    let mut upper = Vec::new();
    let mut lower = Vec::new();
    for (i, r) in [ring.major + ring.minor, ring.major - ring.minor]
        .into_iter()
        .enumerate()
    {
        let circle = w.emit(&format!("CIRCLE('',#{ax},{r:.12})"));
        let start = point(w, ring.center + reference.extend(0.) * r);
        let edge = closed_edge(w, start, circle);
        upper.push(boundary(w, edge, i == 0, i == 0));
        lower.push(boundary(w, edge, i != 0, i == 0));
    }
    let mut faces = Vec::new();
    for (h, spans) in bores {
        let c = ring.center + h.xy.extend(0.);
        let ax = axis(w, c, DVec2::X);
        let cyl = w.emit(&format!("CYLINDRICAL_SURFACE('',#{ax},{:.12})", h.radius));
        let mut floor_edge = None;
        if let Cut::Blind {
            upper: from_above,
            floor,
        } = h.cut
        {
            let fc = c + DVec3::Z * floor;
            let fax = axis(w, fc, DVec2::X);
            let circle = w.emit(&format!("CIRCLE('',#{fax},{:.12})", h.radius));
            let pt = point(w, fc + DVec3::X * h.radius);
            let edge = closed_edge(w, pt, circle);
            let plane = w.emit(&format!("PLANE('',#{fax})"));
            let bound = boundary(w, edge, from_above, true);
            faces.push(w.advanced_face(&[bound], plane, from_above));
            floor_edge = Some((from_above, edge));
        }
        let top = if let Some((false, edge)) = floor_edge {
            edge
        } else {
            let edge = spline(w, ring.center, spans, 1., None);
            upper.push(boundary(w, edge, false, false));
            edge
        };
        let bot = if let Some((true, edge)) = floor_edge {
            edge
        } else {
            let edge = spline(w, ring.center, spans, -1., None);
            lower.push(boundary(w, edge, true, false));
            edge
        };
        let wall = [boundary(w, bot, false, true), boundary(w, top, true, false)];
        faces.push(w.advanced_face(&wall, cyl, false));
    }
    faces.push(w.advanced_face(&upper, torus, true));
    faces.push(w.advanced_face(&lower, torus, true));
    solid(w, name, &faces)
}

fn solid(w: &mut StepWriter, name: &str, faces: &[usize]) -> usize {
    let shell = w.emit(&format!("CLOSED_SHELL('',({}))", fmt_id_list(faces)));
    w.emit(&format!(
        "MANIFOLD_SOLID_BREP('{}',#{shell})",
        step_escape(name)
    ))
}

// Check four angular sectors of a section inside the bore. A rejected Boolean
// can leave the original torus registered under the result ID.
fn has_wall(mesh: &Mesh, indices: &[u32], ring: Ring, h: Drill) -> bool {
    let margin = 2e-5_f64.max((ring.center.abs().max_element() + ring.major) * 1e-6);
    let inside = h.radius * (std::f64::consts::PI / h.segments as f64).cos() - margin;
    if inside <= margin * 10. {
        return false;
    }
    let level = if let Cut::Blind { upper, floor } = h.cut {
        let far = (h.xy.length() - ring.major).abs() + h.radius;
        let low = (ring.minor.powi(2) - far.powi(2)).sqrt();
        (floor + if upper { low } else { -low }) * 0.5
    } else {
        0.
    };
    let origin = ring.center + h.xy.extend(level);
    let mut mask = 0u8;
    for tri in indices.chunks_exact(3) {
        let [p, q, r] = [tri[0], tri[1], tri[2]]
            .map(|j| DVec3::from_array(mesh.positions[j as usize].map(f64::from)) - origin);
        if p.z.min(q.z).min(r.z) > 0. || p.z.max(q.z).max(r.z) < 0. {
            continue;
        }
        let n = (q - p).cross(r - p).normalize_or_zero();
        if n.z.abs() > 0.01 || n.dot(p) >= 0. {
            continue;
        }
        for (a, b) in [(p, q), (q, r), (r, p)] {
            if (a.z < 0.) == (b.z < 0.) {
                continue;
            }
            let pt = a.lerp(b, -a.z / (b.z - a.z)).truncate();
            let len = pt.length();
            if len < inside || len > h.radius + margin {
                continue;
            }
            let quadrant = if let Cut::Notch { half, .. } = h.cut {
                let t = (pt.y.atan2(pt.x) - h.middle() + 0.5 * TAU).rem_euclid(TAU) - 0.5 * TAU;
                if t.abs() > half {
                    continue;
                }
                (((t + half) * 2. / half) as usize).min(3)
            } else {
                usize::from(pt.x < 0.) + 2 * usize::from(pt.y < 0.)
            };
            mask |= 1 << quadrant;
        }
        if mask == 15 {
            return true;
        }
    }
    false
}

pub(super) fn export(
    w: &mut StepWriter,
    doc: &AssetDocument,
    result: &FeatureOp,
    part: &PartBounds,
    mesh: &Mesh,
) -> Option<usize> {
    if !matches!(
        result,
        FeatureOp::Boolean {
            op: BooleanKind::Subtract,
            ..
        }
    ) {
        return None;
    }
    let mut before = doc.ops.iter().position(|op| std::ptr::eq(op, result))?;
    let lookup = |n: usize, id: &str| {
        doc.ops[..n]
            .iter()
            .rposition(|op| feature_op_id(op) == Some(id))
    };
    let mut op = result;
    // Avoid allocating or expanding an array on ordinary plate cuts.
    let mut index = before;
    while let FeatureOp::Boolean {
        op: BooleanKind::Subtract,
        target_id,
        ..
    } = &doc.ops[index]
    {
        index = lookup(index, target_id)?;
    }
    if !matches!(doc.ops[index], FeatureOp::Torus { .. }) {
        return None;
    }
    let mut cutters = Vec::new();
    let ring = loop {
        match op {
            FeatureOp::Boolean {
                op: BooleanKind::Subtract,
                target_id,
                tool_id,
                ..
            } => {
                let i = lookup(before, tool_id)?;
                let pattern = &doc.ops[i];
                let (tool, count) = match pattern {
                    FeatureOp::PolarArray {
                        source_id,
                        count,
                        axis: Axis3::Z,
                        ..
                    }
                    | FeatureOp::LinearArray {
                        source_id, count, ..
                    } => (&doc.ops[lookup(i, source_id)?], *count as usize),
                    tool => (tool, 1),
                };
                let FeatureOp::Cylinder {
                    center,
                    height,
                    radius,
                    segments,
                    attach_on: None,
                    ..
                } = tool
                else {
                    return None;
                };
                if count == 0 || count > 64 - cutters.len() || *segments < 8 {
                    return None;
                }
                let pos = DVec3::from_array(center.map(f64::from));
                for j in 0..count {
                    let p = match pattern {
                        FeatureOp::PolarArray { center, .. } => {
                            let base = DVec3::from_array(center.map(f64::from));
                            let angle = TAU * j as f64 / count as f64;
                            base + glam::DQuat::from_rotation_z(angle) * (pos - base)
                        }
                        FeatureOp::LinearArray { step, .. } => {
                            pos + DVec3::from_array(step.map(f64::from)) * j as f64
                        }
                        _ => pos,
                    };
                    cutters.push((p, *height as f64, *radius as f64, *segments as usize));
                }
                before = lookup(before, target_id)?;
                op = &doc.ops[before];
            }
            FeatureOp::Torus {
                center,
                major_radius,
                minor_radius,
                attach_on: None,
                ..
            } => {
                break Ring {
                    center: DVec3::from_array(center.map(f64::from)),
                    major: *major_radius as f64,
                    minor: *minor_radius as f64,
                };
            }
            _ => return None,
        }
    };
    let indices = mesh
        .indices
        .get(part.index_offset..part.index_offset.checked_add(part.index_count)?)?;
    // At very large translations, f32 input precision can be coarser
    // than a hole. Do not promote an ambiguous wall.
    if cutters.is_empty()
        || ring.major <= ring.minor
        || ring.minor <= 0.
        || !ring.center.is_finite()
        || !(ring.major + ring.minor).is_finite()
        || ring.center.abs().max_element() + ring.major + ring.minor > 1e8
        || indices.iter().any(|&i| i as usize >= mesh.positions.len())
    {
        return None;
    }
    let single = cutters.len() == 1;
    let mut bores = Vec::<(Drill, Vec<(f64, Span)>)>::new();
    for (p, height, radius, segments) in cutters {
        let rel = p - ring.center;
        let xy = rel.truncate();
        let d = xy.length();
        let clearance = 1e-5_f64.max(ring.major * 1e-7);
        let far = (d - ring.major).abs() + radius;
        if radius <= clearance
            || d <= radius
            || !far.is_finite()
            || bores
                .iter()
                .any(|(other, _)| xy.distance(other.xy) <= radius + other.radius + clearance)
        {
            return None;
        }
        let lo = rel.z - height * 0.5;
        let hi = rel.z + height * 0.5;
        let cut = if far < ring.minor - clearance {
            let low = ((ring.minor - far) * (ring.minor + far)).sqrt();
            if lo <= -ring.minor && hi >= ring.minor {
                Cut::Through
            } else if hi >= ring.minor && lo.abs() < low - clearance {
                Cut::Blind {
                    upper: true,
                    floor: lo,
                }
            } else if lo <= -ring.minor && hi.abs() < low - clearance {
                Cut::Blind {
                    upper: false,
                    floor: hi,
                }
            } else {
                return None;
            }
        } else if single && lo <= -ring.minor && hi >= ring.minor {
            let inner = ring.major - ring.minor;
            let outer = ring.major + ring.minor;
            let breaks_outer = d + radius > outer + clearance
                && d - radius < outer - clearance
                && d - radius > inner + clearance;
            let breaks_inner = d - radius < inner - clearance
                && d + radius > inner + clearance
                && d + radius < outer - clearance;
            if !(breaks_outer || breaks_inner) {
                return None;
            }
            let rim = if breaks_outer { outer } else { inner };
            let cos = (rim * rim - d * d - radius * radius) / (2. * d * radius);
            let half = if breaks_outer {
                (-cos).acos()
            } else {
                cos.acos()
            };
            if !half.is_finite() || half < 1e-3 {
                return None;
            }
            Cut::Notch {
                outer: breaks_outer,
                half,
            }
        } else {
            return None;
        };
        let h = Drill {
            xy,
            radius,
            segments,
            cut,
        };
        if !has_wall(mesh, indices, ring, h) {
            return None;
        }
        bores.push((h, ring.spans(h)?));
    }
    Some(write_body(w, &part.id, ring, &bores))
}
