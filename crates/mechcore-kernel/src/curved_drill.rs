//! Local subtraction of separated vertical polygonal drills. The cutter must
//! match the cylinder generator's connectivity. Clip each wall segment to
//! projected stock triangles, then reuse its endpoints on both surfaces.
//! Ambiguous projections, partial floors and overlapping ranges go to Manifold.
use super::geo_kernel::GeoMesh;
use super::geo_kernel::AdaptiveTol;
use glam::{DVec2, DVec3};
use spade::{ConstrainedDelaunayTriangulation, Point2, Triangulation};
use std::collections::HashMap;

type Tint = ([u8; 3], u8);
type Rim = Vec<(f64, u32)>;
struct Drill {
    ring: Vec<DVec2>,
    normals: Vec<DVec3>,
    min: DVec2,
    max: DVec2,
    floor: Option<(f64, bool)>, // true: top opening
    tint: Tint,
    rims: Vec<[Rim; 2]>,
}
fn point(m: &GeoMesh, i: usize) -> DVec3 {
    DVec3::from_array(m.positions[i])
}
fn tint(m: &GeoMesh, i: usize) -> Tint {
    (m.colors[i], m.material_ids[i])
}
fn complete(m: &GeoMesh) -> bool {
    let n = m.positions.len();
    m.normals.len() == n
        && m.colors.len() == n
        && m.material_ids.len() == n
        && m.indices.len() % 3 == 0
        && m.indices.iter().all(|&i| (i as usize) < n)
        && m.positions
            .iter()
            .chain(&m.normals)
            .flatten()
            .all(|x| x.is_finite())
}
fn drills(tool: &GeoMesh, lo: f64, hi: f64) -> Option<Vec<Drill>> {
    let mut v = 0usize;
    let mut offset = 0;
    let mut result = Vec::new();
    while v < tool.vertex_count() {
        // The wrap-around wall triangle ends at the first upper vertex.
        let n = tool
            .indices
            .get(offset..)?
            .chunks_exact(6)
            .take(512)
            .position(|t| t[2] as usize == v + 1)?
            + 1;
        if n < 6 || v + 4 * n + 2 > tool.vertex_count() || result.len() >= 32 {
            return None;
        }
        let ids = tool.indices.get(offset..offset + 12 * n)?;
        let top = v + 2 * n;
        let bottom = top + n + 1;
        let (z0, z1) = (point(tool, v).z, point(tool, v + 1).z);
        let floor = if z0 < lo && z1 > hi {
            None
        } else if z0 > lo && z0 < hi && z1 > hi {
            Some((z0, true))
        } else if z1 > lo && z1 < hi && z0 < lo {
            Some((z1, false))
        } else {
            return None;
        };
        let center = point(tool, top).truncate();
        if point(tool, bottom) != center.extend(z0) || point(tool, top).z != z1 {
            return None;
        }
        let mut ring = Vec::with_capacity(n);
        let mut normals = Vec::with_capacity(n);
        let mut min = center;
        let mut max = center;
        let color = tint(tool, v);
        for i in 0..n {
            let j = (i + 1) % n;
            let a = v + 2 * i;
            let b = v + 2 * j;
            if ids[i * 6..i * 6 + 6] != [a, b, b + 1, a, b + 1, a + 1].map(|x| x as u32)
                || ids[6 * n + i * 3..6 * n + i * 3 + 3]
                    != [top, top + 1 + i, top + 1 + j].map(|x| x as u32)
                || ids[9 * n + i * 3..9 * n + i * 3 + 3]
                    != [bottom, bottom + 1 + j, bottom + 1 + i].map(|x| x as u32)
            {
                return None;
            }
            let p = point(tool, a).truncate();
            if point(tool, a) != p.extend(z0)
                || point(tool, a + 1) != p.extend(z1)
                || point(tool, top + 1 + i) != p.extend(z1)
                || point(tool, bottom + 1 + i) != p.extend(z0)
            {
                return None;
            }
            normals.push(-DVec3::from_array(tool.normals[a]));
            min = min.min(p);
            max = max.max(p);
            ring.push(p);
        }
        if (v..v + 4 * n + 2).any(|j| tint(tool, j) != color) {
            return None;
        }
        // Strict convexity and a single revolution around the cap center.
        let mut wraps = 0;
        for i in 0..n {
            let (a, b, c) = (ring[i], ring[(i + 1) % n], ring[(i + 2) % n]);
            if (b - a).perp_dot(c - b) <= 0. || (b - a).perp_dot(center - a) <= 0. {
                return None;
            }
            if a.y <= center.y && b.y > center.y {
                wraps += 1
            }
        }
        if wraps != 1
            || result
                .iter()
                .any(|d: &Drill| d.max.cmpge(min).all() && max.cmpge(d.min).all())
        {
            return None;
        }
        result.push(Drill {
            ring,
            normals,
            min,
            max,
            floor,
            tint: color,
            rims: vec![[vec![], vec![]]; n],
        });
        offset += 12 * n;
        v += 4 * n + 2;
    }
    (offset == tool.indices.len() && !result.is_empty()).then_some(result)
}
impl Drill {
    fn contains(&self, p: DVec2) -> bool {
        self.ring.iter().enumerate().all(|(i, &a)| {
            let b = self.ring[(i + 1) % self.ring.len()];
            (b - a).perp_dot(p - a) >= 0.
        })
    }

    fn cut(
        &mut self,
        stock: &GeoMesh,
        out: &mut GeoMesh,
        ids: [u32; 3],
        xyz: [DVec3; 3],
        shared: &mut HashMap<[i64; 3], u32>,
        grid: f64,
    ) -> Option<()> {
        let [a, b, c] = xyz.map(|v| v.truncate());
        let det = (b - a).perp_dot(c - a);
        if det.abs() < 1e-14 {
            return None;
        }
        let up = det > 0.;
        if let Some((z, open_up)) = self.floor {
            let side = xyz.map(|v| if open_up { v.z - z } else { z - v.z });
            if side.iter().all(|&h| h < 0.) {
                out.indices.extend(ids);
                return Some(());
            }
            if open_up != up || side.iter().any(|&h| h <= 0.) {
                return None;
            }
        }
        let bary = |q: DVec2| {
            let v = (q - a).perp_dot(c - a) / det;
            let w = (b - a).perp_dot(q - a) / det;
            [1. - v - w, v, w]
        };
        let mut verts = vec![
            Point2::new(0., 0.),
            Point2::new(1., 0.),
            Point2::new(0., 1.),
        ];
        let mut local = ids.to_vec();
        let mut cuts = Vec::new();
        let mut vertex = |p: DVec2| -> Option<usize> {
            let [u, v, w] = bary(p);
            // Integer barycentric grid keeps boundary points collinear in the
            // reference triangle even when a shared edge is traversed backwards.
            let scale = (1u64 << 40) as f64;
            let mut y = (v * scale).round() / scale;
            let mut z = (w * scale).round() / scale;
            if v.abs() < 1e-10 {
                y = 0.
            }
            if w.abs() < 1e-10 {
                z = 0.
            }
            if u.abs() < 1e-10 {
                if z == 0. {
                    y = 1.
                } else {
                    z = 1. - y
                }
            }
            if y < 0. || z < 0. || y + z > 1. {
                return None;
            }
            let uv = Point2::new(y, z);
            if let Some(i) = verts.iter().position(|x| *x == uv) {
                return Some(i);
            }
            let blend = |[a, b, c]: [DVec3; 3]| a * u + b * v + c * w;
            let pos = blend(xyz);
            let key = (pos * grid).to_array().map(|x| x.round() as i64);
            let id = *shared.entry(key).or_insert_with(|| {
                let normal = blend(ids.map(|i| DVec3::from_array(stock.normals[i as usize])))
                    .normalize_or_zero();
                let (rgb, mat) = tint(stock, ids[0] as usize);
                out.push_vertex_with_mat(pos.to_array(), normal.to_array(), rgb, mat)
            });
            if local.contains(&id) {
                return None;
            }
            local.push(id);
            verts.push(uv);
            Some(verts.len() - 1)
        };
        let n = self.ring.len();
        let mut segments = Vec::new();
        for i in 0..n {
            let (p, q) = (self.ring[i], self.ring[(i + 1) % n]);
            let (mut l, mut r) = (0.0f64, 1.0f64);
            for (mut x, mut y) in bary(p).into_iter().zip(bary(q)) {
                if x.abs() < 1e-11 {
                    x = 0.
                }
                if y.abs() < 1e-11 {
                    y = 0.
                }
                if x < 0. && y < 0. {
                    r = -1.;
                    break;
                }
                if x < 0. {
                    l = l.max(x / (x - y))
                }
                if y < 0. {
                    r = r.min(x / (x - y))
                }
            }
            if r - l <= 1e-10 {
                continue;
            }
            let (u, v) = (vertex(p.lerp(q, l))?, vertex(p.lerp(q, r))?);
            if u == v {
                return None;
            }
            cuts.push([u, v]);
            segments.push((i, l, r, u, v));
        }
        if cuts.is_empty() {
            if !self.contains((a + b + c) / 3.) {
                out.indices.extend(ids)
            }
            return Some(());
        }
        if ids
            .iter()
            .any(|&i| tint(stock, i as usize) != tint(stock, ids[0] as usize))
        {
            return None;
        }
        for (i, l, r, u, v) in segments {
            self.rims[i][up as usize].extend([(l, local[u]), (r, local[v])]);
        }
        let mut conflict = false;
        let count = cuts.len();
        let tri =
            ConstrainedDelaunayTriangulation::<_>::try_bulk_load_cdt(verts.clone(), cuts, |_| {
                conflict = true
            })
            .ok()?;
        if conflict || tri.num_vertices() != local.len() || tri.num_constraints() != count {
            return None;
        }
        for face in tri.inner_faces() {
            let ps = face.vertices().map(|v| v.position());
            let mut mid = DVec2::ZERO;
            let mut t = [0; 3];
            for (j, p) in ps.iter().enumerate() {
                t[j] = local[verts.iter().position(|x| x == p)?];
                mid += a + (b - a) * p.x + (c - a) * p.y;
            }
            if !self.contains(mid / 3.) {
                out.indices.extend(t)
            }
        }
        Some(())
    }

    fn walls(&mut self, out: &mut GeoMesh, area_eps_sq: f64) -> Option<()> {
        let n = self.ring.len();
        let (color, mat) = self.tint;
        let mut count = 0;
        let mut floor_ids = Vec::new();
        if let Some((z, up)) = self.floor {
            let normal = if up { DVec3::Z } else { -DVec3::Z };
            for &p in &self.ring {
                floor_ids.push(out.push_vertex_with_mat(
                    p.extend(z).to_array(),
                    normal.to_array(),
                    color,
                    mat,
                ))
            }
            for j in 2..n {
                let (u, v) = (floor_ids[j - 1], floor_ids[j]);
                if up {
                    out.push_triangle(floor_ids[0], u, v)
                } else {
                    out.push_triangle(floor_ids[0], v, u)
                }
            }
        }
        let mut wall = HashMap::new();
        for (i, rims) in self.rims.iter_mut().enumerate() {
            let j = (i + 1) % n;
            if let Some((_, up)) = self.floor {
                if !rims[(!up) as usize].is_empty() {
                    return None;
                }
                rims[(!up) as usize] = vec![(0., floor_ids[i]), (1., floor_ids[j])];
            }
            if rims.iter().all(|r| r.is_empty()) {
                continue;
            }
            for chain in rims.iter_mut() {
                chain.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                if chain.is_empty() || chain.len() % 2 != 0 {
                    return None;
                }
                for q in (1..chain.len() - 1).step_by(2) {
                    if chain[q].1 != chain[q + 1].1 || (chain[q].0 - chain[q + 1].0).abs() > 1e-8 {
                        return None;
                    }
                }
                chain.dedup_by_key(|p| p.1);
                if chain.len() < 2 {
                    return None;
                }
                for (t, id) in chain {
                    let p = out.positions[*id as usize];
                    *id = *wall.entry(*id).or_insert_with(|| {
                        let normal = self.normals[i]
                            .lerp(self.normals[j], *t)
                            .normalize_or_zero();
                        out.push_vertex_with_mat(p, normal.to_array(), color, mat)
                    });
                }
            }
            let [bot, top] = rims;
            if (top[0].0 - bot[0].0).abs() > 1e-8 || (top.last()?.0 - bot.last()?.0).abs() > 1e-8 {
                return None;
            }
            // Zipper the two monotone chains, checking vertical clearance at
            // every breakpoint. A notch can close at either endpoint.
            let (mut l, mut h) = (0usize, 0usize);
            while l + 1 < bot.len() || h + 1 < top.len() {
                let (a, b) = (top[h].1, bot[l].1);
                let direction = self.ring[j] - self.ring[i];
                let inward = DVec3::new(-direction.y, direction.x, 0.);
                let allowed = |c: u32| {
                    if a == b || a == c || b == c {
                        return true;
                    }
                    let [x, y, z] = [a, c, b].map(|k| point(out, k as usize));
                    let n64 = (y - x).cross(z - x);
                    if n64.dot(inward) <= 0. || n64.length_squared() <= area_eps_sq {
                        return false;
                    }
                    let round = |v: DVec3| {
                        DVec3::new((v.x as f32) as f64, (v.y as f32) as f64, (v.z as f32) as f64)
                    };
                    let n32 = (round(y) - round(x)).cross(round(z) - round(x));
                    n64.dot(n32) > 0.
                };
                // Near a notch, a chord between three successive vertices
                // on one rim can cross the exterior. Try the opposite diagonal.
                let next_top = top.get(h + 1).filter(|p| allowed(p.1));
                let next_bot = bot.get(l + 1).filter(|p| allowed(p.1));
                let c = match (next_top, next_bot) {
                    (Some(u), Some(v)) if u.0 > v.0 => {
                        l += 1;
                        v.1
                    }
                    (Some(u), _) => {
                        h += 1;
                        u.1
                    }
                    (None, Some(v)) => {
                        l += 1;
                        v.1
                    }
                    _ => return None,
                };
                if a == b || a == c || b == c {
                    continue;
                }
                out.push_triangle(a, c, b);
                count += 1;
            }
        }
        (count > 0).then_some(())
    }
}

pub(crate) fn subtract(stock: &GeoMesh, tool: &GeoMesh) -> Option<GeoMesh> {
    if stock.triangle_count() < 64 || !complete(tool) || !complete(stock) {
        return None;
    }
    let (lo, hi) = stock.compute_aabb();
    let mut holes = drills(tool, lo.z, hi.z)?;
    // Local drilling must not hide pre-existing openings.
    if !stock.audit_topology().is_watertight {
        return None;
    }
    let grid = 1e11 / (hi - lo).length().max(1.);
    if lo.abs().max(hi.abs()).max_element() * grid >= i64::MAX as f64 {
        return None;
    }
    let mut shared = HashMap::new();
    let mut out = stock.clone();
    out.indices.clear();
    out.topo = Default::default();
    for tri in stock.indices.chunks_exact(3) {
        let ids = [tri[0], tri[1], tri[2]];
        let p = ids.map(|i| point(stock, i as usize));
        let min = p[0].min(p[1]).min(p[2]).truncate();
        let max = p[0].max(p[1]).max(p[2]).truncate();
        let mut hits = holes
            .iter_mut()
            .filter(|d| d.max.cmpge(min).all() && max.cmpge(d.min).all());
        if let Some(hole) = hits.next() {
            if hits.next().is_some() {
                return None;
            }
            hole.cut(stock, &mut out, ids, p, &mut shared, grid)?;
        } else {
            out.indices.extend(ids)
        }
    }
    let tol = AdaptiveTol::from_aabb(lo, hi);
    let area_eps_sq = (tol.area_eps * 4.0) * (tol.area_eps * 4.0);
    for hole in &mut holes {
        hole.walls(&mut out, area_eps_sq)?
    }
    // Drop unused stock vertices so removed geometry cannot affect bounds.
    let mut used = vec![false; out.vertex_count()];
    for &i in &out.indices {
        used[i as usize] = true
    }
    let mut map = vec![0; used.len()];
    let mut len = 0;
    for (i, keep) in used.into_iter().enumerate() {
        if !keep {
            continue;
        }
        map[i] = len as u32;
        out.positions[len] = out.positions[i];
        out.normals[len] = out.normals[i];
        out.colors[len] = out.colors[i];
        out.material_ids[len] = out.material_ids[i];
        len += 1;
    }
    for i in &mut out.indices {
        *i = map[*i as usize]
    }
    out.positions.truncate(len);
    out.normals.truncate(len);
    out.colors.truncate(len);
    out.material_ids.truncate(len);
    if !out.renderable() || !out.audit_topology().is_watertight {
        return None;
    }
    let volume = out.signed_volume();
    (volume > 0. && volume < stock.signed_volume()).then_some(out)
}
