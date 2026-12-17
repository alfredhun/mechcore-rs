//! Exact Implicit Intersection Points (`Explicit`, `LPI`, `TPI`) & Indirect Predicates.
//!
//! Clean-room pure-Rust implementation of Attene's Indirect Predicates framework
//! ("Indirect Predicates for Geometric Constructions", CAD 2020) built directly on
//! MechCore's Shewchuk adaptive floating-point expansion arithmetic (`predicates.rs`).
//!
//! Eliminates double-rounding orientation flips on Boolean intersection vertices by
//! keeping Line-Plane Intersections (`Lpi`) and Three-Plane Intersections (`Tpi`) in
//! exact unevaluated homogeneous expansion form `(lx, ly, lz, d)` with `d > 0`, and
//! evaluating `orient2d_indirect`, `orient3d_indirect`, `cmp_lex_indirect`, and
//! `point_in_triangle_3d_indirect` with zero rounding error.

use crate::predicates::{
    compress, estimate, expansion_sum, orient2d_sign, orient3d_sign, scale_expansion, two_diff,
    two_product,
};
use std::cmp::Ordering;

/// Exact arbitrary-precision Shewchuk floating-point expansion.
#[derive(Debug, Clone)]
pub struct Expansion {
    pub comps: Vec<f64>,
}

impl Expansion {
    #[inline]
    pub fn zero() -> Self {
        Self { comps: Vec::new() }
    }

    #[inline]
    pub fn from_f64(x: f64) -> Self {
        if x == 0.0 {
            Self::zero()
        } else {
            Self { comps: vec![x] }
        }
    }

    #[inline]
    pub fn from_diff(a: f64, b: f64) -> Self {
        let (hi, lo) = two_diff(a, b);
        let mut comps = Vec::with_capacity(2);
        if lo != 0.0 {
            comps.push(lo);
        }
        if hi != 0.0 {
            comps.push(hi);
        }
        Self { comps }
    }

    #[inline]
    pub fn from_prod(a: f64, b: f64) -> Self {
        let (hi, lo) = two_product(a, b);
        let mut comps = Vec::with_capacity(2);
        if lo != 0.0 {
            comps.push(lo);
        }
        if hi != 0.0 {
            comps.push(hi);
        }
        Self { comps }
    }

    pub fn neg(&self) -> Self {
        Self {
            comps: self.comps.iter().map(|&v| -v).collect(),
        }
    }

    pub fn add(&self, other: &Self) -> Self {
        if self.comps.is_empty() {
            return other.clone();
        }
        if other.comps.is_empty() {
            return self.clone();
        }
        let mut buf = vec![0.0f64; self.comps.len() + other.comps.len() + 2];
        let n = expansion_sum(&self.comps, &other.comps, &mut buf);
        let mut out = vec![0.0f64; n.max(1)];
        let cn = compress(&buf[..n], &mut out);
        out.truncate(cn);
        if out.len() == 1 && out[0] == 0.0 {
            out.clear();
        }
        Self { comps: out }
    }

    pub fn sub(&self, other: &Self) -> Self {
        self.add(&other.neg())
    }

    pub fn scale_f64(&self, b: f64) -> Self {
        if b == 0.0 || self.comps.is_empty() {
            return Self::zero();
        }
        let mut buf = vec![0.0f64; self.comps.len() * 2 + 2];
        let n = scale_expansion(&self.comps, b, &mut buf);
        let mut out = vec![0.0f64; n.max(1)];
        let cn = compress(&buf[..n], &mut out);
        out.truncate(cn);
        if out.len() == 1 && out[0] == 0.0 {
            out.clear();
        }
        Self { comps: out }
    }

    pub fn mul(&self, other: &Self) -> Self {
        if self.comps.is_empty() || other.comps.is_empty() {
            return Self::zero();
        }
        let mut acc = Self::zero();
        for &b in &other.comps {
            if b != 0.0 {
                let term = self.scale_f64(b);
                acc = acc.add(&term);
            }
        }
        acc
    }

    /// Exact sign of the expansion (`-1`, `0`, or `+1`).
    /// In a compressed non-overlapping Shewchuk expansion, the sign equals the sign of the
    /// highest-magnitude (last non-zero) component.
    #[inline]
    pub fn sign(&self) -> i8 {
        for &v in self.comps.iter().rev() {
            if v > 0.0 {
                return 1;
            }
            if v < 0.0 {
                return -1;
            }
        }
        0
    }

    #[inline]
    pub fn to_f64(&self) -> f64 {
        if self.comps.is_empty() {
            0.0
        } else {
            estimate(&self.comps)
        }
    }
}

#[derive(Debug, Clone)]
struct ExpVec3 {
    x: Expansion,
    y: Expansion,
    z: Expansion,
}

impl ExpVec3 {
    fn diff_f64(a: [f64; 3], b: [f64; 3]) -> Self {
        Self {
            x: Expansion::from_diff(a[0], b[0]),
            y: Expansion::from_diff(a[1], b[1]),
            z: Expansion::from_diff(a[2], b[2]),
        }
    }

    fn cross(&self, o: &Self) -> Self {
        Self {
            x: self.y.mul(&o.z).sub(&self.z.mul(&o.y)),
            y: self.z.mul(&o.x).sub(&self.x.mul(&o.z)),
            z: self.x.mul(&o.y).sub(&self.y.mul(&o.x)),
        }
    }

    fn dot(&self, o: &Self) -> Expansion {
        self.x
            .mul(&o.x)
            .add(&self.y.mul(&o.y))
            .add(&self.z.mul(&o.z))
    }

    fn dot_f64(&self, p: [f64; 3]) -> Expansion {
        self.x
            .scale_f64(p[0])
            .add(&self.y.scale_f64(p[1]))
            .add(&self.z.scale_f64(p[2]))
    }
}

fn det3_exp(m: [[&Expansion; 3]; 3]) -> Expansion {
    let c0 = m[1][1].mul(m[2][2]).sub(&m[1][2].mul(m[2][1]));
    let c1 = m[1][0].mul(m[2][2]).sub(&m[1][2].mul(m[2][0]));
    let c2 = m[1][0].mul(m[2][1]).sub(&m[1][1].mul(m[2][0]));
    m[0][0]
        .mul(&c0)
        .sub(&m[0][1].mul(&c1))
        .add(&m[0][2].mul(&c2))
}

fn det4_exp(m: [[&Expansion; 4]; 4]) -> Expansion {
    let d0 = det3_exp([
        [m[1][1], m[1][2], m[1][3]],
        [m[2][1], m[2][2], m[2][3]],
        [m[3][1], m[3][2], m[3][3]],
    ]);
    let d1 = det3_exp([
        [m[1][0], m[1][2], m[1][3]],
        [m[2][0], m[2][2], m[2][3]],
        [m[3][0], m[3][2], m[3][3]],
    ]);
    let d2 = det3_exp([
        [m[1][0], m[1][1], m[1][3]],
        [m[2][0], m[2][1], m[2][3]],
        [m[3][0], m[3][1], m[3][3]],
    ]);
    let d3 = det3_exp([
        [m[1][0], m[1][1], m[1][2]],
        [m[2][0], m[2][1], m[2][2]],
        [m[3][0], m[3][1], m[3][2]],
    ]);
    m[0][0]
        .mul(&d0)
        .sub(&m[0][1].mul(&d1))
        .add(&m[0][2].mul(&d2))
        .sub(&m[0][3].mul(&d3))
}

/// Exact homogeneous coordinates `(lx / d, ly / d, lz / d)` normalized with strictly positive `d > 0`.
#[derive(Debug, Clone)]
pub struct HomogPointExact {
    pub lx: Expansion,
    pub ly: Expansion,
    pub lz: Expansion,
    pub d: Expansion,
}

impl HomogPointExact {
    #[inline]
    pub fn coord(&self, axis: usize) -> &Expansion {
        match axis {
            0 => &self.lx,
            1 => &self.ly,
            _ => &self.lz,
        }
    }

    pub fn approx_f64(&self) -> [f64; 3] {
        let df = self.d.to_f64();
        [
            self.lx.to_f64() / df,
            self.ly.to_f64() / df,
            self.lz.to_f64() / df,
        ]
    }
}

/// Exact 3D geometric point: explicit input vertex, Line-Plane Intersection (`Lpi`),
/// or Three-Plane Intersection (`Tpi`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ImplicitPoint3D {
    /// Explicit `f64` input vertex.
    Explicit([f64; 3]),
    /// Exact intersection of line `(p, q)` with plane `(r, s, t)`.
    Lpi {
        p: [f64; 3],
        q: [f64; 3],
        r: [f64; 3],
        s: [f64; 3],
        t: [f64; 3],
    },
    /// Exact intersection of three planes `(p1,p2,p3)`, `(q1,q2,q3)`, `(r1,r2,r3)`.
    Tpi {
        p1: [f64; 3],
        p2: [f64; 3],
        p3: [f64; 3],
        q1: [f64; 3],
        q2: [f64; 3],
        q3: [f64; 3],
        r1: [f64; 3],
        r2: [f64; 3],
        r3: [f64; 3],
    },
}

impl ImplicitPoint3D {
    /// Computes exact homogeneous coordinates `(lx, ly, lz, d)` normalized so `d > 0`.
    /// Returns `None` if the defining line/planes are parallel/degenerate (`d == 0`).
    pub fn to_homogeneous_exact(&self) -> Option<HomogPointExact> {
        match *self {
            ImplicitPoint3D::Explicit(p) => {
                if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                    return None;
                }
                Some(HomogPointExact {
                    lx: Expansion::from_f64(p[0]),
                    ly: Expansion::from_f64(p[1]),
                    lz: Expansion::from_f64(p[2]),
                    d: Expansion::from_f64(1.0),
                })
            }
            ImplicitPoint3D::Lpi { p, q, r, s, t } => {
                // Plane normal n = (s - r) x (t - r); line direction u = q - p.
                // X = p + ((r - p) · n / (u · n)) * u => lambda = p * d + num * u.
                let sr = ExpVec3::diff_f64(s, r);
                let tr = ExpVec3::diff_f64(t, r);
                let n = sr.cross(&tr);
                let u = ExpVec3::diff_f64(q, p);
                let d = u.dot(&n);
                let d_sign = d.sign();
                if d_sign == 0 {
                    return None;
                }
                let rp = ExpVec3::diff_f64(r, p);
                let num = rp.dot(&n);
                let lx = d.scale_f64(p[0]).add(&num.mul(&u.x));
                let ly = d.scale_f64(p[1]).add(&num.mul(&u.y));
                let lz = d.scale_f64(p[2]).add(&num.mul(&u.z));
                if d_sign > 0 {
                    Some(HomogPointExact { lx, ly, lz, d })
                } else {
                    Some(HomogPointExact {
                        lx: lx.neg(),
                        ly: ly.neg(),
                        lz: lz.neg(),
                        d: d.neg(),
                    })
                }
            }
            ImplicitPoint3D::Tpi {
                p1,
                p2,
                p3,
                q1,
                q2,
                q3,
                r1,
                r2,
                r3,
            } => {
                let n1 = ExpVec3::diff_f64(p2, p1).cross(&ExpVec3::diff_f64(p3, p1));
                let n2 = ExpVec3::diff_f64(q2, q1).cross(&ExpVec3::diff_f64(q3, q1));
                let n3 = ExpVec3::diff_f64(r2, r1).cross(&ExpVec3::diff_f64(r3, r1));
                let d = det3_exp([
                    [&n1.x, &n1.y, &n1.z],
                    [&n2.x, &n2.y, &n2.z],
                    [&n3.x, &n3.y, &n3.z],
                ]);
                let d_sign = d.sign();
                if d_sign == 0 {
                    return None;
                }
                let c1 = n1.dot_f64(p1);
                let c2 = n2.dot_f64(q1);
                let c3 = n3.dot_f64(r1);
                let lx = det3_exp([
                    [&c1, &n1.y, &n1.z],
                    [&c2, &n2.y, &n2.z],
                    [&c3, &n3.y, &n3.z],
                ]);
                let ly = det3_exp([
                    [&n1.x, &c1, &n1.z],
                    [&n2.x, &c2, &n2.z],
                    [&n3.x, &c3, &n3.z],
                ]);
                let lz = det3_exp([
                    [&n1.x, &n1.y, &c1],
                    [&n2.x, &n2.y, &c2],
                    [&n3.x, &n3.y, &c3],
                ]);
                if d_sign > 0 {
                    Some(HomogPointExact { lx, ly, lz, d })
                } else {
                    Some(HomogPointExact {
                        lx: lx.neg(),
                        ly: ly.neg(),
                        lz: lz.neg(),
                        d: d.neg(),
                    })
                }
            }
        }
    }

    /// Projects the exact implicit point to nearest `f64` coordinates (for rendering/export).
    pub fn approx_f64(&self) -> Option<[f64; 3]> {
        match *self {
            ImplicitPoint3D::Explicit(p) => Some(p),
            _ => self.to_homogeneous_exact().map(|h| h.approx_f64()),
        }
    }
}

/// Exact comparison of coordinate `axis` (`0=X, 1=Y, 2=Z`) between two implicit/explicit points.
pub fn cmp_coord_indirect(a: &ImplicitPoint3D, b: &ImplicitPoint3D, axis: usize) -> Option<Ordering> {
    if let (ImplicitPoint3D::Explicit(pa), ImplicitPoint3D::Explicit(pb)) = (a, b) {
        return pa[axis].partial_cmp(&pb[axis]);
    }
    let ha = a.to_homogeneous_exact()?;
    let hb = b.to_homogeneous_exact()?;
    // Both d > 0 => compare lx_a / d_a vs lx_b / d_b via sign(lx_a * d_b - lx_b * d_a).
    let diff = ha.coord(axis).mul(&hb.d).sub(&hb.coord(axis).mul(&ha.d));
    Some(match diff.sign() {
        s if s < 0 => Ordering::Less,
        s if s > 0 => Ordering::Greater,
        _ => Ordering::Equal,
    })
}

/// Exact 3D lexicographical ordering `(x, y, z)` between two arbitrary implicit/explicit points.
pub fn cmp_lex_indirect(a: &ImplicitPoint3D, b: &ImplicitPoint3D) -> Option<Ordering> {
    for axis in 0..3 {
        let ord = cmp_coord_indirect(a, b, axis)?;
        if ord != Ordering::Equal {
            return Some(ord);
        }
    }
    Some(Ordering::Equal)
}

/// Exact 2D orientation of three implicit/explicit points projected by dropping `drop_axis`
/// (`2` => XY, `0` => YZ, `1` => ZX). Returns `-1`, `0`, or `+1`.
pub fn orient2d_indirect(
    a: &ImplicitPoint3D,
    b: &ImplicitPoint3D,
    c: &ImplicitPoint3D,
    drop_axis: usize,
) -> Option<i8> {
    let (u_ax, v_ax) = match drop_axis {
        0 => (1, 2),
        1 => (2, 0),
        _ => (0, 1),
    };
    if let (
        ImplicitPoint3D::Explicit(pa),
        ImplicitPoint3D::Explicit(pb),
        ImplicitPoint3D::Explicit(pc),
    ) = (a, b, c)
    {
        return Some(orient2d_sign(
            [pa[u_ax], pa[v_ax]],
            [pb[u_ax], pb[v_ax]],
            [pc[u_ax], pc[v_ax]],
        ));
    }
    let ha = a.to_homogeneous_exact()?;
    let hb = b.to_homogeneous_exact()?;
    let hc = c.to_homogeneous_exact()?;
    // Since d_a, d_b, d_c > 0:
    // sign(orient2d(a, b, c)) = sign(det([[u_a, v_a, d_a], [u_b, v_b, d_b], [u_c, v_c, d_c]]))
    let det = det3_exp([
        [ha.coord(u_ax), ha.coord(v_ax), &ha.d],
        [hb.coord(u_ax), hb.coord(v_ax), &hb.d],
        [hc.coord(u_ax), hc.coord(v_ax), &hc.d],
    ]);
    Some(det.sign())
}

/// Exact 3D orientation of four implicit/explicit points (`orient3d(a, b, c, d)`).
/// Matches Shewchuk's sign convention: positive when `d` is below oriented plane `(a, b, c)`.
pub fn orient3d_indirect(
    a: &ImplicitPoint3D,
    b: &ImplicitPoint3D,
    c: &ImplicitPoint3D,
    d: &ImplicitPoint3D,
) -> Option<i8> {
    if let (
        ImplicitPoint3D::Explicit(pa),
        ImplicitPoint3D::Explicit(pb),
        ImplicitPoint3D::Explicit(pc),
        ImplicitPoint3D::Explicit(pd),
    ) = (a, b, c, d)
    {
        return Some(orient3d_sign(*pa, *pb, *pc, *pd));
    }
    let ha = a.to_homogeneous_exact()?;
    let hb = b.to_homogeneous_exact()?;
    let hc = c.to_homogeneous_exact()?;
    let hd = d.to_homogeneous_exact()?;
    // Shewchuk's orient3d(a,b,c,d) = det([a-d; b-d; c-d]) = -det([[a,1],[b,1],[c,1],[d,1]])?
    // Verify with a=(0,0,0), b=(1,0,0), c=(0,1,0), d=(0,0,1):
    // det([[0,0,0,1],[1,0,0,1],[0,1,0,1],[0,0,1,1]]) = -1 == orient3d(a,b,c,d)!
    let det = det4_exp([
        [&ha.lx, &ha.ly, &ha.lz, &ha.d],
        [&hb.lx, &hb.ly, &hb.lz, &hb.d],
        [&hc.lx, &hc.ly, &hc.lz, &hc.d],
        [&hd.lx, &hd.ly, &hd.lz, &hd.d],
    ]);
    Some(det.sign())
}

/// Exact coplanar point-in-triangle test for an implicit/explicit point `p` against
/// triangle `(a, b, c)` (inclusive of edges and vertices).
pub fn point_in_triangle_3d_indirect(
    p: &ImplicitPoint3D,
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> bool {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let nx = (ab[1] * ac[2] - ab[2] * ac[1]).abs();
    let ny = (ab[2] * ac[0] - ab[0] * ac[2]).abs();
    let nz = (ab[0] * ac[1] - ab[1] * ac[0]).abs();
    let drop_axis = if nz >= nx && nz >= ny {
        2
    } else if nx >= ny {
        0
    } else {
        1
    };

    let ea = ImplicitPoint3D::Explicit(a);
    let eb = ImplicitPoint3D::Explicit(b);
    let ec = ImplicitPoint3D::Explicit(c);

    let Some(s_tri) = orient2d_indirect(&ea, &eb, &ec, drop_axis) else {
        return false;
    };
    if s_tri == 0 {
        return false;
    }
    let Some(s1) = orient2d_indirect(&ea, &eb, p, drop_axis) else {
        return false;
    };
    let Some(s2) = orient2d_indirect(&eb, &ec, p, drop_axis) else {
        return false;
    };
    let Some(s3) = orient2d_indirect(&ec, &ea, p, drop_axis) else {
        return false;
    };
    (s1 == 0 || s1 == s_tri) && (s2 == 0 || s2 == s_tri) && (s3 == 0 || s3 == s_tri)
}

/// Exact predicate-certified segment-triangle intersection returning an unrounded `Lpi` point.
/// Returns `Some(ImplicitPoint3D::Lpi { .. })` when closed segment `[p, q]` strictly crosses
/// plane `(r, s, t)` and the exact crossing lies inside or on the boundary of triangle `(r, s, t)`.
pub fn segment_intersects_triangle_lpi(
    p: [f64; 3],
    q: [f64; 3],
    r: [f64; 3],
    s: [f64; 3],
    t: [f64; 3],
) -> Option<ImplicitPoint3D> {
    let sp = orient3d_sign(r, s, t, p);
    let sq = orient3d_sign(r, s, t, q);
    // Strict straddling of the triangle plane (both endpoints on opposite sides).
    if sp == 0 || sq == 0 || sp == sq {
        return None;
    }
    let lpi = ImplicitPoint3D::Lpi { p, q, r, s, t };
    if point_in_triangle_3d_indirect(&lpi, r, s, t) {
        Some(lpi)
    } else {
        None
    }
}
