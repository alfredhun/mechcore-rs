//! Pure-Rust `f64` analytical surface and 3D boundary curve recovery engine.
//!
//! Recovers exact `Plane`, `Cylinder`, `Cone`, `Sphere`, and `Torus` surfaces plus
//! `Line` and `Circle` (closed circles and circular arcs) boundary curves from any
//! `GeoMesh`, refines nonlinear quadrics/tori via Huber-weighted damped Gauss-Newton
//! (Levenberg-Marquardt), assigns deterministic semantic topological names (`<part>.<role>`
//! faces and canonical `"faceA|faceB"` edges), geometric tie-breaker signatures, and
//! per-entity fitting tolerances while preserving existing `FaceId` / `BooleanOrigin` lineage.

use crate::geo_kernel::{AdaptiveTol, GeoMesh};
use crate::topo_lineage::{
    canonical_edge_name, BooleanOrigin, CurveParam, EdgeId, FaceId, GeoSignature, SurfaceParam,
    TopoMap,
};
use glam::DVec3;
use std::collections::{HashMap, HashSet, VecDeque};
use std::f64::consts::FRAC_PI_2;

/// Constructs an arbitrary unit vector orthogonal to unit vector `n`.
#[inline]
pub(crate) fn ortho_ref_dir(n: DVec3) -> DVec3 {
    let helper = if n.z.abs() < 0.9 { DVec3::Z } else { DVec3::X };
    n.cross(helper).normalize_or_zero()
}

/// Robust Huber IRLS weight for outlier attenuation during Gauss-Newton fitting.
#[inline]
fn huber_weight(residual: f64, delta: f64) -> f64 {
    let a = residual.abs();
    if a <= delta {
        1.0
    } else {
        delta / a
    }
}

/// Solves a small symmetric/general `N x N` linear system `A x = b` via partial-pivoting
/// Gaussian elimination in `f64`. Returns `None` if singular.
fn solve_linear<const N: usize>(mut a: [[f64; N]; N], mut b: [f64; N]) -> Option<[f64; N]> {
    for col in 0..N {
        let mut pivot_row = col;
        let mut max_val = a[col][col].abs();
        for row in (col + 1)..N {
            let v = a[row][col].abs();
            if v > max_val {
                max_val = v;
                pivot_row = row;
            }
        }
        if max_val < 1e-14 {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }
        let piv = a[col][col];
        for row in (col + 1)..N {
            let factor = a[row][col] / piv;
            if factor == 0.0 {
                continue;
            }
            for k in col..N {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0f64; N];
    for i in (0..N).rev() {
        let mut sum = b[i];
        for k in (i + 1)..N {
            sum -= a[i][k] * x[k];
        }
        x[i] = sum / a[i][i];
        if !x[i].is_finite() {
            return None;
        }
    }
    Some(x)
}

/// Computes the 3 eigenvalues & eigenvectors of a `3x3` symmetric matrix using Jacobi rotations.
/// Returns `[(eigenvalue, eigenvector); 3]` sorted ascending by eigenvalue.
fn symmetric_eigen_3x3(mut m: [[f64; 3]; 3]) -> [(f64, DVec3); 3] {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..32 {
        let mut p = 0;
        let mut q = 1;
        let mut max_off = m[0][1].abs();
        if m[0][2].abs() > max_off {
            p = 0;
            q = 2;
            max_off = m[0][2].abs();
        }
        if m[1][2].abs() > max_off {
            p = 1;
            q = 2;
            max_off = m[1][2].abs();
        }
        if max_off < 1e-15 {
            break;
        }
        let diff = m[q][q] - m[p][p];
        let t = if diff.abs() < 1e-18 {
            1.0
        } else {
            let phi = diff / (2.0 * m[p][q]);
            let sign = if phi >= 0.0 { 1.0 } else { -1.0 };
            sign / (phi.abs() + (phi * phi + 1.0).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        let app = m[p][p];
        let aqq = m[q][q];
        let apq = m[p][q];
        m[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        m[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        m[p][q] = 0.0;
        m[q][p] = 0.0;

        for r in 0..3 {
            if r != p && r != q {
                let arp = m[r][p];
                let arq = m[r][q];
                m[r][p] = c * arp - s * arq;
                m[p][r] = m[r][p];
                m[r][q] = s * arp + c * arq;
                m[q][r] = m[r][q];
            }
        }
        for r in 0..3 {
            let vrp = v[r][p];
            let vrq = v[r][q];
            v[r][p] = c * vrp - s * vrq;
            v[r][q] = s * vrp + c * vrq;
        }
    }
    let mut out = [
        (m[0][0], DVec3::new(v[0][0], v[1][0], v[2][0]).normalize_or_zero()),
        (m[1][1], DVec3::new(v[0][1], v[1][1], v[2][1]).normalize_or_zero()),
        (m[2][2], DVec3::new(v[0][2], v[1][2], v[2][2]).normalize_or_zero()),
    ];
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out
}

/// Fits a 2D circle `(cx, cy, radius)` to 2D points via exact linear least squares.
fn fit_circle_2d(pts: &[(f64, f64)]) -> Option<(f64, f64, f64)> {
    if pts.len() < 3 {
        return None;
    }
    let mut a = [[0.0f64; 3]; 3];
    let mut b = [0.0f64; 3];
    for &(x, y) in pts {
        let row = [2.0 * x, 2.0 * y, 1.0];
        let rhs = x * x + y * y;
        for r in 0..3 {
            b[r] += row[r] * rhs;
            for c in 0..3 {
                a[r][c] += row[r] * row[c];
            }
        }
    }
    let sol = solve_linear(a, b)?;
    let (cx, cy, c) = (sol[0], sol[1], sol[2]);
    let r2 = c + cx * cx + cy * cy;
    if r2 <= 1e-16 || !r2.is_finite() {
        return None;
    }
    Some((cx, cy, r2.sqrt()))
}

/// Huber-weighted damped Gauss-Newton refinement for a 3D cylinder `(origin, axis, radius)`.
/// Returns `(origin_at_zmin, axis, radius, max_abs_residual)`.
fn refine_cylinder_gn(
    pts: &[DVec3],
    mut origin: DVec3,
    mut axis: DVec3,
    mut radius: f64,
    huber_delta: f64,
) -> (DVec3, DVec3, f64, f64) {
    let eval = |o: DVec3, ax: DVec3, r: f64| -> (f64, f64) {
        let mut sse = 0.0;
        let mut max_r = 0.0f64;
        for &p in pts {
            let rel = p - o;
            let radial = (rel - ax * rel.dot(ax)).length();
            let res = radial - r;
            let w = huber_weight(res, huber_delta);
            sse += w * res * res;
            max_r = max_r.max(res.abs());
        }
        (sse, max_r)
    };

    let mut lambda = 1e-3f64;
    let (mut cur_sse, mut cur_max) = eval(origin, axis, radius);
    if cur_max <= 1e-10 {
        return (origin, axis, radius, cur_max);
    }

    let eps = 1e-6f64;
    for _ in 0..12 {
        let u = ortho_ref_dir(axis);
        let v = axis.cross(u).normalize_or_zero();
        let mut jtj = [[0.0f64; 5]; 5];
        let mut jtr = [0.0f64; 5];

        for &p in pts {
            let rel = p - origin;
            let radial = (rel - axis * rel.dot(axis)).length();
            let r0 = radial - radius;
            let w = huber_weight(r0, huber_delta);

            let res_at = |o: DVec3, ax: DVec3, rad: f64| -> f64 {
                let d = p - o;
                (d - ax * d.dot(ax)).length() - rad
            };
            let ax_u = (axis + u * eps).normalize();
            let ax_v = (axis + v * eps).normalize();
            let jac = [
                (res_at(origin + u * eps, axis, radius) - r0) / eps,
                (res_at(origin + v * eps, axis, radius) - r0) / eps,
                (res_at(origin, ax_u, radius) - r0) / eps,
                (res_at(origin, ax_v, radius) - r0) / eps,
                -1.0,
            ];
            for row in 0..5 {
                jtr[row] -= w * jac[row] * r0;
                for col in 0..5 {
                    jtj[row][col] += w * jac[row] * jac[col];
                }
            }
        }
        for d in 0..5 {
            jtj[d][d] += lambda * (jtj[d][d].abs() + 1.0);
        }
        let Some(step) = solve_linear(jtj, jtr) else {
            break;
        };
        let cand_o = origin + u * step[0] + v * step[1];
        let cand_ax = (axis + u * step[2] + v * step[3]).normalize_or_zero();
        let cand_r = radius + step[4];
        if cand_ax.length_squared() < 0.5 || cand_r <= 1e-6 || !cand_r.is_finite() {
            lambda *= 10.0;
            continue;
        }
        let (new_sse, new_max) = eval(cand_o, cand_ax, cand_r);
        if new_sse < cur_sse {
            let rel_imp = (cur_sse - new_sse) / cur_sse.max(1e-24);
            origin = cand_o;
            axis = cand_ax;
            radius = cand_r;
            cur_sse = new_sse;
            cur_max = new_max;
            lambda = (lambda * 0.3).max(1e-9);
            if rel_imp < 1e-10 || cur_max < 1e-10 {
                break;
            }
        } else {
            lambda = (lambda * 5.0).min(1e6);
        }
    }

    // Re-anchor origin to minimum axial projection along refined axis.
    let mut z_min = f64::INFINITY;
    for &p in pts {
        z_min = z_min.min((p - origin).dot(axis));
    }
    origin += axis * z_min;
    (origin, axis, radius, cur_max)
}

/// Huber-weighted damped Gauss-Newton refinement for a 3D circular cone `(apex, axis, semi_angle)`.
/// Uses exact orthogonal signed distance `rho * cos(alpha) - h * sin(alpha)` (no `tan` singularity).
fn refine_cone_gn(
    pts: &[DVec3],
    mut apex: DVec3,
    mut axis: DVec3,
    mut semi_angle: f64,
    huber_delta: f64,
) -> (DVec3, DVec3, f64, f64) {
    let eval = |ap: DVec3, ax: DVec3, alpha: f64| -> (f64, f64) {
        let ca = alpha.cos();
        let sa = alpha.sin();
        let mut sse = 0.0;
        let mut max_r = 0.0f64;
        for &p in pts {
            let rel = p - ap;
            let h = rel.dot(ax);
            let rho = (rel - ax * h).length();
            let res = rho * ca - h * sa;
            let w = huber_weight(res, huber_delta);
            sse += w * res * res;
            max_r = max_r.max(res.abs());
        }
        (sse, max_r)
    };

    let mut lambda = 1e-3f64;
    let (mut cur_sse, mut cur_max) = eval(apex, axis, semi_angle);
    if cur_max <= 1e-10 {
        return (apex, axis, semi_angle, cur_max);
    }

    let eps = 1e-6f64;
    for _ in 0..14 {
        let u = ortho_ref_dir(axis);
        let v = axis.cross(u).normalize_or_zero();
        let mut jtj = [[0.0f64; 6]; 6];
        let mut jtr = [0.0f64; 6];

        let ca = semi_angle.cos();
        let sa = semi_angle.sin();
        for &p in pts {
            let res_at = |ap: DVec3, ax: DVec3, alpha: f64| -> f64 {
                let d = p - ap;
                let h = d.dot(ax);
                let rho = (d - ax * h).length();
                rho * alpha.cos() - h * alpha.sin()
            };
            let rel = p - apex;
            let h = rel.dot(axis);
            let rho = (rel - axis * h).length();
            let r0 = rho * ca - h * sa;
            let w = huber_weight(r0, huber_delta);

            let ax_u = (axis + u * eps).normalize();
            let ax_v = (axis + v * eps).normalize();
            let jac = [
                (res_at(apex + u * eps, axis, semi_angle) - r0) / eps,
                (res_at(apex + v * eps, axis, semi_angle) - r0) / eps,
                (res_at(apex + axis * eps, axis, semi_angle) - r0) / eps,
                (res_at(apex, ax_u, semi_angle) - r0) / eps,
                (res_at(apex, ax_v, semi_angle) - r0) / eps,
                -rho * sa - h * ca,
            ];
            for row in 0..6 {
                jtr[row] -= w * jac[row] * r0;
                for col in 0..6 {
                    jtj[row][col] += w * jac[row] * jac[col];
                }
            }
        }
        for d in 0..6 {
            jtj[d][d] += lambda * (jtj[d][d].abs() + 1.0);
        }
        let Some(step) = solve_linear(jtj, jtr) else {
            break;
        };
        let cand_apex = apex + u * step[0] + v * step[1] + axis * step[2];
        let cand_ax = (axis + u * step[3] + v * step[4]).normalize_or_zero();
        let cand_alpha = semi_angle + step[5];
        if cand_ax.length_squared() < 0.5
            || cand_alpha <= 0.005
            || cand_alpha >= FRAC_PI_2 - 0.005
            || !cand_alpha.is_finite()
        {
            lambda *= 10.0;
            continue;
        }
        let (new_sse, new_max) = eval(cand_apex, cand_ax, cand_alpha);
        if new_sse < cur_sse {
            let rel_imp = (cur_sse - new_sse) / cur_sse.max(1e-24);
            apex = cand_apex;
            axis = cand_ax;
            semi_angle = cand_alpha;
            cur_sse = new_sse;
            cur_max = new_max;
            lambda = (lambda * 0.3).max(1e-9);
            if rel_imp < 1e-10 || cur_max < 1e-10 {
                break;
            }
        } else {
            lambda = (lambda * 5.0).min(1e6);
        }
    }

    (apex, axis, semi_angle, cur_max)
}

/// Huber-weighted damped Gauss-Newton refinement for a 3D torus `(center, axis, major_r, minor_r)`.
fn refine_torus_gn(
    pts: &[DVec3],
    mut center: DVec3,
    mut axis: DVec3,
    mut major_r: f64,
    mut minor_r: f64,
    huber_delta: f64,
) -> (DVec3, DVec3, f64, f64, f64) {
    let eval = |c: DVec3, ax: DVec3, big_r: f64, small_r: f64| -> (f64, f64) {
        let mut sse = 0.0;
        let mut max_r = 0.0f64;
        for &p in pts {
            let rel = p - c;
            let h = rel.dot(ax);
            let rho = (rel - ax * h).length();
            let res = (rho - big_r).hypot(h) - small_r;
            let w = huber_weight(res, huber_delta);
            sse += w * res * res;
            max_r = max_r.max(res.abs());
        }
        (sse, max_r)
    };

    let mut lambda = 1e-3f64;
    let (mut cur_sse, mut cur_max) = eval(center, axis, major_r, minor_r);
    if cur_max <= 1e-10 {
        return (center, axis, major_r, minor_r, cur_max);
    }

    let eps = 1e-6f64;
    for _ in 0..16 {
        let u = ortho_ref_dir(axis);
        let v = axis.cross(u).normalize_or_zero();
        let mut jtj = [[0.0f64; 7]; 7];
        let mut jtr = [0.0f64; 7];

        for &p in pts {
            let res_at = |c: DVec3, ax: DVec3, big_r: f64, small_r: f64| -> f64 {
                let d = p - c;
                let h = d.dot(ax);
                let rho = (d - ax * h).length();
                (rho - big_r).hypot(h) - small_r
            };
            let r0 = res_at(center, axis, major_r, minor_r);
            let w = huber_weight(r0, huber_delta);

            let ax_u = (axis + u * eps).normalize();
            let ax_v = (axis + v * eps).normalize();
            let jac = [
                (res_at(center + u * eps, axis, major_r, minor_r) - r0) / eps,
                (res_at(center + v * eps, axis, major_r, minor_r) - r0) / eps,
                (res_at(center + axis * eps, axis, major_r, minor_r) - r0) / eps,
                (res_at(center, ax_u, major_r, minor_r) - r0) / eps,
                (res_at(center, ax_v, major_r, minor_r) - r0) / eps,
                (res_at(center, axis, major_r + eps, minor_r) - r0) / eps,
                -1.0,
            ];
            for row in 0..7 {
                jtr[row] -= w * jac[row] * r0;
                for col in 0..7 {
                    jtj[row][col] += w * jac[row] * jac[col];
                }
            }
        }
        for d in 0..7 {
            jtj[d][d] += lambda * (jtj[d][d].abs() + 1.0);
        }
        let Some(step) = solve_linear(jtj, jtr) else {
            break;
        };
        let cand_c = center + u * step[0] + v * step[1] + axis * step[2];
        let cand_ax = (axis + u * step[3] + v * step[4]).normalize_or_zero();
        let cand_big = major_r + step[5];
        let cand_small = minor_r + step[6];
        if cand_ax.length_squared() < 0.5
            || cand_small <= 1e-6
            || cand_big <= cand_small * 1.01
            || !cand_big.is_finite()
            || !cand_small.is_finite()
        {
            lambda *= 10.0;
            continue;
        }
        let (new_sse, new_max) = eval(cand_c, cand_ax, cand_big, cand_small);
        if new_sse < cur_sse {
            let rel_imp = (cur_sse - new_sse) / cur_sse.max(1e-24);
            center = cand_c;
            axis = cand_ax;
            major_r = cand_big;
            minor_r = cand_small;
            cur_sse = new_sse;
            cur_max = new_max;
            lambda = (lambda * 0.3).max(1e-9);
            if rel_imp < 1e-10 || cur_max < 1e-10 {
                break;
            }
        } else {
            lambda = (lambda * 5.0).min(1e6);
        }
    }

    (center, axis, major_r, minor_r, cur_max)
}

struct TriInfo {
    welded: [u32; 3],
    verts: [DVec3; 3],
    normal: DVec3,
    area: f64,
}

fn fit_plane(pts: &[DVec3], tris: &[&TriInfo], fit_tol: f64) -> Option<(SurfaceParam, f64)> {
    if tris.is_empty() || pts.len() < 3 {
        return None;
    }
    let mut n_sum = DVec3::ZERO;
    let mut centroid = DVec3::ZERO;
    let mut area_sum = 0.0;
    for t in tris {
        n_sum += t.normal * t.area;
        centroid += (t.verts[0] + t.verts[1] + t.verts[2]) * (t.area / 3.0);
        area_sum += t.area;
    }
    if area_sum <= 1e-18 {
        return None;
    }
    let normal = n_sum.normalize_or_zero();
    if normal.length_squared() < 0.5 {
        return None;
    }
    let origin = centroid / area_sum;

    let mut max_err = 0.0f64;
    for &p in pts {
        let d = (p - origin).dot(normal).abs();
        if d > fit_tol {
            return None;
        }
        max_err = max_err.max(d);
    }
    for t in tris {
        if t.normal.dot(normal) < 0.999 {
            return None;
        }
    }
    let ref_dir = ortho_ref_dir(normal);
    Some((
        SurfaceParam::Plane {
            origin: origin.to_array(),
            normal: normal.to_array(),
            ref_dir: ref_dir.to_array(),
        },
        max_err,
    ))
}

fn fit_sphere(pts: &[DVec3], tris: &[&TriInfo], fit_tol: f64) -> Option<(SurfaceParam, f64)> {
    if pts.len() < 6 || tris.len() < 8 {
        return None;
    }
    let mut a = [[0.0f64; 4]; 4];
    let mut b = [0.0f64; 4];
    for &p in pts {
        let row = [2.0 * p.x, 2.0 * p.y, 2.0 * p.z, 1.0];
        let rhs = p.length_squared();
        for r in 0..4 {
            b[r] += row[r] * rhs;
            for c in 0..4 {
                a[r][c] += row[r] * row[c];
            }
        }
    }
    let sol = solve_linear(a, b)?;
    let center = DVec3::new(sol[0], sol[1], sol[2]);
    let r2 = sol[3] + center.length_squared();
    if r2 <= 1e-12 || !r2.is_finite() {
        return None;
    }
    let radius = r2.sqrt();
    let rad_tol = fit_tol.max(radius * 2e-3);

    let mut max_err = 0.0f64;
    for &p in pts {
        let d = ((p - center).length() - radius).abs();
        if d > rad_tol {
            return None;
        }
        max_err = max_err.max(d);
    }

    let mut dot_sum = 0.0;
    for t in tris {
        let tc = (t.verts[0] + t.verts[1] + t.verts[2]) / 3.0;
        let radial = (tc - center).normalize_or_zero();
        let d = radial.dot(t.normal);
        if d.abs() < 0.90 {
            return None;
        }
        dot_sum += d;
    }
    let mut max_span = 0.0f64;
    let p0 = pts[0];
    for &p in pts {
        max_span = max_span.max((p - p0).length());
    }
    if radius > max_span * 50.0 {
        return None;
    }

    Some((
        SurfaceParam::Sphere {
            center: center.to_array(),
            radius,
            outward: dot_sum >= 0.0,
        },
        max_err,
    ))
}

fn fit_cylinder(pts: &[DVec3], tris: &[&TriInfo], fit_tol: f64) -> Option<(SurfaceParam, f64)> {
    if pts.len() < 6 || tris.len() < 6 {
        return None;
    }
    let mut m = [[0.0f64; 3]; 3];
    for t in tris {
        let n = t.normal.to_array();
        for r in 0..3 {
            for c in 0..3 {
                m[r][c] += t.area * n[r] * n[c];
            }
        }
    }
    let eig = symmetric_eigen_3x3(m);
    let mut axis = eig[0].1;
    if axis.length_squared() < 0.5 {
        return None;
    }
    if axis.z < -1e-6
        || (axis.z.abs() <= 1e-6 && (axis.y < -1e-6 || (axis.y.abs() <= 1e-6 && axis.x < 0.0)))
    {
        axis = -axis;
    }

    for t in tris {
        if t.normal.dot(axis).abs() > 3e-2 {
            return None;
        }
    }

    let u = ortho_ref_dir(axis);
    let v = axis.cross(u).normalize();
    let pts_2d: Vec<(f64, f64)> = pts.iter().map(|&p| (p.dot(u), p.dot(v))).collect();
    let (cu, cv, init_radius) = fit_circle_2d(&pts_2d)?;

    let mut z_min = f64::INFINITY;
    for &p in pts {
        z_min = z_min.min(p.dot(axis));
    }
    let init_origin = u * cu + v * cv + axis * z_min;

    let (origin, mut axis, radius, max_err) =
        refine_cylinder_gn(pts, init_origin, axis, init_radius, fit_tol * 2.0);
    if axis.z < -1e-6
        || (axis.z.abs() <= 1e-6 && (axis.y < -1e-6 || (axis.y.abs() <= 1e-6 && axis.x < 0.0)))
    {
        axis = -axis;
    }

    let rad_tol = fit_tol.max(radius * 2e-3);
    if max_err > rad_tol {
        return None;
    }

    let mut dot_sum = 0.0;
    for t in tris {
        let tc = (t.verts[0] + t.verts[1] + t.verts[2]) / 3.0;
        let rel = tc - origin;
        let radial = (rel - axis * rel.dot(axis)).normalize_or_zero();
        let d = radial.dot(t.normal);
        if d.abs() < 0.90 {
            return None;
        }
        dot_sum += d;
    }

    Some((
        SurfaceParam::Cylinder {
            origin: origin.to_array(),
            axis: axis.to_array(),
            radius,
            outward: dot_sum >= 0.0,
        },
        max_err,
    ))
}

fn fit_cone(pts: &[DVec3], tris: &[&TriInfo], fit_tol: f64) -> Option<(SurfaceParam, f64)> {
    if pts.len() < 6 || tris.len() < 6 {
        return None;
    }
    let mut n_mean = DVec3::ZERO;
    let mut area_sum = 0.0;
    for t in tris {
        n_mean += t.normal * t.area;
        area_sum += t.area;
    }
    if area_sum <= 1e-18 {
        return None;
    }
    n_mean /= area_sum;

    let mut cov = [[0.0f64; 3]; 3];
    for t in tris {
        let d = (t.normal - n_mean).to_array();
        for r in 0..3 {
            for c in 0..3 {
                cov[r][c] += t.area * d[r] * d[c];
            }
        }
    }
    let eig = symmetric_eigen_3x3(cov);
    let mut axis = eig[0].1;
    if axis.length_squared() < 0.5 {
        return None;
    }

    let sin_val = n_mean.dot(axis);
    let sin_abs = sin_val.abs();
    if sin_abs < 0.01 || sin_abs > 0.995 {
        return None;
    }
    for t in tris {
        if (t.normal.dot(axis) - sin_val).abs() > 4e-2 {
            return None;
        }
    }
    let init_semi_angle = sin_abs.asin();
    if init_semi_angle <= 0.005 || init_semi_angle >= FRAC_PI_2 - 0.005 {
        return None;
    }

    let mut a = [[0.0f64; 3]; 3];
    let mut b = [0.0f64; 3];
    for t in tris {
        let tc = (t.verts[0] + t.verts[1] + t.verts[2]) / 3.0;
        let n = t.normal.to_array();
        let rhs = tc.dot(t.normal);
        for r in 0..3 {
            b[r] += t.area * n[r] * rhs;
            for c in 0..3 {
                a[r][c] += t.area * n[r] * n[c];
            }
        }
    }
    let apex_arr = solve_linear(a, b)?;
    let init_apex = DVec3::from_array(apex_arr);

    let mut avg_proj = 0.0;
    for &p in pts {
        avg_proj += (p - init_apex).dot(axis);
    }
    if avg_proj < 0.0 {
        axis = -axis;
    }

    // Nonlinear damped Gauss-Newton refinement for rotated/coarse cones.
    let (apex, axis, semi_angle, max_err) =
        refine_cone_gn(pts, init_apex, axis, init_semi_angle, fit_tol * 2.0);

    let tan_alpha = semi_angle.tan();
    let mut h_min = f64::INFINITY;
    let mut h_max = f64::NEG_INFINITY;
    let mut max_r = 0.0f64;
    for &p in pts {
        let rel = p - apex;
        let h = rel.dot(axis);
        if h < -fit_tol * 10.0 {
            return None;
        }
        let radial = (rel - axis * h).length();
        max_r = max_r.max(radial);
        h_min = h_min.min(h.max(0.0));
        h_max = h_max.max(h.max(0.0));
    }
    let tol = fit_tol.max(max_r * 3e-3);
    if max_err > tol || h_max <= h_min + fit_tol {
        return None;
    }

    let origin = apex + axis * h_min;
    let base_radius = h_min * tan_alpha;

    let mut dot_sum = 0.0;
    for t in tris {
        let tc = (t.verts[0] + t.verts[1] + t.verts[2]) / 3.0;
        let rel = tc - apex;
        let h = rel.dot(axis);
        let rad = (rel - axis * h).normalize_or_zero();
        let expected_out = (rad * semi_angle.cos() - axis * semi_angle.sin()).normalize_or_zero();
        dot_sum += t.normal.dot(expected_out);
    }

    Some((
        SurfaceParam::Cone {
            origin: origin.to_array(),
            axis: axis.to_array(),
            base_radius,
            semi_angle_rad: semi_angle,
            outward: dot_sum >= 0.0,
        },
        max_err,
    ))
}

fn fit_torus(pts: &[DVec3], tris: &[&TriInfo], fit_tol: f64) -> Option<(SurfaceParam, f64)> {
    if pts.len() < 16 || tris.len() < 24 {
        return None;
    }
    let inv_n = 1.0 / (pts.len() as f64);
    let mut center = DVec3::ZERO;
    for &p in pts {
        center += p;
    }
    center *= inv_n;

    let mut cov = [[0.0f64; 3]; 3];
    for &p in pts {
        let d = (p - center).to_array();
        for r in 0..3 {
            for c in 0..3 {
                cov[r][c] += d[r] * d[c];
            }
        }
    }
    let eig = symmetric_eigen_3x3(cov);

    for &(_, cand_axis) in &eig {
        let mut init_axis = cand_axis;
        if init_axis.length_squared() < 0.5 {
            continue;
        }
        if init_axis.z < -1e-6 {
            init_axis = -init_axis;
        }
        let mut merid: Vec<(f64, f64)> = Vec::with_capacity(pts.len());
        for &p in pts {
            let rel = p - center;
            let h = rel.dot(init_axis);
            let rho = (rel - init_axis * h).length();
            merid.push((rho, h));
        }
        let Some((init_major, h_off, init_minor)) = fit_circle_2d(&merid) else {
            continue;
        };
        if init_major <= init_minor * 1.01 || init_minor <= fit_tol * 2.0 {
            continue;
        }
        let init_center = center + init_axis * h_off;

        // Nonlinear damped Gauss-Newton refinement for tilted/partial/16-seg tori.
        let (refined_center, mut axis, major_r, minor_r, max_err) = refine_torus_gn(
            pts,
            init_center,
            init_axis,
            init_major,
            init_minor,
            fit_tol * 2.0,
        );
        if axis.z < -1e-6 {
            axis = -axis;
        }
        let rad_tol = fit_tol.max(minor_r * 6e-3);
        if max_err > rad_tol {
            continue;
        }

        let mut dot_sum = 0.0;
        let mut normal_ok = true;
        for t in tris {
            let tc = (t.verts[0] + t.verts[1] + t.verts[2]) / 3.0;
            let rel = tc - refined_center;
            let h = rel.dot(axis);
            let rad_vec = (rel - axis * h).normalize_or_zero();
            let tube_center = refined_center + rad_vec * major_r;
            let expected_n = (tc - tube_center).normalize_or_zero();
            let d = expected_n.dot(t.normal);
            if d.abs() < 0.85 {
                normal_ok = false;
                break;
            }
            dot_sum += d;
        }
        if normal_ok {
            return Some((
                SurfaceParam::Torus {
                    center: refined_center.to_array(),
                    axis: axis.to_array(),
                    major_radius: major_r,
                    minor_radius: minor_r,
                    outward: dot_sum >= 0.0,
                },
                max_err,
            ));
        }
    }
    None
}

/// Fits the best analytical surface to a triangle cluster and returns `(surface, max_residual)`.
fn fit_cluster_surface(
    pts: &[DVec3],
    tris: &[&TriInfo],
    tol: &AdaptiveTol,
) -> (SurfaceParam, f64) {
    let fit_tol = (tol.coplanar_eps * 100.0).clamp(1e-4, 1e-2);
    if let Some(s) = fit_plane(pts, tris, fit_tol) {
        return s;
    }
    if let Some(s) = fit_cylinder(pts, tris, fit_tol) {
        return s;
    }
    if let Some(s) = fit_cone(pts, tris, fit_tol) {
        return s;
    }
    if let Some(s) = fit_sphere(pts, tris, fit_tol) {
        return s;
    }
    if let Some(s) = fit_torus(pts, tris, fit_tol) {
        return s;
    }
    (SurfaceParam::Freeform, fit_tol)
}

/// Fits an analytical 3D curve (`Line`, `Circle`, or fallback `Polyline`) and returns
/// `(curve, max_fitting_residual)`.
fn fit_curve_3d(pts: &[DVec3], closed: bool, tol: &AdaptiveTol) -> (CurveParam, f64) {
    let fit_tol = (tol.coplanar_eps * 100.0).clamp(1e-4, 1e-2);
    if !closed && pts.len() >= 2 {
        let start = pts[0];
        let end = pts[pts.len() - 1];
        let chord = end - start;
        let len = chord.length();
        if len > tol.position_eps {
            let dir = chord / len;
            let mut max_perp = 0.0f64;
            let mut is_line = true;
            for &p in pts {
                let rel = p - start;
                let proj = rel.dot(dir);
                let perp = (rel - dir * proj).length();
                if perp > fit_tol {
                    is_line = false;
                    break;
                }
                max_perp = max_perp.max(perp);
            }
            if is_line {
                return (
                    CurveParam::Line {
                        start: start.to_array(),
                        end: end.to_array(),
                        dir: dir.to_array(),
                    },
                    max_perp,
                );
            }
        }
    }

    let uniq_len = if closed && pts.len() > 1 {
        pts.len() - 1
    } else {
        pts.len()
    };
    if uniq_len >= 4 {
        let slice = &pts[..uniq_len];
        let inv = 1.0 / (uniq_len as f64);
        let mut centroid = DVec3::ZERO;
        for &p in slice {
            centroid += p;
        }
        centroid *= inv;

        let mut cov = [[0.0f64; 3]; 3];
        for &p in slice {
            let d = (p - centroid).to_array();
            for r in 0..3 {
                for c in 0..3 {
                    cov[r][c] += d[r] * d[c];
                }
            }
        }
        let eig = symmetric_eigen_3x3(cov);
        let mut axis = eig[0].1;
        if axis.length_squared() > 0.5 {
            let mut max_plane_err = 0.0f64;
            let mut coplanar = true;
            for &p in slice {
                let d = (p - centroid).dot(axis).abs();
                if d > fit_tol {
                    coplanar = false;
                    break;
                }
                max_plane_err = max_plane_err.max(d);
            }
            if coplanar {
                let u = ortho_ref_dir(axis);
                let v = axis.cross(u).normalize();
                let pts_2d: Vec<(f64, f64)> = slice
                    .iter()
                    .map(|&p| {
                        let rel = p - centroid;
                        (rel.dot(u), rel.dot(v))
                    })
                    .collect();
                if let Some((cu, cv, radius)) = fit_circle_2d(&pts_2d) {
                    let rad_tol = fit_tol.max(radius * 2e-3);
                    let mut max_rad_err = 0.0f64;
                    let mut on_circle = true;
                    for &(pu, pv) in &pts_2d {
                        let e = ((pu - cu).hypot(pv - cv) - radius).abs();
                        if e > rad_tol {
                            on_circle = false;
                            break;
                        }
                        max_rad_err = max_rad_err.max(e);
                    }
                    if on_circle && radius > tol.position_eps * 10.0 {
                        let center = centroid + u * cu + v * cv;
                        let d0 = slice[0] - center;
                        let d1 = slice[1] - center;
                        if d0.cross(d1).dot(axis) < 0.0 {
                            axis = -axis;
                        }
                        let ref_dir = (slice[0] - center).normalize_or_zero();
                        let start = slice[0];
                        let end = if closed { start } else { pts[pts.len() - 1] };
                        return (
                            CurveParam::Circle {
                                center: center.to_array(),
                                axis: axis.to_array(),
                                ref_dir: ref_dir.to_array(),
                                radius,
                                closed,
                                start: start.to_array(),
                                end: end.to_array(),
                            },
                            max_rad_err.hypot(max_plane_err),
                        );
                    }
                }
            }
        }
    }

    (
        CurveParam::Polyline {
            points: pts.iter().map(|p| p.to_array()).collect(),
            closed,
        },
        0.0,
    )
}

fn compute_cluster_signature(tris: &[&TriInfo]) -> GeoSignature {
    let mut n_sum = DVec3::ZERO;
    let mut c_sum = DVec3::ZERO;
    let mut area_sum = 0.0f64;
    for t in tris {
        n_sum += t.normal * t.area;
        c_sum += (t.verts[0] + t.verts[1] + t.verts[2]) * (t.area / 3.0);
        area_sum += t.area;
    }
    let normal = n_sum.normalize_or_zero();
    let centroid = if area_sum > 1e-18 {
        c_sum / area_sum
    } else {
        DVec3::ZERO
    };
    GeoSignature {
        normal: normal.to_array(),
        centroid: centroid.to_array(),
        area: area_sum,
    }
}

/// Recovers persistent `FaceId`, `EdgeId`, semantic face/edge names, geometric signatures,
/// per-entity fitting tolerances, analytical surfaces (`Plane`/`Cylinder`/`Cone`/`Sphere`/
/// `Torus`), analytical 3D boundary curves (`Line`/`Circle`), and face boundary loops from
/// `mesh`. Preserves existing `FaceId` / `BooleanOrigin` lineage when already present.
pub fn recover_topology(mesh: &GeoMesh, source_part: &str) -> TopoMap {
    recover_impl(mesh, source_part, false)
}

// STEP can retain an analytic bore next to a non-analytic fillet. Split
// only failed patches before assigning edge IDs so both sides share trims.
pub(crate) fn recover_for_step(mesh: &GeoMesh, source_part: &str) -> TopoMap {
    recover_impl(mesh, source_part, true)
}

fn recover_impl(mesh: &GeoMesh, source_part: &str, step: bool) -> TopoMap {
    let mut topo = TopoMap::new();
    let tri_count = mesh.triangle_count();
    if tri_count == 0 {
        return topo;
    }

    let tol = mesh.adaptive_tol();
    let inv_grid = (1.0 / (tol.position_eps * 10.0)).clamp(1e4, 1e8);

    // 1. Spatial weld in f64 to build topological adjacency.
    let mut weld_map: HashMap<[i64; 3], u32> = HashMap::with_capacity(mesh.vertex_count());
    let mut welded_pos: Vec<DVec3> = Vec::with_capacity(mesh.vertex_count());
    let mut v_to_w: Vec<u32> = Vec::with_capacity(mesh.vertex_count());
    for &p in &mesh.positions {
        let key = [
            (p[0] * inv_grid).round() as i64,
            (p[1] * inv_grid).round() as i64,
            (p[2] * inv_grid).round() as i64,
        ];
        let wid = *weld_map.entry(key).or_insert_with(|| {
            let id = welded_pos.len() as u32;
            welded_pos.push(DVec3::from_array(p));
            id
        });
        v_to_w.push(wid);
    }

    let mut tris: Vec<TriInfo> = Vec::with_capacity(tri_count);
    // Fixed-size manifold adjacency avoids one heap allocation per edge.
    const NONE: usize = usize::MAX;
    let mut edge_to_tris = HashMap::<(u32, u32), [usize; 2]>::with_capacity(tri_count * 2);
    for (ti, chunk) in mesh.indices.chunks_exact(3).enumerate() {
        let i0 = chunk[0] as usize;
        let i1 = chunk[1] as usize;
        let i2 = chunk[2] as usize;
        let w = [v_to_w[i0], v_to_w[i1], v_to_w[i2]];
        let v = [
            DVec3::from_array(mesh.positions[i0]),
            DVec3::from_array(mesh.positions[i1]),
            DVec3::from_array(mesh.positions[i2]),
        ];
        let cross = (v[1] - v[0]).cross(v[2] - v[0]);
        let len = cross.length();
        let normal = if len > 1e-20 { cross / len } else { DVec3::Z };
        tris.push(TriInfo {
            welded: w,
            verts: v,
            normal,
            area: 0.5 * len,
        });
        for e in [(w[0], w[1]), (w[1], w[2]), (w[2], w[0])] {
            let key = if e.0 < e.1 { e } else { (e.1, e.0) };
            let adj = edge_to_tris.entry(key).or_insert([NONE; 2]);
            if adj[0] == NONE && adj[1] == NONE {
                adj[0] = ti;
            } else if adj[1] == NONE {
                adj[1] = ti;
            } else {
                adj[0] = NONE; // non-manifold, not traversable
            }
        }
    }

    // 2. Partition triangles into smooth CAD face clusters.
    let has_tags = mesh.topo.tri_face_ids.len() == tri_count
        && mesh.topo.tri_face_ids.iter().any(|f| f.0 != 0);
    let dihedral_cos = 22.0f64.to_radians().cos();

    let mut visited = vec![false; tri_count];
    let mut clusters: Vec<(Option<FaceId>, Vec<usize>)> = Vec::new();

    for start in 0..tri_count {
        if visited[start] {
            continue;
        }
        let seed_tag = if has_tags && mesh.topo.tri_face_ids[start].0 != 0 {
            Some(mesh.topo.tri_face_ids[start])
        } else {
            None
        };
        let mut queue = VecDeque::new();
        let mut cluster = Vec::new();
        visited[start] = true;
        queue.push_back(start);

        while let Some(ti) = queue.pop_front() {
            cluster.push(ti);
            let w = tris[ti].welded;
            for e in [(w[0], w[1]), (w[1], w[2]), (w[2], w[0])] {
                let key = if e.0 < e.1 { e } else { (e.1, e.0) };
                if let Some(adj) = edge_to_tris.get(&key) {
                    if adj.contains(&NONE) {
                        continue;
                    }
                    let other = if adj[0] == ti { adj[1] } else { adj[0] };
                    if visited[other] {
                        continue;
                    }
                    if let Some(stag) = seed_tag {
                        if mesh.topo.tri_face_ids[other] != stag {
                            continue;
                        }
                    } else if has_tags && mesh.topo.tri_face_ids[other].0 != 0 {
                        continue;
                    } else if tris[ti].normal.dot(tris[other].normal) < dihedral_cos {
                        continue;
                    }
                    visited[other] = true;
                    queue.push_back(other);
                }
            }
        }
        clusters.push((seed_tag, cluster));
    }

    // A 16-sided tube changes normal by about 22.5 degrees. Preserve
    // actual creases and semantic tags: only join neighboring strips when
    // the complete candidate passes both torus residual and normal checks.
    if clusters.len() >= 3 {
        let mut owner = vec![0; tri_count];
        for (ci, (_, ids)) in clusters.iter().enumerate() {
            for &ti in ids {
                owner[ti] = ci;
            }
        }
        let mut links = vec![Vec::new(); clusters.len()];
        let join_cos = 25.0f64.to_radians().cos();
        for adj in edge_to_tris.values() {
            let [a,b] = *adj;
            if a == NONE || b == NONE { continue; }
            let (i, j) = (owner[a], owner[b]);
            if i != j && clusters[i].0.is_none() && clusters[j].0.is_none()
                && tris[a].normal.dot(tris[b].normal) >= join_cos
            {
                links[i].push(j);
                links[j].push(i);
            }
        }
        let mut seen = vec![false; clusters.len()];
        for seed in 0..clusters.len() {
            if seen[seed] || links[seed].is_empty() {
                continue;
            }
            let mut group = vec![seed];
            seen[seed] = true;
            let mut i = 0;
            while i < group.len() {
                for &j in &links[group[i]] {
                    if !seen[j] {
                        seen[j] = true;
                        group.push(j);
                    }
                }
                i += 1;
            }
            if group.len() < 3 {
                continue;
            }
            group.sort_unstable();
            let ids: Vec<_> = group.iter().flat_map(|&j| clusters[j].1.iter().copied()).collect();
            let refs: Vec<_> = ids.iter().map(|&ti| &tris[ti]).collect();
            let mut unique = HashSet::new();
            let pts: Vec<_> = refs.iter().flat_map(|t| t.welded)
                .filter(|&w| unique.insert(w)).map(|w| welded_pos[w as usize]).collect();
            let fit_tol = (tol.coplanar_eps * 100.0).clamp(1e-4, 1e-2);
            if fit_torus(&pts, &refs, fit_tol).is_some() {
                clusters[seed].1 = ids;
                for &j in &group[1..] {
                    clusters[j].1.clear();
                }
            }
        }
        clusters.retain(|(_, ids)| !ids.is_empty());
    }

    // 3. Fit analytical surface + signature + per-entity tolerance for each cluster,
    //    then assign deterministic semantic names (`<prefix>.<role>[.<idx>]`).
    struct PendingFace {
        base_name: String,
        signature: GeoSignature,
        fit_tol: f64,
        surface: SurfaceParam,
        origin: BooleanOrigin,
        tri_ids: Vec<usize>,
    }

    let mut split_state = vec![0u8; tri_count];
    let mut pending: Vec<PendingFace> = Vec::with_capacity(clusters.len());
    for (cluster_idx, (seed_tag, tri_ids)) in clusters.into_iter().enumerate() {
        let mut uniq_w = HashSet::with_capacity(tri_ids.len());
        let mut pts = Vec::with_capacity(tri_ids.len());
        let mut t_refs = Vec::with_capacity(tri_ids.len());
        for &ti in &tri_ids {
            t_refs.push(&tris[ti]);
            for &wid in &tris[ti].welded {
                if uniq_w.insert(wid) {
                    pts.push(welded_pos[wid as usize]);
                }
            }
        }

        let signature = compute_cluster_signature(&t_refs);
        let (surface, fit_tol, origin) = if let Some(tag) = seed_tag {
            if let Some(existing) = mesh.topo.find_face(tag) {
                if existing.surface.is_analytical() {
                    (
                        existing.surface.clone(),
                        existing.fit_tolerance,
                        existing.origin.clone(),
                    )
                } else {
                    let (s, err) = fit_cluster_surface(&pts, &t_refs, &tol);
                    (s, err, existing.origin.clone())
                }
            } else {
                let (s, err) = fit_cluster_surface(&pts, &t_refs, &tol);
                (
                    s,
                    err,
                    BooleanOrigin::Recovered {
                        source_part: source_part.to_string(),
                        cluster_idx: cluster_idx as u32,
                    },
                )
            }
        } else {
            let (s, err) = fit_cluster_surface(&pts, &t_refs, &tol);
            (
                s,
                err,
                BooleanOrigin::Recovered {
                    source_part: source_part.to_string(),
                    cluster_idx: cluster_idx as u32,
                },
            )
        };

        let prefix = match &origin {
            BooleanOrigin::Primitive { op_id, .. }
            | BooleanOrigin::BooleanDerived { op_id, .. }
            | BooleanOrigin::MergedCoplanar { op_id, .. } => op_id.as_str(),
            BooleanOrigin::Recovered { source_part: sp, .. } => sp.as_str(),
        };
        if step && !surface.is_analytical() {
            // Avoid expanding a single freeform scan into a huge advanced
            // face graph when there are no analytic neighbours to preserve.
            if tri_ids.len() == tri_count { return TopoMap::new(); }
            // Grow planar regions against a fixed seed plane. A transitive
            // normal test alone can flatten a finely tessellated curved wall.
            for &ti in &tri_ids { split_state[ti] = 1; }
            let eps = tol.coplanar_eps.clamp(1e-8, 1e-5);
            for &seed in &tri_ids {
                if split_state[seed] != 1 { continue; }
                let n = tris[seed].normal;
                let p = tris[seed].verts[0];
                let mut group = vec![seed];
                split_state[seed] = 2;
                let mut cursor = 0;
                while cursor < group.len() {
                    let [a,b,c] = tris[group[cursor]].welded;
                    for (u,v) in [(a,b),(b,c),(c,a)] {
                        let key = (u.min(v),u.max(v));
                        let adj = edge_to_tris[&key];
                        if adj.contains(&NONE) { continue; }
                        for j in adj {
                            if split_state[j] == 1 && n.dot(tris[j].normal) > 1.0 - 1e-9
                                && tris[j].verts.iter().all(|q| n.dot(*q-p).abs() <= eps)
                            {
                                split_state[j] = 2;
                                group.push(j);
                            }
                        }
                    }
                    cursor += 1;
                }
                let refs: Vec<_> = group.iter().map(|&i| &tris[i]).collect();
                pending.push(PendingFace {
                    base_name: format!("{prefix}.plane"),
                    signature: compute_cluster_signature(&refs),
                    fit_tol: eps,
                    surface: SurfaceParam::Plane {
                        origin: p.to_array(),
                        normal: n.to_array(),
                        ref_dir: ortho_ref_dir(n).to_array(),
                    },
                    origin: origin.clone(),
                    tri_ids: group,
                });
            }
            continue;
        }
        let base_name = format!("{prefix}.{}", surface.semantic_role());
        pending.push(PendingFace {
            base_name,
            signature,
            fit_tol,
            surface,
            origin,
            tri_ids,
        });
    }

    // Disambiguate duplicate base_names deterministically by centroid (x, y, z).
    let mut name_groups: HashMap<String, Vec<usize>> = HashMap::new();
    for (idx, pf) in pending.iter().enumerate() {
        name_groups.entry(pf.base_name.clone()).or_default().push(idx);
    }
    let mut final_names: Vec<String> = pending.iter().map(|pf| pf.base_name.clone()).collect();
    for (base, mut indices) in name_groups {
        if indices.len() > 1 {
            indices.sort_by(|&a, &b| {
                let ca = pending[a].signature.centroid;
                let cb = pending[b].signature.centroid;
                ca[0]
                    .total_cmp(&cb[0])
                    .then_with(|| ca[1].total_cmp(&cb[1]))
                    .then_with(|| ca[2].total_cmp(&cb[2]))
            });
            for (rank, idx) in indices.into_iter().enumerate() {
                final_names[idx] = format!("{base}.{}", rank + 1);
            }
        }
    }

    let mut tri_to_face: Vec<FaceId> = vec![FaceId(0); tri_count];
    for (pf, sem_name) in pending.into_iter().zip(final_names.into_iter()) {
        let fid = topo.register_face_detailed(
            sem_name,
            pf.signature,
            pf.fit_tol,
            pf.surface,
            pf.origin,
            pf.tri_ids.clone(),
        );
        for ti in pf.tri_ids {
            tri_to_face[ti] = fid;
        }
    }

    // 4. Extract inter-face boundary half-edges, chain them into logical CAD edges, fit 3D curves,
    //    assign canonical `"faceA|faceB"` semantic edge names + per-entity tolerances, and
    //    assemble ordered closed loops per face.
    let mut pair_edges: HashMap<(FaceId, FaceId), Vec<(u32, u32)>> = HashMap::new();
    let mut face_boundary_he: HashMap<FaceId, Vec<(u32, u32, FaceId)>> = HashMap::new();

    for (ti, t) in tris.iter().enumerate() {
        let f_self = tri_to_face[ti];
        for (u, v) in [
            (t.welded[0], t.welded[1]),
            (t.welded[1], t.welded[2]),
            (t.welded[2], t.welded[0]),
        ] {
            let key = if u < v { (u, v) } else { (v, u) };
            let f_other = edge_to_tris
                .get(&key)
                .and_then(|adj| adj.iter().copied().find(|&o| o != ti && o != NONE))
                .map(|o| tri_to_face[o])
                .unwrap_or(FaceId(0));
            if f_other != f_self {
                face_boundary_he
                    .entry(f_self)
                    .or_default()
                    .push((u, v, f_other));
                if f_self < f_other || f_other.0 == 0 {
                    pair_edges.entry((f_self, f_other)).or_default().push((u, v));
                }
            }
        }
    }

    let mut he_to_edge: HashMap<(u32, u32), (EdgeId, bool)> = HashMap::new();
    let mut sorted_pairs: Vec<((FaceId, FaceId), Vec<(u32, u32)>)> =
        pair_edges.into_iter().collect();
    sorted_pairs.sort_by_key(|(k, _)| *k);

    for ((fa, fb), edges) in sorted_pairs {
        let mut out_map: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut in_deg: HashMap<u32, usize> = HashMap::new();
        for &(u, v) in &edges {
            out_map.entry(u).or_default().push(v);
            *in_deg.entry(v).or_insert(0) += 1;
        }

        let mut used: HashSet<(u32, u32)> = HashSet::with_capacity(edges.len());
        let mut chains: Vec<(Vec<u32>, bool)> = Vec::new();

        let mut starts: Vec<u32> = out_map
            .keys()
            .copied()
            .filter(|&u| out_map[&u].len() != 1 || in_deg.get(&u).copied().unwrap_or(0) != 1)
            .collect();
        starts.sort_unstable();

        for s in starts {
            let nexts = out_map.get(&s).cloned().unwrap_or_default();
            for nxt in nexts {
                if !used.insert((s, nxt)) {
                    continue;
                }
                let mut chain = vec![s, nxt];
                let mut cur = nxt;
                while out_map.get(&cur).map(|v| v.len()).unwrap_or(0) == 1
                    && in_deg.get(&cur).copied().unwrap_or(0) == 1
                {
                    let n2 = out_map[&cur][0];
                    if !used.insert((cur, n2)) {
                        break;
                    }
                    chain.push(n2);
                    cur = n2;
                }
                chains.push((chain, false));
            }
        }

        for &(u0, v0) in &edges {
            if !used.insert((u0, v0)) {
                continue;
            }
            let mut chain = vec![u0, v0];
            let mut cur = v0;
            while let Some(nexts) = out_map.get(&cur) {
                if let Some(&n2) = nexts.iter().find(|&&w| !used.contains(&(cur, w))) {
                    used.insert((cur, n2));
                    chain.push(n2);
                    cur = n2;
                    if cur == u0 {
                        break;
                    }
                } else {
                    break;
                }
            }
            let closed = chain.len() >= 3 && chain.first() == chain.last();
            chains.push((chain, closed));
        }

        let fa_name = topo
            .find_face(fa)
            .map(|f| f.semantic_name.clone())
            .unwrap_or_else(|| format!("face_{}", fa.0));
        let fb_name = (fb.0 != 0)
            .then_some(fb)
            .and_then(|fid| topo.find_face(fid).map(|f| f.semantic_name.clone()));
        let edge_sem_name = canonical_edge_name(&fa_name, fb_name.as_deref());

        for (chain, closed) in chains {
            let pts: Vec<DVec3> = chain.iter().map(|&w| welded_pos[w as usize]).collect();
            let (curve, curve_fit_tol) = fit_curve_3d(&pts, closed, &tol);
            let adj = (fa, (fb.0 != 0).then_some(fb));
            let origin = topo
                .find_face(fa)
                .map(|f| f.origin.clone())
                .unwrap_or_else(|| BooleanOrigin::Recovered {
                    source_part: source_part.to_string(),
                    cluster_idx: 0,
                });
            let eid = topo.register_edge_detailed(
                edge_sem_name.clone(),
                curve_fit_tol,
                curve,
                adj,
                origin,
            );
            for win in chain.windows(2) {
                he_to_edge.insert((win[0], win[1]), (eid, true));
                he_to_edge.insert((win[1], win[0]), (eid, false));
            }
        }
    }

    // 5. Assemble ordered closed EdgeId loops for each face.
    for face in &mut topo.faces {
        let Some(hes) = face_boundary_he.get(&face.id) else {
            continue;
        };
        let mut next_map: HashMap<u32, Vec<u32>> = HashMap::new();
        for &(u, v, _) in hes {
            next_map.entry(u).or_default().push(v);
        }
        let mut used: HashSet<(u32, u32)> = HashSet::with_capacity(hes.len());
        let mut largest_area = 0.0;
        for &(u0, v0, _) in hes {
            if !used.insert((u0, v0)) {
                continue;
            }
            let mut loop_edges: Vec<(EdgeId, bool)> = Vec::new();
            let mut area_vector = DVec3::ZERO;
            let origin = welded_pos[u0 as usize];
            let mut push_he = |a: u32, b: u32| {
                area_vector += (welded_pos[a as usize]-origin).cross(welded_pos[b as usize]-origin);
                if let Some(&es) = he_to_edge.get(&(a, b)) {
                    if loop_edges.last().copied() != Some(es) {
                        loop_edges.push(es);
                    }
                }
            };
            push_he(u0, v0);
            let mut cur = v0;
            while cur != u0 {
                let Some(cands) = next_map.get(&cur) else {
                    break;
                };
                if let Some(&nxt) = cands.iter().find(|&&w| !used.contains(&(cur, w))) {
                    used.insert((cur, nxt));
                    push_he(cur, nxt);
                    cur = nxt;
                } else {
                    break;
                }
            }
            if !loop_edges.is_empty() {
                if loop_edges.len() > 1 && loop_edges.first() == loop_edges.last() {
                    loop_edges.pop();
                }
                if step && cur != u0 {
                    return TopoMap::new();
                }
                face.loops.push(loop_edges);
                if matches!(face.surface, SurfaceParam::Plane { .. }) {
                    let area = area_vector.length_squared();
                    if area > largest_area {
                        largest_area = area;
                        let last = face.loops.len() - 1;
                        face.loops.swap(0, last);
                    }
                }
            }
        }
    }

    topo
}
