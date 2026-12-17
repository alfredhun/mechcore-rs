//! Exact Shewchuk Adaptive-Precision Floating-Point Geometric Predicates (`orient2d`, `orient3d`).
//!
//! Pure-Rust, zero-dependency implementation of Jonathan Richard Shewchuk's
//! "Adaptive Precision Floating-Point Arithmetic and Fast Robust Geometric Predicates"
//! (Discrete & Computational Geometry, 18(3):305-363, 1997).
//!
//! All adaptive expansion buffers live on the stack (zero heap allocations) and use
//! IEEE 754 `f64` Dekker/Veltkamp splitting (`SPLITTER = 2^27 + 1 = 134217729.0`)
//! so the results are bit-exact on both native CPUs and `wasm32-unknown-unknown`.

const EPSILON: f64 = 1.110_223_024_625_156_5e-16; // 2^-53
const SPLITTER: f64 = 134_217_729.0; // 2^27 + 1

const RESULTERRBOUND: f64 = (3.0 + 8.0 * EPSILON) * EPSILON;
const CCWERRBOUND_A: f64 = (3.0 + 16.0 * EPSILON) * EPSILON;
const CCWERRBOUND_B: f64 = (2.0 + 12.0 * EPSILON) * EPSILON;
const CCWERRBOUND_C: f64 = (9.0 + 64.0 * EPSILON) * EPSILON * EPSILON;
const O3DERRBOUND_A: f64 = (7.0 + 56.0 * EPSILON) * EPSILON;
const O3DERRBOUND_B: f64 = (3.0 + 28.0 * EPSILON) * EPSILON;
const O3DERRBOUND_C: f64 = (26.0 + 288.0 * EPSILON) * EPSILON * EPSILON;

/// Error-free transformation of `a + b` when `|a| >= |b|`, returning `(sum, err)`.
#[inline]
pub fn fast_two_sum(a: f64, b: f64) -> (f64, f64) {
    let x = a + b;
    let b_virt = x - a;
    let y = b - b_virt;
    (x, y)
}

/// Error-free transformation of `a + b` for arbitrary `a, b`, returning `(sum, err)`.
#[inline]
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let x = a + b;
    let b_virt = x - a;
    let a_virt = x - b_virt;
    let b_round = b - b_virt;
    let a_round = a - a_virt;
    let y = a_round + b_round;
    (x, y)
}

/// Error-free transformation of `a - b` for arbitrary `a, b`, returning `(diff, err)`.
#[inline]
pub fn two_diff(a: f64, b: f64) -> (f64, f64) {
    let x = a - b;
    let b_virt = a - x;
    let a_virt = x + b_virt;
    let b_round = b_virt - b;
    let a_round = a - a_virt;
    let y = a_round + b_round;
    (x, y)
}

/// Veltkamp-Dekker split of an `f64` into two non-overlapping 26-bit halves `(hi, lo)`.
#[inline]
pub fn split(a: f64) -> (f64, f64) {
    let c = SPLITTER * a;
    let a_big = c - a;
    let a_hi = c - a_big;
    let a_lo = a - a_hi;
    (a_hi, a_lo)
}

/// Error-free transformation of `a * b` using Dekker splitting, returning `(prod, err)`.
#[inline]
pub fn two_product(a: f64, b: f64) -> (f64, f64) {
    let x = a * b;
    let (a_hi, a_lo) = split(a);
    let (b_hi, b_lo) = split(b);
    let err1 = x - (a_hi * b_hi);
    let err2 = err1 - (a_lo * b_hi);
    let err3 = err2 - (a_hi * b_lo);
    let y = (a_lo * b_lo) - err3;
    (x, y)
}

#[inline]
fn two_product_presplit(a: f64, b: f64, b_hi: f64, b_lo: f64) -> (f64, f64) {
    let x = a * b;
    let (a_hi, a_lo) = split(a);
    let err1 = x - (a_hi * b_hi);
    let err2 = err1 - (a_lo * b_hi);
    let err3 = err2 - (a_hi * b_lo);
    let y = (a_lo * b_lo) - err3;
    (x, y)
}

/// Subtracts scalar `b` from 2-component expansion `(a1, a0)` (`|a1| >= |a0|`).
/// Returns `[x0, x1, x2]` in increasing magnitude order.
#[inline]
fn two_one_diff(a1: f64, a0: f64, b: f64) -> [f64; 3] {
    let (i, x0) = two_diff(a0, b);
    let (x2, x1) = two_sum(a1, i);
    [x0, x1, x2]
}

/// Subtracts 2-component expansion `(b1, b0)` from `(a1, a0)`.
/// Returns `[x0, x1, x2, x3]` in increasing magnitude order.
#[inline]
fn two_two_diff(a1: f64, a0: f64, b1: f64, b0: f64) -> [f64; 4] {
    let [x0, t0, tj] = two_one_diff(a1, a0, b0);
    let [x1, x2, x3] = two_one_diff(tj, t0, b1);
    [x0, x1, x2, x3]
}

/// Adds a single scalar `b` to non-overlapping expansion `e`, writing into `h`.
/// Returns the number of components written to `h`.
pub fn grow_expansion(e: &[f64], b: f64, h: &mut [f64]) -> usize {
    let mut q = b;
    let mut out = 0usize;
    for &enow in e {
        let (q_new, hh) = two_sum(q, enow);
        q = q_new;
        if out < h.len() {
            h[out] = hh;
            out += 1;
        }
    }
    if out < h.len() {
        h[out] = q;
        out += 1;
    }
    out
}

/// Sums two non-overlapping expansions `e` and `f` into `h`, eliminating zero components.
/// (Shewchuk's `fast_expansion_sum_zeroelim`.)
pub fn expansion_sum(e: &[f64], f: &[f64], h: &mut [f64]) -> usize {
    let elen = e.len();
    let flen = f.len();
    if elen == 0 && flen == 0 {
        return 0;
    }
    if elen == 0 {
        let mut hindex = 0usize;
        for &v in f {
            if v != 0.0 && hindex < h.len() {
                h[hindex] = v;
                hindex += 1;
            }
        }
        if hindex == 0 && !h.is_empty() {
            h[0] = 0.0;
            return 1;
        }
        return hindex;
    }
    if flen == 0 {
        let mut hindex = 0usize;
        for &v in e {
            if v != 0.0 && hindex < h.len() {
                h[hindex] = v;
                hindex += 1;
            }
        }
        if hindex == 0 && !h.is_empty() {
            h[0] = 0.0;
            return 1;
        }
        return hindex;
    }

    let mut eindex = 0usize;
    let mut findex = 0usize;
    let mut enow = e[0];
    let mut fnow = f[0];

    let mut q = if (fnow > enow) == (fnow > -enow) {
        let q0 = enow;
        eindex += 1;
        if eindex < elen {
            enow = e[eindex];
        }
        q0
    } else {
        let q0 = fnow;
        findex += 1;
        if findex < flen {
            fnow = f[findex];
        }
        q0
    };

    let mut hindex = 0usize;
    if eindex < elen && findex < flen {
        let (q_new, hh) = if (fnow > enow) == (fnow > -enow) {
            let r = fast_two_sum(enow, q);
            eindex += 1;
            if eindex < elen {
                enow = e[eindex];
            }
            r
        } else {
            let r = fast_two_sum(fnow, q);
            findex += 1;
            if findex < flen {
                fnow = f[findex];
            }
            r
        };
        q = q_new;
        if hh != 0.0 && hindex < h.len() {
            h[hindex] = hh;
            hindex += 1;
        }
        while eindex < elen && findex < flen {
            let (q_new, hh) = if (fnow > enow) == (fnow > -enow) {
                let r = two_sum(q, enow);
                eindex += 1;
                if eindex < elen {
                    enow = e[eindex];
                }
                r
            } else {
                let r = two_sum(q, fnow);
                findex += 1;
                if findex < flen {
                    fnow = f[findex];
                }
                r
            };
            q = q_new;
            if hh != 0.0 && hindex < h.len() {
                h[hindex] = hh;
                hindex += 1;
            }
        }
    }

    while eindex < elen {
        let (q_new, hh) = two_sum(q, enow);
        eindex += 1;
        if eindex < elen {
            enow = e[eindex];
        }
        q = q_new;
        if hh != 0.0 && hindex < h.len() {
            h[hindex] = hh;
            hindex += 1;
        }
    }

    while findex < flen {
        let (q_new, hh) = two_sum(q, fnow);
        findex += 1;
        if findex < flen {
            fnow = f[findex];
        }
        q = q_new;
        if hh != 0.0 && hindex < h.len() {
            h[hindex] = hh;
            hindex += 1;
        }
    }

    if (q != 0.0 || hindex == 0) && hindex < h.len() {
        h[hindex] = q;
        hindex += 1;
    }
    hindex
}

/// Multiplies non-overlapping expansion `e` by scalar `b`, eliminating zero components.
/// (Shewchuk's `scale_expansion_zeroelim`.)
pub fn scale_expansion(e: &[f64], b: f64, h: &mut [f64]) -> usize {
    if e.is_empty() || h.is_empty() {
        return 0;
    }
    let (b_hi, b_lo) = split(b);
    let (mut q, hh) = two_product_presplit(e[0], b, b_hi, b_lo);
    let mut hindex = 0usize;
    if hh != 0.0 && hindex < h.len() {
        h[hindex] = hh;
        hindex += 1;
    }
    for &enow in &e[1..] {
        let (product1, product0) = two_product_presplit(enow, b, b_hi, b_lo);
        let (sum, hh1) = two_sum(q, product0);
        if hh1 != 0.0 && hindex < h.len() {
            h[hindex] = hh1;
            hindex += 1;
        }
        let (q_new, hh2) = fast_two_sum(product1, sum);
        q = q_new;
        if hh2 != 0.0 && hindex < h.len() {
            h[hindex] = hh2;
            hindex += 1;
        }
    }
    if (q != 0.0 || hindex == 0) && hindex < h.len() {
        h[hindex] = q;
        hindex += 1;
    }
    hindex
}

/// Produces a one-word `f64` estimate of an expansion's value.
#[inline]
pub fn estimate(e: &[f64]) -> f64 {
    let mut q = 0.0f64;
    for &v in e {
        q += v;
    }
    q
}

/// Compresses non-overlapping expansion `e` into `h`, returning the compressed length.
pub fn compress(e: &[f64], h: &mut [f64]) -> usize {
    let elen = e.len();
    if elen == 0 || h.len() < elen {
        return 0;
    }
    let mut bottom = elen - 1;
    let mut q = e[bottom];
    let mut eindex = elen - 1;
    while eindex > 0 {
        eindex -= 1;
        let (q_new, q_lo) = fast_two_sum(q, e[eindex]);
        if q_lo != 0.0 {
            h[bottom] = q_new;
            bottom -= 1;
            q = q_lo;
        } else {
            q = q_new;
        }
    }
    h[bottom] = q;

    let mut top = 0usize;
    for i in (bottom + 1)..elen {
        let (q_new, q_lo) = fast_two_sum(h[i], q);
        if q_lo != 0.0 {
            h[top] = q_lo;
            top += 1;
        }
        q = q_new;
    }
    h[top] = q;
    top + 1
}

/// Adaptive exact 2D orientation predicate (Shewchuk `orient2dadapt`).
fn orient2dadapt(pa: [f64; 2], pb: [f64; 2], pc: [f64; 2], detsum: f64) -> f64 {
    let acx = pa[0] - pc[0];
    let bcx = pb[0] - pc[0];
    let acy = pa[1] - pc[1];
    let bcy = pb[1] - pc[1];

    let (detleft, detlefttail) = two_product(acx, bcy);
    let (detright, detrighttail) = two_product(acy, bcx);

    let b = two_two_diff(detleft, detlefttail, detright, detrighttail);
    let mut det = estimate(&b);
    let mut errbound = CCWERRBOUND_B * detsum;
    if det >= errbound || -det >= errbound {
        return det;
    }

    let (_, acxtail) = two_diff(pa[0], pc[0]);
    let (_, bcxtail) = two_diff(pb[0], pc[0]);
    let (_, acytail) = two_diff(pa[1], pc[1]);
    let (_, bcytail) = two_diff(pb[1], pc[1]);

    if acxtail == 0.0 && acytail == 0.0 && bcxtail == 0.0 && bcytail == 0.0 {
        return det;
    }

    errbound = CCWERRBOUND_C * detsum + RESULTERRBOUND * det.abs();
    det += (acx * bcytail + bcy * acxtail) - (acy * bcxtail + bcx * acytail);
    if det >= errbound || -det >= errbound {
        return det;
    }

    let (s1, s0) = two_product(acxtail, bcy);
    let (t1, t0) = two_product(acytail, bcx);
    let u = two_two_diff(s1, s0, t1, t0);
    let mut c1 = [0.0f64; 8];
    let c1len = expansion_sum(&b, &u, &mut c1);

    let (s1, s0) = two_product(acx, bcytail);
    let (t1, t0) = two_product(acy, bcxtail);
    let u = two_two_diff(s1, s0, t1, t0);
    let mut c2 = [0.0f64; 12];
    let c2len = expansion_sum(&c1[..c1len], &u, &mut c2);

    let (s1, s0) = two_product(acxtail, bcytail);
    let (t1, t0) = two_product(acytail, bcxtail);
    let u = two_two_diff(s1, s0, t1, t0);
    let mut d = [0.0f64; 16];
    let dlen = expansion_sum(&c2[..c2len], &u, &mut d);

    if dlen == 0 {
        0.0
    } else {
        d[dlen - 1]
    }
}

/// Exact adaptive 2D orientation predicate.
///
/// Returns a positive value if `(pa, pb, pc)` are in counterclockwise order,
/// negative if clockwise, and `0.0` if collinear.
#[inline]
pub fn orient2d(pa: [f64; 2], pb: [f64; 2], pc: [f64; 2]) -> f64 {
    let detleft = (pa[0] - pc[0]) * (pb[1] - pc[1]);
    let detright = (pa[1] - pc[1]) * (pb[0] - pc[0]);
    let det = detleft - detright;

    let detsum = if detleft > 0.0 {
        if detright <= 0.0 {
            return det;
        }
        detleft + detright
    } else if detleft < 0.0 {
        if detright >= 0.0 {
            return det;
        }
        -detleft - detright
    } else {
        return det;
    };

    let errbound = CCWERRBOUND_A * detsum;
    if det >= errbound || -det >= errbound {
        return det;
    }

    orient2dadapt(pa, pb, pc, detsum)
}

/// Adaptive exact 3D orientation predicate (Shewchuk `orient3dadapt`).
fn orient3dadapt(
    pa: [f64; 3],
    pb: [f64; 3],
    pc: [f64; 3],
    pd: [f64; 3],
    permanent: f64,
) -> f64 {
    #[inline]
    fn add_to_fin(
        term: &[f64],
        fin1: &mut [f64; 192],
        fin2: &mut [f64; 192],
        finlen: &mut usize,
        use_fin1: &mut bool,
    ) {
        if *use_fin1 {
            *finlen = expansion_sum(&fin1[..*finlen], term, fin2);
        } else {
            *finlen = expansion_sum(&fin2[..*finlen], term, fin1);
        }
        *use_fin1 = !*use_fin1;
    }

    let adx = pa[0] - pd[0];
    let bdx = pb[0] - pd[0];
    let cdx = pc[0] - pd[0];
    let ady = pa[1] - pd[1];
    let bdy = pb[1] - pd[1];
    let cdy = pc[1] - pd[1];
    let adz = pa[2] - pd[2];
    let bdz = pb[2] - pd[2];
    let cdz = pc[2] - pd[2];

    let (bdxcdy1, bdxcdy0) = two_product(bdx, cdy);
    let (cdxbdy1, cdxbdy0) = two_product(cdx, bdy);
    let bc = two_two_diff(bdxcdy1, bdxcdy0, cdxbdy1, cdxbdy0);
    let mut adet = [0.0f64; 8];
    let alen = scale_expansion(&bc, adz, &mut adet);

    let (cdxady1, cdxady0) = two_product(cdx, ady);
    let (adxcdy1, adxcdy0) = two_product(adx, cdy);
    let ca = two_two_diff(cdxady1, cdxady0, adxcdy1, adxcdy0);
    let mut bdet = [0.0f64; 8];
    let blen = scale_expansion(&ca, bdz, &mut bdet);

    let (adxbdy1, adxbdy0) = two_product(adx, bdy);
    let (bdxady1, bdxady0) = two_product(bdx, ady);
    let ab = two_two_diff(adxbdy1, adxbdy0, bdxady1, bdxady0);
    let mut cdet = [0.0f64; 8];
    let clen = scale_expansion(&ab, cdz, &mut cdet);

    let mut abdet = [0.0f64; 16];
    let ablen = expansion_sum(&adet[..alen], &bdet[..blen], &mut abdet);

    let mut fin1 = [0.0f64; 192];
    let mut fin2 = [0.0f64; 192];
    let mut finlen = expansion_sum(&abdet[..ablen], &cdet[..clen], &mut fin1);

    let mut det = estimate(&fin1[..finlen]);
    let mut errbound = O3DERRBOUND_B * permanent;
    if det >= errbound || -det >= errbound {
        return det;
    }

    let (_, adxtail) = two_diff(pa[0], pd[0]);
    let (_, bdxtail) = two_diff(pb[0], pd[0]);
    let (_, cdxtail) = two_diff(pc[0], pd[0]);
    let (_, adytail) = two_diff(pa[1], pd[1]);
    let (_, bdytail) = two_diff(pb[1], pd[1]);
    let (_, cdytail) = two_diff(pc[1], pd[1]);
    let (_, adztail) = two_diff(pa[2], pd[2]);
    let (_, bdztail) = two_diff(pb[2], pd[2]);
    let (_, cdztail) = two_diff(pc[2], pd[2]);

    if adxtail == 0.0
        && bdxtail == 0.0
        && cdxtail == 0.0
        && adytail == 0.0
        && bdytail == 0.0
        && cdytail == 0.0
        && adztail == 0.0
        && bdztail == 0.0
        && cdztail == 0.0
    {
        return det;
    }

    errbound = O3DERRBOUND_C * permanent + RESULTERRBOUND * det.abs();
    det += (adz * ((bdx * cdytail + cdy * bdxtail) - (bdy * cdxtail + cdx * bdytail))
        + adztail * (bdx * cdy - bdy * cdx))
        + (bdz * ((cdx * adytail + ady * cdxtail) - (cdy * adxtail + adx * cdytail))
            + bdztail * (cdx * ady - cdy * adx))
        + (cdz * ((adx * bdytail + bdy * adxtail) - (ady * bdxtail + bdx * adytail))
            + cdztail * (adx * bdy - ady * bdx));
    if det >= errbound || -det >= errbound {
        return det;
    }

    let mut use_fin1 = true;

    let mut at_b = [0.0f64; 4];
    let at_blen;
    let mut at_c = [0.0f64; 4];
    let at_clen;
    if adxtail == 0.0 {
        if adytail == 0.0 {
            at_b[0] = 0.0;
            at_blen = 1;
            at_c[0] = 0.0;
            at_clen = 1;
        } else {
            let negate = -adytail;
            let (p1, p0) = two_product(negate, bdx);
            at_b[0] = p0;
            at_b[1] = p1;
            at_blen = 2;
            let (q1, q0) = two_product(adytail, cdx);
            at_c[0] = q0;
            at_c[1] = q1;
            at_clen = 2;
        }
    } else if adytail == 0.0 {
        let (p1, p0) = two_product(adxtail, bdy);
        at_b[0] = p0;
        at_b[1] = p1;
        at_blen = 2;
        let negate = -adxtail;
        let (q1, q0) = two_product(negate, cdy);
        at_c[0] = q0;
        at_c[1] = q1;
        at_clen = 2;
    } else {
        let (adxt_bdy1, adxt_bdy0) = two_product(adxtail, bdy);
        let (adyt_bdx1, adyt_bdx0) = two_product(adytail, bdx);
        at_b = two_two_diff(adxt_bdy1, adxt_bdy0, adyt_bdx1, adyt_bdx0);
        at_blen = 4;
        let (adyt_cdx1, adyt_cdx0) = two_product(adytail, cdx);
        let (adxt_cdy1, adxt_cdy0) = two_product(adxtail, cdy);
        at_c = two_two_diff(adyt_cdx1, adyt_cdx0, adxt_cdy1, adxt_cdy0);
        at_clen = 4;
    }

    let mut bt_c = [0.0f64; 4];
    let bt_clen;
    let mut bt_a = [0.0f64; 4];
    let bt_alen;
    if bdxtail == 0.0 {
        if bdytail == 0.0 {
            bt_c[0] = 0.0;
            bt_clen = 1;
            bt_a[0] = 0.0;
            bt_alen = 1;
        } else {
            let negate = -bdytail;
            let (p1, p0) = two_product(negate, cdx);
            bt_c[0] = p0;
            bt_c[1] = p1;
            bt_clen = 2;
            let (q1, q0) = two_product(bdytail, adx);
            bt_a[0] = q0;
            bt_a[1] = q1;
            bt_alen = 2;
        }
    } else if bdytail == 0.0 {
        let (p1, p0) = two_product(bdxtail, cdy);
        bt_c[0] = p0;
        bt_c[1] = p1;
        bt_clen = 2;
        let negate = -bdxtail;
        let (q1, q0) = two_product(negate, ady);
        bt_a[0] = q0;
        bt_a[1] = q1;
        bt_alen = 2;
    } else {
        let (bdxt_cdy1, bdxt_cdy0) = two_product(bdxtail, cdy);
        let (bdyt_cdx1, bdyt_cdx0) = two_product(bdytail, cdx);
        bt_c = two_two_diff(bdxt_cdy1, bdxt_cdy0, bdyt_cdx1, bdyt_cdx0);
        bt_clen = 4;
        let (bdyt_adx1, bdyt_adx0) = two_product(bdytail, adx);
        let (bdxt_ady1, bdxt_ady0) = two_product(bdxtail, ady);
        bt_a = two_two_diff(bdyt_adx1, bdyt_adx0, bdxt_ady1, bdxt_ady0);
        bt_alen = 4;
    }

    let mut ct_a = [0.0f64; 4];
    let ct_alen;
    let mut ct_b = [0.0f64; 4];
    let ct_blen;
    if cdxtail == 0.0 {
        if cdytail == 0.0 {
            ct_a[0] = 0.0;
            ct_alen = 1;
            ct_b[0] = 0.0;
            ct_blen = 1;
        } else {
            let negate = -cdytail;
            let (p1, p0) = two_product(negate, adx);
            ct_a[0] = p0;
            ct_a[1] = p1;
            ct_alen = 2;
            let (q1, q0) = two_product(cdytail, bdx);
            ct_b[0] = q0;
            ct_b[1] = q1;
            ct_blen = 2;
        }
    } else if cdytail == 0.0 {
        let (p1, p0) = two_product(cdxtail, ady);
        ct_a[0] = p0;
        ct_a[1] = p1;
        ct_alen = 2;
        let negate = -cdxtail;
        let (q1, q0) = two_product(negate, bdy);
        ct_b[0] = q0;
        ct_b[1] = q1;
        ct_blen = 2;
    } else {
        let (cdxt_ady1, cdxt_ady0) = two_product(cdxtail, ady);
        let (cdyt_adx1, cdyt_adx0) = two_product(cdytail, adx);
        ct_a = two_two_diff(cdxt_ady1, cdxt_ady0, cdyt_adx1, cdyt_adx0);
        ct_alen = 4;
        let (cdyt_bdx1, cdyt_bdx0) = two_product(cdytail, bdx);
        let (cdxt_bdy1, cdxt_bdy0) = two_product(cdxtail, bdy);
        ct_b = two_two_diff(cdyt_bdx1, cdyt_bdx0, cdxt_bdy1, cdxt_bdy0);
        ct_blen = 4;
    }

    let mut bct = [0.0f64; 8];
    let bctlen = expansion_sum(&bt_c[..bt_clen], &ct_b[..ct_blen], &mut bct);
    let mut w = [0.0f64; 16];
    let wlen = scale_expansion(&bct[..bctlen], adz, &mut w);
    add_to_fin(&w[..wlen], &mut fin1, &mut fin2, &mut finlen, &mut use_fin1);

    let mut cat = [0.0f64; 8];
    let catlen = expansion_sum(&ct_a[..ct_alen], &at_c[..at_clen], &mut cat);
    let wlen = scale_expansion(&cat[..catlen], bdz, &mut w);
    add_to_fin(&w[..wlen], &mut fin1, &mut fin2, &mut finlen, &mut use_fin1);

    let mut abt = [0.0f64; 8];
    let abtlen = expansion_sum(&at_b[..at_blen], &bt_a[..bt_alen], &mut abt);
    let wlen = scale_expansion(&abt[..abtlen], cdz, &mut w);
    add_to_fin(&w[..wlen], &mut fin1, &mut fin2, &mut finlen, &mut use_fin1);

    let mut v = [0.0f64; 12];
    if adztail != 0.0 {
        let vlen = scale_expansion(&bc, adztail, &mut v);
        add_to_fin(&v[..vlen], &mut fin1, &mut fin2, &mut finlen, &mut use_fin1);
    }
    if bdztail != 0.0 {
        let vlen = scale_expansion(&ca, bdztail, &mut v);
        add_to_fin(&v[..vlen], &mut fin1, &mut fin2, &mut finlen, &mut use_fin1);
    }
    if cdztail != 0.0 {
        let vlen = scale_expansion(&ab, cdztail, &mut v);
        add_to_fin(&v[..vlen], &mut fin1, &mut fin2, &mut finlen, &mut use_fin1);
    }

    if adxtail != 0.0 {
        if bdytail != 0.0 {
            let (p1, p0) = two_product(adxtail, bdytail);
            let p = [p0, p1];
            let mut u = [0.0f64; 4];
            let ulen = scale_expansion(&p, cdz, &mut u);
            add_to_fin(&u[..ulen], &mut fin1, &mut fin2, &mut finlen, &mut use_fin1);
            if cdztail != 0.0 {
                let ulen = scale_expansion(&p, cdztail, &mut u);
                add_to_fin(&u[..ulen], &mut fin1, &mut fin2, &mut finlen, &mut use_fin1);
            }
        }
        if cdytail != 0.0 {
            let negate = -adxtail;
            let (p1, p0) = two_product(negate, cdytail);
            let p = [p0, p1];
            let mut u = [0.0f64; 4];
            let ulen = scale_expansion(&p, bdz, &mut u);
            add_to_fin(&u[..ulen], &mut fin1, &mut fin2, &mut finlen, &mut use_fin1);
            if bdztail != 0.0 {
                let ulen = scale_expansion(&p, bdztail, &mut u);
                add_to_fin(&u[..ulen], &mut fin1, &mut fin2, &mut finlen, &mut use_fin1);
            }
        }
    }

    if bdxtail != 0.0 {
        if cdytail != 0.0 {
            let (p1, p0) = two_product(bdxtail, cdytail);
            let p = [p0, p1];
            let mut u = [0.0f64; 4];
            let ulen = scale_expansion(&p, adz, &mut u);
            add_to_fin(&u[..ulen], &mut fin1, &mut fin2, &mut finlen, &mut use_fin1);
            if adztail != 0.0 {
                let ulen = scale_expansion(&p, adztail, &mut u);
                add_to_fin(&u[..ulen], &mut fin1, &mut fin2, &mut finlen, &mut use_fin1);
            }
        }
        if adytail != 0.0 {
            let negate = -bdxtail;
            let (p1, p0) = two_product(negate, adytail);
            let p = [p0, p1];
            let mut u = [0.0f64; 4];
            let ulen = scale_expansion(&p, cdz, &mut u);
            add_to_fin(&u[..ulen], &mut fin1, &mut fin2, &mut finlen, &mut use_fin1);
            if cdztail != 0.0 {
                let ulen = scale_expansion(&p, cdztail, &mut u);
                add_to_fin(&u[..ulen], &mut fin1, &mut fin2, &mut finlen, &mut use_fin1);
            }
        }
    }

    if cdxtail != 0.0 {
        if adytail != 0.0 {
            let (p1, p0) = two_product(cdxtail, adytail);
            let p = [p0, p1];
            let mut u = [0.0f64; 4];
            let ulen = scale_expansion(&p, bdz, &mut u);
            add_to_fin(&u[..ulen], &mut fin1, &mut fin2, &mut finlen, &mut use_fin1);
            if bdztail != 0.0 {
                let ulen = scale_expansion(&p, bdztail, &mut u);
                add_to_fin(&u[..ulen], &mut fin1, &mut fin2, &mut finlen, &mut use_fin1);
            }
        }
        if bdytail != 0.0 {
            let negate = -cdxtail;
            let (p1, p0) = two_product(negate, bdytail);
            let p = [p0, p1];
            let mut u = [0.0f64; 4];
            let ulen = scale_expansion(&p, adz, &mut u);
            add_to_fin(&u[..ulen], &mut fin1, &mut fin2, &mut finlen, &mut use_fin1);
            if adztail != 0.0 {
                let ulen = scale_expansion(&p, adztail, &mut u);
                add_to_fin(&u[..ulen], &mut fin1, &mut fin2, &mut finlen, &mut use_fin1);
            }
        }
    }

    if adztail != 0.0 {
        let wlen = scale_expansion(&bct[..bctlen], adztail, &mut w);
        add_to_fin(&w[..wlen], &mut fin1, &mut fin2, &mut finlen, &mut use_fin1);
    }
    if bdztail != 0.0 {
        let wlen = scale_expansion(&cat[..catlen], bdztail, &mut w);
        add_to_fin(&w[..wlen], &mut fin1, &mut fin2, &mut finlen, &mut use_fin1);
    }
    if cdztail != 0.0 {
        let wlen = scale_expansion(&abt[..abtlen], cdztail, &mut w);
        add_to_fin(&w[..wlen], &mut fin1, &mut fin2, &mut finlen, &mut use_fin1);
    }

    if finlen == 0 {
        return 0.0;
    }
    if use_fin1 {
        fin1[finlen - 1]
    } else {
        fin2[finlen - 1]
    }
}

/// Exact adaptive 3D orientation predicate.
///
/// Returns a positive value if `pd` lies below the oriented plane `(pa, pb, pc)`
/// (where `(pa, pb, pc)` appear counterclockwise when viewed from above),
/// negative if `pd` lies above the plane, and `0.0` if the four points are coplanar.
#[inline]
pub fn orient3d(pa: [f64; 3], pb: [f64; 3], pc: [f64; 3], pd: [f64; 3]) -> f64 {
    let adx = pa[0] - pd[0];
    let bdx = pb[0] - pd[0];
    let cdx = pc[0] - pd[0];
    let ady = pa[1] - pd[1];
    let bdy = pb[1] - pd[1];
    let cdy = pc[1] - pd[1];
    let adz = pa[2] - pd[2];
    let bdz = pb[2] - pd[2];
    let cdz = pc[2] - pd[2];

    let bdxcdy = bdx * cdy;
    let cdxbdy = cdx * bdy;

    let cdxady = cdx * ady;
    let adxcdy = adx * cdy;

    let adxbdy = adx * bdy;
    let bdxady = bdx * ady;

    let det = adz * (bdxcdy - cdxbdy) + bdz * (cdxady - adxcdy) + cdz * (adxbdy - bdxady);

    let permanent = (bdxcdy.abs() + cdxbdy.abs()) * adz.abs()
        + (cdxady.abs() + adxcdy.abs()) * bdz.abs()
        + (adxbdy.abs() + bdxady.abs()) * cdz.abs();

    let errbound = O3DERRBOUND_A * permanent;
    if det > errbound || -det > errbound {
        return det;
    }

    orient3dadapt(pa, pb, pc, pd, permanent)
}

/// Returns the exact sign of `orient2d(pa, pb, pc)` as `-1`, `0`, or `+1`.
#[inline]
pub fn orient2d_sign(pa: [f64; 2], pb: [f64; 2], pc: [f64; 2]) -> i8 {
    let d = orient2d(pa, pb, pc);
    if d > 0.0 {
        1
    } else if d < 0.0 {
        -1
    } else {
        0
    }
}

/// Returns the exact sign of `orient3d(pa, pb, pc, pd)` as `-1`, `0`, or `+1`.
#[inline]
pub fn orient3d_sign(pa: [f64; 3], pb: [f64; 3], pc: [f64; 3], pd: [f64; 3]) -> i8 {
    let d = orient3d(pa, pb, pc, pd);
    if d > 0.0 {
        1
    } else if d < 0.0 {
        -1
    } else {
        0
    }
}
