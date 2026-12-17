//! Accelerate repeated solid-angle sums without a far-field approximation.
//! Outside a patch AABB, its oriented boundary fan has the same solid angle:
//! subtracting the fan closes the patch inside that box, so the difference
//! has winding zero at the query. Inside the box we have to descend.
use crate::winding::triangle_solid_angle_f64;
use glam::DVec3;
use std::collections::HashMap;
type Triangle = [DVec3; 3];

pub(crate) struct WindingTree<'a> {
    min: DVec3,
    max: DVec3,
    fan: Option<Vec<Triangle>>,
    contents: Contents<'a>,
}
enum Contents<'a> {
    Leaf(&'a [Triangle]),
    Pair(Box<[WindingTree<'a>; 2]>),
}
fn sum(p: DVec3, faces: &[Triangle]) -> f64 {
    faces
        .iter()
        .map(|&[a, b, c]| triangle_solid_angle_f64(p, a, b, c))
        .sum()
}

// Cancel opposite interior edges, retaining signed multiplicity even on
// non-manifold or inconsistently oriented input. Do not weld by distance.
fn boundary_fan(faces: &[Triangle], center: DVec3) -> Option<Vec<Triangle>> {
    let mut edges = HashMap::with_capacity(faces.len());
    let key = |v: DVec3| v.to_array().map(|x| (x + 0.0).to_bits());
    for &[a, b, c] in faces {
        let [a, b, c] = [a, b, c].map(key);
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let (edge, sign) = if u < v {
                ((u, v), 1isize)
            } else {
                ((v, u), -1)
            };
            *edges.entry(edge).or_default() += sign;
        }
    }
    let mut edges: Vec<_> = edges
        .into_iter()
        .filter(|(_, n): &(_, isize)| *n != 0)
        .collect();
    let count: usize = edges.iter().map(|(_, n)| n.unsigned_abs()).sum();
    if count * 2 >= faces.len() {
        return None;
    }
    edges.sort_unstable_by_key(|(edge, _)| *edge);
    let mut fan = Vec::with_capacity(count);
    for ((u, v), n) in edges {
        let [a, b] = [u, v].map(|p| DVec3::from_array(p.map(f64::from_bits)));
        let t = if n > 0 {
            [center, a, b]
        } else {
            [center, b, a]
        };
        fan.extend(std::iter::repeat_n(t, n.unsigned_abs()));
    }
    Some(fan)
}

impl<'a> WindingTree<'a> {
    pub(crate) fn new(faces: &'a mut [Triangle]) -> Self {
        let mut lo = DVec3::splat(f64::INFINITY);
        let mut hi = DVec3::splat(f64::NEG_INFINITY);
        for &p in faces.iter().flatten() {
            lo = lo.min(p);
            hi = hi.max(p);
        }
        let fan = if faces.len() >= 32 {
            boundary_fan(faces, (lo + hi) * 0.5)
        } else {
            None
        };
        let contents = if faces.len() <= 64 {
            Contents::Leaf(faces)
        } else {
            let span = hi - lo;
            let axis = if span.x >= span.y && span.x >= span.z {
                0
            } else if span.y >= span.z {
                1
            } else {
                2
            };
            let mid = faces.len() / 2;
            let key = |t: &Triangle| t[0][axis] + t[1][axis] + t[2][axis];
            faces.select_nth_unstable_by(mid, |a, b| key(a).total_cmp(&key(b)));
            let (a, b) = faces.split_at_mut(mid);
            Contents::Pair(Box::new([Self::new(a), Self::new(b)]))
        };
        // Do not use a fan for queries numerically coincident with the box.
        let pad = DVec3::splat(1e-12 + 1e-9 * (hi - lo).max_element());
        Self {
            min: lo - pad,
            max: hi + pad,
            fan,
            contents,
        }
    }

    pub(crate) fn solid_angle(&self, p: DVec3) -> f64 {
        if let Some(fan) = &self.fan {
            if p.cmplt(self.min).any() || p.cmpgt(self.max).any() {
                return sum(p, fan);
            }
        }
        match &self.contents {
            Contents::Leaf(faces) => sum(p, faces),
            Contents::Pair(nodes) => nodes[0].solid_angle(p) + nodes[1].solid_angle(p),
        }
    }
}
