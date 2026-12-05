//! Edge Thin / Edge Blur of OLM Color Key (CPU only; plain std).
//!
//! Everything works on the *keep-form mask* `W1` (straight colour, `[r, g, b, a]`): `a` is the source
//! alpha where a colour matched and 0 elsewhere. The original does exactly this and, in key mode,
//! finishes with `a = src.a - a`.
//!
//! Stages (all decoded from the original binary):
//! 1. Edge Thin (integer amount, 0 = off): the region is `a != 0`. Its boundary (region pixels with an
//!    8-neighbour outside the region) gets distance 0; every pixel gets the distance to the nearest
//!    boundary pixel. Amount > 0 restores the source pixel for outside pixels with `dist <= amount`;
//!    amount < 0 clears the alpha of region pixels with `dist < -amount`.
//! 2. Edge Blur (float amount, 0 = off): boundary + distance again on the thinned region, then a sine
//!    ramp weight per pixel (Inside / Around / Outside) multiplies the alpha.

pub const MAX_DIST: f32 = 4000.0;
const INF: f32 = f32::from_bits(0x60ad78ec);

pub const DIST_BOX: u32 = 1;
pub const DIST_APPROX: u32 = 2;
#[allow(dead_code)]
pub const DIST_EUCLID: u32 = 3;

pub const DIR_INSIDE: u32 = 1;
pub const DIR_AROUND: u32 = 2;
#[allow(dead_code)]
pub const DIR_OUTSIDE: u32 = 3;

/// Region pixels (alpha != 0) that touch a pixel outside the region (8-neighbourhood, image edge ignored).
pub fn boundary(alpha: &[f32], w: usize, h: usize) -> Vec<bool> {
    let mut b = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            if alpha[y * w + x] == 0.0 {
                continue;
            }
            'n: for dx in -1i32..=1 {
                for dy in -1i32..=1 {
                    let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                    if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 || (dx == 0 && dy == 0) {
                        continue;
                    }
                    if alpha[ny as usize * w + nx as usize] == 0.0 {
                        b[y * w + x] = true;
                        break 'n;
                    }
                }
            }
        }
    }
    b
}

/// The chamfer transforms of the original (weights cx = cy = 1). `diag` selects "Box" (8 neighbours)
/// instead of "Approximate" (4 neighbours). The carried `cand` value in the backward pass mirrors
/// the original exactly.
fn chamfer(bnd: &[bool], w: usize, h: usize, diag: bool) -> Vec<f32> {
    let (cx, cy, m) = (1.0f32, 1.0f32, MAX_DIST);
    let mut d = vec![0.0f32; w * h];
    let at = |d: &Vec<f32>, x: i32, y: i32| -> Option<f32> {
        if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 { None } else { Some(d[y as usize * w + x as usize]) }
    };
    let minf = |a: f32, b: f32| if a < b { a } else { b };
    // forward
    for y in 0..h {
        for x in 0..w {
            let v = if bnd[y * w + x] {
                0.0
            } else if x == 0 && y == 0 {
                m - 1.0
            } else {
                let mut best = f32::INFINITY;
                if x > 0 {
                    best = minf(best, d[y * w + x - 1] + cx);
                }
                if y > 0 {
                    let mut up = d[(y - 1) * w + x];
                    if diag {
                        if let Some(l) = at(&d, x as i32 - 1, y as i32 - 1) {
                            up = minf(l, up);
                        }
                        if let Some(r) = at(&d, x as i32 + 1, y as i32 - 1) {
                            up = minf(r, up);
                        }
                    }
                    best = minf(best, up + cy);
                }
                minf(best, m)
            };
            d[y * w + x] = v;
        }
    }
    // backward, last row
    for x in (0..w.saturating_sub(1)).rev() {
        let c = minf(d[(h - 1) * w + x + 1] + cx, m);
        let i = (h - 1) * w + x;
        d[i] = minf(d[i], c);
    }
    // backward, other rows
    for y in (0..h.saturating_sub(1)).rev() {
        let mut cand = 0.0f32;
        for x in (0..w).rev() {
            let mut mn = d[(y + 1) * w + x];
            if diag {
                if x + 1 < w {
                    mn = minf(d[(y + 1) * w + x + 1], mn);
                }
                if x > 0 {
                    mn = minf(d[(y + 1) * w + x - 1], mn);
                }
            }
            let c = if x == w - 1 {
                minf(mn + cy, m)
            } else {
                mn = minf(d[y * w + x + 1], mn);
                minf(minf(mn + cy, cand + cx), m)
            };
            cand = c;
            let i = y * w + x;
            d[i] = minf(d[i], c);
        }
    }
    d
}

/// 1-D squared-distance transform (lower envelope of parabolas), same operation order as the original.
fn edt_1d(f: &[f32], s: f32, out: &mut [f32]) {
    let n = f.len();
    let mut v = vec![0usize; n + 1];
    let mut z = vec![0.0f32; n + 2];
    let inv = 1.0f32 / s;
    let mut k = 0usize;
    z[0] = -INF;
    z[1] = INF;
    for q in 1..n {
        let qf = q as f32;
        let tq = ((q * q) as f32 * s) * s + f[q];
        let t2q = (2 * q) as f32 * s;
        let sv = loop {
            let p = v[k];
            let pf = p as f32;
            let tp = (s * pf) * (pf * s) + f[p];
            let t2p = (2 * p) as f32 * s;
            let sv = (tq - tp) / (t2q - t2p) * inv;
            if sv > z[k] || k == 0 {
                break sv;
            }
            k -= 1;
        };
        let _ = qf;
        k += 1;
        v[k] = q;
        z[k] = sv;
        z[k + 1] = INF;
    }
    let mut k = 0usize;
    for q in 0..n {
        let qf = q as f32;
        while z[k + 1] < qf {
            k += 1;
        }
        let dq = q as i64 - v[k] as i64;
        out[q] = ((dq * dq) as f32 * s) * s + f[v[k]];
    }
}

fn euclid(bnd: &[bool], w: usize, h: usize) -> Vec<f32> {
    let mut buf: Vec<f32> = bnd.iter().map(|&b| if b { 0.0 } else { INF }).collect();
    let mut col = vec![0.0f32; h];
    let mut tmp = vec![0.0f32; h];
    for x in 0..w {
        for y in 0..h {
            col[y] = buf[y * w + x];
        }
        edt_1d(&col, 1.0, &mut tmp);
        for y in 0..h {
            buf[y * w + x] = tmp[y];
        }
    }
    let mut out = vec![0.0f32; w];
    for y in 0..h {
        let row: Vec<f32> = buf[y * w..(y + 1) * w].to_vec();
        edt_1d(&row, 1.0, &mut out);
        buf[y * w..(y + 1) * w].copy_from_slice(&out);
    }
    buf.iter().map(|v| v.sqrt()).collect()
}

/// Distance of every pixel to the nearest boundary pixel.
pub fn distance(dtype: u32, bnd: &[bool], w: usize, h: usize) -> Vec<f32> {
    match dtype {
        DIST_BOX => chamfer(bnd, w, h, true),
        DIST_APPROX => chamfer(bnd, w, h, false),
        _ => euclid(bnd, w, h),
    }
}

/// Edge Thin on the mask `w1` (straight RGBA); `src` is the source in the same form.
pub fn thin(w1: &mut [[f32; 4]], src: &[[f32; 4]], w: usize, h: usize, amount: i32, dtype: u32) {
    if amount == 0 {
        return;
    }
    let alpha: Vec<f32> = w1.iter().map(|p| p[3]).collect();
    let d = distance(dtype, &boundary(&alpha, w, h), w, h);
    let a = amount as f32;
    for i in 0..w * h {
        if amount > 0 {
            if w1[i][3] == 0.0 && a >= d[i] {
                w1[i] = src[i];
            }
        } else if w1[i][3] != 0.0 && (-a) > d[i] {
            w1[i][3] = 0.0;
        }
    }
}

fn weight(dir: u32, a: f32, d: f32, w1a: f32) -> f32 {
    use std::f64::consts::PI;
    let (a64, d64) = (a as f64, d as f64);
    match dir {
        DIR_INSIDE => {
            if w1a == 0.0 {
                0.0
            } else if d >= a {
                1.0
            } else {
                (((d64 * PI / a64 - PI / 2.0).sin() + 1.0) * 0.5) as f32
            }
        }
        DIR_AROUND => {
            if d == 0.0 {
                0.5
            } else if d >= a {
                if w1a == 0.0 { 0.0 } else { 1.0 }
            } else {
                let mut t = (d64 * (PI / 2.0) / a64) as f32;
                if w1a == 0.0 {
                    t = -t;
                }
                (((t as f64).sin() + 1.0) * 0.5) as f32
            }
        }
        _ => {
            if w1a != 0.0 {
                1.0
            } else if d >= a {
                0.0
            } else {
                (((PI / 2.0 - d64 * PI / a64).sin() + 1.0) * 0.5) as f32
            }
        }
    }
}

/// Edge Blur: the alpha of `w1` is replaced by the weighted one.
pub fn blur(w1: &mut [[f32; 4]], src: &[[f32; 4]], w: usize, h: usize, amount: f32, dtype: u32, dir: u32) {
    if amount == 0.0 {
        return;
    }
    let alpha: Vec<f32> = w1.iter().map(|p| p[3]).collect();
    let d = distance(dtype, &boundary(&alpha, w, h), w, h);
    for i in 0..w * h {
        let wt = weight(dir, amount, d[i], w1[i][3]);
        w1[i][3] = if w1[i][3] == 0.0 && wt != 0.0 { wt * src[i][3] } else { w1[i][3] * wt };
    }
}

/// Runs both stages; `key_mode` finishes with `a = src.a - a`.
#[allow(clippy::too_many_arguments)]
pub fn apply(
    w1: &mut [[f32; 4]],
    src: &[[f32; 4]],
    w: usize,
    h: usize,
    thin_amount: i32,
    thin_type: u32,
    blur_amount: f32,
    blur_type: u32,
    blur_dir: u32,
    key_mode: bool,
) {
    thin(w1, src, w, h, thin_amount, thin_type);
    blur(w1, src, w, h, blur_amount, blur_type, blur_dir);
    if key_mode {
        for i in 0..w * h {
            w1[i][3] = src[i][3] - w1[i][3];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(w: usize, h: usize, x0: usize, x1: usize, y0: usize, y1: usize) -> Vec<f32> {
        let mut a = vec![0.0; w * h];
        for y in y0..y1 {
            for x in x0..x1 {
                a[y * w + x] = 1.0;
            }
        }
        a
    }

    #[test]
    fn boundary_is_inner_ring() {
        let a = square(9, 9, 2, 7, 2, 7);
        let b = boundary(&a, 9, 9);
        assert!(b[2 * 9 + 2] && b[2 * 9 + 4] && b[4 * 9 + 2]);
        assert!(!b[4 * 9 + 4]);
        assert!(!b[1 * 9 + 1]);
    }

    #[test]
    fn distances_agree_on_axis() {
        let a = square(15, 15, 5, 10, 5, 10);
        let b = boundary(&a, 15, 15);
        for t in [DIST_BOX, DIST_APPROX, DIST_EUCLID] {
            let d = distance(t, &b, 15, 15);
            // 3 px left of the ring pixel (5,y)
            assert_eq!(d[7 * 15 + 2], 3.0, "type {t}");
            assert_eq!(d[7 * 15 + 5], 0.0);
            assert_eq!(d[7 * 15 + 7], 2.0);
        }
    }

    #[test]
    fn diagonal_metrics_differ() {
        let a = square(21, 21, 8, 13, 8, 13);
        let b = boundary(&a, 21, 21);
        let box_ = distance(DIST_BOX, &b, 21, 21);
        let apx = distance(DIST_APPROX, &b, 21, 21);
        let eu = distance(DIST_EUCLID, &b, 21, 21);
        let i = 2 * 21 + 2; // diagonal from the corner (8,8): dx=dy=6
        assert_eq!(box_[i], 6.0);
        assert_eq!(apx[i], 12.0);
        assert!((eu[i] - 72f32.sqrt()).abs() < 1e-4);
    }

    #[test]
    fn thin_positive_restores_and_negative_erodes() {
        let (w, h) = (15, 15);
        let a = square(w, h, 5, 10, 5, 10);
        let src: Vec<[f32; 4]> = vec![[0.5, 0.5, 0.5, 1.0]; w * h];
        let mk = || -> Vec<[f32; 4]> { a.iter().map(|&v| if v != 0.0 { [0.5, 0.5, 0.5, 1.0] } else { [0.0, 0.0, 0.0, 0.0] }).collect() };
        let mut m = mk();
        thin(&mut m, &src, w, h, 2, DIST_BOX);
        assert_eq!(m[7 * w + 3][3], 1.0); // 2 left of the ring
        assert_eq!(m[7 * w + 2][3], 0.0); // 3 left
        let mut m = mk();
        thin(&mut m, &src, w, h, -2, DIST_BOX);
        assert_eq!(m[7 * w + 5][3], 0.0);
        assert_eq!(m[7 * w + 6][3], 0.0);
        assert_eq!(m[7 * w + 7][3], 1.0);
    }

    #[test]
    fn blur_weights() {
        // inside ramp: 0 at d=0, 0.5 at a/2, 1 at a
        assert!((weight(DIR_INSIDE, 10.0, 0.0, 1.0) - 0.0).abs() < 1e-6);
        assert!((weight(DIR_INSIDE, 10.0, 5.0, 1.0) - 0.5).abs() < 1e-6);
        assert_eq!(weight(DIR_INSIDE, 10.0, 10.0, 1.0), 1.0);
        assert_eq!(weight(DIR_INSIDE, 10.0, 3.0, 0.0), 0.0);
        // outside: 1 inside, 0.5 at d=a/2, 0 at a
        assert_eq!(weight(DIR_OUTSIDE, 10.0, 3.0, 1.0), 1.0);
        assert!((weight(DIR_OUTSIDE, 10.0, 5.0, 0.0) - 0.5).abs() < 1e-6);
        assert_eq!(weight(DIR_OUTSIDE, 10.0, 10.0, 0.0), 0.0);
        // around: 0.5 on the boundary, 1 deep inside, 0 far outside
        assert_eq!(weight(DIR_AROUND, 10.0, 0.0, 1.0), 0.5);
        assert_eq!(weight(DIR_AROUND, 10.0, 10.0, 1.0), 1.0);
        assert_eq!(weight(DIR_AROUND, 10.0, 10.0, 0.0), 0.0);
        assert!(weight(DIR_AROUND, 10.0, 4.0, 0.0) < 0.5);
    }

    #[test]
    fn key_mode_inverts_alpha() {
        let (w, h) = (4, 1);
        let src = vec![[1.0, 0.0, 0.0, 1.0]; w];
        let mut m = vec![[1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]];
        apply(&mut m, &src, w, h, 0, 1, 0.0, 1, 2, true);
        assert_eq!(m.iter().map(|p| p[3]).collect::<Vec<_>>(), vec![0.0, 0.0, 1.0, 1.0]);
    }
}
