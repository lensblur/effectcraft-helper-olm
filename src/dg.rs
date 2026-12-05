//! OLM Distance Gradation, CPU implementation (plain std; unit-tested with `rustc --test`).
//!
//! Pipeline decoded from the original (32-bit path):
//! 1. padding: `pad = max(UsePadding ? 1 : 0, Outside/Both ? OutsideThreshold : 0)` zero pixels around the layer;
//! 2. mask = `round(alpha * 255) > 1` (8-bit, as the original converts to 8 bit and thresholds at 1);
//! 3. if the mask is empty or full: the output is the BG colour (opaque) or transparent;
//! 4. otherwise a gradient `g` in 0..1 from OpenCV's exact `distanceTransform(DIST_L2)`:
//!    `min(dist, thr) / thr` (or a 0/1 step for *Constant*), inside / outside / both;
//! 5. optional blur of `g` (box or Gaussian, replicated border);
//! 6. per pixel colour/alpha (see [`shade`]).

pub const IN_INSIDE: u32 = 1;
pub const IN_OUTSIDE: u32 = 2;
pub const IN_BOTH: u32 = 3;

pub const RENDER_RGB: u32 = 1;
pub const RENDER_LAYER: u32 = 2;

pub const INTERP_CONSTANT: u32 = 1;
pub const INTERP_LINEAR: u32 = 2;
pub const INTERP_SPHERE: u32 = 3;
pub const INTERP_POWER: u32 = 4;

pub const BLUR_NONE: u32 = 1;
pub const BLUR_BOX: u32 = 2;
pub const BLUR_GAUSS: u32 = 3;

pub type Px = [f32; 4];

use crate::dirblur::par_rows;

#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    pub invert: bool,
    pub in_out: u32,
    pub inside_thr: i32,
    pub outside_thr: i32,
    pub render: u32,
    pub use_bg: bool,
    pub gradation: [f32; 3],
    pub bg: [f32; 3],
    pub interp: u32,
    pub power: f32,
    pub blur_mode: u32,
    pub blur_size: i32,
    pub padding: bool,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            invert: false,
            in_out: IN_INSIDE,
            inside_thr: 128,
            outside_thr: 128,
            render: RENDER_RGB,
            use_bg: false,
            gradation: [1.0, 0.0, 0.0],
            bg: [0.0, 0.0, 0.0],
            interp: INTERP_LINEAR,
            power: 1.0,
            blur_mode: BLUR_NONE,
            blur_size: 0,
            padding: false,
        }
    }
}

/// Padding in pixels around the layer.
pub fn pad_of(p: &Params) -> usize {
    let mut pad = if p.padding { 1 } else { 0 };
    if p.in_out == IN_OUTSIDE || p.in_out == IN_BOTH {
        pad = pad.max(p.outside_thr);
    }
    pad.max(0) as usize
}

/// 8-bit rounding of the original (`saturate_cast<uchar>`: round half to even).
fn to_u8(v: f32) -> u8 {
    let x = (v as f64) * 255.0;
    let r = round_half_even(x);
    r.clamp(0.0, 255.0) as u8
}

fn round_half_even(x: f64) -> f64 {
    let f = x.floor();
    let d = x - f;
    if d < 0.5 {
        f
    } else if d > 0.5 {
        f + 1.0
    } else if (f as i64) % 2 == 0 {
        f
    } else {
        f + 1.0
    }
}

/// Exact Euclidean distance of every non-zero pixel to the nearest zero pixel (OpenCV `distanceTransform`,
/// `DIST_L2`, `DIST_MASK_PRECISE`); zero pixels get 0. The image border is not a zero.
pub fn distance_l2(mask: &[bool], w: usize, h: usize) -> Vec<f32> {
    const INF: f64 = 1.0e30;
    // Every column, then every row, is an independent 1-D transform, so both passes run on all cores
    // (the numbers are the same as in a sequential loop). Columns are produced transposed (one row per column).
    let mut cols = vec![0.0f64; w * h];
    par_rows(&mut cols, h.max(1), |x, out| {
        let col: Vec<f64> = (0..h).map(|y| if mask[y * w + x] { INF } else { 0.0 }).collect();
        edt_1d(&col, out);
    });
    let mut sq = vec![0.0f64; w * h];
    par_rows(&mut sq, w.max(1), |y, row| {
        let col: Vec<f64> = (0..w).map(|x| cols[x * h + y]).collect();
        edt_1d(&col, row);
    });
    let mut dist = vec![0.0f32; w * h];
    par_rows(&mut dist, w.max(1), |y, row| {
        for (x, d) in row.iter_mut().enumerate() {
            let v = sq[y * w + x];
            *d = if v >= INF * 0.5 { 3.0e7 } else { (v as f32).sqrt() };
        }
    });
    dist
}

/// Lower envelope of parabolas (Felzenszwalb & Huttenlocher), squared distances.
fn edt_1d(f: &[f64], out: &mut [f64]) {
    let n = f.len();
    let mut v = vec![0usize; n];
    let mut z = vec![0.0f64; n + 1];
    let mut k = 0usize;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;
    for q in 1..n {
        let fq = f[q] + (q * q) as f64;
        let s = loop {
            let p = v[k];
            let s = (fq - (f[p] + (p * p) as f64)) / (2.0 * q as f64 - 2.0 * p as f64);
            if s <= z[k] && k > 0 {
                k -= 1;
            } else {
                break s;
            }
        };
        if s <= z[k] {
            // k == 0 and the new parabola dominates everything to the left
            v[0] = q;
            z[0] = f64::NEG_INFINITY;
            z[1] = f64::INFINITY;
            continue;
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f64::INFINITY;
    }
    let mut k = 0usize;
    for q in 0..n {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let d = q as f64 - v[k] as f64;
        out[q] = d * d + f[v[k]];
    }
}

/// `min(dist, thr)/thr` style gradient exactly as the original builds it (threshold + MINMAX normalisation).
pub fn gradient(mask: &[bool], w: usize, h: usize, thr: i32, interp: u32) -> Vec<f32> {
    let dist = distance_l2(mask, w, h);
    let thr_d = thr as f64;
    let thr_f = thr as f32;
    let d2: Vec<f32> = if interp == INTERP_CONSTANT {
        let maxval = thr_f.max(1.0);
        dist.iter().map(|&d| if (d as f64) > thr_d { maxval } else { 0.0 }).collect()
    } else {
        let t = if thr_f == 0.0 { 0.1f32 } else { thr_f };
        dist.iter().map(|&d| if d > t { t } else { d }).collect()
    };
    let max = d2.iter().cloned().fold(f32::MIN, f32::max) as f64;
    let min = d2.iter().cloned().fold(f32::MAX, f32::min) as f64;
    let beta = if thr_d > max { max / thr_d } else { 1.0 };
    let scale = if max - min > f64::EPSILON { beta / (max - min) } else { 0.0 };
    let shift = 0.0 - min * scale;
    let (sf, sh) = (scale as f32, shift as f32);
    d2.iter().map(|&d| d * sf + sh).collect()
}

fn box_blur(g: &[f32], w: usize, h: usize, kx: usize, ky: usize) -> Vec<f32> {
    let (rx, ry) = ((kx / 2) as i64, (ky / 2) as i64);
    let clampi = |v: i64, n: usize| v.clamp(0, n as i64 - 1) as usize;
    let mut tmp = vec![0.0f64; w * h];
    par_rows(&mut tmp, w.max(1), |y, row| {
        let src = &g[y * w..(y + 1) * w];
        let mut s = 0.0f64;
        for dx in -rx..=rx {
            s += src[clampi(dx, w)] as f64;
        }
        for x in 0..w {
            row[x] = s;
            let add = clampi(x as i64 + 1 + rx, w);
            let sub = clampi(x as i64 - rx, w);
            s += src[add] as f64 - src[sub] as f64;
        }
    });
    let scale = 1.0 / (kx * ky) as f64;
    // vertical sliding sums, one column per task (transposed result), then back
    let mut cols = vec![0.0f32; w * h];
    par_rows(&mut cols, h.max(1), |x, col| {
        let mut s = 0.0f64;
        for dy in -ry..=ry {
            s += tmp[clampi(dy, h) * w + x];
        }
        for y in 0..h {
            col[y] = (s * scale) as f32;
            let add = clampi(y as i64 + 1 + ry, h);
            let sub = clampi(y as i64 - ry, h);
            s += tmp[add * w + x] - tmp[sub * w + x];
        }
    });
    let mut out = vec![0.0f32; w * h];
    par_rows(&mut out, w.max(1), |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            *o = cols[x * h + y];
        }
    });
    out
}

/// OpenCV's `getGaussianKernel` (sigma <= 0 -> derived from the size; sizes 1,3,5,7 use fixed tables).
pub fn gaussian_kernel(n: usize) -> Vec<f32> {
    match n {
        1 => vec![1.0],
        3 => vec![0.25, 0.5, 0.25],
        5 => vec![0.0625, 0.25, 0.375, 0.25, 0.0625],
        7 => vec![0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125],
        _ => {
            let sigma = ((n as f64 - 1.0) * 0.5 - 1.0) * 0.3 + 0.8;
            let scale2x = -0.5 / (sigma * sigma);
            let mut k: Vec<f64> = (0..n)
                .map(|i| {
                    let x = i as f64 - (n as f64 - 1.0) * 0.5;
                    (scale2x * x * x).exp()
                })
                .collect();
            let sum: f64 = k.iter().sum();
            let inv = 1.0 / sum;
            k.iter_mut().for_each(|v| *v *= inv);
            k.iter().map(|&v| v as f32).collect()
        }
    }
}

fn gauss_blur(g: &[f32], w: usize, h: usize, kx: usize, ky: usize) -> Vec<f32> {
    let clampi = |v: i64, n: usize| v.clamp(0, n as i64 - 1) as usize;
    let (kern_x, kern_y) = (gaussian_kernel(kx), gaussian_kernel(ky));
    let (rx, ry) = ((kx / 2) as i64, (ky / 2) as i64);
    let mut tmp = vec![0.0f32; w * h];
    par_rows(&mut tmp, w.max(1), |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let mut s = 0.0f32;
            for (i, k) in kern_x.iter().enumerate() {
                s += k * g[y * w + clampi(x as i64 + i as i64 - rx, w)];
            }
            *o = s;
        }
    });
    let mut out = vec![0.0f32; w * h];
    par_rows(&mut out, w.max(1), |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let mut s = 0.0f32;
            for (i, k) in kern_y.iter().enumerate() {
                s += k * tmp[clampi(y as i64 + i as i64 - ry, h) * w + x];
            }
            *o = s;
        }
    });
    out
}

pub fn blur(g: &[f32], w: usize, h: usize, mode: u32, size: i32) -> Vec<f32> {
    if mode == BLUR_NONE || mode < BLUR_NONE || mode > BLUR_GAUSS {
        return g.to_vec();
    }
    let k = (2 * size.max(0) + 1) as usize;
    if k == 1 {
        return g.to_vec();
    }
    if mode == BLUR_BOX { box_blur(g, w, h, k, k) } else { gauss_blur(g, w, h, k, k) }
}

/// Final colour of one pixel. `src` is straight `[r, g, b, a]`, `g` the (blurred) gradient. Returns straight `[r, g, b, a]`.
pub fn shade(src: [f32; 4], g: f32, p: &Params) -> [f32; 4] {
    let sa = src[3];
    let mut v = if p.invert { g } else { (1.0f32).min(1.0 - g).max(0.0) };
    let a = match p.in_out {
        IN_OUTSIDE => (1.0f32).min(1.0 - sa),
        IN_BOTH => 1.0,
        _ => sa,
    };
    if a < 0.0 || a < 1.0e-4 {
        return [0.0; 4];
    }
    match p.interp {
        INTERP_SPHERE => {
            let t = 1.0 - ((1.0 - v) as f64).powi(2);
            v = if t < 0.0 { f32::NAN } else { t.sqrt() as f32 };
        }
        INTERP_POWER => v = v.powf(p.power),
        _ => {}
    }
    let c = if p.render == RENDER_LAYER { [src[0], src[1], src[2]] } else { p.gradation };
    if p.use_bg {
        let nv = 1.0 - v;
        [nv * p.bg[0] + c[0] * v, nv * p.bg[1] + c[1] * v, nv * p.bg[2] + c[2] * v, a]
    } else {
        [c[0], c[1], c[2], a * v]
    }
}

/// Whole frame: premultiplied RGBA in, premultiplied RGBA out (same size; the padding ring is cropped).
pub fn run(frame: &mut [Px], w: usize, h: usize, p: &Params) {
    let pad = pad_of(p);
    let (pw, ph) = (w + 2 * pad, h + 2 * pad);
    // straight source and 8-bit mask on the padded canvas
    let straight: Vec<[f32; 4]> = frame
        .iter()
        .map(|q| if q[3] > 0.0 { [q[0] / q[3], q[1] / q[3], q[2] / q[3], q[3]] } else { [0.0; 4] })
        .collect();
    let mut mask = vec![false; pw * ph];
    for y in 0..h {
        for x in 0..w {
            mask[(y + pad) * pw + x + pad] = to_u8(straight[y * w + x][3]) > 1;
        }
    }
    let count = mask.iter().filter(|&&m| m).count();
    if count == 0 || count == pw * ph {
        let px = if p.use_bg { [p.bg[0], p.bg[1], p.bg[2], 1.0] } else { [0.0; 4] };
        frame.iter_mut().for_each(|q| *q = px);
        return;
    }
    let g = match p.in_out {
        IN_INSIDE => {
            if p.inside_thr == 0 {
                mask.iter().map(|&m| if m { 1.0f32 } else { 0.0 }).collect()
            } else {
                gradient(&mask, pw, ph, p.inside_thr, p.interp)
            }
        }
        IN_OUTSIDE => {
            let inv: Vec<bool> = mask.iter().map(|&m| !m).collect();
            gradient(&inv, pw, ph, p.outside_thr, p.interp)
        }
        _ => {
            // The original's inside part does not see the padding ring as "empty": the frame border
            // behaves like replicated edge pixels (verified against AE with shapes touching the frame).
            let rep: Vec<bool> = (0..pw * ph)
                .map(|i| {
                    let (x, y) = ((i % pw) as i64 - pad as i64, (i / pw) as i64 - pad as i64);
                    mask[(y.clamp(0, h as i64 - 1) as usize + pad) * pw + x.clamp(0, w as i64 - 1) as usize + pad]
                })
                .collect();
            let gin = gradient(&rep, pw, ph, p.inside_thr, p.interp);
            let inv: Vec<bool> = mask.iter().map(|&m| !m).collect();
            let gout = gradient(&inv, pw, ph, p.outside_thr, p.interp);
            mask.iter().enumerate().map(|(i, &m)| if m { gin[i] } else { gout[i] }).collect()
        }
    };
    let g = blur(&g, pw, ph, p.blur_mode, p.blur_size);
    par_rows(frame, w.max(1), |y, row| {
        for (x, q) in row.iter_mut().enumerate() {
            let o = shade(straight[y * w + x], g[(y + pad) * pw + x + pad], p);
            *q = [o[0] * o[3], o[1] * o[3], o[2] * o[3], o[3]];
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame_rect(w: usize, h: usize, x0: usize, x1: usize, y0: usize, y1: usize) -> Vec<Px> {
        let mut f = vec![[0.0; 4]; w * h];
        for y in y0..y1 {
            for x in x0..x1 {
                f[y * w + x] = [1.0, 1.0, 1.0, 1.0];
            }
        }
        f
    }

    #[test]
    fn exact_distance() {
        let (w, h) = (9, 9);
        let mask: Vec<bool> = (0..w * h).map(|i| (i % w) > 2 && (i % w) < 7 && (i / w) > 2 && (i / w) < 7).collect();
        let d = distance_l2(&mask, w, h);
        assert_eq!(d[4 * w + 3], 1.0);
        assert_eq!(d[4 * w + 4], 2.0);
        assert_eq!(d[0], 0.0);
        let e = (3.0f32 * 3.0 + 4.0 * 4.0).sqrt();
        // pixel (6,6): nearest zero is (7,6)/(6,7) -> 1
        assert_eq!(d[6 * w + 6], 1.0);
        assert_eq!(e, 5.0);
    }

    #[test]
    fn diagonal_distance() {
        let (w, h) = (12, 12);
        let mask: Vec<bool> = (0..w * h).map(|i| (i % w) >= 4 && (i / w) >= 4).collect();
        let d = distance_l2(&mask, w, h);
        // (7,7): nearest zero at (3,7)/(7,3) -> 4 ; corner region far from other zeros
        assert_eq!(d[7 * w + 7], 4.0);
        assert!((d[11 * w + 11] - 8.0).abs() < 1e-6);
    }

    #[test]
    fn gradient_is_min_over_thr() {
        let (w, h) = (21, 21);
        let mask: Vec<bool> = (0..w * h).map(|i| (i % w) > 3 && (i % w) < 17 && (i / w) > 3 && (i / w) < 17).collect();
        let g = gradient(&mask, w, h, 4, INTERP_LINEAR);
        assert_eq!(g[10 * w + 10], 1.0); // distance 7 -> clipped to 4 -> 1
        assert!((g[10 * w + 5] - 0.5).abs() < 1e-6); // distance 2 -> 0.5
        assert_eq!(g[0], 0.0);
        // threshold larger than the maximum distance: plain d / thr
        let g = gradient(&mask, w, h, 100, INTERP_LINEAR);
        assert!((g[10 * w + 5] - 2.0 / 100.0).abs() < 1e-6);
    }

    #[test]
    fn constant_is_a_step() {
        let (w, h) = (21, 21);
        let mask: Vec<bool> = (0..w * h).map(|i| (i % w) > 3 && (i % w) < 17 && (i / w) > 3 && (i / w) < 17).collect();
        let g = gradient(&mask, w, h, 3, INTERP_CONSTANT);
        assert_eq!(g[10 * w + 5], 0.0); // distance 2 <= 3
        assert_eq!(g[10 * w + 10], 1.0); // distance 7 > 3
    }

    #[test]
    fn inside_rgb_alpha_gradation() {
        let (w, h) = (21, 21);
        let mut f = frame_rect(w, h, 4, 17, 4, 17);
        let p = Params { inside_thr: 4, ..Params::default() };
        run(&mut f, w, h, &p);
        // outside the mask: transparent; centre: g = 1 -> v = 0 -> alpha 0 ; edge pixel: g = 0.25 -> alpha .75
        assert_eq!(f[0][3], 0.0);
        assert_eq!(f[10 * w + 10][3], 0.0);
        assert!((f[10 * w + 4][3] - 0.75).abs() < 1e-6);
        assert!((f[10 * w + 4][0] - 0.75).abs() < 1e-6); // premultiplied red
    }

    #[test]
    fn invert_flips_the_alpha() {
        let (w, h) = (21, 21);
        let mut f = frame_rect(w, h, 4, 17, 4, 17);
        let p = Params { inside_thr: 4, invert: true, ..Params::default() };
        run(&mut f, w, h, &p);
        assert_eq!(f[10 * w + 10][3], 1.0);
        assert!((f[10 * w + 4][3] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn outside_mode_paints_the_background_of_the_shape() {
        let (w, h) = (21, 21);
        let mut f = frame_rect(w, h, 8, 13, 8, 13);
        let p = Params { in_out: IN_OUTSIDE, outside_thr: 3, ..Params::default() };
        run(&mut f, w, h, &p);
        assert_eq!(f[10 * w + 10][3], 0.0); // inside the shape: a' = 1 - alpha = 0
        assert!(f[10 * w + 6][3] > 0.0); // two pixels left of the shape
    }

    #[test]
    fn full_and_empty_masks_are_degenerate() {
        let (w, h) = (4, 4);
        let mut f = vec![[1.0, 1.0, 1.0, 1.0]; w * h];
        let p = Params { use_bg: true, bg: [0.2, 0.4, 0.6], ..Params::default() };
        run(&mut f, w, h, &p);
        assert_eq!(f[0], [0.2, 0.4, 0.6, 1.0]);
        let mut f = vec![[0.0; 4]; w * h];
        run(&mut f, w, h, &Params::default());
        assert_eq!(f[3], [0.0; 4]);
    }

    #[test]
    fn use_bg_blends_colours() {
        let (w, h) = (21, 21);
        let mut f = frame_rect(w, h, 4, 17, 4, 17);
        let p = Params { inside_thr: 4, use_bg: true, bg: [0.0, 0.0, 1.0], ..Params::default() };
        run(&mut f, w, h, &p);
        assert_eq!(f[10 * w + 10], [0.0, 0.0, 1.0, 1.0]); // centre: BG colour, alpha 1
        assert!((f[10 * w + 4][0] - 0.75).abs() < 1e-6); // edge: 75 % gradation colour
        assert!((f[10 * w + 4][2] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn gaussian_kernel_matches_opencv_tables() {
        assert_eq!(gaussian_kernel(3), vec![0.25, 0.5, 0.25]);
        let k = gaussian_kernel(9);
        let s: f32 = k.iter().sum();
        assert!((s - 1.0).abs() < 1e-6);
        assert!(k[4] > k[3]);
    }

    #[test]
    fn blur_keeps_flat_areas() {
        let g = vec![0.5f32; 100];
        for mode in [BLUR_BOX, BLUR_GAUSS] {
            let b = blur(&g, 10, 10, mode, 3);
            assert!(b.iter().all(|v| (v - 0.5).abs() < 1e-6));
        }
    }

    #[test]
    fn both_mode_inside_part_ignores_the_frame_border() {
        let (w, h) = (21, 21);
        // shape touching the top edge
        let mut f = frame_rect(w, h, 4, 17, 0, 12);
        let p = Params { in_out: IN_BOTH, inside_thr: 4, outside_thr: 4, ..Params::default() };
        run(&mut f, w, h, &p);
        // pixel on the frame edge, in the middle of the shape: no zero above it -> g = 1 -> alpha 0
        assert_eq!(f[0 * w + 10][3], 0.0);
        assert!((f[0 * w + 4][3] - 0.75).abs() < 1e-6); // next to the left side of the shape
    }

    #[test]
    fn padding_makes_border_pixels_dark() {
        let (w, h) = (8, 8);
        let mut a = vec![[1.0, 1.0, 1.0, 1.0]; w * h];
        a[3 * w + 3] = [0.0; 4]; // one hole so the mask is not full
        let mut b = a.clone();
        run(&mut a, w, h, &Params { inside_thr: 4, ..Params::default() });
        run(&mut b, w, h, &Params { inside_thr: 4, padding: true, ..Params::default() });
        assert!(a[0][3] < b[0][3]); // with padding the corner is 1 px from a zero -> brighter (v = 1 - 0.25)
    }
}
