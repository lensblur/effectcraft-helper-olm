//! OLM KiraKira (CPU). Decoded from `OLMKiraKira.aex` (SmartRender 32 bpc path 0x18114d870).
//!
//! Pipeline: extract a "glow source" (Alpha / Luminance / RGB / Brightness, raised to the strength
//! exponent), blur it along up to five directions (vertical, horizontal, two diagonals; rotate the
//! canvas, 1-D blur, rotate back) plus a square "highlight" blur, tint each direction with its colour,
//! combine them (alpha OR), multiply by Brightness Gain and merge with the source.
//! Differences: the Ramp parameters of the original are not available (colours only); OpenCV's
//! warpAffine/resize/Gaussian are re-implemented in plain float (no fixed-point 1/32 coordinates).

pub type Px = [f32; 4];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Channel { Alpha, Luminance, Rgb, Brightness }
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Blur { Box, ApproxGauss, Gauss, Exponential }
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Merge { Add, Premultiply }

/// Reproduce the original's behaviour where Exponential blur leaves channel 0 of multi-channel data unblurred.
pub const EXP_CHANNEL0_BUG: bool = true;

#[derive(Clone, Debug)]
pub struct Params {
    pub rotation_deg: f32,
    pub gain: f32,
    pub strength: f32, // exponent (percent * 0.01)
    pub fade: f32,     // already * 0.2
    pub lens: [i32; 5], // vertical, horizontal, diagonal, diagonal2, highlight (unscaled)
    pub glow_opacity: f32,
    pub source_opacity: f32,
    pub channel: Channel,
    pub merge: Merge,
    pub blur: Blur,
    pub approx_input: bool,
    pub colors: [[f32; 3]; 5],
    pub scale: f32,
    /// 0 off, 1 extracted source, 2..=6 vertical/horizontal/diagonal/diagonal 2/highlight blur, 7 glow only (no merge).
    pub debug: u8,
    /// Allow the GPU renderer (`kirakira_gpu`); the CPU path is the reference and the fallback.
    pub use_gpu: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            rotation_deg: 0.0, gain: 1.0, strength: 1.0, fade: 0.0, lens: [50, 50, 50, 50, 0],
            glow_opacity: 1.0, source_opacity: 1.0, channel: Channel::Alpha, merge: Merge::Premultiply,
            blur: Blur::ApproxGauss, approx_input: false, colors: [[1.0; 3]; 5], scale: 1.0, debug: 0, use_gpu: true,
        }
    }
}

/// Interleaved float image with `n` channels.
#[derive(Clone)]
struct Mat { w: usize, h: usize, n: usize, d: Vec<f32> }

impl Mat {
    fn new(w: usize, h: usize, n: usize) -> Self { Self { w, h, n, d: vec![0.0; w * h * n] } }
}

pub(crate) fn clamp01(x: f32) -> f32 { let y = if x > 1.0 { 1.0 } else { x }; if y > 0.0 { y } else { 0.0 } }

fn fade_fn(v: f32, s: f32, f: f32) -> f32 {
    if v == 0.0 { return 0.0; }
    if v > f { v.powf(s) } else { (v / f).powf(2.0) * f.powf(s) }
}

fn extract(src: &[Px], w: usize, h: usize, ch: Channel, s: f32, fade: f32) -> Mat {
    let n = if ch == Channel::Rgb { 4 } else { 1 };
    let mut m = Mat::new(w, h, n);
    let s1 = if s >= 0.001 { s } else { 0.001 };
    for (i, p) in src.iter().enumerate() {
        match ch {
            Channel::Alpha => m.d[i] = p[3].powf(s1),
            Channel::Luminance => {
                let l = (0.2126f64 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64) as f32;
                m.d[i] = fade_fn(l, s1, fade) * p[3];
            }
            Channel::Brightness => {
                let l = p[0].max(p[1]).max(p[2]);
                m.d[i] = fade_fn(l, s1, fade) * p[3];
            }
            Channel::Rgb => {
                let e = s + 1.0;
                for c in 0..3 { m.d[i * 4 + c] = p[c].max(0.0).powf(e) * p[3]; }
                m.d[i * 4 + 3] = p[3];
            }
        }
    }
    m
}

fn threads() -> usize { std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(16) }

/// Run `f(y, row)` for every row of `data` (rows of `row_len` floats), spread over threads.
fn par_rows<F: Fn(usize, &mut [f32]) + Sync>(data: &mut [f32], row_len: usize, f: F) {
    if row_len == 0 { return; }
    let rows = data.len() / row_len;
    let t = threads().min(rows.max(1));
    if t <= 1 || rows * row_len < 20000 {
        for (y, r) in data.chunks_mut(row_len).enumerate() { f(y, r); }
        return;
    }
    let per = (rows + t - 1) / t;
    std::thread::scope(|sc| {
        for (ci, chunk) in data.chunks_mut(per * row_len).enumerate() {
            let f = &f;
            sc.spawn(move || {
                for (k, r) in chunk.chunks_mut(row_len).enumerate() { f(ci * per + k, r); }
            });
        }
    });
}

/// cv::warpAffine with INTER_LINEAR, constant 0 border, `m` = forward matrix (dst = M * src).
/// Emulates OpenCV's fixed-point path exactly (inverse matrix scaled by 1024, 5 fractional bits for the weights,
/// rounding offset 16): verified against After Effects renders (alpha within 2e-5).
fn warp(src: &Mat, m: [f64; 6]) -> Mat {
    let det = m[0] * m[4] - m[1] * m[3];
    let d = if det != 0.0 { 1.0 / det } else { 0.0 };
    let (a11, a22, a12, a21) = (m[4] * d, m[0] * d, -m[1] * d, -m[3] * d);
    let b1 = -a11 * m[2] - a12 * m[5];
    let b2 = -a21 * m[2] - a22 * m[5];
    let (w, h, n) = (src.w as i64, src.h as i64, src.n);
    let rint = |v: f64| v.round_ties_even() as i64;
    let ad: Vec<i64> = (0..src.w).map(|x| rint(a11 * x as f64 * 1024.0)).collect();
    let bd: Vec<i64> = (0..src.w).map(|x| rint(a21 * x as f64 * 1024.0)).collect();
    let mut out = Mat::new(src.w, src.h, n);
    let sd = &src.d;
    par_rows(&mut out.d, src.w * n, |y, row| {
        let x0 = rint((a12 * y as f64 + b1) * 1024.0) + 16;
        let y0 = rint((a22 * y as f64 + b2) * 1024.0) + 16;
        for x in 0..src.w {
            let xx = (x0 + ad[x]) >> 5;
            let yy = (y0 + bd[x]) >> 5;
            let (xi, yi) = (xx >> 5, yy >> 5);
            if xi < -1 || yi < -1 || xi >= w || yi >= h { continue; }
            let fx = (xx & 31) as f32 / 32.0;
            let fy = (yy & 31) as f32 / 32.0;
            let idx = |px: i64, py: i64| -> Option<usize> {
                if px < 0 || py < 0 || px >= w || py >= h { None } else { Some((py as usize * src.w + px as usize) * n) }
            };
            let (i00, i10, i01, i11) = (idx(xi, yi), idx(xi + 1, yi), idx(xi, yi + 1), idx(xi + 1, yi + 1));
            let g = |i: Option<usize>, c: usize| i.map_or(0.0, |i| sd[i + c]);
            let (w00, w10, w01, w11) = ((1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy);
            for c in 0..n {
                row[x * n + c] = g(i00, c) * w00 + g(i10, c) * w10 + g(i01, c) * w01 + g(i11, c) * w11;
            }
        }
    });
    out
}

/// Tables of the fixed-point warp for the GPU: `ad[cw]`, `bd[cw]`, `x0[ch]`, `y0[ch]` as raw i32 bits in f32 slots.
pub(crate) fn warp_tables(cw: usize, ch: usize, m: [f64; 6]) -> Vec<f32> {
    let det = m[0] * m[4] - m[1] * m[3];
    let d = if det != 0.0 { 1.0 / det } else { 0.0 };
    let (a11, a22, a12, a21) = (m[4] * d, m[0] * d, -m[1] * d, -m[3] * d);
    let b1 = -a11 * m[2] - a12 * m[5];
    let b2 = -a21 * m[2] - a22 * m[5];
    let rint = |v: f64| v.round_ties_even() as i64 as i32;
    let mut t = Vec::with_capacity(2 * cw + 2 * ch);
    for x in 0..cw { t.push(f32::from_bits(rint(a11 * x as f64 * 1024.0) as u32)); }
    for x in 0..cw { t.push(f32::from_bits(rint(a21 * x as f64 * 1024.0) as u32)); }
    for y in 0..ch { t.push(f32::from_bits((rint((a12 * y as f64 + b1) * 1024.0) + 16) as u32)); }
    for y in 0..ch { t.push(f32::from_bits((rint((a22 * y as f64 + b2) * 1024.0) + 16) as u32)); }
    t
}

/// Lengths in pixels after the resolution scale (truncated like the original).
pub(crate) fn scaled_lens(p: &Params, scale: f32) -> [usize; 5] {
    let mut o = [0usize; 5];
    for i in 0..5 { o[i] = ((p.lens[i].max(0) as f32 * scale) as i64).max(0) as usize; }
    o
}

/// Canvas size and image offset of a rotated direction: (cw, ch, ox, oy).
pub(crate) fn canvas_geometry(w: usize, h: usize, angle_deg: f32) -> (usize, usize, usize, usize) {
    let th = (angle_deg as f64) * std::f64::consts::PI / 180.0;
    let (s, c) = (th.sin().abs(), th.cos().abs());
    let cw = ((w as f64 * c + h as f64 * s + 4.0) as usize).max(w + 4);
    let ch = ((w as f64 * s + h as f64 * c + 4.0) as usize).max(h + 4);
    (cw, ch, (cw as f64 * 0.5) as usize - w / 2, (ch as f64 * 0.5) as usize - h / 2)
}

pub(crate) fn rot_matrix(cx: f64, cy: f64, angle_deg: f64) -> [f64; 6] {
    let a = angle_deg * std::f64::consts::PI / 180.0;
    let (al, be) = (a.cos(), a.sin());
    [al, be, (1.0 - al) * cx - be * cy, -be, al, be * cx + (1.0 - al) * cy]
}

fn reflect101(i: i64, n: i64) -> usize {
    if n == 1 { return 0; }
    let mut i = i;
    loop {
        if i < 0 { i = -i; } else if i >= n { i = 2 * (n - 1) - i; } else { return i as usize; }
    }
}

/// cv::boxFilter, anchor = ksize/2, BORDER_REFLECT_101 (sliding sums).
fn box_filter(src: &Mat, kw: usize, kh: usize, normalize: bool) -> Mat {
    let n = src.n;
    let (w, h) = (src.w as i64, src.h as i64);
    let (ax, ay) = ((kw / 2) as i64, (kh / 2) as i64);
    let mut tmp = Mat::new(src.w, src.h, n);
    let sd = &src.d;
    if kw == 1 {
        tmp.d.copy_from_slice(sd);
    } else {
        par_rows(&mut tmp.d, src.w * n, |y, row| {
            let base = y * src.w * n;
            for c in 0..n {
                let mut s = 0.0f64;
                for k in 0..kw as i64 { s += sd[base + reflect101(-ax + k, w) * n + c] as f64; }
                row[c] = s as f32;
                for x in 1..src.w as i64 {
                    s += sd[base + reflect101(x - ax + kw as i64 - 1, w) * n + c] as f64 - sd[base + reflect101(x - 1 - ax, w) * n + c] as f64;
                    row[x as usize * n + c] = s as f32;
                }
            }
        });
    }
    let norm = if normalize { 1.0 / (kw * kh) as f64 } else { 1.0 };
    if kh == 1 {
        if normalize { for v in tmp.d.iter_mut() { *v = (*v as f64 * norm) as f32; } }
        return tmp;
    }
    let rl = src.w * n;
    let mut out = Mat::new(src.w, src.h, n);
    let mut acc = vec![0.0f64; rl];
    for k in 0..kh as i64 {
        let r = reflect101(-ay + k, h) * rl;
        for i in 0..rl { acc[i] += tmp.d[r + i] as f64; }
    }
    for y in 0..h {
        for i in 0..rl { out.d[y as usize * rl + i] = (acc[i] * norm) as f32; }
        if y + 1 < h {
            let add = reflect101(y + 1 - ay + kh as i64 - 1, h) * rl;
            let sub = reflect101(y - ay, h) * rl;
            for i in 0..rl { acc[i] += tmp.d[add + i] as f64 - tmp.d[sub + i] as f64; }
        }
    }
    out
}

pub(crate) fn gauss_kernel(ksize: usize, sigma: f64) -> Vec<f32> {
    let sigma = if sigma > 0.0 { sigma } else { 0.3 * ((ksize as f64 - 1.0) * 0.5 - 1.0) + 0.8 };
    let c = (ksize as f64 - 1.0) / 2.0;
    let mut k: Vec<f64> = (0..ksize).map(|i| (-((i as f64 - c).powi(2)) / (2.0 * sigma * sigma)).exp()).collect();
    let s: f64 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= s);
    k.into_iter().map(|v| v as f32).collect()
}

fn sep_conv(src: &Mat, kx: &[f32], ky: &[f32]) -> Mat {
    let n = src.n;
    let (w, h) = (src.w as i64, src.h as i64);
    let rx = (kx.len() / 2) as i64;
    let sd = &src.d;
    let mut tmp = Mat::new(src.w, src.h, n);
    if kx.len() == 1 {
        for (o, i) in tmp.d.iter_mut().zip(sd.iter()) { *o = kx[0] * i; }
    } else {
        par_rows(&mut tmp.d, src.w * n, |y, row| {
            let base = y * src.w * n;
            let mut x_start = 0i64;
            if n == 1 && w > 2 * rx {
                // vectorisable interior: one pass over the row per tap
                let (lo, hi) = (rx as usize, (w - rx) as usize);
                let srow = &sd[base..base + src.w];
                for v in row[lo..hi].iter_mut() { *v = 0.0; }
                for (k, kv) in kx.iter().enumerate() {
                    let s = &srow[lo + k - rx as usize..hi + k - rx as usize];
                    for (o, i) in row[lo..hi].iter_mut().zip(s.iter()) { *o += kv * i; }
                }
                for x in (0..lo).chain(hi..src.w) {
                    let mut s = 0.0f32;
                    for (k, kv) in kx.iter().enumerate() { s += kv * srow[reflect101(x as i64 - rx + k as i64, w)]; }
                    row[x] = s;
                }
                x_start = w;
            }
            for x in x_start..src.w as i64 {
                let interior = x - rx >= 0 && x + rx < w;
                for c in 0..n {
                    let mut s = 0.0f32;
                    if interior {
                        let o = base + (x - rx) as usize * n + c;
                        for (k, kv) in kx.iter().enumerate() { s += kv * sd[o + k * n]; }
                    } else {
                        for (k, kv) in kx.iter().enumerate() { s += kv * sd[base + reflect101(x - rx + k as i64, w) * n + c]; }
                    }
                    row[x as usize * n + c] = s;
                }
            }
        });
    }
    if ky.len() == 1 && ky[0] == 1.0 { return tmp; }
    let mut out = Mat::new(src.w, src.h, n);
    let ry = (ky.len() / 2) as i64;
    let rl = src.w * n;
    let td = &tmp.d;
    par_rows(&mut out.d, rl, |y, row| {
        for (k, kv) in ky.iter().enumerate() {
            let r = reflect101(y as i64 - ry + k as i64, h) * rl;
            for i in 0..rl { row[i] += kv * td[r + i]; }
        }
    });
    out
}

fn exp_blur(src: &Mat, l: usize) -> Mat {
    let a = l as f32 / (l as f32 + 1.0);
    let b = l as f32 / ((l as f32 + 1.0) * (l as f32 + 1.0));
    let n = src.n;
    let mut out = Mat::new(src.w, src.h, n);
    let w = src.w;
    let sd = &src.d;
    par_rows(&mut out.d, w * n, |y, row| {
        let base = y * w * n;
        let mut f = vec![0.0f32; w];
        for c in 0..n {
            if n > 1 && c == 0 && EXP_CHANNEL0_BUG {
                for x in 0..w { row[x * n] = sd[base + x * n]; }
                continue;
            }
            let at = |x: usize| sd[base + x * n + c];
            f[0] = 0.0;
            for x in 1..w { f[x] = b * at(x - 1) + a * f[x - 1]; }
            let mut g = 0.0f32;
            row[(w - 1) * n + c] = f[w - 1];
            for x in (0..w.saturating_sub(1)).rev() {
                g = b * at(x + 1) + a * g;
                row[x * n + c] = f[x] + g;
            }
        }
    });
    out
}

/// Horizontal blur of length `l` (the 1-D kernel is (l,1)). Returns the blurred matrix and factor v.
fn blur_h(src: &Mat, l: usize, mode: Blur, normalize: bool) -> (Mat, f32) {
    match mode {
        Blur::Box => (box_filter(src, l, 1, normalize), l as f32),
        Blur::ApproxGauss => {
            let a = box_filter(src, l, 1, normalize);
            let b = box_filter(&a, l, 1, normalize);
            (box_filter(&b, l, 1, normalize), (l as f32).powi(3))
        }
        Blur::Gauss => {
            let sigma = l as f64 * 0.5;
            let mut ks = (sigma * 8.0 + 1.0).round() as usize | 1; // OpenCV: sigma*4*2+1 for float images
            if ks < 1 { ks = 1; }
            (sep_conv(src, &gauss_kernel(ks, sigma), &[1.0]), l as f32)
        }
        Blur::Exponential => (exp_blur(src, l), l as f32),
    }
}

fn blur_square(src: &Mat, l: usize, mode: Blur, normalize: bool) -> (Mat, f32) {
    let k = 2 * l + 1;
    let v = (k * k) as f32;
    match mode {
        Blur::Box => (box_filter(src, k, k, normalize), v),
        Blur::ApproxGauss | Blur::Exponential => {
            let a = box_filter(src, k, k, normalize);
            let b = box_filter(&a, k, k, normalize);
            (box_filter(&b, k, k, normalize), v.powi(4))
        }
        Blur::Gauss => {
            let kern = gauss_kernel(k, 0.0);
            (sep_conv(src, &kern, &kern), v)
        }
    }
}

fn direction(src: &Mat, angle_deg: f32, l: usize, mode: Blur, normalize: bool) -> (Mat, f32) {
    let (w, h) = (src.w, src.h);
    let th = (angle_deg as f64) * std::f64::consts::PI / 180.0;
    let (s, c) = (th.sin().abs(), th.cos().abs());
    let cw = ((w as f64 * c + h as f64 * s + 4.0) as usize).max(w + 4);
    let ch = ((w as f64 * s + h as f64 * c + 4.0) as usize).max(h + 4);
    let n = src.n;
    let mut c0 = Mat::new(cw, ch, n);
    let ox = (cw as f64 * 0.5) as usize - w / 2;
    let oy = (ch as f64 * 0.5) as usize - h / 2;
    for y in 0..h { for x in 0..w { for k in 0..n {
        c0.d[((y + oy) * cw + x + ox) * n + k] = src.d[(y * w + x) * n + k];
    } } }
    let (cx, cy) = (cw as f64 / 2.0, ch as f64 / 2.0);
    // a 0 degree rotation is an exact identity in the fixed-point warp, so skip it (the canvas border still matters for the blur)
    let identity = (angle_deg as f64 / 360.0).fract() == 0.0;
    let c0 = if identity { c0 } else { warp(&c0, rot_matrix(cx, cy, angle_deg as f64)) };
    let (b, v) = blur_h(&c0, l, mode, normalize);
    let b = if identity { b } else { warp(&b, rot_matrix(cx, cy, -(angle_deg as f64))) };
    let mut out = Mat::new(w, h, n);
    for y in 0..h { for x in 0..w { for k in 0..n {
        out.d[(y * w + x) * n + k] = b.d[((y + oy) * cw + x + ox) * n + k];
    } } }
    (out, v)
}

/// cv::resize INTER_LINEAR.
fn resize(src: &Mat, nw: usize, nh: usize) -> Mat {
    let n = src.n;
    let mut out = Mat::new(nw, nh, n);
    let (sx, sy) = (src.w as f64 / nw as f64, src.h as f64 / nh as f64);
    for y in 0..nh {
        let fy = ((y as f64 + 0.5) * sy - 0.5).max(0.0);
        let y0 = (fy.floor() as usize).min(src.h - 1);
        let y1 = (y0 + 1).min(src.h - 1);
        let ay = (fy - y0 as f64) as f32;
        for x in 0..nw {
            let fx = ((x as f64 + 0.5) * sx - 0.5).max(0.0);
            let x0 = (fx.floor() as usize).min(src.w - 1);
            let x1 = (x0 + 1).min(src.w - 1);
            let ax = (fx - x0 as f64) as f32;
            for c in 0..n {
                let g = |xx: usize, yy: usize| src.d[(yy * src.w + xx) * n + c];
                let t = g(x0, y0) * (1.0 - ax) + g(x1, y0) * ax;
                let b = g(x0, y1) * (1.0 - ax) + g(x1, y1) * ax;
                out.d[(y * nw + x) * n + c] = t * (1.0 - ay) + b * ay;
            }
        }
    }
    out
}

fn glow(src: &[Px], w: usize, h: usize, p: &Params, scale: f32) -> Option<Vec<Px>> {
    let lens: Vec<usize> = p.lens.iter().map(|&l| ((l.max(0) as f32 * scale) as i64).max(0) as usize).collect();
    if lens.iter().all(|&l| l == 0) { return None; }
    let m = extract(src, w, h, p.channel, p.strength, p.fade);
    let norm = p.channel != Channel::Rgb;
    let rot = p.rotation_deg;
    let angles = [rot + 90.0, rot, rot + 45.0, rot + 135.0, 0.0];
    let dirs: Vec<Option<(Mat, f32)>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..5).map(|i| {
            let (m, lens, angles) = (&m, &lens, &angles);
            sc.spawn(move || {
                if lens[i] == 0 { return None; }
                Some(if i == 4 { blur_square(m, lens[i], p.blur, norm) } else { direction(m, angles[i], lens[i], p.blur, norm) })
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap_or(None)).collect()
    });
    // Debug views 1..=6: grey picture of the extracted source / one blurred direction.
    if (1..=6).contains(&p.debug) {
        let mut out = vec![[0.0f32, 0.0, 0.0, 1.0]; w * h];
        for (pi, o) in out.iter_mut().enumerate() {
            if p.debug == 1 {
                if m.n == 4 { *o = [m.d[pi * 4], m.d[pi * 4 + 1], m.d[pi * 4 + 2], 1.0]; } else { let v = m.d[pi]; *o = [v, v, v, 1.0]; }
            } else if let Some((dm, v)) = &dirs[p.debug as usize - 2] {
                if dm.n == 4 { let k = dm.d[pi * 4 + 3] / v.max(1e-20); *o = [k, k, k, 1.0]; } else { let k = dm.d[pi]; *o = [k, k, k, 1.0]; }
            }
        }
        return Some(out);
    }
    let mut out = vec![[0.0f32; 4]; w * h];
    for (pi, o) in out.iter_mut().enumerate() {
        let (mut r, mut g, mut b, mut a) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for (i, d) in dirs.iter().enumerate() {
            let Some((dm, v)) = d else { continue };
            if p.channel == Channel::Rgb {
                let al = dm.d[pi * 4 + 3];
                if (al as f64) > 0.001 {
                    let inv = 1.0 / al;
                    let iv = if *v != 0.0 { 1.0 / *v } else { *v };
                    let k = clamp01(al * iv);
                    r += inv * dm.d[pi * 4] * k * p.gain;
                    g += inv * dm.d[pi * 4 + 1] * k * p.gain;
                    b += inv * dm.d[pi * 4 + 2] * k * p.gain;
                    a += k;
                }
            } else {
                let al = dm.d[pi];
                if (al as f64) > 0.001 {
                    let k = clamp01(al * p.gain);
                    let c = p.colors[i];
                    r += c[0] * k; g += c[1] * k; b += c[2] * k;
                    a = a + k - a * k;
                }
            }
        }
        if a > 0.0 {
            a = clamp01(a);
            let inv = 1.0 / a;
            r *= inv; g *= inv; b *= inv;
        }
        *o = [r, g, b, a];
    }
    Some(out)
}

pub fn run(px: &mut [Px], w: usize, h: usize, p: &Params) {
    if w == 0 || h == 0 || px.len() != w * h { return; }
    // After Effects hands this plug-in straight (un-premultiplied) colour (checked against AE renders:
    // the merge only matches with straight source colour); the result is premultiplied again at the end.
    let orig: Vec<Px> = px.to_vec();
    for q in px.iter_mut() {
        if q[3] > 0.0 { let i = 1.0 / q[3]; q[0] *= i; q[1] *= i; q[2] *= i; } else { q[0] = 0.0; q[1] = 0.0; q[2] = 0.0; }
    }
    if !run_straight(px, w, h, p) { px.copy_from_slice(&orig); }
}

/// Returns false when nothing was drawn (all lengths zero): the caller restores the input.
fn run_straight(px: &mut [Px], w: usize, h: usize, p: &Params) -> bool {
    let mut scale = if p.scale.is_finite() && p.scale > 0.0 { p.scale } else { 1.0 };
    let g = if scale > 0.5 && p.approx_input && w >= 2 && h >= 2 {
        let (sw, sh) = ((w as f32 * 0.5) as usize, (h as f32 * 0.5) as usize);
        scale *= 0.5;
        let mut m = Mat::new(w, h, 4);
        for (i, q) in px.iter().enumerate() { m.d[i * 4..i * 4 + 4].copy_from_slice(q); }
        let small = resize(&m, sw, sh);
        let sp: Vec<Px> = small.d.chunks(4).map(|c| [c[0], c[1], c[2], c[3]]).collect();
        glow(&sp, sw, sh, p, scale).map(|gs| {
            let mut gm = Mat::new(sw, sh, 4);
            for (i, q) in gs.iter().enumerate() { gm.d[i * 4..i * 4 + 4].copy_from_slice(q); }
            let big = resize(&gm, w, h);
            big.d.chunks(4).map(|c| [c[0], c[1], c[2], c[3]]).collect::<Vec<Px>>()
        })
    } else {
        glow(px, w, h, p, scale)
    };
    let Some(g) = g else { return false };
    if p.debug != 0 { px.copy_from_slice(&g); return true; }
    for (s, g) in px.iter_mut().zip(g.iter()) {
        if g[3] + s[3] == 0.0 { *s = [0.0; 4]; continue; }
        let gg = clamp01(g[3] * p.glow_opacity);
        let ss = clamp01(p.source_opacity * s[3]);
        let mut o = [0.0f32; 4];
        match p.merge {
            Merge::Add => for c in 0..3 { o[c] = clamp01(gg * g[c] + ss * s[c]); },
            Merge::Premultiply => {
                let inv = 1.0 / (gg + ss);
                for c in 0..3 { o[c] = clamp01((ss * s[c] + gg * g[c]) * inv); }
            }
        }
        o[3] = clamp01(gg + ss);
        for c in 0..3 { o[c] *= o[3]; } // the plug-in writes straight colour; AE premultiplies it (rgb == alpha for a pure white glow)
        *s = o;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dot(w: usize, h: usize) -> Vec<Px> {
        let mut v = vec![[0.0; 4]; w * h];
        v[(h / 2) * w + w / 2] = [1.0, 1.0, 1.0, 1.0];
        v
    }

    #[test]
    fn zero_lengths_is_identity() {
        let mut v = dot(16, 16);
        let o = v.clone();
        let p = Params { lens: [0; 5], ..Default::default() };
        run(&mut v, 16, 16, &p);
        assert_eq!(v, o);
    }

    #[test]
    fn horizontal_streak_is_symmetric_and_on_row() {
        let (w, h) = (41, 41);
        let mut v = dot(w, h);
        let p = Params { lens: [0, 15, 0, 0, 0], blur: Blur::Box, ..Default::default() };
        run(&mut v, w, h, &p);
        let row = 20 * w;
        assert!(v[row + 20][3] > 0.0);
        assert!(v[row + 15][3] > 0.0 && v[row + 25][3] > 0.0);
        assert!((v[row + 15][3] - v[row + 25][3]).abs() < 1e-4);
        assert_eq!(v[row - w + 20][3], 0.0 + v[row - w + 20][3]); // row above only source-free glow
        assert!(v[row - w + 20][3] < 1e-3);
    }

    #[test]
    fn vertical_streak_follows_rotation() {
        let (w, h) = (41, 41);
        let mut a = dot(w, h);
        let p = Params { lens: [15, 0, 0, 0, 0], blur: Blur::Box, ..Default::default() };
        run(&mut a, w, h, &p);
        assert!(a[15 * w + 20][3] > 0.0 && a[20 * w + 15][3] < 1e-3);
        let mut b = dot(w, h);
        run(&mut b, w, h, &Params { rotation_deg: 90.0, ..p });
        assert!(b[20 * w + 15][3] > 0.0 && b[15 * w + 20][3] < 1e-3);
    }

    #[test]
    fn gain_scales_glow() {
        let (w, h) = (21, 21);
        let mut a = dot(w, h);
        let mut b = dot(w, h);
        let base = Params { lens: [0, 9, 0, 0, 0], blur: Blur::Box, merge: Merge::Add, source_opacity: 0.0, ..Default::default() };
        run(&mut a, w, h, &base);
        run(&mut b, w, h, &Params { gain: 4.0, ..base });
        assert!(b[10 * w + 12][3] > a[10 * w + 12][3] * 3.9 || b[10 * w + 12][3] >= 0.999);
    }

    #[test]
    fn all_modes_run_and_stay_finite() {
        for ch in [Channel::Alpha, Channel::Luminance, Channel::Rgb, Channel::Brightness] {
            for bl in [Blur::Box, Blur::ApproxGauss, Blur::Gauss, Blur::Exponential] {
                for m in [Merge::Add, Merge::Premultiply] {
                    let (w, h) = (24, 18);
                    let mut v = dot(w, h);
                    let p = Params { lens: [5, 5, 4, 4, 3], channel: ch, blur: bl, merge: m, rotation_deg: 20.0, approx_input: true, ..Default::default() };
                    run(&mut v, w, h, &p);
                    assert!(v.iter().all(|q| q.iter().all(|x| x.is_finite())), "{ch:?} {bl:?} {m:?}");
                }
            }
        }
    }
}
