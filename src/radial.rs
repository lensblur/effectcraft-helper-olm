//! OLM Radial Blur, host independent and `std` only: the CPU reference of the effect.
//!
//! The plug-in is the same engine as OLM Directional Blur (component labelling for *Size
//! Variation*, Gaussian tables, *Edge Fade*, noise, scatter with a "max alpha" channel), but it
//! runs on a polar resampling of the frame instead of a rotated canvas:
//!
//!  1. the frame (straight colour) is resampled onto a polar canvas around *Center*, through the
//!     *Ellipse* transform. *Zoom*: rows = angle (`360 × Quality` rows), columns = radius, the blur
//!     runs along the radius. *Rotation*: rows = radius, columns = angle (cyclic), the blur runs
//!     along the angle. Alongside the colour, the size multiplier and the noise multiplier are
//!     resampled,
//!  2. per row: *Edge Fade* smoothing of the alpha, then a Gaussian scatter of every pixel to both
//!     sides (*Inner* = towards smaller radius / counter-clockwise, *Outer* = the other way),
//!     normalised by the accumulated weight; the alpha of the result is the largest weight,
//!  3. every output pixel looks up its polar coordinates and samples the blurred canvas
//!     bilinearly, then *Brightness Gain* is applied to the straight colour (clamped at 1).
//!
//! The order of the floating-point operations follows the disassembly (see NOTES.md §13).
//!
//! Colour convention: like [`crate::dirblur`], the blur works on straight colour; the host's
//! premultiplied frame is un-multiplied on the way in and multiplied again on the way out.

use crate::dirblur::{Mt19937, cvtt, label_components, par_rows, par_rows2};

/// All parameters, in the units of the original plug-in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    /// `true` = Zoom, `false` = Rotation.
    pub zoom: bool,
    /// Centre in buffer pixels.
    pub center: [f32; 2],
    pub out_len: i32,
    /// 1 = Add, 2 = Max, 3 = Override (only used by Rotation).
    pub out_mode: i32,
    pub out_offset: i32,
    pub out_fade: i32,
    pub in_len: i32,
    pub in_mode: i32,
    pub in_offset: i32,
    pub in_fade: i32,
    pub repeat_border: bool,
    pub ratio: f32,
    /// Ellipse angle in radians.
    pub angle: f32,
    pub quality: f32,
    pub gain: f32,
    /// Percent.
    pub size_variation: f32,
    /// Percent.
    pub noise_amount: f32,
    /// 1 = Smooth, 2 = Block, 3 = Layer.
    pub noise_type: i32,
    pub seed: i32,
    /// Noise offset in radians.
    pub noise_offset: f32,
    pub thickness: f32,
    /// Buffer pixels per layer pixel.
    pub scale: f32,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            zoom: true,
            center: [0.0, 0.0],
            out_len: 0,
            out_mode: 1,
            out_offset: 0,
            out_fade: 0,
            in_len: 0,
            in_mode: 1,
            in_offset: 0,
            in_fade: 0,
            repeat_border: true,
            ratio: 1.0,
            angle: 0.0,
            quality: 5.0,
            gain: 1.0,
            size_variation: 0.0,
            noise_amount: 0.0,
            noise_type: 1,
            seed: 1,
            noise_offset: 0.0,
            thickness: 10.0,
            scale: 1.0,
        }
    }
}

/// One lane of the plug-in's vector `sinf` (π-reduction, 4-part Cody–Waite, 4 coefficients).
pub fn ae_sin_lane(x: f32) -> f32 {
    let ax = f32::from_bits(x.to_bits() & 0x7fff_ffff);
    let sign = x.to_bits() & 0x8000_0000;
    let t = ax * f32::from_bits(0x3ea2_f983) + f32::from_bits(0x4b40_0000);
    let par = t.to_bits() << 31;
    let n = t - f32::from_bits(0x4b40_0000);
    let mut r = ax - f32::from_bits(0x4049_0000) * n;
    r -= f32::from_bits(0x3a7d_a000) * n;
    r -= f32::from_bits(0x3422_2000) * n;
    r -= f32::from_bits(0x2cb4_611a) * n;
    let r2 = r * r;
    let rs = f32::from_bits(r.to_bits() ^ par);
    let mut p = f32::from_bits(0x362e_def8) * r2 + f32::from_bits(0xb94f_b7ff);
    p = p * r2 + f32::from_bits(0x3c08_8766);
    p = p * r2 + f32::from_bits(0xbe2a_aaa6);
    let q = (r2 * p) * rs;
    f32::from_bits((rs + q).to_bits() ^ sign)
}

/// `(sin a, cos a)` exactly as the plug-in's statically linked CRT routine computes them for the
/// angle table (cos as `sin(|a| + π/2)`, so the last bit differs from a correctly rounded cosine).
pub fn ae_sincos(a: f32) -> (f32, f32) {
    let ax = f32::from_bits(a.to_bits() & 0x7fff_ffff);
    if ax < f32::from_bits(0x3900_0000) {
        return (a, 1.0 - (ax * ax) * 0.5);
    }
    (ae_sin_lane(a), ae_sin_lane(ax + f32::from_bits(0x3fc9_0fdb)))
}

fn maxss(dst: f32, src: f32) -> f32 {
    if dst > src { dst } else { src }
}

/// The Gaussian tables of the original: `exp(-i² / (2 (n/3)² + ε))`, `n` entries.
fn gauss(n: i32) -> Vec<f32> {
    let n = n.max(0);
    let mut t = n as f32 * n as f32;
    t *= 0.111_111_12;
    t += t;
    let denom = (f64::from(t) + 1e-5) as f32;
    let rcp = 1.0 / denom;
    (0..n).map(|i| ((-(i * i)) as f32 * rcp).exp()).collect()
}

fn tab(t: &[f32], idx: i32) -> f32 {
    if idx >= 0 && (idx as usize) < t.len() { t[idx as usize] } else { 0.0 }
}

// ---------------------------------------------------------------------------------------------
// samplers (bit-for-bit the semantics of the original, including the extrapolation of the
// non-repeating colour sampler just outside the frame)
// ---------------------------------------------------------------------------------------------

/// Colour sampler without *Repeat Border*. Returns the straight colour, the covered alpha and
/// whether anything was hit.
fn sample_colour(img: &[[f32; 4]], w: i32, h: i32, x: f32, y: f32) -> ([f32; 4], bool) {
    let (xi, yi) = (cvtt(x), cvtt(y));
    if xi <= -2 || xi >= w || yi <= -2 || yi >= h {
        return ([0.0; 4], false);
    }
    let fx = x - xi as f32;
    let fy = y - yi as f32;
    let mut acc = [0.0f32; 4];
    let mut wsum = 0.0f32;
    let mut add = |t: f32, px: [f32; 4]| {
        let ta = t * px[3];
        acc[3] += ta;
        acc[2] += ta * px[2];
        acc[1] += ta * px[1];
        acc[0] += ta * px[0];
    };
    if yi >= 0 {
        let wy = 1.0 - fy;
        let row = (yi * w) as usize;
        if xi >= 0 {
            let t = (1.0 - fx) * wy;
            wsum = t;
            add(t, img[row + xi as usize]);
        }
        if xi + 1 < w {
            let t = wy * fx;
            wsum += t;
            add(t, img[row + (xi + 1) as usize]);
        }
    }
    if yi + 1 < h {
        let row = ((yi + 1) * w) as usize;
        if xi >= 0 {
            let t = (1.0 - fx) * fy;
            wsum += t;
            add(t, img[row + xi as usize]);
        }
        if xi + 1 < w {
            let t = fy * fx;
            wsum += t;
            add(t, img[row + (xi + 1) as usize]);
        }
    }
    if acc[3] == 0.0 {
        return (acc, false);
    }
    let inv = 1.0 / acc[3];
    ([acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] / wsum], true)
}

/// Colour sampler with *Repeat Border* (clamped coordinates).
fn sample_colour_clamped(img: &[[f32; 4]], w: i32, h: i32, x: f32, y: f32) -> ([f32; 4], bool) {
    let (xi, yi) = (cvtt(x), cvtt(y));
    let fx = x - xi as f32;
    let fy = y - yi as f32;
    let cl = |v: i32, n: i32| v.min(n - 1).max(0) as usize;
    let (x0, x1, y0, y1) = (cl(xi, w), cl(xi + 1, w), cl(yi, h), cl(yi + 1, h));
    let wu = w as usize;
    let mut acc = [0.0f32; 4];
    let mut add = |t: f32, px: [f32; 4]| {
        let ta = t * px[3];
        acc[3] += ta;
        acc[2] += ta * px[2];
        acc[1] += ta * px[1];
        acc[0] += ta * px[0];
    };
    add((1.0 - fx) * (1.0 - fy), img[y0 * wu + x0]);
    add((1.0 - fy) * fx, img[y0 * wu + x1]);
    add((1.0 - fx) * fy, img[y1 * wu + x0]);
    add(fy * fx, img[y1 * wu + x1]);
    if acc[3] == 0.0 {
        return (acc, false);
    }
    let inv = 1.0 / acc[3];
    let hit = xi > -2 && xi < w && yi > -2 && yi < h;
    ([acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3]], hit)
}

/// One-channel plane sampler without *Repeat Border*.
fn sample_plane(p: &[f32], w: i32, h: i32, x: f32, y: f32) -> f32 {
    let (xi, yi) = (cvtt(x), cvtt(y));
    if xi <= -2 || xi >= w || yi <= -2 || yi >= h {
        return 0.0;
    }
    let fx = x - xi as f32;
    let fy = y - yi as f32;
    let (mut acc, mut wsum) = (0.0f32, 0.0f32);
    if yi >= 0 {
        let wy = 1.0 - fy;
        let row = (yi * w) as usize;
        if xi >= 0 {
            let t = (1.0 - fx) * wy;
            wsum = t;
            acc = t * p[row + xi as usize];
        }
        if xi + 1 < w {
            let t = wy * fx;
            wsum += t;
            acc += t * p[row + (xi + 1) as usize];
        }
    }
    if yi + 1 < h {
        let row = ((yi + 1) * w) as usize;
        if xi >= 0 {
            let t = (1.0 - fx) * fy;
            wsum += t;
            acc += t * p[row + xi as usize];
        }
        if xi + 1 < w {
            let t = fy * fx;
            wsum += t;
            acc += t * p[row + (xi + 1) as usize];
        }
    }
    if wsum == 0.0 { acc } else { acc / wsum }
}

/// One-channel plane sampler with *Repeat Border*.
///
/// The original has an off-by-one here: the two right-hand taps are read one element beyond the
/// clamped right neighbour (`p[row + x1 + 1]`, not `p[row + x1]`), so the result is
/// `(1 - fx) * p[x0] + fx * p[x0 + 2]` and the last column reads into the next row. Verified against
/// 3 294 runtime samples captured from After Effects (max error 1e-7).
fn sample_plane_clamped(p: &[f32], w: i32, h: i32, x: f32, y: f32) -> f32 {
    let (xi, yi) = (cvtt(x), cvtt(y));
    let fx = x - xi as f32;
    let fy = y - yi as f32;
    let cl = |v: i32, n: i32| v.min(n - 1).max(0) as usize;
    let (x0, x1, y0, y1) = (cl(xi, w), cl(xi + 1, w), cl(yi, h), cl(yi + 1, h));
    let wu = w as usize;
    let at = |i: usize| p.get(i).copied().unwrap_or(0.0);
    let a = (1.0 - fx) * (1.0 - fy) * at(y0 * wu + x0);
    let b = a + (1.0 - fy) * fx * at(y0 * wu + x1 + 1);
    let c = b + (1.0 - fx) * fy * at(y1 * wu + x0);
    c + fy * fx * at(y1 * wu + x1 + 1)
}

// ---------------------------------------------------------------------------------------------
// noise
// ---------------------------------------------------------------------------------------------

/// The value-noise grid of the plug-in (100-entry table, Mersenne Twister).
struct Noise {
    gw: usize,
    cell: f32,
    g: Vec<f32>,
}

impl Noise {
    fn build(w: usize, h: usize, thickness: f32, offset: f32, seed: i32) -> Noise {
        let cell = if thickness > 0.0 { thickness } else { 1.0 };
        let inv = 1.0 / cell;
        let gw = (w as f32 * inv + 3.0) as usize;
        let gh = (h as f32 * inv + 3.0) as usize;
        let mut rng = Mt19937::new(seed as u32);
        let mut rnd = || (f64::from(rng.next_u32()) * 2.328_306_436_538_696_3e-10) as f32;
        const N: usize = 100;
        let tbl: Vec<f32> = (0..=N).map(|_| rnd() * 2.0 - 1.0).collect();
        let mut g = vec![0.0f32; gw * gh];
        for v in g.iter_mut() {
            let base = rnd();
            let mut ph = N as f32 * rnd() + offset;
            while ph >= N as f32 {
                ph -= N as f32;
            }
            let i = ph as usize;
            let f = ph - i as f32;
            let s = (3.0 - (f + f)) * (f * f);
            let a = (1.0 - s) * tbl[i] * 0.5;
            let b = s * tbl[i + 1] * 0.5;
            let val = base + (a + b);
            *v = if val >= 0.0 { val.min(1.0) } else { 0.0 };
        }
        Noise { gw, cell, g }
    }

    fn sample(&self, x: usize, y: usize, smooth: bool) -> f32 {
        self.sample_at(x, y, smooth)
    }

    fn sample_at(&self, x: usize, y: usize, smooth: bool) -> f32 {
        let inv = 1.0 / self.cell;
        let (u, v) = (x as f32 * inv, y as f32 * inv);
        let (ix, iy) = (u as usize, v as usize);
        if !smooth {
            return self.g[iy * self.gw + ix];
        }
        let (fx, fy) = (u - ix as f32, v - iy as f32);
        let sx = (3.0 - (fx + fx)) * (fx * fx);
        let sy = (3.0 - (fy + fy)) * (fy * fy);
        let g = |xx: usize, yy: usize| self.g[yy * self.gw + xx];
        // Same association as the original: (t10 + t00) + (t11 + t01).
        let t00 = ((1.0 - sx) * (1.0 - sy)) * g(ix, iy);
        let t10 = ((1.0 - sy) * sx) * g(ix + 1, iy);
        let t01 = ((1.0 - sx) * sy) * g(ix, iy + 1);
        let t11 = (sy * sx) * g(ix + 1, iy + 1);
        (t10 + t00) + (t11 + t01)
    }
}

// ---------------------------------------------------------------------------------------------
// geometry
// ---------------------------------------------------------------------------------------------

struct Geo {
    cx: f32,
    cy: f32,
    ratio: f32,
    ce: f32,
    se: f32,
}

impl Geo {
    /// Polar canvas point (radius `r`, with the unit direction `(cos, sin)`) → frame position.
    fn forward(&self, bx: f32, ay: f32) -> (f32, f32) {
        // x = ce·B − se·A, y = se·B + ce·A (+ centre)
        let y = self.se * bx + self.ce * ay + self.cy;
        let x = self.ce * bx - self.se * ay + self.cx;
        (x, y)
    }

    /// Frame position → (radius, angle in [0, 2π)).
    fn inverse(&self, x: f32, y: f32) -> (f32, f32) {
        let dy = y - self.cy;
        let dx = x - self.cx;
        let v = (self.ce * dy - self.se * dx) / self.ratio;
        let u = self.ce * dx + self.se * dy;
        let r = (v * v + u * u).sqrt();
        // The original calls the MSVC runtime `atan2f`, which is computed in double precision and rounded;
        // doing the same here removes the last 1e-4 of difference to After Effects.
        let mut a = f64::from(v).atan2(f64::from(u)) as f32;
        if a < 0.0 {
            a = (f64::from(a) + 6.283_185_3) as f32;
        }
        (r, a)
    }

    /// Smallest and largest distance from the centre to the frame rectangle (integers).
    fn radius_range(&self, w: i32, h: i32) -> (i32, i32) {
        let axis = |c: f32, n: i32| -> (f32, f32) {
            // (near, far)
            if c < 0.0 {
                (-c, n as f32 - c)
            } else if c >= n as f32 {
                (c - n as f32, c)
            } else {
                let half = (n - (n >> 31)) >> 1;
                let far = if c > half as f32 { c } else { n as f32 - c };
                (0.0, far)
            }
        };
        let (nx, fx) = axis(self.cx, w);
        let (ny, fy) = axis(self.cy, h);
        let near = (ny * ny + nx * nx).sqrt();
        let far = (fy * fy + fx * fx).sqrt();
        (cvtt(near), cvtt(far))
    }
}

// ---------------------------------------------------------------------------------------------
// the polar canvas
// ---------------------------------------------------------------------------------------------

/// Settings of one blur row (both orientations).
struct RowCfg<'a> {
    cyclic: bool,
    /// Zoom: strengths in pixels (`n_out`/`n_in`) and fade lengths. Rotation: the same in angle
    /// steps (`k = 0.2 / quality`).
    n_out: i32,
    n_in: i32,
    n_fade_o: i32,
    n_fade_i: i32,
    t_out: &'a [f32],
    t_in: &'a [f32],
    t_fade_o: &'a [f32],
    t_fade_i: &'a [f32],
    /// Rotation only: Offset lengths in angle steps and their modes.
    off_out: i32,
    off_in: i32,
    mode_out: i32,
    mode_in: i32,
    rows: i32,
}

/// Blurs one row of the canvas; the result (straight colour, alpha = largest weight) is left in
/// `o`.
#[allow(clippy::too_many_arguments)]
fn blur_row(cfg: &RowCfg, y: usize, col: &[[f32; 4]], mask: &[bool], nsz: &[f32], sz: &[f32], o: &mut [[f32; 4]], amax: &mut [f32]) {
    let w = col.len();
    let wi = w as i32;
    let mut c = vec![0.0f32; w];
    // --- pass 1: Edge Fade smoothing of the alpha
    for i in 0..w {
        let a = col[i][3];
        if a == 0.0 || sz[i] == 0.0 {
            o[i] = [0.0; 4];
            amax[i] = 0.0;
            continue;
        }
        let s = sz[i];
        let inv = 1.0 / s;
        let (mut ws, mut asum) = (1.0f32, a);
        let cnt_b = cvtt(cfg.n_fade_o as f32 * s);
        let cnt_f = cvtt(cfg.n_fade_i as f32 * s);
        if cfg.cyclic {
            let mut q = i;
            for k in 1..cnt_b {
                q = if q == 0 { w - 1 } else { q - 1 };
                let t = tab(cfg.t_fade_o, cvtt(k as f32 * inv));
                ws += t;
                asum += t * col[q][3];
            }
            let mut q = i;
            for k in 1..cnt_f {
                q = if q + 1 >= w { 0 } else { q + 1 };
                let t = tab(cfg.t_fade_i, cvtt(k as f32 * inv));
                ws += t;
                asum += t * col[q][3];
            }
        } else {
            for k in 1..cnt_b.min(i as i32) {
                let t = tab(cfg.t_fade_o, cvtt(k as f32 * inv));
                ws += t;
                asum += t * col[i - k as usize][3];
            }
            for k in 1..cnt_f.min(wi - i as i32) {
                let t = tab(cfg.t_fade_i, cvtt(k as f32 * inv));
                ws += t;
                asum += t * col[i + k as usize][3];
            }
        }
        let cv = asum / ws;
        c[i] = cv;
        o[i] = [cv * col[i][0], cv * col[i][1], cv * col[i][2], cv];
        amax[i] = cv;
    }

    // --- pass 2: scatter
    let half = (cfg.rows - (cfg.rows >> 31)) >> 1;
    let inv_row = 1.0 / (y as f32 + 1.0);
    for i in 0..w {
        if !mask[i] || c[i] == 0.0 || nsz[i] == 0.0 {
            continue;
        }
        let cp = c[i];
        let [r, g, b, _] = col[i];
        let s2 = nsz[i];
        let inv2 = 1.0 / s2;
        let mut put = |q: usize, wt: f32| {
            o[q][0] += wt * r;
            o[q][1] += wt * g;
            o[q][2] += wt * b;
            o[q][3] += wt;
            amax[q] = maxss(amax[q], wt);
        };
        if cfg.cyclic {
            // Rotation: counts combine Strength and Offset; the table is normalised to 30000.
            let off_o = cvtt((half * cfg.off_out) as f32 * inv_row);
            let off_i = cvtt((half * cfg.off_in) as f32 * inv_row);
            for (dir, (mode, base, off)) in [(cfg.mode_out, cfg.n_out, off_o), (cfg.mode_in, cfg.n_in, off_i)].into_iter().enumerate() {
                let mut cnt = match mode {
                    1 => base + off,
                    2 => base.max(off),
                    3 => off,
                    _ => base,
                };
                cnt = cnt.min(3000);
                let n = cvtt(cnt as f32 * s2);
                if n <= 0 {
                    continue;
                }
                let scale = (30000 / n) as f32;
                let mut q = i;
                for k in 1..n {
                    q = if dir == 0 {
                        if q + 1 >= w { 0 } else { q + 1 }
                    } else if q == 0 {
                        w - 1
                    } else {
                        q - 1
                    };
                    put(q, cp * tab(cfg.t_out, cvtt(k as f32 * scale)));
                }
            }
        } else {
            // Zoom: inner = towards smaller radius, outer = towards larger.
            let cnt_a = cvtt(cfg.n_in as f32 * s2).min(i as i32);
            for k in 1..cnt_a {
                put(i - k as usize, cp * tab(cfg.t_in, cvtt(k as f32 * inv2)));
            }
            let cnt_b = cvtt(cfg.n_out as f32 * s2).min(wi - i as i32);
            for k in 1..cnt_b {
                put(i + k as usize, cp * tab(cfg.t_out, cvtt(k as f32 * inv2)));
            }
        }
    }

    // --- normalise: straight colour + largest weight as alpha
    for i in 0..w {
        let am = amax[i];
        if am == 0.0 {
            o[i] = [0.0; 4];
            continue;
        }
        let ws = o[i][3];
        o[i] = [o[i][0] / ws, o[i][1] / ws, o[i][2] / ws, am];
    }
}

/// Bilinear lookup in the blurred canvas: `x` runs along a row, `y` across rows. `wrap_x` wraps
/// the columns (Rotation), otherwise the rows wrap (Zoom).
fn sample_canvas(pb: &[[f32; 4]], cw: i32, ch: i32, x: f32, y: f32, wrap_x: bool) -> [f32; 4] {
    let (xi, yi) = (cvtt(x), cvtt(y));
    let fx = x - xi as f32;
    let fy = y - yi as f32;
    let (x0, x1, y0, y1);
    if wrap_x {
        // columns wrap (angle), rows are plain
        let last = cw - 1;
        if xi < 0 {
            x0 = last;
            x1 = xi + 1;
        } else if xi == last {
            x0 = xi;
            x1 = 0;
        } else {
            x0 = xi;
            x1 = xi + 1;
        }
        y0 = yi;
        y1 = yi + 1;
    } else {
        let last = ch - 1;
        if yi < 0 {
            y0 = last;
            y1 = yi + 1;
        } else if yi == last {
            y0 = yi;
            y1 = 0;
        } else {
            y0 = yi;
            y1 = yi + 1;
        }
        x0 = xi;
        x1 = xi + 1;
    }
    let at = |xx: i32, yy: i32| -> [f32; 4] {
        if xx < 0 || xx >= cw || yy < 0 || yy >= ch { [0.0; 4] } else { pb[(yy * cw + xx) as usize] }
    };
    let mut acc = [0.0f32; 4];
    let mut add = |t: f32, px: [f32; 4]| {
        let ta = t * px[3];
        acc[3] += ta;
        acc[2] += ta * px[2];
        acc[1] += ta * px[1];
        acc[0] += ta * px[0];
    };
    add((1.0 - fx) * (1.0 - fy), at(x0, y0));
    add((1.0 - fy) * fx, at(x1, y0));
    add((1.0 - fx) * fy, at(x0, y1));
    add(fy * fx, at(x1, y1));
    if acc[3] != 0.0 {
        let inv = 1.0 / acc[3];
        acc[0] *= inv;
        acc[1] *= inv;
        acc[2] *= inv;
    }
    acc
}

/// Largest polar canvas (cells) the CPU path accepts.
pub const MAX_CELLS: usize = 40_000_000;

/// Renders the effect. `src` is `w × h` premultiplied RGBA (row 0 first). `noise_luma` is the
/// luma of the noise layer (`w × h`, used by noise type 3). `None` = nothing to do (the frame is
/// left unchanged); `Err` = the canvas would be too large.
pub fn render(src: &[[f32; 4]], noise_luma: Option<&[f32]>, w: usize, h: usize, prm: &Params) -> Result<Option<Vec<[f32; 4]>>, String> {
    render_with(src, noise_luma, w, h, prm, None)
}

/// The blur step of the Zoom orientation, as handed to an accelerator (see [`render_with`]).
pub struct ZoomJob<'a> {
    /// Canvas width (radius) and height (angle rows).
    pub cw: usize,
    pub ch: usize,
    /// Straight colour of the canvas.
    pub col: &'a [[f32; 4]],
    pub mask: &'a [bool],
    pub nsz: &'a [f32],
    pub sz: &'a [f32],
    pub n_out: i32,
    pub n_in: i32,
    pub n_fade_o: i32,
    pub n_fade_i: i32,
    pub t_out: &'a [f32],
    pub t_in: &'a [f32],
    pub t_fade_o: &'a [f32],
    pub t_fade_i: &'a [f32],
    /// Largest value of `nsz`.
    pub nsz_max: f32,
}

/// An accelerator for the Zoom blur step: returns the blurred canvas (`cw × ch`, straight
/// colour, alpha = largest weight) or an error, in which case the CPU does the step.
pub type ZoomBlur<'a> = &'a dyn Fn(&ZoomJob) -> Result<Vec<[f32; 4]>, String>;

/// [`render`] with an optional accelerator for the Zoom blur step.
pub fn render_with(src: &[[f32; 4]], noise_luma: Option<&[f32]>, w: usize, h: usize, prm: &Params, accel: Option<ZoomBlur>) -> Result<Option<Vec<[f32; 4]>>, String> {
    if src.len() != w * h || w == 0 || h == 0 {
        return Ok(None);
    }
    let scale = prm.scale;
    let (wi, hi) = (w as i32, h as i32);
    // Zoom scales the lengths with the preview scale, Rotation measures them in angle steps.
    let qd = {
        let q = if prm.quality > 0.0 { 1.0 / prm.quality } else { 0.2 };
        if q > 0.0 { q } else { 0.2 }
    };
    if prm.out_len == 0 && prm.out_offset == 0 && prm.in_len == 0 && prm.in_offset == 0 && prm.in_fade == 0 && prm.out_fade == 0 {
        return Ok(None);
    }

    // straight colour
    let mut img = vec![[0.0f32; 4]; w * h];
    for (d, s) in img.iter_mut().zip(src) {
        let a = s[3];
        *d = if a > 0.0 { [s[0] / a, s[1] / a, s[2] / a, a] } else { [0.0, 0.0, 0.0, a] };
    }

    // size multiplier plane and noise multiplier plane (frame space)
    let g_size = prm.size_variation * 0.01;
    let flagged = f64::from(g_size) > 0.0001;
    let amount = prm.noise_amount * 0.01;
    let area: Vec<f32> = if flagged {
        let mut info = vec![[0.0f32; 4]; w * h];
        let max = label_components(&img, w, h, &mut info);
        let inv_max = if max > 0.0 { 1.0 / max } else { 1.0 };
        info.iter().map(|i| inv_max * i[0]).collect()
    } else {
        vec![1.0; w * h]
    };
    let size_plane: Vec<f32> = area.iter().map(|&a| a * g_size + (1.0 - g_size)).collect();
    let noise = if prm.noise_type == 3 {
        None
    } else if amount > 0.0 {
        Some(Noise::build(w, h, prm.thickness * scale, prm.noise_offset, prm.seed))
    } else {
        None
    };
    let smooth = prm.noise_type == 1;
    let nsz_plane: Vec<f32> = {
        let sp = &size_plane;
        let mut v = vec![0.0f32; w * h];
        par_rows(&mut v, w, |y, row| {
            for (x, d) in row.iter_mut().enumerate() {
                let p = y * w + x;
                let n = if prm.noise_type == 3 {
                    noise_luma.filter(|l| l.len() == w * h).map_or(0.0, |l| l[p])
                } else if let Some(g) = &noise {
                    g.sample(x, y, smooth)
                } else {
                    0.0
                };
                let m = if prm.noise_type == 3 && noise_luma.filter(|l| l.len() == w * h).is_none() { 1.0 } else { amount * n + (1.0 - amount) };
                *d = m * sp[p];
            }
        });
        v
    };



    // geometry
    let geo = Geo { cx: prm.center[0], cy: prm.center[1], ratio: prm.ratio, ce: f64::from(prm.angle).cos() as f32, se: f64::from(prm.angle).sin() as f32 };
    let (rmin, rmax) = geo.radius_range(wi, hi);
    let r0 = ((rmin as f32 / geo.ratio) as i32 - 2).max(0);
    let r1 = rmax + 2;
    let nr = (r1 - r0 + 1) as usize;
    let d_theta = (f64::from(qd) * 0.017_453_292_5) as f32;
    let n_ang = cvtt(360.0 / qd).max(1) as usize;
    let (ch, cw, zoom) = if prm.zoom { (n_ang, nr, true) } else { (nr, n_ang, false) };
    if ch * cw > MAX_CELLS {
        return Err(format!("frame too large for OLM Radial Blur ({cw}×{ch} polar canvas)"));
    }

    // trig table
    let sincos: Vec<(f32, f32)> = (0..n_ang).map(|j| {
        ae_sincos(j as f32 * d_theta)
    }).collect();

    // --- polar resampling
    let mut col = vec![[0.0f32; 4]; ch * cw];
    let mut mask = vec![false; ch * cw];
    let mut nsz = vec![0.0f32; ch * cw];
    let mut sz = vec![0.0f32; ch * cw];
    {
        let (img, nsz_plane, size_plane) = (&img, &nsz_plane, &size_plane);
        let repeat = prm.repeat_border;
        let geo = &geo;
        let sincos = &sincos;
        let mut rows: Vec<(usize, &mut [[f32; 4]], &mut [bool], &mut [f32], &mut [f32])> = col
            .chunks_mut(cw)
            .zip(mask.chunks_mut(cw))
            .zip(nsz.chunks_mut(cw))
            .zip(sz.chunks_mut(cw))
            .enumerate()
            .map(|(y, (((a, b), c), d))| (y, a, b, c, d))
            .collect();
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).max(1);
        let chunk = rows.len().div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for part in rows.chunks_mut(chunk) {
                s.spawn(move || {
                    for (y, crow, mrow, nrow, srow) in part.iter_mut() {
                        for x in 0..cw {
                            let (bx, ay) = if zoom {
                                let (sn, cs) = sincos[*y];
                                let r = (r0 + x as i32) as f32;
                                let a8 = sn * geo.ratio;
                                (r * cs, r * a8)
                            } else {
                                let (sn, cs) = sincos[x];
                                let r = (r0 + *y as i32) as f32;
                                (r * cs, (r * geo.ratio) * sn)
                            };
                            let (fx, fy) = geo.forward(bx, ay);
                            let (px, hit) = if repeat { sample_colour_clamped(img, wi, hi, fx, fy) } else { sample_colour(img, wi, hi, fx, fy) };
                            crow[x] = px;
                            mrow[x] = hit;
                            nrow[x] = if repeat { sample_plane_clamped(nsz_plane, wi, hi, fx, fy) } else { sample_plane(nsz_plane, wi, hi, fx, fy) };
                            srow[x] = if flagged {
                                if repeat { sample_plane_clamped(size_plane, wi, hi, fx, fy) } else { sample_plane(size_plane, wi, hi, fx, fy) }
                            } else {
                                1.0
                            };
                        }
                    }
                });
            }
        });
    }
    drop(img);
    drop(nsz_plane);
    drop(size_plane);

    // --- blur rows
    let n_out;
    let n_in;
    let nf_o;
    let nf_i;
    let (t_out, t_in, t_fo, t_fi);
    let (off_out, off_in);
    if zoom {
        let sc = |v: i32| cvtt(v as f32 * scale);
        n_out = sc(prm.out_len);
        n_in = sc(prm.in_len);
        nf_o = sc(prm.out_fade);
        nf_i = sc(prm.in_fade);
        t_out = gauss(n_out);
        t_in = gauss(n_in);
        t_fo = gauss(nf_o);
        t_fi = gauss(nf_i);
        off_out = 0;
        off_in = 0;
    } else {
        let k = 0.2f64 / f64::from(qd);
        let sc = |v: i32| (f64::from(v) * k) as i32;
        n_out = sc(prm.out_len);
        n_in = sc(prm.in_len);
        nf_o = sc(prm.out_fade);
        nf_i = sc(prm.in_fade);
        off_out = sc(prm.out_offset);
        off_in = sc(prm.in_offset);
        t_out = gauss(30000);
        t_in = Vec::new();
        t_fo = gauss(nf_o);
        t_fi = gauss(nf_i);
    }
    let cfg = RowCfg {
        cyclic: !zoom,
        n_out,
        n_in,
        n_fade_o: nf_o,
        n_fade_i: nf_i,
        t_out: &t_out,
        t_in: if zoom { &t_in } else { &t_out },
        t_fade_o: &t_fo,
        t_fade_i: &t_fi,
        off_out,
        off_in,
        mode_out: prm.out_mode,
        mode_in: prm.in_mode,
        rows: ch as i32,
    };
    // Rotation: `rows` is the number of radius rows
    let cfg = RowCfg { rows: if zoom { ch as i32 } else { nr as i32 }, ..cfg };
    let mut accelerated = None;
    if let (true, Some(f)) = (zoom, accel) {
        let job = ZoomJob {
            cw,
            ch,
            col: &col,
            mask: &mask,
            nsz: &nsz,
            sz: &sz,
            n_out,
            n_in,
            n_fade_o: nf_o,
            n_fade_i: nf_i,
            t_out: &t_out,
            t_in: &t_in,
            t_fade_o: &t_fo,
            t_fade_i: &t_fi,
            nsz_max: nsz.iter().fold(0.0f32, |m, &v| if v > m { v } else { m }),
        };
        match f(&job) {
            Ok(v) if v.len() == ch * cw => accelerated = Some(v),
            Ok(_) => eprintln!("olm radial blur: the accelerator returned a wrong size; using the CPU"),
            Err(e) => eprintln!("olm radial blur: {e}; using the CPU"),
        }
    }
    let pb = if let Some(v) = accelerated {
        v
    } else {
        let mut pb = vec![[0.0f32; 4]; ch * cw];
        let mut amax = vec![0.0f32; ch * cw];
        let (col, mask, nsz, sz, cfg) = (&col, &mask, &nsz, &sz, &cfg);
        par_rows2(&mut pb, &mut amax, cw, |y, orow, arow| {
            let b = y * cw;
            blur_row(cfg, y, &col[b..b + cw], &mask[b..b + cw], &nsz[b..b + cw], &sz[b..b + cw], orow, arow);
        });
        pb
    };
    drop(col);
    drop(mask);
    drop(nsz);
    drop(sz);

    // --- back to the frame
    let mut out = vec![[0.0f32; 4]; w * h];
    {
        let (pb, geo) = (&pb, &geo);
        let gain = prm.gain;
        par_rows(&mut out, w, |y, row| {
            for (x, d) in row.iter_mut().enumerate() {
                let (r, ang) = geo.inverse(x as f32, y as f32);
                let (cx, cy);
                if zoom {
                    let mut rowc = if ang >= 0.0 { ang / d_theta } else { 0.0 };
                    if rowc >= ch as f32 {
                        rowc -= ch as f32;
                    }
                    let colc = r - r0 as f32;
                    if colc < 0.0 {
                        continue;
                    }
                    cx = colc;
                    cy = rowc;
                } else {
                    let mut colc = ang * (1.0 / d_theta);
                    if colc >= cw as f32 {
                        colc -= cw as f32;
                    }
                    let rowc = r - r0 as f32;
                    if rowc < 0.0 {
                        continue;
                    }
                    cx = colc;
                    cy = rowc;
                }
                let px = if zoom { sample_canvas(pb, cw as i32, ch as i32, cx, cy, false) } else { sample_canvas(pb, cw as i32, ch as i32, cx, cy, true) };
                let a = px[3];
                let lim = |v: f32| {
                    let t = v * gain;
                    if t < 1.0 { t } else { 1.0 }
                };
                *d = [lim(px[0]) * a, lim(px[1]) * a, lim(px[2]) * a, a];
            }
        });
    }
    Ok(Some(out))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn frame(w: usize, h: usize) -> Vec<[f32; 4]> {
        let mut f = vec![[0.0f32; 4]; w * h];
        for y in 0..h {
            for x in 0..w {
                let (dx, dy) = (x as f32 - w as f32 / 2.0, y as f32 - h as f32 / 2.0);
                if dx * dx + dy * dy < 36.0 {
                    f[y * w + x] = [1.0, 0.5, 0.25, 1.0];
                }
            }
        }
        f
    }

    fn prm(w: usize, h: usize) -> Params {
        Params { center: [w as f32 / 2.0, h as f32 / 2.0], ..Params::default() }
    }

    #[test]
    fn nothing_to_do_is_none() {
        let f = frame(32, 32);
        assert!(render(&f, None, 32, 32, &prm(32, 32)).unwrap().is_none());
    }

    #[test]
    fn zoom_streaks_outward_and_keeps_the_centre() {
        let (w, h) = (64, 64);
        let f = frame(w, h);
        let mut p = prm(w, h);
        p.out_len = 20;
        let out = render(&f, None, w, h, &p).unwrap().unwrap();
        // the disc is still opaque in the middle
        assert!(out[(h / 2) * w + w / 2][3] > 0.99);
        // there is now alpha outside the original disc, along the axis, and nothing far away
        assert!(out[(h / 2) * w + w / 2 + 12][3] > 0.01);
        assert!(out[(h / 2) * w + w / 2 + 12][3] < 0.99);
        assert_eq!(out[2 * w + 2][3], 0.0);
    }

    #[test]
    fn rotation_blur_is_symmetric_for_equal_strengths() {
        let (w, h) = (64, 64);
        let mut f = vec![[0.0f32; 4]; w * h];
        for y in 0..h {
            for x in 0..w {
                if (x as i32 - 48).abs() < 3 && (y as i32 - 32).abs() < 3 {
                    f[y * w + x] = [1.0, 1.0, 1.0, 1.0];
                }
            }
        }
        let mut p = prm(w, h);
        p.zoom = false;
        p.out_len = 300;
        p.in_len = 300;
        let out = render(&f, None, w, h, &p).unwrap().unwrap();
        let up = out[(32 - 6) * w + 48][3];
        let down = out[(32 + 6) * w + 48][3];
        assert!(up > 0.0 && down > 0.0, "{up} {down}");
        assert!((up - down).abs() < 0.1 * up.max(down), "{up} vs {down}");
    }

    #[test]
    fn gain_scales_straight_colour_and_clamps() {
        let (w, h) = (48, 48);
        let f = frame(w, h);
        let mut p = prm(w, h);
        p.out_len = 8;
        p.gain = 10.0;
        let out = render(&f, None, w, h, &p).unwrap().unwrap();
        let px = out[(h / 2) * w + w / 2];
        assert!((px[0] - px[3]).abs() < 1e-4 && (px[1] - px[3]).abs() < 1e-4 && px[2] <= px[3] + 1e-4);
    }

    #[test]
    fn gaussian_table_matches_the_formula() {
        let t = gauss(90);
        assert_eq!(t.len(), 90);
        assert!((t[0] - 1.0).abs() < 1e-7);
        let s = 30.0f32;
        assert!((t[30] - (-(900.0f32) / (2.0 * s * s)).exp()).abs() < 1e-5);
    }
}
