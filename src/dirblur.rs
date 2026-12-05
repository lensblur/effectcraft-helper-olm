//! OLM Directional Blur, host independent and `std` only.
//!
//! This is the CPU reference of the effect. It is a port of the algorithm that was reconstructed
//! from the behaviour of the shipped plug-in (and verified against After Effects renders by the
//! earlier OpenFX version of this plug-in):
//!
//!  1. copy the frame into a padded work canvas (side ≈ diagonal + 4) and rotate it so the blur
//!     direction is +X (bilinear),
//!  2. label 4-connected components of alpha > 0 (area / vertical extent drive *Size Variation*
//!     and *Sharp Tail*),
//!  3. per pixel: *Alpha Fade* smoothing, then a Gaussian scatter of the pixel to the front (−X)
//!     and back (+X), normalised by the accumulated weight,
//!  4. rotate back, crop, apply *Brightness Gain* to the straight colour (clamped at 1).
//!
//! [`prepare`] does everything that is cheap or inherently serial (rotation, labelling, noise,
//! per-pixel lengths). The two heavy steps are [`finish_cpu`] (scatter, the reference) and the GPU
//! (`dirblur.wgsl`, which uses the equivalent *gather* form, mirrored by [`finish_gather_cpu`] so
//! the rewrite can be tested without a GPU).

use std::sync::Mutex;

/// All parameters of the effect, in the units of the original plug-in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    /// User angle in degrees (0 = vertical streaks).
    pub angle_deg: f32,
    pub gain: f32,
    pub size_variation: f32,
    pub front_len: i32,
    pub front_fade: i32,
    pub front_sharp: f32,
    pub back_len: i32,
    pub back_fade: i32,
    pub back_sharp: f32,
    pub noise_amount: f32,
    /// 1 = Smooth, 2 = Block, 3 = Layer.
    pub noise_type: i32,
    pub seed: i32,
    pub noise_offset: f32,
    pub thickness: f32,
    /// Buffer pixels per layer pixel (preview downsampling).
    pub scale: f32,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            angle_deg: 0.0,
            gain: 1.0,
            size_variation: 0.0,
            front_len: 0,
            front_fade: 0,
            front_sharp: 0.0,
            back_len: 0,
            back_fade: 0,
            back_sharp: 0.0,
            noise_amount: 0.0,
            noise_type: 1,
            seed: 1,
            noise_offset: 0.0,
            thickness: 10.0,
            scale: 1.0,
        }
    }
}

/// x86 `maxss dst, src`: returns `src` when unordered.
fn maxss(dst: f32, src: f32) -> f32 {
    if dst > src { dst } else { src }
}

/// x86 `cvttss2si`: truncates; NaN and overflow give `i32::MIN` ("integer indefinite").
pub fn cvtt(v: f32) -> i32 {
    if v.is_nan() || v >= 2147483648.0 || v <= -2147483904.0 { i32::MIN } else { v as i32 }
}

// ---------------------------------------------------------------------------------------------
// threading helper
// ---------------------------------------------------------------------------------------------

/// Calls `f(row, row_slice)` for every `row_len`-sized row of `buf`, on all cores.
pub fn par_rows<T: Send, F: Fn(usize, &mut [T]) + Sync>(buf: &mut [T], row_len: usize, f: F) {
    if row_len == 0 || buf.is_empty() {
        return;
    }
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(buf.len() / row_len).max(1);
    if threads == 1 {
        for (y, row) in buf.chunks_mut(row_len).enumerate() {
            f(y, row);
        }
        return;
    }
    let queue = Mutex::new(buf.chunks_mut(row_len).enumerate());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let item = queue.lock().unwrap_or_else(std::sync::PoisonError::into_inner).next();
                    match item {
                        Some((y, row)) => f(y, row),
                        None => break,
                    }
                }
            });
        }
    });
}

/// Like [`par_rows`] over two buffers with the same row length.
pub fn par_rows2<A: Send, B: Send, F: Fn(usize, &mut [A], &mut [B]) + Sync>(a: &mut [A], b: &mut [B], row_len: usize, f: F) {
    if row_len == 0 || a.is_empty() {
        return;
    }
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(a.len() / row_len).max(1);
    let queue = Mutex::new(a.chunks_mut(row_len).zip(b.chunks_mut(row_len)).enumerate());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let item = queue.lock().unwrap_or_else(std::sync::PoisonError::into_inner).next();
                    match item {
                        Some((y, (ra, rb))) => f(y, ra, rb),
                        None => break,
                    }
                }
            });
        }
    });
}

// ---------------------------------------------------------------------------------------------
// building blocks
// ---------------------------------------------------------------------------------------------

/// `exp(-i² / (2·(n/3)² + ε))`: a Gaussian whose sigma is n/3.
pub fn gauss_table(n: i32) -> Vec<f32> {
    let n = n.max(0);
    let mut s = n as f32 / 3.0;
    s *= s;
    let denom = (2.0 * f64::from(s) + 1e-5) as f32;
    (0..n).map(|i| ((-(i * i)) as f32 / denom).exp()).collect()
}

fn table_at(t: &[f32], idx: i32) -> f32 {
    if idx >= 0 && (idx as usize) < t.len() { t[idx as usize] } else { 0.0 }
}

/// Rotates a `C`-channel image about its centre with bilinear sampling:
/// `dst(dx,dy) = src(R(angle)·(dx,dy) + centre)`; samples whose footprint touches the border
/// stay 0.
#[allow(dead_code)] // the reference for rotate_window (kept for comparison)
pub fn rotate<const C: usize>(src: &[[f32; C]], dst: &mut [[f32; C]], w: usize, h: usize, angle: f32) {
    let (half_w, half_h) = ((w / 2) as i32, (h / 2) as i32);
    let (cs, sn) = (angle.cos(), angle.sin());
    par_rows(dst, w, |j, row| {
        let dy = (j as i32 - half_h) as f32;
        for (i, out) in row.iter_mut().enumerate() {
            *out = [0.0; C];
            let dx = (i as i32 - half_w) as f32;
            let sy = dx * sn + dy * cs + half_h as f32;
            let sx = dx * cs - dy * sn + half_w as f32;
            let (ix, iy) = (sx as i32, sy as i32);
            if ix <= 0 || ix >= w as i32 - 1 || iy <= 0 || iy >= h as i32 - 1 {
                continue;
            }
            let (fx, fy) = (sx - ix as f32, sy - iy as f32);
            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;
            let p = iy as usize * w + ix as usize;
            for c in 0..C {
                out[c] = src[p][c] * w00 + src[p + 1][c] * w10 + src[p + w][c] * w01 + src[p + w + 1][c] * w11;
            }
        }
    });
}

/// [`rotate`] of an image that sits at `(off_x, off_y)` inside a zero-padded canvas of `w × h`, without building the canvas:
/// the same samples, the same arithmetic, so the result is identical to rotating the padded copy.
pub fn rotate_window<const C: usize>(src: &[[f32; C]], sw: usize, sh: usize, off_x: usize, off_y: usize, dst: &mut [[f32; C]], w: usize, h: usize, angle: f32) {
    let (half_w, half_h) = ((w / 2) as i32, (h / 2) as i32);
    let (cs, sn) = (angle.cos(), angle.sin());
    let (x0, y0) = (off_x as i32, off_y as i32);
    let (x1, y1) = (x0 + sw as i32, y0 + sh as i32);
    let at = |px: i32, py: i32| -> [f32; C] {
        if px >= x0 && px < x1 && py >= y0 && py < y1 { src[(py - y0) as usize * sw + (px - x0) as usize] } else { [0.0; C] }
    };
    par_rows(dst, w, |j, row| {
        let dy = (j as i32 - half_h) as f32;
        for (i, out) in row.iter_mut().enumerate() {
            *out = [0.0; C];
            let dx = (i as i32 - half_w) as f32;
            let sy = dx * sn + dy * cs + half_h as f32;
            let sx = dx * cs - dy * sn + half_w as f32;
            let (ix, iy) = (sx as i32, sy as i32);
            if ix <= 0 || ix >= w as i32 - 1 || iy <= 0 || iy >= h as i32 - 1 {
                continue;
            }
            // the 2×2 footprint misses the picture entirely: all four samples are zero
            if ix + 1 < x0 || ix >= x1 || iy + 1 < y0 || iy >= y1 {
                continue;
            }
            let (fx, fy) = (sx - ix as f32, sy - iy as f32);
            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;
            let (a, b, c, d) = (at(ix, iy), at(ix + 1, iy), at(ix, iy + 1), at(ix + 1, iy + 1));
            for k in 0..C {
                out[k] = a[k] * w00 + b[k] * w10 + c[k] * w01 + d[k] * w11;
            }
        }
    });
}

struct Labeler {
    parent: Vec<usize>,
}

impl Labeler {
    fn find(&mut self, mut a: usize) -> usize {
        while self.parent[a] != a {
            self.parent[a] = self.parent[self.parent[a]];
            a = self.parent[a];
        }
        a
    }
    fn unite(&mut self, a: usize, b: usize) {
        let (a, b) = (self.find(a), self.find(b));
        if a != b {
            self.parent[b] = a;
        }
    }
}

/// Connected-component statistics (4-connectivity, alpha > 0). `out[p]` = (area, first row,
/// centre row, half height). Returns the biggest area.
pub fn label_components(rgba: &[[f32; 4]], w: usize, h: usize, out: &mut [[f32; 4]]) -> f32 {
    struct Run {
        y: usize,
        x0: usize,
        x1: usize,
    }
    let mut runs: Vec<Run> = Vec::new();
    let mut row_start = vec![0usize; h + 1];
    for y in 0..h {
        row_start[y] = runs.len();
        let row = &rgba[y * w..(y + 1) * w];
        let mut x = 0;
        while x < w {
            if row[x][3] > 0.0 {
                let x0 = x;
                while x < w && row[x][3] > 0.0 {
                    x += 1;
                }
                runs.push(Run { y, x0, x1: x - 1 });
            } else {
                x += 1;
            }
        }
    }
    row_start[h] = runs.len();

    let mut lab = Labeler { parent: (0..runs.len()).collect() };
    for y in 1..h {
        let (mut a, a_end) = (row_start[y - 1], row_start[y]);
        let (mut b, b_end) = (row_start[y], row_start[y + 1]);
        while a < a_end && b < b_end {
            if runs[a].x0 <= runs[b].x1 && runs[b].x0 <= runs[a].x1 {
                lab.unite(a, b);
            }
            if runs[a].x1 < runs[b].x1 {
                a += 1;
            } else {
                b += 1;
            }
        }
    }

    #[derive(Clone, Copy)]
    struct Stat {
        area: i32,
        ymin: i32,
        ymax: i32,
    }
    let mut stats = vec![Stat { area: 0, ymin: i32::MAX, ymax: i32::MIN }; runs.len()];
    for i in 0..runs.len() {
        let root = lab.find(i);
        let s = &mut stats[root];
        s.area += (runs[i].x1 - runs[i].x0 + 1) as i32;
        s.ymin = s.ymin.min(runs[i].y as i32);
        s.ymax = s.ymax.max(runs[i].y as i32);
    }
    let mut max_area = 0;
    for i in 0..runs.len() {
        if lab.parent[i] == i {
            max_area = max_area.max(stats[i].area);
        }
    }
    for i in 0..runs.len() {
        let s = stats[lab.find(i)];
        let cy = (s.ymin + s.ymax) / 2;
        for x in runs[i].x0..=runs[i].x1 {
            out[runs[i].y * w + x] = [s.area as f32, s.ymin as f32, cy as f32, (s.ymax - cy) as f32];
        }
    }
    max_area as f32
}

/// The standard 32-bit Mersenne Twister (`std::mt19937`).
pub struct Mt19937 {
    mt: [u32; 624],
    idx: usize,
}

impl Mt19937 {
    pub fn new(seed: u32) -> Mt19937 {
        let mut mt = [0u32; 624];
        mt[0] = seed;
        for i in 1..624 {
            mt[i] = 1812433253u32.wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_add(i as u32);
        }
        Mt19937 { mt, idx: 624 }
    }
    pub fn next_u32(&mut self) -> u32 {
        if self.idx >= 624 {
            for i in 0..624 {
                let y = (self.mt[i] & 0x8000_0000) | (self.mt[(i + 1) % 624] & 0x7fff_ffff);
                let mut v = self.mt[(i + 397) % 624] ^ (y >> 1);
                if y & 1 != 0 {
                    v ^= 0x9908_b0df;
                }
                self.mt[i] = v;
            }
            self.idx = 0;
        }
        let mut y = self.mt[self.idx];
        self.idx += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }
}

/// Seeded value-noise grid.
pub struct NoiseGrid {
    gw: usize,
    cell: f32,
    g: Vec<f32>,
}

impl NoiseGrid {
    pub fn build(w: usize, h: usize, thickness: f32, offset_phase: f32, seed: i32) -> NoiseGrid {
        let cell = if thickness > 0.25 { thickness } else { 0.25 };
        let gw = (w as f32 / cell + 3.0) as usize;
        let gh = (h as f32 / cell + 3.0) as usize;
        let mut g = vec![0.0f32; gw * gh];
        let mut rng = Mt19937::new(seed as u32);
        let mut rnd = || f64::from(rng.next_u32()) * 2.328_306_436_538_696_3e-10;
        const N: usize = 100;
        let tbl: Vec<f32> = (0..=N).map(|_| (rnd() * 2.0 - 1.0) as f32).collect();
        for cell_v in g.iter_mut() {
            let base = rnd() as f32;
            let mut ph = (rnd() * N as f64 + f64::from(offset_phase)) as f32;
            while ph >= N as f32 {
                ph -= N as f32;
            }
            let i = ph as usize;
            let f = ph - i as f32;
            let s = (f * f) * (3.0 - 2.0 * f);
            let v = (1.0 - s) * tbl[i] + s * tbl[i + 1];
            let val = (f64::from(v) * 0.5 + f64::from(base)) as f32;
            *cell_v = if 0.0 > val { 0.0 } else { val.min(1.0) };
        }
        NoiseGrid { gw, cell, g }
    }

    pub fn sample(&self, x: usize, y: usize, smooth: bool) -> f32 {
        let u = x as f32 / self.cell;
        let v = y as f32 / self.cell;
        let (ix, iy) = (u as usize, v as usize);
        if !smooth {
            return self.g[iy * self.gw + ix];
        }
        let (fx, fy) = (u - ix as f32, v - iy as f32);
        let sx = f64::from((3.0 - 2.0 * fx) * (fx * fx));
        let sy = f64::from((3.0 - 2.0 * fy) * (fy * fy));
        let g = |xx: usize, yy: usize| f64::from(self.g[yy * self.gw + xx]);
        ((1.0 - sx) * (1.0 - sy) * g(ix, iy) + sx * (1.0 - sy) * g(ix + 1, iy) + (1.0 - sx) * sy * g(ix, iy + 1) + sx * sy * g(ix + 1, iy + 1)) as f32
    }
}

/// Luma of a premultiplied pixel, as used for the noise layer.
pub fn noise_luma_of(p: [f32; 4]) -> f32 {
    let a = p[3];
    (f64::from(a * p[0]) * 0.299 + f64::from(a * p[1]) * 0.587 + f64::from(a * p[2]) * 0.114) as f32
}

// ---------------------------------------------------------------------------------------------
// preparation
// ---------------------------------------------------------------------------------------------

/// Everything the scatter/gather step needs, in the rotated work canvas.
pub struct Prep {
    pub w: usize,
    pub h: usize,
    pub ww: usize,
    pub wh: usize,
    pub off_x: usize,
    pub off_y: usize,
    /// cos / sin of the rotation that brings the work canvas back.
    pub back_cs: f32,
    pub back_sn: f32,
    pub gain: f32,
    /// Rotated source, straight (un-premultiplied) colour.
    pub r: Vec<[f32; 4]>,
    /// Per pixel: (1/size for the fade, 1/sigma front, 1/sigma back, 0).
    pub inv: Vec<[f32; 4]>,
    /// Per pixel: (fade length +X side, fade length −X side, front length, back length).
    pub len: Vec<[i32; 4]>,
    pub t_front: Vec<f32>,
    pub t_back: Vec<f32>,
    pub t_fade_f: Vec<f32>,
    pub t_fade_b: Vec<f32>,
    pub max_front: i32,
    pub max_back: i32,
}

/// Prepares a frame. `None` means "nothing to do" (the effect leaves the frame unchanged).
/// `src` is `w × h` premultiplied RGBA, row 0 first; `noise_luma` is the noise layer's luma
/// (`w × h`, only used by noise type 3).
pub fn prepare(src: &[[f32; 4]], noise_luma: Option<&[f32]>, w: usize, h: usize, prm: &Params) -> Option<Prep> {
    if src.len() != w * h || w == 0 || h == 0 {
        return None;
    }
    let scale = prm.scale;
    let len_f = cvtt(prm.front_len as f32 * scale);
    let fade_f = cvtt(prm.front_fade as f32 * scale);
    let len_b = cvtt(prm.back_len as f32 * scale);
    let fade_b = cvtt(prm.back_fade as f32 * scale);
    let sharp_f = prm.front_sharp / 100.0;
    let sharp_b = prm.back_sharp / 100.0;
    let gamma = prm.size_variation / 100.0;
    let amount = prm.noise_amount / 100.0;

    if len_f == 0 && fade_f == 0 && len_b == 0 && fade_b == 0 {
        return None;
    }
    let theta = ((f64::from(prm.angle_deg) + 90.0) / 180.0 * std::f64::consts::PI) as f32;

    let mode = if amount > 0.0 { if prm.noise_type != 3 { 3 } else { 2 } } else { 1 };

    // 1. padded canvas
    let diag = ((w * w + h * h) as f32).sqrt();
    let c0 = 2i64 - i64::from(cvtt(diag * -0.5));
    let off_y = (c0 - (h / 2) as i64).max(0) as usize;
    let off_x = (c0 - (w / 2) as i64).max(0) as usize;
    let (ww, wh) = (w + 2 * off_x, h + 2 * off_y);
    let nw = ww * wh;

    let mut r = vec![[0.0f32; 4]; nw];
    rotate_window::<4>(src, w, h, off_x, off_y, &mut r, ww, wh, theta);
    // the blur works on straight colour
    par_rows(&mut r, ww, |_, row| {
        for p in row.iter_mut() {
            let al = p[3];
            if al > 0.0 {
                p[0] /= al;
                p[1] /= al;
                p[2] /= al;
            }
        }
    });

    let mut nz: Vec<f32> = Vec::new();
    if mode == 2 {
        if let Some(luma) = noise_luma.filter(|l| l.len() == w * h) {
            let luma1: Vec<[f32; 1]> = luma.iter().map(|&l| [l]).collect();
            let mut rot = vec![[0.0f32; 1]; nw];
            rotate_window::<1>(&luma1, w, h, off_x, off_y, &mut rot, ww, wh, theta);
            nz = rot.into_iter().map(|p| p[0]).collect();
        }
    }

    // 2. component statistics (only needed for Size Variation and Sharp Tail; otherwise every
    // pixel has area = maxArea = 1 and the extent (1, 1, 1, 1))
    let labelled = sharp_b >= 1e-4 || sharp_f >= 1e-4 || gamma >= 1e-4;
    let mut info: Vec<[f32; 4]> = Vec::new();
    let max_area = if labelled {
        info = vec![[0.0f32; 4]; nw];
        label_components(&r, ww, wh, &mut info)
    } else {
        1.0
    };

    // 3. noise
    let grid = (mode == 3).then(|| NoiseGrid::build(ww, wh, prm.thickness * scale, prm.noise_offset / 36.0, prm.seed));
    let smooth = prm.noise_type == 1;

    // 4. per-pixel lengths
    let mut inv = vec![[0.0f32; 4]; nw];
    let mut len = vec![[0i32; 4]; nw];
    {
        let r = &r;
        let info = &info;
        let nz = &nz;
        let grid = &grid;
        // Plain case (nothing labelled, no noise, exactly zero Sharp Tail): every pixel with alpha gets the same
        // factors, except where the lengths are cut by the canvas edge.
        let uniform = !labelled && mode == 1 && sharp_f == 0.0 && sharp_b == 0.0;
        par_rows2(&mut inv, &mut len, ww, |y, inv_row, len_row| {
            if uniform {
                let (l_f, l_b) = (len_f.max(0), len_b.max(0));
                                for x in 0..ww {
                    if r[y * ww + x][3] == 0.0 {
                        continue;
                    }
                    let lf = if l_f >= 1 { if (x as i32) < l_f { x as i32 } else { l_f } } else { 0 };
                    let lb = if l_b >= 1 { if x as i32 + l_b >= ww as i32 { ww as i32 - x as i32 } else { l_b } } else { 0 };
                    inv_row[x] = [1.0, 1.0, 1.0, 0.0];
                    len_row[x] = [cvtt(fade_f as f32), cvtt(fade_b as f32), lf, lb];
                }
                return;
            }
            for x in 0..ww {
                let p = y * ww + x;
                if r[p][3] == 0.0 {
                    continue;
                }
                let inf = if labelled { info[p] } else { [1.0; 4] };
                // powf(1, g) is exactly 1, so the unlabelled case needs no pow
                let sz = if labelled { (inf[0] / max_area).powf(gamma) } else { 1.0 };
                let len_a = cvtt(fade_f as f32 * sz);
                let len_bk = cvtt(fade_b as f32 * sz);
                let inv_sz = if sz > 0.0 { 1.0 / sz } else { 1.0 };

                let mut m = 1.0f32;
                if mode == 2 {
                    if !nz.is_empty() {
                        m = amount * nz[p] + (1.0 - amount);
                    }
                } else if mode == 3 {
                    if let Some(g) = grid {
                        m = g.sample(x, y, smooth) * amount + (1.0 - amount);
                    }
                }
                let sigma0 = sz * m;
                let (mut lf, mut lb, mut inv_f, mut inv_b) = (0, 0, 1.0f32, 1.0f32);
                if sigma0 != 0.0 {
                    let d = (y as f32 - inf[2]).abs();
                    let s_f = maxss(0.0, 1.0 - (d * sharp_f) / inf[3]) * sigma0;
                    let s_b = maxss(0.0, 1.0 - (d * sharp_b) / inf[3]) * sigma0;
                    let l = cvtt(len_f as f32 * s_f);
                    if l >= 1 {
                        lf = if (x as i32) < l { x as i32 } else { l };
                        inv_f = if s_f > 0.0 { 1.0 / s_f } else { 1.0 };
                    }
                    let l = cvtt(len_b as f32 * s_b);
                    if l >= 1 {
                        lb = if x as i32 + l >= ww as i32 { ww as i32 - x as i32 } else { l };
                        inv_b = if s_b > 0.0 { 1.0 / s_b } else { 1.0 };
                    }
                }
                inv_row[x] = [inv_sz, inv_f, inv_b, 0.0];
                len_row[x] = [len_a, len_bk, lf, lb];
            }
        });
    }
    drop(info);

    let max_front = len.iter().map(|l| l[2]).max().unwrap_or(0).max(0);
    let max_back = len.iter().map(|l| l[3]).max().unwrap_or(0).max(0);

    Some(Prep {
        w,
        h,
        ww,
        wh,
        off_x,
        off_y,
        back_cs: (-theta).cos(),
        back_sn: (-theta).sin(),
        gain: prm.gain,
        r,
        inv,
        len,
        t_front: gauss_table(len_f),
        t_back: gauss_table(len_b),
        t_fade_f: gauss_table(fade_f),
        t_fade_b: gauss_table(fade_b),
        max_front,
        max_back,
    })
}

// ---------------------------------------------------------------------------------------------
// GPU preparation (plain case)
// ---------------------------------------------------------------------------------------------

/// Everything the GPU needs to prepare the plain case itself (no Size Variation, no Sharp Tail from components, no noise):
/// the geometry, the lengths and the untouched `w × h` source. `prep` is a skeleton: its tables and sizes are real, its
/// per-pixel vectors are empty (the GPU fills them).
pub struct Lite<'a> {
    pub src: &'a [[f32; 4]],
    pub prep: Prep,
    pub rot_cs: f32,
    pub rot_sn: f32,
    pub len_f: i32,
    pub fade_f: i32,
    pub len_b: i32,
    pub fade_b: i32,
    pub sharp_f: f32,
    pub sharp_b: f32,
}

/// `true` when the GPU can do the preparation (the same cases `prepare` handles without component labelling or noise).
pub fn lite_eligible(prm: &Params) -> bool {
    prm.front_sharp / 100.0 < 1e-4 && prm.back_sharp / 100.0 < 1e-4 && prm.size_variation / 100.0 < 1e-4 && prm.noise_amount / 100.0 <= 0.0
}

/// The skeleton for the GPU path. `None`: not eligible, empty, or nothing to do (use `prepare`, which sorts that out).
pub fn prepare_lite<'a>(src: &'a [[f32; 4]], w: usize, h: usize, prm: &Params) -> Option<Lite<'a>> {
    if !lite_eligible(prm) || src.len() != w * h || w == 0 || h == 0 {
        return None;
    }
    let scale = prm.scale;
    let len_f = cvtt(prm.front_len as f32 * scale);
    let fade_f = cvtt(prm.front_fade as f32 * scale);
    let len_b = cvtt(prm.back_len as f32 * scale);
    let fade_b = cvtt(prm.back_fade as f32 * scale);
    if len_f == 0 && fade_f == 0 && len_b == 0 && fade_b == 0 {
        return None;
    }
    let theta = ((f64::from(prm.angle_deg) + 90.0) / 180.0 * std::f64::consts::PI) as f32;
    let diag = ((w * w + h * h) as f32).sqrt();
    let c0 = 2i64 - i64::from(cvtt(diag * -0.5));
    let off_y = (c0 - (h / 2) as i64).max(0) as usize;
    let off_x = (c0 - (w / 2) as i64).max(0) as usize;
    let (ww, wh) = (w + 2 * off_x, h + 2 * off_y);
    // Upper bounds of the per-pixel tail lengths (the exact maximum would need the per-pixel data).
    let max_front = if len_f >= 1 { len_f.min(ww as i32) } else { 0 };
    let max_back = if len_b >= 1 { len_b.min(ww as i32) } else { 0 };
    let prep = Prep {
        w,
        h,
        ww,
        wh,
        off_x,
        off_y,
        back_cs: (-theta).cos(),
        back_sn: (-theta).sin(),
        gain: prm.gain,
        r: Vec::new(),
        inv: Vec::new(),
        len: Vec::new(),
        t_front: gauss_table(len_f),
        t_back: gauss_table(len_b),
        t_fade_f: gauss_table(fade_f),
        t_fade_b: gauss_table(fade_b),
        max_front,
        max_back,
    };
    Some(Lite { src, prep, rot_cs: theta.cos(), rot_sn: theta.sin(), len_f, fade_f, len_b, fade_b, sharp_f: prm.front_sharp / 100.0, sharp_b: prm.back_sharp / 100.0 })
}

// ---------------------------------------------------------------------------------------------
// the heavy step: CPU scatter (reference)
// ---------------------------------------------------------------------------------------------

/// Pass 1 for one pixel: the smoothed alpha `c`.
fn fade_alpha(prep: &Prep, row: &[[f32; 4]], inv: f32, x: usize, len_a: i32, len_bk: i32) -> f32 {
    let ww = prep.ww as i32;
    let a = row[x][3];
    let (mut wsum, mut asum) = (1.0f32, a);
    let kmax = if x as i32 + len_a < ww { len_a } else { ww - x as i32 };
    for k in 1..kmax {
        let t = table_at(&prep.t_fade_f, cvtt(k as f32 * inv));
        wsum += t;
        asum += t * row[x + k as usize][3];
    }
    let kmin = if (x as i32) < len_bk { x as i32 } else { len_bk };
    for k in 1..kmin {
        let t = table_at(&prep.t_fade_b, cvtt(k as f32 * inv));
        wsum += t;
        asum += t * row[x - k as usize][3];
    }
    asum / wsum
}

/// Rotates the blurred canvas back, crops to `w × h` and applies the gain to the straight colour.
/// `o` is the premultiplied blur result in the work canvas.
pub fn rotate_back(prep: &Prep, o: &[[f32; 4]]) -> Vec<[f32; 4]> {
    let (ww, wh) = (prep.ww, prep.wh);
    let mut back = vec![[0.0f32; 4]; ww * wh];
    // same sampling as `rotate`, with the precomputed cos/sin of −θ
    let (half_w, half_h) = ((ww / 2) as i32, (wh / 2) as i32);
    par_rows(&mut back, ww, |j, row| {
        let dy = (j as i32 - half_h) as f32;
        for (i, out) in row.iter_mut().enumerate() {
            let dx = (i as i32 - half_w) as f32;
            let sy = dx * prep.back_sn + dy * prep.back_cs + half_h as f32;
            let sx = dx * prep.back_cs - dy * prep.back_sn + half_w as f32;
            let (ix, iy) = (sx as i32, sy as i32);
            if ix <= 0 || ix >= ww as i32 - 1 || iy <= 0 || iy >= wh as i32 - 1 {
                continue;
            }
            let (fx, fy) = (sx - ix as f32, sy - iy as f32);
            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;
            let p = iy as usize * ww + ix as usize;
            for c in 0..4 {
                out[c] = o[p][c] * w00 + o[p + 1][c] * w10 + o[p + ww][c] * w01 + o[p + ww + 1][c] * w11;
            }
        }
    });
    let mut out = vec![[0.0f32; 4]; prep.w * prep.h];
    par_rows(&mut out, prep.w, |y, row| {
        for (x, d) in row.iter_mut().enumerate() {
            let s = back[(y + prep.off_y) * ww + x + prep.off_x];
            let al = s[3];
            *d = if al > 0.0 {
                [(s[0] / al * prep.gain).min(1.0) * al, (s[1] / al * prep.gain).min(1.0) * al, (s[2] / al * prep.gain).min(1.0) * al, al]
            } else {
                [0.0, 0.0, 0.0, al]
            };
        }
    });
    out
}

/// Blur step on the CPU, scatter form (the reference). Returns the `w × h` result.
pub fn finish_cpu(prep: &Prep) -> Vec<[f32; 4]> {
    let ww = prep.ww;
    let mut o = vec![[0.0f32; 4]; ww * prep.wh];
    par_rows(&mut o, ww, |y, orow| {
        let rrow = &prep.r[y * ww..(y + 1) * ww];
        let irow = &prep.inv[y * ww..(y + 1) * ww];
        let lrow = &prep.len[y * ww..(y + 1) * ww];
        let mut crow = vec![0.0f32; ww];
        let mut wrow = vec![0.0f32; ww];
        for x in 0..ww {
            if rrow[x][3] == 0.0 {
                continue;
            }
            let c = fade_alpha(prep, rrow, irow[x][0], x, lrow[x][0], lrow[x][1]);
            crow[x] = c;
            wrow[x] = c;
            orow[x] = [c * rrow[x][0], c * rrow[x][1], c * rrow[x][2], c];
        }
        for x in 0..ww {
            if rrow[x][3] == 0.0 {
                continue;
            }
            let cp = crow[x];
            let [r, g, b, _] = rrow[x];
            // front: towards −X
            for k in 1..lrow[x][2] {
                let w = cp * table_at(&prep.t_front, cvtt(k as f32 * irow[x][1]));
                let q = x - k as usize;
                orow[q][0] += w * r;
                orow[q][1] += w * g;
                orow[q][2] += w * b;
                wrow[q] += w;
                orow[q][3] = maxss(orow[q][3], w);
            }
            // back: towards +X
            for k in 1..lrow[x][3] {
                let w = cp * table_at(&prep.t_back, cvtt(k as f32 * irow[x][2]));
                let q = x + k as usize;
                orow[q][0] += w * r;
                orow[q][1] += w * g;
                orow[q][2] += w * b;
                wrow[q] += w;
                orow[q][3] = maxss(orow[q][3], w);
            }
        }
        for x in 0..ww {
            let w = wrow[x];
            if w > 0.0 {
                orow[x][0] /= w;
                orow[x][1] /= w;
                orow[x][2] /= w;
            }
            let al = orow[x][3];
            orow[x][0] *= al;
            orow[x][1] *= al;
            orow[x][2] *= al;
        }
    });
    rotate_back(prep, &o)
}

/// Blur step in gather form: every output pixel collects what the scatter would have put there.
/// This is exactly what `dirblur.wgsl` does, kept here so the rewrite can be tested anywhere.
#[cfg_attr(not(test), allow(dead_code))]
pub fn finish_gather_cpu(prep: &Prep) -> Vec<[f32; 4]> {
    let (ww, wh) = (prep.ww, prep.wh);
    let mut c = vec![0.0f32; ww * wh];
    par_rows(&mut c, ww, |y, crow| {
        let rrow = &prep.r[y * ww..(y + 1) * ww];
        for x in 0..ww {
            if rrow[x][3] != 0.0 {
                let p = y * ww + x;
                crow[x] = fade_alpha(prep, rrow, prep.inv[p][0], x, prep.len[p][0], prep.len[p][1]);
            }
        }
    });
    let mut o = vec![[0.0f32; 4]; ww * wh];
    par_rows(&mut o, ww, |y, orow| {
        let base = y * ww;
        for q in 0..ww {
            let cq = c[base + q];
            let rq = prep.r[base + q];
            let (mut sr, mut sg, mut sb) = (cq * rq[0], cq * rq[1], cq * rq[2]);
            let (mut wsum, mut amax) = (cq, cq);
            // sources in front of q (they scatter towards −X): x = q + k
            for k in 1..prep.max_front.max(0) as usize {
                let x = q + k;
                if x >= ww {
                    break;
                }
                let l = prep.len[base + x];
                if (k as i32) < l[2] {
                    let w = c[base + x] * table_at(&prep.t_front, cvtt(k as f32 * prep.inv[base + x][1]));
                    let s = prep.r[base + x];
                    sr += w * s[0];
                    sg += w * s[1];
                    sb += w * s[2];
                    wsum += w;
                    amax = maxss(amax, w);
                }
            }
            // sources behind q (they scatter towards +X): x = q − k
            for k in 1..prep.max_back.max(0) as usize {
                if k > q {
                    break;
                }
                let x = q - k;
                let l = prep.len[base + x];
                if (k as i32) < l[3] {
                    let w = c[base + x] * table_at(&prep.t_back, cvtt(k as f32 * prep.inv[base + x][2]));
                    let s = prep.r[base + x];
                    sr += w * s[0];
                    sg += w * s[1];
                    sb += w * s[2];
                    wsum += w;
                    amax = maxss(amax, w);
                }
            }
            if wsum > 0.0 {
                sr /= wsum;
                sg /= wsum;
                sb /= wsum;
            }
            orow[q] = [sr * amax, sg * amax, sb * amax, amax];
        }
    });
    rotate_back(prep, &o)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(w: usize, h: usize) -> Vec<[f32; 4]> {
        let mut seed = 12345u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 16_777_216.0
        };
        (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                if (x / 7 + y / 5) % 3 == 0 { [0.0; 4] } else { let a = 0.3 + 0.7 * next(); [next() * a, next() * a, next() * a, a] }
            })
            .collect()
    }

    #[test]
    fn mersenne_twister_matches_std() {
        let mut r = Mt19937::new(5489);
        assert_eq!(r.next_u32(), 3_499_211_612);
        assert_eq!(r.next_u32(), 581_869_302);
    }

    #[test]
    fn nothing_to_do_is_none() {
        assert!(prepare(&frame(8, 8), None, 8, 8, &Params::default()).is_none());
    }

    #[test]
    fn gather_equals_scatter() {
        let src = frame(61, 47);
        for p in [
            Params { front_len: 20, back_len: 9, angle_deg: 25.0, ..Params::default() },
            Params { front_len: 15, back_len: 15, front_fade: 6, size_variation: 80.0, front_sharp: 70.0, noise_amount: 90.0, ..Params::default() },
            Params { back_len: 12, gain: 3.0, angle_deg: 120.0, noise_amount: 50.0, noise_type: 2, ..Params::default() },
        ] {
            let prep = prepare(&src, None, 61, 47, &p).expect("work to do");
            let (a, b) = (finish_cpu(&prep), finish_gather_cpu(&prep));
            let worst = a.iter().zip(&b).flat_map(|(x, y)| (0..4).map(move |c| (x[c] - y[c]).abs())).fold(0.0f32, f32::max);
            assert!(worst < 1e-5, "{p:?}: {worst}");
        }
    }

    #[test]
    fn gain_never_exceeds_alpha() {
        let src = frame(40, 40);
        let p = Params { front_len: 10, gain: 10.0, ..Params::default() };
        let prep = prepare(&src, None, 40, 40, &p).expect("work to do");
        for px in finish_cpu(&prep) {
            assert!(px[0] <= px[3] + 1e-6 && px[1] <= px[3] + 1e-6 && px[2] <= px[3] + 1e-6);
        }
    }
}
