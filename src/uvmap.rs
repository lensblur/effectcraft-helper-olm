//! OLM UV Map, CPU implementation (plain std; unit-tested with `rustc --test`).
//!
//! Decoded from the original (32-bit path). The effect's input layer is the UV map: for every
//! pixel with alpha > 0, `u = clamp(R)`, `v = clamp(G)` address the texture at
//! `(u * (W-1), (1 - v) * (H-1))` (V is flipped). Three interpolation methods:
//! * Nearest: truncation of the coordinates;
//! * Bilinear: four neighbours, edges clamped;
//! * Trilinear: a mip chain of the texture (levels `0..=floor(log2(max(W,H)))`, odd sizes use
//!   3-tap weights), the level of detail comes from the UV differences to the four neighbours of
//!   the pixel and `Smoothness` (mix of the smallest and the largest footprint); two levels are
//!   sampled bilinearly and blended.
//!
//! The output colour is the texel colour; the output alpha is `texel alpha * clamp(UV map alpha)`.

pub const INTERP_NEAREST: u32 = 1;
pub const INTERP_BILINEAR: u32 = 2;
pub const INTERP_TRILINEAR: u32 = 3;

/// Whether the plug-in sees straight colour (EffectCraft frames are premultiplied). The first After Effects
/// comparison (soft-alpha strip: colour off by exactly the alpha factor) showed that UV Map works on the raw
/// buffers: the UV map's R/G and the texel colour are used as they are, and the output colour is the texel
/// colour with only the alpha scaled. So no conversion in either direction.
pub const STRAIGHT_IO: bool = false;

use crate::dirblur::par_rows;

pub type Px = [f32; 4];

#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    pub interp: u32,
    pub smooth: f32,
}

impl Default for Params {
    fn default() -> Self {
        Params { interp: INTERP_TRILINEAR, smooth: 0.5 }
    }
}

/// One level of the texture (or mip chain), straight RGBA.
#[derive(Clone, Debug)]
pub struct Level {
    pub w: usize,
    pub h: usize,
    pub data: Vec<Px>,
}

fn clamp01(x: f32) -> f32 {
    let m = x.max(0.0);
    if 1.0 > m { m } else { 1.0 }
}

fn at(l: &Level, x: i64, y: i64) -> Px {
    let xi = x.clamp(0, l.w as i64 - 1) as usize;
    let yi = y.clamp(0, l.h as i64 - 1) as usize;
    l.data[yi * l.w + xi]
}

/// The original's bilinear fetch (`x0`, `y0` integer part, `fx`, `fy` fractions), edges clamped.
fn bilinear(l: &Level, x0: i64, y0: i64, fx: f32, fy: f32) -> Px {
    let (p00, p10, p01, p11) = (at(l, x0, y0), at(l, x0 + 1, y0), at(l, x0, y0 + 1), at(l, x0 + 1, y0 + 1));
    let (nfx, nfy) = (1.0 - fx, 1.0 - fy);
    let mut o = [0.0f32; 4];
    for c in 0..4 {
        let a = nfx * p00[c] + fx * p10[c];
        let b = nfx * p01[c] + fx * p11[c];
        o[c] = a * nfy + b * fy;
    }
    o
}

/// Texture coordinates in a level of `w` x `h` for UV `(u, v)`: clamped float position.
fn position(u: f32, v: f32, w: usize, h: usize) -> (f32, f32) {
    let (w1, h1) = ((w as i64 - 1) as f32, (h as i64 - 1) as f32);
    let xf = (w1 * u).max(0.0).min(w1);
    let yf = (h1 * (1.0 - v)).max(0.0).min(h1);
    (xf, yf)
}

fn sample_bilinear(l: &Level, u: f32, v: f32) -> Px {
    let (xf, yf) = position(u, v, l.w, l.h);
    let (fy_floor, fx_floor) = (yf.floor(), xf.floor());
    bilinear(l, fx_floor as i64, fy_floor as i64, xf - fx_floor, yf - fy_floor)
}

/// Largest mip level: `floor(log2(max(w, h)))`, computed in the original's float/double mix.
pub fn max_level(w: usize, h: usize) -> i32 {
    let m = w.max(h).max(1) as f32;
    let q = (m.ln() as f64) / 2.0f64.ln();
    (q as f32).floor() as i32
}

/// Builds the mip chain (level 0 = the texture).
pub fn mip_chain(tex: Level) -> Vec<Level> {
    let (w0, h0) = (tex.w, tex.h);
    let top = max_level(w0, h0).max(0) as usize;
    let mut chain = vec![tex];
    for l in 1..=top {
        let src = &chain[l - 1];
        let (ws, hs) = (src.w, src.h);
        let (wd, hd) = ((w0 >> l).max(1), (h0 >> l).max(1));
        let mut data = vec![[0.0f32; 4]; wd * hd];
        par_rows(&mut data, wd, |y, drow| {
            let rows = [2 * y, (2 * y + 1).min(hs - 1), (2 * y + 2).min(hs - 1)];
            let wy: [f32; 3] = if hs % 2 == 1 {
                let d = (2 * hd + 1) as f32;
                [(hd - y) as f32 / d, hd as f32 / d, (y + 1) as f32 / d]
            } else {
                [0.5, 0.5, 0.0]
            };
            for x in 0..wd {
                let cols = [2 * x, (2 * x + 1).min(ws - 1), (2 * x + 2).min(ws - 1)];
                let wx: [f32; 3] = if ws % 2 == 1 {
                    let d = (2 * wd + 1) as f32;
                    [(wd - x) as f32 / d, wd as f32 / d, (x + 1) as f32 / d]
                } else {
                    [0.5, 0.5, 0.0]
                };
                let mut acc = [0.0f32; 4];
                for k in 0..3 {
                    for j in 0..3 {
                        let p = src.data[rows[k].min(hs - 1) * ws + cols[j].min(ws - 1)];
                        let wgt = wy[k] * wx[j];
                        for c in 0..4 {
                            acc[c] += wgt * p[c];
                        }
                    }
                }
                drow[x] = acc;
            }
        });
        chain.push(Level { w: wd, h: hd, data });
    }
    chain
}

/// Level of detail from the UV differences around a pixel (`neigh`: left, right, up, down as
/// `(clamped u, clamped v, alpha)`).
fn lod_of(center: (f32, f32), neigh: [(f32, f32, f32); 4], w0: usize, h0: usize, smooth: f32) -> f32 {
    let (mut max_u, mut max_v) = (0.0f32, 0.0f32);
    let mut du = [0.0f32; 4];
    let mut dv = [0.0f32; 4];
    for (k, n) in neigh.iter().enumerate() {
        du[k] = (n.0 - center.0).abs();
        dv[k] = (n.1 - center.1).abs();
        if n.2 > 0.0 {
            if du[k] > max_u {
                max_u = du[k];
            }
            if dv[k] > max_v {
                max_v = dv[k];
            }
        }
    }
    let (mut min_u, mut min_v) = (max_u, max_v);
    for (k, n) in neigh.iter().enumerate() {
        if n.2 > 0.0 {
            if du[k] > 0.0 && min_u > du[k] {
                min_u = du[k];
            }
            if dv[k] > 0.0 && min_v > dv[k] {
                min_v = dv[k];
            }
        }
    }
    let (w1, h1) = ((w0 as i64 - 1) as f32, (h0 as i64 - 1) as f32);
    let d = h1 * max_v;
    let a = (h1 * min_v).min(d);
    let b = w1 * max_u;
    let c = w1 * min_u;
    let lo = a.min(b).min(c);
    let hi = a.max(b).max(c);
    let mut l = (1.0 - smooth) * lo + smooth * hi;
    if !(l > 0.0) {
        l = 1.0e-4;
    }
    l.ln() / 2.0f32.ln()
}

/// UV-map the texture. `uv` is the effect's input (`w` x `h`, straight RGBA); `chain` the texture
/// (mip chain for Trilinear, only level 0 is used otherwise). Returns straight RGBA.
pub fn render(uv: &[Px], w: usize, h: usize, chain: Option<&[Level]>, p: &Params) -> Vec<Px> {
    let mut out = vec![[0.0f32; 4]; w * h];
    let Some(chain) = chain else { return out };
    if chain.is_empty() || w == 0 || h == 0 {
        return out;
    }
    let base = &chain[0];
    let top = chain.len() as i32 - 1;
    // Only Trilinear reads the neighbours of a UV pixel (for the level of detail); the other modes need no copy.
    let uvl = if p.interp == INTERP_NEAREST || p.interp == INTERP_BILINEAR { Level { w: 0, h: 0, data: Vec::new() } } else { Level { w, h, data: uv.to_vec() } };
    par_rows(&mut out, w, |y, row| {
        for x in 0..w {
            let px = uv[y * w + x];
            if !(px[3] > 0.0) {
                continue;
            }
            let (u, v) = (clamp01(px[0]), clamp01(px[1]));
            let s: Px = match p.interp {
                INTERP_NEAREST => {
                    let (xf, yf) = position(u, v, base.w, base.h);
                    let (xi, yi) = (xf as i64, yf as i64);
                    if xi < 0 || yi < 0 || xi >= base.w as i64 || yi >= base.h as i64 {
                        base.data[0]
                    } else {
                        base.data[yi as usize * base.w + xi as usize]
                    }
                }
                INTERP_BILINEAR => sample_bilinear(base, u, v),
                _ => {
                    let nb = |dx: i64, dy: i64| {
                        let q = at(&uvl, x as i64 + dx, y as i64 + dy);
                        (clamp01(q[0]), clamp01(q[1]), q[3])
                    };
                    let lod = lod_of((u, v), [nb(-1, 0), nb(1, 0), nb(0, -1), nb(0, 1)], base.w, base.h, p.smooth);
                    let topf = top as f32;
                    let fl = lod.floor();
                    let l0 = (fl.max(0.0)).min(topf) as usize;
                    let l1 = ((fl + 1.0).max(0.0)).min(topf) as usize;
                    let t = lod.max(0.0).min(topf);
                    let frac = t - t.floor();
                    let (s0, s1) = (sample_bilinear(&chain[l0], u, v), sample_bilinear(&chain[l1], u, v));
                    let nf = 1.0 - frac;
                    [frac * s1[0] + nf * s0[0], frac * s1[1] + nf * s0[1], frac * s1[2] + nf * s0[2], frac * s1[3] + nf * s0[3]]
                }
            };
            row[x] = [s[0], s[1], s[2], s[3] * clamp01(px[3])];
        }
    });
    out
}

fn to_straight(p: Px) -> Px {
    if p[3] > 0.0 { [p[0] / p[3], p[1] / p[3], p[2] / p[3], p[3]] } else { [0.0; 4] }
}

/// Whole effect on premultiplied frames. `frame`: the UV map (in/out), `tex`: the texture (same
/// size as the frame unless `tex_size` says otherwise), premultiplied.
pub fn run(frame: &mut [Px], w: usize, h: usize, tex: Option<(&[Px], usize, usize)>, p: &Params) {
    let uv: Vec<Px> = frame.iter().map(|&q| if STRAIGHT_IO { to_straight(q) } else { q }).collect();
    let chain = tex.map(|(t, tw, th)| {
        let data: Vec<Px> = t.iter().map(|&q| if STRAIGHT_IO { to_straight(q) } else { q }).collect();
        let base = Level { w: tw, h: th, data };
        if p.interp == INTERP_TRILINEAR { mip_chain(base) } else { vec![base] }
    });
    let out = render(&uv, w, h, chain.as_deref(), p);
    for (o, s) in frame.iter_mut().zip(out) {
        *o = if STRAIGHT_IO { [s[0] * s[3], s[1] * s[3], s[2] * s[3], s[3]] } else { s };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(w: usize, h: usize) -> Level {
        let data = (0..w * h).map(|i| ((i % w) as f32 / w as f32, (i / w) as f32 / h as f32, ((i * 7) % 13) as f32 / 13.0, 1.0)).map(|(r, g, b, a)| [r, g, b, a]).collect();
        Level { w, h, data }
    }

    /// UV map that maps every pixel onto the texel of the same position.
    fn identity_uv(w: usize, h: usize, offset: f32) -> Vec<Px> {
        (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32, (i / w) as f32);
                [(x + offset) / (w - 1) as f32, 1.0 - (y + offset) / (h - 1) as f32, 0.0, 1.0]
            })
            .collect()
    }

    #[test]
    fn nearest_identity() {
        let (w, h) = (16, 12);
        let tex = pattern(w, h);
        let uv = identity_uv(w, h, 0.25);
        let out = render(&uv, w, h, Some(&[tex.clone()]), &Params { interp: INTERP_NEAREST, smooth: 0.5 });
        for i in 0..w * h {
            assert_eq!(out[i], tex.data[i], "pixel {i}");
        }
    }

    #[test]
    fn bilinear_identity() {
        let (w, h) = (16, 12);
        let tex = pattern(w, h);
        let uv = identity_uv(w, h, 0.0);
        let out = render(&uv, w, h, Some(&[tex.clone()]), &Params { interp: INTERP_BILINEAR, smooth: 0.5 });
        for i in 0..w * h {
            for c in 0..4 {
                assert!((out[i][c] - tex.data[i][c]).abs() < 1e-5, "pixel {i} ch {c}: {} vs {}", out[i][c], tex.data[i][c]);
            }
        }
    }

    #[test]
    fn trilinear_identity_equals_bilinear() {
        let (w, h) = (32, 24);
        let tex = pattern(w, h);
        let uv = identity_uv(w, h, 0.0);
        let chain = mip_chain(tex.clone());
        let a = render(&uv, w, h, Some(&chain), &Params { interp: INTERP_TRILINEAR, smooth: 0.0 });
        let b = render(&uv, w, h, Some(&[tex]), &Params { interp: INTERP_BILINEAR, smooth: 0.0 });
        // pixel footprint is exactly 1 texel -> level of detail ~ 0 (a hair below/above because of float rounding)
        let worst = a.iter().zip(&b).map(|(p, q)| (0..4).map(|c| (p[c] - q[c]).abs()).fold(0.0f32, f32::max)).fold(0.0f32, f32::max);
        assert!(worst < 5e-3, "worst {worst}");
    }

    #[test]
    fn alpha_of_the_uv_map_scales_alpha_only() {
        let (w, h) = (4, 4);
        let tex = pattern(w, h);
        let mut uv = identity_uv(w, h, 0.25);
        uv[5][3] = 0.5;
        uv[6][3] = 0.0;
        let out = render(&uv, w, h, Some(&[tex.clone()]), &Params { interp: INTERP_NEAREST, smooth: 0.5 });
        assert_eq!(out[5][..3], tex.data[5][..3]);
        assert_eq!(out[5][3], 0.5);
        assert_eq!(out[6], [0.0; 4]);
    }

    #[test]
    fn no_texture_gives_transparent() {
        let uv = identity_uv(4, 4, 0.25);
        assert!(render(&uv, 4, 4, None, &Params::default()).iter().all(|p| *p == [0.0; 4]));
    }

    #[test]
    fn v_is_flipped() {
        let tex = Level { w: 2, h: 2, data: vec![[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0]] };
        // v = 1 is the top row of the texture, v = 0 the bottom row
        let uv = vec![[0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]];
        let out = render(&uv, 2, 1, Some(&[tex]), &Params { interp: INTERP_NEAREST, smooth: 0.5 });
        assert_eq!(out[0], [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(out[1], [1.0, 1.0, 0.0, 1.0]);
    }

    #[test]
    fn mip_levels() {
        assert_eq!(max_level(960, 540), 9);
        assert_eq!(max_level(1024, 1024), 10);
        assert_eq!(max_level(1, 1), 0);
        let chain = mip_chain(pattern(960, 540));
        assert_eq!(chain.len(), 10);
        assert_eq!((chain[1].w, chain[1].h), (480, 270));
        assert_eq!((chain[9].w, chain[9].h), (1, 1));
    }

    #[test]
    fn mip_chain_keeps_a_constant_image_constant() {
        for (w, h) in [(7usize, 5usize), (33, 17), (9, 64), (1, 8)] {
            let tex = Level { w, h, data: vec![[0.25, 0.5, 0.75, 1.0]; w * h] };
            for (l, lv) in mip_chain(tex).iter().enumerate() {
                assert!(lv.data.iter().all(|p| (0..4).all(|c| (p[c] - [0.25, 0.5, 0.75, 1.0][c]).abs() < 1e-5)), "{w}x{h} level {l}");
            }
        }
    }

    #[test]
    fn minified_map_samples_a_coarser_level() {
        // every pixel step moves 4 texels -> lod = 2: the result is the blur of the level-2 image, not the texel itself
        let (w, h) = (16, 16);
        let tex_w = 64;
        let mut data = vec![[0.0, 0.0, 0.0, 1.0]; tex_w * tex_w];
        for (i, p) in data.iter_mut().enumerate() {
            if (i % tex_w + i / tex_w) % 2 == 0 {
                *p = [1.0, 1.0, 1.0, 1.0];
            }
        }
        let tex = Level { w: tex_w, h: tex_w, data };
        let chain = mip_chain(tex);
        let uv: Vec<Px> = (0..w * h).map(|i| [((i % w) as f32 * 4.0) / 63.0, 1.0 - ((i / w) as f32 * 4.0) / 63.0, 0.0, 1.0]).collect();
        let tri = render(&uv, w, h, Some(&chain), &Params { interp: INTERP_TRILINEAR, smooth: 0.0 });
        let bil = render(&uv, w, h, Some(&chain[..1]), &Params { interp: INTERP_BILINEAR, smooth: 0.0 });
        // the checkerboard averages to grey in the mip level, but stays black/white in the plain bilinear fetch
        let mid = tri[5 * w + 5][0];
        assert!((mid - 0.5).abs() < 0.1, "{mid}");
        assert!(bil.iter().any(|p| p[0] < 0.1 || p[0] > 0.9));
    }
}
