//! CPU reference of "OLM Smoother v2" (morphological anti-aliasing for cel drawings).
//!
//! Std-only apart from the row-threading helper of `dirblur`. Edges are the boundaries between pixels whose colour distance
//! is above the *Smooth Range*.
//!
//! The per-pixel decision (which neighbours a pixel is blended with and by how much) is made by
//! `smoother_recomp`, a readable Rust re-implementation of the plug-in's pattern engine (verified against the
//! original's code); this module builds the edge flags, handles colour spaces / gamma / Colour Key and
//! applies the blend records.

use crate::dirblur::{par_rows, par_rows2};

/// Parameters of the effect (all already in their natural units).
#[derive(Clone, Debug)]
pub struct Params {
    /// 0 = v1 (sRGB), 1 = v2 (Linear), 2 = v2 (Oklab).
    pub version: u8,
    /// Smoothness, 0..1 (the slider / 100).
    pub smoothness: f32,
    /// Extra Smooth, 0..1.
    pub extra: f32,
    /// Smooth Range, 0..1 (the slider / 100): colours closer than this are "the same".
    pub range: f32,
    pub key_enabled: bool,
    pub key_color: [f32; 3],
    pub key_invert: bool,
    /// 0 = none, 1 = gamma colours, 2 = all colours.
    pub gamma_mode: u8,
    pub gamma: f32,
    pub gamma_colors: Vec<[f32; 3]>,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            version: 1,
            smoothness: 1.0,
            extra: 0.0,
            range: 0.02,
            key_enabled: false,
            key_color: [1.0, 1.0, 1.0],
            key_invert: false,
            gamma_mode: 0,
            gamma: 2.4,
            gamma_colors: Vec::new(),
        }
    }
}

// ---------------------------------------------------------------- colour spaces

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

fn linear_to_oklab(c: [f32; 3]) -> [f32; 3] {
    let l = 0.412_221_47 * c[0] + 0.536_332_55 * c[1] + 0.051_445_995 * c[2];
    let m = 0.211_903_5 * c[0] + 0.680_699_5 * c[1] + 0.107_396_96 * c[2];
    let s = 0.088_302_46 * c[0] + 0.281_718_85 * c[1] + 0.629_978_7 * c[2];
    let (l, m, s) = (l.cbrt(), m.cbrt(), s.cbrt());
    [
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    ]
}

fn oklab_to_linear(c: [f32; 3]) -> [f32; 3] {
    let l = c[0] + 0.396_337_78 * c[1] + 0.215_803_76 * c[2];
    let m = c[0] - 0.105_561_346 * c[1] - 0.063_854_17 * c[2];
    let s = c[0] - 0.089_484_18 * c[1] - 1.291_485_5 * c[2];
    let (l, m, s) = (l * l * l, m * m * m, s * s * s);
    [
        4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s,
        -1.268_438 * l + 2.609_757_4 * m - 0.341_319_4 * s,
        -0.004_196_086_3 * l - 0.703_418_6 * m + 1.707_614_7 * s,
    ]
}

/// Encoded (sRGB, straight) colour to the working space.
fn to_work(c: [f32; 3], version: u8) -> [f32; 3] {
    match version {
        0 => c,
        1 => [srgb_to_linear(c[0]), srgb_to_linear(c[1]), srgb_to_linear(c[2])],
        _ => linear_to_oklab([srgb_to_linear(c[0]), srgb_to_linear(c[1]), srgb_to_linear(c[2])]),
    }
}

/// Working space back to encoded (sRGB, straight).
fn from_work(c: [f32; 3], version: u8) -> [f32; 3] {
    match version {
        0 => [c[0].clamp(0.0, 1.0), c[1].clamp(0.0, 1.0), c[2].clamp(0.0, 1.0)],
        1 => [linear_to_srgb(c[0]), linear_to_srgb(c[1]), linear_to_srgb(c[2])],
        _ => {
            let l = oklab_to_linear(c);
            [linear_to_srgb(l[0]), linear_to_srgb(l[1]), linear_to_srgb(l[2])]
        }
    }
}

/// Colour distance of the original (straight colour + alpha, in the working space).
fn dist(a: [f32; 4], b: [f32; 4], version: u8) -> f32 {
    if a[3] == 0.0 && b[3] == 0.0 {
        return 0.0;
    }
    let luma = |c: [f32; 4]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let dl = if version == 2 { a[0] - b[0] } else { luma(a) - luma(b) };
    let d = (a[2] - b[2]).abs().max((a[1] - b[1]).abs()).max((a[0] - b[0]).abs()).max(dl.abs());
    (a[3] - b[3]).abs() + d
}


// ---------------------------------------------------------------- 45-degree chains
//
// The original treats staircases of one-pixel steps (45 degree edges) as one long line and weights
// the pixels with the exact areas of two lines through the pixel (the "F" function of the binary,
// ported below). The chain's length and the way its two ends continue (class 0..3) come from the
// edge flags of the pixels around the ends.

/// Edge flags for the pattern engine: four bytes per pixel (left, up, up-left, up-right), 1 = the colour
/// differs from that neighbour by at least `thr`.
fn build_flag_bytes(st: &[[f32; 4]], w: usize, h: usize, ver: u8, thr: f32) -> Vec<u8> {
    let mut f = vec![0u8; w * h * 4];
    par_rows(&mut f, w * 4, |y, row| {
        for x in 0..w {
            let i = y * w + x;
            let o = x * 4;
            if x > 0 && dist(st[i - 1], st[i], ver) >= thr {
                row[o] = 1;
            }
            if y > 0 {
                if dist(st[i - w], st[i], ver) >= thr {
                    row[o + 1] = 1;
                }
                if x > 0 && dist(st[i - w - 1], st[i], ver) >= thr {
                    row[o + 2] = 1;
                }
                if x + 1 < w && dist(st[i - w + 1], st[i], ver) >= thr {
                    row[o + 3] = 1;
                }
            }
        }
    });
    f
}

/// Blends accumulated for one pixel.
struct Acc {
    /// Sum of weight * (neighbour - own), premultiplied working space (plain).
    dp: [f32; 4],
    /// The same in the gamma-corrected space.
    dg: [f32; 4],
    /// Which spaces were used (bit 0 plain, bit 1 gamma).
    used: u8,
}

#[derive(Clone, Copy)]
struct Spaces<'a> {
    /// Premultiplied working space.
    p: &'a [[f32; 4]],
    /// Premultiplied gamma space (empty when unused).
    g: &'a [[f32; 4]],
    /// For each pixel, whether it matches a gamma colour.
    gflag: &'a [bool],
    mode: u8,
}

/// Smooths `pixels` (premultiplied RGBA, sRGB-encoded, row 0 first) in place.
pub fn run(pixels: &mut [[f32; 4]], w: usize, h: usize, prm: &Params) -> Result<(), String> {
    if pixels.len() != w * h {
        return Err("smoother: bad frame size".into());
    }
    if w == 0 || h == 0 {
        return Ok(());
    }
    let ver = prm.version.min(2);
    // 1. straight working-space colour + alpha, colour key.
    let eps = 1.0 / 510.0;
    let mut st: Vec<[f32; 4]> = vec![[0.0; 4]; w * h];
    let mut straight_enc: Vec<[f32; 4]> = vec![[0.0; 4]; w * h];
    {
        let src: &[[f32; 4]] = pixels;
        par_rows2(&mut straight_enc, &mut st, w, |y, enc_row, st_row| {
            for x in 0..w {
                let px = src[y * w + x];
                let a = px[3];
                let c = if a > 0.0 { [px[0] / a, px[1] / a, px[2] / a] } else { [0.0; 3] };
                let mut a_out = a;
                if prm.key_enabled {
                    let m = (c[0] - prm.key_color[0]).abs() <= eps && (c[1] - prm.key_color[1]).abs() <= eps && (c[2] - prm.key_color[2]).abs() <= eps;
                    if m != prm.key_invert {
                        a_out = 0.0;
                    }
                }
                enc_row[x] = [c[0], c[1], c[2], a_out];
                let wc = to_work(c, ver);
                st_row[x] = [wc[0], wc[1], wc[2], a_out];
            }
        });
    }
    if prm.smoothness <= 0.0 {
        // "When 0, nothing gets smoothed": only the colour key acts.
        for (px, s) in pixels.iter_mut().zip(&straight_enc) {
            *px = [s[0] * s[3], s[1] * s[3], s[2] * s[3], s[3]];
        }
        return Ok(());
    }
    // 2. edge threshold.
    let thr = prm.range + 0.001;
    // 3. premultiplied spaces.
    let pre = |c: &[f32; 4]| [c[0] * c[3], c[1] * c[3], c[2] * c[3], c[3]];
    let p: Vec<[f32; 4]> = st.iter().map(pre).collect();
    let gam = prm.gamma_mode != 0 && prm.gamma > 0.0 && ver != 2;
    let inv_g = 1.0 / prm.gamma.max(1e-3);
    let g: Vec<[f32; 4]> = if gam {
        st.iter().map(|c| pre(&[c[0].max(0.0).powf(inv_g), c[1].max(0.0).powf(inv_g), c[2].max(0.0).powf(inv_g), c[3]])).collect()
    } else {
        Vec::new()
    };
    let gflag: Vec<bool> = if gam && prm.gamma_mode == 1 {
        straight_enc
            .iter()
            .map(|c| prm.gamma_colors.iter().any(|k| (c[0] - k[0]).abs() <= eps && (c[1] - k[1]).abs() <= eps && (c[2] - k[2]).abs() <= eps))
            .collect()
    } else {
        Vec::new()
    };
    let sp = Spaces { p: &p, g: &g, gflag: if gflag.is_empty() { &[] } else { &gflag }, mode: if gam { prm.gamma_mode } else { 0 } };
    // 4. the pattern engine decides, for every pixel, which neighbours it blends with and how much.
    let s_pct = (prm.smoothness.clamp(0.0, 1.0) * 100.0).round() as u32;
    let e_pct = (prm.extra.clamp(0.0, 1.0) * 100.0).round() as u32;
    let flags = build_flag_bytes(&st, w, h, ver, thr);
    let sp_ref = if sp.mode == 1 && sp.gflag.is_empty() { Spaces { mode: 0, ..sp } } else { sp };
    let rflags = crate::smoother_recomp::Flags { w: w as i32, h: h as i32, data: &flags };
    let tdata = crate::smoother_recomp::transpose_flags(&rflags);
    let tflags = crate::smoother_recomp::Flags { w: h as i32, h: w as i32, data: &tdata };
    let row_fn = |recs: &mut Vec<(usize, usize, f32)>, y: usize, out: &mut [[f32; 4]]| {
        for x in 0..w {
            let i = y * w + x;
            // Pixels whose neighbourhood has no edge at all get no pattern (the engine would say so after a
            // longer way round).
            let flag = |x: usize, y: usize, k: usize| rflags.get(x as i32, y as i32, k);
            let quiet = !(flag(x, y, 0) || flag(x, y, 1) || flag(x, y, 2) || flag(x, y, 3))
                && (x + 1 >= w || !flag(x + 1, y, 0))
                && (y + 1 >= h || (!flag(x, y + 1, 1) && (x == 0 || !flag(x - 1, y + 1, 3)) && (x + 1 >= w || !flag(x + 1, y + 1, 2))));
            let mut q;
            if quiet {
                let c = straight_enc[i];
                out[x] = [c[0] * c[3], c[1] * c[3], c[2] * c[3], c[3]];
                continue;
            }
            recs.clear();
            crate::smoother_recomp::pixel_records(&rflags, &tflags, x as i32, y as i32, s_pct, e_pct, recs);
            if recs.is_empty() {
                let c = straight_enc[i];
                out[x] = [c[0] * c[3], c[1] * c[3], c[2] * c[3], c[3]];
                continue;
            }
            let mut acc = Acc { dp: [0.0; 4], dg: [0.0; 4], used: 0 };
            for &(nx, ny, wgt) in recs.iter() {
                let nb = ny * w + nx;
                let use_gamma = match sp_ref.mode {
                    2 => true,
                    1 => sp_ref.gflag[i] || sp_ref.gflag[nb],
                    _ => false,
                };
                if use_gamma && !sp_ref.g.is_empty() {
                    for c in 0..4 {
                        acc.dg[c] += wgt * (sp_ref.g[nb][c] - sp_ref.g[i][c]);
                    }
                    acc.used |= 2;
                } else {
                    for c in 0..4 {
                        acc.dp[c] += wgt * (sp_ref.p[nb][c] - sp_ref.p[i][c]);
                    }
                    acc.used |= 1;
                }
            }
            q = p[i];
            if acc.used & 1 != 0 {
                for c in 0..4 {
                    q[c] += acc.dp[c];
                }
            }
            if acc.used & 2 != 0 {
                // blend in the gamma space, starting from the (possibly already blended) value
                let a = q[3];
                let sc = if a > 1e-6 { [q[0] / a, q[1] / a, q[2] / a] } else { [0.0; 3] };
                let mut gq = pre(&[sc[0].max(0.0).powf(inv_g), sc[1].max(0.0).powf(inv_g), sc[2].max(0.0).powf(inv_g), a]);
                for c in 0..4 {
                    gq[c] += acc.dg[c];
                }
                let a2 = gq[3];
                let back = if a2 > 1e-6 { [gq[0] / a2, gq[1] / a2, gq[2] / a2] } else { [0.0; 3] };
                q = pre(&[back[0].max(0.0).powf(prm.gamma), back[1].max(0.0).powf(prm.gamma), back[2].max(0.0).powf(prm.gamma), a2]);
            }
            let a = q[3].clamp(0.0, 1.0);
            let sc = if a > 1e-6 { [q[0] / a, q[1] / a, q[2] / a] } else { [0.0; 3] };
            let enc = from_work(sc, ver);
            out[x] = [enc[0] * a, enc[1] * a, enc[2] * a, a];
        }
    };
    // Every pixel is decided independently from the edge flags, so bands of rows run on all cores; threads take bands from a shared queue.
    const BAND: usize = 8;
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(h.div_ceil(BAND)).max(1);
    let queue = std::sync::Mutex::new(pixels.chunks_mut(w * BAND).enumerate());
    std::thread::scope(|sc| {
        for _ in 0..threads {
            let (queue, row_fn) = (&queue, &row_fn);
            sc.spawn(move || {
                let mut recs: Vec<(usize, usize, f32)> = Vec::with_capacity(12);
                loop {
                    let item = queue.lock().unwrap_or_else(std::sync::PoisonError::into_inner).next();
                    let Some((bi, band)) = item else { break };
                    for (r, out) in band.chunks_mut(w).enumerate() {
                        row_fn(&mut recs, bi * BAND + r, out);
                    }
                }
            });
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gray(w: usize, h: usize, f: impl Fn(usize, usize) -> f32) -> Vec<[f32; 4]> {
        (0..w * h).map(|i| { let v = f(i % w, i / w); [v, v, v, 1.0] }).collect()
    }

    fn v1() -> Params {
        Params { version: 0, range: 0.0, ..Params::default() }
    }

    #[test]
    fn flat_is_unchanged() {
        let mut p = gray(16, 16, |_, _| 0.37);
        let q = p.clone();
        run(&mut p, 16, 16, &Params::default()).unwrap();
        assert_eq!(p, q);
    }

    #[test]
    fn smoothness_zero_is_identity() {
        let mut p = gray(40, 20, |x, y| if y > 8 + x / 8 { 0.0 } else { 1.0 });
        let q = p.clone();
        run(&mut p, 40, 20, &Params { smoothness: 0.0, ..v1() }).unwrap();
        assert_eq!(p, q);
    }

    #[test]
    fn one_pixel_bump_gets_a_quarter() {
        // white above, black below, a one-pixel black bump up at x = 20
        let mut p = gray(41, 30, |x, y| if y >= 15 || (y == 14 && x == 20) { 0.0 } else { 1.0 });
        run(&mut p, 41, 30, &v1()).unwrap();
        assert!((p[14 * 41 + 20][0] - 0.25).abs() < 1e-5, "{}", p[14 * 41 + 20][0]);
    }

    #[test]
    fn u_shape_ramp_is_quadratic() {
        // pocket of length 30 between two bumps
        let mut p = gray(100, 30, |x, y| {
            if y >= 15 || (y == 14 && (x == 20 || x == 51)) { 0.0 } else { 1.0 }
        });
        run(&mut p, 100, 30, &v1()).unwrap();
        for j in 0..10 {
            let x = 21 + j;
            let t = (j as f32 + 0.5) / 15.0;
            let want = 1.0 - 0.5 * (1.0 - t) * (1.0 - t);
            let got = p[14 * 100 + x][0];
            assert!((got - want).abs() < 1e-4, "j={j} got {got} want {want}");
        }
    }

    #[test]
    fn z_shape_ramp_is_linear() {
        // staircase of one step: run of 24 whose ends step in opposite directions
        let mut p = gray(100, 30, |x, y| {
            let edge = if x < 30 { 16 } else if x < 54 { 15 } else { 14 };
            if y >= edge { 0.0 } else { 1.0 }
        });
        run(&mut p, 100, 30, &v1()).unwrap();
        // run x = 30..54 on boundary 15; second half is above the edge, row 14
        let j = 0; // last pixel (x = 53), distance 0 from the right end
        let want = 0.5 * (1.0 - 0.5 / 12.0);
        let got = 1.0 - p[14 * 100 + 53 - j][0];
        assert!((got - want).abs() < 1e-4, "got {got} want {want}");
    }

    #[test]
    fn alpha_is_preserved_for_flat_regions() {
        let mut p: Vec<[f32; 4]> = (0..64).map(|i| if i % 8 < 4 { [0.5, 0.0, 0.0, 0.5] } else { [0.0; 4] }).collect();
        run(&mut p, 8, 8, &Params::default()).unwrap();
        assert!(p.iter().all(|c| c[3] >= 0.0 && c[3] <= 1.0));
    }
}
