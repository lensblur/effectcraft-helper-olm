//! CPU reference for the passes in a [`Plan`]. It defines the exact behaviour the GPU shader
//! (`blur.wgsl`) must match, and it is the fallback when no GPU is usable.
//!
//! Pixels are premultiplied RGBA `f32`; the *mask* is "alpha is not 0" (NaN counts as valid,
//! like the original's `!= 0` test).

use crate::plan::{Pass, Plan};

type Px = [f32; 4];

fn valid(p: &Px) -> bool {
    p[3] != 0.0
}

/// Runs every pass of `plan` over `pixels` (`width × height`, row 0 first).
pub fn run(pixels: &mut [Px], width: usize, height: usize, plan: &Plan) -> Result<(), String> {
    let n = width.checked_mul(height).ok_or("image too large")?;
    if pixels.len() != n {
        return Err(format!("pixel buffer has {} pixels, expected {n}", pixels.len()));
    }
    if plan.passes.is_empty() || n == 0 {
        return Ok(());
    }
    let mut a = pixels.to_vec();
    let mut b = pixels.to_vec();
    for pass in &plan.passes {
        one_pass(&a, &mut b, width, height, pass, plan.legacy);
        std::mem::swap(&mut a, &mut b);
    }
    pixels.copy_from_slice(&a);
    Ok(())
}

fn one_pass(src: &[Px], dst: &mut [Px], w: usize, h: usize, pass: &Pass, legacy: bool) {
    // Every pixel is addressed as `line_start + t · step` along its line.
    let (len, step) = if pass.horizontal { (w, 1) } else { (h, w) };
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let t = if pass.horizontal { x } else { y };
            let base = idx - t * step;
            dst[idx] = if legacy {
                legacy_pixel(src, w, h, idx, pass)
            } else {
                default_pixel(src, base, step, t, len, pass)
            };
        }
    }
}

/// Accumulates `weight · rgb` and the weight sum.
#[derive(Default)]
struct Acc {
    rgb: [f32; 3],
    wsum: f32,
}

impl Acc {
    fn add(&mut self, p: &Px, w: f32) {
        self.wsum += w;
        for c in 0..3 {
            self.rgb[c] += p[c] * w;
        }
    }
}

fn default_pixel(src: &[Px], base: usize, step: usize, t: usize, len: usize, pass: &Pass) -> Px {
    let centre = src[base + t * step];
    if !valid(&centre) {
        return centre;
    }
    let r = pass.radius as usize;
    let mut acc = Acc::default();
    // Outward to the left, centre included; stop at the first invalid pixel.
    for k in 0..=r.min(t) {
        let p = &src[base + (t - k) * step];
        if !valid(p) {
            break;
        }
        acc.add(p, pass.kernel[k]);
    }
    // Then to the right, centre excluded.
    for k in 1..=r.min(len - 1 - t) {
        let p = &src[base + (t + k) * step];
        if !valid(p) {
            break;
        }
        acc.add(p, pass.kernel[k]);
    }
    let inv = if acc.wsum == 0.0 { 0.0 } else { 1.0 / acc.wsum };
    [acc.rgb[0] * inv, acc.rgb[1] * inv, acc.rgb[2] * inv, centre[3]]
}

/// Start of the band (one of six, the last one takes the remainder) that holds index `i` of an
/// axis of length `n`. The original runs each pass in six bands and forgets its "previous colour"
/// at the start of every band.
fn band_start(i: usize, n: usize) -> usize {
    let n6 = n / 6;
    if n6 == 0 { 0 } else { (i / n6).min(5) * n6 }
}

/// Calls `f(pixel, weight)` for every pixel the legacy window of the valid pixel at `t` samples,
/// in the original's order: left side (centre first, position 0 of the line skipped), then right.
fn legacy_window(src: &[Px], base: usize, step: usize, t: usize, len: usize, pass: &Pass, mut f: impl FnMut(&Px, f32)) {
    let r = pass.radius as usize;
    if t >= 1 {
        for k in 0..=r.min(t - 1) {
            let p = &src[base + (t - k) * step];
            if !valid(p) {
                break;
            }
            f(p, pass.kernel[k]);
        }
    }
    for k in 1..=r.min(len - 1 - t) {
        let p = &src[base + (t + k) * step];
        if !valid(p) {
            break;
        }
        f(p, pass.kernel[k]);
    }
}

/// The last colour sampled by the legacy window of a valid pixel, if it samples anything.
fn last_sample(src: &[Px], base: usize, step: usize, t: usize, len: usize, pass: &Pass) -> Option<[f32; 3]> {
    let mut last = None;
    legacy_window(src, base, step, t, len, pass, |p, _| last = Some([p[0], p[1], p[2]]));
    last
}

/// The original compares every sampled colour with the one sampled just before it, and that
/// "previous colour" carries over from pixel to pixel in scan order (reset to (-1,-1,-1) at the
/// start of each band). It matters only for pixels at index 0 of their line, whose own colour is
/// not sampled; there the incoming value is found by walking back through the scan order
/// to the last valid pixel that sampled anything (at most `8 * width` pixels back).
fn incoming_prev(src: &[Px], w: usize, h: usize, x: usize, y: usize, pass: &Pass) -> [f32; 3] {
    let none = [-1.0f32; 3];
    if pass.horizontal {
        // Pixel (0, y): scan order is rows top to bottom inside the band.
        let idx = y * w;
        let start = band_start(y, h) * w;
        let floor = idx.saturating_sub(8 * w).max(start);
        for j in (floor..idx).rev() {
            if valid(&src[j]) {
                let xj = j % w;
                if let Some(c) = last_sample(src, j - xj, 1, xj, w, pass) {
                    return c;
                }
            }
        }
    } else {
        // Pixel (x, 0): scan order is x inside row 0, within the column band.
        for xj in (band_start(x, w)..x).rev() {
            if valid(&src[xj]) {
                if let Some(c) = last_sample(src, xj, w, 0, h, pass) {
                    return c;
                }
            }
        }
    }
    none
}

/// The legacy window. Faithful to the original, including two quirks:
///
/// * A position at index 0 of the line is never sampled (not even as the centre of pixel 0),
///   because the original skips positions `<= 0`.
/// * If every sampled colour equals the previous one (carried over from the previous pixel, see
///   [`incoming_prev`]), or nothing was sampled at all, the pixel is copied instead of averaged.
fn legacy_pixel(src: &[Px], w: usize, h: usize, idx: usize, pass: &Pass) -> Px {
    let centre = src[idx];
    if !valid(&centre) {
        return centre;
    }
    let (x, y) = (idx % w, idx / w);
    let (len, step, t) = if pass.horizontal { (w, 1, x) } else { (h, w, y) };
    let base = idx - t * step;
    // For t >= 1 the centre is the first sample, so any carried value gives the same picture
    // (an all-equal window averages to the centre colour); only t == 0 needs the real one.
    let mut prev = if t == 0 { incoming_prev(src, w, h, x, y, pass) } else { [-1.0f32; 3] };
    let mut acc = Acc::default();
    let mut same = true;
    legacy_window(src, base, step, t, len, pass, |p, wt| {
        acc.add(p, wt);
        if !(p[0] == prev[0] && p[1] == prev[1] && p[2] == prev[2]) {
            same = false;
        }
        prev = [p[0], p[1], p[2]];
    });
    if same {
        return centre;
    }
    let inv = if acc.wsum == 0.0 { 1.0 } else { 1.0 / acc.wsum };
    [acc.rgb[0] * inv, acc.rgb[1] * inv, acc.rgb[2] * inv, centre[3]]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{Params, build};

    fn params(legacy: bool) -> Params {
        Params { amount: 6.0, smoothness: 100.0, repeat: 2, horizontal_first: true, legacy }
    }

    fn run_plan(px: &mut [Px], w: usize, h: usize, p: &Params) {
        let plan = build(p, 1.0, w.max(h) as u32);
        assert!(!plan.passes.is_empty());
        run(px, w, h, &plan).expect("run");
    }

    #[test]
    fn constant_opaque_image_is_unchanged() {
        for legacy in [false, true] {
            let mut px = vec![[0.3, 0.5, 0.7, 1.0]; 20 * 12];
            run_plan(&mut px, 20, 12, &params(legacy));
            for p in &px {
                for c in 0..3 {
                    assert!((p[c] - [0.3, 0.5, 0.7][c]).abs() < 1e-5, "legacy={legacy}: {p:?}");
                }
                assert_eq!(p[3], 1.0);
            }
        }
    }

    #[test]
    fn alpha_and_transparent_pixels_are_never_touched() {
        let (w, h) = (16, 8);
        let mut px: Vec<Px> = (0..w * h)
            .map(|i| if i % 5 == 0 { [0.9, 0.1, 0.4, 0.0] } else { [(i % 7) as f32 / 7.0, 0.2, 0.6, 0.25 + (i % 3) as f32 * 0.25] })
            .collect();
        let before = px.clone();
        run_plan(&mut px, w, h, &params(false));
        for (a, b) in before.iter().zip(&px) {
            assert_eq!(a[3], b[3]);
            if a[3] == 0.0 {
                assert_eq!(a, b);
            }
        }
    }

    #[test]
    fn colour_does_not_cross_a_transparent_pixel() {
        let w = 21;
        let mut px = vec![[1.0, 0.0, 0.0, 1.0]; w];
        for p in px.iter_mut().skip(11) {
            *p = [0.0, 0.0, 1.0, 1.0];
        }
        px[10] = [0.0, 0.0, 0.0, 0.0]; // the gap
        run_plan(&mut px, w, 1, &params(false));
        for p in &px[..10] {
            assert!((p[0] - 1.0).abs() < 1e-5 && p[2].abs() < 1e-5, "{p:?}");
        }
        for p in &px[11..] {
            assert!((p[2] - 1.0).abs() < 1e-5 && p[0].abs() < 1e-5, "{p:?}");
        }
    }

    #[test]
    fn a_step_edge_blurs_symmetrically() {
        let w = 128;
        let mut px: Vec<Px> = (0..w).map(|x| if x < 64 { [0.0, 0.0, 0.0, 1.0] } else { [1.0, 1.0, 1.0, 1.0] }).collect();
        run_plan(&mut px, w, 1, &Params { amount: 9.0, repeat: 1, ..params(false) });
        assert!(px[40][0] < 1e-4 && px[90][0] > 1.0 - 1e-4);
        for j in 0..8 {
            let s = px[63 - j][0] + px[64 + j][0];
            assert!((s - 1.0).abs() < 1e-4, "j={j}: {s}");
        }
        assert!(px[63][0] > 0.0 && px[64][0] < 1.0);
        // monotone through the edge
        assert!(px[56..72].windows(2).all(|p| p[1][0] >= p[0][0]));
    }

    #[test]
    fn vertical_pass_blurs_columns() {
        let (w, h) = (4, 64);
        let mut px: Vec<Px> = (0..w * h).map(|i| if i / w < 32 { [0.0, 0.0, 0.0, 1.0] } else { [1.0, 1.0, 1.0, 1.0] }).collect();
        run_plan(&mut px, w, h, &Params { amount: 9.0, repeat: 1, ..params(false) });
        for x in 0..w {
            assert!(px[31 * w + x][0] > 0.0 && px[32 * w + x][0] < 1.0);
            let s = px[31 * w + x][0] + px[32 * w + x][0];
            assert!((s - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn direction_order_only_matters_through_masking() {
        let (w, h) = (24, 24);
        let src: Vec<Px> = (0..w * h).map(|i| [(i % 11) as f32 / 11.0, (i % 5) as f32 / 5.0, 0.5, 1.0]).collect();
        let (mut a, mut b) = (src.clone(), src);
        run_plan(&mut a, w, h, &Params { horizontal_first: true, ..params(false) });
        run_plan(&mut b, w, h, &Params { horizontal_first: false, ..params(false) });
        for (p, q) in a.iter().zip(&b) {
            for c in 0..3 {
                assert!((p[c] - q[c]).abs() < 2e-3, "{p:?} {q:?}");
            }
        }
    }

    #[test]
    fn legacy_never_samples_index_zero_of_a_line() {
        // One bright pixel at x = 0. The default mode spreads it to its neighbour; legacy
        // skips position 0, so pixel 1 sees only dark pixels.
        let w = 16;
        let mut def: Vec<Px> = vec![[0.0, 0.0, 0.0, 1.0]; w];
        def[0] = [1.0, 1.0, 1.0, 1.0];
        let mut leg = def.clone();
        let p = Params { amount: 3.0, repeat: 1, ..params(false) };
        run_plan(&mut def, w, 1, &p);
        run_plan(&mut leg, w, 1, &Params { legacy: true, ..p });
        assert!(def[1][0] > 0.01, "default mode should leak: {}", def[1][0]);
        assert_eq!(leg[1][0], 0.0);
    }

    #[test]
    fn legacy_pixel_zero_with_nothing_to_sample_is_copied() {
        // Pixel 0 whose only neighbour is transparent has no samples: copied as is.
        let mut px = vec![[0.4, 0.5, 0.6, 1.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
        let before = px.clone();
        let p = Params { amount: 2.0, repeat: 1, legacy: true, ..params(true) };
        run_plan(&mut px, 3, 1, &p);
        assert_eq!(px[0], before[0]);
    }

    #[test]
    fn wrong_buffer_size_is_an_error_not_a_panic() {
        let plan = build(&params(false), 1.0, 8);
        let mut px = vec![[0.0; 4]; 5];
        assert!(run(&mut px, 3, 3, &plan).is_err());
    }

    #[test]
    fn one_pixel_images_and_huge_radii_are_fine() {
        let mut px = vec![[0.2, 0.3, 0.4, 1.0]];
        let plan = build(&Params { amount: 1.0e6, ..params(false) }, 1.0, 1);
        run(&mut px, 1, 1, &plan).expect("run");
        assert!((px[0][0] - 0.2).abs() < 1e-5);
    }

    /// The original's scan, written the obvious way: one pixel after another with a running
    /// "previous colour" (reset at the start of each of six bands).
    fn sequential_legacy_pass(src: &[Px], w: usize, h: usize, pass: &Pass) -> Vec<Px> {
        let mut dst = src.to_vec();
        let (len, step) = if pass.horizontal { (w, 1) } else { (h, w) };
        let n_axis = if pass.horizontal { h } else { w };
        for band in 0..6 {
            let n6 = n_axis / 6;
            let (b0, b1) = (band * n6, if band == 5 { n_axis } else { (band + 1) * n6 });
            let mut prev = [-1.0f32; 3];
            let cells: Vec<(usize, usize)> = if pass.horizontal {
                (b0..b1).flat_map(|y| (0..w).map(move |x| (x, y))).collect()
            } else {
                (0..h).flat_map(|y| (b0..b1).map(move |x| (x, y))).collect()
            };
            for (x, y) in cells {
                let idx = y * w + x;
                let centre = src[idx];
                if !valid(&centre) {
                    continue;
                }
                let t = if pass.horizontal { x } else { y };
                let base = idx - t * step;
                let mut acc = Acc::default();
                let mut same = true;
                legacy_window(src, base, step, t, len, pass, |p, wt| {
                    acc.add(p, wt);
                    if !(p[0] == prev[0] && p[1] == prev[1] && p[2] == prev[2]) {
                        same = false;
                    }
                    prev = [p[0], p[1], p[2]];
                });
                dst[idx] = if same {
                    centre
                } else {
                    let inv = if acc.wsum == 0.0 { 1.0 } else { 1.0 / acc.wsum };
                    [acc.rgb[0] * inv, acc.rgb[1] * inv, acc.rgb[2] * inv, centre[3]]
                };
            }
        }
        dst
    }

    #[test]
    fn legacy_walk_back_equals_the_sequential_scan() {
        let mut seed = 0x1234_5678_9ABC_DEF1u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32
        };
        let mut checked_t0 = 0;
        for &(w, h) in &[(1usize, 1usize), (3, 2), (7, 5), (13, 6), (24, 24), (31, 40), (50, 13)] {
            for round in 0..6 {
                // Mostly flat colours, some holes, so the "same colour" rule fires often.
                let mut src: Vec<Px> = Vec::with_capacity(w * h);
                for _ in 0..w * h {
                    let r = rnd();
                    let hole = if round % 2 == 0 { 0.08 } else { 0.4 };
                    src.push(if r < hole { [0.0; 4] } else if r < 0.8 { [0.5, 0.25, 0.75, 1.0] } else { [rnd(), rnd(), rnd(), 1.0] });
                }
                for horizontal in [true, false] {
                    for radius in [1u32, 2, 5] {
                        let kernel: Vec<f32> = (0..=radius).map(|k| 1.0 / (1.0 + k as f32)).collect();
                        let pass = Pass { horizontal, radius, kernel };
                        let want = sequential_legacy_pass(&src, w, h, &pass);
                        let mut got = vec![[0.0; 4]; w * h];
                        one_pass(&src, &mut got, w, h, &pass, true);
                        for i in 0..w * h {
                            for c in 0..4 {
                                assert!((got[i][c] - want[i][c]).abs() < 1e-5, "{w}x{h} horiz={horizontal} r={radius} px {i}: {:?} vs {:?}", got[i], want[i]);
                            }
                            if valid(&src[i]) && (if horizontal { i % w == 0 } else { i < w }) {
                                checked_t0 += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(checked_t0 > 100);
    }
}
