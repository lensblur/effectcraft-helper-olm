//! "OLM Anti Anti Alias": CPU reference. It defines the behaviour the GPU shader (`aaa.wgsl`)
//! must match, and it is the fallback when no GPU is usable.
//!
//! What the original does (it has the same code for 8, 16 and 32 bit; EffectCraft always hands over float, so one path is enough):
//!
//! 1. The palette is the first *Number of Colors* colours of the list, plus, when *Use automatic
//!    colors* is on, every colour that fills a whole 3×3 block of opaque pixels and is not already
//!    in the palette (scan order: rows top to bottom, left to right; at most 9999 colours).
//!    With no colours, or a single black colour, the layer is copied unchanged.
//! 2. Pass A: a pixel that is (within 1e-4 on every channel, alpha included) a palette colour
//!    becomes exactly that colour and is *labelled* with its palette index. Other pixels with
//!    alpha ≠ 0 are painted opaque black for now; alpha 0 is copied.
//! 3. Pass B: an unlabelled pixel whose alpha is exactly 1 is an anti-aliased edge pixel. Looking
//!    at the window of radius 1 (then 2) around it, the palette colours found there are the
//!    candidates (labelled neighbours give their label; any other neighbour gives the palette
//!    colour nearest to its own colour, if that is closer than 1). The pixel is modelled as a
//!    blend of two palette colours; the best-fitting pair wins and the pixel takes the nearer
//!    colour of the pair. Pixels nobody explains keep their own colour.
//! 4. Pass C: pixels with alpha ≠ 1 that are still unlabelled: alpha ≤ 0.5 becomes transparent
//!    white (alpha 0, colour 1 1 1); alpha > 0.5 takes the palette colour nearest to it among the
//!    labels in the window of radius 1..4 (the first radius that has any), or keeps its colour.
//!
//! Pixels are premultiplied RGBA `f32` (`[r, g, b, a]`); the original stores them as ARGB.

pub type Px = [f32; 4];

/// Most colours automatic detection may collect (the original's limit).
pub const MAX_AUTO: usize = 9999;
/// Palette match tolerance of pass A.
pub const EPS_MATCH: f32 = 1.0e-4;
/// Tolerance when automatic detection decides a colour is already in the palette.
pub const EPS_AUTO: f32 = 2.0e-4;
/// Added to colour distances (so they are never zero).
pub const DIST_EPS: f32 = 1.0e-4;
/// Start value of every "best so far" search.
pub const BEST_INIT: f32 = 99999.9;

/// The effect's parameters.
#[derive(Clone, Debug, Default)]
pub struct Params {
    /// *Use automatic colors*.
    pub auto: bool,
    /// The first *Number of Colors* colours of the list (RGB, 0–1).
    pub colors: Vec<[f32; 3]>,
}

fn dist2(a: &Px, b: &Px) -> f32 {
    let (dr, dg, db) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    (dr * dr + dg * dg) + db * db
}

fn dist(a: &Px, b: &Px) -> f32 {
    dist2(a, b).max(0.0).sqrt() + DIST_EPS
}

/// Makes the colours of 8-bit pictures bit-identical to what After Effects feeds its plug-ins.
///
/// After Effects turns an 8-bit value `v` into float as `v * (1/255)` (a multiplication by the rounded reciprocal), the
/// host here as `v / 255`; the two differ in the last bit for many `v`. The effect compares distances between colours that
/// are made of such values, and an 8-bit picture is full of exact ties (two palette colours at the same integer distance);
/// the last bit decides them, so a different bit gives a different, equally good colour (4521 of 3.2 million pixels on the
/// test picture, 0 after this step). Only opaque pixels whose channels lie within 2e-4 of a multiple of 1/255 are touched
/// (the change is one ulp); anything that does not come from an 8-bit picture is left alone.
pub fn snap_8bit(pixels: &mut [Px]) {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(16);
    let per = pixels.len().div_ceil(threads).max(4096);
    std::thread::scope(|sc| {
        for part in pixels.chunks_mut(per) {
            sc.spawn(move || snap_part(part));
        }
    });
}

fn snap_part(pixels: &mut [Px]) {
    const INV: f32 = 1.0 / 255.0;
    for p in pixels.iter_mut() {
        if p[3] != 1.0 {
            continue;
        }
        for c in &mut p[..3] {
            let v = *c * 255.0;
            // `as u32` truncates and saturates (negative and NaN give 0), so +0.5 is a round for 0 <= v <= 255
            let k = (v + 0.5) as u32 as f32;
            if k <= 255.0 && (v - k).abs() < 2.0e-4 {
                *c = k * INV;
            }
        }
    }
}

/// The palette for `pixels`: the user colours, then (if `params.auto`) the automatic ones.
pub fn build_palette(pixels: &[Px], w: usize, h: usize, params: &Params) -> Vec<Px> {
    let mut pal: Vec<Px> = params.colors.iter().map(|c| [c[0], c[1], c[2], 1.0]).collect();
    if params.auto && pixels.len() == w * h {
        collect_auto(pixels, w, h, &mut pal);
    }
    pal
}

fn collect_auto(pixels: &[Px], w: usize, h: usize, pal: &mut Vec<Px>) {
    if w < 3 || h < 3 {
        return; // no pixel has a whole 3×3 block inside the frame
    }
    if pal.len() >= MAX_AUTO {
        return;
    }
    // Candidates (opaque pixels inside a solid 3×3 block) are found in parallel, band by band, then merged in scan order,
    // which gives exactly the palette of the sequential scan: a repeat of an earlier candidate is known whenever that one was
    // added or rejected, so dropping exact repeats changes nothing.
    let rows = h - 2;
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(16).min(rows).max(1);
    let per = rows.div_ceil(threads);
    let bands: Vec<Vec<Px>> = std::thread::scope(|sc| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let (y0, y1) = (1 + t * per, (1 + (t + 1) * per).min(h - 1));
                sc.spawn(move || {
                    let mut seen: std::collections::HashSet<[u32; 4]> = std::collections::HashSet::new();
                    let mut out: Vec<Px> = Vec::new();
                    for y in y0..y1 {
                        let (up, mid, down) = (&pixels[(y - 1) * w..y * w], &pixels[y * w..(y + 1) * w], &pixels[(y + 1) * w..(y + 2) * w]);
                        for x in 1..w - 1 {
                            let p = mid[x];
                            if p[3] != 1.0 || mid[x - 1] != p || mid[x + 1] != p {
                                continue;
                            }
                            if up[x - 1] != p || up[x] != p || up[x + 1] != p || down[x - 1] != p || down[x] != p || down[x + 1] != p {
                                continue;
                            }
                            if p.iter().any(|v| v.is_nan()) {
                                continue;
                            }
                            if seen.insert([p[0].to_bits(), p[1].to_bits(), p[2].to_bits(), p[3].to_bits()]) {
                                out.push(p);
                            }
                        }
                    }
                    out
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or_default()).collect()
    });
    for p in bands.iter().flatten() {
        if pal.len() >= MAX_AUTO {
            return;
        }
        let known = pal.iter().any(|q| (0..4).all(|c| !((p[c] - q[c]).abs() > EPS_AUTO)));
        if !known {
            pal.push(*p);
        }
    }
}

/// Index of the palette colour nearest to `q` (RGB), first one on ties.
fn nearest(pal: &[Px], q: &Px) -> Option<usize> {
    let mut best = BEST_INIT;
    let mut idx = None;
    for (i, c) in pal.iter().enumerate() {
        let d = dist2(c, q);
        if best > d {
            best = d;
            idx = Some(i);
        }
    }
    idx
}

fn clamp01(v: f32) -> f32 {
    if 0.0 > v {
        0.0
    } else if 1.0 < v {
        1.0
    } else {
        v
    }
}

/// How well `p` is explained as a blend of `c1` and `c2`: `(score, d1, d2)` with `d1`, `d2` the
/// distances to the two colours. `None` when the two colours are identical.
fn pair_score(p: &Px, c1: &Px, c2: &Px) -> Option<(f32, f32, f32)> {
    let d1 = dist(p, c1);
    let d2 = dist(p, c2);
    let d = [c2[0] - c1[0], c2[1] - c1[1], c2[2] - c1[2]];
    let l = (d[0] * d[0] + d[1] * d[1]) + d[2] * d[2];
    if l == 0.0 {
        return None;
    }
    let t = (((p[1] - c1[1]) * d[1] + (p[0] - c1[0]) * d[0]) + (p[2] - c1[2]) * d[2]) / l;
    if t >= 1.0 {
        return Some((d2, d1, d2));
    }
    if t <= 0.0 {
        return Some((d1, d1, d2));
    }
    // 0 < t < 1: the two end colours that would blend to exactly `p`, shifted by the residual.
    let b = [clamp01(p[0] - d[0] * t), clamp01(p[1] - d[1] * t), clamp01(p[2] - d[2] * t)];
    let s = 1.0 - t;
    let a = [clamp01((p[0] - s * b[0]) / t), clamp01((p[1] - s * b[1]) / t), clamp01((p[2] - s * b[2]) / t)];
    let e1 = (((b[0] - c1[0]) * (b[0] - c1[0]) + (b[1] - c1[1]) * (b[1] - c1[1])) + (b[2] - c1[2]) * (b[2] - c1[2])).max(0.0).sqrt() + DIST_EPS;
    let e2 = (((a[0] - c2[0]) * (a[0] - c2[0]) + (a[1] - c2[1]) * (a[1] - c2[1])) + (a[2] - c2[2]) * (a[2] - c2[2])).max(0.0).sqrt() + DIST_EPS;
    Some((e1 + e2, d1, d2))
}

/// Best pair among the ascending candidate list; the nearer colour of the best pair.
fn best_of_candidates(pal: &[Px], cands: &[usize], p: &Px) -> Option<usize> {
    let mut best = BEST_INIT;
    let mut first = None;
    for (a, &i) in cands.iter().enumerate() {
        for &j in &cands[a + 1..] {
            if let Some((score, d1, d2)) = pair_score(p, &pal[i], &pal[j]) {
                if best > score {
                    best = score;
                    first = Some(if !(d2 > d1) { j } else { i });
                }
            }
        }
    }
    first
}

/// One candidate: pair it with every other palette colour.
fn best_with_partner(pal: &[Px], i: usize, p: &Px) -> Option<usize> {
    let mut best = BEST_INIT;
    let mut first = None;
    for e in 0..pal.len() {
        if e == i {
            continue;
        }
        if let Some((score, d1, d2)) = pair_score(p, &pal[i], &pal[e]) {
            if best > score {
                best = score;
                first = Some(if !(d2 > d1) { e } else { i });
            }
        }
    }
    first
}

fn push_unique(v: &mut Vec<usize>, i: usize) {
    if !v.contains(&i) {
        v.push(i);
    }
}

/// Pass B search for the pixel at (x, y) with window radius `r`.
fn search_b(input: &[Px], lab1: &[i32], pal: &[Px], w: usize, h: usize, x: usize, y: usize, r: i64) -> Option<usize> {
    let p = &input[y * w + x];
    let mut cands: Vec<usize> = Vec::new();
    for dy in -r..=r {
        for dx in -r..=r {
            let (yy, xx) = (y as i64 + dy, x as i64 + dx);
            if yy < 0 || xx < 0 || yy >= h as i64 || xx >= w as i64 {
                continue;
            }
            let at = yy as usize * w + xx as usize;
            if lab1[at] >= 0 {
                push_unique(&mut cands, lab1[at] as usize);
            } else if let Some(i) = nearest(pal, &input[at]) {
                if 1.0 > dist(p, &pal[i]) {
                    push_unique(&mut cands, i);
                }
            }
        }
    }
    cands.sort_unstable();
    match cands.len() {
        0 => None,
        1 => best_with_partner(pal, cands[0], p),
        _ => best_of_candidates(pal, &cands, p),
    }
}

/// Pass C: the palette colour nearest to `p` among the labels of the window of radius 1..=4.
fn search_c(lab2: &[i32], pal: &[Px], w: usize, h: usize, x: usize, y: usize, p: &Px) -> Result<Option<usize>, ()> {
    for r in 1..=4i64 {
        let mut found = false;
        let mut cands: Vec<usize> = Vec::new();
        for dy in -r..=r {
            for dx in -r..=r {
                let (yy, xx) = (y as i64 + dy, x as i64 + dx);
                if yy < 0 || xx < 0 || yy >= h as i64 || xx >= w as i64 {
                    continue;
                }
                let l = lab2[yy as usize * w + xx as usize];
                if l >= 0 {
                    found = true;
                    push_unique(&mut cands, l as usize);
                }
            }
        }
        if found {
            cands.sort_unstable();
            return Ok(nearest_of(pal, &cands, p));
        }
    }
    Err(())
}

fn nearest_of(pal: &[Px], cands: &[usize], p: &Px) -> Option<usize> {
    let mut best = BEST_INIT;
    let mut idx = None;
    for &i in cands {
        let d = dist2(&pal[i], p);
        if best > d {
            best = d;
            idx = Some(i);
        }
    }
    idx
}

/// Whether the palette makes the effect do nothing.
pub fn is_pass_through(pal: &[Px]) -> bool {
    pal.is_empty() || (pal.len() == 1 && pal[0][0] == 0.0 && pal[0][1] == 0.0 && pal[0][2] == 0.0)
}

/// Runs the effect on `pixels` (`w × h`, row 0 first) with a ready palette.
pub fn run_with_palette(pixels: &mut [Px], w: usize, h: usize, pal: &[Px]) -> Result<(), String> {
    let n = w.checked_mul(h).ok_or("image too large")?;
    if pixels.len() != n {
        return Err(format!("pixel buffer has {} pixels, expected {n}", pixels.len()));
    }
    if n == 0 || is_pass_through(pal) {
        return Ok(());
    }
    let input = pixels.to_vec();
    let mut lab1 = vec![-1i32; n];
    let mut lab2 = vec![-1i32; n];
    // Pass A.
    for i in 0..n {
        let p = input[i];
        pixels[i] = if p[3] == 0.0 {
            p
        } else {
            let hit = pal.iter().position(|q| (0..4).all(|c| !((p[c] - q[c]).abs() > EPS_MATCH)));
            match hit {
                Some(k) => {
                    lab1[i] = k as i32;
                    lab2[i] = k as i32;
                    [pal[k][0], pal[k][1], pal[k][2], 1.0]
                }
                None => [0.0, 0.0, 0.0, 1.0],
            }
        };
    }
    // Pass B.
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let p = input[i];
            if p[3] == 0.0 {
                pixels[i] = p;
            } else if lab1[i] >= 0 {
                // already final
            } else if p[3] == 1.0 {
                let found = (1..=2).find_map(|r| search_b(&input, &lab1, pal, w, h, x, y, r));
                match found {
                    Some(k) => {
                        lab2[i] = k as i32;
                        pixels[i] = [pal[k][0], pal[k][1], pal[k][2], 1.0];
                    }
                    None => pixels[i] = p,
                }
            } else {
                pixels[i] = p;
            }
        }
    }
    // Pass C.
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let p = input[i];
            if p[3] == 1.0 || lab2[i] >= 0 {
                continue;
            }
            if !(p[3] > 0.5) {
                pixels[i] = [1.0, 1.0, 1.0, 0.0];
                continue;
            }
            pixels[i] = match search_c(&lab2, pal, w, h, x, y, &p) {
                Ok(Some(k)) => [pal[k][0], pal[k][1], pal[k][2], 1.0],
                _ => p,
            };
        }
    }
    Ok(())
}

/// Builds the palette and runs the effect.
pub fn run(pixels: &mut [Px], w: usize, h: usize, params: &Params) -> Result<(), String> {
    let pal = build_palette(pixels, w, h, params);
    run_with_palette(pixels, w, h, &pal)
}

#[cfg(test)]
mod tests {
    #[test]
    fn snap_8bit_moves_only_eight_bit_values_by_one_ulp() {
        let mut v = vec![[51.0 / 255.0, 0.5, 200.0 / 255.0, 1.0], [51.0 / 255.0, 0.123_456, 1.0, 0.5], [0.0, 1.0, 1.0 / 255.0, 1.0]];
        let before = v.clone();
        super::snap_8bit(&mut v);
        assert_eq!(v[0][0], 51.0 * (1.0f32 / 255.0));
        assert!((v[0][0] - before[0][0]).abs() < 1.0e-7);
        assert_eq!(v[0][1], 0.5); // 127.5 is not a multiple of 1/255
        assert_eq!(v[1], before[1]); // alpha 0.5: untouched
        assert_eq!(v[2][0], 0.0);
        assert_eq!(v[2][3], 1.0);
    }

    use super::*;

    const RED: [f32; 3] = [1.0, 0.0, 0.0];
    const BLUE: [f32; 3] = [0.0, 0.0, 1.0];

    fn px(c: [f32; 3]) -> Px {
        [c[0], c[1], c[2], 1.0]
    }

    /// Left half red, right half blue, one column of 50/50 blend between them.
    fn two_colour_frame(w: usize, h: usize) -> Vec<Px> {
        let mut v = vec![px(RED); w * h];
        for y in 0..h {
            for x in 0..w {
                v[y * w + x] = if x < w / 2 { px(RED) } else if x == w / 2 { [0.5, 0.0, 0.5, 1.0] } else { px(BLUE) };
            }
        }
        v
    }

    #[test]
    fn no_colours_or_one_black_colour_copies() {
        let src = two_colour_frame(12, 6);
        for colors in [vec![], vec![[0.0, 0.0, 0.0]]] {
            let mut px = src.clone();
            run(&mut px, 12, 6, &Params { auto: false, colors }).expect("run");
            assert_eq!(px, src);
        }
    }

    #[test]
    fn edge_pixel_snaps_to_the_palette() {
        let (w, h) = (12, 6);
        let mut v = two_colour_frame(w, h);
        run(&mut v, w, h, &Params { auto: false, colors: vec![RED, BLUE] }).expect("run");
        for y in 0..h {
            for x in 0..w {
                let p = v[y * w + x];
                assert_eq!(p[3], 1.0);
                assert!(p[..3] == RED || p[..3] == BLUE, "({x},{y}) = {p:?}");
                if x < w / 2 {
                    assert_eq!(p[..3], RED);
                }
                if x > w / 2 {
                    assert_eq!(p[..3], BLUE);
                }
            }
        }
    }

    #[test]
    fn automatic_colours_find_the_flat_areas() {
        let (w, h) = (12, 6);
        let src = two_colour_frame(w, h);
        let pal = build_palette(&src, w, h, &Params { auto: true, colors: vec![] });
        assert_eq!(pal, vec![px(RED), px(BLUE)]);
        // The blend column is not a colour of its own, and a user colour is not added twice.
        let pal = build_palette(&src, w, h, &Params { auto: true, colors: vec![BLUE] });
        assert_eq!(pal, vec![px(BLUE), px(RED)]);
        let mut a = src.clone();
        let mut b = src;
        run(&mut a, w, h, &Params { auto: true, colors: vec![] }).expect("run");
        run(&mut b, w, h, &Params { auto: false, colors: vec![RED, BLUE] }).expect("run");
        assert_eq!(a, b);
    }

    #[test]
    fn transparent_and_half_transparent_pixels() {
        let (w, h) = (8, 4);
        let mut v = vec![px(RED); w * h];
        v[w + 1] = [0.0, 0.0, 0.0, 0.0]; // transparent: becomes transparent white
        v[w + 2] = [0.2, 0.0, 0.0, 0.3]; // alpha <= 0.5: transparent white
        v[w + 3] = [0.4, 0.0, 0.0, 0.8]; // alpha > 0.5: takes a neighbouring palette colour
        run(&mut v, w, h, &Params { auto: false, colors: vec![RED, BLUE] }).expect("run");
        assert_eq!(v[w + 1], [1.0, 1.0, 1.0, 0.0]);
        assert_eq!(v[w + 2], [1.0, 1.0, 1.0, 0.0]);
        assert_eq!(v[w + 3], [1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn unexplained_pixels_keep_their_colour() {
        // A single palette colour: the pair search has no partner, so an off-palette pixel
        // stays as it was.
        let (w, h) = (6, 3);
        let mut v = vec![px(RED); w * h];
        v[w + 2] = [0.3, 0.3, 0.3, 1.0];
        let odd = v[w + 2];
        run(&mut v, w, h, &Params { auto: false, colors: vec![RED] }).expect("run");
        assert_eq!(v[w + 2], odd);
        assert_eq!(v[0], px(RED));
    }

    #[test]
    fn blend_score_is_zero_on_the_segment() {
        let (c1, c2) = ([1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]);
        let p = [0.75, 0.0, 0.25, 1.0];
        let (score, d1, d2) = pair_score(&p, &c1, &c2).expect("score");
        assert!(score < 3.0e-4, "{score}");
        assert!(d1 < d2);
        assert!(pair_score(&p, &c1, &c1).is_none());
    }

    #[test]
    fn wrong_buffer_size_is_an_error() {
        let mut v = vec![[0.0; 4]; 5];
        assert!(run_with_palette(&mut v, 3, 3, &[px(RED)]).is_err());
    }
}
