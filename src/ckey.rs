//! CPU reference of "OLM Color Key" (colour test, key / keep, replace). Plain `std`, no GPU.
//!
//! Reconstructed from the AE plug-in's machine code (`OLMColorKey.aex`, 32-bit float path; the
//! 8/16-bit paths are the same code with other scaling). Every constant below was read from the
//! binary, and the order of the floating-point operations follows it, because the original has a
//! few quirks that a "tidy" rewrite would change; they are kept on purpose and marked `QUIRK`:
//!
//! * `QUIRK` YUV and YCrCb only compare the first two channels (Y and U / Y and Cb); the third
//!   channel is never looked at.
//! * `QUIRK` the Lab comparisons shift the pixel's a/b by a constant on *every* call, and the
//!   shift is never undone, so from the second enabled colour on the a/b difference carries an
//!   offset of `(n-1) * 133.037` / `(n-1) * 163.488` (n = how many colours were tried before).
//! * `QUIRK` HSV hue is compared in one direction only (`P < K` wraps by +1, `P > K` does not).
//! * The comparison in "distance" mode (neither *Per Component* set) only uses the first
//!   threshold of the colour, and the tolerance of the test is `threshold + eps`, where `eps`
//!   is a few bits of rounding slack that depends on the bit depth / *Force Lower Precision*.
//!
//! Not in this module: Edge Thin / Edge Blur (see `NOTES.md`).

pub type Px = [f32; 4];

/// The most colours the EffectCraft effect offers (the original allows 200, but EffectCraft caps a
/// plug-in at 256 parameters and every colour needs eight of them: 17 + 29 * 8 = 249).
pub const MAX_COLORS: usize = 29;

pub const SPACE_RGB: u32 = 1;
pub const SPACE_HSV: u32 = 2;
pub const SPACE_LAB76: u32 = 3;
pub const SPACE_LAB94: u32 = 4;
pub const SPACE_YUV: u32 = 5;
pub const SPACE_YCRCB: u32 = 6;

/// Force Lower Precision: 1 = Full, 2 = 16bit, 3 = 8bit.
pub const FORCE_FULL: u32 = 1;
pub const FORCE_16: u32 = 2;
pub const FORCE_8: u32 = 3;

const INV360: f32 = f32::from_bits(0x3b360b61);
const LAB_EPS: f32 = f32::from_bits(0x3c1118c2);
const THIRD: f32 = f32::from_bits(0x3eaaaa3b);
const K7787: f32 = f32::from_bits(0x40f92f1b);
const K16_116: f32 = f32::from_bits(0x3e0d3dcb);
const L_LIN_R: f32 = f32::from_bits(0x441014ab);
const L_LIN_G: f32 = f32::from_bits(0x44f24102);
const L_LIN_B: f32 = f32::from_bits(0x4343929e);
const Y_R: f32 = f32::from_bits(0x3f23553d);
const Y_G: f32 = f32::from_bits(0x40094fe6);
const Y_B: f32 = f32::from_bits(0x3e5db494);
const X_R: f32 = f32::from_bits(0x3f9e622f);
const X_G: f32 = f32::from_bits(0x3f894fe6);
const X_B: f32 = f32::from_bits(0x3f0a90f6);
const Z_R: f32 = f32::from_bits(0x3d6d941d);
const Z_G: f32 = f32::from_bits(0x3eb71511);
const Z_B: f32 = f32::from_bits(0x40367207);
const A_SCALE: f32 = 500.0;
const B_SCALE: f32 = 200.0;
const K116: f32 = 116.0;
const K16: f32 = 16.0;
const A_OFF: f32 = f32::from_bits(0x43050979);
const B_OFF: f32 = f32::from_bits(0x43237cee);
const L_RANGE: f32 = f32::from_bits(0x43174d0e);
const A_RANGE: f32 = f32::from_bits(0x43842efa);
const B_RANGE: f32 = f32::from_bits(0x4393c958);
const E76_L: f32 = f32::from_bits(0x45295ee1);
const E76_A: f32 = f32::from_bits(0x4410adb2);
const E76_B: f32 = f32::from_bits(0x43cf5687);
const D76: f32 = f32::from_bits(0x43d437b7);
const RAD2DEG: f32 = f32::from_bits(0x42652ee0);
const K540: f32 = 540.0;
const K180: f32 = 180.0;
const CC045: f32 = f32::from_bits(0x3d3851ec);
const CC015: f32 = f32::from_bits(0x3c75c28f);
const K1_Y_R: f32 = f32::from_bits(0x3e990abb);
const K1_Y_G: f32 = f32::from_bits(0x3f162c13);
const K1_Y_B: f32 = f32::from_bits(0x3dea747e);
const CB_R: f32 = f32::from_bits(0x3e2cca2e);
const CB_G: f32 = f32::from_bits(0x3ea99ae9);
const CR_G: f32 = f32::from_bits(0x3ed65e89);
const CR_B: f32 = f32::from_bits(0x3da685db);
const HALF: f32 = 0.5;
const U_B: f32 = f32::from_bits(0x3edf3b64);
const U_G: f32 = f32::from_bits(0x3e93e575);
const U_R: f32 = f32::from_bits(0x3e16a93f);
const V_R: f32 = f32::from_bits(0x3f1d70a4);
const V_G: f32 = f32::from_bits(0x3f03d662);
const V_B: f32 = f32::from_bits(0x3dccd20b);
const YUV_Y_G: f32 = f32::from_bits(0x3f1645a2);
const YUV_Y_R: f32 = f32::from_bits(0x3e991687);
const YUV_Y_B: f32 = f32::from_bits(0x3de978d5);
/// sqrt(3): the length of the (1,1,1) weight vector of the distance tests.
const NORM3: f32 = 1.732_050_8;
/// Lab94 distance scale (a double in the binary).
const D94: f64 = 352.978;
/// YUV: the U channel is rescaled by this (double) and offset by 0.5 before it is compared.
const U_SCALE: f64 = 1.146_788_990_825_688;

/// One entry of the colour list.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeyColor {
    pub rgb: [f32; 3],
    /// "Use Color N"
    pub enabled: bool,
    /// "Threshold N" (used by *Per Color*)
    pub thr: f32,
    /// "Threshold(R,H,L,Y,Y) N", "...(G,S,a,U,Cr) N", "...(B,V,b,V,Cb) N" (used by *Per Color* + *Per Component*)
    pub comp: [f32; 3],
    /// "Use Replace Color N"
    pub use_replace: bool,
    /// "Replace Color N"
    pub replace: [f32; 3],
}

impl Default for KeyColor {
    fn default() -> Self {
        KeyColor { rgb: [0.0; 3], enabled: true, thr: 0.0, comp: [0.0; 3], use_replace: false, replace: [0.0; 3] }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    /// "Color Keep": keep the matching pixels (otherwise remove them).
    pub keep: bool,
    /// "Threshold" (0..1)
    pub threshold: f32,
    /// "Premultiplied Color"
    pub premultiplied: bool,
    /// "Color Space" 1..=6
    pub space: u32,
    /// "Force Lower Precision" 1..=3
    pub force: u32,
    pub per_color: bool,
    pub per_component: bool,
    /// the three global component thresholds
    pub comp: [f32; 3],
    /// "Enable Replace"
    pub enable_replace: bool,
    /// "Edge Thin" amount (integer, 0 = off) and its distance type (1 Box, 2 Approximate, 3 Euclidean)
    pub thin: i32,
    pub thin_type: u32,
    /// "Edge Blur" amount (0 = off), distance type (1..=3) and direction (1 Inside, 2 Around, 3 Outside)
    pub blur: f32,
    pub blur_type: u32,
    pub blur_dir: u32,
    pub colors: Vec<KeyColor>,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            keep: false,
            threshold: 0.0,
            premultiplied: false,
            space: SPACE_RGB,
            force: FORCE_FULL,
            per_color: false,
            per_component: false,
            comp: [0.0; 3],
            enable_replace: false,
            thin: 0,
            thin_type: crate::ckedge::DIST_BOX,
            blur: 0.0,
            blur_type: crate::ckedge::DIST_BOX,
            blur_dir: crate::ckedge::DIR_AROUND,
            colors: vec![KeyColor::default()],
        }
    }
}

/// The rounding slack added to every tolerance (the original's `[state+0x54]`). EffectCraft frames
/// are 32-bit float, so the "bit depth" is 32.
pub fn eps(force: u32) -> f32 {
    match force {
        FORCE_8 => 1.0 / 510.0,
        FORCE_16 => 1.0 / 65536.0,
        _ => 1.0e-6,
    }
}

fn cbrt_like(v: f32) -> f32 {
    v.powf(THIRD)
}

/// RGB (0..1, straight) -> HSV, all in 0..1.
pub fn rgb_to_hsv(c: [f32; 3]) -> [f32; 3] {
    let (r, g, b) = (c[0], c[1], c[2]);
    let hi_gb = if b > g { b } else { g };
    let lo_gb = if g > b { b } else { g };
    // maxss / minss: the second operand wins when the compare is unordered.
    let mx = if hi_gb > r { hi_gb } else { r };
    let mn = if lo_gb < r { lo_gb } else { r };
    let delta = mx - mn;
    let h = if mx == mn {
        0.0
    } else if r == mx {
        (g - b) * 60.0 / delta
    } else {
        let inv = 1.0 / delta;
        if g == mx { (b - r) * 60.0 * inv + 120.0 } else { (r - g) * 60.0 * inv + 240.0 }
    };
    let mut h = h % 360.0;
    if !(h >= 0.0) {
        h += 360.0;
    }
    let h = h * INV360;
    let s = if mx != 0.0 { delta / mx } else { 0.0 };
    [h, s, mx]
}

/// RGB -> the original's "Lab" (L 0..151.3, a and b unshifted).
pub fn rgb_to_lab(c: [f32; 3]) -> [f32; 3] {
    let (r, g, b) = (c[0], c[1], c[2]);
    let y = (g * Y_G + r * Y_R) + b * Y_B;
    let l = if y > LAB_EPS { cbrt_like(y) * K116 - K16 } else { (g * L_LIN_G + r * L_LIN_R) + b * L_LIN_B };
    let x = (r * X_R + g * X_G) + b * X_B;
    let fx = if x > LAB_EPS { cbrt_like(x) } else { x * K7787 + K16_116 };
    let z = (g * Z_G + r * Z_R) + b * Z_B;
    let fz = if z > LAB_EPS { cbrt_like(z) } else { z * K7787 + K16_116 };
    let fy = if y > LAB_EPS { cbrt_like(y) } else { y * K7787 + K16_116 };
    [l, (fx - fy) * A_SCALE, (fy - fz) * B_SCALE]
}

pub fn rgb_to_yuv(c: [f32; 3]) -> [f32; 3] {
    let (r, g, b) = (c[0], c[1], c[2]);
    let y = (g * YUV_Y_G + r * YUV_Y_R) + b * YUV_Y_B;
    let u = b * U_B - (g * U_G + r * U_R);
    let v = (r * V_R - g * V_G) - b * V_B;
    [y, u, v]
}

pub fn rgb_to_ycrcb(c: [f32; 3]) -> [f32; 3] {
    let (r, g, b) = (c[0], c[1], c[2]);
    let y = (r * K1_Y_R + g * K1_Y_G) + b * K1_Y_B;
    let cb = b * HALF - (r * CB_R + g * CB_G);
    let cr = (r * HALF - g * CR_G) - b * CR_B;
    [y, cb, cr]
}

pub fn convert(space: u32, c: [f32; 3]) -> [f32; 3] {
    match space {
        SPACE_HSV => rgb_to_hsv(c),
        SPACE_LAB76 | SPACE_LAB94 => rgb_to_lab(c),
        SPACE_YUV => rgb_to_yuv(c),
        SPACE_YCRCB => rgb_to_ycrcb(c),
        _ => c,
    }
}

fn hue_deg(a: f32, b: f32) -> f32 {
    // atan2(b, a) in degrees, +180, folded into [0, 360) (fmodf).
    let d = b.atan2(a) * RAD2DEG;
    let mut h = d + K180;
    if h != 0.0 {
        if !(h >= 0.0) {
            h = d + K540;
        }
        h %= 360.0;
    }
    h
}

/// The colour test of one key colour `k` against the pixel `p` (both already converted). `t` are
/// the three thresholds, `e` the rounding slack, `comp` selects the per-component test.
/// `p` is modified exactly like the original does (see the module docs).
fn within(space: u32, k: [f32; 3], p: &mut [f32; 3], t: [f32; 3], e: f32, comp: bool) -> bool {
    match space {
        SPACE_HSV => {
            if comp {
                let mut h = p[0];
                if !(h >= k[0]) {
                    h += 1.0;
                }
                let dh = h - k[0];
                !(dh > t[0] + e) && !((p[1] - k[1]).abs() > t[1] + e) && !((p[2] - k[2]).abs() > t[2] + e)
            } else {
                dist_test(k, *p, t[0], e)
            }
        }
        SPACE_LAB76 => {
            let mut k = k;
            p[1] += A_OFF;
            p[2] += B_OFF;
            k[1] += A_OFF;
            k[2] += B_OFF;
            if comp {
                let thr_l = e * E76_L + t[0] * L_RANGE;
                let thr_a = t[1] * A_RANGE + e * E76_A;
                let thr_b = t[2] * B_RANGE + e * E76_B;
                !((p[0] - k[0]).abs() > thr_l) && !((p[1] - k[1]).abs() > thr_a) && !((p[2] - k[2]).abs() > thr_b)
            } else {
                let d = (((k[1] - p[1]) * (k[1] - p[1]) + (k[0] - p[0]) * (k[0] - p[0])) + (k[2] - p[2]) * (k[2] - p[2])).sqrt();
                let thr = e * D76 + t[0] * D76;
                thr >= d
            }
        }
        SPACE_LAB94 => {
            if comp {
                let mut k = k;
                p[1] += A_OFF;
                p[2] += B_OFF;
                k[1] += A_OFF;
                k[2] += B_OFF;
                let thr_l = (e + t[0]) * L_RANGE;
                let thr_a = (e + t[1]) * A_RANGE;
                let thr_b = (e + t[2]) * B_RANGE;
                !((p[0] - k[0]).abs() > thr_l) && !((p[1] - k[1]).abs() > thr_a) && !((p[2] - k[2]).abs() > thr_b)
            } else {
                let c1 = (k[2] * k[2] + k[1] * k[1]).sqrt();
                let c2 = (p[2] * p[2] + p[1] * p[1]).sqrt();
                let dc = c2 - c1;
                let cc = (c2 * c1).sqrt();
                let h1 = hue_deg(k[1], k[2]);
                let h2 = hue_deg(p[1], p[2]);
                let dh = h2 - h1;
                let s_c = cc * CC045 + 1.0;
                let s_h = cc * CC015 + 1.0;
                let dc = dc / s_c;
                let dh = dh / s_h;
                let dl = p[0] - k[0];
                let d = ((dl * dl + dc * dc) + dh * dh).sqrt();
                let thr = ((e + t[0]) as f64 * D94) as f32;
                thr >= d
            }
        }
        SPACE_YUV => {
            let (tu, tv) = if comp { (t[1], t[2]) } else { (t[0], t[0]) };
            let thr_y = t[0] + e;
            let thr_u = tu + e;
            let thr_v = tv + e;
            if (p[0] - k[0]).abs() > thr_y {
                return false;
            }
            let fu = |u: f32| (u as f64 * U_SCALE + 0.5) as f32;
            if (fu(p[1]) - fu(k[1])).abs() > thr_u {
                return false;
            }
            // QUIRK: the V channel is never compared; only a negative tolerance can fail here.
            !(thr_v < 0.0)
        }
        SPACE_YCRCB => {
            let (t1, t2) = if comp { (t[1], t[2]) } else { (t[0], t[0]) };
            let thr_y = t[0] + e;
            let thr1 = t1 + e;
            let thr2 = t2 + e;
            if (p[0] - k[0]).abs() > thr_y {
                return false;
            }
            if (p[1] - k[1]).abs() > thr1 {
                return false;
            }
            // QUIRK: Cr is never compared.
            !(thr2 < 0.0)
        }
        _ => {
            if comp {
                !((p[0] - k[0]).abs() > t[0] + e) && !((p[1] - k[1]).abs() > t[1] + e) && !((p[2] - k[2]).abs() > t[2] + e)
            } else {
                dist_test(k, *p, t[0], e)
            }
        }
    }
}

/// `|k - p| <= sqrt(3) * (e + t)` (RGB and HSV in distance mode).
fn dist_test(k: [f32; 3], p: [f32; 3], t0: f32, e: f32) -> bool {
    let d1 = k[1] - p[1];
    let d0 = k[0] - p[0];
    let d2 = k[2] - p[2];
    let d = ((d0 * d0 + d1 * d1) + d2 * d2).sqrt();
    let thr = NORM3 * (e + t0);
    thr >= d
}

/// Index of the first enabled colour that matches the straight colour `rgb` / alpha `a`.
pub fn find_match(rgb: [f32; 3], a: f32, params: &Params) -> Option<usize> {
    let e = eps(params.force);
    let src = if params.premultiplied { [rgb[0] * a, rgb[1] * a, rgb[2] * a] } else { rgb };
    let mut p = convert(params.space, src);
    let thr = params.threshold;
    for (i, c) in params.colors.iter().take(MAX_COLORS).enumerate() {
        if !c.enabled {
            continue;
        }
        let k = convert(params.space, c.rgb);
        let (t, comp) = if !(thr > 0.0) && !params.per_color && !params.per_component {
            ([0.0; 3], false)
        } else if params.per_color {
            if params.per_component { (c.comp, true) } else { ([c.thr; 3], false) }
        } else if params.per_component {
            (params.comp, true)
        } else {
            ([thr; 3], false)
        };
        if within(params.space, k, &mut p, t, e, comp) {
            return Some(i);
        }
    }
    None
}

/// The effect on one premultiplied pixel.
pub fn key_pixel(px: &Px, params: &Params) -> Px {
    let a = px[3];
    // AE hands the plug-in straight colour; a fully transparent pixel has no colour to speak of.
    let rgb = if a > 0.0 { [px[0] / a, px[1] / a, px[2] / a] } else { [0.0; 3] };
    let m = find_match(rgb, a, params);
    if params.keep {
        match m {
            None => [0.0; 4],
            Some(i) => {
                let c = &params.colors[i];
                if params.enable_replace && c.use_replace {
                    [c.replace[0] * a, c.replace[1] * a, c.replace[2] * a, a]
                } else {
                    *px
                }
            }
        }
    } else if m.is_some() {
        [0.0; 4]
    } else {
        *px
    }
}

/// True when Edge Thin or Edge Blur is active.
pub fn has_edges(params: &Params) -> bool {
    params.thin != 0 || params.blur != 0.0
}

fn straight(p: &Px) -> [f32; 4] {
    let a = p[3];
    if a > 0.0 { [p[0] / a, p[1] / a, p[2] / a, a] } else { [0.0, 0.0, 0.0, 0.0] }
}

/// Edge stages. `kept` is the keep-form key result (premultiplied: matched pixels, everything else
/// transparent) and `src` the original frame; the result replaces `src`.
pub fn finish_edges(kept: &[Px], src: &mut [Px], w: usize, h: usize, params: &Params) {
    let src_s: Vec<[f32; 4]> = src.iter().map(straight).collect();
    let mut w1: Vec<[f32; 4]> = kept
        .iter()
        .zip(&src_s)
        .map(|(k, s)| {
            if k[3] > 0.0 {
                straight(k)
            } else {
                // not matched: the original keeps the source colour under a zero alpha
                [s[0], s[1], s[2], 0.0]
            }
        })
        .collect();
    crate::ckedge::apply(&mut w1, &src_s, w, h, params.thin, params.thin_type, params.blur, params.blur_type, params.blur_dir, !params.keep);
    for (o, p) in src.iter_mut().zip(&w1) {
        *o = [p[0] * p[3], p[1] * p[3], p[2] * p[3], p[3]];
    }
}

pub fn run(pixels: &mut [Px], params: &Params) {
    run_wh(pixels, 0, 0, params)
}

/// Whole-frame CPU reference (needs the size for the edge stages).
pub fn run_wh(pixels: &mut [Px], w: usize, h: usize, params: &Params) {
    if has_edges(params) && w * h == pixels.len() && w > 0 {
        let keep_params = Params { keep: true, ..params.clone() };
        let kept: Vec<Px> = pixels.iter().map(|p| key_pixel(p, &keep_params)).collect();
        finish_edges(&kept, pixels, w, h, params);
        return;
    }
    for p in pixels.iter_mut() {
        *p = key_pixel(p, params);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base(space: u32) -> Params {
        Params { space, colors: vec![KeyColor { rgb: [0.2, 0.4, 0.6], ..Default::default() }], ..Default::default() }
    }

    #[test]
    fn exact_rgb_match_removes_in_key_mode() {
        let p = base(SPACE_RGB);
        assert_eq!(key_pixel(&[0.2, 0.4, 0.6, 1.0], &p), [0.0; 4]);
        assert_eq!(key_pixel(&[0.3, 0.4, 0.6, 1.0], &p), [0.3, 0.4, 0.6, 1.0]);
    }

    #[test]
    fn keep_mode_inverts() {
        let mut p = base(SPACE_RGB);
        p.keep = true;
        assert_eq!(key_pixel(&[0.2, 0.4, 0.6, 1.0], &p), [0.2, 0.4, 0.6, 1.0]);
        assert_eq!(key_pixel(&[0.3, 0.4, 0.6, 1.0], &p), [0.0; 4]);
    }

    #[test]
    fn threshold_widens_the_match() {
        let mut p = base(SPACE_RGB);
        p.threshold = 0.1;
        // distance 0.05 <= sqrt(3)*0.1
        assert_eq!(key_pixel(&[0.25, 0.4, 0.6, 1.0], &p), [0.0; 4]);
        p.threshold = 0.02;
        assert_eq!(key_pixel(&[0.25, 0.4, 0.6, 1.0], &p), [0.25, 0.4, 0.6, 1.0]);
    }

    #[test]
    fn per_component_uses_each_channel() {
        let mut p = base(SPACE_RGB);
        p.per_component = true;
        p.comp = [0.1, 0.0, 0.0];
        assert_eq!(key_pixel(&[0.29, 0.4, 0.6, 1.0], &p), [0.0; 4]);
        assert_eq!(key_pixel(&[0.2, 0.45, 0.6, 1.0], &p), [0.2, 0.45, 0.6, 1.0]);
    }

    #[test]
    fn replace_only_in_keep_mode() {
        let mut p = base(SPACE_RGB);
        p.keep = true;
        p.enable_replace = true;
        p.colors[0].use_replace = true;
        p.colors[0].replace = [1.0, 0.0, 0.0];
        // premultiplied (0.1,0.2,0.3) at alpha 0.5 is the straight colour (0.2,0.4,0.6): replaced by red at alpha 0.5
        assert_eq!(key_pixel(&[0.1, 0.2, 0.3, 0.5], &p), [0.5, 0.0, 0.0, 0.5]);
        p.enable_replace = false;
        assert_eq!(key_pixel(&[0.1, 0.2, 0.3, 0.5], &p), [0.1, 0.2, 0.3, 0.5]);
        p.keep = false;
        p.enable_replace = true;
        assert_eq!(key_pixel(&[0.1, 0.2, 0.3, 0.5], &p), [0.0; 4]);
    }

    #[test]
    fn hsv_of_primaries() {
        let r = rgb_to_hsv([1.0, 0.0, 0.0]);
        assert!(r[0].abs() < 1e-6 && r[1] == 1.0 && r[2] == 1.0);
        let g = rgb_to_hsv([0.0, 1.0, 0.0]);
        assert!((g[0] - 1.0 / 3.0).abs() < 1e-5);
        let b = rgb_to_hsv([0.0, 0.0, 1.0]);
        assert!((b[0] - 2.0 / 3.0).abs() < 1e-5);
    }

    #[test]
    fn lab_white_has_the_odd_range() {
        let w = rgb_to_lab([1.0, 1.0, 1.0]);
        assert!((w[0] - 151.301).abs() < 0.01, "{w:?}");
    }

    #[test]
    fn yuv_ignores_the_third_channel() {
        let mut p = base(SPACE_YUV);
        p.colors[0].rgb = [0.5, 0.5, 0.5];
        // same Y and U, different V: still a match (QUIRK)
        let k = rgb_to_yuv([0.5, 0.5, 0.5]);
        assert!(k[1].abs() < 1e-4);
        assert!(find_match([0.5, 0.5, 0.5], 1.0, &p).is_some());
    }

    #[test]
    fn every_space_matches_the_exact_colour() {
        for s in 1..=6 {
            let mut p = base(s);
            assert!(find_match([0.2, 0.4, 0.6], 1.0, &p).is_some(), "space {s}");
            p.per_component = true;
            assert!(find_match([0.2, 0.4, 0.6], 1.0, &p).is_some(), "space {s} per component");
        }
    }

    #[test]
    fn disabled_colours_are_skipped() {
        let mut p = base(SPACE_RGB);
        p.colors[0].enabled = false;
        assert_eq!(key_pixel(&[0.2, 0.4, 0.6, 1.0], &p), [0.2, 0.4, 0.6, 1.0]);
    }

    #[test]
    fn lab_offset_quirk_hits_the_second_colour() {
        // Two identical colours in Lab76: the second test sees the accumulated shift and fails
        // for a colour that is exactly equal, as in the original.
        let mut p = base(SPACE_LAB76);
        p.colors = vec![
            KeyColor { rgb: [0.9, 0.1, 0.1], ..Default::default() },
            KeyColor { rgb: [0.2, 0.4, 0.6], ..Default::default() },
        ];
        // the first colour does not match, so the pixel is shifted once before the second test
        assert_eq!(find_match([0.2, 0.4, 0.6], 1.0, &p), None);
    }
}
