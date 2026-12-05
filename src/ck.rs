//! "OLM Color Keep": CPU reference. It defines the behaviour the GPU shader (`ck.wgsl`) must
//! match, and it is the fallback when no GPU is usable.
//!
//! What the original does (read from the compiled plug-in; same code for 8, 16 and 32 bit):
//!
//! * The input is copied to the output, then every pixel's *alpha* is rewritten: it keeps its
//!   alpha when its colour equals one of the listed colours (every channel within 1e-4), and
//!   becomes 0 otherwise. The colour channels are never touched by the plug-in itself.
//! * After Effects hands plug-ins straight (non-premultiplied) colour and premultiplies the
//!   result afterwards, so a pixel whose alpha became 0 ends up fully transparent black. In
//!   EffectCraft frames are premultiplied, so the comparison uses the straight colour
//!   (`rgb / alpha`) and a removed pixel is written as `[0, 0, 0, 0]`.
//! * The list holds the first *Enabled Color Num* colours (1–200); the default colour is black.
//!
//! Pixels are premultiplied RGBA `f32` (`[r, g, b, a]`).

pub type Px = [f32; 4];

/// Most colours the original allows.
pub const MAX_COLORS: usize = 200;
/// Per-channel match tolerance.
pub const EPS: f32 = 1.0e-4;

/// The effect's parameters.
#[derive(Clone, Debug, Default)]
pub struct Params {
    /// The first *Enabled Color Num* colours of the list (straight RGB, 0–1).
    pub colors: Vec<[f32; 3]>,
}

/// Is `rgb` (straight) one of `colors`? A NaN difference counts as a match, like the original's
/// "difference is greater than the tolerance" test (which is false for NaN).
pub fn matches(rgb: [f32; 3], colors: &[[f32; 3]]) -> bool {
    colors.iter().any(|c| !((c[0] - rgb[0]).abs() > EPS) && !((c[1] - rgb[1]).abs() > EPS) && !((c[2] - rgb[2]).abs() > EPS))
}

/// The result for one premultiplied pixel.
pub fn keep_pixel(p: &Px, colors: &[[f32; 3]]) -> Px {
    let a = p[3];
    if a == 0.0 {
        return [0.0; 4];
    }
    let straight = [p[0] / a, p[1] / a, p[2] / a];
    if matches(straight, colors) { *p } else { [0.0; 4] }
}

/// Runs the effect over a frame.
pub fn run(pixels: &mut [Px], params: &Params) {
    let colors = &params.colors[..params.colors.len().min(MAX_COLORS)];
    for p in pixels.iter_mut() {
        *p = keep_pixel(p, colors);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RED: [f32; 3] = [1.0, 0.0, 0.0];
    const BLUE: [f32; 3] = [0.0, 0.0, 1.0];

    #[test]
    fn listed_colour_is_kept_and_others_vanish() {
        let mut px = vec![[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0]];
        run(&mut px, &Params { colors: vec![RED, BLUE] });
        assert_eq!(px[0], [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(px[1], [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(px[2], [0.0; 4]);
    }

    #[test]
    fn tolerance_is_one_ten_thousandth_per_channel() {
        let list = [[0.5, 0.5, 0.5]];
        assert_eq!(keep_pixel(&[0.50009, 0.5, 0.5, 1.0], &list)[3], 1.0);
        assert_eq!(keep_pixel(&[0.5002, 0.5, 0.5, 1.0], &list)[3], 0.0);
        assert_eq!(keep_pixel(&[0.5, 0.5, 0.5002, 1.0], &list)[3], 0.0);
    }

    #[test]
    fn partly_transparent_pixels_are_compared_by_their_straight_colour() {
        // red at 50 % alpha is stored premultiplied as (0.5, 0, 0, 0.5)
        let px = [0.5, 0.0, 0.0, 0.5];
        assert_eq!(keep_pixel(&px, &[RED]), px);
        assert_eq!(keep_pixel(&px, &[BLUE]), [0.0; 4]);
    }

    #[test]
    fn transparent_pixels_stay_transparent() {
        assert_eq!(keep_pixel(&[0.3, 0.3, 0.3, 0.0], &[[0.3, 0.3, 0.3]]), [0.0; 4]);
    }

    #[test]
    fn empty_list_removes_everything_and_black_default_keeps_black() {
        let mut px = vec![[0.2, 0.4, 0.6, 1.0], [0.0, 0.0, 0.0, 1.0]];
        run(&mut px, &Params { colors: vec![] });
        assert_eq!(px, vec![[0.0; 4]; 2]);
        let mut px = vec![[0.2, 0.4, 0.6, 1.0], [0.0, 0.0, 0.0, 1.0]];
        run(&mut px, &Params { colors: vec![[0.0, 0.0, 0.0]] });
        assert_eq!(px[0], [0.0; 4]);
        assert_eq!(px[1], [0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn only_the_first_two_hundred_colours_count() {
        let mut colors = vec![[0.9, 0.9, 0.9]; MAX_COLORS];
        colors.push([0.1, 0.2, 0.3]);
        let mut px = vec![[0.1, 0.2, 0.3, 1.0]];
        run(&mut px, &Params { colors });
        assert_eq!(px[0], [0.0; 4]);
    }
}
