//! Turns the effect's parameters into a list of 1-D blur passes.
//!
//! This module is plain `std` (no GPU, no host types) so the arithmetic can be unit-tested
//! anywhere. Both the GPU path and the CPU reference execute the same [`Plan`].
//!
//! Behaviour reproduced from OLM Blur (observed in the shipped plug-in):
//!
//! * The blur is a separable Gaussian-weighted average of premultiplied RGB. Alpha is never
//!   changed.
//! * A pixel is *valid* when its alpha is not 0. A window stops at the first invalid pixel, so
//!   colour never crosses a transparent pixel ("keep the selected divisions"). Invalid pixels
//!   are copied through unchanged.
//! * Default mode: the radius shrinks geometrically from `amount` down to 3 pixels over the
//!   repeats, sigma is `radius / 3`, and a repeat that rounds to radius 0 ends the effect.
//! * Legacy mode: constant radius `amount`, sigma `amount² · smoothness / 300 / repeat_index`,
//!   with the original's window quirks (see [`crate::cpu`]).

/// Upper bound on repeats, so hostile parameter values cannot queue unbounded work.
pub const MAX_REPEAT: i64 = 64;

/// The effect's parameters, already read from the host.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    /// "Blur Amount", layer pixels.
    pub amount: f64,
    /// "Blur Smoothness" (1–100). Only the legacy mode uses it.
    pub smoothness: f64,
    /// "Number of Repeat".
    pub repeat: i64,
    /// Popup item 1 of "Bias Direction" (labelled "Vertical" in the original): horizontal pass
    /// first, then vertical. Item 2 ("Horizontal") runs the vertical pass first.
    pub horizontal_first: bool,
    /// The "Legacy" checkbox.
    pub legacy: bool,
}

/// One 1-D pass over every row (`horizontal`) or every column.
#[derive(Clone, Debug, PartialEq)]
pub struct Pass {
    pub horizontal: bool,
    /// Window half-width in pixels (already capped to the image).
    pub radius: u32,
    /// `kernel[k]` is the weight of a pixel `k` away from the centre; `radius + 1` entries.
    pub kernel: Vec<f32>,
}

/// Everything a renderer needs.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub legacy: bool,
    pub passes: Vec<Pass>,
}

impl Plan {
    fn empty(legacy: bool) -> Plan {
        Plan { legacy, passes: vec![] }
    }
}

/// `exp(-k² / (2σ²))` for `k = 0..=radius`; the centre weight is exactly 1.
fn gaussian_half(radius: u32, two_sigma_sq: f32) -> Vec<f32> {
    (0..=radius)
        .map(|k| {
            if k == 0 {
                1.0
            } else {
                let kk = k as f32 * k as f32;
                (-kk / two_sigma_sq).exp()
            }
        })
        .collect()
}

fn push_pair(passes: &mut Vec<Pass>, horizontal_first: bool, radius: u32, kernel: &[f32]) {
    for horizontal in if horizontal_first { [true, false] } else { [false, true] } {
        passes.push(Pass { horizontal, radius, kernel: kernel.to_vec() });
    }
}

/// Builds the pass list. `scale` is buffer pixels per layer pixel (the preview resolution);
/// `max_extent` is the longer image side, which caps every radius (a window can never reach
/// further than the image, so this does not change the result).
pub fn build(p: &Params, scale: f64, max_extent: u32) -> Plan {
    let scale = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
    let repeat = p.repeat.clamp(1, MAX_REPEAT);
    let cap = max_extent.max(1);
    if !p.amount.is_finite() || !(p.amount > 0.0) {
        return Plan::empty(p.legacy);
    }
    let amount = p.amount as f32;
    let ratio = scale as f32;
    if p.legacy { build_legacy(p, amount, ratio, repeat, cap) } else { build_default(p, amount, ratio, repeat, cap) }
}

fn build_default(p: &Params, amount: f32, ratio: f32, repeat: i64, cap: u32) -> Plan {
    let mut plan = Plan::empty(false);
    let amt = amount * ratio;
    if !(amt > 0.0) || !amt.is_finite() {
        return plan;
    }
    // Geometric ladder: repeat i uses amt · f^i, ending at 3 px on the last repeat.
    let f: f32 = if repeat >= 2 { (3.0 / amt).powf(1.0 / (repeat - 1) as f32) } else { 1.0 };
    for i in 0..repeat {
        let a_i = ((amt as f64) * (f as f64).powf(i as f64)) as f32;
        // Truncation toward zero; a radius of 0 ends the whole effect.
        let r = a_i as i64;
        if r <= 0 {
            break;
        }
        let radius = (r.min(cap as i64)) as u32;
        let sigma = a_i / 3.0;
        let two_sigma_sq = (sigma + sigma) * sigma;
        if !two_sigma_sq.is_finite() {
            break;
        }
        let kernel = gaussian_half(radius, two_sigma_sq);
        push_pair(&mut plan.passes, p.horizontal_first, radius, &kernel);
    }
    plan
}

fn build_legacy(p: &Params, amount: f32, ratio: f32, repeat: i64, cap: u32) -> Plan {
    let mut plan = Plan::empty(true);
    let r = (amount * ratio) as i64;
    if r <= 0 {
        return plan; // a radius-0 pass is the identity
    }
    let radius = (r.min(cap as i64)) as u32;
    // The original stores the Fixed slider's integer part.
    let smooth = p.smoothness.floor() as f32;
    let sigma0 = (amount * smooth / 100.0) * (amount / 3.0) * ratio;
    if !sigma0.is_finite() {
        return plan;
    }
    for i in 1..=repeat {
        let sigma = sigma0 / i as f32;
        let two_sigma_sq = (sigma + sigma) * sigma;
        let kernel = gaussian_half(radius, two_sigma_sq);
        push_pair(&mut plan.passes, p.horizontal_first, radius, &kernel);
    }
    plan
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> Params {
        Params { amount: 5.0, smoothness: 100.0, repeat: 2, horizontal_first: true, legacy: false }
    }

    #[test]
    fn default_ladder_goes_from_amount_down_to_three() {
        let plan = build(&base(), 1.0, 1000);
        let radii: Vec<u32> = plan.passes.iter().map(|p| p.radius).collect();
        assert_eq!(radii, vec![5, 5, 3, 3]);
        let dirs: Vec<bool> = plan.passes.iter().map(|p| p.horizontal).collect();
        assert_eq!(dirs, vec![true, false, true, false]);
    }

    #[test]
    fn vertical_first_swaps_each_pair() {
        let p = Params { horizontal_first: false, ..base() };
        let dirs: Vec<bool> = build(&p, 1.0, 1000).passes.iter().map(|p| p.horizontal).collect();
        assert_eq!(dirs, vec![false, true, false, true]);
    }

    #[test]
    fn kernel_is_a_decreasing_gaussian_with_unit_centre() {
        let plan = build(&Params { repeat: 1, ..base() }, 1.0, 1000);
        let k = &plan.passes[0].kernel;
        assert_eq!(k.len(), 6);
        assert_eq!(k[0], 1.0);
        // sigma = 5/3: weight at distance 1 is exp(-1 / (2·25/9)).
        let want = (-1.0f32 / (2.0 * 25.0 / 9.0)).exp();
        assert!((k[1] - want).abs() < 1e-6, "{} vs {want}", k[1]);
        assert!(k.windows(2).all(|w| w[1] < w[0]));
    }

    #[test]
    fn zero_or_bad_amount_is_a_no_op() {
        for a in [0.0, -3.0, f64::NAN, f64::INFINITY] {
            assert!(build(&Params { amount: a, ..base() }, 1.0, 100).passes.is_empty());
            assert!(build(&Params { amount: a, legacy: true, ..base() }, 1.0, 100).passes.is_empty());
        }
    }

    #[test]
    fn preview_scale_shrinks_the_radius() {
        let plan = build(&Params { amount: 40.0, repeat: 1, ..base() }, 0.5, 1000);
        assert_eq!(plan.passes[0].radius, 20);
    }

    #[test]
    fn a_repeat_that_rounds_to_zero_ends_the_effect() {
        // amount·scale = 2.5 → first repeat radius 2; ladder ends at 3 > 2.5, so f > 1 and the
        // last repeat is radius 3. With amount 0.5·scale: radius 0 immediately.
        let plan = build(&Params { amount: 0.9, ..base() }, 1.0, 100);
        assert!(plan.passes.is_empty());
    }

    #[test]
    fn radius_is_capped_to_the_image() {
        let plan = build(&Params { amount: 1000.0, repeat: 1, ..base() }, 1.0, 64);
        assert_eq!(plan.passes[0].radius, 64);
        assert_eq!(plan.passes[0].kernel.len(), 65);
    }

    #[test]
    fn repeat_is_bounded() {
        let plan = build(&Params { repeat: i64::MAX, ..base() }, 1.0, 100);
        assert!(plan.passes.len() <= 2 * MAX_REPEAT as usize);
        let plan = build(&Params { repeat: -5, ..base() }, 1.0, 100);
        assert_eq!(plan.passes.len(), 2);
    }

    #[test]
    fn legacy_uses_a_constant_radius_and_shrinking_sigma() {
        let p = Params { legacy: true, repeat: 3, ..base() };
        let plan = build(&p, 1.0, 1000);
        assert!(plan.legacy);
        assert_eq!(plan.passes.len(), 6);
        assert!(plan.passes.iter().all(|p| p.radius == 5));
        // sigma0 = 5·100/100·(5/3) = 25/3; repeat 2 halves it → narrower kernel.
        let first = &plan.passes[0].kernel;
        let second = &plan.passes[2].kernel;
        assert!(second[3] < first[3]);
        let want = (-1.0f32 / (2.0 * (25.0f32 / 3.0).powi(2))).exp();
        assert!((first[1] - want).abs() < 1e-5);
    }
}
