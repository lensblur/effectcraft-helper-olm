//! OLM Toon Dilate (CPU). Decoded from `OLMToonDilate.aex` (SmartRender, 32 bpc path 0x1801a6800).
//!
//! Output = copy of the input. Every pixel whose alpha is exactly 1.0 is a source (distance 0), all
//! others start at "infinity". Two chamfer passes (all steps cost 1, so the metric is Chebyshev):
//! forward (rows top to bottom, columns left to right; neighbours W, NW, N, NE) and backward (rows
//! bottom to top, columns right to left; neighbours E, SE, S, SW). A pixel that is not a source takes
//! the smallest neighbour distance + 1 (the first neighbour in the order above wins ties) if that is
//! smaller than its own; when the new distance is <= the radius it also copies all four channels of
//! that neighbour (from the output buffer, so colours travel along the chain).
//! The radius is `ceil(search_radius * resolution_scale)`.

pub type Px = [f32; 4];

pub const DEFAULT_RADIUS: f32 = 2.0;
pub const MAX_RADIUS: f32 = 100.0;
const INF: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub radius: f32,
    pub scale: f32,
}

impl Default for Params {
    fn default() -> Self {
        Self { radius: DEFAULT_RADIUS, scale: 1.0 }
    }
}

/// The effective radius in pixels (float, already rounded up like the original).
pub fn effective_radius(p: &Params) -> f32 {
    let r = p.radius * p.scale;
    if !r.is_finite() {
        return 0.0;
    }
    r.ceil()
}

pub fn run(px: &mut [Px], w: usize, h: usize, p: &Params) {
    if w == 0 || h == 0 || px.len() != w * h {
        return;
    }
    let r = effective_radius(p);
    // A pixel needs distance >= 1, so with a radius below 1 nothing can change.
    if r < 1.0 {
        return;
    }
    let mut d: Vec<u32> = px.iter().map(|q| if q[3] == 1.0 { 0 } else { INF }).collect();
    // Candidate neighbours in the original order; `(dx, dy)`.
    const FWD: [(i64, i64); 4] = [(-1, 0), (-1, -1), (0, -1), (1, -1)];
    const BWD: [(i64, i64); 4] = [(1, 0), (1, 1), (0, 1), (-1, 1)];
    let (wi, hi) = (w as i64, h as i64);
    let step = |x: i64, y: i64, nb: &[(i64, i64); 4], d: &mut Vec<u32>, px: &mut [Px]| {
        let i = (y * wi + x) as usize;
        if d[i] == 0 {
            return;
        }
        let mut best = INF;
        let mut src = (0i64, 0i64);
        for &(dx, dy) in nb {
            let (nx, ny) = (x + dx, y + dy);
            if nx < 0 || nx >= wi || ny < 0 || ny >= hi {
                continue;
            }
            let v = d[(ny * wi + nx) as usize];
            if v < best {
                best = v;
                src = (nx, ny);
            }
        }
        if best == INF {
            return;
        }
        let nd = best + 1;
        if d[i] > nd {
            d[i] = nd;
            if (nd as f32) <= r {
                px[i] = px[(src.1 * wi + src.0) as usize];
            }
        }
    };
    for y in 0..hi {
        for x in 0..wi {
            step(x, y, &FWD, &mut d, px);
        }
    }
    for y in (0..hi).rev() {
        for x in (0..wi).rev() {
            step(x, y, &BWD, &mut d, px);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn img(w: usize, h: usize, f: impl Fn(usize, usize) -> Px) -> Vec<Px> {
        (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).map(|(x, y)| f(x, y)).collect()
    }

    #[test]
    fn radius_zero_is_identity() {
        let mut a = img(5, 5, |x, y| if x == 2 && y == 2 { [1.0, 0.5, 0.2, 1.0] } else { [0.0; 4] });
        let b = a.clone();
        run(&mut a, 5, 5, &Params { radius: 0.0, scale: 1.0 });
        assert_eq!(a, b);
    }

    #[test]
    fn single_pixel_grows_to_a_square() {
        let c = [1.0, 0.5, 0.2, 1.0];
        let mut a = img(9, 9, |x, y| if x == 4 && y == 4 { c } else { [0.0; 4] });
        run(&mut a, 9, 9, &Params { radius: 2.0, scale: 1.0 });
        for y in 0..9usize {
            for x in 0..9usize {
                let inside = (x as i64 - 4).abs() <= 2 && (y as i64 - 4).abs() <= 2;
                assert_eq!(a[y * 9 + x] == c, inside, "{x},{y}");
            }
        }
    }

    #[test]
    fn fractional_radius_rounds_up_and_scale_applies() {
        assert_eq!(effective_radius(&Params { radius: 0.2, scale: 1.0 }), 1.0);
        assert_eq!(effective_radius(&Params { radius: 4.0, scale: 0.5 }), 2.0);
        assert_eq!(effective_radius(&Params { radius: 3.0, scale: 0.5 }), 2.0);
    }

    #[test]
    fn partial_alpha_is_overwritten_not_a_source() {
        let c = [1.0, 0.0, 0.0, 1.0];
        let half = [0.0, 0.5, 0.0, 0.5];
        let mut a = vec![c, half, [0.0; 4]];
        run(&mut a, 3, 1, &Params { radius: 1.0, scale: 1.0 });
        assert_eq!(a[1], c);
        assert_eq!(a[2], [0.0; 4]); // two away, radius 1
    }

    #[test]
    fn nothing_without_sources() {
        let mut a = img(4, 4, |_, _| [0.1, 0.2, 0.3, 0.9]);
        let b = a.clone();
        run(&mut a, 4, 4, &Params { radius: 50.0, scale: 1.0 });
        assert_eq!(a, b);
    }

    #[test]
    fn first_neighbour_wins_ties() {
        // two sources equidistant from the middle pixel: the forward pass sees W (left) first.
        let l = [1.0, 0.0, 0.0, 1.0];
        let r = [0.0, 1.0, 0.0, 1.0];
        let mut a = vec![l, [0.0; 4], r];
        run(&mut a, 3, 1, &Params { radius: 1.0, scale: 1.0 });
        assert_eq!(a[1], l);
    }
}
