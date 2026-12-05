//! OLM Smoother 2: a readable re-implementation of the pattern engine, built function by function from the
//! plug-in's code and verified against a mechanical translation of that code (kept outside this repository).
//!
//! Method: every routine of the original is decompiled by hand from the translated code, then called with thousands of
//! random inputs next to the translated routine until
//! there is no difference. The addresses in the comments are those of the original code.
//!
//! Status: see NOTES.md section 18 (done: 0x18000e350 `scan_left`, 0x18000e920 `scan_right`, the end classifier 0x180011670).
#![allow(dead_code)]

/// Edge flags of a frame: four bytes per pixel (0 left, 1 up, 2 up-left, 3 up-right); non-zero = the colour differs.
pub struct Flags<'a> {
    pub w: i32,
    pub h: i32,
    pub data: &'a [u8],
}

impl Flags<'_> {
    /// One flag read the way 0x18000e350 does it: by flat index, so `x == w` reads the first pixel of the next row (outside the buffer: no edge).
    pub fn flat(&self, x: i32, y: i32, k: usize) -> bool {
        let i = (i64::from(y) * i64::from(self.w) + i64::from(x)) * 4 + k as i64;
        i >= 0 && (i as usize) < self.data.len() && self.data[i as usize] != 0
    }

    /// One flag with the coordinate checks that 0x18000e920 performs (outside the frame: no edge).
    pub fn get(&self, x: i32, y: i32, k: usize) -> bool {
        x >= 0 && y >= 0 && x < self.w && y < self.h && self.data[((y * self.w + x) * 4) as usize + k] != 0
    }
}

/// 0x180011670: class (0..=9) of the end of a run from five flags. `prev_up` = up flag of the pixel left of the end,
/// `left_above` = left flag of the pixel above, `left` = left flag of the end pixel, `up_left` and `prev_up_right`
/// only matter when all of the first three are set.
pub fn end_class(prev_up: bool, left_above: bool, left: bool, up_left: bool, prev_up_right: bool) -> i32 {
    if !left {
        return match (left_above, prev_up) {
            (false, _) => 0,
            (true, false) => 2,
            (true, true) => 3,
        };
    }
    match (prev_up, left_above) {
        (false, false) => 1,
        (true, false) => 4,
        (false, true) => 5,
        (true, true) => 6 + i32::from(up_left) + 2 * i32::from(prev_up_right),
    }
}

/// Result of a run scan: where the run ends and how it continues there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunEnd {
    pub x: i32,
    pub y: i32,
    pub class: i32,
}

/// 0x18000e350: walks left from pixel `(x, y + 1)` along the horizontal edge between rows `y` and `y + 1` (pixels whose "up"
/// flag is set) until a vertical edge or the end of the edge, and classifies the end. Outside the frame it returns `(x, y + 1, 0)`.
pub fn scan_left(f: &Flags, x: i32, y: i32) -> RunEnd {
    let y1 = y + 1;
    if x < 0 || x >= f.w || y1 < 0 || y1 >= f.h {
        return RunEnd { x, y: y1, class: 0 };
    }
    let mut xi = x;
    if x > 0 {
        let mut left_to_go = x;
        loop {
            if !f.flat(xi, y1, 1) {
                xi += 1; // the edge stopped one pixel earlier
                break;
            }
            if f.flat(xi, y1, 0) || f.flat(xi, y, 0) {
                break; // a vertical edge ends the run here
            }
            xi -= 1;
            left_to_go -= 1;
            if left_to_go < 1 {
                break;
            }
        }
    }
    let prev_up_right = xi > 0 && f.flat(xi - 1, y1, 3);
    let prev_up = xi > 0 && f.flat(xi - 1, y1, 1);
    let class = end_class(prev_up, f.flat(xi, y, 0), f.flat(xi, y1, 0), f.flat(xi, y1, 2), prev_up_right);
    RunEnd { x: xi, y, class }
}

/// 0x18000e920: the mirror image of [`scan_left`]: walks right from pixel `(x + 1, y + 1)` and returns the last pixel of the run
/// (`x` of the result is one less than where the walk stopped). Note the class flags are read with coordinate checks here.
pub fn scan_right(f: &Flags, x: i32, y: i32) -> RunEnd {
    let y1 = y + 1;
    if x < 0 || x >= f.w || y1 < 0 || y1 >= f.h {
        return RunEnd { x, y: y1, class: 0 };
    }
    let mut xi = x + 1;
    if xi < f.w - 1 {
        loop {
            if !f.get(xi, y1, 1) || f.get(xi, y1, 0) || f.get(xi, y, 0) {
                break;
            }
            xi += 1;
            if xi >= f.w - 1 {
                break;
            }
        }
    }
    // Operand order of the class function differs from `scan_left`: here `left` is the flag in row y, `left_above` the one in row y + 1.
    let class = end_class(f.get(xi, y1, 1), f.get(xi, y1, 0), f.get(xi, y, 0), f.get(xi, y1, 2), f.get(xi - 1, y1, 3));
    RunEnd { x: xi - 1, y, class }
}

/// 0x180014750: mean value over the pixel `[n, n + 1]` of a line that starts at `p` at distance 0 and reaches 0 at distance `a`
/// (the line is clamped at `a`: a pixel that straddles `a` only counts the triangle before it). Returns 0 when `a == 0` or `n >= a`.
/// This is the "area under the ramp" every weight of a straight run is made of. Bit-exact with the original (same float operations in the same order).
pub fn ramp_area(a: f32, n: i32, p: f32) -> f32 {
    if a == 0.0 {
        return 0.0;
    }
    let nf = n as f32;
    if !(nf < a) && !a.is_nan() {
        return 0.0;
    }
    let q = nf / a;
    let at_n = (1.0 - q) * p + q * 0.0;
    let n1 = nf + 1.0;
    if a < n1 {
        ((a - nf) * at_n) * 0.5
    } else {
        let r = n1 / a;
        let at_n1 = (1.0 - r) * p + r * 0.0;
        (at_n1 + at_n) * 0.5
    }
}

/// 0x180010d10: which shape handler(s) a horizontal run uses, chosen from the classes of its two ends. `key = left_class + 10 * right_class - 2`
/// (0..=97, anything else = nothing to do); `CASE_OF_KEY[key]` is the case number 0..=19 of the original's jump table (19 = nothing).
pub const CASE_OF_KEY: [u8; 98] = [
    0, 1, 19, 19, 2, 19, 0, 1, 3, 3, 4, 5, 3, 6, 7, 3, 4, 8, 19, 19, 0, 19, 19, 19, 2, 19, 0, 1, 19, 19, 0, 1, 19, 19, 2, 19, 0, 1, 9, 19, 10, 11, 9, 9, 12,
    19, 10, 11, 19, 19, 13, 1, 19, 19, 2, 19, 13, 1, 14, 14, 15, 16, 14, 14, 17, 14, 15, 16, 3, 3, 4, 5, 3, 6, 7, 3, 4, 8, 19, 19, 0, 19, 19, 19, 2, 19, 0,
    1, 9, 9, 18, 11, 9, 9, 12, 9, 18, 11,
];

/// Jump table key of a run from the classes of its two ends, or `None` when the original does nothing.
/// Case table of the Upper pass (0x180011300): `key = L.class + 10·R.class − 1`, 0..=98.
pub const CASE_OF_KEY_UPPER: [u8; 99] = [
    0, 19, 19, 1, 19, 2, 0, 19, 1, 19, 0, 19, 19, 19, 19, 2, 0, 19, 1, 3, 4, 3, 3, 5, 6, 7, 4, 3, 8, 9,
    10, 19, 9, 11, 9, 12, 10, 19, 11, 19, 0, 19, 19, 1, 19, 2, 0, 19, 1, 19, 13, 19, 19, 1, 19, 2, 13, 19, 1, 14,
    15, 14, 14, 16, 14, 17, 15, 14, 16, 19, 0, 19, 19, 19, 19, 2, 0, 19, 1, 3, 4, 3, 3, 5, 6, 7, 4, 3, 8, 9,
    18, 9, 9, 11, 9, 12, 18, 9, 11
];

pub fn case_of_pass(pass: Pass, left_class: i32, right_class: i32) -> Option<u8> {
    match pass {
        Pass::Lower => case_of(left_class, right_class),
        Pass::Upper => {
            let key = left_class + 10 * right_class - 1;
            if !(0..=98).contains(&key) {
                return None;
            }
            let case = CASE_OF_KEY_UPPER[key as usize];
            (case != 19).then_some(case)
        }
    }
}

pub fn case_of(left_class: i32, right_class: i32) -> Option<u8> {
    let key = left_class + 10 * right_class - 2;
    if !(0..=97).contains(&key) {
        return None;
    }
    let case = CASE_OF_KEY[key as usize];
    (case != 19).then_some(case)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ramp_area_is_the_mean_of_the_line_over_the_pixel() {
        // line from 0.5 to 0 over 10 px: the last full pixel [9, 10] averages (0.05 + 0) / 2
        assert!((ramp_area(10.0, 9, 0.5) - 0.025).abs() < 1e-6);
        // ramp ends inside the pixel [9, 10): only the triangle counts
        assert!((ramp_area(9.5, 9, 0.5) - 0.5 * 0.5 * (1.0 - 9.0 / 9.5) * 0.5).abs() < 1e-6);
        assert_eq!(ramp_area(0.0, 0, 0.5), 0.0);
        assert_eq!(ramp_area(5.0, 5, 0.5), 0.0);
    }

    #[test]
    fn dispatcher_maps_known_pairs() {
        assert_eq!(case_of(0, 0), None); // key -2
        assert_eq!(case_of(2, 0), Some(0));
        assert_eq!(case_of(9, 9), Some(11));
    }

    #[test]
    fn end_class_table() {
        assert_eq!(end_class(false, false, false, false, false), 0);
        assert_eq!(end_class(true, true, false, false, false), 3);
        assert_eq!(end_class(true, true, true, true, true), 9);
        assert_eq!(end_class(false, true, true, false, false), 5);
    }

    #[test]
    fn scan_right_walks_to_the_end_of_the_edge() {
        let (w, h) = (8, 3);
        let mut d = vec![0u8; (w * h * 4) as usize];
        for x in 2..=5 {
            d[((w + x) * 4 + 1) as usize] = 1;
        }
        let f = Flags { w, h, data: &d };
        let e = scan_right(&f, 2, 0);
        assert_eq!((e.x, e.y), (5, 0));
    }

    #[test]
    fn scan_stops_at_a_vertical_edge() {
        // row 1 has an "up" edge over x = 2..=5 and a vertical edge left of x = 2
        let (w, h) = (8, 3);
        let mut d = vec![0u8; (w * h * 4) as usize];
        for x in 2..=5 {
            d[((w + x) * 4 + 1) as usize] = 1;
        }
        d[((w + 2) * 4) as usize] = 1;
        let f = Flags { w, h, data: &d };
        let e = scan_left(&f, 5, 0);
        assert_eq!((e.x, e.y), (2, 0));
    }
}

// ---------------------------------------------------------------------------
// Horizontal run handler "Z-step" (original 0x180010480, variant helper 0x18000efc0).
// Verified against the lifted engine: 1033 cases, 0 mismatches (tools/smoother_probe/ft_h.rs).
// ---------------------------------------------------------------------------

/// Which edge of the pixel a pass looks at. `Lower` = the edge between rows y and y+1 (0x180011710, the "horizontal run handler"),
/// `Upper` = the edge between rows y-1 and y (0x180011940). The two passes share all shape logic; they differ in the flag
/// look-ups of the end variants, in which run walks are used for the slope handlers, and in the case table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    Lower,
    Upper,
}

/// One blend record: neighbour pixel coordinates and its weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlendRec {
    pub x: i32,
    pub y: i32,
    pub w: f32,
}

/// Variant selector for the right end of a run (0x18000efc0). 4 = "no step here".
pub fn run_variant(f: &Flags, pass: Pass, r: &RunEnd) -> i32 {
    match pass {
        Pass::Lower => {
            if r.y == 0 {
                return 4;
            }
            4 * (f.flat(r.x + 1, r.y - 1, 0) as i32) + (f.flat(r.x, r.y, 1) as i32) + 2 * (f.flat(r.x + 1, r.y, 1) as i32)
        }
        // 0x18000f0e0
        Pass::Upper => {
            if r.y == f.h - 1 {
                return 4;
            }
            (f.flat(r.x, r.y + 1, 1) as i32) + 2 * (f.flat(r.x + 1, r.y + 1, 1) as i32) + 4 * (f.flat(r.x + 1, r.y + 1, 0) as i32)
        }
    }
}

/// Z-step handler (dispatcher case 3). Pushes at most one record; returns whether it did.
/// `smooth` = Smoothness/100, `extra` = Extra/100.
pub fn handler_z(f: &Flags, pass: Pass,
    pos: (i32, i32),
    smooth: f32,
    extra: f32,
    l: &RunEnd,
    r: &RunEnd,
    out: &mut Vec<BlendRec>,
) -> bool {
    if run_variant(f, pass, r) == 4 {
        return false;
    }
    let span = (r.x - l.x + 1) as f32;
    let a = (span * (extra * 0.5 + 0.5)) * smooth;
    let w = ramp_area(a, r.x - pos.0, 0.5);
    if w != 0.0 || w.is_nan() {
        let (x, y) = wrap_flat(f.w, r.x + 1, r.y);
        out.push(BlendRec { x, y, w });
        true
    } else {
        false
    }
}

// ---------------------------------------------------------------------------
// Left / right "edge" handlers (original 0x180010340 and 0x180010200 with their
// helpers 0x18000f200 / 0x18000efc0 and weight tails 0x18000f550 / 0x18000f440).
// Verified against the lifted engine on ~1.15 M random calls, 0 mismatches
// (tools/smoother_probe/ft_h2.rs). `param` is the handler's float argument
// (1.0 from the dispatcher); the "extra" scale constant of the original is 0.2.
// ---------------------------------------------------------------------------

/// Variant of the left end of a run (0x18000f200). 4 = "no step here".
pub fn run_variant_left(f: &Flags, pass: Pass, l: &RunEnd) -> i32 {
    match pass {
        Pass::Lower => {
            if l.y == 0 {
                return 4;
            }
            4 * (f.flat(l.x, l.y - 1, 0) as i32) + 2 * (f.flat(l.x - 1, l.y, 1) as i32) + (f.flat(l.x, l.y, 1) as i32)
        }
        // 0x18000f320
        Pass::Upper => {
            if l.y == f.h - 1 {
                return 4;
            }
            2 * (f.flat(l.x - 1, l.y + 1, 1) as i32) + (f.flat(l.x, l.y + 1, 1) as i32) + 4 * (f.flat(l.x, l.y + 1, 0) as i32)
        }
    }
}

thread_local! {
    /// Set while the transposed (vertical) passes run: there the original does not wrap rows, it reads outside the frame.
    static NO_WRAP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Neighbour coordinates the original addresses by flat index: x = -1 or x = w
/// wraps into the previous / next row. Kept for bit-exact behaviour at the borders.
pub fn wrap_flat(w: i32, x: i32, y: i32) -> (i32, i32) {
    if NO_WRAP.with(|c| c.get()) {
        return (x, y);
    }
    let i = y * w + x;
    (i.rem_euclid(w), i.div_euclid(w))
}

pub fn handler_left(f: &Flags, pass: Pass,
    pos: (i32, i32),
    smooth: f32,
    extra: f32,
    param: f32,
    l: &RunEnd,
    r: &RunEnd,
    out: &mut Vec<BlendRec>,
) -> bool {
    if run_variant_left(f, pass, l) == 4 {
        return false;
    }
    let span = (r.x - l.x + 1) as f32;
    let a = (span * (extra * 0.2 + 0.5)) * smooth;
    let w = ramp_area(a, pos.0 - l.x, param * 0.5);
    if w != 0.0 || w.is_nan() {
        let (x, y) = wrap_flat(f.w, l.x - 1, l.y);
        out.push(BlendRec { x, y, w });
        true
    } else {
        false
    }
}

pub fn handler_right(f: &Flags, pass: Pass,
    pos: (i32, i32),
    smooth: f32,
    extra: f32,
    param: f32,
    l: &RunEnd,
    r: &RunEnd,
    out: &mut Vec<BlendRec>,
) -> bool {
    if run_variant(f, pass, r) == 4 {
        return false;
    }
    let span = (r.x - l.x + 1) as f32;
    let a = (span * (extra * 0.2 + 0.5)) * smooth;
    let w = ramp_area(a, r.x - pos.0, param * 0.5);
    if w != 0.0 || w.is_nan() {
        let (x, y) = wrap_flat(f.w, r.x + 1, r.y);
        out.push(BlendRec { x, y, w });
        true
    } else {
        false
    }
}

// ---------------------------------------------------------------------------
// Generic horizontal tails (0x18000f550 left, 0x18000f440 right) and the
// remaining simple handlers built on them: 0x1800105c0, 0x180010720, 0x1800108d0.
// `scale` is the already combined multiplier (Extra·k + c) of the original.
// ---------------------------------------------------------------------------

pub fn tail_h_left(f: &Flags, pos: (i32, i32), smooth: f32, scale: f32, param: f32, l: &RunEnd, r: &RunEnd, out: &mut Vec<BlendRec>) -> bool {
    let span = (r.x - l.x + 1) as f32;
    let w = ramp_area((span * scale) * smooth, pos.0 - l.x, param * 0.5);
    if w != 0.0 || w.is_nan() {
        let (x, y) = wrap_flat(f.w, l.x - 1, l.y);
        out.push(BlendRec { x, y, w });
        true
    } else {
        false
    }
}

pub fn tail_h_right(f: &Flags, pos: (i32, i32), smooth: f32, scale: f32, param: f32, l: &RunEnd, r: &RunEnd, out: &mut Vec<BlendRec>) -> bool {
    let span = (r.x - l.x + 1) as f32;
    let w = ramp_area((span * scale) * smooth, r.x - pos.0, param * 0.5);
    if w != 0.0 || w.is_nan() {
        let (x, y) = wrap_flat(f.w, r.x + 1, r.y);
        out.push(BlendRec { x, y, w });
        true
    } else {
        false
    }
}

/// Variant → weight parameter used by the "half-step" handlers: variants 2/6 → 1.0, 3/7 → 0.5, others → none.
fn variant_param(v: i32) -> Option<f32> {
    match v {
        2 | 6 => Some(1.0),
        3 | 7 => Some(0.5),
        _ => None,
    }
}

/// 0x1800105c0: left end, scale = Extra·0.5 + 0.5, param 1.0.
pub fn handler_left_plain(f: &Flags, pass: Pass, pos: (i32, i32), smooth: f32, extra: f32, l: &RunEnd, r: &RunEnd, out: &mut Vec<BlendRec>) -> bool {
    if run_variant_left(f, pass, l) == 4 {
        return false;
    }
    tail_h_left(f, pos, smooth, extra * 0.5 + 0.5, 1.0, l, r, out)
}

/// 0x180010720: right end, scale = Extra·0.2 + 0.5, param from variant.
pub fn handler_right_half(f: &Flags, pass: Pass, pos: (i32, i32), smooth: f32, extra: f32, l: &RunEnd, r: &RunEnd, out: &mut Vec<BlendRec>) -> bool {
    match variant_param(run_variant(f, pass, r)) {
        Some(p) => tail_h_right(f, pos, smooth, extra * 0.2 + 0.5, p, l, r, out),
        None => false,
    }
}

/// 0x1800108d0: left end twin of `handler_right_half`.
pub fn handler_left_half(f: &Flags, pass: Pass, pos: (i32, i32), smooth: f32, extra: f32, l: &RunEnd, r: &RunEnd, out: &mut Vec<BlendRec>) -> bool {
    match variant_param(run_variant_left(f, pass, l)) {
        Some(p) => tail_h_left(f, pos, smooth, extra * 0.2 + 0.5, p, l, r, out),
        None => false,
    }
}

// ---------------------------------------------------------------------------
// "Slope" handlers 0x18000f760 (right end) and 0x18000fd60 (left end).
// They stretch the ramp over the whole run seen along the row of the end pixel
// (helpers 0x18000e640 / 0x18000ecf0, which are the run walks of `scan_left` /
// `scan_right` started on the edge's own row) and look along the edge for a
// continuation that decides whether the ramp is full (1.0) or half (0.5).
// ---------------------------------------------------------------------------

/// Chain walk to the right of a run's right end: Lower uses `scan_right` (class 2 = ends full, 3 = continues),
/// Upper uses `scan_right_row` (class 1 = full, 4 = continues).
fn chain_right(f: &Flags, pass: Pass, r: &RunEnd) -> f32 {
    let (full, more) = match pass {
        Pass::Lower => (2, 3),
        Pass::Upper => (1, 4),
    };
    let (mut px, py) = (r.x + 1, r.y);
    loop {
        if px < 0 || px >= f.w || py < 0 || py >= f.h {
            return 0.5;
        }
        let e = match pass {
            Pass::Lower => scan_right(f, px, py),
            Pass::Upper => scan_right_row(f, px, py),
        };
        if e.class == full {
            return 1.0;
        } else if e.class == more {
            px = e.x + 1;
        } else {
            return 0.5;
        }
    }
}

/// Mirror image: Lower uses `scan_left` (class 1 = full, 4 = continues), Upper uses `scan_left_row` (class 2 = full, 3 = continues).
fn chain_left(f: &Flags, pass: Pass, l: &RunEnd) -> f32 {
    let (full, more) = match pass {
        Pass::Lower => (1, 4),
        Pass::Upper => (2, 3),
    };
    let (mut px, mut py) = (l.x - 1, l.y);
    loop {
        if px < 0 || px >= f.w || py < 0 || py >= f.h {
            return 0.5;
        }
        let e = match pass {
            Pass::Lower => scan_left(f, px, py),
            Pass::Upper => scan_left_row(f, px, py),
        };
        if e.class == full {
            return 1.0;
        } else if e.class == more {
            px = e.x - 1;
            py = e.y;
        } else {
            return 0.5;
        }
    }
}

/// 0x18000f760 (Lower) / 0x18000fa70 (Upper).
pub fn handler_right_slope(f: &Flags, pass: Pass, pos: (i32, i32), smooth: f32, extra: f32, l: &RunEnd, r: &RunEnd, out: &mut Vec<BlendRec>) -> bool {
    let v = run_variant(f, pass, r);
    if !matches!(v, 1 | 3 | 7) {
        return false;
    }
    let start = match pass {
        Pass::Lower => scan_left_row(f, r.x, r.y).x,
        Pass::Upper => scan_left(f, r.x, r.y).x,
    };
    let scale = extra * 0.2 + 0.5;
    let m = (r.x - start + 1) as f32 * scale;
    let stretch = m / ((r.x - l.x + 1) as f32);
    let param = if v == 1 { 1.0 } else { chain_right(f, pass, r) };
    tail_h_right(f, pos, smooth, stretch, param, l, r, out)
}

/// 0x18000fd60 (Lower) / 0x180010040 (Upper).
pub fn handler_left_slope(f: &Flags, pass: Pass, pos: (i32, i32), smooth: f32, extra: f32, l: &RunEnd, r: &RunEnd, out: &mut Vec<BlendRec>) -> bool {
    let v = run_variant_left(f, pass, l);
    if !matches!(v, 1 | 3 | 7) {
        return false;
    }
    let end = match pass {
        Pass::Lower => scan_right_row(f, l.x, l.y).x,
        Pass::Upper => scan_right(f, l.x, l.y).x,
    };
    let scale = extra * 0.2 + 0.5;
    let m = (end - l.x + 1) as f32 * scale;
    let stretch = m / ((r.x - l.x + 1) as f32);
    let param = if v == 1 { 1.0 } else { chain_left(f, pass, l) };
    tail_h_left(f, pos, smooth, stretch, param, l, r, out)
}

// ---------------------------------------------------------------------------
// Case dispatcher (original 0x180010d10) and the horizontal run handler glue (0x180011710).
// ---------------------------------------------------------------------------

/// After a successful 0x180010340 / 0x180010200 call in case 4 the last record's weight is replaced by 2·w² (0x180010d90 / 0x180010dd2).
fn square_last(out: &mut [BlendRec]) {
    if let Some(r) = out.last_mut() {
        let t = r.w + r.w;
        r.w = (t * t) * 0.5;
    }
}

/// 0x180010d10: runs the shape handlers of the case selected by the classes of both run ends.
pub fn run_case(f: &Flags, pass: Pass, pos: (i32, i32), smooth: f32, extra: f32, l: &RunEnd, r: &RunEnd, out: &mut Vec<BlendRec>) {
    let Some(case) = case_of_pass(pass, l.class, r.class) else { return };
    match case {
        0 => {
            handler_left_plain(f, pass, pos, smooth, extra, l, r, out);
        }
        1 => {
            handler_left_slope(f, pass, pos, smooth, extra, l, r, out);
        }
        2 => {
            handler_left_half(f, pass, pos, smooth, extra, l, r, out);
        }
        3 => {
            handler_z(f, pass, pos, smooth, extra, l, r, out);
        }
        4 => {
            if handler_left(f, pass, pos, smooth, extra, 1.0, l, r, out) {
                square_last(out);
            }
            if handler_right(f, pass, pos, smooth, extra, 1.0, l, r, out) {
                square_last(out);
            }
        }
        5 => {
            handler_left_slope(f, pass, pos, smooth, extra, l, r, out);
            handler_right(f, pass, pos, smooth, extra, 1.0, l, r, out);
        }
        6 => {
            handler_right(f, pass, pos, smooth, extra, 1.0, l, r, out);
        }
        7 => {
            handler_left_half(f, pass, pos, smooth, extra, l, r, out);
            handler_right(f, pass, pos, smooth, extra, 1.0, l, r, out);
        }
        8 => {
            handler_left_slope(f, pass, pos, smooth, extra, l, r, out);
            handler_z(f, pass, pos, smooth, extra, l, r, out);
        }
        9 => {
            handler_right_slope(f, pass, pos, smooth, extra, l, r, out);
        }
        10 => {
            handler_left(f, pass, pos, smooth, extra, 1.0, l, r, out);
            handler_right_slope(f, pass, pos, smooth, extra, l, r, out);
        }
        11 => {
            handler_left_slope(f, pass, pos, smooth, extra, l, r, out);
            handler_right_slope(f, pass, pos, smooth, extra, l, r, out);
        }
        12 => {
            handler_left_half(f, pass, pos, smooth, extra, l, r, out);
            handler_right_slope(f, pass, pos, smooth, extra, l, r, out);
        }
        13 => {
            handler_left(f, pass, pos, smooth, extra, 1.0, l, r, out);
        }
        14 => {
            handler_right_half(f, pass, pos, smooth, extra, l, r, out);
        }
        15 => {
            handler_left(f, pass, pos, smooth, extra, 1.0, l, r, out);
            handler_right_half(f, pass, pos, smooth, extra, l, r, out);
        }
        16 => {
            handler_left_slope(f, pass, pos, smooth, extra, l, r, out);
            handler_right_half(f, pass, pos, smooth, extra, l, r, out);
        }
        17 => {
            handler_left_half(f, pass, pos, smooth, extra, l, r, out);
            handler_right_half(f, pass, pos, smooth, extra, l, r, out);
        }
        18 => {
            handler_left_plain(f, pass, pos, smooth, extra, l, r, out);
            handler_right_slope(f, pass, pos, smooth, extra, l, r, out);
        }
        _ => {}
    }
}

/// 0x180011710 (Lower) / 0x180011940 (Upper): all records of one pass for pixel `pos`.
pub fn pass_records(f: &Flags, pass: Pass, pos: (i32, i32), smooth: f32, extra: f32, out: &mut Vec<BlendRec>) {
    match pass {
        Pass::Lower => {
            if pos.1 == f.h - 1 {
                return;
            }
            let l = scan_left(f, pos.0, pos.1);
            let r = scan_right(f, pos.0, pos.1);
            run_case(f, pass, pos, smooth, extra, &l, &r, out);
        }
        Pass::Upper => {
            if pos.1 == 0 {
                return;
            }
            let l = scan_left_row(f, pos.0, pos.1);
            let r = scan_right_row(f, pos.0, pos.1);
            run_case(f, pass, pos, smooth, extra, &l, &r, out);
        }
    }
}

/// Kept for the existing tests: the Lower pass.
pub fn horizontal_records(f: &Flags, pos: (i32, i32), smooth: f32, extra: f32, out: &mut Vec<BlendRec>) {
    pass_records(f, Pass::Lower, pos, smooth, extra, out);
}

// ---------------------------------------------------------------------------
// Own-row run walks (original 0x18000e640 left, 0x18000ecf0 right). They walk the edge that lies
// above row `y` (between rows y-1 and y) and report the end with `y` = the row itself.
// ---------------------------------------------------------------------------

pub fn scan_left_row(f: &Flags, x: i32, y: i32) -> RunEnd {
    let e = scan_left(f, x, y - 1);
    RunEnd { x: e.x, y, class: e.class }
}

pub fn scan_right_row(f: &Flags, x: i32, y: i32) -> RunEnd {
    let e = scan_right(f, x, y - 1);
    RunEnd { x: e.x, y, class: e.class }
}

// ---------------------------------------------------------------------------
// Diagonal tracers (original 0x1800119f0, 0x180011af0, 0x180011bf0, 0x180011cf0, 0x180011e40, 0x180011f60).
// Each walks a 45° staircase from a pixel and returns the pixel where it stops. All six share one shape: a step limit,
// two start checks, then per step a few flag tests that either stop *before* the step (restore) or *after* it (keep).
// ---------------------------------------------------------------------------

/// 0x1800119f0: down-left, along the edge below row `y` (starts on row y+1, steps (x−1, y+1)).
pub fn trace_down_left(f: &Flags, x: i32, y: i32) -> (i32, i32) {
    let y1 = y + 1;
    if y1 >= f.h {
        return (x, y);
    }
    let max_steps = (f.h - y1 - 1).min(x);
    if max_steps == 0 || !f.flat(x, y1, 0) {
        return (x, y);
    }
    let (mut cx, mut row) = (x, y1);
    let mut steps = 0;
    loop {
        let (nx, nrow) = (cx - 1, row + 1);
        if !f.flat(nx, nrow, 1) || f.flat(nx, nrow, 3) || f.flat(nx, nrow - 1, 3) {
            break; // stop before the step
        }
        let left = f.flat(nx, nrow, 0);
        cx = nx;
        row = nrow;
        if !left {
            break;
        }
        steps += 1;
        if steps >= max_steps {
            break;
        }
    }
    (cx, row - 1)
}

/// 0x180011af0: down-right, along the edge below row `y` (steps (x+1, y+1)).
pub fn trace_down_right(f: &Flags, x: i32, y: i32) -> (i32, i32) {
    let y1 = y + 1;
    if y1 >= f.h {
        return (x, y);
    }
    let max_steps = (f.h - y1).min(f.w - x) - 1;
    if max_steps == 0 || !f.flat(x + 1, y1, 0) {
        return (x, y);
    }
    let (mut cx, mut row) = (x, y1);
    if max_steps > 0 {
        let mut steps = 0;
        loop {
            let (nx, nrow) = (cx + 1, row + 1);
            if !f.flat(nx, nrow, 1) || f.flat(nx, nrow, 2) || f.flat(nx, nrow - 1, 2) {
                break;
            }
            let more = f.flat(nx + 1, nrow, 0);
            cx = nx;
            row = nrow;
            if !more {
                break;
            }
            steps += 1;
            if steps >= max_steps {
                break;
            }
        }
    }
    (cx, row - 1)
}

/// 0x180011bf0: the same walk started on the pixel's own row (edge above row `y`); the result row is the walk's row itself.
pub fn trace_down_right_row(f: &Flags, x: i32, y: i32) -> (i32, i32) {
    let r = trace_down_right(f, x, y - 1);
    (r.0, r.1 + 1)
}

/// 0x180011e40: up-left (steps (x−1, y−1)), starting on row y.
pub fn trace_up_left(f: &Flags, x: i32, y: i32) -> (i32, i32) {
    let max_steps = x.min(y);
    if max_steps == 0 || f.flat(x, y, 2) || f.flat(x, y - 1, 2) {
        return (x, y);
    }
    let (mut cx, mut cy) = (x, y - 1); // `cy` = row examined next
    let mut steps = 0;
    loop {
        let nx = cx - 1;
        if !f.flat(nx, cy, 1) || !f.flat(cx, cy, 0) {
            return (cx, cy + 1); // restore
        }
        if f.flat(nx, cy, 2) {
            return (nx, cy); // stop after the step
        }
        // the original reads the next flag word with explicit bounds checks
        let beyond = cy - 1;
        let blocked = nx >= 0 && nx < f.w && beyond >= 0 && beyond < f.h && f.get(nx, beyond, 2);
        cx = nx;
        if blocked {
            return (cx, cy);
        }
        steps += 1;
        if steps >= max_steps {
            return (cx, cy);
        }
        cy -= 1;
    }
}

/// 0x180011cf0: up-left along the edge below row `y` (the same walk, one row lower; result row one lower).
pub fn trace_up_left_row(f: &Flags, x: i32, y: i32) -> (i32, i32) {
    if y + 1 >= f.h {
        return (x, y);
    }
    let r = trace_up_left(f, x, y + 1);
    (r.0, r.1 - 1)
}

/// 0x180011f60: up-right (steps (x+1, y−1)).
pub fn trace_up_right(f: &Flags, x: i32, y: i32) -> (i32, i32) {
    let y1 = y + 1;
    if y1 >= f.h {
        return (x, y);
    }
    let max_steps = y1.min(f.w - x - 1);
    if max_steps == 0 || f.flat(x, y1, 3) || f.flat(x, y, 3) {
        return (x, y);
    }
    let (mut cx, mut cy) = (x, y);
    if max_steps > 0 {
        let mut steps = 0;
        loop {
            let nx = cx + 1;
            if !f.flat(nx, cy, 0) || !f.flat(nx, cy, 1) {
                return (cx, cy); // restore
            }
            if f.flat(nx, cy, 3) {
                return (nx, cy - 1);
            }
            let up = cy - 1;
            if f.flat(nx, up, 3) {
                return (nx, cy - 1);
            }
            cx = nx;
            cy = up;
            steps += 1;
            if steps >= max_steps {
                return (cx, cy);
            }
        }
    }
    (cx, cy)
}

// ---------------------------------------------------------------------------
// 45° chain handlers. Each follows the diagonal through the pixel with two tracers, measures its length, classifies both
// ends (0..=3) and asks `diag_area` for the two cell areas; one record is emitted (the neighbour across the diagonal) with
// the second area scaled by Extra·0.25 + Smoothness.
// ---------------------------------------------------------------------------

use crate::smoother_geom::diag_area;

/// End class of the low-left end of a down-left diagonal (0x180012420: first half after the tracers).
fn diag_end_left(f: &Flags, d: (i32, i32), y1: i32) -> i32 {
    if d.0 == 0 {
        return 2;
    }
    if !f.flat(d.0, y1, 0) {
        return f.flat(d.0 - 1, y1, 1) as i32;
    }
    if f.flat(d.0 - 1, y1, 3) {
        return 0;
    }
    if y1 >= f.h - 1 || !f.flat(d.0, y1 + 1, 0) {
        return 2;
    }
    3
}

/// End class of the upper-right end of an up-right diagonal (0x180012420: second half).
fn diag_end_right(f: &Flags, u: (i32, i32), y1: i32) -> i32 {
    if u.0 == f.w - 1 {
        return 2;
    }
    if y1 == 0 || f.flat(u.0 + 1, y1 - 1, 0) {
        if f.flat(u.0, y1, 3) {
            return 0;
        }
        if y1 < 2 || !f.flat(u.0 + 1, y1 - 2, 0) {
            return 2;
        }
        return 3;
    }
    f.flat(u.0 + 1, y1, 1) as i32
}

/// 0x180012420.
fn chain_dl_ur_impl(f: &Flags, pos: (i32, i32), smooth: f32, extra: f32, out: &mut Vec<BlendRec>, corner: bool) -> bool {
    let d = trace_down_left(f, pos.0, pos.1);
    let u = trace_up_right(f, pos.0, pos.1);
    let total = u.0 - d.0 + 1;
    if total < 4 {
        if !corner {
            return false;
        }
        if f.flat(pos.0, pos.1 + 1, 3) {
            return false;
        }
        emit_corner(Corner::RightDown, (f.w, f.h), pos, smooth, 0.125, out);
        return true;
    }
    let ka = diag_end_left(f, d, d.1 + 1);
    let kb = diag_end_right(f, u, u.1 + 1);
    let (_o0, o1) = diag_area(total, pos.0 - d.0, ka, kb);
    let scale = extra * 0.25 + smooth;
    out.push(BlendRec { x: pos.0, y: pos.1 + 1, w: o1 * scale });
    true
}

/// End class of the upper-left end of an up-left diagonal (0x180013160: first half).
fn diag_end_ul(f: &Flags, l: (i32, i32), y1: i32) -> i32 {
    if l.0 == 0 {
        return 2;
    }
    if y1 != 0 && !f.flat(l.0, y1 - 1, 0) {
        return f.flat(l.0 - 1, y1, 1) as i32;
    }
    if f.flat(l.0, y1, 2) {
        return 0;
    }
    if y1 < 2 {
        return 2;
    }
    if f.flat(l.0, y1 - 2, 0) {
        3
    } else {
        2
    }
}

/// End class of the lower-right end of a down-right diagonal (0x180013160: second half).
fn diag_end_dr(f: &Flags, r: (i32, i32), y1: i32) -> i32 {
    if r.0 == f.w - 1 {
        return 2;
    }
    if !f.flat(r.0 + 1, y1, 0) {
        return f.flat(r.0 + 1, y1, 1) as i32;
    }
    if f.flat(r.0 + 1, y1, 2) {
        return 0;
    }
    if y1 >= f.h - 1 {
        return 2;
    }
    if f.flat(r.0 + 1, y1 + 1, 0) {
        3
    } else {
        2
    }
}

/// 0x180013160.
fn chain_ul_dr_impl(f: &Flags, pos: (i32, i32), smooth: f32, extra: f32, out: &mut Vec<BlendRec>, corner: bool) -> bool {
    let l = trace_up_left_row(f, pos.0, pos.1);
    let r = trace_down_right(f, pos.0, pos.1);
    let total = r.0 - l.0 + 1;
    if total < 4 {
        if !corner {
            return false;
        }
        if f.flat(pos.0, pos.1 + 1, 2) {
            return false;
        }
        emit_corner(Corner::LeftDown, (f.w, f.h), pos, smooth, 0.125, out);
        return true;
    }
    let ka = diag_end_dr(f, r, r.1 + 1);
    let kb = diag_end_ul(f, l, l.1 + 1);
    let (_o0, o1) = diag_area(total, r.0 - pos.0, ka, kb);
    let scale = extra * 0.25 + smooth;
    out.push(BlendRec { x: pos.0, y: pos.1 + 1, w: o1 * scale });
    true
}

/// 0x1800136e0: up-left diagonal plus a horizontal run to the right; emits the pixel above with the first area.
fn chain_ul_dr_row_impl(f: &Flags, pos: (i32, i32), smooth: f32, extra: f32, out: &mut Vec<BlendRec>, corner: bool) -> bool {
    let l = trace_up_left(f, pos.0, pos.1);
    let r = trace_down_right_row(f, pos.0, pos.1);
    let total = r.0 - l.0 + 1;
    if total < 4 {
        if !corner {
            return false;
        }
        if pos.0 >= f.w - 1 {
            return true;
        }
        if f.get(pos.0 + 1, pos.1, 2) {
            return false;
        }
        emit_corner(Corner::RightUp, (f.w, f.h), pos, smooth, 0.125, out);
        return true;
    }
    let ka = diag_end_dr(f, r, r.1);
    let kb = diag_end_ul(f, l, l.1);
    let (o0, _o1) = diag_area(total, r.0 - pos.0, ka, kb);
    let scale = extra * 0.25 + smooth;
    out.push(BlendRec { x: pos.0, y: pos.1 - 1, w: o0 * scale });
    true
}

// ---------------------------------------------------------------------------
// Corner emitters (0x180013d40 / 0x180013e00 / 0x1800145e0 / 0x180014690): the weight `w·smooth` is spread over the three
// neighbours of a corner: two side neighbours get 0.4, the diagonal one 0.2. Nothing is emitted when the corner lies on the
// image border it points at.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub enum Corner {
    /// 0x180013d40: left / below.
    LeftDown,
    /// 0x180013e00: right / below.
    RightDown,
    /// 0x1800145e0: left / above.
    LeftUp,
    /// 0x180014690: right / above.
    RightUp,
}

pub fn emit_corner(
    corner: Corner,
    size: (i32, i32),
    pos: (i32, i32),
    smooth: f32,
    w: f32,
    out: &mut Vec<BlendRec>,
) {
    let (dx, dy) = match corner {
        Corner::LeftDown => (-1, 1),
        Corner::RightDown => (1, 1),
        Corner::LeftUp => (-1, -1),
        Corner::RightUp => (1, -1),
    };
    let blocked_x = if dx < 0 { pos.0 == 0 } else { pos.0 == size.0 - 1 };
    let blocked_y = if dy < 0 { pos.1 == 0 } else { pos.1 == size.1 - 1 };
    if blocked_x || blocked_y {
        return;
    }
    let ws = w * smooth;
    let side = ws * 0.4;
    let diag = ws * 0.2;
    // Record order of the originals: left corners start with the horizontal neighbour, right corners with the vertical one.
    let horiz = BlendRec { x: pos.0 + dx, y: pos.1, w: side };
    let vert = BlendRec { x: pos.0, y: pos.1 + dy, w: side };
    let corner_rec = BlendRec { x: pos.0 + dx, y: pos.1 + dy, w: diag };
    if dx < 0 {
        out.extend([horiz, corner_rec, vert]);
    } else {
        out.extend([vert, corner_rec, horiz]);
    }
}

/// 0x18012420.
pub fn chain_dl_ur(f: &Flags, pos: (i32, i32), smooth: f32, extra: f32, out: &mut Vec<BlendRec>) -> bool {
    chain_dl_ur_impl(f, pos, smooth, extra, out, false)
}
/// Variant of the same handler that handles short chains with a corner emitter (0x18012150).
pub fn chain_dl_ur_corner(f: &Flags, pos: (i32, i32), smooth: f32, extra: f32, out: &mut Vec<BlendRec>) -> bool {
    chain_dl_ur_impl(f, pos, smooth, extra, out, true)
}

/// 0x18013160.
pub fn chain_ul_dr(f: &Flags, pos: (i32, i32), smooth: f32, extra: f32, out: &mut Vec<BlendRec>) -> bool {
    chain_ul_dr_impl(f, pos, smooth, extra, out, false)
}
/// Variant of the same handler that handles short chains with a corner emitter (0x18012ea0).
pub fn chain_ul_dr_corner(f: &Flags, pos: (i32, i32), smooth: f32, extra: f32, out: &mut Vec<BlendRec>) -> bool {
    chain_ul_dr_impl(f, pos, smooth, extra, out, true)
}

/// 0x180136e0.
pub fn chain_ul_dr_row(f: &Flags, pos: (i32, i32), smooth: f32, extra: f32, out: &mut Vec<BlendRec>) -> bool {
    chain_ul_dr_row_impl(f, pos, smooth, extra, out, false)
}
/// Variant of the same handler that handles short chains with a corner emitter (0x18013400).
pub fn chain_ul_dr_row_corner(f: &Flags, pos: (i32, i32), smooth: f32, extra: f32, out: &mut Vec<BlendRec>) -> bool {
    chain_ul_dr_row_impl(f, pos, smooth, extra, out, true)
}

/// 0x1800126c0: down-left + up-right diagonal through the pixel; emits the pixel above with the first area.
/// Short chains: a corner emitter on the left-up side (0x1800145e0).
fn chain_dl_ur_up_impl(f: &Flags, pos: (i32, i32), smooth: f32, extra: f32, out: &mut Vec<BlendRec>, corner: bool) -> bool {
    // The inlined walkers start one row higher than the shared tracers and report rows shifted by one.
    let d = trace_down_left(f, pos.0, pos.1 - 1);
    let d = (d.0, d.1 + 1);
    let u = trace_up_right(f, pos.0, pos.1 - 1);
    let u = (u.0, u.1 + 1);
    let total = u.0 - d.0 + 1;
    if total < 4 {
        if !corner {
            return false;
        }
        if pos.0 < 1 {
            return true;
        }
        if f.flat(pos.0 - 1, pos.1, 3) {
            return false;
        }
        emit_corner(Corner::LeftUp, (f.w, f.h), pos, smooth, 0.125, out);
        return true;
    }
    let ka = diag_end_left(f, d, d.1);
    let kb = diag_end_right(f, u, u.1);
    let (o0, _o1) = diag_area(total, pos.0 - d.0, ka, kb);
    let scale = extra * 0.25 + smooth;
    out.push(BlendRec { x: pos.0, y: pos.1 - 1, w: o0 * scale });
    true
}

/// 0x1800126c0.
pub fn chain_dl_ur_up_corner(f: &Flags, pos: (i32, i32), smooth: f32, extra: f32, out: &mut Vec<BlendRec>) -> bool {
    chain_dl_ur_up_impl(f, pos, smooth, extra, out, true)
}
/// 0x180012ac0.
pub fn chain_dl_ur_up(f: &Flags, pos: (i32, i32), smooth: f32, extra: f32, out: &mut Vec<BlendRec>) -> bool {
    chain_dl_ur_up_impl(f, pos, smooth, extra, out, false)
}

// ---------------------------------------------------------------------------
// Vertical-edge scans (transposed counterparts of `scan_left` / `scan_right`): they walk along a vertical edge — pixels whose
// "left" flag is set — and classify the end with the same `end_class` (0x180011670).
// ---------------------------------------------------------------------------

/// 0x18000e000 / 0x18000e1f0: walks up from `(x, y)` along the edge between columns `x-1` and `x`.
pub fn scan_up(f: &Flags, x: i32, y: i32) -> RunEnd {
    if x < 0 || x >= f.w || y < 0 || y >= f.h {
        return RunEnd { x, y, class: 0 };
    }
    let mut yi = y;
    if y >= 1 {
        let mut left_to_go = y;
        loop {
            if !f.flat(x, yi, 0) {
                yi += 1;
                break;
            }
            if f.flat(x, yi, 1) || f.flat(x - 1, yi, 1) {
                break;
            }
            yi -= 1;
            left_to_go -= 1;
            if left_to_go < 1 {
                break;
            }
        }
    }
    let above = yi >= 1 && f.flat(x, yi - 1, 0);
    let class = end_class(above, f.flat(x, yi, 1), f.flat(x - 1, yi, 1), f.flat(x - 1, yi, 3), f.flat(x, yi, 2));
    RunEnd { x, y: yi, class }
}

/// 0x18000e7c0: walks down from `(x, y + 1)` and returns the last pixel of the run.
pub fn scan_down(f: &Flags, x: i32, y: i32) -> RunEnd {
    if x < 0 || x >= f.w || y < 0 || y >= f.h {
        return RunEnd { x, y, class: 0 };
    }
    let mut yi = y + 1;
    let limit = f.h - 1;
    if yi < limit {
        while yi < limit {
            if !f.flat(x, yi, 0) || f.flat(x, yi, 1) || f.flat(x - 1, yi, 1) {
                break;
            }
            yi += 1;
        }
    }
    let end = yi - 1;
    if end >= limit {
        return RunEnd { x, y: end, class: 0 };
    }
    let (left_above, up_left) = if x >= 1 { (f.flat(x - 1, yi, 1), f.flat(x - 1, yi, 3)) } else { (false, false) };
    let class = end_class(f.flat(x, yi, 0), left_above, f.flat(x, yi, 1), up_left, f.flat(x, yi, 2));
    RunEnd { x, y: end, class }
}

/// 0x18000e4d0: [`scan_up`] along the edge to the right of column `x` (between `x` and `x + 1`); reports `x` itself.
pub fn scan_up_col(f: &Flags, x: i32, y: i32) -> RunEnd {
    let e = scan_up(f, x + 1, y);
    if x + 1 >= f.w {
        return e; // outside the frame the original reports the shifted column
    }
    RunEnd { x, y: e.y, class: e.class }
}

/// 0x18000eb70: [`scan_down`] along the edge to the right of column `x`; reports `x` itself.
pub fn scan_down_col(f: &Flags, x: i32, y: i32) -> RunEnd {
    let e = scan_down(f, x + 1, y);
    if x + 1 >= f.w {
        return e; // outside the frame the original reports the shifted column
    }
    RunEnd { x, y: e.y, class: e.class }
}

// ---------------------------------------------------------------------------
// Vertical-edge passes. The original carries transposed copies of the horizontal shape handlers; here the image is
// transposed instead (x <-> y, bit 0 <-> bit 1, bit 3 re-addressed) and the horizontal code is reused.
// ---------------------------------------------------------------------------

/// Transposed flag image: pixel `(x', y')` of the result is pixel `(y', x')` of the input.
pub fn transpose_flags(f: &Flags) -> Vec<u8> {
    let (w, h) = (f.w, f.h);
    let mut t = vec![0u8; (w * h * 4) as usize];
    for yp in 0..w {
        for xp in 0..h {
            // T(xp, yp) = F(yp, xp)
            let o = ((yp * h + xp) * 4) as usize;
            let (fx, fy) = (yp, xp);
            let src = |x: i32, y: i32, k: usize| -> u8 {
                if x < 0 || y < 0 || x >= w || y >= h {
                    0
                } else {
                    f.data[((y * w + x) * 4) as usize + k]
                }
            };
            t[o] = src(fx, fy, 1);
            t[o + 1] = src(fx, fy, 0);
            t[o + 2] = src(fx, fy, 2);
            t[o + 3] = src(fx - 1, fy + 1, 3);
        }
    }
    t
}

/// Runs one horizontal pass of the transposed image at `(y, x)` and maps the records back; records that fall outside the
/// frame (the original reads memory outside the image there) are dropped.
pub fn vertical_pass(t: &Flags, pass: Pass, pos: (i32, i32), smooth: f32, extra: f32, out: &mut Vec<BlendRec>) {
    let mut tmp = Vec::new();
    NO_WRAP.with(|c| c.set(true));
    pass_records(t, pass, (pos.1, pos.0), smooth, extra, &mut tmp);
    NO_WRAP.with(|c| c.set(false));
    for r in tmp {
        let (x, y) = (r.y, r.x);
        if x >= 0 && y >= 0 && x < t.h && y < t.w {
            out.push(BlendRec { x, y, w: r.w });
        }
    }
}

// ---------------------------------------------------------------------------
// Corner pieces (0x180013ec0 / 0x180014080 / 0x180014410 / 0x180014260): a horizontal and a vertical edge meet at the pixel.
// Both lengths are measured; if both are long the corner is left alone, otherwise a corner emitter spreads the weight
// (0.125 for a 3×3 corner, 0.5 otherwise).
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn corner_piece(
    f: &Flags,
    pos: (i32, i32),
    smooth: f32,
    hl: i32,
    vl: i32,
    blocked: bool,
    corner: Corner,
    out: &mut Vec<BlendRec>,
) {
    if hl >= 4 && vl >= 4 {
        return;
    }
    if hl >= 2 && vl >= 2 && blocked {
        return;
    }
    let w = if hl.min(vl) == 3 { 0.125 } else { 0.5 };
    emit_corner(corner, (f.w, f.h), pos, smooth, w, out);
}

/// 0x180013ec0: edge to the right + edge above → corner on the left/below side.
pub fn corner_right_up(f: &Flags, pos: (i32, i32), smooth: f32, out: &mut Vec<BlendRec>) {
    let (x, y) = pos;
    if y == f.h - 1 || x == 0 {
        return;
    }
    let r = scan_right(f, x, y);
    let u = scan_up(f, x, y);
    corner_piece(f, pos, smooth, r.x - x + 1, y - u.y + 1, f.flat(x, y + 1, 2), Corner::LeftDown, out);
}

/// 0x180014080: edge to the left + edge above (column to the right) → corner on the right/below side.
pub fn corner_left_up(f: &Flags, pos: (i32, i32), smooth: f32, out: &mut Vec<BlendRec>) {
    let (x, y) = pos;
    if y == f.h - 1 || x == f.w - 1 {
        return;
    }
    let l = scan_left(f, x, y);
    let u = scan_up_col(f, x, y);
    corner_piece(f, pos, smooth, x - l.x + 1, y - u.y + 1, f.flat(x, y + 1, 3), Corner::RightDown, out);
}

/// 0x180014410: edge to the left (row above) + edge below (column to the right) → corner on the right/above side.
pub fn corner_left_down(f: &Flags, pos: (i32, i32), smooth: f32, out: &mut Vec<BlendRec>) {
    let (x, y) = pos;
    if y == 0 || x == f.w - 1 {
        return;
    }
    let l = scan_left_row(f, x, y);
    let d = scan_down_col(f, x, y);
    corner_piece(f, pos, smooth, x - l.x + 1, d.y - y + 1, f.flat(x + 1, y, 2), Corner::RightUp, out);
}

/// 0x180014260: edge to the right (row above) + edge below → corner on the left/above side.
pub fn corner_right_down(f: &Flags, pos: (i32, i32), smooth: f32, out: &mut Vec<BlendRec>) {
    let (x, y) = pos;
    if y == f.h - 1 || x == 0 {
        return;
    }
    let r = scan_right_row(f, x, y);
    let d = scan_down(f, x, y);
    corner_piece(f, pos, smooth, r.x - x + 1, d.y - y + 1, f.flat(x - 1, y, 3), Corner::LeftUp, out);
}

// ---------------------------------------------------------------------------
// Pattern dispatch (original 0x18000d380): eight edge flags around the pixel select one of 55 cases; each case runs a short
// sequence of the routines above, some of them only when an earlier one declined (returned false).
// ---------------------------------------------------------------------------

/// Pattern number (0..=252) of pixel `(x, y)`, or `None` when the original does nothing (index above 252 cannot happen).
pub fn pattern_index(f: &Flags, x: i32, y: i32) -> usize {
    let flag = |k: usize| f.flat(x, y, k);
    let last_row = y >= f.h - 1;
    let right_free = x == f.w - 1 || !f.flat(x + 1, y, 0);
    let (mut below_left_ur, mut below_up, mut below_right_clear) = (false, false, true);
    if !last_row {
        if x >= 1 {
            below_left_ur = f.flat(x - 1, y + 1, 3);
        }
        below_up = f.flat(x, y + 1, 1);
        if x < f.w - 1 {
            below_right_clear = !f.flat(x + 1, y + 1, 2);
        }
    }
    let a = usize::from(!below_up) + 2 * usize::from(below_right_clear);
    let s = if below_left_ur { 0 } else { 2 } + usize::from(right_free);
    let t = s + 4 * a;
    16 * t + 8 * usize::from(!flag(0)) + 4 * usize::from(!flag(3)) + usize::from(!flag(2)) + 2 * usize::from(!flag(1))
}

/// Case number (0..=54) per pattern index; 54 = nothing to do.
pub const CASE_OF_PATTERN: [u8; 253] = [
    0, 1, 2, 3, 4, 5, 6, 5, 7, 8, 9, 10, 11, 12, 12, 12, 7, 13, 14, 15, 16, 15, 17, 15, 7, 7, 18, 18, 7, 18, 18, 18, 19, 20, 21, 22,
    23, 24, 6, 5, 25, 20, 22, 22, 25, 20, 26, 26, 27, 7, 14, 15, 16, 18, 17, 15, 7, 7, 18, 18, 7, 18, 18, 18, 2, 28, 2, 2, 29, 2, 2, 2,
    30, 31, 32, 32, 30, 31, 32, 32, 33, 33, 34, 34, 35, 35, 34, 34, 36, 36, 54, 54, 36, 54, 54, 54, 37, 31, 2, 32, 37, 32, 2, 32, 38,
    31, 32, 32, 38, 31, 32, 32, 39, 39, 34, 54, 40, 40, 34, 54, 36, 36, 54, 54, 36, 54, 54, 54, 41, 42, 43, 3, 44, 24, 45, 5, 46, 8, 9,
    10, 7, 18, 12, 12, 47, 47, 45, 48, 44, 44, 45, 48, 7, 7, 18, 18, 7, 18, 18, 18, 49, 24, 2, 32, 24, 24, 34, 5, 50, 20, 22, 22, 36,
    20, 26, 26, 39, 36, 45, 48, 44, 44, 45, 48, 36, 36, 54, 54, 36, 54, 54, 54, 51, 51, 2, 2, 35, 34, 34, 34, 50, 52, 32, 32, 50, 52,
    54, 54, 53, 53, 34, 34, 35, 35, 34, 34, 36, 36, 54, 54, 36, 54, 54, 54, 49, 49, 2, 32, 49, 49, 34, 54, 50, 52, 32, 32, 50, 52, 54,
    54, 39, 39, 34, 54, 40, 40, 34, 54, 36, 36, 54, 54, 36,
];

/// Everything the routines of one pixel need.
pub struct Pixel<'a> {
    pub f: &'a Flags<'a>,
    /// The transposed flag image (see [`transpose_flags`]), for the vertical passes.
    pub t: &'a Flags<'a>,
    pub pos: (i32, i32),
    pub smooth: f32,
    pub extra: f32,
    pub out: Vec<BlendRec>,
}

impl Pixel<'_> {
    fn lower(&mut self) {
        pass_records(self.f, Pass::Lower, self.pos, self.smooth, self.extra, &mut self.out);
    }
    fn upper(&mut self) {
        pass_records(self.f, Pass::Upper, self.pos, self.smooth, self.extra, &mut self.out);
    }
    /// 0x1800117d0: vertical edge on the left side of the pixel.
    fn vert_left(&mut self) {
        if self.pos.0 != 0 {
            vertical_pass(self.t, Pass::Upper, self.pos, self.smooth, self.extra, &mut self.out);
        }
    }
    /// 0x180011880: vertical edge on the right side of the pixel.
    fn vert_right(&mut self) {
        if self.pos.0 != self.f.w - 1 {
            vertical_pass(self.t, Pass::Lower, self.pos, self.smooth, self.extra, &mut self.out);
        }
    }
    fn corner(&mut self, c: Corner) {
        emit_corner(c, (self.f.w, self.f.h), self.pos, self.smooth, 0.125, &mut self.out);
    }
    /// Halves Smoothness for the corner piece that follows.
    fn halve(&mut self) {
        self.smooth *= 0.5;
    }
    /// 0x18000dd70: divides every record's weight by the number of records.
    fn normalise(&mut self) {
        let n = self.out.len() as f32;
        for r in &mut self.out {
            r.w /= n;
        }
    }
    fn chain_a(&mut self) -> bool {
        chain_dl_ur(self.f, self.pos, self.smooth, self.extra, &mut self.out)
    }
    fn chain_a_corner(&mut self) -> bool {
        chain_dl_ur_corner(self.f, self.pos, self.smooth, self.extra, &mut self.out)
    }
    fn chain_b(&mut self) -> bool {
        chain_ul_dr(self.f, self.pos, self.smooth, self.extra, &mut self.out)
    }
    fn chain_b_corner(&mut self) -> bool {
        chain_ul_dr_corner(self.f, self.pos, self.smooth, self.extra, &mut self.out)
    }
    fn chain_c(&mut self) -> bool {
        chain_ul_dr_row(self.f, self.pos, self.smooth, self.extra, &mut self.out)
    }
    fn chain_c_corner(&mut self) -> bool {
        chain_ul_dr_row_corner(self.f, self.pos, self.smooth, self.extra, &mut self.out)
    }
    fn chain_d(&mut self) -> bool {
        chain_dl_ur_up(self.f, self.pos, self.smooth, self.extra, &mut self.out)
    }
    fn chain_d_corner(&mut self) -> bool {
        chain_dl_ur_up_corner(self.f, self.pos, self.smooth, self.extra, &mut self.out)
    }

    /// Runs the routines of one case (0..=54).
    pub fn run_case(&mut self, case: u8) {
        use Corner::*;
        match case {
            0 => {
                self.corner(LeftUp);
                self.corner(RightUp);
                self.corner(RightDown);
                self.corner(LeftDown);
            }
            1 => {
                self.chain_c_corner();
                self.corner(RightDown);
                self.chain_b_corner();
            }
            2 => {
                self.vert_left();
                self.vert_right();
            }
            3 => {
                self.chain_b_corner();
                self.vert_right();
            }
            4 => {
                self.chain_d_corner();
                self.corner(LeftDown);
                self.chain_a_corner();
            }
            5 => {
                self.chain_b_corner();
                self.chain_a_corner();
            }
            6 => {
                self.chain_a_corner();
                self.vert_left();
            }
            7 => {
                self.upper();
                self.lower();
            }
            8 => {
                self.chain_c_corner();
                self.lower();
            }
            9 => {
                self.halve();
                corner_left_up(self.f, self.pos, self.smooth, &mut self.out);
            }
            10 => corner_left_up(self.f, self.pos, self.smooth, &mut self.out),
            11 => {
                if !self.chain_a() {
                    self.lower();
                }
                self.upper();
            }
            12 => {
                self.chain_a();
                self.lower();
                self.normalise();
            }
            13 => {
                if !self.chain_b() {
                    self.lower();
                }
                self.upper();
            }
            14 => {
                self.halve();
                corner_right_up(self.f, self.pos, self.smooth, &mut self.out);
            }
            15 => {
                self.chain_b();
                self.lower();
                self.normalise();
            }
            16 => {
                self.chain_d_corner();
                self.lower();
            }
            17 => corner_right_up(self.f, self.pos, self.smooth, &mut self.out),
            18 => self.lower(),
            19 => {
                self.chain_d_corner();
                self.corner(RightUp);
                self.chain_a_corner();
            }
            20 => {
                self.chain_c_corner();
                self.chain_a_corner();
            }
            21 => {
                if !self.chain_a() {
                    self.vert_right();
                }
                self.vert_left();
            }
            22 => {
                self.chain_a();
                self.vert_right();
                self.normalise();
            }
            23 => {
                self.chain_d_corner();
                self.chain_a_corner();
            }
            24 => {
                self.chain_d_corner();
                self.chain_a_corner();
                self.chain_c_corner();
                self.chain_b_corner();
            }
            25 => {
                self.upper();
                self.chain_a_corner();
            }
            26 => {
                self.chain_a_corner();
            }
            27 => {
                if !self.chain_d() {
                    self.upper();
                }
                self.lower();
            }
            28 => {
                if !self.chain_c() {
                    self.vert_right();
                }
                self.vert_left();
            }
            29 => {
                if !self.chain_d() {
                    self.vert_left();
                }
                self.vert_right();
            }
            30 => {
                self.halve();
                corner_left_down(self.f, self.pos, self.smooth, &mut self.out);
            }
            31 => {
                self.chain_c();
                self.vert_right();
                self.normalise();
            }
            32 => self.vert_right(),
            33 => {
                self.halve();
                corner_right_down(self.f, self.pos, self.smooth, &mut self.out);
            }
            34 => self.vert_left(),
            35 => {
                self.chain_d();
                self.vert_left();
                self.normalise();
            }
            36 => self.upper(),
            37 => {
                self.chain_d_corner();
                self.vert_right();
            }
            38 => corner_left_down(self.f, self.pos, self.smooth, &mut self.out),
            39 => {
                self.chain_d();
                self.upper();
                self.normalise();
            }
            40 => {
                self.chain_d_corner();
            }
            41 => {
                self.chain_c_corner();
                self.corner(LeftUp);
                self.chain_b_corner();
            }
            42 => {
                self.chain_c_corner();
                self.chain_b_corner();
            }
            43 => {
                if !self.chain_b() {
                    self.vert_left();
                }
                self.vert_right();
            }
            44 => {
                self.chain_d_corner();
                self.chain_b_corner();
            }
            45 => {
                self.chain_b();
                self.vert_left();
                self.normalise();
            }
            46 => {
                if !self.chain_c() {
                    self.upper();
                }
                self.lower();
            }
            47 => {
                self.upper();
                self.chain_b_corner();
            }
            48 => {
                self.chain_b_corner();
            }
            49 => {
                self.chain_d_corner();
                self.chain_c_corner();
            }
            50 => {
                self.chain_c();
                self.upper();
                self.normalise();
            }
            51 => {
                self.vert_left();
                self.chain_c_corner();
            }
            52 => {
                self.chain_c_corner();
            }
            53 => corner_right_down(self.f, self.pos, self.smooth, &mut self.out),
            _ => {}
        }
    }
}

/// Blend records of pixel `(x, y)`: `(neighbour x, neighbour y, weight)`, at most 12, all inside the frame.
/// `smooth_pct` / `extra_pct` are the Smoothness / Extra Smooth percentages.
pub fn pixel_records(f: &Flags, t: &Flags, x: i32, y: i32, smooth_pct: u32, extra_pct: u32, out: &mut Vec<(usize, usize, f32)>) {
    let smooth = smooth_pct as i32 as f32 / 100.0;
    let extra = extra_pct as i32 as f32 / 100.0;
    // The original skips everything when Smoothness is exactly zero (NaN takes the normal path).
    if smooth == 0.0 {
        return;
    }
    let idx = pattern_index(f, x, y);
    let Some(&case) = CASE_OF_PATTERN.get(idx) else { return };
    let mut px = Pixel { f, t, pos: (x, y), smooth, extra, out: Vec::new() };
    px.run_case(case);
    // The original aborts the whole pixel when a case wants a 13th record.
    if px.out.len() > 12 {
        return;
    }
    for r in px.out {
        if r.x >= 0 && r.y >= 0 && r.x < f.w && r.y < f.h {
            out.push((r.x as usize, r.y as usize, r.w));
        }
    }
}
