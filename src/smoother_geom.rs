//! Geometry kernels of the Smoother 2 engine (areas of a line crossing pixel cells), decoded from the original.
//! Every float operation keeps the order of the original so that results are bit-identical.
#![allow(dead_code)]

/// `cvttss2si`: truncate toward zero; out-of-range and NaN give the "integer indefinite" value i32::MIN.
fn cvtt(v: f32) -> i32 {
    if v.is_nan() || v >= 2147483648.0 || v < -2147483648.0 {
        i32::MIN
    } else {
        v as i32
    }
}

/// The original's floor: truncate, then step down by one for negative values with a fractional part.
fn floor_i(v: f32) -> i32 {
    let t = cvtt(v);
    if v >= 0.0 {
        return t;
    }
    let neg = -v;
    let tn = cvtt(neg);
    t - ((neg > tn as f32) as i32)
}

/// Class 0..=3 of `floor(v)`: <= -2 → 3, -1 → 2, 0 → 1, >= 1 → 0.
fn class_of_floor(fl: i32) -> i32 {
    if fl <= -2 {
        3
    } else if fl == -1 {
        2
    } else if fl == 0 {
        1
    } else {
        0
    }
}

/// 0x180014820: areas that the segment P→Q cuts out of the two cells in column n+1 (rows n and n+1 region), as `(out0, out1)`.
/// Returns (0, 0) for a horizontal or vertical segment.
pub fn cell_areas(p: (f32, f32), q: (f32, f32), n: i32) -> (f32, f32) {
    let (px, py) = p;
    let (qx, qy) = q;
    let dy = qy - py;
    let dx = qx - px;
    if dy == 0.0 || dx == 0.0 {
        return (0.0, 0.0);
    }
    let one = 1.0f32;
    let half = 0.5f32;
    let m = (n as f32) + one;
    let m1 = m + one;
    // where the line meets the grid lines y = m-1, m, m+1 (xc, xa, xb) and x = m, m+1 (ya, yb)
    let xa = ((m - py) * dx) / dy + px;
    let ya = ((m - px) * dy) / dx + py;
    let xc = (((m - one) - py) * dx) / dy + px;
    let xb = ((m1 - py) * dx) / dy + px;
    let yb = ((m1 - px) * dy) / dx + py;
    let cls_a = class_of_floor(floor_i(ya - m));
    let cls_b = class_of_floor(floor_i(yb - m));
    let ya_f = ya - floor_i(ya) as f32;
    let yb_f = yb - floor_i(yb) as f32;

    let (mut o0, mut o1): (f32, f32);
    match cls_a {
        3 => match cls_b {
            2 => {
                o0 = one - ((m1 - xc) * yb_f) * half;
                o1 = 0.0;
            }
            1 => {
                o0 = (xc + xa) * half - m;
                o1 = ((m1 - xa) * yb_f) * half;
            }
            0 => {
                o0 = (xc + xa) * half - m;
                o1 = m1 - (xa + xb) * half;
            }
            _ => {
                o0 = one;
                o1 = 0.0;
            }
        },
        2 => match cls_b {
            2 => {
                o0 = one - (yb_f + ya_f) * half;
                o1 = 0.0;
            }
            1 => {
                o0 = ((xa - m) * (one - ya_f)) * half;
                o1 = ((m1 - xa) * yb_f) * half;
            }
            0 => {
                o0 = ((xa - m) * (one - ya_f)) * half;
                o1 = m1 - (xa + xb) * half;
            }
            _ => {
                o0 = one - ((xc - m) * ya_f) * half;
                o1 = 0.0;
            }
        },
        1 => match cls_b {
            2 => {
                o0 = ((m1 - xa) * (one - yb_f)) * half;
                o1 = ((xa - m) * ya_f) * half;
            }
            1 => {
                o0 = 0.0;
                o1 = (yb_f + ya_f) * half;
            }
            0 => {
                o0 = 0.0;
                o1 = one - ((xb - m) * (one - ya_f)) * half;
            }
            _ => {
                o0 = m1 - (xc + xa) * half;
                o1 = ((xa - m) * ya_f) * half;
            }
        },
        _ => match cls_b {
            2 => {
                o0 = ((m1 - xb) * (one - yb_f)) * half;
                o1 = (xa + xb) * half - m;
            }
            1 => {
                o0 = 0.0;
                o1 = one - ((m - xb) * (one - yb_f)) * half;
            }
            0 => {
                o0 = 0.0;
                o1 = one;
            }
            _ => {
                o0 = m1 - (xc + xa) * half;
                o1 = (xa + xb) * half - m;
            }
        },
    }
    // the segment must actually reach the column (px <= m) and the following column (qx >= m+1)
    if px > m {
        o0 = 0.0;
    }
    if m1 > qx {
        o1 = 0.0;
    }
    (o0, o1)
}

/// 0x180014ce0: like [`cell_areas`], but for a "two-line" edge: the segment starts on line AB (left of the crossing
/// of AB and CD) or on CD (right of it), runs over the column [n+1, n+2], and is cut by the end points A and D.
pub fn cell_areas2(a: (f32, f32), b: (f32, f32), c: (f32, f32), d: (f32, f32), n: i32) -> (f32, f32) {
    let one = 1.0f32;
    let dx1 = b.0 - a.0;
    let dy1 = b.1 - a.1;
    let dx2 = d.0 - c.0;
    let dy2 = d.1 - c.1;
    let m = (n as f32) + one;
    let m1 = m + one;
    // x where the two lines cross
    let num = ((a.0 / dx1) * dy1 - a.1) - ((c.0 / dx2) * dy2 - c.1);
    let den = dy1 / dx1 - dy2 / dx2;
    let xs = num / den;
    let y_m = if !(xs > m) { ((m - c.0) / dx2) * dy2 + c.1 } else { ((m - a.0) / dx1) * dy1 + a.1 };
    let y_m1 = if !(xs > m1) { ((m1 - c.0) / dx2) * dy2 + c.1 } else { ((m1 - a.0) / dx1) * dy1 + a.1 };
    let mut p = (m, y_m);
    let mut q = (m1, y_m1);
    if a.0 > m {
        p = a;
    } else if m1 > d.0 {
        q = d;
    }
    cell_areas(p, q, n)
}

/// 0x180013970: areas of the 45° ramp polygon for one pixel; `s` = distance along the diagonal, `n` = cell column,
/// `ka`, `kb` = the two end classes (0..=3) selecting one of 16 shapes. Returns (0, 0) for an unknown key.
pub fn diag_area(s: i32, n: i32, ka: i32, kb: i32) -> (f32, f32) {
    let key = kb + 4 * ka;
    if !(0..=15).contains(&key) {
        return (0.0, 0.0);
    }
    let sf = s as f32;
    let (one, half, two, onehalf) = (1.0f32, 0.5f32, 2.0f32, 1.5f32);
    let z = 0.0f32;
    // 14820 shapes: segment P→Q
    let seg = |p: (f32, f32), q: (f32, f32)| cell_areas(p, q, n);
    // two-line shapes with the original's pointer orders
    let p2 = |pt: [(f32, f32); 4]| cell_areas2(pt[0], pt[1], pt[2], pt[3], n);
    match key {
        0 => seg((onehalf, one), (sf + half, sf + z)),
        1 => seg((onehalf, one), (sf + one, sf + z)),
        2 => p2([(onehalf, one), (sf + two, sf + one), (one, z), (sf + one, sf + half)]),
        3 => p2([(onehalf, one), (sf + two, sf + one), (one, z), (sf + one, sf + one)]),
        4 => seg((one, one), (sf + half, sf + z)),
        5 => seg((one, one), (sf + one, sf + z)),
        6 => p2([(one, one), (sf + two, sf + one), (one, z), (sf + one, sf + half)]),
        7 => p2([(one, one), (sf + two, sf + one), (one, z), (sf + one, sf + one)]),
        8 => {
            // pointer order reversed: A = pt3, B = pt2, C = pt1, D = pt0
            let pt0 = (sf + half, sf + z);
            let pt1 = (z, z);
            let pt2 = (sf + one, sf + one);
            let pt3 = (one, half);
            cell_areas2(pt3, pt2, pt1, pt0, n)
        }
        9 => p2([(one, half), (sf + one, sf + one), (z, z), (sf + one, sf + z)]),
        10 => seg((one, half), (sf + one, sf + half)),
        11 => seg((one, half), (sf + one, sf + one)),
        12 => p2([(one, z), (sf + one, sf + one), (z, z), (sf + half, sf + z)]),
        13 => p2([(one, z), (sf + one, sf + one), (z, z), (sf + one, sf + z)]),
        14 => seg((one, z), (sf + one, sf + half)),
        _ => seg((one, z), (sf + one, sf + one)),
    }
}
