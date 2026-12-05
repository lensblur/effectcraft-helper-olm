// One 1-D pass of OLM Blur: a Gaussian-weighted average of premultiplied RGB along a row or a
// column, confined to runs of pixels whose alpha is not 0. This is a line-for-line port of
// `default_pixel` / `legacy_pixel` in src/cpu.rs, which is the reference; keep them in step.
//
// One invocation per output pixel. Neighbouring invocations in x read neighbouring memory in
// both directions, so the vertical pass is coalesced too.

struct Params {
    width: u32,
    height: u32,
    radius: u32,
    horizontal: u32, // 1: blur along x, 0: along y
    legacy: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
// kern[k] is the weight of a pixel k away from the centre (radius + 1 entries).
@group(0) @binding(3) var<storage, read> kern: array<f32>;

// ---- Legacy mode: the original's "previous colour" carries over from pixel to pixel ----------
// (see `incoming_prev` in src/cpu.rs). It matters only for pixels at index 0 of their line, so
// only those walk back through the scan order to find it.

// Start of the band (six per axis, the last takes the remainder) that holds index i of length n.
fn band_start(i: u32, n: u32) -> u32 {
    let n6 = n / 6u;
    if (n6 == 0u) {
        return 0u;
    }
    return min(i / n6, 5u) * n6;
}

// The last colour sampled by the legacy window of a valid pixel; .w is 1.0 if it sampled anything.
fn last_sample(base: u32, stride: u32, t: u32, len: u32, r: u32) -> vec4<f32> {
    var last = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    if (t >= 1u) {
        let nl = min(r, t - 1u);
        for (var k = 0u; k <= nl; k = k + 1u) {
            let p = src[base + (t - k) * stride];
            if (p.a == 0.0) {
                break;
            }
            last = vec4<f32>(p.rgb, 1.0);
        }
    }
    let nr = min(r, len - 1u - t);
    for (var k = 1u; k <= nr; k = k + 1u) {
        let p = src[base + (t + k) * stride];
        if (p.a == 0.0) {
            break;
        }
        last = vec4<f32>(p.rgb, 1.0);
    }
    return last;
}

fn incoming_prev(x0: u32, y0: u32, horiz: bool, r: u32) -> vec3<f32> {
    let w = P.width;
    let h = P.height;
    if (horiz) {
        // Pixel (0, y0): earlier pixels of the band's rows, at most 8 rows back.
        let idx = y0 * w;
        let start = band_start(y0, h) * w;
        var floor_idx = start;
        if (idx > start + 8u * w) {
            floor_idx = idx - 8u * w;
        }
        var j = idx;
        loop {
            if (j <= floor_idx) {
                break;
            }
            j = j - 1u;
            if (src[j].a == 0.0) {
                continue;
            }
            let xj = j % w;
            let s = last_sample(j - xj, 1u, xj, w, r);
            if (s.w != 0.0) {
                return s.xyz;
            }
        }
    } else {
        // Pixel (x0, 0): earlier pixels of row 0 inside the column band.
        let start = band_start(x0, w);
        var xj = x0;
        loop {
            if (xj <= start) {
                break;
            }
            xj = xj - 1u;
            if (src[xj].a == 0.0) {
                continue;
            }
            let s = last_sample(xj, w, 0u, h, r);
            if (s.w != 0.0) {
                return s.xyz;
            }
        }
    }
    return vec3<f32>(-1.0, -1.0, -1.0);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = P.width;
    let h = P.height;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let centre = src[idx];

    // Mask: alpha != 0 (NaN counts as valid). Invalid pixels are copied through.
    if (centre.a == 0.0) {
        dst[idx] = centre;
        return;
    }

    let horiz = P.horizontal != 0u;
    let stride = select(w, 1u, horiz);
    let t = select(gid.y, gid.x, horiz);
    let len = select(h, w, horiz);
    let base = idx - t * stride;
    let r = P.radius;

    var acc = vec3<f32>(0.0, 0.0, 0.0);
    var wsum = 0.0;

    if (P.legacy == 0u) {
        // Outward to the left, centre included; stop at the first invalid pixel.
        let nl = min(r, t);
        for (var k = 0u; k <= nl; k = k + 1u) {
            let p = src[base + (t - k) * stride];
            if (p.a == 0.0) {
                break;
            }
            let wt = kern[k];
            wsum = wsum + wt;
            acc = acc + p.rgb * wt;
        }
        // Then to the right, centre excluded.
        let nr = min(r, len - 1u - t);
        for (var k = 1u; k <= nr; k = k + 1u) {
            let p = src[base + (t + k) * stride];
            if (p.a == 0.0) {
                break;
            }
            let wt = kern[k];
            wsum = wsum + wt;
            acc = acc + p.rgb * wt;
        }
        let inv = select(1.0 / wsum, 0.0, wsum == 0.0);
        dst[idx] = vec4<f32>(acc * inv, centre.a);
    } else {
        // Legacy window: position 0 of the line is never sampled, and if every sampled colour
        // equals the previous one (carried over from the previous pixel), or nothing was
        // sampled, the pixel is copied. For t >= 1 the centre is the first sample, so the
        // carried value cannot change the picture; only t == 0 looks it up.
        var same = true;
        var prev = vec3<f32>(-1.0, -1.0, -1.0);
        if (t == 0u) {
            prev = incoming_prev(gid.x, gid.y, horiz, r);
        }
        if (t >= 1u) {
            let nl = min(r, t - 1u);
            for (var k = 0u; k <= nl; k = k + 1u) {
                let p = src[base + (t - k) * stride];
                if (p.a == 0.0) {
                    break;
                }
                let wt = kern[k];
                wsum = wsum + wt;
                acc = acc + p.rgb * wt;
                if (!(p.r == prev.x && p.g == prev.y && p.b == prev.z)) {
                    same = false;
                }
                prev = p.rgb;
            }
        }
        let nr = min(r, len - 1u - t);
        for (var k = 1u; k <= nr; k = k + 1u) {
            let p = src[base + (t + k) * stride];
            if (p.a == 0.0) {
                break;
            }
            let wt = kern[k];
            wsum = wsum + wt;
            acc = acc + p.rgb * wt;
            if (!(p.r == prev.x && p.g == prev.y && p.b == prev.z)) {
                same = false;
            }
            prev = p.rgb;
        }
        if (same) {
            dst[idx] = centre;
        } else {
            let inv = select(1.0 / wsum, 1.0, wsum == 0.0);
            dst[idx] = vec4<f32>(acc * inv, centre.a);
        }
    }
}
