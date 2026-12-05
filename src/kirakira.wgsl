// OLM KiraKira (GPU). Every entry point is one pass; the host (kirakira_gpu.rs) chains them.
// Bindings: 0 uniform (32 words), 1 source (read), 2 destination (read_write), 3 aux (read: tables / kernel / directions).
// Integer words are raw u32, float words are bitcast. Matches the CPU reference in kirakira.rs.

@group(0) @binding(0) var<uniform> P: array<vec4<u32>, 8>;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<storage, read> aux: array<f32>;

fn U(i: u32) -> u32 { return P[i >> 2u][i & 3u]; }
fn F(i: u32) -> f32 { return bitcast<f32>(U(i)); }

fn refl(i0: i32, n: i32) -> i32 {
    if (n == 1) { return 0; }
    var i = i0;
    for (var k = 0; k < 4096; k = k + 1) {
        if (i < 0) { i = -i; } else if (i >= n) { i = 2 * (n - 1) - i; } else { break; }
    }
    return clamp(i, 0, n - 1);
}

fn clamp01(x: f32) -> f32 { return max(min(x, 1.0), 0.0); }

fn fadef(v: f32, s: f32, f: f32) -> f32 {
    if (v == 0.0) { return 0.0; }
    if (v > f) { return pow(v, s); }
    let q = v / f;
    return q * q * pow(f, s);
}

fn powc(x: f32, e: f32) -> f32 {
    if (x <= 0.0) { return 0.0; }
    return pow(x, e);
}

// u0 w, u1 h, u2 n, u3 channel (0 alpha, 1 luminance, 2 rgb, 3 brightness), f4 s1, f5 e, f6 fade. src = frame (premultiplied rgba), dst = extracted
@compute @workgroup_size(8, 8, 1)
fn k_extract(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = U(0u); let h = U(1u);
    if (g.x >= w || g.y >= h) { return; }
    let n = U(2u); let ch = U(3u);
    let p = g.y * w + g.x;
    let a = src[p * 4u + 3u];
    var r = 0.0; var gg = 0.0; var b = 0.0;
    if (a > 0.0) {
        let inv = 1.0 / a;
        r = src[p * 4u] * inv; gg = src[p * 4u + 1u] * inv; b = src[p * 4u + 2u] * inv;
    }
    if (ch == 0u) {
        dst[p] = powc(a, F(4u));
    } else if (ch == 1u) {
        let l = 0.2126 * r + 0.7152 * gg + 0.0722 * b;
        dst[p] = fadef(l, F(4u), F(6u)) * a;
    } else if (ch == 3u) {
        let m = max(r, max(gg, b));
        dst[p] = fadef(m, F(4u), F(6u)) * a;
    } else {
        let e = F(5u);
        dst[p * 4u] = powc(r, e) * a;
        dst[p * 4u + 1u] = powc(gg, e) * a;
        dst[p * 4u + 2u] = powc(b, e) * a;
        dst[p * 4u + 3u] = a;
    }
}

// u0 w, u1 h, u2 n, u3 cw, u4 ch, u5 ox, u6 oy. src = image, dst = zero canvas with the image in it
@compute @workgroup_size(8, 8, 1)
fn k_canvas(@builtin(global_invocation_id) g: vec3<u32>) {
    let cw = U(3u); let ch = U(4u);
    if (g.x >= cw || g.y >= ch) { return; }
    let w = U(0u); let h = U(1u); let n = U(2u); let ox = U(5u); let oy = U(6u);
    let inside = g.x >= ox && g.y >= oy && g.x < ox + w && g.y < oy + h;
    for (var c = 0u; c < n; c = c + 1u) {
        var v = 0.0;
        if (inside) { v = src[((g.y - oy) * w + (g.x - ox)) * n + c]; }
        dst[(g.y * cw + g.x) * n + c] = v;
    }
}

// u0 cw, u1 ch, u2 n. aux = [ad(cw) | bd(cw) | x0(ch) | y0(ch)] as i32 bits. Fixed-point bilinear warp, 0 outside
@compute @workgroup_size(8, 8, 1)
fn k_warp(@builtin(global_invocation_id) g: vec3<u32>) {
    let cw = U(0u); let ch = U(1u); let n = U(2u);
    if (g.x >= cw || g.y >= ch) { return; }
    let ad = bitcast<i32>(aux[g.x]);
    let bd = bitcast<i32>(aux[cw + g.x]);
    let x0 = bitcast<i32>(aux[2u * cw + g.y]);
    let y0 = bitcast<i32>(aux[2u * cw + ch + g.y]);
    let xx = (x0 + ad) >> 5u;
    let yy = (y0 + bd) >> 5u;
    let xi = xx >> 5u; let yi = yy >> 5u;
    let o = (g.y * cw + g.x) * n;
    let wi = i32(cw); let hi = i32(ch);
    if (xi < -1 || yi < -1 || xi >= wi || yi >= hi) {
        for (var c = 0u; c < n; c = c + 1u) { dst[o + c] = 0.0; }
        return;
    }
    let fx = f32(xx & 31) / 32.0;
    let fy = f32(yy & 31) / 32.0;
    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    let in0x = xi >= 0 && xi < wi; let in1x = xi + 1 >= 0 && xi + 1 < wi;
    let in0y = yi >= 0 && yi < hi; let in1y = yi + 1 >= 0 && yi + 1 < hi;
    for (var c = 0u; c < n; c = c + 1u) {
        var a = 0.0; var b = 0.0; var d = 0.0; var e = 0.0;
        if (in0x && in0y) { a = src[(u32(yi) * cw + u32(xi)) * n + c]; }
        if (in1x && in0y) { b = src[(u32(yi) * cw + u32(xi + 1)) * n + c]; }
        if (in0x && in1y) { d = src[(u32(yi + 1) * cw + u32(xi)) * n + c]; }
        if (in1x && in1y) { e = src[(u32(yi + 1) * cw + u32(xi + 1)) * n + c]; }
        dst[o + c] = a * w00 + b * w10 + d * w01 + e * w11;
    }
}

fn kadd(s: ptr<function, f32>, comp: ptr<function, f32>, v: f32) {
    let y = v - *comp;
    let t = *s + y;
    *comp = (t - *s) - y;
    *s = t;
}

// Horizontal box sum along rows, one thread per (row, channel). u0 rowlen, u1 rows, u2 n, u3 kw, f4 norm
@compute @workgroup_size(64, 1, 1)
fn k_hbox(@builtin(global_invocation_id) g: vec3<u32>) {
    let len = i32(U(0u)); let rows = U(1u); let n = U(2u); let kw = i32(U(3u));
    if (g.x >= rows * n) { return; }
    let row = g.x / n; let c = g.x % n;
    let base = row * U(0u) * n;
    let ax = kw / 2;
    let norm = F(4u);
    var s = 0.0; var comp = 0.0;
    for (var k = 0; k < kw; k = k + 1) { kadd(&s, &comp, src[base + u32(refl(-ax + k, len)) * n + c]); }
    dst[base + c] = s * norm;
    for (var x = 1; x < len; x = x + 1) {
        kadd(&s, &comp, src[base + u32(refl(x - ax + kw - 1, len)) * n + c]);
        kadd(&s, &comp, -src[base + u32(refl(x - 1 - ax, len)) * n + c]);
        dst[base + u32(x) * n + c] = s * norm;
    }
}

// Vertical box sum down columns, one thread per (column, channel). u0 w, u1 h, u2 n, u3 kh, f4 norm
@compute @workgroup_size(64, 1, 1)
fn k_vbox(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = U(0u); let h = i32(U(1u)); let n = U(2u); let kh = i32(U(3u));
    if (g.x >= w * n) { return; }
    let col = g.x / n; let c = g.x % n;
    let ay = kh / 2;
    let norm = F(4u);
    let stride = w * n;
    var s = 0.0; var comp = 0.0;
    for (var k = 0; k < kh; k = k + 1) { kadd(&s, &comp, src[u32(refl(-ay + k, h)) * stride + col * n + c]); }
    dst[col * n + c] = s * norm;
    for (var y = 1; y < h; y = y + 1) {
        kadd(&s, &comp, src[u32(refl(y - ay + kh - 1, h)) * stride + col * n + c]);
        kadd(&s, &comp, -src[u32(refl(y - 1 - ay, h)) * stride + col * n + c]);
        dst[u32(y) * stride + col * n + c] = s * norm;
    }
}

// Per-pixel box sums for short kernels (many more threads than one-per-row). u0 rowlen, u1 rows, u2 n, u3 kw, f4 norm, u31 row0
@compute @workgroup_size(8, 8, 1)
fn k_hbox_px(@builtin(global_invocation_id) g: vec3<u32>) {
    let len = U(0u); let rows = U(1u); let n = U(2u); let kw = i32(U(3u));
    let y = g.y + U(31u);
    if (g.x >= len || y >= rows) { return; }
    let ax = kw / 2;
    let norm = F(4u);
    let base = y * len * n;
    for (var c = 0u; c < n; c = c + 1u) {
        var s = 0.0;
        let x0 = i32(g.x) - ax;
        if (x0 >= 0 && x0 + kw <= i32(len)) {
            // window fully inside: same order of additions, no reflection needed
            var idx = base + u32(x0) * n + c;
            for (var k = 0; k < kw; k = k + 1) { s = s + src[idx]; idx = idx + n; }
        } else {
            for (var k = 0; k < kw; k = k + 1) { s = s + src[base + u32(refl(x0 + k, i32(len))) * n + c]; }
        }
        dst[base + g.x * n + c] = s * norm;
    }
}

// u0 w, u1 h, u2 n, u3 kh, f4 norm, u31 row0
@compute @workgroup_size(8, 8, 1)
fn k_vbox_px(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = U(0u); let h = U(1u); let n = U(2u); let kh = i32(U(3u));
    let y = g.y + U(31u);
    if (g.x >= w || y >= h) { return; }
    let ay = kh / 2;
    let norm = F(4u);
    for (var c = 0u; c < n; c = c + 1u) {
        var s = 0.0;
        let y0 = i32(y) - ay;
        if (y0 >= 0 && y0 + kh <= i32(h)) {
            var idx = (u32(y0) * w + g.x) * n + c;
            let step = w * n;
            for (var k = 0; k < kh; k = k + 1) { s = s + src[idx]; idx = idx + step; }
        } else {
            for (var k = 0; k < kh; k = k + 1) { s = s + src[(u32(refl(y0 + k, i32(h))) * w + g.x) * n + c]; }
        }
        dst[(y * w + g.x) * n + c] = s * norm;
    }
}

// Horizontal convolution with aux[0..ks). u0 rowlen, u1 rows, u2 n, u3 ks, u31 row0
@compute @workgroup_size(8, 8, 1)
fn k_hconv(@builtin(global_invocation_id) g: vec3<u32>) {
    let len = U(0u); let rows = U(1u); let n = U(2u); let ks = U(3u);
    let y = g.y + U(31u);
    if (g.x >= len || y >= rows) { return; }
    let rx = i32(ks / 2u);
    let base = y * len * n;
    for (var c = 0u; c < n; c = c + 1u) {
        var s = 0.0;
        let x0 = i32(g.x) - rx;
        if (x0 >= 0 && x0 + i32(ks) <= i32(len)) {
            var idx = base + u32(x0) * n + c;
            for (var k = 0u; k < ks; k = k + 1u) { s = s + aux[k] * src[idx]; idx = idx + n; }
        } else {
            for (var k = 0u; k < ks; k = k + 1u) {
                s = s + aux[k] * src[base + u32(refl(x0 + i32(k), i32(len))) * n + c];
            }
        }
        dst[base + g.x * n + c] = s;
    }
}

// Vertical convolution with aux[0..ks). u0 w, u1 h, u2 n, u3 ks, u31 row0
@compute @workgroup_size(8, 8, 1)
fn k_vconv(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = U(0u); let h = U(1u); let n = U(2u); let ks = U(3u);
    let y = g.y + U(31u);
    if (g.x >= w || y >= h) { return; }
    let ry = i32(ks / 2u);
    for (var c = 0u; c < n; c = c + 1u) {
        var s = 0.0;
        let y0 = i32(y) - ry;
        if (y0 >= 0 && y0 + i32(ks) <= i32(h)) {
            var idx = (u32(y0) * w + g.x) * n + c;
            let step = w * n;
            for (var k = 0u; k < ks; k = k + 1u) { s = s + aux[k] * src[idx]; idx = idx + step; }
        } else {
            for (var k = 0u; k < ks; k = k + 1u) {
                s = s + aux[k] * src[(u32(refl(y0 + i32(k), i32(h))) * w + g.x) * n + c];
            }
        }
        dst[(y * w + g.x) * n + c] = s;
    }
}

// Exponential (two-sided IIR) blur along rows. u0 rowlen, u1 rows, u2 n, u3 bug flag (channel 0 stays unblurred when n > 1), f4 a, f5 b
@compute @workgroup_size(64, 1, 1)
fn k_hexp(@builtin(global_invocation_id) g: vec3<u32>) {
    let len = U(0u); let rows = U(1u); let n = U(2u);
    if (g.x >= rows * n) { return; }
    let row = g.x / n; let c = g.x % n;
    let base = row * len * n;
    if (n > 1u && c == 0u && U(3u) != 0u) {
        for (var x = 0u; x < len; x = x + 1u) { dst[base + x * n] = src[base + x * n]; }
        return;
    }
    let a = F(4u); let b = F(5u);
    var f = 0.0;
    dst[base + c] = 0.0;
    for (var x = 1u; x < len; x = x + 1u) {
        f = b * src[base + (x - 1u) * n + c] + a * f;
        dst[base + x * n + c] = f;
    }
    var gv = 0.0;
    for (var xr = len; xr > 0u; xr = xr - 1u) {
        let x = xr - 1u;
        if (x + 1u < len) { gv = b * src[base + (x + 1u) * n + c] + a * gv; }
        dst[base + x * n + c] = dst[base + x * n + c] + gv;
    }
}

// Copies the w x h window at (ox, oy) of a cw-wide canvas into aux-style direction storage at word offset u7.
// u0 cw, u1 ch, u2 n, u3 w, u4 h, u5 ox, u6 oy, u7 offset
@compute @workgroup_size(8, 8, 1)
fn k_crop(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = U(3u); let h = U(4u);
    if (g.x >= w || g.y >= h) { return; }
    let cw = U(0u); let n = U(2u);
    let o = U(7u) + (g.y * w + g.x) * n;
    let s = ((g.y + U(6u)) * cw + g.x + U(5u)) * n;
    for (var c = 0u; c < n; c = c + 1u) { dst[o + c] = src[s + c]; }
}

// Combine the directions and merge with the source. src = frame (premultiplied), aux = directions, dst = result (premultiplied)
// u0 w, u1 h, u2 n, u3 rgb flag, u4 merge (0 premultiply, 1 add), u5 active mask, f6 gain, f7 glow opacity, f8 source opacity,
// f9..13 1/v per direction, f14..28 colours (r, g, b per direction)
@compute @workgroup_size(8, 8, 1)
fn k_compose(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = U(0u); let h = U(1u);
    if (g.x >= w || g.y >= h) { return; }
    let n = U(2u); let rgb = U(3u) != 0u; let merge = U(4u); let mask = U(5u);
    let gain = F(6u); let gop = F(7u); let sop = F(8u);
    let p = g.y * w + g.x;
    var r = 0.0; var gg = 0.0; var b = 0.0; var a = 0.0;
    for (var i = 0u; i < 5u; i = i + 1u) {
        if ((mask & (1u << i)) == 0u) { continue; }
        let base = (i * w * h + p) * n;
        if (rgb) {
            let al = aux[base + 3u];
            if (al >= 0.001) {
                let inv = 1.0 / al;
                let k = clamp01(al * F(9u + i));
                r = r + inv * aux[base] * k * gain;
                gg = gg + inv * aux[base + 1u] * k * gain;
                b = b + inv * aux[base + 2u] * k * gain;
                a = a + k;
            }
        } else {
            let al = aux[base];
            if (al >= 0.001) {
                let k = clamp01(al * gain);
                r = r + F(14u + 3u * i) * k;
                gg = gg + F(15u + 3u * i) * k;
                b = b + F(16u + 3u * i) * k;
                a = a + k - a * k;
            }
        }
    }
    if (a > 0.0) {
        a = clamp01(a);
        let inv = 1.0 / a;
        r = r * inv; gg = gg * inv; b = b * inv;
    }
    // straight source
    let sa = src[p * 4u + 3u];
    var sr = 0.0; var sg = 0.0; var sb = 0.0;
    if (sa > 0.0) {
        let inv = 1.0 / sa;
        sr = src[p * 4u] * inv; sg = src[p * 4u + 1u] * inv; sb = src[p * 4u + 2u] * inv;
    }
    var o = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    if (a + sa != 0.0) {
        let G = clamp01(a * gop);
        let S = clamp01(sop * sa);
        var c3 = vec3<f32>(0.0);
        if (merge == 1u) {
            c3 = vec3<f32>(clamp01(G * r + S * sr), clamp01(G * gg + S * sg), clamp01(G * b + S * sb));
        } else {
            let inv = 1.0 / (G + S);
            c3 = vec3<f32>(clamp01((S * sr + G * r) * inv), clamp01((S * sg + G * gg) * inv), clamp01((S * sb + G * b) * inv));
        }
        let al = clamp01(G + S);
        o = vec4<f32>(c3 * al, al);
    }
    dst[p * 4u] = o.x; dst[p * 4u + 1u] = o.y; dst[p * 4u + 2u] = o.z; dst[p * 4u + 3u] = o.w;
}
