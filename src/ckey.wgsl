// OLM Color Key on the GPU: one invocation per pixel. A line-for-line port of src/ckey.rs
// (colour spaces, tolerance tests, the original's quirks). Pixels are premultiplied rgba; the
// colour is compared straight (rgb / alpha).

struct Cfg {
    width: u32,
    height: u32,
    n_colors: u32,
    space: u32,
    flags: u32,      // bit0 keep, bit1 premultiplied, bit2 per colour, bit3 per component, bit4 enable replace
    force: u32,
    pad0: u32,
    pad1: u32,
    threshold: f32,
    eps: f32,
    pad2: f32,
    pad3: f32,
    comp: vec4<f32>, // global component thresholds
}

@group(0) @binding(0) var<uniform> C: Cfg;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
// three vec4 per colour: [rgb, enabled], [thr, c0, c1, c2], [replace rgb, use replace]
@group(0) @binding(2) var<storage, read> colors: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dst: array<vec4<f32>>;

const INV360: f32 = 2.777777845e-03;
const LAB_EPS: f32 = 8.856000379e-03;
const THIRD: f32 = 3.333300054e-01;
const K7787: f32 = 7.787000179e+00;
const K16_116: f32 = 1.379310340e-01;
const L_LIN_R: f32 = 5.763229370e+02;
const L_LIN_G: f32 = 1.938031494e+03;
const L_LIN_B: f32 = 1.955727234e+02;
const Y_R: f32 = 6.380193830e-01;
const Y_G: f32 = 2.145501614e+00;
const Y_B: f32 = 2.165091634e-01;
const X_R: f32 = 1.237371325e+00;
const X_G: f32 = 1.072750807e+00;
const X_B: f32 = 5.412744284e-01;
const Z_R: f32 = 5.800257996e-02;
const Z_G: f32 = 3.575825989e-01;
const Z_B: f32 = 2.850709677e+00;
const A_OFF: f32 = 1.330370026e+02;
const B_OFF: f32 = 1.634880066e+02;
const L_RANGE: f32 = 1.513009949e+02;
const A_RANGE: f32 = 2.643670044e+02;
const B_RANGE: f32 = 2.955729980e+02;
const E76_L: f32 = 2.709929932e+03;
const E76_A: f32 = 5.787139893e+02;
const E76_B: f32 = 4.146759949e+02;
const D76: f32 = 4.244352722e+02;
const RAD2DEG: f32 = 5.729577637e+01;
const CC045: f32 = 4.500000179e-02;
const CC015: f32 = 1.499999966e-02;
const K1_Y_R: f32 = 2.989099920e-01;
const K1_Y_G: f32 = 5.866100192e-01;
const K1_Y_B: f32 = 1.144800037e-01;
const CB_R: f32 = 1.687400043e-01;
const CB_G: f32 = 3.312599957e-01;
const CR_G: f32 = 4.186899960e-01;
const CR_B: f32 = 8.130999655e-02;
const U_B: f32 = 4.359999895e-01;
const U_G: f32 = 2.888599932e-01;
const U_R: f32 = 1.471299976e-01;
const V_R: f32 = 6.150000095e-01;
const V_G: f32 = 5.149899721e-01;
const V_B: f32 = 1.000100002e-01;
const YUV_Y_G: f32 = 5.870000124e-01;
const YUV_Y_R: f32 = 2.989999950e-01;
const YUV_Y_B: f32 = 1.140000001e-01;
const NORM3: f32 = 1.7320508;
const D94: f32 = 352.978;
const U_SCALE: f32 = 1.1467890;

fn rgb_to_hsv(c: vec3<f32>) -> vec3<f32> {
    let r = c.x; let g = c.y; let b = c.z;
    var hi_gb = g; if (b > g) { hi_gb = b; }
    var lo_gb = g; if (g > b) { lo_gb = b; }
    var mx = r; if (hi_gb > r) { mx = hi_gb; }
    var mn = r; if (lo_gb < r) { mn = lo_gb; }
    let delta = mx - mn;
    var h = 0.0;
    if (mx != mn) {
        if (r == mx) {
            h = (g - b) * 60.0 / delta;
        } else {
            let inv = 1.0 / delta;
            if (g == mx) {
                h = (b - r) * 60.0 * inv + 120.0;
            } else {
                h = (r - g) * 60.0 * inv + 240.0;
            }
        }
    }
    h = h % 360.0;
    if (!(h >= 0.0)) { h = h + 360.0; }
    h = h * INV360;
    var s = 0.0;
    if (mx != 0.0) { s = delta / mx; }
    return vec3<f32>(h, s, mx);
}

fn rgb_to_lab(c: vec3<f32>) -> vec3<f32> {
    let r = c.x; let g = c.y; let b = c.z;
    let y = (g * Y_G + r * Y_R) + b * Y_B;
    var l = (g * L_LIN_G + r * L_LIN_R) + b * L_LIN_B;
    var fy = y * K7787 + K16_116;
    if (y > LAB_EPS) {
        let cy = pow(y, THIRD);
        l = cy * 116.0 - 16.0;
        fy = cy;
    }
    let x = (r * X_R + g * X_G) + b * X_B;
    var fx = x * K7787 + K16_116;
    if (x > LAB_EPS) { fx = pow(x, THIRD); }
    let z = (g * Z_G + r * Z_R) + b * Z_B;
    var fz = z * K7787 + K16_116;
    if (z > LAB_EPS) { fz = pow(z, THIRD); }
    return vec3<f32>(l, (fx - fy) * 500.0, (fy - fz) * 200.0);
}

fn rgb_to_yuv(c: vec3<f32>) -> vec3<f32> {
    let r = c.x; let g = c.y; let b = c.z;
    return vec3<f32>(
        (g * YUV_Y_G + r * YUV_Y_R) + b * YUV_Y_B,
        b * U_B - (g * U_G + r * U_R),
        (r * V_R - g * V_G) - b * V_B);
}

fn rgb_to_ycrcb(c: vec3<f32>) -> vec3<f32> {
    let r = c.x; let g = c.y; let b = c.z;
    return vec3<f32>(
        (r * K1_Y_R + g * K1_Y_G) + b * K1_Y_B,
        b * 0.5 - (r * CB_R + g * CB_G),
        (r * 0.5 - g * CR_G) - b * CR_B);
}

fn convert(space: u32, c: vec3<f32>) -> vec3<f32> {
    if (space == 2u) { return rgb_to_hsv(c); }
    if (space == 3u || space == 4u) { return rgb_to_lab(c); }
    if (space == 5u) { return rgb_to_yuv(c); }
    if (space == 6u) { return rgb_to_ycrcb(c); }
    return c;
}

fn hue_deg(a: f32, b: f32) -> f32 {
    let d = atan2(b, a) * RAD2DEG;
    var h = d + 180.0;
    if (h != 0.0) {
        if (!(h >= 0.0)) { h = d + 540.0; }
        h = h % 360.0;
    }
    return h;
}

fn dist_test(k: vec3<f32>, p: vec3<f32>, t0: f32, e: f32) -> bool {
    let d1 = k.y - p.y;
    let d0 = k.x - p.x;
    let d2 = k.z - p.z;
    let d = sqrt((d0 * d0 + d1 * d1) + d2 * d2);
    return NORM3 * (e + t0) >= d;
}

fn within(space: u32, k_in: vec3<f32>, p: ptr<function, vec3<f32>>, t: vec3<f32>, e: f32, comp: bool) -> bool {
    var k = k_in;
    if (space == 2u) {
        if (comp) {
            var h = (*p).x;
            if (!(h >= k.x)) { h = h + 1.0; }
            let dh = h - k.x;
            return !(dh > t.x + e) && !(abs((*p).y - k.y) > t.y + e) && !(abs((*p).z - k.z) > t.z + e);
        }
        return dist_test(k, *p, t.x, e);
    }
    if (space == 3u) {
        (*p).y = (*p).y + A_OFF;
        (*p).z = (*p).z + B_OFF;
        k.y = k.y + A_OFF;
        k.z = k.z + B_OFF;
        if (comp) {
            let thr_l = e * E76_L + t.x * L_RANGE;
            let thr_a = t.y * A_RANGE + e * E76_A;
            let thr_b = t.z * B_RANGE + e * E76_B;
            return !(abs((*p).x - k.x) > thr_l) && !(abs((*p).y - k.y) > thr_a) && !(abs((*p).z - k.z) > thr_b);
        }
        let q = *p;
        let d = sqrt(((k.y - q.y) * (k.y - q.y) + (k.x - q.x) * (k.x - q.x)) + (k.z - q.z) * (k.z - q.z));
        return e * D76 + t.x * D76 >= d;
    }
    if (space == 4u) {
        if (comp) {
            (*p).y = (*p).y + A_OFF;
            (*p).z = (*p).z + B_OFF;
            k.y = k.y + A_OFF;
            k.z = k.z + B_OFF;
            let thr_l = (e + t.x) * L_RANGE;
            let thr_a = (e + t.y) * A_RANGE;
            let thr_b = (e + t.z) * B_RANGE;
            return !(abs((*p).x - k.x) > thr_l) && !(abs((*p).y - k.y) > thr_a) && !(abs((*p).z - k.z) > thr_b);
        }
        let q = *p;
        let c1 = sqrt(k.z * k.z + k.y * k.y);
        let c2 = sqrt(q.z * q.z + q.y * q.y);
        let cc = sqrt(c2 * c1);
        let h1 = hue_deg(k.y, k.z);
        let h2 = hue_deg(q.y, q.z);
        let dc = (c2 - c1) / (cc * CC045 + 1.0);
        let dh = (h2 - h1) / (cc * CC015 + 1.0);
        let dl = q.x - k.x;
        let d = sqrt((dl * dl + dc * dc) + dh * dh);
        return (e + t.x) * D94 >= d;
    }
    if (space == 5u || space == 6u) {
        var tu = t.x; var tv = t.x;
        if (comp) { tu = t.y; tv = t.z; }
        let thr_y = t.x + e;
        let thr_u = tu + e;
        let thr_v = tv + e;
        let q = *p;
        if (abs(q.x - k.x) > thr_y) { return false; }
        if (space == 5u) {
            let fp = q.y * U_SCALE + 0.5;
            let fk = k.y * U_SCALE + 0.5;
            if (abs(fp - fk) > thr_u) { return false; }
        } else {
            if (abs(q.y - k.y) > thr_u) { return false; }
        }
        // the third channel is never compared in the original
        return !(thr_v < 0.0);
    }
    if (comp) {
        let q = *p;
        return !(abs(q.x - k.x) > t.x + e) && !(abs(q.y - k.y) > t.y + e) && !(abs(q.z - k.z) > t.z + e);
    }
    return dist_test(k, *p, t.x, e);
}

@compute @workgroup_size(8, 8, 1)
fn ckey(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= C.width || gid.y >= C.height) {
        return;
    }
    let i = gid.y * C.width + gid.x;
    let px = src[i];
    let a = px.w;
    var rgb = vec3<f32>(0.0, 0.0, 0.0);
    if (a > 0.0) { rgb = vec3<f32>(px.x / a, px.y / a, px.z / a); }
    let keep = (C.flags & 1u) != 0u;
    let premult = (C.flags & 2u) != 0u;
    let per_color = (C.flags & 4u) != 0u;
    let per_comp = (C.flags & 8u) != 0u;
    let en_rep = (C.flags & 16u) != 0u;
    var src_c = rgb;
    if (premult) { src_c = vec3<f32>(rgb.x * a, rgb.y * a, rgb.z * a); }
    var p = convert(C.space, src_c);
    var matched = -1;
    for (var n = 0u; n < C.n_colors; n = n + 1u) {
        let c0 = colors[n * 3u];
        if (c0.w == 0.0) { continue; }
        let c1 = colors[n * 3u + 1u];
        let k = convert(C.space, c0.xyz);
        var t = vec3<f32>(C.threshold, C.threshold, C.threshold);
        var comp = false;
        if (!(C.threshold > 0.0) && !per_color && !per_comp) {
            t = vec3<f32>(0.0, 0.0, 0.0);
        } else if (per_color) {
            if (per_comp) {
                t = c1.yzw;
                comp = true;
            } else {
                t = vec3<f32>(c1.x, c1.x, c1.x);
            }
        } else if (per_comp) {
            t = C.comp.xyz;
            comp = true;
        }
        if (within(C.space, k, &p, t, C.eps, comp)) {
            matched = i32(n);
            break;
        }
    }
    var res = px;
    if (keep) {
        if (matched < 0) {
            res = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        } else {
            let r = colors[u32(matched) * 3u + 2u];
            if (en_rep && r.w != 0.0) {
                res = vec4<f32>(r.x * a, r.y * a, r.z * a, a);
            }
        }
    } else if (matched >= 0) {
        res = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    dst[i] = res;
}
