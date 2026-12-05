// OLM Radial Blur, Zoom orientation: the blur of the polar canvas (`blur_row` of radial.rs).
//
// The CPU adds every source cell into its targets in ascending source order (a scatter). Here
// each target cell gathers from the same sources in the same ascending order, so every float
// sum is formed in the same order as on the CPU. One canvas row = one angle; rows never
// interact. The Rotation orientation wraps around the row and stays on the CPU.
//
// bindings: 1 colour canvas (straight rgb, alpha), 2 mask (u32), 3 nsz and 4 sz (pairs: value, 1/value), 5 tables,
//           6 pass-1 alpha, 7 result (straight rgb, largest weight).

struct P {
    cw: u32,
    rows: u32,
    row0: u32,
    n_out: i32,
    n_in: i32,
    n_fade_o: i32,
    n_fade_i: i32,
    len_out: u32,
    len_in: u32,
    len_fo: u32,
    len_fi: u32,
    reach_out: i32,
    reach_in: i32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> col: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> mask: array<u32>;
@group(0) @binding(3) var<storage, read> nsz: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> sz: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> tables: array<f32>;
@group(0) @binding(6) var<storage, read_write> calpha: array<f32>;
@group(0) @binding(7) var<storage, read_write> outp: array<vec4<f32>>;

const GROUP: u32 = 8u;

fn tab(base: u32, len: u32, idx: i32) -> f32 {
    if (idx >= 0 && u32(idx) < len) {
        return tables[base + u32(idx)];
    }
    return 0.0;
}

@compute @workgroup_size(8, 8, 1)
fn rad_fade(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= p.cw || y >= p.rows) {
        return;
    }
    let b = y * p.cw;
    let i = b + x;
    let a = col[i].w;
    let s = sz[i].x;
    if (a == 0.0 || s == 0.0) {
        calpha[i] = 0.0;
        return;
    }
    let inv = sz[i].y; // 1 / s, computed on the CPU: GPU division is not exact
    var ws = 1.0;
    var asum = a;
    let base_fo = p.len_out + p.len_in;
    let base_fi = base_fo + p.len_fo;
    let cnt_b = min(i32(f32(p.n_fade_o) * s), i32(x));
    for (var k = 1; k < cnt_b; k = k + 1) {
        let t = tab(base_fo, p.len_fo, i32(f32(k) * inv));
        ws = ws + t;
        asum = asum + t * col[i - u32(k)].w;
    }
    let cnt_f = min(i32(f32(p.n_fade_i) * s), i32(p.cw) - i32(x));
    for (var k = 1; k < cnt_f; k = k + 1) {
        let t = tab(base_fi, p.len_fi, i32(f32(k) * inv));
        ws = ws + t;
        asum = asum + t * col[i + u32(k)].w;
    }
    calpha[i] = asum / ws;
}

@compute @workgroup_size(8, 8, 1)
fn rad_gather(@builtin(global_invocation_id) gid: vec3<u32>) {
    let q = gid.x;
    let y = p.row0 + gid.y;
    if (q >= p.cw || y >= p.rows) {
        return;
    }
    let w = i32(p.cw);
    let b = y * p.cw;
    let cq = calpha[b + q];
    var acc = vec4<f32>(cq * col[b + q].x, cq * col[b + q].y, cq * col[b + q].z, cq);
    var amax = cq;
    let base_in = p.len_out;

    let lo = max(i32(q) - p.reach_out, 0);
    let hi = min(i32(q) + p.reach_in, w - 1);
    for (var i = lo; i <= hi; i = i + 1) {
        if (i == i32(q)) {
            continue;
        }
        let si = b + u32(i);
        let cp = calpha[si];
        let s2 = nsz[si].x;
        if (mask[si] == 0u || cp == 0.0 || s2 == 0.0) {
            continue;
        }
        let inv2 = nsz[si].y; // 1 / s2 from the CPU
        var wt = 0.0;
        var hit = false;
        if (i > i32(q)) {
            // the source lies at a larger radius: it reaches q through the inner table
            let k = i - i32(q);
            let cnt = min(i32(f32(p.n_in) * s2), i);
            if (k < cnt) {
                wt = cp * tab(base_in, p.len_in, i32(f32(k) * inv2));
                hit = true;
            }
        } else {
            let k = i32(q) - i;
            let cnt = min(i32(f32(p.n_out) * s2), w - i);
            if (k < cnt) {
                wt = cp * tab(0u, p.len_out, i32(f32(k) * inv2));
                hit = true;
            }
        }
        if (hit) {
            let c = col[si];
            acc.x = acc.x + wt * c.x;
            acc.y = acc.y + wt * c.y;
            acc.z = acc.z + wt * c.z;
            acc.w = acc.w + wt;
            amax = select(wt, amax, amax > wt);
        }
    }
    if (amax == 0.0) {
        outp[b + q] = vec4<f32>(0.0);
    } else {
        outp[b + q] = vec4<f32>(acc.x / acc.w, acc.y / acc.w, acc.z / acc.w, amax);
    }
}
