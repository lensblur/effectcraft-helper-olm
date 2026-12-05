// OLM Directional Blur, GPU form. See src/dirblur.rs (finish_gather_cpu is the line-by-line
// CPU twin of `dir_gather` and is tested against the scatter reference).
//
// Three entry points, run in order (gather is dispatched in bands of rows, `row0` = first row):
//   dir_fade   - smoothed alpha `c` of every pixel of the rotated work canvas
//   dir_gather - every pixel collects what the scatter would have put there, normalises, premultiplies
//   dir_back   - rotates the canvas back, crops, applies the gain (straight colour, clamped at 1)

struct U {
    ww: u32, wh: u32, w: u32, h: u32,
    off_x: u32, off_y: u32, max_front: u32, max_back: u32,
    tf_len: u32, tb_len: u32, tff_len: u32, tfb_len: u32,
    back_cs: f32, back_sn: f32, gain: f32, row0: u32,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> R: array<vec4<f32>>;      // rotated source, straight colour
@group(0) @binding(2) var<storage, read> INV: array<vec4<f32>>;    // 1/size (fade), 1/sigma front, 1/sigma back
@group(0) @binding(3) var<storage, read> LEN: array<vec4<i32>>;    // fade +X, fade -X, front length, back length
@group(0) @binding(4) var<storage, read> T: array<f32>;            // front | back | fade(+X side) | fade(-X side)
@group(0) @binding(5) var<storage, read_write> C: array<f32>;
@group(0) @binding(6) var<storage, read_write> O: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> OUT: array<vec4<f32>>;

// Table lookup with the original's bounds rule (outside the table = 0).
fn tat(off: u32, len: u32, idx: i32) -> f32 {
    if (idx >= 0 && u32(idx) < len) {
        return T[off + u32(idx)];
    }
    return 0.0;
}

@compute @workgroup_size(8, 8)
fn dir_fade(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= u.ww || id.y >= u.wh) { return; }
    let base = id.y * u.ww;
    let p = base + id.x;
    let a = R[p].w;
    if (a == 0.0) { C[p] = 0.0; return; }
    let ln = LEN[p];
    let inv = INV[p].x;
    let ww = i32(u.ww);
    let xi = i32(id.x);
    let off_ff = u.tf_len + u.tb_len;
    let off_fb = off_ff + u.tff_len;
    var wsum = 1.0;
    var asum = a;
    let kmax = select(ww - xi, ln.x, xi + ln.x < ww);
    for (var k = 1; k < kmax; k++) {
        let t = tat(off_ff, u.tff_len, i32(f32(k) * inv));
        wsum += t;
        asum += t * R[p + u32(k)].w;
    }
    let kmin = select(ln.y, xi, xi < ln.y);
    for (var k = 1; k < kmin; k++) {
        let t = tat(off_fb, u.tfb_len, i32(f32(k) * inv));
        wsum += t;
        asum += t * R[p - u32(k)].w;
    }
    C[p] = asum / wsum;
}

@compute @workgroup_size(8, 8)
fn dir_gather(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= u.ww || id.y + u.row0 >= u.wh) { return; }
    let base = (id.y + u.row0) * u.ww;
    let q = id.x;
    let p = base + q;
    let cq = C[p];
    let rq = R[p];
    var sr = cq * rq.x;
    var sg = cq * rq.y;
    var sb = cq * rq.z;
    var wsum = cq;
    var amax = cq;
    let off_b = u.tf_len;

    // sources in front of q scatter towards -X: they sit at q + k
    for (var k = 1u; k < u.max_front; k++) {
        let x = q + k;
        if (x >= u.ww) { break; }
        let s = base + x;
        let l = LEN[s].z;
        if (i32(k) < l) {
            let w = C[s] * tat(0u, u.tf_len, i32(f32(k) * INV[s].y));
            let c = R[s];
            sr += w * c.x; sg += w * c.y; sb += w * c.z;
            wsum += w;
            // x86 maxss(dst, src): src when unordered
            if (!(amax > w)) { amax = w; }
        }
    }
    // sources behind q scatter towards +X: they sit at q - k
    for (var k = 1u; k < u.max_back; k++) {
        if (k > q) { break; }
        let s = base + q - k;
        let l = LEN[s].w;
        if (i32(k) < l) {
            let w = C[s] * tat(off_b, u.tb_len, i32(f32(k) * INV[s].z));
            let c = R[s];
            sr += w * c.x; sg += w * c.y; sb += w * c.z;
            wsum += w;
            if (!(amax > w)) { amax = w; }
        }
    }
    if (wsum > 0.0) {
        sr = sr / wsum; sg = sg / wsum; sb = sb / wsum;
    }
    O[p] = vec4<f32>(sr * amax, sg * amax, sb * amax, amax);
}

@compute @workgroup_size(8, 8)
fn dir_back(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= u.w || id.y >= u.h) { return; }
    let ww = i32(u.ww);
    let wh = i32(u.wh);
    let half_w = ww / 2;
    let half_h = wh / 2;
    let dx = f32(i32(id.x + u.off_x) - half_w);
    let dy = f32(i32(id.y + u.off_y) - half_h);
    let sy = dx * u.back_sn + dy * u.back_cs + f32(half_h);
    let sx = dx * u.back_cs - dy * u.back_sn + f32(half_w);
    let ix = i32(sx);
    let iy = i32(sy);
    var s = vec4<f32>(0.0);
    if (!(ix <= 0 || ix >= ww - 1 || iy <= 0 || iy >= wh - 1)) {
        let fx = sx - f32(ix);
        let fy = sy - f32(iy);
        let w00 = (1.0 - fx) * (1.0 - fy);
        let w10 = fx * (1.0 - fy);
        let w01 = (1.0 - fx) * fy;
        let w11 = fx * fy;
        let p = u32(iy) * u.ww + u32(ix);
        s = O[p] * w00 + O[p + 1u] * w10 + O[p + u.ww] * w01 + O[p + u.ww + 1u] * w11;
    }
    let al = s.w;
    var o = vec4<f32>(0.0, 0.0, 0.0, al);
    if (al > 0.0) {
        o = vec4<f32>(
            min(s.x / al * u.gain, 1.0) * al,
            min(s.y / al * u.gain, 1.0) * al,
            min(s.z / al * u.gain, 1.0) * al,
            al);
    }
    OUT[id.y * u.w + id.x] = o;
}
