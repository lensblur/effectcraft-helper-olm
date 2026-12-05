// OLM Directional Blur: GPU preparation for the plain case (no Size Variation, no Sharp Tail, no noise).
// Twin of the first steps of `prepare` in src/dirblur.rs: pad + rotate the source (bilinear), turn it into straight
// colour and fill the per-pixel fade / tail lengths. Only the w × h source is uploaded; the rotated canvas and the
// per-pixel tables stay on the GPU.

struct P {
    ww: u32, wh: u32, w: u32, h: u32,
    off_x: u32, off_y: u32, len_f: i32, fade_f: i32,
    len_b: i32, fade_b: i32, rot_cs: f32, rot_sn: f32,
    sharp_f: f32, sharp_b: f32, pad0: u32, pad1: u32,
};

@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> SRC: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> R: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> INV: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> LEN: array<vec4<i32>>;

// The padded canvas: the source sits at (off_x, off_y), everything else is empty.
fn padded(x: i32, y: i32) -> vec4<f32> {
    let sx = x - i32(p.off_x);
    let sy = y - i32(p.off_y);
    if (sx < 0 || sy < 0 || sx >= i32(p.w) || sy >= i32(p.h)) { return vec4<f32>(0.0); }
    return SRC[u32(sy) * p.w + u32(sx)];
}

// maxss(0, v) of the original: v unless 0 > v
fn max0(v: f32) -> f32 { return select(v, 0.0, 0.0 > v); }

@compute @workgroup_size(8, 8)
fn dir_prep(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.ww || id.y >= p.wh) { return; }
    let ww = i32(p.ww);
    let wh = i32(p.wh);
    let half_w = ww / 2;
    let half_h = wh / 2;
    let x = i32(id.x);
    let y = i32(id.y);
    let o = id.y * p.ww + id.x;

    let dx = f32(x - half_w);
    let dy = f32(y - half_h);
    let sy = dx * p.rot_sn + dy * p.rot_cs + f32(half_h);
    let sx = dx * p.rot_cs - dy * p.rot_sn + f32(half_w);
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
        s = padded(ix, iy) * w00 + padded(ix + 1, iy) * w10 + padded(ix, iy + 1) * w01 + padded(ix + 1, iy + 1) * w11;
    }
    let al = s.w;
    if (al > 0.0) {
        s = vec4<f32>(s.x / al, s.y / al, s.z / al, al);
    }
    R[o] = s;
    if (al == 0.0) {
        INV[o] = vec4<f32>(0.0);
        LEN[o] = vec4<i32>(0);
        return;
    }
    // size factor 1, noise factor 1: the only per-pixel variation is the (nearly flat) tail fade over the rows
    let d = abs(f32(y) - 1.0);
    let s_f = max0(1.0 - d * p.sharp_f);
    let s_b = max0(1.0 - d * p.sharp_b);
    var lf = 0;
    var lb = 0;
    var inv_f = 1.0;
    var inv_b = 1.0;
    let l1 = i32(f32(p.len_f) * s_f);
    if (l1 >= 1) {
        lf = select(l1, x, x < l1);
        inv_f = select(1.0, 1.0 / s_f, s_f > 0.0);
    }
    let l2 = i32(f32(p.len_b) * s_b);
    if (l2 >= 1) {
        lb = select(l2, ww - x, x + l2 >= ww);
        inv_b = select(1.0, 1.0 / s_b, s_b > 0.0);
    }
    INV[o] = vec4<f32>(1.0, inv_f, inv_b, 0.0);
    LEN[o] = vec4<i32>(p.fade_f, p.fade_b, lf, lb);
}
