// OLM Anti Anti Alias on the GPU: three passes, one invocation per pixel. A line-for-line port of
// src/aaa.rs (the CPU reference defines the behaviour; keep them in step).
//
//   aaa_a: snap pixels that are palette colours, label them; others become black (alpha != 0).
//   aaa_b: opaque unlabelled pixels: best-fitting pair of nearby palette colours.
//   aaa_c: the remaining pixels with alpha != 1.
//
// Pixels are premultiplied rgba. `lab1` is read by pass B, `lab2` by pass C.

struct Params {
    width: u32,
    height: u32,
    n_pal: u32,
    pad0: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> pal: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> lab1: array<i32>;
@group(0) @binding(4) var<storage, read_write> lab2: array<i32>;
@group(0) @binding(5) var<storage, read_write> dst: array<vec4<f32>>;

const EPS_MATCH: f32 = 0.0001;
const DIST_EPS: f32 = 0.0001;
const BEST_INIT: f32 = 99999.9;

fn dist2(a: vec4<f32>, b: vec4<f32>) -> f32 {
    let dr = a.x - b.x;
    let dg = a.y - b.y;
    let db = a.z - b.z;
    return (dr * dr + dg * dg) + db * db;
}

fn dist(a: vec4<f32>, b: vec4<f32>) -> f32 {
    return sqrt(max(dist2(a, b), 0.0)) + DIST_EPS;
}

fn clamp01(v: f32) -> f32 {
    if (0.0 > v) {
        return 0.0;
    }
    if (1.0 < v) {
        return 1.0;
    }
    return v;
}

// Index of the palette colour nearest to q (rgb), first on ties; -1 if none.
fn nearest(q: vec4<f32>) -> i32 {
    var best = BEST_INIT;
    var idx = -1;
    for (var i = 0u; i < P.n_pal; i = i + 1u) {
        let d = dist2(pal[i], q);
        if (best > d) {
            best = d;
            idx = i32(i);
        }
    }
    return idx;
}

// Score of p as a blend of c1 and c2: x = score, y = d1, z = d2, w = 1 when valid.
fn pair_score(p: vec4<f32>, c1: vec4<f32>, c2: vec4<f32>) -> vec4<f32> {
    let d1 = dist(p, c1);
    let d2 = dist(p, c2);
    let dx = c2.x - c1.x;
    let dy = c2.y - c1.y;
    let dz = c2.z - c1.z;
    let l = (dx * dx + dy * dy) + dz * dz;
    if (l == 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let t = (((p.y - c1.y) * dy + (p.x - c1.x) * dx) + (p.z - c1.z) * dz) / l;
    if (t >= 1.0) {
        return vec4<f32>(d2, d1, d2, 1.0);
    }
    if (t <= 0.0) {
        return vec4<f32>(d1, d1, d2, 1.0);
    }
    let b = vec3<f32>(clamp01(p.x - dx * t), clamp01(p.y - dy * t), clamp01(p.z - dz * t));
    let s = 1.0 - t;
    let a = vec3<f32>(clamp01((p.x - s * b.x) / t), clamp01((p.y - s * b.y) / t), clamp01((p.z - s * b.z) / t));
    let e1 = sqrt(max(((b.x - c1.x) * (b.x - c1.x) + (b.y - c1.y) * (b.y - c1.y)) + (b.z - c1.z) * (b.z - c1.z), 0.0)) + DIST_EPS;
    let e2 = sqrt(max(((a.x - c2.x) * (a.x - c2.x) + (a.y - c2.y) * (a.y - c2.y)) + (a.z - c2.z) * (a.z - c2.z), 0.0)) + DIST_EPS;
    return vec4<f32>(e1 + e2, d1, d2, 1.0);
}

var<private> cands: array<u32, 25>;

@compute @workgroup_size(8, 8, 1)
fn aaa_a(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.width || gid.y >= P.height) {
        return;
    }
    let i = gid.y * P.width + gid.x;
    let p = src[i];
    lab1[i] = -1;
    lab2[i] = -1;
    if (p.w == 0.0) {
        dst[i] = p;
        return;
    }
    var hit = -1;
    for (var k = 0u; k < P.n_pal; k = k + 1u) {
        let q = pal[k];
        if (abs(p.x - q.x) > EPS_MATCH || abs(p.y - q.y) > EPS_MATCH || abs(p.z - q.z) > EPS_MATCH || abs(p.w - q.w) > EPS_MATCH) {
            continue;
        }
        hit = i32(k);
        break;
    }
    if (hit >= 0) {
        lab1[i] = hit;
        lab2[i] = hit;
        dst[i] = vec4<f32>(pal[u32(hit)].xyz, 1.0);
    } else {
        dst[i] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
}

// Pass B search with window radius r; -1 when no palette colour explains the pixel.
fn search_b(x: i32, y: i32, r: i32, p: vec4<f32>) -> i32 {
    var nc = 0u;
    let w = i32(P.width);
    let h = i32(P.height);
    for (var dy = -r; dy <= r; dy = dy + 1) {
        for (var dx = -r; dx <= r; dx = dx + 1) {
            let yy = y + dy;
            let xx = x + dx;
            if (yy < 0 || xx < 0 || yy >= h || xx >= w) {
                continue;
            }
            let at = u32(yy * w + xx);
            var cand = lab1[at];
            if (cand < 0) {
                let i = nearest(src[at]);
                if (i >= 0 && 1.0 > dist(p, pal[u32(i)])) {
                    cand = i;
                }
            }
            if (cand >= 0) {
                var dup = false;
                for (var k = 0u; k < nc; k = k + 1u) {
                    if (cands[k] == u32(cand)) {
                        dup = true;
                    }
                }
                if (!dup) {
                    cands[nc] = u32(cand);
                    nc = nc + 1u;
                }
            }
        }
    }
    if (nc == 0u) {
        return -1;
    }
    // Ascending order, like the CPU reference.
    for (var a = 1u; a < nc; a = a + 1u) {
        let v = cands[a];
        var b = a;
        while (b > 0u && cands[b - 1u] > v) {
            cands[b] = cands[b - 1u];
            b = b - 1u;
        }
        cands[b] = v;
    }
    var best = BEST_INIT;
    var first = -1;
    if (nc == 1u) {
        let i = cands[0];
        for (var e = 0u; e < P.n_pal; e = e + 1u) {
            if (e == i) {
                continue;
            }
            let s = pair_score(p, pal[i], pal[e]);
            if (s.w != 0.0 && best > s.x) {
                best = s.x;
                if (!(s.z > s.y)) {
                    first = i32(e);
                } else {
                    first = i32(i);
                }
            }
        }
    } else {
        for (var a = 0u; a < nc; a = a + 1u) {
            for (var b = a + 1u; b < nc; b = b + 1u) {
                let s = pair_score(p, pal[cands[a]], pal[cands[b]]);
                if (s.w != 0.0 && best > s.x) {
                    best = s.x;
                    if (!(s.z > s.y)) {
                        first = i32(cands[b]);
                    } else {
                        first = i32(cands[a]);
                    }
                }
            }
        }
    }
    return first;
}

@compute @workgroup_size(8, 8, 1)
fn aaa_b(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.width || gid.y >= P.height) {
        return;
    }
    let i = gid.y * P.width + gid.x;
    let p = src[i];
    if (p.w == 0.0) {
        dst[i] = p;
        return;
    }
    if (lab1[i] >= 0) {
        return;
    }
    if (p.w == 1.0) {
        let x = i32(gid.x);
        let y = i32(gid.y);
        var found = search_b(x, y, 1, p);
        if (found < 0) {
            found = search_b(x, y, 2, p);
        }
        if (found >= 0) {
            lab2[i] = found;
            dst[i] = vec4<f32>(pal[u32(found)].xyz, 1.0);
        } else {
            dst[i] = p;
        }
    } else {
        dst[i] = p;
    }
}

@compute @workgroup_size(8, 8, 1)
fn aaa_c(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.width || gid.y >= P.height) {
        return;
    }
    let i = gid.y * P.width + gid.x;
    let p = src[i];
    if (p.w == 1.0 || lab2[i] >= 0) {
        return;
    }
    if (!(p.w > 0.5)) {
        dst[i] = vec4<f32>(1.0, 1.0, 1.0, 0.0);
        return;
    }
    let w = i32(P.width);
    let h = i32(P.height);
    let x = i32(gid.x);
    let y = i32(gid.y);
    for (var r = 1; r <= 4; r = r + 1) {
        var found = false;
        var best = BEST_INIT;
        var idx = -1;
        for (var dy = -r; dy <= r; dy = dy + 1) {
            for (var dx = -r; dx <= r; dx = dx + 1) {
                let yy = y + dy;
                let xx = x + dx;
                if (yy < 0 || xx < 0 || yy >= h || xx >= w) {
                    continue;
                }
                let l = lab2[u32(yy * w + xx)];
                if (l >= 0) {
                    found = true;
                    let d = dist2(pal[u32(l)], p);
                    // Smallest distance; ties go to the lower palette index (ascending scan).
                    if (best > d || (d == best && l < idx)) {
                        best = d;
                        idx = l;
                    }
                }
            }
        }
        if (found) {
            if (idx >= 0) {
                dst[i] = vec4<f32>(pal[u32(idx)].xyz, 1.0);
            } else {
                dst[i] = p;
            }
            return;
        }
    }
    dst[i] = p;
}
