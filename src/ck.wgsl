// OLM Color Keep on the GPU: one invocation per pixel. A line-for-line port of src/ck.rs.
// Pixels are premultiplied rgba; the colour is compared straight (rgb / alpha).

struct Params {
    width: u32,
    height: u32,
    n_colors: u32,
    pad0: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> colors: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dst: array<vec4<f32>>;

const EPS: f32 = 0.0001;

@compute @workgroup_size(8, 8, 1)
fn ck(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.width || gid.y >= P.height) {
        return;
    }
    let i = gid.y * P.width + gid.x;
    let p = src[i];
    let a = p.w;
    if (a == 0.0) {
        dst[i] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return;
    }
    let s = vec3<f32>(p.x / a, p.y / a, p.z / a);
    var keep = false;
    for (var k = 0u; k < P.n_colors; k = k + 1u) {
        let c = colors[k];
        if (!(abs(c.x - s.x) > EPS) && !(abs(c.y - s.y) > EPS) && !(abs(c.z - s.z) > EPS)) {
            keep = true;
            break;
        }
    }
    if (keep) {
        dst[i] = p;
    } else {
        dst[i] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
}
