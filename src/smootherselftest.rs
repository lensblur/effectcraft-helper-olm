//! Developer modes for OLM Smoother 2:
//!
//! * `--selftest`: checks a few exact values of the model.
//! * `--apply-sm in.f32 out.f32 WIDTH HEIGHT [version=0|1|2] [smoothness=0..100] [extra=0..100] [range=0..100]`
//!   (premultiplied RGBA, native-endian `f32`).

use crate::smoother::{self, Params};

pub fn run() -> bool {
    let (w, h) = (41usize, 30usize);
    let mut px: Vec<[f32; 4]> = (0..w * h).map(|i| { let (x, y) = (i % w, i / w); let v = if y >= 15 || (y == 14 && x == 20) { 0.0 } else { 1.0 }; [v, v, v, 1.0] }).collect();
    let prm = Params { version: 0, range: 0.0, ..Params::default() };
    let ok = smoother::run(&mut px, w, h, &prm).is_ok() && (px[14 * w + 20][0] - 0.25).abs() < 1e-5;
    println!("{} (smoother): one-pixel bump blends 25%", if ok { "ok" } else { "FAIL" });
    ok
}

pub fn apply(args: &[String]) -> Result<(), String> {
    let usage = "usage: --apply-sm in.f32 out.f32 WIDTH HEIGHT [version=N] [smoothness=N] [extra=N] [range=N]";
    let [input, output, w, h, rest @ ..] = args else { return Err(usage.into()) };
    let width: usize = w.parse().map_err(|_| usage.to_string())?;
    let height: usize = h.parse().map_err(|_| usage.to_string())?;
    let mut prm = Params::default();
    for a in rest {
        let (k, v) = a.split_once('=').ok_or(usage)?;
        let n: f32 = v.parse().map_err(|_| format!("bad number in `{a}`"))?;
        match k {
            "version" => prm.version = n as u8,
            "smoothness" => prm.smoothness = n / 100.0,
            "extra" => prm.extra = n / 100.0,
            "range" => prm.range = n * 0.01,
            _ => return Err(format!("unknown setting `{k}`\n{usage}")),
        }
    }
    let bytes = std::fs::read(input).map_err(|e| format!("can't read {input}: {e}"))?;
    let mut pixels: Vec<[f32; 4]> = bytes.chunks_exact(16).map(|c| {
        let f = |i: usize| f32::from_ne_bytes([c[i], c[i + 1], c[i + 2], c[i + 3]]);
        [f(0), f(4), f(8), f(12)]
    }).collect();
    if pixels.len() != width * height {
        return Err(format!("{input} holds {} pixels, not {width}x{height}", pixels.len()));
    }
    smoother::run(&mut pixels, width, height, &prm)?;
    let mut out = Vec::with_capacity(pixels.len() * 16);
    for px in &pixels {
        for c in px {
            out.extend_from_slice(&c.to_ne_bytes());
        }
    }
    std::fs::write(output, out).map_err(|e| format!("can't write {output}: {e}"))
}
