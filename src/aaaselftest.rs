//! Developer modes for OLM Anti Anti Alias (EffectCraft never uses them):
//!
//! * `--selftest` (together with the other tests): GPU against the CPU reference on random
//!   cel-like frames (flat colours, blended edges, transparent and half-transparent pixels).
//! * `--apply-aaa in.f32 out.f32 WIDTH HEIGHT [auto=1] [color=R,G,B …] [cpu]`: runs the effect on
//!   a raw frame (premultiplied RGBA, native-endian `f32`); `color=` may be repeated (0–1).

use std::time::Instant;

use crate::aaa::{self, Params, Px};
use crate::aaagpu::{self, AaaGpu};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Flat discs of a few colours, anti-aliased by blending, with some transparent and
/// half-transparent pixels and a little noise.
fn random_frame(w: usize, h: usize, palette: &[[f32; 3]], rng: &mut Rng) -> Vec<Px> {
    let mut px = vec![[0.0f32; 4]; w * h];
    let bg = palette[0];
    px.iter_mut().for_each(|p| *p = [bg[0], bg[1], bg[2], 1.0]);
    let blobs = 2 + (w * h) / 700;
    for _ in 0..blobs {
        let c = palette[(rng.next() % palette.len() as u64) as usize];
        let (cx, cy) = (rng.unit() * w as f32, rng.unit() * h as f32);
        let r = 1.5 + rng.unit() * (w.min(h) as f32 / 3.0);
        for y in 0..h {
            for x in 0..w {
                let d = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt();
                // coverage: 1 inside, blended over one pixel, 0 outside
                let cov = (r - d + 0.5).clamp(0.0, 1.0);
                if cov > 0.0 {
                    let q = &mut px[y * w + x];
                    for k in 0..3 {
                        q[k] = q[k] * (1.0 - cov) + c[k] * cov;
                    }
                }
            }
        }
    }
    for p in px.iter_mut() {
        let roll = rng.unit();
        if roll < 0.03 {
            *p = [0.0, 0.0, 0.0, 0.0];
        } else if roll < 0.07 {
            let a = 0.05 + rng.unit() * 0.9;
            *p = [p[0] * a, p[1] * a, p[2] * a, a];
        } else if roll < 0.09 {
            *p = [rng.unit(), rng.unit(), rng.unit(), 1.0];
        }
    }
    px
}

fn palette_for(rng: &mut Rng, n: usize) -> Vec<[f32; 3]> {
    (0..n).map(|_| [rng.unit(), rng.unit(), rng.unit()]).collect()
}

/// Number of pixels that differ and the largest difference.
fn compare(a: &[Px], b: &[Px]) -> (usize, f32) {
    let mut bad = 0;
    let mut worst = 0.0f32;
    for (p, q) in a.iter().zip(b) {
        let d = (0..4).map(|c| (p[c] - q[c]).abs()).fold(0.0f32, |m, d| if d.is_nan() { f32::INFINITY } else { m.max(d) });
        if d > 1e-5 {
            bad += 1;
            worst = worst.max(d);
        }
    }
    (bad, worst)
}

/// Runs the self-test. `true` when GPU and CPU agree (a handful of pixels in a tie is tolerated).
pub fn run() -> bool {
    let gpu = match crate::shared::gpu() {
        Ok(g) => g,
        Err(e) => {
            println!("FAIL (anti anti alias): no usable GPU: {e}");
            return false;
        }
    };
    let pipelines = match AaaGpu::new(gpu) {
        Ok(p) => p,
        Err(e) => {
            println!("FAIL (anti anti alias): shader/pipeline: {e}");
            return false;
        }
    };
    println!("anti anti alias on {}", gpu.name());
    let mut rng = Rng(0xAA17_AA17_1234_5678);
    let (mut cases, mut failures, mut total_bad, mut total_px) = (0usize, 0usize, 0usize, 0usize);
    for &(w, h) in &[(1usize, 1usize), (2, 2), (3, 5), (17, 9), (64, 48), (130, 90), (257, 131)] {
        for &(n, auto) in &[(1usize, false), (2, false), (3, true), (5, false), (8, true), (0, true)] {
            let colors = palette_for(&mut rng, n.max(1));
            let src = random_frame(w, h, &colors, &mut rng);
            let params = Params { auto, colors: colors.iter().take(n).copied().collect() };
            let mut cpu = src.clone();
            let mut on_gpu = src.clone();
            let c = aaa::run(&mut cpu, w, h, &params);
            let g = aaagpu::run_effect(gpu, &pipelines, &mut on_gpu, w, h, &params);
            cases += 1;
            total_px += w * h;
            match (g, c) {
                (Ok(()), Ok(())) => {
                    let (bad, worst) = compare(&on_gpu, &cpu);
                    total_bad += bad;
                    // Decisions are made on float comparisons; allow a tie flipped here and there.
                    if bad * 1000 > w * h + 3 {
                        failures += 1;
                        println!("FAIL {w}x{h} colours {n} auto {auto}: {bad} pixels differ (worst {worst:e})");
                    }
                }
                (g, c) => {
                    failures += 1;
                    println!("FAIL {w}x{h} colours {n} auto {auto}: gpu = {g:?}, cpu = {c:?}");
                }
            }
        }
    }
    println!("anti anti alias: {cases} cases, {failures} failed, {total_bad} of {total_px} pixels differ in total");

    let (w, h) = (1920usize, 1080usize);
    let colors = palette_for(&mut rng, 12);
    let src = random_frame(w, h, &colors, &mut rng);
    let params = Params { auto: true, colors: vec![] };
    let t = Instant::now();
    let pal = aaa::build_palette(&src, w, h, &params);
    let palette_ms = t.elapsed().as_secs_f64() * 1000.0;
    let mut f = src.clone();
    let _ = pipelines.run(gpu, &mut f, w, h, &pal); // warm-up
    let mut f = src.clone();
    let t = Instant::now();
    let g = pipelines.run(gpu, &mut f, w, h, &pal);
    let gpu_ms = t.elapsed().as_secs_f64() * 1000.0;
    let mut f = src;
    let t = Instant::now();
    let _ = aaa::run_with_palette(&mut f, w, h, &pal);
    let cpu_ms = t.elapsed().as_secs_f64() * 1000.0;
    println!("1920x1080, automatic palette of {} colours:", pal.len());
    println!("  palette detection on the CPU:  {palette_ms:.0} ms");
    println!("  GPU passes incl. upload/readback: {gpu_ms:.0} ms ({})", if g.is_ok() { "ok" } else { "failed" });
    println!("  CPU reference passes:          {cpu_ms:.0} ms");
    failures == 0
}

fn bytes_to_pixels(bytes: &[u8]) -> Result<Vec<Px>, String> {
    if bytes.len() % 16 != 0 {
        return Err("the input size is not a multiple of 16 bytes (RGBA f32)".into());
    }
    Ok(bytes
        .chunks_exact(16)
        .map(|px| {
            let f = |i: usize| px.get(i * 4..i * 4 + 4).and_then(|s| <[u8; 4]>::try_from(s).ok()).map_or(0.0, f32::from_ne_bytes);
            [f(0), f(1), f(2), f(3)]
        })
        .collect())
}

const USAGE: &str = "usage: --apply-aaa in.f32 out.f32 WIDTH HEIGHT [auto=1] [color=R,G,B ...] [cpu]";

pub fn apply(args: &[String]) -> Result<(), String> {
    let [input, output, w, h, rest @ ..] = args else { return Err(USAGE.into()) };
    let width: usize = w.parse().map_err(|_| format!("bad width `{w}`\n{USAGE}"))?;
    let height: usize = h.parse().map_err(|_| format!("bad height `{h}`\n{USAGE}"))?;
    let mut params = Params::default();
    let mut use_cpu = false;
    for a in rest {
        if a == "cpu" {
            use_cpu = true;
            continue;
        }
        let (k, v) = a.split_once('=').ok_or_else(|| format!("bad argument `{a}`\n{USAGE}"))?;
        match k {
            "auto" => params.auto = v != "0",
            "color" => {
                let parts: Vec<f32> = v.split(',').map(|s| s.trim().parse::<f32>().map_err(|_| format!("bad number in `{a}`"))).collect::<Result<_, _>>()?;
                let [r, g, b] = parts[..] else { return Err(format!("`{a}` needs three numbers\n{USAGE}")) };
                params.colors.push([r, g, b]);
            }
            _ => return Err(format!("unknown setting `{k}`\n{USAGE}")),
        }
    }
    let bytes = std::fs::read(input).map_err(|e| format!("can't read {input}: {e}"))?;
    let mut pixels = bytes_to_pixels(&bytes)?;
    if pixels.len() != width.checked_mul(height).ok_or("image too large")? {
        return Err(format!("{input} holds {} pixels, not {width}x{height}", pixels.len()));
    }
    let started = Instant::now();
    if use_cpu {
        aaa::run(&mut pixels, width, height, &params)?;
    } else {
        let gpu = crate::shared::gpu().as_ref().map_err(Clone::clone)?;
        aaagpu::run_effect(gpu, &AaaGpu::new(gpu)?, &mut pixels, width, height, &params)?;
    }
    eprintln!("done on the {} in {:.0} ms", if use_cpu { "CPU" } else { "GPU" }, started.elapsed().as_secs_f64() * 1000.0);
    let mut out = Vec::with_capacity(pixels.len() * 16);
    for px in &pixels {
        for c in px {
            out.extend_from_slice(&c.to_ne_bytes());
        }
    }
    std::fs::write(output, out).map_err(|e| format!("can't write {output}: {e}"))
}
