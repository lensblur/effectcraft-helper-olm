//! Developer modes for the directional blur (EffectCraft never uses them):
//!
//! * `--selftest` (together with the OLM Blur test): GPU against the CPU reference on random
//!   frames, many parameter sets, plus a timing line.
//! * `--apply-dir in.f32 out.f32 WIDTH HEIGHT [key=value …] [cpu]`: blurs a raw frame
//!   (premultiplied RGBA, native-endian `f32`). Keys: angle front back front_fade back_fade
//!   front_sharp back_sharp size gain noise ntype(1..3) seed offset thickness scale.

use std::time::Instant;

use crate::dirblur::{self, Params};
use crate::dirgpu::DirGpu;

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

/// Blobs of colour with soft and empty areas, so components, fades and tails all matter.
fn random_frame(w: usize, h: usize, rng: &mut Rng) -> Vec<[f32; 4]> {
    let mut px = vec![[0.0f32; 4]; w * h];
    let blobs = 3 + (w * h) / 900;
    for _ in 0..blobs {
        let (cx, cy) = ((rng.unit() * w as f32) as i32, (rng.unit() * h as f32) as i32);
        let (rx, ry) = (1 + (rng.unit() * w as f32 / 4.0) as i32, 1 + (rng.unit() * h as f32 / 4.0) as i32);
        let a = if rng.unit() < 0.6 { 1.0 } else { rng.unit().max(0.05) };
        let c = [rng.unit(), rng.unit(), rng.unit()];
        for y in (cy - ry).max(0)..(cy + ry).min(h as i32) {
            for x in (cx - rx).max(0)..(cx + rx).min(w as i32) {
                px[y as usize * w + x as usize] = [c[0] * a, c[1] * a, c[2] * a, a];
            }
        }
    }
    px
}

fn param_sets() -> Vec<Params> {
    let d = Params::default();
    vec![
        Params { front_len: 30, ..d },
        Params { angle_deg: 33.0, front_len: 40, back_len: 20, ..d },
        Params { front_len: 25, back_len: 25, front_fade: 8, back_fade: 5, ..d },
        Params { front_len: 40, back_len: 40, size_variation: 100.0, ..d },
        Params { front_len: 40, back_len: 40, front_sharp: 100.0, back_sharp: 60.0, ..d },
        Params { angle_deg: 90.0, front_len: 30, noise_amount: 100.0, noise_type: 1, seed: 5, thickness: 6.0, ..d },
        Params { angle_deg: -20.0, back_len: 30, noise_amount: 70.0, noise_type: 2, noise_offset: 90.0, thickness: 4.0, ..d },
        Params { front_len: 20, gain: 2.0, ..d },
    ]
}

/// Runs the self-test. `true` when GPU and CPU agree.
pub fn run() -> bool {
    let gpu = match crate::shared::gpu() {
        Ok(g) => g,
        Err(e) => {
            println!("FAIL (directional blur): no usable GPU: {e}");
            return false;
        }
    };
    let pipelines = match DirGpu::new(gpu) {
        Ok(p) => p,
        Err(e) => {
            println!("FAIL (directional blur): shader/pipeline: {e}");
            return false;
        }
    };
    println!("directional blur on {}", gpu.name());
    let mut rng = Rng(0xD1CE_BEEF_1234_5678);
    let (mut cases, mut failures, mut worst) = (0, 0, 0.0f32);
    for &(w, h) in &[(1usize, 1usize), (3, 17), (64, 48), (130, 90), (321, 200)] {
        let src = random_frame(w, h, &mut rng);
        for p in param_sets() {
            let Some(prep) = dirblur::prepare(&src, None, w, h, &p) else { continue };
            let cpu = dirblur::finish_cpu(&prep);
            cases += 1;
            if let Some(lite) = dirblur::prepare_lite(&src, w, h, &p) {
                cases += 1;
                match pipelines.run_lite(gpu, &lite) {
                    Ok(g) => {
                        let diff = g.iter().zip(&cpu).flat_map(|(a, b)| (0..4).map(move |c| (a[c] - b[c]).abs())).fold(0.0f32, |m, d| if d.is_nan() { f32::INFINITY } else { m.max(d) });
                        worst = worst.max(diff);
                        if diff > 2e-4 {
                            failures += 1;
                            println!("FAIL (GPU prep) {w}x{h} {p:?}: max difference {diff:e}");
                        }
                    }
                    Err(e) => {
                        failures += 1;
                        println!("FAIL (GPU prep) {w}x{h} {p:?}: {e}");
                    }
                }
            }
            match pipelines.run(gpu, &prep) {
                Ok(g) => {
                    let diff = g.iter().zip(&cpu).flat_map(|(a, b)| (0..4).map(move |c| (a[c] - b[c]).abs())).fold(0.0f32, |m, d| if d.is_nan() { f32::INFINITY } else { m.max(d) });
                    worst = worst.max(diff);
                    if diff > 2e-4 {
                        failures += 1;
                        println!("FAIL {w}x{h} {p:?}: max difference {diff:e}");
                    }
                }
                Err(e) => {
                    failures += 1;
                    println!("FAIL {w}x{h} {p:?}: {e}");
                }
            }
        }
    }
    println!("directional blur: {cases} cases, {failures} failed, worst GPU-vs-CPU difference {worst:e}");

    let (w, h) = (1920usize, 1080usize);
    let src = random_frame(w, h, &mut rng);
    let p = Params { angle_deg: 30.0, front_len: 100, back_len: 50, front_fade: 10, ..Params::default() };
    let t = Instant::now();
    if let Some(prep) = dirblur::prepare(&src, None, w, h, &p) {
        let prepare_ms = t.elapsed().as_secs_f64() * 1000.0;
        let _ = pipelines.run(gpu, &prep); // warm-up
        let t = Instant::now();
        let g = pipelines.run(gpu, &prep);
        let gpu_ms = t.elapsed().as_secs_f64() * 1000.0;
        let t = Instant::now();
        let _ = dirblur::finish_cpu(&prep);
        let cpu_ms = t.elapsed().as_secs_f64() * 1000.0;
        println!("1920x1080 front 100 back 50 fade 10, angle 30:");
        println!("  CPU preparation (rotate, label, noise, lengths): {prepare_ms:.0} ms");
        println!("  GPU blur step incl. upload and readback:        {gpu_ms:.0} ms ({})", if g.is_ok() { "ok" } else { "failed" });
        println!("  CPU reference blur step:                        {cpu_ms:.0} ms");
        println!("  one frame in EffectCraft ~ preparation + GPU step = {:.0} ms", prepare_ms + gpu_ms);
        if let Some(lite) = dirblur::prepare_lite(&src, w, h, &p) {
            let _ = pipelines.run_lite(gpu, &lite); // warm-up
            let t = Instant::now();
            let g = pipelines.run_lite(gpu, &lite);
            println!("  GPU preparation + blur, one frame (plain case):  {:.0} ms ({})", t.elapsed().as_secs_f64() * 1000.0, if g.is_ok() { "ok" } else { "failed" });
        }
        println!("  (run with OLM_TIMING=1 for the GPU step's own breakdown)");
    }
    failures == 0
}

fn bytes_to_pixels(bytes: &[u8]) -> Result<Vec<[f32; 4]>, String> {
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

const USAGE: &str = "usage: --apply-dir in.f32 out.f32 WIDTH HEIGHT [angle= front= back= front_fade= back_fade= front_sharp= back_sharp= size= gain= noise= ntype= seed= offset= thickness= scale=] [cpu]";

pub fn apply(args: &[String]) -> Result<(), String> {
    let [input, output, w, h, rest @ ..] = args else { return Err(USAGE.into()) };
    let width: usize = w.parse().map_err(|_| format!("bad width `{w}`\n{USAGE}"))?;
    let height: usize = h.parse().map_err(|_| format!("bad height `{h}`\n{USAGE}"))?;
    let mut p = Params::default();
    let mut use_cpu = false;
    for a in rest {
        if a == "cpu" {
            use_cpu = true;
            continue;
        }
        let (k, v) = a.split_once('=').ok_or_else(|| format!("bad argument `{a}`\n{USAGE}"))?;
        let n: f32 = v.parse().map_err(|_| format!("bad number in `{a}`"))?;
        match k {
            "angle" => p.angle_deg = n,
            "front" => p.front_len = n as i32,
            "back" => p.back_len = n as i32,
            "front_fade" => p.front_fade = n as i32,
            "back_fade" => p.back_fade = n as i32,
            "front_sharp" => p.front_sharp = n,
            "back_sharp" => p.back_sharp = n,
            "size" => p.size_variation = n,
            "gain" => p.gain = n,
            "noise" => p.noise_amount = n,
            "ntype" => p.noise_type = n as i32,
            "seed" => p.seed = n as i32,
            "offset" => p.noise_offset = n,
            "thickness" => p.thickness = n,
            "scale" => p.scale = n,
            _ => return Err(format!("unknown setting `{k}`\n{USAGE}")),
        }
    }
    let bytes = std::fs::read(input).map_err(|e| format!("can't read {input}: {e}"))?;
    let mut pixels = bytes_to_pixels(&bytes)?;
    if pixels.len() != width.checked_mul(height).ok_or("image too large")? {
        return Err(format!("{input} holds {} pixels, not {width}x{height}", pixels.len()));
    }
    let started = Instant::now();
    if let Some(prep) = dirblur::prepare(&pixels, None, width, height, &p) {
        let out = if use_cpu {
            dirblur::finish_cpu(&prep)
        } else {
            let gpu = crate::shared::gpu().as_ref().map_err(Clone::clone)?;
            DirGpu::new(gpu)?.run(gpu, &prep)?
        };
        pixels = out;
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
