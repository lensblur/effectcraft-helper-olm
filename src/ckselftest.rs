//! Developer modes for OLM Color Keep (EffectCraft never uses them):
//!
//! * `--selftest` (together with the other tests): GPU against the CPU reference.
//! * `--apply-ck in.f32 out.f32 WIDTH HEIGHT color=R,G,B [color=R,G,B ...] [cpu]`: runs the
//!   effect on a raw frame (premultiplied RGBA, native-endian `f32`).

use std::time::Instant;

use crate::ck::{self, Params, Px};
use crate::ckgpu::{self, CkGpu};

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

/// Pixels that are list colours (some partly transparent), near misses, other colours and holes.
fn random_frame(w: usize, h: usize, colors: &[[f32; 3]], rng: &mut Rng) -> Vec<Px> {
    (0..w * h)
        .map(|_| {
            let roll = rng.unit();
            let alpha = if rng.unit() < 0.2 { 0.1 + rng.unit() * 0.9 } else { 1.0 };
            let straight = if roll < 0.55 {
                colors[(rng.next() % colors.len() as u64) as usize]
            } else if roll < 0.7 {
                let c = colors[(rng.next() % colors.len() as u64) as usize];
                [c[0] + (rng.unit() - 0.5) * 4.0e-4, c[1], c[2]]
            } else {
                [rng.unit(), rng.unit(), rng.unit()]
            };
            if rng.unit() < 0.03 {
                [0.0; 4]
            } else {
                [straight[0] * alpha, straight[1] * alpha, straight[2] * alpha, alpha]
            }
        })
        .collect()
}

fn compare(a: &[Px], b: &[Px]) -> usize {
    a.iter().zip(b).filter(|(p, q)| (0..4).any(|c| (p[c] - q[c]).abs() > 1e-6)).count()
}

/// Runs the self-test. `true` when GPU and CPU agree (a handful of pixels on the tolerance edge is allowed).
pub fn run() -> bool {
    let gpu = match crate::shared::gpu() {
        Ok(g) => g,
        Err(e) => {
            println!("FAIL (color keep): no usable GPU: {e}");
            return false;
        }
    };
    let pipeline = match CkGpu::new(gpu) {
        Ok(p) => p,
        Err(e) => {
            println!("FAIL (color keep): shader/pipeline: {e}");
            return false;
        }
    };
    println!("color keep on {}", gpu.name());
    let mut rng = Rng(0xC010_4EEF_1234_5678);
    let (mut cases, mut failures, mut total_bad) = (0usize, 0usize, 0usize);
    for &(w, h) in &[(1usize, 1usize), (3, 17), (64, 48), (130, 90), (321, 200)] {
        for &n in &[1usize, 2, 5, 40, 200] {
            let colors: Vec<[f32; 3]> = (0..n).map(|_| [rng.unit(), rng.unit(), rng.unit()]).collect();
            let src = random_frame(w, h, &colors, &mut rng);
            let params = Params { colors };
            let mut cpu = src.clone();
            ck::run(&mut cpu, &params);
            let mut on_gpu = src;
            cases += 1;
            match ckgpu::run_effect(gpu, &pipeline, &mut on_gpu, w, h, &params) {
                Ok(()) => {
                    let bad = compare(&on_gpu, &cpu);
                    total_bad += bad;
                    if bad * 1000 > w * h + 3 {
                        failures += 1;
                        println!("FAIL {w}x{h} colours {n}: {bad} pixels differ");
                    }
                }
                Err(e) => {
                    failures += 1;
                    println!("FAIL {w}x{h} colours {n}: gpu error {e}");
                }
            }
        }
    }
    println!("color keep: {cases} cases, {failures} failed, {total_bad} pixels differ in total (tolerance edge only)");

    let (w, h) = (1920usize, 1080usize);
    let colors: Vec<[f32; 3]> = (0..200).map(|_| [rng.unit(), rng.unit(), rng.unit()]).collect();
    let src = random_frame(w, h, &colors, &mut rng);
    let params = Params { colors };
    let mut f = src.clone();
    let _ = ckgpu::run_effect(gpu, &pipeline, &mut f, w, h, &params); // warm-up
    let mut f = src.clone();
    let t = Instant::now();
    let g = ckgpu::run_effect(gpu, &pipeline, &mut f, w, h, &params);
    let gpu_ms = t.elapsed().as_secs_f64() * 1000.0;
    let mut f = src;
    let t = Instant::now();
    ck::run(&mut f, &params);
    let cpu_ms = t.elapsed().as_secs_f64() * 1000.0;
    println!("1920x1080, 200 colours: GPU {gpu_ms:.0} ms ({}), CPU reference {cpu_ms:.0} ms", if g.is_ok() { "ok" } else { "failed" });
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

const USAGE: &str = "usage: --apply-ck in.f32 out.f32 WIDTH HEIGHT color=R,G,B [color=R,G,B ...] [cpu]";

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
        ck::run(&mut pixels, &params);
    } else {
        let gpu = crate::shared::gpu().as_ref().map_err(Clone::clone)?;
        ckgpu::run_effect(gpu, &CkGpu::new(gpu)?, &mut pixels, width, height, &params)?;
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
