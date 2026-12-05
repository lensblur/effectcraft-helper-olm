//! Developer modes of the helper (EffectCraft never uses them):
//!
//! * `--selftest`: renders random frames through the GPU and through the CPU reference and
//!   checks that they agree; prints the adapter and a speed comparison.
//! * `--apply in.f32 out.f32 WIDTH HEIGHT [key=value …] [cpu]`: blurs a raw frame (premultiplied
//!   RGBA, native-endian `f32`) with the effect's parameters. `tools/olm_test.py` uses it to
//!   compare against pictures rendered by the original plug-in.

use std::time::Instant;

use crate::cpu;
use crate::gpu::Gpu;
use crate::plan::{self, Params};

/// Small deterministic generator, so a failing case can be reproduced.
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

/// A frame with flat regions, hard edges and holes (alpha 0), so the masking rules are exercised.
fn random_frame(w: usize, h: usize, rng: &mut Rng) -> Vec<[f32; 4]> {
    let mut px: Vec<[f32; 4]> = Vec::with_capacity(w * h);
    for i in 0..w * h {
        let roll = rng.unit();
        let p = if roll < 0.12 {
            [0.0, 0.0, 0.0, 0.0]
        } else if roll < 0.45 && i > 0 {
            px[i - 1]
        } else if roll < 0.55 && i >= w {
            px[i - w]
        } else {
            let a = if rng.unit() < 0.6 { 1.0 } else { rng.unit().max(0.01) };
            [rng.unit() * a, rng.unit() * a, rng.unit() * a, a]
        };
        px.push(p);
    }
    px
}

/// Largest difference in colour, and whether alpha is bit-identical.
fn compare(a: &[[f32; 4]], b: &[[f32; 4]]) -> (f32, bool) {
    let mut max = 0.0f32;
    let mut alpha_ok = true;
    for (p, q) in a.iter().zip(b) {
        for c in 0..3 {
            let d = (p[c] - q[c]).abs();
            if d > max || d.is_nan() {
                max = if d.is_nan() { f32::INFINITY } else { d };
            }
        }
        if p[3].to_bits() != q[3].to_bits() {
            alpha_ok = false;
        }
    }
    (max, alpha_ok)
}

fn param_sets() -> Vec<Params> {
    let mut v = vec![];
    for &(amount, repeat) in &[(1.0, 1), (3.5, 2), (12.7, 3), (60.0, 4), (400.0, 1)] {
        for horizontal_first in [true, false] {
            v.push(Params { amount, smoothness: 100.0, repeat, horizontal_first, legacy: false });
        }
    }
    for &(amount, smoothness, repeat) in &[(2.0, 100.0, 1), (5.0, 100.0, 2), (12.0, 50.0, 3), (30.0, 7.0, 2)] {
        for horizontal_first in [true, false] {
            v.push(Params { amount, smoothness, repeat, horizontal_first, legacy: true });
        }
    }
    v
}

/// Runs the self-test. `true` when everything agreed.
pub fn run() -> bool {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("FAIL: no usable GPU: {e}");
            return false;
        }
    };
    println!("GPU: {}", gpu.name());
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let (mut cases, mut failures) = (0, 0);
    let mut worst = 0.0f32;
    for &(w, h) in &[(1usize, 1usize), (1, 17), (17, 1), (5, 3), (64, 48), (257, 129), (640, 360)] {
        let src = random_frame(w, h, &mut rng);
        for p in param_sets() {
            let plan = plan::build(&p, 1.0, w.max(h) as u32);
            let mut on_gpu = src.clone();
            let mut on_cpu = src.clone();
            let g = gpu.run(&mut on_gpu, w as u32, h as u32, &plan);
            let c = cpu::run(&mut on_cpu, w, h, &plan);
            cases += 1;
            match (g, c) {
                (Ok(()), Ok(())) => {
                    let (diff, alpha_ok) = compare(&on_gpu, &on_cpu);
                    worst = worst.max(diff);
                    if diff > 2e-4 || !alpha_ok {
                        failures += 1;
                        println!("FAIL {w}x{h} {p:?}: max colour difference {diff:e}, alpha identical: {alpha_ok}");
                    }
                }
                (g, c) => {
                    failures += 1;
                    println!("FAIL {w}x{h} {p:?}: gpu = {g:?}, cpu = {c:?}");
                }
            }
        }
    }
    println!("{cases} cases, {failures} failed, worst GPU-vs-CPU colour difference {worst:e}");
    speed(&gpu);
    failures == 0
}

fn speed(gpu: &Gpu) {
    let (w, h) = (1920usize, 1080usize);
    let mut rng = Rng(42);
    let src = random_frame(w, h, &mut rng);
    let p = Params { amount: 20.0, smoothness: 100.0, repeat: 3, horizontal_first: true, legacy: false };
    let plan = plan::build(&p, 1.0, w as u32);
    let mut f = src.clone();
    let _ = gpu.run(&mut f, w as u32, h as u32, &plan); // warm-up (pipeline, driver)
    let mut f = src.clone();
    let t = Instant::now();
    let g = gpu.run(&mut f, w as u32, h as u32, &plan);
    let gpu_ms = t.elapsed().as_secs_f64() * 1000.0;
    let mut f = src;
    let t = Instant::now();
    let c = cpu::run(&mut f, w, h, &plan);
    let cpu_ms = t.elapsed().as_secs_f64() * 1000.0;
    println!("1920x1080, amount 20, 3 repeats ({} passes): GPU {gpu_ms:.1} ms ({g:?}), CPU reference {cpu_ms:.0} ms ({c:?}), {:.0}x faster", plan.passes.len(), cpu_ms / gpu_ms.max(0.001));
}

fn bytes_to_pixels(bytes: &[u8]) -> Result<Vec<[f32; 4]>, String> {
    if bytes.len() % 16 != 0 {
        return Err("the input size is not a multiple of 16 bytes (RGBA f32)".into());
    }
    let mut out = Vec::with_capacity(bytes.len() / 16);
    for px in bytes.chunks_exact(16) {
        let mut v = [0.0f32; 4];
        for (c, slot) in v.iter_mut().enumerate() {
            let b = px.get(c * 4..c * 4 + 4).and_then(|s| <[u8; 4]>::try_from(s).ok()).ok_or("short pixel")?;
            *slot = f32::from_ne_bytes(b);
        }
        out.push(v);
    }
    Ok(out)
}

const USAGE: &str = "usage: --apply in.f32 out.f32 WIDTH HEIGHT [amount=5] [smoothness=100] [repeat=2] [bias=1|2] [legacy=0|1] [scale=1] [cpu]";

/// `--apply`: see the module docs.
pub fn apply(args: &[String]) -> Result<(), String> {
    let [input, output, w, h, rest @ ..] = args else { return Err(USAGE.into()) };
    let width: usize = w.parse().map_err(|_| format!("bad width `{w}`\n{USAGE}"))?;
    let height: usize = h.parse().map_err(|_| format!("bad height `{h}`\n{USAGE}"))?;
    let (mut amount, mut smoothness, mut repeat, mut bias, mut legacy, mut scale, mut use_cpu) = (5.0, 100.0, 2i64, 1i64, false, 1.0, false);
    for a in rest {
        if a == "cpu" {
            use_cpu = true;
            continue;
        }
        let (k, v) = a.split_once('=').ok_or_else(|| format!("bad argument `{a}`\n{USAGE}"))?;
        let num = || v.parse::<f64>().map_err(|_| format!("bad number in `{a}`"));
        match k {
            "amount" => amount = num()?,
            "smoothness" => smoothness = num()?,
            "repeat" => repeat = num()?.round() as i64,
            "bias" => bias = num()?.round() as i64,
            "legacy" => legacy = num()? != 0.0,
            "scale" => scale = num()?,
            _ => return Err(format!("unknown setting `{k}`\n{USAGE}")),
        }
    }
    let bytes = std::fs::read(input).map_err(|e| format!("can't read {input}: {e}"))?;
    let mut pixels = bytes_to_pixels(&bytes)?;
    let expected = width.checked_mul(height).ok_or("image too large")?;
    if pixels.len() != expected {
        return Err(format!("{input} holds {} pixels, but {width}x{height} is {expected}", pixels.len()));
    }
    // Same ranges as the effect's parameters.
    let params = Params {
        amount: amount.clamp(0.0, 1000.0),
        smoothness: smoothness.clamp(1.0, 100.0),
        repeat,
        horizontal_first: bias != 2,
        legacy,
    };
    let plan = plan::build(&params, scale, width.max(height) as u32);
    let started = Instant::now();
    if use_cpu {
        cpu::run(&mut pixels, width, height, &plan)?;
    } else {
        Gpu::new()?.run(&mut pixels, width as u32, height as u32, &plan)?;
    }
    eprintln!("{} passes on the {} in {:.1} ms", plan.passes.len(), if use_cpu { "CPU" } else { "GPU" }, started.elapsed().as_secs_f64() * 1000.0);
    let mut out = Vec::with_capacity(pixels.len() * 16);
    for p in &pixels {
        for c in p {
            out.extend_from_slice(&c.to_ne_bytes());
        }
    }
    std::fs::write(output, out).map_err(|e| format!("can't write {output}: {e}"))
}
