//! Developer mode for KiraKira (EffectCraft never uses it): `--selftest` runs GPU against the CPU reference on random
//! frames with many parameter sets and prints a timing line for 1920x1080.

use std::time::Instant;

use crate::kirakira::{self, Blur, Channel, Merge, Params};
use crate::kirakira_gpu::KiraGpu;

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

/// Blobs of colour, some opaque, some soft, with empty areas (premultiplied).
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
    let mut v = Vec::new();
    for blur in [Blur::Box, Blur::ApproxGauss, Blur::Gauss, Blur::Exponential] {
        for channel in [Channel::Alpha, Channel::Luminance, Channel::Rgb, Channel::Brightness] {
            v.push(Params { blur, channel, lens: [9, 7, 5, 6, 3], rotation_deg: 20.0, ..d.clone() });
        }
    }
    v.push(Params { lens: [20, 0, 0, 0, 0], merge: Merge::Add, glow_opacity: 1.5, source_opacity: 0.5, ..d.clone() });
    v.push(Params { lens: [0, 15, 0, 0, 0], gain: 3.0, strength: 2.0, fade: 0.1, channel: Channel::Luminance, ..d.clone() });
    v.push(Params { lens: [0, 0, 0, 0, 8], blur: Blur::Gauss, ..d.clone() });
    v.push(Params { lens: [4, 4, 4, 4, 2], rotation_deg: 90.0, colors: [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.5, 0.5, 0.5]], ..d.clone() });
    v.push(Params { lens: [60, 60, 0, 0, 0], ..d.clone() });
    // long kernels use the sliding-sum passes
    v.push(Params { lens: [300, 280, 0, 0, 260], blur: Blur::Box, ..d.clone() });
    v.push(Params { lens: [300, 0, 0, 0, 0], blur: Blur::ApproxGauss, channel: Channel::Rgb, rotation_deg: 15.0, ..d });
    v
}

/// Runs the self-test. `true` when GPU and CPU agree.
pub fn run() -> bool {
    let gpu = match crate::shared::gpu() {
        Ok(g) => g,
        Err(e) => {
            println!("FAIL (KiraKira): no usable GPU: {e}");
            return false;
        }
    };
    let pipelines = match KiraGpu::new(gpu) {
        Ok(p) => p,
        Err(e) => {
            println!("FAIL (KiraKira): shader/pipeline: {e}");
            return false;
        }
    };
    println!("KiraKira on {}", gpu.name());
    let mut rng = Rng(0x41AC_1234_9E37_79B9);
    let (mut cases, mut failures, mut worst) = (0, 0, 0.0f32);
    for &(w, h) in &[(1usize, 1usize), (3, 17), (64, 48), (97, 61), (200, 130)] {
        let src = random_frame(w, h, &mut rng);
        for p in param_sets() {
            let mut cpu = src.clone();
            kirakira::run(&mut cpu, w, h, &p);
            let mut g = src.clone();
            cases += 1;
            match pipelines.run(gpu, &mut g, w, h, &p) {
                Ok(_) => {
                    let diff = g.iter().zip(&cpu).flat_map(|(a, b)| (0..4).map(move |c| (a[c] - b[c]).abs())).fold(0.0f32, |m, d| if d.is_nan() { f32::INFINITY } else { m.max(d) });
                    worst = worst.max(diff);
                    if diff > 5e-4 {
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
    println!("KiraKira: {cases} cases, {failures} failed, worst GPU-vs-CPU difference {worst:e}");

    let (w, h) = (1920usize, 1080usize);
    let src = random_frame(w, h, &mut rng);
    for (name, p) in [
        ("defaults (Approximated Gaussian, 4 directions 50)", Params::default()),
        ("Gaussian, 4 directions 50, rotation 20", Params { blur: Blur::Gauss, rotation_deg: 20.0, ..Params::default() }),
        ("RGB, Box, 4 directions 50 + highlight 10", Params { channel: Channel::Rgb, blur: Blur::Box, lens: [50, 50, 50, 50, 10], ..Params::default() }),
    ] {
        let mut a = src.clone();
        let _ = pipelines.run(gpu, &mut a, w, h, &p); // warm-up
        let mut a = src.clone();
        let t = Instant::now();
        let ok = pipelines.run(gpu, &mut a, w, h, &p).is_ok();
        let gpu_ms = t.elapsed().as_secs_f64() * 1000.0;
        let mut b = src.clone();
        let t = Instant::now();
        kirakira::run(&mut b, w, h, &p);
        let cpu_ms = t.elapsed().as_secs_f64() * 1000.0;
        let diff = a.iter().zip(&b).flat_map(|(x, y)| (0..4).map(move |c| (x[c] - y[c]).abs())).fold(0.0f32, f32::max);
        println!("1920x1080 {name}: GPU {gpu_ms:.0} ms ({}), CPU {cpu_ms:.0} ms, max difference {diff:e}", if ok { "ok" } else { "failed" });
    }
    failures == 0
}
