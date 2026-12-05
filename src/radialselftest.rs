//! `--selftest` for OLM Radial Blur: the Zoom blur step on the GPU against the CPU reference
//! (random frames, several parameter sets). The GPU may differ in the last bits of a float
//! (fused multiply-add, division), so the tolerance is small but not zero.

use crate::radial::{self, Params, ZoomJob};
use crate::radialgpu::RadialGpu;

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

fn random_frame(w: usize, h: usize, rng: &mut Rng) -> Vec<[f32; 4]> {
    let mut px = vec![[0.0f32; 4]; w * h];
    for _ in 0..(w * h / 40).max(3) {
        let (cx, cy) = ((rng.unit() * w as f32) as i32, (rng.unit() * h as f32) as i32);
        let rad = 2 + (rng.unit() * 9.0) as i32;
        let a = if rng.unit() < 0.6 { 1.0 } else { rng.unit().max(0.05) };
        let c = [rng.unit() * a, rng.unit() * a, rng.unit() * a, a];
        for y in (cy - rad).max(0)..(cy + rad).min(h as i32) {
            for x in (cx - rad).max(0)..(cx + rad).min(w as i32) {
                if (x - cx).pow(2) + (y - cy).pow(2) <= rad * rad {
                    px[y as usize * w + x as usize] = c;
                }
            }
        }
    }
    px
}

fn param_sets(w: usize, h: usize) -> Vec<Params> {
    let c = [w as f32 * 0.5, h as f32 * 0.5];
    let base = Params { center: c, ..Params::default() };
    vec![
        Params { out_len: 30, ..base },
        Params { out_len: 20, in_len: 20, ..base },
        Params { out_len: 40, out_fade: 10, in_len: 10, in_fade: 5, ..base },
        Params { out_len: 25, size_variation: 60.0, ..base },
        Params { out_len: 25, noise_amount: 70.0, noise_type: 1, ..base },
        Params { out_len: 25, noise_amount: 100.0, noise_type: 2, seed: 7, repeat_border: false, ..base },
        Params { out_len: 35, quality: 2.0, gain: 1.5, center: [c[0] * 0.4, c[1] * 1.3], ..base },
    ]
}

pub fn run() -> bool {
    let gpu = match crate::shared::gpu() {
        Ok(g) => g,
        Err(e) => {
            println!("FAIL (radial blur): no usable GPU: {e}");
            return false;
        }
    };
    let pipelines = match RadialGpu::new(gpu) {
        Ok(p) => p,
        Err(e) => {
            println!("FAIL (radial blur): shader/pipeline: {e}");
            return false;
        }
    };
    let mut rng = Rng(0xAD1A_1B1A_5EED_0001);
    let (mut cases, mut failures, mut worst) = (0, 0, 0.0f32);
    for &(w, h) in &[(64usize, 48usize), (130, 90), (257, 160)] {
        let src = random_frame(w, h, &mut rng);
        for p in param_sets(w, h) {
            let cpu = match radial::render(&src, None, w, h, &p) {
                Ok(Some(v)) => v,
                _ => continue,
            };
            let failed = std::cell::Cell::new(None::<String>);
            let gpu_run = |job: &ZoomJob| -> Result<Vec<[f32; 4]>, String> {
                let r = pipelines.run(gpu, job);
                if let Err(e) = &r {
                    failed.set(Some(e.clone()));
                }
                r
            };
            let Ok(Some(g)) = radial::render_with(&src, None, w, h, &p, Some(&gpu_run)) else { continue };
            cases += 1;
            if let Some(e) = failed.take() {
                failures += 1;
                println!("FAIL radial {w}x{h} {p:?}: {e}");
                continue;
            }
            let diff = g.iter().zip(&cpu).flat_map(|(a, b)| (0..4).map(move |c| (a[c] - b[c]).abs())).fold(0.0f32, |m, d| if d.is_nan() { f32::INFINITY } else { m.max(d) });
            worst = worst.max(diff);
            if diff > 2e-3 {
                failures += 1;
                println!("FAIL radial {w}x{h} {p:?}: max difference {diff:e}");
            }
        }
    }
    println!("radial blur: {cases} cases, {failures} failed, worst GPU-vs-CPU difference {worst:e}");
    failures == 0 && cases > 0
}
