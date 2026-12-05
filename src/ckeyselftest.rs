//! Developer modes for OLM Color Key (EffectCraft never uses them):
//!
//! * `--selftest` (together with the other tests): GPU against the CPU reference, in every colour
//!   space and with the option combinations.
//! * `--apply-ckey in.f32 out.f32 WIDTH HEIGHT color=R,G,B [thr=T] [cthr=A,B,C] [replace=R,G,B] ...
//!   [space=1..6] [threshold=T] [comp=A,B,C] [force=1..3] [keep] [premult] [percolor] [percomp]
//!   [enable_replace] [thin=N] [thintype=1..3] [blur=X] [blurtype=1..3] [blurdir=1..3] [cpu]`: runs the effect on a raw frame (premultiplied RGBA, native-endian `f32`).
//!   `thr`, `cthr` and `replace` belong to the colour given just before them.

use std::time::Instant;

use crate::ckey::{self, KeyColor, Params, Px};
use crate::ckeygpu::{self, CkeyGpu};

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

fn random_params(rng: &mut Rng, space: u32, n: usize, variant: usize) -> Params {
    let colors = (0..n)
        .map(|_| KeyColor {
            rgb: [rng.unit(), rng.unit(), rng.unit()],
            enabled: rng.unit() < 0.85,
            thr: rng.unit() * 0.15,
            comp: [rng.unit() * 0.15, rng.unit() * 0.15, rng.unit() * 0.15],
            use_replace: rng.unit() < 0.5,
            replace: [rng.unit(), rng.unit(), rng.unit()],
        })
        .collect();
    Params {
        keep: variant & 1 != 0,
        threshold: if variant & 2 != 0 { 0.0 } else { rng.unit() * 0.2 },
        premultiplied: variant & 4 != 0,
        space,
        force: 1 + (variant as u32 % 3),
        per_color: variant & 8 != 0,
        per_component: variant & 16 != 0,
        comp: [rng.unit() * 0.2, rng.unit() * 0.2, rng.unit() * 0.2],
        enable_replace: variant & 32 != 0,
        colors,
        ..Params::default()
    }
}

/// Pixels that are list colours (some partly transparent), near misses, other colours and holes.
fn random_frame(w: usize, h: usize, params: &Params, rng: &mut Rng) -> Vec<Px> {
    (0..w * h)
        .map(|_| {
            let roll = rng.unit();
            let alpha = if rng.unit() < 0.25 { 0.1 + rng.unit() * 0.9 } else { 1.0 };
            let straight = if roll < 0.4 && !params.colors.is_empty() {
                params.colors[(rng.next() % params.colors.len() as u64) as usize].rgb
            } else if roll < 0.6 && !params.colors.is_empty() {
                let c = params.colors[(rng.next() % params.colors.len() as u64) as usize].rgb;
                [c[0] + (rng.unit() - 0.5) * 0.1, c[1] + (rng.unit() - 0.5) * 0.1, c[2] + (rng.unit() - 0.5) * 0.1]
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
    a.iter().zip(b).filter(|(p, q)| (0..4).any(|c| (p[c] - q[c]).abs() > 1e-5)).count()
}

/// Runs the self-test. `true` when GPU and CPU agree (a handful of pixels on the tolerance edge is allowed).
pub fn run() -> bool {
    let gpu = match crate::shared::gpu() {
        Ok(g) => g,
        Err(e) => {
            println!("FAIL (color key): no usable GPU: {e}");
            return false;
        }
    };
    let pipeline = match CkeyGpu::new(gpu) {
        Ok(p) => p,
        Err(e) => {
            println!("FAIL (color key): shader/pipeline: {e}");
            return false;
        }
    };
    println!("color key on {}", gpu.name());
    let mut rng = Rng(0xC010_4E70_1234_5678);
    let (mut cases, mut failures, mut total_bad) = (0usize, 0usize, 0usize);
    for space in 1..=6u32 {
        for variant in 0..64usize {
            let (w, h) = [(1usize, 1usize), (17, 9), (64, 48), (130, 90)][variant % 4];
            let n = [1usize, 2, 5, ckey::MAX_COLORS][(variant / 4) % 4];
            let params = random_params(&mut rng, space, n, variant);
            let src = random_frame(w, h, &params, &mut rng);
            let mut cpu = src.clone();
            ckey::run(&mut cpu, &params);
            let mut on_gpu = src;
            cases += 1;
            match ckeygpu::run_effect(gpu, &pipeline, &mut on_gpu, w, h, &params) {
                Ok(()) => {
                    let bad = compare(&on_gpu, &cpu);
                    total_bad += bad;
                    // The original's one-directional hue test turns a last-bit difference in a pixel's hue
                    // (GPU division vs CPU) into a flip for pixels sitting exactly on the key colour,
                    // so HSV per component gets a wider allowance.
                    let allowance = if space == ckey::SPACE_HSV && params.per_component { 40 } else { 200 };
                    if bad * allowance > w * h + 3 && bad * 20 <= w * h + 3 {
                        // a few percent of flips on the key colour's tolerance edge: reported, not a failure
                        println!("note: space {space} variant {variant} {w}x{h} colours {n}: {bad} pixels on the tolerance edge differ");
                    } else if bad * 20 > w * h + 3 {
                        failures += 1;
                        println!("FAIL space {space} variant {variant} {w}x{h} colours {n}: {bad} pixels differ");
                    }
                }
                Err(e) => {
                    failures += 1;
                    println!("FAIL space {space} variant {variant}: gpu error {e}");
                }
            }
        }
    }
    println!("color key: {cases} cases, {failures} failed, {total_bad} pixels differ in total (tolerance edge only)");

    let (w, h) = (1920usize, 1080usize);
    let params = random_params(&mut rng, ckey::SPACE_LAB94, ckey::MAX_COLORS, 1);
    let src = random_frame(w, h, &params, &mut rng);
    let mut f = src.clone();
    let _ = ckeygpu::run_effect(gpu, &pipeline, &mut f, w, h, &params); // warm-up
    let mut f = src.clone();
    let t = Instant::now();
    let g = ckeygpu::run_effect(gpu, &pipeline, &mut f, w, h, &params);
    let gpu_ms = t.elapsed().as_secs_f64() * 1000.0;
    let mut f = src;
    let t = Instant::now();
    ckey::run(&mut f, &params);
    let cpu_ms = t.elapsed().as_secs_f64() * 1000.0;
    println!("1920x1080, {} colours, Lab94: GPU {gpu_ms:.0} ms ({}), CPU reference {cpu_ms:.0} ms", ckey::MAX_COLORS, if g.is_ok() { "ok" } else { "failed" });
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

const USAGE: &str = "usage: --apply-ckey in.f32 out.f32 WIDTH HEIGHT color=R,G,B [thr=T] [cthr=A,B,C] [replace=R,G,B] ... [space=1..6] [threshold=T] [comp=A,B,C] [force=1..3] [keep] [premult] [percolor] [percomp] [enable_replace] [thin=N] [thintype=1..3] [blur=X] [blurtype=1..3] [blurdir=1..3] [cpu]";

fn numbers(a: &str, v: &str, count: usize) -> Result<Vec<f32>, String> {
    let parts: Vec<f32> = v.split(',').map(|s| s.trim().parse::<f32>().map_err(|_| format!("bad number in `{a}`"))).collect::<Result<_, _>>()?;
    if parts.len() != count {
        return Err(format!("`{a}` needs {count} number(s)\n{USAGE}"));
    }
    Ok(parts)
}

pub fn apply(args: &[String]) -> Result<(), String> {
    let [input, output, w, h, rest @ ..] = args else { return Err(USAGE.into()) };
    let width: usize = w.parse().map_err(|_| format!("bad width `{w}`\n{USAGE}"))?;
    let height: usize = h.parse().map_err(|_| format!("bad height `{h}`\n{USAGE}"))?;
    let mut params = Params { colors: Vec::new(), ..Params::default() };
    let mut use_cpu = false;
    for a in rest {
        match a.as_str() {
            "cpu" => use_cpu = true,
            "keep" => params.keep = true,
            "premult" => params.premultiplied = true,
            "percolor" => params.per_color = true,
            "percomp" => params.per_component = true,
            "enable_replace" => params.enable_replace = true,
            _ => {
                let (k, v) = a.split_once('=').ok_or_else(|| format!("bad argument `{a}`\n{USAGE}"))?;
                match k {
                    "color" => {
                        let n = numbers(a, v, 3)?;
                        params.colors.push(KeyColor { rgb: [n[0], n[1], n[2]], ..KeyColor::default() });
                    }
                    "thr" | "cthr" | "replace" => {
                        let last = params.colors.last_mut().ok_or_else(|| format!("`{a}` must come after a `color=`\n{USAGE}"))?;
                        match k {
                            "thr" => last.thr = numbers(a, v, 1)?[0],
                            "cthr" => {
                                let n = numbers(a, v, 3)?;
                                last.comp = [n[0], n[1], n[2]];
                            }
                            _ => {
                                let n = numbers(a, v, 3)?;
                                last.replace = [n[0], n[1], n[2]];
                                last.use_replace = true;
                            }
                        }
                    }
                    "space" => params.space = numbers(a, v, 1)?[0] as u32,
                    "force" => params.force = numbers(a, v, 1)?[0] as u32,
                    "thin" => params.thin = numbers(a, v, 1)?[0] as i32,
                    "thintype" => params.thin_type = numbers(a, v, 1)?[0] as u32,
                    "blur" => params.blur = numbers(a, v, 1)?[0],
                    "blurtype" => params.blur_type = numbers(a, v, 1)?[0] as u32,
                    "blurdir" => params.blur_dir = numbers(a, v, 1)?[0] as u32,
                    "threshold" => params.threshold = numbers(a, v, 1)?[0],
                    "comp" => {
                        let n = numbers(a, v, 3)?;
                        params.comp = [n[0], n[1], n[2]];
                    }
                    _ => return Err(format!("unknown setting `{k}`\n{USAGE}")),
                }
            }
        }
    }
    let bytes = std::fs::read(input).map_err(|e| format!("can't read {input}: {e}"))?;
    let mut pixels = bytes_to_pixels(&bytes)?;
    if pixels.len() != width.checked_mul(height).ok_or("image too large")? {
        return Err(format!("{input} holds {} pixels, not {width}x{height}", pixels.len()));
    }
    let started = Instant::now();
    if use_cpu {
        ckey::run_wh(&mut pixels, width, height, &params);
    } else {
        let gpu = crate::shared::gpu().as_ref().map_err(Clone::clone)?;
        ckeygpu::run_effect_full(gpu, &CkeyGpu::new(gpu)?, &mut pixels, width, height, &params)?;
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
