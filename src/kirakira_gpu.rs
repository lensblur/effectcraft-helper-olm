//! GPU executor of OLM KiraKira (`kirakira.wgsl`): extract, per-direction rotate / blur / rotate back, highlight blur,
//! combine and merge, all on the GPU; the frame is uploaded once and read back once. Follows `kirakira.rs` step by step.
//!
//! Anything the driver refuses (shader build, out of memory, a canvas larger than the buffer limits) is returned as
//! `Err`; the caller then uses the CPU reference. Not used for Approximated Input and the debug views.

use std::time::Instant;

use crate::dirgpu::{entry, read_back};
use crate::gpu::{Gpu, scoped};
use crate::kirakira::{self, Blur, Channel, EXP_CHANNEL0_BUG, Merge, Params, Px};

const SHADER: &str = include_str!("kirakira.wgsl");
const PIXEL: u64 = 16;
/// Rough budget of inner-loop iterations per submission (stays clear of driver watchdogs).
const BAND_BUDGET: u64 = 1_000_000_000;

pub struct KiraGpu {
    bgl: wgpu::BindGroupLayout,
    pipes: Vec<(&'static str, wgpu::ComputePipeline)>,
}

const ENTRIES: [&str; 12] = ["k_extract", "k_canvas", "k_warp", "k_hbox", "k_vbox", "k_hconv", "k_vconv", "k_hexp", "k_crop", "k_compose", "k_hbox_px", "k_vbox_px"];
/// Box kernels up to this length use one thread per pixel (summing directly); longer ones use a sliding sum per row.
const DIRECT_BOX: usize = 256;
/// Same limit for 4-channel (RGB) data: a thread per pixel has to loop over four channels, which measured slower than the sliding sum.
const DIRECT_BOX_RGB: usize = 0;

fn bits(f: f32) -> u32 {
    f.to_bits()
}

/// One recorded pass: the pipeline, 32 uniform words, the buffers, and the dispatch size.
struct Pass<'a> {
    name: &'static str,
    u: [u32; 32],
    src: &'a wgpu::Buffer,
    dst: &'a wgpu::Buffer,
    aux: &'a wgpu::Buffer,
    /// threads in x / y (the shader's group size is applied here)
    x: u32,
    y: u32,
    /// 1-D (64 wide) or 2-D (8 x 8) groups
    line: bool,
    /// inner-loop iterations per thread (for banding)
    work: u64,
}

impl KiraGpu {
    pub fn new(gpu: &Gpu) -> Result<KiraGpu, String> {
        let device = gpu.device();
        scoped(device, "KiraKira pipelines", || {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("kirakira"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
            let ro = wgpu::BufferBindingType::Storage { read_only: true };
            let rw = wgpu::BufferBindingType::Storage { read_only: false };
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("kirakira"),
                entries: &[entry(0, wgpu::BufferBindingType::Uniform), entry(1, ro), entry(2, rw), entry(3, ro)],
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("kirakira"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
            let mut pipes = Vec::new();
            for name in ENTRIES.iter() {
                let p = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: Some(&layout),
                    module: &module,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    cache: None,
                });
                pipes.push((*name, p));
            }
            KiraGpu { bgl, pipes }
        })
    }

    /// Renders the whole effect on the GPU. `px` is premultiplied RGBA (the frame); the result replaces it.
    /// `Ok(false)` when nothing is drawn (all lengths zero): the frame is left unchanged.
    pub fn run(&self, gpu: &Gpu, px: &mut [Px], w: usize, h: usize, p: &Params) -> Result<bool, String> {
        let scale = if p.scale.is_finite() && p.scale > 0.0 { p.scale } else { 1.0 };
        let lens = kirakira::scaled_lens(p, scale);
        if lens.iter().all(|&l| l == 0) {
            return Ok(false);
        }
        if w == 0 || h == 0 || px.len() != w * h {
            return Err("bad frame".into());
        }
        let started = Instant::now();
        let rgb = p.channel == Channel::Rgb;
        let n: usize = if rgb { 4 } else { 1 };
        let normalize = !rgb;
        let direct_box = if rgb { DIRECT_BOX_RGB } else { DIRECT_BOX };
        let rot = p.rotation_deg;
        let angles = [rot + 90.0, rot, rot + 45.0, rot + 135.0];

        // Geometry of the rotated directions and the biggest canvas.
        let geo: Vec<Option<(usize, usize, usize, usize)>> = (0..4).map(|i| if lens[i] > 0 { Some(kirakira::canvas_geometry(w, h, angles[i])) } else { None }).collect();
        let mut canvas_px = w * h;
        for g in geo.iter().flatten() {
            canvas_px = canvas_px.max(g.0 * g.1);
        }
        let canvas_bytes = (canvas_px * n) as u64 * 4;
        let dirs_bytes = (5 * w * h * n) as u64 * 4;
        let frame_bytes = (w * h) as u64 * PIXEL;
        let max = gpu.max_bytes();
        for (what, bytes) in [("canvas", canvas_bytes), ("directions", dirs_bytes), ("frame", frame_bytes)] {
            if bytes > max {
                return Err(format!("the {what} needs {bytes} bytes; this GPU's buffer limit is {max}"));
            }
        }
        let device = gpu.device();
        let queue = gpu.queue();

        let mut mask = 0u32;
        let mut inv_v = [0.0f32; 5];

        let (readback, _) = scoped(device, "KiraKira", || {
            let storage = |label: &str, size: u64, extra: wgpu::BufferUsages| {
                device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(16), usage: wgpu::BufferUsages::STORAGE | extra, mapped_at_creation: false })
            };
            let cd = wgpu::BufferUsages::COPY_DST;
            let input = storage("frame", frame_bytes, cd);
            queue.write_buffer(&input, 0, bytemuck::cast_slice(px));
            let e = storage("extracted", (w * h * n) as u64 * 4, wgpu::BufferUsages::empty());
            let bufs = [storage("canvas a", canvas_bytes, wgpu::BufferUsages::empty()), storage("canvas b", canvas_bytes, wgpu::BufferUsages::empty()), storage("canvas c", canvas_bytes, wgpu::BufferUsages::empty())];
            let dirs = storage("directions", dirs_bytes, wgpu::BufferUsages::empty());
            let out = storage("out", frame_bytes, wgpu::BufferUsages::COPY_SRC);
            let readback = device.create_buffer(&wgpu::BufferDescriptor { label: Some("readback"), size: frame_bytes, usage: wgpu::BufferUsages::MAP_READ | cd, mapped_at_creation: false });
            let dummy = storage("dummy", 16, cd);

            // Small per-pass buffers are kept alive here until the submissions are done.
            let mut keep: Vec<wgpu::Buffer> = Vec::new();
            let aux_buf = |data: &[f32], keep: &mut Vec<wgpu::Buffer>| -> usize {
                let b = storage("aux", (data.len() as u64 * 4).max(16), cd);
                queue.write_buffer(&b, 0, bytemuck::cast_slice(data));
                keep.push(b);
                keep.len() - 1
            };

            // Records the pass list into per-pass submissions.
            let per_pass_timing = std::env::var_os("OLM_TIMING_PASSES").is_some();
            let run_pass = |pass: &Pass, keep: &mut Vec<wgpu::Buffer>| {
                // every entry point of ENTRIES is compiled in `new`, so the lookup cannot miss
                let Some((_, pipeline)) = self.pipes.iter().find(|(n, _)| *n == pass.name) else { return };
                let band_rows = |rows: u32| -> u32 {
                    if pass.line || pass.work == 0 { return rows; }
                    let per_row = (u64::from(pass.x) * pass.work).max(1);
                    (BAND_BUDGET / per_row).clamp(1, u64::from(rows)) as u32
                };
                let uniform = device.create_buffer(&wgpu::BufferDescriptor { label: Some("params"), size: 128, usage: wgpu::BufferUsages::UNIFORM | cd, mapped_at_creation: false });
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(pass.name),
                    layout: &self.bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: pass.src.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: pass.dst.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: pass.aux.as_entire_binding() },
                    ],
                });
                let band = band_rows(pass.y);
                let mut row0 = 0u32;
                while row0 < pass.y.max(1) {
                    let rows = band.min(pass.y.max(1) - row0);
                    let mut u = pass.u;
                    u[31] = row0;
                    queue.write_buffer(&uniform, 0, bytemuck::cast_slice(&u));
                    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(pass.name) });
                    {
                        let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(pass.name), timestamp_writes: None });
                        cp.set_pipeline(pipeline);
                        cp.set_bind_group(0, &group, &[]);
                        if pass.line {
                            cp.dispatch_workgroups(pass.x.div_ceil(64), 1, 1);
                        } else {
                            cp.dispatch_workgroups(pass.x.div_ceil(8), rows.div_ceil(8), 1);
                        }
                    }
                    let t_pass = Instant::now();
                    queue.submit([encoder.finish()]);
                    if (band < pass.y && !pass.line) || per_pass_timing {
                        let _ = device.poll(wgpu::PollType::wait_indefinitely());
                    }
                    if per_pass_timing {
                        eprintln!("  KiraKira pass {:<10} {:>5}x{:<5} {:.2} ms", pass.name, pass.x, pass.y, t_pass.elapsed().as_secs_f64() * 1000.0);
                    }
                    row0 += rows;
                    if pass.line { break; }
                }
                keep.push(uniform);
            };

            let (wu, hu, nu) = (w as u32, h as u32, n as u32);
            // 1. extract
            let mut u = [0u32; 32];
            u[0] = wu; u[1] = hu; u[2] = nu;
            u[3] = match p.channel { Channel::Alpha => 0, Channel::Luminance => 1, Channel::Rgb => 2, Channel::Brightness => 3 };
            u[4] = bits(if p.strength >= 0.001 { p.strength } else { 0.001 });
            u[5] = bits(p.strength + 1.0);
            u[6] = bits(p.fade);
            run_pass(&Pass { name: "k_extract", u, src: &input, dst: &e, aux: &dummy, x: wu, y: hu, line: false, work: 0 }, &mut keep);

            let mut v_factors = [0.0f32; 5];
            for i in 0..5 {
                if lens[i] == 0 { continue; }
                mask |= 1 << i;
                let l = lens[i];
                let slot = (i * w * h * n) as u32;
                if i < 4 {
                    let Some((cw, ch, ox, oy)) = geo[i] else { continue };
                    let (cwu, chu) = (cw as u32, ch as u32);
                    let identity = (angles[i] as f64 / 360.0).fract() == 0.0;
                    let mut u = [0u32; 32];
                    u[0] = wu; u[1] = hu; u[2] = nu; u[3] = cwu; u[4] = chu; u[5] = ox as u32; u[6] = oy as u32;
                    run_pass(&Pass { name: "k_canvas", u, src: &e, dst: &bufs[0], aux: &dummy, x: cwu, y: chu, line: false, work: 0 }, &mut keep);
                    let mut cur = 0usize;
                    let other = |cur: usize, avoid: usize| -> usize { (0..3).find(|&k| k != cur && k != avoid).unwrap_or(0) };
                    if !identity {
                        let t = kirakira::warp_tables(cw, ch, kirakira::rot_matrix(cw as f64 / 2.0, ch as f64 / 2.0, angles[i] as f64));
                        let ai = aux_buf(&t, &mut keep);
                        let mut u = [0u32; 32];
                        u[0] = cwu; u[1] = chu; u[2] = nu;
                        let dst = other(cur, 9);
                        let ab = keep[ai].clone();
                        run_pass(&Pass { name: "k_warp", u, src: &bufs[cur], dst: &bufs[dst], aux: &ab, x: cwu, y: chu, line: false, work: 0 }, &mut keep);
                        cur = dst;
                    }
                    // horizontal blur of length l along the canvas rows
                    let mut base_u = [0u32; 32];
                    base_u[0] = cwu; base_u[1] = chu; base_u[2] = nu;
                    let v = match p.blur {
                        Blur::Box | Blur::ApproxGauss => {
                            let times = if p.blur == Blur::Box { 1 } else { 3 };
                            for _ in 0..times {
                                let mut u = base_u;
                                u[3] = l as u32;
                                u[4] = bits(if normalize { (1.0f64 / l as f64) as f32 } else { 1.0 });
                                let dst = other(cur, 9);
                                if l <= direct_box {
                                    run_pass(&Pass { name: "k_hbox_px", u, src: &bufs[cur], dst: &bufs[dst], aux: &dummy, x: cwu, y: chu, line: false, work: l as u64 * nu as u64 }, &mut keep);
                                } else {
                                    run_pass(&Pass { name: "k_hbox", u, src: &bufs[cur], dst: &bufs[dst], aux: &dummy, x: chu * nu, y: 1, line: true, work: 0 }, &mut keep);
                                }
                                cur = dst;
                            }
                            if times == 1 { l as f32 } else { (l as f32).powi(3) }
                        }
                        Blur::Gauss => {
                            let sigma = l as f64 * 0.5;
                            let ks = ((sigma * 8.0 + 1.0).round() as usize | 1).max(1);
                            let kern = kirakira::gauss_kernel(ks, sigma);
                            let ai = aux_buf(&kern, &mut keep);
                            let mut u = base_u;
                            u[3] = ks as u32;
                            let dst = other(cur, 9);
                            let ab = keep[ai].clone();
                            run_pass(&Pass { name: "k_hconv", u, src: &bufs[cur], dst: &bufs[dst], aux: &ab, x: cwu, y: chu, line: false, work: ks as u64 }, &mut keep);
                            cur = dst;
                            l as f32
                        }
                        Blur::Exponential => {
                            let a = l as f32 / (l as f32 + 1.0);
                            let b = l as f32 / ((l as f32 + 1.0) * (l as f32 + 1.0));
                            let mut u = base_u;
                            u[3] = u32::from(EXP_CHANNEL0_BUG);
                            u[4] = bits(a);
                            u[5] = bits(b);
                            let dst = other(cur, 9);
                            run_pass(&Pass { name: "k_hexp", u, src: &bufs[cur], dst: &bufs[dst], aux: &dummy, x: chu * nu, y: 1, line: true, work: 0 }, &mut keep);
                            cur = dst;
                            l as f32
                        }
                    };
                    v_factors[i] = v;
                    if !identity {
                        let t = kirakira::warp_tables(cw, ch, kirakira::rot_matrix(cw as f64 / 2.0, ch as f64 / 2.0, -(angles[i] as f64)));
                        let ai = aux_buf(&t, &mut keep);
                        let mut u = [0u32; 32];
                        u[0] = cwu; u[1] = chu; u[2] = nu;
                        let dst = other(cur, 9);
                        let ab = keep[ai].clone();
                        run_pass(&Pass { name: "k_warp", u, src: &bufs[cur], dst: &bufs[dst], aux: &ab, x: cwu, y: chu, line: false, work: 0 }, &mut keep);
                        cur = dst;
                    }
                    let mut u = [0u32; 32];
                    u[0] = cwu; u[1] = chu; u[2] = nu; u[3] = wu; u[4] = hu; u[5] = ox as u32; u[6] = oy as u32; u[7] = slot;
                    run_pass(&Pass { name: "k_crop", u, src: &bufs[cur], dst: &dirs, aux: &dummy, x: wu, y: hu, line: false, work: 0 }, &mut keep);
                } else {
                    // highlight: square blur of radius l on the w x h image itself
                    let k = 2 * l + 1;
                    let kk = (k * k) as f32;
                    let mut cur_is_e = true;
                    let mut cur = 0usize;
                    let mut base_u = [0u32; 32];
                    base_u[0] = wu; base_u[1] = hu; base_u[2] = nu;
                    let do_box = |keep: &mut Vec<wgpu::Buffer>, cur_is_e: &mut bool, cur: &mut usize| {
                        // horizontal sum (unnormalised), then vertical sum with the 1/(k*k) factor
                        let mut u = base_u;
                        u[3] = k as u32;
                        u[4] = bits(1.0);
                        let s: &wgpu::Buffer = if *cur_is_e { &e } else { &bufs[*cur] };
                        let d1 = (0..3).find(|&q| *cur_is_e || q != *cur).unwrap_or(0);
                        if k <= direct_box {
                            run_pass(&Pass { name: "k_hbox_px", u, src: s, dst: &bufs[d1], aux: &dummy, x: wu, y: hu, line: false, work: k as u64 * nu as u64 }, keep);
                        } else {
                            run_pass(&Pass { name: "k_hbox", u, src: s, dst: &bufs[d1], aux: &dummy, x: hu * nu, y: 1, line: true, work: 0 }, keep);
                        }
                        let mut u = base_u;
                        u[3] = k as u32;
                        u[4] = bits(if normalize { (1.0f64 / (k as f64 * k as f64)) as f32 } else { 1.0 });
                        let d2 = (0..3).find(|&q| q != d1).unwrap_or(0);
                        if k <= direct_box {
                            run_pass(&Pass { name: "k_vbox_px", u, src: &bufs[d1], dst: &bufs[d2], aux: &dummy, x: wu, y: hu, line: false, work: k as u64 * nu as u64 }, keep);
                        } else {
                            run_pass(&Pass { name: "k_vbox", u, src: &bufs[d1], dst: &bufs[d2], aux: &dummy, x: wu * nu, y: 1, line: true, work: 0 }, keep);
                        }
                        *cur_is_e = false;
                        *cur = d2;
                    };
                    match p.blur {
                        Blur::Box => { do_box(&mut keep, &mut cur_is_e, &mut cur); v_factors[i] = kk; }
                        Blur::ApproxGauss | Blur::Exponential => {
                            for _ in 0..3 { do_box(&mut keep, &mut cur_is_e, &mut cur); }
                            v_factors[i] = kk.powi(4);
                        }
                        Blur::Gauss => {
                            let kern = kirakira::gauss_kernel(k, 0.0);
                            let ai = aux_buf(&kern, &mut keep);
                            let ab = keep[ai].clone();
                            let mut u = base_u;
                            u[3] = k as u32;
                            run_pass(&Pass { name: "k_hconv", u, src: &e, dst: &bufs[0], aux: &ab, x: wu, y: hu, line: false, work: k as u64 }, &mut keep);
                            run_pass(&Pass { name: "k_vconv", u, src: &bufs[0], dst: &bufs[1], aux: &ab, x: wu, y: hu, line: false, work: k as u64 }, &mut keep);
                            cur = 1;
                            v_factors[i] = kk;
                        }
                    }
                    let mut u = [0u32; 32];
                    u[0] = wu; u[1] = hu; u[2] = nu; u[3] = wu; u[4] = hu; u[5] = 0; u[6] = 0; u[7] = slot;
                    run_pass(&Pass { name: "k_crop", u, src: &bufs[cur], dst: &dirs, aux: &dummy, x: wu, y: hu, line: false, work: 0 }, &mut keep);
                }
            }
            for i in 0..5 {
                inv_v_set(&mut inv_v, i, v_factors[i]);
            }
            // combine + merge
            let mut u = [0u32; 32];
            u[0] = wu; u[1] = hu; u[2] = nu; u[3] = u32::from(rgb);
            u[4] = if p.merge == Merge::Add { 1 } else { 0 };
            u[5] = mask;
            u[6] = bits(p.gain);
            u[7] = bits(p.glow_opacity);
            u[8] = bits(p.source_opacity);
            for i in 0..5 {
                u[9 + i] = bits(inv_v[i]);
                for c in 0..3 { u[14 + 3 * i + c] = bits(p.colors[i][c]); }
            }
            run_pass(&Pass { name: "k_compose", u, src: &input, dst: &out, aux: &dirs, x: wu, y: hu, line: false, work: 0 }, &mut keep);

            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("readback") });
            encoder.copy_buffer_to_buffer(&out, 0, &readback, 0, frame_bytes);
            let submitted = queue.submit([encoder.finish()]);
            drop(keep);
            (readback, submitted)
        })?;
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let computed = started.elapsed();
        let result = read_back(device, &readback, w * h)?;
        if std::env::var_os("OLM_TIMING").is_some() {
            let ms = |d: std::time::Duration| d.as_secs_f64() * 1000.0;
            eprintln!("olm KiraKira GPU: record+compute {:.1} ms, readback {:.1} ms", ms(computed), ms(started.elapsed() - computed));
        }
        px.copy_from_slice(&result);
        Ok(true)
    }
}

/// 1/v like the original (v = 0 stays 0).
fn inv_v_set(inv: &mut [f32; 5], i: usize, v: f32) {
    inv[i] = if v != 0.0 { 1.0 / v } else { v };
}
