//! GPU executor of the Zoom blur step of OLM Radial Blur (`radial.wgsl`). The polar canvas is
//! prepared on the CPU ([`crate::radial::ZoomJob`]); the GPU runs Edge Fade and the scatter
//! (as a gather in the same summation order) and the canvas is read back.
//!
//! Anything the driver refuses is returned as `Err`; the caller then uses the CPU reference.
//! The Rotation orientation always runs on the CPU.

use std::time::Instant;

use crate::dirgpu::{entry, read_back};
use crate::gpu::{Gpu, scoped};
use crate::radial::ZoomJob;

const SHADER: &str = include_str!("radial.wgsl");
const GROUP: u32 = 8;
const PIXEL: u64 = 16;
/// Rough budget of inner-loop iterations per submission (keeps clear of driver watchdogs).
const BAND_BUDGET: u64 = 1_500_000_000;

pub struct RadialGpu {
    bgl: wgpu::BindGroupLayout,
    fade: wgpu::ComputePipeline,
    gather: wgpu::ComputePipeline,
}

impl RadialGpu {
    pub fn new(gpu: &Gpu) -> Result<RadialGpu, String> {
        let device = gpu.device();
        scoped(device, "radial blur pipelines", || {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("radial blur"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
            let ro = wgpu::BufferBindingType::Storage { read_only: true };
            let rw = wgpu::BufferBindingType::Storage { read_only: false };
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("radial blur"),
                entries: &[entry(0, wgpu::BufferBindingType::Uniform), entry(1, ro), entry(2, ro), entry(3, ro), entry(4, ro), entry(5, ro), entry(6, rw), entry(7, rw)],
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("radial blur"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
            let make = |entry_point: &str| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry_point),
                    layout: Some(&layout),
                    module: &module,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };
            RadialGpu { fade: make("rad_fade"), gather: make("rad_gather"), bgl }
        })
    }

    /// Blurs the canvas of `job`; returns `cw × ch` cells (straight colour, alpha = largest weight).
    pub fn run(&self, gpu: &Gpu, job: &ZoomJob) -> Result<Vec<[f32; 4]>, String> {
        let (cw, ch) = (job.cw, job.ch);
        let n = (cw * ch) as u64;
        if n == 0 {
            return Err("empty canvas".into());
        }
        if n * PIXEL > gpu.max_bytes() {
            return Err(format!("a {cw}×{ch} polar canvas needs {} bytes; this GPU's buffer limit is {}", n * PIXEL, gpu.max_bytes()));
        }
        if cw.div_ceil(GROUP as usize) > 65535 || ch.div_ceil(GROUP as usize) > 65535 {
            return Err("canvas too large for one GPU dispatch".into());
        }
        let device = gpu.device();
        let queue = gpu.queue();
        let started = Instant::now();

        let mut tables: Vec<f32> = Vec::new();
        tables.extend(job.t_out);
        tables.extend(job.t_in);
        tables.extend(job.t_fade_o);
        tables.extend(job.t_fade_i);
        if tables.is_empty() {
            tables.push(0.0);
        }
        // (value, 1/value): the GPU's division is not exact and 1 ulp can move a table index.
        let pairs = |v: &[f32]| -> Vec<[f32; 2]> { v.iter().map(|&s| [s, if s != 0.0 { 1.0 / s } else { 0.0 }]).collect() };
        let mask: Vec<u32> = job.mask.iter().map(|&m| u32::from(m)).collect();
        let reach = |len: i32| ((len.max(0) as f32 * job.nsz_max) as i32).max(0) + 1;
        let (reach_out, reach_in) = (reach(job.n_out), reach(job.n_in));

        let uniforms = |row0: u32| -> [u32; 16] {
            [
                cw as u32,
                ch as u32,
                row0,
                job.n_out as u32,
                job.n_in as u32,
                job.n_fade_o as u32,
                job.n_fade_i as u32,
                job.t_out.len() as u32,
                job.t_in.len() as u32,
                job.t_fade_o.len() as u32,
                job.t_fade_i.len() as u32,
                reach_out as u32,
                reach_in as u32,
                0,
                0,
                0,
            ]
        };

        let (readback, _) = scoped(device, "radial blur", || {
            let storage = |label: &str, size: u64, extra: wgpu::BufferUsages| {
                device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(4), usage: wgpu::BufferUsages::STORAGE | extra, mapped_at_creation: false })
            };
            let cd = wgpu::BufferUsages::COPY_DST;
            let col = storage("colour", n * PIXEL, cd);
            let mk = storage("mask", n * 4, cd);
            let nsz = storage("nsz", n * 8, cd);
            let sz = storage("sz", n * 8, cd);
            let t = storage("tables", tables.len() as u64 * 4, cd);
            let c = storage("alpha", n * 4, wgpu::BufferUsages::empty());
            let out = storage("blur", n * PIXEL, wgpu::BufferUsages::COPY_SRC);
            let uniform = device.create_buffer(&wgpu::BufferDescriptor { label: Some("params"), size: 64, usage: wgpu::BufferUsages::UNIFORM | cd, mapped_at_creation: false });
            let readback = device.create_buffer(&wgpu::BufferDescriptor { label: Some("readback"), size: n * PIXEL, usage: wgpu::BufferUsages::MAP_READ | cd, mapped_at_creation: false });
            queue.write_buffer(&col, 0, bytemuck::cast_slice(job.col));
            queue.write_buffer(&mk, 0, bytemuck::cast_slice(&mask));
            queue.write_buffer(&nsz, 0, bytemuck::cast_slice(&pairs(job.nsz)));
            queue.write_buffer(&sz, 0, bytemuck::cast_slice(&pairs(job.sz)));
            queue.write_buffer(&t, 0, bytemuck::cast_slice(&tables));
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("radial blur"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: col.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: mk.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: nsz.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: sz.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: t.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: c.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: out.as_entire_binding() },
                ],
            });
            let dispatch = |pipeline: &wgpu::ComputePipeline, x: u32, y: u32| {
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("radial blur") });
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("radial blur"), timestamp_writes: None });
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, &group, &[]);
                    pass.dispatch_workgroups(x.div_ceil(GROUP), y.div_ceil(GROUP), 1);
                }
                queue.submit([encoder.finish()]);
            };
            // queue.write_buffer is ordered before the next submit, so every band sees its own row0.
            queue.write_buffer(&uniform, 0, bytemuck::cast_slice(&uniforms(0)));
            dispatch(&self.fade, cw as u32, ch as u32);
            let window = (reach_out as u64 + reach_in as u64).max(1);
            let band = (BAND_BUDGET / (cw as u64 * window).max(1)).clamp(1, ch as u64) as u32;
            let mut row0 = 0u32;
            while (row0 as usize) < ch {
                let rows = band.min(ch as u32 - row0);
                queue.write_buffer(&uniform, 0, bytemuck::cast_slice(&uniforms(row0)));
                dispatch(&self.gather, cw as u32, rows);
                if (band as usize) < ch {
                    let _ = device.poll(wgpu::PollType::wait_indefinitely());
                }
                row0 += rows;
            }
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("readback") });
            encoder.copy_buffer_to_buffer(&out, 0, &readback, 0, n * PIXEL);
            let submitted = queue.submit([encoder.finish()]);
            (readback, submitted)
        })?;
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let computed = started.elapsed();
        let result = read_back(device, &readback, cw * ch);
        if std::env::var_os("OLM_TIMING").is_some() {
            eprintln!("olm radial blur GPU: upload+compute {:.1} ms, readback {:.1} ms", computed.as_secs_f64() * 1000.0, (started.elapsed() - computed).as_secs_f64() * 1000.0);
        }
        result
    }
}
