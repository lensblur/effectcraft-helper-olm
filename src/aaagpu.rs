//! GPU executor of OLM Anti Anti Alias (`aaa.wgsl`): uploads the frame and the palette, runs the
//! three passes in one submission and reads the result back. Anything the driver refuses is
//! returned as `Err`; the caller then uses the CPU reference.

use std::sync::Mutex;

use crate::aaa::{self, Px};
use crate::dirgpu::{entry, read_back};
use crate::gpu::{Gpu, scoped};

const SHADER: &str = include_str!("aaa.wgsl");
const GROUP: u32 = 8;
const PIXEL: u64 = 16;

/// Buffers kept between frames (allocating and zeroing five frame-sized buffers per frame cost more than the passes).
struct Resources {
    n: usize,
    pal_cap: usize,
    src: wgpu::Buffer,
    palette: wgpu::Buffer,
    out: wgpu::Buffer,
    uniform: wgpu::Buffer,
    readback: wgpu::Buffer,
    group: wgpu::BindGroup,
}

pub struct AaaGpu {
    resources: Mutex<Option<Resources>>,
    bgl: wgpu::BindGroupLayout,
    pass_a: wgpu::ComputePipeline,
    pass_b: wgpu::ComputePipeline,
    pass_c: wgpu::ComputePipeline,
}

impl AaaGpu {
    pub fn new(gpu: &Gpu) -> Result<AaaGpu, String> {
        let device = gpu.device();
        scoped(device, "anti anti alias pipelines", || {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("anti anti alias"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
            let ro = wgpu::BufferBindingType::Storage { read_only: true };
            let rw = wgpu::BufferBindingType::Storage { read_only: false };
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("anti anti alias"),
                entries: &[entry(0, wgpu::BufferBindingType::Uniform), entry(1, ro), entry(2, ro), entry(3, rw), entry(4, rw), entry(5, rw)],
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("anti anti alias"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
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
            AaaGpu { resources: Mutex::new(None), pass_a: make("aaa_a"), pass_b: make("aaa_b"), pass_c: make("aaa_c"), bgl }
        })
    }

    /// Runs the effect on `pixels` with a ready palette (not empty, not a pass-through).
    pub fn run(&self, gpu: &Gpu, pixels: &mut [Px], w: usize, h: usize, pal: &[Px]) -> Result<(), String> {
        let n = w.checked_mul(h).ok_or("image too large")?;
        if n == 0 || pixels.len() != n {
            return Err("empty or mismatched frame".into());
        }
        if pal.is_empty() {
            return Err("empty palette".into());
        }
        if n as u64 * PIXEL > gpu.max_bytes() || pal.len() as u64 * PIXEL > gpu.max_bytes() {
            return Err(format!("a {w}x{h} frame is larger than this GPU's buffer limit"));
        }
        if (w as u32).div_ceil(GROUP) > 65535 || (h as u32).div_ceil(GROUP) > 65535 {
            return Err("frame too large for one GPU dispatch".into());
        }
        let device = gpu.device();
        let queue = gpu.queue();
        // One frame at a time: the buffers are shared between calls.
        let mut guard = self.resources.lock().map_err(|_| "GPU resources poisoned".to_string())?;
        if guard.as_ref().is_none_or(|r| r.n != n || r.pal_cap < pal.len()) {
            *guard = None; // free the old buffers before allocating new ones
            let pal_cap = pal.len().next_power_of_two().max(64);
            *guard = Some(scoped(device, "anti anti alias buffers", || {
                let storage = |label: &str, size: u64, extra: wgpu::BufferUsages| {
                    device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(4), usage: wgpu::BufferUsages::STORAGE | extra, mapped_at_creation: false })
                };
                let cd = wgpu::BufferUsages::COPY_DST;
                let src = storage("source", n as u64 * PIXEL, cd);
                let palette = storage("palette", pal_cap as u64 * PIXEL, cd);
                let lab1 = storage("labels 1", n as u64 * 4, wgpu::BufferUsages::empty());
                let lab2 = storage("labels 2", n as u64 * 4, wgpu::BufferUsages::empty());
                let out = storage("result", n as u64 * PIXEL, wgpu::BufferUsages::COPY_SRC);
                let uniform = device.create_buffer(&wgpu::BufferDescriptor { label: Some("params"), size: 16, usage: wgpu::BufferUsages::UNIFORM | cd, mapped_at_creation: false });
                let readback = device.create_buffer(&wgpu::BufferDescriptor { label: Some("readback"), size: n as u64 * PIXEL, usage: wgpu::BufferUsages::MAP_READ | cd, mapped_at_creation: false });
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("anti anti alias"),
                    layout: &self.bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: palette.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: lab1.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: lab2.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 5, resource: out.as_entire_binding() },
                    ],
                });
                Resources { n, pal_cap, src, palette, out, uniform, readback, group }
            })?);
        }
        let res = guard.as_ref().ok_or("no GPU resources")?;
        scoped(device, "anti anti alias", || {
            queue.write_buffer(&res.src, 0, bytemuck::cast_slice(pixels));
            queue.write_buffer(&res.palette, 0, bytemuck::cast_slice(pal));
            queue.write_buffer(&res.uniform, 0, bytemuck::cast_slice(&[w as u32, h as u32, pal.len() as u32, 0u32]));
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("anti anti alias") });
            for pipeline in [&self.pass_a, &self.pass_b, &self.pass_c] {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("anti anti alias"), timestamp_writes: None });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &res.group, &[]);
                pass.dispatch_workgroups((w as u32).div_ceil(GROUP), (h as u32).div_ceil(GROUP), 1);
            }
            encoder.copy_buffer_to_buffer(&res.out, 0, &res.readback, 0, n as u64 * PIXEL);
            queue.submit([encoder.finish()]);
        })?;
        let readback = &res.readback;
        let result = read_back(device, readback, n)?;
        pixels.copy_from_slice(&result);
        Ok(())
    }
}

/// Palette + passes on the GPU; the palette itself is built on the CPU (it is a sequential scan).
pub fn run_effect(gpu_ctx: &Gpu, aaa_gpu: &AaaGpu, pixels: &mut [Px], w: usize, h: usize, params: &aaa::Params) -> Result<(), String> {
    let pal = aaa::build_palette(pixels, w, h, params);
    if pixels.is_empty() || aaa::is_pass_through(&pal) {
        return Ok(());
    }
    aaa_gpu.run(gpu_ctx, pixels, w, h, &pal)
}
