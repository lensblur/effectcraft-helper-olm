//! GPU executor of OLM Color Key (`ckey.wgsl`): uploads the frame, the settings and the colour
//! list, runs one pass and reads the result back. Anything the driver refuses is returned as
//! `Err`; the caller then uses the CPU reference.

use crate::ckey::{self, MAX_COLORS, Params, Px};
use crate::dirgpu::{entry, read_back};
use crate::gpu::{Gpu, scoped};

const SHADER: &str = include_str!("ckey.wgsl");
const GROUP: u32 = 8;
const PIXEL: u64 = 16;

pub struct CkeyGpu {
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

/// The settings block (`Cfg` in the shader), 16 words.
fn config(w: usize, h: usize, n: usize, p: &Params) -> [u32; 16] {
    let flags = u32::from(p.keep) | u32::from(p.premultiplied) << 1 | u32::from(p.per_color) << 2 | u32::from(p.per_component) << 3 | u32::from(p.enable_replace) << 4;
    [
        w as u32,
        h as u32,
        n as u32,
        p.space,
        flags,
        p.force,
        0,
        0,
        p.threshold.to_bits(),
        ckey::eps(p.force).to_bits(),
        0,
        0,
        p.comp[0].to_bits(),
        p.comp[1].to_bits(),
        p.comp[2].to_bits(),
        0,
    ]
}

impl CkeyGpu {
    pub fn new(gpu: &Gpu) -> Result<CkeyGpu, String> {
        let device = gpu.device();
        scoped(device, "color key pipeline", || {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("color key"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
            let ro = wgpu::BufferBindingType::Storage { read_only: true };
            let rw = wgpu::BufferBindingType::Storage { read_only: false };
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("color key"),
                entries: &[entry(0, wgpu::BufferBindingType::Uniform), entry(1, ro), entry(2, ro), entry(3, rw)],
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("color key"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("ckey"),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("ckey"),
                compilation_options: Default::default(),
                cache: None,
            });
            CkeyGpu { bgl, pipeline }
        })
    }

    /// Runs the effect on `pixels` (at most [`MAX_COLORS`] colours are used).
    pub fn run(&self, gpu: &Gpu, pixels: &mut [Px], w: usize, h: usize, params: &Params) -> Result<(), String> {
        let n = w.checked_mul(h).ok_or("image too large")?;
        if n == 0 || pixels.len() != n {
            return Err("empty or mismatched frame".into());
        }
        if n as u64 * PIXEL > gpu.max_bytes() {
            return Err(format!("a {w}x{h} frame is larger than this GPU's buffer limit"));
        }
        if (w as u32).div_ceil(GROUP) > 65535 || (h as u32).div_ceil(GROUP) > 65535 {
            return Err("frame too large for one GPU dispatch".into());
        }
        let colors = &params.colors[..params.colors.len().min(MAX_COLORS)];
        let mut list: Vec<[f32; 4]> = Vec::with_capacity(colors.len() * 3);
        for c in colors {
            list.push([c.rgb[0], c.rgb[1], c.rgb[2], if c.enabled { 1.0 } else { 0.0 }]);
            list.push([c.thr, c.comp[0], c.comp[1], c.comp[2]]);
            list.push([c.replace[0], c.replace[1], c.replace[2], if c.use_replace { 1.0 } else { 0.0 }]);
        }
        let cfg = config(w, h, colors.len(), params);
        let device = gpu.device();
        let queue = gpu.queue();
        let readback = scoped(device, "color key", || {
            let storage = |label: &str, size: u64, extra: wgpu::BufferUsages| {
                device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(16), usage: wgpu::BufferUsages::STORAGE | extra, mapped_at_creation: false })
            };
            let cd = wgpu::BufferUsages::COPY_DST;
            let src = storage("source", n as u64 * PIXEL, cd);
            let palette = storage("colours", list.len() as u64 * PIXEL, cd);
            let out = storage("result", n as u64 * PIXEL, wgpu::BufferUsages::COPY_SRC);
            let uniform = device.create_buffer(&wgpu::BufferDescriptor { label: Some("params"), size: 64, usage: wgpu::BufferUsages::UNIFORM | cd, mapped_at_creation: false });
            let readback = device.create_buffer(&wgpu::BufferDescriptor { label: Some("readback"), size: n as u64 * PIXEL, usage: wgpu::BufferUsages::MAP_READ | cd, mapped_at_creation: false });
            queue.write_buffer(&src, 0, bytemuck::cast_slice(pixels));
            if !list.is_empty() {
                queue.write_buffer(&palette, 0, bytemuck::cast_slice(&list));
            }
            queue.write_buffer(&uniform, 0, bytemuck::cast_slice(&cfg));
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("color key"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: palette.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: out.as_entire_binding() },
                ],
            });
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("color key") });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("color key"), timestamp_writes: None });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups((w as u32).div_ceil(GROUP), (h as u32).div_ceil(GROUP), 1);
            }
            encoder.copy_buffer_to_buffer(&out, 0, &readback, 0, n as u64 * PIXEL);
            queue.submit([encoder.finish()]);
            readback
        })?;
        let result = read_back(device, &readback, n)?;
        pixels.copy_from_slice(&result);
        Ok(())
    }
}

/// GPU render of the whole effect.
pub fn run_effect(gpu_ctx: &Gpu, gpu: &CkeyGpu, pixels: &mut [Px], w: usize, h: usize, params: &Params) -> Result<(), String> {
    gpu.run(gpu_ctx, pixels, w, h, params)
}

/// Key on the GPU, then (when Edge Thin / Edge Blur is on) the edge stages on the CPU.
pub fn run_effect_full(gpu: &crate::gpu::Gpu, pipe: &CkeyGpu, pixels: &mut [Px], w: usize, h: usize, params: &Params) -> Result<(), String> {
    if !ckey::has_edges(params) {
        return run_effect(gpu, pipe, pixels, w, h, params);
    }
    let mut kept = pixels.to_vec();
    run_effect(gpu, pipe, &mut kept, w, h, &Params { keep: true, ..params.clone() })?;
    ckey::finish_edges(&kept, pixels, w, h, params);
    Ok(())
}
