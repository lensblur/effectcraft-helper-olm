//! GPU executor of OLM Color Keep (`ck.wgsl`): uploads the frame and the colour list, runs one
//! pass and reads the result back. Anything the driver refuses is returned as `Err`; the caller
//! then uses the CPU reference.

use crate::ck::{self, MAX_COLORS, Px};
use crate::dirgpu::{entry, read_back};
use crate::gpu::{Gpu, scoped};

const SHADER: &str = include_str!("ck.wgsl");
const GROUP: u32 = 8;
const PIXEL: u64 = 16;

pub struct CkGpu {
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

impl CkGpu {
    pub fn new(gpu: &Gpu) -> Result<CkGpu, String> {
        let device = gpu.device();
        scoped(device, "color keep pipeline", || {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("color keep"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
            let ro = wgpu::BufferBindingType::Storage { read_only: true };
            let rw = wgpu::BufferBindingType::Storage { read_only: false };
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("color keep"),
                entries: &[entry(0, wgpu::BufferBindingType::Uniform), entry(1, ro), entry(2, ro), entry(3, rw)],
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("color keep"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("ck"),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("ck"),
                compilation_options: Default::default(),
                cache: None,
            });
            CkGpu { bgl, pipeline }
        })
    }

    /// Runs the effect on `pixels` with the colour list `colors` (at most [`MAX_COLORS`]).
    pub fn run(&self, gpu: &Gpu, pixels: &mut [Px], w: usize, h: usize, colors: &[[f32; 3]]) -> Result<(), String> {
        let n = w.checked_mul(h).ok_or("image too large")?;
        if n == 0 || pixels.len() != n {
            return Err("empty or mismatched frame".into());
        }
        let colors = &colors[..colors.len().min(MAX_COLORS)];
        if n as u64 * PIXEL > gpu.max_bytes() {
            return Err(format!("a {w}x{h} frame is larger than this GPU's buffer limit"));
        }
        if (w as u32).div_ceil(GROUP) > 65535 || (h as u32).div_ceil(GROUP) > 65535 {
            return Err("frame too large for one GPU dispatch".into());
        }
        let list: Vec<[f32; 4]> = colors.iter().map(|c| [c[0], c[1], c[2], 1.0]).collect();
        let device = gpu.device();
        let queue = gpu.queue();
        let readback = scoped(device, "color keep", || {
            let storage = |label: &str, size: u64, extra: wgpu::BufferUsages| {
                device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(16), usage: wgpu::BufferUsages::STORAGE | extra, mapped_at_creation: false })
            };
            let cd = wgpu::BufferUsages::COPY_DST;
            let src = storage("source", n as u64 * PIXEL, cd);
            let palette = storage("colours", list.len() as u64 * PIXEL, cd);
            let out = storage("result", n as u64 * PIXEL, wgpu::BufferUsages::COPY_SRC);
            let uniform = device.create_buffer(&wgpu::BufferDescriptor { label: Some("params"), size: 16, usage: wgpu::BufferUsages::UNIFORM | cd, mapped_at_creation: false });
            let readback = device.create_buffer(&wgpu::BufferDescriptor { label: Some("readback"), size: n as u64 * PIXEL, usage: wgpu::BufferUsages::MAP_READ | cd, mapped_at_creation: false });
            queue.write_buffer(&src, 0, bytemuck::cast_slice(pixels));
            if !list.is_empty() {
                queue.write_buffer(&palette, 0, bytemuck::cast_slice(&list));
            }
            queue.write_buffer(&uniform, 0, bytemuck::cast_slice(&[w as u32, h as u32, list.len() as u32, 0u32]));
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("color keep"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: palette.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: out.as_entire_binding() },
                ],
            });
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("color keep") });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("color keep"), timestamp_writes: None });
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
pub fn run_effect(gpu_ctx: &Gpu, ck_gpu: &CkGpu, pixels: &mut [Px], w: usize, h: usize, params: &ck::Params) -> Result<(), String> {
    ck_gpu.run(gpu_ctx, pixels, w, h, &params.colors)
}
