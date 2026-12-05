//! GPU executor of the directional blur (`dirblur.wgsl`): uploads a [`Prep`], runs the fade,
//! gather and rotate-back passes and reads the cropped `w × h` result back.
//!
//! Anything the driver refuses (shader build, out of memory, a canvas larger than the buffer
//! limits) is returned as `Err`; the caller then uses the CPU reference.

use std::sync::mpsc;
use std::time::Instant;

use crate::dirblur::{Lite, Prep};
use crate::gpu::{Gpu, scoped};

const SHADER: &str = include_str!("dirblur.wgsl");
const PREP_SHADER: &str = include_str!("dirprep.wgsl");
const GROUP: u32 = 8;
const PIXEL: u64 = 16;
/// Rough budget of inner-loop iterations per submission. Keeps every submission short enough to
/// stay clear of driver watchdogs (about two seconds on Windows).
const BAND_BUDGET: u64 = 1_500_000_000;

pub struct DirGpu {
    bgl: wgpu::BindGroupLayout,
    fade: wgpu::ComputePipeline,
    gather: wgpu::ComputePipeline,
    back: wgpu::ComputePipeline,
    prep_bgl: wgpu::BindGroupLayout,
    prep: wgpu::ComputePipeline,
}

pub(crate) fn entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

impl DirGpu {
    pub fn new(gpu: &Gpu) -> Result<DirGpu, String> {
        let device = gpu.device();
        scoped(device, "directional blur pipelines", || {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("directional blur"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
            let ro = wgpu::BufferBindingType::Storage { read_only: true };
            let rw = wgpu::BufferBindingType::Storage { read_only: false };
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("directional blur"),
                entries: &[
                    entry(0, wgpu::BufferBindingType::Uniform),
                    entry(1, ro),
                    entry(2, ro),
                    entry(3, ro),
                    entry(4, ro),
                    entry(5, rw),
                    entry(6, rw),
                    entry(7, rw),
                ],
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("directional blur"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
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
            let prep_module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("directional blur prep"), source: wgpu::ShaderSource::Wgsl(PREP_SHADER.into()) });
            let prep_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("directional blur prep"),
                entries: &[entry(0, wgpu::BufferBindingType::Uniform), entry(1, ro), entry(2, rw), entry(3, rw), entry(4, rw)],
            });
            let prep_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("directional blur prep"), bind_group_layouts: &[Some(&prep_bgl)], immediate_size: 0 });
            let prep = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("dir_prep"),
                layout: Some(&prep_layout),
                module: &prep_module,
                entry_point: Some("dir_prep"),
                compilation_options: Default::default(),
                cache: None,
            });
            DirGpu { fade: make("dir_fade"), gather: make("dir_gather"), back: make("dir_back"), bgl, prep_bgl, prep }
        })
    }

    /// Runs the blur step for `prep`; returns the `w × h` premultiplied result.
    pub fn run(&self, gpu: &Gpu, prep: &Prep) -> Result<Vec<[f32; 4]>, String> {
        let pending = self.submit_any(gpu, prep, None)?;
        let mut out = vec![[0.0; 4]; prep.w * prep.h];
        pending.read_into(gpu, &mut out)?;
        Ok(out)
    }

    /// Like [`run`](Self::run), but the GPU prepares the rotated canvas itself: only the `w × h` source is uploaded.
    pub fn run_lite(&self, gpu: &Gpu, lite: &Lite) -> Result<Vec<[f32; 4]>, String> {
        let pending = self.submit_lite(gpu, lite)?;
        let mut out = vec![[0.0; 4]; lite.prep.w * lite.prep.h];
        pending.read_into(gpu, &mut out)?;
        Ok(out)
    }

    /// Runs everything of [`run_lite`](Self::run_lite) except the read-back, which [`Pending::read_into`] does straight into the
    /// caller's frame (no temporary `Vec`). `lite` may borrow that frame: it is no longer needed once this returns.
    pub fn submit_lite(&self, gpu: &Gpu, lite: &Lite) -> Result<Pending, String> {
        self.submit_any(gpu, &lite.prep, Some(lite))
    }

    fn submit_any(&self, gpu: &Gpu, prep: &Prep, lite: Option<&Lite>) -> Result<Pending, String> {
        let nw = (prep.ww * prep.wh) as u64;
        let n_out = (prep.w * prep.h) as u64;
        if nw == 0 || n_out == 0 {
            return Err("empty frame".into());
        }
        if nw * PIXEL > gpu.max_bytes() {
            return Err(format!("a {}×{} work canvas needs {} bytes; this GPU's buffer limit is {}", prep.ww, prep.wh, nw * PIXEL, gpu.max_bytes()));
        }
        if prep.ww.div_ceil(GROUP as usize) > 65535 || prep.wh.div_ceil(GROUP as usize) > 65535 {
            return Err("canvas too large for one GPU dispatch".into());
        }
        let device = gpu.device();
        let queue = gpu.queue();
        let started = Instant::now();
        let allocated = std::cell::Cell::new(std::time::Duration::ZERO);

        let mut tables: Vec<f32> = Vec::new();
        tables.extend(&prep.t_front);
        tables.extend(&prep.t_back);
        tables.extend(&prep.t_fade_f);
        tables.extend(&prep.t_fade_b);
        if tables.is_empty() {
            tables.push(0.0);
        }

        let (readback, _) = scoped(device, "directional blur", || {
            let storage = |label: &str, size: u64, extra: wgpu::BufferUsages| {
                device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(4), usage: wgpu::BufferUsages::STORAGE | extra, mapped_at_creation: false })
            };
            let cd = wgpu::BufferUsages::COPY_DST;
            let r = storage("source", nw * PIXEL, cd);
            let inv = storage("inv", nw * PIXEL, cd);
            let len = storage("len", nw * PIXEL, cd);
            let t = storage("tables", tables.len() as u64 * 4, cd);
            let c = storage("alpha", nw * 4, wgpu::BufferUsages::empty());
            let o = storage("blur", nw * PIXEL, wgpu::BufferUsages::empty());
            let out = storage("out", n_out * PIXEL, wgpu::BufferUsages::COPY_SRC);
            let uniform = device.create_buffer(&wgpu::BufferDescriptor { label: Some("params"), size: 64, usage: wgpu::BufferUsages::UNIFORM | cd, mapped_at_creation: false });
            let readback = device.create_buffer(&wgpu::BufferDescriptor { label: Some("readback"), size: n_out * PIXEL, usage: wgpu::BufferUsages::MAP_READ | cd, mapped_at_creation: false });
            allocated.set(started.elapsed());
            match lite {
                None => {
                    queue.write_buffer(&r, 0, bytemuck::cast_slice(&prep.r));
                    queue.write_buffer(&inv, 0, bytemuck::cast_slice(&prep.inv));
                    queue.write_buffer(&len, 0, bytemuck::cast_slice(&prep.len));
                }
                Some(l) => {
                    let src = storage("frame", n_out * PIXEL, cd);
                    queue.write_buffer(&src, 0, bytemuck::cast_slice(l.src));
                    let pu = device.create_buffer(&wgpu::BufferDescriptor { label: Some("prep params"), size: 64, usage: wgpu::BufferUsages::UNIFORM | cd, mapped_at_creation: false });
                    let words: [u32; 16] = [
                        prep.ww as u32,
                        prep.wh as u32,
                        prep.w as u32,
                        prep.h as u32,
                        prep.off_x as u32,
                        prep.off_y as u32,
                        l.len_f as u32,
                        l.fade_f as u32,
                        l.len_b as u32,
                        l.fade_b as u32,
                        l.rot_cs.to_bits(),
                        l.rot_sn.to_bits(),
                        l.sharp_f.to_bits(),
                        l.sharp_b.to_bits(),
                        0,
                        0,
                    ];
                    queue.write_buffer(&pu, 0, bytemuck::cast_slice(&words));
                    let pg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("directional blur prep"),
                        layout: &self.prep_bgl,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: pu.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: r.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: inv.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: len.as_entire_binding() },
                        ],
                    });
                    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("directional blur prep") });
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("directional blur prep"), timestamp_writes: None });
                        pass.set_pipeline(&self.prep);
                        pass.set_bind_group(0, &pg, &[]);
                        pass.dispatch_workgroups((prep.ww as u32).div_ceil(GROUP), (prep.wh as u32).div_ceil(GROUP), 1);
                    }
                    queue.submit([encoder.finish()]);
                    // wgpu keeps the buffers alive until the submission has run, so they may be dropped here
                }
            }
            queue.write_buffer(&t, 0, bytemuck::cast_slice(&tables));

            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("directional blur"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: r.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: inv.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: len.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: t.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: c.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: o.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: out.as_entire_binding() },
                ],
            });
            let uniforms = |row0: u32| -> [u32; 16] {
                [
                    prep.ww as u32,
                    prep.wh as u32,
                    prep.w as u32,
                    prep.h as u32,
                    prep.off_x as u32,
                    prep.off_y as u32,
                    prep.max_front as u32,
                    prep.max_back as u32,
                    prep.t_front.len() as u32,
                    prep.t_back.len() as u32,
                    prep.t_fade_f.len() as u32,
                    prep.t_fade_b.len() as u32,
                    prep.back_cs.to_bits(),
                    prep.back_sn.to_bits(),
                    prep.gain.to_bits(),
                    row0,
                ]
            };
            let dispatch = |pipeline: &wgpu::ComputePipeline, x: u32, y: u32| {
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("directional blur") });
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("directional blur"), timestamp_writes: None });
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, &group, &[]);
                    pass.dispatch_workgroups(x.div_ceil(GROUP), y.div_ceil(GROUP), 1);
                }
                queue.submit([encoder.finish()]);
            };

            // queue.write_buffer is ordered before the next submit, so every band sees its own row0.
            queue.write_buffer(&uniform, 0, bytemuck::cast_slice(&uniforms(0)));
            dispatch(&self.fade, prep.ww as u32, prep.wh as u32);

            let per_row = (prep.ww as u64 * (u64::from(prep.max_front as u32) + u64::from(prep.max_back as u32)).max(1)).max(1);
            let band = (BAND_BUDGET / per_row).clamp(1, prep.wh as u64) as u32;
            let mut row0 = 0u32;
            while (row0 as usize) < prep.wh {
                let rows = band.min(prep.wh as u32 - row0);
                queue.write_buffer(&uniform, 0, bytemuck::cast_slice(&uniforms(row0)));
                dispatch(&self.gather, prep.ww as u32, rows);
                // Finish this band before queueing the next: each submission stays short.
                if band < prep.wh as u32 {
                    let _ = device.poll(wgpu::PollType::wait_indefinitely());
                }
                row0 += rows;
            }
            queue.write_buffer(&uniform, 0, bytemuck::cast_slice(&uniforms(0)));
            dispatch(&self.back, prep.w as u32, prep.h as u32);

            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("readback") });
            encoder.copy_buffer_to_buffer(&out, 0, &readback, 0, n_out * PIXEL);
            let submitted = queue.submit([encoder.finish()]);
            (readback, submitted)
        })?;
        let recorded = started.elapsed();
        // Wait for the queued uploads and passes, so the compute time is visible on its own.
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let computed = started.elapsed();
        Ok(Pending { readback, count: prep.w * prep.h, buffers: allocated.get(), recorded, computed, started })
    }
}

/// A submitted blur whose result is still on the GPU.
pub struct Pending {
    readback: wgpu::Buffer,
    count: usize,
    buffers: std::time::Duration,
    recorded: std::time::Duration,
    computed: std::time::Duration,
    started: Instant,
}

impl Pending {
    /// Copies the result into `dst` (exactly `w × h` pixels); `dst` is left untouched when this fails.
    pub fn read_into(self, gpu: &Gpu, dst: &mut [[f32; 4]]) -> Result<(), String> {
        if dst.len() != self.count {
            return Err(format!("the blur produced {} pixels, the frame has {}", self.count, dst.len()));
        }
        let result = read_back_into(gpu.device(), &self.readback, dst);
        if std::env::var_os("OLM_TIMING").is_some() {
            let ms = |d: std::time::Duration| d.as_secs_f64() * 1000.0;
            eprintln!(
                "olm directional blur GPU: buffers {:.1} ms, record {:.1} ms, upload+compute {:.1} ms, readback {:.1} ms",
                ms(self.buffers),
                ms(self.recorded - self.buffers),
                ms(self.computed - self.recorded),
                ms(self.started.elapsed() - self.computed)
            );
        }
        result
    }
}

pub(crate) fn read_back(device: &wgpu::Device, readback: &wgpu::Buffer, count: usize) -> Result<Vec<[f32; 4]>, String> {
    let mut out: Vec<[f32; 4]> = vec![[0.0; 4]; count];
    read_back_into(device, readback, &mut out)?;
    Ok(out)
}

/// Maps `readback` and copies its first `dst.len()` pixels into `dst` (one memcpy; `dst` is untouched on error).
pub(crate) fn read_back_into(device: &wgpu::Device, readback: &wgpu::Buffer, dst: &mut [[f32; 4]]) -> Result<(), String> {
    let (tx, rx) = mpsc::channel();
    readback.map_async(wgpu::MapMode::Read, .., move |r| {
        let _ = tx.send(r);
    });
    device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("GPU poll: {e}"))?;
    rx.recv().map_err(|_| "GPU readback callback never ran".to_string())?.map_err(|e| format!("GPU buffer mapping: {e}"))?;
    let result = {
        let view = readback.get_mapped_range(..).map_err(|e| format!("GPU mapped range: {e}"))?;
        let bytes = dst.len() as u64 * PIXEL;
        if (view.len() as u64) < bytes {
            Err(format!("GPU returned {} bytes for {} pixels", view.len(), dst.len()))
        } else {
            bytemuck::cast_slice_mut::<[f32; 4], u8>(dst).copy_from_slice(&view[..bytes as usize]);
            Ok(())
        }
    };
    readback.unmap();
    result
}
