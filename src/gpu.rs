//! GPU executor: runs a [`Plan`] with wgpu compute (`blur.wgsl`), one dispatch per pass,
//! ping-ponging between two storage buffers. The frame is uploaded once and read back once.
//!
//! Anything the driver refuses (no adapter, shader build, out of memory, a frame larger than
//! the buffer limits) comes back as `Err`, and the caller falls back to the CPU reference.

use std::sync::{Arc, mpsc};

use crate::plan::Plan;

const SHADER: &str = include_str!("blur.wgsl");
const GROUP: u32 = 16;
/// Bytes per pixel (RGBA `f32`).
const PIXEL: u64 = 16;

pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    /// The largest frame (bytes) one storage buffer can hold.
    max_bytes: u64,
    name: String,
}

/// Runs `f` inside error scopes so a rejected resource is an `Err`, not a panic or an
/// uncaptured error. (The same containment the EffectCraft GPU crate uses.)
pub(crate) fn scoped<T>(device: &wgpu::Device, label: &str, f: impl FnOnce() -> T) -> Result<T, String> {
    let oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    let validation_error = pollster::block_on(validation.pop());
    let internal_error = pollster::block_on(internal.pop());
    let oom_error = pollster::block_on(oom.pop());
    if let Some(error) = validation_error.or(internal_error).or(oom_error) {
        return Err(format!("GPU {label}: {error}"));
    }
    result.map_err(|_| format!("GPU {label}: the graphics backend panicked"))
}

fn layout_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

impl Gpu {
    /// A device of our own on the best adapter. `Err` says why there is none.
    pub fn new() -> Result<Gpu, String> {
        let desc = wgpu::InstanceDescriptor::new_without_display_handle().with_env();
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(
            instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() }),
        )
        .map_err(|e| format!("no GPU adapter: {e}"))?;
        let info = adapter.get_info();
        let limits = adapter.limits();
        // Frames are big: ask for everything the adapter offers in buffer sizes.
        let max_buffer = u64::from(limits.max_buffer_size);
        let max_binding = u64::from(limits.max_storage_buffer_binding_size);
        let required_limits = wgpu::Limits {
            max_buffer_size: limits.max_buffer_size,
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
            ..wgpu::Limits::default()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("olm blur"),
            required_limits,
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            ..Default::default()
        }))
        .map_err(|e| format!("no GPU device on {}: {e}", info.name))?;
        // A device error must not abort the helper; the render that caused it reports through
        // its own error scope.
        device.on_uncaptured_error(Arc::new(|e| eprintln!("olm blur: uncaptured GPU error: {e}")));

        let (bgl, pipeline) = scoped(&device, "pipeline", || {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("olm blur"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("olm blur"),
                entries: &[
                    layout_entry(0, wgpu::BufferBindingType::Uniform),
                    layout_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                    layout_entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
                    layout_entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
                ],
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("olm blur"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("olm blur"),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            (bgl, pipeline)
        })?;
        Ok(Gpu { device, queue, bgl, pipeline, max_bytes: max_buffer.min(max_binding), name: format!("{} ({:?})", info.name, info.backend) })
    }

    pub(crate) fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub(crate) fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// The largest buffer (bytes) one storage binding can hold.
    pub(crate) fn max_bytes(&self) -> u64 {
        self.max_bytes
    }

    /// The adapter this helper renders on, for logs.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Runs every pass of `plan` on `pixels` (`width × height`, premultiplied RGBA, row 0
    /// first) and writes the result back into `pixels`. On `Err` the pixels are untouched.
    pub fn run(&self, pixels: &mut [[f32; 4]], width: u32, height: u32, plan: &Plan) -> Result<(), String> {
        let count = u64::from(width) * u64::from(height);
        if pixels.len() as u64 != count {
            return Err(format!("pixel buffer has {} pixels, expected {count}", pixels.len()));
        }
        if count == 0 || plan.passes.is_empty() {
            return Ok(());
        }
        let bytes = count * PIXEL;
        if bytes > self.max_bytes {
            return Err(format!("a {width}×{height} frame needs {bytes} bytes; this GPU's buffer limit is {}", self.max_bytes));
        }
        let (gx, gy) = (width.div_ceil(GROUP), height.div_ceil(GROUP));
        if gx > 65535 || gy > 65535 {
            return Err("frame too large for one GPU dispatch".into());
        }

        let (readback, _submitted) = scoped(&self.device, "render", || self.encode(pixels, width, height, plan, bytes, (gx, gy)))?;
        self.read_back(&readback, pixels)
    }

    /// Creates the buffers, records every pass and submits. Returns the buffer holding the result.
    fn encode(&self, pixels: &[[f32; 4]], width: u32, height: u32, plan: &Plan, bytes: u64, groups: (u32, u32)) -> (wgpu::Buffer, wgpu::SubmissionIndex) {
        let buf = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            self.device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let ping = buf("ping", bytes, storage);
        let pong = buf("pong", bytes, storage);
        let readback = buf("readback", bytes, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        self.queue.write_buffer(&ping, 0, bytemuck::cast_slice(pixels));

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("olm blur") });
        for (i, pass) in plan.passes.iter().enumerate() {
            let (src, dst) = if i % 2 == 0 { (&ping, &pong) } else { (&pong, &ping) };
            let uniform = buf("params", 32, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
            let params: [u32; 8] = [width, height, pass.radius, u32::from(pass.horizontal), u32::from(plan.legacy), 0, 0, 0];
            self.queue.write_buffer(&uniform, 0, bytemuck::cast_slice(&params));
            let kernel = buf("kernel", (pass.kernel.len() as u64 * 4).max(4), wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
            self.queue.write_buffer(&kernel, 0, bytemuck::cast_slice(&pass.kernel));
            let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("olm blur"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: dst.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: kernel.as_entire_binding() },
                ],
            });
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("olm blur"), timestamp_writes: None });
            cpass.set_pipeline(&self.pipeline);
            cpass.set_bind_group(0, &group, &[]);
            cpass.dispatch_workgroups(groups.0, groups.1, 1);
        }
        // Pass i writes `pong` when i is even, so after an even number of passes the result is
        // back in `ping`.
        let result = if plan.passes.len() % 2 == 0 { &ping } else { &pong };
        encoder.copy_buffer_to_buffer(result, 0, &readback, 0, bytes);
        let submitted = self.queue.submit([encoder.finish()]);
        (readback, submitted)
    }

    fn read_back(&self, readback: &wgpu::Buffer, pixels: &mut [[f32; 4]]) -> Result<(), String> {
        let (tx, rx) = mpsc::channel();
        readback.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("GPU poll: {e}"))?;
        rx.recv().map_err(|_| "GPU readback callback never ran".to_string())?.map_err(|e| format!("GPU buffer mapping: {e}"))?;
        let result = {
            let view = readback.get_mapped_range(..).map_err(|e| format!("GPU mapped range: {e}"))?;
            if (view.len() as u64) < pixels.len() as u64 * PIXEL {
                Err(format!("GPU returned {} bytes for {} pixels", view.len(), pixels.len()))
            } else {
                // The size was checked above, so this single memcpy cannot fail half way.
                let bytes = pixels.len() * PIXEL as usize;
                bytemuck::cast_slice_mut::<[f32; 4], u8>(pixels).copy_from_slice(&view[..bytes]);
                Ok(())
            }
        };
        readback.unmap();
        result
    }
}
