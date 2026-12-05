//! One GPU device for the whole helper, created on first use. `Err` (no GPU) is remembered, so
//! every effect falls back to its CPU reference without retrying.

use std::sync::OnceLock;

use crate::gpu::Gpu;

pub fn gpu() -> &'static Result<Gpu, String> {
    static GPU: OnceLock<Result<Gpu, String>> = OnceLock::new();
    GPU.get_or_init(|| {
        let g = Gpu::new();
        match &g {
            Ok(g) => eprintln!("olm helper: rendering on {}", g.name()),
            Err(e) => eprintln!("olm helper: {e}; using the CPU"),
        }
        g
    })
}
