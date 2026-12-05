//! "OLM Anti Anti Alias" as EffectCraft sees it: a plug-in API 2 manifest and an `EffectPlugin`
//! that builds the palette on the CPU and runs the three passes on the GPU (CPU reference as a
//! fallback).
//!
//! The original has three buttons (Init, Add automatic colors, Clear) that edit its colour list.
//! EffectCraft plug-ins have no buttons: tick *Use automatic colors* instead (the effect then
//! finds the flat colours itself every frame), or fill the list by hand.

use std::sync::OnceLock;

use effectcraft_effects::plugin::{EffectPlugin, PluginFrame, PluginManifest, PluginParam, PluginParamKind, PluginParams};

use crate::aaa::{self, Params};
use crate::aaagpu::{self, AaaGpu};
use crate::shared;

/// Stable id of the effect (saved in projects, so never change it).
pub const EFFECT_ID: &str = "org.olmblur.antiantialias";
/// Colours in the original's list.
pub const MAX_COLORS: usize = 100;
const GROUP: &str = "Colors list";

fn color_id(i: usize) -> String {
    format!("color_{}", i + 1)
}

pub fn manifest() -> PluginManifest {
    let mut params = vec![
        PluginParam {
            id: "num_colors".into(),
            name: "Number of Colors".into(),
            group: String::new(),
            kind: PluginParamKind::Slider { default: 0.0, min: 0.0, max: MAX_COLORS as f64, slider_min: Some(0.0), slider_max: Some(MAX_COLORS as f64), decimals: 0, integer: true },
        },
        PluginParam { id: "auto_colors".into(), name: "Use automatic colors".into(), group: String::new(), kind: PluginParamKind::Checkbox { default: false } },
    ];
    for i in 0..MAX_COLORS {
        params.push(PluginParam { id: color_id(i), name: format!("Color {}", i + 1), group: GROUP.into(), kind: PluginParamKind::Color { default: [0.0, 0.0, 0.0, 1.0] } });
    }
    params.push(PluginParam { id: "use_gpu".into(), name: "Use GPU".into(), group: "Debug".into(), kind: PluginParamKind::Checkbox { default: false } });
    PluginManifest {
        api: 2,
        id: EFFECT_ID.into(),
        name: "OLM Anti Anti Alias".into(),
        category: "Stylize".into(),
        version: "1.0.0".into(),
        author: "Port of OLM Digital's OLM Anti Anti Alias (Apache-2.0)".into(),
        description: "Get rid of anti-aliasing: snaps every pixel to the nearest colour of a palette. Palette-based, like the original.".into(),
        params,
    }
}

/// Reads the host's parameters.
pub fn read_params(p: &PluginParams) -> Params {
    let n = {
        let v = p.f("num_colors");
        if v.is_finite() { v.round().clamp(0.0, MAX_COLORS as f64) as usize } else { 0 }
    };
    let colors = (0..n)
        .map(|i| {
            let c = p.color(&color_id(i));
            [c[0] as f32, c[1] as f32, c[2] as f32]
        })
        .collect();
    Params { auto: p.b("auto_colors"), colors }
}

pub struct OlmAntiAntiAlias {
    manifest: PluginManifest,
    pipelines: OnceLock<Result<AaaGpu, String>>,
}

impl OlmAntiAntiAlias {
    pub fn new() -> OlmAntiAntiAlias {
        OlmAntiAntiAlias { manifest: manifest(), pipelines: OnceLock::new() }
    }

    fn render_gpu(&self, pixels: &mut [[f32; 4]], w: usize, h: usize, params: &Params) -> Result<(), String> {
        let gpu = shared::gpu().as_ref().map_err(Clone::clone)?;
        match self.pipelines.get_or_init(|| AaaGpu::new(gpu)) {
            Ok(p) => aaagpu::run_effect(gpu, p, pixels, w, h, params),
            Err(e) => Err(e.clone()),
        }
    }
}

impl Default for OlmAntiAntiAlias {
    fn default() -> Self {
        Self::new()
    }
}

impl EffectPlugin for OlmAntiAntiAlias {
    fn manifest(&self) -> &PluginManifest {
        &self.manifest
    }

    fn source(&self) -> String {
        "helper: OLM Anti Anti Alias".into()
    }

    fn render(&self, frame: &mut PluginFrame, params: &PluginParams, _time: f64) -> Result<(), String> {
        let (w, h) = (frame.width as usize, frame.height as usize);
        let prm = read_params(params);
        // 8-bit pictures: the last bit of a colour decides exact ties, so make it After Effects' (see `aaa::snap_8bit`).
        aaa::snap_8bit(frame.pixels);
        // Measured at 1080p: the multi-threaded CPU path (43 ms) beats the GPU one (74 ms, dominated by the 8 MB up/download),
        // so the CPU is the default; the \"Use GPU\" checkbox (Debug group) or OLM_AAA_GPU=1 switches to the GPU path, which frees the CPU (kept, and checked by --selftest).
        if !params.b("use_gpu") && std::env::var_os("OLM_AAA_GPU").is_none() {
            return aaa::run(frame.pixels, w, h, &prm);
        }
        if let Err(e) = self.render_gpu(frame.pixels, w, h, &prm) {
            // The GPU left the pixels untouched (the copy back is the last step); the CPU gives the same picture.
            eprintln!("olm anti anti alias: GPU render failed ({e}); using the CPU");
            aaa::run(frame.pixels, w, h, &prm)?;
        }
        Ok(())
    }
}
