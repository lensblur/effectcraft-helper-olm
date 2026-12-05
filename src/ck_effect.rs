//! "OLM Color Keep" as EffectCraft sees it: a plug-in API 2 manifest and an `EffectPlugin` that
//! runs the per-pixel colour test on the GPU (CPU reference as a fallback).
//!
//! Like the original, a new instance has one colour, black, so at first only black pixels
//! remain: pick the colours to keep, and raise *Enabled Color Num* for more of them.

use std::sync::OnceLock;

use effectcraft_effects::plugin::{EffectPlugin, PluginFrame, PluginManifest, PluginParam, PluginParamKind, PluginParams};

use crate::ck::{self, MAX_COLORS, Params};
use crate::ckgpu::{self, CkGpu};
use crate::shared;

/// Stable id of the effect (saved in projects, so never change it).
pub const EFFECT_ID: &str = "org.olmblur.colorkeep";
const GROUP: &str = "Colors";

fn color_id(i: usize) -> String {
    format!("color_{}", i + 1)
}

pub fn manifest() -> PluginManifest {
    let mut params = vec![PluginParam {
        id: "num_colors".into(),
        name: "Enabled Color Num".into(),
        group: String::new(),
        kind: PluginParamKind::Slider { default: 1.0, min: 1.0, max: MAX_COLORS as f64, slider_min: Some(1.0), slider_max: Some(MAX_COLORS as f64), decimals: 0, integer: true },
    }];
    for i in 0..MAX_COLORS {
        params.push(PluginParam { id: color_id(i), name: format!("Color {}", i + 1), group: GROUP.into(), kind: PluginParamKind::Color { default: [0.0, 0.0, 0.0, 1.0] } });
    }
    PluginManifest {
        api: 2,
        id: EFFECT_ID.into(),
        name: "OLM Color Keep".into(),
        category: "Stylize".into(),
        version: "1.0.0".into(),
        author: "Port of OLM Digital's OLM Color Keep (Apache-2.0)".into(),
        description: "Keeps only the pixels whose colour is in the list and makes everything else transparent (the inverse of a colour key).".into(),
        params,
    }
}

/// Reads the host's parameters.
pub fn read_params(p: &PluginParams) -> Params {
    let n = {
        let v = p.f("num_colors");
        if v.is_finite() { v.round().clamp(0.0, MAX_COLORS as f64) as usize } else { 1 }
    };
    let colors = (0..n)
        .map(|i| {
            let c = p.color(&color_id(i));
            [c[0] as f32, c[1] as f32, c[2] as f32]
        })
        .collect();
    Params { colors }
}

pub struct OlmColorKeep {
    manifest: PluginManifest,
    pipeline: OnceLock<Result<CkGpu, String>>,
}

impl OlmColorKeep {
    pub fn new() -> OlmColorKeep {
        OlmColorKeep { manifest: manifest(), pipeline: OnceLock::new() }
    }

    fn render_gpu(&self, pixels: &mut [[f32; 4]], w: usize, h: usize, params: &Params) -> Result<(), String> {
        let gpu = shared::gpu().as_ref().map_err(Clone::clone)?;
        match self.pipeline.get_or_init(|| CkGpu::new(gpu)) {
            Ok(p) => ckgpu::run_effect(gpu, p, pixels, w, h, params),
            Err(e) => Err(e.clone()),
        }
    }
}

impl Default for OlmColorKeep {
    fn default() -> Self {
        Self::new()
    }
}

impl EffectPlugin for OlmColorKeep {
    fn manifest(&self) -> &PluginManifest {
        &self.manifest
    }

    fn source(&self) -> String {
        "helper: OLM Color Keep (GPU)".into()
    }

    fn render(&self, frame: &mut PluginFrame, params: &PluginParams, _time: f64) -> Result<(), String> {
        let (w, h) = (frame.width as usize, frame.height as usize);
        let prm = read_params(params);
        if let Err(e) = self.render_gpu(frame.pixels, w, h, &prm) {
            // The GPU left the pixels untouched (the copy back is the last step); the CPU gives the same picture.
            eprintln!("olm color keep: GPU render failed ({e}); using the CPU");
            ck::run(frame.pixels, &prm);
        }
        Ok(())
    }
}
