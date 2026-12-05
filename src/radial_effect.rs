//! "OLM Radial Blur" as EffectCraft sees it: a plug-in API 2 manifest and an `EffectPlugin`
//! around the CPU reference in [`crate::radial`].

use std::sync::OnceLock;

use effectcraft_effects::plugin::{EffectPlugin, PluginFrame, PluginHost, PluginManifest, PluginParam, PluginParamKind, PluginParams};

use crate::dirblur;
use crate::radial::{self, Params, ZoomJob};
use crate::radialgpu::RadialGpu;
use crate::shared;

/// Stable id of the effect (saved in projects, so never change it).
pub const EFFECT_ID: &str = "org.olmblur.radialblur";
const NOISE_LAYER: &str = "noise_layer";
const OUTER: &str = "Outer Blur Parameters";
const INNER: &str = "Inner Blur Parameters";
const ELLIPSE: &str = "Ellipse Parameters";
const NOISE: &str = "Noise Parameters";

fn slider(id: &str, name: &str, group: &str, default: f64, min: f64, max: f64, slider_max: f64, integer: bool) -> PluginParam {
    PluginParam {
        id: id.into(),
        name: name.into(),
        group: group.into(),
        kind: PluginParamKind::Slider { default, min, max, slider_min: Some(min), slider_max: Some(slider_max), decimals: if integer { 0 } else { 2 }, integer },
    }
}

fn other(id: &str, name: &str, group: &str, kind: PluginParamKind) -> PluginParam {
    PluginParam { id: id.into(), name: name.into(), group: group.into(), kind }
}

pub fn manifest() -> PluginManifest {
    let modes = || PluginParamKind::Popup { options: vec!["Add".into(), "Max".into(), "Override".into()], default: 0 };
    PluginManifest {
        api: 2,
        id: EFFECT_ID.into(),
        name: "OLM Radial Blur".into(),
        category: "Blur & Sharpen".into(),
        version: "1.0.0".into(),
        author: "Port of OLM Digital's OLM Radial Blur (Apache-2.0)".into(),
        description: "Radial (zoom) or rotational blur around a centre point that streaks the shapes of the layer.".into(),
        // Same order as the original.
        params: vec![
            other("blur_type", "Blur Type", "", PluginParamKind::Popup { options: vec!["Zoom".into(), "Rotation".into()], default: 0 }),
            other("center", "Center", "", PluginParamKind::Point { default: [0.5, 0.5] }),
            slider("out_strength", "Strength", OUTER, 0.0, 0.0, 2000.0, 800.0, true),
            other("out_mode", "Offset Mode", OUTER, modes()),
            slider("out_offset", "Offset", OUTER, 0.0, 0.0, 500.0, 500.0, true),
            slider("out_fade", "Edge Fade", OUTER, 0.0, 0.0, 100.0, 100.0, true),
            slider("in_strength", "Strength", INNER, 0.0, 0.0, 2000.0, 800.0, true),
            other("in_mode", "Offset Mode", INNER, modes()),
            slider("in_offset", "Offset", INNER, 0.0, 0.0, 500.0, 500.0, true),
            slider("in_fade", "Edge Fade", INNER, 0.0, 0.0, 100.0, 100.0, true),
            other("repeat_border", "Repeat Border", "", PluginParamKind::Checkbox { default: true }),
            slider("ratio", "Ratio", ELLIPSE, 1.0, 1.0, 5.0, 5.0, false),
            other("angle", "Angle", ELLIPSE, PluginParamKind::Angle { default: 0.0 }),
            slider("quality", "Quality", "", 5.0, 1.0, 50.0, 50.0, true),
            slider("gain", "Brightness Gain", "", 1.0, 0.0, 10.0, 10.0, false),
            slider("size_variation", "Size Variation", "", 0.0, 0.0, 100.0, 100.0, false),
            slider("noise_variation", "Noise Variation", NOISE, 0.0, 0.0, 100.0, 100.0, false),
            other("noise_type", "Noise Type", NOISE, PluginParamKind::Popup { options: vec!["Smooth".into(), "Block".into(), "Layer".into()], default: 0 }),
            other(NOISE_LAYER, "Noise Layer", NOISE, PluginParamKind::Layer),
            slider("seed", "Seed", NOISE, 1.0, 0.0, 1000.0, 1000.0, true),
            other("noise_offset", "Offset", NOISE, PluginParamKind::Angle { default: 0.0 }),
            slider("thickness", "Thickness", NOISE, 10.0, 1.0, 100.0, 100.0, false),
        ],
    }
}

/// Reads the host's parameters. Values are clamped to the ranges of the original.
pub fn read_params(p: &PluginParams, scale: f64) -> Params {
    let num = |id: &str, fallback: f64, lo: f64, hi: f64| {
        let v = p.f(id);
        (if v.is_finite() { v } else { fallback }).clamp(lo, hi)
    };
    let c = p.point("center");
    let centre = |v: f64| if v.is_finite() { v as f32 } else { 0.0 };
    Params {
        // Popup items 0, 1 = Zoom, Rotation.
        zoom: num("blur_type", 0.0, 0.0, 1.0).round() < 0.5,
        center: [centre(c[0]), centre(c[1])],
        out_len: num("out_strength", 0.0, 0.0, 2000.0).round() as i32,
        out_mode: num("out_mode", 0.0, 0.0, 2.0).round() as i32 + 1,
        out_offset: num("out_offset", 0.0, 0.0, 500.0).round() as i32,
        out_fade: num("out_fade", 0.0, 0.0, 100.0).round() as i32,
        in_len: num("in_strength", 0.0, 0.0, 2000.0).round() as i32,
        in_mode: num("in_mode", 0.0, 0.0, 2.0).round() as i32 + 1,
        in_offset: num("in_offset", 0.0, 0.0, 500.0).round() as i32,
        in_fade: num("in_fade", 0.0, 0.0, 100.0).round() as i32,
        repeat_border: p.b("repeat_border"),
        ratio: num("ratio", 1.0, 1.0, 5.0) as f32,
        angle: (num("angle", 0.0, -1.0e6, 1.0e6) as f32).to_radians(),
        quality: num("quality", 5.0, 1.0, 50.0).round() as f32,
        gain: num("gain", 1.0, 0.0, 10.0) as f32,
        size_variation: num("size_variation", 0.0, 0.0, 100.0) as f32,
        noise_amount: num("noise_variation", 0.0, 0.0, 100.0) as f32,
        // Popup items 0, 1, 2 = Smooth, Block, Layer = types 1, 2, 3.
        noise_type: num("noise_type", 0.0, 0.0, 2.0).round() as i32 + 1,
        seed: num("seed", 1.0, 0.0, 1000.0).round() as i32,
        // Degrees on the slider, radians in the noise generator (checked against After Effects:
        // unlike OLM Directional Blur, which divides by 36).
        noise_offset: (num("noise_offset", 0.0, -1.0e6, 1.0e6) as f32).to_radians(),
        thickness: num("thickness", 10.0, 1.0, 100.0) as f32,
        scale: if scale.is_finite() && scale > 0.0 { scale as f32 } else { 1.0 },
    }
}

pub struct OlmRadialBlur {
    manifest: PluginManifest,
    pipelines: OnceLock<Result<RadialGpu, String>>,
}

impl OlmRadialBlur {
    pub fn new() -> OlmRadialBlur {
        OlmRadialBlur { manifest: manifest(), pipelines: OnceLock::new() }
    }

    /// The Zoom blur step on the GPU (the CPU reference runs when this says `Err`).
    fn blur_gpu(&self, job: &ZoomJob) -> Result<Vec<[f32; 4]>, String> {
        if std::env::var_os("OLM_NO_GPU").is_some() {
            return Err("GPU disabled by OLM_NO_GPU".into());
        }
        let gpu = shared::gpu().as_ref().map_err(Clone::clone)?;
        match self.pipelines.get_or_init(|| RadialGpu::new(gpu)) {
            Ok(p) => p.run(gpu, job),
            Err(e) => Err(e.clone()),
        }
    }

    fn render_with(&self, frame: &mut PluginFrame, params: &PluginParams, time: f64, host: Option<&dyn PluginHost>) -> Result<(), String> {
        let (w, h) = (frame.width as usize, frame.height as usize);
        let prm = read_params(params, frame.scale);
        let noise = if prm.noise_amount > 0.0 && prm.noise_type == 3 { host.and_then(|h_| noise_luma(h_, time, w, h)) } else { None };
        let Some(out) = radial::render_with(frame.pixels, noise.as_deref(), w, h, &prm, Some(&|job: &ZoomJob| self.blur_gpu(job)))? else { return Ok(()) };
        if out.len() != frame.pixels.len() {
            return Err("the blur produced a different number of pixels".into());
        }
        frame.pixels.copy_from_slice(&out);
        Ok(())
    }
}

impl Default for OlmRadialBlur {
    fn default() -> Self {
        Self::new()
    }
}

/// Luma of the noise layer, resampled (nearest) to the frame size.
fn noise_luma(host: &dyn PluginHost, time: f64, w: usize, h: usize) -> Option<Vec<f32>> {
    let img = host.layer_input(NOISE_LAYER, time)?;
    let (iw, ih) = (img.width as usize, img.height as usize);
    if iw == 0 || ih == 0 || img.pixels.len() != iw * ih {
        return None;
    }
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        let sy = (y * ih / h).min(ih - 1);
        for x in 0..w {
            let sx = (x * iw / w).min(iw - 1);
            let l = dirblur::noise_luma_of(img.pixels[sy * iw + sx]);
            // The host may hand over a white that is a few ulps below 1 (colour conversions); After
            // Effects gives exactly 1.0, and 0.99999994 shortens the kernel by a pixel at a step edge.
            out.push(if l > 0.999_999 && l < 1.000_001 { 1.0 } else { l });
        }
    }
    Some(out)
}

impl EffectPlugin for OlmRadialBlur {
    fn manifest(&self) -> &PluginManifest {
        &self.manifest
    }

    fn source(&self) -> String {
        "helper: OLM Radial Blur (CPU, GPU for Zoom)".into()
    }

    fn render(&self, frame: &mut PluginFrame, params: &PluginParams, time: f64) -> Result<(), String> {
        self.render_with(frame, params, time, None)
    }

    fn render_v2(&self, frame: &mut PluginFrame, params: &PluginParams, time: f64, host: &dyn PluginHost) -> Result<(), String> {
        self.render_with(frame, params, time, Some(host))
    }
}
