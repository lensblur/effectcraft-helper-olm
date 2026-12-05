//! "OLM Directional Blur" as EffectCraft sees it: a plug-in API 2 manifest and an `EffectPlugin`
//! that prepares the frame on the CPU ([`crate::dirblur::prepare`]) and runs the heavy step on the
//! GPU ([`crate::dirgpu`]), with the CPU reference as a fallback.

use std::sync::OnceLock;

use effectcraft_effects::plugin::{EffectPlugin, PluginFrame, PluginHost, PluginManifest, PluginParam, PluginParamKind, PluginParams};

use crate::dirblur::{self, Params};
use crate::dirgpu::DirGpu;
use crate::shared;

/// Stable id of the effect (saved in projects, so never change it).
pub const EFFECT_ID: &str = "org.olmblur.directionalblur";
const NOISE_LAYER: &str = "noise_layer";
const FRONT: &str = "Front Blur Parameters";
const BACK: &str = "Back Blur Parameters";
const NOISE: &str = "Noise Parameters";
/// Largest work canvas (pixels) the effect accepts; bigger frames would need several GB.
const MAX_CANVAS: usize = 36_000_000;

fn slider(id: &str, name: &str, group: &str, default: f64, min: f64, max: f64, slider_max: f64, integer: bool) -> PluginParam {
    PluginParam {
        id: id.into(),
        name: name.into(),
        group: group.into(),
        kind: PluginParamKind::Slider { default, min, max, slider_min: Some(min), slider_max: Some(slider_max), decimals: if integer { 0 } else { 2 }, integer },
    }
}

pub fn manifest() -> PluginManifest {
    let other = |id: &str, name: &str, group: &str, kind: PluginParamKind| PluginParam { id: id.into(), name: name.into(), group: group.into(), kind };
    PluginManifest {
        api: 2,
        id: EFFECT_ID.into(),
        name: "OLM Directional Blur".into(),
        category: "Blur & Sharpen".into(),
        version: "1.0.0".into(),
        author: "Port of OLM Digital's OLM Directional Blur (Apache-2.0)".into(),
        description: "Directional blur that streaks the shapes of the layer along an angle.".into(),
        // Same order as the original.
        params: vec![
            other("angle", "Angle", "", PluginParamKind::Angle { default: 0.0 }),
            slider("gain", "Brightness Gain", "", 1.0, 0.0, 10.0, 10.0, false),
            slider("size_variation", "Size Variation", "", 0.0, 0.0, 100.0, 100.0, false),
            slider("front_strength", "Blur Strength", FRONT, 0.0, 0.0, 4000.0, 1000.0, true),
            slider("front_fade", "Alpha Fade", FRONT, 0.0, 0.0, 100.0, 100.0, true),
            slider("front_sharp", "Sharp Tail", FRONT, 0.0, 0.0, 100.0, 100.0, false),
            slider("back_strength", "Blur Strength", BACK, 0.0, 0.0, 4000.0, 1000.0, true),
            slider("back_fade", "Alpha Fade", BACK, 0.0, 0.0, 100.0, 100.0, true),
            slider("back_sharp", "Sharp Tail", BACK, 0.0, 0.0, 100.0, 100.0, false),
            slider("noise_variation", "Noise Variation", NOISE, 0.0, 0.0, 100.0, 100.0, false),
            other("noise_type", "Noise Type", NOISE, PluginParamKind::Popup { options: vec!["Smooth".into(), "Block".into(), "Layer".into()], default: 0 }),
            other(NOISE_LAYER, "Noise Layer", NOISE, PluginParamKind::Layer),
            slider("seed", "Seed", NOISE, 1.0, 0.0, 1000.0, 1000.0, true),
            slider("noise_offset", "Offset", NOISE, 0.0, 0.0, 360.0, 360.0, false),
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
    Params {
        angle_deg: num("angle", 0.0, -1.0e6, 1.0e6) as f32,
        gain: num("gain", 1.0, 0.0, 10.0) as f32,
        size_variation: num("size_variation", 0.0, 0.0, 100.0) as f32,
        front_len: num("front_strength", 0.0, 0.0, 4000.0).round() as i32,
        front_fade: num("front_fade", 0.0, 0.0, 100.0).round() as i32,
        front_sharp: num("front_sharp", 0.0, 0.0, 100.0) as f32,
        back_len: num("back_strength", 0.0, 0.0, 4000.0).round() as i32,
        back_fade: num("back_fade", 0.0, 0.0, 100.0).round() as i32,
        back_sharp: num("back_sharp", 0.0, 0.0, 100.0) as f32,
        noise_amount: num("noise_variation", 0.0, 0.0, 100.0) as f32,
        // Popup items 0, 1, 2 = Smooth, Block, Layer = types 1, 2, 3.
        noise_type: num("noise_type", 0.0, 0.0, 2.0).round() as i32 + 1,
        seed: num("seed", 1.0, 0.0, 1000.0).round() as i32,
        noise_offset: num("noise_offset", 0.0, 0.0, 360.0) as f32,
        thickness: num("thickness", 10.0, 1.0, 100.0) as f32,
        scale: if scale.is_finite() && scale > 0.0 { scale as f32 } else { 1.0 },
    }
}

pub struct OlmDirectionalBlur {
    manifest: PluginManifest,
    pipelines: OnceLock<Result<DirGpu, String>>,
}

impl OlmDirectionalBlur {
    pub fn new() -> OlmDirectionalBlur {
        OlmDirectionalBlur { manifest: manifest(), pipelines: OnceLock::new() }
    }

    fn render_gpu(&self, prep: &dirblur::Prep) -> Result<Vec<[f32; 4]>, String> {
        let gpu = shared::gpu().as_ref().map_err(Clone::clone)?;
        let pipelines = self.pipelines.get_or_init(|| DirGpu::new(gpu));
        match pipelines {
            Ok(p) => p.run(gpu, prep),
            Err(e) => Err(e.clone()),
        }
    }

    fn render_with(&self, frame: &mut PluginFrame, params: &PluginParams, time: f64, host: Option<&dyn PluginHost>) -> Result<(), String> {
        let (w, h) = (frame.width as usize, frame.height as usize);
        let prm = read_params(params, frame.scale);
        let noise = if prm.noise_amount > 0.0 && prm.noise_type == 3 { host.and_then(|h_| noise_luma(h_, time, w, h)) } else { None };
        // Plain case (no Size Variation / Sharp Tail / noise): the GPU rotates and prepares the frame itself, only 8 MB go up.
        if let Some(lite) = dirblur::prepare_lite(frame.pixels, w, h, &prm) {
            if lite.prep.ww * lite.prep.wh <= MAX_CANVAS {
                // `lite` borrows the frame, so the blur is submitted first and its result is then read straight into the frame.
                let submitted = shared::gpu().as_ref().map_err(Clone::clone).and_then(|gpu| match self.pipelines.get_or_init(|| DirGpu::new(gpu)) {
                    Ok(p) => p.submit_lite(gpu, &lite),
                    Err(e) => Err(e.clone()),
                });
                let gpu_out = submitted.and_then(|pending| shared::gpu().as_ref().map_err(Clone::clone).and_then(|gpu| pending.read_into(gpu, frame.pixels)));
                match gpu_out {
                    Ok(()) => return Ok(()),
                    Err(e) => eprintln!("olm directional blur: GPU preparation failed ({e}); using the general path"),
                }
            }
        }
        let Some(prep) = dirblur::prepare(frame.pixels, noise.as_deref(), w, h, &prm) else { return Ok(()) };
        if prep.ww * prep.wh > MAX_CANVAS {
            return Err(format!("frame too large for OLM Directional Blur ({}×{} work canvas)", prep.ww, prep.wh));
        }
        let out = match self.render_gpu(&prep) {
            Ok(o) => o,
            Err(e) => {
                eprintln!("olm directional blur: GPU render failed ({e}); using the CPU");
                dirblur::finish_cpu(&prep)
            }
        };
        if out.len() != frame.pixels.len() {
            return Err("the blur produced a different number of pixels".into());
        }
        frame.pixels.copy_from_slice(&out);
        Ok(())
    }
}

impl Default for OlmDirectionalBlur {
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
            out.push(dirblur::noise_luma_of(img.pixels[sy * iw + sx]));
        }
    }
    Some(out)
}

impl EffectPlugin for OlmDirectionalBlur {
    fn manifest(&self) -> &PluginManifest {
        &self.manifest
    }

    fn source(&self) -> String {
        "helper: OLM Directional Blur (GPU)".into()
    }

    fn render(&self, frame: &mut PluginFrame, params: &PluginParams, time: f64) -> Result<(), String> {
        self.render_with(frame, params, time, None)
    }

    fn render_v2(&self, frame: &mut PluginFrame, params: &PluginParams, time: f64, host: &dyn PluginHost) -> Result<(), String> {
        self.render_with(frame, params, time, Some(host))
    }
}
