//! The effect as EffectCraft sees it: a plug-in API 2 manifest and an `EffectPlugin` that turns
//! the host's parameters into a [`Plan`] and runs it on the GPU (CPU reference as a fallback).

use effectcraft_effects::plugin::{EffectPlugin, PluginFrame, PluginManifest, PluginParam, PluginParamKind, PluginParams};

use crate::plan::{self, Params};
use crate::cpu;

/// Stable id of the effect (saved in projects, so never change it).
pub const EFFECT_ID: &str = "org.olmblur.blur";

pub fn manifest() -> PluginManifest {
    let slider = |id: &str, name: &str, default: f64, min: f64, max: f64, slider_max: f64, decimals: u8, integer: bool| PluginParam {
        id: id.into(),
        name: name.into(),
        group: String::new(),
        kind: PluginParamKind::Slider { default, min, max, slider_min: Some(min), slider_max: Some(slider_max), decimals, integer },
    };
    PluginManifest {
        api: 2,
        id: EFFECT_ID.into(),
        name: "OLM Blur".into(),
        category: "Blur & Sharpen".into(),
        version: "1.0.0".into(),
        author: "Port of OLM Digital's OLM Blur (Apache-2.0)".into(),
        description: "Blur the source while keeping the selected divisions.".into(),
        // Same order as the original: Blur Amount, Blur Smoothness, Number of Repeat,
        // Bias Direction, Legacy; the (hidden in the original) Legacy Smoothness is last.
        params: vec![
            slider("amount", "Blur Amount", 5.0, 1.0, 1000.0, 50.0, 2, false),
            slider("repeat", "Number of Repeat", 2.0, 1.0, 10.0, 10.0, 0, true),
            PluginParam {
                id: "bias".into(),
                name: "Bias Direction".into(),
                group: String::new(),
                kind: PluginParamKind::Popup { options: vec!["Vertical".into(), "Horizontal".into()], default: 0 },
            },
            PluginParam { id: "legacy".into(), name: "Legacy".into(), group: String::new(), kind: PluginParamKind::Checkbox { default: false } },
            // The original keeps this parameter permanently hidden; it only matters in Legacy
            // mode, where lower values narrow the kernel (a weaker blur). At 100 (the default)
            // the effect behaves exactly like the original.
            PluginParam {
                id: "smoothness".into(),
                name: "Legacy Smoothness".into(),
                group: "Legacy".into(),
                kind: PluginParamKind::Slider { default: 100.0, min: 1.0, max: 100.0, slider_min: Some(1.0), slider_max: Some(100.0), decimals: 0, integer: true },
            },
        ],
    }
}

/// Reads the host's parameters. Out-of-range values are clamped to the ranges of the original.
pub fn read_params(p: &PluginParams) -> Params {
    let finite = |v: f64, fallback: f64| if v.is_finite() { v } else { fallback };
    Params {
        amount: finite(p.f("amount"), 0.0).clamp(0.0, 1000.0),
        smoothness: finite(p.f("smoothness"), 100.0).clamp(1.0, 100.0),
        repeat: finite(p.f("repeat"), 1.0).round().clamp(1.0, 10.0) as i64,
        // Popup item 1 ("Vertical") runs the horizontal pass first, as in the original.
        horizontal_first: p.f("bias") < 0.5,
        legacy: p.b("legacy"),
    }
}

/// OLM Blur. The GPU (shared with the other effects of this helper) is created on first use; if
/// there is none (or it fails), the CPU reference renders instead, so the effect always works.
pub struct OlmBlur {
    manifest: PluginManifest,
}

impl OlmBlur {
    pub fn new() -> OlmBlur {
        OlmBlur { manifest: manifest() }
    }

    fn render_gpu(&self, pixels: &mut [[f32; 4]], w: u32, h: u32, plan: &plan::Plan) -> Result<(), String> {
        match crate::shared::gpu() {
            Ok(g) => g.run(pixels, w, h, plan),
            Err(e) => Err(e.clone()),
        }
    }
}

impl Default for OlmBlur {
    fn default() -> Self {
        Self::new()
    }
}

impl EffectPlugin for OlmBlur {
    fn manifest(&self) -> &PluginManifest {
        &self.manifest
    }

    fn source(&self) -> String {
        "helper: OLM Blur (GPU)".into()
    }

    fn render(&self, frame: &mut PluginFrame, params: &PluginParams, _time: f64) -> Result<(), String> {
        let (w, h) = (frame.width, frame.height);
        let max_extent = w.max(h);
        let plan = plan::build(&read_params(params), frame.scale, max_extent);
        if plan.passes.is_empty() {
            return Ok(());
        }
        // After Effects blurs the colour *un-premultiplied*, so a nearly transparent pixel
        // carries its full colour into the average. The host hands over premultiplied colour,
        // so convert to straight colour, blur, and premultiply again (alpha is never changed).
        unpremultiply(frame.pixels);
        let result = match self.render_gpu(frame.pixels, w, h, &plan) {
            Ok(()) => Ok(()),
            Err(e) => {
                // The GPU left the pixels untouched; the CPU reference gives the same picture.
                eprintln!("olm blur: GPU render failed ({e}); using the CPU");
                cpu::run(frame.pixels, w as usize, h as usize, &plan)
            }
        };
        premultiply(frame.pixels);
        result
    }
}

/// Premultiplied -> straight colour. Pixels with alpha 0 (or a non-finite alpha) stay as they are.
fn unpremultiply(pixels: &mut [[f32; 4]]) {
    for p in pixels {
        let a = p[3];
        if a != 0.0 && a.is_finite() {
            for c in &mut p[..3] {
                *c /= a;
            }
        }
    }
}

/// Straight -> premultiplied colour, the exact inverse of [`unpremultiply`].
fn premultiply(pixels: &mut [[f32; 4]]) {
    for p in pixels {
        let a = p[3];
        if a != 0.0 && a.is_finite() {
            for c in &mut p[..3] {
                *c *= a;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn premultiply_round_trip() {
        let mut px = vec![[0.2, 0.4, 0.6, 0.5], [0.0, 0.0, 0.0, 0.0], [0.3, 0.3, 0.3, 1.0]];
        let before = px.clone();
        unpremultiply(&mut px);
        assert!((px[0][0] - 0.4).abs() < 1e-6);
        premultiply(&mut px);
        for (a, b) in px.iter().zip(&before) {
            for c in 0..4 {
                assert!((a[c] - b[c]).abs() < 1e-6);
            }
        }
    }
}
