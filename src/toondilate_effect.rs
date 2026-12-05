//! "OLM Toon Dilate" as EffectCraft sees it (plug-in API 2, CPU implementation in `toondilate.rs`).

use effectcraft_effects::plugin::{EffectPlugin, PluginFrame, PluginManifest, PluginParam, PluginParamKind, PluginParams};

use crate::toondilate::{self, Params};

pub const EFFECT_ID: &str = "org.olmblur.toondilate";

pub fn manifest() -> PluginManifest {
    PluginManifest {
        api: 2,
        id: EFFECT_ID.into(),
        name: "OLM Toon Dilate".into(),
        category: "Stylize".into(),
        version: "0.1.0".into(),
        author: "Port of OLM Digital's OLM Toon Dilate (Apache-2.0)".into(),
        description: "Dilates the fully opaque (alpha = 1) regions of the layer towards the transparent and semi-transparent pixels around them.".into(),
        params: vec![PluginParam {
            id: "radius".into(),
            name: "Search Radius".into(),
            group: String::new(),
            kind: PluginParamKind::Slider { default: toondilate::DEFAULT_RADIUS as f64, min: 0.0, max: toondilate::MAX_RADIUS as f64, slider_min: Some(0.0), slider_max: Some(toondilate::MAX_RADIUS as f64), decimals: 1, integer: false },
        }],
    }
}

pub fn read_params(pp: &PluginParams, scale: f64) -> Params {
    let r = pp.f("radius");
    Params {
        radius: if r.is_finite() { r.clamp(0.0, toondilate::MAX_RADIUS as f64) as f32 } else { toondilate::DEFAULT_RADIUS },
        scale: if scale.is_finite() && scale > 0.0 { scale as f32 } else { 1.0 },
    }
}

pub struct OlmToonDilate {
    manifest: PluginManifest,
}

impl OlmToonDilate {
    pub fn new() -> Self {
        Self { manifest: manifest() }
    }
}

impl Default for OlmToonDilate {
    fn default() -> Self {
        Self::new()
    }
}

impl EffectPlugin for OlmToonDilate {
    fn manifest(&self) -> &PluginManifest {
        &self.manifest
    }

    fn source(&self) -> String {
        "helper: OLM Toon Dilate (CPU)".into()
    }

    fn render(&self, frame: &mut PluginFrame, params: &PluginParams, _time: f64) -> Result<(), String> {
        let (w, h) = (frame.width as usize, frame.height as usize);
        toondilate::run(frame.pixels, w, h, &read_params(params, frame.scale));
        Ok(())
    }
}
