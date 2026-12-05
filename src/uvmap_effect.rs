//! "OLM UV Map" as EffectCraft sees it (plug-in API 2, CPU implementation in `uvmap.rs`).
//!
//! The effect is applied to the UV map layer; the Texture parameter picks the texture layer. The
//! host resamples the texture layer into this layer's buffer (centred when the sizes differ), so
//! the texture should have the size of the UV map layer.

use effectcraft_effects::plugin::{EffectPlugin, PluginFrame, PluginHost, PluginManifest, PluginParam, PluginParamKind, PluginParams};

use crate::uvmap::{self, Params};

pub const EFFECT_ID: &str = "org.olmblur.uvmap";
const TEXTURE: &str = "texture";

pub fn manifest() -> PluginManifest {
    let p = |id: &str, name: &str, kind: PluginParamKind| PluginParam { id: id.into(), name: name.into(), group: String::new(), kind };
    PluginManifest {
        api: 2,
        id: EFFECT_ID.into(),
        name: "OLM UV Map".into(),
        category: "Distort".into(),
        version: "0.1.0".into(),
        author: "Port of OLM Digital's OLM UV Map (Apache-2.0)".into(),
        description: "Maps a texture layer onto the UV map this effect is applied to (red = U, green = V), with Nearest, Bilinear or Trilinear (mipmap) interpolation.".into(),
        params: vec![
            p(TEXTURE, "Texture", PluginParamKind::Layer),
            p("interp", "Interpolation Method", PluginParamKind::Popup { options: ["Nearest Neighbor", "Bilinear", "Trilinear"].map(String::from).to_vec(), default: 2 }),
            p("smooth", "Smoothness", PluginParamKind::Slider { default: 0.5, min: 0.0, max: 1.0, slider_min: Some(0.0), slider_max: Some(1.0), decimals: 2, integer: false }),
        ],
    }
}

pub fn read_params(pp: &PluginParams) -> Params {
    let i = pp.f("interp");
    let s = pp.f("smooth");
    Params {
        interp: if i.is_finite() { (i.round().clamp(0.0, 2.0) as u32) + 1 } else { uvmap::INTERP_TRILINEAR },
        smooth: if s.is_finite() { s.clamp(0.0, 1.0) as f32 } else { 0.5 },
    }
}

pub struct OlmUvMap {
    manifest: PluginManifest,
}

impl OlmUvMap {
    pub fn new() -> Self {
        Self { manifest: manifest() }
    }
}

impl Default for OlmUvMap {
    fn default() -> Self {
        Self::new()
    }
}

impl EffectPlugin for OlmUvMap {
    fn manifest(&self) -> &PluginManifest {
        &self.manifest
    }

    fn source(&self) -> String {
        "helper: OLM UV Map (CPU)".into()
    }

    /// Without the host (no texture available) the result is transparent, like an unset Texture.
    fn render(&self, frame: &mut PluginFrame, params: &PluginParams, _time: f64) -> Result<(), String> {
        let (w, h) = (frame.width as usize, frame.height as usize);
        uvmap::run(frame.pixels, w, h, None, &read_params(params));
        Ok(())
    }

    fn render_v2(&self, frame: &mut PluginFrame, params: &PluginParams, time: f64, host: &dyn PluginHost) -> Result<(), String> {
        let (w, h) = (frame.width as usize, frame.height as usize);
        let prm = read_params(params);
        let tex = if params.layer(TEXTURE).is_some() { host.layer_input(TEXTURE, time) } else { None };
        let tex = tex.filter(|t| t.width > 0 && t.height > 0 && t.pixels.len() == t.width as usize * t.height as usize);
        uvmap::run(frame.pixels, w, h, tex.as_ref().map(|t| (t.pixels.as_slice(), t.width as usize, t.height as usize)), &prm);
        Ok(())
    }
}
