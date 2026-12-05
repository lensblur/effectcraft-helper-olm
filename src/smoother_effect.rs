//! "OLM Smoother 2" as EffectCraft sees it (CPU implementation; the run logic is sequential per edge).
//!
//! The original hides *Gamma Correction* for Oklab and shows the gamma colours only in the
//! "Gamma Colors" mode; EffectCraft cannot hide parameters, so those settings are simply ignored
//! when they do not apply (see the descriptions).

use effectcraft_effects::plugin::{EffectPlugin, PluginFrame, PluginManifest, PluginParam, PluginParamKind, PluginParams};

use crate::smoother::{self, Params};

pub const EFFECT_ID: &str = "org.olmblur.smoother2";
pub const MAX_GAMMA_COLORS: usize = 5;
const GROUP: &str = "Gamma";

fn slider(id: &str, name: &str, group: &str, def: f64, min: f64, max: f64, decimals: u8, integer: bool) -> PluginParam {
    PluginParam { id: id.into(), name: name.into(), group: group.into(), kind: PluginParamKind::Slider { default: def, min, max, slider_min: Some(min), slider_max: Some(max), decimals, integer } }
}

pub fn manifest() -> PluginManifest {
    let mut params = vec![
        PluginParam { id: "use_key".into(), name: "Enable Color Key".into(), group: String::new(), kind: PluginParamKind::Checkbox { default: false } },
        PluginParam { id: "key_color".into(), name: "Color Key".into(), group: String::new(), kind: PluginParamKind::Color { default: [1.0, 1.0, 1.0, 1.0] } },
        PluginParam { id: "invert_key".into(), name: "Invert Color Key".into(), group: String::new(), kind: PluginParamKind::Checkbox { default: false } },
        slider("smoothness", "Smoothness", "", 100.0, 0.0, 100.0, 0, true),
        slider("extra", "Extra Smooth", "", 0.0, 0.0, 100.0, 0, true),
        slider("range", "Smooth Range", "", 2.0, 0.0, 100.0, 2, false),
        PluginParam {
            id: "version".into(),
            name: "Smoother Version".into(),
            group: String::new(),
            kind: PluginParamKind::Popup { options: vec!["v1 (sRGB)".into(), "v2 (Linear)".into(), "v2 (Oklab)".into()], default: 1 },
        },
        PluginParam {
            id: "gamma_mode".into(),
            name: "Gamma Correction (not for Oklab)".into(),
            group: GROUP.into(),
            kind: PluginParamKind::Popup { options: vec!["None".into(), "Gamma Colors".into(), "All Colors".into()], default: 0 },
        },
        slider("gamma", "Gamma Value", GROUP, 2.4, 1.0, 2.4, 2, false),
        slider("num_gamma", "Number of Gamma Colors (Gamma Colors only)", GROUP, 1.0, 1.0, MAX_GAMMA_COLORS as f64, 0, true),
    ];
    for i in 0..MAX_GAMMA_COLORS {
        params.push(PluginParam { id: format!("gamma_color_{}", i + 1), name: format!("Gamma Color {}", i + 1), group: GROUP.into(), kind: PluginParamKind::Color { default: [0.0, 0.0, 0.0, 1.0] } });
    }
    PluginManifest {
        api: 2,
        id: EFFECT_ID.into(),
        name: "OLM Smoother 2".into(),
        category: "Stylize".into(),
        version: "0.9.0".into(),
        author: "Port of OLM Digital's OLM Smoother v2 (Apache-2.0)".into(),
        description: "Morphological anti-aliasing for flat-colour artwork. Straight edges and 45-degree chains were checked against the original; alpha edges and thin features are approximations.".into(),
        params,
    }
}

pub fn read_params(p: &PluginParams) -> Params {
    let num = |id: &str, lo: f64, hi: f64, def: f64| {
        let v = p.f(id);
        if v.is_finite() { v.clamp(lo, hi) } else { def }
    };
    let rgb = |id: &str| {
        let c = p.color(id);
        [c[0] as f32, c[1] as f32, c[2] as f32]
    };
    let n = num("num_gamma", 1.0, MAX_GAMMA_COLORS as f64, 1.0).round() as usize;
    let mode = num("gamma_mode", 0.0, 2.0, 0.0).round() as u8;
    Params {
        version: num("version", 0.0, 2.0, 1.0).round() as u8,
        smoothness: (num("smoothness", 0.0, 100.0, 100.0).round() / 100.0) as f32,
        extra: (num("extra", 0.0, 100.0, 0.0).round() / 100.0) as f32,
        range: (num("range", 0.0, 100.0, 2.0) * 0.01) as f32,
        key_enabled: p.b("use_key"),
        key_color: rgb("key_color"),
        key_invert: p.b("invert_key"),
        gamma_mode: mode,
        gamma: num("gamma", 1.0, 2.4, 2.4) as f32,
        gamma_colors: if mode == 1 { (0..n).map(|i| rgb(&format!("gamma_color_{}", i + 1))).collect() } else { Vec::new() },
    }
}

pub struct OlmSmoother2 {
    manifest: PluginManifest,
}

impl OlmSmoother2 {
    pub fn new() -> OlmSmoother2 {
        OlmSmoother2 { manifest: manifest() }
    }
}

impl Default for OlmSmoother2 {
    fn default() -> Self {
        Self::new()
    }
}

impl EffectPlugin for OlmSmoother2 {
    fn manifest(&self) -> &PluginManifest {
        &self.manifest
    }
    fn source(&self) -> String {
        "helper: OLM Smoother 2 (CPU)".into()
    }
    fn render(&self, frame: &mut PluginFrame, params: &PluginParams, _time: f64) -> Result<(), String> {
        smoother::run(frame.pixels, frame.width as usize, frame.height as usize, &read_params(params))
    }
}
