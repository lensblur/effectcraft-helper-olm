//! "OLM Distance Gradation" as EffectCraft sees it (plug-in API 2, CPU implementation in `dg.rs`).
//!
//! Limitation: the original enlarges the output by the padding (Outside / Both); EffectCraft cannot
//! grow a layer, so the result is cropped to the layer.

use effectcraft_effects::plugin::{EffectPlugin, PluginFrame, PluginManifest, PluginParam, PluginParamKind, PluginParams};

use crate::dg::{self, Params};

pub const EFFECT_ID: &str = "org.olmblur.distancegradation";

fn p(id: &str, name: &str, kind: PluginParamKind) -> PluginParam {
    PluginParam { id: id.into(), name: name.into(), group: String::new(), kind }
}

fn popup(id: &str, name: &str, options: &[&str], default: u32) -> PluginParam {
    p(id, name, PluginParamKind::Popup { options: options.iter().map(|s| s.to_string()).collect(), default })
}

fn int(id: &str, name: &str, default: f64, max: f64, slider_max: f64) -> PluginParam {
    p(id, name, PluginParamKind::Slider { default, min: 0.0, max, slider_min: Some(0.0), slider_max: Some(slider_max), decimals: 0, integer: true })
}

pub fn manifest() -> PluginManifest {
    let params = vec![
        p("invert", "Invert", PluginParamKind::Checkbox { default: false }),
        popup("in_out", "In/Out", &["Inside", "Outside", "Both"], 0),
        int("inside_thr", "Inside Threshold", 128.0, 1000.0, 1000.0),
        int("outside_thr", "Outside Threshold", 128.0, 1000.0, 1000.0),
        popup("render", "Render Mode", &["RGB", "Layer"], 0),
        p("use_bg", "Use Background Color", PluginParamKind::Checkbox { default: false }),
        p("gradation", "Gradation Color", PluginParamKind::Color { default: [1.0, 0.0, 0.0, 1.0] }),
        p("bg", "BG Color", PluginParamKind::Color { default: [0.0, 0.0, 0.0, 1.0] }),
        popup("interp", "Interpolation Mode", &["Constant", "Linear", "Sphere", "Power"], 1),
        p("power", "Power", PluginParamKind::Slider { default: 1.0, min: 0.01, max: 5.0, slider_min: Some(0.01), slider_max: Some(5.0), decimals: 2, integer: false }),
        popup("blur_mode", "Blur Mode", &["No Blur", "Blur No Scale", "Blur"], 0),
        int("blur_size", "Blur Size", 0.0, 4096.0, 500.0),
        p("padding", "Use Padding", PluginParamKind::Checkbox { default: false }),
    ];
    PluginManifest {
        api: 2,
        id: EFFECT_ID.into(),
        name: "OLM Distance Gradation".into(),
        category: "Stylize".into(),
        version: "0.1.1".into(),
        author: "Port of OLM Digital's OLM Distance Gradation (Apache-2.0)".into(),
        description: "Generates a colour gradation from the distance to the edge of the layer's alpha (inside, outside or both), with constant / linear / sphere / power interpolation and optional blur.".into(),
        params,
    }
}

fn idx(pp: &PluginParams, id: &str, n: u32) -> u32 {
    let v = pp.f(id);
    if v.is_finite() { (v.round().clamp(0.0, f64::from(n - 1)) as u32) + 1 } else { 1 }
}

fn int_of(pp: &PluginParams, id: &str, max: f64) -> i32 {
    let v = pp.f(id);
    if v.is_finite() { v.round().clamp(0.0, max) as i32 } else { 0 }
}

fn rgb(pp: &PluginParams, id: &str) -> [f32; 3] {
    let c = pp.color(id);
    [c[0] as f32, c[1] as f32, c[2] as f32]
}

pub fn read_params(pp: &PluginParams) -> Params {
    Params {
        invert: pp.b("invert"),
        in_out: idx(pp, "in_out", 3),
        inside_thr: int_of(pp, "inside_thr", 1000.0),
        outside_thr: int_of(pp, "outside_thr", 1000.0),
        render: idx(pp, "render", 2),
        use_bg: pp.b("use_bg"),
        gradation: rgb(pp, "gradation"),
        bg: rgb(pp, "bg"),
        interp: idx(pp, "interp", 4),
        power: { let v = pp.f("power"); if v.is_finite() { v.clamp(0.01, 5.0) as f32 } else { 1.0 } },
        blur_mode: idx(pp, "blur_mode", 3),
        blur_size: int_of(pp, "blur_size", 4096.0),
        padding: pp.b("padding"),
    }
}

pub struct OlmDistanceGradation {
    manifest: PluginManifest,
}

impl OlmDistanceGradation {
    pub fn new() -> Self {
        Self { manifest: manifest() }
    }
}

impl Default for OlmDistanceGradation {
    fn default() -> Self {
        Self::new()
    }
}

impl EffectPlugin for OlmDistanceGradation {
    fn manifest(&self) -> &PluginManifest {
        &self.manifest
    }

    fn source(&self) -> String {
        "helper: OLM Distance Gradation (CPU)".into()
    }

    fn render(&self, frame: &mut PluginFrame, params: &PluginParams, _time: f64) -> Result<(), String> {
        let (w, h) = (frame.width as usize, frame.height as usize);
        dg::run(frame.pixels, w, h, &read_params(params));
        Ok(())
    }
}
