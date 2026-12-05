//! "OLM KiraKira" as EffectCraft sees it (plug-in API 2, CPU implementation in `kirakira.rs`).

use effectcraft_effects::plugin::{EffectPlugin, PluginFrame, PluginManifest, PluginParam, PluginParamKind, PluginParams};

use std::sync::OnceLock;

use crate::kirakira::{Blur, Channel, Merge, Params};
use crate::kirakira_gpu::KiraGpu;
use crate::shared;

pub const EFFECT_ID: &str = "org.olmblur.kirakira";

fn p(id: &str, name: &str, group: &str, kind: PluginParamKind) -> PluginParam {
    PluginParam { id: id.into(), name: name.into(), group: group.into(), kind }
}
fn int(def: f64, max: f64, smax: f64) -> PluginParamKind {
    PluginParamKind::Slider { default: def, min: 0.0, max, slider_min: Some(0.0), slider_max: Some(smax), decimals: 0, integer: true }
}
fn popup(o: &[&str], default: u32) -> PluginParamKind {
    PluginParamKind::Popup { options: o.iter().map(|s| s.to_string()).collect(), default }
}

const DIRS: [(&str, &str); 5] = [("v", "Vertical"), ("h", "Horizontal"), ("d", "Diagonal"), ("d2", "Diagonal 2"), ("hl", "Highlight")];

pub fn manifest() -> PluginManifest {
    let mut params = vec![
        p("channel", "Channel", "", popup(&["Alpha", "Luminance", "RGB", "Brightness"], 0)),
        p("blur", "Blur Mode", "", popup(&["Box", "Approximated Gaussian", "Gaussian", "Exponential"], 1)),
        p("merge", "Merge mode", "", popup(&["premultiply", "add"], 0)),
        p("approx", "Approximated Input", "", PluginParamKind::Checkbox { default: false }),
        p("gain", "Brightness Gain", "", PluginParamKind::Slider { default: 1.0, min: 0.0, max: 100.0, slider_min: Some(0.0), slider_max: Some(10.0), decimals: 3, integer: false }),
        p("strength", "Strength multiplier", "", int(100.0, 1000.0, 400.0)),
        p("fade", "Fade Out", "", PluginParamKind::Slider { default: 0.0, min: 0.0, max: 1.0, slider_min: Some(0.0), slider_max: Some(1.0), decimals: 1, integer: false }),
        p("glow_opacity", "Glow Opacity", "", int(100.0, 10000.0, 200.0)),
        p("source_opacity", "Source Opacity", "", int(100.0, 100.0, 100.0)),
    ];
    let names = [("v", "Vertical Length", "Vertical Color", "vlen"), ("h", "Horizontal Length", "Horizontal Color", "hlen"), ("d", "Diagonal Length", "Diagonal Color", "dlen"), ("d2", "Diagonal 2 length", "Diagonal Color2", "d2len"), ("hl", "Highlight Radius", "Highlight Color", "hllen")];
    for (id, ln, cn, lid) in names {
        let def = if id == "hl" { 0.0 } else { 50.0 };
        params.push(p(lid, ln, "", int(def, 1000.0, 200.0)));
        params.push(p(&format!("col_{id}"), cn, "", PluginParamKind::Color { default: [1.0, 1.0, 1.0, 1.0] }));
    }
    params.push(p("rotation", "Glow Rotation", "", PluginParamKind::Angle { default: 0.0 }));
    params.push(p("renderer", "Renderer", "Debug", popup(&["Auto (GPU if available)", "CPU only"], 0)));
    params.push(p("debug", "Debug View", "Debug", popup(&["Off", "Extracted source", "Vertical blur", "Horizontal blur", "Diagonal blur", "Diagonal 2 blur", "Highlight blur", "Glow only (no merge)"], 0)));
    PluginManifest {
        api: 2,
        id: EFFECT_ID.into(),
        name: "OLM KiraKira".into(),
        category: "Stylize".into(),
        version: "0.1.0".into(),
        author: "Port of OLM Digital's OLM KiraKira (Apache-2.0)".into(),
        description: "Star / streak glow: blurs bright areas along vertical, horizontal and diagonal directions and merges them with the source. Ramp colouring of the original is not available.".into(),
        params,
    }
}

pub fn read_params(pp: &PluginParams, scale: f64) -> Params {
    let f = |id: &str, lo: f64, hi: f64, d: f64| { let v = pp.f(id); if v.is_finite() { v.clamp(lo, hi) } else { d } };
    let len = |id: &str| f(id, 0.0, 1000.0, 0.0).round() as i32;
    let sel = |id: &str, n: u32| (pp.f(id).round().max(0.0) as u32).min(n - 1);
    let mut colors = [[1.0f32; 3]; 5];
    for (i, (id, _)) in DIRS.iter().enumerate() {
        let c = pp.color(&format!("col_{id}"));
        colors[i] = [c[0] as f32, c[1] as f32, c[2] as f32];
    }
    Params {
        rotation_deg: f("rotation", -1.0e6, 1.0e6, 0.0) as f32,
        gain: f("gain", 0.0, 1000.0, 1.0) as f32,
        strength: (f("strength", 0.0, 1000.0, 100.0) * 0.01) as f32,
        fade: (f("fade", 0.0, 1.0, 0.0) * 0.2) as f32,
        lens: [len("vlen"), len("hlen"), len("dlen"), len("d2len"), len("hllen")],
        glow_opacity: (f("glow_opacity", 0.0, 10000.0, 100.0) * 0.01) as f32,
        source_opacity: (f("source_opacity", 0.0, 100.0, 100.0) * 0.01) as f32,
        channel: [Channel::Alpha, Channel::Luminance, Channel::Rgb, Channel::Brightness][sel("channel", 4) as usize],
        merge: [Merge::Premultiply, Merge::Add][sel("merge", 2) as usize],
        blur: [Blur::Box, Blur::ApproxGauss, Blur::Gauss, Blur::Exponential][sel("blur", 4) as usize],
        approx_input: pp.b("approx"),
        colors,
        debug: sel("debug", 8) as u8,
        use_gpu: sel("renderer", 2) == 0,
        scale: if scale.is_finite() && scale > 0.0 { scale as f32 } else { 1.0 },
    }
}

pub struct OlmKiraKira {
    manifest: PluginManifest,
    pipelines: OnceLock<Result<KiraGpu, String>>,
}

impl OlmKiraKira {
    pub fn new() -> Self {
        Self { manifest: manifest(), pipelines: OnceLock::new() }
    }
}

impl Default for OlmKiraKira {
    fn default() -> Self {
        Self::new()
    }
}

impl OlmKiraKira {
    fn render_gpu(&self, px: &mut [[f32; 4]], w: usize, h: usize, prm: &Params) -> Result<(), String> {
        let gpu = shared::gpu().as_ref().map_err(Clone::clone)?;
        let pipelines = self.pipelines.get_or_init(|| KiraGpu::new(gpu));
        match pipelines {
            // Ok(false): nothing to draw, the frame stays as it is.
            Ok(k) => k.run(gpu, px, w, h, prm).map(|_| ()),
            Err(e) => Err(e.clone()),
        }
    }
}

impl EffectPlugin for OlmKiraKira {
    fn manifest(&self) -> &PluginManifest {
        &self.manifest
    }

    fn source(&self) -> String {
        "helper: OLM KiraKira (CPU)".into()
    }

    fn render(&self, frame: &mut PluginFrame, params: &PluginParams, _time: f64) -> Result<(), String> {
        let (w, h) = (frame.width as usize, frame.height as usize);
        let prm = read_params(params, frame.scale);
        if prm.use_gpu && !prm.approx_input && prm.debug == 0 {
            match self.render_gpu(frame.pixels, w, h, &prm) {
                Ok(()) => return Ok(()),
                Err(err) => eprintln!("olm KiraKira: GPU failed ({err}); using the CPU"),
            }
        }
        crate::kirakira::run(frame.pixels, w, h, &prm);
        Ok(())
    }
}
