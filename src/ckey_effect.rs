//! "OLM Color Key" as EffectCraft sees it: a plug-in API 2 manifest and an `EffectPlugin` that
//! runs the per-pixel colour test on the GPU (CPU reference as a fallback).
//!
//! The parameter names and order follow the original. EffectCraft cannot hide parameters, so the
//! ones the original shows only on demand (the thresholds of *Per Color* / *Per Component*, the
//! replace colours) are always visible here; they are simply ignored while their switch is off.

use std::sync::OnceLock;

use effectcraft_effects::plugin::{EffectPlugin, PluginFrame, PluginManifest, PluginParam, PluginParamKind, PluginParams};

use crate::ckey::{self, KeyColor, MAX_COLORS, Params};
use crate::ckeygpu::{self, CkeyGpu};
use crate::shared;

/// Stable id of the effect (saved in projects, so never change it).
pub const EFFECT_ID: &str = "org.olmblur.colorkey";
const THRESHOLDS: &str = "Threshold Parameters";
const EDGES: &str = "Edge";

fn dist_popup(id: &str, name: &str) -> PluginParam {
    PluginParam { id: id.into(), name: name.into(), group: EDGES.into(), kind: PluginParamKind::Popup { options: ["Box", "Approximate", "Euclidean"].map(String::from).to_vec(), default: 0 } }
}

fn id(kind: &str, i: usize) -> String {
    format!("{kind}_{}", i + 1)
}

fn slider01(id: &str, name: &str, group: &str) -> PluginParam {
    PluginParam { id: id.into(), name: name.into(), group: group.into(), kind: PluginParamKind::Slider { default: 0.0, min: 0.0, max: 1.0, slider_min: Some(0.0), slider_max: Some(1.0), decimals: 4, integer: false } }
}

fn check(id: &str, name: &str, group: &str, default: bool) -> PluginParam {
    PluginParam { id: id.into(), name: name.into(), group: group.into(), kind: PluginParamKind::Checkbox { default } }
}

fn color(id: &str, name: &str, group: &str, default: [f64; 4]) -> PluginParam {
    PluginParam { id: id.into(), name: name.into(), group: group.into(), kind: PluginParamKind::Color { default } }
}

pub fn manifest() -> PluginManifest {
    let mut params = vec![
        check("keep", "Color Keep", "", false),
        slider01("threshold", "Threshold", ""),
        check("premultiplied", "Premultiplied Color", THRESHOLDS, false),
        PluginParam {
            id: "space".into(),
            name: "Color Space".into(),
            group: THRESHOLDS.into(),
            kind: PluginParamKind::Popup { options: ["RGB", "HSV", "Lab76", "Lab94", "YUV", "YCrCb"].map(String::from).to_vec(), default: 0 },
        },
        PluginParam {
            id: "force".into(),
            name: "Force Lower Precision".into(),
            group: THRESHOLDS.into(),
            kind: PluginParamKind::Popup { options: ["Full", "16bit", "8bit"].map(String::from).to_vec(), default: 0 },
        },
        check("per_color", "Per Color", THRESHOLDS, false),
        check("per_component", "Per Component", THRESHOLDS, false),
        slider01("comp_1", "Threshold(R,H,L,Y,Y)", THRESHOLDS),
        slider01("comp_2", "Threshold(G,S,a,U,Cr)", THRESHOLDS),
        slider01("comp_3", "Threshold(B,V,b,V,Cb)", THRESHOLDS),
        PluginParam {
            id: "num_colors".into(),
            name: "Number of Colors".into(),
            group: String::new(),
            kind: PluginParamKind::Slider { default: 1.0, min: 0.0, max: MAX_COLORS as f64, slider_min: Some(0.0), slider_max: Some(MAX_COLORS as f64), decimals: 0, integer: true },
        },
        check("enable_replace", "Enable Replace", "", false),
        PluginParam {
            id: "thin".into(),
            name: "Edge Thin Amount".into(),
            group: EDGES.into(),
            kind: PluginParamKind::Slider { default: 0.0, min: -4000.0, max: 4000.0, slider_min: Some(-100.0), slider_max: Some(100.0), decimals: 0, integer: true },
        },
        dist_popup("thin_type", "Edge Thin Distance Type"),
        PluginParam {
            id: "blur".into(),
            name: "Edge Blur Amount".into(),
            group: EDGES.into(),
            kind: PluginParamKind::Slider { default: 0.0, min: 0.0, max: 4000.0, slider_min: Some(0.0), slider_max: Some(100.0), decimals: 2, integer: false },
        },
        dist_popup("blur_type", "Edge Blur Distance Type"),
        PluginParam {
            id: "blur_dir".into(),
            name: "Edge Blur Direction".into(),
            group: EDGES.into(),
            kind: PluginParamKind::Popup { options: ["Inside", "Around", "Outside"].map(String::from).to_vec(), default: 1 },
        },
    ];
    for i in 0..MAX_COLORS {
        let n = i + 1;
        let g = format!("Color {n}");
        params.push(check(&id("use", i), &format!("Use Color {n}"), &g, true));
        params.push(color(&id("color", i), &format!("Color {n}"), &g, [0.0, 0.0, 0.0, 1.0]));
        params.push(slider01(&id("thr", i), &format!("Threshold {n}"), &g));
        params.push(slider01(&id("thr_a", i), &format!("Threshold(R,H,L,Y,Y) {n}"), &g));
        params.push(slider01(&id("thr_b", i), &format!("Threshold(G,S,a,U,Cr) {n}"), &g));
        params.push(slider01(&id("thr_c", i), &format!("Threshold(B,V,b,V,Cb) {n}"), &g));
        params.push(check(&id("use_rep", i), &format!("Use Replace Color {n}"), &g, false));
        params.push(color(&id("rep", i), &format!("Replace Color {n}"), &g, [0.0, 0.0, 0.0, 1.0]));
    }
    PluginManifest {
        api: 2,
        id: EFFECT_ID.into(),
        name: "OLM Color Key".into(),
        category: "Stylize".into(),
        version: "0.2.0".into(),
        author: "Port of OLM Digital's OLM Color Key (Apache-2.0)".into(),
        description: "Keys out (or, with Color Keep, keeps) a list of colours, in RGB, HSV, Lab, YUV or YCrCb, with a threshold per colour or per component, and optional colour replacement. Edge Thin and Edge Blur (three distance types, three blur directions) are included.".into(),
        params,
    }
}

fn unit(v: f64) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) as f32 } else { 0.0 }
}

fn rgb(p: &PluginParams, id: &str) -> [f32; 3] {
    let c = p.color(id);
    [c[0] as f32, c[1] as f32, c[2] as f32]
}

fn popup(p: &PluginParams, id: &str, max: u32) -> u32 {
    let v = p.f(id);
    if v.is_finite() { (v.round().clamp(0.0, f64::from(max - 1)) as u32) + 1 } else { 1 }
}

/// Reads the host's parameters.
pub fn read_params(p: &PluginParams) -> Params {
    let n = {
        let v = p.f("num_colors");
        if v.is_finite() { v.round().clamp(0.0, MAX_COLORS as f64) as usize } else { 1 }
    };
    let colors = (0..n)
        .map(|i| KeyColor {
            rgb: rgb(p, &id("color", i)),
            enabled: p.b(&id("use", i)),
            thr: unit(p.f(&id("thr", i))),
            comp: [unit(p.f(&id("thr_a", i))), unit(p.f(&id("thr_b", i))), unit(p.f(&id("thr_c", i)))],
            use_replace: p.b(&id("use_rep", i)),
            replace: rgb(p, &id("rep", i)),
        })
        .collect();
    Params {
        keep: p.b("keep"),
        threshold: unit(p.f("threshold")),
        premultiplied: p.b("premultiplied"),
        space: popup(p, "space", 6),
        force: popup(p, "force", 3),
        per_color: p.b("per_color"),
        per_component: p.b("per_component"),
        comp: [unit(p.f("comp_1")), unit(p.f("comp_2")), unit(p.f("comp_3"))],
        enable_replace: p.b("enable_replace"),
        thin: {
            let v = p.f("thin");
            if v.is_finite() { v.round().clamp(-4000.0, 4000.0) as i32 } else { 0 }
        },
        thin_type: popup(p, "thin_type", 3),
        blur: {
            let v = p.f("blur");
            if v.is_finite() { v.clamp(0.0, 4000.0) as f32 } else { 0.0 }
        },
        blur_type: popup(p, "blur_type", 3),
        blur_dir: popup(p, "blur_dir", 3),
        colors,
    }
}

pub struct OlmColorKey {
    manifest: PluginManifest,
    pipeline: OnceLock<Result<CkeyGpu, String>>,
}

impl OlmColorKey {
    pub fn new() -> OlmColorKey {
        OlmColorKey { manifest: manifest(), pipeline: OnceLock::new() }
    }

    fn render_gpu(&self, pixels: &mut [[f32; 4]], w: usize, h: usize, params: &Params) -> Result<(), String> {
        let gpu = shared::gpu().as_ref().map_err(Clone::clone)?;
        match self.pipeline.get_or_init(|| CkeyGpu::new(gpu)) {
            Ok(p) => ckeygpu::run_effect_full(gpu, p, pixels, w, h, params),
            Err(e) => Err(e.clone()),
        }
    }
}

impl Default for OlmColorKey {
    fn default() -> Self {
        Self::new()
    }
}

impl EffectPlugin for OlmColorKey {
    fn manifest(&self) -> &PluginManifest {
        &self.manifest
    }

    fn source(&self) -> String {
        "helper: OLM Color Key (GPU)".into()
    }

    fn render(&self, frame: &mut PluginFrame, params: &PluginParams, _time: f64) -> Result<(), String> {
        let (w, h) = (frame.width as usize, frame.height as usize);
        let prm = read_params(params);
        if let Err(e) = self.render_gpu(frame.pixels, w, h, &prm) {
            // The GPU left the pixels untouched (the copy back is the last step); the CPU gives the same picture.
            eprintln!("olm color key: GPU render failed ({e}); using the CPU");
            ckey::run_wh(frame.pixels, w, h, &prm);
        }
        Ok(())
    }
}
