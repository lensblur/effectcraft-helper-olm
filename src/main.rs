//! `effectcraft-helper-olm`: an EffectCraft external effect helper with GPU ports of OLM Digital's
//! After Effects plug-ins (Apache-2.0): "OLM Blur", "OLM Directional Blur", "OLM Anti Anti Alias", "OLM Color Keep", "OLM Color Key", "OLM Distance Gradation", "OLM UV Map", "OLM Radial Blur" and "OLM Smoother 2".
//!
//! EffectCraft starts it with `--effectcraft-helper` and talks to it over the helper protocol
//! (docs/external-helpers.md). Run it by hand and it only prints how to install it.

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

mod aaa;
mod aaa_effect;
mod aaagpu;
mod aaaselftest;
mod ck;
mod dg;
mod dg_effect;
mod kirakira;
mod kirakira_effect;
mod kirakira_gpu;
mod kirakiraselftest;
mod toondilate;
mod toondilate_effect;
mod uvmap;
mod uvmap_effect;
mod ck_effect;
mod ckedge;
mod ckey;
mod ckey_effect;
mod ckeygpu;
mod ckeyselftest;
mod ckgpu;
mod ckselftest;
mod cpu;
mod dir_effect;
mod dirblur;
mod dirgpu;
mod dirselftest;
mod effect;
mod gpu;
mod plan;
mod selftest;
mod shared;
mod radial;
mod radial_effect;
mod radialgpu;
mod radialselftest;
mod smoother;
mod smoother_recomp;
mod smoother_geom;
mod smoother_effect;
mod smootherselftest;

use std::sync::Arc;

use effectcraft_effects::plugin::EffectPlugin;
use effectcraft_helper_host::protocol::HELPER_ARG;
use effectcraft_helper_host::serve::{Provider, serve};

struct OlmProvider;

impl Provider for OlmProvider {
    fn name(&self) -> String {
        "OLM Effects".into()
    }
    fn version(&self) -> String {
        env!("CARGO_PKG_VERSION").into()
    }
    fn effects(&mut self) -> (Vec<Arc<dyn EffectPlugin>>, Vec<String>) {
        (vec![Arc::new(effect::OlmBlur::new()), Arc::new(dir_effect::OlmDirectionalBlur::new()), Arc::new(aaa_effect::OlmAntiAntiAlias::new()), Arc::new(ck_effect::OlmColorKeep::new()), Arc::new(ckey_effect::OlmColorKey::new()), Arc::new(dg_effect::OlmDistanceGradation::new()), Arc::new(uvmap_effect::OlmUvMap::new()), Arc::new(toondilate_effect::OlmToonDilate::new()), Arc::new(kirakira_effect::OlmKiraKira::new()), Arc::new(smoother_effect::OlmSmoother2::new()), Arc::new(radial_effect::OlmRadialBlur::new())], vec![])
    }
    /// The blur is a plain per-frame filter that needs no padding.
    fn wants_padding(&self, _effect: &dyn EffectPlugin) -> bool {
        false
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == HELPER_ARG) {
        if let Err(e) = serve(&mut OlmProvider) {
            eprintln!("olm helper: {e}");
            std::process::exit(1);
        }
        return;
    }
    match args.get(1).map(String::as_str) {
        Some("--selftest") => {
            let blur = selftest::run();
            let directional = dirselftest::run();
            let anti = aaaselftest::run();
            let keep = ckselftest::run();
            let key = ckeyselftest::run();
            let smooth = smootherselftest::run();
            let kira = kirakiraselftest::run();
            let radial = radialselftest::run();
            std::process::exit(if blur && directional && anti && keep && key && smooth && kira && radial { 0 } else { 1 })
        }
        Some("--apply-sm") => {
            if let Err(e) = smootherselftest::apply(args.get(2..).unwrap_or(&[])) {
                eprintln!("{e}");
                std::process::exit(1);
            }
            return;
        }
        Some("--apply-ckey") => {
            if let Err(e) = ckeyselftest::apply(args.get(2..).unwrap_or(&[])) {
                eprintln!("{e}");
                std::process::exit(1);
            }
            return;
        }
        Some("--apply-ck") => {
            if let Err(e) = ckselftest::apply(args.get(2..).unwrap_or(&[])) {
                eprintln!("{e}");
                std::process::exit(1);
            }
            return;
        }
        Some("--apply-aaa") => {
            if let Err(e) = aaaselftest::apply(args.get(2..).unwrap_or(&[])) {
                eprintln!("{e}");
                std::process::exit(1);
            }
            return;
        }
        Some("--apply-dir") => {
            if let Err(e) = dirselftest::apply(args.get(2..).unwrap_or(&[])) {
                eprintln!("{e}");
                std::process::exit(1);
            }
            return;
        }
        Some("--apply") => {
            if let Err(e) = selftest::apply(args.get(2..).unwrap_or(&[])) {
                eprintln!("{e}");
                std::process::exit(1);
            }
            return;
        }
        _ => {}
    }
    println!(
        "effectcraft-helper-olm {}\n\nThis is an EffectCraft helper, not a program to run by hand.\nPut it in a `helpers` folder next to EffectCraft (or in a folder named by\nEFFECTCRAFT_HELPER_PATH), then use Effect > Scan for Effect Helpers.",
        env!("CARGO_PKG_VERSION")
    );
}
