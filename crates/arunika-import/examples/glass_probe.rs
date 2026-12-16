//! Glass shadow probe: list materials that look like glass
//! (name contains glass/kaca, or opacity < 0.99) + decision
//! shadow decision from the viewer for each of them.
//!
//! Viewer rule (`material_casts_shadow` in d5_ui.rs):
//! transparent = opacity < 0.99 OR transmission > 0; transmission
//! default 0 for file materials (the user sets it in the Inspector).
//! So file glass with opacity 1.0 WILL cast a full shadow
//! — this probe measures how much glass material in the file
//! falls under that rule.
//!
//! Usage: `glass_probe <file.skp>` (default: SD-02-test.skp in
//! the bench working folder).

use arunika_core::MaterialKind;
use std::path::Path;

fn is_glass_like(name: &str, kind: MaterialKind, opacity: f32) -> bool {
    let n = name.to_lowercase();
    kind == MaterialKind::Glass
        || n.contains("glass")
        || n.contains("verre")
        || n.contains("kaca")
        || n.contains("jendela")
        || n.contains("window")
        || n.contains("fenêtre")
        || n.contains("fenetre")
        || opacity < 0.99
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "SD-02-test.skp".to_string());
    let scene = match arunika_import::load_model(Path::new(&path)) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("failed to load {path}: {e}");
            std::process::exit(1);
        }
    };
    let mut glass_tris = 0usize;
    let mut shadow_tris = 0usize;
    let mut rows: Vec<(String, f32, usize, bool)> = Vec::new();
    for (i, m) in scene.materials.iter().enumerate() {
        let tris = scene.triangles.iter().filter(|t| t.material == i).count();
        if !is_glass_like(&m.name, m.kind, m.opacity) {
            continue;
        }
        // Viewer default: cast_shadow on, transmission 0.
        let transparent = m.opacity < 0.99;
        let casts_shadow = !transparent;
        glass_tris += tris;
        if casts_shadow {
            shadow_tris += tris;
        }
        rows.push((m.name.clone(), m.opacity, tris, casts_shadow));
    }
    println!("SUMMARY file={path} materials={} glass_like={} glass_tris={} shadow_tris={}",
        scene.materials.len(), rows.len(), glass_tris, shadow_tris);
    for (name, opacity, tris, casts) in rows {
        println!(
            "  {:40} opacity={:.2} tris={:6} shadow={}",
            name, opacity, tris, if casts { "FULL (opaque)" } else { "no" }
        );
    }
    if glass_tris == 0 {
        println!("  (no glass-like material in this file)");
    }
}
