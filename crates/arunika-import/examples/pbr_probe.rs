//! PBR probe: load a single .skp through the real loader, then report
//! which materials carry a PBR block from the file (`mat:pbrMR`:
//! `mat.pbr == true`), along with their metal/rough factors and maps.
//!
//! Used to answer the user's request on 2026-11-24: "aku sudah
//! pakai SketchUp 2024, coba cek texture bawaannya untuk cari PBR".
//! Built-in SketchUp 2024 materials that are PBR can only be checked from
//! the .skp file that uses them — this probe is what reads them (not
//! guesses from material names).
//!
//! Usage: `cargo run -p arunika-import --example pbr_probe --release -- <file.skp>`
//! (delete the examples/ folder before packaging, like the other probes).

use std::env;
use std::process::ExitCode;

fn main() -> ExitCode {
    let path = match env::args().nth(1) {
        Some(p) => p,
        None => {
            eprintln!("usage: pbr_probe <file.skp>");
            return ExitCode::from(2);
        }
    };
    let scene = match arunika_import::load_model(std::path::Path::new(&path)) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("failed to load {path}: {e}");
            return ExitCode::from(1);
        }
    };
    let mut pbr_count = 0usize;
    let mut with_metal_map = 0usize;
    let mut with_rough_map = 0usize;
    let mut with_normal_map = 0usize;
    let mut with_occl_map = 0usize;
    println!(
        "TOTAL materials={} textures={} triangles={}",
        scene.materials.len(),
        scene.textures.len(),
        scene.triangles.len()
    );
    for m in &scene.materials {
        if m.pbr {
            pbr_count += 1;
        }
        if m.metallic_texture.is_some() {
            with_metal_map += 1;
        }
        if m.roughness_texture.is_some() {
            with_rough_map += 1;
        }
        if m.normal_texture.is_some() {
            with_normal_map += 1;
        }
        if m.occlusion_texture.is_some() {
            with_occl_map += 1;
        }
        // Only show the interesting ones: PBR, or metal/rough
        // that deviate from the defaults (metallic > 0 / rough < 1).
        if m.pbr || m.metallic > 0.0 || m.roughness < 1.0 {
            println!(
                "PBR={} name={:?} kind={:?} metallic={:.2} roughness={:.2} maps metal={:?} rough={:?} normal={:?} occl={:?} flip_g={} rough_inv={} base_tex={:?}",
                m.pbr,
                m.name,
                m.kind,
                m.metallic,
                m.roughness,
                m.metallic_texture,
                m.roughness_texture,
                m.normal_texture,
                m.occlusion_texture,
                m.normal_flip_green,
                m.roughness_invert,
                m.texture,
            );
        }
    }
    println!(
        "SUMMARY pbr_materials={pbr_count} metal_maps={with_metal_map} rough_maps={with_rough_map} normal_maps={with_normal_map} occl_maps={with_occl_map}"
    );
    ExitCode::SUCCESS
}
