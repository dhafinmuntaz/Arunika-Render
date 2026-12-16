//! Logo probe: load a single .skp through the real loader, then report
//! why a material's texture does not show up (dead UVs, an empty
//! or corrupt image, a material without a texture, or a front/back variant).
//!
//! Used for the user report of 2026-11-25: the "Sour Sally" logo in
//! Arunika lost its front texture.
//!
//! Usage: `cargo run -p arunika-import --example logo_probe --release -- <file.skp>`

use std::collections::HashMap;
use std::env;
use std::process::ExitCode;

fn main() -> ExitCode {
    let path = match env::args().nth(1) {
        Some(p) => p,
        None => {
            eprintln!("usage: logo_probe <file.skp>");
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
    println!(
        "TOTAL materials={} textures={} triangles={} nodes={} layers={} scenes={}",
        scene.materials.len(),
        scene.textures.len(),
        scene.triangles.len(),
        scene.nodes.len(),
        scene.layers.len(),
        scene.scenes.len(),
    );
    for (i, t) in scene.textures.iter().enumerate() {
        let fmt = if t.is_png() {
            "PNG"
        } else if t.bytes.starts_with(&[0xFF, 0xD8]) {
            "JPEG"
        } else {
            "?"
        };
        println!(
            "TEX[{i}] name={:?} bytes={} fmt={fmt} applied_size_in={:?}",
            t.name,
            t.bytes.len(),
            t.applied_size_in,
        );
    }
    // Count triangles + UV bounding box per material.
    let mut per_mat: HashMap<usize, (usize, [f32; 2], [f32; 2], usize)> = HashMap::new();
    for tri in &scene.triangles {
        let e = per_mat.entry(tri.material).or_insert((
            0,
            [f32::INFINITY, f32::INFINITY],
            [f32::NEG_INFINITY, f32::NEG_INFINITY],
            0,
        ));
        e.0 += 1;
        let mut all_zero = true;
        for uv in tri.uv {
            if uv[0] != 0.0 || uv[1] != 0.0 {
                all_zero = false;
            }
            e.1[0] = e.1[0].min(uv[0]);
            e.1[1] = e.1[1].min(uv[1]);
            e.2[0] = e.2[0].max(uv[0]);
            e.2[1] = e.2[1].max(uv[1]);
        }
        if all_zero {
            e.3 += 1;
        }
    }
    for (i, m) in scene.materials.iter().enumerate() {
        let (n, umin, umax, zero) = per_mat.get(&i).copied().unwrap_or((0, [0.0; 2], [0.0; 2], 0));
        println!(
            "MAT[{i}] name={:?} kind={:?} tex={:?} albedo=({:.2},{:.2},{:.2}) opacity={:.2} cull={:?} tint={:?} tris={n} uv_min=({:.3},{:.3}) uv_max=({:.3},{:.3}) uv_nol={zero}",
            m.name, m.kind, m.texture, m.albedo.x, m.albedo.y, m.albedo.z, m.opacity, m.cull,
            m.texture_tint, umin[0], umin[1], umax[0], umax[1],
        );
    }
    for (i, n) in scene.nodes.iter().enumerate() {
        let count = scene.triangles.iter().filter(|t| t.node == i).count();
        println!("NODE[{i}] name={:?} group={} tris={count}", n.name, n.is_group);
    }
    for (name, count) in &scene.layers {
        println!("LAYER {name:?} tris={count}");
    }
    ExitCode::SUCCESS
}
