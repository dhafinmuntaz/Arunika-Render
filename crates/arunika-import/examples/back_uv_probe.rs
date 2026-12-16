//! Front/back UV probe: load one .skp through the real loader, find
//! textured triangles emitted on both sides ("(front)" /
//! "(back)" variants — front material == back material), pair up the
//! front/back twins by identical vertex positions, then compare UVs
//! at the same vertices.
//!
//! The correct rule (update 30): SketchUp displays a texture applied
//! to both sides as a MIRROR when seen from behind, and the loader
//! uses the stored per-side FTC — so the back UV must be EQUAL
//! to the front UV when the front FTC == back FTC (at the same
//! vertex). If the probe shows the back u = mirror of the front u
//! (u' = 2c − u), `flip_back_u` is live again and must be investigated.
//!
//! The second part compares the FTC stored in the raw file
//! (skpwright `uv_xform` front vs back at 3 outer-ring corners)
//! so it is visible what SketchUp stored before the loader
//! touched it.
//!
//! Usage: `cargo run -p arunika-import --example back_uv_probe -- <file.skp>`

use std::collections::HashMap;
use std::env;
use std::path::Path;
use std::process::ExitCode;

use skpwright::{Material as SkpMaterial, Side};

/// Vertex quantized to 0.1 mm — front/back positions exactly equal
/// for opaque materials (the back variant is only shifted by 1 mm when
/// the material is transparent, so that pair is never found here).
type Qv = (i64, i64, i64);

fn q(v: [f32; 3]) -> Qv {
    (
        (v[0] * 10.0).round() as i64,
        (v[1] * 10.0).round() as i64,
        (v[2] * 10.0).round() as i64,
    )
}

fn main() -> ExitCode {
    let path = match env::args().nth(1) {
        Some(p) => p,
        None => {
            eprintln!("usage: back_uv_probe <file.skp>");
            return ExitCode::from(2);
        }
    };
    let scene = match arunika_import::load_model(Path::new(&path)) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("failed to load {path}: {e}");
            return ExitCode::from(1);
        }
    };
    println!(
        "TOTAL materials={} textures={} triangles={}",
        scene.materials.len(),
        scene.textures.len(),
        scene.triangles.len(),
    );

    // --- Part 1: (front)/(back) triangle pairs from the loader.
    // Key = (node, base material name, 3 quantized vertices
    // sorted). UVs are compared per identical vertex (the back
    // winding is rewound, so index order cannot be used).
    let mut pairs: HashMap<(usize, String, [Qv; 3]), (Vec<usize>, Vec<usize>)> =
        HashMap::new();
    for (ti, tri) in scene.triangles.iter().enumerate() {
        let name = &scene.materials[tri.material].name;
        let (base, front) = if let Some(b) = name.strip_suffix(" (front)") {
            (b.to_string(), true)
        } else if let Some(b) = name.strip_suffix(" (back)") {
            (b.to_string(), false)
        } else {
            continue;
        };
        let mut vs = [q(tri.v0.to_array()), q(tri.v1.to_array()), q(tri.v2.to_array())];
        vs.sort_unstable();
        let e = pairs
            .entry((tri.node, base, vs))
            .or_insert_with(|| (Vec::new(), Vec::new()));
        if front {
            e.0.push(ti);
        } else {
            e.1.push(ti);
        }
    }
    let mut n_pair = 0usize;
    let mut n_same = 0usize;
    let mut n_mirror = 0usize;
    let mut n_other = 0usize;
    let mut shown = 0usize;
    for ((node, base, _), (fronts, backs)) in &pairs {
        for (&fi, &bi) in fronts.iter().zip(backs.iter()) {
            n_pair += 1;
            let ft = &scene.triangles[fi];
            let bt = &scene.triangles[bi];
            // Back UV per vertex (key = quantized position).
            let bmap: HashMap<Qv, [f32; 2]> = [bt.v0, bt.v1, bt.v2]
                .iter()
                .zip(bt.uv.iter())
                .map(|(v, uv)| (q(v.to_array()), *uv))
                .collect();
            if bmap.len() != 3 {
                continue;
            }
            let mut max_du = 0.0f32;
            let mut max_dv = 0.0f32;
            let mut centers = Vec::new();
            let mut ok = true;
            for (v, uv) in [ft.v0, ft.v1, ft.v2].iter().zip(ft.uv.iter()) {
                match bmap.get(&q(v.to_array())) {
                    Some(buv) => {
                        max_du = max_du.max((uv[0] - buv[0]).abs());
                        max_dv = max_dv.max((uv[1] - buv[1]).abs());
                        centers.push(0.5 * (uv[0] + buv[0]));
                    }
                    None => ok = false,
                }
            }
            if !ok {
                continue;
            }
            // Pure U-mirror: (u_front + u_back)/2 is the same for
            // all three vertices (the same mirror center).
            let mirrored = centers
                .windows(2)
                .all(|w| (w[0] - w[1]).abs() < 1e-3);
            let verdict = if max_du < 1e-4 && max_dv < 1e-4 {
                n_same += 1;
                "SAME"
            } else if mirrored && max_dv < 1e-3 {
                n_mirror += 1;
                "MIRROR-U"
            } else {
                n_other += 1;
                "OTHER"
            };
            if shown < 5 {
                shown += 1;
                println!(
                    "PAIR node={node} mat={base:?} {verdict} max_du={max_du:.4} max_dv={max_dv:.4} uv_front={:?} uv_back={:?}",
                    ft.uv, bt.uv,
                );
            }
        }
    }
    println!("PAIRS front/back: {n_pair} (SAME={n_same} MIRROR-U={n_mirror} OTHER={n_other})");

    // --- Part 2: FTC stored in the raw file (the same path
    // as the loader: `model.scene()` -> node -> geometry run -> mesh).
    let model = match skpwright::Model::read(Path::new(&path)) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("failed to read raw {path}: {e}");
            return ExitCode::from(1);
        }
    };
    let mut raw = RawCounts {
        n: 0,
        same_ori: 0,
        shown: 0,
    };
    for node in model.scene() {
        walk_raw(&model, &node, &mut raw);
    }
    println!(
        "RAW textured face front==back: {} (same front/back UV orientation: {})",
        raw.n, raw.same_ori,
    );
    ExitCode::SUCCESS
}

struct RawCounts {
    n: usize,
    same_ori: usize,
    shown: usize,
}

fn walk_raw(model: &skpwright::Model, node: &skpwright::Node, raw: &mut RawCounts) {
    if let Some(run_idx) = node.run {
        if let Some(run) = model.geometry.get(run_idx) {
            for face in &run.mesh.faces {
                let (Some(front), Some(back)) = (face.front_material, face.back_material)
                else {
                    continue;
                };
                if front != back || face.texture.is_none() {
                    continue;
                }
                let Some(SkpMaterial::Textured { applied_size_in, .. }) =
                    model.material_of(front)
                else {
                    continue;
                };
                let Some(size) = *applied_size_in else {
                    continue;
                };
                let (Some(fxf), Some(fxb)) = (
                    face.uv_xform(Side::Front, size),
                    face.uv_xform(Side::Back, size),
                ) else {
                    continue;
                };
                if face.outer.len() < 3 {
                    continue;
                }
                raw.n += 1;
                let pts: Vec<[f64; 3]> = face
                    .outer
                    .iter()
                    .take(3)
                    .map(|&vi| run.mesh.vertices[vi as usize])
                    .collect();
                let area = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| {
                    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
                };
                let f = [fxf.apply(pts[0]), fxf.apply(pts[1]), fxf.apply(pts[2])];
                let b = [fxb.apply(pts[0]), fxb.apply(pts[1]), fxb.apply(pts[2])];
                let fa = area(f[0], f[1], f[2]);
                let ba = area(b[0], b[1], b[2]);
                if fa.abs() > 1e-12 && ba.abs() > 1e-12 && (fa > 0.0) == (ba > 0.0) {
                    raw.same_ori += 1;
                }
                if raw.shown < 5 {
                    raw.shown += 1;
                    println!(
                        "RAW face mat={front} uv_front={f:?} uv_back={b:?} area_front={fa:.4} area_back={ba:.4}",
                    );
                }
            }
        }
    }
    for child in &node.children {
        walk_raw(model, child, raw);
    }
}
