//! One-off diagnostics for a user model (not a pass/fail test):
//! bounds, material brightness histogram, degenerate triangles.
//! Run: cargo test -p arunika-import --test diag_sd02 -- --nocapture

use arunika_import::load_model;
use std::collections::HashMap;

fn sd02_path() -> std::path::PathBuf {
    if let Ok(p) = std::env::var("SD02_PATH") {
        return std::path::PathBuf::from(p);
    }
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .unwrap_or_default();
    std::path::PathBuf::from(home).join("workspace/user/files/SD-02_1_a6uf.skp")
}

#[test]
fn diag_sd02() {
    let path = sd02_path();
    if !path.exists() {
        return;
    }
    let scene = load_model(&path).expect("SD-02 loads");
    let (lo, hi) = scene.bounds().expect("non-empty");
    println!("bounds lo={lo:?} hi={hi:?}");
    println!("size mm: x={} y={} z={}", hi.x - lo.x, hi.y - lo.y, hi.z - lo.z);
    println!("centre: {:?}", (lo + hi) / 2.0);
    let mut dark = 0usize;
    let mut bright = 0usize;
    let mut per_mat: HashMap<usize, usize> = HashMap::new();
    let mut degenerate = 0usize;
    for t in &scene.triangles {
        *per_mat.entry(t.material).or_insert(0) += 1;
        let n = t.normal();
        if !n.is_finite() || n.length_squared() < 1e-12 {
            degenerate += 1;
        }
        let m = &scene.materials[t.material];
        let lum = 0.2126 * m.albedo.x + 0.7152 * m.albedo.y + 0.0722 * m.albedo.z;
        if lum < 0.08 {
            dark += 1;
        } else if lum > 0.8 {
            bright += 1;
        }
    }
    println!("triangles: dark-albedo={dark} bright-albedo={bright} degenerate={degenerate}");
    let mut top: Vec<(usize, usize)> = per_mat.into_iter().collect();
    top.sort_by_key(|&(_, c)| std::cmp::Reverse(c));
    for (mat_idx, count) in top.iter().take(8) {
        let m = &scene.materials[*mat_idx];
        println!(
            "  mat {mat_idx} '{}' tris={count} albedo=({:.2},{:.2},{:.2}) tex={:?}",
            m.name, m.albedo.x, m.albedo.y, m.albedo.z, m.texture
        );
    }
}

#[test]
fn diag_uv() {
    let path = sd02_path();
    if !path.exists() {
        return;
    }
    let scene = load_model(&path).expect("SD-02 loads");
    let mut umin = f32::MAX; let mut umax = f32::MIN;
    let mut vmin = f32::MAX; let mut vmax = f32::MIN;
    let mut with_uv = 0usize; let mut without_uv = 0usize;
    let mut tex_mats = 0usize;
    for t in &scene.triangles {
        let m = &scene.materials[t.material];
        if m.texture.is_some() { tex_mats += 1; }
        let has = t.uv.iter().any(|uv| uv[0] != 0.0 || uv[1] != 0.0);
        if has {
            with_uv += 1;
            for uv in t.uv {
                umin = umin.min(uv[0]); umax = umax.max(uv[0]);
                vmin = vmin.min(uv[1]); vmax = vmax.max(uv[1]);
            }
        } else { without_uv += 1; }
    }
    println!("tris with UV: {with_uv}, without: {without_uv}, textured-mat tris: {tex_mats}");
    println!("U range: {umin:.2} .. {umax:.2}   V range: {vmin:.2} .. {vmax:.2}");
    for (i, tex) in scene.textures.iter().enumerate() {
        let magic = if tex.bytes.len() >= 4 { format!("{:02X?}", &tex.bytes[..4]) } else { "?".into() };
        println!("  tex {i} '{}' bytes={} is_png={} magic={magic} size_in={:?}", tex.name, tex.bytes.len(), tex.is_png(), tex.applied_size_in);
    }
}

#[test]
fn diag_uv_per_mat() {
    let path = sd02_path();
    if !path.exists() {
        return;
    }
    let scene = load_model(&path).expect("SD-02 loads");
    for want in ["Bois222", "Bois191", "Metal_Corrogated_Shiny", "Plywood", "Carpet_Loop_Pattern"] {
        let mut umin = f32::MAX; let mut umax = f32::MIN;
        let mut vmin = f32::MAX; let mut vmax = f32::MIN;
        let mut n = 0usize; let mut tex = None;
        for t in &scene.triangles {
            let m = &scene.materials[t.material];
            if m.name.contains(want) {
                n += 1; tex = m.texture;
                for uv in t.uv {
                    umin = umin.min(uv[0]); umax = umax.max(uv[0]);
                    vmin = vmin.min(uv[1]); vmax = vmax.max(uv[1]);
                }
            }
        }
        println!("{want}: tris={n} tex={tex:?} U {umin:.2}..{umax:.2}  V {vmin:.2}..{vmax:.2}");
    }
}

#[test]
fn diag_stuv_kind() {
    let path = sd02_path();
    if !path.exists() {
        return;
    }
    let scene = load_model(&path).expect("SD-02 loads");
    for m in &scene.materials {
        if m.name.contains("Stuv") || m.name.contains("Corrogat") {
            println!("'{}' kind={:?} roughness={:.2} albedo=({:.2},{:.2},{:.2})", m.name, m.kind, m.roughness, m.albedo.x, m.albedo.y, m.albedo.z);
        }
    }
}

/// Regression (user report 2026-11-24): textures positioned in
/// SketchUp (pins) and textures on rotated instances did not carry
/// over to Arunika — their UVs were computed from WORLD points even
/// though the FTC pins + their projection matrix live in the
/// definition's LOCAL space (measured: 132,061 of 155,944 pins fall
/// inside the local frame range, only 4 inside the world range;
/// 42,692 textured faces sit under rotated nodes). The loader now
/// applies `uv_xform` to local points. This test takes one pinned
/// face under a rotated node, computes its expected UV independently
/// (local points), then matches the loaded triangles by world position
/// + material name. If the loader goes back to using world points,
/// the UVs miss by far (measured: off by up to 22,517 UV units).
#[test]
fn uv_follows_sketchup_positioning() {
    use skpwright::{Model, Node, Side};
    let path = sd02_path();
    if !path.exists() {
        return; // user file not present on this machine — skip.
    }
    let model = Model::read(&path).expect("SD-02 reads");
    let scene = load_model(&path).expect("SD-02 loads");

    fn apply_world(m: &[f64; 16], p: [f64; 3]) -> [f64; 3] {
        [
            m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3],
            m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7],
            m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11],
        ]
    }
    fn rot_apply(m: &[f64; 16], v: [f64; 3]) -> [f64; 3] {
        [
            m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
            m[4] * v[0] + m[5] * v[1] + m[6] * v[2],
            m[8] * v[0] + m[9] * v[1] + m[10] * v[2],
        ]
    }
    // Find one pinned face under a rotated node.
    fn walk<'a>(
        model: &'a Model,
        node: &'a Node,
        found: &mut Option<(String, Vec<[f32; 3]>, Vec<[f32; 2]>)>,
    ) {
        if found.is_some() {
            return;
        }
        if node.hidden {
            return;
        }
        if let Some(run_idx) = node.run {
            if let Some(run) = model.geometry.get(run_idx) {
                for face in &run.mesh.faces {
                    if face.hidden {
                        continue;
                    }
                    let Some(t) = &face.texture else { continue };
                    if t.front_pins.is_empty() {
                        continue;
                    }
                    let Some(slot) = face.front_material else { continue };
                    let Some(size) = model.applied_size_of(slot) else { continue };
                    let Some(x) = face.uv_xform(Side::Front, size) else { continue };
                    // Rotated node? (world normal != local normal)
                    let w = &node.world;
                    let wn = rot_apply(w, face.normal);
                    let diff = (wn[0] - face.normal[0]).abs()
                        + (wn[1] - face.normal[1]).abs()
                        + (wn[2] - face.normal[2]).abs();
                    if diff < 0.01 {
                        continue;
                    }
                    let Some(m) = model.material_of(slot) else { continue };
                    let name = match m {
                        skpwright::Material::Solid { name, .. } => name.clone(),
                        skpwright::Material::Textured { name, .. } => name.clone(),
                    };
                    if face.outer.len() < 3 {
                        continue;
                    }
                    let mut world_mm = Vec::new();
                    let mut expected_uv = Vec::new();
                    for &vi in face.outer.iter().take(3) {
                        let lp = run.mesh.vertices[vi as usize];
                        let wp = apply_world(w, lp);
                        world_mm.push([
                            (wp[0] * 1000.0) as f32,
                            (wp[1] * 1000.0) as f32,
                            (wp[2] * 1000.0) as f32,
                        ]);
                        let uv = x.apply(lp);
                        expected_uv.push([uv[0] as f32, uv[1] as f32]);
                    }
                    *found = Some((name, world_mm, expected_uv));
                    return;
                }
            }
        }
        for c in &node.children {
            walk(model, c, found);
        }
    }
    let mut found = None;
    for node in model.scene() {
        walk(&model, &node, &mut found);
    }
    let (name, world_mm, expected_uv) = found.expect("there is a pinned face in the rotated node");
    // Match PER VERTEX (not per triangle — triangulation does not
    // guarantee the first 3 ring vertices form one triangle): every
    // ring vertex must show up in a loaded triangle with the same
    // material, and its UV must match the local computation.
    for (i, want) in world_mm.iter().enumerate() {
        let mut got: Option<[f32; 2]> = None;
        for t in &scene.triangles {
            if scene.materials[t.material].name != name {
                continue;
            }
            for (j, v) in [t.v0, t.v1, t.v2].iter().enumerate() {
                if (v.x - want[0]).abs() < 2.0
                    && (v.y - want[1]).abs() < 2.0
                    && (v.z - want[2]).abs() < 2.0
                {
                    got = Some(t.uv[j]);
                    break;
                }
            }
            if got.is_some() {
                break;
            }
        }
        let got = got.expect(&format!(
            "vertex {i} material '{name}' not found in Scene"
        ));
        assert!(
            (got[0] - expected_uv[i][0]).abs() < 0.05
                && (got[1] - expected_uv[i][1]).abs() < 0.05,
            "material '{name}' vertex {i}: loaded UV {got:?} != expected {:?}",
            expected_uv[i]
        );
    }

    // Color tint (same user report): every textured material in the
    // Scene must carry a tint if (and only if) its file marks it
    // colorize, with value = the file's avg_rgba. (Colorize count in
    // the file = 10, in the Scene = 9 — one material is not used by
    // any face so it never enters the Scene; that is why matching is
    // done per name, not by counting.)
    use std::collections::HashMap;
    let mut colorized: HashMap<String, Option<[u8; 4]>> = HashMap::new();
    for m in &model.materials {
        if let skpwright::Material::Textured { name, avg_rgba, colorized: c, .. } = m {
            colorized.insert(name.clone(), if *c { *avg_rgba } else { None });
        }
    }
    let mut n_tinted = 0usize;
    for m in &scene.materials {
        if m.texture.is_none() {
            continue;
        }
        match colorized.get(&m.name) {
            Some(Some(tint_u8)) => {
                let tint = m.texture_tint.expect("colorize must carry a tint");
                n_tinted += 1;
                for (i, v) in tint_u8.iter().take(3).enumerate() {
                    let want = *v as f32 / 255.0;
                    let got = [tint.x, tint.y, tint.z][i];
                    assert!(
                        (got - want).abs() < 1e-3,
                        "material '{}' tint {tint:?} != file {tint_u8:?}",
                        m.name
                    );
                }
            }
            Some(None) => {
                assert!(
                    m.texture_tint.is_none(),
                    "material '{}' is not colorize but carries tint {:?}",
                    m.name,
                    m.texture_tint
                );
            }
            None => {}
        }
    }
    assert!(n_tinted > 0, "SD-02 must have a colorize material");
    let white = scene
        .materials
        .iter()
        .find(|m| m.name == "_1#1")
        .expect("material _1#1 exists");
    let tint = white.texture_tint.expect("_1#1 is colorized");
    assert!(
        (tint.x - 1.0).abs() < 1e-3 && (tint.y - 1.0).abs() < 1e-3 && (tint.z - 1.0).abs() < 1e-3,
        "_1#1 white tint: {tint:?}"
    );
}
