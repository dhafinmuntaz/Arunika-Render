//! Importers: external files -> `arunika_core::Scene`.
//!
//! - Wavefront OBJ (+ a simple MTL reader for diffuse colour).
//! - Native `.skp` via `skpwright` (`skp` module): geometry, materials,
//!   textures + UVs, components/groups, layers, hidden flags.
//! Textures are stored with UVs; the live viewer samples them, the
//! offline path tracer does not yet (see ARCHITECTURE.md).

pub mod skp;

use arunika_core::{Material, Scene, Triangle, Vec3};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

/// Load a model by file extension: `.skp` -> native loader, `.obj` ->
/// Wavefront loader. Anything else is an error.
pub fn load_model(path: &Path) -> Result<Scene, String> {
    match path.extension().and_then(|e| e.to_str()).map(|e| e.to_lowercase()).as_deref() {
        Some("skp") => skp::load_skp(path),
        Some("obj") => load_obj(path),
        Some(other) => Err(format!("unsupported model format: .{other} (use .skp or .obj)")),
        None => Err(format!("{}: no file extension (use .skp or .obj)", path.display())),
    }
}

/// Load a Wavefront OBJ file. Faces with >3 vertices are fan-triangulated.
/// `usemtl` switches material; unknown materials fall back to white diffuse.
pub fn load_obj(path: &Path) -> Result<Scene, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut scene = Scene::new();
    let mut verts: Vec<Vec3> = Vec::new();
    let mut materials: HashMap<String, usize> = HashMap::new();
    let mut current = scene.add_material(Material::diffuse(Vec3::splat(0.8)));

    // MTL file referenced by the OBJ, if any (resolved relative to the OBJ).
    let mut mtl_done = false;

    for (lineno, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(kind) = parts.next() else { continue };
        match kind {
            "v" => {
                let nums: Vec<f32> = parts.filter_map(|p| p.parse().ok()).collect();
                if nums.len() >= 3 {
                    // OBJ: Y-up, metres. The core Scene uses the
                    // SketchUp convention (Z-up, millimetres — see `build_model`
                    // in the viewer, which multiplies every triangle by
                    // `skp_to_bevy(v * MM_TO_M)`): convert here so that
                    // OBJ geometry appears upright and at the right size in the
                    // viewer, instead of tilted and 1000× too small.
                    verts.push(Vec3::new(
                        nums[0] * 1000.0,
                        -nums[2] * 1000.0,
                        nums[1] * 1000.0,
                    ));
                }
            }
            "mtllib" => {
                // The filename is the rest of the line, not one token:
                // SketchUp exports names with spaces, e.g. "JS PARTITION.mtl".
                if !mtl_done {
                    mtl_done = true;
                    let name = line["mtllib".len()..].trim();
                    if !name.is_empty() {
                        let mtl_path = path.parent().unwrap_or(Path::new(".")).join(name);
                        if let Ok(m) = load_mtl(&mtl_path, &mut scene) {
                            materials.extend(m);
                        }
                    }
                }
            }
            "usemtl" => {
                if let Some(name) = parts.next() {
                    if let Some(&idx) = materials.get(name) {
                        current = idx;
                    }
                }
            }
            "f" => {
                // Faces are `v`, `v/vt`, `v//vn` or `v/vt/vn`. Only the vertex index matters in v1.
                let idx: Vec<usize> = parts
                    .filter_map(|p| p.split('/').next()?.parse::<usize>().ok())
                    .filter_map(|i| i.checked_sub(1))
                    .collect();
                if idx.len() < 3 {
                    return Err(format!("{}:{}: face with <3 vertices", path.display(), lineno + 1));
                }
                for k in 1..idx.len() - 1 {
                    let (a, b, c) = (idx[0], idx[k], idx[k + 1]);
                    if a >= verts.len() || b >= verts.len() || c >= verts.len() {
                        return Err(format!("{}:{}: face index out of range", path.display(), lineno + 1));
                    }
                    scene.triangles.push(Triangle::new(verts[a], verts[b], verts[c], current));
                }
            }
            _ => {}
        }
    }
    if scene.triangles.is_empty() {
        return Err(format!("{}: no triangles found", path.display()));
    }
    Ok(scene)
}

/// Minimal MTL reader: `newmtl` + `Kd` (diffuse colour) + `d`/`Tr` (opacity).
/// `map_Kd` (texture file) is recorded in the material name map but the
/// renderer does not sample textures yet — see ARCHITECTURE.md.
fn load_mtl(path: &Path, scene: &mut Scene) -> Result<HashMap<String, usize>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut out: HashMap<String, usize> = HashMap::new();
    let mut name: Option<String> = None;
    let mut albedo = Vec3::splat(0.8);
    let mut opacity = 1.0f32;
    let flush = |name: &mut Option<String>, albedo: Vec3, opacity: f32, scene: &mut Scene, out: &mut HashMap<String, usize>| {
        if let Some(n) = name.take() {
            let mut m = Material::diffuse(albedo);
            m.opacity = opacity.clamp(0.0, 1.0);
            m.name = n.clone();
            let idx = scene.add_material(m);
            out.insert(n, idx);
        }
    };
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        match parts.next() {
            Some("newmtl") => {
                flush(&mut name, albedo, opacity, scene, &mut out);
                albedo = Vec3::splat(0.8);
                opacity = 1.0;
                name = parts.next().map(|s| s.to_string());
            }
            Some("Kd") => {
                let nums: Vec<f32> = parts.filter_map(|p| p.parse().ok()).collect();
                if nums.len() >= 3 {
                    albedo = Vec3::new(nums[0], nums[1], nums[2]);
                }
            }
            Some("d") => {
                if let Some(v) = parts.next().and_then(|p| p.parse().ok()) {
                    opacity = v;
                }
            }
            Some("Tr") => {
                if let Some(v) = parts.next().and_then(|p| p.parse::<f32>().ok()) {
                    opacity = 1.0 - v;
                }
            }
            _ => {}
        }
    }
    flush(&mut name, albedo, opacity, scene, &mut out);
    let _ = PathBuf::new(); // keep PathBuf import meaningful for future texture paths
    Ok(out)
}
