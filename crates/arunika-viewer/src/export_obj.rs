//! Export the scene to Wavefront OBJ (+ MTL + textures).
//!
//! Used by Edit > Export: rewrites the geometry currently open
//! (not reloading the file from disk — the file on disk may already have
//! changed since it was opened). The geometry written is what is visible
//! in the viewport: triangles are converted to the Bevy frame (Y-up, meters),
//! then the gizmo transform (object_moves + groups) is applied.
//!
//! Honest limitation: shading is computed per face (flat) — not
//! the smooth 45° shading seen in the viewport; textures are written as-is
//! from their original bytes in the file; artificial lights / props / scatter are not
//! included (not part of the scene).

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use arunika_core::{Scene, Vec3 as CoreVec3};
use bevy::prelude::{Mat4, Quat, Vec3};

use crate::arunika_ui::{ModelInfo, UiState};

/// Export result (for toast + tests).
#[derive(Debug, Clone, PartialEq)]
pub struct ExportStats {
    pub triangles: usize,
    pub materials: usize,
    pub textures: usize,
    pub path: PathBuf,
}

/// Message from the export thread (file picker + file write) to the UI.
#[derive(Debug, Clone)]
pub enum ExportMsg {
    Done(ExportStats),
    Failed(String),
    Cancelled,
}

/// World matrix per node (parallel to `ModelInfo.nodes`): combination of
/// the object gizmo transform (relative to the centroid) with the transform of
/// its group if that node is a group member.
pub fn node_world_matrices(info: &ModelInfo, ui: &UiState) -> Vec<Mat4> {
    info.nodes
        .iter()
        .enumerate()
        .map(|(i, (name, _, _))| {
            let centroid = info
                .node_centroids
                .get(i)
                .copied()
                .unwrap_or([0.0, 0.0, 0.0]);
            let (pos, rot, scale) = match ui.object_moves.get(name) {
                Some(mv) => mv.apply_to(centroid),
                None => (Vec3::from_array(centroid), Quat::IDENTITY, Vec3::ONE),
            };
            let base = Mat4::from_scale_rotation_translation(scale, rot, pos);
            match ui.groups.iter().find(|g| g.members.iter().any(|m| m == name)) {
                Some(g) => {
                    let (gp, gr, gs) = g.transform.apply_to([0.0; 3]);
                    Mat4::from_scale_rotation_translation(gs, gr, gp) * base
                }
                None => base,
            }
        })
        .collect()
}

/// Safe name for OBJ/MTL: only letters/digits/`_`/`.`/`-`,
/// the rest become `_`; empty -> fallback name.
fn safe_name(name: &str, fallback: &str) -> String {
    let clean: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '.' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let clean = clean.trim_matches(|c| c == '_' || c == '.');
    if clean.is_empty() {
        fallback.to_string()
    } else {
        clean.to_string()
    }
}

/// Linear (0..1) -> sRGB (0..1) for `Kd`/`Ke` in the MTL — without
/// this, colors look darker in other applications.
fn linear_to_srgb(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.0031308 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// File triangles (SketchUp frame: Z-up, millimeters — the convention
/// used by both the .skp AND .obj loaders) -> Bevy frame (Y-up, meters).
/// Exactly the same as `skp_to_bevy(v * MM_TO_M)` in `build_model`,
/// so the export matches what is visible in the viewport.
fn to_bevy(p: CoreVec3) -> Vec3 {
    Vec3::new(p.x / 1000.0, p.z / 1000.0, -p.y / 1000.0)
}

/// Extra world-space mesh exported alongside the model (e.g. placed/scattered props).
#[derive(Debug, Clone)]
pub struct ExportExtraMesh {
    pub name: String,
    pub vertices: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    /// Linear RGBA color (`0..1`) converted to sRGB `Kd` in the `.mtl`.
    pub base_rgba: [f32; 4],
}

/// Write `<stem>.obj` + `<stem>.mtl` + texture files to the same folder as
/// `out_path`. Returns write statistics.
#[cfg(test)]
pub fn write_obj(
    scene: &Scene,
    node_world: &[Mat4],
    out_path: &Path,
) -> Result<ExportStats, String> {
    write_obj_with_extras(scene, node_world, &[], out_path)
}

/// Write `<stem>.obj` + `<stem>.mtl` including extra placed/scattered prop meshes.
pub fn write_obj_with_extras(
    scene: &Scene,
    node_world: &[Mat4],
    extras: &[ExportExtraMesh],
    out_path: &Path,
) -> Result<ExportStats, String> {
    let stem = out_path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "model".to_string());
    let dir = out_path.parent().unwrap_or_else(|| Path::new("."));
    let mtl_name = format!("{stem}.mtl");
    let mtl_path = dir.join(&mtl_name);

    // --- Textures: write the original bytes (PNG/JPEG) as-is. ---
    let mut tex_files: Vec<Option<String>> = vec![None; scene.textures.len()];
    let mut textures_written = 0usize;
    for (ti, tex) in scene.textures.iter().enumerate() {
        if tex.bytes.is_empty() {
            continue;
        }
        let ext = if tex.is_png() {
            "png"
        } else if tex.bytes.starts_with(&[0xFF, 0xD8]) {
            "jpg"
        } else {
            "png"
        };
        let fname = format!("{stem}-tex{ti}.{ext}");
        std::fs::write(dir.join(&fname), &tex.bytes)
            .map_err(|e| format!("failed to write texture {fname}: {e}"))?;
        tex_files[ti] = Some(fname);
        textures_written += 1;
    }

    // --- MTL: one entry per material (Kd/Ke/d/map_Kd). ---
    let mut mtl = String::new();
    mtl.push_str("# Exported from Arunika Render\n");
    let mat_names: Vec<String> = scene
        .materials
        .iter()
        .enumerate()
        .map(|(i, m)| safe_name(&m.name, &format!("material_{i}")))
        .collect();
    // Material names must be unique in the MTL (two SketchUp materials can
    // end up with the same name after sanitizing) — add a suffix if needed.
    let mut seen: HashSet<String> = HashSet::new();
    let mat_names: Vec<String> = mat_names
        .into_iter()
        .map(|n| {
            if seen.insert(n.clone()) {
                n
            } else {
                let mut k = 2;
                loop {
                    let cand = format!("{n}_{k}");
                    if seen.insert(cand.clone()) {
                        break cand;
                    }
                    k += 1;
                }
            }
        })
        .collect();
    for (i, m) in scene.materials.iter().enumerate() {
        mtl.push_str(&format!("newmtl {}\n", mat_names[i]));
        mtl.push_str(&format!(
            "Kd {:.4} {:.4} {:.4}\n",
            linear_to_srgb(m.albedo.x),
            linear_to_srgb(m.albedo.y),
            linear_to_srgb(m.albedo.z),
        ));
        if m.emission.length_squared() > 0.0 {
            mtl.push_str(&format!(
                "Ke {:.4} {:.4} {:.4}\n",
                linear_to_srgb(m.emission.x),
                linear_to_srgb(m.emission.y),
                linear_to_srgb(m.emission.z),
            ));
        }
        if m.opacity < 1.0 {
            mtl.push_str(&format!("d {:.4}\n", m.opacity));
        }
        if let Some(ti) = m.texture {
            if let Some(fname) = tex_files.get(ti).and_then(|f| f.as_ref()) {
                mtl.push_str(&format!("map_Kd {fname}\n"));
            }
        }
    }
    let extra_mat_names: Vec<String> = extras
        .iter()
        .enumerate()
        .map(|(ei, ex)| {
            let base = safe_name(&format!("prop_{}_{}", ex.name, ei), &format!("prop_mat_{ei}"));
            if seen.insert(base.clone()) {
                base
            } else {
                let mut k = 2;
                loop {
                    let cand = format!("{base}_{k}");
                    if seen.insert(cand.clone()) {
                        break cand;
                    }
                    k += 1;
                }
            }
        })
        .collect();
    for (ei, ex) in extras.iter().enumerate() {
        mtl.push_str(&format!("newmtl {}\n", extra_mat_names[ei]));
        mtl.push_str(&format!(
            "Kd {:.4} {:.4} {:.4}\n",
            linear_to_srgb(ex.base_rgba[0]),
            linear_to_srgb(ex.base_rgba[1]),
            linear_to_srgb(ex.base_rgba[2]),
        ));
        if ex.base_rgba[3] < 0.999 {
            mtl.push_str(&format!("d {:.4}\n", ex.base_rgba[3].clamp(0.0, 1.0)));
        }
    }
    std::fs::write(&mtl_path, &mtl).map_err(|e| format!("failed to write {mtl_name}: {e}"))?;

    // --- OBJ: 3 vertices per triangle (no sharing), flat shading. ---
    let mut obj = String::new();
    obj.push_str("# Exported from Arunika Render (Y-up, meters)\n");
    obj.push_str(&format!("mtllib {mtl_name}\n"));
    let mut idx = 0usize; // global vertex index (1-based in the file)
    let mut cur_node: Option<usize> = None;
    let mut cur_mat: Option<usize> = None;
    let mut written = 0usize;
    for tri in &scene.triangles {
        let mat4 = node_world.get(tri.node).copied().unwrap_or(Mat4::IDENTITY);
        let vs = [tri.v0, tri.v1, tri.v2].map(|p| mat4.transform_point3(to_bevy(p)));
        let e1 = vs[1] - vs[0];
        let e2 = vs[2] - vs[0];
        let n = e1.cross(e2);
        if n.length_squared() < 1e-12 {
            continue; // degenerate triangle (zero area) — skip
        }
        let n = n.normalize();
        if cur_node != Some(tri.node) {
            cur_node = Some(tri.node);
            let name = scene
                .nodes
                .get(tri.node)
                .map(|nd| safe_name(&nd.name, &format!("node_{}", tri.node)))
                .unwrap_or_else(|| format!("node_{}", tri.node));
            obj.push_str(&format!("o {name}\n"));
            cur_mat = None; // object changed -> material is written again
        }
        if cur_mat != Some(tri.material) {
            cur_mat = Some(tri.material);
            let mname = mat_names
                .get(tri.material)
                .cloned()
                .unwrap_or_else(|| format!("material_{}", tri.material));
            obj.push_str(&format!("usemtl {mname}\n"));
        }
        for (k, v) in vs.iter().enumerate() {
            obj.push_str(&format!("v {:.6} {:.6} {:.6}\n", v.x, v.y, v.z));
            obj.push_str(&format!("vt {:.6} {:.6}\n", tri.uv[k][0], tri.uv[k][1]));
            obj.push_str(&format!("vn {:.6} {:.6} {:.6}\n", n.x, n.y, n.z));
        }
        let b = idx + 1;
        obj.push_str(&format!(
            "f {b}/{b}/{b} {}/{}/{} {}/{}/{}\n",
            b + 1,
            b + 1,
            b + 1,
            b + 2,
            b + 2,
            b + 2
        ));
        idx += 3;
        written += 1;
    }
    for (ei, ex) in extras.iter().enumerate() {
        let oname = safe_name(&format!("{}_{}", ex.name, ei), &format!("prop_{ei}"));
        obj.push_str(&format!("o {oname}\n"));
        obj.push_str(&format!("usemtl {}\n", extra_mat_names[ei]));
        for tri in ex.indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= ex.vertices.len() || i1 >= ex.vertices.len() || i2 >= ex.vertices.len() {
                continue;
            }
            let v0 = Vec3::from_array(ex.vertices[i0]);
            let v1 = Vec3::from_array(ex.vertices[i1]);
            let v2 = Vec3::from_array(ex.vertices[i2]);
            let n = (v1 - v0).cross(v2 - v0);
            if n.length_squared() < 1e-12 {
                continue;
            }
            let n = n.normalize();
            for &vi in &[i0, i1, i2] {
                let v = ex.vertices[vi];
                let uv = ex.uvs.get(vi).copied().unwrap_or([0.0, 0.0]);
                obj.push_str(&format!("v {:.6} {:.6} {:.6}\n", v[0], v[1], v[2]));
                obj.push_str(&format!("vt {:.6} {:.6}\n", uv[0], uv[1]));
                obj.push_str(&format!("vn {:.6} {:.6} {:.6}\n", n.x, n.y, n.z));
            }
            let b = idx + 1;
            obj.push_str(&format!(
                "f {b}/{b}/{b} {}/{}/{} {}/{}/{}\n",
                b + 1,
                b + 1,
                b + 1,
                b + 2,
                b + 2,
                b + 2
            ));
            idx += 3;
            written += 1;
        }
    }
    std::fs::write(out_path, &obj).map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
    Ok(ExportStats {
        triangles: written,
        materials: scene.materials.len() + extras.len(),
        textures: textures_written,
        path: out_path.to_path_buf(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use arunika_core::{Material, NodeInfo, Texture, Triangle};

    fn tiny_scene() -> Scene {
        let mut s = Scene::default();
        s.materials.push(Material {
            name: "Wood".to_string(),
            albedo: CoreVec3::new(0.5, 0.25, 0.1),
            ..Material::diffuse(CoreVec3::new(0.5, 0.25, 0.1))
        });
        s.materials.push(Material {
            name: "Glass".to_string(),
            opacity: 0.5,
            ..Material::glass(1.5)
        });
        s.textures.push(Texture {
            name: "wood.png".to_string(),
            bytes: vec![0x89, b'P', b'N', b'G', 1, 2, 3],
            applied_size_in: None,
        });
        s.materials[0].texture = Some(0);
        s.nodes.push(NodeInfo { name: "Sofa".to_string(), is_group: true });
        s.triangles.push(Triangle {
            v0: CoreVec3::new(0.0, 0.0, 0.0),
            v1: CoreVec3::new(1000.0, 0.0, 0.0),
            v2: CoreVec3::new(0.0, 1000.0, 0.0),
            material: 0,
            layer: 0,
            node: 0,
            uv: [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        });
        s.triangles.push(Triangle {
            v0: CoreVec3::new(0.0, 0.0, 0.0),
            v1: CoreVec3::new(0.0, 0.0, 1000.0),
            v2: CoreVec3::new(0.0, 1000.0, 0.0),
            material: 1,
            layer: 0,
            node: 0,
            uv: [[0.0; 2]; 3],
        });
        s
    }

    #[test]
    fn write_obj_round_trip() {
        let dir = std::env::temp_dir().join(format!("arunika-export-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("result.obj");
        let scene = tiny_scene();
        let stats = write_obj(&scene, &[Mat4::IDENTITY], &out).unwrap();
        assert_eq!(stats.triangles, 2);
        assert_eq!(stats.materials, 2);
        assert_eq!(stats.textures, 1);
        let obj = std::fs::read_to_string(&out).unwrap();
        assert!(obj.contains("mtllib result.mtl"), "{obj}");
        assert!(obj.contains("o Sofa"), "{obj}");
        assert!(obj.contains("usemtl Wood"), "{obj}");
        assert!(obj.contains("usemtl Glass"), "{obj}");
        // .skp triangle (mm, Z-up) -> Bevy (m, Y-up): (1000,0,0)mm
        // becomes (1,0,0)m; (0,1000,0)mm becomes (0,0,-1)m.
        assert!(obj.contains("v 1.000000 0.000000 0.000000"), "{obj}");
        assert!(obj.contains("v 0.000000 0.000000 -1.000000"), "{obj}");
        assert!(obj.contains("f 1/1/1 2/2/2 3/3/3"), "{obj}");
        let mtl = std::fs::read_to_string(dir.join("result.mtl")).unwrap();
        assert!(mtl.contains("newmtl Wood"), "{mtl}");
        assert!(mtl.contains("map_Kd result-tex0.png"), "{mtl}");
        assert!(mtl.contains("newmtl Glass"), "{mtl}");
        assert!(mtl.contains("d 0.5000"), "{mtl}");
        let tex = std::fs::read(dir.join("result-tex0.png")).unwrap();
        assert_eq!(tex, vec![0x89, b'P', b'N', b'G', 1, 2, 3]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn node_world_matrices_apply_group_and_move() {
        // Sofa is shifted +1 m in X by the gizmo and joins Group 1, which
        // is shifted +10 m in X — its world position is +11 m. Meja is only shifted +2 m.
        let info = ModelInfo {
            triangles: 0,
            materials: 0,
            textures: 0,
            texture_bytes: 0,
            layers: Vec::new(),
            nodes: vec![
                ("Sofa".to_string(), true, 1),
                ("Meja".to_string(), true, 1),
            ],
            node_centroids: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            node_bounds: vec![[0.0; 6], [0.0; 6]],
            scenes: Vec::new(),
            file: String::new(),
            bounds_min: [0.0; 3],
            bounds_max: [0.0; 3],
        };
        let mut ui = UiState::default();
        ui.object_moves.insert(
            "Sofa".to_string(),
            crate::project::ObjectMove {
                translation: [1.0, 0.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: 1.0,
                mirror: [false; 3],
            },
        );
        ui.object_moves.insert(
            "Meja".to_string(),
            crate::project::ObjectMove {
                translation: [2.0, 0.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: 1.0,
                mirror: [false; 3],
            },
        );
        ui.groups.push(crate::arunika_ui::GroupState {
            name: "Group 1".to_string(),
            members: vec!["Sofa".to_string()],
            transform: crate::project::ObjectMove {
                translation: [10.0, 0.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: 1.0,
                mirror: [false; 3],
            },
            entity: None,
        });
        let mats = node_world_matrices(&info, &ui);
        let sofa = mats[0].transform_point3(Vec3::ZERO);
        let meja = mats[1].transform_point3(Vec3::ZERO);
        assert!((sofa.x - 11.0).abs() < 1e-5, "sofa={sofa:?}");
        assert!((meja.x - 2.0).abs() < 1e-5, "meja={meja:?}");
    }

    #[test]
    fn write_obj_with_extras_includes_props() {
        let scene = tiny_scene();
        let extra = ExportExtraMesh {
            name: "Tree".to_string(),
            vertices: vec![[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.5, 2.0, 0.0]],
            uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]],
            indices: vec![0, 1, 2],
            base_rgba: [0.2, 0.6, 0.2, 1.0],
        };
        let dir = std::env::temp_dir().join("arunika-test-export-extras");
        let _ = std::fs::create_dir_all(&dir);
        let obj_p = dir.join("scene_with_prop.obj");
        let stats = write_obj_with_extras(&scene, &[Mat4::IDENTITY], &[extra], &obj_p)
            .expect("export ok");
        assert_eq!(stats.triangles, 3);
        assert_eq!(stats.materials, 3);
        let obj_text = std::fs::read_to_string(&obj_p).unwrap();
        let mtl_text = std::fs::read_to_string(dir.join("scene_with_prop.mtl")).unwrap();
        assert!(obj_text.contains("o Tree_0"), "missing prop object: {obj_text}");
        assert!(mtl_text.contains("newmtl prop_Tree_0"), "missing prop mtl: {mtl_text}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
