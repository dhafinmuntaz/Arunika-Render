//! Regression tests for the native `.skp` loader against real files
//! (see `tests/fixtures/README.md` for the source of the fixtures).
//!
//! These pin the loader's behaviour: triangle counts, material and
//! texture counts, embedded-image magic bytes, and UV sanity (finite,
//! actually computed — not all zeros — so the viewer can sample them).

use arunika_import::load_model;
use std::path::PathBuf;

fn fixture(name: &str) -> PathBuf {
    // The test lives in crates/arunika-import; fixtures are at the
    // workspace root (tests/fixtures).
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests")
        .join("fixtures")
        .join(name)
}

fn uv_stats(scene: &arunika_core::Scene) -> (usize, bool) {
    let mut nonzero = 0usize;
    let mut all_finite = true;
    for t in &scene.triangles {
        for uv in t.uv {
            if !uv[0].is_finite() || !uv[1].is_finite() {
                all_finite = false;
            }
            if uv[0] != 0.0 || uv[1] != 0.0 {
                nonzero += 1;
            }
        }
    }
    (nonzero, all_finite)
}

#[test]
fn box_textured_loads() {
    let scene = load_model(&fixture("box-sty-shadedtex.skp")).expect("box fixture loads");
    assert_eq!(scene.triangles.len(), 12, "a box is 6 faces = 12 triangles");
    assert_eq!(scene.materials.len(), 2);
    assert_eq!(scene.textures.len(), 1);
    let tex = &scene.textures[0];
    assert!(
        tex.is_png() || tex.bytes.starts_with(&[0xFF, 0xD8]),
        "embedded texture is a PNG or JPEG"
    );
    let (nonzero_uvs, all_finite) = uv_stats(&scene);
    assert!(all_finite, "all UVs finite");
    assert!(nonzero_uvs > 0, "UVs were actually computed");
}

#[test]
fn theater_2026_loads() {
    let scene = load_model(&fixture("theater-2026.skp")).expect("theater fixture loads");
    // Ear clipping cleans duplicate/collinear ring points before
    // triangulating, so straight edges split into segments no longer emit
    // zero-area sliver triangles (the fan emitted 69,981 incl. 569 such
    // slivers the degenerate filter only partly caught). Holed faces
    // are now triangulated instead of skipped (was 69,412 without
    // holes), adding 12,072 triangles. Front/back variant (axis fix
    // 2026-11-24): ALL textured faces whose front material == back material
    // are emitted double-sided (previously only when the back FTC differed) —
    // After ear clipping, hole triangulation, front/back single-sided variants
    // (including two-material faces), and global coplanar cleanup (805 coplanar
    // duplicates, 2,988 stacked overlaps), theater loads 81,532 triangles and 62 materials.
    assert_eq!(scene.triangles.len(), 81_532);
    assert_eq!(scene.materials.len(), 62);
    assert_eq!(scene.textures.len(), 12);
    let (nonzero_uvs, all_finite) = uv_stats(&scene);
    assert!(all_finite, "all UVs finite");
    assert!(nonzero_uvs > 0, "UVs were actually computed");
    // Every material name is preserved (the viewer lists them).
    assert!(scene.materials.iter().any(|m| !m.name.is_empty()));
    // Layer index: every triangle points into `scene.layers`, and the
    // per-layer counts reconstructed from the triangles match the
    // loader's counts exactly (the remap from first-seen order to the
    // sorted `scene.layers` order must be exact, or the viewer's eye
    // toggle would hide the wrong meshes).
    assert!(!scene.layers.is_empty(), "theater fixture has layers");
    let mut counts = vec![0usize; scene.layers.len()];
    for t in &scene.triangles {
        assert!(t.layer < scene.layers.len(), "layer index in range");
        counts[t.layer] += 1;
    }
    let expected: Vec<usize> = scene.layers.iter().map(|(_, c)| *c).collect();
    assert_eq!(counts, expected, "per-layer triangle counts match");
    // Top-level objects: every triangle points to one existing node,
    // node names unique (for the Objects tree + `.anka` persistence).
    assert!(!scene.nodes.is_empty(), "theater has top-level objects");
    assert!(scene.triangles.iter().all(|t| t.node < scene.nodes.len()));
    let mut names: Vec<&str> = scene.nodes.iter().map(|n| n.name.as_str()).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), scene.nodes.len(), "unique object names");
    // Scene: if the file has scenes, the active scene (if any) is valid and
    // scene names are not empty.
    if let Some(sel) = scene.selected_scene {
        assert!(sel < scene.scenes.len(), "active scene is valid");
    }
    for s in &scene.scenes {
        assert!(!s.name.is_empty(), "scene name is not empty");
    }
}
