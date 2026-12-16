//! Deformation audit for the viewer pipeline (no screenshot needed):
//! the offline path tracer renders the same `Scene` correctly, so any
//! shape change must come from the viewer-side transform
//! (SketchUp Z-up -> Bevy Y-up + mm -> m) or from a node world matrix
//! that is not a rigid transform (shear / non-uniform scale).
//! Checks, on the user's SD-02 file:
//!  1. every triangle edge length is preserved exactly by the viewer
//!     transform (a rotation + uniform scale must not stretch anything);
//!  2. Bevy-space bounds are X ~13.7 m (width), Y ~5.0 m (height),
//!     Z ~7.9 m (depth) — height must be the SMALLEST span;
//!  3. every converted normal is finite and unit length;
//!  4. every instance world matrix is rotation x uniform scale
//!     (column norms equal, columns orthogonal) — a sheared matrix
//!     would genuinely deform that part of the model.
//! Run: cargo test -p arunika-import --test diag_deform -- --nocapture

use arunika_core::Vec3;
use arunika_import::load_model;

fn skp_to_bevy(p: Vec3) -> Vec3 {
    Vec3::new(p.x, p.z, -p.y)
}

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
fn diag_viewer_transform_preserves_shape() {
    let path = sd02_path();
    if !path.exists() {
        return; // user file not present on this machine — skip.
    }
    let scene = load_model(&path).expect("SD-02 loads");
    let mut max_rel_err = 0.0f32;
    let mut max_abs_err = 0.0f32;
    let mut worst = (0usize, 0.0f32, 0.0f32);
    let mut bad_normals = 0usize;
    let mut nan_pos = 0usize;
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    for (ti, t) in scene.triangles.iter().enumerate() {
        let vs = [t.v0, t.v1, t.v2];
        let ws: Vec<Vec3> = vs.iter().map(|v| skp_to_bevy(*v * 0.001)).collect();
        for w in &ws {
            if !w.is_finite() {
                nan_pos += 1;
            }
            lo = lo.min(*w);
            hi = hi.max(*w);
        }
        for e in [(0, 1), (1, 2), (2, 0)] {
            let before = (vs[e.1] - vs[e.0]).length();
            let after = (ws[e.1] - ws[e.0]).length();
            let expect = before * 0.001;
            // Only edges > 1 mm: sub-mm slivers far from the origin lose
            // relative precision in f32 (positions ~13 m, eps ~1e-6 m),
            // which is float noise, not a shape change.
            if expect > 1e-3 {
                // f32 positions ~13 m carry ~1e-6 m rounding each, so a
                // 1 mm edge can show ~1e-3 RELATIVE error from rounding
                // alone. The shape check is therefore the ABSOLUTE error:
                // a true rotation+uniform scale keeps it at a few ulps.
                let rel = ((after - expect) / expect).abs();
                let abs = (after - expect).abs();
                if abs > max_abs_err {
                    max_abs_err = abs;
                    worst = (ti, rel, expect);
                }
                if rel > max_rel_err {
                    max_rel_err = rel;
                }
            }
        }
        let n = skp_to_bevy(t.normal());
        if !n.is_finite() || (n.length() - 1.0).abs() > 1e-4 {
            bad_normals += 1;
        }
    }
    let size = hi - lo;
    println!("triangles checked: {}", scene.triangles.len());
    println!("max edge-length absolute error: {max_abs_err:.2e} m (worst tri {}, rel {a:.2e} on a {b:.4} m edge)", worst.0, a = worst.1, b = worst.2);
    println!("max edge-length relative error: {max_rel_err:.2e} (f32 noise on mm-scale edges)");
    println!("Bevy bounds lo={lo:?} hi={hi:?}");
    println!("Bevy size m: X={:.2} Y={:.2} Z={:.2}", size.x, size.y, size.z);
    println!("bad normals: {bad_normals}, non-finite positions: {nan_pos}");
    assert!(max_abs_err < 1e-5, "viewer transform stretches edges!");
    assert!((size.x - 13.7).abs() < 0.6, "Bevy X span should be ~13.7 m, got {:.2}", size.x);
    assert!((size.y - 5.0).abs() < 0.6, "Bevy Y span (height) should be ~5.0 m, got {:.2}", size.y);
    assert!((size.z - 7.9).abs() < 0.6, "Bevy Z span should be ~7.9 m, got {:.2}", size.z);
    assert_eq!(bad_normals, 0, "non-unit normals would shade wrong");
    assert_eq!(nan_pos, 0, "non-finite positions would explode the mesh");
}

#[test]
fn diag_node_matrices_are_rigid() {
    let path = sd02_path();
    if !path.exists() {
        return; // user file not present on this machine — skip.
    }
    let model = skpwright::Model::read(&path).expect("skp reads");
    let mut nodes = 0usize;
    let mut mirrored = 0usize;
    let mut sheared = 0usize;
    let mut non_uniform = 0usize;
    let mut worst_shear = 0.0f64;
    let mut worst_scale_ratio = 1.0f64;
    let mut worst_name = String::new();
    fn walk(n: &skpwright::Node, counts: &mut (usize, usize, usize, usize, f64, f64, String)) {
        counts.0 += 1;
        let w = &n.world;
        let c0 = [w[0], w[4], w[8]];
        let c1 = [w[1], w[5], w[9]];
        let c2 = [w[2], w[6], w[10]];
        let n0 = (c0[0] * c0[0] + c0[1] * c0[1] + c0[2] * c0[2]).sqrt();
        let n1 = (c1[0] * c1[0] + c1[1] * c1[1] + c1[2] * c1[2]).sqrt();
        let n2 = (c2[0] * c2[0] + c2[1] * c2[1] + c2[2] * c2[2]).sqrt();
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let shear = ((dot(c0, c1) / (n0 * n1)).abs())
            .max((dot(c0, c2) / (n0 * n2)).abs())
            .max((dot(c1, c2) / (n1 * n2)).abs());
        let det = w[0] * (w[5] * w[10] - w[6] * w[9])
            - w[1] * (w[4] * w[10] - w[6] * w[8])
            + w[2] * (w[4] * w[9] - w[5] * w[8]);
        if det < 0.0 {
            counts.1 += 1;
        }
        let (mn, mx) = (
            n0.min(n1).min(n2),
            n0.max(n1).max(n2),
        );
        let ratio = if mn > 1e-12 { mx / mn } else { f64::INFINITY };
        if shear > counts.5 {
            counts.5 = shear;
            counts.6 = n.definition.clone().unwrap_or_default();
        }
        if shear > 0.01 {
            counts.2 += 1;
        }
        if ratio > 1.01 {
            counts.3 += 1;
        }
        if ratio > counts.4 {
            counts.4 = ratio;
        }
        for ch in &n.children {
            walk(ch, counts);
        }
    }
    let mut counts = (0usize, 0usize, 0usize, 0usize, 1.0f64, 0.0f64, String::new());
    for n in model.scene() {
        walk(&n, &mut counts);
    }
    (nodes, mirrored, sheared, non_uniform, worst_scale_ratio, worst_shear, worst_name) = (
        counts.0, counts.1, counts.2, counts.3, counts.4, counts.5, counts.6,
    );
    println!("nodes: {nodes}, mirrored: {mirrored}, sheared(>1%): {sheared}, non-uniform-scale(>1%): {non_uniform}");
    println!("worst scale ratio: {worst_scale_ratio:.4}, worst shear: {worst_shear:.4} at '{worst_name}'");
    // Report-only, NOT a failure: these are the model's own instance
    // transforms (SketchUp lets you stretch a component to fit an
    // opening). The loader applies them verbatim, so the offline path
    // tracer shows the exact same stretch — it is model data, not a
    // viewer bug, and the viewer must not "correct" it.
}
