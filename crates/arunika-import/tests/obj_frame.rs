//! OBJ frame regression: an OBJ file (Y-up, meters) must enter the core
//! Scene in the SketchUp convention (Z-up, millimeters) — the viewer multiplies
//! every triangle by `skp_to_bevy(v * MM_TO_M)`, so vertices
//! OBJ stored raw would appear tilted and 1000x smaller.

use arunika_import::load_model;

#[test]
fn obj_vertices_converted_to_skp_frame() {
    let dir = std::env::temp_dir().join(format!("arunika-obj-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("box.obj");
    std::fs::write(
        &path,
        "v 1 2 3\nv 4 2 3\nv 1 5 3\nf 1 2 3\n",
    )
    .unwrap();
    let scene = load_model(&path).expect("OBJ loads");
    assert_eq!(scene.triangles.len(), 1);
    let t = &scene.triangles[0];
    // (x, y, z) meters Y-up -> (x, -z, y) millimeters Z-up.
    assert_eq!(t.v0.to_array(), [1000.0, -3000.0, 2000.0]);
    assert_eq!(t.v1.to_array(), [4000.0, -3000.0, 2000.0]);
    assert_eq!(t.v2.to_array(), [1000.0, -3000.0, 5000.0]);
    let _ = std::fs::remove_dir_all(&dir);
}
