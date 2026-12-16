//! Sun from the file's ShadowInfo: SD-02 carries a real Paris sun
//! (2021-10-07 10:06 local), the theater fixture a pre-sunrise
//! Boulder sun (below the horizon — exercises the clamped path).
use arunika_import::load_model;
use std::path::PathBuf;

fn user_file(name: &str) -> PathBuf {
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .unwrap_or_default();
    let mut p = PathBuf::from(home);
    p.push("workspace/user/files");
    p.push(name);
    p
}

/// Viewer azimuth from a SketchUp-space direction: the viewer's
/// azimuth is 0° = south, 90° = east (Bevy +Z is SketchUp −Y).
fn viewer_azimuth(dir: arunika_core::Vec3) -> f32 {
    dir.x.atan2(-dir.y).to_degrees().rem_euclid(360.0)
}

#[test]
fn diag_shadow_sd02() {
    let path = user_file("SD-02_1_a6uf.skp");
    if !path.exists() {
        eprintln!("skipping diag_shadow_sd02: fixture {} not present", path.display());
        return;
    }
    let scene = load_model(&path).expect("SD-02 loads");
    let sun = scene.sun.as_ref().expect("SD-02 has a ShadowInfo sun");
    // File time: 2021-10-07 09:06:20 UTC + tz 1 → 10:06 local, Paris.
    assert_eq!((sun.year, sun.month, sun.day), (2021, 10, 7));
    assert_eq!((sun.hour, sun.minute), (10, 6));
    assert_eq!(sun.city, "Paris");
    assert!(!sun.below_horizon, "morning sun is up");
    assert_eq!(sun.north_deg, 0.0);
    // Morning sun in the south-east, ~27° up.
    let el = sun.direction.z.asin().to_degrees();
    assert!((20.0..35.0).contains(&el), "elevation {el}");
    let az = viewer_azimuth(sun.direction);
    assert!((40.0..60.0).contains(&az), "viewer azimuth {az}");
    assert_eq!(sun.label(), "07 Okt 2021 · 10:06 AM · Paris");
}

#[test]
fn diag_shadow_theater_below_horizon() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests/fixtures/theater-2026.skp");
    let scene = load_model(&path).expect("theater fixture loads");
    let sun = scene.sun.as_ref().expect("theater has a ShadowInfo sun");
    assert_eq!(sun.city, "Boulder (CO)");
    // 2002-11-08 06:30 local, just before sunrise in Boulder.
    assert!(sun.below_horizon, "pre-sunrise sun is below the horizon");
    assert!(sun.direction.z < 0.0, "direction points down");
    // ...but still in the east, so the clamped viewer sun keeps the
    // right shadow direction.
    assert!(sun.direction.x > 0.5, "east-ish: {}", sun.direction.x);
}
