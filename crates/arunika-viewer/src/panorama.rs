//! 360° panorama: 6 cube faces (90°, square) -> equirectangular.
//! All functions here are pure (no GPU) so they can be tested; capturing
//! face capture lives in `sync_panorama` (main.rs) via `Screenshot::image`.

use image::{Rgb, RgbImage};

/// One panorama cube face: viewing direction + camera up vector.
/// `name` is only a label (+X/-X/…) for test assertions — non-test builds
/// do not read it (dead_code warning suppressed here).
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub struct PanoFace {
    pub name: &'static str,
    /// Viewing direction (unit, Bevy Y-up coordinates).
    pub dir: [f32; 3],
    /// Camera up vector when looking in this direction.
    pub up: [f32; 3],
}

/// Face order: +X, -X, +Y, -Y, +Z, -Z.
pub const PANORAMA_FACES: [PanoFace; 6] = [
    PanoFace { name: "+X", dir: [1.0, 0.0, 0.0], up: [0.0, 1.0, 0.0] },
    PanoFace { name: "-X", dir: [-1.0, 0.0, 0.0], up: [0.0, 1.0, 0.0] },
    PanoFace { name: "+Y", dir: [0.0, 1.0, 0.0], up: [0.0, 0.0, -1.0] },
    PanoFace { name: "-Y", dir: [0.0, -1.0, 0.0], up: [0.0, 0.0, 1.0] },
    PanoFace { name: "+Z", dir: [0.0, 0.0, 1.0], up: [0.0, 1.0, 0.0] },
    PanoFace { name: "-Z", dir: [0.0, 0.0, -1.0], up: [0.0, 1.0, 0.0] },
];

/// Size of one face (px); equirect is 2048×1024.
pub const PANO_FACE_SIZE: u32 = 1024;
#[cfg(test)]
pub const PANO_EQUIRECT_WIDTH: u32 = 2048;
#[cfg(test)]
pub const PANO_EQUIRECT_HEIGHT: u32 = 1024;

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: [f32; 3]) -> [f32; 3] {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-9);
    [a[0] / l, a[1] / l, a[2] / l]
}

/// Camera basis of one face: (right, up, forward). Forward = viewing
/// direction; right/up = image axes (u to the right, v upward).
pub fn face_basis(face: &PanoFace) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let f = norm(face.dir);
    let r = norm(cross(f, face.up));
    let b = [-f[0], -f[1], -f[2]]; // backward
    let u = cross(b, r);
    (r, u, f)
}

/// Direction (unit) for one equirect pixel. `yaw` = yaw of the main camera
/// when the panorama was taken — the equirect centre (x = W/2) shows
/// the camera viewing direction at that moment.
pub fn equirect_dir(x: u32, y: u32, width: u32, height: u32, yaw: f32) -> [f32; 3] {
    let lambda = 2.0 * std::f32::consts::PI * (x as f32 + 0.5) / width as f32 + yaw;
    let phi = std::f32::consts::PI * (y as f32 + 0.5) / height as f32;
    [
        phi.sin() * lambda.sin(),
        phi.cos(),
        phi.sin() * lambda.cos(),
    ]
}

/// Face + UV (0..1) for one direction.
pub fn face_uv_for_dir(d: [f32; 3]) -> (usize, f32, f32) {
    let mut best = 0usize;
    let mut best_cos = -1.0f32;
    for (i, face) in PANORAMA_FACES.iter().enumerate() {
        let c = dot(d, face.dir);
        if c > best_cos {
            best_cos = c;
            best = i;
        }
    }
    let (r, u, _f) = face_basis(&PANORAMA_FACES[best]);
    let a = dot(d, r) / best_cos;
    let b = dot(d, u) / best_cos;
    (best, (a + 1.0) / 2.0, (1.0 - b) / 2.0)
}

/// Bilinear sampling of one face (edges clamped).
fn sample_bilinear(img: &RgbImage, u: f32, v: f32) -> Rgb<u8> {
    let w = img.width() as f32;
    let h = img.height() as f32;
    let fx = (u * w - 0.5).clamp(0.0, w - 1.001);
    let fy = (v * h - 0.5).clamp(0.0, h - 1.001);
    let x0 = fx.floor() as u32;
    let y0 = fy.floor() as u32;
    let x1 = (x0 + 1).min(img.width() - 1);
    let y1 = (y0 + 1).min(img.height() - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let p = |x: u32, y: u32| img.get_pixel(x, y).0;
    let mut out = [0u8; 3];
    for c in 0..3 {
        let v = p(x0, y0)[c] as f32 * (1.0 - tx) * (1.0 - ty)
            + p(x1, y0)[c] as f32 * tx * (1.0 - ty)
            + p(x0, y1)[c] as f32 * (1.0 - tx) * ty
            + p(x1, y1)[c] as f32 * tx * ty;
        out[c] = v.round().clamp(0.0, 255.0) as u8;
    }
    Rgb(out)
}

/// Stitch 6 cube faces (`PANORAMA_FACES` order) into an
/// equirectangular panorama at an explicit `(width, height)` size.
pub fn stitch_panorama_sized(
    faces: &[RgbImage; 6],
    yaw: f32,
    width: u32,
    height: u32,
) -> RgbImage {
    let mut out = RgbImage::new(width, height);
    if width == 0 || height == 0 {
        return out;
    }
    let row_bytes = (width as usize) * 3;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(height as usize)
        .max(1);
    if threads == 1 || (width * height) < 131_072 {
        for y in 0..height {
            for x in 0..width {
                let d = equirect_dir(x, y, width, height, yaw);
                let (face, u, v) = face_uv_for_dir(d);
                out.put_pixel(x, y, sample_bilinear(&faces[face], u, v));
            }
        }
    } else {
        let rows_per_chunk = (height as usize).div_ceil(threads);
        let raw = out.as_mut();
        std::thread::scope(|s| {
            for (chunk_idx, chunk) in raw.chunks_mut(rows_per_chunk * row_bytes).enumerate() {
                let y0 = (chunk_idx * rows_per_chunk) as u32;
                let chunk_rows = (chunk.len() / row_bytes) as u32;
                s.spawn(move || {
                    for ly in 0..chunk_rows {
                        let y = y0 + ly;
                        let row = &mut chunk[(ly as usize) * row_bytes..((ly as usize) + 1) * row_bytes];
                        for x in 0..width {
                            let d = equirect_dir(x, y, width, height, yaw);
                            let (face, u, v) = face_uv_for_dir(d);
                            let rgb = sample_bilinear(&faces[face], u, v).0;
                            let off = (x as usize) * 3;
                            row[off] = rgb[0];
                            row[off + 1] = rgb[1];
                            row[off + 2] = rgb[2];
                        }
                    }
                });
            }
        });
    }
    out
}

/// Stitch 6 cube faces into a 2048×1024 equirectangular image. `faces`
/// are in the same order as `PANORAMA_FACES`.
#[cfg(test)]
pub fn stitch_panorama(faces: &[RgbImage; 6], yaw: f32) -> RgbImage {
    stitch_panorama_sized(faces, yaw, PANO_EQUIRECT_WIDTH, PANO_EQUIRECT_HEIGHT)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(r: u8, g: u8, b: u8) -> RgbImage {
        let mut img = RgbImage::new(64, 64);
        for p in img.pixels_mut() {
            *p = Rgb([r, g, b]);
        }
        img
    }

    #[test]
    fn face_basis_is_orthonormal() {
        for face in PANORAMA_FACES {
            let (r, u, f) = face_basis(&face);
            assert!((dot(r, r) - 1.0).abs() < 1e-5, "{}: right unit", face.name);
            assert!((dot(u, u) - 1.0).abs() < 1e-5, "{}: up unit", face.name);
            assert!((dot(f, f) - 1.0).abs() < 1e-5, "{}: forward unit", face.name);
            assert!(dot(r, u).abs() < 1e-5, "{}: right ⊥ up", face.name);
            assert!(dot(r, f).abs() < 1e-5, "{}: right ⊥ forward", face.name);
            assert!(dot(u, f).abs() < 1e-5, "{}: up ⊥ forward", face.name);
        }
    }

    #[test]
    fn stitch_maps_each_face_to_its_region() {
        // One colour per face: +X red, -X green, +Y blue, -Y yellow,
        // +Z cyan, -Z magenta. yaw 0: centre = -Z, left = +Z,
        // top = +Y, bottom = -Y, quarter = +X, three-quarters = -X.
        let faces = [
            solid(255, 0, 0),
            solid(0, 255, 0),
            solid(0, 0, 255),
            solid(255, 255, 0),
            solid(0, 255, 255),
            solid(255, 0, 255),
        ];
        let out = stitch_panorama(&faces, 0.0);
        assert_eq!(out.dimensions(), (2048, 1024));
        assert_eq!(out.get_pixel(1024, 512).0, [255, 0, 255], "center = -Z");
        assert_eq!(out.get_pixel(0, 512).0, [0, 255, 255], "left = +Z");
        assert_eq!(out.get_pixel(512, 512).0, [255, 0, 0], "quarter = +X");
        assert_eq!(out.get_pixel(1536, 512).0, [0, 255, 0], "three-quarters = -X");
        assert_eq!(out.get_pixel(1024, 0).0, [0, 0, 255], "top = +Y");
        assert_eq!(out.get_pixel(1024, 1023).0, [255, 255, 0], "bottom = -Y");
        // yaw 90° (π/2): the centre must face the camera viewing direction
        // at that moment — orbit forward = -dir = (-sin yaw, 0, -cos yaw)
        // = -X (not +X: the camera stands at +X, looking towards -X).
        let out = stitch_panorama(&faces, std::f32::consts::FRAC_PI_2);
        assert_eq!(out.get_pixel(1024, 512).0, [0, 255, 0], "yaw 90°: center = -X");
    }

    #[test]
    fn stitch_checkerboard_orientation() {
        // Face +Z: 2×2 squares (top-left red, top-right green,
        // bottom-left blue, bottom-right yellow); other faces black.
        // The equirect pixel in the top-left quadrant of face +Z must be red.
        let mut plus_z = RgbImage::new(64, 64);
        for (x, y, p) in plus_z.enumerate_pixels_mut() {
            *p = match (x < 32, y < 32) {
                (true, true) => Rgb([255, 0, 0]),
                (false, true) => Rgb([0, 255, 0]),
                (true, false) => Rgb([0, 0, 255]),
                (false, false) => Rgb([255, 255, 0]),
            };
        }
        let black = solid(0, 0, 0);
        let faces = [
            black.clone(),
            black.clone(),
            black.clone(),
            black.clone(),
            plus_z,
            black,
        ];
        let out = stitch_panorama(&faces, 0.0);
        // Face +Z direction u=0.25 v=0.25 -> x≈151, y≈361 (computed from
        // the equirect formula; ±2 px tolerance for rounding).
        let mut found_red = false;
        for dx in 149..=153 {
            for dy in 359..=363 {
                if out.get_pixel(dx, dy).0 == [255, 0, 0] {
                    found_red = true;
                }
            }
        }
        assert!(found_red, "top-left quadrant of face +Z must be red");
    }

    #[test]
    fn stitch_panorama_sized_4k_and_yaw() {
        let faces = [
            solid(255, 0, 0),
            solid(0, 255, 0),
            solid(0, 0, 255),
            solid(255, 255, 0),
            solid(0, 255, 255),
            solid(255, 0, 255),
        ];
        let out_0 = stitch_panorama_sized(&faces, 0.0, 4096, 2048);
        assert_eq!(out_0.dimensions(), (4096, 2048));
        // Yaw=0 centre looks toward -Z (face 5: magenta).
        assert_eq!(out_0.get_pixel(2048, 1024).0, [255, 0, 255]);
        // Yaw=+90 deg shifts centre toward -X (face 1: green); yaw=-90 deg looks toward +X (face 0: red).
        let out_pos90 = stitch_panorama_sized(&faces, std::f32::consts::FRAC_PI_2, 512, 256);
        assert_eq!(out_pos90.dimensions(), (512, 256));
        assert_eq!(out_pos90.get_pixel(256, 128).0, [0, 255, 0]);
        let out_neg90 = stitch_panorama_sized(&faces, -std::f32::consts::FRAC_PI_2, 512, 256);
        assert_eq!(out_neg90.get_pixel(256, 128).0, [255, 0, 0]);
    }
}
