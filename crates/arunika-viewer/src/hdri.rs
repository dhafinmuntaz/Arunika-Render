//! HDRI / panorama for SkyMode::Hdri.
//!
//! A `.hdr` / `.exr` file or a `.png`/`.jpg` panorama is read as
//! a float RGB image, then converted to a 6-face `Rgba16Float` cubemap
//! (direction layout identical to `sky_cubemap` in `main.rs`) with
//! bilinear sampling, preserving full HDR dynamic range for crisp IBL
//! solar highlights and reflections.

use crate::render_engine::buffer::{f32_to_f16, srgb_to_linear};
use std::path::Path;

/// Equirectangular image in float RGB.
pub struct Equirect {
    pub width: u32,
    pub height: u32,
    /// RGB per pixel, rows from the top. LDR (.png/.jpg): values
    /// sRGB 0..1; HDR (.hdr): linear scene values (can be >> 1).
    pub data: Vec<[f32; 3]>,
    /// True when the source is HDR (linear values) — needs sRGB encoding
    /// when written to sRGB bytes.
    pub is_hdr: bool,
}

/// Cubemap data ready to become a Bevy `Image` (`TextureFormat::Rgba16Float`, 6 faces).
pub struct CubemapData {
    pub size: u32,
    pub rgba16f: Vec<u8>,
}

/// Read a panorama file. Supports `.hdr`, `.exr`, `.png`, `.jpg`, `.jpeg`.
pub fn load_equirect(path: &Path) -> Result<Equirect, String> {
    let img = image::open(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let is_hdr = path
        .extension()
        .map(|e| e.eq_ignore_ascii_case("hdr") || e.eq_ignore_ascii_case("exr"))
        .unwrap_or(false);
    let rgb = img.to_rgb32f();
    let (w, h) = rgb.dimensions();
    let data: Vec<[f32; 3]> = rgb.pixels().map(|p| [p[0], p[1], p[2]]).collect();
    Ok(Equirect { width: w, height: h, data, is_hdr })
}

/// Linear sky normalization scale for an equirectangular image so median/95th
/// sky brightness aligns with ~0.7 linear while keeping HDR sun spikes intact.
pub fn hdri_sky_scale(eq: &Equirect) -> f32 {
    if !eq.is_hdr || eq.data.is_empty() {
        return 1.0;
    }
    let step = (eq.data.len() / 4096).max(1);
    let mut lums: Vec<f32> = eq
        .data
        .iter()
        .step_by(step)
        .map(|p| (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).max(0.0))
        .collect();
    lums.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let sky_ref = lums
        .get(lums.len().saturating_sub(1).saturating_mul(90) / 100)
        .copied()
        .unwrap_or(1.0)
        .max(0.05);
    0.75 / sky_ref
}

/// Bilinear sample on the equirect: direction -> (u, v). u from azimuth
/// (0..1 all the way around), v from elevation (0 = top/zenith).
fn sample_equirect(eq: &Equirect, dir: [f32; 3]) -> [f32; 3] {
    let (x, y, z) = (dir[0], dir[1], dir[2]);
    let len = (x * x + y * y + z * z).sqrt().max(1e-6);
    let lon = x.atan2(z); // -π..π (0 = +Z)
    let lat = (y / len).asin(); // -π/2..π/2
    let u = (lon / std::f32::consts::TAU + 0.5).rem_euclid(1.0) * (eq.width as f32 - 1.0);
    let v = (0.5 - lat / std::f32::consts::PI) * (eq.height as f32 - 1.0);
    let x0 = u.floor() as i32;
    let y0 = v.floor() as i32;
    let fx = u - x0 as f32;
    let fy = v - y0 as f32;
    let w = eq.width as i32;
    let h = eq.height as i32;
    let at = |ix: i32, iy: i32| -> [f32; 3] {
        let ix = ix.rem_euclid(w);
        let iy = iy.clamp(0, h - 1);
        eq.data[(iy * w + ix) as usize]
    };
    let c00 = at(x0, y0);
    let c10 = at(x0 + 1, y0);
    let c01 = at(x0, y0 + 1);
    let c11 = at(x0 + 1, y0 + 1);
    let mut out = [0.0; 3];
    for k in 0..3 {
        let top = c00[k] * (1.0 - fx) + c10[k] * fx;
        let bot = c01[k] * (1.0 - fx) + c11[k] * fx;
        out[k] = top * (1.0 - fy) + bot * fy;
    }
    out
}

/// Direction of each cubemap texel — SAME as `sky_cubemap` (main.rs)
/// so its faces line up with the procedural sky.
fn face_dir(face: usize, u: f32, v: f32) -> [f32; 3] {
    let d = match face {
        0 => [1.0, -v, -u],
        1 => [-1.0, -v, u],
        2 => [u, 1.0, v],
        3 => [u, -1.0, -v],
        4 => [u, -v, 1.0],
        _ => [-u, -v, -1.0],
    };
    let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    [d[0] / l, d[1] / l, d[2] / l]
}

/// Equirect -> linear `Rgba16Float` cubemap (6 faces, each `size × size`).
/// LDR (`.png`/`.jpg`) converts sRGB `[0..1]` -> linear float.
/// HDR (`.hdr`/`.exr`) scales median/90th sky luminance cleanly while preserving
/// high dynamic range sun peaks up to 64.0 for realistic specular highlights.
pub fn equirect_to_cubemap(eq: &Equirect, size: u32) -> CubemapData {
    let scale = hdri_sky_scale(eq);
    let face_bytes = (size * size * 8) as usize;
    let mut rgba16f = vec![0u8; face_bytes * 6];
    let one_f16 = f32_to_f16(1.0).to_le_bytes();

    std::thread::scope(|scope| {
        for (face, face_slice) in rgba16f.chunks_mut(face_bytes).enumerate() {
            scope.spawn(move || {
                for y in 0..size {
                    for x in 0..size {
                        let u = (x as f32 + 0.5) / size as f32 * 2.0 - 1.0;
                        let v = (y as f32 + 0.5) / size as f32 * 2.0 - 1.0;
                        let dir = face_dir(face, u, v);
                        let c = sample_equirect(eq, dir);
                        let off = ((y * size + x) * 8) as usize;
                        for k in 0..3 {
                            let val = if eq.is_hdr {
                                (c[k].max(0.0) * scale).min(64.0)
                            } else {
                                srgb_to_linear(c[k])
                            };
                            let b = f32_to_f16(val).to_le_bytes();
                            face_slice[off + k * 2] = b[0];
                            face_slice[off + k * 2 + 1] = b[1];
                        }
                        face_slice[off + 6] = one_f16[0];
                        face_slice[off + 7] = one_f16[1];
                    }
                }
            });
        }
    });

    CubemapData { size, rgba16f }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render_engine::buffer::f16_to_f32;

    fn read_texel_f32(cube: &CubemapData, face: usize, x: u32, y: u32) -> [f32; 4] {
        let off = ((face * (cube.size * cube.size) as usize) + (y * cube.size + x) as usize) * 8;
        let read_c = |i: usize| -> f32 {
            let b = u16::from_le_bytes([cube.rgba16f[off + i * 2], cube.rgba16f[off + i * 2 + 1]]);
            f16_to_f32(b)
        };
        [read_c(0), read_c(1), read_c(2), read_c(3)]
    }

    fn flat_eq(color: [f32; 3]) -> Equirect {
        Equirect { width: 8, height: 4, data: vec![color; 32], is_hdr: false }
    }

    #[test]
    fn equirect_to_cubemap_flat_color() {
        let eq = flat_eq([0.2, 0.4, 0.6]);
        let cube = equirect_to_cubemap(&eq, 4);
        assert_eq!(cube.size, 4);
        assert_eq!(cube.rgba16f.len(), 4 * 4 * 8 * 6);
        let px = read_texel_f32(&cube, 0, 1, 1);
        assert!((px[0] - srgb_to_linear(0.2)).abs() < 1e-2, "r={}", px[0]);
        assert!((px[1] - srgb_to_linear(0.4)).abs() < 1e-2, "g={}", px[1]);
        assert!((px[2] - srgb_to_linear(0.6)).abs() < 1e-2, "b={}", px[2]);
        assert!((px[3] - 1.0).abs() < 1e-3);
    }

    #[test]
    fn equirect_to_cubemap_bright_spot_does_not_blacken_sky() {
        // HDR sky 0.5 + one sun pixel at 500× — sky stays luminous (~0.75 linear)
        // and sun retains HDR headroom rather than crushing the sky black.
        let mut eq = flat_eq([0.5, 0.5, 0.5]);
        eq.is_hdr = true;
        eq.data[0] = [500.0, 500.0, 500.0];
        let cube = equirect_to_cubemap(&eq, 4);
        let sky_px = read_texel_f32(&cube, 0, 2, 2);
        assert!(sky_px[0] > 0.5, "sky stays bright linear, not black: {}", sky_px[0]);
    }

    #[test]
    fn face_centre_samples_expected_longitude() {
        // Equirect 8×4: columns = longitude (u 0..1), rows = latitude.
        // Columns 5-7 red (+X direction, lon ~90°); the rest blue.
        let mut data = vec![[0.0, 0.0, 1.0]; 32];
        for y in 0..4 {
            for x in 5..8 {
                data[y * 8 + x] = [1.0, 0.0, 0.0];
            }
        }
        let eq = Equirect { width: 8, height: 4, data, is_hdr: false };
        let cube = equirect_to_cubemap(&eq, 8);
        // Face 0 (+X) near the centre: texel (3,3) -> red.
        let face0 = read_texel_f32(&cube, 0, 3, 3);
        assert!(face0[0] > 0.8, "+X face is red: {:?}", face0);
        // Face 4 (+Z) near the centre: texel (3,3) -> blue.
        let face4 = read_texel_f32(&cube, 4, 3, 3);
        assert!(face4[2] > 0.8, "+Z face is blue: {:?}", face4);
    }
}
