//! ARUNIKA runtime window & taskbar icon: dark rounded-corner badge
//! (#2D2E30) with the official 8-polygon isometric Arunika logo (rasterized
//! with 4x4 supersampling so edges are crisp on Windows taskbar and Alt+Tab).
//! Attached at runtime via `set_window_icon` / `set_taskbar_icon` in main.rs,
//! and embedded at build time into `arunika-viewer.exe` via `arunika.rc`.

/// Icon size (Windows uses 256 px as the large size and scales it down
/// cleanly for the taskbar / Alt+Tab).
pub const ICON_SIZE: u32 = 256;

/// ARUNIKA lime accent color (#ABD968).
pub const ICON_LIME: [u8; 3] = [0xAB, 0xD9, 0x68];

/// Menu background color (#2D2E30).
pub const ICON_BG: [u8; 3] = [0x2D, 0x2E, 0x30];

struct LogoPoly {
    color: [u8; 3],
    pts: &'static [(f32, f32)],
}

const LOGO_POLYS: &[LogoPoly] = &[
    LogoPoly { color: [0x44, 0x7C, 0x15], pts: &[(14.0, 26.0), (30.0, 17.0), (30.0, 84.0), (14.0, 94.0)] },
    LogoPoly { color: [0xF2, 0xF6, 0xEA], pts: &[(22.0, 56.0), (42.0, 44.0), (42.0, 76.0), (22.0, 88.0)] },
    LogoPoly { color: [0x6E, 0xB0, 0x1C], pts: &[(14.0, 26.0), (48.0, 7.0),  (56.0, 12.0), (24.0, 31.0)] },
    LogoPoly { color: [0x7E, 0xC4, 0x20], pts: &[(48.0, 7.0),  (83.0, 27.0), (68.0, 36.0), (38.0, 18.0)] },
    LogoPoly { color: [0x9A, 0xE0, 0x1D], pts: &[(14.0, 44.0), (48.0, 25.0), (56.0, 30.0), (24.0, 49.0)] },
    LogoPoly { color: [0xA6, 0xE6, 0x1E], pts: &[(48.0, 25.0), (83.0, 45.0), (68.0, 54.0), (38.0, 36.0)] },
    LogoPoly { color: [0x96, 0xDC, 0x1B], pts: &[(68.0, 36.0), (83.0, 45.0), (48.0, 65.0), (34.0, 56.0)] },
    LogoPoly { color: [0xB0, 0xEB, 0x1E], pts: &[(37.0, 58.0), (54.0, 58.0), (84.0, 85.0), (64.0, 85.0)] },
];

fn point_in_poly(px: f32, py: f32, pts: &[(f32, f32)]) -> bool {
    let mut inside = false;
    let n = pts.len();
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = pts[i];
        let (xj, yj) = pts[j];
        let intersect = ((yi > py) != (yj > py))
            && (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// RGBA raster of the icon at `size`×`size`: dark rounded-corner background
/// (radius 1/5 of the side, transparent outside the radius) + the official
/// 8-polygon isometric Arunika emblem rendered with 4×4 supersampling.
pub fn arunika_icon_rgba(size: u32) -> Result<Vec<u8>, String> {
    if size == 0 {
        return Err("icon size must be > 0".to_string());
    }
    let mut img = image::RgbaImage::new(size, size);
    let radius = size as f32 / 5.0;
    let s = size as f32;
    let pad = s * 0.13;
    let scale = (s - 2.0 * pad) / 100.0;
    const SUB: usize = 4;
    let inv_sub = 1.0 / SUB as f32;
    let total_samples = (SUB * SUB) as f32;

    for y in 0..size {
        for x in 0..size {
            let fx_mid = x as f32 + 0.5;
            let fy_mid = y as f32 + 0.5;
            let cx = fx_mid.clamp(radius, s - radius);
            let cy = fy_mid.clamp(radius, s - radius);
            let d = ((fx_mid - cx).powi(2) + (fy_mid - cy).powi(2)).sqrt();
            if d > radius {
                continue;
            }
            let mut r_acc = 0.0f32;
            let mut g_acc = 0.0f32;
            let mut b_acc = 0.0f32;
            for sy in 0..SUB {
                for sx in 0..SUB {
                    let fx = x as f32 + (sx as f32 + 0.5) * inv_sub;
                    let fy = y as f32 + (sy as f32 + 0.5) * inv_sub;
                    let lx = (fx - pad) / scale;
                    let ly = (fy - pad) / scale;
                    let mut col = ICON_BG;
                    for poly in LOGO_POLYS {
                        if point_in_poly(lx, ly, poly.pts) {
                            col = poly.color;
                        }
                    }
                    r_acc += col[0] as f32;
                    g_acc += col[1] as f32;
                    b_acc += col[2] as f32;
                }
            }
            img.put_pixel(
                x,
                y,
                image::Rgba([
                    (r_acc / total_samples).round() as u8,
                    (g_acc / total_samples).round() as u8,
                    (b_acc / total_samples).round() as u8,
                    255,
                ]),
            );
        }
    }
    Ok(img.into_raw())
}

/// `winit::window::Icon` from the raster above. None on failure —
/// the window still runs without an icon (the error is logged, not a panic).
pub fn arunika_window_icon() -> Option<winit::window::Icon> {
    match arunika_icon_rgba(ICON_SIZE) {
        Ok(rgba) => match winit::window::Icon::from_rgba(rgba, ICON_SIZE, ICON_SIZE) {
            Ok(icon) => Some(icon),
            Err(e) => {
                bevy::log::warn!("Arunika window icon failed: {e}");
                None
            }
        },
        Err(e) => {
            bevy::log::warn!("Arunika window icon failed: {e}");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn icon_rgba_shape_and_colors() {
        // Update 29 item 4: 256×256 raster, transparent corners,
        // dark center, with lime ("A") pixels.
        let rgba = arunika_icon_rgba(ICON_SIZE).expect("icon rasterizes");
        assert_eq!(rgba.len(), (ICON_SIZE * ICON_SIZE * 4) as usize);
        let px = |x: u32, y: u32| -> [u8; 4] {
            let i = ((y * ICON_SIZE + x) * 4) as usize;
            [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
        };
        // Corner (0,0) is outside the radius -> transparent.
        assert_eq!(px(0, 0)[3], 0, "transparent corner");
        assert_eq!(px(ICON_SIZE - 1, 0)[3], 0, "transparent right corner");
        // Top edge center (center top) = opaque dark background.
        let top_mid = px(ICON_SIZE / 2, 0);
        assert_eq!(top_mid, [ICON_BG[0], ICON_BG[1], ICON_BG[2], 255], "dark background");
        // Lime ("A") pixels: ab_glyph coverage is rarely exactly 1.0
        // (fractional positions), so count near-lime pixels instead of
        // exact matches — must be thousands of px, not a full background.
        let lime_count = rgba
            .chunks_exact(4)
            .filter(|p| p[0] > 150 && p[1] > 200 && p[2] < 150 && p[3] == 255)
            .count();
        assert!(
            lime_count > 1000,
            "lime letter A must be visible, only {lime_count} px"
        );
        assert!(
            lime_count < (ICON_SIZE * ICON_SIZE) as usize / 2,
            "A must not cover half the icon: {lime_count} px"
        );
    }

    #[test]
    fn icon_size_zero_is_error() {
        assert!(arunika_icon_rgba(0).is_err(), "size 0 rejected");
    }

    #[test]
    fn window_icon_builds() {
        // `Icon::from_rgba` accepts a 256×256 raster.
        assert!(arunika_window_icon().is_some(), "winit Icon created");
    }
}
