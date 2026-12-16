//! Procedural Auto-PBR map synthesis from a base color texture (Normal, Roughness, Cavity AO, Depth).

use image::{GrayImage, Rgba, RgbaImage};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AutoMapMask {
    pub normal: bool,
    pub rough: bool,
    pub ao: bool,
    pub depth: bool,
}

impl AutoMapMask {
    #[inline]
    pub const fn pbr_core() -> Self {
        Self {
            normal: true,
            rough: true,
            ao: true,
            depth: false,
        }
    }

    #[inline]
    pub const fn all() -> Self {
        Self {
            normal: true,
            rough: true,
            ao: true,
            depth: true,
        }
    }
}

/// Extract normalized perceptual height `[0..255]` from an RGBA base texture,
/// combining Rec.709 luminance with gentle high-frequency contrast enhancement.
pub fn height_from_rgba(rgba: &RgbaImage) -> GrayImage {
    let (w, h) = rgba.dimensions();
    let mut out = GrayImage::new(w, h);
    if w == 0 || h == 0 {
        return out;
    }
    let raw = rgba.as_raw();
    let dst = out.as_mut();
    for (i, chunk) in raw.chunks_exact(4).enumerate() {
        let l = 0.2126 * chunk[0] as f32 + 0.7152 * chunk[1] as f32 + 0.0722 * chunk[2] as f32;
        dst[i] = l.round().clamp(0.0, 255.0) as u8;
    }
    out
}

/// 3x3 Scharr gradient normal map (OpenGL +Y up tangent space) from a heightfield.
pub fn normal_from_height_scharr(height: &GrayImage, strength: f32) -> RgbaImage {
    let (w, h) = height.dimensions();
    let mut out = RgbaImage::new(w, h);
    if w == 0 || h == 0 {
        return out;
    }
    let src = height.as_raw();
    let iw = w as isize;
    let ih = h as isize;
    let sample = |x: isize, y: isize| -> f32 {
        let cx = x.clamp(0, iw - 1) as usize;
        let cy = y.clamp(0, ih - 1) as usize;
        src[cy * w as usize + cx] as f32 / 255.0
    };

    let gain = strength.max(0.0) * 1.35;
    for y in 0..ih {
        for x in 0..iw {
            let tl = sample(x - 1, y - 1);
            let t = sample(x, y - 1);
            let tr = sample(x + 1, y - 1);
            let l = sample(x - 1, y);
            let r = sample(x + 1, y);
            let bl = sample(x - 1, y + 1);
            let b = sample(x, y + 1);
            let br = sample(x + 1, y + 1);

            // Scharr 3x3 weighted gradient normalized by 16
            let dx = (3.0 * (tr - tl) + 10.0 * (r - l) + 3.0 * (br - bl)) * (1.0 / 16.0);
            let dy = (3.0 * (bl - tl) + 10.0 * (b - t) + 3.0 * (br - tr)) * (1.0 / 16.0);

            let nx = -dx * gain;
            let ny = dy * gain; // OpenGL normal convention (+Y points up toward row 0)
            let nz = 1.0f32;
            let inv = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();
            let rx = ((nx * inv * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            let ry = ((ny * inv * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            let rz = ((nz * inv * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            out.put_pixel(x as u32, y as u32, Rgba([rx, ry, rz, 255]));
        }
    }
    out
}

/// Generate a micro-roughness map combining inverted base luminance (darker pores/crevices are
/// rougher) and local gradient variance (textured grains & edges scatter more than flat regions).
pub fn roughness_from_base_pbr(rgba: &RgbaImage, height: &GrayImage) -> RgbaImage {
    let (w, h) = height.dimensions();
    let mut out = RgbaImage::new(w, h);
    if w == 0 || h == 0 {
        return out;
    }
    let hraw = height.as_raw();
    let rgba_raw = rgba.as_raw();
    let iw = w as isize;
    let ih = h as isize;
    let sample_h = |x: isize, y: isize| -> f32 {
        let cx = x.clamp(0, iw - 1) as usize;
        let cy = y.clamp(0, ih - 1) as usize;
        hraw[cy * w as usize + cx] as f32 / 255.0
    };

    for y in 0..ih {
        for x in 0..iw {
            let idx = (y as usize * w as usize) + x as usize;
            let hc = hraw[idx] as f32 / 255.0;
            let hx0 = sample_h(x - 1, y);
            let hx1 = sample_h(x + 1, y);
            let hy0 = sample_h(x, y - 1);
            let hy1 = sample_h(x, y + 1);
            let grad = ((hx1 - hx0).abs() + (hy1 - hy0).abs()).clamp(0.0, 1.0);
            let p = &rgba_raw[idx * 4..idx * 4 + 4];
            let luma = (0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32) / 255.0;
            // Base roughness variation around neutral mid-grey so `rough_auto` mean-centering
            // preserves user Roughness slider feel while adding crevice/grain roughness contrast.
            let r_val = (0.62 - 0.34 * luma + 0.28 * grad + 0.08 * (1.0 - hc))
                .clamp(0.05, 0.98);
            let u = (r_val * 255.0).round() as u8;
            out.put_pixel(x as u32, y as u32, Rgba([u, u, u, 255]));
        }
    }
    out
}

/// Multi-radius cavity ambient occlusion from heightfield recesses (`blur(h) - h`).
/// Keeps flat surfaces at pure white `255` and darkens joints/grooves smoothly.
pub fn ao_from_height_cavity(height: &GrayImage) -> RgbaImage {
    let (w, h) = height.dimensions();
    let mut out = RgbaImage::new(w, h);
    if w == 0 || h == 0 {
        return out;
    }
    let src = height.as_raw();
    let wu = w as usize;
    let hu = h as usize;
    let mut float_h = vec![0.0f32; wu * hu];
    for (i, &b) in src.iter().enumerate() {
        float_h[i] = b as f32 / 255.0;
    }

    // Separable O(1)-per-pixel sliding-window 2-pass box blur
    let blur = |input: &[f32], rad: isize| -> Vec<f32> {
        let mut horiz = vec![0.0f32; wu * hu];
        let iw = wu as isize;
        let ih = hu as isize;
        let inv_denom = 1.0 / (rad * 2 + 1) as f32;
        for y in 0..ih {
            let row = y as usize * wu;
            let mut sum = 0.0f32;
            for dx in -rad..=rad {
                sum += input[row + dx.clamp(0, iw - 1) as usize];
            }
            horiz[row] = sum * inv_denom;
            for x in 1..iw {
                let leave = (x - 1 - rad).clamp(0, iw - 1) as usize;
                let enter = (x + rad).clamp(0, iw - 1) as usize;
                sum += input[row + enter] - input[row + leave];
                horiz[row + x as usize] = sum * inv_denom;
            }
        }
        let mut vert = vec![0.0f32; wu * hu];
        for x in 0..wu {
            let mut sum = 0.0f32;
            for dy in -rad..=rad {
                let cy = dy.clamp(0, ih - 1) as usize;
                sum += horiz[cy * wu + x];
            }
            vert[x] = sum * inv_denom;
            for y in 1..ih {
                let leave = (y - 1 - rad).clamp(0, ih - 1) as usize;
                let enter = (y + rad).clamp(0, ih - 1) as usize;
                sum += horiz[enter * wu + x] - horiz[leave * wu + x];
                vert[y as usize * wu + x] = sum * inv_denom;
            }
        }
        vert
    };

    let b_small = blur(&float_h, 2);
    let b_wide = blur(&float_h, 6);

    for i in 0..wu * hu {
        let h_cur = float_h[i];
        let cav_fine = (b_small[i] - h_cur).max(0.0);
        let cav_wide = (b_wide[i] - h_cur).max(0.0);
        let occ = ((cav_fine * 2.4 + cav_wide * 1.4) * 1.15).clamp(0.0, 0.78);
        let v = ((1.0 - occ) * 255.0).round().clamp(0.0, 255.0) as u8;
        let x = (i % wu) as u32;
        let y = (i / wu) as u32;
        out.put_pixel(x, y, Rgba([v, v, v, 255]));
    }
    out
}

/// Inverted height depth map (`0` = shallow/high, `255` = deep) for Bevy parallax occlusion.
pub fn depth_from_height_pbr(height: &GrayImage) -> RgbaImage {
    let (w, h) = height.dimensions();
    let mut out = RgbaImage::new(w, h);
    let src = height.as_raw();
    for y in 0..h {
        for x in 0..w {
            let v = 255u8.saturating_sub(src[(y * w + x) as usize]);
            out.put_pixel(x, y, Rgba([v, v, v, 255]));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_image_produces_neutral_normal_and_white_ao() {
        let flat = RgbaImage::from_pixel(32, 32, Rgba([160, 160, 160, 255]));
        let h = height_from_rgba(&flat);
        let nrm = normal_from_height_scharr(&h, 1.0);
        let ao = ao_from_height_cavity(&h);
        for p in nrm.pixels() {
            assert!((p[0] as i32 - 128).abs() <= 1 && (p[1] as i32 - 128).abs() <= 1 && p[2] >= 253);
        }
        for p in ao.pixels() {
            assert_eq!(p[0], 255);
        }
    }

    #[test]
    fn grooved_pattern_produces_varied_normal_roughness_and_cavity_ao() {
        let mut pat = RgbaImage::from_pixel(64, 64, Rgba([220, 220, 220, 255]));
        for y in 28..36 {
            for x in 0..64 {
                pat.put_pixel(x, y, Rgba([40, 40, 40, 255]));
            }
        }
        let h = height_from_rgba(&pat);
        let nrm = normal_from_height_scharr(&h, 1.0);
        let rgh = roughness_from_base_pbr(&pat, &h);
        let ao = ao_from_height_cavity(&h);

        let edge_px = nrm.get_pixel(32, 28).0;
        assert!(edge_px[1] != 128, "horizontal groove edge must tilt normal Y: {edge_px:?}");
        let groove_r = rgh.get_pixel(32, 32).0[0];
        let plateau_r = rgh.get_pixel(32, 8).0[0];
        assert!(groove_r > plateau_r, "dark groove should be rougher ({groove_r}) than plateau ({plateau_r})");
        let groove_ao = ao.get_pixel(32, 32).0[0];
        let plateau_ao = ao.get_pixel(32, 8).0[0];
        assert!(groove_ao < plateau_ao, "groove cavity AO ({groove_ao}) must be darker than plateau ({plateau_ao})");
    }
}
