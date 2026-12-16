//! Export-time post-processing on the saved PNG (update 23).
//!
//! Unlike the live Bevy effects (Vignette / Chromatic Aberration /
//! Lens Distortion / DOF — components on the camera), these run on
//! the file AFTER it is saved, in the same hook as the OIDN denoise
//! (`denoise.rs`): sharpen -> grade (saturation + contrast) ->
//! grain. Photo + panorama only, never video (192 frames x post
//! would be far too slow — same reason as denoise).
//!
//! PNG only: EXR keeps its linear float data untouched (denoise and
//! post would clip it to 8-bit). The caller checks the extension.
//!
//! Failure NEVER destroys the render: the file is only replaced
//! after the whole pipeline succeeds (temp file + rename, same
//! pattern as `denoise_png`).
//!
//! All steps are pure functions on `image::RgbaImage` so they can
//! be unit-tested without a GPU. Grain is deterministic per image
//! size (seeded xorshift) so a batch re-render gives the same grain.

use std::path::Path;

/// Which export-time steps are on, with their amounts. `None` =
/// that step is off (the UI toggle).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ExportPost {
    /// Sharpen amount 0..1 -> unsharpen sigma 0.5..2.0.
    pub sharpen: Option<f32>,
    /// Saturation multiplier (1.0 = unchanged), contrast multiplier
    /// (1.0 = unchanged). `None` = grade off entirely.
    pub grade: Option<(f32, f32)>,
    /// Grain amount 0..1 (standard deviation as a fraction of full
    /// scale, ~0.05 = subtle).
    pub grain: Option<f32>,
}

impl ExportPost {
    /// True when at least one step is enabled.
    pub(crate) fn any(&self) -> bool {
        self.sharpen.is_some() || self.grade.is_some() || self.grain.is_some()
    }
}

/// Apply all export-time steps (sharpen -> grade -> grain)
/// directly in memory (Phase 1 `render_engine`).
pub(crate) fn apply_export_post_in_memory(
    mut img: image::RgbaImage,
    post: &ExportPost,
) -> image::RgbaImage {
    if let Some(amount) = post.sharpen {
        img = sharpen_image(img, amount);
    }
    if let Some((saturation, contrast)) = post.grade {
        grade_image(&mut img, saturation, contrast);
    }
    if let Some(amount) = post.grain {
        add_grain(&mut img, amount);
    }
    img
}

/// Apply the enabled steps to the PNG at `path`, in place.
/// Returns Err with a message on failure — the original file is
/// left untouched in that case.
pub(crate) fn apply_export_post(path: &Path, post: &ExportPost) -> Result<(), String> {
    let img = image::open(path)
        .map_err(|e| format!("cannot open {}: {e}", path.display()))?
        .to_rgba8();
    let img = apply_export_post_in_memory(img, post);
    // Temp file + rename: a crash mid-write never destroys the render.
    let tmp = path.with_extension("post-tmp.png");
    img.save(&tmp)
        .map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path)
        .map_err(|e| format!("cannot replace {}: {e}", path.display()))?;
    Ok(())
}

/// Fixed-sigma (0.8 px) RGB unsharp mask with threshold 5.
/// `amount` (0..1) scales the overshoot strength smoothly without widening the
/// halo radius, alpha stays untouched, and |diff| < 5 skips ±2 denoiser speckle.
pub(crate) fn sharpen_image(img: image::RgbaImage, amount: f32) -> image::RgbaImage {
    let strength = amount.clamp(0.0, 1.0);
    if strength <= 0.0 || img.width() == 0 || img.height() == 0 {
        return img;
    }
    const SIGMA: f32 = 0.8;
    const RADIUS: i32 = 3;
    const THRESHOLD: f32 = 5.0;
    let gain = 1.5 * strength;

    let mut weights = [0.0f32; 7];
    let mut sum_w = 0.0f32;
    for (idx, w) in weights.iter_mut().enumerate() {
        let d = idx as i32 - RADIUS;
        let val = (-(d * d) as f32 / (2.0 * SIGMA * SIGMA)).exp();
        *w = val;
        sum_w += val;
    }
    for w in &mut weights {
        *w /= sum_w;
    }

    let w = img.width() as i32;
    let h = img.height() as i32;
    let n_px = (w as usize) * (h as usize);
    let mut horiz = vec![[0.0f32; 3]; n_px];

    for y in 0..h {
        let row_off = (y as usize) * (w as usize);
        for x in 0..w {
            let mut acc = [0.0f32; 3];
            for (k, &wt) in weights.iter().enumerate() {
                let sx = (x + k as i32 - RADIUS).clamp(0, w - 1) as u32;
                let p = img.get_pixel(sx, y as u32).0;
                acc[0] += p[0] as f32 * wt;
                acc[1] += p[1] as f32 * wt;
                acc[2] += p[2] as f32 * wt;
            }
            horiz[row_off + x as usize] = acc;
        }
    }

    let mut out = img.clone();
    for y in 0..h {
        for x in 0..w {
            let orig = img.get_pixel(x as u32, y as u32).0;
            if orig[3] == 0 {
                continue;
            }
            let mut blur = [0.0f32; 3];
            for (k, &wt) in weights.iter().enumerate() {
                let sy = (y + k as i32 - RADIUS).clamp(0, h - 1) as usize;
                let hpx = horiz[sy * (w as usize) + x as usize];
                blur[0] += hpx[0] * wt;
                blur[1] += hpx[1] * wt;
                blur[2] += hpx[2] * wt;
            }
            let mut dst = orig;
            for c in 0..3 {
                let o = orig[c] as f32;
                let diff = o - blur[c];
                if diff.abs() >= THRESHOLD {
                    dst[c] = (o + gain * diff).round().clamp(0.0, 255.0) as u8;
                }
            }
            out.put_pixel(x as u32, y as u32, image::Rgba(dst));
        }
    }
    out
}

/// Grade in place: saturation (Rec. 709 luma mix, 1.0 = unchanged,
/// 0.0 = grayscale) then contrast around the midpoint (1.0 =
/// unchanged).
pub(crate) fn grade_image(img: &mut image::RgbaImage, saturation: f32, contrast: f32) {
    if (saturation - 1.0).abs() < f32::EPSILON && (contrast - 1.0).abs() < f32::EPSILON {
        return;
    }
    for p in img.pixels_mut() {
        let mut rgb = [p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0];
        if (saturation - 1.0).abs() >= f32::EPSILON {
            let luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
            for v in rgb.iter_mut() {
                *v = luma + (*v - luma) * saturation;
            }
        }
        if (contrast - 1.0).abs() >= f32::EPSILON {
            for v in rgb.iter_mut() {
                *v = (*v - 0.5) * contrast + 0.5;
            }
        }
        p[0] = (rgb[0].clamp(0.0, 1.0) * 255.0) as u8;
        p[1] = (rgb[1].clamp(0.0, 1.0) * 255.0) as u8;
        p[2] = (rgb[2].clamp(0.0, 1.0) * 255.0) as u8;
    }
}

/// Add monochrome luminance film grain in place with midtone attenuation.
/// Alpha = 0 pixels and alpha channel values are preserved untouched.
pub(crate) fn add_grain(img: &mut image::RgbaImage, amount: f32) {
    if amount <= 0.0 {
        return;
    }
    let (w, h) = img.dimensions();
    let mut state = 0x9E3779B97F4A7C15u64 ^ ((w as u64) << 32 | h as u64);
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let scale = amount.clamp(0.0, 1.0) as f64 * 255.0 * 1.5;
    for p in img.pixels_mut() {
        let u = next();
        let v = next();
        if p[3] == 0 {
            continue;
        }
        let luma = (0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64) / 255.0;
        let midtone = 0.15 + 0.85 * (4.0 * luma * (1.0 - luma)).clamp(0.0, 1.0);
        let delta = (u + v - 1.0) * scale * midtone;
        for c in 0..3 {
            p[c] = (p[c] as f64 + delta).round().clamp(0.0, 255.0) as u8;
        }
    }
}

/// Text watermark (update 24): a text stamp at the bottom-right corner
/// of the PNG — photo + panorama, not EXR (float) / video. White text
/// with a thin black shadow so it stays readable on light and dark
/// backgrounds. Font size = image width / 40 (min 24 px), margin
/// 3% of the image width. Same temp-file + rename pattern as
/// `apply_export_post` — a failure never destroys the render.
pub(crate) fn apply_watermark(path: &Path, text: &str, opacity: f32) -> Result<(), String> {
    if text.trim().is_empty() || opacity <= 0.0 {
        return Ok(());
    }
    let mut img = image::open(path)
        .map_err(|e| format!("cannot open {}: {e}", path.display()))?
        .to_rgba8();
    stamp_text(&mut img, text, opacity)?;
    let tmp = path.with_extension("wm-tmp.png");
    img.save(&tmp)
        .map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path)
        .map_err(|e| format!("cannot replace {}: {e}", path.display()))?;
    Ok(())
}

/// Watermark font — InstrumentSans from the viewer assets (also used
/// for the UI). `include_bytes!` so the build does not depend on
/// asset files at runtime.
const WATERMARK_FONT: &[u8] = include_bytes!("../assets/fonts/InstrumentSans.ttf");

/// Stamp `text` at the bottom-right corner of `img` (white text + black shadow
/// offset by 2 px). Glyphs are rasterized directly with ab_glyph —
/// without imageproc (that crate is not cached on this VM).
pub(crate) fn stamp_text(img: &mut image::RgbaImage, text: &str, opacity: f32) -> Result<(), String> {
    use ab_glyph::{Font, FontRef, PxScale};
    let (w, h) = img.dimensions();
    let font = FontRef::try_from_slice(WATERMARK_FONT)
        .map_err(|e| format!("watermark font failed to load: {e}"))?;
    let px = (w as f32 / 40.0).max(24.0);
    let scale = PxScale::from(px);
    let margin = (w as f32 * 0.03).max(4.0);
    // Manual layout (ab_glyph 0.2 has no `Font::layout`):
    // caret advances per advance + kerning, glyphs positioned at
    // baseline y = 0 — their outlines extend upward (negative y).
    // Collect the outlines first to measure the total width, then
    // shift everything to the bottom-right corner.
    let units_per_em = font
        .units_per_em()
        .ok_or_else(|| "watermark font has no units_per_em".to_string())?;
    let factor = px / units_per_em;
    let mut caret = 0.0f32;
    let mut last_id = None;
    let mut glyphs: Vec<ab_glyph::OutlinedGlyph> = Vec::new();
    for c in text.chars() {
        let id = font.glyph_id(c);
        if let Some(last) = last_id {
            caret += font.kern_unscaled(last, id) * factor;
        }
        let glyph = ab_glyph::Glyph {
            id,
            scale,
            position: ab_glyph::point(caret, 0.0),
        };
        if let Some(outlined) = font.outline_glyph(glyph) {
            glyphs.push(outlined);
        }
        caret += font.h_advance_unscaled(id) * factor;
        last_id = Some(id);
    }
    if glyphs.is_empty() {
        return Ok(());
    }
    let mut max_x = f32::MIN;
    let mut max_y = f32::MIN;
    for g in &glyphs {
        let b = g.px_bounds();
        max_x = max_x.max(b.max.x);
        max_y = max_y.max(b.max.y);
    }
    let dx = w as f32 - margin - max_x;
    let dy = h as f32 - margin - max_y;
    // Shadow first (black, half opacity), then white text.
    draw_glyphs(img, &glyphs, dx + 2.0, dy + 2.0, [0, 0, 0], opacity * 0.5);
    draw_glyphs(img, &glyphs, dx, dy, [255, 255, 255], opacity);
    Ok(())
}

/// Draw each glyph with src-over blending. The (x, y) from `draw` are
/// relative to the top-left corner of the glyph bounding box.
fn draw_glyphs(
    img: &mut image::RgbaImage,
    glyphs: &[ab_glyph::OutlinedGlyph],
    dx: f32,
    dy: f32,
    color: [u8; 3],
    alpha: f32,
) {
    for g in glyphs {
        let bounds = g.px_bounds();
        g.draw(|x, y, coverage| {
            let px = bounds.min.x as i32 + x as i32 + dx as i32;
            let py = bounds.min.y as i32 + y as i32 + dy as i32;
            blend_pixel(img, px, py, color, coverage * alpha);
        });
    }
}

/// Src-over for a single pixel: the color overwrites the old RGB, and alpha rises too.
fn blend_pixel(img: &mut image::RgbaImage, x: i32, y: i32, color: [u8; 3], alpha: f32) {
    if alpha <= 0.0 || x < 0 || y < 0 || x as u32 >= img.width() || y as u32 >= img.height() {
        return;
    }
    let p = img.get_pixel_mut(x as u32, y as u32);
    let a = alpha.clamp(0.0, 1.0);
    for c in 0..3 {
        p[c] = (color[c] as f32 * a + p[c] as f32 * (1.0 - a)) as u8;
    }
    let dst_a = p[3] as f32 / 255.0;
    p[3] = ((a + dst_a * (1.0 - a)).clamp(0.0, 1.0) * 255.0) as u8;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(w: u32, h: u32, px: [u8; 4]) -> image::RgbaImage {
        image::RgbaImage::from_pixel(w, h, image::Rgba(px))
    }

    #[test]
    fn sharpen_flat_image_is_unchanged() {
        let img = flat(16, 16, [128, 128, 128, 255]);
        let out = sharpen_image(img, 1.0);
        assert!(out.pixels().all(|p| p.0 == [128, 128, 128, 255]));
    }

    #[test]
    fn sharpen_threshold_skips_small_speckle_but_keeps_edges() {
        // Update 42: unsharp with threshold 0 sharpened every pixel,
        // including denoiser residue (speckle of a few levels). With
        // threshold 5, deviations of a few levels are skipped while
        // real edges (tens of levels) are still sharpened.
        let mut img = flat(32, 32, [128, 128, 128, 255]);
        for (x, y, p) in img.enumerate_pixels_mut() {
            // Deterministic speckle +/-2 (same Xorshift family as the
            // noise tests in main.rs). Worst-case |pixel - blur| stays
            // below 5, so nothing may change.
            let mut s = x
                .wrapping_mul(374_761_393)
                .wrapping_add(y.wrapping_mul(668_265_263))
                ^ 0x5bf0_3635;
            s ^= s >> 13;
            s ^= s << 17;
            s ^= s >> 5;
            let n = (s % 5) as i32 - 2;
            let v = (128 + n).clamp(0, 255) as u8;
            *p = image::Rgba([v, v, v, 255]);
        }
        let out = sharpen_image(img.clone(), 0.7);
        assert_eq!(out, img, "speckle +/-2 must survive sharpening untouched");
        // A real step edge (100 -> 200, no saturation) still sharpens.
        let mut edge = flat(32, 32, [100, 100, 100, 255]);
        for (x, _y, p) in edge.enumerate_pixels_mut() {
            if x >= 16 {
                *p = image::Rgba([200, 200, 200, 255]);
            }
        }
        let out_edge = sharpen_image(edge.clone(), 0.7);
        assert_ne!(out_edge, edge, "a real step edge must still sharpen");
    }

    #[test]
    fn grade_identity_is_unchanged() {
        let mut img = flat(8, 8, [200, 100, 50, 255]);
        grade_image(&mut img, 1.0, 1.0);
        assert!(img.pixels().all(|p| p.0 == [200, 100, 50, 255]));
    }

    #[test]
    fn grade_saturation_zero_grayscales() {
        let mut img = flat(4, 4, [200, 100, 50, 255]);
        grade_image(&mut img, 0.0, 1.0);
        // Rec. 709 luma of (200, 100, 50) = 0.2126*200 + 0.7152*100
        // + 0.0722*50 = 117.65 -> 117 after truncation.
        assert!(img.pixels().all(|p| p[0] == p[1] && p[1] == p[2]));
        assert_eq!(img.get_pixel(0, 0)[0], 117);
    }

    #[test]
    fn grade_contrast_zero_is_mid_grey() {
        let mut img = flat(4, 4, [200, 100, 50, 255]);
        grade_image(&mut img, 1.0, 0.0);
        assert!(img.pixels().all(|p| p.0 == [127, 127, 127, 255]));
    }

    #[test]
    fn grain_is_deterministic_and_changes_pixels() {
        let mut a = flat(16, 16, [128, 128, 128, 255]);
        let mut b = a.clone();
        add_grain(&mut a, 0.1);
        add_grain(&mut b, 0.1);
        assert_eq!(a, b, "same size + amount must give the same grain");
        assert_ne!(a, flat(16, 16, [128, 128, 128, 255]));
        assert!(a.pixels().all(|p| p[3] == 255), "alpha untouched");
    }

    #[test]
    fn grain_zero_is_unchanged() {
        let mut img = flat(8, 8, [128, 128, 128, 255]);
        add_grain(&mut img, 0.0);
        assert!(img.pixels().all(|p| p.0 == [128, 128, 128, 255]));
    }

    #[test]
    fn apply_export_post_round_trips_png() {
        let dir = std::env::temp_dir().join("arunika-post-test");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("grade.png");
        flat(8, 8, [200, 100, 50, 255]).save(&path).unwrap();
        let post = ExportPost {
            sharpen: Some(0.5),
            grade: Some((0.0, 1.0)),
            grain: Some(0.05),
        };
        assert!(apply_export_post(&path, &post).is_ok());
        let back = image::open(&path).unwrap().to_rgba8();
        assert_eq!(back.dimensions(), (8, 8));
        // Saturation 0 -> grayscale. Grain is zero-mean noise
        // (std ~8 levels at 0.05), so per-pixel channels can spread
        // by ~16 — assert on the CHANNEL MEANS instead: they must
        // stay equal and near the luma value 117. A loose per-pixel
        // bound (<= 40, vs the original spread of 150) still catches
        // a grade that did not grayscale at all.
        let n = (back.width() * back.height()) as f32;
        let mut mean = [0.0f32; 3];
        for p in back.pixels() {
            for c in 0..3 {
                mean[c] += p[c] as f32 / n;
            }
        }
        for c in 0..3 {
            assert!(
                (mean[c] - 117.0).abs() <= 6.0,
                "channel {c} mean should stay near luma 117: {mean:?}"
            );
        }
        for p in back.pixels() {
            let spread = p[0].abs_diff(p[1]).max(p[1].abs_diff(p[2]));
            assert!(spread <= 40, "near-grayscale after grade 0: {p:?}");
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn apply_export_post_missing_file_fails() {
        let post = ExportPost {
            sharpen: Some(0.5),
            grade: None,
            grain: None,
        };
        assert!(apply_export_post(
            Path::new("/tmp/arunika-post-missing-12345.png"),
            &post
        )
        .is_err());
    }

    #[test]
    fn watermark_changes_bottom_right_pixels() {
        let dir = std::env::temp_dir().join("arunika-post-test");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("wm.png");
        // Dark background so the white text is clearly visible.
        flat(200, 100, [20, 20, 20, 255]).save(&path).unwrap();
        assert!(apply_watermark(&path, "Test", 0.8).is_ok());
        let back = image::open(&path).unwrap().to_rgba8();
        assert_eq!(back.dimensions(), (200, 100));
        // Text at the bottom-right corner: some pixels in that block
        // must be much brighter than the background value of 20.
        let mut bright = 0u32;
        for y in 70..100 {
            for x in 140..200 {
                if back.get_pixel(x, y)[0] > 100 {
                    bright += 1;
                }
            }
        }
        assert!(bright > 20, "watermark should brighten bottom-right pixels, got {bright}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn watermark_empty_text_leaves_file_unchanged() {
        let dir = std::env::temp_dir().join("arunika-post-test");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("wm-empty.png");
        flat(64, 64, [20, 20, 20, 255]).save(&path).unwrap();
        let before = std::fs::read(&path).unwrap();
        assert!(apply_watermark(&path, "   ", 0.8).is_ok());
        assert_eq!(std::fs::read(&path).unwrap(), before);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn watermark_opacity_zero_leaves_file_unchanged() {
        let dir = std::env::temp_dir().join("arunika-post-test");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("wm-zero.png");
        flat(64, 64, [20, 20, 20, 255]).save(&path).unwrap();
        let before = std::fs::read(&path).unwrap();
        assert!(apply_watermark(&path, "Test", 0.0).is_ok());
        assert_eq!(std::fs::read(&path).unwrap(), before);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn watermark_missing_file_fails() {
        assert!(apply_watermark(Path::new("/tmp/arunika-wm-missing-12345.png"), "Test", 0.8).is_err());
    }

    #[test]
    fn grain_is_monochrome_and_preserves_alpha() {
        let mut mid = flat(32, 32, [128, 128, 128, 255]);
        // Top-left transparent cutout, bottom-left semi-transparent.
        for x in 0..16 {
            mid.put_pixel(x, 0, image::Rgba([128, 128, 128, 0]));
            mid.put_pixel(x, 1, image::Rgba([128, 128, 128, 90]));
        }
        add_grain(&mut mid, 0.08);
        assert!(mid.pixels().all(|p| p[0] == p[1] && p[1] == p[2]), "grain must stay monochrome");
        for x in 0..16 {
            assert_eq!(mid.get_pixel(x, 0).0, [128, 128, 128, 0]);
            assert_eq!(mid.get_pixel(x, 1)[3], 90);
        }
        let mut dark = flat(32, 32, [12, 12, 12, 255]);
        add_grain(&mut dark, 0.08);
        let mid_dev: i32 = mid.pixels().filter(|p| p[3] == 255).map(|p| (p[0] as i32 - 128).abs()).sum();
        let dark_dev: i32 = dark.pixels().map(|p| (p[0] as i32 - 12).abs()).sum();
        assert!(mid_dev > dark_dev, "midtones ({mid_dev}) should receive stronger grain than deep shadows ({dark_dev})");
    }

    #[test]
    fn sharpen_fixed_sigma_preserves_alpha_and_scales_with_amount() {
        let mut img = flat(16, 8, [60, 60, 60, 140]);
        for y in 0..8 {
            for x in 8..16 {
                img.put_pixel(x, y, image::Rgba([180, 180, 180, 210]));
            }
        }
        img.put_pixel(7, 0, image::Rgba([60, 60, 60, 0]));
        let low = sharpen_image(img.clone(), 0.25);
        let high = sharpen_image(img.clone(), 1.0);
        for (px_in, px_out) in img.pixels().zip(high.pixels()) {
            assert_eq!(px_in[3], px_out[3], "alpha must remain unchanged");
        }
        assert_eq!(high.get_pixel(7, 0).0, [60, 60, 60, 0], "transparent cutout must remain unchanged");
        // High strength increases step overshoot at boundary x=8 relative to low strength.
        assert!(high.get_pixel(8, 4)[0] > low.get_pixel(8, 4)[0]);
    }
}
