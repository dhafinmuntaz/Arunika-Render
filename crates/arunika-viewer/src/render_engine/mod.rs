//! Unified render engine foundation (Phase 1 -> Dual Engine Option C).

pub mod buffer;
pub mod fsm;
pub mod studio_pathtracer;
pub mod tiled_raster;
pub mod tiling;

use crate::post::ExportPost;
use bevy::prelude::Resource;
use std::path::{Path, PathBuf};

/// Cache of the last render result in RAM (non-destructive).
/// Filled on render completion; used in Phase 4 for live
/// preview, live Exposure/Post adjustment, and A/B Compare slider.
#[derive(Resource, Default)]
#[allow(dead_code)]
pub struct LatestRenderBuffer {
    pub hdr: Option<buffer::HdrImage>,
    pub output_path: Option<PathBuf>,
    pub engine: fsm::RenderEngineKind,
    pub tonemap: buffer::ToneMapMode,
    pub post_stack: buffer::HdrPostStack,
    pub generation: u64,
}

#[allow(dead_code)]
impl LatestRenderBuffer {
    pub fn store(&mut self, hdr: buffer::HdrImage, output: PathBuf, engine: fsm::RenderEngineKind) {
        self.store_with_meta(
            hdr,
            output,
            engine,
            buffer::ToneMapMode::AgX,
            buffer::HdrPostStack::default(),
        );
    }

    pub fn store_with_meta(
        &mut self,
        hdr: buffer::HdrImage,
        output: PathBuf,
        engine: fsm::RenderEngineKind,
        tonemap: buffer::ToneMapMode,
        post_stack: buffer::HdrPostStack,
    ) {
        self.hdr = Some(hdr);
        self.output_path = Some(output);
        self.engine = engine;
        self.tonemap = tonemap;
        self.post_stack = post_stack;
        self.generation = self.generation.wrapping_add(1);
    }

    pub fn clear(&mut self) {
        self.hdr = None;
        self.output_path = None;
    }
}

/// Smooth Interleaved Gradient Noise (IGN) dither (+/-0.5 LSB round-to-nearest)
/// on an 8-bit sRGB image, matching Bevy's GPU `screen_space_dither` without
/// visible 4x4 Bayer block patterns.
pub(crate) fn dither_bayer_4x4(img: &mut image::RgbaImage) {
    for (x, y, p) in img.enumerate_pixels_mut() {
        if p[3] == 0 {
            continue;
        }
        let n = (52.9829189f32
            * ((0.06711056f32 * x as f32 + 0.00583715f32 * y as f32).fract()))
        .fract();
        let d = (n - 0.5) * 1.15;
        for c in 0..3 {
            p[c] = (p[c] as f32 + d).round().clamp(0.0, 255.0) as u8;
        }
    }
}

/// Single-pass PNG finalization in RAM:
/// 1. Open the PNG file once.
/// 2. If `do_denoise`, run OIDN in RAM (failure = warning, original image still used).
/// 3. Capture a copy of the linear `HdrImage` (before post/watermark) for `LatestRenderBuffer`.
/// 4. If `post.any()`, run sharpen -> grade -> grain in RAM.
/// 5. If `watermark` is set, stamp text in RAM.
/// 6. Rewrite the PNG file once, atomically (only if a step changed pixels).
pub(crate) fn finalize_saved_png_in_memory(
    path: &Path,
    do_denoise: bool,
    post: &ExportPost,
    watermark: Option<(&str, f32)>,
) -> (Option<buffer::HdrImage>, Vec<String>) {
    let mut warnings = Vec::new();
    let mut img = match image::open(path) {
        Ok(i) => i.to_rgba8(),
        Err(e) => {
            if do_denoise || post.any() || watermark.is_some() {
                warnings.push(format!(
                    "Post-processing failed (cannot open {}: {e}) — original image kept",
                    path.display()
                ));
            }
            return (None, warnings);
        }
    };

    let mut modified = false;

    if do_denoise {
        match crate::denoise::denoise_rgba_srgb_in_place(&mut img) {
            Ok(()) => modified = true,
            Err(e) => warnings.push(format!("Denoise failed ({e}) — original image kept")),
        }
    }

    let cached_hdr = Some(buffer::HdrImage::from_rgba8_srgb(&img));

    if post.any() {
        img = crate::post::apply_export_post_in_memory(img, post);
        modified = true;
    }

    if let Some((text, opacity)) = watermark {
        if !text.trim().is_empty() && opacity > 0.0 {
            match crate::post::stamp_text(&mut img, text, opacity) {
                Ok(()) => modified = true,
                Err(e) => warnings.push(format!("Watermark failed ({e}) — original image kept")),
            }
        }
    }

    if modified {
        // Dither before the final save (update 42): breaks 8-bit
        // banding in smooth gradients. Runs after denoise, so the
        // denoiser cannot smooth it back into bands.
        dither_bayer_4x4(&mut img);
        let tmp = path.with_extension("finalize-tmp.png");
        if let Err(e) = img.save(&tmp) {
            warnings.push(format!(
                "Post-processing failed (cannot write {}: {e}) — original image kept",
                tmp.display()
            ));
        } else if let Err(e) = std::fs::rename(&tmp, path) {
            let _ = std::fs::remove_file(&tmp);
            warnings.push(format!(
                "Post-processing failed (cannot replace {}: {e}) — original image kept",
                path.display()
            ));
        }
    }

    (cached_hdr, warnings)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finalize_in_memory_caches_hdr_and_applies_post_and_watermark() {
        let dir = std::env::temp_dir().join("arunika-engine-phase1-test");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join(format!("final-{}.png", std::process::id()));
        let base = image::RgbaImage::from_pixel(200, 100, image::Rgba([200, 100, 50, 255]));
        base.save(&path).expect("save base png");

        let post = ExportPost {
            sharpen: Some(0.4),
            grade: Some((0.0, 1.0)),
            grain: None,
        };
        let (hdr, warnings) =
            finalize_saved_png_in_memory(&path, false, &post, Some(("Arunika", 0.8)));
        assert!(warnings.is_empty(), "no warnings allowed: {warnings:?}");
        let hdr = hdr.expect("HDR cache must be populated");
        assert_eq!((hdr.width, hdr.height), (200, 100));
        assert!(hdr.data[0][0] > hdr.data[0][2]);
        let saved = image::open(&path).expect("open saved").to_rgba8();
        let tl = saved.get_pixel(4, 4).0;
        assert_eq!(tl[0], tl[1]);
        assert_eq!(tl[1], tl[2]);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn dither_bayer_shifts_by_at_most_one_lsb_and_is_deterministic() {
        let base = image::RgbaImage::from_pixel(64, 64, image::Rgba([128, 128, 128, 255]));
        let mut a = base.clone();
        let mut b = base.clone();
        dither_bayer_4x4(&mut a);
        dither_bayer_4x4(&mut b);
        assert_eq!(a.as_raw(), b.as_raw(), "dither must be deterministic");
        let mut changed = 0usize;
        for (p0, p1) in base.pixels().zip(a.pixels()) {
            assert_eq!(p1[3], 255, "alpha untouched");
            for c in 0..3 {
                let d = (p1[c] as i32 - p0[c] as i32).abs();
                assert!(d <= 1, "dither shifts at most 1 LSB");
                if d == 1 {
                    changed += 1;
                }
            }
        }
        assert!(changed > 0, "dither must change some pixels");
    }

    #[test]
    fn finalize_noop_keeps_file_untouched_and_caches_hdr() {
        let dir = std::env::temp_dir().join("arunika-engine-phase1-test");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join(format!("noop-{}.png", std::process::id()));
        image::RgbaImage::from_pixel(16, 16, image::Rgba([80, 120, 160, 255]))
            .save(&path)
            .expect("save noop");
        let before = std::fs::read(&path).expect("read before");
        let (hdr, warnings) =
            finalize_saved_png_in_memory(&path, false, &ExportPost::default(), None);
        assert!(warnings.is_empty());
        assert!(hdr.is_some());
        assert_eq!(std::fs::read(&path).expect("read after"), before);
        let _ = std::fs::remove_file(&path);
    }
}