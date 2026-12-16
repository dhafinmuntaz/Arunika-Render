//! Denoise render output with Intel OpenImageDenoise (update 22).
//!
//! Post-process on a saved PNG: read RGBA8 -> f32
//! sRGB -> OIDN `RT` filter -> u8 -> write back to the
//! same file (original alpha preserved). Used for photos + panoramas
//! (not video: 192 frames × denoise is too slow).
//!
//! Failure NEVER destroys the render: the original file is only replaced
//! after denoise succeeds (write a temporary file + rename). If
//! OIDN is unavailable / fails, the caller keeps the original file and
//! shows a toast.
//!
//! The `denoise` feature (on by default) uses the `oidn` crate with
//! the `bundled` feature — the official OIDN binary package is downloaded once at
//! first build (needs internet), then cached in the crate folder
//! (see `vendor/oidn` — the crate is vendored because .crate 2.5.1
//! is missing the `oidn_hashes/` folder). Without this feature `denoise_png`
//! returns Err and the render is still saved without denoise
//! (build with `--no-default-features` if the OIDN download cannot
//! be done).

use std::path::Path;
#[cfg(feature = "denoise")]
use std::sync::{Mutex, OnceLock};

#[cfg(feature = "denoise")]
static CACHED_OIDN_DEVICE: OnceLock<Mutex<Result<oidn::Device, String>>> = OnceLock::new();

#[cfg(feature = "denoise")]
fn with_cached_device<F, R>(f: F) -> Result<R, String>
where
    F: FnOnce(&oidn::Device) -> Result<R, String>,
{
    let cell = CACHED_OIDN_DEVICE.get_or_init(|| {
        Mutex::new(
            oidn::Device::new()
                .or_else(|_| oidn::Device::cpu())
                .map_err(|e| format!("OIDN device: {e:?}")),
        )
    });
    let guard = cell
        .lock()
        .map_err(|_| "OIDN device lock poisoned".to_string())?;
    match &*guard {
        Ok(device) => f(device),
        Err(e) => Err(e.clone()),
    }
}

#[cfg(feature = "denoise")]
#[allow(dead_code)]
pub(crate) fn is_oidn_device_cached() -> bool {
    CACHED_OIDN_DEVICE.get().is_some()
}

/// Denoise an sRGB `RgbaImage` directly in memory (alpha preserved).
#[cfg(feature = "denoise")]
pub(crate) fn denoise_rgba_srgb_in_place(img: &mut image::RgbaImage) -> Result<(), String> {
    let (w, h) = img.dimensions();
    let mut input = vec![0.0f32; (3 * w * h) as usize];
    for (i, p) in img.pixels().enumerate() {
        input[3 * i] = p[0] as f32 / 255.0;
        input[3 * i + 1] = p[1] as f32 / 255.0;
        input[3 * i + 2] = p[2] as f32 / 255.0;
    }
    let mut output = vec![0.0f32; input.len()];
    with_cached_device(|device| {
        let mut filter =
            oidn::RayTracing::try_new(device).map_err(|e| format!("OIDN filter: {e:?}"))?;
        filter
            .srgb(true)
            .image_dimensions(w as usize, h as usize);
        filter
            .filter(&input, &mut output)
            .map_err(|e| format!("OIDN denoise: {e:?}"))
    })?;
    for (i, p) in img.pixels_mut().enumerate() {
        p[0] = (output[3 * i] * 255.0).clamp(0.0, 255.0) as u8;
        p[1] = (output[3 * i + 1] * 255.0).clamp(0.0, 255.0) as u8;
        p[2] = (output[3 * i + 2] * 255.0).clamp(0.0, 255.0) as u8;
    }
    Ok(())
}

#[cfg(not(feature = "denoise"))]
pub(crate) fn denoise_rgba_srgb_in_place(_img: &mut image::RgbaImage) -> Result<(), String> {
    Err("Denoise needs the OIDN build (rebuild with the default features)".to_string())
}

/// Denoise a linear HDR RGB f32 buffer in memory (used in Phase 2/3).
#[cfg(feature = "denoise")]
#[allow(dead_code)]
pub(crate) fn denoise_hdr_rgb(rgb: &[f32], width: usize, height: usize) -> Result<Vec<f32>, String> {
    denoise_hdr_rgb_with_aux(rgb, None, None, width, height)
}

/// Denoise a linear HDR RGB f32 buffer with optional linear Albedo `[0, 1]` and
/// world-space Normal `[-1, 1]` auxiliary AOVs (High quality with aux prefiltering).
#[cfg(feature = "denoise")]
#[allow(dead_code)]
pub(crate) fn denoise_hdr_rgb_with_aux(
    rgb: &[f32],
    albedo: Option<&[f32]>,
    normal: Option<&[f32]>,
    width: usize,
    height: usize,
) -> Result<Vec<f32>, String> {
    denoise_hdr_rgb_with_aux_quality(rgb, albedo, normal, width, height, true)
}

/// Denoise a linear HDR RGB f32 buffer with optional Albedo `[0, 1]` and
/// world-space Normal `[-1, 1]` AOVs using OIDN auxiliary prefiltering + `High` or `Balanced` quality.
#[cfg(feature = "denoise")]
#[allow(dead_code)]
pub(crate) fn denoise_hdr_rgb_with_aux_quality(
    rgb: &[f32],
    albedo: Option<&[f32]>,
    normal: Option<&[f32]>,
    width: usize,
    height: usize,
    high_quality: bool,
) -> Result<Vec<f32>, String> {
    if width == 0 || height == 0 || rgb.len() != width * height * 3 {
        return Err("HDR RGB buffer size mismatch".to_string());
    }
    let mut output = vec![0.0f32; rgb.len()];
    with_cached_device(|device| {
        let mut filter =
            oidn::RayTracing::try_new(device).map_err(|e| format!("OIDN filter: {e:?}"))?;
        filter.filter_quality(if high_quality {
            oidn::Quality::High
        } else {
            oidn::Quality::Balanced
        });
        // CRITICAL: set hdr & image_dimensions BEFORE attaching aux buffers, as
        // `image_dimensions` unsets albedo/normal in vendored `oidn` when called later.
        filter.hdr(true).image_dimensions(width, height);
        let alb = albedo.filter(|a| a.len() == rgb.len());
        let nrm = normal.filter(|n| n.len() == rgb.len());
        match (alb, nrm) {
            (Some(a), Some(n)) => {
                let mut alb_buf = device
                    .create_buffer(a)
                    .map_err(|e| format!("OIDN albedo buffer: {e:?}"))?;
                let mut nrm_buf = device
                    .create_buffer(n)
                    .map_err(|e| format!("OIDN normal buffer: {e:?}"))?;
                let pre_ok = oidn::RayTracing::prefilter_aux_in_place(
                    device,
                    oidn::AuxFilterKind::Albedo,
                    &mut alb_buf,
                    width,
                    height,
                )
                .is_ok()
                    && oidn::RayTracing::prefilter_aux_in_place(
                        device,
                        oidn::AuxFilterKind::Normal,
                        &mut nrm_buf,
                        width,
                        height,
                    )
                    .is_ok();
                if !pre_ok {
                    // Restore raw noisy aux buffers cleanly if prefilter was unsupported
                    alb_buf = device
                        .create_buffer(a)
                        .map_err(|e| format!("OIDN albedo buffer: {e:?}"))?;
                    nrm_buf = device
                        .create_buffer(n)
                        .map_err(|e| format!("OIDN normal buffer: {e:?}"))?;
                }
                filter
                    .albedo_normal_buffer(alb_buf, nrm_buf)
                    .map_err(|e| format!("OIDN aux buffers: {e:?}"))?;
                filter.clean_aux(pre_ok);
            }
            (Some(a), None) => {
                let mut alb_buf = device
                    .create_buffer(a)
                    .map_err(|e| format!("OIDN albedo buffer: {e:?}"))?;
                let pre_ok = oidn::RayTracing::prefilter_aux_in_place(
                    device,
                    oidn::AuxFilterKind::Albedo,
                    &mut alb_buf,
                    width,
                    height,
                )
                .is_ok();
                if !pre_ok {
                    alb_buf = device
                        .create_buffer(a)
                        .map_err(|e| format!("OIDN albedo buffer: {e:?}"))?;
                }
                filter
                    .albedo_buffer(alb_buf)
                    .map_err(|e| format!("OIDN albedo buffer: {e:?}"))?;
                filter.clean_aux(pre_ok);
            }
            (None, _) => {}
        }
        filter
            .filter(rgb, &mut output)
            .map_err(|e| format!("OIDN HDR denoise: {e:?}"))
    })?;
    Ok(output)
}

#[cfg(not(feature = "denoise"))]
#[allow(dead_code)]
pub(crate) fn denoise_hdr_rgb(
    _rgb: &[f32],
    _width: usize,
    _height: usize,
) -> Result<Vec<f32>, String> {
    Err("Denoise needs the OIDN build (rebuild with the default features)".to_string())
}

#[cfg(not(feature = "denoise"))]
#[allow(dead_code)]
pub(crate) fn denoise_hdr_rgb_with_aux(
    _rgb: &[f32],
    _albedo: Option<&[f32]>,
    _normal: Option<&[f32]>,
    _width: usize,
    _height: usize,
) -> Result<Vec<f32>, String> {
    Err("Denoise needs the OIDN build (rebuild with the default features)".to_string())
}

#[cfg(not(feature = "denoise"))]
#[allow(dead_code)]
pub(crate) fn denoise_hdr_rgb_with_aux_quality(
    _rgb: &[f32],
    _albedo: Option<&[f32]>,
    _normal: Option<&[f32]>,
    _width: usize,
    _height: usize,
    _high_quality: bool,
) -> Result<Vec<f32>, String> {
    Err("Denoise needs the OIDN build (rebuild with the default features)".to_string())
}

/// Denoise the PNG file at `path` in place. Returns Err with
/// a message if OIDN is unavailable / fails — the original file stays intact.
pub(crate) fn denoise_png(path: &Path) -> Result<(), String> {
    let mut img = image::open(path)
        .map_err(|e| format!("cannot open {}: {e}", path.display()))?
        .to_rgba8();
    denoise_rgba_srgb_in_place(&mut img)?;
    // Write to a temporary file first, then rename — if the process dies
    // midway, the original file stays intact.
    let tmp = path.with_extension("denoise-tmp.png");
    img.save(&tmp)
        .map_err(|e| format!("cannot save {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("cannot replace {}: {e}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic noise (LCG) so tests do not need the `rand` crate.
    fn noise_at(x: u32, y: u32) -> i32 {
        let mut s = x
            .wrapping_mul(1664525)
            .wrapping_add(y.wrapping_mul(22695477))
            .wrapping_add(1013904223);
        s ^= s >> 13;
        s = s.wrapping_mul(1103515245).wrapping_add(12345);
        ((s >> 16) & 0xFF) as i32 - 128
    }

    #[test]
    #[cfg(feature = "denoise")]
    fn denoise_png_reduces_noise() {
        // Smooth gradient + white noise +-25: OIDN should bring the
        // image closer to the clean gradient (MAE down), dimensions unchanged.
        let (w, h) = (64, 64);
        let mut clean = image::RgbImage::new(w, h);
        for (x, y, p) in clean.enumerate_pixels_mut() {
            let v = ((x + y) as f32 * 255.0 / 126.0) as u8;
            *p = image::Rgb([v, v, v]);
        }
        let mut noisy = clean.clone();
        for (x, y, p) in noisy.enumerate_pixels_mut() {
            let n = noise_at(x, y) / 5; // +-25
            let v = (p[0] as i32 + n).clamp(0, 255) as u8;
            *p = image::Rgb([v, v, v]);
        }
        let dir = std::env::temp_dir();
        let path = dir.join(format!("arunika-denoise-test-{}.png", std::process::id()));
        noisy.save(&path).expect("save noisy");
        let mae = |img: &image::RgbImage| -> f32 {
            img.pixels()
                .zip(clean.pixels())
                .map(|(a, b)| (a[0] as i32 - b[0] as i32).abs() as f32)
                .sum::<f32>()
                / (w * h) as f32
        };
        let mae_before = mae(&noisy);
        denoise_png(&path).expect("denoise works");
        let out = image::open(&path).expect("open denoised").to_rgb8();
        assert_eq!(out.dimensions(), (w, h), "dimensions unchanged");
        let mae_after = mae(&out);
        assert!(
            mae_after < mae_before,
            "denoise must move closer to clean: {mae_before:.1} -> {mae_after:.1}"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn denoise_png_missing_file_fails_without_destroying() {
        let path = std::env::temp_dir().join("arunika-denoise-missing.png");
        let _ = std::fs::remove_file(&path);
        assert!(denoise_png(&path).is_err(), "missing file -> Err");
        assert!(!path.exists(), "no file was created");
    }

    #[test]
    #[cfg(feature = "denoise")]
    fn denoise_hdr_rgb_with_aux_reduces_noise_and_preserves_edges() {
        let (w, h) = (64usize, 64usize);
        let mut clean = vec![0.0f32; w * h * 3];
        let mut noisy = vec![0.0f32; w * h * 3];
        let mut albedo = vec![0.0f32; w * h * 3];
        let mut normal = vec![0.0f32; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                let a = if ((x / 8) + (y / 8)) % 2 == 0 { 0.8 } else { 0.2 };
                let irr = 1.4;
                let c = a * irr;
                let n = (noise_at(x as u32, y as u32) as f32 / 128.0) * 0.45;
                clean[i] = c;
                clean[i + 1] = c;
                clean[i + 2] = c;
                noisy[i] = (c + n).max(0.0);
                noisy[i + 1] = (c + n).max(0.0);
                noisy[i + 2] = (c + n).max(0.0);
                albedo[i] = a;
                albedo[i + 1] = a;
                albedo[i + 2] = a;
                normal[i] = 0.0;
                normal[i + 1] = 1.0;
                normal[i + 2] = 0.0;
            }
        }
        let denoised = denoise_hdr_rgb_with_aux(&noisy, Some(&albedo), Some(&normal), w, h)
            .expect("OIDN aux denoise must succeed");
        let mae_before: f32 = noisy
            .iter()
            .zip(clean.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / clean.len() as f32;
        let mae_after: f32 = denoised
            .iter()
            .zip(clean.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / clean.len() as f32;
        assert!(
            mae_after < mae_before * 0.5,
            "aux OIDN must substantially reduce HDR noise: {mae_before:.3} -> {mae_after:.3}"
        );
    }

    #[test]
    #[cfg(feature = "denoise")]
    fn cached_oidn_device_reuses_successfully_across_calls() {
        let (w, h) = (32usize, 32usize);
        let rgb = vec![0.4f32; w * h * 3];
        let a = denoise_hdr_rgb_with_aux(&rgb, None, None, w, h).expect("first call");
        assert!(is_oidn_device_cached());
        let b = denoise_hdr_rgb_with_aux(&rgb, None, None, w, h).expect("second call");
        assert_eq!(a.len(), b.len());
    }

    #[test]
    #[cfg(feature = "denoise")]
    fn oidn_prefilter_aux_denoises_hdr_cleanly() {
        let (w, h) = (48usize, 48usize);
        let mut noisy = vec![0.0f32; w * h * 3];
        let mut alb_noisy = vec![0.0f32; w * h * 3];
        let mut nrm_noisy = vec![0.0f32; w * h * 3];
        let mut clean = vec![0.0f32; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                let a = if x < w / 2 { 0.85 } else { 0.25 };
                let c = a * 1.2;
                let n = (noise_at(x as u32, y as u32) as f32 / 128.0) * 0.35;
                let na = (noise_at(x as u32 + 5, y as u32 + 7) as f32 / 128.0) * 0.12;
                clean[i] = c;
                clean[i + 1] = c;
                clean[i + 2] = c;
                noisy[i] = (c + n).max(0.0);
                noisy[i + 1] = (c + n).max(0.0);
                noisy[i + 2] = (c + n).max(0.0);
                alb_noisy[i] = (a + na).clamp(0.0, 1.0);
                alb_noisy[i + 1] = (a + na).clamp(0.0, 1.0);
                alb_noisy[i + 2] = (a + na).clamp(0.0, 1.0);
                nrm_noisy[i] = na * 0.5;
                nrm_noisy[i + 1] = 1.0;
                nrm_noisy[i + 2] = -na * 0.5;
            }
        }
        let out_hi = denoise_hdr_rgb_with_aux_quality(
            &noisy,
            Some(&alb_noisy),
            Some(&nrm_noisy),
            w,
            h,
            true,
        )
        .expect("High quality prefilter denoise succeeds");
        let out_bal = denoise_hdr_rgb_with_aux_quality(
            &noisy,
            Some(&alb_noisy),
            Some(&nrm_noisy),
            w,
            h,
            false,
        )
        .expect("Balanced quality prefilter denoise succeeds");
        assert!(out_hi.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!(out_bal.iter().all(|v| v.is_finite() && *v >= 0.0));
        let mae_hi: f32 = out_hi.iter().zip(clean.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>()
            / clean.len() as f32;
        let mae_raw: f32 = noisy.iter().zip(clean.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>()
            / clean.len() as f32;
        assert!(mae_hi < mae_raw * 0.5, "prefilter denoise MAE: {mae_raw:.3} -> {mae_hi:.3}");
    }
}
