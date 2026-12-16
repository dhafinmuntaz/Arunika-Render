//! Photometric HDR/sRGB telemetry, texture analysis heuristics, and labeled swatch sheet builder.

use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde::{Deserialize, Serialize};

/// Compact photometric summary paired with every preview capture so the AI never guesses exposure.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PhotometricTelemetry {
    pub width: u32,
    pub height: u32,
    pub p5_luma: f32,
    pub p50_luma: f32,
    pub p95_luma: f32,
    pub mean_luma: f32,
    /// Percentage of pixels near highlight clipping (`luma > 0.96` sRGB or `> 1.0` linear).
    pub clipped_pct: f32,
    /// Percentage of pixels near shadow crush (`luma < 0.03`).
    pub crushed_pct: f32,
    /// Warm-vs-cool balance `(mean_r - mean_b)`: positive = warm, negative = cool.
    pub warm_cool_bias: f32,
    pub dynamic_range_stops: f32,
}

#[inline]
fn srgb_to_linear_u8(v: u8) -> f32 {
    let s = v as f32 / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

/// Analyze an 8-bit sRGB `RgbaImage` for luminance percentiles, clipping, shadow crush, and tint bias.
pub fn analyze_rgba_image(img: &image::RgbaImage) -> PhotometricTelemetry {
    let (w, h) = img.dimensions();
    let total = (w as usize) * (h as usize);
    if total == 0 {
        return PhotometricTelemetry {
            width: 0,
            height: 0,
            p5_luma: 0.0,
            p50_luma: 0.0,
            p95_luma: 0.0,
            mean_luma: 0.0,
            clipped_pct: 0.0,
            crushed_pct: 0.0,
            warm_cool_bias: 0.0,
            dynamic_range_stops: 0.0,
        };
    }

    // Subsample evenly to at most ~64k pixels so analysis stays < 2 ms.
    let stride = (total / 65_536).max(1);
    let mut lumas = Vec::with_capacity((total / stride) + 1);
    let mut sum_luma = 0.0f64;
    let mut sum_rb_diff = 0.0f64;
    let mut clipped = 0usize;
    let mut crushed = 0usize;

    for (idx, px) in img.pixels().enumerate() {
        if idx % stride != 0 {
            continue;
        }
        let r = srgb_to_linear_u8(px[0]);
        let g = srgb_to_linear_u8(px[1]);
        let b = srgb_to_linear_u8(px[2]);
        let luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).max(0.0);
        lumas.push(luma);
        sum_luma += luma as f64;
        sum_rb_diff += (px[0] as f64 - px[2] as f64) / 255.0;

        let srgb_max = px[0].max(px[1]).max(px[2]);
        let srgb_luma = (0.2126 * px[0] as f32 + 0.7152 * px[1] as f32 + 0.0722 * px[2] as f32) / 255.0;
        if srgb_max >= 250 {
            clipped += 1;
        }
        if srgb_luma < 0.03 {
            crushed += 1;
        }
    }

    finish_telemetry(w, h, lumas, sum_luma, sum_rb_diff, clipped, crushed)
}

/// Analyze a linear RGBA float framebuffer directly (`HdrImage::data`).
pub fn analyze_linear_rgba(data: &[[f32; 4]], width: u32, height: u32) -> PhotometricTelemetry {
    let total = data.len();
    if total == 0 || width == 0 || height == 0 {
        return PhotometricTelemetry {
            width,
            height,
            p5_luma: 0.0,
            p50_luma: 0.0,
            p95_luma: 0.0,
            mean_luma: 0.0,
            clipped_pct: 0.0,
            crushed_pct: 0.0,
            warm_cool_bias: 0.0,
            dynamic_range_stops: 0.0,
        };
    }

    let stride = (total / 65_536).max(1);
    let mut lumas = Vec::with_capacity((total / stride) + 1);
    let mut sum_luma = 0.0f64;
    let mut sum_rb_diff = 0.0f64;
    let mut clipped = 0usize;
    let mut crushed = 0usize;

    for (idx, px) in data.iter().enumerate() {
        if idx % stride != 0 {
            continue;
        }
        let r = if px[0].is_finite() { px[0].max(0.0) } else { 0.0 };
        let g = if px[1].is_finite() { px[1].max(0.0) } else { 0.0 };
        let b = if px[2].is_finite() { px[2].max(0.0) } else { 0.0 };
        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        lumas.push(luma);
        sum_luma += luma as f64;
        sum_rb_diff += (r - b) as f64;
        if r > 1.0 || g > 1.0 || b > 1.0 {
            clipped += 1;
        }
        if luma < 0.004 {
            crushed += 1;
        }
    }

    finish_telemetry(width, height, lumas, sum_luma, sum_rb_diff, clipped, crushed)
}

fn finish_telemetry(
    width: u32,
    height: u32,
    mut lumas: Vec<f32>,
    sum_luma: f64,
    sum_rb_diff: f64,
    clipped: usize,
    crushed: usize,
) -> PhotometricTelemetry {
    if lumas.is_empty() {
        return PhotometricTelemetry {
            width,
            height,
            p5_luma: 0.0,
            p50_luma: 0.0,
            p95_luma: 0.0,
            mean_luma: 0.0,
            clipped_pct: 0.0,
            crushed_pct: 0.0,
            warm_cool_bias: 0.0,
            dynamic_range_stops: 0.0,
        };
    }
    lumas.sort_by(|a, b| a.total_cmp(b));
    let n = lumas.len();
    let p5 = lumas[(n * 5) / 100];
    let p50 = lumas[n / 2];
    let p95 = lumas[((n * 95) / 100).min(n - 1)];
    let nf = n as f32;
    let dr = (p95.max(1e-4) / p5.max(1e-4)).log2().max(0.0);

    PhotometricTelemetry {
        width,
        height,
        p5_luma: p5,
        p50_luma: p50,
        p95_luma: p95,
        mean_luma: (sum_luma / n as f64) as f32,
        clipped_pct: (clipped as f32 / nf) * 100.0,
        crushed_pct: (crushed as f32 / nf) * 100.0,
        warm_cool_bias: (sum_rb_diff / n as f64) as f32,
        dynamic_range_stops: dr,
    }
}

/// Statistics extracted from a base texture so non-vision models and signage protection still have rich context.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TextureAnalysis {
    pub mean_rgb: [f32; 3],
    pub std_luma: f32,
    pub saturation: f32,
    pub edge_density: f32,
    pub has_alpha: bool,
    pub likely_signage_or_graphic: bool,
}

pub fn analyze_texture_rgba(rgba: &[u8], w: u32, h: u32) -> TextureAnalysis {
    if w == 0 || h == 0 || rgba.len() < (w as usize) * (h as usize) * 4 {
        return TextureAnalysis {
            mean_rgb: [0.5, 0.5, 0.5],
            std_luma: 0.0,
            saturation: 0.0,
            edge_density: 0.0,
            has_alpha: false,
            likely_signage_or_graphic: false,
        };
    }
    let total = (w as usize) * (h as usize);
    let step = ((total as f32 / 16_384.0).sqrt().ceil() as usize).max(1);
    let mut count = 0usize;
    let mut sum_rgb = [0.0f64; 3];
    let mut sum_luma = 0.0f64;
    let mut sum_luma2 = 0.0f64;
    let mut sum_sat = 0.0f64;
    let mut sharp_edges = 0usize;
    let mut has_alpha = false;

    for y in (0..h as usize).step_by(step) {
        for x in (0..w as usize).step_by(step) {
            let idx = (y * w as usize + x) * 4;
            let r = rgba[idx] as f32 / 255.0;
            let g = rgba[idx + 1] as f32 / 255.0;
            let b = rgba[idx + 2] as f32 / 255.0;
            if rgba[idx + 3] < 245 {
                has_alpha = true;
            }
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let cmax = r.max(g).max(b);
            let cmin = r.min(g).min(b);
            let sat = if cmax > 1e-4 { (cmax - cmin) / cmax } else { 0.0 };

            sum_rgb[0] += r as f64;
            sum_rgb[1] += g as f64;
            sum_rgb[2] += b as f64;
            sum_luma += luma as f64;
            sum_luma2 += (luma * luma) as f64;
            sum_sat += sat as f64;
            count += 1;

            if x + step < w as usize {
                let nidx = (y * w as usize + (x + step)) * 4;
                let nluma = (0.2126 * rgba[nidx] as f32
                    + 0.7152 * rgba[nidx + 1] as f32
                    + 0.0722 * rgba[nidx + 2] as f32)
                    / 255.0;
                if (luma - nluma).abs() > 0.32 {
                    sharp_edges += 1;
                }
            }
        }
    }

    let nf = count.max(1) as f64;
    let mean_l = sum_luma / nf;
    let var = (sum_luma2 / nf - mean_l * mean_l).max(0.0);
    let std_luma = var.sqrt() as f32;
    let saturation = (sum_sat / nf) as f32;
    let edge_density = (sharp_edges as f64 / nf) as f32;
    // Flat-color high-contrast lettering/posters tend to have sharp bimodal edges + high std_luma.
    let likely_signage_or_graphic = std_luma > 0.22 && edge_density > 0.04;

    TextureAnalysis {
        mean_rgb: [
            (sum_rgb[0] / nf) as f32,
            (sum_rgb[1] / nf) as f32,
            (sum_rgb[2] / nf) as f32,
        ],
        std_luma,
        saturation,
        edge_density,
        has_alpha,
        likely_signage_or_graphic,
    }
}

/// Input tile for `build_material_swatch_contact_sheet`.
#[derive(Clone)]
pub struct SwatchTile {
    pub label: String,
    pub rgba: image::RgbaImage,
}

/// Build an in-memory labeled swatch grid (`M01`, `M02`, ...) using a crisp built-in 5×7 glyph renderer.
pub fn build_material_swatch_contact_sheet(
    tiles: &[SwatchTile],
    tile_px: u32,
    cols: u32,
) -> image::RgbaImage {
    let tile_px = tile_px.max(48);
    let cols = cols.max(1);
    if tiles.is_empty() {
        return image::RgbaImage::from_pixel(tile_px, tile_px, image::Rgba([28, 32, 38, 255]));
    }
    let rows = ((tiles.len() as u32) + cols - 1) / cols;
    let pad = 6u32;
    let label_h = 18u32;
    let cell_w = tile_px + pad * 2;
    let cell_h = tile_px + label_h + pad * 2;
    let mut sheet =
        image::RgbaImage::from_pixel(cols * cell_w, rows * cell_h, image::Rgba([22, 25, 30, 255]));

    for (idx, tile) in tiles.iter().enumerate() {
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let ox = col * cell_w + pad;
        let oy = row * cell_h + pad;

        let thumb = if tile.rgba.width() == tile_px && tile.rgba.height() == tile_px {
            tile.rgba.clone()
        } else {
            image::imageops::resize(
                &tile.rgba,
                tile_px,
                tile_px,
                image::imageops::FilterType::Triangle,
            )
        };
        image::imageops::overlay(&mut sheet, &thumb, ox as i64, oy as i64);

        // Dark footer strip for the swatch code label.
        for ly in 0..label_h {
            for lx in 0..tile_px {
                sheet.put_pixel(ox + lx, oy + tile_px + ly, image::Rgba([14, 16, 20, 255]));
            }
        }
        draw_bitmap_label(
            &mut sheet,
            ox + 4,
            oy + tile_px + 5,
            &tile.label,
            image::Rgba([242, 245, 250, 255]),
        );
    }

    sheet
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01111],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '-' | '_' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        ':' => [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000],
        _ => [0b00000; 7],
    }
}

fn draw_bitmap_label(
    img: &mut image::RgbaImage,
    x0: u32,
    y0: u32,
    text: &str,
    color: image::Rgba<u8>,
) {
    let (w, h) = img.dimensions();
    let mut cx = x0;
    for ch in text.chars().take(12) {
        let rows = glyph_5x7(ch);
        for (ry, bits) in rows.iter().enumerate() {
            let py = y0 + ry as u32;
            if py >= h {
                break;
            }
            for rx in 0..5u32 {
                if (bits >> (4 - rx)) & 1 == 1 {
                    let px = cx + rx;
                    if px < w {
                        img.put_pixel(px, py, color);
                    }
                }
            }
        }
        cx = cx.saturating_add(6);
    }
}

/// Resize preserving aspect ratio so longest edge <= `max_dim`, encode as JPEG bytes, and base64-encode.
pub fn encode_image_jpeg_base64(
    img: &image::RgbaImage,
    max_dim: u32,
    quality: u8,
) -> Result<String, String> {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return Err("Cannot encode empty image".to_string());
    }
    let max_dim = max_dim.max(32);
    let scaled: image::RgbaImage = if w.max(h) > max_dim {
        let scale = max_dim as f32 / w.max(h) as f32;
        let nw = ((w as f32 * scale).round() as u32).max(1);
        let nh = ((h as f32 * scale).round() as u32).max(1);
        image::imageops::resize(img, nw, nh, image::imageops::FilterType::Triangle)
    } else {
        img.clone()
    };

    let rgb = image::DynamicImage::ImageRgba8(scaled).to_rgb8();
    let mut out = Vec::new();
    let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality.clamp(30, 95));
    enc.encode_image(&rgb)
        .map_err(|e| format!("JPEG encoding failed: {e}"))?;
    Ok(STANDARD.encode(&out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn photometric_telemetry_measures_clipping_and_crush() {
        let bright = image::RgbaImage::from_pixel(32, 32, image::Rgba([255, 255, 255, 255]));
        let bt = analyze_rgba_image(&bright);
        assert!(bt.clipped_pct > 99.0);
        assert!(bt.crushed_pct < 0.1);

        let dark = image::RgbaImage::from_pixel(32, 32, image::Rgba([2, 2, 2, 255]));
        let dt = analyze_rgba_image(&dark);
        assert!(dt.crushed_pct > 99.0);
    }

    #[test]
    fn texture_analysis_flags_high_contrast_signage() {
        let mut buf = vec![0u8; 64 * 64 * 4];
        for y in 0..64 {
            for x in 0..64 {
                let c = if (x / 8) % 2 == 0 { 250 } else { 15 };
                let i = (y * 64 + x) * 4;
                buf[i] = c;
                buf[i + 1] = c;
                buf[i + 2] = c;
                buf[i + 3] = 255;
            }
        }
        let stats = analyze_texture_rgba(&buf, 64, 64);
        assert!(stats.likely_signage_or_graphic);
    }

    #[test]
    fn swatch_sheet_and_jpeg_base64_build_cleanly() {
        let tiles = vec![
            SwatchTile {
                label: "M01".to_string(),
                rgba: image::RgbaImage::from_pixel(32, 32, image::Rgba([180, 90, 60, 255])),
            },
            SwatchTile {
                label: "M02".to_string(),
                rgba: image::RgbaImage::from_pixel(32, 32, image::Rgba([60, 130, 190, 255])),
            },
        ];
        let sheet = build_material_swatch_contact_sheet(&tiles, 96, 2);
        assert!(sheet.width() >= 192);
        assert!(sheet.height() >= 114);
        let b64 = encode_image_jpeg_base64(&sheet, 512, 85).unwrap();
        assert!(!b64.is_empty());
    }
}
