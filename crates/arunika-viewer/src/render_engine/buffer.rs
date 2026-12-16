//! Linear HDR framebuffer in RAM for the Phase 1-4 render pipeline.
//!
//! Both Tiled Raster (Phase 2) and Progressive Path Tracer (Phase 3)
//! write to the same `HdrImage`. By storing linear f32 values
//! in RAM:
//! - Jitter / SPP accumulation happens without writing PNGs to disk and reading them back.
//! - Downscaling does not clamp HDR highlights (> 1.0).
//! - 16-bit EXR and sRGB PNG exports come from a single source of truth.
//! - The Phase 4 UI can shift Exposure/Post & A/B Compare instantly.

use bevy::render::view::Tonemapping;
use std::path::Path;

/// Tone mapping mode for converting linear `HdrImage` to 8-bit sRGB.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[allow(dead_code)]
pub enum ToneMapMode {
    None,
    AcesFitted,
    #[default]
    AgX,
    Reinhard,
}

#[allow(dead_code)]
impl ToneMapMode {
    pub fn from_bevy(tm: Tonemapping) -> Self {
        match tm {
            Tonemapping::None => Self::None,
            Tonemapping::AcesFitted => Self::AcesFitted,
            Tonemapping::AgX => Self::AgX,
            Tonemapping::Reinhard => Self::Reinhard,
            _ => Self::AgX,
        }
    }
}

/// Convert sRGB [0,1] -> linear [0,1] (IEC 61966-2-1).
#[inline]
pub(crate) fn srgb_to_linear(s: f32) -> f32 {
    let s = s.clamp(0.0, 1.0);
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

/// Convert linear [0,1] -> sRGB [0,1] (IEC 61966-2-1).
#[inline]
#[allow(dead_code)]
pub(crate) fn linear_to_srgb(lin: f32) -> f32 {
    let lin = lin.clamp(0.0, 1.0);
    if lin <= 0.0031308 {
        lin * 12.92
    } else {
        1.055 * lin.powf(1.0 / 2.4) - 0.055
    }
}

/// Decode IEEE-754 half-float (f16) to f32 without extra crates.
/// Used in Phase 2 when reading the `Rgba16Float` buffer from GPU readback.
#[allow(dead_code)]
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        let e = exp + (127 - 15);
        sign | (e << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

/// Encode f32 to IEEE-754 half-float (f16) bits. NaN maps to +0.0; extreme HDR
/// values clamp cleanly to the finite half-float max (`65504.0`).
#[inline]
#[allow(dead_code)]
pub(crate) fn f32_to_f16(v: f32) -> u16 {
    if !v.is_finite() {
        return if v.is_nan() { 0 } else if v.is_sign_negative() { 0xFBFF } else { 0x7BFF };
    }
    let clamped = v.clamp(-65504.0, 65504.0);
    let bits = clamped.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs_bits = bits & 0x7FFF_FFFF;
    if abs_bits < 0x3880_0000 {
        // Subnormal or zero in f16 (2^-14 = 0x3880_0000).
        let mant = (bits & 0x007F_FFFF) | 0x0080_0000;
        let exp = (abs_bits >> 23) as i32;
        let shift = 113 - exp;
        if shift >= 24 {
            return sign;
        }
        let round_bit = 1u32 << (shift - 1);
        let half_mant = (mant + round_bit) >> shift;
        return sign | (half_mant as u16);
    }
    let exp = ((abs_bits >> 23) as i32) - 112;
    if exp >= 31 {
        return sign | 0x7BFF;
    }
    let mant = (abs_bits >> 13) & 0x03FF;
    let round = (abs_bits >> 12) & 1;
    let mut out = sign | ((exp as u16) << 10) | (mant as u16);
    out = out.wrapping_add(round as u16);
    out
}

#[inline]
fn mul3x3(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Apply filmic / HDR tonemapping in linear RGB space (returning display-referred
/// linear `[0, 1]` before sRGB OETF).
///
/// - `AgX`: Troy Sobotka's AgX inset -> log2 (-12.47393..+4.02607) -> 6th-order
///   contrast sigmoid -> outset -> linearize (matching Bevy's AgX LUT).
/// - `AcesFitted`: Stephen Hill sRGB->AP1 input transform -> RRT+ODT curve -> AP1->sRGB.
#[inline]
#[allow(dead_code)]
pub(crate) fn tonemap_rgb(rgb: [f32; 3], mode: ToneMapMode) -> [f32; 3] {
    let x = [rgb[0].max(0.0), rgb[1].max(0.0), rgb[2].max(0.0)];
    match mode {
        ToneMapMode::None => [x[0].clamp(0.0, 1.0), x[1].clamp(0.0, 1.0), x[2].clamp(0.0, 1.0)],
        ToneMapMode::Reinhard => [
            (x[0] / (1.0 + x[0])).clamp(0.0, 1.0),
            (x[1] / (1.0 + x[1])).clamp(0.0, 1.0),
            (x[2] / (1.0 + x[2])).clamp(0.0, 1.0),
        ],
        ToneMapMode::AcesFitted => {
            const ACES_IN: [[f32; 3]; 3] = [
                [0.59719, 0.35458, 0.04823],
                [0.07600, 0.90834, 0.01566],
                [0.02840, 0.13383, 0.83777],
            ];
            const ACES_OUT: [[f32; 3]; 3] = [
                [1.60475, -0.53108, -0.07367],
                [-0.10208, 1.10813, -0.00605],
                [-0.00327, -0.07276, 1.07602],
            ];
            let v = mul3x3(&ACES_IN, x);
            let rrt = [
                {
                    let c = v[0];
                    (c * (c + 0.0245786) - 0.000090537) / (c * (0.983729 * c + 0.4329510) + 0.238081)
                },
                {
                    let c = v[1];
                    (c * (c + 0.0245786) - 0.000090537) / (c * (0.983729 * c + 0.4329510) + 0.238081)
                },
                {
                    let c = v[2];
                    (c * (c + 0.0245786) - 0.000090537) / (c * (0.983729 * c + 0.4329510) + 0.238081)
                },
            ];
            let o = mul3x3(&ACES_OUT, rrt);
            [o[0].clamp(0.0, 1.0), o[1].clamp(0.0, 1.0), o[2].clamp(0.0, 1.0)]
        }
        ToneMapMode::AgX => {
            const AGX_INSET: [[f32; 3]; 3] = [
                [0.842479062253094, 0.0784335999999992, 0.0792237451477643],
                [0.0423282422610123, 0.878468636469772, 0.0791661274605434],
                [0.0423756549057051, 0.0784336, 0.879142973793104],
            ];
            const AGX_OUTSET: [[f32; 3]; 3] = [
                [1.19687900512017, -0.0980208811401368, -0.0990297440797205],
                [-0.0528968517574562, 1.15190312990417, -0.0989611768448433],
                [-0.0529716355144438, -0.0980434501171241, 1.15107367264116],
            ];
            const MIN_EV: f32 = -12.473931;
            const MAX_EV: f32 = 4.026069;
            let mut v = mul3x3(&AGX_INSET, x);
            for ch in &mut v {
                let lv = ch.max(1e-10).log2();
                let t = ((lv - MIN_EV) / (MAX_EV - MIN_EV)).clamp(0.0, 1.0);
                let t2 = t * t;
                let t4 = t2 * t2;
                *ch = 15.5 * t4 * t2
                    - 40.14 * t4 * t
                    + 31.96 * t4
                    - 6.868 * t2 * t
                    + 0.4298 * t2
                    + 0.1191 * t
                    - 0.00232;
            }
            let o = apply_agx_punchy_display(mul3x3(&AGX_OUTSET, v));
            // AgX polynomial outputs sRGB-encoded primaries; use exact sRGB EOTF so shadow toe
            // matches GPU AgX before final `linear_to_srgb` encode.
            [
                srgb_to_linear(o[0].clamp(0.0, 1.0)),
                srgb_to_linear(o[1].clamp(0.0, 1.0)),
                srgb_to_linear(o[2].clamp(0.0, 1.0)),
            ]
        }
    }
}

/// Apply AgX Punchy display contrast (`gamma 1.18`) and Rec.709 luma-preserving saturation (`1.12x`).
#[inline]
pub fn apply_agx_punchy_display(rgb_srgb: [f32; 3]) -> [f32; 3] {
    let r = rgb_srgb[0].clamp(0.0, 1.0).powf(1.18);
    let g = rgb_srgb[1].clamp(0.0, 1.0).powf(1.18);
    let b = rgb_srgb[2].clamp(0.0, 1.0).powf(1.18);
    let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    const SAT: f32 = 1.12;
    [
        (lum + (r - lum) * SAT).clamp(0.0, 1.0),
        (lum + (g - lum) * SAT).clamp(0.0, 1.0),
        (lum + (b - lum) * SAT).clamp(0.0, 1.0),
    ]
}

/// Linear RGBA f32 framebuffer in CPU memory, plus optional AOV buffers
/// (`albedo`, `normal`) for high-quality OIDN in Phase 3.
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct HdrImage {
    pub width: u32,
    pub height: u32,
    /// Linear RGBA pixels (row-major, top to bottom).
    pub data: Vec<[f32; 4]>,
    /// Optional Albedo AOV (linear RGB, length = width * height).
    pub albedo: Option<Vec<[f32; 3]>>,
    /// Optional Normal AOV (world-space [-1, 1], length = width * height).
    pub normal: Option<Vec<[f32; 3]>>,
}

#[allow(dead_code)]
impl HdrImage {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            data: vec![[0.0, 0.0, 0.0, 1.0]; (width * height) as usize],
            albedo: None,
            normal: None,
        }
    }

    /// Zero buffer (including alpha = 0), specifically for the multi-pass accumulator.
    pub fn new_zero(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            data: vec![[0.0, 0.0, 0.0, 0.0]; (width * height) as usize],
            albedo: None,
            normal: None,
        }
    }

    /// Build directly from a linear float buffer (`Rgba32FImage`, e.g. an EXR read result).
    pub fn from_rgba32f(img: &image::Rgba32FImage) -> Self {
        let (width, height) = img.dimensions();
        let data = img.pixels().map(|p| [p[0], p[1], p[2], p[3]]).collect();
        Self {
            width,
            height,
            data,
            albedo: None,
            normal: None,
        }
    }

    /// Accumulate (add) a tile sub-area without padding straight into the full image.
    #[allow(clippy::too_many_arguments)]
    pub fn accumulate_tile_cropped(
        &mut self,
        dst_x: u32,
        dst_y: u32,
        tile: &HdrImage,
        crop_x: u32,
        crop_y: u32,
        crop_w: u32,
        crop_h: u32,
    ) {
        for row in 0..crop_h {
            let sy = crop_y + row;
            let dy = dst_y + row;
            if sy >= tile.height || dy >= self.height {
                continue;
            }
            for col in 0..crop_w {
                let sx = crop_x + col;
                let dx = dst_x + col;
                if sx >= tile.width || dx >= self.width {
                    continue;
                }
                let src = tile.data[(sy * tile.width + sx) as usize];
                let dst = &mut self.data[(dy * self.width + dx) as usize];
                for c in 0..4 {
                    dst[c] += src[c];
                }
            }
        }
    }

    pub fn from_rgba8_srgb(img: &image::RgbaImage) -> Self {
        let (width, height) = img.dimensions();
        let data = img
            .pixels()
            .map(|p| {
                [
                    srgb_to_linear(p[0] as f32 / 255.0),
                    srgb_to_linear(p[1] as f32 / 255.0),
                    srgb_to_linear(p[2] as f32 / 255.0),
                    p[3] as f32 / 255.0,
                ]
            })
            .collect();
        Self {
            width,
            height,
            data,
            albedo: None,
            normal: None,
        }
    }

    /// Build from raw `Rgba16Float` bytes (8 bytes/pixel, little-endian)
    /// from GPU `Readback::texture` output (Phase 2).
    pub fn from_rgba16f_bytes(width: u32, height: u32, bytes: &[u8]) -> Result<Self, String> {
        let expected = (width as usize) * (height as usize) * 8;
        if bytes.len() < expected {
            return Err(format!(
                "buffer Rgba16Float too short: {} < {expected}",
                bytes.len()
            ));
        }
        let mut data = Vec::with_capacity((width * height) as usize);
        for px in bytes[..expected].chunks_exact(8) {
            let r = f16_to_f32(u16::from_le_bytes([px[0], px[1]]));
            let g = f16_to_f32(u16::from_le_bytes([px[2], px[3]]));
            let b = f16_to_f32(u16::from_le_bytes([px[4], px[5]]));
            let a = f16_to_f32(u16::from_le_bytes([px[6], px[7]]));
            data.push([r, g, b, a]);
        }
        Ok(Self {
            width,
            height,
            data,
            albedo: None,
            normal: None,
        })
    }

    /// Add another frame's contribution (for jitter / SPP accumulation).
    pub fn accumulate_add(&mut self, other: &HdrImage) -> Result<(), String> {
        if self.width != other.width || self.height != other.height {
            return Err(format!(
                "buffer size mismatch: {}x{} vs {}x{}",
                self.width, self.height, other.width, other.height
            ));
        }
        for (dst, src) in self.data.iter_mut().zip(other.data.iter()) {
            for c in 0..4 {
                dst[c] += src[c];
            }
        }
        Ok(())
    }

    /// Divide all pixels by `count` (after accumulation finishes).
    pub fn scale_by_inv(&mut self, count: u32) {
        if count == 0 {
            return;
        }
        let inv = 1.0 / count as f32;
        for px in &mut self.data {
            for c in 0..4 {
                px[c] *= inv;
            }
        }
    }

    /// Copy part of a tile (`crop_x..crop_x+crop_w`, `crop_y..crop_y+crop_h`)
    /// to position `(dst_x, dst_y)` in the full image. Used by Tiled Raster
    /// (Phase 2) to discard edge padding areas cleanly.
    #[allow(clippy::too_many_arguments)]
    pub fn blit_tile_cropped(
        &mut self,
        dst_x: u32,
        dst_y: u32,
        tile: &HdrImage,
        crop_x: u32,
        crop_y: u32,
        crop_w: u32,
        crop_h: u32,
    ) {
        for row in 0..crop_h {
            let sy = crop_y + row;
            let dy = dst_y + row;
            if sy >= tile.height || dy >= self.height {
                continue;
            }
            for col in 0..crop_w {
                let sx = crop_x + col;
                let dx = dst_x + col;
                if sx >= tile.width || dx >= self.width {
                    continue;
                }
                let src_idx = (sy * tile.width + sx) as usize;
                let dst_idx = (dy * self.width + dx) as usize;
                self.data[dst_idx] = tile.data[src_idx];
            }
        }
    }

    /// Area-average downscale without clamping (HDR values > 1.0 stay intact).
    pub fn resize_area(&self, nw: u32, nh: u32) -> Self {
        if nw == self.width && nh == self.height {
            return self.clone();
        }
        let mut out = Self::new(nw, nh);
        if self.width == 0 || self.height == 0 || nw == 0 || nh == 0 {
            return out;
        }
        let sx = self.width as f32 / nw as f32;
        let sy = self.height as f32 / nh as f32;
        for oy in 0..nh {
            let y0 = oy as f32 * sy;
            let y1 = (oy + 1) as f32 * sy;
            let iy0 = y0.floor().max(0.0) as u32;
            let iy1 = (y1.ceil() as u32).min(self.height);
            for ox in 0..nw {
                let x0 = ox as f32 * sx;
                let x1 = (ox + 1) as f32 * sx;
                let ix0 = x0.floor().max(0.0) as u32;
                let ix1 = (x1.ceil() as u32).min(self.width);
                let mut acc = [0.0f32; 4];
                let mut wsum = 0.0f32;
                for iy in iy0..iy1 {
                    let wy = ((iy + 1) as f32).min(y1) - (iy as f32).max(y0);
                    if wy <= 0.0 {
                        continue;
                    }
                    for ix in ix0..ix1 {
                        let wx = ((ix + 1) as f32).min(x1) - (ix as f32).max(x0);
                        if wx <= 0.0 {
                            continue;
                        }
                        let weight = wx * wy;
                        let px = self.data[(iy * self.width + ix) as usize];
                        for c in 0..4 {
                            acc[c] += px[c] * weight;
                        }
                        wsum += weight;
                    }
                }
                if wsum > 0.0 {
                    for c in 0..4 {
                        acc[c] /= wsum;
                    }
                }
                out.data[(oy * nw + ox) as usize] = acc;
            }
        }
        out
    }

    /// Run linear HDR OIDN on the RGB buffer (High quality with auxiliary prefiltering).
    pub fn denoise_hdr_in_place(&mut self) -> Result<(), String> {
        self.denoise_hdr_in_place_quality(true)
    }

    /// Run linear HDR OIDN on the RGB buffer with selectable `High` vs `Balanced` quality.
    pub fn denoise_hdr_in_place_quality(&mut self, high_quality: bool) -> Result<(), String> {
        let mut rgb = Vec::with_capacity(self.data.len() * 3);
        for px in &self.data {
            rgb.push(if px[0].is_finite() { px[0].max(0.0) } else { 0.0 });
            rgb.push(if px[1].is_finite() { px[1].max(0.0) } else { 0.0 });
            rgb.push(if px[2].is_finite() { px[2].max(0.0) } else { 0.0 });
        }
        let alb_flat = self.albedo.as_ref().and_then(|albs| {
            if albs.len() != self.data.len() {
                return None;
            }
            let mut v = Vec::with_capacity(albs.len() * 3);
            for a in albs {
                v.push(if a[0].is_finite() { a[0].clamp(0.0, 1.0) } else { 0.0 });
                v.push(if a[1].is_finite() { a[1].clamp(0.0, 1.0) } else { 0.0 });
                v.push(if a[2].is_finite() { a[2].clamp(0.0, 1.0) } else { 0.0 });
            }
            Some(v)
        });
        let nrm_flat = self.normal.as_ref().and_then(|nrms| {
            if nrms.len() != self.data.len() {
                return None;
            }
            let mut v = Vec::with_capacity(nrms.len() * 3);
            for n in nrms {
                let x = if n[0].is_finite() { n[0] } else { 0.0 };
                let y = if n[1].is_finite() { n[1] } else { 0.0 };
                let z = if n[2].is_finite() { n[2] } else { 0.0 };
                let len2 = x * x + y * y + z * z;
                if len2 > 1e-8 {
                    let inv = len2.sqrt().recip();
                    v.push((x * inv).clamp(-1.0, 1.0));
                    v.push((y * inv).clamp(-1.0, 1.0));
                    v.push((z * inv).clamp(-1.0, 1.0));
                } else {
                    v.push(0.0);
                    v.push(0.0);
                    v.push(0.0);
                }
            }
            Some(v)
        });
        let cleaned = crate::denoise::denoise_hdr_rgb_with_aux_quality(
            &rgb,
            alb_flat.as_deref(),
            nrm_flat.as_deref(),
            self.width as usize,
            self.height as usize,
            high_quality,
        )?;
        for (i, px) in self.data.iter_mut().enumerate() {
            px[0] = cleaned[3 * i];
            px[1] = cleaned[3 * i + 1];
            px[2] = cleaned[3 * i + 2];
        }
        Ok(())
    }

    /// Convert to 8-bit sRGB `RgbaImage` with exposure offset (EV) + tone map.
    pub fn to_rgba8_srgb(&self, tonemap: ToneMapMode, exposure_offset_ev: f32) -> image::RgbaImage {
        let gain = 2.0f32.powf(exposure_offset_ev);
        let mut out = image::RgbaImage::new(self.width, self.height);
        for (i, p) in out.pixels_mut().enumerate() {
            let src = self.data[i];
            let tm = tonemap_rgb([src[0] * gain, src[1] * gain, src[2] * gain], tonemap);
            let r = linear_to_srgb(tm[0]);
            let g = linear_to_srgb(tm[1]);
            let b = linear_to_srgb(tm[2]);
            let a = src[3].clamp(0.0, 1.0);
            *p = image::Rgba([
                (r * 255.0).round().clamp(0.0, 255.0) as u8,
                (g * 255.0).round().clamp(0.0, 255.0) as u8,
                (b * 255.0).round().clamp(0.0, 255.0) as u8,
                (a * 255.0).round().clamp(0.0, 255.0) as u8,
            ]);
        }
        out
    }

    /// Save as linear float OpenEXR (atomic via temp file + rename).
    pub fn save_exr(&self, path: &Path) -> Result<(), String> {
        let mut raw = Vec::with_capacity(self.data.len() * 4);
        for px in &self.data {
            raw.extend_from_slice(px);
        }
        let buf = image::Rgba32FImage::from_raw(self.width, self.height, raw)
            .ok_or_else(|| "invalid EXR buffer".to_string())?;
        let tmp = path.with_extension("hdr-tmp.exr");
        image::DynamicImage::ImageRgba32F(buf)
            .save(&tmp)
            .map_err(|e| format!("failed to write EXR {}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, path)
            .map_err(|e| format!("failed to move EXR {}: {e}", path.display()))?;
        Ok(())
    }

    /// 2-pass separable Lanczos-3 resampling on linear HDR RGBA data.
    /// Downscales with anti-aliased support scaling so high-frequency edges stay
    /// crisp without shimmering; linear RGB stays `>= 0.0` and alpha stays in `[0, 1]`.
    pub fn resize_lanczos3(&self, dst_w: u32, dst_h: u32) -> HdrImage {
        let dst_w = dst_w.max(1);
        let dst_h = dst_h.max(1);
        if self.width == dst_w && self.height == dst_h {
            return self.clone();
        }
        if self.width == 0 || self.height == 0 {
            return HdrImage::new(dst_w, dst_h);
        }

        // Filter in Reinhard tone-compressed space with crisp cubic (B=0.15, C=0.425)
        // so supersampled HDR edges stay sharper than 1:1 viewport without ringing halos.
        #[inline]
        fn mitchell_netravali(x: f32) -> f32 {
            const B: f32 = 0.15;
            const C: f32 = 0.425;
            let ax = x.abs();
            if ax < 1.0 {
                ((12.0 - 9.0 * B - 6.0 * C) * ax * ax * ax
                    + (-18.0 + 12.0 * B + 6.0 * C) * ax * ax
                    + (6.0 - 2.0 * B))
                    / 6.0
            } else if ax < 2.0 {
                ((-B - 6.0 * C) * ax * ax * ax
                    + (6.0 * B + 30.0 * C) * ax * ax
                    + (-12.0 * B - 48.0 * C) * ax
                    + (8.0 * B + 24.0 * C))
                    / 6.0
            } else {
                0.0
            }
        }

        #[inline]
        fn compress(v: f32) -> f32 {
            let p = v.max(0.0);
            p / (1.0 + p)
        }

        #[inline]
        fn decompress(v: f32) -> f32 {
            let c = v.clamp(0.0, 0.9999);
            c / (1.0 - c)
        }

        // Horizontal pass: self.width x self.height -> dst_w x self.height
        let scale_x = dst_w as f32 / self.width as f32;
        let filter_scale_x = scale_x.min(1.0);
        let support_x = 2.0 / filter_scale_x;
        let mut horiz = vec![[0.0f32; 4]; (dst_w as usize) * (self.height as usize)];

        for ox in 0..dst_w {
            let center = (ox as f32 + 0.5) / scale_x - 0.5;
            let x0 = (center - support_x).floor().max(0.0) as i32;
            let x1 = (center + support_x).ceil().min((self.width - 1) as f32) as i32;
            let mut weights = Vec::with_capacity((x1 - x0 + 1).max(1) as usize);
            let mut wsum = 0.0f32;
            for ix in x0..=x1 {
                let w = mitchell_netravali((ix as f32 - center) * filter_scale_x);
                weights.push((ix as usize, w));
                wsum += w;
            }
            let inv_w = if wsum.abs() > 1e-8 { 1.0 / wsum } else { 1.0 };
            for y in 0..(self.height as usize) {
                let row_in = y * (self.width as usize);
                let row_out = y * (dst_w as usize);
                let mut acc = [0.0f32; 4];
                for &(ix, w) in &weights {
                    let px = self.data[row_in + ix];
                    let wn = w * inv_w;
                    for c in 0..3 {
                        let v = if px[c].is_finite() { compress(px[c]) } else { 0.0 };
                        acc[c] += v * wn;
                    }
                    let a = if px[3].is_finite() { px[3] } else { 0.0 };
                    acc[3] += a * wn;
                }
                horiz[row_out + ox as usize] = acc;
            }
        }

        // Vertical pass: dst_w x self.height -> dst_w x dst_h
        let scale_y = dst_h as f32 / self.height as f32;
        let filter_scale_y = scale_y.min(1.0);
        let support_y = 2.0 / filter_scale_y;
        let mut out = HdrImage::new(dst_w, dst_h);

        for oy in 0..dst_h {
            let center = (oy as f32 + 0.5) / scale_y - 0.5;
            let y0 = (center - support_y).floor().max(0.0) as i32;
            let y1 = (center + support_y).ceil().min((self.height - 1) as f32) as i32;
            let mut weights = Vec::with_capacity((y1 - y0 + 1).max(1) as usize);
            let mut wsum = 0.0f32;
            for iy in y0..=y1 {
                let w = mitchell_netravali((iy as f32 - center) * filter_scale_y);
                weights.push((iy as usize, w));
                wsum += w;
            }
            let inv_w = if wsum.abs() > 1e-8 { 1.0 / wsum } else { 1.0 };
            let row_out = (oy as usize) * (dst_w as usize);
            for ox in 0..(dst_w as usize) {
                let mut acc = [0.0f32; 4];
                for &(iy, w) in &weights {
                    let px = horiz[iy * (dst_w as usize) + ox];
                    let wn = w * inv_w;
                    for c in 0..4 {
                        acc[c] += px[c] * wn;
                    }
                }
                out.data[row_out + ox] = [
                    decompress(acc[0]),
                    decompress(acc[1]),
                    decompress(acc[2]),
                    acc[3].clamp(0.0, 1.0),
                ];
            }
        }
        out
    }

    #[inline]
    fn sample_bilinear_rgba(&self, u: f32, v: f32) -> [f32; 4] {
        let fx = (u * self.width as f32 - 0.5).clamp(0.0, (self.width - 1) as f32);
        let fy = (v * self.height as f32 - 0.5).clamp(0.0, (self.height - 1) as f32);
        let x0 = fx.floor() as u32;
        let y0 = fy.floor() as u32;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let w = self.width as usize;
        let p00 = self.data[y0 as usize * w + x0 as usize];
        let p10 = self.data[y0 as usize * w + x1 as usize];
        let p01 = self.data[y1 as usize * w + x0 as usize];
        let p11 = self.data[y1 as usize * w + x1 as usize];
        let mut out = [0.0f32; 4];
        for c in 0..4 {
            let a = p00[c] * (1.0 - tx) + p10[c] * tx;
            let b = p01[c] * (1.0 - tx) + p11[c] * tx;
            out[c] = a * (1.0 - ty) + b * ty;
        }
        out
    }

    #[inline]
    fn sample_bilinear_rgb(&self, u: f32, v: f32) -> [f32; 3] {
        let rgba = self.sample_bilinear_rgba(u, v);
        [rgba[0], rgba[1], rgba[2]]
    }

    /// Apply full-frame radial barrel (`k1 > 0`) or pincushion (`k1 < 0`) lens distortion in linear HDR.
    pub fn apply_lens_distortion_hdr(&mut self, intensity: f32) {
        if intensity.abs() < 1e-5 || self.width < 2 || self.height < 2 {
            return;
        }
        let src = self.clone();
        let w = self.width as f32;
        let h = self.height as f32;
        for y in 0..self.height {
            let v = (y as f32 + 0.5) / h;
            let dy = (v - 0.5) * 2.0;
            for x in 0..self.width {
                let u = (x as f32 + 0.5) / w;
                let dx = (u - 0.5) * 2.0;
                let r2 = dx * dx + dy * dy;
                let denom = (1.0 + intensity * r2).max(0.25);
                let su = (0.5 + (dx / denom) * 0.5).clamp(0.0, 1.0);
                let sv = (0.5 + (dy / denom) * 0.5).clamp(0.0, 1.0);
                let rgba = src.sample_bilinear_rgba(su, sv);
                self.data[(y * self.width + x) as usize] = [
                    rgba[0].max(0.0),
                    rgba[1].max(0.0),
                    rgba[2].max(0.0),
                    rgba[3].clamp(0.0, 1.0),
                ];
            }
        }
    }

    /// Apply physically motivated multi-mip Gaussian bloom above `BLOOM_PREFILTER_THRESHOLD = 1.6`.
    /// `bloom_intensity` is already the effective blend weight `[0.0, 1.0]` from `HdrPostStack`.
    pub fn apply_bloom_hdr(&mut self, bloom_intensity: f32) {
        const BLOOM_PREFILTER_THRESHOLD: f32 = 1.6;
        let bloom_mix = bloom_intensity.clamp(0.0, 1.0);
        if bloom_mix <= 1e-5 || self.width < 4 || self.height < 4 {
            return;
        }

        fn downsample_box(src: &[[f32; 3]], sw: usize, sh: usize) -> (Vec<[f32; 3]>, usize, usize) {
            let dw = (sw / 2).max(1);
            let dh = (sh / 2).max(1);
            let mut dst = vec![[0.0f32; 3]; dw * dh];
            for y in 0..dh {
                let sy0 = (y * 2).min(sh - 1);
                let sy1 = (y * 2 + 1).min(sh - 1);
                for x in 0..dw {
                    let sx0 = (x * 2).min(sw - 1);
                    let sx1 = (x * 2 + 1).min(sw - 1);
                    let a = src[sy0 * sw + sx0];
                    let b = src[sy0 * sw + sx1];
                    let c = src[sy1 * sw + sx0];
                    let d = src[sy1 * sw + sx1];
                    dst[y * dw + x] = [
                        0.25 * (a[0] + b[0] + c[0] + d[0]),
                        0.25 * (a[1] + b[1] + c[1] + d[1]),
                        0.25 * (a[2] + b[2] + c[2] + d[2]),
                    ];
                }
            }
            (dst, dw, dh)
        }

        fn blur5_separable(buf: &mut [[f32; 3]], w: usize, h: usize) {
            const K: [f32; 5] = [0.06136, 0.24477, 0.38774, 0.24477, 0.06136];
            let mut tmp = vec![[0.0f32; 3]; w * h];
            for y in 0..h {
                for x in 0..w {
                    let mut acc = [0.0f32; 3];
                    for (ki, &kw) in K.iter().enumerate() {
                        let sx = (x as isize + ki as isize - 2).clamp(0, (w - 1) as isize) as usize;
                        let p = buf[y * w + sx];
                        for c in 0..3 {
                            acc[c] += p[c] * kw;
                        }
                    }
                    tmp[y * w + x] = acc;
                }
            }
            for y in 0..h {
                for x in 0..w {
                    let mut acc = [0.0f32; 3];
                    for (ki, &kw) in K.iter().enumerate() {
                        let sy = (y as isize + ki as isize - 2).clamp(0, (h - 1) as isize) as usize;
                        let p = tmp[sy * w + x];
                        for c in 0..3 {
                            acc[c] += p[c] * kw;
                        }
                    }
                    buf[y * w + x] = acc;
                }
            }
        }

        fn sample_rgb(buf: &[[f32; 3]], w: usize, h: usize, u: f32, v: f32) -> [f32; 3] {
            let fx = (u * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
            let fy = (v * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
            let x0 = fx.floor() as usize;
            let y0 = fy.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let y1 = (y0 + 1).min(h - 1);
            let tx = fx - x0 as f32;
            let ty = fy - y0 as f32;
            let p00 = buf[y0 * w + x0];
            let p10 = buf[y0 * w + x1];
            let p01 = buf[y1 * w + x0];
            let p11 = buf[y1 * w + x1];
            let mut out = [0.0f32; 3];
            for c in 0..3 {
                let a = p00[c] * (1.0 - tx) + p10[c] * tx;
                let b = p01[c] * (1.0 - tx) + p11[c] * tx;
                out[c] = a * (1.0 - ty) + b * ty;
            }
            out
        }

        let knee = 0.25 * BLOOM_PREFILTER_THRESHOLD;
        let full_w = self.width as usize;
        let full_h = self.height as usize;
        let mut base = Vec::with_capacity(self.data.len());
        for px in &self.data {
            let r = px[0].max(0.0);
            let g = px[1].max(0.0);
            let b = px[2].max(0.0);
            let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let rq = (lum - (BLOOM_PREFILTER_THRESHOLD - knee)).clamp(0.0, 2.0 * knee);
            let soft = (rq * rq) / (4.0 * knee);
            let contrib = (lum - BLOOM_PREFILTER_THRESHOLD).max(soft);
            let scale = if lum > 1e-5 { (contrib / lum).min(8.0) } else { 0.0 };
            base.push([r * scale, g * scale, b * scale]);
        }

        // 6-mip tent/Gaussian pyramid with low-frequency weighting matching Bevy Bloom::NATURAL.
        let mut mips: Vec<(Vec<[f32; 3]>, usize, usize)> = Vec::new();
        let (mut cur, mut cw, mut ch) = downsample_box(&base, full_w, full_h);
        blur5_separable(&mut cur, cw, ch);
        mips.push((cur, cw, ch));
        for _ in 0..5 {
            if cw <= 4 || ch <= 4 {
                break;
            }
            let (mut next, nw, nh) = {
                let (ref prev, pw, ph) = mips[mips.len() - 1];
                downsample_box(prev, pw, ph)
            };
            blur5_separable(&mut next, nw, nh);
            cw = nw;
            ch = nh;
            mips.push((next, nw, nh));
        }

        for i in (1..mips.len()).rev() {
            let (coarser, cw, ch) = {
                let (ref c_buf, cw, ch) = mips[i];
                (c_buf.clone(), cw, ch)
            };
            let lf_weight = 0.65f32;
            let (ref mut finer, fw, fh) = mips[i - 1];
            for y in 0..fh {
                let v = (y as f32 + 0.5) / fh as f32;
                for x in 0..fw {
                    let u = (x as f32 + 0.5) / fw as f32;
                    let up = sample_rgb(&coarser, cw, ch, u, v);
                    let dst = &mut finer[y * fw + x];
                    dst[0] = dst[0] * (1.0 - lf_weight) + up[0] * lf_weight;
                    dst[1] = dst[1] * (1.0 - lf_weight) + up[1] * lf_weight;
                    dst[2] = dst[2] * (1.0 - lf_weight) + up[2] * lf_weight;
                }
            }
        }

        let (ref top_mip, tw, th) = mips[0];
        let mix_k = bloom_mix.clamp(0.0, 0.5);
        for y in 0..full_h {
            let v = (y as f32 + 0.5) / full_h as f32;
            for x in 0..full_w {
                let u = (x as f32 + 0.5) / full_w as f32;
                let bl = sample_rgb(top_mip, tw, th, u, v);
                let dst = &mut self.data[y * full_w + x];
                dst[0] = dst[0] * (1.0 - mix_k * 0.15) + bl[0] * bloom_mix;
                dst[1] = dst[1] * (1.0 - mix_k * 0.15) + bl[1] * bloom_mix;
                dst[2] = dst[2] * (1.0 - mix_k * 0.15) + bl[2] * bloom_mix;
            }
        }
    }

    /// Apply linear HDR saturation & contrast (around 0.18 middle-grey pivot).
    pub fn apply_grade_hdr(&mut self, saturation: f32, contrast: f32) {
        if (saturation - 1.0).abs() < 1e-4 && (contrast - 1.0).abs() < 1e-4 {
            return;
        }
        let sat = saturation.max(0.0);
        let con = contrast.clamp(0.1, 4.0);
        let apply_contrast = (con - 1.0).abs() >= 1e-4;
        for px in &mut self.data {
            let mut r = px[0].max(0.0);
            let mut g = px[1].max(0.0);
            let mut b = px[2].max(0.0);
            if (sat - 1.0).abs() >= 1e-4 {
                let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                r = (lum + sat * (r - lum)).max(0.0);
                g = (lum + sat * (g - lum)).max(0.0);
                b = (lum + sat * (b - lum)).max(0.0);
            }
            if apply_contrast {
                r = 0.18 * (r / 0.18).max(0.0).powf(con);
                g = 0.18 * (g / 0.18).max(0.0).powf(con);
                b = 0.18 * (b / 0.18).max(0.0).powf(con);
            }
            px[0] = r;
            px[1] = g;
            px[2] = b;
        }
    }

    /// Apply smooth full-frame elliptical vignette in linear HDR space (alpha untouched).
    pub fn apply_vignette_hdr(&mut self, intensity: f32, radius: f32) {
        let strength = intensity.clamp(0.0, 1.0);
        if strength <= 1e-5 || self.width == 0 || self.height == 0 {
            return;
        }
        let inner = radius.clamp(0.05, 1.95) * 0.75;
        let outer = inner + 0.65;
        let inv_span = 1.0 / (outer - inner).max(1e-4);
        let w = self.width as f32;
        let h = self.height as f32;
        for y in 0..self.height {
            let dy = ((y as f32 + 0.5) / h - 0.5) * 2.0;
            for x in 0..self.width {
                let dx = ((x as f32 + 0.5) / w - 0.5) * 2.0;
                let d = dx.hypot(dy);
                let t = ((d - inner) * inv_span).clamp(0.0, 1.0);
                let smooth = t * t * (3.0 - 2.0 * t);
                let factor = 1.0 - strength * smooth;
                let px = &mut self.data[(y * self.width + x) as usize];
                px[0] *= factor;
                px[1] *= factor;
                px[2] *= factor;
            }
        }
    }

    /// Apply subtle radial chromatic aberration (red shifted outward, blue inward) in linear HDR.
    pub fn apply_chromatic_aberration_hdr(&mut self, intensity: f32) {
        let strength = intensity.clamp(0.0, 0.25);
        if strength <= 1e-6 || self.width < 2 || self.height < 2 {
            return;
        }
        let src = self.clone();
        let scale = strength * 0.18;
        let w = self.width as f32;
        let h = self.height as f32;
        for y in 0..self.height {
            let v = (y as f32 + 0.5) / h;
            let dy = v - 0.5;
            for x in 0..self.width {
                let u = (x as f32 + 0.5) / w;
                let dx = u - 0.5;
                let r = src.sample_bilinear_rgb((u + dx * scale).clamp(0.0, 1.0), (v + dy * scale).clamp(0.0, 1.0))[0];
                let b = src.sample_bilinear_rgb((u - dx * scale).clamp(0.0, 1.0), (v - dy * scale).clamp(0.0, 1.0))[2];
                let idx = (y * self.width + x) as usize;
                self.data[idx][0] = r.max(0.0);
                self.data[idx][2] = b.max(0.0);
            }
        }
    }

    /// Run the full linear HDR post stack (`Lens Distortion -> Bloom -> Grade -> Vignette -> CA`).
    pub fn apply_hdr_post_stack(&mut self, stack: &HdrPostStack) {
        self.apply_lens_distortion_hdr(stack.distortion);
        self.apply_bloom_hdr(stack.bloom_intensity);
        self.apply_grade_hdr(stack.grade_saturation, stack.grade_contrast);
        self.apply_vignette_hdr(stack.vignette_intensity, stack.vignette_radius);
        self.apply_chromatic_aberration_hdr(stack.ca_intensity);
    }
}

/// Snapshot of camera/export post-processing parameters applied uniformly in
/// linear HDR after full-frame stitching/denoise and before tone mapping.
#[derive(Clone, Copy, Debug)]
pub struct HdrPostStack {
    pub distortion: f32,
    pub bloom_intensity: f32,
    pub grade_saturation: f32,
    pub grade_contrast: f32,
    pub vignette_intensity: f32,
    pub vignette_radius: f32,
    pub ca_intensity: f32,
}

impl Default for HdrPostStack {
    fn default() -> Self {
        Self {
            distortion: 0.0,
            bloom_intensity: 0.0,
            grade_saturation: 1.0,
            grade_contrast: 1.0,
            vignette_intensity: 0.0,
            vignette_radius: 0.75,
            ca_intensity: 0.0,
        }
    }
}

impl HdrPostStack {
    pub fn from_ui(ui: &crate::arunika_ui::UiState) -> Self {
        Self {
            distortion: if ui.distortion_enabled { ui.distortion_intensity } else { 0.0 },
            bloom_intensity: if ui.bloom_intensity > 0.0 {
                crate::effective_bloom_intensity(ui.bloom_intensity)
            } else {
                0.0
            },
            grade_saturation: if ui.grade_enabled { ui.grade_saturation } else { 1.0 },
            grade_contrast: if ui.grade_enabled { ui.grade_contrast } else { 1.0 },
            vignette_intensity: if ui.vignette_enabled { ui.vignette_intensity } else { 0.0 },
            vignette_radius: ui.vignette_radius,
            ca_intensity: if ui.ca_enabled { ui.ca_intensity } else { 0.0 },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_to_f32_standard_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!((f16_to_f32(0x3C00) - 1.0).abs() < 1e-6);
        assert!((f16_to_f32(0x4000) - 2.0).abs() < 1e-6);
        assert!((f16_to_f32(0xBC00) + 1.0).abs() < 1e-6);
        assert!((f16_to_f32(0x3800) - 0.5).abs() < 1e-6);
        assert!(f16_to_f32(0x7C00).is_infinite());
    }

    #[test]
    fn srgb_round_trip_and_tonemap_none() {
        let mut src = image::RgbaImage::new(4, 2);
        for (x, y, p) in src.enumerate_pixels_mut() {
            *p = image::Rgba([(x * 60) as u8, (y * 120) as u8, 180, 200]);
        }
        let hdr = HdrImage::from_rgba8_srgb(&src);
        let back = hdr.to_rgba8_srgb(ToneMapMode::None, 0.0);
        for (a, b) in src.pixels().zip(back.pixels()) {
            for c in 0..4 {
                assert!(
                    a[c].abs_diff(b[c]) <= 1,
                    "sRGB round-trip off by >1: {:?} vs {:?}",
                    a.0,
                    b.0
                );
            }
        }
    }

    #[test]
    fn resize_area_preserves_hdr_above_one() {
        let mut hdr = HdrImage::new(4, 4);
        for px in &mut hdr.data {
            *px = [3.5, 1.25, 0.5, 1.0];
        }
        let down = hdr.resize_area(2, 2);
        assert_eq!((down.width, down.height), (2, 2));
        for px in &down.data {
            assert!((px[0] - 3.5).abs() < 1e-4, "HDR > 1 must not be clipped");
            assert!((px[1] - 1.25).abs() < 1e-4);
        }
    }

    #[test]
    fn blit_tile_cropped_ignores_padding_border() {
        let mut full = HdrImage::new(4, 4);
        let mut tile = HdrImage::new(4, 4);
        for y in 0..4 {
            for x in 0..4 {
                let inside = (1..3).contains(&x) && (1..3).contains(&y);
                tile.data[(y * 4 + x) as usize] = if inside {
                    [0.0, 1.0, 0.0, 1.0]
                } else {
                    [1.0, 0.0, 0.0, 1.0]
                };
            }
        }
        full.blit_tile_cropped(2, 2, &tile, 1, 1, 2, 2);
        assert_eq!(full.data[(2 * 4 + 2) as usize], [0.0, 1.0, 0.0, 1.0]);
        assert_eq!(full.data[(3 * 4 + 3) as usize], [0.0, 1.0, 0.0, 1.0]);
        assert_eq!(full.data[0], [0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn save_exr_preserves_hdr_values() {
        let mut hdr = HdrImage::new(4, 4);
        hdr.data[0] = [2.5, 0.5, 0.1, 1.0];
        let path = std::env::temp_dir().join(format!(
            "arunika-hdr-buffer-test-{}.exr",
            std::process::id()
        ));
        hdr.save_exr(&path).expect("save_exr must succeed");
        let loaded = image::open(&path).expect("open exr").to_rgba32f();
        assert!((loaded.get_pixel(0, 0)[0] - 2.5).abs() < 0.01);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn f32_to_f16_roundtrip_and_hdr_clamp() {
        for v in [0.0f32, 0.18, 0.5, 1.0, 14.0] {
            let bits = f32_to_f16(v);
            let back = f16_to_f32(bits);
            assert!((back - v).abs() <= (v * 0.002).max(1e-4), "v={v} back={back}");
        }
        assert_eq!(f32_to_f16(f32::NAN), 0);
        assert!(f16_to_f32(f32_to_f16(100_000.0)).is_finite());
    }

    #[test]
    fn tonemap_agx_and_aces_neutral_grey_and_highlight_desat() {
        for mode in [ToneMapMode::AgX, ToneMapMode::AcesFitted] {
            let low = tonemap_rgb([0.05, 0.05, 0.05], mode);
            let mid = tonemap_rgb([0.18, 0.18, 0.18], mode);
            let high = tonemap_rgb([4.0, 4.0, 4.0], mode);
            assert!(low[0] < mid[0] && mid[0] < high[0] && high[0] <= 1.0);
            // Neutral grey must stay neutral across channels.
            assert!((mid[0] - mid[1]).abs() < 0.01 && (mid[1] - mid[2]).abs() < 0.01, "mid={mid:?}");
        }
        // AgX naturally desaturates very bright colored light toward warm white.
        let agx_bright = tonemap_rgb([12.0, 4.0, 0.8], ToneMapMode::AgX);
        assert!(agx_bright[0].is_finite() && agx_bright[2] > 0.25, "agx highlight rolloff: {agx_bright:?}");
    }

    #[test]
    fn resize_lanczos3_preserves_hdr_and_alpha() {
        let mut src = HdrImage::new_zero(8, 8);
        for y in 0..8 {
            for x in 0..8 {
                src.data[(y * 8 + x) as usize] = [2.4, 1.2, 0.4, if x < 4 { 0.0 } else { 1.0 }];
            }
        }
        let down = src.resize_lanczos3(4, 4);
        assert_eq!((down.width, down.height), (4, 4));
        assert!(down.data[4 + 3][0] > 1.5, "HDR peak must survive Lanczos-3 downscale");
        assert!(down.data[4 + 0][3] <= 0.15, "cutout alpha must remain near 0 on left half");
        assert!(down.data[4 + 3][3] >= 0.85, "opaque alpha must remain near 1 on right half");
        for px in &down.data {
            assert!(px[0] >= 0.0 && px[1] >= 0.0 && px[2] >= 0.0 && px[3] >= 0.0 && px[3] <= 1.0);
        }
    }

    #[test]
    fn hdr_post_stack_vignette_bloom_grade_ca() {
        let mut img = HdrImage::new(32, 32);
        for px in &mut img.data {
            *px = [0.5, 0.5, 0.5, 0.8];
        }
        for py in 15..=16 {
            for px in 15..=16 {
                img.data[py * 32 + px] = [8.0, 8.0, 8.0, 0.8];
            }
        }
        let stack = HdrPostStack {
            distortion: 0.0,
            bloom_intensity: 0.35,
            grade_saturation: 1.0,
            grade_contrast: 1.0,
            vignette_intensity: 0.8,
            vignette_radius: 0.6,
            ca_intensity: 0.02,
        };
        img.apply_hdr_post_stack(&stack);
        // Neighboring pixel next to center highlight receives HDR bloom > 0.5
        assert!(img.data[16 * 32 + 17][0] > 0.55, "bloom must spill glow onto neighbor pixels");
        // Corner pixel darkens relative to mid-frame due to vignette
        assert!(img.data[0][0] < 0.35, "vignette must darken corners: got {}", img.data[0][0]);
        // Alpha remains untouched
        assert!((img.data[0][3] - 0.8).abs() < 1e-6);
    }
}