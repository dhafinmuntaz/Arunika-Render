//! Pre-filtered GGX specular PMREM and cosine-convolved diffuse irradiance
//! cubemap builder for Bevy 0.20 (`TextureDataOrder::MipMajor`, `Rgba16Float`).
//!
//! Generating smooth multi-mip PMREM maps eliminates dotted firefly noise in
//! rough/glossy reflections from both procedural GeoSky and HDRI panoramas.

use crate::render_engine::buffer::{f16_to_f32, f32_to_f16};
use bevy::asset::RenderAssetUsages;
use bevy::image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
use bevy::prelude::*;
use bevy::render::render_resource::{
    Extent3d, TextureDataOrder, TextureDimension, TextureFormat, TextureViewDescriptor,
    TextureViewDimension,
};
use std::f32::consts::{PI, TAU};

/// Six linear-RGB cubemap faces in `+X, -X, +Y, -Y, +Z, -Z` order.
#[derive(Clone, Debug)]
pub struct CubeFacesF32 {
    pub size: u32,
    pub faces: Vec<Vec<[f32; 3]>>,
}

/// Direction of a cubemap texel at `(face, u, v)` with `u, v` in `[-1, 1]`.
/// Matches `sky_cubemap` in `main.rs` and `equirect_to_cubemap` in `hdri.rs`.
#[inline]
pub fn face_uv_to_dir(face: usize, u: f32, v: f32) -> Vec3 {
    let d = match face {
        0 => Vec3::new(1.0, -v, -u),
        1 => Vec3::new(-1.0, -v, u),
        2 => Vec3::new(u, 1.0, v),
        3 => Vec3::new(u, -1.0, -v),
        4 => Vec3::new(u, -v, 1.0),
        _ => Vec3::new(-u, -v, -1.0),
    };
    d.normalize_or_zero()
}

/// Convert a unit direction vector to `(face, u, v)` with `u, v` in `[-1, 1]`.
#[inline]
fn dir_to_face_uv(dir: Vec3) -> (usize, f32, f32) {
    let ax = dir.x.abs();
    let ay = dir.y.abs();
    let az = dir.z.abs();
    if ax >= ay && ax >= az {
        let inv = 1.0 / ax.max(1e-6);
        if dir.x >= 0.0 {
            (0, -dir.z * inv, -dir.y * inv)
        } else {
            (1, dir.z * inv, -dir.y * inv)
        }
    } else if ay >= ax && ay >= az {
        let inv = 1.0 / ay.max(1e-6);
        if dir.y >= 0.0 {
            (2, dir.x * inv, dir.z * inv)
        } else {
            (3, dir.x * inv, -dir.z * inv)
        }
    } else {
        let inv = 1.0 / az.max(1e-6);
        if dir.z >= 0.0 {
            (4, dir.x * inv, -dir.y * inv)
        } else {
            (5, -dir.x * inv, -dir.y * inv)
        }
    }
}

/// Bilinearly sample a `CubeFacesF32` along `dir`.
pub fn sample_cube_bilinear(cube: &CubeFacesF32, dir: Vec3) -> [f32; 3] {
    let s = cube.size.max(1);
    let (face, u, v) = dir_to_face_uv(dir);
    let face_buf = &cube.faces[face.min(5)];
    if s == 1 {
        return face_buf[0];
    }
    let sf = s as f32;
    let px = ((u * 0.5 + 0.5) * sf - 0.5).clamp(0.0, sf - 1.0);
    let py = ((v * 0.5 + 0.5) * sf - 0.5).clamp(0.0, sf - 1.0);
    let x0 = px.floor() as u32;
    let y0 = py.floor() as u32;
    let x1 = (x0 + 1).min(s - 1);
    let y1 = (y0 + 1).min(s - 1);
    let fx = px - x0 as f32;
    let fy = py - y0 as f32;

    let su = s as usize;
    let c00 = face_buf[(y0 as usize) * su + (x0 as usize)];
    let c10 = face_buf[(y0 as usize) * su + (x1 as usize)];
    let c01 = face_buf[(y1 as usize) * su + (x0 as usize)];
    let c11 = face_buf[(y1 as usize) * su + (x1 as usize)];

    let mut out = [0.0f32; 3];
    for k in 0..3 {
        let top = c00[k] * (1.0 - fx) + c10[k] * fx;
        let bot = c01[k] * (1.0 - fx) + c11[k] * fx;
        out[k] = top * (1.0 - fy) + bot * fy;
    }
    out
}

/// 2x2 box-filter downsample of a `CubeFacesF32` down to `(size / 2).max(1)`.
pub fn downsample_cube(src: &CubeFacesF32) -> CubeFacesF32 {
    let s = src.size.max(1);
    let dst_s = (s / 2).max(1);
    if dst_s == s {
        return src.clone();
    }
    let su = s as usize;
    let du = dst_s as usize;
    let mut faces = Vec::with_capacity(6);
    for f in 0..6 {
        let sbuf = &src.faces[f];
        let mut dbuf = vec![[0.0f32; 3]; du * du];
        for y in 0..du {
            let sy0 = (y * 2).min(su - 1);
            let sy1 = (sy0 + 1).min(su - 1);
            for x in 0..du {
                let sx0 = (x * 2).min(su - 1);
                let sx1 = (sx0 + 1).min(su - 1);
                let p00 = sbuf[sy0 * su + sx0];
                let p10 = sbuf[sy0 * su + sx1];
                let p01 = sbuf[sy1 * su + sx0];
                let p11 = sbuf[sy1 * su + sx1];
                dbuf[y * du + x] = [
                    0.25 * (p00[0] + p10[0] + p01[0] + p11[0]),
                    0.25 * (p00[1] + p10[1] + p01[1] + p11[1]),
                    0.25 * (p00[2] + p10[2] + p01[2] + p11[2]),
                ];
            }
        }
        faces.push(dbuf);
    }
    CubeFacesF32 { size: dst_s, faces }
}

/// Decode a packed 6-face `Rgba16Float` cubemap buffer into `CubeFacesF32`.
pub fn cube_faces_from_rgba16f(rgba16f: &[u8], size: u32) -> CubeFacesF32 {
    let s = size.max(1);
    let face_texels = (s * s) as usize;
    let face_bytes = face_texels * 8;
    let mut faces = Vec::with_capacity(6);
    for f in 0..6 {
        let mut buf = vec![[0.0f32; 3]; face_texels];
        let base_off = f * face_bytes;
        if base_off + face_bytes <= rgba16f.len() {
            for i in 0..face_texels {
                let off = base_off + i * 8;
                let r = f16_to_f32(u16::from_le_bytes([rgba16f[off], rgba16f[off + 1]]));
                let g = f16_to_f32(u16::from_le_bytes([rgba16f[off + 2], rgba16f[off + 3]]));
                let b = f16_to_f32(u16::from_le_bytes([rgba16f[off + 4], rgba16f[off + 5]]));
                buf[i] = [
                    if r.is_finite() { r.max(0.0) } else { 0.0 },
                    if g.is_finite() { g.max(0.0) } else { 0.0 },
                    if b.is_finite() { b.max(0.0) } else { 0.0 },
                ];
            }
        }
        faces.push(buf);
    }
    CubeFacesF32 { size: s, faces }
}

#[inline]
fn clamp_faces(src: &CubeFacesF32, max_radiance: f32) -> CubeFacesF32 {
    if max_radiance <= 0.0 {
        return src.clone();
    }
    let faces = src
        .faces
        .iter()
        .map(|buf| {
            buf.iter()
                .map(|c| {
                    [
                        c[0].clamp(0.0, max_radiance),
                        c[1].clamp(0.0, max_radiance),
                        c[2].clamp(0.0, max_radiance),
                    ]
                })
                .collect()
        })
        .collect();
    CubeFacesF32 { size: src.size, faces }
}

#[inline]
fn radical_inverse_vdc(mut bits: u32) -> f32 {
    bits = bits.rotate_right(16);
    bits = ((bits & 0x5555_5555) << 1) | ((bits & 0xAAAA_AAAA) >> 1);
    bits = ((bits & 0x3333_3333) << 2) | ((bits & 0xCCCC_CCCC) >> 2);
    bits = ((bits & 0x0F0F_0F0F) << 4) | ((bits & 0xF0F0_F0F0) >> 4);
    bits = ((bits & 0x00FF_00FF) << 8) | ((bits & 0xFF00_FF00) >> 8);
    (bits as f32) * 2.328_306_4e-10
}

#[inline]
fn ggx_d(n_dot_h: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    a2 / (PI * denom * denom).max(1e-7)
}

#[inline]
fn sample_pyramid(pyramid: &[CubeFacesF32], mip: f32, dir: Vec3) -> [f32; 3] {
    let max_idx = pyramid.len().saturating_sub(1);
    let clamped = mip.clamp(0.0, max_idx as f32);
    let m0 = clamped.floor() as usize;
    let m1 = (m0 + 1).min(max_idx);
    let frac = clamped - m0 as f32;
    let c0 = sample_cube_bilinear(&pyramid[m0], dir);
    if m0 == m1 || frac <= 1e-4 {
        return c0;
    }
    let c1 = sample_cube_bilinear(&pyramid[m1], dir);
    [
        c0[0] + (c1[0] - c0[0]) * frac,
        c0[1] + (c1[1] - c0[1]) * frac,
        c0[2] + (c1[2] - c0[2]) * frac,
    ]
}

fn build_pyramid(clamped_base: &CubeFacesF32) -> Vec<CubeFacesF32> {
    let mut pyramid = vec![clamped_base.clone()];
    while pyramid.last().map_or(1, |c| c.size) > 1 {
        let next = downsample_cube(pyramid.last().unwrap());
        pyramid.push(next);
    }
    pyramid
}

fn cube_from_pyramid_or_resample(pyramid: &[CubeFacesF32], target_size: u32) -> CubeFacesF32 {
    if let Some(found) = pyramid.iter().find(|c| c.size == target_size) {
        return found.clone();
    }
    let src = &pyramid[0];
    let s = target_size.max(1);
    let mut faces = Vec::with_capacity(6);
    for f in 0..6 {
        let mut buf = vec![[0.0f32; 3]; (s * s) as usize];
        for y in 0..s {
            let v = (y as f32 + 0.5) / s as f32 * 2.0 - 1.0;
            for x in 0..s {
                let u = (x as f32 + 0.5) / s as f32 * 2.0 - 1.0;
                let dir = face_uv_to_dir(f, u, v);
                buf[(y * s + x) as usize] = sample_cube_bilinear(src, dir);
            }
        }
        faces.push(buf);
    }
    CubeFacesF32 { size: s, faces }
}

fn write_face_f16(face_buf: &[[f32; 3]], dst: &mut [u8], one_f16: [u8; 2]) {
    for (i, rgb) in face_buf.iter().enumerate() {
        let off = i * 8;
        for k in 0..3 {
            let b = f32_to_f16(rgb[k]).to_le_bytes();
            dst[off + k * 2] = b[0];
            dst[off + k * 2 + 1] = b[1];
        }
        dst[off + 6] = one_f16[0];
        dst[off + 7] = one_f16[1];
    }
}

fn make_cube_image(
    size: u32,
    mip_count: u32,
    data: Vec<u8>,
    data_order: TextureDataOrder,
) -> Image {
    let mut img = Image::new(
        Extent3d { width: size, height: size, depth_or_array_layers: 6 },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba16Float,
        RenderAssetUsages::RENDER_WORLD,
    );
    img.data_order = data_order;
    img.texture_descriptor.mip_level_count = mip_count.max(1);
    img.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        ..default()
    });
    img.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::ClampToEdge,
        address_mode_v: ImageAddressMode::ClampToEdge,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        ..default()
    });
    img
}

/// Build a GGX pre-filtered specular PMREM cubemap (`TextureDataOrder::MipMajor`,
/// `Rgba16Float`) from `base`. Radiance is clamped to `max_radiance` when `> 0.0`
/// to prevent bright HDRI sun spikes from sparking dotted reflection fireflies.
pub fn build_ggx_pmrem_image(
    base: &CubeFacesF32,
    target_size: u32,
    mip_count: u32,
    max_radiance: f32,
) -> Image {
    let target_size = target_size.max(1);
    let max_mips = (32 - target_size.leading_zeros()).max(1);
    let mip_count = mip_count.clamp(1, max_mips);
    let clamped = clamp_faces(base, max_radiance);
    let pyramid = build_pyramid(&clamped);
    let base_res = pyramid[0].size.max(1) as f32;
    let sa_texel = 4.0 * PI / (6.0 * base_res * base_res);

    let mut total_bytes = 0usize;
    for m in 0..mip_count {
        let ms = (target_size >> m).max(1) as usize;
        total_bytes += ms * ms * 6 * 8;
    }
    let mut data = Vec::with_capacity(total_bytes);
    let one_f16 = f32_to_f16(1.0).to_le_bytes();

    // Mip 0: crisp clamped environment at target_size.
    let mip0 = cube_from_pyramid_or_resample(&pyramid, target_size);
    for f in 0..6 {
        let mut face_bytes = vec![0u8; (target_size * target_size * 8) as usize];
        write_face_f16(&mip0.faces[f], &mut face_bytes, one_f16);
        data.extend_from_slice(&face_bytes);
    }

    // Mips 1..mip_count: filtered GGX importance sampling per roughness band.
    for m in 1..mip_count {
        let ms = (target_size >> m).max(1);
        let roughness = if mip_count > 1 {
            (m as f32 / (mip_count - 1) as f32).clamp(0.05, 1.0)
        } else {
            0.05
        };
        let alpha = roughness * roughness;
        let alpha2 = alpha * alpha;
        let n_samples: u32 = if m <= 2 { 32 } else { 48 };
        let inv_n = 1.0 / n_samples as f32;

        // Precompute Hammersley tangent-space half-vectors once per mip level.
        let mut h_samples = Vec::with_capacity(n_samples as usize);
        for i in 0..n_samples {
            let u1 = (i as f32 + 0.5) * inv_n;
            let u2 = radical_inverse_vdc(i);
            let cos_theta = ((1.0 - u2) / (1.0 + (alpha2 - 1.0) * u2).max(1e-6))
                .clamp(0.0, 1.0)
                .sqrt();
            let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
            let phi = TAU * u1;
            let h_tan = Vec3::new(phi.cos() * sin_theta, phi.sin() * sin_theta, cos_theta);
            let pdf = ggx_d(cos_theta.max(1e-4), alpha) * 0.25;
            let sa_sample = 1.0 / (n_samples as f32 * pdf).max(1e-6);
            let sample_mip = (0.5 * (sa_sample / sa_texel).log2()).max(0.0);
            h_samples.push((h_tan, sample_mip));
        }

        let face_bytes = (ms * ms * 8) as usize;
        let mut level_bytes = vec![0u8; face_bytes * 6];
        let pyr_ref = &pyramid;
        let samples_ref = &h_samples;

        std::thread::scope(|scope| {
            for (face, face_slice) in level_bytes.chunks_mut(face_bytes).enumerate() {
                scope.spawn(move || {
                    for y in 0..ms {
                        let v = (y as f32 + 0.5) / ms as f32 * 2.0 - 1.0;
                        for x in 0..ms {
                            let u = (x as f32 + 0.5) / ms as f32 * 2.0 - 1.0;
                            let n = face_uv_to_dir(face, u, v);
                            let up = if n.z.abs() < 0.999 { Vec3::Z } else { Vec3::X };
                            let tangent = up.cross(n).normalize();
                            let bitangent = n.cross(tangent);

                            let mut acc = [0.0f32; 3];
                            let mut w_sum = 0.0f32;
                            for &(h_tan, sample_mip) in samples_ref {
                                let h = (tangent * h_tan.x + bitangent * h_tan.y + n * h_tan.z)
                                    .normalize();
                                let n_dot_h = n.dot(h);
                                let l = (2.0 * n_dot_h * h - n).normalize();
                                let n_dot_l = n.dot(l);
                                if n_dot_l > 0.0 {
                                    let c = sample_pyramid(pyr_ref, sample_mip, l);
                                    acc[0] += c[0] * n_dot_l;
                                    acc[1] += c[1] * n_dot_l;
                                    acc[2] += c[2] * n_dot_l;
                                    w_sum += n_dot_l;
                                }
                            }
                            let inv_w = if w_sum > 1e-6 { 1.0 / w_sum } else { 0.0 };
                            let off = ((y * ms + x) * 8) as usize;
                            for k in 0..3 {
                                let b = f32_to_f16(acc[k] * inv_w).to_le_bytes();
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

        data.extend_from_slice(&level_bytes);
    }

    make_cube_image(target_size, mip_count, data, TextureDataOrder::MipMajor)
}

/// Build a cosine-weighted diffuse irradiance cubemap (`Rgba16Float`, 1 mip)
/// from `base`.
pub fn build_diffuse_irradiance_image(
    base: &CubeFacesF32,
    out_size: u32,
    max_radiance: f32,
) -> Image {
    let out_size = out_size.max(1);
    let mut clamped = clamp_faces(base, max_radiance);
    while clamped.size > 32 {
        clamped = downsample_cube(&clamped);
    }

    // 64 Fibonacci hemisphere directions weighted by cos(theta) (= local z).
    const N_SAMPLES: usize = 64;
    let golden = PI * (3.0 - 5.0_f32.sqrt());
    let mut hemi_dirs = Vec::with_capacity(N_SAMPLES);
    for i in 0..N_SAMPLES {
        // Cosine-weighted Fibonacci disk -> unit hemisphere z = sqrt(1 - r^2).
        let r2 = (i as f32 + 0.5) / N_SAMPLES as f32;
        let r = r2.sqrt();
        let theta = i as f32 * golden;
        let z = (1.0 - r2).max(0.0).sqrt();
        hemi_dirs.push(Vec3::new(r * theta.cos(), r * theta.sin(), z));
    }

    let face_bytes = (out_size * out_size * 8) as usize;
    let mut data = vec![0u8; face_bytes * 6];
    let one_f16 = f32_to_f16(1.0).to_le_bytes();
    let src_ref = &clamped;
    let dirs_ref = &hemi_dirs;

    std::thread::scope(|scope| {
        for (face, face_slice) in data.chunks_mut(face_bytes).enumerate() {
            scope.spawn(move || {
                for y in 0..out_size {
                    let v = (y as f32 + 0.5) / out_size as f32 * 2.0 - 1.0;
                    for x in 0..out_size {
                        let u = (x as f32 + 0.5) / out_size as f32 * 2.0 - 1.0;
                        let n = face_uv_to_dir(face, u, v);
                        let up = if n.z.abs() < 0.999 { Vec3::Z } else { Vec3::X };
                        let tangent = up.cross(n).normalize();
                        let bitangent = n.cross(tangent);

                        let mut acc = [0.0f32; 3];
                        let mut w_sum = 0.0f32;
                        for &d in dirs_ref {
                            let l = (tangent * d.x + bitangent * d.y + n * d.z).normalize();
                            let w = d.z.max(0.0);
                            if w > 0.0 {
                                let c = sample_cube_bilinear(src_ref, l);
                                acc[0] += c[0] * w;
                                acc[1] += c[1] * w;
                                acc[2] += c[2] * w;
                                w_sum += w;
                            }
                        }
                        let inv_w = if w_sum > 1e-6 { 1.0 / w_sum } else { 0.0 };
                        let off = ((y * out_size + x) * 8) as usize;
                        for k in 0..3 {
                            let b = f32_to_f16(acc[k] * inv_w).to_le_bytes();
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

    make_cube_image(out_size, 1, data, TextureDataOrder::default())
}

/// Complete HDRI IBL asset bundle produced off-thread for `sync_sky_mode`.
pub struct HdriIblData {
    pub skybox: Image,
    pub specular_pmrem: Image,
    pub diffuse_irradiance: Image,
}

/// Decode an equirectangular HDRI/panorama on a background thread and prefilter
/// its 512px visible skybox, 256px 6-mip GGX specular PMREM (clamped to
/// `max_radiance = 30.0`), and 32px cosine-convolved diffuse irradiance.
pub fn build_hdri_ibl(path: &std::path::Path) -> Result<HdriIblData, String> {
    let eq = crate::hdri::load_equirect(path)?;
    let cube = crate::hdri::equirect_to_cubemap(&eq, 512);
    let faces = cube_faces_from_rgba16f(&cube.rgba16f, cube.size);
    let specular_pmrem = build_ggx_pmrem_image(&faces, 256, 6, 30.0);
    let diffuse_irradiance = build_diffuse_irradiance_image(&faces, 32, 30.0);
    let skybox = make_cube_image(cube.size, 1, cube.rgba16f, TextureDataOrder::default());
    Ok(HdriIblData { skybox, specular_pmrem, diffuse_irradiance })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn constant_cube(size: u32, color: [f32; 3]) -> CubeFacesF32 {
        let len = (size * size) as usize;
        CubeFacesF32 { size, faces: vec![vec![color; len]; 6] }
    }

    fn read_mip_major_texel(
        img: &Image,
        base_size: u32,
        mip: u32,
        face: usize,
        x: u32,
        y: u32,
    ) -> [f32; 3] {
        let data = img.data.as_ref().expect("pmrem data");
        let mut offset = 0usize;
        for m in 0..mip {
            let ms = (base_size >> m).max(1) as usize;
            offset += ms * ms * 6 * 8;
        }
        let ms = (base_size >> mip).max(1) as usize;
        offset += face * ms * ms * 8 + (y as usize * ms + x as usize) * 8;
        [
            f16_to_f32(u16::from_le_bytes([data[offset], data[offset + 1]])),
            f16_to_f32(u16::from_le_bytes([data[offset + 2], data[offset + 3]])),
            f16_to_f32(u16::from_le_bytes([data[offset + 4], data[offset + 5]])),
        ]
    }

    #[test]
    fn pmrem_uniform_color_preserves_energy_and_byte_layout() {
        let col = [0.5, 0.25, 0.75];
        let cube = constant_cube(32, col);
        let pmrem = build_ggx_pmrem_image(&cube, 32, 6, 0.0);
        assert_eq!(pmrem.texture_descriptor.mip_level_count, 6);
        assert_eq!(pmrem.data_order, TextureDataOrder::MipMajor);

        let expected_bytes: usize = (0..6u32)
            .map(|m| {
                let ms = (32u32 >> m).max(1) as usize;
                ms * ms * 6 * 8
            })
            .sum();
        assert_eq!(pmrem.data.as_ref().unwrap().len(), expected_bytes);

        for mip in 0..6u32 {
            let px = read_mip_major_texel(&pmrem, 32, mip, 0, 0, 0);
            for k in 0..3 {
                assert!(
                    (px[k] - col[k]).abs() < 0.02,
                    "mip {mip} ch {k}: got {}, expected {}",
                    px[k],
                    col[k]
                );
            }
        }

        let diff = build_diffuse_irradiance_image(&cube, 16, 0.0);
        let dpx = read_mip_major_texel(&diff, 16, 0, 2, 4, 4);
        for k in 0..3 {
            assert!(
                (dpx[k] - col[k]).abs() < 0.02,
                "diffuse ch {k}: got {}, expected {}",
                dpx[k],
                col[k]
            );
        }
    }

    #[test]
    fn pmrem_spike_blur_reduces_peak_monotonically() {
        let mut cube = constant_cube(32, [0.1, 0.1, 0.1]);
        // Single bright texel spike on face 0 (+X).
        cube.faces[0][16 * 32 + 16] = [10.0, 10.0, 10.0];
        let pmrem = build_ggx_pmrem_image(&cube, 32, 6, 0.0);

        let mut peaks = Vec::new();
        for mip in 0..6u32 {
            let ms = (32u32 >> mip).max(1);
            let mut max_r = 0.0f32;
            for f in 0..6 {
                for y in 0..ms {
                    for x in 0..ms {
                        max_r = max_r.max(read_mip_major_texel(&pmrem, 32, mip, f, x, y)[0]);
                    }
                }
            }
            peaks.push(max_r);
        }
        assert!(peaks[0] > 9.0, "mip 0 keeps sharp spike: {}", peaks[0]);
        for m in 1..peaks.len() {
            assert!(
                peaks[m] <= peaks[m - 1] + 0.01,
                "peak must decrease from mip {} ({}) to mip {} ({})",
                m - 1,
                peaks[m - 1],
                m,
                peaks[m]
            );
        }
        assert!(peaks[5] < peaks[0] * 0.25, "mip 5 blurred well below mip 0: {:?}", peaks);
    }
}
