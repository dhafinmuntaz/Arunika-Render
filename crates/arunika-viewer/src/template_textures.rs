//! Procedural seamless PBR texture generator for all 12 Material Templates
//! and 8 calibrated Architectural PBR Presets, plus live UV Scale / Rotate /
//! Flow Speed control.
//!
//! - All 8 `Arch:*` presets generate `1024x1024` seamless tileable PBR maps
//!   (Base Color + Roughness + Normal [+ AO]) with full mip chains and 8x
//!   anisotropic Repeat filtering.
//! - Multi-threaded row synthesis (`std::thread::scope`) keeps first-click
//!   preset creation sub-100ms with zero external downloads.

use crate::arunika_ui::{notify, MatEntry, ModelMaterials, UiState};
use bevy::asset::{AssetId, RenderAssetUsages};
use bevy::math::Affine2;
use bevy::prelude::*;
use bevy::render::render_resource::TextureFormat;
use std::collections::{HashMap, HashSet};
use std::f32::consts::TAU;
use std::sync::{mpsc, Arc, Mutex};

pub(crate) const LEGACY_TEX_SIZE: usize = 512;
pub(crate) const ARCH_TEX_SIZE: usize = 1024;

/// Architectural PBR Presets (name, short chip label, description).
pub(crate) const ARCH_MATERIAL_PRESETS: &[(&str, &str, &str)] = &[
    ("Arch:Concrete", "Concrete", "Exposed matte cast concrete with subtle formwork"),
    ("Arch:OakWood", "Oak Wood", "Warm natural oak wood planks (satin matte)"),
    ("Arch:Marble", "Marble", "Soft cloudy Carrara marble with subtle veining"),
    ("Arch:Brick", "Brick", "Running-bond matte terracotta brick with sandy mortar"),
    ("Arch:Aluminum", "Aluminum", "Smooth brushed anodized architectural aluminum"),
    ("Arch:BrushedSteel", "Brushed Steel", "Fine anisotropic brushed stainless steel"),
    ("Arch:LowEGlass", "Low-E Glass", "Clear architectural low-E glazing (IOR 1.52)"),
    ("Arch:FrostedGlass", "Frosted Glass", "Translucent micro-etched privacy frosted glass"),
    ("Arch:Plaster", "Plaster", "Warm matte Venetian troweled stucco plaster"),
    ("Arch:Slate", "Slate", "Dark cleft architectural slate stone tiles"),
    ("Arch:LinenFabric", "Linen", "Woven architectural upholstery / drape linen fabric"),
    ("Arch:CalmWater", "Calm Water", "Clear tranquil pool/feature water with gentle ripples"),
];

#[derive(Clone)]
pub(crate) struct TemplateTexturePack {
    pub base: Option<Handle<Image>>,
    pub base_has_alpha: bool,
    pub normal: Option<Handle<Image>>,
    pub roughness: Option<Handle<Image>>,
    pub ao: Option<Handle<Image>>,
    pub depth: Option<Handle<Image>>,
    pub override_albedo_white: bool,
    pub parallax_scale: Option<f32>,
    pub double_sided: Option<bool>,
    pub thickness: Option<f32>,
    pub clearcoat_roughness_override: Option<f32>,
}

#[derive(Resource, Default)]
pub(crate) struct TemplateTextureCache {
    packs: HashMap<&'static str, TemplateTexturePack>,
    generated_ids: HashSet<AssetId<Image>>,
    applied_template: HashMap<AssetId<StandardMaterial>, String>,
    applied_arch_preset: HashMap<AssetId<StandardMaterial>, Option<String>>,
    applied_uv_sig: HashMap<AssetId<StandardMaterial>, (u32, u32)>,
}

impl TemplateTextureCache {
    pub(crate) fn is_generated(&self, h: &Option<Handle<Image>>) -> bool {
        h.as_ref().map_or(false, |x| self.generated_ids.contains(&x.id()))
    }

    pub(crate) fn clear_if_generated(&self, slot: &mut Option<Handle<Image>>) -> bool {
        if self.is_generated(slot) {
            *slot = None;
            true
        } else {
            false
        }
    }

    fn get_or_build(
        &mut self,
        name: &'static str,
        images: &mut Assets<Image>,
    ) -> TemplateTexturePack {
        if let Some(pack) = self.packs.get(name) {
            return pack.clone();
        }
        let built = build_template_pack(name, images);
        for opt in [
            &built.base,
            &built.normal,
            &built.roughness,
            &built.ao,
            &built.depth,
        ] {
            if let Some(h) = opt {
                self.generated_ids.insert(h.id());
            }
        }
        self.packs.insert(name, built.clone());
        built
    }

    fn insert_from_images(
        &mut self,
        name: &'static str,
        imgs: TemplateTexImages,
        images: &mut Assets<Image>,
    ) -> TemplateTexturePack {
        let add_opt = |im: Option<Image>, imgs_asset: &mut Assets<Image>| im.map(|i| imgs_asset.add(i));
        let pack = TemplateTexturePack {
            base: add_opt(imgs.base, images),
            base_has_alpha: imgs.base_has_alpha,
            normal: add_opt(imgs.normal, images),
            roughness: add_opt(imgs.roughness, images),
            ao: add_opt(imgs.ao, images),
            depth: add_opt(imgs.depth, images),
            override_albedo_white: imgs.override_albedo_white,
            parallax_scale: imgs.parallax_scale,
            double_sided: imgs.double_sided,
            thickness: imgs.thickness,
            clearcoat_roughness_override: imgs.clearcoat_roughness_override,
        };
        for h in [
            &pack.base,
            &pack.normal,
            &pack.roughness,
            &pack.ao,
            &pack.depth,
        ]
        .into_iter()
        .flatten()
        {
            self.generated_ids.insert(h.id());
        }
        self.packs.insert(name, pack.clone());
        pack
    }

    fn detach_generated_from(&self, entry: &mut MatEntry) {
        if self.clear_if_generated(&mut entry.base_tex) {
            entry.base_has_alpha = false;
        }
        let n_cleared = self.clear_if_generated(&mut entry.normal_tex);
        let ns_cleared = self.clear_if_generated(&mut entry.normal_src_tex);
        if n_cleared || ns_cleared {
            entry.normal_auto = false;
        }
        if self.clear_if_generated(&mut entry.rough_src_tex) {
            entry.rough_auto = false;
            entry.metal_rough_dirty = true;
        }
        let _ = self.clear_if_generated(&mut entry.occlusion_tex);
        if self.clear_if_generated(&mut entry.occlusion_src_tex) {
            entry.ao_auto = false;
        }
        if self.clear_if_generated(&mut entry.depth_tex) {
            entry.depth_auto = false;
            entry.parallax_scale = 0.0;
        }
    }
}

pub(crate) fn canonical_template_name(s: &str) -> Option<&'static str> {
    match s {
        "Subsurface scattering" => Some("Subsurface scattering"),
        "Transparent" => Some("Transparent"),
        "Water" => Some("Water"),
        "Flowing Water" => Some("Flowing Water"),
        "Car Paint" => Some("Car Paint"),
        "Displacement" => Some("Displacement"),
        "Cloth" => Some("Cloth"),
        "Custom Alpha" => Some("Custom Alpha"),
        "Multimedia" => Some("Multimedia"),
        "Foliage" => Some("Foliage"),
        "Grass" => Some("Grass"),
        "Arch:Concrete" => Some("Arch:Concrete"),
        "Arch:OakWood" => Some("Arch:OakWood"),
        "Arch:Marble" => Some("Arch:Marble"),
        "Arch:Brick" => Some("Arch:Brick"),
        "Arch:Aluminum" => Some("Arch:Aluminum"),
        "Arch:BrushedSteel" => Some("Arch:BrushedSteel"),
        "Arch:LowEGlass" => Some("Arch:LowEGlass"),
        "Arch:FrostedGlass" => Some("Arch:FrostedGlass"),
        "Arch:Plaster" => Some("Arch:Plaster"),
        "Arch:Slate" => Some("Arch:Slate"),
        "Arch:LinenFabric" => Some("Arch:LinenFabric"),
        "Arch:CalmWater" => Some("Arch:CalmWater"),
        _ => None,
    }
}

pub(crate) fn make_image_mipmapped(size: usize, data: Vec<u8>, srgb: bool) -> Image {
    let format = if srgb {
        TextureFormat::Rgba8UnormSrgb
    } else {
        TextureFormat::Rgba8Unorm
    };
    let mut img = if let Some(rgba) = image::RgbaImage::from_raw(size as u32, size as u32, data.clone()) {
        crate::image_with_mips(rgba, format, crate::repeat_sampler())
    } else {
        let mut fallback = Image::new(
            bevy::render::render_resource::Extent3d {
                width: size as u32,
                height: size as u32,
                depth_or_array_layers: 1,
            },
            bevy::render::render_resource::TextureDimension::D2,
            data,
            format,
            RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
        );
        fallback.sampler = crate::repeat_sampler();
        fallback
    };
    img.sampler = crate::repeat_sampler();
    img
}

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

#[inline]
fn hash2_periodic(ix: i32, iy: i32, period: i32, seed: u32) -> f32 {
    let p = period.max(1);
    let px = ix.rem_euclid(p) as u32;
    let py = iy.rem_euclid(p) as u32;
    let h = hash_u32(px.wrapping_mul(374_761_393) ^ py.wrapping_mul(668_265_263) ^ seed);
    (h as f32) * (1.0 / u32::MAX as f32)
}

#[inline]
fn smooth5(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
pub(crate) fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Smooth 2D periodic gradient noise in [0, 1] (zero grid-axis blockiness).
pub(crate) fn periodic_grad_noise(u: f32, v: f32, period: i32, seed: u32) -> f32 {
    let p = period.max(1);
    let x = u * p as f32;
    let y = v * p as f32;
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - ix as f32;
    let fy = y - iy as f32;
    let grad_dot = |gx: i32, gy: i32, dx: f32, dy: f32| -> f32 {
        let ang = hash2_periodic(gx, gy, p, seed) * TAU;
        ang.cos() * dx + ang.sin() * dy
    };
    let n00 = grad_dot(ix, iy, fx, fy);
    let n10 = grad_dot(ix + 1, iy, fx - 1.0, fy);
    let n01 = grad_dot(ix, iy + 1, fx, fy - 1.0);
    let n11 = grad_dot(ix + 1, iy + 1, fx - 1.0, fy - 1.0);
    let sx = smooth5(fx);
    let sy = smooth5(fy);
    let ab = n00 + (n10 - n00) * sx;
    let cd = n01 + (n11 - n01) * sx;
    ((ab + (cd - ab) * sy) * 0.7071 + 0.5).clamp(0.0, 1.0)
}

pub(crate) fn periodic_grad_fbm(u: f32, v: f32, base_period: i32, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    let mut p = base_period.max(1);
    for o in 0..octaves {
        sum += amp * periodic_grad_noise(u, v, p, seed.wrapping_add(o * 1619));
        norm += amp;
        amp *= 0.5;
        p *= 2;
    }
    if norm > 0.0 { sum / norm } else { 0.5 }
}

/// Seamless tileable Voronoi returning (f1, f2, cell_hash) for aggregate stones & slate clefts.
pub(crate) fn periodic_voronoi(u: f32, v: f32, cells_x: i32, cells_y: i32, seed: u32) -> (f32, f32, f32) {
    let cx = cells_x.max(1);
    let cy = cells_y.max(1);
    let px = u * cx as f32;
    let py = v * cy as f32;
    let ix = px.floor() as i32;
    let iy = py.floor() as i32;
    let mut f1 = 10.0f32;
    let mut f2 = 10.0f32;
    let mut best_hash = 0.5f32;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let nx = ix + dx;
            let ny = iy + dy;
            let wx = nx.rem_euclid(cx) as u32;
            let wy = ny.rem_euclid(cy) as u32;
            let h0 = hash_u32(wx.wrapping_mul(374_761_393) ^ wy.wrapping_mul(668_265_263) ^ seed);
            let h1 = hash_u32(h0 ^ 0x9e37_79b9);
            let ox = (h0 as f32) * (1.0 / u32::MAX as f32) * 0.8 + 0.1;
            let oy = (h1 as f32) * (1.0 / u32::MAX as f32) * 0.8 + 0.1;
            let ddx = (nx as f32 + ox) - px;
            let ddy = (ny as f32 + oy) - py;
            let d = (ddx * ddx + ddy * ddy).sqrt();
            if d < f1 {
                f2 = f1;
                f1 = d;
                best_hash = (hash_u32(h1 ^ 0x85eb_ca6b) as f32) * (1.0 / u32::MAX as f32);
            } else if d < f2 {
                f2 = d;
            }
        }
    }
    (f1, f2, best_hash)
}

#[inline]
fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Multi-threaded periodic RGBA + height + optional roughness synthesis across CPU cores.
pub(crate) fn synthesize_tiled_pbr<F>(size: usize, pixel_fn: F) -> (Vec<u8>, Vec<f32>, Vec<u8>)
where
    F: Fn(usize, usize, f32, f32) -> ([f32; 4], f32, f32) + Sync,
{
    let total = size * size;
    let mut base = vec![255u8; total * 4];
    let mut height = vec![0.5f32; total];
    let mut rough = vec![255u8; total * 4];
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(size)
        .max(1);
    let rows_per = (size + threads - 1) / threads;
    let inv_s = 1.0 / size as f32;

    std::thread::scope(|scope| {
        let mut base_rem = base.as_mut_slice();
        let mut h_rem = height.as_mut_slice();
        let mut r_rem = rough.as_mut_slice();
        for t in 0..threads {
            let y0 = t * rows_per;
            if y0 >= size {
                break;
            }
            let y1 = (y0 + rows_per).min(size);
            let rows = y1 - y0;
            let (b_chunk, b_rest) = base_rem.split_at_mut(rows * size * 4);
            let (h_chunk, h_rest) = h_rem.split_at_mut(rows * size);
            let (r_chunk, r_rest) = r_rem.split_at_mut(rows * size * 4);
            base_rem = b_rest;
            h_rem = h_rest;
            r_rem = r_rest;
            let pfn = &pixel_fn;
            scope.spawn(move || {
                for dy in 0..rows {
                    let y = y0 + dy;
                    let v = y as f32 * inv_s;
                    let row_off = dy * size;
                    for x in 0..size {
                        let u = x as f32 * inv_s;
                        let (rgba, h_val, r_val) = pfn(x, y, u, v);
                        let p_idx = (row_off + x) * 4;
                        b_chunk[p_idx] = to_u8(rgba[0]);
                        b_chunk[p_idx + 1] = to_u8(rgba[1]);
                        b_chunk[p_idx + 2] = to_u8(rgba[2]);
                        b_chunk[p_idx + 3] = to_u8(rgba[3]);
                        h_chunk[row_off + x] = h_val.clamp(0.0, 1.0);
                        let ru8 = to_u8(r_val);
                        r_chunk[p_idx] = ru8;
                        r_chunk[p_idx + 1] = ru8;
                        r_chunk[p_idx + 2] = ru8;
                        r_chunk[p_idx + 3] = 255;
                    }
                }
            });
        }
    });

    (base, height, rough)
}

pub(crate) fn normal_from_heightfield(size: usize, height: &[f32], strength: f32) -> Vec<u8> {
    let mut out = vec![0u8; size * size * 4];
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(size)
        .max(1);
    let rows_per = (size + threads - 1) / threads;

    std::thread::scope(|scope| {
        let mut out_rem = out.as_mut_slice();
        for t in 0..threads {
            let y0 = t * rows_per;
            if y0 >= size {
                break;
            }
            let y1 = (y0 + rows_per).min(size);
            let rows = y1 - y0;
            let (chunk, rest) = out_rem.split_at_mut(rows * size * 4);
            out_rem = rest;
            scope.spawn(move || {
                for dy in 0..rows {
                    let y = y0 + dy;
                    let ym = (y + size - 1) % size;
                    let yp = (y + 1) % size;
                    for x in 0..size {
                        let xm = (x + size - 1) % size;
                        let xp = (x + 1) % size;
                        let tl = height[ym * size + xm];
                        let t_h = height[ym * size + x];
                        let tr = height[ym * size + xp];
                        let l = height[y * size + xm];
                        let r = height[y * size + xp];
                        let bl = height[yp * size + xm];
                        let b = height[yp * size + x];
                        let br = height[yp * size + xp];

                        let dx = (tr + 2.0 * r + br) - (tl + 2.0 * l + bl);
                        let dy_v = (bl + 2.0 * b + br) - (tl + 2.0 * t_h + tr);
                        let n = Vec3::new(-dx * strength, dy_v * strength, 1.0).normalize();
                        let idx = (dy * size + x) * 4;
                        chunk[idx] = to_u8(n.x * 0.5 + 0.5);
                        chunk[idx + 1] = to_u8(n.y * 0.5 + 0.5);
                        chunk[idx + 2] = to_u8(n.z * 0.5 + 0.5);
                        chunk[idx + 3] = 255;
                    }
                }
            });
        }
    });
    out
}

fn depth_from_heightfield(height: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(height.len() * 4);
    for &h in height {
        let d = to_u8(1.0 - h.clamp(0.0, 1.0));
        out.extend_from_slice(&[d, d, d, 255]);
    }
    out
}

fn ao_from_heightfield(height: &[f32], floor: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(height.len() * 4);
    for &h in height {
        let v = (floor + (1.0 - floor) * h.clamp(0.0, 1.0)).clamp(0.0, 1.0);
        let b = to_u8(v);
        out.extend_from_slice(&[b, b, b, 255]);
    }
    out
}

/// Apply calibrated PBR scalar properties for one of the 8 Architectural Presets.
pub(crate) fn apply_arch_preset_scalars(entry: &mut MatEntry, preset_key: &str) {
    entry.opacity = 1.0;
    entry.transmission = 0.0;
    entry.subsurface = 0.0;
    entry.alpha_mask = 0.0;
    entry.clearcoat = 0.0;
    entry.unlit = false;
    entry.parallax_scale = 0.0;
    entry.anisotropy_strength = 0.0;
    entry.emissive = false;
    entry.ior = 1.5;
    entry.thickness = 0.0;
    entry.attenuation_color = [1.0, 1.0, 1.0];
    entry.attenuation_distance = 20.0;
    entry.specular_tint = [1.0, 1.0, 1.0];
    entry.specular = 0.5;
    match preset_key {
        "Arch:Concrete" => {
            entry.albedo = [1.0, 1.0, 1.0];
            entry.roughness = 0.86;
            entry.metallic = 0.0;
            entry.normal = 0.65;
            entry.ao = 0.60;
            entry.template = "Custom".to_string();
        }
        "Arch:OakWood" => {
            entry.albedo = [1.0, 1.0, 1.0];
            entry.roughness = 0.44;
            entry.metallic = 0.0;
            entry.normal = 0.55;
            entry.ao = 0.65;
            entry.template = "Custom".to_string();
        }
        "Arch:Marble" => {
            entry.albedo = [1.0, 1.0, 1.0];
            entry.roughness = 0.16;
            entry.metallic = 0.0;
            entry.clearcoat = 0.18;
            entry.normal = 0.18;
            entry.template = "Custom".to_string();
        }
        "Arch:Brick" => {
            entry.albedo = [1.0, 1.0, 1.0];
            entry.roughness = 0.90;
            entry.metallic = 0.0;
            entry.normal = 0.70;
            entry.ao = 0.65;
            entry.template = "Custom".to_string();
        }
        "Arch:Aluminum" => {
            entry.albedo = [0.90, 0.92, 0.94];
            entry.roughness = 0.26;
            entry.metallic = 0.96;
            entry.anisotropy_strength = 0.55;
            entry.normal = 0.25;
            entry.template = "Custom".to_string();
            entry.arch_preset = Some(preset_key.to_string());
        }
        "Arch:BrushedSteel" => {
            entry.albedo = [0.84, 0.86, 0.89];
            entry.roughness = 0.24;
            entry.metallic = 0.95;
            entry.anisotropy_strength = 0.72;
            entry.normal = 0.22;
            entry.template = "Custom".to_string();
            entry.arch_preset = Some(preset_key.to_string());
        }
        "Arch:LowEGlass" => {
            entry.albedo = [0.95, 0.99, 0.98];
            entry.opacity = 1.0;
            entry.roughness = 0.015;
            entry.metallic = 0.0;
            entry.transmission = 0.94;
            entry.ior = 1.52;
            entry.thickness = 0.02;
            entry.attenuation_color = [0.84, 0.95, 0.93];
            entry.attenuation_distance = 1.8;
            entry.normal = 0.05;
            entry.template = "Transparent".to_string();
            entry.arch_preset = Some(preset_key.to_string());
        }
        "Arch:FrostedGlass" => {
            entry.albedo = [0.94, 0.97, 0.98];
            entry.opacity = 1.0;
            entry.roughness = 0.28;
            entry.metallic = 0.0;
            entry.transmission = 0.85;
            entry.ior = 1.52;
            entry.thickness = 0.015;
            entry.attenuation_color = [0.90, 0.95, 0.96];
            entry.attenuation_distance = 1.2;
            entry.normal = 0.20;
            entry.template = "Transparent".to_string();
            entry.arch_preset = Some(preset_key.to_string());
        }
        "Arch:Plaster" => {
            entry.albedo = [1.0, 1.0, 1.0];
            entry.roughness = 0.90;
            entry.metallic = 0.0;
            entry.normal = 0.45;
            entry.ao = 0.50;
            entry.template = "Custom".to_string();
            entry.arch_preset = Some(preset_key.to_string());
        }
        "Arch:Slate" => {
            entry.albedo = [1.0, 1.0, 1.0];
            entry.roughness = 0.60;
            entry.metallic = 0.0;
            entry.normal = 0.75;
            entry.ao = 0.65;
            entry.template = "Custom".to_string();
            entry.arch_preset = Some(preset_key.to_string());
        }
        "Arch:LinenFabric" => {
            entry.albedo = [1.0, 1.0, 1.0];
            entry.roughness = 0.86;
            entry.metallic = 0.0;
            entry.normal = 0.45;
            entry.ao = 0.55;
            entry.template = "Custom".to_string();
            entry.arch_preset = Some(preset_key.to_string());
        }
        "Arch:CalmWater" => {
            entry.albedo = [0.82, 0.93, 0.96];
            entry.opacity = 1.0;
            entry.roughness = 0.05;
            entry.metallic = 0.0;
            entry.transmission = 0.88;
            entry.ior = 1.333;
            entry.thickness = 0.05;
            entry.attenuation_color = [0.68, 0.88, 0.90];
            entry.attenuation_distance = 3.5;
            entry.normal = 0.14;
            entry.template = "Transparent".to_string();
            entry.arch_preset = Some(preset_key.to_string());
        }
        _ => {}
    }
    if matches!(
        preset_key,
        "Arch:Concrete" | "Arch:OakWood" | "Arch:Marble" | "Arch:Brick"
    ) {
        entry.arch_preset = Some(preset_key.to_string());
    }
}

pub(crate) fn build_template_pack(
    name: &'static str,
    images: &mut Assets<Image>,
) -> TemplateTexturePack {
    let s = LEGACY_TEX_SIZE;
    let empty = TemplateTexturePack {
        base: None,
        base_has_alpha: false,
        normal: None,
        roughness: None,
        ao: None,
        depth: None,
        override_albedo_white: false,
        parallax_scale: None,
        double_sided: None,
        thickness: None,
        clearcoat_roughness_override: None,
    };

    match name {
        "Subsurface scattering" => {
            let (base, height, _) = synthesize_tiled_pbr(s, |_x, _y, u, v| {
                let warp = periodic_grad_fbm(u, v, 3, 4, 11);
                let vein = smoothstep(
                    0.35,
                    0.95,
                    ((u * 2.0 + v + warp * 1.3) * TAU).cos() * 0.5 + 0.5,
                );
                let cloud = periodic_grad_fbm(u, v, 5, 4, 29);
                let h = 0.65 * cloud + 0.35 * vein;
                let lum = 0.80 + 0.18 * h;
                ([lum, lum * 0.99, lum * 0.96, 1.0], h, 0.48)
            });
            TemplateTexturePack {
                base: Some(images.add(make_image_mipmapped(s, base, true))),
                normal: Some(images.add(make_image_mipmapped(
                    s,
                    normal_from_heightfield(s, &height, 0.9),
                    false,
                ))),
                thickness: Some(0.35),
                ..empty
            }
        }
        "Transparent" | "Arch:LowEGlass" => {
            let (_, height, _) = synthesize_tiled_pbr(s, |_x, _y, u, v| {
                let w1 = (u * 2.0 * TAU + v * TAU).sin() * 0.5 + 0.5;
                let w2 = periodic_grad_fbm(u, v, 3, 3, 47);
                ([1.0, 1.0, 1.0, 1.0], 0.30 * w1 + 0.70 * w2, 0.015)
            });
            TemplateTexturePack {
                normal: Some(images.add(make_image_mipmapped(
                    s,
                    normal_from_heightfield(s, &height, 0.06),
                    false,
                ))),
                thickness: Some(0.02),
                ..empty
            }
        }
        "Water" => {
            let (base, height, rough) = synthesize_tiled_pbr(s, |_x, _y, u, v| {
                let w1 = ((u * 4.0 + v * 2.0) * TAU).sin();
                let w2 = ((u * 3.0 - v * 5.0) * TAU).cos();
                let w3 = ((u * 7.0 + v * 6.0) * TAU).sin() * 0.5;
                let fbm = periodic_grad_fbm(u, v, 6, 4, 71) * 2.0 - 1.0;
                let h = (0.5 + 0.14 * w1 + 0.12 * w2 + 0.06 * w3 + 0.18 * fbm).clamp(0.0, 1.0);
                let rgba = [0.16 + 0.06 * h, 0.42 + 0.08 * h, 0.54 + 0.08 * h, 1.0];
                (rgba, h, 0.02)
            });
            TemplateTexturePack {
                base: Some(images.add(make_image_mipmapped(s, base, true))),
                normal: Some(images.add(make_image_mipmapped(
                    s,
                    normal_from_heightfield(s, &height, 1.2),
                    false,
                ))),
                roughness: Some(images.add(make_image_mipmapped(s, rough, false))),
                override_albedo_white: true,
                thickness: Some(0.4),
                ..empty
            }
        }
        "Flowing Water" => {
            let (base, height, rough) = synthesize_tiled_pbr(s, |_x, _y, u, v| {
                let streak = periodic_grad_fbm(u, v * 0.25, 12, 4, 97);
                let ripple = ((u * 10.0 + streak * 1.6) * TAU).sin() * 0.5 + 0.5;
                let flow = ((v * 5.0 + streak * 1.1) * TAU).cos() * 0.5 + 0.5;
                let h = (0.45 * streak + 0.35 * ripple + 0.20 * flow).clamp(0.0, 1.0);
                let foam = smoothstep(0.68, 0.92, streak * 0.65 + ripple * 0.35);
                let rgba = [
                    0.22 + 0.14 * h + 0.52 * foam,
                    0.50 + 0.14 * h + 0.38 * foam,
                    0.62 + 0.12 * h + 0.26 * foam,
                    1.0,
                ];
                (rgba, h, 0.03 + 0.25 * foam)
            });
            TemplateTexturePack {
                base: Some(images.add(make_image_mipmapped(s, base, true))),
                normal: Some(images.add(make_image_mipmapped(
                    s,
                    normal_from_heightfield(s, &height, 1.5),
                    false,
                ))),
                roughness: Some(images.add(make_image_mipmapped(s, rough, false))),
                override_albedo_white: true,
                thickness: Some(0.25),
                ..empty
            }
        }
        "Car Paint" => {
            let (base, height, _) = synthesize_tiled_pbr(s, |x, y, _u, _v| {
                let h_flake = hash2_periodic(x as i32, y as i32, s as i32, 131);
                let sparkle = if h_flake > 0.86 {
                    0.82 + (h_flake - 0.86) * 1.1
                } else {
                    0.74 + h_flake * 0.10
                };
                ([sparkle, sparkle, sparkle, 1.0], h_flake, 0.18)
            });
            TemplateTexturePack {
                base: Some(images.add(make_image_mipmapped(s, base, true))),
                normal: Some(images.add(make_image_mipmapped(
                    s,
                    normal_from_heightfield(s, &height, 0.45),
                    false,
                ))),
                clearcoat_roughness_override: Some(0.04),
                ..empty
            }
        }
        "Displacement" => {
            let (base, height, rough) = synthesize_tiled_pbr(s, |_x, _y, u, v| {
                let row = (v * 6.0).floor() as i32;
                let shift = if row % 2 == 0 { 0.0 } else { 0.5 };
                let bu = (u * 3.0 + shift).fract();
                let bv = (v * 6.0).fract();
                let mortar = (bu.min(1.0 - bu).min(bv.min(1.0 - bv)) * 14.0).clamp(0.0, 1.0);
                let grain = periodic_grad_fbm(u, v, 10, 4, 157);
                let h = (mortar * (0.55 + 0.45 * grain)).clamp(0.0, 1.0);
                let lum = 0.58 + 0.34 * h;
                ([lum, lum * 0.98, lum * 0.95, 1.0], h, 0.85 - 0.1 * h)
            });
            TemplateTexturePack {
                base: Some(images.add(make_image_mipmapped(s, base, true))),
                normal: Some(images.add(make_image_mipmapped(
                    s,
                    normal_from_heightfield(s, &height, 2.2),
                    false,
                ))),
                roughness: Some(images.add(make_image_mipmapped(s, rough, false))),
                ao: Some(images.add(make_image_mipmapped(
                    s,
                    ao_from_heightfield(&height, 0.52),
                    false,
                ))),
                depth: Some(images.add(make_image_mipmapped(
                    s,
                    depth_from_heightfield(&height),
                    false,
                ))),
                parallax_scale: Some(0.02),
                ..empty
            }
        }
        "Cloth" => {
            let (base, height, rough) = synthesize_tiled_pbr(s, |_x, _y, u, v| {
                let freq = 32.0;
                let tx = (u * freq).floor() as i32;
                let ty = (v * freq).floor() as i32;
                let fx = (u * freq).fract();
                let fy = (v * freq).fract();
                let warp = (fx * std::f32::consts::PI).sin().powf(0.65);
                let weft = (fy * std::f32::consts::PI).sin().powf(0.65);
                let weave = if (tx + ty) % 2 == 0 {
                    warp * 0.85 + weft * 0.15
                } else {
                    weft * 0.85 + warp * 0.15
                };
                let slub = periodic_grad_fbm(u, v, 8, 3, 181);
                let h = (weave * 0.78 + slub * 0.22).clamp(0.0, 1.0);
                let lum = 0.74 + 0.22 * h;
                ([lum, lum * 0.99, lum * 0.97, 1.0], h, 0.88 + 0.08 * (1.0 - h))
            });
            TemplateTexturePack {
                base: Some(images.add(make_image_mipmapped(s, base, true))),
                normal: Some(images.add(make_image_mipmapped(
                    s,
                    normal_from_heightfield(s, &height, 1.8),
                    false,
                ))),
                roughness: Some(images.add(make_image_mipmapped(s, rough, false))),
                ao: Some(images.add(make_image_mipmapped(
                    s,
                    ao_from_heightfield(&height, 0.65),
                    false,
                ))),
                double_sided: Some(true),
                ..empty
            }
        }
        "Custom Alpha" => {
            let (base, height, _) = synthesize_tiled_pbr(s, |_x, _y, u, v| {
                let cells = 10.0;
                let du = (u * cells).fract() - 0.5;
                let dv = (v * cells).fract() - 0.5;
                let dist = (du * du + dv * dv).sqrt();
                let hole_r = 0.33;
                let solid = dist >= hole_r;
                let rim = ((dist - hole_r) / 0.14).clamp(0.0, 1.0);
                let h = if solid { 0.45 + 0.55 * rim } else { 0.0 };
                let brush = 0.76 + 0.10 * periodic_grad_noise(u, v * 0.25, 24, 211);
                (
                    [brush, brush * 1.01, brush * 1.03, if solid { 1.0 } else { 0.0 }],
                    h,
                    0.5,
                )
            });
            TemplateTexturePack {
                base: Some(images.add(make_image_mipmapped(s, base, true))),
                base_has_alpha: true,
                normal: Some(images.add(make_image_mipmapped(
                    s,
                    normal_from_heightfield(s, &height, 1.8),
                    false,
                ))),
                override_albedo_white: true,
                double_sided: Some(true),
                ..empty
            }
        }
        "Multimedia" => {
            let (base, _, _) = synthesize_tiled_pbr(s, |x, y, u, v| {
                let dx = u - 0.5;
                let dy = v - 0.45;
                let glow = (1.0 - (dx * dx * 2.2 + dy * dy * 2.6).sqrt()).clamp(0.0, 1.0);
                let wave = ((u * 2.0 + v * 1.5) * TAU).sin() * 0.5 + 0.5;
                let scan = if y % 4 == 0 { 0.92 } else { 1.0 };
                let border = if x < 8 || x >= s - 8 || y < 8 || y >= s - 8 {
                    0.12
                } else {
                    1.0
                };
                (
                    [
                        (0.08 + 0.22 * glow + 0.18 * wave * glow) * scan * border,
                        (0.14 + 0.52 * glow + 0.22 * (1.0 - v) * glow) * scan * border,
                        (0.24 + 0.58 * glow + 0.15 * u) * scan * border,
                        1.0,
                    ],
                    0.5,
                    0.35,
                )
            });
            TemplateTexturePack {
                base: Some(images.add(make_image_mipmapped(s, base, true))),
                override_albedo_white: true,
                ..empty
            }
        }
        "Foliage" => {
            let (base, height, rough) = synthesize_tiled_pbr(s, |_x, _y, u, v| {
                let macro_n = periodic_grad_fbm(u, v, 6, 4, 241);
                let leaf_u = (u * 8.0 + macro_n * 0.55).fract() - 0.5;
                let leaf_v = (v * 8.0 + macro_n * 0.35).fract() - 0.5;
                let dist = (leaf_u * leaf_u * 2.4 + leaf_v * leaf_v).sqrt();
                let leaf = (1.0 - dist * 2.1).clamp(0.0, 1.0);
                let midrib = (1.0 - (leaf_u.abs() * 24.0)).clamp(0.0, 1.0) * leaf;
                let fine = periodic_grad_fbm(u, v, 24, 3, 257);
                let h = (0.35 * macro_n + 0.45 * leaf + 0.20 * fine - 0.10 * midrib).clamp(0.0, 1.0);
                (
                    [
                        0.12 + 0.16 * h + 0.06 * midrib,
                        0.28 + 0.30 * h + 0.08 * midrib,
                        0.09 + 0.10 * h,
                        1.0,
                    ],
                    h,
                    0.55 + 0.25 * (1.0 - leaf),
                )
            });
            TemplateTexturePack {
                base: Some(images.add(make_image_mipmapped(s, base, true))),
                normal: Some(images.add(make_image_mipmapped(
                    s,
                    normal_from_heightfield(s, &height, 2.0),
                    false,
                ))),
                roughness: Some(images.add(make_image_mipmapped(s, rough, false))),
                ao: Some(images.add(make_image_mipmapped(
                    s,
                    ao_from_heightfield(&height, 0.52),
                    false,
                ))),
                override_albedo_white: true,
                double_sided: Some(true),
                ..empty
            }
        }
        "Grass" => {
            let (base, height, rough) = synthesize_tiled_pbr(s, |_x, _y, u, v| {
                let patch = periodic_grad_fbm(u, v, 5, 4, 281);
                let blades_a = periodic_grad_noise(u * 2.0, v * 0.5, 32, 307);
                let blades_b = periodic_grad_noise(u * 0.5 + 0.3, v * 2.0, 32, 313);
                let tuft = (0.35 * patch + 0.35 * blades_a + 0.30 * blades_b).clamp(0.0, 1.0);
                let dry = (patch - 0.58).max(0.0) * 1.2;
                (
                    [
                        0.16 + 0.16 * tuft + 0.12 * dry,
                        0.28 + 0.28 * tuft + 0.04 * dry,
                        0.10 + 0.09 * tuft,
                        1.0,
                    ],
                    tuft,
                    0.85 + 0.10 * (1.0 - tuft),
                )
            });
            TemplateTexturePack {
                base: Some(images.add(make_image_mipmapped(s, base, true))),
                normal: Some(images.add(make_image_mipmapped(
                    s,
                    normal_from_heightfield(s, &height, 2.4),
                    false,
                ))),
                roughness: Some(images.add(make_image_mipmapped(s, rough, false))),
                ao: Some(images.add(make_image_mipmapped(
                    s,
                    ao_from_heightfield(&height, 0.45),
                    false,
                ))),
                override_albedo_white: true,
                ..empty
            }
        }
        // --- 8 Calibrated 1024x1024 Architectural PBR Presets ---
        "Arch:Concrete" => {
            let sz = ARCH_TEX_SIZE;
            let (base, height, rough) = synthesize_tiled_pbr(sz, |_x, _y, u, v| {
                let mottle = periodic_grad_fbm(u, v, 3, 5, 401);
                let silt = periodic_grad_fbm(u, v, 12, 4, 419);
                let micro = periodic_grad_noise(u, v, 64, 431);
                // Subtle architectural panel grid (2x2 formwork) + soft tie-hole dimples
                let su = (u * 2.0).fract();
                let sv = (v * 2.0).fract();
                let d_seam = su.min(1.0 - su).min(sv.min(1.0 - sv));
                let seam = smoothstep(0.004, 0.014, d_seam);
                let tu = (su - 0.15).abs().min((su - 0.85).abs());
                let tv = (sv - 0.25).abs().min((sv - 0.75).abs());
                let d_tie = (tu * tu + tv * tv).sqrt();
                let tie = smoothstep(0.012, 0.026, d_tie);
                let macro_h = 0.55 * mottle + 0.30 * silt + 0.15 * micro;
                let h = (macro_h * (0.88 + 0.12 * seam) * (0.85 + 0.15 * tie)).clamp(0.0, 1.0);
                let lum = (0.56 + 0.16 * macro_h) * (0.90 + 0.10 * seam) * (0.90 + 0.10 * tie);
                let r = (0.80 + 0.14 * (1.0 - macro_h)).clamp(0.70, 0.96);
                ([lum * 1.01, lum, lum * 0.97, 1.0], h, r)
            });
            TemplateTexturePack {
                base: Some(images.add(make_image_mipmapped(sz, base, true))),
                normal: Some(images.add(make_image_mipmapped(
                    sz,
                    normal_from_heightfield(sz, &height, 1.35),
                    false,
                ))),
                roughness: Some(images.add(make_image_mipmapped(sz, rough, false))),
                ao: Some(images.add(make_image_mipmapped(
                    sz,
                    ao_from_heightfield(&height, 0.76),
                    false,
                ))),
                override_albedo_white: true,
                ..empty
            }
        }
        "Arch:OakWood" => {
            let sz = ARCH_TEX_SIZE;
            let (base, height, rough) = synthesize_tiled_pbr(sz, |_x, _y, u, v| {
                // 6 horizontal planks with staggered butt joints (no harsh sine stripes)
                let planks = 6.0;
                let p_idx = (v * planks).floor() as i32;
                let pv = (v * planks).fract();
                let stagger = hash2_periodic(0, p_idx, 16, 443) * 0.75;
                let u_stagger = (u * 2.0 + stagger).fract();
                let b_idx = (u * 2.0 + stagger).floor() as i32;
                let v_groove = smoothstep(0.008, 0.025, pv.min(1.0 - pv));
                let h_groove = smoothstep(0.004, 0.015, u_stagger.min(1.0 - u_stagger));
                let seam = v_groove.min(h_groove);

                let plank_seed = ((p_idx.rem_euclid(64) as u32) * 193)
                    ^ ((b_idx.rem_euclid(64) as u32) * 977)
                    ^ 461;
                let plank_tone = 0.91 + 0.16 * hash2_periodic(b_idx, p_idx, 32, 449);
                let su = (u * 0.5 + hash2_periodic(p_idx, 1, 16, 457)).fract();
                let sv = (v * 3.0 + hash2_periodic(p_idx, 2, 16, 463)).fract();
                // Stretched anisotropic wood grain & fine vessel pores
                let streak = periodic_grad_fbm(su, (sv * 8.0).fract(), 4, 5, plank_seed);
                let ring_warp = periodic_grad_fbm(su, sv, 3, 3, plank_seed + 37);
                let broad = smoothstep(
                    0.25,
                    0.75,
                    periodic_grad_noise((su + ring_warp * 0.12).fract(), (sv * 4.0 + ring_warp * 0.25).fract(), 6, plank_seed + 71),
                );
                let pore = periodic_grad_noise(su, (sv * 16.0).fract(), 32, plank_seed + 109);
                let grain = (0.50 * streak + 0.35 * broad + 0.15 * pore).clamp(0.0, 1.0);
                let h = (grain * (0.28 + 0.72 * seam)).clamp(0.0, 1.0);
                let g = (0.70 + 0.30 * grain) * plank_tone * (0.55 + 0.45 * seam);
                let r = (0.38 + 0.16 * (1.0 - grain) + 0.25 * (1.0 - seam)).clamp(0.30, 0.85);
                ([0.66 * g, 0.48 * g, 0.30 * g, 1.0], h, r)
            });
            TemplateTexturePack {
                base: Some(images.add(make_image_mipmapped(sz, base, true))),
                normal: Some(images.add(make_image_mipmapped(
                    sz,
                    normal_from_heightfield(sz, &height, 1.25),
                    false,
                ))),
                roughness: Some(images.add(make_image_mipmapped(sz, rough, false))),
                ao: Some(images.add(make_image_mipmapped(
                    sz,
                    ao_from_heightfield(&height, 0.72),
                    false,
                ))),
                override_albedo_white: true,
                ..empty
            }
        }
        "Arch:Marble" => {
            let sz = ARCH_TEX_SIZE;
            let (base, height, rough) = synthesize_tiled_pbr(sz, |_x, _y, u, v| {
                // Soft cloudy calcite + double domain-warped subtle veins (zero Sharpie lines)
                let cloud_a = periodic_grad_fbm(u, v, 3, 5, 503);
                let cloud_b = periodic_grad_fbm((u + 0.37).fract(), (v + 0.19).fract(), 4, 4, 521);
                let wx = (u + (cloud_a - 0.5) * 0.34).rem_euclid(1.0);
                let wy = (v + (cloud_b - 0.5) * 0.34).rem_euclid(1.0);
                let f_vein1 = periodic_grad_fbm(wx, wy, 3, 5, 541);
                let vein1 = smoothstep(0.06, 0.0, (f_vein1 - 0.52).abs()) * 0.55;
                let wx2 = (u * 2.0 + (cloud_b - 0.5) * 0.28).rem_euclid(1.0);
                let wy2 = (v * 2.0 + (cloud_a - 0.5) * 0.28).rem_euclid(1.0);
                let f_vein2 = periodic_grad_fbm(wx2, wy2, 4, 4, 557);
                let vein2 = smoothstep(0.04, 0.0, (f_vein2 - 0.48).abs()) * 0.30;
                let vein = (vein1 + vein2).clamp(0.0, 0.72);
                let calcite = 0.89 + 0.06 * cloud_a - 0.04 * cloud_b;
                let r_c = (calcite - vein * 0.28).clamp(0.45, 0.96);
                let g_c = (calcite * 0.99 - vein * 0.29).clamp(0.45, 0.96);
                let b_c = (calcite * 0.975 - vein * 0.30).clamp(0.45, 0.96);
                let h = (0.75 + 0.15 * cloud_a - 0.18 * vein).clamp(0.0, 1.0);
                let r = (0.12 + 0.12 * vein + 0.05 * (1.0 - cloud_b)).clamp(0.08, 0.32);
                ([r_c, g_c, b_c, 1.0], h, r)
            });
            TemplateTexturePack {
                base: Some(images.add(make_image_mipmapped(sz, base, true))),
                normal: Some(images.add(make_image_mipmapped(
                    sz,
                    normal_from_heightfield(sz, &height, 0.45),
                    false,
                ))),
                roughness: Some(images.add(make_image_mipmapped(sz, rough, false))),
                override_albedo_white: true,
                clearcoat_roughness_override: Some(0.05),
                ..empty
            }
        }
        "Arch:Brick" => {
            let sz = ARCH_TEX_SIZE;
            let (base, height, rough) = synthesize_tiled_pbr(sz, |_x, _y, u, v| {
                // 8 courses x 4 bricks running bond with organic mortar joints
                let rows = 8.0;
                let cols = 4.0;
                let edge_warp = (periodic_grad_fbm(u, v, 16, 3, 547) - 0.5) * 0.018;
                let row = (v * rows).floor() as i32;
                let shift = if row.rem_euclid(2) == 0 { 0.0 } else { 0.5 };
                let bv = ((v + edge_warp * 0.5) * rows).rem_euclid(1.0);
                let col = ((u + edge_warp * 0.5) * cols + shift).floor() as i32;
                let bu = ((u + edge_warp * 0.5) * cols + shift).rem_euclid(1.0);

                // Mortar thickness ~ 0.06..0.09 normalized joint
                let mortar_edge = smoothstep(0.032, 0.072, bv.min(1.0 - bv))
                    .min(smoothstep(0.018, 0.042, bu.min(1.0 - bu)));
                let b_var = 0.88 + 0.24 * hash2_periodic(col, row, 16, 563);
                let kiln_warm = hash2_periodic(col + 3, row + 5, 16, 571);
                let clay_tex = periodic_grad_fbm(u, v, 16, 4, 577);
                let fine_grit = periodic_grad_noise(u, v, 64, 587);
                let face_tex = 0.72 * clay_tex + 0.28 * fine_grit;
                let h = (0.28 * face_tex + 0.72 * mortar_edge * (0.65 + 0.35 * face_tex))
                    .clamp(0.0, 1.0);

                // Matte natural clay terracotta + ochre variation + light lime mortar
                let br_r = (0.54 * b_var * (0.85 + 0.24 * face_tex) + 0.06 * kiln_warm).clamp(0.18, 0.76);
                let br_g = (0.29 * b_var * (0.84 + 0.24 * face_tex) + 0.05 * kiln_warm).clamp(0.10, 0.52);
                let br_b = (0.21 * b_var * (0.84 + 0.22 * face_tex)).clamp(0.08, 0.42);
                let m_lum = 0.63 + 0.12 * fine_grit;
                let red = m_lum + (br_r - m_lum) * mortar_edge;
                let green = m_lum * 0.98 + (br_g - m_lum * 0.98) * mortar_edge;
                let blue = m_lum * 0.94 + (br_b - m_lum * 0.94) * mortar_edge;
                let r = (0.84 + 0.11 * (1.0 - face_tex) + 0.04 * (1.0 - mortar_edge))
                    .clamp(0.80, 0.98);
                ([red, green, blue, 1.0], h, r)
            });
            TemplateTexturePack {
                base: Some(images.add(make_image_mipmapped(sz, base, true))),
                normal: Some(images.add(make_image_mipmapped(
                    sz,
                    normal_from_heightfield(sz, &height, 1.8),
                    false,
                ))),
                roughness: Some(images.add(make_image_mipmapped(sz, rough, false))),
                ao: Some(images.add(make_image_mipmapped(
                    sz,
                    ao_from_heightfield(&height, 0.62),
                    false,
                ))),
                override_albedo_white: true,
                ..empty
            }
        }
        "Arch:Aluminum" => {
            let sz = ARCH_TEX_SIZE;
            let (base, height, rough) = synthesize_tiled_pbr(sz, |_x, _y, u, v| {
                // Smooth horizontal brushed anodized streaks (gentle contrast, zero TV static)
                let streak_a = periodic_grad_noise(u * 0.125, v, 128, 593);
                let streak_b = periodic_grad_noise((u * 0.25 + 0.5).fract(), v, 256, 599);
                let broad = periodic_grad_fbm(u, v, 3, 3, 607);
                let brush = (0.50 * streak_a + 0.35 * streak_b + 0.15 * broad).clamp(0.0, 1.0);
                let lum = 0.81 + 0.07 * brush;
                let r = (0.22 + 0.10 * brush).clamp(0.18, 0.36);
                ([lum * 0.985, lum * 0.995, lum * 1.01, 1.0], brush, r)
            });
            TemplateTexturePack {
                base: Some(images.add(make_image_mipmapped(sz, base, true))),
                normal: Some(images.add(make_image_mipmapped(
                    sz,
                    normal_from_heightfield(sz, &height, 0.45),
                    false,
                ))),
                roughness: Some(images.add(make_image_mipmapped(sz, rough, false))),
                ..empty
            }
        }
        "Arch:Plaster" => {
            let sz = ARCH_TEX_SIZE;
            let (base, height, rough) = synthesize_tiled_pbr(sz, |_x, _y, u, v| {
                let trowel = periodic_grad_fbm(u, v, 4, 4, 617);
                let swirl = periodic_grad_noise(
                    (u + (trowel - 0.5) * 0.18).rem_euclid(1.0),
                    (v + (trowel - 0.5) * 0.18).rem_euclid(1.0),
                    8,
                    629,
                );
                let sand = periodic_grad_noise(u, v, 64, 631);
                let h = (0.52 * trowel + 0.30 * swirl + 0.18 * sand).clamp(0.0, 1.0);
                let lum = 0.82 + 0.10 * h;
                let r = (0.84 + 0.10 * (1.0 - trowel)).clamp(0.78, 0.96);
                ([lum, lum * 0.985, lum * 0.955, 1.0], h, r)
            });
            TemplateTexturePack {
                base: Some(images.add(make_image_mipmapped(sz, base, true))),
                normal: Some(images.add(make_image_mipmapped(
                    sz,
                    normal_from_heightfield(sz, &height, 1.05),
                    false,
                ))),
                roughness: Some(images.add(make_image_mipmapped(sz, rough, false))),
                ao: Some(images.add(make_image_mipmapped(
                    sz,
                    ao_from_heightfield(&height, 0.82),
                    false,
                ))),
                override_albedo_white: true,
                ..empty
            }
        }
        "Arch:Slate" => {
            let sz = ARCH_TEX_SIZE;
            let (base, height, rough) = synthesize_tiled_pbr(sz, |_x, _y, u, v| {
                // 4x3 staggered dark cleft stone tiles
                let rows = 3.0;
                let cols = 4.0;
                let row = (v * rows).floor() as i32;
                let shift = if row.rem_euclid(2) == 0 { 0.0 } else { 0.5 };
                let tv = (v * rows).fract();
                let col = (u * cols + shift).floor() as i32;
                let tu = (u * cols + shift).fract();
                let grout = smoothstep(0.008, 0.022, tv.min(1.0 - tv))
                    .min(smoothstep(0.006, 0.018, tu.min(1.0 - tu)));

                let tile_tone = 0.84 + 0.30 * hash2_periodic(col, row, 16, 647);
                let (v1, v2, _) = periodic_voronoi(u, v, 6, 4, 653);
                let strata = (v2 - v1).clamp(0.0, 0.5) * 1.4;
                let cleft = periodic_grad_fbm(u, (v * 2.0).fract(), 6, 5, 661);
                let surface = (0.65 * cleft + 0.35 * strata).clamp(0.0, 1.0);
                let h = (grout * (0.35 + 0.65 * surface)).clamp(0.0, 1.0);
                let lum = (0.21 + 0.14 * surface) * tile_tone * (0.62 + 0.38 * grout);
                let r = (0.48 + 0.24 * (1.0 - surface) + 0.18 * (1.0 - grout)).clamp(0.42, 0.88);
                ([lum * 0.94, lum * 0.98, lum * 1.06, 1.0], h, r)
            });
            TemplateTexturePack {
                base: Some(images.add(make_image_mipmapped(sz, base, true))),
                normal: Some(images.add(make_image_mipmapped(
                    sz,
                    normal_from_heightfield(sz, &height, 1.7),
                    false,
                ))),
                roughness: Some(images.add(make_image_mipmapped(sz, rough, false))),
                ao: Some(images.add(make_image_mipmapped(
                    sz,
                    ao_from_heightfield(&height, 0.65),
                    false,
                ))),
                override_albedo_white: true,
                ..empty
            }
        }
        "Arch:BrushedSteel" => {
            let sz = ARCH_TEX_SIZE;
            let (base, height, rough) = synthesize_tiled_pbr(sz, |_x, _y, u, v| {
                let grain = periodic_grad_fbm(u * 0.25, (v * 32.0).fract(), 2, 16, 701);
                let streak = periodic_grad_noise(u * 0.5, v, 48, 709);
                let h = (0.5 + 0.32 * (grain - 0.5) + 0.18 * (streak - 0.5)).clamp(0.0, 1.0);
                let lum = 0.72 + 0.10 * h;
                let r = (0.20 + 0.10 * (1.0 - h)).clamp(0.14, 0.34);
                ([lum * 0.96, lum * 0.98, lum, 1.0], h, r)
            });
            TemplateTexturePack {
                base: Some(images.add(make_image_mipmapped(sz, base, true))),
                normal: Some(images.add(make_image_mipmapped(
                    sz,
                    normal_from_heightfield(sz, &height, 0.65),
                    false,
                ))),
                roughness: Some(images.add(make_image_mipmapped(sz, rough, false))),
                override_albedo_white: false,
                ..empty
            }
        }
        "Arch:FrostedGlass" => {
            let sz = ARCH_TEX_SIZE;
            let (_base, height, rough) = synthesize_tiled_pbr(sz, |_x, _y, u, v| {
                let etch = periodic_grad_fbm(u, v, 24, 24, 733);
                let h = etch.clamp(0.0, 1.0);
                let r = (0.22 + 0.14 * etch).clamp(0.16, 0.40);
                ([0.95, 0.98, 0.99, 1.0], h, r)
            });
            TemplateTexturePack {
                normal: Some(images.add(make_image_mipmapped(
                    sz,
                    normal_from_heightfield(sz, &height, 0.55),
                    false,
                ))),
                roughness: Some(images.add(make_image_mipmapped(sz, rough, false))),
                thickness: Some(0.015),
                ..empty
            }
        }
        "Arch:LinenFabric" => {
            let sz = ARCH_TEX_SIZE;
            let (base, height, rough) = synthesize_tiled_pbr(sz, |_x, _y, u, v| {
                let warp = (u * 96.0 * TAU).sin() * 0.5 + 0.5;
                let weft = (v * 96.0 * TAU).sin() * 0.5 + 0.5;
                let weave = ((u * 48.0).floor() + (v * 48.0).floor()) as i32;
                let thread = if weave.rem_euclid(2) == 0 { warp } else { weft };
                let slub = periodic_grad_fbm(u, v, 8, 8, 761);
                let h = (0.65 * thread + 0.35 * slub).clamp(0.0, 1.0);
                let tone = 0.68 + 0.16 * h;
                let r = (0.80 + 0.12 * (1.0 - h)).clamp(0.70, 0.95);
                ([tone * 1.02, tone * 0.99, tone * 0.93, 1.0], h, r)
            });
            TemplateTexturePack {
                base: Some(images.add(make_image_mipmapped(sz, base, true))),
                normal: Some(images.add(make_image_mipmapped(
                    sz,
                    normal_from_heightfield(sz, &height, 1.0),
                    false,
                ))),
                roughness: Some(images.add(make_image_mipmapped(sz, rough, false))),
                ao: Some(images.add(make_image_mipmapped(
                    sz,
                    ao_from_heightfield(&height, 0.72),
                    false,
                ))),
                override_albedo_white: true,
                ..empty
            }
        }
        "Arch:CalmWater" => {
            let sz = ARCH_TEX_SIZE;
            let (_base, height, rough) = synthesize_tiled_pbr(sz, |_x, _y, u, v| {
                let r1 = periodic_grad_fbm(u, v, 6, 6, 797);
                let r2 = periodic_grad_fbm(u, v, 14, 14, 809);
                let h = (0.65 * r1 + 0.35 * r2).clamp(0.0, 1.0);
                ([0.82, 0.93, 0.96, 1.0], h, 0.05)
            });
            TemplateTexturePack {
                normal: Some(images.add(make_image_mipmapped(
                    sz,
                    normal_from_heightfield(sz, &height, 0.35),
                    false,
                ))),
                roughness: Some(images.add(make_image_mipmapped(sz, rough, false))),
                thickness: Some(0.05),
                ..empty
            }
        }
        _ => empty,
    }
}

pub(crate) fn apply_pack_to_entry(
    cache: &mut TemplateTextureCache,
    canon: &'static str,
    entry: &mut MatEntry,
    images: &mut Assets<Image>,
    std_mats: &mut Assets<StandardMaterial>,
) {
    let pack = cache.get_or_build(canon, images);
    cache.detach_generated_from(entry);

    let keep_user_screen = canon == "Multimedia" && entry.base_tex.is_some();
    if !keep_user_screen {
        if let Some(b) = pack.base.clone() {
            entry.base_tex = Some(b);
            entry.base_map_path = None;
            entry.base_has_alpha = pack.base_has_alpha;
            if pack.override_albedo_white {
                entry.albedo = [1.0, 1.0, 1.0];
            }
        }
    }
    if let Some(n) = pack.normal.clone() {
        entry.normal_tex = Some(n.clone());
        entry.normal_src_tex = Some(n);
        entry.normal_map_path = None;
        entry.normal_on = true;
        entry.normal_auto = true;
        entry.normal_applied = 1.0;
    }
    if let Some(r) = pack.roughness.clone() {
        entry.rough_src_tex = Some(r);
        entry.rough_map_path = None;
        entry.rough_on = true;
        entry.rough_auto = true;
        entry.rough_strength = 1.0;
        entry.metal_rough_dirty = true;
    }
    if let Some(ao) = pack.ao.clone() {
        entry.occlusion_tex = Some(ao.clone());
        entry.occlusion_src_tex = Some(ao);
        entry.ao_map_path = None;
        entry.ao_auto = true;
        entry.ao_on = true;
        entry.ao_applied = 1.0;
    }
    if let Some(d) = pack.depth.clone() {
        entry.depth_tex = Some(d.clone());
        entry.depth_src_tex = Some(d);
        entry.depth_invert = false;
        entry.depth_invert_applied = false;
        entry.depth_map_path = None;
        entry.depth_on = true;
        entry.depth_auto = true;
        if let Some(ps) = pack.parallax_scale {
            entry.parallax_scale = ps;
        }
    }
    if let Some(ds) = pack.double_sided {
        entry.double_sided = ds;
    }
    if let Some(th) = pack.thickness {
        entry.thickness = th;
    }

    crate::arunika_ui::apply_material(entry, std_mats);
    if let Some(ccr) = pack.clearcoat_roughness_override {
        if let Some(mut m) = std_mats.get_mut(&entry.handle) {
            m.clearcoat_perceptual_roughness = ccr;
        }
    }
}

struct TemplateTexImages {
    base: Option<Image>,
    base_has_alpha: bool,
    normal: Option<Image>,
    roughness: Option<Image>,
    ao: Option<Image>,
    depth: Option<Image>,
    override_albedo_white: bool,
    parallax_scale: Option<f32>,
    double_sided: Option<bool>,
    thickness: Option<f32>,
    clearcoat_roughness_override: Option<f32>,
}

struct TemplateTexResult {
    canon: &'static str,
    imgs: TemplateTexImages,
}

struct TemplateTexTarget {
    mat_idx: usize,
    mat_id: AssetId<StandardMaterial>,
    canon: &'static str,
    mark_user_edited: bool,
    toast: Option<String>,
}

/// Non-blocking background thread for first-click procedural template & Arch preset synthesis.
#[derive(Resource)]
pub(crate) struct TemplateTexWorker {
    job_tx: Mutex<mpsc::Sender<&'static str>>,
    res_rx: Mutex<mpsc::Receiver<TemplateTexResult>>,
    in_flight: HashSet<&'static str>,
    pending_targets: Vec<TemplateTexTarget>,
}

impl Default for TemplateTexWorker {
    fn default() -> Self {
        let (job_tx, job_rx) = mpsc::channel::<&'static str>();
        let (res_tx, res_rx) = mpsc::channel::<TemplateTexResult>();
        let shared_rx = Arc::new(Mutex::new(job_rx));
        let _ = std::thread::Builder::new()
            .name("template-tex-worker".to_string())
            .spawn(move || loop {
                let canon = {
                    let Ok(guard) = shared_rx.lock() else {
                        break;
                    };
                    guard.recv()
                };
                let Ok(canon) = canon else {
                    break;
                };
                let mut local_assets = Assets::<Image>::default();
                let pack = build_template_pack(canon, &mut local_assets);
                let take = |h: Option<Handle<Image>>, a: &mut Assets<Image>| {
                    h.and_then(|handle| a.remove(handle.id()))
                };
                let imgs = TemplateTexImages {
                    base: take(pack.base, &mut local_assets),
                    base_has_alpha: pack.base_has_alpha,
                    normal: take(pack.normal, &mut local_assets),
                    roughness: take(pack.roughness, &mut local_assets),
                    ao: take(pack.ao, &mut local_assets),
                    depth: take(pack.depth, &mut local_assets),
                    override_albedo_white: pack.override_albedo_white,
                    parallax_scale: pack.parallax_scale,
                    double_sided: pack.double_sided,
                    thickness: pack.thickness,
                    clearcoat_roughness_override: pack.clearcoat_roughness_override,
                };
                if res_tx.send(TemplateTexResult { canon, imgs }).is_err() {
                    break;
                }
            });
        Self {
            job_tx: Mutex::new(job_tx),
            res_rx: Mutex::new(res_rx),
            in_flight: HashSet::new(),
            pending_targets: Vec::new(),
        }
    }
}

impl TemplateTexWorker {
    fn request(
        &mut self,
        canon: &'static str,
        mat_idx: usize,
        mat_id: AssetId<StandardMaterial>,
        mark_user_edited: bool,
        toast: Option<String>,
    ) {
        if !self.in_flight.contains(canon) {
            if let Ok(tx) = self.job_tx.lock() {
                if tx.send(canon).is_ok() {
                    self.in_flight.insert(canon);
                }
            }
        }
        self.pending_targets.retain(|t| t.mat_id != mat_id);
        self.pending_targets.push(TemplateTexTarget {
            mat_idx,
            mat_id,
            canon,
            mark_user_edited,
            toast,
        });
    }

    pub(crate) fn is_busy(&self) -> bool {
        !self.in_flight.is_empty() || !self.pending_targets.is_empty()
    }
}

pub(crate) fn sync_template_textures(
    time: Res<Time>,
    mut cache: ResMut<TemplateTextureCache>,
    mut model_mats: ResMut<ModelMaterials>,
    mut images: ResMut<Assets<Image>>,
    mut std_mats: ResMut<Assets<StandardMaterial>>,
    mut ui_state: ResMut<UiState>,
    mut worker: Option<ResMut<TemplateTexWorker>>,
) {
    // 0. Drain completed background procedural packs & apply to queued materials.
    if let Some(w) = worker.as_deref_mut() {
        let mut ready = Vec::new();
        if let Ok(rx) = w.res_rx.try_lock() {
            while let Ok(r) = rx.try_recv() {
                ready.push(r);
            }
        }
        for res in ready {
            w.in_flight.remove(res.canon);
            cache.insert_from_images(res.canon, res.imgs, &mut images);
            let mut still_pending = Vec::new();
            for tgt in w.pending_targets.drain(..) {
                if tgt.canon == res.canon {
                    if let Some(entry) = model_mats.0.get_mut(tgt.mat_idx) {
                        if entry.handle.id() == tgt.mat_id {
                            apply_pack_to_entry(&mut cache, res.canon, entry, &mut images, &mut std_mats);
                            if tgt.mark_user_edited {
                                entry.user_edited = true;
                            }
                            if let Some(msg) = tgt.toast {
                                notify(&mut ui_state, msg);
                            }
                        }
                    }
                } else {
                    still_pending.push(tgt);
                }
            }
            w.pending_targets = still_pending;
        }
    }

    if let Some((idx, preset_key)) = ui_state.pending_arch_preset.take() {
        if let Some(entry) = model_mats.0.get_mut(idx) {
            entry.user_edited = true;
            apply_arch_preset_scalars(entry, preset_key);
            let mat_id = entry.handle.id();
            cache.applied_template.insert(mat_id, entry.template.clone());
            cache.applied_arch_preset.insert(mat_id, entry.arch_preset.clone());
            if let Some(canon) = canonical_template_name(preset_key) {
                let label = ARCH_MATERIAL_PRESETS
                    .iter()
                    .find(|(k, _, _)| *k == preset_key)
                    .map(|(_, l, _)| *l)
                    .unwrap_or(preset_key);
                let toast = format!("Preset {label} applied to {}", entry.name);
                if cache.packs.contains_key(canon) || worker.is_none() {
                    apply_pack_to_entry(&mut cache, canon, entry, &mut images, &mut std_mats);
                    notify(&mut ui_state, toast);
                } else if let Some(w) = worker.as_deref_mut() {
                    crate::arunika_ui::apply_material(entry, &mut std_mats);
                    w.request(canon, idx, mat_id, true, Some(toast));
                }
            }
        }
    }

    let elapsed = time.elapsed_secs();
    for (idx, entry) in model_mats.0.iter_mut().enumerate() {
        let mat_id = entry.handle.id();
        let prev = cache.applied_template.get(&mat_id).cloned();
        let cur = entry.template.clone();

        if prev.as_deref() != Some(cur.as_str()) {
            cache.applied_template.insert(mat_id, cur.clone());

            if let Some(canon) = canonical_template_name(&cur) {
                if prev.is_some() {
                    entry.arch_preset = None;
                    cache.applied_arch_preset.insert(mat_id, None);
                }
                let toast = prev
                    .is_some()
                    .then(|| format!("Template {canon} procedural textures applied"));
                if cache.packs.contains_key(canon) || worker.is_none() {
                    apply_pack_to_entry(&mut cache, canon, entry, &mut images, &mut std_mats);
                    if let Some(msg) = toast {
                        entry.user_edited = true;
                        notify(&mut ui_state, msg);
                    }
                } else if let Some(w) = worker.as_deref_mut() {
                    if prev.is_some() {
                        entry.user_edited = true;
                    }
                    w.request(canon, idx, mat_id, prev.is_some(), toast);
                }
            } else if prev.is_some() {
                entry.arch_preset = None;
                cache.applied_arch_preset.insert(mat_id, None);
                entry.user_edited = true;
                cache.detach_generated_from(entry);
                crate::arunika_ui::apply_material(entry, &mut std_mats);
            }
            cache.applied_uv_sig.remove(&mat_id);
        }

        let prev_arch = cache.applied_arch_preset.get(&mat_id).cloned().flatten();
        if prev_arch != entry.arch_preset {
            cache.applied_arch_preset.insert(mat_id, entry.arch_preset.clone());
            if let Some(arch_key) = entry.arch_preset.clone() {
                if let Some(canon) = canonical_template_name(&arch_key) {
                    if cache.packs.contains_key(canon) || worker.is_none() {
                        apply_pack_to_entry(&mut cache, canon, entry, &mut images, &mut std_mats);
                    } else if let Some(w) = worker.as_deref_mut() {
                        w.request(canon, idx, mat_id, false, None);
                    }
                }
            }
        }

        let scale = if entry.tex_scale <= 0.0 {
            1.0
        } else {
            entry.tex_scale
        }
        .clamp(0.1, 12.0);
        let rot_deg = entry.tex_rot_deg;
        let flow_speed = ui_state
            .template_flow_speed
            .get(&idx)
            .copied()
            .unwrap_or(1.0)
            .clamp(0.0, 4.0);

        let is_water = entry.template == "Water";
        let is_flowing = entry.template == "Flowing Water";

        if (is_water || is_flowing) && flow_speed > 0.001 {
            let anim_offset = if is_water {
                let t = elapsed * flow_speed;
                Vec2::new((t * 0.045).fract(), (t * 0.032).sin() * 0.08)
            } else {
                let t = elapsed * flow_speed;
                Vec2::new((t * 0.06).sin() * 0.025, -(t * 0.35).fract())
            };
            if let Some(mut m) = std_mats.get_mut(&entry.handle) {
                m.uv_transform = Affine2::from_scale_angle_translation(
                    Vec2::splat(scale),
                    rot_deg.to_radians(),
                    anim_offset,
                );
            }
            cache.applied_uv_sig.remove(&mat_id);
        } else {
            let sig = (scale.to_bits(), rot_deg.to_bits());
            if cache.applied_uv_sig.get(&mat_id).copied() != Some(sig) {
                if let Some(mut m) = std_mats.get_mut(&entry.handle) {
                    if (scale - 1.0).abs() < 1e-4 && rot_deg.abs() < 1e-4 {
                        m.uv_transform = Affine2::IDENTITY;
                    } else {
                        m.uv_transform = Affine2::from_scale_angle_translation(
                            Vec2::splat(scale),
                            rot_deg.to_radians(),
                            Vec2::ZERO,
                        );
                    }
                }
                cache.applied_uv_sig.insert(mat_id, sig);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::image::ImageSampler;

    #[test]
    fn all_11_procedural_templates_and_8_arch_presets_build_valid_textures() {
        let mut images = Assets::<Image>::default();
        let all = [
            "Subsurface scattering",
            "Transparent",
            "Water",
            "Flowing Water",
            "Car Paint",
            "Displacement",
            "Cloth",
            "Custom Alpha",
            "Multimedia",
            "Foliage",
            "Grass",
            "Arch:Concrete",
            "Arch:OakWood",
            "Arch:Marble",
            "Arch:Brick",
            "Arch:Aluminum",
            "Arch:LowEGlass",
            "Arch:Plaster",
            "Arch:Slate",
        ];
        for name in all {
            let pack = build_template_pack(name, &mut images);
            assert!(
                pack.base.is_some() || pack.normal.is_some(),
                "template/preset {name} must produce at least one texture"
            );
            let expected_size = if name.starts_with("Arch:") && name != "Arch:LowEGlass" {
                ARCH_TEX_SIZE as u32
            } else {
                LEGACY_TEX_SIZE as u32
            };
            if let Some(bh) = &pack.base {
                let img = images.get(bh).expect("base image exists");
                assert_eq!(img.width(), expected_size, "{name} width");
                assert_eq!(img.height(), expected_size, "{name} height");
                assert!(img.texture_descriptor.mip_level_count > 1, "{name} must have mipmaps");
                if let ImageSampler::Descriptor(ref desc) = img.sampler {
                    assert_eq!(desc.anisotropy_clamp, 8, "{name} anisotropy");
                }
                let raw = img.data.as_ref().expect("cpu pixels present");
                assert!(raw.len() >= (expected_size * expected_size * 4) as usize);
                if name == "Custom Alpha" {
                    assert!(pack.base_has_alpha);
                    let mip0 = &raw[..LEGACY_TEX_SIZE * LEGACY_TEX_SIZE * 4];
                    assert!(mip0.chunks_exact(4).any(|p| p[3] == 0));
                    assert!(mip0.chunks_exact(4).any(|p| p[3] == 255));
                }
            }
            if let Some(nh) = &pack.normal {
                let img = images.get(nh).expect("normal image exists");
                let raw = img.data.as_ref().expect("normal pixels present");
                assert!(raw[2] > 128, "normal Z must be +Z on {name}");
            }
            if name.starts_with("Arch:") && name != "Arch:LowEGlass" {
                assert!(pack.roughness.is_some(), "{name} must build roughness map");
            }
        }
    }

    #[test]
    fn cache_clears_only_generated_template_slots_and_keeps_user_textures() {
        let mut cache = TemplateTextureCache::default();
        let mut images = Assets::<Image>::default();
        let pack = cache.get_or_build("Arch:Brick", &mut images);
        let mut user_slot = Some(images.add(Image::default()));
        let mut proc_normal = pack.normal.clone();
        let mut proc_rough = pack.roughness.clone();
        let mut proc_ao = pack.ao.clone();

        assert!(!cache.clear_if_generated(&mut user_slot));
        assert!(user_slot.is_some());
        assert!(cache.clear_if_generated(&mut proc_normal));
        assert!(proc_normal.is_none());
        assert!(cache.clear_if_generated(&mut proc_rough));
        assert!(proc_rough.is_none());
        assert!(cache.clear_if_generated(&mut proc_ao));
        assert!(proc_ao.is_none());
    }
}
